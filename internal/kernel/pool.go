package kernel

import (
	"fmt"
	"math"
	"sync"
)

// Runner evaluates the partitionable kernels across a bounded number of workers.
//
// Decoding a token is a chain of matrix-vector products, one per projection, and
// each of them walks a weight matrix that does not fit in cache. The arithmetic
// is a handful of cycles per value while the load is the bottleneck, so the work
// parallelizes cleanly: there is no shared state between output elements and no
// reduction spanning them.
//
// The split is always over independent output elements, never over the reduction
// dimension. That is what makes a Runner a scheduling change rather than a
// numerical one: every output element is evaluated by exactly one worker in
// exactly the order the serial kernel uses, so float32 addition is never
// reassociated and the result is bit-identical to MatVec and MatMulTransposed. A
// kernel that split the reduction would still be "about right" while quietly
// returning different numbers, which is the kind of difference that later hides
// a real bug.
//
// A nil Runner is valid and means one worker, so a caller that never configures
// concurrency still gets a usable value.
type Runner struct {
	workers int

	// sess, when non-nil, is the session RunSession installed around the caller's body.
	// Parallel and split then publish stages to its workers instead of starting goroutines.
	// It is only ever read and written by the caller of RunSession; a Runner used from two
	// goroutines at once would need its own session per goroutine, which is out of scope.
	sess *session
}

// NewRunner returns a Runner that may use up to workers goroutines.
//
// workers <= 1 disables parallelism. There is no upper clamp here: the work being
// split bounds the fan-out, so asking for more workers than there is work simply
// uses fewer.
func NewRunner(workers int) *Runner {
	return &Runner{workers: workers}
}

// Workers returns the configured fan-out.
func (r *Runner) Workers() int {
	if r == nil {
		return 1
	}
	return r.workers
}

// Parts reports how many pieces the runner would split a kernel of work multiply-adds into.
//
// It is the same decision MatVec and MatMulTransposed make internally, exported for a caller
// that schedules its own loop over the same independent outputs: a fused decode does, and it
// must use the same crossover or the two paths would disagree about when parallelism pays. The
// count is a scheduling hint and never changes an arithmetic result.
func (r *Runner) Parts(work int) int {
	return r.parts(work)
}

// MatVec computes dst = a @ v for a weight matrix stored as n x k, splitting the
// rows of a across the workers.
//
// The result is identical to MatVec. Small products stay on one goroutine: below
// a few thousand multiply-adds the spawn and join cost more than the arithmetic,
// and every transformer block issues several small projections.
func (r *Runner) MatVec(dst, a, v []float32, n, k int) error {
	if err := checkMatVec(dst, a, v, n, k); err != nil {
		return err
	}
	return r.splitRows(r.parts(n*k), n, func(lo, hi int) { matVecRows(dst, a, v, n, k, lo, hi) })
}

// MatMulTransposed computes dst = a @ bᵀ where b is stored as n x k, splitting
// the product across the workers.
//
// The split is over output columns, not over the rows of a. With m rows a row split
// can use at most m workers, and the decode case that dominates is m = 1: a single
// sequence's activation row against the whole vocabulary. Splitting by row there
// leaves the product serial, which measured 2.2x slower than the column split at two
// workers on the 32000x288 shape (see matMulTransposedCols for the figures), while
// columns scale with n and n is the vocabulary. Every output element depends only on its own
// row of a and its own column of b, so neither direction can change a value.
//
// The result is identical to MatMulTransposed.
func (r *Runner) MatMulTransposed(dst, a, b []float32, m, n, k int) error {
	if err := checkMatMulTransposed(dst, a, b, m, n, k); err != nil {
		return err
	}
	// Split over column ranges: each worker gets a contiguous band of output columns and
	// the row tiling inside matMulTransposedCols reuses a row of b across the band.
	parts := r.parts(m * n * k)
	if splitOverRows(m, n, parts) {
		return r.splitRows(parts, m, func(lo, hi int) {
			for j := range n {
				for i := lo; i < hi; i++ {
					var sum float32
					aRow := a[i*k : (i+1)*k]
					bRow := b[j*k : (j+1)*k]
					for p := range k {
						sum += aRow[p] * bRow[p]
					}
					dst[i*n+j] = sum
				}
			}
		})
	}
	return r.splitCols(parts, n, func(jlo, jhi int) {
		matMulTransposedCols(dst, a, b, m, n, k, jlo, jhi)
	})
}

// splitOverRows reports whether MatMulTransposed should split its output by rows rather
// than by columns.
//
// Columns are the default because n is the vocabulary in the projection that dominates a
// decode step, so a column split always has work to hand out. Rows win only in the one
// shape where they give every worker more to do than columns would: a tall product whose
// columns are too few to divide among the workers, as when a batched prefill multiplies a
// long prompt by a short intermediate. Even then it is a preference, not a requirement --
// a row split can only ever use m workers, which is why it is never the fallback for the
// m = 1 case that made single-stream decode 2.2x slower at two workers.
//
// This function exists so that decision is a single named predicate a test can pin. The
// regression it guards against was not a wrong value but a wrong axis, and a wrong axis
// leaves every output bit-identical, so no comparison against the serial kernel could see
// it.
func splitOverRows(m, n, parts int) bool {
	if parts <= 1 {
		return false
	}
	if m <= 1 {
		// One output row: a row split would put the whole product on one worker.
		return false
	}
	// Rows win when they can occupy at least as many workers as columns can, and each
	// worker still gets a row. n >= m means columns are at least as parallel, so the
	// default stands.
	return m > n
}

// Parallelism is only worth its spawn-and-join cost above a certain size, and
// that size is measured rather than assumed. Writing the crossover down as
// constants keeps the tuning in one place and makes the benchmark that produced
// them the obvious thing to rerun.
const (
	// minParallelWork is the multiply-add count below which a kernel stays on
	// one goroutine. The constant is 1<<15, and it errs toward serial on purpose:
	// a kernel one step below it would pay the call overhead without the fan-out.
	//
	// BenchmarkRunnerCrossover measures 8k and 27k, the two sizes worth citing. Measured
	// on an EPYC 7742 at 2s x2: 8k is 6586 vs 6613 ns/op and 27k is 21948 vs 22049, so the
	// parallel variant is 1.004x and 1.005x slower -- both inside the noise, and no speed-up
	// should be claimed from them. The benchmark says why in its own comment: both sizes are
	// below the constant, so parts() returns 1 and the "parallel" variant runs the serial path
	// plus one check. Those numbers measure the cost of that check, not a parallel-versus-serial
	// comparison; the sizes above the constant are where the two forms differ.
	minParallelWork = 1 << 15
	// workPerWorker is the work each additional worker must receive. Without it a modest
	// projection fans out to every available CPU and loses to two workers: measured at 41k
	// multiply-adds, two workers win by 1.18x while sixteen lose.
	//
	// With it, 41k gives parts() = 2 whatever the runner was configured for, so the sixteen-way
	// case cannot recur. BenchmarkWorkPerWorker measures that: every worker count from 2 upward
	// reports 2 parts, which is the guard working rather than a measurement of why sixteen would
	// have lost.
	//
	// Re-measuring it needs an idle machine. The host this was last checked on was saturated
	// (load average 131 on 128 cores), and under that load every parallel path in this package
	// measured slower than the serial one -- the comparison is then about waiting for a core
	// rather than about the fan-out. The number above is what an EPYC 7742 produced.
	//
	// 2026-11-29 re-measured on an idle 128-core host (load 4.5, 94.6% idle) with
	// `go test -run '^$' -bench BenchmarkWorkPerWorker -benchtime=2s -count=3 ./internal/kernel/`:
	// workers=1 was 33520, 33464, 33366 ns/op and workers=2 was 27455, 27934, 28719, so the
	// speed-up is 1.16x to 1.22x with 1.20x at the median.
	//
	// The same command on the same class of host later that day gave workers=1 at 33519, 33415,
	// 33341 and workers=2 at 26737, 26380, 27473 -- 1.25x at the median, range 1.21x to 1.27x.
	// Two clean runs of one command 4% apart is the spread this measurement has, so the figure
	// above stays "1.18x" and no later single run gets written in as the corrected value. What
	// reproduces is the direction and the rough size; the constant's claim is "two workers win
	// at 41k", not a specific ratio.
	workPerWorker = 1 << 14
)

// parts returns how many workers an operation of work multiply-adds should use.
//
// The count is bounded by the configured workers and by the work available, so a
// projection that is too small does not start goroutines that cannot pay for
// themselves.
func (r *Runner) parts(work int) int {
	// `workers <= 1` as `< 1` only changes the branch: with one worker the count below is
	// min(1, ...) = 1, and both callers hand a count of 1 to a split that runs the whole range in
	// one call. work/workPerWorker as a quotient in the callers is the same kind of survivor --
	// the estimate only picks serial versus parallel, never a different answer.
	if r == nil || r.workers <= 1 || work < minParallelWork {
		return 1
	}
	return min(r.workers, work/workPerWorker)
}

// Parallel runs fn over [0,count) across the runner's workers and returns when every call
// is done.
//
// fn receives the index and the slot of the worker running it: slots are distinct for
// concurrently running workers, so a caller that needs per-worker scratch indexes an
// array by slot. Passing the slot rather than letting the caller derive it is what makes
// that safe -- a caller guessing from the index cannot know how this function chunked the
// range, and a wrong guess is two workers writing the same scratch.
//
// It exists for work that is independent per index but is not a projection: attention over
// one position's heads, for example, where each position writes its own slice of the
// output and reads only the cache. The caller owns the disjointness of the output; this
// only owns the distinctness of the slots.
func (r *Runner) Parallel(count int, fn func(i, slot int)) {
	// `count < 0` reaches the same answer: a negative count makes parts negative, and the
	// `parts <= 1` branch below then runs `range count`, which is empty for a negative count.
	// Written as `<= 0` because "nothing to do" is the question, not "a negative count".
	if count <= 0 {
		return
	}
	workers := 1
	if r != nil {
		workers = r.workers
	}
	// `parts < 1` is the same function: parts is min(workers, count) with count > 0 above,
	// and workers is at least 1, so 0 is unreachable here. The branch handles 1 (serial) and
	// the empty case cannot arise.
	parts := min(workers, count)
	if parts <= 1 {
		for i := range count {
			fn(i, 0)
		}
		return
	}
	if s := r.sessionFor(); s != nil {
		s.dispatch(parts, count, fn, nil)
		return
	}
	// ceil division: with count not divisible by parts the first chunks take one extra
	// index, so the ranges stay contiguous and cover [0,count) exactly once.
	chunk := (count + parts - 1) / parts
	var wg sync.WaitGroup
	// `lo <= count` is the same function: the extra pass computes hi = min(lo+chunk, count) =
	// count and starts a goroutine whose range [count, count) is empty, so it calls fn no times
	// and only burns one slot number nobody reads.
	for n, lo := 0, 0; lo < count; lo, n = lo+chunk, n+1 {
		hi := min(lo+chunk, count)
		// n is read from its own iteration's copy. Each pass of this loop declares n, lo and
		// hi afresh, and the language keeps one instance per iteration, so the goroutine
		// started here sees this pass's slot and not whatever the loop holds later. Relying
		// on that is safe from go 1.22 on; before it, a closure over a loop variable was the
		// classic way to hand every worker the same slot.
		wg.Go(func() {
			for i := lo; i < hi; i++ {
				fn(i, n)
			}
		})
	}
	wg.Wait()
}

// splitRows runs fn over the row range [0,n) in contiguous chunks.
func (r *Runner) splitRows(parts, n int, fn func(lo, hi int)) error {
	// `parts >= n` is the same function: at n the clamp assigns the value it holds.
	if parts > n {
		parts = n
	}
	return r.split(parts, n, fn)
}

// splitCols runs fn over the column range [0,n) in contiguous chunks.
//
// It is splitRows under another name, and the name is the point: MatMulTransposed chooses
// between them by axis, splitting rows when the row tiling wins and columns otherwise, and a
// reader who saw `splitRows` in that choice would have to work out why a row split is right
// there. The mechanics are identical, so there is nothing to keep in sync.
func (r *Runner) splitCols(parts, n int, fn func(lo, hi int)) error {
	return r.splitRows(parts, n, fn)
}

// split runs fn over [0,n) in at most parts contiguous chunks, returning when
// every chunk is done.
//
// Chunks are contiguous and computed up front rather than pulled from a queue:
// the row ranges are then fixed and visible, and the work per chunk is uniform
// because every row of a kernel costs the same.
func (r *Runner) split(parts, n int, fn func(lo, hi int)) error {
	// `parts < 1` is the same function: splitRows clamps parts to n and callers pass at least 1,
	// so 0 does not reach here; and at 1 both branches run fn once over the whole range.
	if parts <= 1 {
		fn(0, n)
		return nil
	}
	if s := r.sessionFor(); s != nil {
		s.dispatch(parts, n, nil, fn)
		return nil
	}
	// ceil division: with n not divisible by parts the first chunks take one
	// extra row and the last may be empty, which is why the empty case is
	// guarded below.
	chunk := (n + parts - 1) / parts
	var wg sync.WaitGroup
	for lo := 0; lo < n; lo += chunk {
		hi := min(lo+chunk, n)
		wg.Go(func() { fn(lo, hi) })
	}
	wg.Wait()
	return nil
}

// checkMatVec validates MatVec's buffers.
func checkMatVec(dst, a, v []float32, n, k int) error {
	if n < 0 || k < 0 {
		return fmt.Errorf("kernel: negative shape in MatVec(%d, %d)", n, k)
	}
	// Same overflow case as checkMatMul, and here it is belt-and-braces rather than the only
	// guard: `len(v) < k` above it already refuses any k a caller could not allocate, so n*k
	// cannot wrap in a call that gets past that line. Kept because the two checks are one
	// property -- a dimension whose product does not fit an int -- and a reader comparing this
	// function with checkMatMul should not have to work out which one relies on ordering.
	// `n > 0` is the same test: the guard above refused negative shapes, so zero is the only
	// non-positive n left.
	if n != 0 && k > math.MaxInt/n {
		return fmt.Errorf("kernel: %dx%d exceeds what an int can count, so its buffers "+
			"cannot have been allocated", n, k)
	}
	if len(v) < k {
		return fmt.Errorf("kernel: v has %d values, need %d", len(v), k)
	}
	if len(a) < n*k {
		return fmt.Errorf("kernel: a has %d values, need %d", len(a), n*k)
	}
	if len(dst) < n {
		return fmt.Errorf("kernel: dst has %d values, need %d", len(dst), n)
	}
	return nil
}

// checkMatMulTransposed validates MatMulTransposed's buffers.
func checkMatMulTransposed(dst, a, b []float32, m, n, k int) error {
	if err := checkMatMul(dst, a, nil, m, n, k); err != nil {
		return err
	}
	// checkMatMul has already ruled out m*n, m*k and k*n overflowing, so n*k here is safe; the
	// comparison stays for the case where b is shorter than the product, which is the ordinary
	// one.
	if len(b) < n*k {
		return fmt.Errorf("kernel: b has %d values, need %d", len(b), n*k)
	}
	return nil
}
