package kernel

import (
	"sync"
	"testing"
)

// These benchmarks price the scheduling a projection pays before it does any arithmetic,
// separately from the kernels' own throughput.
//
// A decode step is a chain of projections and each one splits its output and joins again, so
// the Runner's dispatch cost is paid on the order of two hundred times per token. Whether
// that cost bounds decode throughput is a measurement, not a reading of the split rule, and
// an empty dispatch is the wrong place to stop: it reports the cost in isolation.
//
//	go test -run '^$' -bench 'BenchmarkParallelDispatch|BenchmarkSplitDispatch|BenchmarkSpawnCost' \
//	  -benchtime=2s -count=3 ./internal/kernel/
//
// Measured 2026-12-12 on an EPYC 7742 at GOMAXPROCS=128 (load 1-6): one empty Parallel call
// at 128 parts costs about 150 us, 1.1 us per piece, and the empty split costs the same. The
// figure is the floor a projection pays before its arithmetic, and the command above is what
// reproduces it; the decode-side question -- what share of a token that floor is -- needs the
// model benchmarks in internal/llama, and the answer depends on the model.

// emptyIndexFn and emptyRangeFn are defined once so the benchmark measures the Runner's
// scheduling rather than the allocation of a fresh closure each iteration.
func emptyIndexFn(int, int) {}

func emptyRangeFn(int, int) {}

// BenchmarkParallelDispatch measures one Runner.Parallel call that does no work, for the
// part counts a decode step asks for: a small projection splits two to eight ways, the
// vocabulary projection up to one part per CPU.
func BenchmarkParallelDispatch(b *testing.B) {
	for _, parts := range []int{2, 8, 16, 128} {
		b.Run("parts="+itoa(parts), func(b *testing.B) {
			r := NewRunner(parts)
			for b.Loop() {
				r.Parallel(parts, emptyIndexFn)
			}
		})
	}
}

// BenchmarkSplitDispatch is the same measurement for split, which is the path every
// projection kernel takes: MatVec and MatMulTransposed both end in it.
func BenchmarkSplitDispatch(b *testing.B) {
	// A row count large enough that the chunk arithmetic is the real one, and uniformly
	// divisible so the last chunk is not the only short one.
	const n = 4096
	for _, parts := range []int{2, 8, 16, 128} {
		b.Run("parts="+itoa(parts), func(b *testing.B) {
			r := NewRunner(parts)
			for b.Loop() {
				_ = r.split(parts, n, emptyRangeFn)
			}
		})
	}
}

// BenchmarkParallelDispatchConcurrent keeps eight Parallel calls in flight at once.
//
// No single model does this -- a Model is not safe for concurrent use, so one decode chain
// issues its calls one after another -- but a process can hold several Models (the tests load
// models in parallel), and each call's dispatch competes for Ps and for the scheduler's run
// queues. One call's dispatch cost does not show that contention.
//
// ns/op covers one round of eight calls, so the per-call cost is the reported number divided
// by eight. The calls are issued from eight goroutines rather than from the benchmark
// goroutine so the runner is not serialising them by construction.
func BenchmarkParallelDispatchConcurrent(b *testing.B) {
	const calls, parts = 8, 8
	r := NewRunner(parts)
	for b.Loop() {
		var wg sync.WaitGroup
		for range calls {
			wg.Go(func() { r.Parallel(parts, emptyIndexFn) })
		}
		wg.Wait()
	}
	b.ReportMetric(float64(calls), "calls/op")
}

// BenchmarkSpawnCost is the floor underneath the dispatch benchmarks: one goroutine per part,
// started and joined, with no chunk loop and no closure. A Runner dispatch can be compared
// against it to see how much of the measured cost is the goroutine rather than the chunking.
func BenchmarkSpawnCost(b *testing.B) {
	for _, parts := range []int{2, 8, 16, 128} {
		b.Run("goroutines="+itoa(parts), func(b *testing.B) {
			for b.Loop() {
				var wg sync.WaitGroup
				for range parts {
					wg.Go(func() {})
				}
				wg.Wait()
			}
		})
	}
}
