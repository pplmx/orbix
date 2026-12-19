package kernel

import (
	"runtime"
	"sync/atomic"
)

// This file implements the session-scoped spin barrier used by Runner.RunSession.
//
// A decode step is a chain of dependent projections: each one splits its independent outputs
// over the workers and joins before the next one can run. With a spawn per dispatch, every
// piece costs a goroutine start plus a wake of its M (about a microsecond on a 128-core host),
// and a token issues thousands of pieces across about a hundred dispatches. A session replaces
// the spawn-and-wake with a generation counter the workers are already spinning on: the caller
// publishes a stage, the workers that are running see it without a syscall, and the caller
// joins by counting completed pieces.
//
// End to end, on the Qwen2.5-0.5B Q4_0 single-stream decode benchmark, the spawn path measures
// 23.2-23.5 tok/s and a session measures 39-42, at about twice the CPU time per token: the
// session's idle participants spin on their CPUs for its lifetime. The command is in
// sessionParticipants' comment. The single-stream quantized DecodeStep and EP batch decode
// install a session; every other caller and plain CPU batched pass keeps the spawn path.
//
// The design is deliberately narrow. A session is created by RunSession, holds a fixed number
// of participants for its whole lifetime (the caller plus half of GOMAXPROCS, less one
// worker), and is destroyed when RunSession returns. That keeps the pool out of Runner's and Model's
// lifetimes, keeps the goroutine-leak profile quiet (the workers always exit), and means a
// Runner that never calls RunSession behaves exactly as before.
//
// # Contract
//
// Workers spin, so a session assumes it may use one logical CPU per participant for its whole
// duration: the caller is one participant and the rest are workers, and there are
// sessionParticipants goroutines running for the session's lifetime. Inside a session, Parallel and
// split publish stages; a job that called Parallel again would publish from a worker while the
// caller is inside a stage, which is a deadlock. No kernel in this repository does that -- the
// dispatched loops are leaves -- and RunSession is not re-entrant either (a nested call runs
// its body with the session detached, so its Parallel calls spawn as they would outside).
//
// The caller must not use the same Runner from two goroutines at once; a Model already
// documents that it is not safe for concurrent use, and RunSession makes that load-bearing.

// sessionStage is the work of one dispatch inside a session.
//
// The caller writes every field before publishing the stage, and workers read them only after
// observing the generation that was bumped after they were written. The generation counter is
// what orders those plain reads and writes.
type sessionStage struct {
	index  func(i, slot int) // Parallel: called once per index in [lo,hi)
	span   func(lo, hi int)  // split: called once with the whole range
	gen    uint64
	chunk  int
	pieces int
	n      int
	next   atomic.Int64 // next chunk index to claim
	done   atomic.Int64 // chunks completed
}

// session is one RunSession's worker group. The caller of RunSession is participant 0; the
// workers are the rest.
type session struct {
	workers int // goroutines started; participants = workers + 1
	gen     atomic.Uint64
	cur     atomic.Pointer[sessionStage]
	quit    atomic.Bool
	exited  atomic.Int64 // workers that have observed quit and returned
}

// There is deliberately no runtime.Gosched in the spin: measured, a worker loop that yields
// every few thousand iterations collapsed from 116 busy cores to about 7, because every yield
// round-trips through the scheduler's global run queue and its lock. A session is sized to
// half of GOMAXPROCS (see sessionParticipants), which leaves the runtime's own goroutines and
// any co-scheduled work Ps to run on, and the runtime's asynchronous preemption (about every
// 10 ms) is what keeps a spinning session from starving another process. The cost this buys is
// that a session's idle workers really do occupy their CPUs for its whole duration; callers
// wrap only a dependency chain, not a whole request, for that reason.

// sessionParticipants is how many goroutines a session may occupy: half the Ps.
//
// A session's idle workers spin rather than park, so it keeps one logical CPU busy per
// participant for its whole duration. Half is the measured plateau rather than a derived
// bound: on the Qwen2.5-0.5B Q4_0 single-stream decode benchmark (128 configured workers),
// sessions sized at half through seven eighths of the Ps were within noise of each other
// (40-44 tok/s), the spawn path measured 23.2-23.5, and a session that occupied every P
// collapsed to about 25 -- occupying all of them leaves the runtime's own goroutines no P to
// run on. More participants therefore buy nothing measurable here and cost spinning CPU.
//
// A Runner configured with fewer workers than this still gets exactly that many participants;
// the worker count stays the caller's fan-out bound.
//
// The numbers above are reproduced by running the decode benchmark with and without this
// package's session (the same command on the parent commit measures the spawn side):
//
//	go test -run '^$' -bench 'BenchmarkDecodeStepQuantized/quantized/workers=128/batch=1' \
//	  -benchtime=2s -count=3 ./internal/llama/   # MODEL=<a Qwen2.5-0.5B Q4_0 checkpoint>
func sessionParticipants() int {
	return max(runtime.GOMAXPROCS(0)/2, 1)
}

// RunSession runs fn with a session-scoped worker group, then stops the workers and returns.
//
// Inside fn, Parallel and split publish a stage to the workers instead of starting goroutines:
// the pieces run on participants that are already spinning, and Parallel returns only once
// every piece is done. slot is the piece's index, exactly as outside a session, so callers
// that lay out scratch by slot are unaffected.
//
// The session exists only for the duration of fn. fn must not be entered by two goroutines at
// once (see the file comment), must not call RunSession again (a nested call detaches and runs
// inline), and must not call Parallel from inside a Parallel callback.
//
// A nil Runner or a worker count of one runs fn directly, so a caller may wrap an optional
// parallel run without checking the runner.
func (r *Runner) RunSession(fn func()) {
	if fn == nil {
		return
	}
	workers := r.Workers()
	if workers <= 1 {
		fn()
		return
	}
	participants := min(workers, sessionParticipants())
	if participants <= 1 {
		fn()
		return
	}
	if r.sess != nil {
		// Documented as unsupported. Detaching the outer session rather than deadlocking is
		// the least surprising failure: the nested body's Parallel calls spawn as outside, and
		// the outer session is restored when it returns.
		outer := r.sess
		r.sess = nil
		defer func() { r.sess = outer }()
		fn()
		return
	}
	s := &session{workers: participants - 1}
	for range s.workers {
		go s.worker()
	}
	r.sess = s
	defer func() {
		// Clear the routing first: a panic from fn must not leave the Runner pointing at a
		// stopped session.
		r.sess = nil
		s.stop()
	}()
	fn()
}

// worker runs stages until the session stops.
func (s *session) worker() {
	var last uint64
	for {
		g := s.gen.Load()
		if g == last {
			continue
		}
		last = g
		if s.quit.Load() {
			s.exited.Add(1)
			return
		}
		// The caller stores cur before bumping gen, so a stage whose gen matches ours is
		// fully written. A mismatch means the caller already moved past this generation:
		// its pieces were claimed by the other participants, so skipping it is safe.
		if st := s.cur.Load(); st != nil && st.gen == g {
			s.runStage(st)
		}
	}
}

// runStage claims and runs chunks of st until there are none left.
//
// Chunks are claimed dynamically rather than assigned by participant index: a participant
// that was preempted or never saw the generation must not own a piece the caller waits for,
// and claiming keeps every piece run exactly once without the caller knowing which
// participants are running.
func (s *session) runStage(st *sessionStage) {
	for {
		c := int(st.next.Add(1)) - 1
		if c >= st.pieces {
			return
		}
		runPiece(st, c)
		st.done.Add(1)
	}
}

// runPiece executes chunk c of st. It is the exact chunking the spawn-based Parallel and split
// use, so slot and range semantics are unchanged.
func runPiece(st *sessionStage, c int) {
	lo := c * st.chunk
	hi := min(lo+st.chunk, st.n)
	if st.index != nil {
		for i := lo; i < hi; i++ {
			st.index(i, c)
		}
		return
	}
	st.span(lo, hi)
}

// dispatch publishes one stage and waits for every piece to finish. It is called from the
// session's caller, which participates in the work rather than only waiting.
func (s *session) dispatch(parts, n int, index func(i, slot int), span func(lo, hi int)) {
	if n <= 0 {
		return
	}
	// ceil division, the same as the spawn path: the first pieces take one extra index and the
	// last is shorter, and the count stops at n when parts exceeds the range.
	chunk := (n + parts - 1) / parts
	pieces := (n + chunk - 1) / chunk
	st := &sessionStage{
		index: index, span: span, gen: s.gen.Load() + 1,
		chunk: chunk, pieces: pieces, n: n,
	}
	s.cur.Store(st)
	s.gen.Add(1)
	for {
		c := int(st.next.Add(1)) - 1
		if c >= pieces {
			break
		}
		runPiece(st, c)
		st.done.Add(1)
	}
	for st.done.Load() < int64(pieces) {
	}
}

// stop tells the workers to exit and waits for them. It runs even when fn panicked, which is
// what keeps a failed session from leaking its workers.
func (s *session) stop() {
	s.quit.Store(true)
	s.gen.Add(1)
	for s.exited.Load() < int64(s.workers) {
	}
}

// sessionFor returns the session Parallel and split should publish to, or nil to spawn.
func (r *Runner) sessionFor() *session {
	if r == nil {
		return nil
	}
	return r.sess
}
