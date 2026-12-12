package kernel

import (
	"runtime"
	"testing"
)

// These benchmarks price the two scheduling paths a Runner has: the spawn-based Parallel/split
// used everywhere by default, and the session-scoped stage dispatch RunSession installs.
// dispatch_bench_test.go has the spawn side; this file has the session side and the session's
// own start/stop cost, which a decode loop pays once per token.
//
//	go test -run '^$' -bench 'BenchmarkSession' -benchtime=2s -count=3 ./internal/kernel/

// BenchmarkSessionDispatch measures one empty Parallel call published to a running session. The
// session is entered once per benchmark, so the figure is the barrier alone: publish a stage,
// claim and run the pieces, join.
func BenchmarkSessionDispatch(b *testing.B) {
	for _, parts := range []int{2, 8, 16, 128} {
		b.Run("parts="+itoa(parts), func(b *testing.B) {
			r := NewRunner(parts)
			r.RunSession(func() {
				for b.Loop() {
					r.Parallel(parts, emptyIndexFn)
				}
			})
		})
	}
}

// BenchmarkSessionStartStop measures entering and leaving a session with an empty body: start
// the session's workers, let them observe the quit generation and exit, and join them. A
// DecodeStep that wraps its pass in a session pays this once per token.
func BenchmarkSessionStartStop(b *testing.B) {
	r := NewRunner(runtime.GOMAXPROCS(0))
	for b.Loop() {
		r.RunSession(func() {})
	}
}
