package kernel

import (
	"math/rand"
	"runtime"
	"sync"
	"testing"
)

// A session changes how a dispatch is scheduled, never what it computes. These tests pin the
// scheduling contract RunSession adds -- every index once, slots still the piece index, the
// workers always stopped -- and compare the kernels against the spawn path bit for bit.
//
// The package's leakcheck TestMain is what proves a session's workers are stopped: a session
// that forgot to join its workers would leave goroutines blocked on a primitive nothing can
// reach and fail the suite, not just one test.

// TestRunSessionDispatchesEveryIndexOnce runs several Parallel stages inside one session.
func TestRunSessionDispatchesEveryIndexOnce(t *testing.T) {
	for _, workers := range []int{2, 3, 8} {
		t.Run("workers="+itoa(workers), func(t *testing.T) {
			r := NewRunner(workers)
			r.RunSession(func() {
				for _, count := range []int{1, 2, 3, 7, 16, 33} {
					visits := make([]int, count)
					slots := make([]int, count)
					r.Parallel(count, func(i, slot int) {
						visits[i]++
						slots[i] = slot
					})
					for i := range count {
						if visits[i] != 1 {
							t.Fatalf("count=%d: index %d visited %d times, want 1", count, i, visits[i])
						}
						if slots[i] < 0 || slots[i] >= min(workers, count) {
							t.Fatalf("count=%d: index %d got slot %d, want [0,%d)",
								count, i, slots[i], min(workers, count))
						}
					}
					// Slots are the piece index, so they are monotone in i and each slot owns a
					// contiguous range: a caller laying out scratch by slot depends on both.
					for i := 1; i < count; i++ {
						if slots[i] < slots[i-1] {
							t.Fatalf("count=%d: slots are not monotone at index %d: %v",
								count, i, slots[i-1:i+1])
						}
					}
				}
			})
		})
	}
}

// TestRunSessionSplitCoversRangeOnce is the split-shaped stage: fn takes a range instead of an
// index, and the range must be covered exactly once with no empty or out-of-range piece.
func TestRunSessionSplitCoversRangeOnce(t *testing.T) {
	r := NewRunner(8)
	r.RunSession(func() {
		type span struct{ lo, hi int }
		for _, parts := range []int{2, 3, 4, 8, 16} {
			for _, n := range []int{1, 2, 3, 7, 16, 17, 64, 129} {
				var spans []span
				var mu sync.Mutex
				if err := r.split(parts, n, func(lo, hi int) {
					mu.Lock()
					spans = append(spans, span{lo, hi})
					mu.Unlock()
				}); err != nil {
					t.Fatalf("split(parts=%d, n=%d): %v", parts, n, err)
				}
				covered := make([]int, n)
				for _, s := range spans {
					if s.lo < 0 || s.hi > n || s.lo >= s.hi {
						t.Fatalf("split(parts=%d, n=%d): piece [%d,%d) is empty or out of range",
							parts, n, s.lo, s.hi)
					}
					for i := s.lo; i < s.hi; i++ {
						covered[i]++
					}
				}
				for i, c := range covered {
					if c != 1 {
						t.Fatalf("split(parts=%d, n=%d): index %d covered %d times, want 1",
							parts, n, i, c)
					}
				}
				if len(spans) > parts {
					t.Fatalf("split(parts=%d, n=%d) ran %d pieces, want at most %d",
						parts, n, len(spans), parts)
				}
			}
		}
	})
}

// TestRunSessionKernelsAreBitIdentical compares a kernel split inside a session against the
// serial kernel. The session's dynamic claiming can hand a piece to a different participant
// than the spawn path would, and this is the assertion that no value moves with it.
func TestRunSessionKernelsAreBitIdentical(t *testing.T) {
	rnd := rand.New(rand.NewSource(31))
	const n, k = 4096, 320
	a := randSlice(rnd, n*k)
	v := randSlice(rnd, k)
	want := make([]float32, n)
	if err := MatVec(want, a, v, n, k); err != nil {
		t.Fatalf("serial MatVec: %v", err)
	}
	got := make([]float32, n)
	// A Runner is not safe across goroutines, so the session must be entered on the same
	// runner the kernels use.
	r := NewRunner(4)
	r.RunSession(func() {
		if err := r.MatVec(got, a, v, n, k); err != nil {
			t.Fatalf("MatVec in session: %v", err)
		}
	})
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("dst[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

// TestRunSessionWiderPartsThanParticipants drives the dynamic claim with more pieces than
// participants, which happens when a Runner is configured with more workers than a session
// allows: the session sizes itself to half of GOMAXPROCS and each participant claims several
// pieces.
func TestRunSessionWiderPartsThanParticipants(t *testing.T) {
	parts := 2 * runtime.GOMAXPROCS(0)
	r := NewRunner(parts)
	visits := make([]int, parts)
	slots := make([]int, parts)
	r.RunSession(func() {
		r.Parallel(parts, func(i, slot int) {
			visits[i]++
			slots[i] = slot
		})
	})
	used := make(map[int]bool, parts)
	for i := range parts {
		if visits[i] != 1 {
			t.Errorf("index %d visited %d times, want 1", i, visits[i])
		}
		if slots[i] < 0 || slots[i] >= parts {
			t.Errorf("index %d got slot %d, want [0,%d)", i, slots[i], parts)
		}
		used[slots[i]] = true
	}
	if len(used) != parts {
		t.Errorf("%d distinct slots for %d pieces, want %d", len(used), parts, parts)
	}
}

// TestRunSessionSerialRunnerRunsInline checks the paths that must not start a session: a nil
// Runner and a one-worker Runner both mean serial, and fn has to run on the calling goroutine
// without installing state.
func TestRunSessionSerialRunnerRunsInline(t *testing.T) {
	var ran int
	var nilRunner *Runner
	nilRunner.RunSession(func() { ran++ })
	if ran != 1 {
		t.Errorf("nil Runner: fn ran %d times, want 1", ran)
	}
	r := NewRunner(1)
	r.RunSession(func() {
		ran++
		if r.sess != nil {
			t.Error("a one-worker RunSession installed a session")
		}
	})
	if ran != 2 {
		t.Errorf("one-worker Runner: fn ran %d times in total, want 2", ran)
	}
}

// TestRunSessionPanicStopsWorkers is the lifecycle contract for a body that panics: the
// deferred stop must run, the session state must be cleared, and the Runner must still work.
func TestRunSessionPanicStopsWorkers(t *testing.T) {
	r := NewRunner(4)
	func() {
		defer func() {
			if recover() == nil {
				t.Error("the panic from fn did not propagate")
			}
		}()
		r.RunSession(func() { panic("session body") })
	}()
	if r.sess != nil {
		t.Fatalf("RunSession left the Runner pointing at a session after a panic")
	}
	visits := make([]int, 8)
	r.RunSession(func() {
		r.Parallel(8, func(i, slot int) { visits[i]++ })
	})
	for i, n := range visits {
		if n != 1 {
			t.Fatalf("after the panic, index %d visited %d times, want 1", i, n)
		}
	}
}

// TestRunSessionNestedDetaches checks the documented fallback: a nested RunSession runs its
// body with the outer session detached, so its Parallel calls spawn instead of publishing to
// an outer stage the caller is waiting on.
func TestRunSessionNestedDetaches(t *testing.T) {
	r := NewRunner(4)
	var inner [16]int
	var outer [16]int
	r.RunSession(func() {
		r.Parallel(16, func(i, slot int) { outer[i]++ })
		r.RunSession(func() {
			r.Parallel(16, func(i, slot int) { inner[i]++ })
		})
		r.Parallel(16, func(i, slot int) { outer[i]++ })
	})
	for i := range 16 {
		if outer[i] != 2 {
			t.Errorf("outer index %d ran %d times, want 2", i, outer[i])
		}
		if inner[i] != 1 {
			t.Errorf("nested index %d ran %d times, want 1", i, inner[i])
		}
	}
}

// TestRunSessionRepeatedStartsAndStops runs many short sessions, which is what a decode loop
// does: every token starts and stops the workers. A worker that missed the quit generation
// would accumulate, and the package's leak check reports it after the suite.
func TestRunSessionRepeatedStartsAndStops(t *testing.T) {
	r := NewRunner(4)
	for range 50 {
		var visits [8]int
		r.RunSession(func() {
			r.Parallel(8, func(i, slot int) { visits[i]++ })
		})
		for i, n := range visits {
			if n != 1 {
				t.Fatalf("index %d visited %d times, want 1", i, n)
			}
		}
	}
}

// TestRunSessionConcurrentSessions runs several sessions at once on separate Runners, which
// is what the test suite itself does when models are loaded in parallel. Each session has its
// own state; oversubscription may make them slow, but it must not deadlock or mix results.
func TestRunSessionConcurrentSessions(t *testing.T) {
	const calls = 4
	got := make([][]int, calls)
	var wg sync.WaitGroup
	for c := range calls {
		got[c] = make([]int, 16)
		wg.Go(func() {
			r := NewRunner(4)
			r.RunSession(func() {
				r.Parallel(16, func(i, slot int) { got[c][i] = c*100 + i })
			})
		})
	}
	wg.Wait()
	for c := range calls {
		for i := range 16 {
			if got[c][i] != c*100+i {
				t.Fatalf("session %d: index %d = %d, want %d", c, i, got[c][i], c*100+i)
			}
		}
	}
}
