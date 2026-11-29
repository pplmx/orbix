package engine

import (
	"testing"
	"testing/synctest"
	"time"
)

// TestEmitTakesTheCancelArmBeforeTheDeadline covers the branch emit's own comment says has no
// test, and it does so without racing a scheduler -- which was the reason it had none.
//
// The comment records four attempts at a real-time test: at 200ms and 500ms the buffer never
// fills, at 3s the grace deadline fires first, and at 1s the select is entered but the deadline
// still wins, because a cancel closed between two sends is only seen by the next one. The
// conclusion there is right for wall-clock time: making the two coincide means racing the
// scheduler, and a test that sometimes covers a branch is worse than one that says it does not.
//
// Go 1.27's testing/synctest removes the race instead of winning it. Inside a bubble time only
// advances when every goroutine in it is durably blocked, so the two arms stop competing: with
// the cancel already closed, emit's select has a ready case immediately and the timer never
// gets a chance to expire. The fake clock then says so -- elapsed 0 for the cancel arm and
// exactly abandonGrace for the deadline arm -- which is the part a real-time test could never
// assert, because both arms return the same (false, abandoned=true).
//
// Both arms are checked against each other here on purpose. Either alone proves little: an
// emit that returned false early for some unrelated reason would satisfy the cancel case, and
// the deadline case would pass even if the cancel case were unreachable. Together they show
// the two exits are distinguishable and that each takes its own path.
func TestEmitTakesTheCancelArmBeforeTheDeadline(t *testing.T) {
	fullBuffer := func(cancel chan struct{}) *sequence {
		// Capacity one, already holding an event: emit's non-blocking send cannot succeed, so
		// it reaches the bounded wait. This is a hand-built state rather than a full pump run
		// because the point is the select, not the batching that leads to it.
		s := &sequence{req: Request{Cancel: cancel}, events: make(chan Event, 1)}
		s.events <- Event{}
		return s
	}

	t.Run("a closed cancel returns without waiting", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			cancel := make(chan struct{})
			s := fullBuffer(cancel)
			close(cancel)

			start := time.Now()
			if got := s.emit(Event{Token: 1}); got {
				t.Fatal("emit reported delivery into a full buffer")
			}
			if !s.abandoned {
				t.Error("emit gave up but did not mark the sequence abandoned, so Pump would " +
					"keep trying to advance it")
			}
			// Any elapsed time here means the select chose the timer over the ready cancel,
			// which is the failure the comment above says cannot be tested for.
			if elapsed := time.Since(start); elapsed != 0 {
				t.Errorf("emit waited %v before taking the cancel arm; with the cancel already "+
					"closed the select has a ready case and must not reach the timer", elapsed)
			}
		})
	})

	t.Run("an open cancel waits exactly the grace", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			// Never closed: this is the caller that keeps its connection open while reading
			// nothing, the case the deadline exists for.
			s := fullBuffer(make(chan struct{}))

			start := time.Now()
			if got := s.emit(Event{Token: 1}); got {
				t.Fatal("emit reported delivery into a full buffer")
			}
			if !s.abandoned {
				t.Error("the deadline fired but the sequence was not marked abandoned")
			}
			if elapsed := time.Since(start); elapsed != abandonGrace {
				t.Errorf("emit waited %v, want exactly %v: the deadline is the only exit when "+
					"the caller never cancels, so a different duration means another arm ran",
					elapsed, abandonGrace)
			}
		})
	})
}
