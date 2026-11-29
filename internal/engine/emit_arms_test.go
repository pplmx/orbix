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

// TestEmitDeliversOnceTheBufferDrains covers the arm between the two that TestEmitTakesThe
// CancelArmBeforeTheDeadline exercises -- the one `just mutate` reports as surviving.
//
// emit's bounded wait has three exits: a cancel, the grace deadline, and the send succeeding
// once the reader catches up. The first two were tested; the third was not. Flipping its
// `return true` to `return false` left the whole engine suite green, because every existing
// case is at a fixed end of the range: a reader that keeps up never fills the buffer (so the
// wait is never entered), and a reader that never reads never drains it (so the deadline is
// the only exit). The middle -- full now, room shortly -- is the one the grace exists for, and
// nothing constructed it.
//
// Under synctest that middle is exact rather than racy: a sender durably blocked in the select
// and a receiver that runs one step later are deterministic, and time only advances when every
// goroutine is blocked, so the send wins against the timer instead of competing with it.
func TestEmitDeliversOnceTheBufferDrains(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := &sequence{req: Request{Cancel: make(chan struct{})}, events: make(chan Event, 1)}
		s.events <- Event{} // full: the first send attempt cannot succeed

		const tokens = 3
		var got []Event
		reader := make(chan struct{})
		go func() {
			defer close(reader)
			for range tokens {
				got = append(got, <-s.events)
			}
		}()

		// Enough sends to overflow the buffer by one: the third blocks and waits.
		for i := range tokens {
			if !s.emit(Event{Token: int32(i + 1)}) {
				t.Fatalf("emit(%d) reported failure before the grace expired; the reader drains "+
					"the buffer, so the wait has to succeed", i+1)
			}
		}
		<-reader

		if s.abandoned {
			t.Error("the sequence was marked abandoned, so the send took the deadline arm " +
				"even though the buffer drained within the grace")
		}
		if want := tokens; len(got) != want {
			t.Fatalf("read %d events, want %d", len(got), want)
		}
		// The first event was planted as the full-buffer occupant, so everything after it is
		// what emit delivered, in order.
		for i, ev := range got[1:] {
			if ev.Token != int32(i+1) {
				t.Errorf("event %d carries Token %d, want %d: the delivered events are out of "+
					"order", i, ev.Token, i+1)
			}
		}
	})
}

// TestEmitDeliversWithoutACancelOnceTheBufferDrains covers the same arm on the other branch.
//
// emit has two bounded waits -- one when the request carries a cancel channel and one when it
// does not -- and each has a success exit. The cancel-less one is the common case: a caller
// reading its stream normally. Flipping its `return true` to `return false` also left the
// suite green, for the same reason: no test put a full buffer in front of a reader that then
// caught up.
//
// A request with no cancel channel cannot be abandoned by leaving, so this arm is the only way
// a slow-but-alive caller is ever served after the buffer fills. Getting it wrong would turn
// every burst into a truncated stream.
func TestEmitDeliversWithoutACancelOnceTheBufferDrains(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := &sequence{req: Request{}, events: make(chan Event, 1)}
		s.events <- Event{} // full, and there is no cancel channel to exit through

		const tokens = 3
		var got []Event
		reader := make(chan struct{})
		go func() {
			defer close(reader)
			for range tokens {
				got = append(got, <-s.events)
			}
		}()

		for i := range tokens {
			if !s.emit(Event{Token: int32(i + 1)}) {
				t.Fatalf("emit(%d) failed although the only exit available was the send and the "+
					"reader drains the buffer", i+1)
			}
		}
		<-reader

		if s.abandoned {
			t.Error("the sequence was marked abandoned after a delivery that succeeded")
		}
		if want := tokens; len(got) != want {
			t.Fatalf("read %d events, want %d", len(got), want)
		}
	})
}

// TestEmitRefusesEverythingAfterAbandonment covers emit's first guard.
//
// Once a sequence is abandoned its terminal event has already been handed to finish, so any
// later token would arrive after the stream ended -- and worse, emit's return value is what
// pump's caller reads as "this sequence is still alive". Flipping the guard's `return false`
// to `return true` left the whole engine suite green: no case emitted twice into an abandoned
// sequence, only once.
//
// The state is built directly rather than reached through a full pump run, for the reason
// TestEmitTakesTheCancelArmBeforeTheDeadline gives: the guard is about what emit does with the
// flag, and a real abandonment would bring its own timing along.
func TestEmitRefusesEverythingAfterAbandonment(t *testing.T) {
	s := &sequence{req: Request{}, events: make(chan Event, 4)}
	s.abandoned = true

	// An empty buffer, so a version without the guard would report delivery and put the event
	// in the channel rather than reaching any bounded wait.
	if s.emit(Event{Token: 1}) {
		t.Error("emit accepted an event after the sequence was abandoned, so a token would " +
			"reach a stream whose terminal event has already been sent")
	}
	select {
	case ev := <-s.events:
		t.Errorf("emit delivered %+v into the channel despite the abandonment", ev)
	default:
	}
}
