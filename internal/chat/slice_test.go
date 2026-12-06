package chat

import "testing"

// TestClampIndexSitsOnItsBounds pins the two clamps in clampIndex, which no test reached
// directly.
//
// clampIndex implements Python's slice.indices for one bound: a negative bound counts from the
// end, and the clamp that follows depends on the direction of travel. `just mutate-cmp
// internal/chat/eval.go internal/chat` reported `max(-1, min(i, n-1))` surviving -- replacing -1
// with 0 left every test green, because no template in the corpus asks for a reverse slice that
// starts before the beginning.
//
// The two directions disagree on exactly one value, and that is what makes -1 load-bearing. A
// forward walk may not go below 0, because index 0 is the first element. A backward walk may not
// go above n-1, but its lower bound is -1 rather than 0: -1 is "past the beginning", the value a
// backward range stops before, and clamping it to 0 would make `[::-1]` over a run that starts
// earlier than the view include one element too many.
func TestClampIndexSitsOnItsBounds(t *testing.T) {
	cases := []struct {
		name string
		i, n int
		step int
		want int
		why  string
	}{
		// Negative bounds count from the end before the clamp.
		{"-1 forward is the last index", -1, 3, 1, 2, "-1 counts from the end"},
		{"-1 backward is the last index", -1, 3, -1, 2, "the count-from-end rule is direction-free"},

		// The forward lower clamp: below the start is 0, the first element.
		{"far negative forward", -5, 3, 1, 0, "a forward walk starts at 0 at the earliest"},
		// The backward lower clamp: below the start is -1, not 0. This is the case the -1 exists
		// for, and the one no template in the corpus produced.
		{"far negative backward", -5, 3, -1, -1, "a backward walk stops before index 0, which is -1"},

		// The upper clamp, which also differs by direction.
		{"at n forward", 3, 3, 1, 3, "a forward end may equal n, meaning one past the last"},
		{"at n backward", 3, 3, -1, 2, "a backward start may not exceed the last index"},
		{"past n forward", 99, 3, 1, 3, "clamped to n"},
		{"past n backward", 99, 3, -1, 2, "clamped to n-1"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := clampIndex(c.i, c.n, c.step); got != c.want {
				t.Errorf("clampIndex(%d, %d, %d) = %d, want %d: %s",
					c.i, c.n, c.step, got, c.want, c.why)
			}
		})
	}
}

// TestElementsAtStopsAtTheDepthBound pins what a value nested past maxValueDepth counts as.
//
// The guard returns 1 rather than recursing, so a structure deeper than the bound contributes a
// fixed amount and the walk terminates. `just mutate-cmp internal/chat/eval.go internal/chat`
// reported `depth > maxValueDepth` surviving, and the reason is worth stating rather than chasing:
// at depth == maxValueDepth the walk still recurses once and its child immediately hits the bound,
// so both spellings of the comparison produce the same count one level later. The flip is
// equivalent, not a gap.
//
// What is pinned is the property a caller depends on: a deeply nested value terminates and reports
// a bounded count rather than exhausting the stack.
func TestElementsAtStopsAtTheDepthBound(t *testing.T) {
	nest := func(depth int) value {
		v := value{text: "x"}
		for range depth {
			v = value{list: []value{v}}
		}
		return v
	}

	// Just inside the bound: the walk counts the nesting it can see.
	inside := nest(maxValueDepth).elements()
	// Past the bound: the count stops growing, which is what makes the recursion safe.
	beyond := nest(maxValueDepth + 50).elements()
	if beyond != inside {
		t.Errorf("a value nested %d deep counts %d elements and one nested %d deep counts %d; "+
			"past maxValueDepth (%d) the count must stop growing",
			maxValueDepth+50, beyond, maxValueDepth, inside, maxValueDepth)
	}

	// And the guard fires rather than recursing, which is the part that keeps the stack shallow.
	// A value nested far past the bound would overflow it if the walk followed the whole chain.
	if got := nest(maxValueDepth * 100).elements(); got != inside {
		t.Errorf("a value nested %d deep counted %d, want the same %d as the bound: the guard "+
			"is what stops the walk", maxValueDepth*100, got, inside)
	}
}
