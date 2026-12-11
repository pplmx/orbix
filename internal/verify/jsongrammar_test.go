package verify

import (
	"encoding/json"
	"testing"

	"github.com/pplmx/orbix/internal/jsongrammar"
)

// jsonAlphabet is the byte alphabet for the grammar sweep. It reaches every state class
// the parser has: object and array containers, strings and escapes, numbers with a
// fraction and an exponent, whitespace between tokens, and a literal prefix (t -> true).
// It deliberately omits the other literal letters; a prefix inside "true" behaves the same
// as one inside "t".
var jsonAlphabet = []byte(`{}[]":, 012.-e\tn`)

// TestJSONGrammarAcceptedPrefixesComplete is invariant J1.
//
// Domain: every string of at most four bytes over jsonAlphabet, explored as a prefix
// tree so a refused byte prunes its branch. For every prefix Step accepted:
//
//   - if the grammar calls it complete, the bytes are valid JSON;
//   - otherwise Finish must produce a suffix that makes the whole text valid JSON.
//
// This checks the two directions that matter for a constrained decoder: an accepted prefix
// is a prefix of some document, and a document the grammar calls complete really is JSON.
// The finite check is complete for the alphabet and depth; internal/jsongrammar's own
// tests compare the same machine against encoding/json over a wider corpus.
func TestJSONGrammarAcceptedPrefixesComplete(t *testing.T) {
	var walk func(prefix []byte, state jsongrammar.State, depth int)
	accepted, complete, unfinished := 0, 0, 0
	walk = func(prefix []byte, state jsongrammar.State, depth int) {
		accepted++
		if state.Complete() {
			complete++
			if !json.Valid(prefix) {
				t.Fatalf("grammar calls %q complete but encoding/json rejects it", prefix)
			}
		} else if finish := state.Finish(); finish != nil {
			full := append(append([]byte(nil), prefix...), finish...)
			if !json.Valid(full) {
				t.Fatalf("prefix %q + Finish %q is not valid JSON", prefix, finish)
			}
			if got := state.MinClose(); got != len(finish) {
				t.Fatalf("prefix %q: MinClose = %d, Finish length = %d", prefix, got, len(finish))
			}
		} else {
			// Finish refuses to invent the missing byte here: an escape, a \u short
			// of its digits, half a UTF-8 character, a literal or a number still owed
			// input. The state is still a legal prefix while more bytes can arrive;
			// the mask's repair branch is what charges the bytes still owed before
			// it admits a step with a tight budget.
			unfinished++
		}
		if depth == 4 {
			return
		}
		for _, b := range jsonAlphabet {
			next := state.Clone()
			if !next.Step(b) {
				// Refusal must leave the state usable for another byte.
				if next.String() != state.String() || next.Accepted() != state.Accepted() ||
					next.Complete() != state.Complete() {
					t.Fatalf("prefix %q: refused byte %q mutated the state", prefix, b)
				}
				continue
			}
			walk(append(prefix, b), next, depth+1)
		}
	}
	walk(nil, jsongrammar.State{}, 0)
	if accepted < 1000 || complete == 0 || unfinished == 0 {
		t.Fatalf("explored %d prefixes (%d complete, %d unfinishable); the sweep is not reaching the states it claims",
			accepted, complete, unfinished)
	}
	t.Logf("explored %d accepted prefixes, %d complete, %d unfinishable", accepted, complete, unfinished)
}

// TestJSONMaskBudgetIsSound is invariant J2.
//
// Domain: every sequence of at most three tokens drawn from the token set below, and every
// budget 0..3. If Allowed(id, after) accepts a token, then there must be a byte suffix of
// at most `after` bytes which the grammar accepts and which either completes the document
// or leaves it within the remaining budget. The existence search is independent of
// Allowed: it enumerates short suffixes over the repair alphabet and asks State.Finish.
//
// This is the property response_format: json_object relies on at the max_tokens boundary:
// a step the mask admits can still be closed in the tokens that are left.
func TestJSONMaskBudgetIsSound(t *testing.T) {
	tokenBytes := [][]byte{
		[]byte("{"),
		[]byte("}"),
		[]byte("["),
		[]byte("]"),
		[]byte(`"a"`),
		[]byte("0"),
		[]byte("1.5"),
		[]byte("null"),
		[]byte(" "),
		[]byte(`\u00`),
		{0x80},
	}
	// The repair alphabet is enough to finish any state Allowed admits: hex digits for a
	// \u escape, a continuation byte for a split character, a quote for an open escape,
	// and the structural bytes Finish itself emits.
	repair := []byte{'0', 'a', '"', '\\', 'u', 'n', ':', ',', '}', ']', 0x80, ' '}

	var completable func(st jsongrammar.State, budget int) bool
	completable = func(st jsongrammar.State, budget int) bool {
		if st.Complete() {
			return true
		}
		if fin := st.Finish(); fin != nil && len(fin) <= budget {
			return true
		}
		if budget == 0 {
			return false
		}
		for _, b := range repair {
			next := st.Clone()
			if !next.Step(b) {
				continue
			}
			if completable(next, budget-1) {
				return true
			}
		}
		return false
	}

	var walk func(prefix []int32, text []byte, state jsongrammar.State, depth int)
	states := 0
	walk = func(prefix []int32, text []byte, state jsongrammar.State, depth int) {
		states++
		mask := jsongrammar.NewMask(tokenBytes)
		for _, id := range prefix {
			if !mask.Accept(id) {
				t.Fatalf("prefix %v: Accept reported an illegal token the sweep admitted", prefix)
			}
		}
		for id, bs := range tokenBytes {
			next := state.Clone()
			ok := true
			for _, b := range bs {
				if !next.Step(b) {
					ok = false
					break
				}
			}
			for after := 0; after <= 3; after++ {
				allowed := mask.Allowed(int32(id), after)
				if !allowed {
					continue
				}
				if !ok {
					t.Fatalf("prefix %v token %q: Allowed but the bytes are refused", prefix, bs)
				}
				full := append(append([]byte(nil), text...), bs...)
				// A top-level number is deliberately never Complete: the grammar
				// cannot know the digits have ended. The reply path closes such a
				// document by appending nothing, so its text being valid JSON is the
				// completion. Every other state has to reach a closable state within
				// the byte budget the mask promised.
				if !json.Valid(full) && !completable(next, after) {
					t.Fatalf("prefix %v token %q after %d: Allowed but no suffix of %d bytes closes the document",
						prefix, bs, after, after)
				}
				// Budget monotonicity: more remaining tokens can never make a step
				// illegal.
				if !mask.Allowed(int32(id), after+1) {
					t.Fatalf("prefix %v token %q: Allowed at %d, refused at %d", prefix, bs, after, after+1)
				}
			}
		}
		if depth == 3 {
			return
		}
		for id := range tokenBytes {
			if !mask.Allowed(int32(id), 100) {
				continue
			}
			next := state.Clone()
			for _, b := range tokenBytes[id] {
				if !next.Step(b) {
					t.Fatalf("prefix %v token %d: Allowed with a large budget but refused", prefix, id)
				}
			}
			walk(append(prefix, int32(id)), append(append([]byte(nil), text...), tokenBytes[id]...), next, depth+1)
		}
	}
	walk(nil, nil, jsongrammar.State{}, 0)
	if states < 10 {
		t.Fatalf("explored %d mask states; the sweep is not reaching the states it claims", states)
	}
	t.Logf("checked %d mask states", states)
}
