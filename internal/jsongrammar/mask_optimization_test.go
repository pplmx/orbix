package jsongrammar

import (
	"encoding/json"
	"math"
	"math/rand"
	"reflect"
	"strconv"
	"testing"
)

// This file is the differential check for the mask's optimisation.
//
// mask.go used to answer Allowed by cloning the parser's state per token, replaying the token's
// bytes, and asking MinClose -- which builds the suffix and therefore allocates -- how long the
// ending is. It now walks a precomputed byte trie and compares a closed-form count. Faster is
// only worth anything if it is the same answer, and the answer is not a single boolean: it is
// which of 152k logits became negative infinity and how many were left alone.
//
// The reference below is the old algorithm, kept verbatim. It is slow and it allocates, which is
// the point: it is obviously the same code that shipped, so a disagreement is a change in
// behaviour rather than a disagreement between two optimisations. It stays in the test package
// because production has no caller for it; deleting it would turn "the new mask agrees with the
// old one" into "the new mask agrees with a table someone wrote", which is the failure mode the
// package's own doc.go warns about.

// referenceAllowed is the pre-optimisation Allowed: clone, replay, measure.
func referenceAllowed(base State, vocab [][]byte, id int32, after int) bool {
	if id < 0 || int(id) >= len(vocab) || after < 0 {
		return false
	}
	bs := vocab[id]
	if len(bs) == 0 {
		// A token that emits nothing would let a reply spin without the grammar advancing.
		return false
	}
	next := base.Clone()
	for _, b := range bs {
		if !next.Step(b) {
			return false
		}
	}
	if n := next.MinClose(); n >= 0 {
		return n <= after
	}
	owed := next.need + next.hexLeft
	if next.esc {
		owed++
	}
	if owed == 0 {
		return after >= 1
	}
	repaired := next.Clone()
	for range next.hexLeft {
		if !repaired.Step('0') {
			return false
		}
	}
	for range next.need {
		if !repaired.Step(0x80) {
			return false
		}
	}
	if next.esc && !repaired.Step('"') {
		return false
	}
	return after >= owed+repaired.MinClose()
}

// referenceApply is the pre-optimisation Apply loop: the same row contract, the same count.
func referenceApply(base State, vocab [][]byte, logits []float32, remaining int) int {
	n := min(len(logits), len(vocab))
	allowed := 0
	for id := range n {
		if referenceAllowed(base, vocab, int32(id), remaining-1) {
			allowed++
		} else {
			logits[id] = negInf
		}
	}
	for id := n; id < len(logits); id++ {
		logits[id] = negInf
	}
	return allowed
}

// optimisationAlphabet is chosen to reach the states a real vocabulary cannot avoid and a curated
// table tends to miss: every structural byte, the letters of the literals, the escape and its
// \u digits, control bytes that are refused inside a string, and the UTF-8 boundary bytes -- C0
// and C1 (overlong starts the grammar lets through), E0/E4 (three-byte starts), F0/F4 (valid
// four-byte starts) and F5/F7 (four-byte starts whose repair is a rune past U+10FFFF, the one
// repair that cannot succeed).
var optimisationAlphabet = []byte("{}[]\",:0123456789.-+eEtrunfals\\/abcXYZ \t\r\n" +
	"\x00\x01\x08\x0b\x0c\x1f\x7f\x80\x8a\x9f\xbf\xc0\xc1\xe0\xe4\xf0\xf4\xf5\xf7")

// optimisationVocab builds a deterministic vocabulary over optimisationAlphabet, including empty
// pieces, duplicate spellings, and the fixed pieces a JSON grammar has to make a decision about.
func optimisationVocab(seed int64, size int) [][]byte {
	rng := rand.New(rand.NewSource(seed))
	vocab := make([][]byte, size)
	for id := range vocab {
		if rng.Intn(23) == 0 {
			vocab[id] = nil // a control token contributes no bytes and can never be allowed
			continue
		}
		n := 1 + rng.Intn(6)
		bs := make([]byte, n)
		for i := range bs {
			bs[i] = optimisationAlphabet[rng.Intn(len(optimisationAlphabet))]
		}
		vocab[id] = bs
	}
	fixed := [][]byte{
		[]byte("{"), []byte("}"), []byte("["), []byte("]"), []byte(","), []byte(":"),
		[]byte(`"`), []byte("null"), []byte("true"), []byte("false"),
		[]byte("0"), []byte("-"), []byte("1.5e3"), []byte("1e"), []byte("1."),
		[]byte(`\`), []byte(`\u`), []byte(`\"`), []byte("\"\xF5"), []byte("\"\xF7"),
		[]byte("\xE4"), []byte("\xC3\xA9"), []byte(`{"`), []byte(`":`), []byte(`,"`),
	}
	copy(vocab, fixed)
	// Duplicate a handful of spellings under different ids: the trie has to treat them as one
	// prefix and report every id that spells it.
	for k := 0; k < 4; k++ {
		src := rng.Intn(size)
		vocab[rng.Intn(size)] = append([]byte(nil), vocab[src]...)
	}
	return vocab
}

// optimisationPrefixes are parser positions the differential check starts from: a fresh document,
// a value position inside nested containers, inside a string, mid-escape, mid-\u, a split rune,
// an unterminated top-level number, and the two 0xF5/0xF7 starts whose repair cannot succeed.
var optimisationPrefixes = []string{
	"", "{", `{"`, `{"a`, `{"a"`, `{"a":`, `{"a":1`, `{"a":1}`, `{"a":[`, `{"a": [1, 2, `,
	`[`, `[1,`, `[[1`, `1`, `-`, `1.`, `1e`, `1e+`, "true", "null", `"`, `"ab`, `"\`,
	`"\u`, `"\u00`, "\"\xF5", "\"\xF7", "\"\xE4", "\xE4", `"a"`, `{"a":"x","`, `{"a":{"b":`,
}

// optimisationStates returns the curated positions that this grammar accepts, plus positions
// reached by walking a random reply: the walk states carry the byte sequences a curated list
// cannot enumerate, and the curated ones pin the shapes a random walk reaches rarely.
func optimisationStates(t *testing.T, vocab [][]byte) []State {
	t.Helper()
	var states []State
	for _, prefix := range optimisationPrefixes {
		var st State
		ok := true
		for i := range len(prefix) {
			if !st.Step(prefix[i]) {
				ok = false
				break
			}
		}
		if ok {
			states = append(states, st)
		}
	}
	rng := rand.New(rand.NewSource(0xC0FFEE))
	for trial := range 5 {
		var st State
		for step := range 12 {
			states = append(states, st)
			var allowed []int32
			for id := range vocab {
				if referenceAllowed(st, vocab, int32(id), 8) {
					allowed = append(allowed, int32(id))
				}
			}
			if len(allowed) == 0 {
				break
			}
			id := allowed[rng.Intn(len(allowed))]
			for _, b := range vocab[id] {
				if !st.Step(b) {
					t.Fatalf("trial %d step %d: the reference allowed id %d and then its byte %q "+
						"was refused", trial, step, id, b)
				}
			}
		}
	}
	return states
}

// checkRow compares the mask's rewrite of a logits row against the reference's.
func checkRow(t *testing.T, label string, base State, vocab [][]byte, row []float32, remaining int) {
	t.Helper()
	n := min(len(row), len(vocab))
	start := make([]float32, len(row))
	for i := range start {
		// Distinct finite values, so "left alone" is distinguishable from "rewritten" and two
		// allowed entries cannot compare equal by accident.
		start[i] = float32(i)*0.25 + 0.5
	}
	want := append([]float32(nil), start...)
	wantCount := referenceApply(base, vocab, want, remaining)

	m := NewMask(vocab)
	m.state = base
	got := append([]float32(nil), start...)
	gotCount := m.Apply(got, remaining)

	if gotCount != wantCount {
		t.Fatalf("%s: Apply returned %d allowed, reference returned %d", label, gotCount, wantCount)
	}
	for i := range row {
		wantMasked := i >= n || math.IsInf(float64(want[i]), -1)
		gotMasked := math.IsInf(float64(got[i]), -1)
		if wantMasked != gotMasked {
			t.Fatalf("%s: logit %d masked=%v, reference masked=%v", label, i, gotMasked, wantMasked)
		}
		if !wantMasked && got[i] != want[i] {
			t.Fatalf("%s: allowed logit %d = %v, want the original %v", label, i, got[i], want[i])
		}
	}
	if !reflect.DeepEqual(m.state, base) {
		t.Fatalf("%s: Apply changed the mask's position", label)
	}
}

// TestApplyMatchesReference compares the new Apply against the old one on the same positions,
// budgets and rows: the returned count, the set of ids left alone, the values left on them, and
// the fact that Apply does not move the mask.
func TestApplyMatchesReference(t *testing.T) {
	for _, size := range []int{512, 2048} {
		for _, seed := range []int64{1, 2} {
			vocab := optimisationVocab(seed, size)
			states := optimisationStates(t, vocab)
			if size == 2048 {
				// The reference side is quadratic in the vocabulary by construction; a subset of
				// positions keeps this test in seconds while still covering every row length.
				states = states[:min(len(states), 12)]
			}
			for _, st := range states {
				for _, remaining := range []int{-3, 0, 1, 2, 3, 5, 8, 64} {
					label := "vocab=" + strconv.Itoa(size) + "/" + strconv.Itoa(int(seed)) + " state=" + st.String()
					// A row shorter than the vocabulary, exactly it, and longer: the reference
					// masks the tail past the vocabulary and must ignore ids past a short row.
					for _, rowLen := range []int{max(0, len(vocab)-9), len(vocab), len(vocab) + 7} {
						checkRow(t, label+" remaining="+strconv.Itoa(remaining)+" row="+strconv.Itoa(rowLen),
							st, vocab, make([]float32, rowLen), remaining)
					}
				}
			}
		}
	}
}

// TestAllowedMatchesReference compares the mask's answer per token, which is the unit Apply is
// built from: an Agreement at the row level can hide a compensating pair of wrong verdicts only
// if the count happens to match, and the count cannot hide a single wrong verdict.
func TestAllowedMatchesReference(t *testing.T) {
	vocab := optimisationVocab(9, 512)
	states := optimisationStates(t, vocab)
	m := NewMask(vocab)
	for _, st := range states {
		m.state = st
		for id := range vocab {
			for _, after := range []int{0, 1, 2, 3, 5, 8, 64} {
				got := m.Allowed(int32(id), after)
				want := referenceAllowed(st, vocab, int32(id), after)
				if got != want {
					t.Fatalf("Allowed(%d, after=%d) = %v, reference = %v (state: %s, token %q)",
						id, after, got, want, st.String(), vocab[id])
				}
			}
		}
		if !reflect.DeepEqual(m.state, st) {
			t.Fatalf("Allowed changed the mask's position")
		}
	}
	// The argument guards, on both sides of the bounds the old implementation checked.
	for _, id := range []int32{-1, int32(len(vocab)), int32(len(vocab)) + 100} {
		if m.Allowed(id, 64) {
			t.Fatalf("Allowed(%d, 64) = true for an id outside the vocabulary", id)
		}
		if referenceAllowed(m.state, vocab, id, 64) {
			t.Fatalf("the reference allowed id %d", id)
		}
	}
	if m.Allowed(0, -1) {
		t.Fatalf("Allowed(0, -1) = true for a negative budget")
	}
}

// TestWalkMatchesReferenceAndParses drives a reply the way a sampler does -- ask, emit one of the
// allowed ids, spend a token -- and checks the two implementations agree at every step and that
// the bytes the mask let through can be finished into a document encoding/json reads.
//
// The reference decides which token to emit, so the walk is steered by the old algorithm; the new
// mask has to follow the same sequence, and the Close/Finish bytes at the end are compared rather
// than only their length.
func TestWalkMatchesReferenceAndParses(t *testing.T) {
	for _, seed := range []int64{3, 4, 5} {
		vocab := optimisationVocab(seed, 512)
		rng := rand.New(rand.NewSource(seed))
		for trial := range 6 {
			m := NewMask(vocab)
			var ref State
			var text []byte
			budget := 1 + rng.Intn(12)
			for step := range budget {
				remaining := budget - step
				allowed := make([]bool, len(vocab))
				var ids []int32
				for id := range vocab {
					if referenceAllowed(ref, vocab, int32(id), remaining-1) {
						allowed[id] = true
						ids = append(ids, int32(id))
					}
				}
				// The row Apply produces has to name the same set the per-token question does.
				logits := make([]float32, len(vocab))
				gotCount := m.Apply(logits, remaining)
				if gotCount != len(ids) {
					t.Fatalf("seed %d trial %d step %d: Apply allowed %d, reference %d",
						seed, trial, step, gotCount, len(ids))
				}
				for id := range vocab {
					got := !math.IsInf(float64(logits[id]), -1)
					if got != allowed[id] {
						t.Fatalf("seed %d trial %d step %d: id %d allowed=%v, reference=%v",
							seed, trial, step, id, got, allowed[id])
					}
					if got != m.Allowed(int32(id), remaining-1) {
						t.Fatalf("seed %d trial %d step %d: id %d Apply and Allowed disagree",
							seed, trial, step, id)
					}
				}
				if len(ids) == 0 {
					break
				}
				id := ids[rng.Intn(len(ids))]
				if !m.Accept(id) {
					t.Fatalf("seed %d trial %d step %d: Accept refused id %d, which was allowed",
						seed, trial, step, id)
				}
				for _, b := range vocab[id] {
					if !ref.Step(b) {
						t.Fatalf("seed %d trial %d step %d: the reference refused byte %q of id %d",
							seed, trial, step, b, id)
					}
				}
				text = append(text, vocab[id]...)
			}

			if m.Complete() != ref.Complete() {
				t.Fatalf("seed %d trial %d: Complete() = %v, reference = %v",
					seed, trial, m.Complete(), ref.Complete())
			}
			if got, want := string(m.Close()), string(ref.Finish()); got != want {
				t.Fatalf("seed %d trial %d: Close() = %q, reference Finish = %q",
					seed, trial, got, want)
			}
			if m.Complete() {
				if !json.Valid(text) {
					t.Fatalf("seed %d trial %d: the mask called %q complete, and encoding/json "+
						"does not read it", seed, trial, text)
				}
				continue
			}
			suffix := m.Close()
			if suffix == nil {
				// The one documented shape: a top-level number is complete JSON but the
				// grammar only learns it ended from a byte that cannot continue it.
				if !json.Valid(text) {
					t.Fatalf("seed %d trial %d: the mask cannot close %q, which is not JSON",
						seed, trial, text)
				}
				continue
			}
			joined := append(append([]byte(nil), text...), suffix...)
			if !json.Valid(joined) {
				t.Fatalf("seed %d trial %d: the mask let through %q and closes it with %q, "+
					"which encoding/json does not read", seed, trial, text, suffix)
			}
		}
	}
}
