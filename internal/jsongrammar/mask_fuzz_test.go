package jsongrammar

import (
	"encoding/json"
	"testing"
)

// maskVocab is a vocabulary shaped like the ones a constrained reply is masked against: single
// bytes for the syntax, whole words, pieces that straddle a boundary, a multi-byte character, and
// two pieces that must never be emitted -- a control token and an empty one.
func maskVocab() [][]byte {
	return [][]byte{
		nil, {},
		[]byte(`{`), []byte(`}`), []byte(`[`), []byte(`]`), []byte(`"`), []byte(`,`),
		[]byte(`:`), []byte(` `), []byte(`a`), []byte(`0`), []byte(`-`), []byte(`.`),
		[]byte(`e`), []byte(`\`), []byte(`u`), []byte(`f`), []byte(`\n`),
		[]byte(`null`), []byte(`true`), []byte(`false`),
		[]byte(`{"`), []byte(`":`), []byte(`,"`), []byte(`"}`),
		[]byte("a\"b"), []byte("\xc3\xa9"),
	}
}

// FuzzMask drives the mask the way a sampler does -- ask what is allowed, emit one of those, spend
// a token of budget -- and checks the promise the mask exists for: the bytes it admits can always
// be finished into a document encoding/json reads.
//
// The states are the interesting part. A vocabulary here contains pieces that open and close
// braces, straddle a number's end, end inside an escape, and spell a whole rune in three bytes, so
// the walk reaches positions a curated table would have to enumerate; and the budget is spent one
// token at a time, which is where Allowed's after argument decides between "this token can still
// be closed" and "it cannot".
//
// FuzzState covers the parser's own transitions. This covers the API the server calls, including
// the two pieces it must refuse outright and the budget rule that is not a property of any single
// byte.
func FuzzMask(f *testing.F) {
	f.Add([]byte{0, 1, 2, 3, 4, 5}, uint8(6))
	f.Add([]byte{3, 2, 5, 9}, uint8(4))
	f.Add([]byte{100, 200, 1, 2}, uint8(8))
	f.Add([]byte{}, uint8(0))

	f.Fuzz(func(t *testing.T, picks []byte, budget uint8) {
		vocab := maskVocab()
		m := NewMask(vocab)
		// The walk spends the whole budget, which is what a sampler does: stopping early is a
		// different event (a stop string, a cancellation) and the mask is not responsible for the
		// bytes it never emitted. The picks are read cyclically so a short input still steers every
		// step.
		var reply []byte
		left := int(budget)
		for step := 0; left > 0; step++ {
			var allowed []int32
			for id := range vocab {
				if m.Allowed(int32(id), left-1) {
					allowed = append(allowed, int32(id))
				}
			}
			if len(allowed) == 0 {
				break
			}
			pick := byte(0)
			if len(picks) > 0 {
				pick = picks[step%len(picks)]
			}
			id := allowed[int(pick)%len(allowed)]
			reply = append(reply, vocab[id]...)
			if !m.Accept(id) {
				t.Fatalf("Accept refused id %d, which Allowed had just admitted", id)
			}
			left--
		}

		if m.Complete() {
			if !json.Valid(reply) {
				t.Fatalf("the mask calls %q a complete document, and json does not read it", reply)
			}
			return
		}
		suffix := m.Close()
		if suffix == nil {
			// Two shapes reach here, and neither is a defect this target may report.
			//
			// A top-level number is still open by the grammar's reading -- "0" could become
			// "0.5" -- so it reports no suffix for a reply that is a document already; see
			// TestTopLevelNumberIsAcceptedAndNeverComplete.
			//
			// The other shape would be a state Allowed should have refused: it charges the bytes a
			// repair owes, so an open escape or half a character cannot be entered without the
			// budget to finish it. A nil Close here therefore means the walk ended somewhere Finish
			// cannot leave, which is the defect this target exists to catch.
			if json.Valid(reply) {
				return
			}
			st := m.State()
			t.Fatalf("the mask let through %q and cannot close it (%s)", reply, st.String())
		}
		joined := append(append([]byte{}, reply...), suffix...)
		if !json.Valid(joined) {
			t.Fatalf("the mask let through %q and closes it with %q, which is not JSON", reply, suffix)
		}
	})
}
