package jsongrammar

import (
	"encoding/json"
	"testing"
)

// FuzzState checks the grammar's promise over arbitrary bytes: whatever it accepts can still be
// finished into a document encoding/json reads.
//
// The promise is the whole point of the package -- the mask exists so a constrained reply is
// valid JSON, and a prefix the grammar takes but no document extends would be a reply the caller
// cannot parse. The curated corpus in grammar_test.go covers the shapes the expressions name; a
// fuzzer covers the ones nobody wrote down, which is where an off-by-one in a state transition
// shows up.
//
// The completion check uses json.Valid rather than decoding into `any`: a number outside float64's
// range is syntactically a document and structurally unreachable for that decoder, so requiring
// the decode would report the decoder's limit as a grammar defect. Measured while writing this:
// the first version failed on a 400-digit integer before the check was narrowed.
//
// MinClose is asserted against Finish because the two are wrapped: a prefix with no suffix must
// report -1, and one with a suffix must close into something valid.
func FuzzState(f *testing.F) {
	for _, s := range []string{
		// Complete documents of each kind, so the fuzzer starts from somewhere valid.
		`{}`, `[]`, `null`, `true`, `"s"`, `0`, `-1.5e3`, `{"a":[1,{"b":null}]}`,
		// Prefixes: each is accepted and owes a suffix.
		`{"a":`, `[1,`, `{"a":1`, `"\u00`, `"\`, `1.`, `1e`, `-`, `tru`, `{"a":1,}`,
		// Escapes and the width of \u, where the digits are counted rather than decoded.
		`"\u00ff"`, `"\ud83d\ude00"`, `"\uD800"`,
		// Refused at the first byte.
		`x`, `}`, `{"a" 1}`, `01`, `+1`,
	} {
		f.Add([]byte(s))
	}

	f.Fuzz(func(t *testing.T, data []byte) {
		var s State
		accepted := 0
		for _, b := range data {
			if !s.Step(b) {
				break
			}
			accepted++
		}
		prefix := data[:accepted]

		if s.Complete() {
			if !json.Valid(prefix) {
				t.Fatalf("the grammar calls %q a complete document, and json does not read it", prefix)
			}
			return
		}
		fin := s.Finish()
		if fin == nil {
			if n := s.MinClose(); n >= 0 {
				t.Fatalf("prefix %q cannot be finished, but MinClose reports %d bytes would", prefix, n)
			}
			return
		}
		joined := append(append([]byte{}, prefix...), fin...)
		if !json.Valid(joined) {
			t.Fatalf("prefix %q plus the grammar's own Finish %q is %q, which json does not read",
				prefix, fin, joined)
		}
	})
}
