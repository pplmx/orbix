package jsongrammar

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

// TestHistoryEveryPrefixOfAGeneratedDocumentIsAccepted generalises the prefix guarantee from
// the curated documents in grammar_test.go to a generated cross-product.
//
// The promise a constrained decoder stands on is that a prefix the grammar accepts can still
// become a valid document. Testing complete documents alone cannot see the defect: a closer
// that appends "}" where a member's value is owed produces text that never parses, and an
// unterminated member completion was exactly the bug behind 88e955c.
//
// Regression: 88e955c refuse a close where a member's value is owed, so a finished name is
// still owed its colon and value.
// Regression: 5697d88 charge the bytes a repair owes rather than one token, so the budget the
// mask uses is the length of the suffix the document actually needs.
//
// Every document here is a cross-product of small values, each prefix is fed byte by byte, and
// every closeable prefix is completed with Finish and required to parse with encoding/json --
// the external reference, not this package's reading of JSON.
func TestHistoryEveryPrefixOfAGeneratedDocumentIsAccepted(t *testing.T) {
	// Raw JSON fragments: literals, numbers in every shape, and strings whose bytes force
	// escapes, a split UTF-8 sequence and a surrogate escape.
	values := []string{
		`null`, `true`, `false`,
		`0`, `-1`, `1.5`, `-2e-3`, `1E+10`,
		`""`, `"a"`, `"a b"`, `"a,b:{}[]"`, `"\"q\""`, `"\\"`,
		`"\n"`, `"\u0000"`, `"\u00e9"`, `"\uD83C\uDF89"`, `"\ud800"`,
		`"中文"`, `"🎉"`, `"a\tb"`,
	}
	var documents []string
	documents = append(documents, values...)
	for _, a := range values {
		for _, b := range values {
			documents = append(documents,
				`[`+a+`,`+b+`]`,
				`{"a":`+a+`,"b":`+b+`}`,
				" {\n \"nested\" : [ { } , [ ] , "+a+" ] , \"z\" : "+b+" } ",
			)
		}
	}

	for _, doc := range documents {
		t.Run(doc, func(t *testing.T) {
			var s State
			if !feed(&s, doc) {
				t.Fatalf("the grammar refused a valid document at byte %d: %s", s.Accepted(), s.String())
			}
			if !s.Complete() {
				// A bare top-level number is the one valid document the grammar can never
				// call complete: a number ends only when the parser sees a byte after it,
				// and there is none. The state is deliberate (see
				// TestTopLevelNumberIsAcceptedAndNeverComplete) and the observable
				// consequence is that no suffix can close it.
				if !json.Valid([]byte(doc)) {
					t.Fatalf("the document was accepted but is not valid JSON and not complete: %q",
						doc)
				}
				if n := s.MinClose(); n >= 0 {
					t.Fatalf("incomplete top-level number %q reports MinClose %d", doc, n)
				}
				if c := s.Finish(); c != nil {
					t.Fatalf("incomplete top-level number %q has a closure %q", doc, c)
				}
				return
			}
			if n := s.MinClose(); n != 0 {
				t.Fatalf("MinClose reports %d bytes needed for a complete document", n)
			}

			for cut := range len(doc) {
				var p State
				if !feed(&p, doc[:cut]) {
					t.Fatalf("prefix %q (of %q) was refused; every prefix of a valid document has "+
						"to still be a possible prefix", doc[:cut], doc)
				}
				if p.Complete() {
					if rest := strings.TrimSpace(doc[cut:]); rest != "" {
						t.Fatalf("%q was reported complete but %q follows", doc[:cut], rest)
					}
					continue
				}
				closure := p.Finish()
				if closure == nil {
					if n := p.MinClose(); n >= 0 {
						t.Fatalf("prefix %q has no completion, but MinClose reports %d bytes "+
							"would close it", doc[:cut], n)
					}
					continue
				}
				joined := doc[:cut] + string(closure)
				var v any
				if err := json.Unmarshal([]byte(joined), &v); err != nil {
					t.Fatalf("prefix %q + Finish() %q = %q, which encoding/json rejects: %v",
						doc[:cut], closure, joined, err)
				}
				if n := p.MinClose(); n != len(closure) {
					t.Fatalf("prefix %q: MinClose = %d, Finish returned %d bytes",
						doc[:cut], n, len(closure))
				}
			}
		})
	}
}

// TestHistoryUnicodeEscapeBoundaries walks the whole \uXXXX domain and the raw surrogate
// encodings around it.
//
// JSON's string grammar accepts any four hex digits after \u, including the surrogate code
// points, because the escape is copied as text rather than decoded into a rune -- Go's
// encoding/json accepts all of them too, substituting U+FFFD for a lone surrogate. Raw UTF-8
// is different: a surrogate, a continuation byte on its own, and anything past U+10FFFF are
// not characters, and admitting one puts invalid UTF-8 in a reply the endpoint promises is
// JSON.
//
// Regression: 1691c34 made these rune-table mutants killable; the boundaries were previously
// asserted one value at a time. The exhaustive walk is what makes a range boundary in the
// decoder impossible to move by one without a failure.
func TestHistoryUnicodeEscapeBoundaries(t *testing.T) {
	// Every escape is a legal JSON prefix and, once closed, a complete document.
	for cp := 0; cp <= 0xFFFF; cp++ {
		doc := fmt.Sprintf(`"\u%04x"`, cp)
		var s State
		if !feed(&s, doc) {
			t.Fatalf("the grammar refused the legal escape %s at byte %d", doc, s.Accepted())
		}
		if !s.Complete() {
			t.Fatalf("%s was accepted but not complete (%s)", doc, s.String())
		}
		if n := s.MinClose(); n != 0 {
			t.Fatalf("%s reports MinClose %d for a complete document", doc, n)
		}
	}

	// Raw UTF-8 around the surrogate range and past Unicode's ceiling. The valid ones have to
	// be accepted; the invalid ones have to be refused, and the refusal has to happen at Step
	// rather than only at Finish, because the mask asks Step.
	raw := []struct {
		name string
		enc  []byte
		ok   bool
	}{
		{"last before the surrogates", []byte{0xED, 0x9F, 0xBF}, true}, // U+D7FF
		{"first after the surrogates", []byte{0xEE, 0x80, 0x80}, true}, // U+E000
		{"largest code point", []byte{0xF4, 0x8F, 0xBF, 0xBF}, true},   // U+10FFFF
		{"first surrogate", []byte{0xED, 0xA0, 0x80}, false},           // U+D800
		{"last surrogate", []byte{0xED, 0xBF, 0xBF}, false},            // U+DFFF
		{"first past Unicode", []byte{0xF4, 0x90, 0x80, 0x80}, false},  // U+110000
		{"lone continuation byte", []byte{0x80}, false},                // invalid lead
		{"byte that starts nothing", []byte{0xFF}, false},              // invalid lead
	}
	for _, c := range raw {
		t.Run(c.name, func(t *testing.T) {
			doc := "\"" + string(c.enc) + "\""
			var s State
			got := feed(&s, doc)
			if got != c.ok {
				t.Fatalf("% x inside a JSON string: accepted = %v, want %v (%s)",
					c.enc, got, c.ok, s.String())
			}
			if got && !s.Complete() {
				t.Fatalf("% x was accepted but the document is not complete (%s)", c.enc, s.String())
			}
		})
	}

	// Every raw surrogate, not only its two ends: 2048 encodings is a small enough domain to
	// enumerate, and an off-by-one in validRune's range check would have to land exactly on
	// one of these to survive.
	for cp := 0xD800; cp <= 0xDFFF; cp++ {
		enc := []byte{
			0xED,
			byte(0xA0 | (cp>>6)&0x0F),
			byte(0x80 | cp&0x3F),
		}
		doc := "\"" + string(enc) + "\""
		var s State
		if feed(&s, doc) {
			t.Fatalf("raw surrogate U+%04X was accepted inside a JSON string: % x", cp, enc)
		}
	}
}

// TestHistoryAnyStepTheGrammarAcceptsCanStillFinish is the local form of the prefix promise:
// from any state the grammar accepts, every byte it will take either completes a document
// encoding/json reads or leaves a state Finish can close.
//
// This is the property 88e955c's failing state violated. The parser used to accept '}' where a
// member's value was owed, so `{"a":}` was reported complete while encoding/json rejects it.
// A test that only walks prefixes of valid documents never visits that state; feeding every
// one of the 256 possible next bytes from the states where a close is owed does.
//
// Regression: 88e955c refuse a close where a member's value is owed.
// Regression: 5697d88 charge the bytes a repair owes rather than one token, asserted here as
// MinClose agreeing with the length of the suffix Finish returns.
func TestHistoryAnyStepTheGrammarAcceptsCanStillFinish(t *testing.T) {
	prefixes := []string{
		`{`, `{"a"`, `{"a":`, `{"a":1`, `{"a":1,`, `{"a":[`, `{"a":[1,`,
		`{"a":{"b":`, `{"a":"x`, `{"a":tru`, `{"a":1`, `[`, `[1`, `[1,`,
		`1.`, `-`, `{"a":"\`, `{"a":"\u`,
	}
	for _, prefix := range prefixes {
		t.Run(prefix, func(t *testing.T) {
			var base State
			if !feed(&base, prefix) {
				t.Fatalf("the prefix %q was refused, so there is no state to extend", prefix)
			}
			for b := 0; b < 256; b++ {
				next := base.Clone()
				if !next.Step(byte(b)) {
					continue
				}
				text := prefix + string(byte(b))
				if next.Complete() {
					if !json.Valid([]byte(text)) {
						t.Fatalf("the grammar accepted %q as complete, but encoding/json rejects it",
							text)
					}
					continue
				}
				closure := next.Finish()
				if closure == nil {
					if n := next.MinClose(); n >= 0 {
						t.Fatalf("after %q the grammar has no completion, but MinClose reports %d "+
							"bytes would close it", text, n)
					}
					continue
				}
				joined := text + string(closure)
				if !json.Valid([]byte(joined)) {
					t.Fatalf("after %q Finish() returned %q, and %q is not valid JSON: a step the "+
						"mask would allow has to leave a closeable state", text, closure, joined)
				}
				if n := next.MinClose(); n != len(closure) {
					t.Fatalf("after %q MinClose = %d, Finish returned %d bytes", text, n, len(closure))
				}
			}
		})
	}
}
