package jsongrammar

import (
	"encoding/json"
	"strings"
	"testing"
)

// feed replays a byte string and reports whether every byte was accepted.
func feed(s *State, text string) bool {
	for i := range len(text) {
		if !s.Step(text[i]) {
			return false
		}
	}
	return true
}

// TestNumbersAgreeWithEncodingJSON sweeps every short string over the number alphabet and
// requires the grammar and encoding/json to agree in both directions.
//
// This exists because mutation testing found the number state machine's arms unkillable by the
// curated tests above. Six mutants survived `go test ./internal/jsongrammar` on 2026-12-10:
//
//   - the "a minus with no digit follows" arm, the "a dot with no digit follows" arm, the "an
//     exponent with no digit follows" arm and the "an exponent sign with no digit follows" arm
//     each changed from `return false` to `return true`, which makes the grammar accept text no
//     document can contain;
//   - `numZero` and `numFrac` each stopped continuing into `numExp`, which makes it refuse `0e5`
//     and `1.5e3`, both valid JSON.
//
// They survived because the curated lists test one string per rule, and only one side of it. The
// documents above carry `1.5`, `-2e10` and `1E+3`, but never `0e5` or a bare `-0`, so an arm that
// stops accepting one of those is invisible; and the refusal table names `01` and `+1` but no
// `1.x` or `1ex`, so an arm that stops refusing one of those is invisible too.
//
// Both directions matter for the same reason, and finding that out took a second pass: an
// "every accepted string must be finishable" sweep alone kills the four lenient mutants and lets
// the two strict ones through, because a grammar that refuses too much never produces an
// unparseable prefix. The check is therefore equality against the reference, not one-sided.
//
// A sweep rather than six more rows: the alphabet is the whole vocabulary these states read, so
// any string over it that changes the machine's answer is covered by construction, and the next
// arm added to the machine is covered without anyone remembering to extend a table.
func TestNumbersAgreeWithEncodingJSON(t *testing.T) {
	// The bytes the number states read, plus both bracket pairs. `x` stands for any byte that is
	// not part of a number, which is where a number may legitimately stop, so a string containing
	// it is a prefix that must be accepted but can never itself be a complete document.
	//
	// The brackets are not decoration. Without `[` and `]` no string in the sweep is ever a
	// complete document, because a top-level number is always still inside a number (see below);
	// measured at length 5, the alphabet without them reaches 513 accepted strings and 0 complete
	// ones. And `{` and `}` are what reaches the object rules, where this sweep found a real
	// defect: `{"a":}` was accepted as complete until startValue stopped taking '}' in a value
	// position. A number-only alphabet cannot express that shape at all.
	// `9` is in the alphabet for the other end of the digit range. The number states ask
	// `b >= '0' && b <= '9'`, and with only 0 and 1 in the sweep the upper bound could be
	// tightened to `< '9'` and stay green: measured 2026-12-10, that flip rejected every number
	// containing a 9 -- `{"a":9}` among them -- while this test passed.
	const alphabet = "-[]{}019.eE+x"
	var buf []byte
	var accepted, valid, complete int

	var walk func(depth int)
	walk = func(depth int) {
		if depth == 0 {
			s := string(buf)
			var st State
			got := feed(&st, s)

			// A string encoding/json reads as a whole document is a prefix the grammar has to
			// accept: every valid document is a prefix of itself. Without this direction a
			// mutant that refuses `0e5` or `1.5e3` is invisible, because refusing a valid
			// number never produces a prefix that fails to parse.
			//
			// Completeness is deliberately not required here. A top-level number is never
			// Complete in this grammar: `1` is still inside a number, because `1.5` and `1e3`
			// may follow, and the document only ends when a byte arrives that cannot continue
			// it. Requiring Complete would be asserting that the grammar can guess where a
			// number stops, which is the opposite of what a prefix grammar does.
			if json.Valid(buf) {
				valid++
				if !got {
					t.Fatalf("the grammar refused %q, which encoding/json accepts", s)
				}
			}
			// The other direction, and the one that was missing: a document the grammar calls
			// complete has to parse. `{"a":}` used to pass this sweep's accepted-and-complete
			// branch only because that branch did not exist until a broader alphabet forced it.
			if got && st.Complete() && !json.Valid(buf) {
				t.Errorf("the grammar calls %q complete, but encoding/json rejects it", s)
			}
			if !got {
				return
			}
			accepted++
			if st.Complete() {
				complete++
				// Every accepted complete document must be one encoding/json reads.
				if !json.Valid(buf) {
					t.Errorf("the grammar accepted %q as a complete document, but "+
						"encoding/json rejects it", s)
				}
				return
			}
			// MinClose wraps Finish, so the two are asserted against each other: a state with no
			// suffix must report -1, and one with a suffix must close into a document
			// encoding/json reads. The second half is the property the package promises.
			fin := st.Finish()
			if fin == nil {
				if n := st.MinClose(); n >= 0 {
					t.Errorf("prefix %q cannot be finished, but MinClose reports %d bytes would",
						s, n)
				}
				return
			}
			joined := s + string(fin)
			var v any
			if err := json.Unmarshal([]byte(joined), &v); err != nil {
				t.Errorf("prefix %q was accepted; Finish %q gives %q, which encoding/json "+
					"rejects: %v", s, fin, joined, err)
			}
			return
		}
		for i := range len(alphabet) {
			buf = append(buf, alphabet[i])
			walk(depth - 1)
			buf = buf[:len(buf)-1]
		}
	}
	for n := 1; n <= 5; n++ {
		walk(n)
	}

	// A sweep that reached nothing would report agreement over an empty set, which is the
	// failure mode the cross-check scripts in this repository exist to avoid. Every floor sits
	// below what this alphabet measures at length 5 (794 accepted, 364 encoding/json-valid, 28
	// complete) and above zero, so an alphabet typo or a feed that refuses everything fails here
	// rather than passing quietly. All three need one: the third arm is the one that went
	// unexercised when the alphabet lacked brackets, and a floor of zero would have said nothing.
	if accepted < 200 || valid < 100 || complete < 5 {
		t.Fatalf("the sweep covered %d accepted strings, %d encoding/json-valid ones and %d "+
			"complete documents, which is too few for its agreement to mean anything",
			accepted, valid, complete)
	}
}

// TestPrefixAgreesWithEncodingJSON is the load-bearing test: the grammar's answer is compared
// against Go's own decoder rather than against a hand-written table.
//
// The comparison is one-directional on purpose, and that direction is the whole point. Every
// prefix this grammar accepts must be a prefix of some valid document -- which is checked by
// appending the grammar's own Finish() and requiring encoding/json to read the result. A table
// of hand-written expectations would encode my reading of JSON rather than JSON's, and the
// repository has been bitten by exactly that before: the cross-check scripts exist so the
// reference is external.
//
// The other direction -- "every prefix of a valid document is accepted" -- cannot be checked
// the same way, because the set of valid documents is infinite. What punches holes in it is the
// second half: a curated list of prefixes that MUST be accepted, each one a place where an
// oversimplified parser would give up (a trailing colon, a comma owed, a split character).
func TestPrefixAgreesWithEncodingJSON(t *testing.T) {
	// Complete documents, and the prefixes of each that a sampler may stand on.
	documents := []string{
		`{}`,
		`{"a":1}`,
		`{"a":true,"b":false,"c":null}`,
		`{"a":[1,2,3]}`,
		`{"a":[]}`,
		`{"a":{}}`,
		`{"a":{"b":{"c":[{"d":"e"}]}}}`,
		`[1,2,3]`,
		`[1.5,-2e10,0.25,1E+3]`,
		`{"s":"hello \"world\" \u00e9 \u4e2d"}`,
		`{"s":"中文 emoji 🎉"}`,
		`{"s":""}`,
		`  {"a" : 1 , "b" : [ ] }  `,
		`{"a":"line\nbreak\ttab"}`,
	}

	for _, doc := range documents {
		t.Run(doc, func(t *testing.T) {
			var s State
			if !feed(&s, doc) {
				t.Fatalf("the grammar refused a valid document at byte %d: %s", s.Accepted(), s.String())
			}
			// Whitespace after the document is legal; the document itself is complete.
			if !s.Complete() {
				t.Errorf("the document was accepted but not reported complete (%s)", s.String())
			}
			if n := s.MinClose(); n != 0 {
				t.Errorf("MinClose reports %d bytes needed for a complete document", n)
			}

			// Every proper prefix must be accepted. Whether it can be *closed* is a
			// separate question, and the two are not the same: a prefix that ends inside
			// `true` or after `1.` is a legal stopping point in the middle of a reply and
			// an impossible ending, which is exactly what Finish's nil return records.
			//
			// So the assertion splits. A prefix Finish can close must parse once closed --
			// that is the direction that catches a wrong closer. A prefix it cannot close
			// must say so through MinClose, because the mask uses that number to decide
			// whether the remaining budget can end the reply cleanly.
			for cut := range len(doc) {
				var p State
				if !feed(&p, doc[:cut]) {
					t.Fatalf("prefix %q (of %q) was refused", doc[:cut], doc)
				}
				if p.Complete() {
					// A prefix that already parses is fine only when the rest is whitespace.
					if trimmed := strings.TrimSpace(doc[cut:]); trimmed != "" {
						t.Fatalf("%q was reported complete but %q follows", doc[:cut], trimmed)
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

// TestRefusesWhatCannotBePrefixed walks the byte strings that no valid document can start.
//
// Each case is a rule JSON actually has, so a parser that dropped the check would still pass the
// round-trip test above -- a document built by the grammar never produces these. They are the
// reason the grammar is not just "anything until the braces balance".
//
// The distinction from the next test matters and cost a rewrite here: `tru`, `1.` and `-` are
// legal prefixes (of `true`, `1.5` and `-1`) that simply cannot be finished, while `truX` and
// `01` are text no document can contain. This test is only the second kind. The first version
// put both in one list and the cases that failed were the test's fault, not the grammar's.
func TestRefusesWhatCannotBePrefixed(t *testing.T) {
	cases := []struct{ name, in string }{
		{"bare word", `hello`},
		{"single quote", `{'a':1}`},
		{"trailing comma in object", `{"a":1,}`},
		{"trailing comma in array", `[1,]`},
		{"missing colon", `{"a" 1}`},
		{"unquoted key", `{a:1}`},
		{"wrong literal", `truX`},
		{"leading zero", `01`},
		{"bare dot", `.5`},
		{"plus sign start", `+1`},
		{"raw control byte in string", "{\"a\":\"\x01\"}"},
		{"bad escape", `"\q"`},
		{"short unicode escape", `"\u12Z"`},
		{"mismatched close", `[}`},
		{"close without open", `}`},
		// A member needs a value. This case is here because nothing else caught it: startValue
		// accepted '}' in the value position, so the grammar called `{"a":}` a complete document
		// while encoding/json rejects it, and a constrained reply could have ended there with
		// text that does not parse. The table's "trailing comma in object" covers the comma and
		// not the colon, which is the state this one reaches.
		{"no value after the colon", `{"a":}`},
		{"no value, nested", `{"a":{"b":}}`},
		{"two values", `{} {}`},
		{"text after document", `{}x`},
		{"invalid utf8 lead", "\"\xC3\"x"},
		{"surrogate utf8", "\"\xED\xA0\x80\"x"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var s State
			if feed(&s, c.in) {
				t.Fatalf("%q was accepted as a JSON prefix; it cannot begin any document "+
					"(state ends at %s)", c.in, s.String())
			}
		})
	}
}

// TestUnfinishableStatesAreThePartialBytes draws the line Finish's nil return sits on.
//
// Exactly two things cannot be completed: half a character, and an escape that has begun but not
// finished. Both are places where the bytes already emitted do not spell a character, so any
// suffix would be the decoder choosing what the model was about to say -- and a quote appended
// inside a character produces a document even encoding/json refuses.
//
// Everything else can be finished deterministically, including the states that look like choices:
// `tru` can only continue as `true`, `1.` can only be given a digit, and a value position awaiting
// a member is already shaped as null. The first version of this test called those unfinishable,
// which was the test being wrong about the grammar rather than the grammar being wrong about JSON.
func TestUnfinishableStatesAreThePartialBytes(t *testing.T) {
	unfinishable := []string{
		`{"a":"` + "\xe4",     // first byte of 中
		`{"a":"` + "\xe4\xb8", // two of its three bytes
		`{"a":"` + "\xf0\x9f", // two of the four bytes of 🎉
		`{"a":"x\`,            // a backslash with nothing after it
		`{"a":"x\u`,           // \u started
		`{"a":"x\u00`,         // \u with hex still owed
	}
	for _, p := range unfinishable {
		t.Run("unfinishable "+p, func(t *testing.T) {
			var s State
			if !feed(&s, p) {
				t.Fatalf("prefix %q refused, but more bytes could follow", p)
			}
			if s.Complete() {
				t.Fatalf("prefix %q reported complete", p)
			}
			if n := s.MinClose(); n >= 0 {
				t.Errorf("%q cannot be completed, but MinClose reports %d bytes would", p, n)
			}
			if c := s.Finish(); c != nil {
				t.Errorf("%q cannot be completed, but Finish returned %q", p, c)
			}
		})
	}

	// The look-alike states that *can* be finished, each with the suffix it takes. These are the
	// cases the previous version of this test got wrong.
	finishable := []struct{ prefix, want string }{
		{`tru`, `e`},
		{`fals`, `e`},
		{`nul`, `l`},
		{`1.`, `0`},
		{`1e`, `0`},
		{`1e+`, `0`},
		{`-`, `0`},
		{`{"a":tru`, `e}`},
		{`{"a":1.`, `0}`},
	}
	for _, c := range finishable {
		t.Run("finishable "+c.prefix, func(t *testing.T) {
			var s State
			if !feed(&s, c.prefix) {
				t.Fatalf("prefix %q refused", c.prefix)
			}
			got := string(s.Finish())
			if got != c.want {
				t.Fatalf("Finish() = %q, want %q", got, c.want)
			}
			var v any
			if err := json.Unmarshal([]byte(c.prefix+got), &v); err != nil {
				t.Fatalf("%q + %q does not parse: %v", c.prefix, got, err)
			}
		})
	}
}

// TestAcceptsThePrefixesThatMatter pins the positions a decoder actually stands on.
//
// A checker and a prefix grammar disagree on almost every one of these: none of them parses,
// and each is exactly where a model has to be able to stop between tokens.
func TestAcceptsThePrefixesThatMatter(t *testing.T) {
	prefixes := []string{
		``,
		`{`,
		`{"`,
		`{"a`,
		`{"a"`,
		`{"a":`,
		`{"a":1`,
		`{"a":1,`,
		`{"a":1,"b`,
		`{`,
		`[{`,
		`[{"a":`,
		`[1,`,
		`[1`,
		`[`,
		`{"a":"half a str`,
		`{"a":"`,
		`{"a":-`,
		`{"a":1.`,
		`{"a":1e`,
		`{"a":1e-`,
		`{"a":t`,
		`{"a":tr`,
		`{"a":nul`,
		`{"a":1} `,
		` {"a":1}`,
	}
	for _, p := range prefixes {
		var s State
		if !feed(&s, p) {
			t.Fatalf("prefix %q was refused, so a decoder could not stand there", p)
		}
	}
}

// TestMultiByteCharactersSplitAcrossBytes checks the case a byte-level vocabulary produces every
// time: one character arriving as two or three separate tokens.
func TestMultiByteCharactersSplitAcrossBytes(t *testing.T) {
	for _, doc := range []string{`{"a":"中"}`, `{"a":"é"}`, `{"a":"🎉"}`, `{"a":"中文"}`} {
		t.Run(doc, func(t *testing.T) {
			// Byte at a time, which is the hardest split there is.
			var s State
			if !feed(&s, doc) || !s.Complete() {
				t.Fatalf("byte-at-a-time feed of %q left the parser at %s", doc, s.String())
			}

			// The check is on the parser's own answer rather than on a helper that infers
			// from the bytes: `中` inside a string is a perfectly closeable prefix once its
			// bytes are complete, and only a half-emitted character is stuck, which is a fact
			// about the parser's position rather than about the string's suffix.
			for i := 1; i < len(doc); i++ {
				var p State
				if !feed(&p, doc[:i]) {
					t.Fatalf("prefix %q refused", doc[:i])
				}
				// The document is complete only at the end; before that, whether a suffix can
				// finish it is the parser's answer, and both answers are legal. What must never
				// happen is a nil Finish paired with a non-negative MinClose.
				if c := p.Finish(); c == nil && p.MinClose() >= 0 {
					t.Fatalf("prefix %q has no completion but MinClose disagrees", doc[:i])
				}
			}
		})
	}
}

// TestHexDigitsCoverBothCasesAndTheRuneBoundaries pins the two tables a constrained reply leans
// on and that the curated cases above do not reach.
//
// Mutation testing found three survivors here on 2026-12-10, each one a real behavioural change:
//
//   - `b <= 'f'` narrowed to `b < 'f'` in the hex-digit check: `"\u00ff"` was then refused, since
//     no other check looks at a lowercase hex digit (the existing case in
//     TestPrefixAgreesWithEncodingJSON is `\u00e9`, whose digits are in 0-9 and a-e). Narrowing
//     the uppercase arm instead broke `"\u00FF"`, which nothing covered either -- the two
//     existing escapes use only digits and lowercase letters.
//   - validRune replaced by `return true`: a lone surrogate or a code point past U+10FFFF was
//     then accepted inside a string. The existing "surrogate utf8" case asserts that
//     `"\xED\xA0\x80"x` is refused, and it still is under the mutant -- the trailing `x` after the
//     closing quote is what Step refuses, so the case passes for a reason unrelated to the rune.
//     That is the shape of a test that looks like it covers a check and does not.
//   - validRune's two halves dropped one at a time: `r <= MaxRune` alone accepts surrogates,
//     `r < 0xD800 || r > 0xDFFF` alone accepts past MaxRune.
//
// The boundaries are the values on either side of what the check rejects, not round numbers: a
// test that only fed U+0041 would pass under every one of those mutants.
func TestHexDigitsCoverBothCasesAndTheRuneBoundaries(t *testing.T) {
	// Every escape below has to be accepted and has to complete a document. A hex letter appears
	// in each position of the four digits, in both cases, so narrowing either range breaks one.
	t.Run("hex digits", func(t *testing.T) {
		for _, esc := range []string{
			`"\u0000"`, `"\u0009"`, `"\u000a"`, `"\u000f"`, // the 0-9 arm and its top
			`"\u0010"`,             // a digit after the low nibble's last value
			`"\u00ff"`, `"\u00aF"`, // lowercase 'f' as the last digit, mixed case
			`"\u00Ff"`, `"\u00FF"`, // uppercase 'F' as the last digit
			`"\uabcd"`, `"\uABCD"`, // all-letters, both cases
			`"\uAbCd"`, // mixed, so neither arm can be case-blind
		} {
			t.Run(esc, func(t *testing.T) {
				var s State
				if !feed(&s, esc) {
					t.Fatalf("%q was refused: it is a valid \\u escape", esc)
				}
				if !s.Complete() {
					t.Fatalf("%q was accepted but not reported complete (%s)", esc, s.String())
				}
			})
		}
	})

	// The rune boundaries, as raw UTF-8 rather than as escapes: validRune judges what the
	// multi-byte decoder accumulated, so an escape (which is copied through as text and never
	// decoded) would not reach it.
	t.Run("rune boundaries", func(t *testing.T) {
		cases := []struct {
			name string
			enc  []byte
			want bool
		}{
			{"last before the surrogate range", []byte{0xED, 0x9F, 0xBF}, true},        // U+D7FF
			{"first after the surrogate range", []byte{0xEE, 0x80, 0x80}, true},        // U+E000
			{"largest code point UTF-8 carries", []byte{0xF4, 0x8F, 0xBF, 0xBF}, true}, // U+10FFFF
			{"first surrogate", []byte{0xED, 0xA0, 0x80}, false},                       // U+D800
			{"last surrogate", []byte{0xED, 0xBF, 0xBF}, false},                        // U+DFFF
			{"first past the range", []byte{0xF4, 0x90, 0x80, 0x80}, false},            // U+110000
			{"four bytes of ones", []byte{0xF7, 0xBF, 0xBF, 0xBF}, false},              // U+1FFFFF
			// A byte that begins nothing. 0x80 is a continuation byte and every other
			// non-ASCII lead it is not part of a rune -- these are the pieces a byte-level
			// vocabulary spells as raw bytes, so a string can receive one, and admitting it
			// would put invalid UTF-8 in a reply the endpoint promises json.loads reads. A
			// sweep left `< utf8.RuneSelf` as `<=` (which admits 0x80 as ASCII) and the
			// final rejection as `return true` alive; no case above reaches either.
			{"a lone continuation byte", []byte{0x80}, false},
			{"a byte that starts no rune", []byte{0xFF}, false},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				doc := append(append([]byte{'"'}, c.enc...), '"')
				var s State
				got := feed(&s, string(doc))
				if got != c.want {
					t.Fatalf("% x inside a JSON string: accepted = %v, want %v", c.enc, got, c.want)
				}
				if got && !s.Complete() {
					t.Errorf("% x was accepted but the document is not complete (%s)",
						c.enc, s.String())
				}
			})
		}
	})
}

// TestFinishClosesWhatIsOpen checks the suffix a decoder appends when the budget runs out.
//
// The property is not "the suffix is pretty" but "prefix + suffix parses". Everything else --
// which value fills a comma's slot, whether the string quote comes first -- is minimum length,
// and the round-trip test above already requires it to parse.
func TestFinishClosesWhatIsOpen(t *testing.T) {
	cases := []struct {
		prefix string
		want   string
	}{
		{`{`, `}`},
		{`{"a":1`, `}`},
		{`{"a":`, `null}`},
		// A comma leaves a member or element owed, and null is the shortest value there is.
		// An object's comma is the stricter case: the member needs a name (empty), a colon and
		// a value, which is what `"":null` spells.
		{`{"a":1,`, `"":null}`},
		{`[`, `null]`},
		{`[1`, `]`},
		{`[1,`, `null]`},
		{`{"a":[`, `null]}`},
		{`{"a":{"b":`, `null}}`},
		{`{"a":"x`, `"}`},
		{`{"a":"x"`, `}`},
		{`{"a":{}`, `}`},
		// A half-read literal or number is finished the only way it can be.
		{`{"a":tru`, `e}`},
		{`{"a":1.`, `0}`},
	}
	for _, c := range cases {
		t.Run(c.prefix, func(t *testing.T) {
			var s State
			if !feed(&s, c.prefix) {
				t.Fatalf("prefix %q refused", c.prefix)
			}
			got := string(s.Finish())
			if got != c.want {
				t.Fatalf("Finish() = %q, want %q", got, c.want)
			}
			var v any
			if err := json.Unmarshal([]byte(c.prefix+got), &v); err != nil {
				t.Fatalf("%q + %q does not parse: %v", c.prefix, got, err)
			}
		})
	}
}

// TestMinCloseIsTheBudgetBound checks the number the mask uses to decide whether a step leaves
// room to finish.
//
// Every case compares against the length of the suffix Finish actually returns, so the two
// cannot disagree: a MinClose smaller than the real suffix would let the mask admit a step that
// cannot be closed, which is the failure the bound exists to prevent.
func TestMinCloseIsTheBudgetBound(t *testing.T) {
	for _, prefix := range []string{
		`{`, `{"`, `{"a"`, `{"a":`, `{"a":1`, `{"a":[`, `{"a":[1,`, `[`, `[1,2`,
		`{"a":{"b":{"c":`, `{"a":"x`, `{"a":1}`, `[[]`,
	} {
		var s State
		if !feed(&s, prefix) {
			t.Fatalf("prefix %q refused", prefix)
		}
		got := s.MinClose()
		closure := s.Finish()
		if got < 0 {
			if closure != nil {
				t.Errorf("prefix %q: MinClose says unfinished but Finish returns %q", prefix, closure)
			}
			continue
		}
		if len(closure) != got {
			t.Errorf("prefix %q: MinClose = %d but Finish returns %d bytes (%q)",
				prefix, got, len(closure), closure)
		}
	}
}

// TestStepLeavesTheStateUsableOnRefusal checks the contract a mask builder depends on: a refused
// byte leaves no trace, so the next candidate is tried against the same state.
//
// Without this, a mask that tried "{then" and then "a" would decide against a state that had
// already opened a brace -- admitting and refusing the wrong tokens silently, which is the class
// of bug no end-to-end test can see.
func TestStepLeavesTheStateUsableOnRefusal(t *testing.T) {
	var s State
	if !feed(&s, `{"a":`) {
		t.Fatalf("setup refused")
	}
	before := s.String()
	if s.Step(';') {
		t.Fatalf("';' accepted where a value is required")
	}
	if s.String() != before {
		t.Errorf("a refused byte changed the state: %q then %q", before, s.String())
	}
	// The same state must still accept a legal byte afterwards.
	if !s.Step('1') {
		t.Fatalf("the state refused a legal byte after refusing an illegal one")
	}

	// The same for a deeper state, where the stack is non-empty.
	var d State
	if !feed(&d, `{"a":[`) {
		t.Fatalf("setup refused")
	}
	if d.Step('}') {
		t.Fatalf("'}}' accepted where an array element is required")
	}
	if d.Depth() != 2 {
		t.Errorf("a refused byte popped the stack: depth is %d, want 2", d.Depth())
	}
}

// TestCloneIsIndependent guards the copy a mask builder keeps and replays over.
func TestCloneIsIndependent(t *testing.T) {
	var s State
	if !feed(&s, `{"a":`) {
		t.Fatalf("setup refused")
	}
	c := s.Clone()
	if !c.Step('{') {
		t.Fatalf("the clone refused a legal byte")
	}
	if c.Depth() != s.Depth()+1 {
		t.Errorf("the clone opened a container that the original does not see: %d vs %d",
			c.Depth(), s.Depth())
	}
	if s.Depth() != 1 {
		t.Errorf("cloning then stepping changed the original's depth to %d, want 1", s.Depth())
	}
}

// TestRefusedByteDoesNotCount keeps Accepted honest, since a caller uses it to say where a reply
// went wrong and a mask builder replays refused candidates constantly.
func TestRefusedByteDoesNotCount(t *testing.T) {
	var s State
	if !feed(&s, `{"a"`) {
		t.Fatalf("setup refused")
	}
	n := s.Accepted()
	if s.Step('x') {
		t.Fatalf("'x' accepted before a colon")
	}
	if s.Accepted() != n {
		t.Errorf("a refused byte was counted: %d became %d", n, s.Accepted())
	}
}

// TestStateStringNamesEveryPosition covers each arm of State.String.
//
// The function exists so a failure can say where a decoder stuck rather than only that it did,
// and `just coverage` reported it at 38.5%: three of its seven answers had no test. A diagnostic
// with untested arms is the kind that reads plausibly and is wrong -- "inside the literal" with
// the wrong literal, or "expecting a value" where a colon is actually owed.
//
// Each case feeds a prefix that leaves the parser in one class, then asserts the sentence. The
// prefixes are chosen so the class is the only thing they have in common: `{"a":` is classColon
// whatever the member name is, and `[` is classValue inside an array rather than inside an object.
func TestStateStringNamesEveryPosition(t *testing.T) {
	cases := []struct {
		name   string
		prefix string
		want   string
	}{
		{"start of a document", "", "expecting a value"},
		{"inside an object, a value is owed", `{"a":`, "expecting a value"},
		// A value is owed inside an array, which is a different sentence because the array may
		// also close there. `[` alone is enough: nothing has been read since the bracket.
		{"inside an array, a value or a close", `[`, "expecting a value or ']'"},
		{"inside a string", `"abc`, "inside a string"},
		{"inside a number", `1`, "inside a number"},
		{"inside a literal", `tr`, `inside the literal "true"`},
		{"expecting a member name", `{`, "expecting an object member name or '}'"},
		{"expecting a colon", `{"a"`, "expecting ':'"},
		// A literal, not a digit: `1` leaves the parser inside the number, because `1.5` and
		// `1e3` are still possible. `true` cannot be extended, so the parser is past the value.
		{"expecting a comma or the end", `[true`, "expecting ',' or the end of the container"},
		{"a complete document", `{}`, "a complete document"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var s State
			for i := range len(c.prefix) {
				if !s.Step(c.prefix[i]) {
					t.Fatalf("prefix %q refused at byte %d", c.prefix, i)
				}
			}
			if got := s.String(); got != c.want {
				t.Errorf("after %q the state describes itself as %q, want %q", c.prefix, got, c.want)
			}
		})
	}
}

// TestOverlongEncodingsAreAcceptedLikeEncodingJSON records a deliberate non-rejection.
//
// validRune's comment used to claim it rejected overlong encodings; it never did, because the
// check reads the decoded value and `C0 80` decodes to U+0000. The behaviour is right anyway:
// encoding/json accepts these sequences inside strings too, decoding each to replacement
// characters, so a reply this grammar lets through parses the same way at the client.
//
// The test is here rather than left implicit so that a future reader who notices the comment
// and "fixes" the code meets the reason first: rejecting them would make this the only JSON
// parser in the request's path that does, and a constrained reply would then be refused text a
// plain encoding/json check accepts.
func TestOverlongEncodingsAreAcceptedLikeEncodingJSON(t *testing.T) {
	for _, raw := range [][]byte{
		{0xC0, 0x80},             // overlong U+0000
		{0xC1, 0xBF},             // overlong U+007F
		{0xE0, 0x80, 0xAF},       // overlong U+002F
		{0xF0, 0x80, 0x80, 0xAF}, // overlong U+002F, four bytes
	} {
		doc := append(append([]byte{'"'}, raw...), '"')
		var s State
		got := feed(&s, string(doc))
		want := json.Valid(doc)
		if got != want {
			t.Errorf("% x inside a JSON string: grammar accepts = %v, encoding/json = %v",
				raw, got, want)
		}
	}
}
