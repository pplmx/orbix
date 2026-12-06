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
