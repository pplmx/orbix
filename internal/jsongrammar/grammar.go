package jsongrammar

import (
	"errors"
	"fmt"
	"unicode/utf8"
)

// State is where the decoder is between two bytes.
//
// The zero value is "at the start of a document", which is what a fresh response wants and
// what Reset returns the receiver to.
type State struct {
	// stack holds the containers currently open, outermost first.
	stack []container
	// next is what the following byte has to be part of.
	next class
	// num is the number state, used while next is classNumber.
	num numState
	// lit is the literal being matched and how many of its bytes have matched.
	lit   string
	litAt int
	// key reports that the string being read is an object member name.
	key bool
	// afterComma reports that the last structural byte was a comma, so the container may
	// not close until a member or element follows. Without this, {"a":1,} and [1,] would be
	// accepted: the comma leaves the parser in the same state the opening bracket does, and
	// a trailing comma is the one thing JSON's grammar and JavaScript's disagree about.
	afterComma bool
	// esc reports that the previous byte in a string was a backslash.
	esc bool
	// hexLeft counts the hex digits a \u escape still owes. The digits' value is not kept:
	// JSON does not require a \u sequence to name a character UTF-8 can carry, and
	// encoding/json accepts an unpaired surrogate, so there is nothing to check once the four
	// digits are there.
	hexLeft int
	// need and runeSoFar carry a multi-byte character split across bytes.
	need      int
	runeSoFar rune
	// done reports that a complete document has been read.
	done bool
	// accepted counts the bytes taken, for error messages and tests.
	accepted int
}

// container is one open bracket.
//
// items counts completed members or elements, which is what distinguishes an empty container
// (a close may follow at once) from one where a comma is owed.
type container struct {
	object bool
	items  int
}

// class is the parser's expectation for the next byte.
type class int

const (
	classValue   class = iota // a value starts here
	classKey                  // an object member name starts here, or the object closes
	classColon                // only ':' is legal
	classAfter                // ',' or the container's close is legal
	classString               // inside a string
	classNumber               // inside a number
	classLiteral              // inside true, false or null
)

// Errors a caller can act on.
var (
	// ErrNotPrefix reports that the byte cannot extend any valid JSON document.
	ErrNotPrefix = errors.New("jsongrammar: not a prefix of a JSON document")
	// ErrComplete reports that a whole document has been read, so nothing may follow it.
	ErrComplete = errors.New("jsongrammar: the document is already complete")
)

// Step feeds one byte and reports whether it keeps the string a valid prefix.
//
// The receiver is left unchanged when it returns false, so a caller may try a byte, discard
// it, and try another. That is exactly what building a token mask does: each candidate token
// is replayed over a copy and the copy is thrown away.
func (s *State) Step(b byte) bool {
	if s.done {
		// Trailing whitespace is part of a JSON text, and a model that wants to end with a
		// newline should be able to. Anything else after a complete document is not: two
		// values in one response is the shape json.Unmarshal rejects with "after top-level
		// value", which is exactly what a caller of this package would then hit.
		if b == ' ' || b == '\t' || b == '\n' || b == '\r' {
			s.accepted++
			return true
		}
		return false
	}
	saved, savedStack := *s, s.stack
	if !s.step(b) {
		*s = saved
		s.stack = savedStack[:len(saved.stack)]
		return false
	}
	s.accepted++
	return true
}

// step mutates the receiver and may leave it dirty on failure; Step restores it.
func (s *State) step(b byte) bool {
	// A multi-byte character in progress takes precedence: the remaining bytes are
	// continuation bytes whatever they look like. This is what lets a byte-level vocabulary
	// emit one character as two or three separate tokens.
	if s.need > 0 {
		if b&0xC0 != 0x80 {
			return false
		}
		s.runeSoFar = s.runeSoFar<<6 | rune(b&0x3F)
		s.need--
		if s.need == 0 {
			if !validRune(s.runeSoFar) {
				return false
			}
			s.runeSoFar = 0
		}
		return true
	}

	switch s.next {
	case classString:
		return s.stepString(b)
	case classNumber:
		return s.stepNumber(b)
	case classLiteral:
		return s.stepLiteral(b)
	}

	// Whitespace is legal between any two tokens and never inside one.
	if b == ' ' || b == '\t' || b == '\n' || b == '\r' {
		return true
	}

	switch s.next {
	case classValue:
		return s.startValue(b)
	case classKey:
		if b == '}' {
			return s.close(true)
		}
		if b == '"' {
			s.key, s.next, s.afterComma = true, classString, false
			return true
		}
		return false
	case classColon:
		if b != ':' {
			return false
		}
		s.next = classValue
		return true
	case classAfter:
		return s.afterValue(b)
	}
	return false
}

// startValue reads the first byte of a value.
func (s *State) startValue(b byte) bool {
	// A close is checked before the flag clears. An empty array closes from this state
	// without any value having been written, while a comma leaves the flag set and the
	// closer then has to be refused -- that difference is the whole reason the flag exists.
	//
	// Only ']' is accepted here, never '}'. A value position inside an object is reached
	// through a ':' (classColon sets classValue), and JSON has no member without a value, so
	// `{"a":}` is not a document. An empty object closes from classKey instead, which is where
	// startValue is never entered. Accepting '}' here made the grammar report `{"a":}` as a
	// complete document while encoding/json rejects it, which for a constrained reply means
	// response_format json_object could emit text that does not parse -- the one thing this
	// package exists to prevent. Found 2026-12-10 by exhausting every string of up to six
	// bytes over `{}[]":,na` and comparing Complete with json.Valid: nine mismatches, all of
	// the form `{"…":}`.
	switch {
	case b == ']' && !s.afterComma:
		return s.close(false)
	}
	s.afterComma = false
	switch b {
	case '{':
		s.stack = append(s.stack, container{object: true})
		s.next = classKey
		return true
	case '[':
		s.stack = append(s.stack, container{})
		s.next = classValue
		return true
	case '"':
		s.next = classString
		return true
	case 't':
		s.lit, s.litAt, s.next = "true", 1, classLiteral
		return true
	case 'f':
		s.lit, s.litAt, s.next = "false", 1, classLiteral
		return true
	case 'n':
		s.lit, s.litAt, s.next = "null", 1, classLiteral
		return true
	}
	return s.startNumber(b)
}

// afterValue reads one byte where a value has just been completed.
func (s *State) afterValue(b byte) bool {
	if len(s.stack) == 0 {
		// Only whitespace may follow the document; Step has already taken that out.
		return false
	}
	top := s.stack[len(s.stack)-1]
	switch {
	case b == ',':
		s.stack[len(s.stack)-1].items++
		s.afterComma = true
		if top.object {
			s.next = classKey
		} else {
			s.next = classValue
		}
		return true
	case b == '}' && top.object:
		return s.close(true)
	case b == ']' && !top.object:
		return s.close(false)
	}
	return false
}

// close pops the innermost container.
//
// A close is only reachable from classKey (an object's empty body) or classAfter (a completed
// value), so a trailing comma cannot reach it: the comma leaves the parser in classKey or
// classValue, and neither accepts a bracket that does not belong to a value.
func (s *State) close(object bool) bool {
	if len(s.stack) == 0 || s.afterComma {
		return false
	}
	top := s.stack[len(s.stack)-1]
	if top.object != object {
		return false
	}
	s.stack = s.stack[:len(s.stack)-1]
	s.next = classAfter
	if len(s.stack) == 0 {
		s.done = true
	}
	return true
}

// stepString reads one byte inside a string.
func (s *State) stepString(b byte) bool {
	if s.esc {
		s.esc = false
		switch b {
		case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
			return true
		case 'u':
			s.hexLeft = 4
			return true
		}
		return false
	}
	if s.hexLeft > 0 {
		if !isHexDigit(b) {
			return false
		}
		s.hexLeft--
		return true
	}
	switch {
	case b == '"':
		s.endString()
		return true
	case b == '\\':
		s.esc = true
		return true
	case b < 0x20:
		// The control characters JSON forbids. A tab or newline inside a string has to be
		// written as an escape, so passing one through here would produce a document
		// encoding/json rejects.
		return false
	case b < utf8.RuneSelf:
		return true
	case b&0xE0 == 0xC0:
		s.need, s.runeSoFar = 1, rune(b&0x1F)
		return true
	case b&0xF0 == 0xE0:
		s.need, s.runeSoFar = 2, rune(b&0x0F)
		return true
	case b&0xF8 == 0xF0:
		s.need, s.runeSoFar = 3, rune(b&0x07)
		return true
	}
	return false
}

// endString leaves a string, landing before a colon for a key or after a value otherwise.
func (s *State) endString() {
	if s.key {
		s.key, s.next = false, classColon
		return
	}
	s.next = classAfter
	if len(s.stack) == 0 {
		s.done = true
	}
}

// numState is where a number is within JSON's number grammar:
//
//	number = [ '-' ] int [ frac ] [ exp ]
//	int    = '0' | digit1-9 *digit
//	frac   = '.' 1*digit
//	exp    = ('e'|'E') [ '+' | '-' ] 1*digit
//
// It is a real state machine rather than "keep eating number bytes" for one reason: `1` is a
// complete number and `1.` is not, so the parser has to know whether it may stop. Greedy
// acceptance cannot tell the two apart, and the difference decides whether `[1]` is admitted.
type numState int

const (
	numStart   numState = iota // nothing read yet; '-', '0' or a nonzero digit
	numMinus                   // after '-', a digit is required
	numZero                    // after a leading '0'; no more integer digits
	numInt                     // inside the integer part
	numDot                     // after '.', a digit is required
	numFrac                    // inside the fraction
	numExp                     // after 'e' or 'E'; a sign or a digit is required
	numExpSign                 // after the exponent's sign; a digit is required
	numExpVal                  // inside the exponent
)

// startNumber reads the first byte of a number.
func (s *State) startNumber(b byte) bool {
	s.num, s.next = numStart, classNumber
	return s.stepNumber(b)
}

// stepNumber advances the number state, falling through to the outer grammar when the byte is
// not part of the number and the number is allowed to end there.
func (s *State) stepNumber(b byte) bool {
	digit := b >= '0' && b <= '9'
	switch s.num {
	case numStart:
		switch {
		case b == '-':
			s.num = numMinus
			return true
		case b == '0':
			s.num = numZero
			return true
		case digit:
			s.num = numInt
			return true
		}
		return false
	case numMinus:
		if b == '0' {
			s.num = numZero
			return true
		}
		if digit {
			s.num = numInt
			return true
		}
		return false
	case numZero:
		// A leading zero may not be followed by more digits, but '.' and 'e' are fine.
		switch b {
		case '.':
			s.num = numDot
			return true
		case 'e', 'E':
			s.num = numExp
			return true
		}
		return s.endNumber(b)
	case numInt:
		switch {
		case digit:
			return true
		case b == '.':
			s.num = numDot
			return true
		case b == 'e' || b == 'E':
			s.num = numExp
			return true
		}
		return s.endNumber(b)
	case numDot:
		if digit {
			s.num = numFrac
			return true
		}
		return false
	case numFrac:
		switch {
		case digit:
			return true
		case b == 'e' || b == 'E':
			s.num = numExp
			return true
		}
		return s.endNumber(b)
	case numExp:
		switch {
		case b == '+' || b == '-':
			s.num = numExpSign
			return true
		case digit:
			s.num = numExpVal
			return true
		}
		return false
	case numExpSign:
		if digit {
			s.num = numExpVal
			return true
		}
		// false, not endNumber(b): an exponent sign with no digits after it is not a number
		// that ended, it is a malformed one. Writing endNumber here is an equivalent mutant
		// rather than a bug, which is worth knowing before someone "fixes" it with a test --
		// Step restores the whole receiver when step reports false, so the done flag
		// endNumber sets is discarded along with everything else. Measured 2026-12-10:
		// "1e+]" refuses the ']' identically under both forms, and the state is the same
		// afterwards.
		return false
	case numExpVal:
		if digit {
			return true
		}
		return s.endNumber(b)
	}
	return false
}

// endNumber finishes the number and re-reads b as whatever follows it.
//
// Re-reading is what makes `[1]` two steps' worth of meaning in one: the ']' is not part of
// the number, so it belongs to the outer grammar, and a caller feeding bytes one at a time
// must not have to know that a number ended just to feed the next one.
func (s *State) endNumber(b byte) bool {
	s.num = numStart
	s.next = classAfter
	if len(s.stack) == 0 {
		s.done = true
		// A complete top-level document takes no further bytes; Step will refuse them.
		return false
	}
	return s.Step(b)
}

// stepLiteral matches one byte of true, false or null.
//
// The first half of the condition is unreachable rather than defensive, and worth knowing before
// someone spends a round mutating it: `lit` and `litAt` are only ever written together, at
// startValue with litAt 1 and a four-or-five byte literal, and entering classLiteral with any
// other pair is impossible. stepLiteral clears both and leaves the class as soon as litAt reaches
// len(lit), so `litAt >= len(lit)` cannot hold while next is classLiteral. Replacing the `>=` with
// `>` is therefore an equivalent mutant: measured 2026-12-10, feeding every string of up to five
// bytes over `t f r u e n a l s \x00 "` never reached the first operand, and the package's tests
// stay green under the flip for the same reason.
func (s *State) stepLiteral(b byte) bool {
	if s.litAt >= len(s.lit) || s.lit[s.litAt] != b {
		return false
	}
	s.litAt++
	if s.litAt < len(s.lit) {
		return true
	}
	s.lit, s.litAt = "", 0
	s.next = classAfter
	if len(s.stack) == 0 {
		s.done = true
	}
	return true
}

// Complete reports whether a whole document has been read.
func (s *State) Complete() bool { return s.done }

// Accepted reports how many bytes have been taken.
func (s *State) Accepted() int { return s.accepted }

// Depth reports how many containers are open.
func (s *State) Depth() int { return len(s.stack) }

// Clone returns an independent copy, which is what a mask builder needs: it replays candidate
// tokens over a copy and keeps the original.
//
// The stack is copied rather than shared, because a candidate that opens a brace would
// otherwise append into the caller's state.
func (s *State) Clone() State {
	out := *s
	out.stack = append([]container(nil), s.stack...)
	return out
}

// String describes the parser's position, for a message that has to say where a decoder stuck
// rather than only that it did.
func (s *State) String() string {
	if s.done {
		return "a complete document"
	}
	switch s.next {
	case classString:
		return "inside a string"
	case classNumber:
		return "inside a number"
	case classLiteral:
		return fmt.Sprintf("inside the literal %q", s.lit)
	case classKey:
		return "expecting an object member name or '}'"
	case classColon:
		return "expecting ':'"
	case classAfter:
		return "expecting ',' or the end of the container"
	case classValue:
		if n := len(s.stack); n > 0 && !s.stack[n-1].object {
			return "expecting a value or ']'"
		}
		return "expecting a value"
	}
	return "expecting a value"
}

// MinClose reports the fewest bytes that can still complete the document, or -1 when no
// suffix can.
//
// It is the budget half of the mask: a step that raises this past the tokens remaining would
// leave a reply that cannot be closed, so the mask refuses it. That is what makes the guarantee
// hold at max_tokens rather than only in the middle of a reply.
//
// It is derived from Finish rather than computed alongside it. The two disagreed when written
// separately -- Finish closed a member name with a quote and no colon, so `{"` completed to
// `{""}` and did not parse -- and a bound that disagrees with the thing it bounds is worse than
// no bound, because the mask then admits exactly the steps that cannot finish.
func (s *State) MinClose() int {
	c := s.Finish()
	if c == nil {
		return -1
	}
	return len(c)
}

// finishLen is MinClose without the suffix: the number of bytes the shortest ending needs, or -1
// when no suffix can complete the state.
//
// It exists because the mask asks the question on every vocabulary entry: Finish allocates the
// bytes a caller would emit, while the mask only compares their length against a token budget.
// The two must answer identically -- MinClose is len(Finish) -- which is why the cases below are
// the switch in Finish rather than a second reading of JSON's grammar.
func (s *State) finishLen() int {
	if s.done {
		// An empty suffix: a complete document needs nothing.
		return 0
	}
	if s.need > 0 || s.esc || s.hexLeft > 0 {
		// Half a character, an escape, or a \u sequence: no suffix is decided yet. Finish
		// returns nil for these, and so does this.
		return -1
	}
	n := len(s.stack)
	switch s.next {
	case classLiteral:
		n += len(s.lit) - s.litAt
	case classNumber:
		if !s.numCanEnd() {
			// A fraction or exponent still owes a digit, and '0' is the shortest one.
			n++
		} else if n == 0 {
			// A top-level number that may be complete: Finish has nothing to append and no
			// container to close, so it returns nil rather than an empty suffix -- the number
			// may still continue, and only a byte that cannot continue it proves it ended.
			return -1
		}
	case classString:
		n++
		if s.key {
			// A member name owes ':' and a value before any closer.
			n += 5
		}
	case classColon:
		n += 5
	case classValue:
		n += 4
	case classKey:
		if s.afterComma {
			// A comma between members needs a member, and the shortest one is the empty name.
			n += 7
		}
	}
	return n
}

// minFinishTokens reports the fewest tokens that can still complete the document from s, counting
// each byte a repair or an ending needs as one token, or -1 when no suffix can complete it.
//
// This is the budget side of Mask.Allowed, and the rules are the ones Allowed's comments state:
// a non-negative finishLen is its own count (a suffix of n bytes costs at most n tokens, because
// every token emits at least one byte); a negative one means the state owes the bytes of a
// half-written escape or character, which have to be charged before the repaired state's ending.
// The one state where a negative finishLen is not "bytes owed" is a top-level number that may
// already be complete: it needs one further token to end, not zero and not a suffix.
func (s *State) minFinishTokens() int {
	if n := s.finishLen(); n >= 0 {
		return n
	}
	if s.need == 0 && !s.esc && s.hexLeft == 0 {
		return 1
	}
	owed := s.need + s.hexLeft
	if s.esc {
		owed++
	}
	// The repairs are 0x80 continuation bytes, '0' hex digits and one escaped byte. A repaired
	// character is only valid if its last continuation byte completes a code point UTF-8 can
	// carry: a 0xF5-0xF7 start byte builds a rune past U+10FFFF, so no repair exists and the
	// token that entered the state has to be refused.
	if s.need > 0 && !validRune(s.runeSoFar<<(6*uint(s.need))) {
		return -1
	}
	repaired := *s
	repaired.need, repaired.hexLeft = 0, 0
	repaired.esc = false
	if n := repaired.finishLen(); n >= 0 {
		return owed + n
	}
	return -1
}

// numCanEnd reports whether the number read so far is a complete one.
func (s *State) numCanEnd() bool {
	switch s.num {
	case numZero, numInt, numFrac, numExpVal:
		return true
	}
	return false
}

// Finish returns the shortest suffix that completes the document, or nil when none can.
//
// This is what a constrained decoder emits when the token budget runs out inside a structure.
// Without it a reply cut at max_tokens is a prefix that does not parse, and a caller who asked
// for "guaranteed valid JSON" gets a json.loads exception somewhere far from the request that
// caused it. The suffix never invents content: it closes what is open and fills the value
// positions a closer cannot skip.
//
// nil is returned for the states only more input can leave: a character cut in half, an escape
// in progress, a literal that never finished, a number still owed digits. Stopping in one of
// those is legal in the middle of a reply and impossible to end on, which is what MinClose
// turning negative records -- and the mask keeps the budget from expiring in one.
func (s *State) Finish() []byte {
	if s.done {
		// An empty slice rather than nil: nil means "no suffix can complete this", and a
		// complete document is the opposite of that. MinClose wraps Finish, so confusing the
		// two made a finished reply report -1 bytes of remainder.
		return []byte{}
	}
	if s.need > 0 || s.esc || s.hexLeft > 0 {
		// Half a character, an escape, or a \\u sequence. Appending bytes here would mean
		// choosing what the model was about to say, so these are the states the mask must
		// keep the budget from expiring in.
		return nil
	}

	// Every state below has a shape the grammar has already decided, so a shortest legal
	// continuation exists. Three rules cover all of them:
	//
	//   - A half-read literal or number is finished the only way it can be: the literal's
	//     remaining letters, or a '0' for a fraction or exponent still owed a digit. Those are
	//     not choices, because no other byte is legal there.
	//   - A value the grammar is waiting for becomes null, the shortest JSON value.
	//   - Then every open container closes, outermost last.
	var out []byte
	switch s.next {
	case classLiteral:
		out = append(out, s.lit[s.litAt:]...)
	case classNumber:
		if !s.numCanEnd() {
			out = append(out, '0')
		}
	case classString:
		out = append(out, '"')
		if s.key {
			// A member name owes ':' and a value before any closer.
			out = append(out, ':', 'n', 'u', 'l', 'l')
		}
	case classColon:
		out = append(out, ':', 'n', 'u', 'l', 'l')
	case classValue:
		// A comma was just written, so a value has to follow before the container can close.
		out = append(out, 'n', 'u', 'l', 'l')
	case classKey:
		if s.afterComma {
			// The same, one level up: a comma between members needs a member, and the
			// shortest member is the empty name.
			out = append(out, '"', '"', ':', 'n', 'u', 'l', 'l')
		}
	}
	for i := len(s.stack) - 1; i >= 0; i-- {
		if s.stack[i].object {
			out = append(out, '}')
		} else {
			out = append(out, ']')
		}
	}
	return out
}

// isHexDigit reports whether b is one of the sixteen hex digits.
//
// It answers whether, not which: a \u escape's value is never used. JSON does not require the
// four digits to name a character UTF-8 can carry -- encoding/json accepts an unpaired surrogate
// and replaces it -- so the grammar only has to see the digits arrive.
func isHexDigit(b byte) bool {
	switch {
	case b >= '0' && b <= '9':
		return true
	case b >= 'a' && b <= 'f':
		return true
	case b >= 'A' && b <= 'F':
		return true
	}
	return false
}

// validRune rejects the code points UTF-8 cannot carry as a character: surrogates and values
// past U+10FFFF.
//
// Overlong encodings are not rejected here, and this comment used to say they were. It claimed
// the function also caught "overlong encodings that a length check alone would let through",
// while the check is on the decoded value alone: `C0 80` decodes to U+0000 and passes. Measured
// 2026-12-10, the grammar accepts `"\xC0\x80"`, `"\xE0\x80\xAF"`, `"\xF0\x80\x80\xAF"` and
// `"\xC1\xBF"` inside strings -- and encoding/json accepts every one of them too, decoding each
// to replacement characters. Nothing observable depends on rejecting them, which is why this is
// a comment correction rather than a behaviour change: a reply that reaches this layer came from
// a vocabulary whose byte pieces are concatenated, and a client that parses it with any standard
// decoder sees exactly what this grammar allowed.
func validRune(r rune) bool {
	return r <= utf8.MaxRune && (r < 0xD800 || r > 0xDFFF)
}
