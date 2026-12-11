package jsongrammar

import (
	"encoding/json"
	"math"
	"testing"
)

// vocabFrom spells a vocabulary the way a byte-level model does: one token per byte, so a
// document can be built a byte at a time, plus a few multi-byte tokens that straddle the
// interesting boundaries.
//
// The real fixture vocabulary in internal/gguftest has no brace, quote, colon or digit at all and
// relies on its 256 byte fallbacks, which is why this feature is written over bytes rather than
// over tokens. A test with the real vocabulary belongs at the engine level; here the point is the
// mask's own arithmetic, so the alphabet is made explicit.
func vocabFrom(extra ...string) [][]byte {
	out := make([][]byte, 0, 256+len(extra))
	for i := range 256 {
		out = append(out, []byte{byte(i)})
	}
	for _, s := range extra {
		out = append(out, []byte(s))
	}
	return out
}

// TestMaskKeepsEveryStepParseable is the mask's contract, measured by generating.
//
// It walks a deterministic "sampler" that takes the lowest allowed token id each time, builds a
// document token by token, closes it, and requires encoding/json to read the result. That is the
// only assertion that matters for response_format: the reply either parses or the promise the
// endpoint makes is false.
//
// The walk is driven by the mask rather than by a model, which is deliberate: a model's output
// would make the test about the weights. What is under test is that *any* sequence of allowed
// tokens, ended by Close, is a valid document -- so a greedy walk over the allowed set is a proof
// for that set as a whole.
func TestMaskKeepsEveryStepParseable(t *testing.T) {
	m := NewMask(vocabFrom("{\"", "\":", "\",\"", "\"a\"", "true", "null", "[1,2]"))

	// A budget generous enough that the mask never has to close early; the closing behaviour is
	// covered by its own test below.
	var doc []byte
	for step := range 40 {
		if m.Complete() {
			break
		}
		allowed := -1
		for id := range 256 + 7 {
			if m.Allowed(int32(id), 40-step) {
				allowed = id
				break
			}
		}
		if allowed < 0 {
			t.Fatalf("no token is allowed at step %d of %q, but the document is unfinished",
				step, doc)
		}
		id := int32(allowed)
		if !m.Accept(id) {
			t.Fatalf("the mask allowed token %d and then refused it", id)
		}
		doc = append(doc, m.bytes[id]...)
	}

	doc = append(doc, m.Close()...)
	var v any
	if err := json.Unmarshal(doc, &v); err != nil {
		t.Fatalf("the generated document %q does not parse: %v", doc, err)
	}
}

// TestMaskRefusesTokensThatBreakTheDocument checks the other direction: the mask is what stops a
// model from saying something unparseable in the first place.
func TestMaskRefusesTokensThatBreakTheDocument(t *testing.T) {
	m := NewMask(vocabFrom())
	// At the start a document must be an object, array, string, number or literal; a closing
	// brace cannot begin one.
	if m.Allowed('}', 100) {
		t.Errorf("'}' is allowed at the start of a document")
	}
	if !m.Allowed('{', 100) {
		t.Fatalf("'{' is refused at the start of a document")
	}
	if err := m.Accept('{'); !err {
		t.Fatalf("'{' was refused after being allowed")
	}
	// Inside an empty object the next byte may be a closing brace or a quote for the first
	// member's name, and nothing else.
	if m.Allowed('1', 100) {
		t.Errorf("a digit is allowed where an object member name is required")
	}
	if !m.Allowed('}', 100) {
		t.Errorf("'}' is refused as the end of an empty object")
	}

	// A control token emits no bytes, so allowing it would let the reply spin forever without
	// the grammar advancing.
	empty := NewMask([][]byte{{}, []byte("{")})
	if empty.Allowed(0, 100) {
		t.Errorf("a token with no bytes is allowed; the grammar could never advance past it")
	}
}

// TestMaskClosesUnderATightBudget is the promise at max_tokens.
//
// A reply cut mid-object would be a prefix, and a caller reading "guaranteed valid JSON" would get
// an exception from json.loads far from the request that caused it. The mask's budget rule refuses
// any step that would leave no room to close, so the last allowed token is one that lets Close
// finish the document within the budget.
func TestMaskClosesUnderATightBudget(t *testing.T) {
	for budget := 1; budget <= 8; budget++ {
		m := NewMask(vocabFrom())
		var doc []byte
		for step := range budget {
			remaining := budget - step
			// Prefer opening a structure: the interesting case is a budget that runs out
			// with nesting still open.
			chosen := -1
			for _, cand := range []byte(`{"a":1}`) {
				if m.Allowed(int32(cand), remaining) {
					chosen = int(cand)
					break
				}
			}
			if chosen < 0 {
				// Nothing may extend it; the reply has to end here.
				break
			}
			_ = m.Accept(int32(chosen))
			doc = append(doc, byte(chosen))
		}
		doc = append(doc, m.Close()...)
		var v any
		if err := json.Unmarshal(doc, &v); err != nil {
			t.Fatalf("budget %d produced %q, which does not parse: %v", budget, doc, err)
		}
	}
}

// TestMaskRefusesAStepThatCannotBeClosed pins the bound with a truth table.
//
// Allowed(id, after) asks: if this token is emitted, can the document still be closed within the
// `after` tokens that follow? Each case below is one row of that question, written out because
// the convention itself is the thing that was wrong twice -- the arithmetic is trivial once the
// meaning of the argument is fixed, and impossible to trust while it is not.
func TestMaskRefusesAStepThatCannotBeClosed(t *testing.T) {
	cases := []struct {
		name  string
		setup string
		tok   byte
		after int
		want  bool
	}{
		// Opening a container owes a closer: one byte, so one token suffices.
		{"open brace, one token after", "", '{', 1, true},
		{"open brace, none after", "", '{', 0, false},
		// A digit is refused with no room left, and the reason is not the closers: after a
		// digit the parser is still inside a number, because `1` may be the whole value or the
		// start of `1.5`, so no suffix can be written that is certain to be right. The mask is
		// conservative by construction -- it reasons from what the bytes could still become.
		{"digit, none after", "", '1', 0, false},
		{"digit, one after", "", '1', 1, true},
		// A value inside an object still owes '}': one byte, one token.
		{"value then one closer", `{"a":`, '1', 1, true},
		{"value then no closer", `{"a":`, '1', 0, false},
		// Two containers open: a value needs two closers, so two bytes.
		{"value, two closers owed", `{"a":[`, '1', 2, true},
		{"value, one token for two closers", `{"a":[`, '1', 1, false},
		// A closer that ends both containers needs nothing after it.
		{"closer ends everything", `{"a":[1`, ']', 0, false},
		{"closer then brace", `{"a":[1`, ']', 1, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			m := NewMask(vocabFrom())
			for i := range len(c.setup) {
				if !m.Accept(int32(c.setup[i])) {
					t.Fatalf("setup byte %q refused", c.setup[i])
				}
			}
			if got := m.Allowed(int32(c.tok), c.after); got != c.want {
				t.Fatalf("Allowed(%q, after=%d) = %v, want %v (state: %s)",
					c.tok, c.after, got, c.want, m.State().String())
			}
		})
	}
}

// TestApplyMasksTheWholeRow checks what goes into the sampler's logits.
//
// The forbidden entries must be -Inf rather than a large negative number: the sampler takes a
// log-softmax over the row, and a finite sentinel turns into a small positive probability after
// the temperature division, which is how a forbidden token gets chosen at high temperature.
func TestApplyMasksTheWholeRow(t *testing.T) {
	m := NewMask(vocabFrom())
	logits := make([]float32, 256)
	for i := range logits {
		logits[i] = 1
	}
	n := m.Apply(logits, 100)
	if n == 0 {
		t.Fatalf("Apply allowed no token at the start of a document")
	}
	if logits['}'] != float32(math.Inf(-1)) {
		t.Errorf("a forbidden logit is %v, want -Inf", logits['}'])
	}
	if logits['{'] != 1 {
		t.Errorf("an allowed logit was rewritten to %v", logits['{'])
	}

	// A row longer than the vocabulary is masked to the end rather than left as candidates.
	long := make([]float32, 300)
	for i := range long {
		long[i] = 1
	}
	m.Apply(long, 100)
	for i := 256; i < 300; i++ {
		if long[i] != float32(math.Inf(-1)) {
			t.Errorf("logit %d past the vocabulary is %v, want -Inf", i, long[i])
		}
	}
}

// TestApplyReportsZeroWhenStuck checks the signal a caller needs to close instead of sampling.
//
// It is reachable: a budget of zero leaves nothing to finish with, so every candidate is refused
// and the caller has to emit Close rather than draw a token.
func TestApplyReportsZeroWhenStuck(t *testing.T) {
	m := NewMask(vocabFrom())
	logits := make([]float32, 256)
	if n := m.Apply(logits, 0); n != 0 {
		t.Fatalf("Apply with an exhausted budget allowed %d tokens; every one of them would "+
			"produce a document that cannot be closed", n)
	}
}

// TestAcceptFollowsTheBytesThatWereEmitted checks that the mask tracks a reply it did not drive.
//
// The engine samples with a mask, but the mask is also fed the tokens that actually came out.
// Accepting a token the mask would have refused keeps the two in step rather than desynchronising
// them -- a stop string or a cancellation can end a reply in the middle of a token.
func TestAcceptFollowsTheBytesThatWereEmitted(t *testing.T) {
	m := NewMask(vocabFrom())
	for _, b := range []byte(`{"a":`) {
		if !m.Accept(int32(b)) {
			t.Fatalf("setup byte %q refused", b)
		}
	}
	if m.Complete() {
		t.Fatalf("the document is complete before its value")
	}
	// An illegal byte is consumed rather than ignored, and reported.
	if m.Accept(int32(';')) {
		t.Errorf("';' was reported legal where a value is required")
	}
	// The position must still be exactly where it was: the illegal byte changed nothing.
	if m.Complete() {
		t.Errorf("the illegal byte completed the document")
	}
	if !m.Accept(int32('1')) {
		t.Fatalf("a legal byte after an illegal one was refused")
	}
	if !m.Accept(int32('}')) {
		t.Fatalf("the closing brace was refused")
	}
	if !m.Complete() {
		t.Errorf("the document is not complete after its closing brace")
	}
}

// TestResetStartsOver checks the reuse the mask is built for: one mask per engine, reset between
// requests rather than allocated per request.
func TestResetStartsOver(t *testing.T) {
	m := NewMask(vocabFrom())
	for _, b := range []byte(`{"a":1}`) {
		if !m.Accept(int32(b)) {
			t.Fatalf("setup byte %q refused", b)
		}
	}
	if !m.Complete() {
		t.Fatalf("setup did not complete")
	}
	m.Reset()
	if m.Complete() {
		t.Errorf("Reset left the mask complete")
	}
	if !m.Accept(int32('{')) {
		t.Errorf("Reset left the mask somewhere a '{{' is illegal")
	}
}

// TestEveryBudgetProducesAParseableReply is the end-to-end property of the feature, measured
// across the whole range of budgets rather than at one convenient value.
//
// A reply is: whatever the mask allows, for at most max_tokens steps, then Close(). The promise
// response_format makes is that the result is a JSON document, and it has to hold for a budget of
// one as much as for a budget of a thousand. The budget-of-one case is the one that was broken
// when this test was written: the mask refused every token because opening a brace owes a closer,
// the sequence produced the empty string, and the empty string does not parse. The exception that
// fixes it is Allowed's last-token rule, and this is the test that would catch its removal.
//
// The walk is greedy over the allowed set, not random, so the result is deterministic -- but the
// property does not depend on the choice: every allowed step preserves finishability, which is
// what the mask's contract says and what makes a single walk sufficient evidence.
func TestEveryBudgetProducesAParseableReply(t *testing.T) {
	m := NewMask(vocabFrom())
	for budget := 1; budget <= 24; budget++ {
		m.Reset()
		var doc []byte
		for steps := range budget {
			remaining := budget - steps
			chosen := -1
			for id := range 256 {
				if m.Allowed(int32(id), remaining-1) {
					chosen = id
					break
				}
			}
			if chosen < 0 {
				break
			}
			m.Accept(int32(chosen))
			doc = append(doc, byte(chosen))
		}
		doc = append(doc, m.Close()...)
		var v any
		if err := json.Unmarshal(doc, &v); err != nil {
			t.Errorf("max_tokens=%d produced %q, which does not parse: %v", budget, doc, err)
		}
	}
}

// TestAllowedAndAcceptGuardTheirArguments covers the four comparisons that decide whether an id
// is addressable at all, each on its own boundary.
//
// Driving Allowed and Accept with ids well inside the vocabulary and a budget above zero leaves
// every one of them untested: `< 0` can become `<= 0`, `>= len` can become `> len`, and
// `after < 0` can become `after <= 0` with the suite green. The first and third are wrong
// answers; the second is a panic, because `m.bytes[id]` one past the end indexes out of range.
// Which one a caller meets depends on the vocabulary, not on anything a test with a 256-byte
// alphabet would show by accident.
//
// Token 0 is the boundary worth exercising rather than id 1: a vocabulary's first entry is a real
// token and a legal one here, so a `<= 0` mistake rejects it. The old suite could not see that
// because vocabFrom's entry 0 is a NUL byte, which no position in a JSON document accepts, so
// refusing it looked correct.
func TestAllowedAndAcceptGuardTheirArguments(t *testing.T) {
	// A two-entry vocabulary whose first token is legal at the start of a document. With
	// vocabFrom, token 0 emits NUL and is refused by the grammar rather than by the bounds.
	small := NewMask([][]byte{{'{'}, {'}'}})
	if !small.Allowed(0, 10) {
		t.Error("Allowed refused token 0, which opens an object; the id lower bound rejects a " +
			"legal token when it is written as <= 0")
	}
	if !small.Accept(0) {
		t.Error("Accept refused token 0 for the same reason")
	}

	// One past the last id. Allowed has to answer false; Accept has to answer false too, since
	// the only other option is reading m.bytes[id] out of range.
	one := NewMask([][]byte{{'{'}})
	if one.Allowed(1, 10) {
		t.Error("Allowed accepted id 1 in a one-entry vocabulary")
	}
	if one.Accept(1) {
		t.Error("Accept accepted id 1 in a one-entry vocabulary; it would index out of range")
	}
	if one.Allowed(-1, 10) {
		t.Error("Allowed accepted a negative id")
	}
	if one.Accept(-1) {
		t.Error("Accept accepted a negative id")
	}

	// A complete document is the state where a zero budget is not the same as a negative one:
	// trailing whitespace is part of a JSON text, so it is legal with nothing left to spend,
	// while the budget itself must not be negative. Writing the bound as `after <= 0` refuses
	// the whitespace a model may legitimately end on.
	done := NewMask(vocabFrom())
	for _, b := range []byte(`{}`) {
		if !done.Accept(int32(b)) {
			t.Fatalf("setup byte %q refused", b)
		}
	}
	if !done.Complete() {
		t.Fatalf("setup did not complete the document")
	}
	if !done.Allowed(' ', 0) {
		t.Error("Allowed refused a trailing space with no budget left, on a document that is " +
			"already complete")
	}
	if done.Allowed('{', -1) {
		t.Error("Allowed accepted a negative budget")
	}
}

// TestMaskRefusesAStepThatLeavesAnUnfinishableState pins the negative-MinClose half of the budget
// rule.
//
// A token that lands mid-character or mid-escape is admitted only when the budget covers the bytes
// still owed plus the closing quote. Each of those bytes may need a token of its own, so the count
// is an upper bound rather than an exact one: a vocabulary whose pieces carry several bytes loses a
// step it could have taken. That is the side to err on -- refusing a legal token changes which
// bytes are sampled, while admitting one the budget cannot repair ends the sequence on a state
// Finish cannot close; see TestAnOpenEscapeIsRefusedWithoutRoomToRepairIt.
func TestMaskRefusesAStepThatLeavesAnUnfinishableState(t *testing.T) {
	// Inside a string, 0xE4 opens a three-byte character: the state after it owes two more bytes
	// and no suffix can complete it, which is MinClose -1.
	tok := int32(0xE4)
	for _, c := range []struct {
		after int
		want  bool
		why   string
	}{
		{0, false, "no budget is left to finish the character, so the reply would end mid-rune"},
		{1, false, "one token writes the continuation bytes and leaves no room for the quote"},
		{2, false, "the two bytes are owed, and the quote needs a third token of its own"},
		{3, true, "one token per owed byte and one for the quote is enough"},
		{4, true, "more budget than needed is still enough"},
	} {
		m := NewMask(vocabFrom())
		if !m.Accept('"') {
			t.Fatal("the opening quote was refused")
		}
		if got := m.Allowed(tok, c.after); got != c.want {
			t.Errorf("Allowed(0xE4, after=%d) = %v, want %v: %s", c.after, got, c.want, c.why)
		}
	}

	// The budget-of-one case the comment beside the rule describes: a token whose own bytes are
	// the whole document leaves MinClose 0, not a negative number, so it is admitted with nothing
	// left to spend. Without this the narrowest budget could not produce any document at all.
	m := NewMask(vocabFrom("null"))
	if got := m.Allowed(int32(256), 0); !got {
		t.Error("the `null` token is refused with a budget of one, though it completes the " +
			"document by itself")
	}
}

// TestStateDescribesTheMasksPosition covers the diagnostic Allowed's failure message prints.
//
// State has no production caller and reads 0% in `just coverage`, because its one use is inside a
// Fatalf that a green run never reaches -- which is exactly the shape a broken diagnostic hides
// in. The message it produces is what tells a reader whether a verdict was wrong or the setup was,
// so it is worth one assertion that it says something true about where the mask is.
func TestStateDescribesTheMasksPosition(t *testing.T) {
	m := NewMask(vocabFrom())
	if got := m.State().String(); got != "expecting a value" {
		t.Errorf("a fresh mask describes itself as %q; the start of a document expects a value", got)
	}
	for _, b := range []byte(`{"a":`) {
		if !m.Accept(int32(b)) {
			t.Fatalf("setup byte %q refused", b)
		}
	}
	if got := m.State().String(); got != "expecting a value" {
		t.Errorf("after %q the mask describes itself as %q, but a member value is what is owed",
			`{"a":`, got)
	}
	// The state is the mask's own, not a snapshot taken at construction: Reset has to move it
	// back, which is the property a caller reporting a failure depends on after a retry.
	for _, b := range []byte(`1}`) {
		m.Accept(int32(b))
	}
	if !m.State().Complete() {
		t.Fatalf("the mask is not complete after %q", `{"a":1}`)
	}
	if got := m.State().String(); got != "a complete document" {
		t.Errorf("a complete document describes itself as %q", got)
	}
	m.Reset()
	if got := m.State().String(); got != "expecting a value" {
		t.Errorf("after Reset the mask describes itself as %q; it did not return to the start", got)
	}
}

// TestTopLevelNumberIsAcceptedAndNeverComplete pins a consequence of the conservative mask.
//
// The mask refuses a top-level digit when no budget remains, because `1` may be the whole
// document or the start of `1.5` and no suffix is certain to be right. With budget left the digit
// is allowed -- and then Complete stays false for ever: a number ends only when the parser sees
// the byte after it, and a top-level number has no byte after it. true and "x" do not have this
// problem, because a literal and a string know they are finished on their own last byte.
//
// The state is reachable: jsonConstraint.Satisfied is Mask.Complete, so a reply that begins with
// a digit leaves the mask unable to report satisfaction and generation runs to max_tokens while
// the text has been valid JSON for a while. Nothing here changes that; the mask's conservatism is
// deliberate and this test says what it costs, so a later change to the top-level rule has to
// decide about this case on purpose rather than discover it.
func TestTopLevelNumberIsAcceptedAndNeverComplete(t *testing.T) {
	m := NewMask(vocabFrom())
	// A digit is allowed while the reply still has budget to spare.
	if !m.Allowed('1', 20) {
		t.Fatalf("a top-level digit was refused with budget remaining")
	}
	if !m.Accept('1') {
		t.Fatalf("Accept refused the digit the mask just allowed")
	}
	if m.Complete() {
		t.Errorf("Complete() is true after a single top-level digit; a number cannot be known " +
			"to have ended without a byte after it")
	}
	// MinClose is the observable part: -1 says no suffix can leave this state, which is what
	// keeps Complete false and what makes the reply run to max_tokens. A change that taught
	// Finish to accept a top-level number would move this to 0, and that is the change this
	// assertion is here to make visible.
	if got := m.State().MinClose(); got != -1 {
		t.Errorf("MinClose() after a top-level digit = %d, want -1; a non-negative value means "+
			"the mask now believes it can end here, and the two tests around this one about "+
			"budget describe the old reading", got)
	}
	// And the reply cannot progress out of the number: every non-digit byte is refused.
	for _, b := range []byte{' ', '\n', '}', ',', '"', 'x'} {
		if m.Allowed(int32(b), 20) {
			t.Errorf("byte %q is allowed after a top-level digit; nothing may follow the number, "+
				"so a reply that starts this way cannot end", b)
		}
	}
	// A digit still is, which is the loop the reply is stuck in.
	if !m.Allowed('2', 20) {
		t.Errorf("a second digit is refused, so the deadlock this test describes has changed")
	}
}

// TestMaskRefusesACloseWhereAValueIsOwed pins the object-side sibling of the empty-array case.
//
// `[` is a value position that may close, because an empty array is a document. `{"a":` is also a
// value position, and it may not: a member without a value is not JSON. The grammar used to admit
// '}' from that state, so `{"a":}` was reported complete and the mask handed it to the sampler as
// a legal ending -- text that encoding/json rejects, from the one feature whose promise is that
// every reply parses.
//
// This is the mask-level assertion rather than only the grammar-level one in
// TestRefusesWhatCannotBePrefixed, because the contract broken was the mask's: a decoder that
// obeys Allowed has to produce a document that parses.
func TestMaskRefusesACloseWhereAValueIsOwed(t *testing.T) {
	// Byte tokens for `{`, `"a":` spelled out, and `}` rather than vocabFrom's single-byte
	// fallbacks, so the three steps read as the document they build.
	m := NewMask([][]byte{
		[]byte("{"),
		[]byte(`"a":`),
		[]byte("}"),
		[]byte("null"),
		[]byte("]"),
	})
	if !m.Accept(0) || !m.Accept(1) {
		t.Fatal("`{` or `\"a\":` was refused, so the state under test was never reached")
	}
	if m.Allowed(2, 5) {
		t.Error("the mask allowed '}' where a member's value is owed; that document does not parse")
	}
	// The two tokens that do belong here are admitted, so the refusal above is about the brace
	// rather than about the state refusing everything.
	if !m.Allowed(3, 5) {
		t.Error("the mask refused null where a member's value is owed")
	}
	if m.Allowed(4, 5) {
		t.Error("the mask allowed ']' where a member's value is owed; the object is still open")
	}
}

// TestAnOpenEscapeIsRefusedWithoutRoomToRepairIt covers the budget rule's strict end.
//
// A one-byte vocabulary can be left with an open escape and no legal token: the escape needs a
// byte, and that byte leaves a string short of its closing quote. When nothing is allowed the
// engine finishes the sequence (ConstrainedSampler.Exhausted), Finish answers nil for the state,
// and the reply ends mid-escape -- so closeJSON cannot repair it and the reply is not JSON, which
// is the one thing response_format: json_object says cannot happen. Allowed therefore has to
// refuse the step that opens the escape rather than trust a single repairing token.
//
// The wide-piece reading -- one token carrying both the repair and the quote -- is what
// TestMaskRefusesAStepThatLeavesAnUnfinishableState used to pin. It is not wrong about pieces, but
// it cannot be relied on for a guarantee that must hold for every vocabulary.
func TestAnOpenEscapeIsRefusedWithoutRoomToRepairIt(t *testing.T) {
	m := NewMask(vocabFrom())
	if !m.Accept('"') {
		t.Fatal("the opening quote was refused")
	}
	// One token left: the escape would need a byte and then the quote, so opening it strands the
	// sampler.
	if m.Allowed('\\', 1) {
		t.Fatal("an escape was allowed with one token left, which leaves the reply closable " +
			"only if that token can write the escaped byte and the quote at once")
	}
	// With room for the byte and the quote it is admitted, so the refusal above is about the
	// budget rather than about the escape being impossible.
	if !m.Allowed('\\', 2) {
		t.Fatal("an escape was refused with two tokens left, though one byte and the closing " +
			"quote fit")
	}
}

// TestTheRepairCostGrowsWithTheOpenContainers pins the second half of the budget rule: what a
// token that lands mid-escape costs is the byte still owed *plus* everything the repaired state
// owes, which is not just the closing quote.
//
// The first version of this rule charged one token for the repair and ignored the rest, so inside
// an object a `\u` one digit short was admitted with six tokens left and the walk then had no legal
// step at all. Charging the quote alone was not enough either: a member's value or name may be
// owed, and every container is still open. Measured 2026-12-10 on the states below -- a string on
// its own needs two tokens (the escaped byte and the quote), and each nesting level adds one.
func TestTheRepairCostGrowsWithTheOpenContainers(t *testing.T) {
	for _, c := range []struct {
		prefix string
		after  int
		why    string
	}{
		{`"`, 2, "one byte for the escape and one for the quote"},
		{`{"a":"`, 3, "the value's quote and the object's brace"},
		{`{"a":{"b":"`, 4, "one more level of nesting"},
		{`{"a":[{"b":"`, 5, "an array inside the object"},
		// A member name in progress: what the repaired state owes is the rest of the name, the
		// colon, a value and the brace -- seven bytes, not the two that the nesting alone implies.
		// This is the case that separates "the containers still open" from "what Finish would
		// write": the count has to come from the state, not from the stack depth.
		{`{"a":"x","`, 8, "a name just opened, so a whole member is owed"},
	} {
		m := NewMask(vocabFrom())
		for _, b := range []byte(c.prefix) {
			if !m.Accept(int32(b)) {
				t.Fatalf("%q: refused %q", c.prefix, string(b))
			}
		}
		// One less than the cost is refused, so the assertion is about the boundary and not about
		// "eventually".
		if m.Allowed('\\', c.after-1) {
			t.Errorf("%q: an escape was admitted with %d tokens left: %s", c.prefix, c.after-1, c.why)
		}
		if !m.Allowed('\\', c.after) {
			t.Errorf("%q: an escape was refused with %d tokens left, though %s", c.prefix, c.after, c.why)
		}
	}
}
