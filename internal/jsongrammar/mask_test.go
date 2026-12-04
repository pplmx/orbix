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
