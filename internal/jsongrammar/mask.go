package jsongrammar

import "math"

// Mask decides which vocabulary entries may be emitted next.
//
// It is the piece that turns the grammar into something a sampler can use: at every step the
// engine hands it a row of logits and the tokenizer's byte view of the vocabulary, and it sets
// every forbidden logit to negative infinity. What is left is the distribution the model would
// have had if it had only been allowed to say things that keep the reply valid.
//
// # Why the vocabulary's bytes and not its text
//
// A token is not text. A byte-level vocabulary spells one character as up to four tokens, and a
// token's own bytes may be an incomplete character -- which is precisely the state the grammar
// has to be able to sit in. MaskedTokens therefore works over []byte from the tokenizer, and a
// token that contributes no bytes at all (a control token, a piece the vocabulary marks as
// markup) is refused, because emitting it changes nothing the grammar can see and the reply
// would spin in place.
type Mask struct {
	state State
	// bytes holds each token's byte contribution, indexed by token id. It is built once from
	// the vocabulary and reused for every step of every request.
	bytes [][]byte
	// allowed is the scratch mask, reused across steps to keep a 32k-entry slice off the hot
	// path.
	allowed []bool
}

// NewMask returns a mask for a vocabulary whose token id → bytes mapping is bytes.
//
// The slice is not copied: a caller that mutates it after this call corrupts the mask. That is
// the same ownership rule Model.Logits states, and for the same reason -- copying 32k small
// slices per request would cost more than the feature is worth.
func NewMask(bytes [][]byte) *Mask {
	return &Mask{
		state:   State{},
		bytes:   bytes,
		allowed: make([]bool, len(bytes)),
	}
}

// Reset returns the mask to the start of a document.
func (m *Mask) Reset() {
	m.state = State{}
}

// State exposes the parser, which a test uses to report where a step was refused.
//
// It has no production caller: the two questions a reply path asks are answered by Complete and
// Close, which this method's return value would only duplicate. It is kept for Allowed's test,
// where a failing case has to say which position the mask was in -- a message naming the byte and
// the budget is not enough to tell a wrong verdict from a wrong setup.
func (m *Mask) State() *State { return &m.state }

// Allowed reports whether token id may be emitted next, without changing the mask.
//
// after is how many further tokens the reply may use *after* this one -- the budget left once
// this token is spent. That definition, rather than "tokens including this one", is what makes
// the bound a property of the state the token leaves behind: the question "can this document
// still be closed in after tokens, each of which emits at least one byte?" is answered by
// comparing after against the bytes the shortest ending needs. With the other convention the same
// comparison is off by one in one caller and correct in the next, which is how this function
// spent several revisions disagreeing with itself.
//
// It answers by replaying the token's bytes over a copy of the state, which is the only correct
// way to ask: a token may open a brace, close two, or straddle a number's end, and each of those
// is a change to the parser's position rather than a property of the token alone.
func (m *Mask) Allowed(id int32, after int) bool {
	if id < 0 || int(id) >= len(m.bytes) || after < 0 {
		return false
	}
	bs := m.bytes[id]
	if len(bs) == 0 {
		// A token that emits nothing would let a reply spin without the grammar advancing.
		return false
	}
	next := m.state.Clone()
	for _, b := range bs {
		if !next.Step(b) {
			return false
		}
	}
	// One further token emits at least one byte, so an ending of n bytes costs at most n tokens.
	if n := next.MinClose(); n >= 0 {
		return n <= after
	}
	// A negative MinClose means no suffix leaves this state at all: the token stopped in the middle
	// of something -- half a rune, an escape just opened, a \u short of its digits. Only a string
	// can be in one, so what has to follow is the bytes still owed and then whatever the repaired
	// state owes, which is more than the closing quote: a member's value or name, and every
	// container still open.
	//
	// Charging all of that, rather than one token for the repair as this used to, is what keeps the
	// promise end to end. A one-byte vocabulary could otherwise be left with an open escape and no
	// legal token: the escape needs a byte, the byte leaves a string short of its quote, and the
	// engine's answer to "nothing is allowed" is to finish the sequence (ConstrainedSampler.
	// Exhausted) -- so the reply would end mid-escape and closeJSON could not repair it, which is
	// the one thing response_format: json_object says cannot happen. Measured 2026-12-10 by walking
	// the mask the way a sampler does: inside one open object, a \u one digit short was admitted
	// with six tokens left and the walk then had no legal step at all.
	//
	// Counting bytes as tokens is the conservative direction. A token may write several bytes, so
	// this refuses steps a wide-piece vocabulary could have taken; refusing a legal token changes
	// which bytes are sampled, while admitting one that cannot be closed changes whether the reply
	// parses.
	// need and hexLeft cannot both be non-zero -- a \u escape accepts only hex digits, and need is
	// a multi-byte character in the middle of being spelled -- so this sum is the same as a
	// subtraction for every state that reaches it.
	owed := next.need + next.hexLeft
	if next.esc {
		owed++
	}
	if owed == 0 {
		// No bytes are owed, so this is the number the grammar will not call complete: nothing
		// has to be written, but a top-level number only ends when a token cannot continue it, so
		// stopping here would leave the reply one token short of "stop".
		return after >= 1
	}
	// The repairs are the only bytes each state accepts, so every Step below succeeds and the
	// refusals are unreachable -- they are written out because dropping the result silently would
	// leave the clone short of the state Finish is about to measure. Flipping any of them changes
	// no answer for that reason, which is why no test separates them.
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

// Accept consumes a token that was actually emitted.
//
// A token the mask would have refused is still consumed here rather than reported: the sampler
// is expected to obey the mask, and a caller that bypasses it -- by stopping early, by a
// temperature that produced an id the mask never saw -- has a reply to describe either way.
// Refusing would leave the mask out of step with the text, which is worse than a slightly wrong
// position. The return value says whether the token was legal, for a caller that wants to log it.
func (m *Mask) Accept(id int32) bool {
	if id < 0 || int(id) >= len(m.bytes) {
		return false
	}
	ok := true
	for _, b := range m.bytes[id] {
		if !m.state.Step(b) {
			// The state refuses the rest, and Step has already restored it. Stop rather than
			// keep trying bytes that would each be refused: the position is now "somewhere
			// valid", which is the best available answer.
			ok = false
			break
		}
	}
	return ok
}

// Close returns the bytes that finish the document, or nil when it cannot be finished.
//
// It has no production caller, and it is kept for the tests that use it as an observation point:
// replaying a whole reply through Accept and then asking Close is how "the bytes this mask let
// through always parse" is asserted without going through a model. The reply path does not use it
// -- internal/server's closeJSON re-derives the suffix from the reply text with State.Finish,
// because only the text is in hand on both the streamed and the blocking path.
//
// The mask's own budget rule keeps the ending short enough, so nil here means the reply was cut by
// something other than the token budget -- a stop string, cancellation -- and a caller has to
// decide whether to emit what it has.
func (m *Mask) Close() []byte { return m.state.Finish() }

// Complete reports whether a whole document has been emitted.
func (m *Mask) Complete() bool { return m.state.Complete() }

// Apply sets every forbidden logit to negative infinity and reports how many remain.
//
// The row is modified in place, which is what the engine's other masks do -- a copy per step
// would allocate once per token for a 32k vocabulary. The count is returned so a caller can tell
// a saturated distribution from a stuck one: zero means no token can continue the document, which
// happens only when the budget rule refuses every candidate, and the caller should close the
// document rather than sample.
func (m *Mask) Apply(logits []float32, remaining int) int {
	n := min(len(logits), len(m.bytes))
	allowed := 0
	for id := range n {
		// remaining counts this token, so what is left afterwards is remaining-1.
		ok := m.Allowed(int32(id), remaining-1)
		m.allowed[id] = ok
		if ok {
			allowed++
		} else {
			logits[id] = negInf
		}
	}
	// Any logits past the vocabulary belong to no token the mask can reason about, so they are
	// masked rather than left as candidates the sampler could pick.
	for id := n; id < len(logits); id++ {
		logits[id] = negInf
	}
	return allowed
}

// negInf is the value a forbidden logit takes.
//
// It is float32's negative infinity rather than a large negative number. The sampler's log-softmax
// subtracts the row's maximum and exponentiates the rest, so -inf becomes exactly probability zero,
// while a finite sentinel like -1e9 becomes a number that rounds to zero only when the rest of the
// row is large. The difference is observable: a finite sentinel survives a temperature division
// into a tiny positive probability, which is how an early version of this admitted a forbidden
// token at high temperature.
var negInf = float32(math.Inf(-1))
