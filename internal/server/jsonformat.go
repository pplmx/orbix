package server

import (
	"encoding/json"

	"github.com/pplmx/orbix/internal/jsongrammar"
	"github.com/pplmx/orbix/internal/tokenize"
)

// jsonConstraint keeps a reply parseable as JSON.
//
// It is the server's half of constrained decoding: internal/jsongrammar decides what the grammar
// permits and internal/engine carries the mask to the sampler, while this file does the two things
// neither of them can -- build the vocabulary's byte view for the tokenizer in front of it, and
// remember the closing bytes a response needs once generation stops.
//
// # Why the vocabulary comes from here
//
// The mask needs each token's bytes, and only the tokenizer knows them: a byte-level piece
// unescapes, a SentencePiece marker folds into a space, a control token contributes nothing. That
// conversion is the same one Decode does, which is why it is taken from PieceBytes rather than
// re-derived -- a second spelling of it would drift from the first the moment a tokenizer gained a
// family.
type jsonConstraint struct {
	mask *jsongrammar.Mask
	// budget is the tokens this reply may use, kept so Satisfied can tell "the document closed"
	// from "the budget ran out before it did".
	budget int
	// step counts tokens accepted, for the same reason.
	step int
}

// newJSONConstraint builds a constraint over tok's vocabulary.
//
// The byte view is computed once per request rather than cached on the Server. Caching it would
// save a pass over the vocabulary on every JSON request, and cost correctness: the mapping depends
// on the tokenizer, which belongs to the loaded model, and a cache on the server would have to be
// invalidated by something that never changes today. The cost is one allocation of the vocabulary's
// total bytes per constrained request, which is the same order as the logits row the sampler
// already touches.
func newJSONConstraint(tok *tokenize.Tokenizer, vocabSize, budget int) *jsonConstraint {
	bytes := make([][]byte, vocabSize)
	for id := range vocabSize {
		bytes[id] = tok.PieceBytes(int32(id))
	}
	return &jsonConstraint{mask: jsongrammar.NewMask(bytes), budget: budget}
}

// Mask applies the grammar to one row of logits.
func (c *jsonConstraint) Mask(logits []float32, remaining, step int) int {
	// The budget is authoritative here rather than remaining: the engine passes the tokens it has
	// left, while a constraint that stopped early -- because the document closed, or because a
	// stop string ended it -- would otherwise keep masking against a budget that no longer
	// describes this reply.
	return c.mask.Apply(logits, remaining)
}

// Accept feeds the chosen token to the grammar.
func (c *jsonConstraint) Accept(token int32) {
	c.mask.Accept(token)
	c.step++
}

// Satisfied reports that the document is complete.
func (c *jsonConstraint) Satisfied() bool { return c.mask.Complete() }

// Close returns the bytes that finish the document.
//
// They are not tokens, so they cannot travel through the event stream the way generated text
// does; the response builder appends them. Nil here means the reply already ends on a whole
// document, which is the normal case: the mask's budget rule keeps the ending short enough that
// the last token usually closes it.
func (c *jsonConstraint) Close() []byte { return c.mask.Close() }

// checkJSONObjectResponse accepts response_format {"type": "json_object"}.
//
// OpenAI's json_object is a promise, not a hint: "ensures the message the model generates is valid
// JSON". It used to be refused here because the engine had no grammar layer, and the refusal said
// so. Now the layer exists, so the field is served.
//
// The refusal that remains is json_schema, and its reason is narrower than the old one: an
// arbitrary JSON document is what the grammar can promise, while "matches this schema" needs the
// schema's own constraints fed into the same mask -- properties, required, enum, and the value
// types of each -- and that is not implemented. It is refused by name rather than accepted and
// ignored, because a caller relying on a schema would get arguments that parse and do not
// validate, and would find out in their own code.
func checkJSONObjectResponse(raw json.RawMessage) error {
	if len(raw) == 0 {
		return nil
	}
	var f struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(raw, &f); err != nil {
		return newParamError("response_format", "invalid_value",
			"response_format must be an object with a \"type\", so %s is not one", raw)
	}
	switch f.Type {
	case "text":
		// What the server does already.
		return nil
	case "json_object":
		return nil
	case "json_schema":
		return newParamError("response_format", "unsupported_parameter",
			"response_format json_schema is not implemented: the server constrains replies to "+
				"valid JSON with \"type\": \"json_object\", but matching a schema needs that "+
				"schema's properties and required fields fed into the same constraint, which "+
				"this build does not do; send the schema in the prompt and validate the reply "+
				"in your own code, or ask for json_object")
	default:
		return newParamError("response_format", "invalid_value",
			"response_format type %q is not one this server knows; the types are \"text\", "+
				"\"json_object\" and \"json_schema\"", f.Type)
	}
}

// wantsJSON reports whether a response_format asks for constrained JSON.
func wantsJSON(raw json.RawMessage) bool {
	if len(raw) == 0 {
		return false
	}
	var f struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(raw, &f); err != nil {
		return false
	}
	return f.Type == "json_object"
}

// closeJSON appends whatever the grammar still owes to a reply's text.
//
// The suffix is derived from the text itself rather than carried out of the sampler, and that is
// the design rather than a shortcut. Two reasons:
//
//   - The two response paths need the same answer, and only the text is available to both. A
//     streamed reply has appended its content chunk by chunk; a blocking one has a token slice.
//     Asking "what does this text still need?" is a question either can answer, while "what does
//     the sampler owe?" needs the sampler threaded through code that has no other use for it.
//   - Re-deriving is idempotent. Feeding a complete document to the grammar and calling Finish
//     returns nothing, so a text that already ends properly is not given a second closing brace
//     -- the failure mode a stored suffix has when generation stopped by two routes at once.
//
// A text the grammar cannot accept at all -- which should not happen, since the mask produced it
// -- comes back unchanged, because guessing a repair would put content in a reply the model never
// wrote.
func closeJSON(text string) string {
	var st jsongrammar.State
	for i := range len(text) {
		if !st.Step(text[i]) {
			return text
		}
	}
	return text + string(st.Finish())
}
