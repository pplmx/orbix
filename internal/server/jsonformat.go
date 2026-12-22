package server

import (
	"bytes"
	"encoding/json"
	"errors"

	"github.com/pplmx/orbix/internal/jsongrammar"
)

// jsonConstraint keeps a reply parseable as JSON.
//
// It is the server's half of constrained decoding: internal/jsongrammar decides what the grammar
// permits and internal/engine carries the mask to the sampler, while this file does the one thing
// neither of them can: turn the tokenizer's vocabulary into the bytes and the index a mask needs.
// The closing bytes a stopped reply needs are derived from the text by closeJSON, below.
//
// # Why the vocabulary comes from here
//
// The mask needs each token's bytes, and only the tokenizer knows them: a byte-level piece
// unescapes, a SentencePiece marker folds into a space, a control token contributes nothing. That
// conversion is the same one Decode does, which is why it is taken from PieceBytes rather than
// re-derived -- a second spelling of it would drift from the first the moment a tokenizer gained a
// family.
//
// # Why it is built once per server
//
// Both halves depend only on the loaded tokenizer, which a Server is given at construction and
// never replaces: this server has no hot model swap, so the byte view and the trie over it cannot
// change while it runs. Building them per request paid for a fact that never changed -- measured
// on a 152k vocabulary, the index construction is 14.6ms and 10.7MB, against 0.33ms for one Apply
// at the start of a document. jsonVocabulary therefore builds them once behind a sync.Once, and
// every constrained request (and every choice of a best_of request) builds only a mask.
//
// The split is safe because jsongrammar states the contract the cache needs: an Index is
// immutable after NewIndex and safe for concurrent use, while each Mask owns its parser position
// and scratch buffers. Concurrent requests read one shared index and never write it.
type jsonConstraint struct {
	mask *jsongrammar.Mask
}

// newJSONConstraint returns a constraint over the server's loaded vocabulary.
func (s *Server) newJSONConstraint() *jsonConstraint {
	return &jsonConstraint{mask: jsongrammar.NewMaskWithIndex(s.jsonVocabulary())}
}

// jsonVocabulary returns the cached token-id → bytes view and the trie built over it.
//
// The first caller builds and publishes both through sync.Once; concurrent callers wait for it and
// then read the published index, so no lock is taken on the steady-state path. The returned Index
// is shared and must not be modified -- NewIndex's contract -- and the byte slices are the
// tokenizer's own renderings, only read.
func (s *Server) jsonVocabulary() *jsongrammar.Index {
	s.jsonOnce.Do(func() {
		vocabSize := s.eng.Model().Config().VocabSize
		bytes := make([][]byte, vocabSize)
		for id := range vocabSize {
			bytes[id] = s.tok.PieceBytes(int32(id))
		}
		s.jsonIndex = jsongrammar.NewIndex(bytes)
	})
	return s.jsonIndex
}

// Mask applies the grammar to one row of logits.
func (c *jsonConstraint) Mask(logits []float32, remaining int) int {
	// remaining is the engine's own count of the tokens this reply may still use, so the mask
	// bounds the ending by the budget the sampler is actually spending rather than by a second
	// copy of max_tokens kept here -- a copy that would be wrong for any sequence the engine
	// ended early, for a stop string or a closed document.
	return c.mask.Apply(logits, remaining)
}

// Accept feeds the chosen token to the grammar.
func (c *jsonConstraint) Accept(token int32) {
	c.mask.Accept(token)
}

// Satisfied reports that the document is complete.
func (c *jsonConstraint) Satisfied() bool { return c.mask.Complete() }

// checkEchoWithJSON refuses the one pair of fields that cannot both be honoured.
//
// echo puts the prompt ahead of the generated text; json_object constrains only the generated part
// to be a JSON document. Together the reply is the prompt concatenated with that document --
// measured "prompt textnull" -- which does not parse whatever the document says, and no closing
// bytes can repair a prefix that is already outside it.
//
// Refused by name rather than served as text that breaks the guarantee the request asked for: a
// caller who set response_format is going to hand the reply to a JSON parser, and learning it there
// is worse than being told here. The message names both fields so a client knows which to drop,
// and each one alone still works, which is what the test's controls pin.
//
// This lives beside checkJSONObjectResponse rather than in the handler because it is a statement
// about what the JSON constraint can promise, which is this file's subject.
func checkEchoWithJSON(req completionRequest) error {
	if req.Echo == nil || !*req.Echo || !wantsJSON(req.ResponseFormat) {
		return nil
	}
	return newParamError("echo", "unsupported_parameter",
		"echo and response_format json_object cannot be combined: echo puts the prompt ahead of "+
			"the generated text, and only the generated text is constrained to be JSON, so the "+
			"reply would be the prompt followed by a JSON document and would not parse; drop echo "+
			"to get a parseable reply, or drop response_format to get the prompt back")
}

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
	if len(raw) == 0 || bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		// An explicit null is the absent field, as it is for every other optional member
		// (temperature, top_p, suffix, echo, max_tokens). Left to the unmarshal below it
		// would decode to an empty type and be refused as an unknown response_format, which
		// is an answer about a value the caller never sent.
		return nil
	}
	var f struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(raw, &f); err != nil {
		var te *json.UnmarshalTypeError
		if errors.As(err, &te) {
			if te.Field == "" {
				// The value itself is not an object: a number, array, string, boolean or null.
				return newParamError("response_format", "invalid_type",
					"response_format must be an object, but it is %s",
					jsonValueTypeName(raw))
			}
			// The object's "type" member arrived with the wrong JSON type. A null there
			// decodes to the empty string with no error, so this only names a non-string.
			return newParamError("response_format."+te.Field, "invalid_type",
				"response_format.%s must be a string, but it is %s",
				te.Field, jsonTypeName(te.Value))
		}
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
//
// The two false returns cannot be reached from a request. Both handlers run
// checkJSONObjectResponse first, and that rejects a response_format which is absent-but-nonempty,
// not an object, or missing a string type -- so by the time this runs, raw is either empty or
// decodes, and flipping either return changes nothing a request can observe.
//
// They stay because this function is also called from tests and could be called from a future
// path that skips the check; a version that assumed valid input would panic on `"type":123`.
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
func closeJSON(text string) string { return text + jsonSuffix(text) }

// jsonSuffix returns the bytes that close text, or "" when it already ends on a whole document or
// cannot be parsed at all.
//
// It is the half of closeJSON the streaming path needs: a streamed reply has already sent its
// chunks, so it cannot be handed a new whole text -- it needs the bytes that go after what it
// sent, as one more chunk. Splitting it here rather than deriving the suffix twice keeps the two
// paths on one rule; the blocking path is the identity "text plus what it owes".
//
// The streaming path has to call it at all because the mask refuses to spend a token on bytes a
// closer can say for free, so a small budget leaves the document open by construction. Without
// this the two transports disagreed about the same request: measured on /v1/completions with
// max_tokens 1, the blocking body was "null" and parsed while the streamed text was "" and did
// not, and budgets 2 and 3 failed the same way on both endpoints.
//
// It runs once, at the end, rather than per chunk: the suffix belongs to the finished document,
// and closing mid-stream would put bytes in a chunk the grammar had not yet reached.
func jsonSuffix(text string) string {
	var st jsongrammar.State
	for i := range len(text) {
		if !st.Step(text[i]) {
			// Bytes that violate the grammar mean this text is not the reply the mask produced,
			// so there is nothing honest to append.
			return ""
		}
	}
	return string(st.Finish())
}
