package server

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strings"

	"github.com/pplmx/orbix/internal/engine"
)

// embeddingsRequest is the subset of OpenAI's embeddings request this server honours.
//
// The schema's members fall into three groups, and each is treated the way the rest of this
// package treats its own: honoured when the engine can deliver them, refused by name when it
// cannot, and ignored when they belong to another endpoint.
type embeddingsRequest struct {
	// Model is validated like every other endpoint's: a name this server does not serve is a 404
	// naming the model rather than an answer for a different one.
	Model string `json:"model"`
	// Input is the text, or a list of texts. OpenAI also allows token arrays and their nested
	// form; those are accepted here too, because a client that already has tokens has no way to
	// turn them back into text without doing this server's tokenization itself.
	Input json.RawMessage `json:"input"`
	// EncodingFormat picks the wire shape of the embedding: a JSON array of numbers, or base64
	// of their little-endian float32 bytes. Both are implemented -- base64 is what an OpenAI
	// client gets by default in the official SDKs, so refusing it would break the common case.
	EncodingFormat string `json:"encoding_format"`
	// Dimensions truncates (and renormalises) the vector. Matryoshka-trained checkpoints are
	// meant to be cut this way; a checkpoint that was not trained for it answers with a worse
	// vector, which is the caller's decision rather than this server's.
	Dimensions *int `json:"dimensions"`
	// User is OpenAI's caller-identifier member. It is ignored rather than refused: it names a
	// caller for abuse tracking, which this server does not do, and refusing it would break
	// clients that always send it while asking for nothing this engine lacks.
	User *string `json:"user"`
}

// embeddingsResponse is OpenAI's response shape.
type embeddingsResponse struct {
	Object string           `json:"object"`
	Data   []embeddingDatum `json:"data"`
	Model  string           `json:"model"`
	Usage  embeddingsUsage  `json:"usage"`
}

// embeddingDatum is one input's vector, with the index it answers.
type embeddingDatum struct {
	Object string `json:"object"`
	// Embedding is an array in the default encoding and a base64 string otherwise. It is an
	// any rather than a typed slice for that reason: the two encodings are the same field with
	// different JSON types, which the schema allows and Go's static types do not.
	Embedding any `json:"embedding"`
	Index     int `json:"index"`
}

// embeddingsUsage reports what the request cost.
//
// OpenAI's embeddings usage has only prompt_tokens and total_tokens; there is no completion
// side, because nothing is generated.
type embeddingsUsage struct {
	PromptTokens int `json:"prompt_tokens"`
	TotalTokens  int `json:"total_tokens"`
}

// handleEmbeddings answers POST /v1/embeddings.
//
// The vectors come from the model's own forward pass, pooled and normalised in internal/llama,
// so this handler is validation, encoding and error mapping -- the same split the generation
// endpoints use.
func (s *Server) handleEmbeddings(w http.ResponseWriter, r *http.Request) {
	var req embeddingsRequest
	if err := decodeJSON(w, r, &req, s.maxBodyBytes()); err != nil {
		writeDecodeError(w, err)
		return
	}
	if !s.checkModel(w, req.Model) {
		return
	}

	texts, tokens, err := s.embeddingInputs(req.Input)
	if err != nil {
		writeRequestError(w, http.StatusBadRequest, err)
		return
	}
	format, err := checkEncodingFormat(req.EncodingFormat)
	if err != nil {
		writeRequestError(w, http.StatusBadRequest, err)
		return
	}

	// Tokenized before the pass, because the prompt_tokens figure has to describe exactly the
	// ids the model sees: encoding each input twice would let a tokenizer change make the usage
	// number disagree with what was actually run.
	// Exactly one of the two is populated, which embeddingInputs guarantees: a request carrying
	// token arrays has no texts to encode and vice versa.
	count := len(texts)
	if tokens != nil {
		count = len(tokens)
	}
	sequences := make([][]int32, count)
	promptTokens := 0
	for i := range count {
		if tokens != nil {
			sequences[i] = tokens[i]
		} else {
			sequences[i] = s.tok.Encode(texts[i], true)
		}
		if len(sequences[i]) == 0 {
			writeErrorParam(w, http.StatusBadRequest,
				fmt.Sprintf("input %d encodes to no tokens", i), "input", "invalid_value")
			return
		}
		promptTokens += len(sequences[i])
	}

	if !s.checkEmbeddingWindow(w, sequences) {
		return
	}

	if err := checkDimensions(req.Dimensions, s.hiddenSize()); err != nil {
		writeRequestError(w, http.StatusBadRequest, err)
		return
	}

	// Submitted in chunks of MaxActive. The engine refuses a wider batch (each sequence holds its
	// own KV cache, so one call with every input would reserve a cache per input before the pump
	// ran), and a request with more inputs than that is split into consecutive calls rather than
	// refused: one request then holds at most MaxActive caches at a time, and a smaller paged pool
	// can still serve it over several rounds.
	chunk := max(1, s.eng.MaxActive())
	vectors := make([][]float32, 0, len(sequences))
	for start := 0; start < len(sequences); start += chunk {
		end := min(start+chunk, len(sequences))
		v, err := s.eng.Embed(r.Context(), sequences[start:end])
		if err != nil {
			s.writeEmbedError(w, r, err)
			return
		}
		vectors = append(vectors, v...)
	}

	// Applied after the pass rather than inside it: truncation is a property of the response,
	// and a checkpoint that was not trained for it (most of them) still produces a usable
	// vector for the dimensions the caller asked for.
	dim := 0
	if req.Dimensions != nil {
		dim = *req.Dimensions
	}
	data := make([]embeddingDatum, len(vectors))
	for i, v := range vectors {
		if dim > 0 && dim < len(v) {
			v = truncateAndNormalize(v, dim)
		}
		emb, err := encodeEmbedding(v, format)
		if err != nil {
			// Not the request's fault: the format it asked for was honoured, and the vector the
			// model produced is what cannot be reported. A 500 with the cause, the way an engine
			// failure is reported, rather than a parameter error blaming the caller.
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		data[i] = embeddingDatum{Object: "embedding", Embedding: emb, Index: i}
	}

	writeJSON(w, http.StatusOK, embeddingsResponse{
		Object: "list",
		Data:   data,
		Model:  s.cfg.ModelName,
		Usage:  embeddingsUsage{PromptTokens: promptTokens, TotalTokens: promptTokens},
	})
}

// embeddingInputs reads the input member into the texts to embed.
//
// OpenAI's input is four shapes: a string, a list of strings, a list of token arrays, or a single
// token array. All four are accepted, and the two token forms are used as sent rather than
// round-tripped through the tokenizer: a caller who sent tokens meant those tokens, and the
// per-entry checks below are what report an id outside the vocabulary.
func (s *Server) embeddingInputs(raw json.RawMessage) (texts []string, tokens [][]int32, err error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil, newParamError("input", "missing_required_parameter",
			"input is required: a string, a list of strings, a token-id array, or a list of "+
				"token-id arrays")
	}

	var str string
	if err := json.Unmarshal(raw, &str); err == nil {
		if strings.TrimSpace(str) == "" {
			return nil, nil, newParamError("input", "invalid_value",
				"input is an empty string; an empty input has no vector")
		}
		return []string{str}, nil, nil
	}

	var list []json.RawMessage
	if err := json.Unmarshal(raw, &list); err != nil {
		return nil, nil, newParamError("input", "invalid_type",
			"input must be a string, a list of strings, a token-id array, or a list of "+
				"token-id arrays, but it is %s", jsonValueTypeName(raw))
	}
	if len(list) == 0 {
		return nil, nil, newParamError("input", "invalid_value",
			"input is an empty list; at least one entry is required")
	}

	// A single token array is a flat list of JSON numbers, while the other list forms hold
	// strings or arrays. The first entry's shape distinguishes it before the per-entry loop
	// below, which would otherwise read every number as a malformed string/token-array entry
	// and refuse a documented shape. Every entry must then be an integer: JSON null decodes
	// into int32 as a silent zero, so the literal check in decodeEmbeddingTokenID keeps a
	// null from becoming token id 0.
	if isJSONNumber(list[0]) {
		seq := make([]int32, 0, len(list))
		for i, entry := range list {
			id, ok := decodeEmbeddingTokenID(entry)
			if !ok {
				return nil, nil, newParamError("input", "invalid_type",
					"input entry %d is not an integer token id", i)
			}
			seq = append(seq, id)
		}
		if err := s.validateEmbeddingTokens("input", seq); err != nil {
			return nil, nil, err
		}
		return nil, [][]int32{seq}, nil
	}

	texts = make([]string, 0, len(list))
	var ids [][]int32
	allTokens := true
	for i, entry := range list {
		// encoding/json decodes a JSON null into "" for a string destination, so a null list
		// entry used to look like an empty string: `["ok", null]` reported "entry 1 is an
		// empty string" (invalid_value) and `[[1], null]` was blamed for mixing forms. Null
		// is not a string or a token array, so name it as the type error it is before either
		// arm can read it as something the caller never sent.
		if trimmed := bytes.TrimSpace(entry); len(trimmed) > 0 && string(trimmed) == "null" {
			return nil, nil, newParamError("input", "invalid_type",
				"input entry %d is null; an input must be a string or an array of token ids", i)
		}
		var one string
		if err := json.Unmarshal(entry, &one); err == nil {
			if allTokens && ids != nil {
				// Mixed forms are refused rather than guessed at: the schema allows a list of
				// strings or a list of token arrays, and an entry-by-entry mix has no defined
				// meaning.
				return nil, nil, newParamError("input", "invalid_type",
					"input mixes strings and token arrays (entry %d is a string)", i)
			}
			allTokens = false
			if strings.TrimSpace(one) == "" {
				return nil, nil, newParamError("input", "invalid_value",
					"input entry %d is an empty string; it has no vector", i)
			}
			texts = append(texts, one)
			continue
		}
		// Decode the inner array element by element instead of straight into []int32:
		// encoding/json maps JSON null to the zero value for an integer destination, so a
		// null inside a token array used to become token 0 and produce a vector from ids the
		// caller never sent. Every entry must be an integer literal, the same rule the flat
		// form applies.
		var rawIDs []json.RawMessage
		if err := json.Unmarshal(entry, &rawIDs); err != nil {
			return nil, nil, newParamError("input", "invalid_type",
				"input entry %d is neither a string nor an array of token ids, but it is %s",
				i, jsonValueTypeName(entry))
		}
		if !allTokens {
			return nil, nil, newParamError("input", "invalid_type",
				"input mixes strings and token arrays (entry %d is a token array)", i)
		}
		if len(rawIDs) == 0 {
			return nil, nil, newParamError("input", "invalid_value",
				"input entry %d is an empty token array; it has no vector", i)
		}
		seq := make([]int32, 0, len(rawIDs))
		for j, rawID := range rawIDs {
			id, ok := decodeEmbeddingTokenID(rawID)
			if !ok {
				return nil, nil, newParamError("input", "invalid_type",
					"input entry %d token %d is not an integer token id", i, j)
			}
			seq = append(seq, id)
		}
		if err := s.validateEmbeddingTokens(fmt.Sprintf("input entry %d", i), seq); err != nil {
			return nil, nil, err
		}
		ids = append(ids, seq)
	}
	if allTokens {
		return nil, ids, nil
	}
	return texts, nil, nil
}

// isJSONNumber reports whether raw starts with a JSON number rather than null, a string,
// an array, an object or a boolean. Entries here came from a valid JSON array, so the first
// byte is enough to tell the shapes apart before the stricter integer decode.
func isJSONNumber(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return false
	}
	return trimmed[0] == '-' || (trimmed[0] >= '0' && trimmed[0] <= '9')
}

// decodeEmbeddingTokenID decodes one flat-array entry as an integer token id. The literal has
// to be a number: json.Unmarshal turns null into 0 for an integer destination, which would
// silently turn a missing entry into token id 0.
func decodeEmbeddingTokenID(raw json.RawMessage) (int32, bool) {
	if !isJSONNumber(raw) {
		return 0, false
	}
	var id int32
	if err := json.Unmarshal(bytes.TrimSpace(raw), &id); err != nil {
		return 0, false
	}
	return id, true
}

// validateEmbeddingTokens reports the first id that cannot index the model's vocabulary.
// label names the input or entry the ids came from so a caller with several inputs knows
// which one to shorten or fix.
func (s *Server) validateEmbeddingTokens(label string, seq []int32) error {
	v := s.eng.Model().Config().VocabSize
	for _, id := range seq {
		if id < 0 || int(id) >= v {
			return newParamError("input", "invalid_value",
				"%s holds token id %d, outside the vocabulary (%d)", label, id, v)
		}
	}
	return nil
}

// checkEmbeddingWindow refuses an input longer than the context window, and reports whether the
// request may proceed.
//
// The bound is checked here, before the engine sees the request, because the reason is the
// caller's input and the status has to say so. engine.Embed refuses the same over-long input, and
// without this the refusal reached writeEmbedError, whose fallback arm reports "the embedding pass
// failed" as a 500 -- telling a client the server had broken when the fix was to send less. The
// generation endpoint answers this situation with 400 and context_length_exceeded (resolvePrompt),
// and a coded 400 is what OpenAI's guidance tells a client to branch on.
//
// The comparison is against ContextLen and it accepts an input of exactly that length, which is
// deliberately looser than the generation endpoint's `>=` check. The two differ because the
// endpoints ask different questions: a completion must leave a position free to emit its first
// token, while an embedding pass reads the whole window and writes no continuation, and
// engine.Embed accepts len(seq) == ContextLen for that reason. Rejecting here would refuse a
// request the engine serves.
//
// It is per input rather than on the sum: each sequence is its own forward pass, so three inputs
// of half the window are fine even though their total is not.
//
// param is "input", not "prompt": this endpoint names its field input, and a client highlights
// whichever field param names. The message keeps the index because a batch of several inputs has
// to say which one to shorten.
func (s *Server) checkEmbeddingWindow(w http.ResponseWriter, sequences [][]int32) bool {
	for i, seq := range sequences {
		if len(seq) > s.cfg.ContextLen {
			writeRequestError(w, http.StatusBadRequest, newParamError(
				"input", "context_length_exceeded",
				"input %d is %d tokens, context is %d", i, len(seq), s.cfg.ContextLen))
			return false
		}
	}
	return true
}

// checkEncodingFormat validates OpenAI's encoding_format member.
//
// The empty string is the default and means float: OpenAI documents the member's default as
// "float", and a client that omits it gets the array form.
func checkEncodingFormat(format string) (string, error) {
	switch format {
	case "", "float":
		return "float", nil
	case "base64":
		return "base64", nil
	default:
		return "", newParamError("encoding_format", "invalid_value",
			"encoding_format %q is not one this server knows; the values are \"float\" and \"base64\"", format)
	}
}

// checkDimensions validates the dimensions member.
//
// A width equal to the model's own hidden size is allowed and is a no-op: a client that computes it
// from a model card should not be refused for asking precisely what it has. The bound is the hidden
// size rather than a fixed maximum because that is the only width this server can produce -- a
// larger request asks for components the model does not have.
func checkDimensions(dims *int, hidden int) error {
	if dims == nil {
		return nil
	}
	if *dims <= 0 {
		return newParamError("dimensions", "invalid_value",
			"dimensions must be positive, got %d", *dims)
	}
	if *dims > hidden {
		return newParamError("dimensions", "invalid_value",
			"dimensions %d exceeds the model's %d", *dims, hidden)
	}
	return nil
}

// truncateAndNormalize cuts v to its first dim elements and restores unit length.
//
// The renormalisation is what makes the cut meaningful: the first dim components of a unit vector
// are shorter than one, so comparing two truncated vectors without it would rank by how much of
// their mass sat in the first dim dimensions rather than by direction. Matryoshka embeddings are
// trained so that this cut is a good approximation; for a checkpoint that is not, it is the
// caller's request and the answer says what it did.
func truncateAndNormalize(v []float32, dim int) []float32 {
	out := v[:dim]
	var sumSquares float64
	for _, x := range out {
		sumSquares += float64(x) * float64(x)
	}
	// The floor keeps the scale finite when the surviving components are all zero: without it the
	// factor is 1/0, every component becomes 0*Inf = NaN, and the response cannot be encoded. What
	// it does not do is invent a direction -- a zero vector stays zero, so `dimensions` cutting
	// away every nonzero component returns one that has no angle to compare, which is the one
	// shape the unit-length promise does not cover.
	scale := float32(1 / math.Max(math.Sqrt(sumSquares), 1e-12))
	for i := range out {
		out[i] *= scale
	}
	return out
}

// encodeEmbedding renders one vector in the requested wire form.
//
// The base64 form is little-endian float32 bytes, which is what OpenAI's SDKs decode and what the
// schema documents; a big-endian spelling would decode to numbers of the wrong magnitude rather
// than fail, so the byte order is stated here rather than left to whatever the platform does.
func encodeEmbedding(v []float32, format string) (any, error) {
	// Checked before the format is looked at, because both spellings describe a vector and a
	// vector with a NaN or an infinity in it is not one: the float form cannot be written as
	// JSON at all, and the base64 form would hand a client the bit pattern to compute NaN with
	// far from the response. A model whose arithmetic went wrong produces these, and a 500
	// naming the cause is something a caller can act on where a 200 with an empty body is not.
	for i, x := range v {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return nil, fmt.Errorf("the model produced a non-finite embedding (%v at index %d); "+
				"a NaN or an infinity cannot be reported as a vector", x, i)
		}
	}
	if format == "float" {
		out := make([]float64, len(v))
		for i, x := range v {
			// Widened rather than re-rounded: a float64 carries every float32 exactly, and the
			// JSON encoder then prints the shortest form that round-trips.
			out[i] = float64(x)
		}
		return out, nil
	}
	buf := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(x))
	}
	return base64.StdEncoding.EncodeToString(buf), nil
}

// hiddenSize reports the model's embedding width, which is what dimensions is bounded by.
//
// Read from the engine's model rather than kept in Config: the value comes from the checkpoint,
// and a config field would be a second copy that a test could not keep honest.
func (s *Server) hiddenSize() int {
	return s.eng.Model().Config().Hidden
}

// writeEmbedError maps an engine failure onto the API's error envelope.
//
// The cases are the ones a caller acts on differently: a full queue or an exhausted KV pool is
// 503 with Retry-After because the request was fine and will succeed once capacity frees up, a
// caller that hung up is not answered at all, and everything else is this server's failure and
// says so with a 500. The wording follows the generation path's: the engine's sentence carries
// the counts, and the appended half names the flags that change them.
func (s *Server) writeEmbedError(w http.ResponseWriter, r *http.Request, err error) {
	switch {
	case errors.Is(r.Context().Err(), context.DeadlineExceeded):
		// A deadline is not the client leaving: it is this server giving up on the pass and
		// cancelling the engine's copy of it, so the caller gets a status instead of silence.
		writeErrorParam(w, http.StatusGatewayTimeout, s.requestTimeoutMessage(),
			"", "request_timeout")
	case r.Context().Err() != nil:
		// The client is gone; writing a body would be writing to a closed connection.
		return
	case errors.Is(err, engine.ErrQueueFull):
		s.refusedQueueFull.Add(1)
		w.Header().Set("Retry-After", "1")
		writeError(w, http.StatusServiceUnavailable, err.Error()+
			"; retrying after the Retry-After delay succeeds once the queue drains, but a "+
			"backlog that fills repeatedly needs a higher --max-active")
	case errors.Is(err, engine.ErrPoolExhausted):
		// Pool exhaustion is capacity rather than a fault in the embedding pass, so it gets
		// the same 503 and counter as the generation path. The per-input window check cannot
		// catch this: one input may fit the context while several inputs of a batch, or one
		// input in a pool shared with other traffic, need more blocks than the pool holds.
		s.refusedPool.Add(1)
		w.Header().Set("Retry-After", "1")
		writeError(w, http.StatusServiceUnavailable, err.Error()+
			"; retrying after the Retry-After delay succeeds once another sequence releases "+
			"its blocks, but a pool that is too small for the traffic it is given needs a "+
			"larger --blocks, a smaller --block-size, fewer inputs per request, or fewer "+
			"concurrent requests")
	default:
		writeError(w, http.StatusInternalServerError,
			fmt.Sprintf("the embedding pass failed: %v", err))
	}
}
