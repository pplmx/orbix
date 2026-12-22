package server

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
)

// embedRequest posts body to /v1/embeddings and returns the recorder.
func embedRequest(t *testing.T, srv *Server, body string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/v1/embeddings", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	srv.mux.ServeHTTP(w, req)
	return w
}

// decodeEmbeddings parses a 200 response.
func decodeEmbeddings(t *testing.T, w *httptest.ResponseRecorder) struct {
	Object string `json:"object"`
	Data   []struct {
		Object    string          `json:"object"`
		Embedding json.RawMessage `json:"embedding"`
		Index     int             `json:"index"`
	} `json:"data"`
	Model string `json:"model"`
	Usage struct {
		PromptTokens int `json:"prompt_tokens"`
		TotalTokens  int `json:"total_tokens"`
	} `json:"usage"`
} {
	t.Helper()
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200; body: %s", w.Code, w.Body.String())
	}
	var out struct {
		Object string `json:"object"`
		Data   []struct {
			Object    string          `json:"object"`
			Embedding json.RawMessage `json:"embedding"`
			Index     int             `json:"index"`
		} `json:"data"`
		Model string `json:"model"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
			TotalTokens  int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatalf("decoding the response: %v; body: %s", err, w.Body.String())
	}
	return out
}

// TestEmbeddingsAnswersOneVectorPerInput checks the shape a client reads.
//
// The endpoint is the first one where a response field is a float array rather than text, so the
// things worth pinning are the ones a client would break on: the object names, one datum per
// input in input order with its index, a vector of the model's width, unit length, and a usage
// block whose prompt_tokens is the sum of the encoded inputs.
func TestEmbeddingsAnswersOneVectorPerInput(t *testing.T) {
	srv, tok := newTestServer(t)
	inputs := []string{"first input", "a second, longer input"}
	body := `{"model": "` + srv.cfg.ModelName + `", "input": ["` +
		strings.Join(inputs, `", "`) + `"]}`
	w := embedRequest(t, srv, body)
	got := decodeEmbeddings(t, w)

	if got.Object != "list" {
		t.Errorf("object = %q, want \"list\"", got.Object)
	}
	if got.Model != srv.cfg.ModelName {
		t.Errorf("model = %q, want %q", got.Model, srv.cfg.ModelName)
	}
	if len(got.Data) != len(inputs) {
		t.Fatalf("data has %d entries, want %d (one per input)", len(got.Data), len(inputs))
	}

	hidden := srv.hiddenSize()
	wantTokens := 0
	for i, in := range inputs {
		wantTokens += len(tok.Encode(in, true))
		if got.Data[i].Index != i {
			t.Errorf("data[%d].index = %d, want %d", i, got.Data[i].Index, i)
		}
		if got.Data[i].Object != "embedding" {
			t.Errorf("data[%d].object = %q, want \"embedding\"", i, got.Data[i].Object)
		}
		var vec []float64
		if err := json.Unmarshal(got.Data[i].Embedding, &vec); err != nil {
			t.Fatalf("data[%d].embedding is not an array of numbers: %v", i, err)
		}
		if len(vec) != hidden {
			t.Fatalf("data[%d] has %d components, want the model's %d", i, len(vec), hidden)
		}
		if n := norm(vec); math.Abs(n-1) > 1e-6 {
			t.Errorf("data[%d] has L2 norm %.9f, want 1 (a pooled embedding is normalised)", i, n)
		}
	}

	if got.Usage.PromptTokens != wantTokens {
		t.Errorf("usage.prompt_tokens = %d, want %d (the encoded inputs)",
			got.Usage.PromptTokens, wantTokens)
	}
	if got.Usage.TotalTokens != got.Usage.PromptTokens {
		t.Errorf("usage.total_tokens = %d, want the same as prompt_tokens (%d): nothing is generated",
			got.Usage.TotalTokens, got.Usage.PromptTokens)
	}
}

// TestEmbeddingsDistinctInputsGiveDistinctVectors is the assertion that the pass actually ran.
//
// A handler that returned a zero vector, or the same vector for every input, satisfies every shape
// check above. Two different inputs must produce vectors that are not equal and not parallel,
// which a shared or constant result cannot fake.
func TestEmbeddingsDistinctInputsGiveDistinctVectors(t *testing.T) {
	srv, _ := newTestServer(t)
	body := `{"model": "` + srv.cfg.ModelName + `", "input": ["alpha", "beta gamma delta"]}`
	w := embedRequest(t, srv, body)
	got := decodeEmbeddings(t, w)

	var a, b []float64
	if err := json.Unmarshal(got.Data[0].Embedding, &a); err != nil {
		t.Fatalf("data[0]: %v", err)
	}
	if err := json.Unmarshal(got.Data[1].Embedding, &b); err != nil {
		t.Fatalf("data[1]: %v", err)
	}
	if len(a) != len(b) {
		t.Fatalf("the two vectors have different widths: %d and %d", len(a), len(b))
	}
	// Cosine similarity rather than element equality: two unit vectors from one model can share
	// a component by coincidence, and what a degenerate implementation produces is identical or
	// antiparallel vectors, which a dot product near 1 or -1 catches.
	dot := 0.0
	for i := range a {
		dot += a[i] * b[i]
	}
	if math.Abs(dot) > 0.999 {
		t.Errorf("the two inputs' vectors have cosine similarity %.6f; different text should not "+
			"produce the same direction, so the pass is not seeing the input", dot)
	}
}

// TestEmbeddingsBase64Encoding checks the other wire form.
//
// base64 is what the official SDKs request by default, and the byte order is part of the contract:
// the same float32s in big-endian order decode to completely different magnitudes rather than
// failing, which is a defect no shape check would see.
func TestEmbeddingsBase64Encoding(t *testing.T) {
	srv, _ := newTestServer(t)
	body := `{"model": "` + srv.cfg.ModelName + `", "input": "hello", "encoding_format": "base64"}`
	w := embedRequest(t, srv, body)
	got := decodeEmbeddings(t, w)

	var enc string
	if err := json.Unmarshal(got.Data[0].Embedding, &enc); err != nil {
		t.Fatalf("embedding is not a string in base64 mode: %v", err)
	}
	raw, err := base64.StdEncoding.DecodeString(enc)
	if err != nil {
		t.Fatalf("decoding base64: %v", err)
	}
	if len(raw) != 4*srv.hiddenSize() {
		t.Fatalf("%d bytes decoded, want 4 per component and %d components", len(raw), srv.hiddenSize())
	}
	vec := make([]float64, len(raw)/4)
	for i := range vec {
		vec[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:])))
	}
	if n := norm(vec); math.Abs(n-1) > 1e-6 {
		t.Fatalf("the decoded vector has L2 norm %.9f, want 1; the byte order or layout is wrong", n)
	}

	// The same request in float form must describe the same vector, byte for byte after widening.
	// Without this the two encodings could drift apart and each still look self-consistent.
	floatBody := `{"model": "` + srv.cfg.ModelName + `", "input": "hello"}`
	floatGot := decodeEmbeddings(t, embedRequest(t, srv, floatBody))
	var nums []float64
	if err := json.Unmarshal(floatGot.Data[0].Embedding, &nums); err != nil {
		t.Fatalf("float embedding: %v", err)
	}
	for i := range nums {
		if math.Float32bits(float32(nums[i])) != math.Float32bits(float32(vec[i])) {
			t.Fatalf("component %d differs between the two encodings: %.9g and %.9g", i, nums[i], vec[i])
		}
	}
}

// TestEmbeddingsDimensionsTruncatesAndRenormalises checks the dimensions member.
//
// Truncation without renormalisation is a plausible-looking implementation that ranks by how much
// mass happened to sit in the first components, so the assertion is on the norm as well as the
// width.
func TestEmbeddingsDimensionsTruncatesAndRenormalises(t *testing.T) {
	srv, _ := newTestServer(t)
	if srv.hiddenSize() < 8 {
		t.Skipf("the fixture's hidden size is %d; too narrow to truncate", srv.hiddenSize())
	}
	const dim = 4
	body := `{"model": "` + srv.cfg.ModelName + `", "input": "hello", "dimensions": 4}`
	got := decodeEmbeddings(t, embedRequest(t, srv, body))

	var vec []float64
	if err := json.Unmarshal(got.Data[0].Embedding, &vec); err != nil {
		t.Fatalf("embedding: %v", err)
	}
	if len(vec) != dim {
		t.Fatalf("got %d components, want the requested %d", len(vec), dim)
	}
	if n := norm(vec); math.Abs(n-1) > 1e-6 {
		t.Errorf("the truncated vector has L2 norm %.9f, want 1; truncation was not renormalised", n)
	}

	// Its direction must be the untruncated vector's first components, renormalised. A handler
	// that truncated a different slice, or re-ran the model, would fail here.
	full := decodeEmbeddings(t, embedRequest(t, srv,
		`{"model": "`+srv.cfg.ModelName+`", "input": "hello"}`))
	var want []float64
	if err := json.Unmarshal(full.Data[0].Embedding, &want); err != nil {
		t.Fatalf("full embedding: %v", err)
	}
	prefix := append([]float64(nil), want[:dim]...)
	n := norm(prefix)
	for i := range prefix {
		prefix[i] /= n
	}
	for i := range prefix {
		if math.Abs(prefix[i]-vec[i]) > 1e-6 {
			t.Fatalf("component %d is %.9f, but the full vector's first %d components renormalise "+
				"to %.9f", i, vec[i], dim, prefix[i])
		}
	}
}

// TestEmbeddingsAcceptsTokenIDs checks the token-array forms.
//
// A caller who already has ids sends them rather than text, and the model has to see those ids.
// The usage figure is what distinguishes "the ids were used" from "they were re-encoded": both
// paths can produce a vector, and only the count says which ran.
func TestEmbeddingsAcceptsTokenIDs(t *testing.T) {
	srv, tok := newTestServer(t)
	ids := tok.Encode("hello world", true)
	got := decodeEmbeddings(t, embedRequest(t, srv,
		`{"model": "`+srv.cfg.ModelName+`", "input": [[`+joinInts(ids)+`]]}`))

	if len(got.Data) != 1 {
		t.Fatalf("data has %d entries, want 1", len(got.Data))
	}
	if got.Usage.PromptTokens != len(ids) {
		t.Errorf("usage.prompt_tokens = %d, want %d (the ids the caller sent)",
			got.Usage.PromptTokens, len(ids))
	}
	var vec []float64
	if err := json.Unmarshal(got.Data[0].Embedding, &vec); err != nil {
		t.Fatalf("embedding: %v", err)
	}
	if n := norm(vec); math.Abs(n-1) > 1e-6 {
		t.Errorf("the vector has L2 norm %.9f, want 1", n)
	}
}

// TestEmbeddingsAcceptsSingleTokenArray covers the flat token-array spelling that usage.md
// promises alongside the nested one. It used to be refused as invalid_type: embeddingInputs
// read the list per entry and had no branch for numbers, so `{"input":[1,2,3]}` was answered
// with "input entry 0 is neither a string nor an array of token ids".
//
// The same ids are sent in both spellings; the vectors must match and usage must count the
// ids the caller sent, not a re-encoding.
func TestEmbeddingsAcceptsSingleTokenArray(t *testing.T) {
	srv, tok := newTestServer(t)
	ids := tok.Encode("hello world", true)

	flat := decodeEmbeddings(t, embedRequest(t, srv,
		`{"input": [`+joinInts(ids)+`]}`))
	nested := decodeEmbeddings(t, embedRequest(t, srv,
		`{"input": [[`+joinInts(ids)+`]]}`))

	if len(flat.Data) != len(nested.Data) || len(flat.Data) != 1 {
		t.Fatalf("flat data has %d entries, nested has %d, want 1 each",
			len(flat.Data), len(nested.Data))
	}
	if flat.Usage.PromptTokens != len(ids) {
		t.Errorf("flat usage.prompt_tokens = %d, want %d (the ids the caller sent)",
			flat.Usage.PromptTokens, len(ids))
	}
	var got, want []float64
	if err := json.Unmarshal(flat.Data[0].Embedding, &got); err != nil {
		t.Fatalf("flat embedding: %v", err)
	}
	if err := json.Unmarshal(nested.Data[0].Embedding, &want); err != nil {
		t.Fatalf("nested embedding: %v", err)
	}
	if len(got) != len(want) {
		t.Fatalf("flat embedding has %d components, nested has %d", len(got), len(want))
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("component %d differs between the flat and nested spellings: %.9g vs %.9g",
				i, got[i], want[i])
		}
	}
}

// TestEmbeddingsSingleTokenArrayRefusals covers the checks the flat spelling must keep: a null
// entry cannot silently become token 0, non-integer entries are invalid_type, and an
// out-of-range or negative id names both the id and the vocabulary.
func TestEmbeddingsSingleTokenArrayRefusals(t *testing.T) {
	srv, _ := newTestServer(t)
	v := srv.eng.Model().Config().VocabSize
	cases := []struct {
		name  string
		body  string
		code  string
		wants []string
	}{
		{"null after a number", `{"input": [1, null]}`, "invalid_type",
			[]string{"entry 1", "integer token id"}},
		{"fractional number", `{"input": [1.5]}`, "invalid_type",
			[]string{"entry 0", "integer token id"}},
		{"string among numbers", `{"input": [1, "two"]}`, "invalid_type",
			[]string{"entry 1", "integer token id"}},
		{"vocabulary size", `{"input": [` + strconv.Itoa(v) + `]}`, "invalid_value",
			[]string{"outside the vocabulary", fmt.Sprintf("(%d)", v)}},
		{"negative id", `{"input": [-1]}`, "invalid_value",
			[]string{"outside the vocabulary", "token id -1"}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			w := embedRequest(t, srv, c.body)
			if w.Code != http.StatusBadRequest {
				t.Fatalf("status = %d, want 400; body: %s", w.Code, w.Body.String())
			}
			body := decodeBody[errorBody](t, w.Result())
			if body.Error.Code != c.code {
				t.Errorf("code = %q, want %q (message %q)", body.Error.Code, c.code,
					body.Error.Message)
			}
			if body.Error.Param != "input" {
				t.Errorf("param = %q, want input", body.Error.Param)
			}
			for _, want := range c.wants {
				if !strings.Contains(body.Error.Message, want) {
					t.Errorf("message %q does not contain %q", body.Error.Message, want)
				}
			}
		})
	}
}

// TestEmbeddingsNestedTokenArrayRefusesNull pins the same literal check for the nested form.
//
// encoding/json decodes JSON null into 0 for an int32 destination, so a nested array like
// `[[null]]` used to be accepted and embedded with token id 0 -- a vector from an id the caller
// never sent. Non-integer entries must be invalid_type and name the entry and element, and the
// nested form must still reject the vocabulary boundary.
func TestEmbeddingsNestedTokenArrayRefusesNull(t *testing.T) {
	srv, _ := newTestServer(t)
	v := srv.eng.Model().Config().VocabSize
	cases := []struct {
		name  string
		body  string
		code  string
		wants []string
	}{
		{"null only", `{"input": [[null]]}`, "invalid_type",
			[]string{"entry 0", "token 0", "integer token id"}},
		{"null after ids", `{"input": [[1, null]]}`, "invalid_type",
			[]string{"entry 0", "token 1", "integer token id"}},
		{"null in second entry", `{"input": [[1], [2, null]]}`, "invalid_type",
			[]string{"entry 1", "token 1", "integer token id"}},
		{"fractional", `{"input": [[1.5]]}`, "invalid_type",
			[]string{"entry 0", "token 0", "integer token id"}},
		{"string", `{"input": [[1, "two"]]}`, "invalid_type",
			[]string{"entry 0", "token 1", "integer token id"}},
		{"vocabulary size", fmt.Sprintf(`{"input": [[0, %d]]}`, v), "invalid_value",
			[]string{"outside the vocabulary", fmt.Sprintf("(%d)", v)}},
		{"negative id", `{"input": [[-1]]}`, "invalid_value",
			[]string{"outside the vocabulary", "token id -1"}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			w := embedRequest(t, srv, c.body)
			if w.Code != http.StatusBadRequest {
				t.Fatalf("status = %d, want 400; body: %s", w.Code, w.Body.String())
			}
			body := decodeBody[errorBody](t, w.Result())
			if body.Error.Code != c.code {
				t.Errorf("code = %q, want %q (message %q)", body.Error.Code, c.code,
					body.Error.Message)
			}
			if body.Error.Param != "input" {
				t.Errorf("param = %q, want input", body.Error.Param)
			}
			for _, want := range c.wants {
				if !strings.Contains(body.Error.Message, want) {
					t.Errorf("message %q does not contain %q", body.Error.Message, want)
				}
			}
		})
	}
}

// TestEmbeddingsRefusals walks the request errors.
//
// Every case names the member at fault, because a client that has to guess which of several inputs
// was empty reads the message rather than the status.
func TestEmbeddingsRefusals(t *testing.T) {
	srv, _ := newTestServer(t)
	model := srv.cfg.ModelName
	cases := []struct {
		name  string
		body  string
		param string
		code  string
	}{
		{"no input", `{"model": "` + model + `"}`, "input", "missing_required_parameter"},
		{"null input", `{"model": "` + model + `", "input": null}`, "input", "missing_required_parameter"},
		{"empty string", `{"model": "` + model + `", "input": ""}`, "input", "invalid_value"},
		{"empty list", `{"model": "` + model + `", "input": []}`, "input", "invalid_value"},
		{"empty entry", `{"model": "` + model + `", "input": ["ok", ""]}`, "input", "invalid_value"},
		{"null entry", `{"model": "` + model + `", "input": ["ok", null]}`, "input", "invalid_type"},
		{"empty token array", `{"model": "` + model + `", "input": [[]]}`, "input", "invalid_value"},
		{"mixed forms", `{"model": "` + model + `", "input": ["ok", [1, 2]]}`, "input", "invalid_type"},
		{"input is an object", `{"model": "` + model + `", "input": {"a": 1}}`, "input", "invalid_type"},
		{"input is a number", `{"model": "` + model + `", "input": 5}`, "input", "invalid_type"},
		{"input is a boolean", `{"model": "` + model + `", "input": true}`, "input", "invalid_type"},
		{"entry is a number", `{"model": "` + model + `", "input": ["ok", 5]}`, "input", "invalid_type"},
		{"token out of range", `{"model": "` + model + `", "input": [[999999999]]}`, "input", "invalid_value"},
		{"bad entry type", `{"model": "` + model + `", "input": [3.5]}`, "input", "invalid_type"},
		{"unknown encoding", `{"model": "` + model + `", "input": "x", "encoding_format": "hex"}`, "encoding_format", "invalid_value"},
		{"zero dimensions", `{"model": "` + model + `", "input": "x", "dimensions": 0}`, "dimensions", "invalid_value"},
		{"too many dimensions", `{"model": "` + model + `", "input": "x", "dimensions": 99999}`, "dimensions", "invalid_value"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			w := embedRequest(t, srv, c.body)
			if w.Code != http.StatusBadRequest {
				t.Fatalf("status = %d, want 400; body: %s", w.Code, w.Body.String())
			}
			var e struct {
				Error struct {
					Message string `json:"message"`
					Param   string `json:"param"`
					Code    string `json:"code"`
				} `json:"error"`
			}
			if err := json.Unmarshal(w.Body.Bytes(), &e); err != nil {
				t.Fatalf("decoding the error: %v; body: %s", err, w.Body.String())
			}
			if e.Error.Param != c.param {
				t.Errorf("param = %q, want %q", e.Error.Param, c.param)
			}
			if e.Error.Code != c.code {
				t.Errorf("code = %q, want %q", e.Error.Code, c.code)
			}
			if e.Error.Message == "" {
				t.Error("the error carries no message")
			}
		})
	}
}

// TestEmbeddingsNamesTheJSONTypeOfAMistypedInput covers the part of the refusal a caller
// cannot see from the status: the JSON type that arrived. The message used to list only the
// accepted shapes; now it ends with the type, both for the whole input and for a list entry
// that is neither a string nor a token array.
func TestEmbeddingsNamesTheJSONTypeOfAMistypedInput(t *testing.T) {
	srv, _ := newTestServer(t)
	for _, c := range []struct {
		name string
		body string
		want string
	}{
		{"number input", `{"input":5}`,
			"input must be a string, a list of strings, a token-id array, or a list of " +
				"token-id arrays, but it is number"},
		{"boolean input", `{"input":true}`,
			"input must be a string, a list of strings, a token-id array, or a list of " +
				"token-id arrays, but it is boolean"},
		{"object input", `{"input":{"a":1}}`,
			"input must be a string, a list of strings, a token-id array, or a list of " +
				"token-id arrays, but it is object"},
		{"boolean entry", `{"input":["ok",true]}`,
			"input entry 1 is neither a string nor an array of token ids, but it is boolean"},
		{"number entry", `{"input":["ok",5]}`,
			"input entry 1 is neither a string nor an array of token ids, but it is number"},
		{"object entry", `{"input":["ok",{"a":1}]}`,
			"input entry 1 is neither a string nor an array of token ids, but it is object"},
	} {
		t.Run(c.name, func(t *testing.T) {
			w := embedRequest(t, srv, c.body)
			if w.Code != http.StatusBadRequest {
				t.Fatalf("status = %d, want 400; body: %s", w.Code, w.Body.String())
			}
			body := decodeBody[errorBody](t, w.Result())
			if body.Error.Code != "invalid_type" || body.Error.Param != "input" {
				t.Errorf("param/code = %q/%q, want input/invalid_type", body.Error.Param,
					body.Error.Code)
			}
			if !strings.Contains(body.Error.Message, c.want) {
				t.Errorf("message %q, want it to contain %q", body.Error.Message, c.want)
			}
		})
	}
}

// TestEmbeddingsListRefusesNullEntries pins the null case in the string/token-array list.
//
// encoding/json decodes JSON null into "" for a string destination, so a null entry used to
// be reported as an empty string (invalid_value) or, after a token array, as a mixed-form
// string -- both answers about a value the caller never sent. It is invalid_type naming the
// entry and null; the empty-string and mixed-form controls keep their old answers.
func TestEmbeddingsListRefusesNullEntries(t *testing.T) {
	srv, _ := newTestServer(t)
	for _, c := range []struct {
		name  string
		body  string
		wants []string
	}{
		{"only null", `{"input":[null]}`, []string{"entry 0", "null"}},
		{"null after a string", `{"input":["ok",null]}`, []string{"entry 1", "null"}},
		{"null after a token array", `{"input":[[1],null]}`, []string{"entry 1", "null"}},
		{"null before a token array", `{"input":[null,[1]]}`, []string{"entry 0", "null"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			w := embedRequest(t, srv, c.body)
			if w.Code != http.StatusBadRequest {
				t.Fatalf("status = %d, want 400; body: %s", w.Code, w.Body.String())
			}
			var e struct {
				Error struct {
					Message string `json:"message"`
					Param   string `json:"param"`
					Code    string `json:"code"`
				} `json:"error"`
			}
			if err := json.Unmarshal(w.Body.Bytes(), &e); err != nil {
				t.Fatalf("decoding the error: %v; body: %s", err, w.Body.String())
			}
			if e.Error.Param != "input" || e.Error.Code != "invalid_type" {
				t.Errorf("param/code = %q/%q, want input/invalid_type (message %q)",
					e.Error.Param, e.Error.Code, e.Error.Message)
			}
			for _, want := range c.wants {
				if !strings.Contains(e.Error.Message, want) {
					t.Errorf("message %q does not contain %q", e.Error.Message, want)
				}
			}
		})
	}

	// The controls the null check must not blur.
	for _, c := range []struct {
		body string
		code string
	}{
		{`{"input":["ok",""]}`, "invalid_value"},
		{`{"input":["ok",[1,2]]}`, "invalid_type"},
		{`{"input":[3.5]}`, "invalid_type"},
	} {
		w := embedRequest(t, srv, c.body)
		var e struct {
			Error struct {
				Code string `json:"code"`
			} `json:"error"`
		}
		if err := json.Unmarshal(w.Body.Bytes(), &e); err != nil {
			t.Fatalf("%s: decoding the error: %v; body: %s", c.body, err, w.Body.String())
		}
		if e.Error.Code != c.code {
			t.Errorf("%s: code = %q, want %q", c.body, e.Error.Code, c.code)
		}
	}
}

// TestEmbeddingsRejectsTheWrongMethod checks the route's method, which is what keeps a preflight
// from looking like a 404.
func TestEmbeddingsRejectsTheWrongMethod(t *testing.T) {
	srv, _ := newTestServer(t)
	req := httptest.NewRequest(http.MethodGet, "/v1/embeddings", nil)
	w := httptest.NewRecorder()
	srv.mux.ServeHTTP(w, req)
	if w.Code != http.StatusMethodNotAllowed {
		t.Fatalf("GET /v1/embeddings = %d, want 405", w.Code)
	}
	if allow := w.Header().Get("Allow"); allow != http.MethodPost {
		t.Errorf("Allow = %q, want POST", allow)
	}
}

// norm returns the Euclidean length of v.
func norm(v []float64) float64 {
	var sum float64
	for _, x := range v {
		sum += x * x
	}
	return math.Sqrt(sum)
}

// joinInts renders ids as a JSON list body.
func joinInts(ids []int32) string {
	parts := make([]string, len(ids))
	for i, id := range ids {
		parts[i] = strconv.Itoa(int(id))
	}
	return strings.Join(parts, ", ")
}

// TestEmbeddingsRefusesTheTokenIDAtTheVocabularySize pins the bound itself, not merely "far out".
//
// The table above refuses token id 999999999, which `>=` and `>` both reject, so it cannot tell
// the two apart. Exactly VocabSize can: `>=` refuses it and `>` admits it, and an admitted id
// indexes one past the embedding matrix -- measured, the client gets a 500 rather than a 400.
// Flipping that comparison left every test green before this one existed.
//
// The id is read from the model so a fixture change cannot leave this asserting a bound that is
// no longer the bound.
func TestEmbeddingsRefusesTheTokenIDAtTheVocabularySize(t *testing.T) {
	srv, _ := newTestServer(t)
	v := srv.eng.Model().Config().VocabSize
	body := fmt.Sprintf(`{"input": [[0, %d]]}`, v)

	w := embedRequest(t, srv, body)
	if w.Code != http.StatusBadRequest {
		t.Fatalf("token id %d (the vocabulary size) answered %d, want 400: the largest legal id "+
			"is %d, and admitting %d indexes past the embedding matrix",
			v, w.Code, v-1, v)
	}
	if !strings.Contains(w.Body.String(), "outside the vocabulary") {
		t.Errorf("the refusal does not say the id is outside the vocabulary: %s", w.Body.String())
	}
	// Both numbers in the message are what a caller acts on: the id they must fix and the
	// vocabulary the server holds. Replacing either with a neighbour left the package green on
	// 2026-12-10, since the assertion above only checks the phrase around them.
	for _, want := range []string{
		fmt.Sprintf("token id %d", v),
		fmt.Sprintf("outside the vocabulary (%d)", v),
	} {
		if !strings.Contains(w.Body.String(), want) {
			t.Errorf("the refusal does not contain %q: %s", want, w.Body.String())
		}
	}
}

// TestEmbeddingsAcceptsDimensionsAtTheHiddenSize pins the other side of that bound.
//
// The refusal table rejects dimensions 99999, which is past the hidden size by any comparison, so
// it cannot tell `>` from `>=`. Exactly the hidden size can: it is the widest vector the model can
// produce, so it has to be served. Flipping the comparison to `>=` rejects it and left every test
// green -- a legal request answered 400. Measured by making that flip and asking for dimensions 32
// on the 32-wide fixture: 400 instead of 200.
func TestEmbeddingsAcceptsDimensionsAtTheHiddenSize(t *testing.T) {
	srv, _ := newTestServer(t)
	h := srv.hiddenSize()

	w := embedRequest(t, srv, fmt.Sprintf(`{"input": "hi", "dimensions": %d}`, h))
	if w.Code != http.StatusOK {
		t.Fatalf("dimensions %d (the model's own width) answered %d, want 200: the hidden size is "+
			"the widest vector this model can produce, and `>=` here refuses it: %s",
			h, w.Code, w.Body.String())
	}
	got := decodeEmbeddings(t, w)
	if n := len(got.Data[0].Embedding); n == 0 {
		t.Fatalf("the embedding is empty")
	}
}

// TestEmbeddingsAcceptsTokenZero pins the lower edge of the same bound.
//
// The refusal table covers an id far above the vocabulary, and the test above covers exactly the
// vocabulary size; neither says anything about id 0. Writing `id <= 0 || id >= v` -- the shape a
// single-operator mutation sweep is looking for -- refuses id 0, and id 0 is a real token in every
// vocabulary this engine loads. Measured: with that change every test stayed green, and a request
// carrying `[[0]]` answered 400 instead of 200.
func TestEmbeddingsAcceptsTokenZero(t *testing.T) {
	srv, _ := newTestServer(t)

	w := embedRequest(t, srv, `{"input": [[0]]}`)
	if w.Code != http.StatusOK {
		t.Fatalf("token id 0 answered %d, want 200: zero is the first id in the vocabulary, and "+
			"the refusal above is about ids that do not exist: %s", w.Code, w.Body.String())
	}
	got := decodeEmbeddings(t, w)
	if len(got.Data) != 1 {
		t.Fatalf("got %d embeddings for one input", len(got.Data))
	}
}

// TestEmbeddingsDimensionsAtTheFullWidthNeedsNoTruncation covers the inner half of
// `dim > 0 && dim < len(v)`.
//
// TestEmbeddingsAcceptsDimensionsAtTheHiddenSize already pins checkDimensions' upper bound, so a
// request for the model's own width is accepted. What no test looked at is what the handler then
// does with it: the truncation branch is skipped when dim equals the vector's length, which is the
// value `<` and `<=` differ on.
//
// That flip is equivalent and no test can separate it: with `<=` the full-width vector is still cut
// at its own length and renormalised, and a unit vector renormalises to itself, so the reply is the
// same numbers. Measured -- changing `<` to `<=` leaves this test and the whole package green. The
// assertion below is therefore on the property a reader needs rather than on the comparison: asking
// for the full width returns the same vector as asking for nothing. A handler that cut to dim-1, or
// that reported a different width, would fail here.
func TestEmbeddingsDimensionsAtTheFullWidthNeedsNoTruncation(t *testing.T) {
	srv, _ := newTestServer(t)
	h := srv.hiddenSize()

	withDim := decodeEmbeddings(t, embedRequest(t, srv,
		fmt.Sprintf(`{"input": "hello", "dimensions": %d}`, h)))
	plain := decodeEmbeddings(t, embedRequest(t, srv, `{"input": "hello"}`))

	var a, b []float64
	if err := json.Unmarshal(withDim.Data[0].Embedding, &a); err != nil {
		t.Fatalf("embedding: %v", err)
	}
	if err := json.Unmarshal(plain.Data[0].Embedding, &b); err != nil {
		t.Fatalf("plain embedding: %v", err)
	}
	if len(a) != h {
		t.Fatalf("dimensions %d produced %d components, want %d", h, len(a), h)
	}
	if len(a) != len(b) {
		t.Fatalf("asking for the full width changed the length: %d vs %d", len(a), len(b))
	}
	// Exact, not within a tolerance: the two responses carry float32 values widened to float64,
	// so "the same path" means the same numbers. Renormalising an already-unit vector moves each
	// component by a rounding step at most, which a 1e-6 tolerance hides -- and that is the
	// branch the `dim < len(v)` comparison exists to skip.
	//
	// A sweep of the handler leaves one survivor here: `dim < len(v)` as `<=`. On this fixture
	// the renormalisation is bit-identical (the narrowed vector's sum of squares rounds to one),
	// so no request through a fixture can tell the two apart. The branch stays because the
	// difference is data-dependent, and the documented promise is that the full width *takes the
	// same path* rather than that it happens to round to the same numbers.
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("component %d is %.9f with dimensions=%d and %.9f without; the full width "+
				"should take the same path as no dimensions member", i, a[i], h, b[i])
		}
	}
}

// TestEmbeddingsRefusesAnInputLongerThanTheWindow covers the window message, which had no test.
//
// The check compares one input's length against the context, and the message prints both. Nothing
// asserted it: swapping the two arguments, or printing a neighbouring number in either slot, left
// the package green on 2026-12-10, and a caller who is told their context is the length of their
// own input cannot tell which side to shorten.
//
// An input longer than the window is refused before any prefill, so the length is what the test
// sends rather than something the fixture has to produce.
func TestEmbeddingsRefusesAnInputLongerThanTheWindow(t *testing.T) {
	srv, _ := newTestServer(t)
	ctx := srv.cfg.ContextLen
	long := make([]string, ctx+1)
	for i := range long {
		long[i] = strconv.Itoa(i % 100)
	}
	body := fmt.Sprintf(`{"input": [[%s]]}`, strings.Join(long, ","))

	w := embedRequest(t, srv, body)
	if w.Code != http.StatusBadRequest {
		t.Fatalf("an input of %d tokens against a %d-token window answered %d, want 400",
			len(long), ctx, w.Code)
	}
	for _, want := range []string{
		fmt.Sprintf("%d tokens", len(long)),
		fmt.Sprintf("context is %d", ctx),
	} {
		if !strings.Contains(w.Body.String(), want) {
			t.Errorf("the refusal does not contain %q: %s", want, w.Body.String())
		}
	}
}

// TestEmbeddingsDimensionsRefusalNamesTheModelWidth covers the number in the dimensions message.
//
// The comparison is pinned by TestEmbeddingsAcceptsDimensionsAtTheHiddenSize, but the message was
// not: replacing the model's width with the width plus one left the package green, and that is the
// number a caller uses to decide whether to truncate less.
func TestEmbeddingsDimensionsRefusalNamesTheModelWidth(t *testing.T) {
	srv, _ := newTestServer(t)
	h := srv.hiddenSize()

	w := embedRequest(t, srv, fmt.Sprintf(`{"input": "hi", "dimensions": %d}`, h+1))
	if w.Code != http.StatusBadRequest {
		t.Fatalf("dimensions %d against a %d-wide model answered %d, want 400", h+1, h, w.Code)
	}
	if want := fmt.Sprintf("exceeds the model's %d", h); !strings.Contains(w.Body.String(), want) {
		t.Errorf("the refusal does not contain %q: %s", want, w.Body.String())
	}
}

// TestEncodeEmbeddingRefusesANonFiniteVector covers the answer a broken model gets instead of a
// response that cannot be written.
//
// The float form cannot express a NaN or an infinity at all, so encoding it fails after the
// status is on the wire and the client receives an empty 200; the base64 form would encode the
// bit pattern and hand a caller the means to compute NaN far from the response. Both are checked
// before the format is looked at, and the message names the value and where it is so an operator
// reading a 500 knows which side went wrong.
func TestEncodeEmbeddingRefusesANonFiniteVector(t *testing.T) {
	nan := float32(math.NaN())
	inf := float32(math.Inf(1))
	for _, format := range []string{"float", "base64"} {
		for _, c := range []struct {
			name string
			v    []float32
		}{
			{"nan", []float32{0.1, nan}},
			{"+inf", []float32{inf, 0.2}},
			{"-inf", []float32{0.3, -inf}},
		} {
			t.Run(format+"/"+c.name, func(t *testing.T) {
				got, err := encodeEmbedding(c.v, format)
				if err == nil {
					t.Fatalf("encodeEmbedding(%v, %q) = %v, want an error naming the value", c.v,
						format, got)
				}
				if !strings.Contains(err.Error(), "non-finite") {
					t.Errorf("error %q does not say the embedding is non-finite", err)
				}
				if !strings.Contains(err.Error(), "index 1") && !strings.Contains(err.Error(), "index 0") {
					t.Errorf("error %q does not name where the value is", err)
				}
			})
		}
	}

	// The finite vector still encodes in both spellings, so the check did not become a filter on
	// ordinary output.
	v := []float32{0.6, 0.8}
	if got, err := encodeEmbedding(v, "float"); err != nil {
		t.Errorf("encodeEmbedding(%v, float) = %v", v, err)
	} else if vals, ok := got.([]float64); !ok || len(vals) != 2 || math.Abs(vals[0]-0.6) > 1e-6 {
		t.Errorf("encodeEmbedding(%v, float) = %v", v, got)
	}
	if got, err := encodeEmbedding(v, "base64"); err != nil {
		t.Errorf("encodeEmbedding(%v, base64) = %v", v, err)
	} else if s, ok := got.(string); !ok || s == "" {
		t.Errorf("encodeEmbedding(%v, base64) = %v", v, got)
	}
}

// TestTruncateAndNormalizeOfAZeroPrefix pins the guard on the renormalisation factor.
//
// Truncating a vector to components that are all zero leaves nothing to normalise. Without the
// floor on the factor the sum of squares is zero, the scale is infinite and every component comes
// back as 0*Inf = NaN, which the encoders now refuse with a 500 -- a request that should have been
// answered with a (degenerate) vector. With it the answer is zeros: not a direction, but finite,
// encodable, and the same length the caller asked for.
func TestTruncateAndNormalizeOfAZeroPrefix(t *testing.T) {
	got := truncateAndNormalize([]float32{0, 0, 1, 2}, 2)
	if len(got) != 2 {
		t.Fatalf("truncateAndNormalize to 2 gave %d components", len(got))
	}
	for i, x := range got {
		if x != 0 {
			t.Errorf("component %d is %v, want 0", i, x)
		}
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			t.Errorf("component %d is %v, which no encoding can carry", i, x)
		}
	}
	for _, format := range []string{"float", "base64"} {
		if _, err := encodeEmbedding(got, format); err != nil {
			t.Errorf("encodeEmbedding(%v, %q) = %v; the degenerate vector still has to encode",
				got, format, err)
		}
	}

	// A vector with a nonzero component still normalises to unit length, so the guard did not
	// become a no-op.
	unit := truncateAndNormalize([]float32{3, 4, 0}, 2)
	var sum float64
	for _, x := range unit {
		sum += float64(x) * float64(x)
	}
	if math.Abs(sum-1) > 1e-6 {
		t.Errorf("truncateAndNormalize([3 4 0], 2) = %v, whose norm squared is %v, want 1", unit, sum)
	}
}
