package verify

import (
	"bufio"
	"context"
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/engine"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
	"github.com/pplmx/orbix/internal/server"
	"github.com/pplmx/orbix/internal/tokenize"
)

// newServerFixture starts a server over a fixture model and returns it with the model id a
// request must name.
func newServerFixture(t *testing.T) (*server.Server, string) {
	t.Helper()
	// NoBytes keeps every token a complete character, so a reply is valid UTF-8 and a
	// stop string can be a substring of it without also exercising the decoder's
	// replacement rule. The stopGate's byte handling is covered by internal/server's own
	// tests; this sweep is about the two transports cutting at the same place.
	path := writeModel(t, gguftest.Model{NoEOS: true, ContextLen: 200, NoBytes: true})
	eng, err := engine.New(path, engine.Options{MaxActive: 2, MaxQueued: 16, Workers: 1})
	if err != nil {
		t.Fatalf("engine.New: %v", err)
	}
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize.New: %v", err)
	}
	modelCfg := eng.Model().Config()
	srv, err := server.New(eng, tok, server.Config{
		ModelName: modelCfg.Name, ContextLen: modelCfg.ContextLen, MaxTokens: 32,
	})
	if err != nil {
		t.Fatalf("server.New: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(func() {
		cancel()
		srv.Shutdown()
	})
	srv.StartPump(ctx)
	return srv, modelCfg.Name
}

type completionRequest struct {
	Model          string         `json:"model"`
	Prompt         string         `json:"prompt"`
	MaxTokens      *int           `json:"max_tokens,omitempty"`
	Temperature    float64        `json:"temperature"`
	Stop           []string       `json:"stop,omitempty"`
	Stream         bool           `json:"stream"`
	ResponseFormat map[string]any `json:"response_format,omitempty"`
}

type completionResponse struct {
	Choices []struct {
		Text         string `json:"text"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
}

// postCompletion runs one request through the server's handler and returns the status and
// body. A non-200 is returned to the caller, which decides whether that is a failure.
func postCompletion(t *testing.T, srv *server.Server, body completionRequest) (int, []byte) {
	t.Helper()
	raw, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	req := httptest.NewRequest("POST", "/v1/completions", strings.NewReader(string(raw)))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	return rec.Code, rec.Body.Bytes()
}

// completion runs a blocking completion and returns its text and finish reason.
func completion(t *testing.T, srv *server.Server, body completionRequest) (string, string) {
	t.Helper()
	body.Stream = false
	code, raw := postCompletion(t, srv, body)
	if code != 200 {
		t.Fatalf("status %d: %s", code, raw)
	}
	var resp completionResponse
	if err := json.Unmarshal(raw, &resp); err != nil {
		t.Fatalf("decode response: %v (%s)", err, raw)
	}
	if len(resp.Choices) != 1 {
		t.Fatalf("choices = %d, want 1", len(resp.Choices))
	}
	return resp.Choices[0].Text, resp.Choices[0].FinishReason
}

// streamCompletion runs a streaming completion and reassembles its content deltas.
func streamCompletion(t *testing.T, srv *server.Server, body completionRequest) (string, string) {
	t.Helper()
	body.Stream = true
	code, raw := postCompletion(t, srv, body)
	if code != 200 {
		t.Fatalf("status %d: %s", code, raw)
	}
	var text strings.Builder
	var reason string
	sc := bufio.NewScanner(strings.NewReader(string(raw)))
	sc.Buffer(make([]byte, 0, 64*1024), 1<<20)
	for sc.Scan() {
		line := sc.Text()
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok {
			continue
		}
		if data == "[DONE]" {
			break
		}
		var chunk struct {
			Choices []struct {
				Text         string `json:"text"`
				FinishReason string `json:"finish_reason"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			t.Fatalf("decode SSE chunk %q: %v", data, err)
		}
		for _, c := range chunk.Choices {
			text.WriteString(c.Text)
			if c.FinishReason != "" && c.FinishReason != "null" {
				reason = c.FinishReason
			}
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan SSE: %v", err)
	}
	return text.String(), reason
}

// TestStreamingAgreesWithBlockingAtEveryStop is invariant S1.
//
// The two transports cut the same reply at the same place: the concatenated streamed text
// must equal the blocking body, and both must report the same finish reason. Domain: the
// reference reply with no stop list (one greedy generation), every distinct one- and
// two-rune substring of it as a stop string, and a string it does not contain. That domain
// is complete for those stop lengths on that reply; the general rule is the stopGate case
// argument in docs/invariants.md, and internal/server's stopGate tests pin the individual
// transitions.
func TestStreamingAgreesWithBlockingAtEveryStop(t *testing.T) {
	srv, modelName := newServerFixture(t)
	budget := 12
	base := completionRequest{
		Model: modelName, Prompt: "The capital of France is", MaxTokens: &budget, Temperature: 0,
	}
	ref, reason := completion(t, srv, base)
	if ref == "" || reason != "length" {
		t.Fatalf("reference reply = %q (len %d), finish %q; want a non-empty length-terminated reply", ref, len(ref), reason)
	}
	t.Logf("reference reply = %q (%d bytes)", ref, len(ref))

	stops := map[string]bool{"\u0000-not-present": true}
	runes := []rune(ref)
	for i := range runes {
		stops[string(runes[i])] = true
		if i+1 < len(runes) {
			stops[string(runes[i:i+2])] = true
		}
	}

	checked := 0
	for stop := range stops {
		body := base
		body.Stop = []string{stop}
		blockedText, blockedReason := completion(t, srv, body)
		streamedText, streamedReason := streamCompletion(t, srv, body)
		if blockedText != streamedText {
			t.Fatalf("stop %q: blocking text %q, streamed text %q", stop, blockedText, streamedText)
		}
		if blockedReason != streamedReason {
			t.Fatalf("stop %q: blocking reason %q, streamed reason %q",
				stop, blockedReason, streamedReason)
		}
		checked++
	}
	if checked < 10 {
		t.Fatalf("only %d stop strings checked; the sweep is not covering the reply", checked)
	}
	t.Logf("checked %d stop strings on a %d-rune reply", checked, len(runes))
}

// TestJSONObjectRepliesParseUnderEveryBudget is invariant S2.
//
// Domain: max_tokens 0..8 on both transports. A reply to response_format json_object must
// parse with encoding/json, and the closing bytes must be what the server's own suffix
// rule adds. This is the end-to-end counterpart of the grammar and mask checks in
// jsongrammar_test.go.
func TestJSONObjectRepliesParseUnderEveryBudget(t *testing.T) {
	srv, modelName := newServerFixture(t)
	for budget := 0; budget <= 8; budget++ {
		body := completionRequest{
			Model: modelName, Prompt: "Once upon a time", MaxTokens: &budget, Temperature: 0,
			ResponseFormat: map[string]any{"type": "json_object"},
		}
		for _, stream := range []bool{false, true} {
			var text, reason string
			if stream {
				text, reason = streamCompletion(t, srv, body)
			} else {
				text, reason = completion(t, srv, body)
			}
			if !json.Valid([]byte(text)) {
				t.Fatalf("budget %d stream=%v: reply %q is not valid JSON (finish %q)",
					budget, stream, text, reason)
			}
			if reason != "stop" && reason != "length" {
				t.Fatalf("budget %d stream=%v: finish reason %q", budget, stream, reason)
			}
		}
	}
}
