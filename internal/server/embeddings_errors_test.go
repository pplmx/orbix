package server

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/engine"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
	"github.com/pplmx/orbix/internal/tokenize"
)

// TestEmbeddingsContextOverflowIsA400 pins the status a caller who sent too much input gets.
//
// It was a 500. The check lived only inside engine.Embed, and writeEmbedError mapped everything it
// did not recognise to 500 -- "the embedding pass failed" -- so an input longer than the window,
// which is purely the caller's, told the caller the server had broken. Measured through this
// server: a 20,002-token input answered
//
//	500 {"error":{"message":"the embedding pass failed: engine: embed sequence 0 is 20002 tokens,
//	     context is 64","type":"server_error"}}
//
// The generation endpoint answers the same situation with 400 and code context_length_exceeded,
// which is what OpenAI's guidance tells a client to branch on; the asymmetry is the defect, not a
// stylistic difference. A client that retries a 500 -- and the SDKs do -- retries forever.
func TestEmbeddingsContextOverflowIsA400(t *testing.T) {
	srv, _ := newTestServer(t)

	w := embedRequest(t, srv, `{"input": [[`+idsExceeding(srv.cfg.ContextLen+1)+`]]}`)
	if w.Code != http.StatusBadRequest {
		t.Fatalf("status = %d for an input longer than the window, want 400; body: %s",
			w.Code, w.Body.String())
	}
	body := decodeBody[errorBody](t, w.Result())
	if body.Error.Code != "context_length_exceeded" {
		t.Errorf("code = %q, want \"context_length_exceeded\": OpenAI tells clients to branch on "+
			"this field, and an uncoded 400 leaves them unable to tell 'shorten and retry' from "+
			"'your request was malformed'", body.Error.Code)
	}
	if body.Error.Param != "input" {
		t.Errorf("param = %q, want \"input\": the embeddings endpoint names its field input, and "+
			"a client highlights whichever field `param` names", body.Error.Param)
	}
}

// TestEmbeddingsContextBoundary checks the edge the bound has to get right.
//
// An input of exactly ContextLen tokens is servable: an embedding pass reads the whole window and
// writes no continuation, so unlike a completion it needs no free position for a first token, and
// engine.Embed accepts that length. One token past it is not. Both sides are asserted because each
// caught a different mistake during this change: `>=` refused a request the engine serves, and
// removing the check let the engine's refusal escape as a 500.
func TestEmbeddingsContextBoundary(t *testing.T) {
	srv, _ := newTestServer(t)
	n := srv.cfg.ContextLen

	for _, size := range []int{n - 1, n} {
		w := embedRequest(t, srv, `{"input": [[`+idsExceeding(size)+`]]}`)
		if w.Code != http.StatusOK {
			t.Errorf("an input of %d tokens was answered %d, want 200: the window is %d and an "+
				"embedding pass can read all of it: %s", size, w.Code, n, w.Body.String())
		}
	}
	over := embedRequest(t, srv, `{"input": [[`+idsExceeding(n+1)+`]]}`)
	if over.Code != http.StatusBadRequest {
		t.Errorf("an input of %d tokens was answered %d, want 400: the engine refuses that "+
			"length, so accepting it here turns the caller's mistake into a 500",
			n+1, over.Code)
	}
}

// idsExceeding returns n comma-separated token ids inside the fixture's vocabulary.
//
// Token arrays rather than text, because the test needs to state the token count exactly: a
// string's encoded length depends on the tokenizer and would make every assertion above a guess.
func idsExceeding(n int) string {
	out := make([]string, n)
	for i := range out {
		out[i] = strconv.Itoa(5 + i%10)
	}
	return strings.Join(out, ",")
}

// TestEmbeddingsLargerThanMaxActiveAreChunked covers a request with more inputs than --max-active.
//
// Each sequence in one Embed call holds its own KV cache, so the engine refuses a batch wider
// than MaxActive: with a small paged pool that used to answer 503 with Retry-After for a request
// whose every input fits the pool one at a time, and with the contiguous layout one request could
// reserve an arena per input with no bound. The handler now splits the input list into chunks of
// MaxActive, so two 8-token inputs against one 16-position block and MaxActive 1 succeed in two
// consecutive rounds, each vector in input order.
func TestEmbeddingsLargerThanMaxActiveAreChunked(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize.New: %v", err)
	}
	eng, err := engine.New(path, engine.Options{
		MaxActive: 1, MaxQueued: 4, Blocks: 1, BlockSize: 16,
	})
	if err != nil {
		t.Fatalf("engine.New: %v", err)
	}
	cfg := eng.Model().Config()
	srv, err := New(eng, tok, Config{ModelName: cfg.Name, ContextLen: cfg.ContextLen})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	srv.StartPump(ctx)

	one := `[` + idsExceeding(8) + `]`
	w := embedRequest(t, srv, `{"input": [`+one+`, `+one+`]}`)
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d for two inputs with MaxActive 1, want 200; body: %s",
			w.Code, w.Body.String())
	}
	got := decodeBody[struct {
		Data []struct {
			Index int `json:"index"`
		} `json:"data"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}](t, w.Result())
	if len(got.Data) != 2 {
		t.Fatalf("data has %d entries, want 2 (one per input)", len(got.Data))
	}
	for i, d := range got.Data {
		if d.Index != i {
			t.Errorf("data[%d].index = %d, want %d (input order must survive chunking)", i, d.Index, i)
		}
	}
	if got.Usage.PromptTokens != 16 {
		t.Errorf("usage.prompt_tokens = %d, want 16 (the sum over both chunks)", got.Usage.PromptTokens)
	}
}

// TestWriteEmbedErrorMapsTheQueueFullArm covers the other arm by calling it directly.
//
// It is called rather than driven through the endpoint on purpose. Reaching this arm over HTTP
// needs the embed queue to be full at the instant the handler asks, and the test server starts a
// pump that drains it -- so the test would be racing the pump rather than exercising the mapping.
// writeEmbedError's own inputs are the two things it decides on (the error and the request's
// context), and both are constructible here, which is AGENTS.md's rule for an unreachable-looking
// branch: judge it by the function's parameters, not by the call chain.
func TestWriteEmbedErrorMapsTheQueueFullArm(t *testing.T) {
	srv, _ := newTestServer(t)
	before := srv.refusedQueueFull.Load()

	w := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/embeddings", nil)
	srv.writeEmbedError(w, req, engine.ErrQueueFull)

	if w.Code != http.StatusServiceUnavailable {
		t.Fatalf("status = %d for a full queue, want 503: the request was fine and would "+
			"succeed later, where 500 tells the client the server is broken", w.Code)
	}
	if got := w.Header().Get("Retry-After"); got != "1" {
		t.Errorf("Retry-After = %q, want \"1\": a client backs off by exactly what this says", got)
	}
	if got := srv.refusedQueueFull.Load(); got != before+1 {
		t.Errorf("refusedQueueFull = %d, want %d: the metric is what a dashboard reads to tell "+
			"overload from internal failure", got, before+1)
	}
	body := decodeBody[errorBody](t, w.Result())
	if !strings.Contains(body.Error.Message, "--max-active") {
		t.Errorf("the refusal does not name --max-active, so it does not say what to change: %q",
			body.Error.Message)
	}
}

// TestEmbeddingsPoolExhaustionIsA503 drives the whole path -- handler, engine translation and
// error mapping -- because the defect was a broken handoff between them: prefill failed inside
// llama, runEmbeds returned that error untranslated, and writeEmbedError had no case for it, so
// it fell through to 500.
//
// A pool of one 8-position block and a 9-token input is a well-formed request the per-input
// window check accepts (9 <= 64) but the pool cannot serve. That is capacity, not a fault, so the
// answer must be 503 with Retry-After, counted as a pool refusal.
func TestEmbeddingsPoolExhaustionIsA503(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize.New: %v", err)
	}
	eng, err := engine.New(path, engine.Options{
		MaxActive: 1, MaxQueued: 4, Blocks: 1, BlockSize: 8,
	})
	if err != nil {
		t.Fatalf("engine.New: %v", err)
	}
	cfg := eng.Model().Config()
	srv, err := New(eng, tok, Config{ModelName: cfg.Name, ContextLen: cfg.ContextLen})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	srv.StartPump(ctx)

	before := srv.refusedPool.Load()
	w := embedRequest(t, srv, `{"input": [[`+idsExceeding(9)+`]]}`)
	if w.Code != http.StatusServiceUnavailable {
		t.Fatalf("status = %d for an exhausted pool, want 503; body: %s", w.Code, w.Body.String())
	}
	if got := w.Header().Get("Retry-After"); got != "1" {
		t.Errorf("Retry-After = %q, want \"1\"", got)
	}
	if got := srv.refusedPool.Load(); got != before+1 {
		t.Errorf("refusedPool = %d, want %d", got, before+1)
	}
	body := decodeBody[errorBody](t, w.Result())
	if !strings.Contains(body.Error.Message, "block pool exhausted") {
		t.Errorf("message %q does not keep the pool's geometry", body.Error.Message)
	}
	for _, want := range []string{"--blocks", "--block-size"} {
		if !strings.Contains(body.Error.Message, want) {
			t.Errorf("message %q does not name %s", body.Error.Message, want)
		}
	}
}

// TestWriteEmbedErrorLeavesACancelledCallAlone is the third arm: a caller that hung up.
//
// Writing a body to a closed connection is at best wasted work and at worst an error the server
// logs as its own failure. The handler returns without writing, so the recorder stays empty.
func TestWriteEmbedErrorLeavesACancelledCallAlone(t *testing.T) {
	srv, _ := newTestServer(t)

	w := httptest.NewRecorder()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	req := httptest.NewRequest(http.MethodPost, "/v1/embeddings", nil).WithContext(ctx)

	srv.writeEmbedError(w, req, errors.New("any failure"))

	if w.Code != http.StatusOK || w.Body.Len() != 0 {
		t.Errorf("a cancelled call was answered with status %d and body %q, want nothing written",
			w.Code, w.Body.String())
	}
}
