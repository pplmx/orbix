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

	w := embedRequest(t, srv, `{"input": [[`+idsExceeding(srv.cfg.ContextLen)+`]]}`)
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
// An input of ContextLen-1 tokens is servable and of ContextLen tokens is not, and that line is
// where an off-by-one shows up. Both directions are asserted here because a bound written as ">"
// refuses a legal request and one written as ">=" accepts a request the engine then rejects as a
// 500 -- the defect this pair exists for.
func TestEmbeddingsContextBoundary(t *testing.T) {
	srv, _ := newTestServer(t)
	n := srv.cfg.ContextLen

	ok := embedRequest(t, srv, `{"input": [[`+idsExceeding(n-1)+`]]}`)
	if ok.Code != http.StatusOK {
		t.Errorf("an input of %d tokens was refused with %d; the window is %d, so it fits: %s",
			n-1, ok.Code, n, ok.Body.String())
	}
	over := embedRequest(t, srv, `{"input": [[`+idsExceeding(n)+`]]}`)
	if over.Code != http.StatusBadRequest {
		t.Errorf("an input of exactly %d tokens was answered %d, want 400: the engine refuses "+
			"that length, so accepting it here turns the caller's mistake into a 500",
			n, over.Code)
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
