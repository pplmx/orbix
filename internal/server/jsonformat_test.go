package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguftest"
)

// TestJSONObjectRepliesAlwaysParse is the feature's contract, measured through HTTP.
//
// response_format: {"type": "json_object"} is OpenAI's promise that "the message the model
// generates is valid JSON". Until this feature existed the field was refused, and the refusal was
// honest; now it is served, so the promise has to hold for every request the server accepts --
// including the awkward ones below, which are chosen rather than convenient:
//
//   - max_tokens 1, where the whole document has to fit in a single token or none at all;
//   - max_tokens large, where the reply stops as soon as the document closes rather than spending
//     the budget;
//   - n: 3, where each choice is its own sequence and a shared constraint would have the second
//     one's grammar start where the first stopped;
//   - the chat endpoint as well as completions, because the two build their prompts differently
//     and the constraint must not depend on which one produced the tokens.
//
// Every reply is handed to encoding/json, which is the only judge here that this repository did
// not write. A test asserting "the object has a brace" would pass on `{`; this one does not.
func TestJSONObjectRepliesAlwaysParse(t *testing.T) {
	srv, _ := newTestServerModel(t, gguftest.Model{NoEOS: true, NoBytes: true})

	cases := []struct {
		name string
		path string
		body string
	}{
		{"completions, one token", "/v1/completions",
			`{"prompt": "hi", "max_tokens": 1, "response_format": {"type": "json_object"}}`},
		{"completions, short budget", "/v1/completions",
			`{"prompt": "hi", "max_tokens": 8, "response_format": {"type": "json_object"}}`},
		{"completions, long budget", "/v1/completions",
			`{"prompt": "hi", "max_tokens": 200, "response_format": {"type": "json_object"}}`},
		{"completions, greedy", "/v1/completions",
			`{"prompt": "hi", "max_tokens": 32, "temperature": 0,
			  "response_format": {"type": "json_object"}}`},
		{"completions, sampled", "/v1/completions",
			`{"prompt": "hi", "max_tokens": 32, "temperature": 1.3, "seed": 7,
			  "response_format": {"type": "json_object"}}`},
		{"completions, three choices", "/v1/completions",
			`{"prompt": "hi", "max_tokens": 16, "n": 3,
			  "response_format": {"type": "json_object"}}`},
		{"chat, long budget", "/v1/chat/completions",
			`{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64,
			  "response_format": {"type": "json_object"}}`},
		{"chat, one token", "/v1/chat/completions",
			`{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
			  "response_format": {"type": "json_object"}}`},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			resp := post(t, srv.Handler(), c.path, c.body)
			defer func() { _ = resp.Body.Close() }()
			if resp.StatusCode != http.StatusOK {
				body := decodeBody[errorBody](t, resp)
				t.Fatalf("status = %d, want 200: %s", resp.StatusCode, body.Error.Message)
			}
			var texts []string
			if c.path == "/v1/chat/completions" {
				var got chatResponse
				if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
					t.Fatalf("decoding the response: %v", err)
				}
				for _, ch := range got.Choices {
					texts = append(texts, ch.Message.Content)
				}
			} else {
				var got completionResponse
				if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
					t.Fatalf("decoding the response: %v", err)
				}
				for _, ch := range got.Choices {
					texts = append(texts, ch.Text)
				}
			}
			if len(texts) == 0 {
				t.Fatalf("the response carried no choices")
			}
			for i, text := range texts {
				var v any
				if err := json.Unmarshal([]byte(text), &v); err != nil {
					t.Errorf("choice %d is %q, which is not a JSON document: %v", i, text, err)
				}
			}
		})
	}
}

// TestJSONObjectStopsWhenTheDocumentCloses checks that the constraint ends the reply rather than
// letting it spend the budget after the JSON is complete.
//
// A reply that closes its object in six tokens and then emits 250 more characters of padding
// parses perfectly and is not what the endpoint promised. The sequence therefore stops on the
// constraint's Satisfied signal, and the observable consequence is a completion far shorter than
// the budget -- `finish_reason: "stop"`, not "length", because a closed document is a finished
// answer.
func TestJSONObjectStopsWhenTheDocumentCloses(t *testing.T) {
	srv, _ := newTestServerModel(t, gguftest.Model{NoEOS: true, NoBytes: true})
	resp := post(t, srv.Handler(), "/v1/completions",
		`{"prompt": "hi", "max_tokens": 400, "response_format": {"type": "json_object"}}`)
	defer func() { _ = resp.Body.Close() }()

	var got completionResponse
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decoding the response: %v", err)
	}
	if len(got.Choices) != 1 {
		t.Fatalf("choices = %d, want 1", len(got.Choices))
	}
	text := got.Choices[0].Text
	var v any
	if err := json.Unmarshal([]byte(text), &v); err != nil {
		t.Fatalf("the reply %q is not a JSON document: %v", text, err)
	}
	// Two assertions, and the second is the one that matters.
	//
	// The token count is a weak check: a reply that closed its document and then padded the
	// budget with whitespace still comes in under any bound loose enough to accommodate what the
	// model writes -- measured, `true` followed by 56 spaces is 61 tokens of a 400-token budget,
	// which passes a "fewer than 400" test while proving nothing.
	//
	// finish_reason is the faithful signal. A document that closed ends the sequence at "stop";
	// one that spent the budget padding ends at "length". Only the first is the feature working,
	// and the distinction is what the endpoint reports to the caller.
	if reason := got.Choices[0].FinishReason; reason != "stop" {
		t.Errorf("finish_reason = %q for a reply that closed its document; want \"stop\""+
			" (reply %q, %d tokens)", reason, text, got.Usage.CompletionTokens)
	}
	// The padding case is also visible in the text itself, and a trailing run of whitespace
	// longer than a newline is exactly what a sequence that kept generating after the document
	// closed produces.
	if trimmed := strings.TrimRight(text, " \t\r\n"); len(trimmed) < len(text)-2 {
		t.Errorf("the reply has %d bytes of trailing whitespace, so generation continued after "+
			"the document closed: %q", len(text)-len(trimmed), text)
	}
}

// TestJSONObjectSurvivesABiasThatWouldBreakIt checks the interaction the precedence rule
// encodes.
//
// A logit_bias can raise any token, including ones the grammar forbids. The constraint is applied
// outside the bias, so the promise wins -- and the reply is still a document. The reverse order
// would let a caller's bias break the guarantee the same caller asked for.
func TestJSONObjectSurvivesABiasThatWouldBreakIt(t *testing.T) {
	srv, _ := newTestServerModel(t, gguftest.Model{NoEOS: true, NoBytes: true})
	// A bias of 100 on every single-character token is the hostile case: it makes the model want
	// to emit ordinary letters, which are legal only inside a string.
	body := `{"prompt": "hi", "max_tokens": 12, "logit_bias": {"5": 100, "6": 100, "7": 100},
	          "response_format": {"type": "json_object"}}`
	resp := post(t, srv.Handler(), "/v1/completions", body)
	defer func() { _ = resp.Body.Close() }()
	var got completionResponse
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decoding the response: %v", err)
	}
	if len(got.Choices) != 1 {
		t.Fatalf("choices = %d, want 1", len(got.Choices))
	}
	var v any
	if err := json.Unmarshal([]byte(got.Choices[0].Text), &v); err != nil {
		t.Fatalf("a logit_bias broke the JSON promise: reply %q, %v", got.Choices[0].Text, err)
	}
}

// TestJSONObjectStreamsParseableContent checks the streaming path, which assembles text
// differently from the blocking one and must reach the same guarantee.
//
// collectStream is the same helper the reassembly test uses, so what is compared here is the text
// a streaming client actually accumulates.
func TestJSONObjectStreamsParseableContent(t *testing.T) {
	srv, _ := newTestServerModel(t, gguftest.Model{NoEOS: true, NoBytes: true})
	resp := post(t, srv.Handler(), "/v1/completions",
		`{"prompt": "hi", "max_tokens": 16, "stream": true,
		  "response_format": {"type": "json_object"}}`)
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	content := collectStream(t, resp.Body)
	var v any
	if err := json.Unmarshal([]byte(content), &v); err != nil {
		t.Fatalf("the streamed reply %q is not a JSON document: %v", content, err)
	}
}

// TestJSONObjectLeavesTextModeAlone is the control: the default path must be untouched.
//
// The constraint wraps a sampler, so a bug in the wrapping would change every reply. A request
// without response_format has to behave exactly as it did before the feature, which is what this
// pins by asking for prose with a generous budget and requiring the reply not to be forced into a
// JSON document.
func TestJSONObjectLeavesTextModeAlone(t *testing.T) {
	srv, _ := newTestServerModel(t, gguftest.Model{NoEOS: true, NoBytes: true})
	resp := post(t, srv.Handler(), "/v1/completions", `{"prompt": "hi", "max_tokens": 16}`)
	defer func() { _ = resp.Body.Close() }()
	var got completionResponse
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decoding the response: %v", err)
	}
	if len(got.Choices) != 1 {
		t.Fatalf("choices = %d, want 1", len(got.Choices))
	}
	text := got.Choices[0].Text
	// Not an assertion that prose is produced -- the fixture's weights are constructed, so what
	// it says is arbitrary. What must not happen is a reply the constraint shaped: a document
	// that closes early would have stopped generation, so a full-budget reply proves the mask was
	// not applied.
	if got.Usage.CompletionTokens < 16 {
		t.Fatalf("a plain request generated %d of its 16 tokens; the constraint is leaking into "+
			"requests that did not ask for it (reply %q)", got.Usage.CompletionTokens, text)
	}
}

// TestJSONObjectStreamsParseableUnderEveryBudget is the constraint's promise at the boundary a
// budget puts on it: whatever max_tokens is, the text a streaming client accumulates parses.
//
// TestJSONObjectStreamsParseableContent above uses a budget of 16, which is generous enough that
// the generated token lands mid-document and the reply closes itself. That made it blind to the
// case this test exists for: with max_tokens 1 the mask refuses every token, so nothing is
// generated at all, and the streamed reply was the empty string -- which does not parse. Measured
// on /v1/completions with max_tokens 1: the blocking path returned "null" and parsed, the
// streaming path returned "" and did not. Same request, same budget, two answers.
//
// The budgets below include 1 deliberately. It is the smallest budget the API accepts and the one
// a client uses to ask "what is the cheapest legal answer", and it is exactly where a mask that
// refuses every token leaves an empty document.
func TestJSONObjectStreamsParseableUnderEveryBudget(t *testing.T) {
	srv, _ := newTestServerModel(t, gguftest.Model{NoEOS: true, NoBytes: true})
	for _, budget := range []int{1, 2, 3, 4, 5, 8} {
		for _, path := range []string{"/v1/completions", "/v1/chat/completions"} {
			t.Run(fmt.Sprintf("%s/budget=%d", path, budget), func(t *testing.T) {
				var body string
				if path == "/v1/chat/completions" {
					body = fmt.Sprintf(`{"messages": [{"role": "user", "content": "hi"}], `+
						`"max_tokens": %d, "stream": true, `+
						`"response_format": {"type": "json_object"}}`, budget)
				} else {
					body = fmt.Sprintf(`{"prompt": "hi", "max_tokens": %d, "stream": true, `+
						`"response_format": {"type": "json_object"}}`, budget)
				}
				resp := post(t, srv.Handler(), path, body)
				if resp.StatusCode != http.StatusOK {
					_ = resp.Body.Close()
					t.Fatalf("status = %d, want 200", resp.StatusCode)
				}
				content := collectStream(t, resp.Body)
				var v any
				if err := json.Unmarshal([]byte(content), &v); err != nil {
					t.Errorf("the streamed reply %q with a %d-token budget is not a JSON "+
						"document: %v", content, budget, err)
				}
			})
		}
	}
}

// TestJSONObjectStreamsTheSameTextAsItBlocks pins that the two transports agree.
//
// The promise is about the reply, not about the transport, so a client that streams and one that
// does not must receive the same document for the same request. Before the streaming path closed
// its reply they did not: with max_tokens 1 the blocking body was "null" and the streamed text
// was "". Equality is a stronger claim than "both parse" -- a streaming path that appended
// something merely valid, or that closed at a different point, would satisfy the parse test and
// change what the caller sees.
func TestJSONObjectStreamsTheSameTextAsItBlocks(t *testing.T) {
	srv, _ := newTestServerModel(t, gguftest.Model{NoEOS: true, NoBytes: true})
	for _, budget := range []int{1, 2, 3, 4, 5, 8, 16} {
		t.Run(fmt.Sprintf("budget=%d", budget), func(t *testing.T) {
			body := fmt.Sprintf(`{"prompt": "hi", %%s "max_tokens": %d, `+
				`"response_format": {"type": "json_object"}}`, budget)
			blockingResp := post(t, srv.Handler(), "/v1/completions", fmt.Sprintf(body, ""))
			var blocking completionResponse
			if err := json.NewDecoder(blockingResp.Body).Decode(&blocking); err != nil {
				_ = blockingResp.Body.Close()
				t.Fatalf("decoding the blocking body: %v", err)
			}
			_ = blockingResp.Body.Close()

			streamResp := post(t, srv.Handler(), "/v1/completions", fmt.Sprintf(body, `"stream": true,`))
			streamed := collectStream(t, streamResp.Body)

			want := blocking.Choices[0].Text
			if streamed != want {
				t.Errorf("the streamed text is %q and the blocking text is %q for the same "+
					"request; the json_object promise is about the reply, so the transport must "+
					"not change it", streamed, want)
			}
		})
	}
}

// TestJSONObjectRefusesEcho pins the one combination where the JSON promise and another field
// cannot both hold.
//
// `echo: true` puts the prompt ahead of the generated text. Under json_object the generated part
// is constrained to be a JSON document, so the reply becomes the prompt concatenated with that
// document -- measured: "prompt textnull" -- and no amount of closing the document makes that
// parse. The two fields are individually reasonable and jointly impossible, so the pair is refused
// by name rather than served as text that breaks the guarantee the request asked for.
//
// This mirrors the suffix+echo refusal next to it: same shape of conflict, same answer, and the
// message names both fields so a client knows which one to drop.
func TestJSONObjectRefusesEcho(t *testing.T) {
	srv, _ := newTestServerModel(t, gguftest.Model{NoEOS: true, NoBytes: true})
	for _, body := range []string{
		`{"prompt": "hi", "max_tokens": 4, "echo": true,
		  "response_format": {"type": "json_object"}}`,
		`{"prompt": "hi", "max_tokens": 4, "echo": true, "stream": true,
		  "response_format": {"type": "json_object"}}`,
	} {
		resp := post(t, srv.Handler(), "/v1/completions", body)
		if resp.StatusCode != http.StatusBadRequest {
			_ = resp.Body.Close()
			t.Fatalf("status = %d for echo with json_object, want 400: the echoed prompt makes "+
				"the reply unparseable whatever the generated part is", resp.StatusCode)
		}
		var e errorBody
		if err := json.NewDecoder(resp.Body).Decode(&e); err != nil {
			_ = resp.Body.Close()
			t.Fatalf("decoding the refusal: %v", err)
		}
		_ = resp.Body.Close()
		for _, want := range []string{"echo", "response_format"} {
			if !strings.Contains(e.Error.Message, want) {
				t.Errorf("the refusal does not name %s, so a client cannot tell which field to "+
					"drop: %q", want, e.Error.Message)
			}
		}
	}

	// The control: each field on its own still works. Without this, a check that refused echo
	// outright -- or json_object outright -- would satisfy the assertions above.
	echoOnly := post(t, srv.Handler(), "/v1/completions",
		`{"prompt": "hi", "max_tokens": 4, "echo": true}`)
	if echoOnly.StatusCode != http.StatusOK {
		_ = echoOnly.Body.Close()
		t.Errorf("echo on its own answered %d, want 200", echoOnly.StatusCode)
	}
	_ = echoOnly.Body.Close()
	jsonOnly := post(t, srv.Handler(), "/v1/completions",
		`{"prompt": "hi", "max_tokens": 4, "response_format": {"type": "json_object"}}`)
	if jsonOnly.StatusCode != http.StatusOK {
		_ = jsonOnly.Body.Close()
		t.Errorf("json_object on its own answered %d, want 200", jsonOnly.StatusCode)
	}
	_ = jsonOnly.Body.Close()
}

// TestNullResponseFormatIsAbsent pins response_format: null against the optional-field rule.
//
// Every other optional member treats JSON null as absent -- temperature, top_p, suffix, echo,
// max_tokens and stream all do. response_format is a RawMessage, so null reached the unmarshal
// with len(raw)==4 and was refused as "response_format type \"\" is not one this server knows":
// an invalid_value about the empty string rather than about the null the caller sent.
// It must be accepted as no constraint on both endpoints, while {} and {"type":null} (which
// really are missing the required type) keep the invalid_value answer.
func TestNullResponseFormatIsAbsent(t *testing.T) {
	srv, _ := newTestServer(t)
	accepted := []struct{ name, path, body string }{
		{"completions", "/v1/completions",
			`{"prompt": "hi", "max_tokens": 1, "response_format": null}`},
		{"chat", "/v1/chat/completions",
			`{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
			  "response_format": null}`},
		{"completions with echo", "/v1/completions",
			`{"prompt": "hi", "max_tokens": 1, "echo": true, "response_format": null}`},
	}
	for _, c := range accepted {
		t.Run(c.name, func(t *testing.T) {
			resp := post(t, srv.Handler(), c.path, c.body)
			if resp.StatusCode != http.StatusOK {
				e := decodeBody[errorBody](t, resp)
				t.Fatalf("status = %d, want 200: %s", resp.StatusCode, e.Error.Message)
			}
			_ = resp.Body.Close()
		})
	}

	refused := []struct {
		name, body, param, code, want string
	}{
		{"empty object", `{"prompt": "hi", "max_tokens": 1, "response_format": {}}`,
			"response_format", "invalid_value", `response_format type "" is not one`},
		{"null type", `{"prompt": "hi", "max_tokens": 1, "response_format": {"type": null}}`,
			"response_format", "invalid_value", `response_format type "" is not one`},
		{"wrong type", `{"prompt": "hi", "max_tokens": 1, "response_format": 5}`,
			"response_format", "invalid_type", "response_format must be an object, but it is number"},
		{"array value", `{"prompt": "hi", "max_tokens": 1, "response_format": []}`,
			"response_format", "invalid_type", "response_format must be an object, but it is array"},
		{"string value", `{"prompt": "hi", "max_tokens": 1, "response_format": "json_object"}`,
			"response_format", "invalid_type", "response_format must be an object, but it is string"},
		{"boolean value", `{"prompt": "hi", "max_tokens": 1, "response_format": true}`,
			"response_format", "invalid_type", "response_format must be an object, but it is boolean"},
		{"numeric type member",
			`{"prompt": "hi", "max_tokens": 1, "response_format": {"type": 5}}`,
			"response_format.type", "invalid_type",
			"response_format.type must be a string, but it is number"},
		{"boolean type member",
			`{"prompt": "hi", "max_tokens": 1, "response_format": {"type": true}}`,
			"response_format.type", "invalid_type",
			"response_format.type must be a string, but it is boolean"},
	}
	for _, c := range refused {
		t.Run(c.name+" still refused", func(t *testing.T) {
			resp := post(t, srv.Handler(), "/v1/completions", c.body)
			if resp.StatusCode != http.StatusBadRequest {
				_ = resp.Body.Close()
				t.Fatalf("status = %d, want 400", resp.StatusCode)
			}
			e := decodeBody[errorBody](t, resp)
			if e.Error.Param != c.param || e.Error.Code != c.code {
				t.Errorf("param/code = %q/%q, want %s/%s", e.Error.Param, e.Error.Code,
					c.param, c.code)
			}
			if !strings.Contains(e.Error.Message, c.want) {
				t.Errorf("message = %q, want it to contain %q", e.Error.Message, c.want)
			}
		})
	}
}

// TestJSONObjectWithTopLogprobsAnswers pins that the two features compose.
//
// A constrained request that also asks for alternatives describes a row where nearly every logit
// has been set to negative infinity. The alternatives were selected from that row without looking,
// so a masked token could land in the list, and its log probability is -Inf -- a number JSON has no
// spelling for. Measured: `logprobs: 2` with json_object answered **200 with an empty body**,
// `logprobs: 1` answered normally, and plain logprobs without the constraint answered normally.
//
// The empty body is the second defect this test covers. writeJSON discarded the encoder's error
// after writing the 200 header, so an unencodable body produced a successful status with nothing
// in it -- the worst shape for a client, which cannot tell it from a truncated connection.
func TestJSONObjectWithTopLogprobsAnswers(t *testing.T) {
	srv, _ := newTestServerModel(t, gguftest.Model{NoEOS: true, NoBytes: true})
	for _, top := range []int{1, 2, 3, 5} {
		t.Run(fmt.Sprintf("logprobs=%d", top), func(t *testing.T) {
			body := fmt.Sprintf(`{"prompt": "hi", "max_tokens": 8, "logprobs": %d, `+
				`"response_format": {"type": "json_object"}}`, top)
			resp := post(t, srv.Handler(), "/v1/completions", body)
			raw, err := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if err != nil {
				t.Fatalf("reading the body: %v", err)
			}
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status = %d, want 200; body: %s", resp.StatusCode, raw)
			}
			if len(raw) == 0 {
				t.Fatalf("a 200 response carried no body: the encoder failed and writeJSON " +
					"discarded the error after the status was already sent")
			}
			var got completionResponse
			if err := json.Unmarshal(raw, &got); err != nil {
				t.Fatalf("decoding the body: %v; body: %s", err, raw)
			}
			if len(got.Choices) != 1 {
				t.Fatalf("choices = %d, want 1", len(got.Choices))
			}
			// The reply still has to be a JSON document: adding logprobs must not cost the
			// guarantee the request asked for.
			var v any
			if err := json.Unmarshal([]byte(got.Choices[0].Text), &v); err != nil {
				t.Errorf("the reply %q is not a JSON document: %v", got.Choices[0].Text, err)
			}
		})
	}
}

// TestJSONObjectStopCutLogprobsUseTheCutText pins that the closure bytes are not taken for
// generated text when the logprob list is filtered.
//
// The reply is "true" and the mask stops at the closing document, so the closing bytes add
// nothing here; with stop "u" the cut is "tr" and the closure turns it back into "true". The
// blocking path filtered its entries against the closed text and reported the stop-cut "u" and
// "e" entries beside a reply whose visible "ue" was closure bytes, while the streaming path
// (which filters chunk by chunk) reported only "t" and "r". Filtering against the pre-closure
// cut text keeps both transports on "t","r", and stop "e" reports "t","r","u" on both.
func TestJSONObjectStopCutLogprobsUseTheCutText(t *testing.T) {
	srv, _ := newTestServerModel(t, gguftest.Model{NoEOS: true, ContextLen: 256, NoBytes: true})
	cases := []struct {
		name string
		stop string
		want []string
	}{
		{"stop removes the tail the closure spells", "u", []string{"t", "r"}},
		{"stop at the last generated byte", "e", []string{"t", "r", "u"}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			body := fmt.Sprintf(`{"prompt":"hi","max_tokens":16,"temperature":0,
				"response_format":{"type":"json_object"},"logprobs":2,"stop":[%q]}`, c.stop)
			resp := post(t, srv.Handler(), "/v1/completions", body)
			var got struct {
				Choices []struct {
					Text     string `json:"text"`
					Logprobs *struct {
						Tokens []string `json:"tokens"`
					} `json:"logprobs"`
				} `json:"choices"`
			}
			if err := json.Unmarshal([]byte(readBody(t, resp)), &got); err != nil {
				t.Fatalf("decode: %v", err)
			}
			choice := got.Choices[0]
			if choice.Text != "true" {
				t.Fatalf("text = %q, the fixture no longer produces the closed reply this test needs",
					choice.Text)
			}
			if choice.Logprobs == nil {
				t.Fatal("no logprobs for a request that asked for them")
			}
			if fmt.Sprint(choice.Logprobs.Tokens) != fmt.Sprint(c.want) {
				t.Errorf("blocking tokens = %v, want %v: the closure bytes must not be taken for "+
					"generated entries the stop cut removed", choice.Logprobs.Tokens, c.want)
			}
		})
	}
}

// TestWriteJSONReportsAnEncodingFailure covers the second half of that defect.
// TestWriteJSONReportsAnEncodingFailure covers the second half of that defect.
//
// writeJSON wrote the status and then discarded the encoder's error, so a body JSON cannot spell
// -- a logprob of -Inf was the one that occurred -- became a 200 with nothing in it. That is the
// worst shape a failure can take here: the client sees a success it cannot parse and has no way to
// tell it from a truncated connection, and nothing in the server said otherwise.
//
// The status cannot be changed once the header is sent, so the assertion is that the failure is
// reported. A handler that logs nothing is what made this take a panic instrumenting writeJSON to
// find.
func TestWriteJSONReportsAnEncodingFailure(t *testing.T) {
	var buf bytes.Buffer
	old := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))
	t.Cleanup(func() { slog.SetDefault(old) })

	w := httptest.NewRecorder()
	writeJSON(w, http.StatusOK, map[string]any{"impossible": math.Inf(-1)})

	if !strings.Contains(buf.String(), "encoding the response body failed") {
		t.Fatalf("an unencodable body was served silently; the log says %q", buf.String())
	}
	// And it has to name the cause, not just the fact: the message is what an operator greps
	// for, and "failed" alone sends them to the handler rather than to the value.
	if !strings.Contains(buf.String(), "-Inf") {
		t.Errorf("the log does not name the unencodable value: %q", buf.String())
	}
}

// TestJSONSuffixClosesWhatIsOpenAndNothingElse pins the two sentences closeJSON's doc comment
// turns on: a complete document is given nothing more, and a text the grammar cannot parse is
// returned unchanged rather than repaired by guesswork.
//
// Both are visible to a caller -- a second closing brace is an invalid reply, and content the
// model never wrote is worse -- but nothing tested them at this level: the request tests see the
// suffix only after a whole reply has been assembled, so a rule that happened to be right for the
// shape they generate would pass. The last loop is the idempotence claim itself, checked on every
// case rather than argued from the sampler's behaviour.
func TestJSONSuffixClosesWhatIsOpenAndNothingElse(t *testing.T) {
	cases := []struct{ text, suffix string }{
		// Complete documents: nothing is owed.
		{`{"a":1}`, ""},
		{`[1,2]`, ""},
		{`"s"`, ""},
		{`true`, ""},
		{`null`, ""},
		// Open containers, whose shortest completion is the closing byte alone.
		{`{"a":1`, "}"},
		{`[1,2`, "]"},
		{`{"a":[1,2`, "]}"},
		// An open string and an open string member, which need the quote before the brace.
		{`"s`, `"`},
		{`{"a":"x`, `"}`},
		{`{"a":"x"`, "}"},
		// A member with no value gets the shortest one.
		{`{"a":`, "null}"},
		// Nothing written at all: the grammar's initial state still has to close, and its
		// shortest document is null rather than an empty reply.
		{``, "null"},
		// Not JSON: the text comes back untouched, because a repair here would invent content.
		{`xx`, ""},
	}
	for _, c := range cases {
		if got := jsonSuffix(c.text); got != c.suffix {
			t.Errorf("jsonSuffix(%q) = %q, want %q", c.text, got, c.suffix)
		}
		closed := closeJSON(c.text)
		if got := closeJSON(closed); got != closed {
			t.Errorf("closeJSON(%q) = %q, but closing the result again gives %q: the suffix has to "+
				"be idempotent", c.text, closed, got)
		}
		if c.text == "xx" {
			if closed != "xx" {
				t.Errorf("closeJSON(%q) = %q, want it unchanged", c.text, closed)
			}
			continue
		}
		if !json.Valid([]byte(closed)) {
			t.Errorf("closeJSON(%q) = %q, which is not valid JSON", c.text, closed)
		}
	}
}
