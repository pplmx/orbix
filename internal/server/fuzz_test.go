package server

import (
	"bytes"
	"encoding/json"
	"errors"
	"net/http/httptest"
	"strings"
	"testing"
)

// FuzzChatContentUnmarshal checks that no request body makes the content parser panic.
//
// chatContent is the server's only hand-written unmarshaler, and it is the path every chat
// message body takes: a string, an array of text parts, or something the caller got wrong. It
// inspects the first byte to decide which, then hands the rest to the decoder, so its inputs are
// whatever bytes a client sends.
//
// The property is that it always returns: either the content or an error naming what is wrong. A
// panic here would take down the serving goroutine on a malformed request, which is the one input
// a server cannot choose.
func FuzzChatContentUnmarshal(f *testing.F) {
	seeds := []string{
		`"hello"`,
		`""`,
		`null`,
		`["a","b"]`,
		`[{"type":"text","text":"hi"}]`,
		// Wrong shapes: each should be refused rather than crash.
		`[{"type":"text"}]`,
		`[{"text":"hi"}]`,
		`[{"type":"image_url","image_url":{"url":"x"}}]`,
		`[1,2,3]`,
		`{"type":"text","text":"hi"}`,
		`123`,
		`true`,
		`[`,
		`"unterminated`,
		``,
	}
	for _, s := range seeds {
		f.Add([]byte(s))
	}

	f.Fuzz(func(t *testing.T, data []byte) {
		var c chatContent
		err := c.UnmarshalJSON(data)
		if err != nil {
			// Any error is acceptable here, and the reason is worth stating because the first
			// version of this asserted two concrete types and the fuzzer immediately produced a
			// third. UnmarshalJSON is an inner component: writeDecodeError is what classifies a
			// failure, mapping *typeMismatchError and *paramError to their own codes and
			// everything else -- a *json.SyntaxError from a truncated body, say -- to
			// invalid_json. So the property this layer owes is that it returns an error carrying
			// a message, not that it returns one of a particular shape.
			if err.Error() == "" {
				t.Fatal("UnmarshalJSON returned an error with no message")
			}
			return
		}
		// Accepted, so the bytes described a content value. Nothing further is asserted about
		// the text -- it is whatever the input said -- only that the call returned a usable
		// value rather than leaving the receiver in a state a caller would trip over.
		_ = string(c)
	})
}

// TestChatContentRoundTripsItsAcceptedForms keeps the fuzz's accept branch reachable.
//
// If every input were refused the fuzz above would only exercise the error paths, and the success
// path it claims to cover would never run. That is what happened to the llama fuzz in an earlier
// round; this test pins the accepted forms so a change that started refusing them all would fail
// here rather than silently hollow out the fuzz.
func TestChatContentRoundTripsItsAcceptedForms(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{`"hello"`, "hello"},
		{`""`, ""},
		{`null`, ""},
		{`[{"type":"text","text":"hi"}]`, "hi"},
		{`[{"type":"text","text":"a"},{"type":"text","text":"b"}]`, "ab"},
		{`[]`, ""},
		// A bare string inside the array is refused: the parts are typed objects, and reading
		// its text anyway would be guessing. Asserted below rather than here.
	}
	for _, c := range cases {
		var got chatContent
		if err := got.UnmarshalJSON([]byte(c.in)); err != nil {
			t.Errorf("UnmarshalJSON(%s): %v", c.in, err)
			continue
		}
		if string(got) != c.want {
			t.Errorf("UnmarshalJSON(%s) = %q, want %q", c.in, got, c.want)
		}
	}

	// And the encoder, so the value survives a round trip through encoding/json.
	var c chatContent
	if err := json.Unmarshal([]byte(`[{"type":"text","text":"x"},{"type":"text","text":"y"}]`), &c); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if string(c) != "xy" {
		t.Errorf("through the decoder = %q, want %q", c, "xy")
	}
	// The refusal the table above left out: an array of bare strings. Its error is an
	// invalid_type naming the part that is not an object.
	var bad chatContent
	err := json.Unmarshal([]byte(`["x","y"]`), &bad)
	if err == nil {
		t.Fatal("an array of bare strings was accepted")
	}
	var pe *paramError
	if !errors.As(err, &pe) || pe.code != "invalid_type" {
		t.Errorf("the refusal is %T (%v), want an invalid_type paramError", err, err)
	}
	if !strings.Contains(err.Error(), "content part 0") {
		t.Errorf("the refusal %q does not name the part index", err)
	}
}

// FuzzDecodeJSON checks that no request body can take the decode path down or leave it returning
// a blank answer.
//
// The existing target covers chatContent, which is one field of one request. This covers the
// envelope: decodeJSON is what every POST on both endpoints goes through before anything else
// looks at the body, so its inputs are whatever bytes a client sends -- including the ones the
// decoder has to give up on. Three properties, each matching something the layer below can
// violate in a way the caller would trip over:
//
//   - it returns, so a malformed body cannot take the serving goroutine down;
//   - an error always carries a message, because writeDecodeError surfaces it to the caller and
//     an empty one produces an envelope with nothing in it;
//   - a nil error leaves the destination usable, since the handlers read it immediately.
//
// The destination is a chatRequest rather than `any` so the fuzzer reaches the fields that have
// their own unmarshalers -- messages, tool_choice, the numeric limits -- instead of stopping at
// "this is valid JSON".
func FuzzDecodeJSON(f *testing.F) {
	seeds := []string{
		`{}`,
		`{"messages":[{"role":"user","content":"hi"}]}`,
		`{"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}`,
		`{"messages":[],"max_tokens":8,"temperature":0.5,"top_p":0.9,"n":2}`,
		`{"model":"m","stream":true,"stream_options":{"include_usage":true}}`,
		`{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function",` +
			`"function":{"name":"f","parameters":{"type":"object"}}}]}`,
		`{"messages":[{"role":"user","content":"hi"}],"tool_choice":"required"}`,
		`{"prompt":"hi","suffix":null,"echo":true,"best_of":2}`,
		// Wrong shapes and truncations: each should be refused rather than crash.
		`{"messages":"x"}`,
		`{"messages":[1]}`,
		`{"messages":[{"role":1}]}`,
		`{"max_tokens":"8"}`,
		`{"max_tokens":-1}`,
		`{"temperature":true}`,
		`{"messages":[{"role":"user","content":`,
		`null`,
		`[]`,
		``,
	}
	for _, s := range seeds {
		f.Add([]byte(s))
	}

	f.Fuzz(func(t *testing.T, data []byte) {
		var req chatRequest
		w := httptest.NewRecorder()
		r := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(data))
		err := decodeJSON(w, r, &req, 1<<20)
		if err != nil {
			if err.Error() == "" {
				t.Fatal("decodeJSON returned an error with no message")
			}
			return
		}
		// Accepted, so the handlers read the destination. Touching the fields that have their own
		// unmarshalers is what would surface a receiver left half-built.
		_ = len(req.Messages)
		for _, m := range req.Messages {
			_ = string(m.Content)
		}
		_ = req.MaxTokens
	})
}

// FuzzCloseJSON drives the closer with arbitrary text and asserts the two promises its doc
// comment makes, on inputs nobody wrote by hand: what comes back parses, or the text came back
// untouched, and closing an already-closed text changes nothing.
//
// The grammar's own fuzzer (internal/jsongrammar, FuzzState) covers Finish for every prefix the
// parser accepts. This is the layer above it: what the server actually calls, with the walk over
// the text's bytes that decides whether the text was ever a document at all. A future edit there
// -- trimming trailing whitespace, or repairing a text the grammar refused -- turns the first
// assertion red, which is the rule that keeps a caller from receiving content the model did not
// write.
func FuzzCloseJSON(f *testing.F) {
	for _, s := range []string{
		``, `{"a":1}`, `{"a":1`, `[1,2`, `[`, `{`, `"s`, `{"a":`, `{"a":"x`,
		`true`, `null`, `fals`, `1e`, `1e+`, `-`, `-0.`, `12`,
		`xx`, `{"a" 1}`, "\x00", "nul\x00", `{"a":[{"b":`,
	} {
		f.Add(s)
	}

	f.Fuzz(func(t *testing.T, text string) {
		closed := closeJSON(text)
		if again := closeJSON(closed); again != closed {
			t.Fatalf("closeJSON is not idempotent: %q closed to %q, which closes again to %q",
				text, closed, again)
		}
		if closed == text {
			return // complete already, or not a text this grammar can finish: unchanged
		}
		if !json.Valid([]byte(closed)) {
			t.Fatalf("closeJSON(%q) = %q, which encoding/json cannot read", text, closed)
		}
	})
}

// FuzzStopGateMatchesTheWholeTextCut checks the property that makes streaming stop strings safe:
// pushing the text in any chunks and flushing at the end produces exactly what cutting the whole
// text produces, and reports the match at the same point.
//
// The gate holds back a tail that could still become a stop string, which is where a chunking
// bug hides: a suffix held too long loses bytes the caller should have had, and one released too
// early cannot be taken back once a stop spans the boundary. The documented promise is that
// streaming agrees with the non-streaming body "including a stop string that spans two chunks",
// and that sentence covers arbitrary splits rather than the two the tests happen to try.
//
// chunk is fuzzed too: zero and negative are clamped to one byte, which is the worst case for
// the held tail, while a value past the text's length means a single push.
func FuzzStopGateMatchesTheWholeTextCut(f *testing.F) {
	f.Add("hello world", " wor", "", 3)
	f.Add("abcXdef", "X", "", 1)
	f.Add("aabaab", "aab", "b", 2)
	f.Add("no match here", "zzz", "", 5)
	f.Add("", "x", "", 1)
	f.Add("aaaa", "aa", "aaa", 1)
	f.Add("the quick brown fox", "quick", "brown", 4)

	f.Fuzz(func(t *testing.T, text, stopA, stopB string, chunk int) {
		stops := []string{stopA, stopB}
		want, wantHit := cutAtStop(text, stops)

		g := &stopGate{stop: stops}
		var got strings.Builder
		found := false
		step := max(chunk, 1)
		for i := 0; i < len(text); i += step {
			release, hit := g.push(text[i:min(i+step, len(text))])
			got.WriteString(release)
			if hit {
				found = true
				break
			}
		}
		if !found {
			rest, matched := g.flush()
			got.WriteString(rest)
			found = matched
		}
		if got.String() != want {
			t.Fatalf("chunks of %d over %q with stops %q released %q, but cutting the whole text "+
				"gives %q", step, text, stops, got.String(), want)
		}
		if found != wantHit {
			t.Fatalf("chunks of %d over %q with stops %q reported a match: %v, want %v",
				step, text, stops, found, wantHit)
		}
	})
}

// FuzzKeptTokens checks the boundary the logprob list is cut at, for arbitrary entry texts and
// budgets.
//
// keptTokens decides how many entries describe the text the caller actually receives, and the
// boundary is where the mistakes live: one entry too many describes text the response does not
// show, one too few leaves a visible token without a log probability, and a straddling entry is
// dropped by design. The entries here are arbitrary strings, including empty ones and invalid
// UTF-8, because a byte-level vocabulary renders those as replacement characters and the budget is
// counted over the rendered text.
func FuzzKeptTokens(f *testing.F) {
	f.Add(0, "a", "b", "c")
	f.Add(0, "", "", "")
	f.Add(1, "ab", "", "c")
	f.Add(0, "", "cd", "")
	f.Add(0, "abc", "def", "ghi")
	f.Add(-1, "a", "b", "c")

	f.Fuzz(func(t *testing.T, retained int, a, b, c string) {
		described := []logprobText{{text: a}, {text: b}, {text: c}}
		keep, used := keptTokens(described, retained)

		if keep < 0 || keep > len(described) {
			t.Fatalf("keptTokens(%d, %v) kept %d entries", retained, []string{a, b, c}, keep)
		}
		sum := 0
		for i := 0; i < keep; i++ {
			sum += len(described[i].text)
		}
		if used != sum {
			t.Fatalf("keptTokens(%d, %v) reports %d bytes used for %d kept entries", retained,
				[]string{a, b, c}, used, keep)
		}
		if retained >= 0 && used > retained {
			t.Fatalf("keptTokens(%d, %v) kept %d bytes", retained, []string{a, b, c}, used)
		}
		// It may only stop where the next entry would not fit. An empty entry always fits, so
		// the check applies only when there is something left to fit.
		if keep < len(described) && len(described[keep].text) > 0 &&
			used+len(described[keep].text) <= retained {
			t.Fatalf("keptTokens(%d, %v) stopped after %d entries with room for the next", retained,
				[]string{a, b, c}, keep)
		}
		// A reply with nothing retained shows no text, so no entry may describe it.
		if retained == 0 && keep != 0 {
			t.Fatalf("keptTokens(0, %v) kept %d entries", []string{a, b, c}, keep)
		}
	})
}
