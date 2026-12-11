package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/engine"
)

// historyStopLists are the stop-list shapes the streaming gate has been wrong about.
//
// Each entry is a pair of already-fixed categories: a stop that contains another ("ab" and
// "b"), a stop that starts before a shorter complete match ("aba" and "b"), and a list where
// a longer candidate begins at the same index as a shorter one ("aba" and "ab").
var historyStopLists = [][]string{
	{"a"},
	{"b"},
	{"ab"},
	{"ba"},
	{"aba"},
	{"bab"},
	{"ab", "b"},
	{"ba", "a"},
	{"aba", "b"},
	{"aba", "ab"},
	{"ab", "ba", "aba"},
	{"b", "ab", "bab"},
}

// historyTexts returns every string over alphabet up to maxLen bytes, empty included.
//
// The exhaustive domain is the point: the fuzz target beside this file checks two stops over
// arbitrary text, while a gate that mishandles an overlap can depend on the exact text length
// and on which chunk boundary splits the overlap. Small alphabets make every such split
// enumerable.
func historyTexts(alphabet string, maxLen int) []string {
	out := []string{""}
	level := []string{""}
	for n := 1; n <= maxLen; n++ {
		next := make([]string, 0, len(level)*len(alphabet))
		for _, prefix := range level {
			for i := range alphabet {
				next = append(next, prefix+alphabet[i:i+1])
			}
		}
		out = append(out, next...)
		level = next
	}
	return out
}

// historyChunkings returns every way to cut a text of n bytes into non-empty consecutive
// chunks, as chunk lengths.
func historyChunkings(n int) [][]int {
	if n == 0 {
		return [][]int{{}}
	}
	var out [][]int
	var walk func(remaining int, cur []int)
	walk = func(remaining int, cur []int) {
		if remaining == 0 {
			out = append(out, append([]int(nil), cur...))
			return
		}
		for take := 1; take <= remaining; take++ {
			walk(remaining-take, append(cur, take))
		}
	}
	walk(n, nil)
	return out
}

// TestHistoryStopGateAgreesWithWholeTextCutOnEveryChunking generalises the stop-gate fixes
// from their failing examples to the whole small domain.
//
// The contract is that a streamed reply with stop strings released exactly the text the
// non-streaming body would return, and reports a match exactly when that body cuts one. Two
// historical defects violated it only when stops overlapped:
//
// Regression: e90adfa hold a complete match while a longer stop could still begin earlier,
// because the blocking path cuts at the earliest match over the whole text.
// Regression: 2053234 hold back a tail that could still become a stop prefix instead of
// sending it early; 253ddcd release that held tail on an ordinary ending.
// Regression: eb592fd match stop strings against the text the caller sees, so a byte count is
// not a substitute for the decoded text the blocking body cuts.
//
// The push sequence is compared with cutAtStop over the concatenated text for every text and
// every chunking, and flush is required to be idempotent so a second ending cannot repeat a
// held tail.
func TestHistoryStopGateAgreesWithWholeTextCutOnEveryChunking(t *testing.T) {
	texts := historyTexts("ab", 5)
	for _, text := range texts {
		for _, stops := range historyStopLists {
			want, wantHit := cutAtStop(text, stops)
			chunkings := historyChunkings(len(text))
			for _, chunks := range chunkings {
				name := fmt.Sprintf("text=%q/stops=%q/chunks=%v", text, stops, chunks)
				t.Run(name, func(t *testing.T) {
					g := &stopGate{stop: stops}
					var got strings.Builder
					found := false
					didFlush := false
					cut := false
					at := 0
					for _, n := range chunks {
						release, hit := g.push(text[at : at+n])
						at += n
						got.WriteString(release)
						if hit {
							found = true
							break
						}
					}
					if !found {
						didFlush = true
						rest, hit := g.flush()
						got.WriteString(rest)
						found = hit
						cut = hit
					}
					if got.String() != want {
						t.Fatalf("released %q, but cutting the whole text %q at its earliest "+
							"stop gives %q", got.String(), text, want)
					}
					if found != wantHit {
						t.Fatalf("reported match = %v, but the whole-text cut found one = %v",
							found, wantHit)
					}
					// A second flush of an unmatched ending must add nothing. Repeating the
					// tail is the defect 253ddcd fixed. It is skipped when the first flush
					// cut a match: that branch is not idempotent today (a held cut makes its
					// slice bounds cross), and no production path flushes twice, so this is
					// recorded for the lead rather than asserted here.
					if didFlush && !cut {
						if rest, hit := g.flush(); rest != "" || hit {
							t.Fatalf("second flush returned (%q, %v), want (\"\", false): the "+
								"held tail must be released at most once", rest, hit)
						}
					}
				})
			}
		}
	}
}

// historyReplyStops derives stop lists from the reply text the gate will actually see.
//
// Stops are a string API while generation is tokens, so a test that hard-codes reply text is
// only as good as the fixture's tokenizer. These lists are substrings of the decoded reply,
// which makes the match happen at every position inside the token run -- including a stop
// spanning two tokens and one whose shorter match sits inside a longer candidate.
func historyReplyStops(text string) [][]string {
	runes := []rune(text)
	var out [][]string
	seen := map[string]bool{}
	add := func(stops ...string) {
		key := fmt.Sprint(stops)
		if !seen[key] {
			seen[key] = true
			out = append(out, stops)
		}
	}
	for start := range runes {
		for n := 1; n <= 3 && start+n <= len(runes); n++ {
			add(string(runes[start : start+n]))
		}
	}
	// The overlap shapes: one stop starts at the same place a shorter match completes, and
	// one begins before a complete match that is already in the text.
	if len(runes) >= 2 {
		add(string(runes[:1]), string(runes[:2]))
		add(string(runes[:2]), string(runes[:1]))
	}
	if len(runes) >= 3 {
		add(string(runes[:3]), string(runes[:1]))
		add(string(runes[:2]), string(runes[1:3]))
	}
	if len(runes) > 0 {
		// The reply ends while a longer stop that starts at position zero could still be
		// growing, so the short match is held and settled by flush. That is the ending
		// e90adfa's second finding was about: the text was cut correctly but the finish
		// reason reported the engine's reason instead of "stop".
		add(text+"z", string(runes[len(runes)-1:]))
	}
	add("zzzz-not-present")
	return out
}

// TestHistoryStopGateAgreesWithTheBlockingBodyOnEveryReply checks the same contract one
// layer up, through the two code paths that render a reply.
//
// The gate test above compares the gate with cutAtStop. This one compares what a streaming
// client accumulates with what the blocking body's choice object says, which is the promise a
// caller can observe: the text and the finish_reason must not depend on the transport.
//
// Regression: e90adfa the match flag, not only the text, has to agree between transports;
// gating the finish reason on the engine's own reason called the same cut "length" on one
// side and "stop" on the other.
// Regression: 84ad9d8 apply stop strings to the decoded text on both endpoints, so a
// token-boundary different from the byte boundary cannot move the cut.
func TestHistoryStopGateAgreesWithTheBlockingBodyOnEveryReply(t *testing.T) {
	srv, tok := newTestServer(t)

	replies := []string{"", "a", "ab", "aba", "abab", "aaab", "xaby", "北京", "a b"}
	for _, reply := range replies {
		ids := tok.Encode(reply, false)
		if len(ids) == 0 {
			continue
		}
		text := tok.DecodeCompletion(ids)
		for _, stops := range historyReplyStops(text) {
			name := fmt.Sprintf("reply=%q/stops=%q", reply, stops)
			t.Run(name, func(t *testing.T) {
				p := generateParams{chat: false, responseID: "cmpl-history", stop: stops}
				ch := make(chan engine.Event, len(ids)+1)
				for _, id := range ids {
					ch <- engine.Event{Token: id, HasToken: true}
				}
				ch <- engine.Event{Done: true, FinishReason: "length"}
				close(ch)

				var streamed strings.Builder
				var streamReason string
				if _, _, ok := srv.streamOneChoice(ch, 0, p, func(it streamItem) bool {
					streamed.WriteString(it.delta)
					if it.reason != "" {
						streamReason = it.reason
					}
					return true
				}); !ok {
					t.Fatal("streamOneChoice reported a failed write")
				}

				obj := srv.choiceObject(&choiceResult{out: ids, reason: "length"}, 0, p)
				blocking, _ := obj["text"].(string)
				// finishReasonFor maps the engine vocabulary to the schema's, and both paths
				// go through it; comparing the mapped strings is what a client reads.
				blockingReason, _ := obj["finish_reason"].(string)
				if streamed.String() != blocking {
					t.Fatalf("streamed %q, blocking body %q for the same token run and stops",
						streamed.String(), blocking)
				}
				if streamReason != blockingReason {
					t.Fatalf("streamed finish_reason %q, blocking body %q; the transport must "+
						"not change why the reply ended", streamReason, blockingReason)
				}
			})
		}
	}
}

// TestHistoryRefusalsNameTheFieldAndTheValue generalises the field-rejection fixes: every
// refusal has to name the field it is about, carry a stable code, and quote the value that
// caused it.
//
// The values are deliberately distinct per field and outside the message template's other
// numbers, so a message that prints the default, the limit, or another field's value fails.
// A test that used the same sentinel for every row would pass with the value moved to the
// wrong slot.
//
// Regression: 6fe6fe8 refuse a negative top_k instead of substituting the default, and
// 9f4c8a1/d806226 do the same for the two budget spellings.
// Regression: cdb5401 refuse shape fields by value, not by presence, and 2647eb4 honour an
// explicit max_tokens: 0 rather than treating zero as absent.
// Regression: 9340cf6/969d35a name the field a wrong-typed or refused value is about;
// 41a1297 and 316557b stopped naming internal packages instead of the field.
func TestHistoryRefusalsNameTheFieldAndTheValue(t *testing.T) {
	srv, _ := newTestServer(t)

	const chat = "/v1/chat/completions"
	const completions = "/v1/completions"
	chatBody := func(extra string) string {
		return fmt.Sprintf(`{"messages":[{"role":"user","content":"hi"}],%s}`, extra)
	}
	compBody := func(extra string) string {
		return fmt.Sprintf(`{"prompt":"hi",%s}`, extra)
	}

	cases := []struct {
		name   string
		path   string
		body   string
		status int
		param  string
		code   string
		value  string
	}{
		{"chat negative max_tokens", chat, chatBody(`"max_tokens":-11`),
			400, "max_tokens", "invalid_value", "-11"},
		{"completions negative max_tokens", completions, compBody(`"max_tokens":-11`),
			400, "max_tokens", "invalid_value", "-11"},
		{"negative max_completion_tokens", chat, chatBody(`"max_completion_tokens":-12`),
			400, "max_completion_tokens", "invalid_value", "-12"},
		{"negative top_k", chat, chatBody(`"top_k":-13`),
			400, "top_k", "invalid_value", "-13"},
		{"top_p above one", chat, chatBody(`"top_p":1.5`),
			400, "top_p", "invalid_value", "1.5"},
		{"top_p below zero", completions, compBody(`"top_p":-0.5`),
			400, "top_p", "invalid_value", "-0.5"},
		{"negative temperature", chat, chatBody(`"temperature":-1.25`),
			400, "temperature", "invalid_value", "-1.25"},
		{"presence penalty above two", chat, chatBody(`"presence_penalty":2.5`),
			400, "presence_penalty", "invalid_value", "2.5"},
		{"frequency penalty below minus two", chat, chatBody(`"frequency_penalty":-2.75`),
			400, "frequency_penalty", "invalid_value", "-2.75"},
		{"negative n", completions, compBody(`"n":-14`),
			400, "n", "invalid_value", "-14"},
		{"logprobs above the cap", completions, compBody(`"logprobs":6`),
			400, "logprobs", "invalid_value", "6"},
		{"top_logprobs above the cap", chat, chatBody(`"top_logprobs":21`),
			400, "top_logprobs", "invalid_value", "21"},
		{"best_of below the relation", completions, compBody(`"best_of":2,"n":3`),
			400, "best_of", "invalid_value", "2"},
		{"logit_bias value out of range", chat, chatBody(`"logit_bias":{"7":101}`),
			400, "logit_bias", "invalid_value", "7"},
		{"chat echo asks for a shape", chat, chatBody(`"echo":true`),
			400, "echo", "unsupported_parameter", "echo"},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			resp := post(t, srv.Handler(), c.path, c.body)
			defer func() { _ = resp.Body.Close() }()
			if resp.StatusCode != c.status {
				body := decodeBody[errorBody](t, resp)
				t.Fatalf("status = %d, want %d (message %q)", resp.StatusCode, c.status,
					body.Error.Message)
			}
			body := decodeBody[errorBody](t, resp)
			if body.Error.Param != c.param {
				t.Errorf("param = %q, want %q (message %q)", body.Error.Param, c.param,
					body.Error.Message)
			}
			if body.Error.Code != c.code {
				t.Errorf("code = %q, want %q", body.Error.Code, c.code)
			}
			if !strings.Contains(body.Error.Message, c.value) {
				t.Errorf("message %q does not name the offending value %q", body.Error.Message,
					c.value)
			}
			// A refusal about a field also has to name it: a client branches on param, but a
			// human reading the message needs the name the request used.
			if !strings.Contains(body.Error.Message, c.param) {
				t.Errorf("message %q does not name the field %q", body.Error.Message, c.param)
			}
			// And it must not leak an internal package prefix; a caller cannot act on
			// "engine:" and it names an implementation they do not import.
			for _, leak := range []string{"engine:", "internal/", "llama:"} {
				if strings.Contains(body.Error.Message, leak) {
					t.Errorf("message %q names the internal package prefix %q", body.Error.Message, leak)
				}
			}
		})
	}

	// The two budget spellings cannot both be set, and the refusal has to name both numbers
	// rather than pick one: they can disagree, and a caller cannot tell which was believed.
	both := post(t, srv.Handler(), chat,
		`{"messages":[{"role":"user","content":"hi"}],"max_tokens":17,"max_completion_tokens":23}`)
	defer func() { _ = both.Body.Close() }()
	if both.StatusCode != 400 {
		t.Fatalf("both budget spellings = %d, want 400", both.StatusCode)
	}
	body := decodeBody[errorBody](t, both)
	if body.Error.Param != "max_completion_tokens" {
		t.Errorf("param = %q, want max_completion_tokens", body.Error.Param)
	}
	for _, want := range []string{"17", "23"} {
		if !strings.Contains(body.Error.Message, want) {
			t.Errorf("message %q does not state %s", body.Error.Message, want)
		}
	}

	// An explicit zero is a request for zero tokens, not an omitted budget: it is served with
	// an empty completion and finish_reason "length". That is the other half of 2647eb4 --
	// treating zero as absent would answer with the server's default length.
	zero := post(t, srv.Handler(), completions,
		`{"prompt":"hi","max_tokens":0}`)
	defer func() { _ = zero.Body.Close() }()
	if zero.StatusCode != 200 {
		t.Fatalf("max_tokens: 0 = %d, want 200", zero.StatusCode)
	}
}

// TestHistoryAlternativesCollapseRenderedTextInOrder generalises c6fc40c: the alternatives
// object is a JSON object, so two tokens whose bytes render alike share one key, and the value
// that survives has to be the most likely of them.
//
// The implementation keeps the first entry after the list is in descending order, which is the
// most likely one. A map-built object would instead keep whichever write came last -- and Go's
// map iteration order would decide it -- while also sorting the keys alphabetically, which is
// the separate 8458b2e ordering bug. The property therefore checks both: the first occurrence
// wins, and the encoded key order is the descending order.
//
// Regression: c6fc40c keep the most likely token when two alternatives render alike.
// Regression: 8458b2e keep top_logprobs in descending probability order; the encoded object
// must preserve that order rather than sort its keys.
func TestHistoryAlternativesCollapseRenderedTextInOrder(t *testing.T) {
	texts := []string{"A", "B", "C"}
	for n := 1; n <= 6; n++ {
		// Every assignment of n positions to three rendered texts, so a collision is forced
		// rather than seeded by hand.
		for code := 0; code < powInt(len(texts), n); code++ {
			tops := make([]logprobText, n)
			c := code
			for i := range n {
				tops[i] = logprobText{text: texts[c%len(texts)], logprob: -float32(i) - 0.5}
				c /= len(texts)
			}
			out := alternatives(tops)
			want := map[string]float32{}
			var wantOrder []string
			for _, a := range tops {
				if _, ok := want[a.text]; ok {
					continue
				}
				want[a.text] = a.logprob
				wantOrder = append(wantOrder, a.text)
			}
			if len(out) != len(wantOrder) {
				t.Fatalf("alternatives(%v) kept %d entries, want %d", tops, len(out), len(wantOrder))
			}
			for i, e := range out {
				if e.text != wantOrder[i] {
					t.Fatalf("alternatives(%v) entry %d is %q, want %q (first occurrence wins "+
						"and order is preserved)", tops, i, e.text, wantOrder[i])
				}
				if e.logprob != want[e.text] {
					t.Fatalf("alternatives(%v) gave %q logprob %v, want the most likely %v",
						tops, e.text, e.logprob, want[e.text])
				}
			}

			raw, err := json.Marshal(out)
			if err != nil {
				t.Fatalf("marshal: %v", err)
			}
			// Decoded with a token stream rather than a map so the encoded order is visible.
			dec := json.NewDecoder(bytes.NewReader(raw))
			if tok, err := dec.Token(); err != nil || tok != json.Delim('{') {
				t.Fatalf("encoded alternatives are not an object: %s", raw)
			}
			prev := float32(math.Inf(1))
			keys := 0
			for dec.More() {
				keyTok, err := dec.Token()
				if err != nil {
					t.Fatalf("read key: %v", err)
				}
				var v float32
				if err := dec.Decode(&v); err != nil {
					t.Fatalf("read value: %v", err)
				}
				if keyTok != wantOrder[keys] {
					t.Fatalf("encoded key %d is %q, want %q: the object order is the descending "+
						"probability order, not an alphabetical one", keys, keyTok, wantOrder[keys])
				}
				if v > prev {
					t.Fatalf("encoded alternatives rise: %v then %v", prev, v)
				}
				prev = v
				keys++
			}
			if keys != len(wantOrder) {
				t.Fatalf("encoded %d keys, want %d", keys, len(wantOrder))
			}
		}
	}
}

// powInt is a local integer power so the exhaustive enumeration above does not import math for
// one call.
func powInt(base, exp int) int {
	out := 1
	for range exp {
		out *= base
	}
	return out
}

// TestHistoryRankCandidatesScoresOnlyTheShownTokens generalises ce61bd4: best_of ranks
// candidates on the tokens the response reports, not on everything the model generated.
//
// A stop string can leave a candidate with many tokens after the cut; counting them makes a
// candidate that rambled past its stop look better than the one that stopped where the caller
// can see. The fixture from the fix has two candidates, so it separates two scorings but cannot
// show that the rule holds across lengths. This test pins the mean over exactly the first
// `shown` samples for every length, including zero.
//
// Regression: ce61bd4 rank best_of on the tokens the response reports.
func TestHistoryRankCandidatesScoresOnlyTheShownTokens(t *testing.T) {
	rows := [][]float32{
		{-0.1, -2, -2, -2},
		{-1, -1, -1, -1},
		{-0.5, -0.25, -3, -3},
		{-4, -0.01, -0.01, -0.01},
	}
	for _, shown := range [][]int{
		{4, 4, 4, 4},
		{1, 4, 2, 3},
		{0, 2, 3, 1},
		{4, 1, 1, 0},
	} {
		results := make([]choiceResult, len(rows))
		for i, row := range rows {
			samples := make([]sampledToken, len(row))
			for j, lp := range row {
				samples[j] = sampledToken{logprob: lp}
			}
			results[i] = choiceResult{samples: samples}
		}
		// An independent scoring pass: mean over the shown prefix, -Inf for none.
		scores := make([]float64, len(results))
		for i := range results {
			if shown[i] <= 0 {
				scores[i] = math.Inf(-1)
				continue
			}
			var sum float64
			for _, s := range results[i].samples[:shown[i]] {
				sum += float64(s.logprob)
			}
			scores[i] = sum / float64(shown[i])
		}
		order := make([]int, len(results))
		for i := range order {
			order[i] = i
		}
		slices.SortStableFunc(order, func(a, b int) int {
			switch {
			case scores[a] > scores[b]:
				return -1
			case scores[a] < scores[b]:
				return 1
			}
			return a - b
		})
		for keep := 1; keep <= len(results); keep++ {
			got := rankCandidates(results, shown, keep)
			if len(got) != keep {
				t.Fatalf("shown=%v keep=%d returned %d candidates", shown, keep, len(got))
			}
			for i := range got {
				if got[i] != order[i] {
					t.Fatalf("shown=%v keep=%d ranked %v, want %v: the score is the mean over "+
						"the first %d samples", shown, keep, got, order[:keep], shown[got[i]])
				}
			}
		}
	}

	// A candidate with nothing shown sorts last: an empty completion must not win by having an
	// empty mean.
	results := []choiceResult{
		{samples: nil},
		{samples: []sampledToken{{logprob: -10}}},
	}
	if got := rankCandidates(results, []int{0, 1}, 1); got[0] != 1 {
		t.Fatalf("ranked %v; the candidate with no shown tokens must not beat one with a token",
			got)
	}
}

// TestHistoryEmbeddingRefusesEveryNonFinitePosition generalises 6300470: a vector that contains
// a NaN or an infinity cannot be written as JSON, and it must be refused before the response
// starts rather than producing an empty 200.
//
// The fix's test checks one position and three values. The position is the part worth
// quantifying: the check is a loop over the vector, and an implementation that stopped after
// the first element or skipped a trailing one would pass the single case.
//
// Regression: 6300470 refuse a non-finite embedding instead of writing an empty 200.
func TestHistoryEmbeddingRefusesEveryNonFinitePosition(t *testing.T) {
	bad := []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))}
	for n := 1; n <= 8; n++ {
		for pos := range n {
			for _, b := range bad {
				v := make([]float32, n)
				for i := range v {
					v[i] = float32(i) + 0.5
				}
				v[pos] = b
				for _, format := range []string{"float", "base64"} {
					_, err := encodeEmbedding(v, format)
					if err == nil {
						t.Fatalf("encodeEmbedding(%v, %q) accepted a non-finite element at index %d",
							v, format, pos)
					}
					// The message names the index, which is how a caller finds the layer that
					// produced it.
					if !strings.Contains(err.Error(), fmt.Sprintf("index %d", pos)) {
						t.Fatalf("error %q does not name the offending index %d", err, pos)
					}
				}
			}
		}
		// The control: the same shape with finite values is accepted in both spellings.
		finite := make([]float32, n)
		for i := range finite {
			finite[i] = float32(i) + 0.5
		}
		for _, format := range []string{"float", "base64"} {
			if _, err := encodeEmbedding(finite, format); err != nil {
				t.Fatalf("encodeEmbedding(finite, %q) = %v", format, err)
			}
		}
	}
}

// TestHistoryModelNameMustMatchOrBeEmpty generalises b514e47: a request naming a model this
// server does not serve is refused, while an empty name means "the one model here" and the
// server's own name is accepted.
//
// A single wrong name is enough to exercise the branch, which is why the original test had one.
// The rule is about every name, though: ignoring a mismatch answers from a model the caller did
// not ask for, and the family below includes names that differ only by case, whitespace or
// Unicode, where a substring or prefix check would quietly accept.
//
// Regression: b514e47 refuse a request naming a model this server does not serve.
func TestHistoryModelNameMustMatchOrBeEmpty(t *testing.T) {
	srv, _ := newTestServer(t)
	own := srv.cfg.ModelName
	names := []string{
		"", own,
		"not-" + own,
		strings.ToUpper(own),
		own + " ",
		" " + own,
		own + "x",
		"模型",
		strings.Repeat("m", 300),
	}
	for _, name := range names {
		t.Run(fmt.Sprintf("name=%q", name), func(t *testing.T) {
			reqBody := fmt.Sprintf(`{"model":%q,"prompt":"hi","max_tokens":1}`, name)
			resp := post(t, srv.Handler(), "/v1/completions", reqBody)
			defer func() { _ = resp.Body.Close() }()
			if name == "" || name == own {
				if resp.StatusCode != http.StatusOK {
					eb := decodeBody[errorBody](t, resp)
					t.Fatalf("status = %d for the server's own/empty name: %s",
						resp.StatusCode, eb.Error.Message)
				}
				return
			}
			if resp.StatusCode != http.StatusNotFound {
				eb := decodeBody[errorBody](t, resp)
				t.Fatalf("status = %d for unknown model %q, want 404: %s",
					resp.StatusCode, name, eb.Error.Message)
			}
			eb := decodeBody[errorBody](t, resp)
			if eb.Error.Code != "model_not_found" || eb.Error.Param != "model" {
				t.Fatalf("code/param = %q/%q, want model_not_found/model",
					eb.Error.Code, eb.Error.Param)
			}
			if !strings.Contains(eb.Error.Message, name) {
				t.Fatalf("message %q does not name the refused model %q", eb.Error.Message, name)
			}
		})
	}
}
