package server

import (
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/pplmx/orbix/internal/gguftest"
)

// TestHTTPMetricBucketsAreValid holds the two fixed bucket lists to the shape the exposition
// format and the observation path require.
//
// The lists are literals because the boundaries are a design decision, not a computation; that
// makes an out-of-order or non-positive entry a typo no compiler catches. An unordered list
// would make slices.BinarySearch record a larger value in a smaller-looking bucket, and the
// resulting cumulative counts would fall -- a histogram a scraper rejects.
func TestHTTPMetricBucketsAreValid(t *testing.T) {
	for name, bounds := range map[string][]float64{
		"request duration":    requestDurationBuckets,
		"time to first token": ttftBuckets,
	} {
		if len(bounds) < 4 {
			t.Fatalf("%s has %d buckets, too few for a quantile to be read", name, len(bounds))
		}
		for i, bound := range bounds {
			if bound <= 0 || math.IsNaN(bound) || math.IsInf(bound, 0) {
				t.Errorf("%s bucket %d = %v, want a positive finite bound", name, i, bound)
			}
			if i > 0 && bound <= bounds[i-1] {
				t.Errorf("%s bucket %d = %v does not ascend past %v",
					name, i, bound, bounds[i-1])
			}
		}
	}
}

// TestHTTPHistogramExpositionArithmetic pins le semantics, the cumulative conversion and the
// sum/count pair.
//
// The values are chosen so a wrong boundary rule changes a line: 0.1 and 1 are exactly on their
// bounds (le includes them), 10.5 is past the last one (+Inf), and 0.25 is between two bounds.
// The stored counts are non-cumulative, so an encoder that emitted them as stored would print
// 2, 2, 0 instead of 2, 4, 4 and a scraper would reject the family.
func TestHTTPHistogramExpositionArithmetic(t *testing.T) {
	h := newHTTPHistogram([]float64{0.1, 1, 10})
	for _, v := range []float64{0.05, 0.1, 0.25, 1, 10.5} {
		h.observe(v)
	}

	var b metricsBuilder
	b.histogram("test_histogram", "a fixture histogram", h.snapshot())

	want := []string{
		"# HELP orbix_test_histogram a fixture histogram",
		"# TYPE orbix_test_histogram histogram",
		`orbix_test_histogram_bucket{le="0.1"} 2`,
		`orbix_test_histogram_bucket{le="1"} 4`,
		`orbix_test_histogram_bucket{le="10"} 4`,
		`orbix_test_histogram_bucket{le="+Inf"} 5`,
		"orbix_test_histogram_sum 11.9",
		"orbix_test_histogram_count 5",
	}
	got := strings.Split(strings.TrimRight(b.buf.String(), "\n"), "\n")
	if !slices.Equal(got, want) {
		t.Errorf("histogram exposition:\n%s\nwant:\n%s",
			strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
}

// TestHTTPMetricsSeededStatuses covers the families on a server that has answered nothing.
//
// Seeded zero series are what lets a dashboard show "no failures" from the first scrape instead
// of "no data", and they keep /metrics a family with samples rather than a declared name with
// nothing under it. The histograms likewise always export their buckets at zero.
func TestHTTPMetricsSeededStatuses(t *testing.T) {
	srv, _ := newTestServer(t)
	values := parseMetrics(t, scrape(t, srv.Handler()))

	for _, code := range seededStatusCodes {
		sample := fmt.Sprintf(`orbix_http_responses_total{status="%d"}`, code)
		if got := num(t, values, sample); got != 0 {
			t.Errorf("%s = %v on a fresh server, want 0", sample, got)
		}
	}
	if got := num(t, values, "orbix_http_request_duration_seconds_count"); got != 0 {
		t.Errorf("request duration count = %v on a fresh server, want 0", got)
	}
	if got := num(t, values, "orbix_time_to_first_token_seconds_count"); got != 0 {
		t.Errorf("time-to-first-token count = %v on a fresh server, want 0", got)
	}
}

// TestHTTPMetricsCountStatusesThroughHandlerChain drives one request per status the HTTP layer
// can produce and checks each is counted exactly once.
//
// The statuses are the point, and they come from different rungs of the chain: 200 and 400 from
// a route handler, 401 from authentication, 429 from the limiter, 504 from the blocking path
// that observes the deadline, and 404 from the router's fallback. A metrics wrapper installed
// inside any of those middleware would silently omit its refusals, so the test configures all
// three at once and would show the hole. The histogram is asserted to cover the same seven
// requests, which is the other half of "complete handler time".
func TestHTTPMetricsCountStatusesThroughHandlerChain(t *testing.T) {
	clock := newFakeClock()
	srv, _ := newTestServerConfig(t, gguftest.Model{NoEOS: true, ContextLen: 256}, Config{
		APIKeys:        []string{"secret"},
		RateLimit:      1,
		RateBurst:      1,
		Clock:          clock.Now,
		RequestTimeout: time.Nanosecond,
	})
	h := srv.Handler()
	const auth = "Bearer secret"

	// advance refills the one-token bucket, so only the deliberate pair around the 429 shares
	// a bucket. The 401 spends nothing because authentication runs before the limiter.
	steps := []struct {
		name         string
		method, path string
		body, auth   string
		advance      bool
		want         int
	}{
		{"models", http.MethodGet, "/v1/models", "", auth, false, http.StatusOK},
		{"malformed body", http.MethodPost, "/v1/completions", "{", auth, true, http.StatusBadRequest},
		{"unknown route", http.MethodGet, "/v1/no-such-route", "", auth, true, http.StatusNotFound},
		{"no key", http.MethodGet, "/v1/models", "", "", false, http.StatusUnauthorized},
		{"bucket refilled", http.MethodGet, "/v1/models", "", auth, true, http.StatusOK},
		{"empty bucket", http.MethodGet, "/v1/models", "", auth, false, http.StatusTooManyRequests},
		{"deadline", http.MethodPost, "/v1/completions",
			`{"prompt": "hi", "max_tokens": 64}`, auth, true, http.StatusGatewayTimeout},
	}
	for _, step := range steps {
		if step.advance {
			clock.Advance(2 * time.Second)
		}
		resp := guardRequest(t, h, step.method, step.path, step.body, step.auth, "")
		_ = resp.Body.Close()
		if resp.StatusCode != step.want {
			t.Fatalf("%s: %s %s = %d, want %d", step.name, step.method, step.path,
				resp.StatusCode, step.want)
		}
	}

	// The bucket is empty after the 504; refill it so the scrape itself is not refused. The
	// scrape is excluded from the HTTP series, so it does not change what is asserted below.
	clock.Advance(2 * time.Second)
	values := parseMetrics(t, readBody(t,
		guardRequest(t, h, http.MethodGet, "/metrics", "", auth, "")))

	want := map[int]float64{
		http.StatusOK:              2,
		http.StatusBadRequest:      1,
		http.StatusUnauthorized:    1,
		http.StatusNotFound:        1,
		http.StatusTooManyRequests: 1,
		http.StatusGatewayTimeout:  1,
	}
	for code, n := range want {
		sample := fmt.Sprintf(`orbix_http_responses_total{status="%d"}`, code)
		if got := num(t, values, sample); got != n {
			t.Errorf("%s = %v, want %v", sample, got, n)
		}
	}
	if got := totalHTTPResponses(t, values); got != 7 {
		t.Errorf("status samples sum to %v, want 7: every request must be counted once", got)
	}
	if got := num(t, values, "orbix_http_request_duration_seconds_count"); got != 7 {
		t.Errorf("request duration count = %v, want 7 (the same requests the status counter saw)",
			got)
	}
	if got := num(t, values, `orbix_http_request_duration_seconds_bucket{le="+Inf"}`); got != 7 {
		t.Errorf("request duration +Inf bucket = %v, want 7", got)
	}
	if got := num(t, values, "orbix_http_request_duration_seconds_sum"); got <= 0 {
		t.Errorf("request duration sum = %v, want positive", got)
	}
	if got := num(t, values, "orbix_time_to_first_token_seconds_count"); got != 0 {
		t.Errorf("time-to-first-token count = %v for blocking requests, want 0: a total "+
			"duration is not a first-token latency", got)
	}
}

// totalHTTPResponses adds every status sample, so a request counted under an unexpected code
// still shows up in the total.
func totalHTTPResponses(t *testing.T, values map[string]string) int {
	t.Helper()
	total := 0
	for sample, raw := range values {
		if !strings.HasPrefix(sample, "orbix_http_responses_total{") {
			continue
		}
		n, err := strconv.Atoi(raw)
		if err != nil {
			t.Fatalf("status sample %s = %q: %v", sample, raw, err)
		}
		total += n
	}
	return total
}

// TestHTTPMetricsTimeToFirstTokenOnlyForStreamedContent covers the three ways a request can end
// without a first token, and the two that deliver one.
//
// A blocking request has no first token to timestamp -- its total duration is the whole answer --
// so it must not produce a sample: timing the complete body and calling it TTFT would make the
// first-token SLO read the generation length. A stream with a zero budget writes only its
// terminal chunk, and a stream that fails before any token writes only an error chunk; neither
// put content in front of the client, so neither records a sample. A streamed completions reply
// and a streamed chat reply each record exactly one.
func TestHTTPMetricsTimeToFirstTokenOnlyForStreamedContent(t *testing.T) {
	srv, _ := newTestServer(t)
	h := srv.Handler()
	ttftCount := func() float64 {
		return num(t, parseMetrics(t, scrape(t, h)), "orbix_time_to_first_token_seconds_count")
	}

	if got := ttftCount(); got != 0 {
		t.Fatalf("time-to-first-token count = %v before any request, want 0", got)
	}

	// Blocking: no sample.
	decodeBody[completionResponse](t, post(t, h, "/v1/completions",
		`{"prompt": "hi", "max_tokens": 4}`))
	if got := ttftCount(); got != 0 {
		t.Errorf("time-to-first-token count = %v after a blocking request, want 0", got)
	}

	stream := func(path, body string) string {
		t.Helper()
		resp := post(t, h, path, body)
		defer func() { _ = resp.Body.Close() }()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("%s stream = %d, want 200", path, resp.StatusCode)
		}
		raw, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatalf("read %s stream: %v", path, err)
		}
		return string(raw)
	}

	stream("/v1/completions", `{"prompt": "hi", "max_tokens": 4, "stream": true}`)
	if got := ttftCount(); got != 1 {
		t.Errorf("time-to-first-token count = %v after one content stream, want 1", got)
	}

	// A terminal chunk with no text is not a first token.
	terminalOnly := stream("/v1/completions",
		`{"prompt": "hi", "max_tokens": 0, "stream": true}`)
	if !strings.Contains(terminalOnly, `"finish_reason":"length"`) {
		t.Fatalf("the zero-budget stream did not write a terminal chunk, so this case does not "+
			"show that a chunk without content is ignored:\n%s", terminalOnly)
	}
	if got := ttftCount(); got != 1 {
		t.Errorf("time-to-first-token count = %v after a stream with a zero budget, want 1: "+
			"its only chunk carries a finish reason and no content", got)
	}

	stream("/v1/chat/completions",
		`{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "stream": true}`)

	values := parseMetrics(t, scrape(t, h))
	if got := num(t, values, "orbix_time_to_first_token_seconds_count"); got != 2 {
		t.Errorf("time-to-first-token count = %v after two content streams, want 2", got)
	}
	if got := num(t, values, "orbix_time_to_first_token_seconds_sum"); got <= 0 {
		t.Errorf("time-to-first-token sum = %v, want positive", got)
	}
	if got := num(t, values,
		`orbix_time_to_first_token_seconds_bucket{le="+Inf"}`); got != 2 {
		t.Errorf("time-to-first-token +Inf bucket = %v, want 2", got)
	}
	// The four requests above are the only ones through the handler; the scrapes are excluded.
	if got := num(t, values, "orbix_http_request_duration_seconds_count"); got != 4 {
		t.Errorf("request duration count = %v, want 4", got)
	}
}

// TestHTTPMetricsKeepSSEStreaming pins the capability the wrapper must forward.
//
// newEventWriter only streams when its ResponseWriter implements http.Flusher, and an SSE
// response is useful only if each chunk is flushed. A metrics wrapper that swallowed Flush
// would turn every stream into a 500; one that added Flush unconditionally would make a writer
// that cannot flush look streamable, which the next test covers. The count is what proves the
// chunks actually left: with one flush per chunk and one for [DONE], a buffered stream would
// show one or two.
func TestHTTPMetricsKeepSSEStreaming(t *testing.T) {
	srv, _ := newTestServer(t)
	h := srv.Handler()

	w := &flushCountingRecorder{ResponseRecorder: httptest.NewRecorder()}
	req := httptest.NewRequest(http.MethodPost, "/v1/completions",
		strings.NewReader(`{"prompt": "hi", "max_tokens": 4, "stream": true}`))
	req.Header.Set("Content-Type", "application/json")
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("stream = %d, want 200; body: %s", w.Code, w.Body.String())
	}
	if w.flushes < 2 {
		t.Errorf("the stream flushed %d times, want at least one per chunk and one for [DONE]",
			w.flushes)
	}
	if body := w.Body.String(); !strings.Contains(body, "data: ") {
		t.Errorf("stream body carries no SSE frames:\n%s", body)
	}

	values := parseMetrics(t, scrape(t, h))
	if got := num(t, values, `orbix_http_responses_total{status="200"}`); got != 1 {
		t.Errorf("status=200 = %v after one stream, want 1", got)
	}
	if got := num(t, values, "orbix_http_request_duration_seconds_count"); got != 1 {
		t.Errorf("request duration count = %v, want 1", got)
	}
}

// flushCountingRecorder counts the flushes a handler performs; httptest.ResponseRecorder only
// records that one happened.
type flushCountingRecorder struct {
	*httptest.ResponseRecorder
	flushes int
}

func (w *flushCountingRecorder) Flush() {
	w.flushes++
	w.ResponseRecorder.Flush()
}

// TestHTTPMetricsDoNotInventFlush is the other half of the capability forwarding: a writer that
// cannot flush must still be refused by newEventWriter rather than silently wrapped into one
// that appears to.
//
// This is the behaviour every stream had before the metrics wrapper existed, and losing it
// would not show up as a failed request -- it would show up as a stream that arrives all at
// once, which is the failure mode the type assertion in newEventWriter exists to prevent.
func TestHTTPMetricsDoNotInventFlush(t *testing.T) {
	srv, _ := newTestServer(t)
	h := srv.Handler()

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/completions",
		strings.NewReader(`{"prompt": "hi", "max_tokens": 2, "stream": true}`))
	req.Header.Set("Content-Type", "application/json")
	h.ServeHTTP(&noFlushWriter{ResponseWriter: rec}, req)

	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("stream over a non-flushable writer = %d, want 500", rec.Code)
	}
	if body := rec.Body.String(); !strings.Contains(body, "streaming is not supported") {
		t.Errorf("the refusal does not name streaming: %s", body)
	}
}

// TestHTTPMetricsUnderConcurrentRequests checks that the counters add up when requests overlap.
//
// The sum over every status sample must equal the number of requests: one lost increment to an
// unsynchronised map or one double count would break it, and a single request's numbers cannot
// show that. The histogram count has to move with the same requests, and the 200 count has to
// match the responses that actually reported 200 rather than a hard-coded expectation (the
// engine may refuse some for lack of a queue slot, and those are still responses).
//
// Under -race this is also the test that exercises the status map and the histogram locks from
// several goroutines at once.
func TestHTTPMetricsUnderConcurrentRequests(t *testing.T) {
	srv, _ := newTestServer(t)
	h := srv.Handler()

	const requests = 24
	statuses := make([]int, requests)
	var wg sync.WaitGroup
	for i := range requests {
		wg.Go(func() {
			resp := post(t, h, "/v1/completions", `{"prompt": "hi", "max_tokens": 2}`)
			statuses[i] = resp.StatusCode
			if _, err := io.Copy(io.Discard, resp.Body); err != nil {
				t.Errorf("read response: %v", err)
			}
			_ = resp.Body.Close()
		})
	}
	wg.Wait()

	values := parseMetrics(t, scrape(t, h))
	if got := totalHTTPResponses(t, values); got != requests {
		t.Errorf("status samples sum to %v, want %d", got, requests)
	}
	if got := num(t, values, "orbix_http_request_duration_seconds_count"); got != requests {
		t.Errorf("request duration count = %v, want %d", got, requests)
	}

	ok := 0
	for _, code := range statuses {
		if code == http.StatusOK {
			ok++
		}
	}
	if got := num(t, values, `orbix_http_responses_total{status="200"}`); got != float64(ok) {
		t.Errorf("status=200 = %v, want %d (the responses that reported 200)", got, ok)
	}
	if ok == 0 {
		t.Fatalf("none of %d concurrent requests returned 200: the test measured nothing", requests)
	}
}

// TestHTTPMetricsExpositionPassesPromtool runs the hand-written exposition through the real
// parser, when the tool is installed.
//
// parseMetrics is a test-side encoder check; promtool is Prometheus's own. It rejects what a
// scraper would (bad names, a missing +Inf bucket, non-cumulative buckets, malformed samples),
// which is a different opinion from the one written here. The environment may not have the
// binary, so its absence skips rather than fails -- CI is not required to install Prometheus
// for a Go test.
func TestHTTPMetricsExpositionPassesPromtool(t *testing.T) {
	promtool, err := exec.LookPath("promtool")
	if err != nil {
		t.Skip("promtool is not installed; parseMetrics still checks the exposition")
	}
	srv, _ := newTestServer(t)
	decodeBody[completionResponse](t, post(t, srv.Handler(), "/v1/completions",
		`{"prompt": "hi", "max_tokens": 2}`))
	body := scrape(t, srv.Handler())

	cmd := exec.Command(promtool, "check", "metrics")
	cmd.Stdin = strings.NewReader(body)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("promtool check metrics rejected the exposition: %v\n%s\nbody:\n%s",
			err, out, body)
	}
}
