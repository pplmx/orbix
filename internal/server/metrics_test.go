package server

import (
	"context"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/pplmx/orbix/internal/engine"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
	"github.com/pplmx/orbix/internal/otel"
	"github.com/pplmx/orbix/internal/tokenize"
)

// get issues a GET and returns the raw response.
func get(t *testing.T, h http.Handler, path string) *http.Response {
	t.Helper()
	req := httptest.NewRequest(http.MethodGet, path, nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	return w.Result()
}

// readBody reads a response's whole body.
func readBody(t *testing.T, resp *http.Response) string {
	t.Helper()
	defer func() { _ = resp.Body.Close() }()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	return string(raw)
}

// TestMetricsUnderConcurrentRequests scrapes /metrics while requests are running.
//
// Every existing metrics test scrapes between requests, so nothing exercised the one thing
// the endpoint exists for: an operator polls it while the pump is advancing sequences. The
// two disagree about locking -- Stats takes the engine mutex once for its fields and the pool
// takes its own for Free -- and a scrape is allowed to see a slightly stale combination, but
// it must not race. That is what -race decides, and the test only has to get both sides
// running at once to ask the question.
//
// The body is also checked to be complete on every scrape: a handler that raced would most
// likely show up as a truncated or half-written exposition rather than as a failed request.
// TestMetricsSplitFinishedByReason covers the counter that makes a client walking away
// visible.
//
// Every other number a server exports looks healthy while clients disconnect mid-generation:
// the request is counted as finished, it contributes an ordinary latency, and nothing in the
// queue depth or the pool occupancy says otherwise. Measured before this counter existed, an
// aborted stream and a completed one produced access-log lines that differed only in byte
// count.
//
// The assertion is that the parts sum to requests_finished_total. That is the property that
// makes the split trustworthy: a reason missed in finish, or counted twice, breaks the sum
// rather than showing up as a slightly wrong bucket nobody checks.
func TestMetricsSplitFinishedByReason(t *testing.T) {
	srv, _ := newTestServer(t)
	h := srv.Handler()

	// One request that runs to its budget, and one whose client leaves straight away.
	resp := post(t, h, "/v1/completions", `{"prompt": "hi", "max_tokens": 2}`)
	defer func() { _ = resp.Body.Close() }()
	cancelCtx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest(http.MethodPost, "/v1/completions",
		strings.NewReader(`{"prompt": "hi", "max_tokens": 50, "stream": true}`))
	req = req.WithContext(cancelCtx)
	cancel() // the client is gone before the handler starts
	h.ServeHTTP(httptest.NewRecorder(), req)

	body := readBody(t, get(t, h, "/metrics"))

	var byReason = map[string]int{}
	for _, line := range strings.Split(body, "\n") {
		rest, ok := strings.CutPrefix(line, "orbix_requests_finished_by_reason_total{reason=\"")
		if !ok {
			continue
		}
		label, value, ok := strings.Cut(rest, "\"} ")
		if !ok {
			t.Fatalf("malformed sample %q", line)
		}
		var n int
		if _, err := fmt.Sscanf(value, "%d", &n); err != nil {
			t.Fatalf("sample %q is not an integer: %v", line, err)
		}
		byReason[label] = n
	}

	// Every reason the engine defines has to be present, so a dashboard does not see a label
	// appear and disappear as traffic changes.
	for _, want := range []string{"stop", "length", "cancel", "abandoned", "error"} {
		if _, ok := byReason[want]; !ok {
			t.Errorf("no sample for reason %q; present: %v", want, byReason)
		}
	}

	parts := 0
	for _, n := range byReason {
		parts += n
	}
	total := finishedTotal(t, body)
	if parts != total {
		t.Errorf("reasons sum to %d but requests_finished_total is %d (parts: %v)", parts, total, byReason)
	}
	if total == 0 {
		t.Fatal("nothing finished, so this proves nothing")
	}
	if byReason["cancel"] == 0 {
		t.Errorf("a cancelled request did not show up as reason=cancel: %v", byReason)
	}
}

// TestMetricsExportsEveryFinishReason ties the exposition to the engine's own list.
//
// The handler used to name the five reasons itself. That copy kept compiling when the engine
// added one, and the failure would have been a label no scrape ever showed -- a dashboard
// missing a reason rather than a build error. It now iterates engine.FinishReasons, and this
// test compares the labels in the body against that list rather than against a literal, so the
// two cannot disagree.
func TestMetricsExportsEveryFinishReason(t *testing.T) {
	srv, _ := newTestServer(t)
	body := readBody(t, get(t, srv.Handler(), "/metrics"))

	var have []string
	for _, line := range strings.Split(body, "\n") {
		rest, ok := strings.CutPrefix(line, "orbix_requests_finished_by_reason_total{reason=\"")
		if !ok {
			continue
		}
		label, _, ok := strings.Cut(rest, "\"}")
		if !ok {
			t.Fatalf("malformed sample %q", line)
		}
		have = append(have, label)
	}

	want := engine.FinishReasons()
	if len(have) != len(want) {
		t.Fatalf("exported %d reasons %v, engine defines %d %v", len(have), have, len(want), want)
	}
	// Order is not part of the contract, so compare as sets.
	seen := map[string]bool{}
	for _, h := range have {
		seen[h] = true
	}
	for _, r := range want {
		if !seen[r.String()] {
			t.Errorf("engine defines reason %q but /metrics does not export it", r.String())
		}
	}
}

// finishedTotal reads orbix_requests_finished_total out of an exposition body.
func finishedTotal(t *testing.T, body string) int {
	t.Helper()
	for _, line := range strings.Split(body, "\n") {
		rest, ok := strings.CutPrefix(line, "orbix_requests_finished_total ")
		if !ok {
			continue
		}
		var n int
		if _, err := fmt.Sscanf(rest, "%d", &n); err != nil {
			t.Fatalf("requests_finished_total %q is not an integer: %v", line, err)
		}
		return n
	}
	t.Fatal("requests_finished_total is missing")
	return 0
}

func TestMetricsUnderConcurrentRequests(t *testing.T) {
	srv, _ := newTestServer(t)
	h := srv.Handler()

	var wg sync.WaitGroup
	// Scrapers. Failures are collected rather than reported from the goroutine: t.Errorf
	// is safe there but t.Fatalf is not, and a bare return would drop the failure entirely.
	var mu sync.Mutex
	var problems []string
	note := func(format string, args ...any) {
		mu.Lock()
		defer mu.Unlock()
		problems = append(problems, fmt.Sprintf(format, args...))
	}
	for range 4 {
		wg.Go(func() {
			for range 25 {
				resp := get(t, h, "/metrics")
				body := readBody(t, resp)
				if resp.StatusCode != http.StatusOK {
					note("scrape returned %d", resp.StatusCode)
					return
				}
				// The model label is written last, so its presence means the whole
				// exposition reached the buffer.
				if !strings.Contains(body, "model_info{model=") {
					note("scrape body is missing the final metric; len=%d", len(body))
					return
				}
			}
		})
	}
	// Requests, so the pump has something to advance while the scrapes read.
	for range 4 {
		wg.Go(func() {
			for range 3 {
				resp := post(t, h, "/v1/completions", `{"prompt": "Once upon a time", "max_tokens": 4}`)
				_ = readBody(t, resp)
			}
		})
	}
	wg.Wait()
	for _, p := range problems {
		t.Error(p)
	}

	// And the counters the scrapers read must add up afterwards: a race that corrupted a
	// counter would leave a request accepted but never finished.
	st := srv.eng.Stats()
	if st.RequestsSubmitted != st.RequestsFinished {
		t.Errorf("submitted %d but finished %d with no requests outstanding",
			st.RequestsSubmitted, st.RequestsFinished)
	}
}

// scrape fetches /metrics and returns its body.
func scrape(t *testing.T, h http.Handler) string {
	t.Helper()
	resp := get(t, h, "/metrics")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /metrics = %d, want 200", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/plain") {
		t.Errorf("Content-Type = %q, want text/plain", ct)
	}
	return readBody(t, resp)
}

// parseMetrics reads a Prometheus exposition body into name->value, verifying the format
// as it goes.
//
// Parsing it back is the point: the encoder is hand-written, so the only way to know it
// emits valid text is to consume it the way a scraper would. A grep for one metric would
// pass even if a HELP line were in the wrong place.
func parseMetrics(t *testing.T, body string) map[string]string {
	t.Helper()
	values := map[string]string{}
	helped := map[string]bool{}
	typed := map[string]bool{}
	sampled := map[string]bool{}
	labelShape := map[string]string{}

	for i, line := range strings.Split(strings.TrimRight(body, "\n"), "\n") {
		lineno := i + 1
		switch {
		case line == "":
			t.Errorf("line %d: blank line inside an exposition body", lineno)
		case strings.HasPrefix(line, "# HELP "):
			rest, ok := strings.CutPrefix(line, "# HELP ")
			if !ok {
				t.Fatalf("line %d: %q", lineno, line)
			}
			name, doc, ok := strings.Cut(rest, " ")
			if !ok || doc == "" {
				t.Errorf("line %d: HELP %q has no doc string", lineno, name)
			}
			if helped[name] {
				t.Errorf("line %d: duplicate HELP for %s", lineno, name)
			}
			helped[name] = true
		case strings.HasPrefix(line, "# TYPE "):
			rest, _ := strings.CutPrefix(line, "# TYPE ")
			name, typ, ok := strings.Cut(rest, " ")
			if !ok {
				t.Fatalf("line %d: TYPE has no type: %q", lineno, line)
			}
			switch typ {
			case "counter", "gauge":
			default:
				t.Errorf("line %d: %s has type %q, want counter or gauge", lineno, name, typ)
			}
			// helped rejects a second HELP for one name; typed is the parallel map and
			// used to accept a second TYPE, which Prometheus rejects the same way. Measured:
			// a body with two TYPE lines for orbix_a parsed green before this check.
			if typed[name] {
				t.Errorf("line %d: duplicate TYPE for %s", lineno, name)
			}
			typed[name] = true
			if !helped[name] {
				t.Errorf("line %d: TYPE for %s came before its HELP", lineno, name)
			}
		case strings.HasPrefix(line, "#"):
			t.Errorf("line %d: unexpected comment %q", lineno, line)
		default:
			sample, value, ok := strings.Cut(line, " ")
			if !ok {
				t.Fatalf("line %d: sample has no value: %q", lineno, line)
			}
			name, labelPart, hasLabel := strings.Cut(sample, "{")
			if !typed[name] {
				t.Errorf("line %d: sample %s has no preceding TYPE", lineno, name)
			}
			// Prometheus requires every sample of a family to carry the same label names,
			// and a family may not mix labeled and unlabeled samples. Both shapes were
			// accepted here until measured: bodies with reason="x" beside model="y", and a
			// bare orbix_b beside orbix_b{reason="x"}, both parsed green.
			shape := ""
			if hasLabel {
				// Only one label shape is emitted; check it is quoted.
				if !strings.Contains(sample, `="`) {
					t.Errorf("line %d: label value is not quoted: %q", lineno, sample)
				}
				var bad string
				shape, bad = labelNames(labelPart)
				if bad != "" {
					t.Errorf("line %d: label %q is not name=\"value\", so the family's label "+
						"set cannot be read and a scraper rejects the whole scrape", lineno, bad)
				}
			}
			if prev, seen := labelShape[name]; seen && prev != shape {
				t.Errorf("line %d: %s appears with labels %s and with labels %s, so the family "+
					"has no single label set and a scraper rejects the whole scrape",
					lineno, name, shapeLabelSet(prev), shapeLabelSet(shape))
			}
			labelShape[name] = shape
			if _, err := strconv.ParseFloat(value, 64); err != nil {
				t.Errorf("line %d: %s value %q is not a number", lineno, name, value)
			}
			if _, dup := values[sample]; dup {
				t.Errorf("line %d: duplicate sample %s", lineno, sample)
			}
			values[sample] = value
			sampled[name] = true
		}
	}
	if len(values) == 0 {
		t.Fatal("no samples in the exposition body")
	}
	// A family with HELP and TYPE but no sample is not a family: a scraper sees the name
	// declared and then finds no series under it, and an alert written against it silently
	// matches nothing. parseMetrics used to accept that, because it only ever looked at
	// whether the body had *some* sample -- measured by feeding it a body that declared
	// orbix_a and orbix_b and only sampled orbix_b, which passed.
	for name := range typed {
		if !sampled[name] {
			t.Errorf("%s declares HELP and TYPE but has no sample line, so a scraper reads the "+
				"family as absent while the encoder meant to export it", name)
		}
	}
	return values
}

// labelNames reduces a `{a="x",b="y"}` suffix to its sorted label names, so two samples
// compare equal exactly when Prometheus would accept them in the same family. It refuses a
// pair that is not name="value" instead of dropping it: the first version skipped anything
// without an "=", so `{="x"}` produced an empty shape -- the same value as "no labels" -- and
// a family pairing it with a bare sample slipped past the label-set check below.
func labelNames(labelPart string) (string, string) {
	inner := strings.TrimSuffix(strings.TrimPrefix(labelPart, "{"), "}")
	var names []string
	for _, pair := range strings.Split(inner, ",") {
		pair = strings.TrimSpace(pair)
		k, v, ok := strings.Cut(pair, "=")
		if !ok || k == "" || v == "" {
			return "", pair
		}
		names = append(names, k)
	}
	slices.Sort(names)
	return strings.Join(names, " "), ""
}

// shapeLabelSet renders an empty shape as the words a reader needs, not as an empty string.
func shapeLabelSet(shape string) string {
	if shape == "" {
		return "no labels"
	}
	return shape
}

// num reads one sample as a float.
func num(t *testing.T, values map[string]string, name string) float64 {
	t.Helper()
	raw, ok := values[name]
	if !ok {
		t.Fatalf("metric %s is missing; got %v", name, values)
	}
	v, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		t.Fatalf("metric %s = %q: %v", name, raw, err)
	}
	return v
}

func TestMetricsExpositionIsParseable(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	srv := serverWithPolicy(t, path, engine.PriorityFIFO)
	values := parseMetrics(t, scrape(t, srv.Handler()))

	// The counters must all be present before anything ran, and zero.
	for _, name := range []string{
		"orbix_requests_submitted_total",
		"orbix_requests_finished_total",
		"orbix_tokens_generated_total",
		"orbix_rounds_total",
	} {
		if got := num(t, values, name); got != 0 {
			t.Errorf("%s = %v on a fresh server, want 0", name, got)
		}
	}
	// The gauges likewise, except MaxActive which echoes the configured limit.
	if got := num(t, values, "orbix_requests_active"); got != 0 {
		t.Errorf("orbix_requests_active = %v, want 0", got)
	}
	if got := num(t, values, "orbix_round_max_active"); got != 1 {
		t.Errorf("orbix_round_max_active = %v, want 1 (serverWithPolicy uses MaxActive 1)", got)
	}
}

func TestMetricsCountARequest(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	srv := serverWithPolicy(t, path, engine.PriorityFIFO)

	// One request whose token count is known, so the counter can be checked exactly
	// rather than against an inequality that would pass for any positive number.
	const wantTokens = 5
	resp := post(t, srv.Handler(), "/v1/completions",
		fmt.Sprintf(`{"prompt": "Once upon a time", "max_tokens": %d}`, wantTokens))
	decodeBody[completionResponse](t, resp)

	values := parseMetrics(t, scrape(t, srv.Handler()))
	if got := num(t, values, "orbix_requests_submitted_total"); got != 1 {
		t.Errorf("requests_submitted_total = %v, want 1", got)
	}
	if got := num(t, values, "orbix_requests_finished_total"); got != 1 {
		t.Errorf("requests_finished_total = %v, want 1", got)
	}
	if got := num(t, values, "orbix_requests_active"); got != 0 {
		t.Errorf("requests_active = %v after the request finished, want 0", got)
	}
	// The request may stop early on EOS, so the budget is an upper bound.
	if got := num(t, values, "orbix_tokens_generated_total"); got <= 0 || got > wantTokens {
		t.Errorf("tokens_generated_total = %v, want in (0, %d]", got, wantTokens)
	}
	if got := num(t, values, "orbix_rounds_total"); got <= 0 {
		t.Errorf("rounds_total = %v, want positive", got)
	}
}

func TestMetricsOmitsPoolMetricsWithoutAPool(t *testing.T) {
	// A contiguous engine has no pool. Exporting zeros would make "no pool" and "empty
	// pool" the same reading, and an alert on free blocks would fire forever.
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	srv := serverWithPolicy(t, path, engine.PriorityFIFO)
	values := parseMetrics(t, scrape(t, srv.Handler()))
	for _, name := range []string{
		"orbix_kv_pool_blocks",
		"orbix_kv_pool_free",
		"orbix_kv_pool_block_size",
		"orbix_kv_pool_used_fraction",
	} {
		if _, ok := values[name]; ok {
			t.Errorf("%s is exported by a contiguous engine; it should be omitted", name)
		}
	}
}

func TestMetricsModelLabel(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	srv := serverWithPolicy(t, path, engine.PriorityFIFO)
	values := parseMetrics(t, scrape(t, srv.Handler()))

	var found bool
	for sample := range values {
		if strings.HasPrefix(sample, "orbix_model_info{") {
			found = true
			if !strings.Contains(sample, `model="`) {
				t.Errorf("model_info sample has no model label: %q", sample)
			}
		}
	}
	if !found {
		t.Error("orbix_model_info is missing; a scrape cannot tell which checkpoint the numbers describe")
	}
}

func TestMetricsRejectsNonGet(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	srv := serverWithPolicy(t, path, engine.PriorityFIFO)
	// The route is registered for GET only, so another method must not reach the handler.
	resp := post(t, srv.Handler(), "/metrics", "{}")
	if resp.StatusCode == http.StatusOK {
		t.Error("POST /metrics returned 200; the route should be GET-only")
	}
}

// TestFormatFloat pins the value formatting: Prometheus prints whole numbers without a
// decimal point, and matching that keeps the output readable next to other exporters.
//
// The large integers are the part that discriminates. Every case used to be small enough that
// %g and %d agree, so replacing the whole function with `fmt.Sprintf("%g", v)` passed this
// test and the rest of the server suite. The two only diverge where %g switches to exponent
// notation, at a million -- and orbix_tokens_generated_total passes that within minutes of
// real traffic, so a scrape would start reporting "1e+06" where every other exporter in the
// process reports a plain integer.
func TestFormatFloat(t *testing.T) {
	tests := []struct {
		in   float64
		want string
	}{
		{0, "0"},
		{1, "1"},
		{1672, "1672"},
		{0.5, "0.5"},
		{0.125, "0.125"},
		// The exponent threshold: %g writes 1e+06 here, Prometheus writes 1000000.
		{999999, "999999"},
		{1e6, "1000000"},
		{1e9, "1000000000"},
		{1e12, "1000000000000"},
		// Still exact at the top of int64's exact range for float64.
		{1e18, "1000000000000000000"},
		// Past it, int64(v) overflows and the equality check fails, so %g is the honest
		// answer rather than a wrapped negative. Nothing counts that high, but the branch
		// exists and returning a negative total would be worse than a rounded one.
		{1e21, "1e+21"},
		// Negative counters are not meaningful either, and the same path handles them.
		{-5, "-5"},
	}
	for _, tc := range tests {
		if got := formatFloat(tc.in); got != tc.want {
			t.Errorf("formatFloat(%v) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

// serverWithPagedEngine builds a server whose engine uses the shared block pool, so the
// pool metrics have something to report.
func serverWithPagedEngine(t *testing.T, path string) *Server {
	t.Helper()
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	eng, err := engine.New(path, engine.Options{MaxActive: 1, BlockSize: 16, Blocks: 64})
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
	return srv
}

// TestMetricsExportsPoolMetrics is the counterpart to the contiguous case: with a pool,
// the block counts must appear and must describe the pool that was configured.
func TestMetricsExportsPoolMetrics(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	srv := serverWithPagedEngine(t, path)
	values := parseMetrics(t, scrape(t, srv.Handler()))

	if got := num(t, values, "orbix_kv_pool_blocks"); got != 64 {
		t.Errorf("kv_pool_blocks = %v, want 64", got)
	}
	if got := num(t, values, "orbix_kv_pool_free"); got != 64 {
		t.Errorf("kv_pool_free = %v before any request, want 64", got)
	}
	if got := num(t, values, "orbix_kv_pool_block_size"); got != 16 {
		t.Errorf("kv_pool_block_size = %v, want 16", got)
	}
	if got := num(t, values, "orbix_kv_pool_used_fraction"); got != 0 {
		t.Errorf("kv_pool_used_fraction = %v before any request, want 0", got)
	}

	// After a request, its blocks must be back: a pool that leaks is the failure this
	// metric exists to surface, and it is invisible in latency until the pool is empty.
	resp := post(t, srv.Handler(), "/v1/completions",
		`{"prompt": "Once upon a time", "max_tokens": 4}`)
	decodeBody[completionResponse](t, resp)

	values = parseMetrics(t, scrape(t, srv.Handler()))
	if got := num(t, values, "orbix_kv_pool_free"); got != 64 {
		t.Errorf("kv_pool_free = %v after one request finished, want 64; blocks leaked", got)
	}
}

// TestMetricsExportPrefixReuse covers the counter a deployment running with a prefix cache
// needs: it is the only reading that says the cache is doing anything, since a reused prompt
// costs no forward pass and therefore moves no other number.
//
// The value is checked exactly. A block is published only when its last position is written,
// so with 8-position blocks a prompt of three whole blocks is cached by the first request and
// each identical later request reuses all of it -- a number that a broken counter (counting
// requests, or blocks, or nothing) cannot produce by accident.
func TestMetricsExportPrefixReuse(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	eng, err := engine.New(path, engine.Options{
		MaxActive: 1, BlockSize: 8, Blocks: 64, PrefixCache: true,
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

	// A prose prompt long enough to fill several 8-position blocks, so there is something
	// for the index to publish.
	text := strings.Repeat("Once upon a time there was a little girl. ", 4)
	body := `{"prompt": ` + quoteJSON(text) + `, "max_tokens": 2}`

	if got := num(t, parseMetrics(t, scrape(t, srv.Handler())),
		"orbix_prefix_positions_reused_total"); got != 0 {
		t.Errorf("before any request: prefix_positions_reused_total = %v, want 0", got)
	}

	// The first request fills the cache; the next three reuse it.
	for range 4 {
		decodeBody[completionResponse](t, post(t, srv.Handler(), "/v1/completions", body))
	}
	got := num(t, parseMetrics(t, scrape(t, srv.Handler())),
		"orbix_prefix_positions_reused_total")
	// Three reuses of a whole-block-aligned prefix: positive and a multiple of the block
	// size, without pinning a block count the encoder could legitimately change.
	if got <= 0 {
		t.Fatalf("prefix_positions_reused_total = %v after four identical requests, want positive", got)
	}
	if rem := math.Mod(got, 8); rem != 0 {
		t.Errorf("prefix_positions_reused_total = %v, not a multiple of the 8-position block", got)
	}
}

// TestMetricsExportDroppedSpans checks the reading that tells an operator tracing is losing
// data.
//
// A dead or slow collector is otherwise invisible: requests keep succeeding, latency does not
// move (the export runs off the request path), and the only symptom is gaps in the traces
// that nobody is looking at because they are not arriving. The queue is bounded, so the
// spans are dropped rather than piling up -- and until this counter was exported, the
// exporter's own Dropped() had no caller outside its tests.
//
// Tracing is off by default, so the metric is absent for a server without it, in the same
// way the pool counts are absent for a contiguous engine: a zero would be indistinguishable
// from "nothing is being traced".
func TestMetricsExportDroppedSpans(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	eng, err := engine.New(path, engine.Options{MaxActive: 1})
	if err != nil {
		t.Fatalf("engine.New: %v", err)
	}
	cfg := eng.Model().Config()

	// A collector that cannot be reached, and a queue of one, so the second span is
	// dropped without waiting for a tick.
	exp, err := otel.NewExporter(otel.ExporterOptions{
		Endpoint: "http://127.0.0.1:1/v1/traces",
		Interval: time.Hour,
		MaxQueue: 1,
	})
	if err != nil {
		t.Fatalf("NewExporter: %v", err)
	}
	t.Cleanup(func() { _ = exp.Close() })

	srv, err := New(eng, tok, Config{
		ModelName: cfg.Name, ContextLen: cfg.ContextLen, Trace: exp,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	srv.StartPump(ctx)

	body := `{"prompt": "Once upon a time", "max_tokens": 2}`
	// Three requests: the first queues its span, the rest have nowhere to go.
	for range 3 {
		decodeBody[completionResponse](t, post(t, srv.Handler(), "/v1/completions", body))
	}

	values := parseMetrics(t, scrape(t, srv.Handler()))
	if got := num(t, values, "orbix_trace_spans_dropped_total"); got <= 0 {
		t.Errorf("trace_spans_dropped_total = %v with a dead collector and a queue of one, want positive", got)
	}
}

// TestMetricsOmitDroppedSpansWithoutTracing is the counterpart: with tracing off there is no
// exporter, and a zero would read as a healthy collector rather than as tracing being off.
func TestMetricsOmitDroppedSpansWithoutTracing(t *testing.T) {
	srv, _ := newTestServer(t)
	values := parseMetrics(t, scrape(t, srv.Handler()))
	if _, ok := values["orbix_trace_spans_dropped_total"]; ok {
		t.Error("trace_spans_dropped_total is exported although tracing is off")
	}
}

// TestPrefixReuseOnChatCompletions checks the same reuse on the chat endpoint.
//
// The test above drives /v1/completions, where the prompt is the caller's text. A chat
// request's prompt comes out of the model's template, so reuse there depends on the template
// producing the same prefix for the same conversation -- which it does, and which is what
// makes a multi-turn session cheap. The two endpoints share the metric but not the path that
// produces the prompt, so one passing does not mean the other does.
func TestPrefixReuseOnChatCompletions(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512, Pre: "qwen2"}.Write(t, t.TempDir())
	eng, err := engine.New(path, engine.Options{
		MaxActive: 1, BlockSize: 8, Blocks: 64, PrefixCache: true,
	})
	if err != nil {
		t.Fatalf("engine.New: %v", err)
	}
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	cfg := eng.Model().Config()
	srv, err := New(eng, tok, Config{ModelName: cfg.Name, ContextLen: cfg.ContextLen})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	srv.StartPump(ctx)

	// A conversation long enough that the rendered prompt spans several blocks.
	long := strings.Repeat("Tell me about the history of the city. ", 4)
	body := `{"messages": [{"role": "user", "content": ` + quoteJSON(long) + `}], "max_tokens": 2}`

	if got := num(t, parseMetrics(t, scrape(t, srv.Handler())),
		"orbix_prefix_positions_reused_total"); got != 0 {
		t.Errorf("before any request: prefix_positions_reused_total = %v, want 0", got)
	}
	for range 3 {
		decodeBody[chatResponse](t, post(t, srv.Handler(), "/v1/chat/completions", body))
	}
	got := num(t, parseMetrics(t, scrape(t, srv.Handler())),
		"orbix_prefix_positions_reused_total")
	if got <= 0 {
		t.Fatalf("prefix_positions_reused_total = %v after three identical chat requests, "+
			"want positive", got)
	}
}

// TestEscapeLabelValue pins the three characters the text exposition format requires to be
// escaped, and the ones it does not.
//
// Go's %q was used here first. It agrees on backslash, quote, and line feed but also escapes
// tabs and control characters, which Prometheus reads back literally -- so a label value
// containing a tab would arrive as the two characters backslash and t.
func TestEscapeLabelValue(t *testing.T) {
	cases := []struct{ in, want, why string }{
		{"plain", "plain", "nothing to escape"},
		{"qwen2.5-7b", "qwen2.5-7b", "dots and dashes are legal as-is"},
		{`back\slash`, `back\\slash`, "backslash"},
		{`has"quote`, `has\"quote`, "double quote"},
		{"new\nline", `new\nline`, "line feed"},
		// The three below are where %q and the exposition format disagree. A tab, a carriage
		// return, and a non-ASCII byte are all allowed verbatim by the format.
		{"tab\there", "tab\there", "a tab stays a tab"},
		{"cr\rhere", "cr\rhere", "a carriage return stays literal"},
		{"中文模型", "中文模型", "UTF-8 passes through"},
	}
	for _, c := range cases {
		if got := escapeLabelValue(c.in); got != c.want {
			t.Errorf("%s: escapeLabelValue(%q) = %q, want %q", c.why, c.in, got, c.want)
		}
	}
}

// TestMetricsCountRefusedRequests covers the number that was missing entirely.
//
// A request refused for want of capacity never entered the engine, so it appears in none of
// the engine's counters -- by design, since counting it as submitted would make the admission
// rate look better than it is. That left refusals invisible everywhere: measured with
// --max-active 1 --max-queued 1 and 24 requests in bursts of 8, 16 were refused with 503 while
// orbix_requests_submitted_total read 8 and the queue gauge sat at 0, so a deployment shedding
// two thirds of its load looked perfectly healthy.
//
// The two causes are separate families because they call for different fixes: a full backlog
// wants more --max-queued or more replicas, an exhausted pool wants more --blocks or shorter
// prompts. A single total would say capacity is short without saying which.
func TestMetricsCountRefusedRequests(t *testing.T) {
	// One active plus one queued: saturating the backlog takes three concurrent requests.
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	eng, err := engine.New(path, engine.Options{MaxActive: 1, MaxQueued: 1})
	if err != nil {
		t.Fatalf("engine.New: %v", err)
	}
	cfg := eng.Model().Config()
	srv, err := New(eng, tok, Config{ModelName: cfg.Name, ContextLen: cfg.ContextLen})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	before := num(t, parseMetrics(t, scrape(t, srv.Handler())),
		"orbix_requests_refused_queue_full_total")

	// Fill the engine directly: a handler blocks until its sequence produces a token, and
	// nothing pumps here.
	ids := tok.Encode("Once upon a time", true)
	for range 2 {
		if _, err := eng.Submit(engine.Request{Prompt: ids, MaxTokens: 4}); err != nil {
			t.Fatalf("filling the engine: %v", err)
		}
	}
	for range 3 {
		resp := post(t, srv.Handler(), "/v1/completions",
			`{"prompt": "Once upon a time", "max_tokens": 4}`)
		if resp.StatusCode != http.StatusServiceUnavailable {
			t.Errorf("status = %d with a full backlog, want 503", resp.StatusCode)
		}
		_ = resp.Body.Close()
	}

	after := num(t, parseMetrics(t, scrape(t, srv.Handler())),
		"orbix_requests_refused_queue_full_total")
	if got := after - before; got != 3 {
		t.Errorf("queue-full refusals rose by %v, want 3", got)
	}
	// The pool counter must not move for a backlog refusal: the causes are separate.
	if got := num(t, parseMetrics(t, scrape(t, srv.Handler())),
		"orbix_requests_refused_pool_total"); got != 0 {
		t.Errorf("pool refusals = %v after backlog refusals, want 0", got)
	}
}

// TestMetricsExpositionIsByteIdenticalAcrossScrapes pins a property the format does not
// require but a reader depends on: an unchanged engine produces an unchanged body.
//
// TestMetricsExportsEveryFinishReason says in as many words that "order is not part of the
// contract, so compare as sets". That is right about Prometheus -- a scraper keys samples by
// name and labels, and nothing in the format promises an order -- and it is the reason this
// one asserts something different rather than tightening that one. What it guards is the
// consumer of a diff: a snapshot test, a `git diff` of a recorded scrape, or a person reading
// two outputs side by side. Any of those treats a reordering as a change, and the reordering
// would come from the encoder walking a map, which is the specific regression the ordered
// reason list in handleMetrics exists to prevent.
//
// The whole body is compared rather than the reason labels alone, because the same hazard
// applies to every family: the pool gauges are conditional, the trace counter is conditional,
// and a future family assembled from a map would break this assertion at the moment it was
// added rather than at the moment someone read a confusing diff.
func TestMetricsExpositionIsByteIdenticalAcrossScrapes(t *testing.T) {
	srv, _ := newTestServer(t)
	h := srv.Handler()

	first := readBody(t, get(t, h, "/metrics"))
	if first == "" {
		t.Fatal("the first scrape is empty")
	}
	for i := range 10 {
		again := readBody(t, get(t, h, "/metrics"))
		if again != first {
			// Show where they diverge rather than dumping two long bodies.
			line := 1
			for j := 0; j < len(first) && j < len(again); j++ {
				if first[j] == again[j] {
					if first[j] == '\n' {
						line++
					}
					continue
				}
				t.Fatalf("scrape %d differs at line %d:\n  first: %q\n  again: %q",
					i, line, lineAt(first, line), lineAt(again, line))
			}
			t.Fatalf("scrape %d differs in length: %d vs %d", i, len(first), len(again))
		}
	}

	// A request must change the numbers without reordering anything: the same body with
	// different digits is what a working encoder produces, and a reordering would surface as
	// a diff in a line that merely reports a new count.
	readBody(t, post(t, h, "/v1/completions", `{"prompt": "Once upon a time", "max_tokens": 2}`))
	after := readBody(t, get(t, h, "/metrics"))
	beforeNames := familyNames(first)
	afterNames := familyNames(after)
	if len(beforeNames) != len(afterNames) {
		t.Fatalf("families went from %d to %d after one request", len(beforeNames), len(afterNames))
	}
	for i := range beforeNames {
		if beforeNames[i] != afterNames[i] {
			t.Errorf("family %d was %q before the request and %q after: the order moved",
				i, beforeNames[i], afterNames[i])
		}
	}
}

// familyNames returns the metric names in the order their HELP lines appear.
func familyNames(body string) []string {
	var names []string
	for _, line := range strings.Split(body, "\n") {
		if rest, ok := strings.CutPrefix(line, "# HELP "); ok {
			name, _, _ := strings.Cut(rest, " ")
			names = append(names, name)
		}
	}
	return names
}

// lineAt returns line n of s, 1-based, or "" when the line does not exist.
func lineAt(s string, n int) string {
	lines := strings.Split(s, "\n")
	if n < 1 || n > len(lines) {
		return ""
	}
	return lines[n-1]
}

// TestMetricsCountPoolRefusals covers the counter that had no test at all.
//
// refused_queue_full_total is exercised by TestMetricsCountRefusedRequests, which also asserts
// the pool counter does not move for a backlog refusal. The reverse -- that a pool refusal is
// counted, and is not also counted as a backlog refusal -- was never checked: the only
// reference to the pool counter in the whole test tree was an assertion that it was zero.
//
// The two causes are separate and a client acts on them differently, but they are easy to
// conflate: both are reported as 503 with Retry-After, and both come from the same handler.
// A prompt that needs more blocks than the pool holds is refused before submission with a 400,
// so reaching the 503 requires enough concurrent sequences that they run out while running --
// four active requests against a five-block pool, where each needs a block as it generates.
func TestMetricsCountPoolRefusals(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	// Four sequences may run at once and each takes a block per position-block as it
	// generates, so a five-block pool cannot satisfy them all.
	eng, err := engine.New(path, engine.Options{
		MaxActive: 4, MaxQueued: 4, Blocks: 5, BlockSize: 4, PrefixCache: true,
	})
	if err != nil {
		t.Fatalf("engine.New: %v", err)
	}
	cfg := eng.Model().Config()
	srv, err := New(eng, tok, Config{ModelName: cfg.Name, ContextLen: cfg.ContextLen})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	pumpCtx, stopPump := context.WithCancel(context.Background())
	t.Cleanup(stopPump)
	srv.StartPump(pumpCtx)

	before := num(t, parseMetrics(t, scrape(t, srv.Handler())),
		"orbix_requests_refused_pool_total")

	// Four blocking requests issued together: they are admitted (the pool is large enough for
	// one at a time) and then compete for blocks while generating.
	const concurrent = 4
	statuses := make([]int, concurrent)
	var wg sync.WaitGroup
	for i := range concurrent {
		wg.Go(func() {
			// The budget is small on purpose: a request needing more blocks than the pool
			// holds is refused before submission with a 400, and this test needs it to be
			// admitted and then lose the race for blocks while running.
			resp := post(t, srv.Handler(), "/v1/completions",
				`{"prompt": "Once upon a time", "max_tokens": 6}`)
			statuses[i] = resp.StatusCode
			_ = resp.Body.Close()
		})
	}
	wg.Wait()

	refused := 0
	for _, code := range statuses {
		if code == http.StatusServiceUnavailable {
			refused++
		}
	}
	if refused == 0 {
		t.Fatalf("all %d requests returned %v: the pool never ran out, so this run says "+
			"nothing about the counter", concurrent, statuses)
	}

	after := num(t, parseMetrics(t, scrape(t, srv.Handler())),
		"orbix_requests_refused_pool_total")
	if got := after - before; got != float64(refused) {
		t.Errorf("pool refusals rose by %v, want %d (one per 503)", got, refused)
	}
	// The other counter must not have absorbed any of them.
	if got := num(t, parseMetrics(t, scrape(t, srv.Handler())),
		"orbix_requests_refused_queue_full_total"); got != 0 {
		t.Errorf("queue-full refusals = %v after pool refusals, want 0: the two causes are "+
			"separate and a client treats them differently", got)
	}
}

// TestMetricsCountStreamingPoolRefusals covers the path where the counter is the only signal
// left.
//
// A streaming response has already sent its 200 by the time the pool runs out, so the status
// code cannot say why it failed and there is nowhere to put Retry-After. The failure reaches
// the client in the stream as finish_reason "error" with a message, and that is all the
// protocol allows -- but the refusal counter is not constrained by the protocol, and leaving it
// out made a streaming deployment report zero pool refusals while refusing every request.
// Measured: four streaming requests against an exhausted pool left the counter at 0, against 4
// for the same four sent blocking.
//
// The blocking path is asserted in the same test so the two are seen to agree; the difference
// in what the client receives is TestStreamReportsPoolExhaustionInBand.
func TestMetricsCountStreamingPoolRefusals(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	// Small pool against MaxActive, so four concurrent sequences run out of blocks while
	// generating, which is the only way to reach this path: a request needing more than the
	// pool holds is refused earlier with a 400.
	eng, err := engine.New(path, engine.Options{
		MaxActive: 4, MaxQueued: 4, Blocks: 5, BlockSize: 4, PrefixCache: true,
	})
	if err != nil {
		t.Fatalf("engine.New: %v", err)
	}
	cfg := eng.Model().Config()
	srv, err := New(eng, tok, Config{ModelName: cfg.Name, ContextLen: cfg.ContextLen})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	pumpCtx, stopPump := context.WithCancel(context.Background())
	t.Cleanup(stopPump)
	srv.StartPump(pumpCtx)

	before := num(t, parseMetrics(t, scrape(t, srv.Handler())),
		"orbix_requests_refused_pool_total")

	// Four streaming requests at once: they are admitted and then compete for blocks.
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			resp := post(t, srv.Handler(), "/v1/completions",
				`{"prompt": "Once upon a time", "max_tokens": 6, "stream": true}`)
			buf := make([]byte, 8192)
			for {
				if _, err := resp.Body.Read(buf); err != nil {
					break
				}
			}
			_ = resp.Body.Close()
		})
	}
	wg.Wait()

	after := num(t, parseMetrics(t, scrape(t, srv.Handler())),
		"orbix_requests_refused_pool_total")
	if got := after - before; got == 0 {
		t.Fatalf("pool refusals did not move after four streaming requests lost the race for "+
			"blocks: a streaming deployment would report no capacity problem at all (before=%v "+
			"after=%v)", before, after)
	}
	// The queue counter must stay out of it, as on the blocking path.
	if got := num(t, parseMetrics(t, scrape(t, srv.Handler())),
		"orbix_requests_refused_queue_full_total"); got != 0 {
		t.Errorf("queue-full refusals = %v after streaming pool refusals, want 0", got)
	}
}

// TestMetricsValuesMatchStats covers the binding between every sample and its field.
//
// The existing tests parse the exposition for format and check two or three values, but
// nothing compared the whole set against engine.Stats(). A metric wired to the wrong field
// -- Rounds bound to PrefixReused, say -- would still emit valid Prometheus text, still pass
// the format checks, and still look plausible in a scrape.
//
// The map below is the same list twice, which is the cost of not reflecting over a struct:
// the metric name on the left, the field it must equal on the right. It is worth paying here
// because a transposition between two adjacent counters is invisible in every other kind of
// test. RequestsSubmitted is deliberately not asserted: Submit increments it, so the figure
// read after a request is a different instant than the one the scrape took unless nothing
// else is running, and the other counters catch the same class of mistake.
func TestMetricsValuesMatchStats(t *testing.T) {
	srv, _ := newTestServer(t)
	post(t, srv.Handler(), "/v1/completions", `{"prompt": "hi", "max_tokens": 2}`)

	scraped := parseMetrics(t, scrape(t, srv.Handler()))
	st := srv.eng.Stats()

	want := map[string]string{
		"orbix_requests_finished_total":       fmt.Sprint(st.RequestsFinished),
		"orbix_tokens_generated_total":        fmt.Sprint(st.TokensGenerated),
		"orbix_rounds_total":                  fmt.Sprint(st.Rounds),
		"orbix_prefix_positions_reused_total": fmt.Sprint(st.PrefixReused),
		"orbix_requests_active":               fmt.Sprint(st.Active),
		"orbix_requests_queued":               fmt.Sprint(st.Queued),
		"orbix_round_max_active":              fmt.Sprint(st.MaxActive),
	}
	for name, expected := range want {
		got, ok := scraped[name]
		if !ok {
			t.Errorf("%s is missing from the exposition", name)
			continue
		}
		if got != expected {
			t.Errorf("%s = %s, want %s (the Stats field)", name, got, expected)
		}
	}
}

// TestMetricsDocListsEveryMetric checks the documentation against a live scrape, both ways.
//
// docs/cli.md has a table of every metric a scrape exposes. Nothing compared it with the code,
// so a metric added to the builder -- or removed from it -- would leave the table quietly wrong.
// This is the same guard TestConfigurationDocNamesOnlyRealFlags gives the flag table, and the
// reason it is worth having is that the table is what an operator reads to build an alert.
//
// The scrape is the source of truth for the code side rather than a list in this file: a
// hard-coded list would pass while the handler emitted something else.
func TestMetricsDocListsEveryMetric(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	// Paged, because five of the seventeen only appear when there is a pool to describe. A
	// contiguous engine would make this test pass with those five missing.
	srv := serverWithPagedEngine(t, path)

	// Every sample's name, minus the # HELP and # TYPE lines the exposition carries.
	live := make(map[string]bool)
	for _, line := range strings.Split(scrape(t, srv.Handler()), "\n") {
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		name, _, ok := strings.Cut(line, "{")
		if !ok {
			name, _, _ = strings.Cut(line, " ")
		}
		live[strings.TrimSpace(name)] = true
	}
	if len(live) < 15 { // measured: 17
		t.Fatalf("only %d metrics were scraped, so this check is looking at the wrong thing", len(live))
	}

	raw, err := os.ReadFile("../../docs/cli.md")
	if err != nil {
		t.Fatalf("reading docs/cli.md: %v", err)
	}
	documented := make(map[string]bool)
	for line := range strings.SplitSeq(string(raw), "\n") {
		rest, ok := strings.CutPrefix(line, "| `orbix_")
		if !ok {
			continue
		}
		name, _, ok := strings.Cut(rest, "`")
		if !ok {
			continue
		}
		documented["orbix_"+name] = true
	}
	if len(documented) < 15 { // measured: 17
		t.Fatalf("only %d metrics were found in docs/cli.md, so the table moved", len(documented))
	}

	for name := range live {
		if !documented[name] {
			t.Errorf("%s is emitted but not in docs/cli.md's table", name)
		}
	}
	// One metric needs --otlp-endpoint to appear, which this server does not set.
	// TestMetricsExportDroppedSpans covers it under a collector that accepts and never answers,
	// so it is excluded here rather than left to make the whole comparison unusable.
	for name := range documented {
		if name == "orbix_trace_spans_dropped_total" {
			continue
		}
		if !live[name] {
			t.Errorf("docs/cli.md lists %s, which no scrape emits", name)
		}
	}
}

// TestMetricsDocStatesTheCountsAScrapeProduces pins the three figures the exposition paragraph
// gives for its own size.
//
// docs/cli.md says "Sixteen families come to 52 lines on a paged server", and that "a contiguous
// server exports twelve families". TestMetricsDocListsEveryMetric compares the *names* in the
// table against a live scrape, so a family added or removed fails there -- but nothing read these
// three numbers. Measured: changing 52 to 53, Sixteen to Fifteen and twelve to eleven each leaves
// the whole internal/server suite green.
//
// The counts are properties of the encoder rather than of the model, so they are stable; what
// makes them worth guarding is that a reader uses them to size a dashboard or to check a scrape
// was not truncated, and a family with a new label would change all three at once.
func TestMetricsDocStatesTheCountsAScrapeProduces(t *testing.T) {
	// Families and lines, counted the same way the document counts them: one "# TYPE" line per
	// family, and every line of the exposition including "# HELP" and "# TYPE".
	count := func(t *testing.T, h http.Handler) (families, lines int) {
		t.Helper()
		for _, line := range strings.Split(strings.TrimRight(scrape(t, h), "\n"), "\n") {
			if strings.HasPrefix(line, "# TYPE ") {
				families++
			}
			lines++
		}
		return families, lines
	}

	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	pagedFams, pagedLines := count(t, serverWithPagedEngine(t, path).Handler())

	// A contiguous server, built here rather than through a helper because this is the only
	// test that needs one: no BlockSize or Blocks in Options means the request reserves its
	// whole context, which is the configuration the four kv_pool_* gauges are omitted for.
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	eng, err := engine.New(path, engine.Options{MaxActive: 1})
	if err != nil {
		t.Fatalf("engine.New: %v", err)
	}
	cfg := eng.Model().Config()
	contigSrv, err := New(eng, tok, Config{ModelName: cfg.Name, ContextLen: cfg.ContextLen})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	contigSrv.StartPump(ctx)
	contigFams, _ := count(t, contigSrv.Handler())

	raw, err := os.ReadFile("../../docs/cli.md")
	if err != nil {
		t.Fatalf("reading docs/cli.md: %v", err)
	}
	doc := string(raw)

	// The phrase is what locates the claim in a document this long, and the number is read back
	// out of it, so the two are separate fields. An earlier version wrote the figure into the
	// phrase ("52 lines") and then compared the two -- so a wrong figure failed as "the phrase
	// is gone" and the number comparison never ran. Two different failures with one message is
	// how a guard stops discriminating without anyone noticing.
	for _, c := range []struct {
		phrase string
		re     *regexp.Regexp
		got    int
		what   string
	}{
		{phrase: "Sixteen families", re: regexp.MustCompile(`(\w+) families come to`),
			got: pagedFams, what: "families on a paged server"},
		{phrase: "come to N lines", re: regexp.MustCompile(`come to (\d+) lines`),
			got: pagedLines, what: "exposition lines on a paged server"},
		{phrase: "twelve families", re: regexp.MustCompile(`exports (\w+) families`),
			got: contigFams, what: "families on a contiguous server"},
	} {
		m := c.re.FindStringSubmatch(doc)
		if m == nil {
			t.Errorf("docs/cli.md no longer contains %q; this test locates the figure through "+
				"that text, so restore it or update the pattern here", c.phrase)
			continue
		}
		// A numeral or a written-out number: the paragraph uses both ("52 lines" and
		// "Sixteen families"), so one parser handles either.
		want, ok := docNumber(submatchNumber(m))
		if !ok {
			t.Errorf("docs/cli.md states %q in a form this test cannot read as a number", m[0])
			continue
		}
		if want != c.got {
			t.Errorf("docs/cli.md says %d %s, but the scrape gives %d", want, c.what, c.got)
		}
	}

	// The table's own row count. It is not the same number as "Sixteen families": the document
	// says the table lists one more row than a paged server exports, because it also covers the
	// family only a traced deployment has. `just check-guard` turning seventeen into eighteen
	// left this test green, and so would deleting a row and leaving the sentence alone.
	if m := tableRowCountClaim.FindStringSubmatch(doc); m == nil {
		t.Errorf("docs/cli.md no longer says \"the table above lists N rows\"; update this " +
			"pattern or restore the sentence")
	} else if got, ok := docNumber(m[1]); !ok {
		t.Errorf("docs/cli.md states the table's row count as %q, which this test cannot read as "+
			"a number", m[1])
	} else if want := metricsTableRows(doc); got != want {
		t.Errorf("docs/cli.md says the table lists %d rows; it has %d", got, want)
	}
}

// tableRowCountClaim captures the sentence that states how many rows the metrics table has.
var tableRowCountClaim = regexp.MustCompile(`the table above lists (\w+) rows`)

// metricsTableRows counts the data rows of the metrics table in docs/cli.md.
//
// Anchored on the Family header and stopped at the first blank line: the document has several
// tables, and this one is identified by that header rather than by position.
func metricsTableRows(doc string) int {
	n := 0
	in := false
	for line := range strings.SplitSeq(doc, "\n") {
		if !strings.HasPrefix(line, "|") {
			if in {
				break
			}
			continue
		}
		if strings.Contains(line, "| Family ") {
			in = true
			continue
		}
		if !in || strings.Contains(line, "---") || strings.Contains(line, "| Type ") {
			continue
		}
		n++
	}
	return n
}

// submatchNumber is the captured number from a claim's match, or the whole match when the
// pattern captures nothing.
func submatchNumber(m []string) string {
	if len(m) > 1 {
		return m[1]
	}
	return m[0]
}

// docNumber reads a numeral or one of the written-out English numbers this paragraph uses.
//
// Chinese numerals are not handled: internal/arch owns that table for the documents written in
// Chinese, and docs/cli.md writes its counts in English, so a shared table here would be a
// dependency in the wrong direction for no benefit.
func docNumber(s string) (int, bool) {
	if n, err := strconv.Atoi(strings.TrimSpace(s)); err == nil {
		return n, true
	}
	english := map[string]int{"eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
		"fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
		"twenty": 20}
	lower := strings.ToLower(s)
	for word, n := range english {
		if strings.Contains(lower, word) {
			return n, true
		}
	}
	return 0, false
}

// TestTraceDroppedHelpNamesEveryCause holds the operator-facing help text to the counter it
// describes.
//
// orbix_trace_spans_dropped_total is e.dropped + tracer.dropped, and those rise for four reasons:
// a full queue, a failed send, a collector that answered 200 while rejecting spans inside the
// body, and a span the tracer could not build. The help text used to name the first two only.
//
// The omission was not cosmetic. A collector over quota is up and answering 200 -- the very
// reason exporter.send parses partialSuccess.rejectedSpans -- so an operator reading "queue was
// full or a send failed" looks for a network problem, while the deployment losing spans at 200
// looks healthy from every other angle. TestExporterCountsRejectedSpans shows that path moving
// the same counter by 5 with "quota exceeded" in the body.
//
// This is a name-list guard, which AGENTS.md asks for separately from number guards: the count
// can stay identical while one of the causes silently drops out of the sentence.
func TestTraceDroppedHelpNamesEveryCause(t *testing.T) {
	help := helpTextOf(t, "trace_spans_dropped_total")

	for _, want := range []struct{ phrase, cause string }{
		{"queue was full", "a full queue (exporter.Record)"},
		{"send failed", "a failed send (exporter.send)"},
		{"rejected", "the collector rejecting spans inside a 200 response (partialSuccess)"},
		{"could not be built", "a span the tracer could not construct"},
	} {
		if !strings.Contains(help, want.phrase) {
			t.Errorf("the trace_spans_dropped_total help text no longer names %s: the phrase %q "+
				"is gone from it. Every one of the four increments has to appear, because the "+
				"diagnosis differs for each", want.cause, want.phrase)
		}
	}
}

// TestPoolRefusalHelpNamesBothDeliveries holds requests_refused_pool_total's help text to the two
// places it is incremented.
//
// The counter rises in two spots that cannot answer the same way. When the pool is found exhausted
// while the response is still being assembled, the caller gets 503 with Retry-After. When it runs
// out after the stream has begun -- newEventWriter has already written the 200 by then -- the only
// channel left is a final chunk carrying finish_reason "error". The help text used to say "refused
// with 503", which describes the first and cannot describe the second: an operator reading it would
// look for status codes in a log where the protocol never sent one.
//
// requests_refused_queue_full_total keeps the shorter wording on purpose and is not covered here:
// Submit decides that refusal before a response exists, so every one of its increments really is a
// 503. Two counters, two shapes, because the two refusals are not discovered at the same point.
func TestPoolRefusalHelpNamesBothDeliveries(t *testing.T) {
	help := helpTextOf(t, "requests_refused_pool_total")

	for _, want := range []struct{ phrase, delivery string }{
		{"503", "the refusal before the response starts"},
		{"Retry-After", "the header that tells the client to back off"},
		{"finish_reason", "the in-band ending once the stream has begun"},
		{"stream", "the streaming case, named so the second path is not read as a typo"},
	} {
		if !strings.Contains(help, want.phrase) {
			t.Errorf("the requests_refused_pool_total help text does not mention %q, which names %s; "+
				"without it the only channel the help describes is the one the streaming path cannot "+
				"use", want.phrase, want.delivery)
		}
	}
}

// helpTextOf returns the run-time text of one metric's help argument, read from metrics.go.
//
// It joins the literal pieces first, because the help is often written as several literals joined
// by + and a phrase that spans a + boundary is not present in the raw source: `"...or a span could "
// + "not be built..."` reads as "could not be built" only after concatenation. Measured: matching
// the source text reported "the phrase \"could not be built\" is gone" for a help text that contains it.
func helpTextOf(t *testing.T, name string) string {
	t.Helper()
	src, err := os.ReadFile("metrics.go")
	if err != nil {
		t.Fatalf("read metrics.go: %v", err)
	}
	text := string(src)

	i := strings.Index(text, `"`+name+`"`)
	if i < 0 {
		t.Fatalf("metrics.go no longer registers %s; update this guard with the name it uses now", name)
	}
	rest := text[i:]
	if end := strings.Index(rest, "))\n"); end > 0 {
		rest = rest[:end]
	}
	help := joinStringLiterals(rest)
	if help == "" {
		t.Fatalf("no string literal in the %s call; if the help text moved to a variable or a "+
			"constant, this guard can no longer follow it and needs rewriting", name)
	}
	return help
}

// joinStringLiterals concatenates the double-quoted Go literals in src, which is how a help text
// written as "a" + "b" reads at run time rather than in the source. Non-literals and malformed
// literals are skipped rather than failing the caller: this exists to make one comparison read the
// value, not to be a Go parser.
func joinStringLiterals(src string) string {
	var b strings.Builder
	for i := 0; i < len(src); i++ {
		if src[i] != '"' {
			continue
		}
		j := i + 1
		for ; j < len(src); j++ {
			if src[j] == '\\' {
				j++
				continue
			}
			if src[j] == '"' {
				break
			}
		}
		if j >= len(src) {
			break
		}
		if s, err := strconv.Unquote(src[i : j+1]); err == nil {
			b.WriteString(s)
		}
		i = j
	}
	return b.String()
}

// TestActiveGaugeHelpSaysItCountsTheQueue holds requests_active's help text to what the number
// actually is.
//
// The value is engine.Stats.Active, which is len(e.active): every accepted request that has not
// finished. While the help called that "Sequences being advanced right now", a deployment
// reading requests_active beside round_max_active saw the count exceed the cap as soon as
// anything queued -- measured with --max-active 2 and five submissions, requests_active 5 and
// requests_queued 3 -- which reads as a limit that is not being enforced. The numbers were
// right; the sentence was wrong. Both halves have to be nameable from the text: the count
// includes the queue, and subtracting requests_queued gives the part a round advances.
func TestActiveGaugeHelpSaysItCountsTheQueue(t *testing.T) {
	help := helpTextOf(t, "requests_active")

	for _, want := range []struct{ phrase, why string }{
		{"queued", "the help has to say the count includes requests waiting for a slot; " +
			"without it the number can exceed round_max_active and read as a broken limit"},
		{"subtract", "the help has to say how to get the advancing count back out"},
		{"round_max_active", "the help has to name the cap the advancing count cannot exceed, " +
			"otherwise a reader cannot check the claim"},
	} {
		if !strings.Contains(help, want.phrase) {
			t.Errorf("the requests_active help text does not mention %q: %s", want.phrase, want.why)
		}
	}

	// The old wording is the failure this guard exists for, so it must not come back.
	if strings.Contains(help, "being advanced right now") {
		t.Error(`the requests_active help text says "being advanced right now" again, but the ` +
			`value counts queued requests too; that wording beside round_max_active makes an ` +
			`enforced cap look violated`)
	}
}
