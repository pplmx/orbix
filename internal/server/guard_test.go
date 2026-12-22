package server

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/pplmx/orbix/internal/gguftest"
)

// guardRequest sends one request through h with an optional Authorization header and peer
// address. The address is a parameter because the limiter falls back to it, and
// httptest.NewRequest's default ("192.0.2.1:1234") would make two callers in one test the same
// caller.
func guardRequest(t *testing.T, h http.Handler, method, path, body, auth, remoteAddr string) *http.Response {
	t.Helper()
	var req *http.Request
	if body == "" {
		req = httptest.NewRequest(method, path, nil)
	} else {
		req = httptest.NewRequest(method, path, strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
	}
	if auth != "" {
		req.Header.Set("Authorization", auth)
	}
	if remoteAddr != "" {
		req.RemoteAddr = remoteAddr
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	return w.Result()
}

// fakeClock is the limiter's injected time source. A test advances it instead of sleeping, so a
// refill is asserted on its arithmetic rather than on the machine's scheduling.
type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
}

func newFakeClock() *fakeClock { return &fakeClock{now: time.Unix(1_700_000_000, 0)} }

// TestAPIKeyGuardsEveryRouteExceptTheProbes pins the exemption list as behaviour.
//
// The routes are the point: an orchestrator mounts a secret into the application container, not
// into the kubelet that runs its probes, so /healthz and /readyz have to answer without one. The
// REST of the surface -- including /metrics -- is behind the key, because a deployment that
// turned authentication on is one where an unauthenticated scrape of the model name and capacity
// figures is a leak the operator did not ask for.
func TestAPIKeyGuardsEveryRouteExceptTheProbes(t *testing.T) {
	srv, _ := newTestServerConfig(t, gguftest.Default(), Config{
		APIKeys: []string{"primary-key", "secondary-key"},
	})
	srv.MarkReady()
	h := srv.Handler()

	// Each case names the header it sends and the status it expects. The keys differ in the
	// middle and at the end so a comparison that stops after the first byte -- or one that
	// matches a prefix -- fails a case rather than passing them all.
	cases := []struct {
		name   string
		method string
		path   string
		auth   string
		want   int
		code   string
	}{
		{"no header", http.MethodGet, "/v1/models", "", http.StatusUnauthorized, "invalid_api_key"},
		{"wrong key", http.MethodGet, "/v1/models", "Bearer wrong-key", http.StatusUnauthorized, "invalid_api_key"},
		{"prefix of a configured key", http.MethodGet, "/v1/models", "Bearer primary", http.StatusUnauthorized, "invalid_api_key"},
		{"configured key with a suffix", http.MethodGet, "/v1/models", "Bearer primary-key-x", http.StatusUnauthorized, "invalid_api_key"},
		{"bare token without a scheme", http.MethodGet, "/v1/models", "primary-key", http.StatusUnauthorized, "invalid_api_key"},
		{"first key", http.MethodGet, "/v1/models", "Bearer primary-key", http.StatusOK, ""},
		{"second key", http.MethodGet, "/v1/models", "Bearer secondary-key", http.StatusOK, ""},
		{"lower-case scheme", http.MethodGet, "/v1/models", "bearer primary-key", http.StatusOK, ""},
		{"health without a key", http.MethodGet, "/healthz", "", http.StatusOK, ""},
		{"readiness without a key", http.MethodGet, "/readyz", "", http.StatusOK, ""},
		{"metrics without a key", http.MethodGet, "/metrics", "", http.StatusUnauthorized, "invalid_api_key"},
		{"metrics with a key", http.MethodGet, "/metrics", "Bearer primary-key", http.StatusOK, ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			resp := guardRequest(t, h, c.method, c.path, "", c.auth, "")
			defer func() { _ = resp.Body.Close() }()
			if resp.StatusCode != c.want {
				t.Fatalf("%s %s = %d, want %d", c.method, c.path, resp.StatusCode, c.want)
			}
			if c.want == http.StatusUnauthorized {
				if got := resp.Header.Get("WWW-Authenticate"); !strings.HasPrefix(got, "Bearer") {
					t.Errorf("WWW-Authenticate = %q, want a Bearer challenge", got)
				}
				body := decodeBody[errorBody](t, resp)
				if body.Error.Code != c.code {
					t.Errorf("code = %q, want %q", body.Error.Code, c.code)
				}
				if body.Error.Type != "invalid_request_error" {
					t.Errorf("type = %q, want invalid_request_error", body.Error.Type)
				}
			}
		})
	}

	// The failures above are the count the metric has to report: no header, wrong key, a prefix,
	// a suffix, a bare token and the unauthenticated metrics scrape -- six. The successful
	// requests, the probes and the authenticated scrape must not move it.
	body := readBody(t, guardRequest(t, h, http.MethodGet, "/metrics", "", "Bearer primary-key", ""))
	if want := "orbix_auth_failures_total 6\n"; !strings.Contains(body, want) {
		t.Errorf("the scrape does not report %q:\n%s", want, body)
	}
}

// TestAuthFailuresAreCountedOnlyWhenAuthIsOn pins the conditional export.
//
// A zero counter on a server that does not authenticate would read as "nobody has tried a bad
// key" when the truth is that no key exists, the same reasoning that omits the pool gauges on a
// contiguous cache. The absence is the assertion.
func TestAuthFailuresAreCountedOnlyWhenAuthIsOn(t *testing.T) {
	srv, _ := newTestServer(t)
	body := readBody(t, get(t, srv.Handler(), "/metrics"))
	if strings.Contains(body, "orbix_auth_failures_total") {
		t.Errorf("a server without --api-key exported an auth failure counter:\n%s", body)
	}
	if strings.Contains(body, "orbix_rate_limited_total") {
		t.Errorf("a server without --rate-limit exported a rate-limit counter:\n%s", body)
	}
}

// TestRateLimitBurstRefillAndRetryAfter covers the bucket arithmetic through the HTTP surface.
//
// Every step after the first uses the injected clock; there is no sleep in this test, and the
// assertion is that 500ms at 2 req/s buys exactly one token. A limiter that read the real clock
// would either fail here or pass because the test happened to run slowly, which is the shape of
// test that hides a bug on a fast machine.
func TestRateLimitBurstRefillAndRetryAfter(t *testing.T) {
	clock := newFakeClock()
	srv, _ := newTestServerConfig(t, gguftest.Default(), Config{
		RateLimit: 2,
		RateBurst: 2,
		Clock:     clock.Now,
	})
	h := srv.Handler()
	const peer = "192.0.2.10:4000"

	// Two requests spend the burst.
	for i := range 2 {
		resp := guardRequest(t, h, http.MethodGet, "/v1/models", "", "", peer)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("request %d = %d, want 200", i+1, resp.StatusCode)
		}
	}
	resp := guardRequest(t, h, http.MethodGet, "/v1/models", "", "", peer)
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("third request = %d, want 429", resp.StatusCode)
	}
	if got := resp.Header.Get("Retry-After"); got != "1" {
		// Half a second at 2 req/s rounds up to one: the header must not invite a retry that
		// arrives before the token exists.
		t.Errorf("Retry-After = %q, want 1", got)
	}
	body := decodeBody[errorBody](t, resp)
	if body.Error.Code != "rate_limit_exceeded" {
		t.Errorf("code = %q, want rate_limit_exceeded", body.Error.Code)
	}

	// Half a second buys one token at two per second.
	clock.Advance(500 * time.Millisecond)
	resp = guardRequest(t, h, http.MethodGet, "/v1/models", "", "", peer)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("the request after 500ms = %d, want 200", resp.StatusCode)
	}
	resp = guardRequest(t, h, http.MethodGet, "/v1/models", "", "", peer)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("the second request after 500ms = %d, want 429", resp.StatusCode)
	}

	// A scrape is limited too, so the clock is advanced before asking for the counters.
	clock.Advance(time.Second)
	metrics := readBody(t, get(t, h, "/metrics"))
	if want := "orbix_rate_limited_total 2\n"; !strings.Contains(metrics, want) {
		t.Errorf("the scrape does not report %q:\n%s", want, metrics)
	}
}

// TestRateLimitIdentityIsTheKeyOrTheAddress covers what a caller is.
//
// With no keys configured, two addresses are two callers: one exhausting its bucket must not
// refuse the other. With a key, the key is the caller and the address is not, which is what
// makes the limiter useful behind a proxy where every client shares one peer address -- and it
// is also why the key, not the address, is the identity that must not be spoofable.
func TestRateLimitIdentityIsTheKeyOrTheAddress(t *testing.T) {
	t.Run("address without auth", func(t *testing.T) {
		clock := newFakeClock()
		srv, _ := newTestServerConfig(t, gguftest.Default(), Config{
			RateLimit: 1, RateBurst: 1, Clock: clock.Now,
		})
		h := srv.Handler()
		first := func() int {
			resp := guardRequest(t, h, http.MethodGet, "/v1/models", "", "", "192.0.2.20:1")
			_ = resp.Body.Close()
			return resp.StatusCode
		}
		other := func() int {
			resp := guardRequest(t, h, http.MethodGet, "/v1/models", "", "", "192.0.2.21:1")
			_ = resp.Body.Close()
			return resp.StatusCode
		}
		if got := first(); got != http.StatusOK {
			t.Fatalf("first request from .20 = %d, want 200", got)
		}
		if got := first(); got != http.StatusTooManyRequests {
			t.Fatalf("second request from .20 = %d, want 429", got)
		}
		if got := other(); got != http.StatusOK {
			t.Fatalf("a request from .21 = %d, want 200 -- the two addresses share a bucket", got)
		}
		clock.Advance(time.Second)
		if got := first(); got != http.StatusOK {
			t.Fatalf("after a second, a request from .20 = %d, want 200", got)
		}
	})

	t.Run("key with auth", func(t *testing.T) {
		clock := newFakeClock()
		srv, _ := newTestServerConfig(t, gguftest.Default(), Config{
			APIKeys:   []string{"key-one", "key-two"},
			RateLimit: 1, RateBurst: 1, Clock: clock.Now,
		})
		h := srv.Handler()
		request := func(key, peer string) int {
			resp := guardRequest(t, h, http.MethodGet, "/v1/models", "", "Bearer "+key, peer)
			_ = resp.Body.Close()
			return resp.StatusCode
		}
		if got := request("key-one", "192.0.2.30:1"); got != http.StatusOK {
			t.Fatalf("first key-one request = %d, want 200", got)
		}
		// A different address must not buy a new bucket for the same key.
		if got := request("key-one", "192.0.2.31:1"); got != http.StatusTooManyRequests {
			t.Fatalf("key-one from another address = %d, want 429 -- the key's fingerprint is the identity", got)
		}
		// A different key is a different caller.
		if got := request("key-two", "192.0.2.30:1"); got != http.StatusOK {
			t.Fatalf("key-two = %d, want 200", got)
		}
	})
}

// TestRateLimitLeavesTheProbeRoutesOpen is the regression test for the 429 that made a readiness
// probe report NotReady.
//
// The rate limiter sits in front of the mux, so without its own exemption the probe consumed a
// token like any other request. Measured with --rate-limit 1 --rate-burst 2: /healthz answered 200
// and /readyz answered 429 on the third probe of a second. The probes must also not spend tokens,
// or a busy kubelet would shorten the budget the limiter exists to protect.
func TestRateLimitLeavesTheProbeRoutesOpen(t *testing.T) {
	clock := newFakeClock()
	srv, _ := newTestServerConfig(t, gguftest.Default(), Config{
		APIKeys:   []string{"probe-key"},
		RateLimit: 1, RateBurst: 2, Clock: clock.Now,
	})
	srv.MarkReady()
	h := srv.Handler()
	const peer = "192.0.2.40:1"

	for i := range 10 {
		resp := guardRequest(t, h, http.MethodGet, "/healthz", "", "", peer)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("healthz probe %d = %d, want 200", i+1, resp.StatusCode)
		}
		resp = guardRequest(t, h, http.MethodGet, "/readyz", "", "", peer)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("readyz probe %d = %d, want 200", i+1, resp.StatusCode)
		}
	}
	if got := srv.rateLimited.Load(); got != 0 {
		t.Fatalf("the limiter refused %d probe requests; probes are not client traffic", got)
	}

	// The bucket the probes did not touch still holds its whole burst: two requests succeed,
	// the third is refused.
	for i := range 2 {
		resp := guardRequest(t, h, http.MethodGet, "/v1/models", "", "Bearer probe-key", peer)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("model request %d = %d, want 200", i+1, resp.StatusCode)
		}
	}
	resp := guardRequest(t, h, http.MethodGet, "/v1/models", "", "Bearer probe-key", peer)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("the third model request = %d, want 429", resp.StatusCode)
	}
}

// TestAuthIsCheckedBeforeTheRateLimiter pins the order of the two middlewares.
//
// The observable difference is the status: auth first means an unauthenticated /metrics scrape is
// 401 and spends no token, where the reverse order would answer 429 and let an attacker burn a
// legitimate key's bucket with requests that can never be served. It also matters to a client,
// which retries a 429 and reports a 401 as a configuration error.
func TestAuthIsCheckedBeforeTheRateLimiter(t *testing.T) {
	clock := newFakeClock()
	srv, _ := newTestServerConfig(t, gguftest.Default(), Config{
		APIKeys:   []string{"order-key"},
		RateLimit: 1, RateBurst: 1, Clock: clock.Now,
	})
	h := srv.Handler()
	resp := guardRequest(t, h, http.MethodGet, "/metrics", "", "", "192.0.2.50:1")
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("an unauthenticated scrape = %d, want 401: auth runs before the limiter",
			resp.StatusCode)
	}
	if got := srv.rateLimited.Load(); got != 0 {
		t.Errorf("an unauthenticated request was counted as rate limited (%d)", got)
	}
	if got := srv.authFailures.Load(); got != 1 {
		t.Errorf("auth failures = %d, want 1", got)
	}
	// The bucket is untouched: the authenticated request is the bucket's first token.
	resp = guardRequest(t, h, http.MethodGet, "/metrics", "", "Bearer order-key", "192.0.2.50:1")
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("the authenticated scrape = %d, want 200", resp.StatusCode)
	}
}

// TestRateLimiterBucketTableIsBounded covers the memory bound on the identity table.
//
// The map is keyed by something an unauthenticated caller controls (the peer address), so an
// unbounded table is a leak the attacker sizes. The assertion is the bound itself and, after it,
// that the limiter still admits a request: a bound enforced by breaking the limiter would pass
// the first half alone.
func TestRateLimiterBucketTableIsBounded(t *testing.T) {
	clock := newFakeClock()
	limiter := newBucketLimiter(10, 1, clock.Now)
	for i := range 2 * maxLimiterBuckets {
		limiter.allow("ip:192.0.2." + strconv.Itoa(i%256) + ":" + strconv.Itoa(i))
	}
	if got := len(limiter.buckets); got > maxLimiterBuckets {
		t.Errorf("the limiter holds %d buckets, want at most %d", got, maxLimiterBuckets)
	}
	clock.Advance(time.Second)
	if _, ok := limiter.allow("ip:198.51.100.1:1"); !ok {
		t.Error("the limiter refused a fresh caller after eviction; the bound broke it")
	}
}

// TestDefaultRateBurst pins the rule the banner and the bucket share.
func TestDefaultRateBurst(t *testing.T) {
	cases := []struct {
		rate float64
		want int
	}{
		{0, 0},
		{-1, 0},
		{0.1, 1},
		{1, 1},
		{1.5, 2},
		{2.5, 3},
		{100, 100},
		// A rate past the int range used to wrap in int(math.Ceil(rate)) and then be rescued
		// by max(1, ...) into a burst of one, so the default bucket held a single request
		// where one second of the configured rate was asked for. Saturating keeps the burst
		// as large as the type allows, the same answer the engine's queue uses.
		{1e19, math.MaxInt},
		{math.MaxFloat64, math.MaxInt},
	}
	for _, c := range cases {
		if got := DefaultRateBurst(c.rate); got != c.want {
			t.Errorf("DefaultRateBurst(%v) = %d, want %d", c.rate, got, c.want)
		}
	}
}

// TestTinyRateSaturatesRetryAfterInsteadOfWrapping covers the other end of the rate range.
//
// A rate small enough that the wait for one token exceeds time.Duration's range used to convert
// the float to an integer duration, multiply by a second and wrap, then be floored to one
// second: the 429 told a client "retry in 1s" when the next token was years away, inviting a
// retry loop that could never succeed. The wait is clamped to the largest representable seconds
// instead, and the header and message both say the same figure.
func TestTinyRateSaturatesRetryAfterInsteadOfWrapping(t *testing.T) {
	clock := newFakeClock()
	srv, _ := newTestServerConfig(t, gguftest.Default(), Config{
		RateLimit: 1e-18,
		RateBurst: 1,
		Clock:     clock.Now,
	})
	h := srv.Handler()
	first := guardRequest(t, h, http.MethodGet, "/v1/models", "", "", "192.0.2.40:1")
	_ = first.Body.Close()
	if first.StatusCode != http.StatusOK {
		t.Fatalf("first request = %d, want 200", first.StatusCode)
	}
	resp := guardRequest(t, h, http.MethodGet, "/v1/models", "", "", "192.0.2.40:1")
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("second request = %d, want 429", resp.StatusCode)
	}
	// 9223372036 seconds is math.MaxInt64 / 1e9: the largest whole-second wait a Duration
	// holds. The wrapped value used to be "1".
	if got := resp.Header.Get("Retry-After"); got != "9223372036" {
		t.Errorf("Retry-After = %q, want the saturated 9223372036 seconds", got)
	}
	body := decodeBody[errorBody](t, resp)
	if !strings.Contains(body.Error.Message, "retry in 9223372036s") {
		t.Errorf("message %q does not report the saturated wait", body.Error.Message)
	}

	// And the limiter itself, so the clamp is pinned where the arithmetic lives.
	limiter := newBucketLimiter(1e-18, 1, clock.Now)
	if _, ok := limiter.allow("k"); !ok {
		t.Fatal("the first token was refused")
	}
	retry, ok := limiter.allow("k")
	if ok {
		t.Fatal("a second token was admitted from an empty bucket")
	}
	if retry != time.Duration(9223372036)*time.Second {
		t.Errorf("retry = %v, want the largest whole-second Duration", retry)
	}
}

// TestRequestTimeoutAnswers504AndCancelsTheEngine covers the deadline's two promises: the client
// gets 504 and the engine stops working on the request.
//
// The fixture is asked for more tokens than it can deliver inside a one-nanosecond deadline, so
// the wait is deterministic without a real sleep and without a model. The engine's Active count
// is the observable cancellation: the request was submitted with the deadline's Done channel as
// its Cancel, so a sequence still active after the 504 would mean the server stopped waiting
// while the engine kept generating.
func TestRequestTimeoutAnswers504AndCancelsTheEngine(t *testing.T) {
	srv, _ := newTestServerConfig(t, gguftest.Model{NoEOS: true, ContextLen: 256}, Config{
		RequestTimeout: time.Nanosecond,
	})
	h := srv.Handler()
	resp := guardRequest(t, h, http.MethodPost, "/v1/completions",
		`{"prompt": "hi", "max_tokens": 64}`, "", "")
	if resp.StatusCode != http.StatusGatewayTimeout {
		t.Fatalf("a request past the deadline = %d, want 504", resp.StatusCode)
	}
	body := decodeBody[errorBody](t, resp)
	if body.Error.Code != "request_timeout" {
		t.Errorf("code = %q, want request_timeout", body.Error.Code)
	}
	if body.Error.Type != "server_error" {
		t.Errorf("type = %q, want server_error", body.Error.Type)
	}
	if !strings.Contains(body.Error.Message, "--request-timeout") ||
		!strings.Contains(body.Error.Message, "1ns") {
		t.Errorf("message %q does not name the flag and the configured deadline", body.Error.Message)
	}

	deadline := time.Now().Add(5 * time.Second)
	for srv.eng.Stats().Active != 0 {
		if time.Now().After(deadline) {
			t.Fatalf("the engine still holds %d active sequences after the 504",
				srv.eng.Stats().Active)
		}
		time.Sleep(time.Millisecond)
	}
}

// TestAnEmbeddedDeadlineAlsoAnswers504 covers a caller that installs its own deadline, which is
// what an embedded server or a future async load does. The message falls back rather than naming
// a --request-timeout flag that is not configured.
func TestAnEmbeddedDeadlineAlsoAnswers504(t *testing.T) {
	srv, _ := newTestServerConfig(t, gguftest.Model{NoEOS: true, ContextLen: 256}, Config{})
	ctx, cancel := context.WithTimeout(context.Background(), time.Nanosecond)
	defer cancel()
	req := httptest.NewRequest(http.MethodPost, "/v1/completions",
		strings.NewReader(`{"prompt": "hi", "max_tokens": 64}`))
	req.Header.Set("Content-Type", "application/json")
	req = req.WithContext(ctx)
	w := httptest.NewRecorder()
	srv.Handler().ServeHTTP(w, req)
	if w.Code != http.StatusGatewayTimeout {
		t.Fatalf("a request past its context deadline = %d, want 504", w.Code)
	}
	var body errorBody
	if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode body: %v", err)
	}
	if body.Error.Code != "request_timeout" {
		t.Errorf("code = %q, want request_timeout", body.Error.Code)
	}
	if !strings.Contains(body.Error.Message, "deadline expired") {
		t.Errorf("message %q should not name an unconfigured --request-timeout", body.Error.Message)
	}
}

// TestTimedOutBeforeAnswer covers the decision that distinguishes a deadline from a finished
// request, including the case the drain cannot be made to produce on demand.
//
// A timed-out engine sequence is stopped at its next round and reports finish reason "cancel"
// with a closed channel, which is indistinguishable from a completed request by shape alone.
// Making the drain observe that racing shape in a test would depend on the select's choice, so
// the decision is a function with its own cases -- the same reason the existing response-splitting
// logic is written as helpers rather than inline.
func TestTimedOutBeforeAnswer(t *testing.T) {
	closed := func(reason string) choiceResult { return choiceResult{closed: true, reason: reason} }
	cases := []struct {
		name     string
		results  []choiceResult
		timedOut bool
		want     bool
	}{
		{"no deadline", []choiceResult{{closed: true, reason: "cancel"}}, false, false},
		{"deadline cancelled a closed sequence", []choiceResult{closed("cancel")}, true, true},
		{"deadline cancelled one of several", []choiceResult{closed("stop"), closed("cancel")}, true, true},
		{"a complete generation after the deadline", []choiceResult{closed("stop"), closed("length")}, true, false},
		{"an unfinished sequence", []choiceResult{{closed: false, reason: "stop"}}, true, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := timedOutBeforeAnswer(c.results, c.timedOut); got != c.want {
				t.Errorf("timedOutBeforeAnswer(%v, %v) = %v, want %v",
					c.results, c.timedOut, got, c.want)
			}
		})
	}
}

// TestStreamingRequestTimeoutEndsInBandWithoutDone covers the transport where 504 is impossible.
//
// The 200 is written before the first event, so a deadline that expires later cannot change the
// status. What it can do is stop the stream with an error the client can read and withhold
// [DONE], which is how this server already reports a stream that was cut. The assertion on
// [DONE] is the important half: a client that sees the sentinel treats a truncated reply as a
// complete one.
func TestStreamingRequestTimeoutEndsInBandWithoutDone(t *testing.T) {
	srv, _ := newTestServerConfig(t, gguftest.Model{NoEOS: true, ContextLen: 256}, Config{
		RequestTimeout: time.Nanosecond,
	})
	h := srv.Handler()
	req := httptest.NewRequest(http.MethodPost, "/v1/completions",
		strings.NewReader(`{"prompt": "hi", "max_tokens": 64, "stream": true}`))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("a stream = %d, want 200: the status is committed before the deadline", w.Code)
	}
	body := w.Body.String()
	if strings.Contains(body, "[DONE]") {
		t.Errorf("a timed-out stream sent [DONE], so a client reads the cut reply as complete:\n%s", body)
	}
	if !strings.Contains(body, `"finish_reason":"error"`) {
		t.Errorf("the stream does not end with an in-band error chunk:\n%s", body)
	}
	if !strings.Contains(body, "request-timeout") {
		t.Errorf("the in-band error does not name the deadline:\n%s", body)
	}
}

// TestEmbeddingRequestTimeoutAnswers504 covers the third path that waits on the engine. It calls
// Engine.Embed rather than Submit, so the generation path's check does not cover it.
func TestEmbeddingRequestTimeoutAnswers504(t *testing.T) {
	srv, _ := newTestServerConfig(t, gguftest.Default(), Config{
		RequestTimeout: time.Nanosecond,
	})
	resp := guardRequest(t, srv.Handler(), http.MethodPost, "/v1/embeddings",
		`{"input": "hello"}`, "", "")
	if resp.StatusCode != http.StatusGatewayTimeout {
		t.Fatalf("an embedding past the deadline = %d, want 504", resp.StatusCode)
	}
	body := decodeBody[errorBody](t, resp)
	if body.Error.Code != "request_timeout" {
		t.Errorf("code = %q, want request_timeout", body.Error.Code)
	}
}

// TestReadyzReportsLoadingUntilMarkedReady covers the two states a readiness probe distinguishes.
//
// /healthz must stay 200 throughout: a process that is alive but not ready is exactly the case a
// liveness probe must not restart. The bodies are asserted, not only the statuses, because the
// status alone cannot tell a client whether it is looking at the new route or at a proxy's 503.
func TestReadyzReportsLoadingUntilMarkedReady(t *testing.T) {
	srv, _ := newTestServer(t)
	h := srv.Handler()

	type readiness struct {
		Status string `json:"status"`
		Model  string `json:"model"`
	}

	resp := guardRequest(t, h, http.MethodGet, "/readyz", "", "", "")
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("/readyz before MarkReady = %d, want 503", resp.StatusCode)
	}
	if body := decodeBody[readiness](t, resp); body.Status != "loading" {
		t.Errorf("status = %q, want loading", body.Status)
	}

	resp = guardRequest(t, h, http.MethodGet, "/healthz", "", "", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/healthz while not ready = %d, want 200: liveness is not readiness", resp.StatusCode)
	}
	_ = resp.Body.Close()

	srv.MarkReady()
	resp = guardRequest(t, h, http.MethodGet, "/readyz", "", "", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/readyz after MarkReady = %d, want 200", resp.StatusCode)
	}
	if body := decodeBody[readiness](t, resp); body.Status != "ok" {
		t.Errorf("status = %q, want ok", body.Status)
	}

	// A second MarkReady is not an error: serve calls it once, but an embedded caller may not be
	// the only one, and a readiness setter that panics on the second call would be a trap.
	srv.MarkReady()
}

// TestGuardConfigIsValidated covers the settings that cannot mean what they say.
//
// cmd/orbix checks the flags before loading the model; this is the same contract for a caller
// that builds server.Config directly, and the assertion is the field name so a validation that
// fires for the wrong reason still fails.
func TestGuardConfigIsValidated(t *testing.T) {
	srv, tok := newTestServer(t)
	cases := []struct {
		name string
		cfg  Config
		want string
	}{
		{"negative rate", Config{RateLimit: -1}, "RateLimit"},
		{"NaN rate", Config{RateLimit: math.NaN()}, "RateLimit"},
		{"infinite rate", Config{RateLimit: math.Inf(1)}, "RateLimit"},
		{"negative burst", Config{RateBurst: -1}, "RateBurst"},
		{"burst without rate", Config{RateBurst: 4}, "RateBurst"},
		{"negative timeout", Config{RequestTimeout: -time.Second}, "RequestTimeout"},
		{"empty key", Config{APIKeys: []string{"ok", ""}}, "APIKeys"},
		{"negative max tokens", Config{MaxTokens: -5}, "MaxTokens"},
		{"negative context length", Config{ContextLen: -5}, "ContextLen"},
		{"negative temperature", Config{Temperature: -0.5}, "Temperature"},
		{"NaN temperature", Config{Temperature: math.NaN()}, "Temperature"},
		{"infinite temperature", Config{Temperature: math.Inf(1)}, "Temperature"},
		{"temperature beyond float32", Config{Temperature: 1e39}, "Temperature"},
		{"negative top-k", Config{TopK: -1}, "TopK"},
		{"top-p above one", Config{TopP: 1.5}, "TopP"},
		{"NaN top-p", Config{TopP: math.NaN()}, "TopP"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := New(srv.eng, tok, c.cfg)
			if err == nil {
				t.Fatalf("New accepted %+v", c.cfg)
			}
			if !strings.Contains(err.Error(), c.want) {
				t.Errorf("error %q does not name %s", err, c.want)
			}
		})
	}
}

// TestConfigTemperatureAtFloat32MaximumIsAccepted pins the inclusive end of the temperature
// bound, so the check is not accidentally written as ">" over a narrower type or as ">=".
// A caller can only configure a default that the sampler can actually use; the largest
// float32 is representable and still finite.
func TestConfigTemperatureAtFloat32MaximumIsAccepted(t *testing.T) {
	srv, tok := newTestServer(t)
	cfg := Config{Temperature: float64(math.MaxFloat32)}
	if _, err := New(srv.eng, tok, cfg); err != nil {
		t.Fatalf("New refused Temperature = MaxFloat32: %v", err)
	}
}
