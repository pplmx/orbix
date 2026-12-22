package server

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"fmt"
	"math"
	"net"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
)

// This file is the network boundary's own hardening: authentication, rate limiting, a request
// deadline and the readiness gate. All four are off unless configured, and each is installed as
// a middleware only when it is on -- a server with none of them configured runs the same handler
// chain it ran before they existed, not a chain of pass-through wrappers.
//
// The middleware order in Handler is log -> auth -> rate limit -> timeout -> routes. Auth comes
// before the limiter because the limiter keys on the *authenticated* key, which is only known
// after the comparison, and because a request auth refuses never reaches the engine: the cheap
// constant-time compare is the whole cost, and a rejected request cannot consume the capacity
// the limiter protects. The consequence is stated rather than fixed: an unauthenticated flood is
// refused but not throttled. A limiter in front of auth would have to key on the presented
// header or the IP -- either is trivially rotated by the same attacker who does not have a key.

// apiKeyContextKey carries the accepted key's fingerprint from withAPIKey to withRateLimit.
//
// A context value rather than a second comparison in the limiter: the limiter needs to know
// which caller was accepted, and recomputing the compare would make the two middlewares able to
// disagree about the same request. The value is the fingerprint, not the key: the limiter's
// bucket table then never retains the secret. It is only stored when auth is on, so a server
// without keys allocates nothing here.
type apiKeyContextKey struct{}

// keyFingerprint is the non-secret identifier used in the access log and as the limiter's
// caller identity: the first eight bytes of SHA-256(key) as 16 lowercase hex digits. It is
// deterministic across processes and reloads, so one key can be followed through logs without
// the key itself appearing, and 64 bits make a collision between configured keys negligible.
//
// It is an identifier, not a secrecy guarantee: a short or guessable key's digest can be found
// by guessing, so keys must still be high-entropy secrets. The raw key is never returned.
func keyFingerprint(key string) string {
	sum := sha256.Sum256([]byte(key))
	return hex.EncodeToString(sum[:8])
}

// apiKeySnapshot is one immutable set of accepted key hashes. A reload builds a whole new
// snapshot and publishes it with a single atomic store; requests read the pointer once, so a
// rotation can never expose a half-built set and the request path takes no lock.
type apiKeySnapshot struct {
	hashes [][sha256.Size]byte
}

// SetAPIKeys replaces the accepted keys with keys.
//
// It is safe to call while requests are in flight. The keys are validated and hashed before the
// atomic store, so an empty key leaves the previous set in place and returns an error. An empty
// slice disables authentication (and makes Handler's auth wrapper a pass-through), which is the
// same state as a server built without keys.
//
// The values are secrets: this method does not log them, and the server keeps only their
// SHA-256 digests.
func (s *Server) SetAPIKeys(keys []string) error {
	if len(keys) == 0 {
		s.apiKeys.Store(nil)
		return nil
	}
	hashes := make([][sha256.Size]byte, 0, len(keys))
	for _, key := range keys {
		if key == "" {
			return fmt.Errorf("server: APIKeys must not contain an empty key")
		}
		hashes = append(hashes, sha256.Sum256([]byte(key)))
	}
	s.apiKeys.Store(&apiKeySnapshot{hashes: hashes})
	return nil
}

// RequestTimeoutMessage is the text of a 504, naming the flag a caller or operator can change.
//
// A method rather than a formatted string at each of the three call sites: the blocking path,
// the streaming path and embeddings all report the same deadline, and three copies of the
// sentence would be three places to forget when the flag's meaning changes. The fallback is for
// a caller that installed a deadline of its own (an embedded server passing a context with a
// deadline), where naming --request-timeout would describe this server's configuration
// incorrectly.
func (s *Server) requestTimeoutMessage() string {
	if s.requestTimeout > 0 {
		return fmt.Sprintf("the request exceeded --request-timeout (%s); its engine request was cancelled",
			s.requestTimeout)
	}
	return "the request's deadline expired; its engine request was cancelled"
}

// withAPIKey refuses a request that does not present one of the configured keys.
//
// The health routes are exempt because a probe runs before the orchestrator has handed the
// process its secret, and a readiness probe that cannot run until a key is mounted would be a
// gate that fails closed in the wrong direction. /metrics is *not* exempt: it names the model
// and reports capacity, and a deployment that turned authentication on did so for every route
// except the two a probe needs. A scrape therefore has to carry the bearer token, which
// Prometheus supports.
func (s *Server) withAPIKey(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if probeExempt(r.URL.Path) {
			next.ServeHTTP(w, r)
			return
		}
		// The nil check is a fast pass-through when authentication is off; authenticate loads
		// the current snapshot again for the comparison. Both are atomic loads, not a lock; a
		// reload between them can change which snapshot is consulted, but no snapshot is
		// mutated in place.
		snapshot := s.apiKeys.Load()
		if snapshot == nil || len(snapshot.hashes) == 0 {
			next.ServeHTTP(w, r)
			return
		}
		key, ok := bearerToken(r.Header.Get("Authorization"))
		if ok && s.authenticate(key) {
			fingerprint := keyFingerprint(key)
			// The access-log wrapper allocated this before the middleware chain ran; setting
			// the field here is safe because the same request goroutine owns both ends. A
			// direct call to withAPIKey (as some tests make) has no wrapper and no audit.
			if audit, ok := r.Context().Value(requestAuditKey{}).(*requestAudit); ok {
				audit.keyFingerprint = fingerprint
			}
			next.ServeHTTP(w, r.WithContext(context.WithValue(
				r.Context(), apiKeyContextKey{}, fingerprint)))
			return
		}
		s.authFailures.Add(1)
		// A challenge is what turns a 401 into something an HTTP client (and a person reading
		// `curl -v`) can act on: it says which scheme the server accepts.
		w.Header().Set("WWW-Authenticate", `Bearer realm="orbix"`)
		if !ok {
			writeErrorParam(w, http.StatusUnauthorized,
				"no API key provided; send one in the Authorization header as \"Bearer <key>\"",
				"", "invalid_api_key")
			return
		}
		// The presented key is not echoed, not even a prefix: an error body is logged by
		// proxies, and the prefix of a secret is still part of the secret.
		writeErrorParam(w, http.StatusUnauthorized, "invalid API key provided", "", "invalid_api_key")
	})
}

// probeExempt reports whether path is one of the probe routes the guard leaves open.
//
// The same two paths are exempt from authentication and from rate limiting. They are the paths
// an orchestrator polls, and an orchestrator gets neither of the things the guard wants from a
// client: it cannot carry the secret to a liveness probe, and its probe interval is not traffic
// the limiter should spend tokens on. Measured with --rate-limit 1 --rate-burst 2: without the
// exemption, the third /readyz probe in a second answered 429, which a readiness probe reports
// as NotReady and a liveness probe turns into a restart. /metrics is deliberately not on this
// list: it is a scraper's request rather than a probe the kubelet makes, it requires the key
// when auth is on, and a scrape every 15s refills a bucket far faster than it spends.
func probeExempt(path string) bool {
	return path == "/healthz" || path == "/readyz"
}

// bearerToken reads the token from an Authorization header.
//
// The scheme is matched without case because RFC 9110 defines auth schemes as case-insensitive,
// and a client spelling "bearer" is following the standard rather than making a mistake. A bare
// token with no scheme is refused: accepting it as well would give two spellings for the same
// thing, and the OpenAI clients this server targets all send Bearer.
func bearerToken(header string) (string, bool) {
	scheme, token, ok := strings.Cut(strings.TrimSpace(header), " ")
	if !ok || !strings.EqualFold(scheme, "Bearer") {
		return "", false
	}
	token = strings.TrimSpace(token)
	if token == "" {
		return "", false
	}
	return token, true
}

// APIKeyCount returns the number of keys in the current snapshot, or zero when authentication
// is off. It is a read of the same atomic pointer the request path uses, so a startup banner or
// a test can read it without locking.
func (s *Server) APIKeyCount() int {
	snapshot := s.apiKeys.Load()
	if snapshot == nil {
		return 0
	}
	return len(snapshot.hashes)
}

// authenticate reports whether presented is one of the configured keys, in constant time.
//
// Both sides are hashed before the comparison. crypto/subtle's ConstantTimeCompare returns
// immediately when the lengths differ, so comparing the keys themselves would leak the
// configured key's length and nothing else; comparing fixed-width digests removes that branch
// and makes every comparison the same SHA-256 width. The loop deliberately visits every hash
// instead of stopping at the first match: returning early would make the position of the
// accepted key measurable.
func (s *Server) authenticate(presented string) bool {
	snapshot := s.apiKeys.Load()
	if snapshot == nil {
		return false
	}
	return authenticateKey(snapshot.hashes, presented)
}

// authenticateKey compares presented against one snapshot's hashes in constant time.
//
// The loop deliberately visits every hash instead of stopping at the first match: returning
// early would make the position of the accepted key measurable.
func authenticateKey(hashes [][sha256.Size]byte, presented string) bool {
	sum := sha256.Sum256([]byte(presented))
	matched := 0
	for _, want := range hashes {
		matched |= subtle.ConstantTimeCompare(sum[:], want[:])
	}
	return matched == 1
}

// withRateLimit refuses a request whose token bucket is empty.
//
// The bucket belongs to the caller rather than to the process: the authenticated key's
// fingerprint when auth is on, and the peer address otherwise. A per-process bucket would let
// one client spend the whole allowance, and the point of the limiter is to keep one caller from
// crowding out the others.
func (s *Server) withRateLimit(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// The probes are not requests this limiter is protecting the engine from: they never
		// reach the engine, and throttling them fails a pod rather than shedding a client. They
		// also do not spend a token, so a probe cannot shorten a client's burst budget.
		if probeExempt(r.URL.Path) {
			next.ServeHTTP(w, r)
			return
		}
		if retry, allowed := s.limiter.allow(s.rateLimitIdentity(r)); !allowed {
			s.rateLimited.Add(1)
			seconds := int64(retry / time.Second)
			if seconds < 1 {
				seconds = 1
			}
			w.Header().Set("Retry-After", strconv.FormatInt(seconds, 10))
			writeErrorParam(w, http.StatusTooManyRequests,
				fmt.Sprintf("rate limit exceeded: %.3g requests per second with a burst of %d; retry in %ds",
					s.limiter.rate, int(s.limiter.burst), seconds),
				"", "rate_limit_exceeded")
			return
		}
		next.ServeHTTP(w, r)
	})
}

// rateLimitIdentity names the bucket a request draws from.
//
// The fingerprint rather than the address once auth has accepted the key, so a caller behind a
// proxy is not confused with every other caller behind the same proxy -- and so a deployment
// whose --addr is fronted by an ingress does not end up with one bucket for the whole internet.
// Using the fingerprint rather than the key also keeps the limiter's bucket table free of
// secret material, while the identity stays stable across key reloads and process restarts
// because it is derived from the key itself.
func (s *Server) rateLimitIdentity(r *http.Request) string {
	if fingerprint, ok := r.Context().Value(apiKeyContextKey{}).(string); ok {
		return "key:" + fingerprint
	}
	return "ip:" + remoteIP(r.RemoteAddr)
}

// remoteIP is the host part of a RemoteAddr, or the address itself when it has no port.
//
// The engine never sees a forwarded address: X-Forwarded-For is attacker-controlled unless a
// trusted proxy rewrites it, and keying a bucket on it would let a client choose its own bucket
// per request. A deployment behind a proxy that needs per-client limits terminates them at the
// proxy.
func remoteIP(remoteAddr string) string {
	host, _, err := net.SplitHostPort(remoteAddr)
	if err != nil {
		return remoteAddr
	}
	return host
}

// DefaultRateBurst is what --rate-burst means when it is not set: one second of the configured
// rate, but never less than one, because a burst below one can never admit a request.
//
// Exported because cmd/orbix prints the effective value in its banner before the server exists
// and the server then defaults the same field: one rule, named once, rather than a copy in the
// command that would drift from the copy here.
func DefaultRateBurst(rate float64) int {
	if rate <= 0 {
		return 0
	}
	// A rate past the largest int saturates rather than converting: int(math.Ceil(rate)) for a
	// rate like 1e19 exceeds MaxInt and wraps negative, and max(1, that) made the default burst
	// 1 -- a bucket of one request where one second of the configured rate was asked for.
	ceil := math.Ceil(rate)
	if ceil >= float64(math.MaxInt) {
		return math.MaxInt
	}
	return max(1, int(ceil))
}

// withRequestTimeout gives every request a deadline.
//
// The handler chain's use of r.Context() is what makes the deadline do something: the engine is
// submitted with Cancel: r.Context().Done(), so a request that runs past the deadline has its
// sequence stopped at the engine's next round instead of generating into a response nobody will
// read. The 504 is written by the handler that observes the expiry, because only it knows
// whether a response has started -- after a stream's 200 there is no status left to change.
func (s *Server) withRequestTimeout(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ctx, cancel := context.WithTimeout(r.Context(), s.requestTimeout)
		defer cancel()
		next.ServeHTTP(w, r.WithContext(ctx))
	})
}

// bucketLimiter is a token bucket per caller.
//
// Refill is computed from the clock on each call rather than by a ticker goroutine: a goroutine
// per bucket is not affordable, and one ticker for all buckets would round every refill to the
// tick interval. The clock is a field so tests can advance it instead of sleeping, which is what
// keeps the tests deterministic on a loaded machine.
type bucketLimiter struct {
	rate  float64
	burst float64
	now   func() time.Time

	mu      sync.Mutex
	buckets map[string]tokenBucket
}

// tokenBucket is one caller's state. last is when tokens was last refilled, so an idle bucket
// accumulates credit up to burst rather than refilling from process start.
type tokenBucket struct {
	tokens float64
	last   time.Time
}

// maxLimiterBuckets bounds the identity table.
//
// A map keyed by caller grows for every distinct key or address; the limiter is on the request
// path, so an unbounded table is a memory leak an attacker controls. The cap is far above the
// number of callers a single process serves -- when it is reached, buckets that have refilled
// completely are dropped (they are indistinguishable from absent) and, in the pathological case
// where none has, the whole table is cleared. Clearing admits one extra burst per caller, which
// is a bounded amount of work for a bounded amount of memory.
const maxLimiterBuckets = 4096

// newBucketLimiter builds a limiter, applying DefaultRateBurst when burst is unset.
func newBucketLimiter(rate float64, burst int, now func() time.Time) *bucketLimiter {
	if burst <= 0 {
		burst = DefaultRateBurst(rate)
	}
	return &bucketLimiter{
		rate:    rate,
		burst:   float64(burst),
		now:     now,
		buckets: make(map[string]tokenBucket),
	}
}

// allow spends one token for key, or reports how long until one is available.
//
// The retry is rounded up to whole seconds because that is the unit Retry-After carries: a
// caller told "1" waits at least as long as the bucket needs, where truncating 1.2s to 1s would
// invite a retry that is still refused.
func (l *bucketLimiter) allow(key string) (time.Duration, bool) {
	now := l.now()
	l.mu.Lock()
	defer l.mu.Unlock()

	b, seen := l.buckets[key]
	if !seen {
		b = tokenBucket{tokens: l.burst, last: now}
	}
	if elapsed := now.Sub(b.last).Seconds(); elapsed > 0 {
		b.tokens = min(l.burst, b.tokens+elapsed*l.rate)
	}
	b.last = now

	if b.tokens >= 1 {
		b.tokens--
		l.store(key, b, now)
		return 0, true
	}
	// A small enough rate makes the wait exceed what a time.Duration can hold. Converting the
	// float to an integer duration and multiplying by a second then wraps, and the one-second
	// floor below turns the whole thing into "retry in 1s" -- a header that invites a client to
	// come back immediately and meet the same 429 for years. Clamp to the largest representable
	// wait instead, so the header and the message still say the next token is far away.
	seconds := math.Ceil((1 - b.tokens) / l.rate)
	maxWait := time.Duration(math.MaxInt64)
	if math.IsNaN(seconds) || seconds > float64(maxWait/time.Second) {
		seconds = float64(maxWait / time.Second)
	}
	retry := time.Duration(seconds) * time.Second
	if retry < time.Second {
		retry = time.Second
	}
	l.store(key, b, now)
	return retry, false
}

// store puts a bucket back, making room first when the table is full.
//
// now is passed in rather than read here so a sweep and the refill that triggered it describe
// the same instant; reading the clock twice would let a test's injected clock step between them.
func (l *bucketLimiter) store(key string, b tokenBucket, now time.Time) {
	if _, ok := l.buckets[key]; !ok && len(l.buckets) >= maxLimiterBuckets {
		l.evictLocked(now)
	}
	l.buckets[key] = b
}

// evictLocked drops every bucket that has refilled completely, then clears the table if that
// was not enough.
//
// A full bucket carries no information: a caller it belonged to would get the same treatment
// from a bucket that did not exist. Clearing everything is the fallback for a table full of
// recently active callers, where no bucket can be dropped without forgetting real state.
func (l *bucketLimiter) evictLocked(now time.Time) {
	for key, b := range l.buckets {
		if b.tokens+now.Sub(b.last).Seconds()*l.rate >= l.burst {
			delete(l.buckets, key)
		}
	}
	if len(l.buckets) >= maxLimiterBuckets {
		clear(l.buckets)
	}
}

// handleReady reports whether the process can serve requests.
//
// Readiness is separate from liveness because they fail in different directions: /healthz says
// the process is alive, and a model that is still loading is exactly the case a load balancer
// must skip without a restart being ordered. The status is opt-in -- a Server answers 503 until
// MarkReady is called -- so a caller that never finishes loading reports unavailable rather than
// healthy by default, which is the failure that costs a deployment a rollout instead of a
// delayed one.
func (s *Server) handleReady(w http.ResponseWriter, _ *http.Request) {
	if s.ready.Load() {
		writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "model": s.cfg.ModelName})
		return
	}
	writeJSON(w, http.StatusServiceUnavailable,
		map[string]any{"status": "loading", "model": s.cfg.ModelName})
}

// MarkReady makes /readyz answer 200. It is idempotent, and serve calls it once the model is
// loaded and the pump is running -- the two facts a request needs before it can be answered.
//
// Nothing calls it for the caller: a server whose readiness the caller controls is one where
// forgetting the call fails closed, and closing on "not loaded" is the safe direction.
func (s *Server) MarkReady() { s.ready.Store(true) }
