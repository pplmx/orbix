package server

import (
	"maps"
	"net/http"
	"slices"
	"strconv"
	"sync"
	"time"
)

// HTTP-layer SLO instrumentation: responses by status, request duration, and time to first
// token.
//
// These are the only families in /metrics that describe the transport rather than the engine,
// and they are exported always rather than only when a hardening flag is set: a server with no
// keys, no limiter and no deadline still answers requests, and an error-rate or latency SLO has
// to describe it. The conditional families are conditional because a zero would be ambiguous
// (no auth configured versus no failed authentication); here the zero is a measurement.
//
// Two decisions are recorded here because they are not visible from the numbers:
//
//   - /metrics itself is not counted. Recording a scrape would make every sample a function of
//     the scrape interval -- each body would report the requests before it and change the next
//     one -- and a scrape's latency is the scraper's, not a client's.
//   - The series are recorded inside the access log and outside auth, the limiter and the
//     deadline. See withHTTPMetrics for what each half of that placement buys.

// requestDurationBuckets are the le bounds for orbix_http_request_duration_seconds, in seconds.
//
// The lower end is sub-millisecond to hundred-millisecond because the cheap routes -- a probe,
// a models list, a request validation refuses -- finish there, and one coarse bucket would hide
// a regression that adds ten milliseconds to every one of them. 0.1s through 1s are the
// thresholds an interactive SLO usually alerts on (p95 under a second). 2.5s through 120s cover
// CPU generation for a blocking request, which is seconds to tens of seconds, and a stream,
// whose duration is the whole answer's. Neighbours are roughly a factor of two apart, so no
// quantile estimate is much coarser than the bucket it is read from, and 17 series per
// histogram (16 bounds plus +Inf) stay cheap to scrape.
//
// +Inf is not a defect: a stream held open past two minutes, or a client that reads slowly,
// lands there, and the share in that bucket is the fact an operator needs.
var requestDurationBuckets = []float64{
	0.001, 0.0025, 0.005, 0.01, 0.025, 0.05,
	0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120,
}

// ttftBuckets are the le bounds for orbix_time_to_first_token_seconds, in seconds.
//
// A first token is prompt tokenization, queue wait, prefill and one sampled token, so on CPU it
// is tens of milliseconds for a few-word prompt and seconds for a long one. The 10ms floor keeps
// the noise of a local test client out of the first bucket, 0.1s/0.25s/1s are interactive
// first-token thresholds, and 2.5s through 60s cover a long prompt's prefill on CPU; above that
// the request is a queueing or prefill problem, and +Inf is the bucket that says so.
var ttftBuckets = []float64{
	0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60,
}

// httpHistogram is a fixed-bucket histogram of seconds.
//
// A mutex rather than atomics: one observation per request is not a contended operation next to
// inference, and the lock makes the bucket counts, sum and count one consistent snapshot. A
// scrape that read a count from a different instant than the buckets it came with would report
// a histogram that no observation sequence could produce.
type httpHistogram struct {
	// bounds is fixed for the process lifetime, so a snapshot can share it instead of copying.
	bounds []float64
	mu     sync.Mutex
	// counts holds one non-cumulative count per bound plus one overflow bucket at
	// len(bounds). The exposition format wants cumulative buckets; metricsBuilder.histogram
	// adds them where it writes them, so that arithmetic exists in one place.
	counts []uint64
	sum    float64
	count  uint64
}

// newHTTPHistogram returns a zeroed histogram over bounds, which must be ascending; the
// package-level bucket lists are checked for that by TestHTTPMetricBucketsAreValid.
func newHTTPHistogram(bounds []float64) httpHistogram {
	return httpHistogram{bounds: bounds, counts: make([]uint64, len(bounds)+1)}
}

// observe records one duration. A value equal to a bound belongs to that bound's bucket, which
// is what le ("less than or equal") means to a scraper.
func (h *httpHistogram) observe(seconds float64) {
	h.mu.Lock()
	defer h.mu.Unlock()
	i, _ := slices.BinarySearch(h.bounds, seconds)
	h.counts[i]++
	h.sum += seconds
	h.count++
}

// histogramSnapshot is one scrape's copy of a histogram.
type histogramSnapshot struct {
	bounds []float64
	counts []uint64
	sum    float64
	count  uint64
}

// snapshot copies the mutable half so the exposition can be written without holding the lock.
func (h *httpHistogram) snapshot() histogramSnapshot {
	h.mu.Lock()
	defer h.mu.Unlock()
	return histogramSnapshot{
		bounds: h.bounds,
		counts: slices.Clone(h.counts),
		sum:    h.sum,
		count:  h.count,
	}
}

// seededStatusCodes are the status codes this package's handlers can write, seeded at zero.
//
// The seed exists so a fresh process exports a zero for each rather than an empty family: a
// dashboard can then show "no failures" from the first scrape instead of "no data", and an
// alert that reads a rate over five minutes has a series to evaluate from process start. A code
// that is not seeded -- one a future handler starts writing -- still gets its own series the
// first time it is written; the seed is a head start, not the set of codes that may be counted.
var seededStatusCodes = []int{
	http.StatusOK,
	http.StatusBadRequest,
	http.StatusUnauthorized,
	http.StatusNotFound,
	http.StatusMethodNotAllowed,
	http.StatusRequestEntityTooLarge,
	http.StatusUnsupportedMediaType,
	http.StatusTooManyRequests,
	http.StatusInternalServerError,
	http.StatusServiceUnavailable,
	http.StatusGatewayTimeout,
}

// httpMetrics is one Server's HTTP-layer series.
type httpMetrics struct {
	// statusMu guards statuses. One short lock per request covers the map update and the
	// snapshot; the export happens once per scrape, so a sync.Map would not buy anything.
	statusMu sync.Mutex
	statuses map[int]uint64

	requestDuration httpHistogram
	firstToken      httpHistogram
}

// newHTTPMetrics returns an empty set of HTTP series, with every seeded status at zero.
func newHTTPMetrics() *httpMetrics {
	m := &httpMetrics{
		statuses:        make(map[int]uint64, len(seededStatusCodes)),
		requestDuration: newHTTPHistogram(requestDurationBuckets),
		firstToken:      newHTTPHistogram(ttftBuckets),
	}
	for _, code := range seededStatusCodes {
		m.statuses[code] = 0
	}
	return m
}

// observeRequest records one finished request under the status code it wrote.
//
// status is whatever a handler passed to WriteHeader; net/http restricts that to 100-999 and
// this package writes a fixed set of codes, so the status label's cardinality is bounded by
// that set rather than by anything a client sends.
func (m *httpMetrics) observeRequest(status int, d time.Duration) {
	m.statusMu.Lock()
	m.statuses[status]++
	m.statusMu.Unlock()
	m.requestDuration.observe(d.Seconds())
}

// observeFirstToken records the first content chunk of a stream.
func (m *httpMetrics) observeFirstToken(seconds float64) {
	m.firstToken.observe(seconds)
}

// export writes the HTTP-layer families into one scrape.
//
// The status codes are sorted and the help texts are constants, so an unchanged server produces
// a byte-identical body; a map walked directly would reorder a scrape whenever Go rehashed it,
// and the diff of two recorded scrapes would show a change that did not happen.
func (m *httpMetrics) export(b *metricsBuilder) {
	m.statusMu.Lock()
	statuses := maps.Clone(m.statuses)
	m.statusMu.Unlock()

	codes := slices.Sorted(maps.Keys(statuses))
	values := make([]labeledValue, 0, len(codes))
	for _, code := range codes {
		values = append(values, labeledValue{
			label: strconv.Itoa(code),
			value: float64(statuses[code]),
		})
	}
	b.labeledSeries("http_responses_total",
		"HTTP responses the server finished, split by the status code it wrote, in cumulative "+
			"total. Refusals from authentication (401), the rate limiter (429) and a request "+
			"deadline (504) are counted too, because the same chain answers them. A /metrics "+
			"scrape is not counted, so sampling the numbers cannot change them.",
		"counter", "status", values)

	b.histogram("http_request_duration_seconds",
		"Seconds a request spent in the handler, from arrival until its response was complete; "+
			"for a stream that is the whole stream. A /metrics scrape is not timed.",
		m.requestDuration.snapshot())
	b.histogram("time_to_first_token_seconds",
		"Seconds from a streaming request's arrival until its first content chunk was written "+
			"to the client. Only a stream that delivered content records a sample: a stream "+
			"that ended before its first token records none, and neither does a blocking "+
			"(stream=false) request, whose duration is the time to the whole answer and would "+
			"report a first-token latency its client never waited for.",
		m.firstToken.snapshot())
}

// withHTTPMetrics records one request in the HTTP-layer series.
//
// Placement, both halves deliberate:
//
//   - Inside logRequest, so the duration is the request's handling time and not the cost of
//     writing the access record. A logger pointed at a slow sink would otherwise inflate the
//     latency SLO, and the same work would measure differently depending on whether a logger
//     was configured.
//   - Outside auth, the limiter and the deadline, so their refusals are included. Those layers
//     write the 401, 429 and 504 before (or around) any route handler, and a wrapper installed
//     inside any of them would leave exactly the rejected requests out of the status counter --
//     the errors an SLO is most likely to page on.
//
// /metrics is exempt; see this file's header.
func (s *Server) withHTTPMetrics(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/metrics" {
			next.ServeHTTP(w, r)
			return
		}
		start := time.Now()
		base := &httpMetricsRecorder{
			ResponseWriter: w,
			status:         http.StatusOK,
			start:          start,
			metrics:        s.metrics,
		}
		// The wrapper must advertise exactly the capabilities the real writer has. A
		// recorder with an unconditional Flush would make a non-flushable writer look
		// streamable to newEventWriter, which turns "this connection cannot stream" from a
		// 500 into a silently buffered response. Only the flushing variant implements it.
		var rec http.ResponseWriter = base
		if _, ok := w.(http.Flusher); ok {
			rec = &flushingMetricsRecorder{httpMetricsRecorder: base}
		}
		defer func() { s.metrics.observeRequest(base.status, time.Since(start)) }()
		next.ServeHTTP(rec, r)
	})
}

// firstTokenObserver is what streamResponse looks up on its ResponseWriter to report the first
// content chunk. It is implemented by httpMetricsRecorder, which withHTTPMetrics puts directly
// in front of every route; a handler called with a bare httptest recorder has no observer and
// simply records no sample.
type firstTokenObserver interface {
	observeFirstToken()
}

// httpMetricsRecorder captures a response's final status and its start time.
//
// It deliberately does not implement http.Flusher; flushingMetricsRecorder adds that, and only
// when the wrapped writer has it. See withHTTPMetrics.
type httpMetricsRecorder struct {
	http.ResponseWriter
	status      int
	wroteHeader bool
	start       time.Time
	metrics     *httpMetrics
	// firstToken makes the TTFT sample once per response even if a future caller marked more
	// than one chunk; today streamResponse marks only its first content chunk.
	firstToken sync.Once
}

// WriteHeader records the final status before passing it on.
//
// A 1xx is an interim response -- net/http allows it to precede the real one -- so it does not
// become the status this request is counted under. Only the first final status counts, matching
// net/http's own rule that a second WriteHeader is ignored.
func (r *httpMetricsRecorder) WriteHeader(code int) {
	if code >= 200 && !r.wroteHeader {
		r.status = code
		r.wroteHeader = true
	}
	r.ResponseWriter.WriteHeader(code)
}

// Write defaults the status to 200 for a handler that never called WriteHeader, which is the
// status net/http commits on the first write.
func (r *httpMetricsRecorder) Write(b []byte) (int, error) {
	if !r.wroteHeader {
		r.wroteHeader = true
	}
	return r.ResponseWriter.Write(b)
}

// observeFirstToken records the time to the stream's first content chunk.
func (r *httpMetricsRecorder) observeFirstToken() {
	r.firstToken.Do(func() {
		r.metrics.observeFirstToken(time.Since(r.start).Seconds())
	})
}

// flushingMetricsRecorder adds Flush for a writer that has one.
//
// SSE depends on this: newEventWriter refuses to stream when the writer does not implement
// http.Flusher, and every eventWriter.send flushes, so a wrapper that dropped the method would
// turn every stream into a 500 and a wrapper that invented it would buffer one.
type flushingMetricsRecorder struct {
	*httpMetricsRecorder
}

// Flush forwards to the wrapped writer.
func (r *flushingMetricsRecorder) Flush() {
	if f, ok := r.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}
