package server

import (
	"bytes"
	"fmt"
	"net/http"
	"strings"

	"github.com/pplmx/orbix/internal/engine"
)

// metricsNamespace prefixes every exported name, so a scrape cannot collide with an
// unrelated exporter in the same process.
const metricsNamespace = "orbix"

// handleMetrics serves the engine's counters and the HTTP layer's SLO series in Prometheus's
// text exposition format.
//
// The format is written by hand rather than pulled in as a client library, for the same
// reason the GGUF parser is: it is four lines of syntax, and a dependency that
// serialises ten lines would make the exposition opaque in a repository whose point is
// to show how each layer works. The format is stable and documented, and the tests below
// parse it back so a mistake in the hand-written encoder fails a test rather than a
// dashboard.
//
// Prometheus is the de-facto convention here; the same numbers are what any other
// collector would want, so a different system only needs a different encoder, not
// different counters.
//
// The HTTP families (responses by status, request duration, time to first token and the
// per-endpoint duration breakdown) are exported first and always, unlike the refusal, pool and
// tracing families below: they are transport facts, so a zero is a measurement rather than "the
// feature is off". Their buckets and the reason a /metrics scrape is excluded from them are in
// httpmetrics.go. The two memory gauges describe what the process was configured to hold, not
// its RSS.
func (s *Server) handleMetrics(w http.ResponseWriter, _ *http.Request) {
	st := s.eng.Stats()

	var b metricsBuilder
	s.metrics.export(&b)
	b.help("requests_submitted_total", "Requests accepted into the engine, in cumulative total.",
		"counter", st.RequestsSubmitted)
	b.help("requests_finished_total", "Requests that reached their end, whatever the reason.",
		"counter", st.RequestsFinished)
	// The split matters more than the total for the same reason the pool gauges do: a server
	// whose clients disconnect mid-generation looks healthy in every other number. Those
	// sequences are counted as finished, they contribute a normal-looking latency, and the
	// only sign is that most of them ended in "cancel" or "abandoned" rather than "stop".
	// The reasons come from the engine rather than a list restated here: a new one would
	// otherwise keep this file compiling while its label never appeared in a scrape.
	all := engine.FinishReasons()
	reasons := make([]labeledValue, 0, len(all))
	for _, r := range all {
		reasons = append(reasons, labeledValue{
			label: r.String(),
			value: float64(st.FinishedByReason[r]),
		})
	}
	b.labeledSeries("requests_finished_by_reason_total",
		"Requests that reached their end, split by why.",
		"counter", "reason", reasons)
	// "Generated", not "delivered" -- see doc.go on why a cancelled stream counts more.
	b.help("tokens_generated_total", "Tokens the engine produced, in cumulative total.",
		"counter", st.TokensGenerated)
	b.help("rounds_total", "Scheduling rounds that advanced at least one sequence.",
		"counter", st.Rounds)
	b.help("prefix_positions_reused_total",
		"Prompt positions served from a shared KV prefix instead of a forward pass, in cumulative total.",
		"counter", st.PrefixReused)

	b.gauge("requests_active", "Accepted requests that have not finished, counting both "+
		"the ones a round is advancing and the ones queued behind it; subtract "+
		"requests_queued for the advancing count, which never exceeds round_max_active.",
		"gauge", float64(st.Active))
	b.gauge("requests_queued", "Accepted requests waiting for a slot.",
		"gauge", float64(st.Queued))
	b.gauge("round_max_active", "Sequences a round can advance.",
		"gauge", float64(st.MaxActive))

	// Refusals are a server-side decision, so they are not in engine.Stats: Submit returns
	// ErrQueueFull and the pool error arrives on an event, and neither reaches the engine's
	// counters -- by design, since a request that never entered the queue must not inflate
	// the admission rate. That left them invisible: measured with --max-active 1 --max-queued
	// 1 and 24 requests in bursts of 8, 16 were refused with 503 while
	// orbix_requests_submitted_total still read 8 and the queue gauge sat at 0, so a
	// deployment shedding most of its load looked healthy.
	//
	// Two families rather than one labelled series, because the causes need different
	// reactions: a full queue wants more --max-queued or more replicas, while an exhausted
	// pool wants more --blocks or shorter prompts. A single "refused" total would say
	// capacity is short without saying which.
	//
	// The two counters do not describe their refusals the same way, because the protocol does not
	// allow it. A full queue is decided by Submit, before a response exists, so every one of those
	// refusals is a 503 with Retry-After. A pool that runs out can also be discovered *after* the
	// stream has started -- newEventWriter has already written the 200 by then -- and the error can
	// only travel in band as a final chunk with finish_reason "error". Naming only the 503 for that
	// counter would leave an operator looking for a status code the protocol never sent.
	b.help("requests_refused_queue_full_total",
		"Requests refused with 503 because the backlog was full, in cumulative total.",
		"counter", s.refusedQueueFull.Load())
	b.help("requests_refused_pool_total",
		"Refusals caused by a full KV pool, in cumulative total: 503 with Retry-After when the "+
			"pool was found exhausted before the response started, or a stream ended with "+
			"finish_reason error when it ran out after the response had begun.",
		"counter", s.refusedPool.Load())

	// The hardening counters follow the same rule as tracing and the pool gauges: exported only
	// when the feature is on. A zero auth-failure count on a server without authentication
	// would read as "nobody has tried the wrong key" when the truth is that no key exists --
	// and a deployment alerting on it would page for a metric that is structurally always zero.
	if s.apiKeys.Load() != nil {
		b.help("auth_failures_total",
			"Requests refused with 401 because the Authorization header carried no key "+
				"matching the configured --api-key, in cumulative total. /healthz and /readyz "+
				"are exempt and never counted.",
			"counter", s.authFailures.Load())
	}
	if s.limiter != nil {
		b.help("rate_limited_total",
			"Requests refused with 429 because the caller's token bucket was empty, in "+
				"cumulative total. Refilling the bucket admits the next request, so this is a "+
				"rate signal rather than a sign of a broken client.",
			"counter", s.rateLimited.Load())
	}

	// The planned memory footprint is measured from the engine, so a deployment can compare
	// a limit or a heap reading against what it actually configured. Weights are always
	// present; the pool only exists on a paged engine, and is omitted rather than reported
	// as zero when the engine uses the contiguous layout (where the reservation is per
	// request, not a pool).
	b.gauge("weights_resident_bytes",
		"Weight bytes the loaded engine occupies, four bytes per widened float32 and the "+
			"encoded size for a matrix kept quantized; the planned weight figure, not RSS.",
		"gauge", float64(st.WeightsBytes))
	if st.PoolBlocks > 0 {
		b.gauge("kv_pool_bytes",
			"Key and value bytes reserved by the shared KV pool, in both layers combined.",
			"gauge", float64(st.PoolBytes))
	}

	// The pool block counts are only meaningful for a paged engine. Exporting zeros for
	// a contiguous one would make "the pool is empty" indistinguishable from "there is no
	// pool", so they are omitted entirely instead.
	if st.PoolBlocks > 0 {
		b.gauge("kv_pool_blocks", "Blocks in the shared KV pool.",
			"gauge", float64(st.PoolBlocks))
		b.gauge("kv_pool_free", "Unused blocks in the shared KV pool.",
			"gauge", float64(st.PoolFree))
		b.gauge("kv_pool_block_size", "Positions held by one KV block.",
			"gauge", float64(st.PoolBlockSize))
		b.gauge("kv_pool_used_fraction", "Share of KV pool blocks in use.",
			"gauge", st.FractionFull())
	}

	// Tracing is exported only when it is on, for the same reason the pool counts are:
	// a zero would read as "no spans were dropped" when the truth is "nothing is being
	// traced". It is otherwise invisible -- requests keep succeeding and the traces just
	// have gaps. A non-zero value means a trace is incomplete, and the help text below names
	// every cause because the diagnosis differs: a collector that is down refuses the
	// connection, one that is slow fills the queue, and one that is *healthy* still loses
	// spans when it answers 200 and rejects them inside the body (quota, sampler, too-large
	// attributes). Reading only the first two sends an operator looking at the network for a
	// problem the response code says is not there.
	//
	// exporter.Dropped's doc comment carries the same list; TestTraceDroppedHelpNamesEveryCause
	// holds this text to it.
	if s.cfg.Trace != nil {
		b.help("trace_spans_dropped_total",
			"Spans discarded, in cumulative total: the export queue was full, a send failed, "+
				"the collector answered but rejected spans inside the response, or a span could "+
				"not be built at all.",
			"counter", uint64(s.cfg.Trace.Dropped()))
	}

	// The model name is the one label here. It is a constant for the process lifetime,
	// so it costs nothing and it tells a scraper which checkpoint the numbers describe --
	// the difference between throughput on a 15M and a 7B model is the whole reading.
	b.labeled("model_info", "Checkpoint the engine is serving.", "gauge", 1,
		"model", s.cfg.ModelName)
	b.gpuSeries(s.eng.GPURanks())

	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	if _, err := w.Write(b.buf.Bytes()); err != nil {
		// The response is already committed; there is no status left to change, and a
		// client that went away mid-scrape has nothing to receive.
		return
	}
}

// gpuSeries writes the engine's GPU counters, one sample per GPU context. The rank label is
// the fixed context index (single device, PP stage, TP/EP/DCP rank), so its cardinality is
// bounded by the number of devices the engine opened; a CPU server exports no GPU families
// rather than a misleading all-zero gauge.
func (b *metricsBuilder) gpuSeries(ranks []engine.GPURankStats) {
	if len(ranks) == 0 {
		return
	}
	values := func(get func(engine.GPURankStats) float64) []labeledValue {
		out := make([]labeledValue, len(ranks))
		for i, st := range ranks {
			out[i] = labeledValue{label: fmt.Sprintf("%d", i), value: get(st)}
		}
		return out
	}
	b.labeledSeries("gpu_matrices", "Encoded matrices resident on the GPU context, per rank.", "gauge", "rank",
		values(func(st engine.GPURankStats) float64 { return float64(st.Matrices) }))
	b.labeledSeries("gpu_fast_matrices", "Dequantized cuBLAS matrices resident on the GPU context, per rank.", "gauge", "rank",
		values(func(st engine.GPURankStats) float64 { return float64(st.FastMatrices) }))
	b.labeledSeries("gpu_weight_bytes", "Encoded weight bytes resident on the GPU context, per rank.", "gauge", "rank",
		values(func(st engine.GPURankStats) float64 { return float64(st.WeightBytes) }))
	b.labeledSeries("gpu_fast_weight_bytes", "Dequantized FP32 weight bytes resident on the GPU context, per rank.", "gauge", "rank",
		values(func(st engine.GPURankStats) float64 { return float64(st.FastWeightBytes) }))
	b.labeledSeries("gpu_calls_total", "Device jobs handled by the GPU context, in cumulative total, per rank.", "counter", "rank",
		values(func(st engine.GPURankStats) float64 { return float64(st.Calls) }))
	b.labeledSeries("gpu_kernels_total", "Kernels launched by the GPU context, in cumulative total, per rank.", "counter", "rank",
		values(func(st engine.GPURankStats) float64 { return float64(st.Launches) }))
	b.labeledSeries("gpu_rows_total", "Output rows computed by the GPU context, in cumulative total, per rank.", "counter", "rank",
		values(func(st engine.GPURankStats) float64 { return float64(st.Rows) }))
	b.labeledSeries("gpu_device_ms_total", "Worker time spent inside GPU jobs, in cumulative milliseconds, per rank.", "counter", "rank",
		values(func(st engine.GPURankStats) float64 { return float64(st.DeviceNanos) / 1e6 }))
}

// metricsBuilder accumulates one exposition response.
type metricsBuilder struct {
	buf bytes.Buffer
}

// help writes a metric's HELP and TYPE lines followed by its value.
//
// Prometheus requires HELP and TYPE to precede the samples for a name, and it treats a
// repeated HELP for the same name as an error, so emitting them together here is what
// keeps a caller from getting that ordering wrong.
func (b *metricsBuilder) help(name, doc, typ string, value uint64) {
	fmt.Fprintf(&b.buf, "# HELP %s_%s %s\n", metricsNamespace, name, doc)
	fmt.Fprintf(&b.buf, "# TYPE %s_%s %s\n", metricsNamespace, name, typ)
	fmt.Fprintf(&b.buf, "%s_%s %d\n", metricsNamespace, name, value)
}

// gauge is help for a floating-point value.
func (b *metricsBuilder) gauge(name, doc, typ string, value float64) {
	fmt.Fprintf(&b.buf, "# HELP %s_%s %s\n", metricsNamespace, name, doc)
	fmt.Fprintf(&b.buf, "# TYPE %s_%s %s\n", metricsNamespace, name, typ)
	fmt.Fprintf(&b.buf, "%s_%s %s\n", metricsNamespace, name, formatFloat(value))
}

// labeled writes a metric with one label pair and a floating-point value.
func (b *metricsBuilder) labeled(name, doc, typ string, value float64, label, labelValue string) {
	fmt.Fprintf(&b.buf, "# HELP %s_%s %s\n", metricsNamespace, name, doc)
	fmt.Fprintf(&b.buf, "# TYPE %s_%s %s\n", metricsNamespace, name, typ)
	fmt.Fprintf(&b.buf, "%s_%s{%s=\"%s\"} %s\n", metricsNamespace, name, label,
		escapeLabelValue(labelValue), formatFloat(value))
}

// labeledSeries writes one metric name with several label values, sharing one HELP and one
// TYPE line.
//
// Prometheus treats a repeated HELP for the same name as an error, so the per-sample helper
// above cannot express a metric with more than one label value: N values would emit N HELP
// lines. This takes the whole series at once instead, which is the shape a counter split by
// reason actually has.
func (b *metricsBuilder) labeledSeries(name, doc, typ, label string, values []labeledValue) {
	fmt.Fprintf(&b.buf, "# HELP %s_%s %s\n", metricsNamespace, name, doc)
	fmt.Fprintf(&b.buf, "# TYPE %s_%s %s\n", metricsNamespace, name, typ)
	for _, v := range values {
		fmt.Fprintf(&b.buf, "%s_%s{%s=\"%s\"} %s\n", metricsNamespace, name, label,
			escapeLabelValue(v.label), formatFloat(v.value))
	}
}

// histogram writes a fixed-bucket histogram's samples.
//
// httpHistogram stores non-cumulative bucket counts, while every _bucket sample has to be
// cumulative -- the +Inf bucket is the total count -- so the running total is added up here.
// Keeping the addition in the encoder means the observation path stores the bucket it landed
// in and nothing else, and there is one place for the cumulative rule to be wrong.
func (b *metricsBuilder) histogram(name, doc string, h histogramSnapshot) {
	fmt.Fprintf(&b.buf, "# HELP %s_%s %s\n", metricsNamespace, name, doc)
	fmt.Fprintf(&b.buf, "# TYPE %s_%s histogram\n", metricsNamespace, name)
	var cumulative uint64
	for i, bound := range h.bounds {
		cumulative += h.counts[i]
		fmt.Fprintf(&b.buf, "%s_%s_bucket{le=\"%s\"} %d\n", metricsNamespace, name,
			formatFloat(bound), cumulative)
	}
	cumulative += h.counts[len(h.bounds)]
	fmt.Fprintf(&b.buf, "%s_%s_bucket{le=\"+Inf\"} %d\n", metricsNamespace, name, cumulative)
	fmt.Fprintf(&b.buf, "%s_%s_sum %s\n", metricsNamespace, name, formatFloat(h.sum))
	fmt.Fprintf(&b.buf, "%s_%s_count %d\n", metricsNamespace, name, h.count)
}

// labeledHistogram writes a fixed-bucket histogram with one label, one series per label value.
//
// The unlabeled histogram above is a single running total; a per-endpoint breakdown needs the
// label to appear on every sample of every series, including _sum and _count, which is the
// rule Prometheus states for a family. Only the bucket series also carry le, so each series'
// buckets are written contiguously in ascending le order -- the order Prometheus requires for
// the cumulative values to be readable as a histogram.
//
// Each httpHistogram stores non-cumulative bucket counts for one label value, so the same
// running-sum conversion the unlabeled encoder does happens here, once per series. An empty
// series list still emits HELP and TYPE; a family with no samples would be a name a scraper
// reads as absent, so callers pass every seeded series even when all its counts are zero.
func (b *metricsBuilder) labeledHistogram(name, doc, label string, series []labeledHistogramSnapshot) {
	fmt.Fprintf(&b.buf, "# HELP %s_%s %s\n", metricsNamespace, name, doc)
	fmt.Fprintf(&b.buf, "# TYPE %s_%s histogram\n", metricsNamespace, name)
	for _, s := range series {
		labelPair := fmt.Sprintf(`%s="%s"`, label, escapeLabelValue(s.label))
		var cumulative uint64
		for i, bound := range s.h.bounds {
			cumulative += s.h.counts[i]
			fmt.Fprintf(&b.buf, "%s_%s_bucket{%s,le=\"%s\"} %d\n", metricsNamespace, name,
				labelPair, formatFloat(bound), cumulative)
		}
		cumulative += s.h.counts[len(s.h.bounds)]
		fmt.Fprintf(&b.buf, "%s_%s_bucket{%s,le=\"+Inf\"} %d\n", metricsNamespace, name,
			labelPair, cumulative)
		fmt.Fprintf(&b.buf, "%s_%s_sum{%s} %s\n", metricsNamespace, name, labelPair,
			formatFloat(s.h.sum))
		fmt.Fprintf(&b.buf, "%s_%s_count{%s} %d\n", metricsNamespace, name, labelPair, s.h.count)
	}
}

// labeledHistogramSnapshot is one label value's histogram in a scrape.
type labeledHistogramSnapshot struct {
	label string
	h     histogramSnapshot
}

// labeledValue is one label value and its number.
type labeledValue struct {
	label string
	value float64
}

// escapeLabelValue escapes a label value for the text exposition format.
//
// The format requires exactly three characters to be escaped: backslash, double quote, and line
// feed. Go's %q is close but not the same rule -- it also escapes tabs and control characters as
// \t and \xNN, which Prometheus reads back literally. A model name containing a tab would come
// out of a scrape as the two characters backslash-t rather than a tab.
func escapeLabelValue(v string) string {
	if !strings.ContainsAny(v, "\\\"\n") {
		return v
	}
	var b strings.Builder
	b.Grow(len(v) + 8)
	for _, r := range v {
		switch r {
		case '\\':
			b.WriteString(`\\`)
		case '"':
			b.WriteString(`\"`)
		case '\n':
			b.WriteString(`\n`)
		default:
			b.WriteRune(r)
		}
	}
	return b.String()
}

// formatFloat renders a value the way the exposition format expects.
//
// Integers are written without a decimal point because Prometheus prints them that way
// and a reader comparing output by eye should see the same thing from Orbix.
func formatFloat(v float64) string {
	if v == float64(int64(v)) {
		return fmt.Sprintf("%d", int64(v))
	}
	return fmt.Sprintf("%g", v)
}
