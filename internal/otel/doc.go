// Package otel exports traces in OpenTelemetry's wire format, without the SDK.
//
// The official OpenTelemetry SDK is a large tree of packages, and what it ultimately
// produces is a protobuf message posted to an HTTP endpoint. The JSON encoding of that
// message is a handful of structs, and this package writes them for the same reason the
// GGUF parser and the Prometheus exposition are written here: a reader can follow a span
// from creation to wire format inside one language.
//
// Dependencies are allowed in this project -- it is a judgement per dependency, not a
// rule. This one was not taken because the surface it replaces is small enough to read,
// not because importing anything is forbidden.
//
// The protocol details that are easy to get wrong, and that this package pins:
//
//   - Trace and span ids are lowercase hex in OTLP/HTTP+JSON, not base64. This is the
//     one place OTLP departs from proto3's standard JSON mapping, which would put a bytes
//     field in base64: the specification says the ids "are represented as case-insensitive
//     hex-encoded strings; they are not base64-encoded". An exporter that emits base64 is
//     the one a collector rejects or mis-joins.
//   - Timestamps are strings holding nanoseconds since the epoch, because a JSON number
//     cannot represent them exactly.
//   - The body is an ExportTraceServiceRequest: resourceSpans, then scopeSpans, then
//     spans. A span without a valid 16-byte trace id or 8-byte span id is invalid.
//   - The endpoint path is /v1/traces and the request must set Content-Type.
//
// Export is best-effort by design. Tracing is observability, not correctness: a
// collector that is down must not fail a generation request, so an export error is
// returned for the caller to log and never propagates into the serving path.
//
// Measured 2026-11-29 with `--otlp-endpoint http://127.0.0.1:9/v1/traces` (a closed port):
// the server started normally, the banner named the endpoint, and three chat requests all
// answered 200 in ~240 ms -- the first one included, so a failing export does not even delay
// the request that produced the span.
//
// That best-effort rule extends to shutdown, where it is easy to lose. Close flushes what is
// queued, and its flush is bounded by CloseBudget rather than running on
// context.Background(). A collector that accepts a connection and never answers otherwise
// costs one client timeout per batch, and Close is deferred in a server's shutdown path:
// measured end to end, SIGTERM to process exit went from 30ms with tracing off to 5044ms
// with a hung collector, longer than the grace the server promises for in-flight responses.
// Bounding Close alone was not enough -- it waits for the sender goroutine through
// <-e.stopped, and that goroutine's own ticker flush was equally unbounded, which still took
// 4522ms. Both are bounded now, so the shutdown pays at most CloseBudget and whatever is
// still queued at that point is counted as dropped instead of silently lost.
//
// Re-measured 2026-11-29 against a collector that accepts and never answers, three queued spans,
// CloseBudget 2s: Close returned after 2.002s with Dropped() reporting 3. The budget is the whole
// cost, and the spans are counted rather than lost -- both halves of the sentence above, from one
// run. End to end through the server the reading is different and not a contradiction: SIGTERM to
// exit was 6-7ms, because a request's span reaches the queue only after the engine finishes it, so
// a shutdown that follows a completed request closely usually has nothing to flush.
package otel
