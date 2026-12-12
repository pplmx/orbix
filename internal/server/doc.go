// Package server is the HTTP layer: it turns JSON requests into engine
// submissions and engine events back into JSON or server-sent events.
//
// It is the last layer in the reading order (GGUF, kernels, KV cache, scheduler,
// server) and it makes no inference decisions of its own. Everything that makes
// inference work -- tokenization, batching, cache management -- is already decided below
// it; what is left is the part that only exists because the caller is on the network:
// decoding a request body, refusing a field the engine cannot honour, choosing a status
// code, flushing a stream, and noticing that a client hung up.
//
// "Makes no inference decisions" is a statement about the work, not about the size: this
// package has the fourth-largest number of functions in the repository, behind tokenize,
// llama and chat, because the OpenAI schema is wide and refusing unsupported fields one by
// one is most of it. By lines it is also fourth, a little behind chat -- there are many
// small functions here and few long ones, which is what a schema-shaped layer looks like
// next to a decoder. The thinness that matters is that none of those lines can change what
// the model computes.
//
// The API shape is OpenAI's, which is the de-facto interface for local inference.
// Implementing it means the server can be driven by the OpenAI client libraries and
// by editor plugins rather than by a bespoke protocol, and it means the layer can
// be checked against a client that was not written for it.
//
// The chat endpoint renders a checkpoint's own format: a GGUF file stores its chat
// template as Jinja2 under tokenizer.chat_template, and internal/chat evaluates the
// subset of it that published templates use. A template outside that subset is reported
// at parse time and the endpoint falls back to a neutral "Role: content" transcript,
// which the server prints at startup so the choice is visible. A caller who wants to
// control the prompt exactly sends it to the completions endpoint, which passes text
// through verbatim. A caller who needs to set a variable the template itself reads --
// Qwen3's enable_thinking is the published example -- sends chat_template_kwargs, an
// object of JSON values. It is honoured when the model's template reads the name and
// refused with unsupported_parameter when it cannot: a model whose template this project
// cannot evaluate, a name the template never mentions, and a name the renderer binds
// itself. Ignoring the member instead would answer the default branch of a request the
// caller did not make, with nothing in the reply to say so.
//
// A request-validation error carries a "code": invalid_json, unsupported_encoding and
// body_too_large for a body the decoder rejected, invalid_type for a field whose JSON type
// is wrong, and invalid_value, missing_required_parameter, unsupported_parameter,
// context_length_exceeded and model_not_found for a request it understood and refused.
// OpenAI's guidance is to branch on "code" rather than on message text, and paramError
// exists to keep the code paired with the field that produced it. "param" is present when
// one field is at fault and absent when the failure is about the body as a whole. Two more
// codes come from the router and carry the same "error" shape, so a client needs one
// decoder: method_not_allowed with a 405 and an Allow header, and unknown_endpoint with a
// 404. A GET route's Allow spells both methods it serves -- "GET, HEAD" -- because the mux
// answers HEAD from a GET pattern with no body, and a client reading the header to decide
// what it may try should not be told the bodyless verb is unsupported. A client that read the paragraph above as the whole set would miss the two a
// mistyped path produces.
//
// The three routes outside /v1 are not behind that router: /healthz, /readyz and /metrics
// answer a method they do not take with the mux's own plain-text "Method Not Allowed" and an Allow
// header, in the same spirit as the plain-text 404 a path outside the API gets. A client
// that only talks to /v1 needs one decoder; one that probes /healthz with the wrong method
// gets the text Go writes.
//
// /healthz and /readyz answer different questions. Liveness says the process is alive and stays
// 200 even while the server is not ready to serve; readiness says a request will be accepted, is
// 503 until MarkReady, and is the route a deployment's readiness probe should use. MarkReady is
// called by whoever owns the load -- cmd/orbix does after the engine and pump exist -- because
// only that caller knows when the model is resident.
//
// Authentication, rate limiting and a per-request deadline are opt-in through Config. Auth is
// always installed as a middleware because SetAPIKeys can enable it during a runtime reload; a
// nil key snapshot is a pass-through and costs one atomic load. The limiter and the deadline are
// installed only when configured. The health routes are exempt from both authentication and the
// limiter: an orchestrator's probe cannot carry an application secret, and a throttled probe
// would report a healthy process as unready. /metrics is not exempt -- it is a scraper's request
// and carries the bearer token when authentication is on.
//
// invalid_type is separate from invalid_json because they ask different things of the
// caller: a body that did not parse has to be re-sent, while a field of the wrong type has
// to be edited, and the answer names which field -- {"max_tokens": "8"} is 400
// invalid_type with param max_tokens.
//
// The per-field rules -- which members each endpoint honours, which are refused and with what
// code, how n and best_of interact, what suffix needs from a checkpoint -- are the API contract,
// and they live in docs/usage.md. That page is the one a caller reads and the one a guard
// recomputes figures against; restating them here would be a second copy that goes stale first,
// because nothing reads this file for correctness.
//
// What belongs here instead is the shape of the code: this package is wide because the schema is
// wide, and it deliberately holds no inference decisions -- none of these lines can change what
// the model computes. When a rule in docs/usage.md corresponds to a check in this package, the
// code says why the rule exists and the page says what the rule is.
//
// The one thing this layer adds beyond transport is /metrics, because exporting the
// engine's counters is a job that belongs to whoever owns the process lifetime. The
// numbers themselves are collected in internal/engine: a server that inferred queue
// depth or pool occupancy from the outside would be reporting a guess. What lives
// here is only the encoding, and it is written by hand -- a three-line family in a
// format whose whole grammar fits on a page does not justify a client library in a
// repository whose point is to make each layer legible.
//
// One counter's name needs care, because the help text is what an operator reconciles
// against a client's transcript. orbix_tokens_generated_total counts tokens the engine
// produced, not tokens a caller received: the increment happens when the event is queued
// for the stream, which is before anything reads it. On a reply that finishes, the two are
// the same number; on one the client abandons they are not -- three measured runs that
// disconnected at 250ms received 199, 203 and 196 chunks while the counter advanced by
// 202, 206 and 199, the gap being events still sitting in the channel. Wording it as
// "Tokens delivered to callers" would read as a number the client can reconcile, so the
// help text states what is counted rather than what is received.
package server
