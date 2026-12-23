# Usage

**Figures marked "measured" in this document are snapshots, not thresholds.** They came from one
machine at one time and move with the checkpoint, the host's load and the allocator. What does not
move -- a status code, a header, a bound, an arithmetic relation -- is stated as such and has a
test; the snapshots do not, and deliberately so: a guard that reddened when a latency changed
would redden on unrelated commits and then be skipped out of habit. To reproduce one, run the
command the paragraph names, with the flags and checkpoint it names; where a paragraph gives a
figure without a command, treat it as the shape to expect rather than a target.

## Serve a GGUF model

```bash
CGO_ENABLED=0 go install github.com/pplmx/orbix/cmd/orbix@latest

orbix serve \
  --model ./models/qwen2.5-7b-instruct-q4_0.gguf \
  --addr :8080
```

The prefix is not decoration: `go install` uses whatever CGO_ENABLED the environment has, which
is 1 wherever a C compiler exists, and such a binary reports `cgo: true` in `orbix version`. The
code has no `import "C"`, so that build works, but it is not the artifact this project ships.

`./models/` is not in the repository, so `--model` has to point at a checkpoint you already have.
Anything the architecture table in [Models](models.md) lists will serve; the download snippets on
that page name a file per family, and stories15M q4_0 is enough to watch a request finish --
19 MB, which is the same file `docs/configuration.md` measures as 18 MiB.

The server implements `/v1/chat/completions`, `/v1/completions` (streaming and not),
`/v1/embeddings`, `/v1/models` plus `/v1/models/{id}` for `models.retrieve`, `/healthz`,
`/readyz` and `/metrics`. An unimplemented path under `/v1` answers 404 in the API's JSON
envelope rather than Go's plain-text one, because the SDKs decode the body before raising.

Those two router answers carry a `code` like every validation error, so a client needs one
decoder: `unknown_endpoint` with the 404, and `method_not_allowed` with a 405 and an `Allow`
header when the path is a route but the method is not the one it takes. `OPTIONS` lands on the
405, which is what makes a CORS preflight fail with the truth rather than with "no such route".

`/healthz` answers `{"status": "ok", "model": "<name>"}` and `/metrics` serves the Prometheus
exposition. Both are answered from the HTTP layer without touching the engine, which is what
makes them useful as probes and is worth being precise about:

- **Ready means loaded.** `serve` creates the engine and only then calls `net.Listen`, so a
  connection to `/healthz` cannot succeed before the weights are resident. Measured on the
  553 MiB Llama 3.2 checkpoint: 6.3 s from process start to the first 200.
- **Healthy does not mean unloaded.** Neither endpoint reports engine state. Under a saturated
  KV pool -- `orbix_kv_pool_free` at 0 with four requests holding every block -- `/healthz`
  still answered 200 in 0.5 ms and `/metrics` in 0.7 ms. A liveness probe wants that; a load
  balancer looking for "skip the busy instance" has to read `/metrics` itself, because this
  server will accept the request and queue it rather than report itself unavailable.
- **A failed `/healthz` means the process is gone**, not that a model is missing: the model is
  loaded before the socket exists, so that failure happens at startup and exits rather than
  showing up as an unhealthy instance later.

`/readyz` is the loading-aware sibling: it answers 503 with `{"status":"loading"}` until `serve`
marks the pump ready, and 200 with `{"status":"ok"}` after. `serve` already creates the engine
before it listens, so the window is short; a deployment that wants the distinction can use
`/readyz` for readiness and `/healthz` for liveness. Both routes are exempt from `--api-key` and
`--rate-limit`, and a probe does not spend a rate-limit token -- otherwise a readiness probe
would turn its own 429 into a NotReady pod.

A request-validation error carries a `code`, and `param` names the field at fault when there is
one. Branch on `code`, not on message text -- OpenAI's guidance, and the reason is that the codes
cover the bodies a client hits before any field parses (`invalid_json`, `body_too_large`) as well
as the ones it understands and refuses (`context_length_exceeded`, `unsupported_parameter`).
A request body must hold exactly one JSON object followed only by whitespace: trailing garbage or
a second document is refused with `invalid_json` rather than served from the first value alone,
and a top-level value that is not an object (an array, a string, a number or JSON `null`) is
refused with `invalid_type` and the body-not-an-object message rather than being read as an
empty request.

`invalid_type` is its own code, with the field in `param`, because the fix differs from a body
that did not parse: `{"max_tokens": "8"}` has to be edited rather than re-sent, and the answer
says which field and which type arrived. The expected type is always JSON's word for it: a
struct-shaped member such as `stream_options` sent as `5` answers `must be an object, but it is
number`, never the Go type name it is declared with, and a boolean that arrived where a string
was expected is reported as `boolean`, not `bool`. The nested shapes `tools`, `tool_choice` and
a message's `tool_calls` follow the same rule: a wrong member is refused with `invalid_type`, its
`param` is the JSON path (`tools[0].function.name`, `tool_choice.function`,
`messages[0].tool_calls[0].function`) and the message names the JSON type that arrived; the
decoder's Go declaration wording (`[]server.toolRequest`, an anonymous struct with its tags) never
reaches the client. A `null` entry is refused the same way on `tools[i]` or
`messages[i].tool_calls[j]` rather than decoded as an empty tool or call and blamed on a member
the caller never sent. A chat `messages` entry must be an object: a `null`
element is refused with `invalid_type` on `messages[i]` rather than decoded as an empty message
and rendered as a default user turn. A chat message's `content` accepts both spellings
OpenAI defines -- a string, or an array of `{"type": "text", "text": ...}` parts -- and a part of
any other type, an image for instance, is refused with `unsupported_parameter` on
`messages[i].content` rather than silently dropped. A `null` or non-object array element is not a
part at all and is refused with `invalid_type` naming `messages[i].content` and the part index rather
than decoded as a zero part with a missing `type` or reported with only the array's shape. A part
member sent with the wrong JSON type (`type` or `text` as a number, `"text": null`) is
`invalid_type` too, naming `messages[i].content`, the part index and the member with the type that
arrived (`content part 1 of messages[1].content: text must be a string, but it is number`). A
`type: "text"` part must carry `text`: an absent member is `missing_required_parameter` naming
`messages[i].content` and the part index; an explicit `"text": ""` remains a valid empty part.
An integer field that receives a JSON number separates three cases that the decoder reports
the same way: `2.5` is fractional (`must be an integer, got 2.5; a fractional value has no
integer reading`), `5.0` and `1e3` are integers in value but use a fraction or exponent spelling
the integer field does not accept (`must be an integer written without a fraction or exponent,
got 5.0`), and a value beyond the field's width is the `out of range` message.

A body sent compressed without being decompressed is the one answer whose status is not 400:
`Content-Encoding: gzip` on a request this server will not expand is refused with
`415` and `code: unsupported_encoding`, naming the encoding it read. The distinction matters to
a client because the body was never parsed -- the fix is to send it uncompressed, and a 400 with
`invalid_json` would send a reader looking through bytes that were fine.

Not every error has one. A refused request answers 503 with `type: service_unavailable_error`
and no `code`, because there is nothing in the request to correct -- retry, or back off. Read a
missing `code` as "this answer is about capacity, not about your fields", and branch on `type`
for the retryable case. Treating the absence as a malformed response would make a correctly
shaped 503 look like a proxy error.

A request that cannot fit the pool at all is a 400 instead, and the difference is the whole
retry story. Measured on one server, `--blocks 4 --block-size 16`: a request needing 32 blocks
answered 400 with "the pool holds 4 (64 positions), so no other request finishing can make room
for it", while three requests that would have fitted an idle pool answered 503 once a fourth was
holding the blocks. The 400 is arithmetic -- shorten the prompt or raise `--blocks` -- and retrying
it unchanged never succeeds. The 503 is a race and retrying it does. Only the pool refusal is
counted in `orbix_requests_refused_pool_total` -- the 400 is not, which is the right shape for an
alert: a counter that moved on every impossible request would fire for a caller sending one bad
prompt forever. That counter covers both places the pool can be found exhausted: before the
response starts, where it is the 503 described here, and after a stream has begun, where no status
code is left to send and the refusal arrives as a final chunk with `finish_reason: "error"`.

Confirmed on one server, `--blocks 256 --block-size 16` (4096 positions), 2026-11-29:

| request                            | answer    | `refused_pool_total` |
| ---------------------------------- | --------- | -------------------- |
| `max_tokens: 5000` on its own      | `400`     | unchanged, 0         |
| six at `max_tokens: 1200` together | six `503` | 6                    |
| one at `max_tokens: 1200` alone    | `200`     | unchanged            |

The middle row is the one worth reading twice: those six requests were **accepted** and failed
while running, because the engine discovers an exhausted pool when a sequence asks for a block,
not when the request arrives.

All three rows reproduce 2026-12-03 on the same `--blocks 256 --block-size 16`. Six requests at
`max_tokens: 1200` together: six `503`, `refused_pool_total` and `reason="error"` both +6. The
same request alone afterwards: `200`, 1200 tokens, `finish_reason: "length"`, neither counter
moved -- which is the retry story measured rather than described. `max_tokens: 5000` alone:
`400` naming 313 blocks needed against 256 held and 5005 positions against 4096, counters
unchanged.

One thing this re-run added: the middle row's count is **how many requests were in flight**, not
a property of `max_tokens: 1200`. Sending twelve at once made eight of them hit the pool and
four finish normally, because the first few to ask for blocks take what is left. So "six" in the
row is a description of that run, and a reader reproducing it should send six.

 `orbix_requests_finished_by_reason_total{reason="error"}` moved by
the same six, which is how the two counters relate. They are also a race rather than arithmetic:
the same request alone answered `200`, so retrying after the others finish does succeed. The
`400` row is the opposite on both counts -- one request alone, and no counter moves.

Unsupported fields split by what a client does with the answer, and the split is not the one this
section originally drew. `logit_bias`, `presence_penalty` and `frequency_penalty` were listed as
ignorable sampling knobs and are now honoured: a caller who bans a token or asks for less repetition
is asking for different text, not expressing a tolerance, and all three measured byte-identical
output with and without them. `logit_bias` keys must be canonical non-negative integers in decimal
(no `"01"`, `"+1"` or `"-0"`), and a `null` value is refused with `invalid_type` rather than read as
a zero bias -- otherwise two keys could name one token and apply the bias twice, or a ban could
quietly become no bias at all. When a request carries more than one invalid entry, the refusal
names the first one in sorted key order, so repeating the same request reports the same field. Fields describing the *response* are refused with a 400 naming every
one, since a client that sent `n: 3` indexes `choices[2]`.

The two penalties count occurrences differently, which is the distinction the fields themselves
make. `frequency_penalty` scales with how many times a token appears across the prompt and the
reply, so a token the prompt repeats three times is pushed down three times as far as one it uses
once; `presence_penalty` is a constant, so any token that has appeared at all takes exactly its
value however often it appeared. A prompt-only request shows the difference without generating
anything: three copies of one token with `frequency_penalty: 1` move its logit by -3 and with
`presence_penalty: 1` by -1.

`response_format: {"type": "json_object"}` is served, and the promise it makes is kept by
constraining the reply rather than by hoping: every sampling step is restricted to tokens that
keep the output a prefix of a valid JSON document, and the sequence stops when that document
closes. A caller can `json.loads` the message without a fence-stripping step. Measured on Gemma 3
270M without the constraint, a reply asked for as JSON came back as a markdown fence, which is
what a client then fails on far from the request that caused it. `response_format: null` is the
absent field (no constraint), matching every other optional member; `{}` and `{"type": null}` are
still `invalid_value` because they omit the required type. A value that is not an object is
`invalid_type` on `response_format` naming the JSON type that arrived, and a non-string `"type"`
member is `invalid_type` on `response_format.type` (`response_format.type must be a string, but it
is number`).

Three things about it are worth knowing before relying on it:

- The guarantee is about **syntax, not content**. The reply parses; nothing makes it a *useful*
  object, and a constrained decoder cannot improve the model. Measuring it is how this was
  checked: the tests hand every reply to Go's `encoding/json` rather than to a table of
  expectations written here.
- `max_tokens` becomes a bound the reply can end before. The grammar will not let the budget run
  out with an unclosed brace, string, or escape: a token that lands mid-character or mid-escape is
  admitted only when the tokens left can finish what it owes, and the reply is closed with the
  bytes that remain owed once the budget is spent. It stops as soon as the document completes -- so
  a `max_tokens: 400` request that writes `true` ends at `finish_reason: "stop"` after the tokens
  `true` itself needed, not `"length"` after spending the budget. How many tokens that is
  depends on the vocabulary, which is why no number is quoted: it is however many pieces the
  vocabulary spells `true` with. Measured 2026-12-09, both vocabularies in this repository --
  the `gguftest` fixture and `just fixture`'s scaled checkpoint -- spell it as four single-byte
  pieces and report 4. `finish_reason` is the part that holds for every vocabulary, and it is
  what `TestJSONObjectStopsWhenTheDocumentCloses` asserts.

  What the budget has to cover is the shortest completion from each prefix, not the document
  itself, because the mask cannot see what the model is about to write. After `[` the shortest
  legal remainder is `null]`, so a two-byte `[]` costs six tokens on a byte-level vocabulary -- one
  for `[` and five it may never spend -- and a budget below that cannot start an array at all;
  `{}` costs two. A caller with a tight budget therefore sees the shortest shape the mask admits
  rather than the one the model would have written.
- **A reply whose top level is a bare number spends its whole budget.** The grammar cannot tell
  `1` from the start of `1.5` until it sees the next byte, and a top-level number has no next
  byte, so `Complete` never becomes true for one: the sequence runs to `max_tokens` and reports
  `finish_reason: "length"`. The reply still parses -- `65E98…` is valid JSON and Python's
  `json.loads` reads it -- so the promise above holds; what is lost is the early stop. Reaching
  this needs the model to start the document with a digit, which a `logit_bias` can force:
  measured 2026-12-10 by biasing token ids 160-199 up by 100, which produced `65E989…` and
  `finish_reason: "length"` at `max_tokens` 20 and 60. `true`, `null`, a string, an array and an
  object do not share it -- each knows its own last byte.
  `TestTopLevelNumberIsAcceptedAndNeverComplete` in `internal/jsongrammar` pins the cause.

`response_format: {"type": "json_schema"}` is still refused. Arbitrary JSON is what the constraint
can promise; "matches this schema" needs the schema's own `properties`, `required` and `enum` fed
into the same mask, and this build does not do that. Send the schema in the prompt and validate
the reply in your own code, or ask for `json_object` and check the shape yourself. `{"type":
"text"}` and an absent field are served, because they ask for what the server does anyway.

Chat's `echo` is still refused this way: OpenAI's chat schema does not define it, so there it
describes a field the caller sent that the endpoint cannot use.

Function calling used to be the other, refused in every spelling a client might use. It is
implemented now, and the model's own template is what renders it:

- `tools` reaches the prompt through the checkpoint's own tool branch, so Qwen2.5 and Llama 3.1
  each see the signatures in the format they were trained on. A model whose template this project
  cannot evaluate refuses tools with a 400 rather than accepting and dropping them; so does a
  model whose template never reads `tools` at all, because its signatures would reach no prompt
  and the model would answer as though it had never been told the tools exist. The refusal is
  `unsupported_parameter` on `tools`. Each tool's
  `type` must be `"function"`: a missing, empty or `null` type is `missing_required_parameter` and
  any other value is `unsupported_parameter`, both on `tools[i].type`. A tool's
  `function.parameters` is a JSON Schema object and reaches the prompt verbatim: omitted and
  `null` become `{}`, while a number, array, string or boolean is refused with `invalid_type` on
  `tools[i].function.parameters` naming the JSON type that arrived (never a non-schema in the
  signature).
- A reply carrying the call marker comes back as a `tool_calls` array -- `id`, `type: "function"`,
  and a `function` with `name` and `arguments` as a JSON **string**, which is the schema's shape
  and what every SDK unmarshals -- with `finish_reason: "tool_calls"`. Arguments that are not a
  JSON object are left in the text rather than passed on: a parser that guessed would hand a
  client a value that fails in its own code, far from the response. A string-form arguments value
  must hold exactly one JSON object: `"{not json"`, `"{} trailing"` and `"{}{}"` are refused on
  both the reply parser and a conversation's `tool_calls` (the latter as `invalid_value` on
  `messages[i].tool_calls[j].function.arguments`), while whitespace around one valid object is
  accepted verbatim. An arguments member that is neither an object nor a string (a number, array,
  boolean or `null`) is `invalid_type` on the same field with the JSON type that arrived, because
  the shape is wrong rather than the text inside it.
- A conversation's `tool_calls` on an assistant turn and its `role: "tool"` results are rendered
  back, so a multi-turn exchange works. Each call's `type` must be `"function"`: the renderer
  prints every call with that type, so a missing one is `missing_required_parameter` and any other
  value is `unsupported_parameter`, both on `messages[i].tool_calls[j].type` rather than silently
  rewritten in the prompt. Each call must carry a `function` object: an absent or `null` function
  is `missing_required_parameter` on `messages[i].tool_calls[j].function` rather than a complaint
  about a missing name the caller never sent. Each call must also carry a non-empty `id` that is
  unique across the conversation: a missing or blank id is `missing_required_parameter` and a
  repeated one is `invalid_value`, both on `messages[i].tool_calls[j].id`, because a tool result
  names its call by id alone. `tool_call_id` is checked against the ids declared on an
  **earlier** assistant turn: a result placed before the call it answers is refused with
  `invalid_value` on `messages[i].tool_call_id`, because the model would read an answer to a call
  it has not seen yet.
- Streaming holds back exactly the bytes that could still become a call, so a streamed reply never
  shows the marker or the JSON as content; the parsed call arrives on the terminal chunk. The ends
  of the prose are the one place the two transports do not agree: the non-streaming body trims the
  whitespace there and the stream releases the bytes as they arrive, so a reply whose prose begins
  with two spaces reports them on the stream and not in the non-streaming body. The prose between
  the ends, and the calls themselves, are identical.

Three things are still refused, each with a reason rather than a blanket "not implemented":
`tool_choice: "required"` and a named `tool_choice` (no template in the supported subset has a
field that forces a call, so the constraint would reach no prompt), `function.strict` (it promises
the arguments match that function's schema exactly; the JSON constraint can make the arguments
parse, and matching a named schema is the same work `json_schema` needs), and the deprecated
`functions`/`function_call` pair (a different schema; translating it would drop fields while
looking like it worked). A named `tool_choice` that is incompletely written is refused on the
member at fault, the way a call's own members are: a missing or empty `type` and a missing
`function` are `missing_required_parameter` naming `tool_choice.type` and `tool_choice.function`,
another `type` value is `unsupported_parameter` on `tool_choice.type`, a blank function name is
`missing_required_parameter` on `tool_choice.function.name`, and a name the request did not
declare is `invalid_value` there. A complete named choice the template cannot force is still
refused with `unsupported_parameter` on `tool_choice`, and its message quotes the function name or
`"required"` the caller wrote rather than an internal mode word.
Empty forms are served, because they ask for what the server would do
anyway -- `tools: []`, `functions: []`, `tool_calls: []` and `tool_choice: "none"` answer normally.
The string `"none"` is a value only for `tool_choice` and the deprecated `function_call`;
`tools: "none"` and `tool_calls: "none"` are not arrays and are refused with "must be an array".
The empty array is likewise a value only for the array fields: `tool_choice: []` is refused as
the wrong type and `function_call: []` as a deprecated spelling, so a misspelled empty form is
not silently treated as asking for nothing.

Everything else that used to be refused has been implemented instead -- `n`, `logprobs`,
`top_logprobs`, `echo` on completions, `max_completion_tokens`, `best_of` and `suffix` -- each
leaving the list when it did. A field belonging to the other endpoint is not refused there: it is
an unknown member and is ignored, so `suffix` sent to chat is silently dropped rather than named.

The alternatives inside `top_logprobs` are ordered by decreasing probability, and that order is
preserved on the wire. The schema calls the field an object, which invites a map, and any Go map is
encoded with its keys sorted -- so an implementation built that way returns the alternatives
alphabetically while looking correct in an editor. It matters because the order carries the meaning:
the first entry is the model's top prediction, and a client that takes it as such is reading what
llama.cpp's servers return. Measured on Gemma 3 before this was fixed, the most likely token of
"The capital of France is" came third in the encoded object.

`logprobs` is honoured on both, in each endpoint's own shape: completions answers with parallel
arrays (`tokens`, `token_logprobs`, `text_offset`, `top_logprobs`), chat with a list of objects
carrying `token`, `bytes`, `logprob` and `top_logprobs`. The count of alternatives differs by
endpoint because OpenAI documents different maxima -- `logprobs` at most 5 on completions,
`top_logprobs` at most 20 on chat -- and a count past either is refused with `invalid_value`
naming the bound rather than clamped. On chat, a positive `top_logprobs` also requires
`logprobs: true`: without the switch no alternatives are reported, so the pair is refused with
`invalid_value` on `top_logprobs` rather than accepted with `"logprobs": null`; a zero count is
fine without it. Streaming carries a logprobs object on each delta chunk, and the streamed and
non-streaming lists are equal for the same request, offsets included.

**A row with no distribution reports zero and no alternatives.** A NaN or +Inf logit, or a row
where every logit is -Inf, leaves nothing a probability can be computed from, and JSON cannot
carry a NaN or an infinity in any case: `token_logprobs` is `0` with `top_logprobs` null rather
than a body that fails to encode. A finite logit far enough below the row's maximum reaches the
same place once it is divided by a small temperature, and it is left out of the alternatives the
way a masked one is -- the masked entries, which a constrained reply is mostly made of, are
already skipped for the same reason.

The lists describe the text the response shows and nothing else, on both transports. A stop string
removes the end of the reply and a parsed tool call removes a hole in the middle, and in either case
the entries stop where the text does: `"Hi. <tool_call>{...}</tool_call> Done."` reports entries
joining to `"Hi.  Done."`, not to the whole generated text. Streaming makes this harder than it
sounds, because the tool gate withholds a `<` until it knows whether a call follows. Text held and
then released as prose carries its entry out with it, and text that turned out to be a call carries
none. That is a property with a test (`TestStreamedLogprobsCoverExactlyTheStreamedText`), not an
intention: emitting entries with the token as it arrives reported 8 for 9 tokens on `a < b tail`,
and attaching them unconditionally reported the call's own bytes instead.

A token whose text crosses the stop cut is dropped rather than half-reported, and that rule now
holds on the blocking body as well: converting the content budget to the entries used to count a
straddling entry's full rendered length, so the blocking body kept it while the stream dropped it.
Measured with `stop: "e"` over a spaced reply cut to `"S'XirlEdi tim"`, the blocking body still
listed the trailing `" time"` entry; both transports now report the same list without it.

The prose spans that a parsed tool call leaves behind are byte offsets into the reply's rendered
text, while each logprob entry is measured by its own raw bytes. On a vocabulary that splits a
character across tokens the two scales differ, so `keptTokensInSpans` now maps each span boundary
back to raw bytes (`renderedBytesRaw`, the same walk as `renderedPrefixRawBytes`) before selecting
entries. Reply `"中<tool_call>{\"name\": \"f\"}</tool_call>"` used to report `["", "\uFFFD"]`
(two of the three byte tokens of `"中"`) on the blocking body against the streamed body's
`["", "\uFFFD", "\uFFFD", "\uFFFD"]`; both now report all four entries.

The budget passed to that conversion counts rendered bytes, and a stop cut on a reply containing
an invalid byte has to map back to raw bytes before it measures the entries. Reply `" a\xef b"`
decodes to `"a\uFFFD b"` (six rendered bytes from five raw: the `\xef` token is one byte rendering
as three); with stop `" "` the text cuts to `"a\uFFFD"` (four rendered bytes), but using four as a
raw-byte budget covered the cut `" "` token and reached `"b"` as well, so the blocking body kept
entries for text the response no longer showed. `renderedPrefixRawBytes` walks the raw bytes with
the tokenizer's rendering rules (an invalid run collapses to one U+FFFD) to find the raw boundary,
and both the blocking filter and `best_of`'s `shownTokens` use it.

The closing bytes of `response_format: {"type": "json_object"}` are synthesized rather than
generated and have no logprob entry. They are also not part of the text the list is filtered
against: with `stop: "u"` the generated `"true"` is cut to `"tr"` and closes back to `"true"`, and
the blocking body used to report the stop-cut `"u"` and `"e"` entries beside a reply whose visible
`"ue"` was closure bytes. Both transports now report the entries of `"tr"` only.

With `echo: true` the echoed prompt is not part of the logprob list, and the offsets of the
generated entries start at the prompt's byte length on both transports. The streamed path used to
start them at 0, so the same request reported `[0, 1, 2, ...]` on the stream and
`[16, 17, 18, ...]` in the blocking body for a 16-byte prompt.

A reply whose text is empty reports no entries on either transport: tokens that render no text
(a leading space the decoder trims, or a byte fragment of a character) wait in the streamed path
for the first visible chunk, and are dropped when the reply stays empty. A reply of two space
tokens used to send two `""` entries on the stream while the blocking body reported none. A
reply that does show text keeps those entries, including one whose token renders empty at the
end: `"a@"` generates `[a, ""]` and decodes to `"a"`, and both transports report `["a", ""]`.
When a stop string matches a character split across tokens, the deferred empty entries for its
bytes are dropped with it: with reply `" a中"` and stop `"中"`, both transports report `["", "a"]`
(the streamed path used to flush `"�"` entries for the cut character after the reply ended).

A cut that leaves no rendered entry at all drops the deferred empty entries the same way, because
the blocking body's retained budget is zero and it lists nothing: reply `"  a"` with stop `"a"`
keeps the text `" "`, generated by a token (`" a"`) that straddles the cut, so both transports
report no entries (the streamed path used to send `["", ""]` beside `" "`; `"  a中"` with stop
`"a中"` and `"  a\xef"` with stop `"a"` are the same shape). A cut that keeps a rendered entry --
`"\xefA"` with stop `"A"` keeps `"\uFFFD"` -- keeps the deferred entries as well (`["", "\uFFFD"]`
on both transports).

Deferred empty entries ride in the chunk that carries the surrounding text, merged at their token
offsets, so the streamed list keeps the blocking order: with reply `"a\xefb"` and stop `"abc"`,
the streamed entries used to be `["\uFFFD", "a", "b"]` (offsets `[1, 0, 1]`) while the blocking
body reported `["a", "\uFFFD", "b"]` at `[0, 1, 4]`; both now match.

The offset the chunk starts at comes from its first entry, which for a chunk carrying only
deferred entries is the deferred entry's own token offset: reply `"a\xef"` without a stop reports
the `"\uFFFD"` entry at offset 1 in the blocking body, and the streamed chunk now starts there
too (it used to report 0, the caller's offset for the flushed tail). The same applied to `" a\xef"`
with an unmatched stop (`[0, 0, 0]` against the blocking `[0, 0, 1]`).

A stop match inside one decoder emission releases less text than the deferred entries merged into
that chunk describe. Reply `"\xef中b中\xef"` with stops `["中","A"]` stops on the token that emits
`"\uFFFD中b"`: the release is only `"\uFFFD"`, while the merged deferred entries cover all five
bytes of the emission (`["", "\uFFFD", "\uFFFD", "\uFFFD", "\uFFFD"]` at offsets `[0,0,3,6,9]`)
and the blocking body cuts at the visible text (`["", "\uFFFD"]` at `[0,0]`). The excess entries
now wait in the deferred list for the chunk that carries their text, so the chunk's entries fit
its text exactly.

A token whose text waits in the stop gate until the decoder's flushed tail also keeps its entry.
With reply `" a\xef"` and stop `["a中"]`, the `" a"` entry is held while the stop could still
begin with it; the tail `"a\uFFFD"` matches nothing and is released, and the held entries wholly
inside that released text go out with it. The streamed list used to skip the `"a"` entry
(`["", "\uFFFD"]` against the blocking body's `["", "a", "\uFFFD"]`).

The number of leading spaces `describeTokens` removes is counted from the leading spaces
themselves, not from `len(pieces) - len(content)`. The latter broke whenever a piece was not valid
UTF-8 on its own: an invalid byte renders as a three-byte `U+FFFD`, so the content can be longer
than the raw piece bytes and the difference clamped to zero even though the decoder had trimmed a
space. Measured on the byte-token fixture's `"ï"` (ids `[space, 0xef]`): the entries described
`" �"` against a content of `"�"`; now they join to the content.

**Read `bytes`, not `token`, on a vocabulary that splits characters.** A byte-level vocabulary
spells one character as several single-byte tokens, and an entry is built from its own token's
bytes: each of `"中文"`'s six bytes is a token, and each entry's `token` is one replacement
character rather than the character those bytes form. Every generated token still gets its entry,
and every entry's `bytes` is exactly right -- concatenating them reproduces the content. That split
is deliberate: the schema has a `bytes` field because a token's text is not always valid UTF-8 on
its own, and `token` is the best effort beside it. ASCII replies never hit it, which is why every
logprob test in this repository passed until one used a non-ASCII reply. What an entry's `token`
should say for a fragment of a character is still open -- the content is the decoder's rendering of
the whole run, and no per-token text reproduces it from one token alone.

**It does affect something a reader can act on: `text_offset` on completions.** The offsets are
summed from the rendered `token` lengths, so on a byte-level vocabulary they walk past the end of
the text the caller has. Measured: `"中"` is three bytes in three tokens, each rendering as a
three-byte U+FFFD, and the highest `offset + len(token)` is 9 -- six bytes past the reply. `"中文"`
overshoots by twelve. A client that indexes `choices[0].text` with `text_offset` therefore reads
outside it, and one that joins `tokens` to recover the text gets `"���"` where the content is `"中"`.

How far this reaches in practice was measured on 2026-11-28 against a real checkpoint, not the
fixture: Qwen2.5-0.5B-Instruct answered 北京，位于华北平原的中心，是全国的政治、 with the tokens
joining to the text exactly and the highest `offset + len(token)` landing at 60, the text's own
byte count. Three more replies -- an emoji prompt, a bare `é`, and a mixed 中文English one -- all
came out with zero overshoot. Every token in that vocabulary is a complete UTF-8 sequence, so the
sum of the rendered lengths is the text's length and the defect does not arise.

Two more checkpoints say the same thing, and they matter because they are different tokenizer
implementations rather than more of the same one: Gemma 3 270M and Gemma 2 2B, both SentencePiece
against Qwen2's byte-level BPE. Twelve prompts across the three -- Chinese, Japanese, an emoji, a
bare accented letter, mixed scripts -- all came out at zero overshoot with the tokens joining to
the text. Four concurrent requests and one streamed reply did too, which covers the paths the
blocking measurement alone would not: the streamed delta text and its per-chunk logprobs joined to
the same string the client received.

So the overshoot needs a vocabulary whose pieces are bytes rather than characters, which is what
`internal/gguftest`'s synthetic one is. That is a real input -- llama.cpp's `tokenizer.ggml.model`
allows it and the fixture exists to exercise it -- but it is not what a Qwen2 or a Llama file does,
and the four prompts above are the evidence for saying so rather than an assumption.

This paragraph used to end by saying the question was cosmetic "because the bytes are
authoritative". The bytes are right and that is still true; the offsets are a separate field, and
they are wrong. The fix is not obvious and has not been made. Writing this out is worth it because
the obvious attempt fails, and the reasons are measurements rather than guesses:

1. Rendering each entry from a `StreamDecoder` does make `tokens` join to the content exactly --
   measured on `" Hi"`, `"Hi"`, `"  Hi"`, `"a中"`, `"a中b"` and `"é"` -- because the decoder holds
   back the bytes of a character it has not finished and releases them on the token that completes
   it.
2. A `max_tokens` bound can cut a character mid-way, and `Token` then emits nothing for the
   surviving bytes. `Flush` is what covers it: called at the end of the run it renders the tail as
   the same `"�"` that `Decode` does. Measured on the first two of `"中"`'s three byte tokens:
   `Token` alone gives `""` and `Token` + `Flush` gives `"�"`, matching `Decode`. So this one is a
   thing to remember rather than a blocker -- the entries have to be built with the flush, and
   `Seq()` + `Flush()` plus the leading-space trim then reconstructs the content on all fourteen
   inputs tried, including `" Hi"`, `"   Hi"`, `"a中"`, `"中文"`, `"é"`, `"🎉"` and `""`.
3. `text_offset` cannot simply switch to raw byte lengths either: the parallel array is read as
   "where this token's text starts", and a reader lining the offsets up against the tokens beside
   them expects them to advance by those tokens' lengths. Both units are self-consistent and they
   disagree, so the field's unit has to be chosen before the code moves.

Three attempts during the investigation, all reverted, mark the edges of the problem:

- Trimming `raw` and `text` by one shared count broke
  `TestTheBytesOfTheEntriesConcatenateToTheContent`. The two runs differ: against a content of
  `"中"` the decoder's text totals 3 bytes and the tokens' own bytes total 4, because a space is
  its own token twice in the raw run. Each run needs its own count, and after giving them one the
  bytes test passes again on all fourteen inputs.
- Changing the blocking path alone turns `TestStreamingLogprobsMatchBlocking` red, as it should:
  the two transports are compared against each other for the same request.
- Changing both then fails on one shape only, `stop: ["A"]` against the reply `"\xefA"`. The
  decoder emits `"�A"` as one token's text, the stop gate releases only `"�"` from it and marks the
  match, and the entry for that token describes `"�A"`. The blocking path reports the whole
  `"�A"` there too -- `keptTokens` measures the budget in raw bytes and keeps the straddling
  token -- so at that point both transports agree with each other and disagree with the body.
  Deciding what a straddling token's entry should say is the same question as before, one level
  down.

Whoever picks this up should decide the unit for both fields first, then move the blocking and
streamed paths together, and expect the stop-straddle case to be the last one standing.

**The recipe was tried once more on 2026-11-29 and the first half of it works.** Rendering the
blocking path's entries from `Seq` / `Token` per id plus one `Flush`, with the leading space taken
off the first entry that has text, drops the worst overshoot from 8 bytes to 0 on the fixture --
found by sweeping seven prompts across twelve seeds and taking the maximum of
`max(offset + len(token)) - len(text)`. Before the change that sweep reported 8, on a reply of
`",\ufffd"` whose four bytes described twelve.

What it does not do is leave the suite green, and the failures are the ones this section already
predicted. Two remained after the trim:

- `TestStreamingLogprobsMatchBlocking` -- the two transports are compared against each other, so
  changing the blocking path alone turns it red. That is the test doing its job.
- `TestStreamedToolCallsSurviveRandomChunkings` -- the streamed path builds its entries from
  `describeStreamedToken` with the text the decoder already produced, so the two now disagree
  about a token whose text spans a character boundary.

So the blocking half is not the vague part any more: the exact change is known and measured. The
work left is moving the streamed path onto the same rendering, and then the stop-straddle case.
That is one change across both transports, not two, which is why it was not landed here as a
half-fix that leaves a red test behind.

**Tried a second time on 2026-11-29, and a third obstacle is now known.** The blocking path was
moved onto a shared `renderTokenTexts(dec, ids, content)` helper -- `Seq`, one `Token` per id, one
`Flush`, leading space off the first non-empty entry -- and on its own that is correct: the
overshoot is 0, `TestTheBytesOfTheEntriesConcatenateToTheContent` passes, and the chat leading-space
tests pass.

What does not follow is that redirecting `describeStreamedToken` to the same helper aligns them.
Pointing it at the chunk text the stream decoder produced made every streamed entry empty for the
same request where the blocking path had content, and the mismatch survived. The reason is that the
two paths do not consume the same sequence: the streamed one calls `dec.Token(id)` as ids arrive and
hands `describeStreamedToken` the chunk's text, while the blocking one replays the whole id list
through a fresh decoder. Making them agree means giving the streamed path the same whole-sequence
view, which is a change to how that loop holds entries back (the `held` slice) rather than a change
of renderer.

That is the piece to start from: the renderer is settled, the offset unit is settled, and the
remaining question is where the streamed path can see the whole sequence. Reverted again; the suite
is green at this commit.

**A fourth attempt got one layer further and then hit a different wall.** Giving the streaming loop
a `streamIDs` slice and re-rendering the whole prefix per token does give the streamed entries the
same shape as the blocking ones -- they stop being empty -- and the blocking path stays correct
once `raw` is put back to the token's own bytes rather than the rendered text. Setting `raw` to the
rendered text collapses the conversion `renderedCovering` exists to do: the budget is spent on the
first entry, and an untruncated reply comes back with one entry and every offset 0. That is worth
knowing on its own; the helper now says so.

What it did not fix is the entry lists agreeing. The streamed list came back with 9 entries where
the blocking one had 7, each carrying a replacement character, because calling `renderTokenTexts`
on a prefix applies its trailing `Flush` to whatever the prefix's last token is -- so a token that
only continues a character gets flushed as `U+FFFD`, and the next iteration's replay does it again
under a different last token. A prefix renderer needs the flush to belong to the *end of the
sequence*, not to the end of the prefix.

So the next attempt should not reuse `renderTokenTexts` for prefixes. Either the streamed loop
buffers ids until the reply ends -- which is the `held` slice this section already points at -- or
the renderer grows a variant that takes a `final bool` and only flushes on the last call.

Reverted a third time; the suite is green at this commit.

**The fifth attempt found the actual conflict, and it is not a rendering problem at all.** A
no-flush prefix renderer does work as a prefix renderer: rendering `[A]`, then `[A B]`, then
`[A B C]` gives byte tokens `["", "", "中"]` -- the character lands on the token that completes it,
and the first two stay empty. That part is settled and reusable.

What it exposes is that the two transports attribute text to tokens on different schedules, and
they have to. Rendering the whole sequence, as the blocking path does, flushes once at the end and
therefore parks the entire tail on the *last* token: a six-id reply came back as
`["" "" "" "" "" "�M\x00�M\x00"]`. That is correct for a body that arrives all at once. The
streamed path cannot do it, because when token k arrives nothing knows whether it is the last one
-- that is the whole point of streaming -- so it has to attribute text as it goes, which is what
`["" "" "中"]` does.

So `TestStreamingLogprobsMatchBlocking` is asking the two paths to produce identical per-token
attributions, and per-token attribution is a function of where you know the sequence ends. Either
the streamed path withholds logprob entries until the reply completes (which changes what streaming
means for this field), or the test's equality has to be relaxed to what a client can actually rely
on -- that the entries concatenate to the text, and that the offsets index it. Those are different
products, and picking one is a decision about the API rather than about the renderer.

Nothing landed. The four attempts above and this one are kept because each ruled out a shape that
looked right, and the last one says where the choice actually is.

Two attempts after this was written went into the two obstacles above and came back out, and
between them they pinned down the recipe the blocking path needs, which was the part still vague:

- `Seq` / `Token` per id, then one `Flush` at the end, concatenates to `DecodeCompletion` exactly.
  Measured over four sequences on the fixture: a clean ASCII run, a three-token `"中"` that
  releases everything on its last entry, a tail cut after two of its bytes, and a lone leader byte.
  All four matched. This is the "remembered rather than a blocker" item from point 2 above,
  confirmed on the blocking path rather than assumed.
- One leading space comes off the first entry **that has text**, not entry zero. The decoder
  buffers, so the token that starts a reply can render to `""` while its space arrives with the
  next one. Trimming by a byte count measured over `raw` instead of removing one `" "` prefix took
  the opening quote off a reply of `"quoted with a space`; `strings.TrimLeft` took the space out of
  the middle of the same reply.
- With that, the blocking path alone passes every test except `TestStreamingLogprobsMatchBlocking`,
  which is the obstacle 2 case and needs the streamed path moved in the same commit.

The streamed path is the harder half and the reason this is still open: changing `advance` there
from the described entry's length to the decoder's length makes `stop: ["A"]` against `"\xefA"`
report entries joining to `""` where the client received `"�"`. That is obstacle 3 arriving from the
other side, and it is where the next attempt should start.

What a reader can rely on today: `bytes` concatenates to the content exactly, the offsets are
monotonic and match the lengths of the tokens beside them, and on an ASCII reply all of these
agree. On a reply containing characters that split across tokens, `token` and `text_offset` describe
a longer string than the reply is.

One consequence of those shapes is worth knowing before reading `top_logprobs` on completions. Its
alternatives are a JSON object keyed by token text, so two alternatives that render to the same
string become one entry -- and the count that comes back can be shorter than the count that was
asked for. It is not a rare vocabulary defect: a token whose bytes are not valid UTF-8 on its own
renders as U+FFFD, and a byte-level vocabulary has one per continuation byte. Measured,
Qwen3-0.6B has 1138 token ids that render as a single U+FFFD and stories15M has 129. Measured on a
small fixture with 128 such ids: a request asking for 5 alternatives came back with 4 keys. The
chosen token's own probability is reported separately in `token_logprobs` and is unaffected.

**Which entry survives the collapse is the one that was most likely.** The alternatives arrive in
descending probability, so the first occurrence of a text wins and the later ones are dropped before
encoding. That is not what the first version did: it wrote every alternative into the object and let
the client's JSON parser pick, and a parser keeps the *last* duplicate key -- so the value a client
read back was the least likely of the clashing tokens. Measured: `{"\uFFFD":-0.1,"\uFFFD":-2.5,
"ok":-3}` parsed to `-2.5`, reporting a candidate 2.4 nats less likely than the one it displaced,
with two of the values out of descending order as a result. Dropping the losers server-side fixes
both symptoms and leaves a response with no repeated key to reconcile. The count is still short by
the number of clashes; what changed is which entry is missing.

Chat's shape does not share this: its alternatives are a list of objects each carrying `bytes`, so
nothing collapses and the requested count always comes back. A caller that needs the full list on a
byte-level vocabulary, or needs to tell two same-rendering tokens apart, should read chat's
`top_logprobs` instead.

The probabilities come from a log-softmax over the whole vocabulary at the request's
temperature, not from the truncated set a `top_k` or `top_p` setting leaves. That distinction
matters: describing the truncated set would report a logprob of 0 whenever `top_k` is 1, which
says "the model was certain" about a position where the request merely narrowed the choice. A
greedy request (`temperature: 0`) reports the distribution at temperature 1, since there is no
divisor to apply.

`best_of` on completions generates that many candidates and returns the best. "Best" is the
highest mean log probability per token -- the mean rather than the sum, because every term is
negative and a sum always prefers the shortest completion.

"Per token" means per token the response reports, which after a `stop` string is not the same as per
token the candidate generated. A candidate that runs past its stop string has those tokens cut from
the response, and scoring them would let it win on text the caller cannot see. That is not
hypothetical: with `stop: "."` and temperature 2, the returned choices came back in an order that
rose and fell, because the candidate that had generated thirty tokens past its stop was ranked on all
of them. `shownTokens` in `internal/server/bestof.go` is the code that draws this line, and it is the
place to look when a ranking looks wrong. With `n`, `best_of` is the candidate
count and `n` is how many to return, in ranked order with `index` counting from 0; a `best_of`
that is not greater than `n` is refused rather than ignored, since it asks for no selection at
all. `stream: true` is refused for the same reason OpenAI documents: the candidates can only be
compared once they have finished, so there is nothing to stream until the choice is made. The
`usage` figures count every candidate generated, not only the returned ones, because the work
was done either way and OpenAI's own description warns that `best_of` consumes quota.

`suffix` on completions turns the request into an insertion: `prompt` is the text before the
insertion point and `suffix` the text after, and the reply is what belongs between them. That
needs a checkpoint trained for it, so the server looks for the marker names a family uses --
`<|fim_prefix|>` / `<|fim_suffix|>` / `<|fim_middle|>` for Qwen and CodeGemma, the same names
without the pipes for StarCoder, `<PRE>` / `<SUF>` / `<MID>` for CodeLlama, and the SentencePiece
spelling of the first set with the word-boundary space (`\u2581<fim_prefix>` and its two
siblings), which is how a vocabulary that encodes a leading space as a separate marker writes
them -- and refuses with
`unsupported_parameter` if the served model declares none of them, naming the sets it looked for
so an operator can see what the checkpoint would have needed. Generating from the prefix alone
would be worse than the refusal: it is a plausible continuation that silently ignores half of what
the caller sent.

The assembled prompt matches llama.cpp token for token on a real code model. Measured on
Qwen2.5-Coder-0.5B whose prefix ends in an indented `return` and whose suffix opens two new function
definitions, both produce the same eighteen ids, the markers coming through as single special tokens
rather than as text. That distinction is worth stating because the same check written without llama.cpp's special-
token flag agrees with the wrong answer: it splits `<|fim_prefix|>` into nine ordinary pieces and
still produces a plausible-looking list, so a comparison that skipped the flag would pass while
testing the tokenizer rather than the markers.

What the model does with a correct prompt is its own business. The same file answered that prefix and
suffix with `return a * b` -- multiplication inside `add` -- and then carried on writing further
functions, and llama.cpp produces the identical text from the identical prompt. A 0.5B AWQ
quantization is not a code model to judge an implementation by; the markers are checked here, the
completions are not.

Declaring the markers is necessary but not sufficient. A vocabulary comes from the tokenizer a
checkpoint was converted with, so an instruct model can carry a code model's markers without
having been trained to use them -- measured on Qwen2.5-0.5B-Instruct, which declares all three,
answers an assembled fill-in-the-middle prompt by repeating the suffix rather than filling it.
Nothing in a GGUF file distinguishes the two cases, so the server trusts what the file says.

The insertion ends at the marker the model emits to close it, and which one that is belongs to
the checkpoint: the three framing markers join the stop set, and so does any dedicated closing
marker the vocabulary declares -- `<|fim_pad|>` and `<|endoftext|>` for Qwen, `<fim_pad>` for
StarCoder, `<EOT>` for CodeLlama. Leaving those out is not a detail: measured on
Qwen2.5-Coder-0.5B with only the framing markers, a prefix ending in an indented `return` with
a one-newline suffix produced `x * x` and then carried on writing a whole `main()` function,
because nothing told it the insertion was over. With the closing markers in the list the same
request stops at the end of the expression. A checkpoint that emits neither will run to
`max_tokens`, so `stop` is still worth setting on an unfamiliar model. `suffix` with an empty string is not an insertion and is served normally, and `suffix` with
`echo` is refused: with an insertion the prompt is only the text before the insertion point, so
echo would return part of what was sent.

A token whose bytes are not valid UTF-8 on their own -- one half of a character, in a byte-level
vocabulary -- is described by its bytes, which is why chat's schema has that field: `bytes` is
authoritative and `token` is its rendering. Concatenating `bytes` over the entries reconstructs
the message content exactly.

`max_completion_tokens` is honoured on both: it is OpenAI's newer name for the same limit, and
`max_tokens` is deprecated in favour of it, so a migrated client sends only the newer one. Sending
both is refused with `invalid_value` naming both fields and both numbers, because they are
alternatives rather than a pair and the two values can disagree; picking one silently would
answer with a budget the caller may not have meant.

A budget of zero is honoured, not read as "unset": the response is empty with `finish_reason`
`"length"`, which is what a caller who computed a budget of zero asked for. Omitting the field is
what takes the server's default. The two used to be the same thing -- the field decoded to a plain
integer, so an explicit zero silently became the default length, and a request for nothing came back
with a full paragraph. The types distinguish them now.

OpenAI defines the field on chat only -- the official SDK's completions parameters do not include
it, so no SDK client sends it there. This server honours it on completions as a deliberate
superset: treating it as an unknown member and ignoring it, which is the rule for unknown fields,
would generate the default length for a caller who reached for a limit, and nothing in the
response would say so.

`echo: true` on completions returns the prompt ahead of the generated text rather than refusing
it. It is refused together with `response_format: {"type": "json_object"}`, because the two describe
a reply that cannot exist: the constraint applies to the generated part only, so the reply would be
the prompt followed by a JSON document -- measured `"prompt textnull"` -- and no closing bytes repair
a prefix outside the document. Either field alone works; the message names both.

Two things about `echo` are worth knowing. The stop list applies to the generated part only, so a
stop string that appears in the prompt does not truncate the prompt; the echoed text is exactly
what the caller sent. And the echoed prompt is not counted in `completion_tokens` -- it is already
in `prompt_tokens`, and counting it twice would bill the same text once per field. That last point
is this server's choice rather than a documented rule: the schema does not say, and the reading
that keeps `prompt_tokens + completion_tokens` equal to the tokens actually processed is the one
taken. Streaming sends the prompt as a delta before any generated token, once per choice.

`n` is not on either list: the server generates the choices it asks for. Every choice is a
separate sequence in the same batch, so `n: 3` costs one round per token rather than three
requests, and the body carries `choices[0..n-1]` with `index` set to the position. `usage`
counts `completion_tokens` across all of them and `prompt_tokens` once, which is what the
figures describe: the prompt was prefilled once per sequence but is the same text. With a
`seed`, choice *i* is seeded with *seed + i*, so the same request returns the same set in the
same order.

**The choices differ from each other only when sampling is on.** Greedy decoding is
deterministic by definition, so at the default `temperature: 0` every choice takes the same
argmax and `n` copies of one completion come back -- measured, `n: 4` at the default returned the
same six tokens four times, identically across three requests. That is not a bug in the seed
handling: the per-choice seeds are distinct, but a greedy sampler never reads one. Set
`temperature` above zero for `n > 1` to mean anything, and note the same applies to `best_of`,
whose candidates are only distinguishable once sampling is on -- measured, `best_of: 4, n: 2` at
`temperature: 0` returned two identical choices, and at `temperature: 0.9` two different ones.

One limit remains on `n`, and it is reported rather than silent: it must be at most 8, since
each choice holds its own KV blocks and they are all in flight at once. The refusal names the
bound, so a caller learns what would have been accepted.

`temperature` has a floor but no OpenAI-style ceiling: a negative value is refused with
`invalid_value`, while `3`, `5` and `100` are all accepted. OpenAI documents 0-2, so a request
above 2 that works here would be refused there. The asymmetry is deliberate and matches the CLI,
whose `--temp` has the same floor and the same treatment -- refusing 2.5 would make the two
disagree about a request that the sampler handles fine. Measured at the extremes rather than
assumed: the fixture answered `seed: 7, max_tokens: 6` with four different texts at temperatures
0, 2, 5 and 100, so a large value flattens the distribution without producing a NaN or an error.

There is one hard limit where the value stops being a temperature the sampler can hold: it is
stored as a float32, so a value too large for that type (the largest finite float32 is
`3.4028235e+38`) is refused with `invalid_value` rather than narrowing to `+Inf`, which the
sampler would treat as unusable and answer greedily. The CLI's `--temp` and the server's
`Temperature` default enforce the same bound; the refusal names the field and both numbers.

`stream: true` works with `n > 1` too. The chunks are interleaved as the choices advance, and
every chunk's `index` says which choice its delta belongs to, so a client accumulates per index
and gets `n` texts. Each choice gets its own finish chunk carrying its `finish_reason`, because
`[DONE]` arrives once for the whole stream and is not a per-choice signal. With
`stream_options.include_usage`, the usage chunk totals every choice the same way the
non-streaming body does. Measured through the OpenAI Python SDK with `n=2, max_tokens=6`: two
interleaved texts, two `finish_reason: "length"` chunks, one `[DONE]`, and
`completion_tokens: 12`, `prompt_tokens: 4`.

The refusal turns on the **value**, not on the field being present. A field sent with the value
the response already carries asks for nothing this server would not have done anyway, so it is
served: `suffix: ""` answers 200, and `logprobs: false` asks for no log probabilities, which is
what the response does. That matters because the official SDKs serialise a keyword argument the
caller passed even when it equals the API default, so `completions.create(suffix="")` puts
`"suffix": ""` on the wire. Refusing on presence told such a caller about a request it serves
correctly; measured through the OpenAI Python SDK, four such calls went from 400 to 200.

Most of what used to illustrate this rule is now implemented rather than refused -- `n`,
`logprobs`, `top_logprobs`, `echo`, `max_completion_tokens`, `best_of` and `suffix` all work,
and each left this list when it did. Chat's `echo` is the one field still refused.

A stop string can also match the bytes the stream decoder was still holding at the end of the
budget: when a stop is U+FFFD and the reply ends on an incomplete character, the blocked body
cuts before it and reports `stop`, and the streamed response now does the same instead of sending
the flushed tail and reporting `length`.

`suffix` is not refused as a field; it is refused for the checkpoints that cannot use it. A
model declaring none of the known fill-in-the-middle markers answers 400 naming the sets that
were looked for, because generating from the prefix alone would drop half of what the caller
sent. On a code-tuned checkpoint the same request is served -- see
[the insertion rules](#serve-a-gguf-model) above.

A value the API does not define is reported as malformed rather than unimplemented: `n: -1` is
400 `invalid_value` naming the number, not `unsupported_parameter` describing `n: 3`. The two ask
different things of the caller. A negative count has to change whatever the server supports,
while an unimplemented field has to be dropped, and saying the wrong one sends them to edit the
wrong part of the request.

`stream_options.include_usage` is honoured: it is the only way a streaming caller learns what it
spent. The extra chunk carries the counts before `[DONE]` and matches the non-streaming body.

[`internal/server/doc.go`](../internal/server/doc.go) is the reference for the full contract -- the
complete code list, the field-by-field rules, and the stop-string semantics. Two things about the
chat endpoint are worth knowing before pointing a client at it:

- **The chat template is the model's own, when it can be evaluated.** GGUF stores a
  checkpoint's format as a Jinja2 string under `tokenizer.chat_template`, and
  `internal/chat` evaluates a subset of it: `if`/`elif`/`else`, `for` with the `loop`
  variables, `set` scoped the way Jinja2 scopes it (a `for` body is a frame, an `if` body is
  not), `set ns.field` through a `namespace(...)`, `+` (which adds two integers and joins
  anything else), `-`, `%`, comparisons including the ordering ones, slices of a sequence or a
  string in every form Python writes (`[:n]`, `[n:]`, `[a:b]`, and a step: `[::-1]`, `[::2]`,
  `[a:b:c]`), the `is` tests `defined`, `none`, `mapping`, `iterable`, `string`,
  `true` and `false`, the string methods `strip`, `lstrip`, `rstrip`, `split` (with Python's
  character-set argument rule, not a substring), `startswith` and `endswith`, and the `trim`,
  `tojson`, `length`, `first`, `last`, `list`, `string` and `selectattr` filters. That covers the
  published templates for Qwen2.5, Llama 3.1 and Qwen3 exactly, and each is checked against its
  real source: `scripts/jinja_diff.py --template-file <checkpoint.gguf>` reads
  `tokenizer.chat_template` out of the file and renders it through this package and through
  real Jinja2. Measured on Llama 3.2 1B (a 3827-character template that branches on tools, a
  date and a system message), Qwen2.5 0.5B (2507), a converted Qwen2.5 (2509), TinyLlama
  (410) and Qwen3 0.6B (4905): 18 conversation shapes each, every one rendering identically.

  `selectattr` was added for Mistral rather than for the three families above: `mistralai/Mistral-7B-Instruct-v0.3`
  and `Mistral-Nemo-Instruct-2407` both open with
  `messages|selectattr("role", "equalto", "user")|list`, and before it existed those templates did
  not parse at all -- not render badly, refuse. Both render now, which took three more constructs
  that Mistral-Nemo uses together in one header:
  `{% for key, val in tool.items() if key != "return" %}`. The two-name header unpacks a mapping's
  items, `.items()` yields one pair per key in sorted order, and a loop-level `if` filters the
  items before the body sees them. Only this repository needs the sorted order -- Python's dicts
  iterate in insertion order, and any fixed order renders the same prompt.

  One visible difference remains on that template and it is by design: a tool's `parameters`
  reaches the renderer as JSON text and is printed verbatim, so `val is string` is true for it and
  Nemo quotes the schema where Jinja2, having parsed it into a dict, emits it as an object. Keeping
  the text is deliberate -- re-encoding would sort the keys, and `internal/server/tools.go` says why
  the signature the model reads has to be the one the caller sent.

  Qwen3 0.6B's template is what drove the subset's last expansion. It needs `namespace(...)`
  to carry `last_query_index` out of a for body, the string methods to strip a `thinking`
  reasoning block, `[:n]` on a string, the ordering comparisons, and `is true` / `is false`.
  The checkpoint that ships today also writes `messages[::-1]` and guards its tool-response
  branch with `startswith`/`endswith`; without the slice step and those two predicates the
  whole template was refused, and every conversation with that file used the neutral
  transcript while the per-construct tests passed. That asset is now in
  `internal/chat/testdata` and rendered by a test, so this cannot go unnoticed again.
  DeepSeek-R1's template is there too, and it needed one more thing: `is not defined`, which
  it reads to ask whether a tool call carries an id.

  Not every published template is in that set, and the gaps are deliberate rather than
  pending. Qwen3.5-0.8B's template is a multimodal one: its `{% macro render_content %}` wraps
  an image branch and a video branch that together run 22 of the file's 154 lines, and the
  macro takes a default argument (`is_system_content=false`) and concatenates with `~`. This
  server refuses image content by design (`unsupported_parameter` on `image_url`), so
  implementing that machinery would extend the expression language for a feature the engine
  does not have. A file with that template falls back to the neutral transcript, and the banner
  names `macro` and its offset. The rule for adding to the subset is the one that produced it:
  a construct is added when a checkpoint that this engine can actually serve needs it.
  Before those it fell back to the neutral transcript, and a two-turn probe answered "What is
  my name?" correctly and then went on inventing further turns. After them `serve` reports
  `chat:       model template`, and a request declaring `tools` comes back with
  `finish_reason: "tool_calls"`.
  A template using syntax outside the subset is reported at parse time; one calling a
  function this package does not implement fails at render time instead, because the parser
  accepts any call. Either way the server falls back to a neutral `Role: content`
  transcript. The fallback matters: a half-rendered template would produce a prompt that
  looks plausible and is wrong, while a neutral transcript is merely less good than the
  model's own format. Two kinds of request are refused instead: one declaring `tools`
  (`unsupported_parameter` on `tools`) and one declaring `chat_template_kwargs`
  (`unsupported_parameter` on `chat_template_kwargs`). A neutral transcript carries neither
  the tool signatures nor the template variables, so a render failure on such a request is a
  400 naming the template's reason instead of a fallback that would answer as though the
  caller had sent neither.

  Both kinds are named in the startup banner, which probes the template with one throwaway
  conversation before choosing its line: `serve` prints
  `chat:       neutral transcript (reason)` -- seven spaces, aligning with the other banner
  lines -- and `chat` prints its own wording. Measured with a template of
  `{{ messages[99].content }}`, the banner reads
  `chat:       neutral transcript (render: chat: index 99 outside a sequence of 1)` rather
  than claiming the model's template is in use. The reason reads `render:` first because
  `internal/chat` wraps the evaluator's error, which is already prefixed `chat:`, so the
  nesting is the package boundary rather than a typo.

  A template's own variables are a third case, and they are honoured: `chat_template_kwargs` is
  the vLLM-spelled member that sets them, so a field like Qwen3's `enable_thinking` reaches the
  template. Values are the ones JSON carries -- booleans, numbers, strings, null, and lists or
  objects of those -- and they render as Jinja2 would render what `json.loads` gives it, so an
  integer prints `3` and a fraction `2.5` rather than every number printing as a float. A `null`
  value is bound as `none`: `is none` is true, the value is false in a condition, and `tojson`
  emits `null` (printing it produces no text, the documented divergence from Jinja2's `None`).

  Four cases are refused with a 400 naming `chat_template_kwargs` and the variable, because each
  would otherwise produce a prompt that ignored what the caller sent:

    - a model whose template this project cannot evaluate, where no variable can reach anything;
    - a name the template never reads;
    - a name the renderer binds itself: `messages`, `bos_token`, `eos_token`,
      `add_generation_prompt`, `tools` -- and any value that cannot be rendered as a template
      variable, such as a struct or a value nested past the renderer's depth bound. These two
      are checked before the template renders: left to the render, its error would be swallowed
      by the neutral-transcript fallback and the request answered 200 with the variable ignored.
    - a render failure caused by the template's own use of the variable (a modulo by zero,
      for instance). A neutral transcript would drop the variable, so the failure is a 400
      carrying the template's reason; the same template still serves requests without variables.

  This is the opposite of how an unknown member is treated, and the distinction is the one the
  rest of this page draws: an unknown member asks for nothing the server claims to provide, while
  a variable this model cannot act on is a request whose effect the caller will look for in the
  reply and not find. The refusal names the variable, so a client learns which one to drop. A
  request that also sends `tools` still reports the variable refusal on `chat_template_kwargs`
  when the model has a usable template; `tools` is named only when the model cannot take tools at
  all.

  A template that survives the probe and then fails on a real conversation still exists, and
  only `serve` can see it, so it reports one `WARN` record on the first such conversation,
  carrying the same reason. It is logged once rather than per request, since such a template
  fails every time, and it is suppressed when the banner already named the fallback -- the
  caller sets that flag, because only the caller knows what it printed. Earlier conversations
  that rendered fine do not consume that one warning.

  The render-time reason describes the most recent render, not the first failure: a later
  conversation that the template renders clears it, so `UsesModelTemplate`/`FallbackReason`
  and the REPL's note refer to the latest turn rather than to an error that has stopped
  happening; the REPL announces a later failure again after a successful turn. The one
  exception is a request refused for its declared `tools` or `chat_template_kwargs`, which
  records nothing because no fallback happened. Concurrent requests share the renderer, so a
  check right after a render may describe another request that finished last.
  If you would rather control the prompt, send it to `/v1/completions`, which passes
  text through verbatim.

- **`stop` is matched on decoded text, but only a single-token string stops generation
  early.** A four-token string like `"中国的首都"` truncates correctly and still runs to its
  budget unread; `"\n"` encodes to one token and halts the sequence itself.

  The truncation is exact across token boundaries, in streaming and not, and for text that is not
  ASCII. Measured on Gemma 3 270M with a prompt whose reply continued `首都，也是世界最古老的城市之一。`:
  `stop: ["世界最古老"]` returned `首都，也是` and `stop: ["城市"]` returned `首都，也是世界最古老的`, both with
  `finish_reason: "stop"` and both valid UTF-8 -- the cut lands on a character boundary even when the
  stop string straddles two tokens, because the cut is applied to decoded text rather than to a
  byte offset into a token buffer. The prompt is never searched: `stop: ["colors"]` against a prompt
  containing "colors" answered normally. Streaming agrees with the non-streaming body for the same
  requests, including a stop string that spans two chunks.

- **`stop` takes any number of strings, not OpenAI's four.** The documented limit there is
  `maxItems: 4`; this server accepts a hundred and honours all of them -- measured, a request
  whose only match was in the fifth slot stopped at it. A client that enforces four is not
  wrong, it is just stricter than it needs to be, and nothing here rejects a longer list.
  Matching costs nothing measurable: 1000 stop strings measured the same 0.26 s as none, because
  the cut runs on the decoded text after generation rather than per token. The list's elements
  must be strings: a non-string element (JSON `null` included, which would otherwise decode to an
  empty stop string and be silently skipped) is `invalid_type` naming `stop` and the element
  index (`stop element 1 must be a string, but it is number`). `stop: null` still means no stop
  list, and an empty string entry is accepted and ignored.

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Explain continuous batching."}],
    "stream": true
  }'
```

`model` is left out on purpose, and it has to be: a server serves exactly one checkpoint and refuses
any other name with `model_not_found` naming the one it does serve. An absent field means "the only
one there is", which is what a single-model server should do with a request that does not name it.
This example used to send `"model": "local"`, which was a name no server had -- copying it produced
a 404 that said so, from a command written to be copied.

The comparison is `==` on the string, so a name differing in case or with a trailing space is a
different name and gets the same 404. Measured 2026-12-03 against a server serving
`Qwen2.5-0.5B-Instruct`: that exact string answers 200, and `qwen2.5-0.5b-instruct`,
`QWEN2.5-0.5B-INSTRUCT` and `Qwen2.5-0.5B-Instruct` each answer 404 naming the served model. Worth
knowing because a client that normalises case before sending will not reach this server, and the
404 names the right spelling rather than saying the case was wrong.

## Embeddings

`/v1/embeddings` answers a POST with one vector per input. The vector is the model's own
last-layer residual, pooled over every prompt position and normalised twice -- RMSNorm through the
model's output norm, then L2 -- so every vector has unit length and two of them compare by cosine
similarity.

```bash
curl http://localhost:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": ["first document", "second document"]}'
```

`input` is a string, a list of strings, or a list of token-id arrays (the single-array form is
accepted too). A list may not mix the two kinds: the schema allows either, and an entry-by-entry
mix has no defined meaning, so it is refused by index rather than guessed at. An input that is
not any of those shapes is `invalid_type` on `input` naming the JSON type that arrived; a list
entry that is neither a string nor a token array likewise names its index and JSON type. A
`null` list entry is `invalid_type` naming its index, not an empty string; an empty string entry
is still `invalid_value`. Token ids are used
as sent, not re-encoded, and `usage.prompt_tokens` counts them -- which is also how a caller can
tell which path ran.

Two members change the response rather than the vector's meaning:

- `encoding_format` is `float` (the default) or `base64`. The base64 form is little-endian
  float32 bytes, which is what the official SDKs decode; the same request in both encodings
  describes the same numbers.
- `dimensions` truncates each vector to that many leading components and renormalises. The bound
  is the model's hidden size, and a width equal to it is a no-op rather than an error. This is a
  Matryoshka-style cut: a checkpoint trained for it degrades gracefully, and one that was not
  returns a coarser direction, which is the caller's request rather than this server's judgement.

A vector the model could not compute -- one holding a NaN or an infinity, which a checkpoint whose
arithmetic went wrong produces -- is answered with a 500 naming the value, in both encodings.
Neither wire form describes it honestly: the float form has no JSON spelling for NaN, and the
base64 form would hand a caller the bit pattern to compute NaN with, far from the response that
caused it.

**The cost of an embedding is a full prefill.** Nothing is generated, so there is no decode
phase, but every prompt position still runs through every layer. Inputs are embedded one at a
time on the engine's single pump goroutine -- the model has one set of scratch buffers -- so a
caller sending many inputs should expect them to queue rather than to run in parallel. A batch is
submitted in chunks of `--max-active` inputs, so one request keeps at most that many KV caches
alive and a request with more inputs than `--max-active` is served over consecutive rounds rather
than refused. Each chunk is one queue entry and the queue holds `--max-active` entries; a full
queue answers 503 with `Retry-After` rather than making the caller wait indefinitely. A paged KV
pool can also run out while an embedding batch prefills -- several inputs share the pool even when
each fits the window -- and that is capacity too: 503 with `Retry-After`, counted in
`orbix_requests_refused_pool_total`, naming `--blocks` and `--block-size`.

## Behind a reverse proxy

The server sets `X-Accel-Buffering: no` on streaming responses, which is the one thing it can
do from its side of the connection. nginx buffers proxied responses by default
(`proxy_buffering on`), so without that header an SSE stream still arrives complete but all at
once, which for a token stream is the same as not streaming. nginx reads the header and turns
buffering off for that response only; every other endpoint keeps the buffering that a proxy
default is actually for. Proxies that do not understand the header ignore it.

Three things remain the deployment's job, because no application header can express them:

- **Raise `proxy_read_timeout`.** nginx defaults to 60 seconds bounding the gap between reads,
  which a long model load or a stalled generation can exceed.
- **Keep reading.** A stream nobody reads is abandoned, not paused, once the backpressure
  reaches the engine: 64 events buffer per sequence, then two seconds of grace, then the slot
  goes to someone else. The bound is on the engine's queue rather than on the network, and
  kernel socket buffers absorb a surprising amount, so the guarantee is "drain as you go" --
  which every SSE client does by default -- not "you have two seconds".
- **Use HTTP/1.1 upstream.** nginx defaults to 1.1 from 1.29.7; before that it is 1.0, where
  ending a stream means closing the connection.

A shutdown is bounded too, and this one is visible to every streaming client. `SIGTERM` (or
`SIGINT`) stops accepting new requests, lets in-flight responses finish, and only then stops
the pump -- so an ordinary stream completes normally, `[DONE]` included. The drain waits at
most `shutdownGrace`, which is five seconds. A response still running when it expires is cut,
and what the client receives depends on the endpoint:

- **A stream** ends mid-token with a final `finish_reason: "error"` chunk whose top-level
  `error` names the cause, and **without a `[DONE]` sentinel**. The schema has no finish value
  for a cancellation, so the server uses the error chunk a mid-stream failure already carries
  and withholds the sentinel: a client that sees `[DONE]` treats a truncated reply as complete.
  The error text distinguishes the causes a client acts on differently -- `"the server is
  shutting down; the response was cut"` for the drain grace, the `--request-timeout` sentence
  for a deadline, and `"the request was cancelled; the response was cut"` for any other
  cancellation. Earlier versions sent `finish_reason: "length"` with no sentinel for the same
  cut, which read as a token-budget stop, and earlier still sent `[DONE]` as well, which made a
  cut stream byte-for-byte identical to a complete one.

  Measured on Llama 3.2 1B with `max_tokens: 4000`: the stream is cut after the grace with no
  `[DONE]`, while the same request with no shutdown was still streaming after 120 seconds with
  994 chunks -- 8.3 tok/s, in the neighbourhood of the 12.3 the same checkpoint gives over 128
  tokens on the same page. The chunk count of the cut response is not quoted: it depends on how
  long the request had already been streaming when the signal arrived, which is not a condition
  the page records. The error-chunk shape above is what the shutdown tests drive through a real
  HTTP connection; that measurement predates it and only records the cut itself.

  A client that hung up instead of being cut sees the same error shape, but nobody is reading,
  so the distinction costs nothing there. A client must treat a stream that closes without
  `[DONE]` as incomplete and retry the request rather than keep the prefix; a proxy cannot retry
  once the 200 and stream have started (see [Deployment](deployment.md#replica-failure)).

- **A non-streaming request** receives `503` with a body explaining that the request was
  abandoned before it finished. Earlier versions closed the connection with no response at
  all, which a client cannot tell apart from a crash: measured, four concurrent non-streaming
  requests against four slots at a 3-second grace all died as `curl` exit 52, "empty reply from
  server". They now all answer 503, and the same four at a 60-second grace still answer 200.

  Reproduced 2026-12-03 on Qwen2.5-0.5B with `--max-active 4`, four concurrent requests at
  `max_tokens: 60` (one of which takes 3.2 s alone, so four cannot fit in the grace): at
  `--shutdown-grace 3s` all four answered `503` with
  `the request was abandoned before it finished` and the server logged `a response was still in
  flight when the 3s grace expired; it was cut`; at `--shutdown-grace 60s` the same four
  answered `200` with all 60 tokens each. Both halves matter -- the 503 is only meaningful if
  the same request succeeds when the drain has time.

The server logs `shutdown: a response was still in flight when the 5s grace expired; it was cut`
to stdout either way, so the cut is visible on the server side as well as in the stream's
error chunk.

Measured two ways. On Llama 3.2 1B at `--max-tokens 500`, `SIGTERM` two seconds in waited the
full 5606 ms, delivered 75 chunks, and closed the connection with no `[DONE]`. On stories15M with
a 125-token stream short enough to finish inside the grace, the same signal left all 125 chunks
and their `[DONE]` intact -- which is the drain doing its job rather than the cut. That half used
to say the stream "finishes in about 20 ms" and "exited in 21 ms"; 125 tokens in 20 ms is
6250 tok/s, against the 235 tok/s `docs/performance.md` records for decoding, so the duration is
dropped rather than kept next to a chunk count that contradicts it.

The error chunk tells graceful drain cuts apart from ordinary stream failures, but a deployer
who drains a pod should still treat any stream that ends without `[DONE]` as incomplete rather
than as finished.

The effective value is printed at startup, so it is visible before a signal arrives:

```text
shutdown:  5s grace for in-flight responses, then they are cut
```

Five seconds is not enough for a real generation, so `--shutdown-grace` sets it. Measured on
this engine, a 64-token reply takes 5.04 s on Llama 3.2 1B, 5.17 s on TinyLlama 1.1B and 3.41 s
on Qwen2.5-0.5B; 128 tokens on Llama 3.2 takes 10.4 s. An ordinary reply from a modest model
therefore sits at or past the default, and a rolling restart under load will cut it.

The flag is worth setting in one direction or the other:

```bash
# A service whose clients retry: restart fast and let them.
orbix serve --model ./model.gguf --shutdown-grace 0

# A batch service that would rather finish the reply than restart promptly.
orbix serve --model ./model.gguf --shutdown-grace 60s
```

Measured on the same request -- Llama 3.2 1B, 40 tokens, `SIGTERM` one second in: at
`--shutdown-grace 1s` the server exited in 1591 ms with 19 chunks and no `[DONE]`; at `30s` it
drained in 3205 ms with all 42 chunks and their `[DONE]`. At `0` it exited in 676 ms with 9
chunks and logged `the 0s grace expired`. A negative value is refused, because
`context.WithTimeout` with a negative duration is already expired -- every shutdown would cut
every response while claiming to drain.

**A grace long enough for one request is not long enough for a full batch.** Concurrent
requests share one engine, so their remaining time is the batch's, not one reply's. Measured:
eight concurrent 128-token streams on Llama 3.2 1B were all cut after the full 30-second grace
(816 chunks, 0 of 8 with `[DONE]`). Those 816 chunks are 102 tokens per stream in 30 seconds, so
each stream advanced at 3.4 tok/s -- 27% of the 12.7 tok/s one stream gets alone -- and 128
tokens would need about 38 seconds at that rate -- and with a 60-second grace that batch did
finish, in 38571 ms, all eight with their `[DONE]`. The same batch at 32 tokens per stream
finished inside a 180-second grace in 9.0 seconds.

So the value to set is what `--max-active` in-flight replies need from the model, not what one
reply needs. Per-stream throughput is roughly the shared throughput divided by the active
stream count, so the drain a batch needs grows with both `--max-tokens` and `--max-active`.

A deployment that cannot leave that much time -- a Kubernetes `terminationGracePeriodSeconds`
defaults to 30 -- should lower `--max-tokens`, reduce `--max-active` during deploys, or accept
that the last batch is cut and have clients retry. The last is the case `--shutdown-grace 0`
makes explicit rather than surprising: a process that does not wait cannot truncate anything
half-way through waiting for it.

**`--shutdown-grace` must fit inside the orchestrator's own grace period, not the other way
round.** Kubernetes sends `SIGTERM`, waits `terminationGracePeriodSeconds` (30 by default), then
`SIGKILL`. A `--shutdown-grace` longer than that is never reached: measured with `SIGTERM` and a
`SIGKILL` three seconds later, the process died at exit 137 with 46 chunks delivered and no
`[DONE]`, and the `shutdown: ... grace expired` line was never printed because the process was
gone before its own timer fired. That is worse than a clean cut, and it is silent.

That it is the *ordering* of the two numbers, and not the length of the generation, is what a
controlled pair shows. Same synthetic model, same 18000-token stream, same SIGTERM and SIGKILL
three seconds apart; only `--shutdown-grace` differs. At `30s` the process is killed before its
own timer fires: no `[DONE]`, no line in the log, nothing to tell an operator the reply was cut.
At `1s` the server cuts the stream itself and says so -- `shutdown:  1s grace for in-flight
responses, then they are cut`. The cut is the same in both; only one of them admits to it.

So keep `--shutdown-grace` below `terminationGracePeriodSeconds`, leaving enough of the
difference for the process to act on its own deadline, or raise the pod's grace to match what
the batch needs. The two values are one decision, made in two files.

`X-Accel-Buffering` is nginx-specific and consumed rather than forwarded (it is in the default
hidden-header set), so a two-tier nginx chain needs `proxy_pass_header X-Accel-Buffering` on the
inner tier. HAProxy and Envoy forward bytes as they arrive and need nothing; Caddy flushes
`text/event-stream` regardless. All of them still need timeouts sized for a response that can
outlive the default.

## No CORS, and authentication that is off by default

The server sends no `Access-Control-Allow-*` headers, so a browser page on another origin
cannot read a response -- and because the request body is JSON decoded without a Content-Type
check, a page can still *send* one. `POST` with `Content-Type: text/plain` is a CORS "simple
request", which the browser delivers without a preflight, and the server parses the body
whatever the header says. The page cannot see the reply, but the request runs:

```bash
# Accepted from any origin, without a preflight, from a page the user merely visited.
curl http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: text/plain' -H 'Origin: http://example.invalid' \
  -d '{"prompt": "...", "max_tokens": 256}'
```

This is a property of an unauthenticated API that also performs work, not a bug in the CORS
decision: CORS governs who may read a response, not who may cause one, and checking the
Content-Type would break the `curl -d` form above. What closes it is binding to loopback,
`--api-key`, or an authenticating proxy -- `--addr :8080` listens on every interface by default.

### Authentication, TLS and request limits

All three are opt-in; a server started without them behaves exactly as the sections above
describe, including the default-deny gap. `--api-key` requires `Authorization: Bearer <key>`
(repeatable or comma-separated), `--api-key-file` reads the same keys from a reloadable file, and
`ORBIX_API_KEY` is the fallback when neither flag is given; the comparison is constant-time over
fixed-width digests. A missing or wrong key answers 401 in the API's error
envelope with `code=invalid_api_key` and a `WWW-Authenticate: Bearer` challenge. `/healthz` and
`/readyz` are exempt because an orchestrator probes them before it can project a Secret;
`/metrics` is **not** exempt, so a Prometheus scrape has to carry the bearer token. Auth runs
before the limiter: an unauthenticated flood is refused but not throttled, which is the price of
keying the bucket on the authenticated key's fingerprint rather than on an attacker-controlled
header.

`--tls-cert` and `--tls-key` serve HTTPS from Go's `crypto/tls` with TLS 1.2 as the floor. The
pair is loaded and validated at startup and reloaded on SIGHUP and every 30 seconds; a
successful reload affects new connections, while a pair that fails to parse leaves the old
certificate serving. `--rate-limit` (requests per second) and `--rate-burst` install a token bucket per
authenticated key, or per client address when auth is off; an over-limit request answers 429
with `Retry-After`. Extremes saturate rather than wrap: a rate above the largest `int` gives a
burst of the largest `int`, and a rate so small that one token's wait is longer than a
`time.Duration` can hold reports the largest whole-second wait in `Retry-After` and the message.
`--request-timeout` applies a context deadline to one request: a blocking
reply or an embeddings call that expires answers 504 with `code=request_timeout` and cancels the
engine sequence. A stream that has already sent 200 cannot change its status; it ends in band
with `finish_reason: "error"` and deliberately **without** `[DONE]`, because the reply was cut
rather than finished.

The access log and `/metrics` record `orbix_auth_failures_total` and `orbix_rate_limited_total`
only while the corresponding feature is on: a counter that is present but always zero because
the feature is disabled is a number an alert would trust and nobody should. An authenticated
request's access-log record carries `key_fingerprint`, the first 16 hex characters of the
accepted key's SHA-256; the raw key is never logged, and the rate limiter keys its bucket on the
same fingerprint so the bucket table holds no secret material. There is no per-key scope or
token quota: every configured key may call every endpoint and shares one process-wide engine,
and the per-key bucket is a rate bound rather than a tenant quota. Put per-tenant quotas in a
gateway or run separate processes if that boundary is required; see
[Deployment](deployment.md#authentication-tls-and-rate-limiting) for the evaluation.

Re-checked 2026-12-03 on a fresh server, because a security note that stops matching the code
is worse than none: the request above answers `200` and generates text, the response carries no
`Access-Control-*` header of any kind, and `-addr` still defaults to `:8080`. Two related
properties came out of the same run. Methods are split per route rather than answered
uniformly: `POST` to `/metrics`, `/healthz` or `/v1/models` is a `405`, `GET` to
`/v1/completions` is a `405` whose body names the method it does take, and a path that does not
exist is a `404` -- that three-way split is what the CORS note above rests on, since a `404` for
`OPTIONS` would tell a browser the route is missing instead of not-allowed. The shape of that
`405` follows the route: the ones under `/v1` answer the API's error envelope with
`method_not_allowed`, while `/healthz` and `/metrics` are not behind that router and answer with
Go's plain-text `Method Not Allowed` and an `Allow` header. And a `POST {}` to
`/v1/completions` answers `400 prompt is required` naming the parameter, rather than a body
error, which is the same "say which field" rule the rest of this section follows. A prompt that
encodes to zero tokens (a chat template that renders nothing for the conversation, or a model
with no BOS and empty text) is `invalid_value` naming the endpoint's input field -- `prompt` or
`messages` -- and not a bare 400 message without a code.

Request bodies are bounded to `ContextLen` x 48 bytes with a 1 MiB floor -- 6 MiB at 128k
context. That is not a tuning knob so much as the context constraint seen from the request side:
a larger body cannot describe a prompt the model could attend over. Anything over is answered
`413` without reading the rest; unbounded, a 64 MiB request spent 82 seconds being read and
tokenized before the server could say it was too long.

### Rotating keys, certificates and models

The server reloads `--api-key-file` and the TLS pair on SIGHUP, and polls the same files every
30 seconds. A running process can therefore move to a new key without a restart: write the new
file, send SIGHUP (or wait for the poll), then move clients and the `/metrics` scrape; old keys
stay valid until the file replaces them. A read or parse failure logs the reason and keeps the
previous keys or certificate, and established TLS connections keep the certificate they
negotiated; only new handshakes see a new one. `--api-key` values and `ORBIX_API_KEY` are
startup snapshots -- SIGHUP does not re-read flags or the environment -- so use the file form
when zero-downtime rotation is required. A Kubernetes Secret consumed through `env` is also
copied at container start; [Deployment](deployment.md#rotating-keys-and-certificates) has the
Secret and rollout steps.

A process also serves exactly one checkpoint. `--model` is not hot-swapped, the model name is
fixed at load, and a request naming another model is `404 model_not_found`. To add or replace a
model, run another process or Deployment with its own volume and Service; the server is not a
multi-model gateway. [Deployment](deployment.md#multiple-models) covers the boundary.

## In a container

The repository ships a `Dockerfile` that builds the binary and puts it in a distroless
`base-debian12` image. The build is **not static**: `CGO_ENABLED=0` keeps the Go code free of
cgo, but purego binds the CUDA driver through `//go:cgo_import_dynamic`, and the Go linker then
records libdl, libpthread and libc as `DT_NEEDED`. Measured, `readelf -d` lists those three and
the kernel loader resolves them at startup, so a `scratch` image -- which has no
`/lib64/ld-linux` and no libc -- cannot start the binary at all. Distroless supplies the glibc
loader, libc, libdl, libpthread and the CA bundle, and still has no shell, curl or package
manager.

```bash
docker build -t orbix --build-arg VERSION=v0.1.0 --build-arg COMMIT="$(git rev-parse --short HEAD)" .
docker run --rm -p 8080:8080 -v /path/to/models:/models:ro \
  orbix serve --model /models/your-model.gguf
```

The image does not contain a model. A checkpoint is hundreds of megabytes to several gigabytes
and belongs in a volume or a derived image; the default `CMD` names `/models/model.gguf` as a
placeholder so that a run without a `--model` fails with a path rather than starting a server
with nothing to serve.

**GPU access comes from the runtime, not the image.** The image contains no libcuda, no NVIDIA
driver and no container toolkit. `orbix gpu-info` and `serve --gpu-device N` work only when the
host's driver is injected -- `docker run --gpus all ...` with the NVIDIA Container Toolkit, or a
Kubernetes runtime class plus the device plugin. Without injection, `gpu-info` exits non-zero
with `cuda: CUDA driver unavailable: dlopen libcuda.so.1: ...` rather than crashing, and the
default CPU path is unaffected. The image runs as uid 65534, so a runtime that needs extra group
membership for device nodes is the runtime's configuration, not a Dockerfile change. The PTX is
compiled for compute_80, so the host driver must be recent enough to JIT it; the driver measured
here is 595.45.04 (CUDA 13.2). GPU resource requests, the device plugin and node pools are
outside this repository's manifests.

**`healthcheck` honours `http_proxy`, which a container can turn into a restart loop.** It builds a
plain `http.Client`, so `HTTP_PROXY`/`http_proxy` applies to it like any other Go request. When
something on the network answers the proxy instead of the server, the probe reports what it got
from the proxy -- measured here against an unroutable address through this machine's squid:
`answered 403, want 200`, a message that points at a server that never saw the request. Inside a
container that means a `HEALTHCHECK` failing forever while the server is healthy, and Docker
restarting it on that basis.

The fix is a `NO_PROXY` naming the host the probe targets. Go's proxy resolution already exempts
`localhost` and `127.0.0.1` on its own -- measured, `healthcheck --addr http://127.0.0.1:PORT`
answers `ok` with `http_proxy` pointing at a dead port -- so the Dockerfile's own `HEALTHCHECK`,
which probes `127.0.0.1`, is unaffected however the environment is set. What is not exempt is any
other name: a deployment probing `http://orbix:8080` or a service IP needs `-e NO_PROXY=orbix` (or
that IP) beside the proxy variables, and without it the probe reports whatever the proxy answers.

Verified on this machine against an unroutable address: with the proxy set and no exemption the
probe said `answered 403, want 200`; adding that address to `NO_PROXY` turned the same command
into `context deadline exceeded`, which is the real network saying the host is unreachable.

Both halves re-checked 2026-12-03 against this machine's squid, with the status code differing
because the proxy differs rather than because the behaviour did: without an exemption the probe
said `answered 503, want 200`, and with `NO_PROXY=unroutable.invalid` the same command said
`dial tcp: lookup unroutable.invalid on 127.0.0.53:53: no such host`. The loopback exemption
was checked the same way -- `http_proxy` pointed at a dead port and a probe of `127.0.0.1`
still reported `connect: connection refused`, which is the direct answer, not the proxy's.

Two more properties of the probe that the container section depends on, measured while here. A
server returning `200` with the wrong body is refused: a stub answering `{"hello": "world"}`
produced `reported status "", want "ok"`, so the decode is what makes a container healthy and a
bare 200 is not enough. And a `404` is refused with `answered 404, want 200` before any body is
read.

Two details in that file are easy to get wrong, and both were found by building from the exact
context `.dockerignore` produces rather than from the working tree:

- **`-buildvcs=false` is required.** `.dockerignore` excludes `.git`, and without the flag the
  go command stops with `error obtaining VCS status: exit status 128`. Version metadata comes
  from `--build-arg` instead, because a build context has no reliable `.git` and stamping a wrong
  commit hash is worse than stamping none.
- **The CA bundle comes from the base image.** Trace export is OTLP over HTTP, which means TLS
  to any real collector. The distroless base ships the Debian bundle at
  `/etc/ssl/certs/ca-certificates.crt` and sets `SSL_CERT_FILE`, so the exporter can verify a
  collector without a `COPY`; an image without a certificate store would fail every span with
  `x509: certificate signed by unknown authority`, visible only in
  `orbix_trace_spans_dropped_total`.

### Probing it

Distroless has no curl, no wget and no shell, so both probe mechanisms need an http client that
is already in the image. `orbix healthcheck` is that client, and it is what the image's
`HEALTHCHECK` line runs:

```bash
orbix healthcheck --addr http://127.0.0.1:8080          # prints ok and the model name
orbix healthcheck --addr http://127.0.0.1:8080 --quiet  # exit status only
```

`--addr` is the server's base URL, and the probe path may be in it or not: both
`http://host:8080` and `http://host:8080/healthz` probe the same endpoint. The second spelling is
accepted because it is the URL a reader copies out of `curl`, and appending the path to it once
produced a request to `/healthz/healthz`. The URL must be `http` or `https` with a host and an
optional port between 1 and 65535; anything else (a bare host:port, `http://`, `ftp://...`, a
port past 65535) is refused before any request, naming `--addr` rather than failing in the
transport. A query or fragment is refused too: the probe appends `/healthz` to the base URL, so
either would become part of the path rather than a query. A URL password is sent as Basic
authorization and printed masked (`user:xxxxx@`) in the success line and in error messages, so
the probe's output can be logged safely.

The port is the one the `HEALTHCHECK` line uses, and it is not read from the server's own
`--addr`: the two are separate commands. Changing the server's port therefore means changing
the probe's, or the container reports unhealthy while serving correctly -- the probe fails with
a connection error, which reads the same as a dead server.

It checks more than the status code: the body's `status` must be `"ok"`, because a 200 from a
proxy or a stale process on the same port is "something is listening" rather than "this model is
ready". The same command works as a Kubernetes exec probe, which avoids needing an `httpGet`
probe to reach a server that may be bound to loopback:

```yaml
livenessProbe:
  exec:
    command: ["/orbix", "healthcheck", "--addr", "http://127.0.0.1:8080", "--quiet"]
  periodSeconds: 30
  timeoutSeconds: 5
  failureThreshold: 3
readinessProbe:
  exec:
    command: ["/orbix", "healthcheck", "--addr", "http://127.0.0.1:8080", "--quiet"]
  periodSeconds: 10
  timeoutSeconds: 5
  # The engine is built before net.Listen, so a 200 means the weights are resident. A checkpoint
  # that takes longer than this to load will fail readiness until it finishes, which is what the
  # probe is for -- but a large model on slow storage can exceed a minute.
  initialDelaySeconds: 60
```

`terminationGracePeriodSeconds` has to be larger than `--shutdown-grace`, not the other way
round; [Behind a reverse proxy](#behind-a-reverse-proxy) measures what happens when it is not.

## Embedding it in a Go service

Not supported today, and the reason is structural rather than an omission. Every package that
would do the work lives under `internal/`, which Go forbids another module from importing:

```text
use of internal package github.com/pplmx/orbix/internal/engine not allowed
```

That is deliberate for now -- `internal/` is what makes the package boundaries a rule the compiler
enforces rather than a convention, and the layers have moved enough that a frozen public API would
have been a liability. The interfaces in [Core interfaces](architecture.md#core-interfaces) are
the shape such an API would take; the table there says which of them exist and which do not, and
nothing in this section should be read as a promise that they are reachable.

What works instead:

- **Run the server and talk HTTP.** `orbix serve` is the supported integration surface, and it is
  the OpenAI shape, so the client libraries already exist: see
  [Serve a GGUF model](#serve-a-gguf-model), and the `curl` calls there are the contract.
- **Fork or copy what you need.** The code is structured to be read, and `internal/engine` is the
  entry point a fork would call: `engine.New(path, engine.Options{...})` returns an engine,
  `Submit` queues, `Pump` advances a round, and `Stats` reports. That is what the CLI does.

## Cross-compile

```bash
GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go build -o orbix-arm64 ./cmd/orbix
GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go build -o orbix.exe ./cmd/orbix
GOOS=linux GOARCH=riscv64 CGO_ENABLED=0 go build -o orbix-riscv64 ./cmd/orbix
```

`CGO_ENABLED=0` is repeated on each line rather than exported once above them, because these are
lines a reader copies one at a time and a forgotten export is invisible until the binary reports
`cgo: true`.

No toolchain setup beyond Go itself. The version is not incidental: `go.mod` declares `go 1.27.0`,
and the code uses generic methods and `strings.CutLast`, both of which arrived in that release, so
an older toolchain fails to build rather than degrading quietly.
