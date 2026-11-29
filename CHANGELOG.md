# Changelog

Orbix is a pure-Go, CGo-free LLM inference engine. Three releases have been tagged: `v0.1.0`,
`v0.2.0` and `v0.3.0`. The project was developed for a while before any version was cut, so
`v0.1.0` is a starting point rather than the sum of what changed since `v0.0.x`, and this file
covers everything from that point on.

That opening line was written when v0.1.0 was cut and described the repository at that moment.
It stayed on the page through two more releases, contradicting the sections listed below.
The guard in `internal/arch/tagdoc_test.go` now checks this paragraph against the tag list.

## What works today

- **GGUF**: headers through tensor data, container versions 2 and 3, and 14 quantized formats
  cross-checked against ggml's own block layout — F32/F16/BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0,
  Q2_K/Q3_K/Q4_K/Q5_K/Q6_K, and IQ4_NL.
- **Models**: seven architectures — `llama`, `mistral`, `qwen2`, `qwen3`, `gemma`, `gemma2`,
  `gemma3`. Mixtral loads as `llama` with expert tensors, which is how its files declare it.
- **Inference**: continuous batching, a paged KV cache with prefix reuse, sliding-window
  attention per layer, and MoE routing.
- **Chat**: the checkpoint's own Jinja2 template, evaluated by a subset that the repository
  cross-checks against real Jinja2 rather than against hand-written expectations.
- **Serving**: an OpenAI-compatible API — completions, chat, streaming, tool calling, logprobs,
  stop sequences, and fill-in-the-middle — plus OTLP trace export and Prometheus metrics.

## What pre-alpha means here

The API may change between minor versions. The code is written for readability first: the
kernels are reference implementations, not tuned ones, and where a faster path existed it is
documented rather than assumed. This is a project for learning how inference works, and it says
so in the README.

Binaries for linux/amd64, linux/arm64, darwin/amd64, darwin/arm64 and windows/amd64 are built
with `CGO_ENABLED=0` and ship with per-file SHA-256 sums.

## v0.3.0 (2026-11-27)

### Feat

- **docker**: run unprivileged, and make the image reachable from the repo

## v0.2.0 (2026-11-27)

### Feat

- **release**: publish the image to GHCR for amd64 and arm64

## v0.1.0 (2026-11-26)

### Feat

- **just**: print the gate count alongside the skip count
- **chat**: support `is not defined`, so DeepSeek-R1's template renders
- **scripts**: compare the committed template assets, and fix the tools payload
- **chat**: render Qwen3 0.6B's released template, which two constructs blocked
- **scripts**: run the four remaining cross-checks in CI, and stop leaking a fixture
- **chat**: evaluate Qwen3's template, so its chat and tools work
- **engine**: say what a template fallback costs, not just which construct failed
- **server**: name the lever when refusing for capacity
- **cli**: read run's prompt from stdin
- ship a container image and document it
- **cli**: add `orbix healthcheck`, an http probe that fits in scratch
- **cli**: report how long serve took to load the model
- **cli**: make `help <command>` print that command's flags
- **cli**: stream run's output instead of printing it once
- **server**: function calling, rendered by the model's own template
- **server**: honour chat_template_kwargs instead of ignoring it
- **server**: refuse response_format rather than silently dropping it
- **server**: honour presence_penalty and frequency_penalty
- **server**: honour logit_bias, which is a ban rather than a preference
- **chat**: support the three constructs Gemma 3's template needs
- **llama**: add the Gemma 3 architecture
- **gguf**: accept version 2, which much of the published corpus still uses
- **chat**: implement raise_exception, the one global a template asserts with
- **llama**: add the Qwen3 architecture
- **trace**: identify which choice a span belongs to
- **engine**: split a request's span into queue, prefill and decode
- **server**: refuse function calling by name instead of dropping it
- **chat**: support the modulo operator, which Gemma's template needs
- **llama**: add the Gemma 2 architecture
- **llama**: add the Gemma architecture
- **server**: honour suffix as a fill-in-the-middle insertion
- **tokenize**: recognise a checkpoint's fill-in-the-middle markers
- **server**: implement best_of, the last field that needed a ranking
- **server**: serve logprobs on both endpoints and both transports
- **llama**: compute a token's log probability and its alternatives
- **server**: honour max_completion_tokens and echo instead of refusing them
- **server**: interleave streaming chunks for several choices
- **server**: generate the choices n asks for instead of refusing n
- **server**: warn when a compiled chat template falls back at render time
- **serve**: resolve --shutdown-grace once and show it at startup
- **serve**: make the shutdown grace a flag, because five seconds cuts ordinary replies
- **serve**: report the weights footprint at startup, which nothing did
- **scripts**: compare a checkpoint's real chat template, not just the corpus
- **scripts**: check a checkpoint against an independent GGUF parser
- **chat**: bound a render's work, which nesting made unbounded
- **chat**: parse errors name the offset of the tag that caused them
- **server**: count the requests answered 503
- **chat**: report the KV pool in /stats
- **chat**: implement loop.revindex and loop.revindex0
- **cli**: give run the --workers flag every other command already had
- **cli**: give version a -json report, and stop it ignoring arguments
- **server**: split finished requests by why they ended, so client loss is visible
- **server**: honour stream_options.include_usage
- **server**: refuse the request fields that change the response shape
- **server**: answer the two paths an OpenAI SDK takes with JSON, not text
- **server**: give validation errors the code and param OpenAI's clients read
- **otel**: record gen_ai.response.model, the last attribute the convention names
- **otel**: mark streamed requests with gen_ai.request.stream
- **otel**: record error.type on spans that failed
- **otel**: emit the attributes the GenAI conventions mark Required
- **server**: name the offending field in validation errors
- **chat**: add /stats so the session's prefix reuse is observable
- **bench**: report whether --prefix-cache actually reused anything
- **cli**: give --top-p to run and chat
- implement top_p nucleus sampling, in the engine and over HTTP
- **server**: honour the seed request field
- **tokenize**: implement the kimi-k2 pre-tokenizer, closing the name list
- **tokenize**: implement the afmoe pre-tokenizer
- **tokenize**: implement the k2-horizon pre-tokenizer
- **tokenize**: implement the chameleon pre-tokenizer
- **tokenize**: implement the spark2_5 pre-tokenizer
- **tokenize**: implement the youtu pre-tokenizer
- **tokenize**: implement the tekken-num3 pre-tokenizer
- **tokenize**: map granite-embed-multi-97m to the gpt-4o pre-tokenizer
- **tokenize**: implement the exaone-moe pre-tokenizer
- **tokenize**: implement the jais-2 pre-tokenizer
- **tokenize**: implement the zonos3 pre-tokenizer
- **tokenize**: implement the minicpm5 pre-tokenizer
- **tokenize**: implement the qwen35 and seed-coder pre-tokenizers
- **tokenize**: implement the ufakzeka pre-tokenizer
- **tokenize**: map sarvam-moe and grok-2 to the families they share
- **tokenize**: implement the flint pre-tokenizer
- **tokenize**: implement the laguna pre-tokenizer
- **tokenize**: implement the tiny_aya pre-tokenizer
- **tokenize**: implement the bailingmoe pre-tokenizer
- **tokenize**: map four more names to the families they share
- **tokenize**: map chatglm-bpe and glm5 to the llama3 pre-tokenizer
- **tokenize**: implement the soprano pre-tokenizer
- **tokenize**: implement the superbpe pre-tokenizer
- **tokenize**: implement the viking pre-tokenizer
- **tokenize**: implement the mmbert pre-tokenizer
- **tokenize**: implement the deepseek-llm pre-tokenizer
- **tokenize**: map dbrx and smaug-bpe to the llama3 pre-tokenizer rule
- **chat**: parse a guarded function call and an open-ended slice
- **tokenize**: implement the GPT4O family
- **tokenize**: recognise six more names that map to implemented families
- **tokenize**: recognise three names that map to families already implemented
- **tokenize**: implement the falcon pre-tokenizer
- **tokenize**: implement the deepseek-coder pre-tokenizer
- **tokenize**: implement the whitespace and BLOOM pre-tokenizer families
- **serve**: warn when the block pool reserves more than a gibibyte
- **serve**: warn when a contiguous reservation is too large to leave alone
- **serve**: say what the contiguous cache reserves, and how deep the queue is
- **server**: export dropped trace spans, so a dead collector is visible
- **server**: export the prefix reuse counter on /metrics
- **engine**: report how much of a prompt came from a shared prefix
- **tokenize**: the tekken pre-tokenizer, the first with structure inside a run
- **tokenize**: the deepseek-v3 pre-tokenizer, and the choices it needed
- **tokenize**: say when a model's pre-tokenizer is not implemented
- **tokenize**: the starcoder pre-tokenizer, as two passes
- **tokenize**: the GPT-2 pre-tokenizer, as a parameterised family
- **llama**: apply the rope_freqs frequency factors
- **tokenize**: the Llama 3 pre-tokenizer, and add_bos_token
- **tokenize**: escape every byte, and split text the way the model was trained
- **tokenize**: apply a BPE vocabulary's merge list in rank order
- **server**: write an access log, using log/slog rather than a library
- **otel**: export traces in OTLP/HTTP+JSON without the SDK
- **llama**: evict prefix chains from their end, not their middle
- **llama**: run mixture-of-experts feed-forward layers
- **chat**: render conversations with the model's own chat template
- **tokenize**: match control tokens whole, and fix the converter's eos
- **server**: export engine counters and gauges on /metrics
- **cli**: run every benchmark scenario as one comparable table
- **engine,server**: rank requests with a per-request priority
- **llama**: support the mistral architecture and its sliding window
- **quant**: decode Q2_K, Q3_K, Q5_K, and IQ4_NL
- **quant**: decode Q4_K and Q6_K
- **cli,server**: expose the admission policy
- **engine**: choose which requests advance with an admission policy
- **cli**: add orbix chat, an interactive REPL with history
- **quant**: decode Q4_1, Q5_0, and Q5_1
- **llama**: support Qwen2 alongside Llama
- **engine,cli**: expose prefix reuse as an option
- **llama**: reuse KV blocks across requests that share a prompt prefix
- **server**: serve the engine over the OpenAI API
- **tokenize,engine**: stream tokens as text and cancel requests
- **llama**: page the KV cache over a shared block pool
- **engine**: batch a scheduling round instead of interleaving tokens
- **llama**: advance several sequences in one batched decode pass
- **llama**: decode through the parallel kernels
- **kernel**: run row-partitioned products on a bounded worker set
- **engine**: prefill each sequence in one batched pass
- **llama**: prefill a prompt as one batched pass
- **cli**: add orbix bench and report engine throughput
- **engine**: interleave multiple sequences over one loaded model
- **cli**: add orbix run for one-shot generation
- **llama**: run the Llama transformer forward pass
- **quant**: load tensors concurrently with a bounded worker pool
- **cli**: add orbix model, orbix version, and their entry point
- **tokenize**: segment text with the GGUF SentencePiece vocabulary
- **kernel**: add the reference transformer primitives
- **quant**: dequantize F32, F16, BF16, Q4_0, and Q8_0
- **f16**: convert between binary16 and float32
- **gguf**: parse GGUF model containers
- init

### Fix

- **just**: commits explains an empty range instead of failing inside cz
- **just**: xcheck-fixture says what is missing instead of raising from Python
- **engine**: keep the neutral transcript valid UTF-8 for an invalid role
- **docs**: the fixture's speedup is 1.35x, and my last fix explained it wrongly
- **cli**: the --workers figures claimed 3.9x and measure 1.3x
- **llama**: correct the claim that per-token decoding allocates nothing
- **just**: make `just skips` report a failing suite, and have CI call it
- **chat**: list all five filters in doc.go, and guard the list
- **chat**: name every supported is-test in doc.go and in the refusal
- **arch**: fail when just is missing instead of skipping the recipe guard
- **chat**: drop finishSlice, which the bracket rewrite left unused
- **chat**: drop a join branch nothing could reach
- **docs**: the gate count was 11 in one document and 14 in the code
- **scripts**: re-anchor jinja_diff's expectation table, and run it in CI
- **server**: stop naming internal packages in a 400
- **cli**: divide bench's per-stream rate by the streams that ran
- **cli**: say why serve refuses --max-tokens 0, and settle two output pairs
- **chat**: + was bounded at int32 and silently joined on overflow
- **stress**: the plain requests' ceiling was the harness, not the server
- **chat**: a for body is a scope, which the real Qwen2.5 template needs
- **scripts**: name the missing chat marker instead of raising StopIteration
- **kernel**: MatMul reports a nil b instead of panicking on it
- **chat**: two is-tests answered against the rendered text rather than the value's kind
- **docs**: a documented go test -run matched nothing and reported ok
- **server**: the test server helper silently dropped two config fields
- **cli**: bench's zero-budget refusal did not say why, and now it does
- **server**: a fully cut response still reported every logprob entry
- **models**: the undecoded formats were fifteen, not two
- **docs**: the reading order put engine before the renderer it calls
- **tooling**: the local gate failed on a working tree, for three reasons
- **model**: say that inspect does not read ORBIX_MODEL
- **run**: say that the cache figure is a reservation, because it is not the usage
- **engine**: a failed sequence still reports Done
- **llama**: the sliding window reaches one more position than it claims
- **server**: rank best_of on the tokens the response reports
- **llama**: key the prefix index by position, not by token run
- **stress**: wait for the race build instead of guessing, and stop cancelling the holder
- **server**: keep top_logprobs in descending probability order
- **server**: honour max_tokens: 0 instead of substituting the default
- **llama**: apply the final softcap on the prefill path too
- **llama**: correct the Gemma architecture against llama.cpp
- **server**: refuse a negative top_k instead of substituting the default
- **server**: refuse shape fields by value, not by presence
- **run**: start the load timer before the file is opened
- **run**: render the cache size the way serve renders it
- **server**: blame the larger side when a request cannot fit the pool
- **chat**: stop recommending /clear for an overflow it cannot fix
- **chat**: apply the explain-once rule to pool exhaustion too
- **chat**: explain an overflow once per conversation, not per turn
- **chat**: say which /stats lines are live and which are session totals
- **serve**: probe the chat template so the banner is right at startup
- **chat**: settle the template banner before the first turn
- **server**: withhold [DONE] from a stream a shutdown cut
- **serve**: cancel in-flight requests when the drain gives up
- **server**: answer a request the shutdown would otherwise strand
- **serve**: reject a malformed --addr before loading the model
- **run**: "--" could not be used for the one thing it exists for
- **inspect**: truncateForDisplay panicked for a budget under the ellipsis
- **chat**: say when the window, not the model, ended a turn
- **server**: name the field a wrong-typed JSON value was, and take chat content parts
- **engine**: check the window before the token leaves, not after
- **llama**: sync the shared error attentionBatch's workers write
- **llama**: refuse an adopted block listed twice, the invariant's own guard
- **llama**: report a prefix block once, which a repeated block was not
- **server**: drop a precondition too short to sample, which made the test flaky
- **engine**: the Fair interleaving test wrote a map from several goroutines
- **server**: the blocking disconnect test waits for the blocks too
- **server**: wait for the prefill's blocks instead of sampling the pool once
- **quant**: TensorInto refuses a tensor Tensor refuses
- **chat**: bound tojson's indent, which could panic or amplify memory
- **chat**: report arithmetic overflow instead of wrapping the result
- **cli**: a model file cannot print rows of its own in the inspect table
- **cli**: keep a failed scenario on one table row
- **server**: the non-streaming responses use the timestamp generate took
- **server**: one creation time per streamed response, not one per chunk
- **server**: make response ids unique when two requests share a nanosecond
- **server**: make StartPump idempotent so a second call cannot start a second pump
- **llama**: refuse a non-finite rope.scale_linear
- **gguf**: require general.alignment to be a whole number in range
- **llama**: refuse a non-finite rope base and norm epsilon
- **llama**: reject a zero rope frequency, which is finite and still fatal
- **llama**: treat a non-finite temperature as greedy instead of sampling garbage
- **gguf**: refuse a file that states one metadata key twice
- **tokenize**: refuse a token type outside the format's seven roles
- **quant**: name the real reason a tensor cannot be sized
- **server**: count pool refusals on the streaming path too
- **otel**: clear the status message when a span finishes without an error
- **cli**: accept --version and -v, the way --help is accepted
- **inspect**: truncate long tensor names in the human-readable table
- **server**: refuse max_completion_tokens instead of generating the default length
- **gguf**: let a uint64 value be read at its own type
- **engine**: count a token only once the caller has it
- **chat**: say why a full context window repeats, not just that it is full
- **otel**: bound the export that shutdown waits for
- **bench**: drain while pumping, and say when the window cut the budget
- **inspect**: let --json describe a file whose floats are NaN or infinite
- **otel**: count spans a collector rejects inside a 200
- **server**: name the right field and give every refusal a code
- **serve**: quote the status the server actually sends in the pool warning
- **server**: refuse a request that can never fit the block pool
- **lint**: name the linter version when the config is the newer one
- **serve**: refuse a --max-tokens value the server would silently replace
- **inspect**: cut a long metadata value on a rune boundary, not a byte offset
- **cli**: refuse a block size the context can never fill
- **run**: refuse a flag after the prompt, and keep every word of the prompt
- **llama**: forget adopted blocks when the adopt fails, or a reset frees somebody else's
- **chat**: compare a bool and a str as unequal, the way Jinja2 does
- **chat**: escape non-ASCII in tojson, which Python's json.dumps does by default
- **chat**: count characters in the length filter, not bytes
- **cli**: let chat keep a block size without --blocks, which it computes
- **cli**: reject --block-size without --blocks in chat too, from one place
- **cli**: say --max-tokens differs between run and bench, where the help is shared
- **scripts**: the sharded-checkpoint message disagreed with its own count
- **scripts**: show which constructs the diff refused, not just how many
- **cli**: name the cache flag that was actually negative
- **chat**: the startup banner never mentioned /stats
- **cli**: say where the flag belongs when `inspect path --json` is given
- **server**: export every finish reason instead of the five the handler named
- **server**: completion_tokens disagreed between the streaming and blocking bodies
- **engine**: a live cancel channel left emit waiting forever on a full buffer
- **engine**: the queue limit was a snapshot taken before the insert
- **engine**: the neutral transcript cut a multi-byte role in half
- **quant**: the wrapping-offset bug had three copies in the loader
- **llama**: the third negative-token guard, which the previous fix missed
- **llama**: reject a negative token id, which the offset check could not see
- **llama**: refuse a zero-width vocabulary, which makes every logits row empty
- **gguf**: reject a metadata string that is not UTF-8
- **bench**: say when a policy row generated more tokens than --max-tokens asked for
- **gguf**: refuse a quantized tensor that is not a whole number of blocks
- **gguf**: stop a tensor offset from wrapping past the bounds check
- **gguf**: stop an array element count from choosing the allocation too
- **gguf**: stop a length field from choosing the allocation
- **gguf**: refuse an array of arrays, which the format forbids
- **llama**: refuse a file whose expert_used_count exceeds its expert_count
- **serve**: warn when the block pool cannot hold one request's context
- **server**: bound the request body, which nothing did
- **inspect**: keep GGUF value types in the --json output
- **chat**: stop calling /clear the way out of pool exhaustion
- **chat**: stop reporting a render failure that never happened
- **serve**: drain the in-flight responses before stopping the pump
- **server**: keep the 405 the CORS note depends on, now that /v1 has a fallback
- **engine**: stop the 503 body naming the package twice
- **build**: print the target names in the fuzz guard, not `$t`
- **ci**: put the commits job's RANGE override before the recipe name
- **build**: make `just fuzz` fuzz, which it never did
- **bench**: stop two drains sharing a token counter
- **server**: tell a reverse proxy not to buffer the stream
- **server**: refuse a negative max_tokens instead of substituting the default
- **bench**: refuse the flags --suite measures over instead of ignoring them
- **cli**: exit 0 when -h asks for a command's help
- **bench**: refuse the cache flags that need a pool, one of which panicked
- **scripts**: create .cache before mkdtemp needs it
- **serve**: set IdleTimeout, which was holding idle sockets forever
- **otel**: normalize the endpoint's slash before its path
- **otel**: keep span attributes off the resource
- **otel**: emit gen_ai.response.finish_reasons as the convention names it
- **engine**: mark a cancelled request as an error on its span
- **otel**: send trace and span ids as hex, which is what OTLP/JSON requires
- **server**: escape metric label values the way the exposition format asks
- **server**: give 503 its own error type, as OpenAI does
- **server**: hold back a possible stop prefix instead of sending it early
- **server**: flush the decoder whether or not a stop string is configured
- **chat**: flush the stream decoder on both of the REPL's read paths
- **tokenize**: stream byte-level pieces the way Decode joins them
- **llama**: guard the block pool's free list so /metrics can read it while the pump runs
- **llama**: the memory-budget errors divide by 1<<30, so say GiB
- **cli**: label the binary sizes MiB and GiB, matching how they are computed
- **scripts**: require the checkpoint directory instead of defaulting to a local path
- **server**: answer 415 for a compressed request body instead of blaming the JSON
- **cli**: line up the version report's values in one column
- **scripts**: report why a checkpoint cannot be converted instead of a traceback
- **bench**: print finish reasons as text rather than a Go map
- **chat**: say what to do when the KV pool runs out
- **cli**: refuse --ctx past the trained window, and say when the window truncates
- **llama**: count the expert weights in Params
- **kernel**: check AddBias's destination by division so a row count cannot wrap
- **llama**: return an empty span for a zero-row request instead of panicking
- **llama**: bound the block pool's allocations the way the contiguous cache is bounded
- **llama**: refuse a cache larger than the machine can hold
- **llama**: return an error for a cache size that cannot be allocated
- **llama**: bound block_count by the tensors the file actually holds
- **llama**: apply the finite-weight check to rope_freqs as well
- **llama**: refuse to load weights that are not finite
- **kernel**: correct a comment that described an unreachable branch backwards
- **gguf**: report an oversized tensor as unknown instead of wrapping its byte count
- **gguf**: stop a hostile header from exhausting memory, and add fuzz targets
- **tokenize**: identify a byte-level vocabulary that omits the model key
- **server**: refuse a request naming a model this server does not serve
- **tokenize**: apply deepseek-llm's trailing-space rule to every fragment
- **tokenize**: falcon's digit group names ASCII digits, not \p{N}
- **tokenize**: run tiny_aya's two digit classes as the two passes they are
- **tokenize**: give tiny_aya its actual digit class and boundary rule
- **tokenize**: two more deepseek rules the run splitter flattened
- **tokenize**: five expression rules that mis-split on non-ASCII input
- **tokenize**: match spark2_5's newline, prefix and contraction rules
- **tokenize**: add the SentencePiece space prefix once per sequence, not per gap
- give the Markdown gate a Make target, and restore the table it caught
- **chat**: match Jinja2's output for booleans, tojson, and unprintable values
- **tokenize**: start exaone-moe's letter run at a letter
- **tokenize**: match four pre-tokenizer rules the expression engine got wrong
- **tokenize**: match falcon's three-digit step against three digits
- **tokenize**: keep the spaces a \S+ rule does not match
- **tokenize**: keep the text a stop-set rule does not match
- **cli**: refuse negative numbers on the remaining flags
- reject negative sampling and token budgets instead of reinterpreting them
- **serve**: validate the flags that were accepted and then ignored
- **serve**: refuse --prefix-cache without a paged cache
- **server**: apply stop strings to the decoded text, on both endpoints
- **chat**: keep the model's template working across turns
- **chat**: bind tools only when there are some, and let a condition read an unbound name
- **chat**: make template conditions depend on their operands
- **chat**: find a tag's end without stopping inside a string literal
- **tokenize**: drop a dead name from the starcoder group
- **llama**: size the attention score buffers by the positions, not the worker count
- **server**: answer a drained block pool with 503, not 500
- **server**: answer a saturated engine with 503, not 400
- **engine**: bound the request backlog so memory cannot grow without limit
- **server**: give a completion the object and id OpenAI says it has
- **tokenize**: buffer byte-level pieces as bytes, so a split character cannot leak
- **gguftest**: spell a byte-level vocabulary with the escaped space
- **engine**: tell a slow reader from a gone one before abandoning it
- **engine**: never block the shared pump on a per-request channel
- **server**: account for the pump before it starts, and make Shutdown idempotent
- **tokenize**: decode each vocabulary family with its own renderer
- **tokenize**: keep a caller's leading space out of the round trip's way
- **tokenize**: the byte-escaping table kept 94 too few bytes
- **tokenize**: drop exactly one leading space when streaming
- **bench**: guard the counters, and print the conditions the numbers need
- **engine**: stamp the round on events instead of reading the counter
- **make**: make check run lint, and add a cross-build target
- **tokenize**: encode spaces for byte-level BPE vocabularies
- **tokenize**: decode GPT-2 byte-level BPE vocabularies
- **kernel**: split wide products across columns, not only rows
- **llama**: rotate rope in adjacent pairs, not across halves
- **gguf**: convert integers to int through the right Go type

### Refactor

- **gguftest**: drop the rope-frequency field nothing ever set
- three helpers stop declaring an error they never return
- **tokenize**: FIMMarkerNames stops delegating to nothing
- **llama**: the score buffers are a function, and the min is tested
- **tokenize**: the digit-branching fields stopped being set in November
- **llama**: the rope frequency tensor has its own loader
- **llama**: the tensor list is a function, and it has tests now
- **chat**: the two arithmetic operators become a function with tests
- **tokenize**: New reads the vocabulary in two named stages
- **cli**: run's flag checks are their own function, and tested
- **cli**: the REPL's setup is its own function
- **server**: the stop-string hold-back is a gate with a name
- **cli**: bench's flag checks are their own function, and tested
- **server**: streaming frames come from one writer
- **server**: blockingResponse asks choiceObject to shape one choice
- **server**: generate asks one function to prepare the request
- **cli**: serve's flag checks are their own function
- **llama**: LoadConfig reads the file in six named stages
- **chat**: the two formatFloat functions do different jobs
- **llama**: one row-wise norm for both batched sublayers
- **llama**: one feed-forward body for both batched paths
- **server**: stop importing the model package
- **llama**: give the steps all three forward paths share one home
- **engine**: one driver for the pump-drain-join sequence
- **cli**: one place that opens a model, one place that sizes a cache
- **engine**: decide what is transient at the scheduler's boundary
- **llama**: drop the parameter chainRoot never read
- **server**: launch the pump with sync.WaitGroup.Go
- **bench**: lift the result table out so its failure path is testable
- **bench**: make the suite's worker count testable, and test it
- **llama**: split the meminfo parse out of availableMemory, and test it
- **cli**: move the default queue depth out of the banner, and test it
- **server**: one finish-reason mapping, and a test for it
- **bench**: lift the table row out of runSuite so its two non-measurement shapes are testable
- **chat**: read the block-size check's window the way serve and bench do
- **engine**: drop ChatRenderer.Render's error, which no path can set
- **tokenize**: remove Tokenizer.Token, which no caller reaches
- **llama**: remove PagedKVCache.Bytes, which no caller reaches
- remove five accessors nothing calls
- **server**: remove a Stats method and two counters nothing reads
- **cli**: register shared flags once, and drop the zero-dependency premise
- **engine**: lift the chat template out of the server
- **llama**: give attention one implementation for both cache layouts
- use slices and range-over-int in the kernels
- **gguf**: replace typed accessors with generic methods

### Perf

- **kernel**: the parallel benchmarks were measured on a saturated machine
- **kernel**: the 1.18x does not reproduce here, and the last round's number was noise
- **kernel**: measure workPerWorker's claim, and say what it proves
- **kernel**: measure below minParallelWork, and say what that measures
- **chat**: the template lexer scanned the whole input once per tag
- **kernel**: split the transposed matmul by columns, not rows
- **server**: back off the idle pump instead of polling every millisecond
- **llama**: run prefill attention across workers
- **kernel**: tile the transposed matmul so a row of b is read once per tile
