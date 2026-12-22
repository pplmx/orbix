# Configuration

Every setting is a flag today; there is no config file. `ORBIX_MODEL` is the one
environment variable shared by every command, so a shell can point every command at the same
checkpoint. `serve` also reads `ORBIX_API_KEY` when neither `--api-key` nor
`--api-key-file` is given.

The GPU paths also read `ORBIX_CUDA_LIB_DIR` to resolve `libcublas.so.12` and `libnccl.so.2`
from a non-system toolkit or a mounted library directory; `ORBIX_CUBLAS_LIB` and
`ORBIX_NCCL_LIB` name the exact files and take precedence. The defaults are the bare sonames,
which is what the CUDA runtime image and a normal toolkit installation provide. `orbix gpu-info`
reports whether both images load.

**Figures marked "measured" in this document are snapshots, not thresholds.** They came from one
machine at one time and move with the checkpoint, the host's load and the allocator. What does
not move -- a default value, a bound, an arithmetic relation between two cells -- is stated as
such and has a test; the snapshots do not, and deliberately so: a guard that reddened when a
latency changed would redden on unrelated commits and then be skipped out of habit. To reproduce
one, run the command the paragraph names; the ones that quote a duration also name the flag
combination they used (`--blocks`, `--block-size`, `max_tokens`), enough to rebuild the setup.
Where a sentence gives a figure without a command, treat it as the shape to expect rather than a
target.

```bash
export ORBIX_MODEL=./models/llama-3-8b-q4_0.gguf
orbix serve --max-active 32 --policy shortest --blocks 2048 --block-size 16 --prefix-cache
```

Flags shared by every command that generates:

| Flag                       | What it controls                                                    |
| -------------------------- | ------------------------------------------------------------------- |
| `--model`                  | Checkpoint path; falls back to `ORBIX_MODEL`                        |
| `--max-tokens`             | Cap on generated tokens, not counting the prompt                    |
| `--workers`                | Kernel goroutines per batched pass; 0 means one per available CPU   |

Sampling, on `run` and `chat` only (the server takes these per request):

| Flag      | What it controls                                                       |
| --------- | ---------------------------------------------------------------------- |
| `--temp`  | Sampling temperature; 0 means greedy, which is the default             |
| `--top-k` | Top-k cutoff; 0 disables it. Applies only with `--temp` > 0            |
| `--top-p` | Nucleus cutoff in (0,1]; 0 disables it. Applies only with `--temp` > 0 |

Paged cache, on `serve`, `chat` and `bench`:

| Flag                       | What it controls                                                    |
| -------------------------- | ------------------------------------------------------------------- |
| `--blocks`, `--block-size` | Paged KV cache; without them each request reserves a whole context  |
| `--prefix-cache`           | `serve` and `bench`: reuse KV blocks across shared prompt prefixes  |
| `--no-prefix-cache`        | `chat` only: turn reuse off, which is otherwise on for a REPL       |

Reuse and device prefill share KV differently: the prefix index hands out host blocks, while
device prefill writes only the device copy. Under `--gpu-full` or a parallel mode a cache that
adopted whole host prefix blocks uploads the prefix to its device slot, runs the suffix through
device prefill, and writes the new positions back into fresh host blocks (the shared blocks are
never modified), so prefix reuse no longer forces the whole prompt onto the CPU. A cache without
an index keeps the ordinary GPU prefill path. See
[Performance](performance.md#gpu-batched-prefill).

`serve`, plus `--policy`, which `bench` takes as well:

| Flag                  | What it controls                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--max-active`        | Sequences advanced per round, and therefore the batch size; 8 by default, so `--max-queued` starts at 64. `--gpu-full` and the `pp`/`tp`/`dcp` paths allocate eight device KV slots per context, so values above 8 are rejected at startup rather than failing on the first over-capacity round (EP without `--gpu-full` has no device KV slots)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `--max-queued`        | Backlog accepted before new requests get 503; 0 means 8x max-active                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `--policy`            | Which sequences fill a round: `fifo`, `shortest`, or `fair`; `bench` accepts it too                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `--addr`              | Listen address; `:8080` by default, which is every interface, not loopback -- pass `127.0.0.1:8080` to keep it local. An empty value is refused before loading the model: `net.ResolveTCPAddr` resolves `""` to `:0`, which would listen on every interface at a random port                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `--log-format`        | Access log to stderr: `text`, `json`, or `off`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `--otlp-endpoint`     | OTLP/HTTP collector for traces; unset means no tracing. Must be an http(s) URL with a host and, when a port is given, a number in 1..65535; a query or fragment is refused because the exporter appends `/v1/traces` to the whole value and it would become part of the path. A URL password is sent as Basic authorization and masked (`user:xxxxx@`) in the banner and in flag errors. Validated before loading the model instead of dropping spans at send time                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `--shutdown-grace`    | SIGTERM/SIGINT drain time for in-flight replies; 5s, 0 means none. A stream still running at the cut ends with `finish_reason: "error"` naming the shutdown and no `[DONE]`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `--api-key`           | Require `Authorization: Bearer <key>`; repeatable or comma-separated. Unset means no authentication; `ORBIX_API_KEY` is the fallback only when neither key flag is set. `/healthz` and `/readyz` stay exempt, `/metrics` requires it                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `--api-key-file`      | File of API keys, one per line or comma-separated; mutually exclusive with `--api-key`; reloaded on SIGHUP and every 30s. A failed reload keeps the previous keys                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `--tls-cert`          | PEM certificate chain for HTTPS; must be paired with `--tls-key`. Unset means plain HTTP. Reloaded on SIGHUP and every 30s; a failed reload keeps the previous certificate                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `--tls-key`           | PEM private key matching `--tls-cert`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `--rate-limit`        | Per-caller requests per second; 0 (the default) disables limiting. The bucket is keyed by the API key's fingerprint, else client IP. A rate so small that the wait for one token exceeds what a `time.Duration` can hold reports the largest representable wait in `Retry-After` rather than wrapping to 1s                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `--rate-burst`        | Token-bucket burst in requests; 0 means one second of `--rate-limit`, at least 1, saturated at the largest `int` when the rate exceeds the `int` range. Needs `--rate-limit`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `--request-timeout`   | Per-request deadline (`30s`, `500ms`); 0 disables it. Expiry answers 504 and cancels the engine request; a stream already started ends with `finish_reason: "error"` and no `[DONE]`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `--quantized-weights` | `serve` and `bench`: keep 2-D Q4_0/Q8_0 matrices encoded instead of widening them. Less memory and, on the measured Qwen, faster decode; default off because only some tensor formats are kept. See [Performance](performance.md)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `--gpu-device`        | `serve` and `bench`: run single-row Q4_0/Q8_0 projections on this CUDA device; `-1` (the default) stays on the CPU. Implies `--quantized-weights`; load fails rather than falling back. Linux/amd64 only. See [Performance](performance.md)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `--gpu-fast`          | `serve` and `bench`: dequantize every 2-D matrix to FP32 in device memory and run single-row projections through cuBLAS. Requires `--gpu-device` or `--gpu-devices`; **not bit-exact** (tolerance compared). Without `--gpu-full` or a parallel mode, attention, prefill and batches stay on the CPU. See [Performance](performance.md)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `--gpu-full`          | `serve` and `bench`: keep device KV/attention on the GPU for up to eight live sequences, and on the dense single-device/PP/TP/DCP paths also keep RMSNorm/residual, qkv/o, the FFN and final norm/lm_head on the device. EP uses device attention/KV on rank 0 while its expert FFN stays on the owner ranks. The single-device path, PP stages, TP, DCP and EP use device attention for prefill (EP's selected experts stay on the owner ranks). `ORBIX_PREFILL_PROFILE=1` logs per-stage CUDA-event timings. Requires `--gpu-fast` and `--gpu-device` (or `--gpu-devices` + `--parallel`); not bit-exact; sampling remains on the host. Per-mode refused model features come from `orbix model inspect --gpu`; [CLI](cli.md#cli-reference) has the matrix and flag rules. TP device prefill requires NCCL; without NCCL TP prefills on the CPU and uploads KV. A prefix cache uploads blocks and prefills on the device. |
| `--gpu-devices`       | `serve` and `bench`: comma-separated CUDA devices for the parallel strategies, one rank/stage per device; Linux/amd64 only. Requires `--parallel pp`, `tp`, `ep` or `dcp`, and `--gpu-fast`; pp/tp/dcp also require `--gpu-full`, and ep accepts it to move attention/KV to rank 0; exclusive with `--gpu-device`. See [Performance](performance.md#pipeline-parallel) and [Tensor parallel](performance.md#tensor-parallel)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `--parallel`          | `serve` and `bench`: multi-device strategy; `pp` (pipeline stages), `tp` (q-head and FFN shards; NCCL all-reduce when libnccl.so.2 is present, host fallback otherwise), `ep` (expert-parallel FFN on a mixture-of-experts checkpoint; router stays on the CPU, attention/KV on the CPU by default and on rank 0 with `--gpu-full`; grouped NCCL Send/Recv between rank 0 and each owner when libnccl.so.2 is present, host dispatch fallback otherwise), or `dcp` (evenly split the KV heads across ranks for long contexts; needs q/KV heads divisible by the rank count and `libnccl.so.2`); requires `--gpu-devices`                                                                                                                                                                                                                                                                                                   |

The three key sources are exclusive: `--api-key` (repeatable or comma-separated),
`--api-key-file`, or `ORBIX_API_KEY` when neither flag is set. The file form is what a running
server reloads: SIGHUP forces an immediate re-read, and the process also checks every 30 seconds
(the interval is fixed; there is no separate flag) by mtime, size and resolved symlink target, so
a Kubernetes Secret's `..data` swap is noticed. The ticker is not started when neither a key file
nor a TLS pair is configured. Windows has no SIGHUP, so rotation there is the 30-second poll
alone. `--api-key-file` lists plain keys only: there is no per-key scope or quota syntax. An
authenticated access-log record carries `key_fingerprint`, the first 16 hex characters of the
key's SHA-256, and the rate-limit bucket for a key uses the same fingerprint as its identity;
the key itself is never logged or stored in the bucket table.
The parsers trim whitespace and accept newline or comma separators; an empty file, a file with no
non-blank key, or a failed read at startup refuses to start, naming the path. A failed reload
logs the reason and keeps the previous keys. The TLS pair reloads the same way: a successfully
parsed pair replaces the certificate for new connections, and a bad pair keeps the old one.
`/healthz` and `/readyz` remain exempt from authentication and rate limiting.

`healthcheck`:

| Flag        | What it controls                                                                                    |
| ----------- | --------------------------------------------------------------------------------------------------- |
| `--addr`    | Base URL of the server to probe. Takes a URL, not the bare host:port `serve` listens on             |
| `--timeout` | How long the whole probe may take; 3s by default                                                    |
| `--quiet`   | Print nothing on success, leaving the exit status as the answer -- what a `HEALTHCHECK` wants       |

`model inspect` and `version`:

| Flag     | What it controls                                                                                 |
| -------- | ------------------------------------------------------------------------------------------------ |
| `--json` | Machine-readable output instead of the tables. Non-finite floats become strings; see docs/cli.md |

`run` and `chat` conversation options:

| Flag       | What it controls                                                                 |
| ---------- | -------------------------------------------------------------------------------- |
| `--ctx`    | `run` only: context length; 0 uses the model's trained window, larger is refused |
| `--seed`   | `run` only: sampling seed; no effect without `--temp`                            |
| `--stats`  | `run` only: timings and token counts to stderr                                   |
| `--echo`   | `run` only: print the prompt before the generated text                           |
| `--stdin`  | `run` only: read the prompt from standard input instead of the arguments         |
| `--system` | `chat` only: system prompt for the session                                       |

`bench` workload:

| Flag            | What it controls                                                                                                                                                                                                |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--concurrency` | Requests in flight at once                                                                                                                                                                                      |
| `--requests`    | Requests per measurement                                                                                                                                                                                        |
| `--prompt`      | Prompt text for the measurement. It must encode to at least one token: on a model with no BOS id an empty prompt is refused before loading the model, naming `--prompt`, on both the single and `--suite` paths |
| `--suite`       | Run every scenario as one table; fixes the flags it would ignore                                                                                                                                                |
| `--repeat`      | With `--suite`, samples per row: median plus the spread it saw                                                                                                                                                  |

Every one of these is registered once in `cmd/orbix/flags.go` when several commands share it, so
the wording is the same wherever it appears. `orbix <command> -h` prints the same list with the
per-command defaults. `chat`, `serve` and `bench` take no positional argument: a stray word is
refused before the model is loaded, and the error also names any flag that landed behind it,
because Go's flag parser stops at the first non-flag and would otherwise run the command with
the defaults for everything after it.

`--block-size` above the model's context is refused when reuse is on: prefix reuse matches whole
blocks, so a block the context can never fill is never published and `--prefix-cache` would reuse
nothing. `serve` and `bench` refuse it when `--prefix-cache` is given, and `chat` refuses it
always, because chat enables reuse by default rather than on request.

The same rule bites at the other end, and it is the one that surprises people: **a prompt shorter
than one block is never reused**, however many times it is sent. Measured with `--block-size 16`,
each prompt sent twice in a row against its own fresh server, reading
`orbix_prefix_positions_reused_total` before and after. The threshold is counted in **tokens**, not
words, and both columns are given because a word count alone cannot be reproduced: how many tokens
a word becomes depends on the tokenizer's merge list.

| Prompt tokens | Prompt words | Reused positions added by the two requests |
| ------------- | ------------ | ------------------------------------------ |
| 3             | 2            | 0                                          |
| 14            | 7            | 0                                          |
| 16            | 8            | 16                                         |
| 27            | 8            | 16                                         |
| 68            | 20           | 64                                         |
| 136           | 32           | 128                                        |

This table replaces an earlier one that listed words only. Four of its five rows were right about
the shape and none could be reproduced from what it printed -- including one that said 8 words
reused 0, where `a b c d e f g h` is exactly 16 tokens and does reuse: `rememberFullBlock` publishes
when `(pos+1)%block == 0`, so a prompt that fills the block exactly is the first that gets one.

Nothing is published until a whole block of the prompt has been consumed, so a short system
prompt costs a full prefill on every turn. `orbix_prefix_positions_reused_total` staying at 0 is
the symptom, and a smaller `--block-size` is the fix -- not a larger one, which raises the
threshold.

The rule holds on a real checkpoint as well as in that table, which was taken from a fixture.
Measured on gemma-3-270m-it-Q8_0 with a 30-token prompt sent twice, varying only `--block-size`:

| `--block-size` | Reused positions |
| -------------- | ---------------- |
| 8              | 24               |
| 16             | 16               |
| 32             | 0                |
| 64             | 0                |

The same 30 tokens reuse whole blocks up to the prompt's tail -- 24 at a block size of 8, 16 at 16 --
and none above the threshold, for the reason the paragraph gives: at 32 the prompt never fills a
block, so nothing is ever published.

How much is reused does grow with the prompt, in whole blocks. Measured on the same checkpoint with
`--block-size 16`, a fresh server per row, the same prompt sent twice, and the counter read across
the second request only:

| Prompt sent | Second request reused |
| ----------- | --------------------- |
| 1 sentence  | 0 positions           |
| 3 sentences | 16                    |
| 6 sentences | 48                    |
| 12 sentences| 112                   |

One sentence is about ten tokens, so it fills no block and reuses nothing -- the rule at the top of
this section. At that rate the count starts moving at two sentences, the first length whose whole
blocks are not empty, and it keeps moving: the reused positions are the whole blocks below the
prompt's tail, so a longer prompt reuses more and the ceiling is the prompt length rounded down to
a block boundary. The table's smallest moving row is three sentences, which is where the
measurement started; it is not the first length that moves.

Throughput barely moves across these values, measured on stories15M-q4_0 with eight requests at
concurrency four: 413.7 tok/s at a block size of 8 down to 406.4 at 64, a spread smaller than the
run-to-run noise. `--block-size` is a cache-granularity setting, not a throughput one.

With reuse off the combination is accepted, and deliberately so: a block larger than the context
is then just a pool with one block in practice, which serves text correctly. Measured on a
64-position fixture with `--blocks 8 --block-size 128`: `serve` and `bench` start, while the same
invocation with `--prefix-cache` answers "use --block-size 64 or less".

`--prefix-cache` holds blocks, not just references to them. Every block the index remembers is
retained until its entry is evicted, and there are two eviction triggers, not one:

- when the index reaches its own bound of 1024 entries, it gives up the end of a chain;
- when the pool runs out of free blocks, `BlockPool.acquire` evicts remembered prefixes before
  reporting exhaustion, because a cached prefix is a speculation about the future while an
  allocation is not.

The second is what produces the floor measured below: a pool smaller than the index's bound
fills with remembered prefixes, and then every new allocation trades one of them away.

Measured on a 48-block pool with distinct prompts: 46 blocks free at the start, 26 after 100
requests, and **1 after 200, where it stays**. Adding the pool's whole size back as `--blocks`
moves that floor up but not away, and a prompt too short to fill a block contributes nothing to
it -- shares are only remembered once a block is full.

The practical reading: `--blocks` for a `--prefix-cache` deployment is the working set for
in-flight requests *plus* whatever the index retains, so sizing it for concurrency alone leaves
the floor near a handful of blocks. Requests still complete at that floor because eviction frees
what they need -- measured, a 202-position prompt with a 32-token budget still answered `200`
against a pool showing one free block -- so the failure is exhaustion on a request larger than
the pool can ever hold, which is refused with a 400 naming both counts.

`--max-tokens` accepts 0 only on `run`, where "prefill and print nothing" is a result. On the
others the flag is refused, and the reason is what the flag means rather than what the protocol
can carry: `serve --max-tokens` sets the budget for requests that *omit* `max_tokens`, and
`server.Config` reads a zero `MaxTokens` as "use 256" (a zero `ContextLen` uses the model's
window). Accepting 0 there would therefore configure a 256-token default while the operator
wrote 0 -- the silent substitution the check exists to prevent. Negative values are refused
everywhere, including `server.Config`'s `MaxTokens` and `ContextLen`: `server.New` rejects them
by field name and value rather than folding them into the defaults. A `ContextLen` above the
model's own window is rejected too, naming both lengths: the engine caches and rope tables are
sized from the model, so a longer server window only deferred the refusal to request time. A REPL
turn generating nothing answers with an empty line, and a benchmark of zero tokens is not a
measurement.

A request's own `max_tokens: 0` is a different thing and is served: the field is a pointer on the
wire, so an explicit zero is distinguishable from an absent one, and the reply comes back empty
with `finish_reason: "length"`. That rule is in
[Usage](usage.md#serve-a-gguf-model), which covers the request fields.

A config file is a decision this project has not made, not a gap waiting to be filled. The
roadmap in the performance page is a reading order and is complete; this sentence used to
say a config file was "on the roadmap", which pointed at a list that never contained one.
The reason there is no such file is recorded in `AGENTS.md`'s dependency table: one
environment variable and zero configuration sources is why viper and Koanf were not adopted,
and a config file would give those decisions a different answer rather than merely adding a
feature.

`--policy` needs a reason rather than a definition. `fifo`, the default, is submission order.
`shortest` takes the least remaining work first, which keeps a queue of mixed-size requests from
being dominated by its longest member, and reorders without bounding anything. `fair` takes
whichever sequence has gone longest without a turn, and is the one with a bound to quote: no
sequence waits more than about `len(active)/MaxActive` rounds in a row. That makes it the choice
for a long-running server, and the reason it is not the default -- a bound is only useful if the
operator asked for it.

What the three do to one queue -- `MaxActive 1`, four requests budgeted 16, 8, 4, 2 in submission
order, as the round each got its first token. Three runs each, because the exact numbers are not
stable to the round: a token that arrives in the same round as the submit returns can be counted
either side of it.

Re-measured 2026-11 with `go test -run
TestShortestServesTheShortestFirstWhateverTheSubmissionOrder -v ./internal/engine/`, three runs, all
three identical:

| Policy     | First-token rounds |
| ---------- | ------------------ |
| `fifo`     | `2, 19, 28, 33`    |
| `shortest` | `19, 10, 5, 2`     |
| `fair`     | `5, 6, 7, 8`       |

Those are one round earlier in nine of the twelve positions the two tables share, against that
table's first run: `fair`'s third request is two rounds earlier, and `fifo`'s third and
`shortest`'s fourth match exactly. Against its second run the differences are one round in ten of
twelve, with two exact matches and nothing two apart. The same three runs on this host give the
same numbers each time rather than drifting, so the offset is a shift in the level rather than a
rule about it. What changed between the two measurements is not recorded -- a different host, or an
engine change since -- so treat the offset as a reminder that these are counts of rounds rather
than a figure to match.

What the table is for holds either way. `fifo` increases, `shortest` reverses that order so the
two-token request moves from round 33 to round 2, and `fair` gives each request exactly one turn
before anyone gets a second.

| Policy     | First-token rounds                | What it did                                           |
| ---------- | --------------------------------- | ----------------------------------------------------- |
| `fifo`     | `3, 20, 28, 34` / `2, 20, 29, 34` | served in submission order                            |
| `shortest` | `20, 11, 6, 2` / `20, 10, 6, 3`   | inverted: the 2-token request goes from last to first |
| `fair`     | `6, 7, 9, 9` / `6, 7, 8, 9`       | one turn apiece first, then round-robin               |

The ordering is what the table is for, and it is identical in every run: `shortest` inverts
`fifo` exactly, and `fair` gives all four a turn by round 9 where `fifo` reaches the fourth at
round 34. Two entries share a round under `fair` because a round admits more than one sequence
once each has had a turn.

These were reproduced from the engine directly rather than through `orbix bench --suite`: that
suite's policy rows submit two requests (one 60-token, one 3-token) and report a first-token
latency in milliseconds, which answers a different question. The numbers here are rounds, on the
four-request queue above.

Rounds are the unit the engine schedules in; what an operator waits is wall-clock, and the gap
there is larger than the round numbers suggest. Measured on Llama 3.2 1B with `--max-active 1`
and a 60-token request already running, a second request budgeted 4 tokens waited:

| Policy     | Wait for the short request |
| ---------- | -------------------------- |
| `fifo`     | 5230, 5105, 5066 ms        |
| `shortest` | 544, 422, 761 ms           |

A median of 5105 ms against 544 ms is 9.4 times, and no run of one policy came within six times
of any run of the other. The mechanism is the same as the round table: under `fifo` the short
request sits behind the full 60 tokens, while `shortest` picks it at the next scheduling
decision and finishes it in a handful of rounds.

These numbers were re-taken on an idle host after an earlier attempt on a loaded one, and the
comparison is worth recording because of how much the environment moved. The same measurement
under a load average near 100 gave 5820-8365 ms against 776-942 ms: 9.5 times by median where
the idle host gave 9.4, while the individual figures ran 14% to 73% high. The ratio is the
property; the milliseconds are the machine. Take the ordering from this page and re-measure the
timings on the host that will run them.

The rounds in the table above are the load-independent statement. The timings are here to show
that a round is not a fixed amount of time, and that a queue reordered by remaining work is felt
in seconds rather than in scheduling bookkeeping.

The two cache layouts differ in what they reserve. A contiguous cache reserves the whole context
for every accepted request on arrival: `context x KV width x layers`, times the active and queued
slots. A paged cache takes blocks as a sequence generates, so memory follows what is in flight.
The server prints the figure it computed at startup and warns past a gibibyte. It prints a
`weights:` line beside it for the part that exists before any request arrives -- see
[the weights section](#the-weights-are-held-as-float32-by-default-which-is-the-memory-figure-to-plan-with),
which is usually the larger of the two.

Three capacity failures look alike from the client and are not the same, so they are answered
differently:

| What happened                                          | Answer                         | What a client does |
| ------------------------------------------------------ | ------------------------------ | ------------------ |
| The backlog is full (`--max-queued` reached)           | `503` + `Retry-After`, at once | back off and retry |
| A running sequence cannot get a block it needs         | `503` + `Retry-After`          | back off and retry |
| The request needs more blocks than the pool ever holds | `400`                          | shorten it         |

The `503` for an exhausted pool carries the cache's own geometry -- "N blocks of M positions"
-- and a sentence naming the levers: a larger `--blocks`, a smaller `--block-size`, fewer
concurrent requests, or a shorter prompt and `max_tokens`. The geometry is what an operator
raises the flag against; the levers are what a client can act on when it cannot change the
deployment. A message with only the first half tells a caller something went wrong without
telling them what changed.

The first is answered immediately rather than after a wait -- measured, 15 ms for a request
arriving against a one-slot server whose single queue place was taken. Queueing it behind work
that is already queued would only lengthen every client's timeout for an answer that is known
now. Measured with `--max-active 1 --max-queued 2`: three requests accepted (one running, two
waiting) and the next two refused with `engine: too many requests waiting (2 queued for 1 active
slots)`.

A paged server answers `503` with `Retry-After` when a *running* sequence cannot get the block
it needs, which is a capacity signal a client or proxy should back off on. A request that
merely arrives while the pool is empty is not refused: it is admitted and waits for blocks to
come back, because every active sequence advances one token at a time and releases the blocks
of a finished one. Measured with four blocks and four concurrent requests: `orbix_kv_pool_free`
read 0 while a fifth request needing two blocks answered 200.

That wait is latency, and it is the thing to size `--blocks` for. On the same saturated server
the fifth request took 3.62 seconds to answer, against 1.79-2.06 seconds for the same request
on an idle one -- so about 1.7 of those seconds were spent waiting for a block, queueing behind
four 20-token requests that each held one to completion. A deployment whose latency budget
cannot absorb that needs more blocks, not a different policy: no scheduling rule makes a block
available sooner.

The base figure is worth seeing too. Two seconds for 20 tokens on Llama 3.2 1B is the engine's
own speed on this host -- 9.6 tok/s measured with `run --stats` on the same checkpoint -- not
overhead the pool introduced.

The 503 is not the answer for a request whose own prompt and budget need more blocks than the
pool holds at all: nothing another request finishes makes room for it, so retrying only repeats
the answer. That case is refused up front with a `400` whose message names both counts -- what
the request needs and what the pool has -- and suggests a shorter prompt, a lower `max_tokens`,
or a larger `--blocks`. Measured on the 256-position fixture with `--blocks 2 --block-size 16`:
a 29-token prompt asking for 4 tokens is 33 positions, returns `400` "needs 3 KV cache blocks
... but the pool holds 2", while a 26-token prompt against the same idle server returns `200`.
The boundary is where `ceil(positions/16)` puts it: 32 positions fit two blocks, 33 need a
third. Before that check existed the request got `503 Retry-After: 1` on every retry, with
`orbix_kv_pool_free` sitting at 2 the whole time.

A streaming request cannot be told any of that. Its `200` and its headers are gone before the
pool runs out, so the failure arrives in the stream as a chunk with `finish_reason: "error"`
and the reason in a top-level `error` field -- no status code and no `Retry-After`, and a
client cannot tell a temporary capacity problem from a permanent one without reading the
message. This is the SSE format's constraint rather than a choice, which is why the refusal
counters still move on that path: `orbix_requests_refused_pool_total` is the only signal that
survives, and leaving it out made a streaming deployment report no capacity problem at all
while refusing every request.

`--workers` divides one batched pass across goroutines. What bounds its usefulness is the number
of independent outputs in a pass, not the number of sequences: a matvec splits by output row, so
a batch has one row per sequence, while the transposed products split by output *column*, and a
decode step has thousands of those whatever the batch size. On a 128-core host with eight
concurrent requests, 349.6 tok/s at 8 workers, 536.6 at 32, 543.9 at 128 -- a real knob below 32
and flat above it, so the default of one per CPU sits at the safe end.

On one stream instead of eight: stories15M q4_0, 128 tokens from one prompt, 64.2-65.1 tok/s at
one worker against 228.7-236.2 at 32 (3.51x-3.68x).

The synthetic fixture from `just fixture` reaches 1.35x -- the ratio of the three-run means below --
and the reason is the opposite of "large projection": its vocabulary is 363 tokens wide, so its
output projection is 363 x 256 = 92928 multiply-adds. `parts()` returns
min(workers, work/16384), which caps the split at 5 for that size -- `--workers 128` runs five
parts, so every worker count from 5 up measures the same. The medians move further (1.38x) because
the 32-worker runs spread more than the one-worker ones, which is the reason to quote the means.

Measured with `orbix run --model .cache/stress.gguf --workers N --max-tokens 128 --stats`: one worker 712.4, 714.0, 709.5 tok/s; 32 workers 982.3, 990.7, 902.0.

An earlier version of this paragraph said the fixture reaches 3.9x "because its projection is large next to the per-round overhead". That was the opposite of true and nothing checked it; it is left here as a reminder that a comparison across two models needs the same measurement on both.

Above 32 the plateau is flat measured four ways, not two: 64 greedy tokens from one prompt on the
same checkpoint took 245-256 ms at 32 workers, 240-255 ms at 64, 234-247 ms at 96 and 243-253 ms
at 128 over two runs each -- overlapping ranges, with no trend in the worker count. Raising the
default would buy nothing on a wide host, which is why it stays at one goroutine per CPU.

"One per CPU" is `runtime.GOMAXPROCS(0)`, not the host's core count, and the two differ wherever
a CPU quota is set. Measured in a scope limited to four CPUs of a 128-core host: `NumCPU` still
reported 128 while `GOMAXPROCS` reported 4. So a container gets four workers by default rather
than a hundred and twenty-eight competing for four cores -- which is the useful behaviour, and
worth knowing before reading the worker figures above as if they applied to a capped pod.

The default is also the best value there, not merely a safe one. In the same four-CPU scope,
stories15M q4_0 with 64 greedy tokens:

| `--workers` | tok/s (two runs) |
| ----------- | ---------------- |
| 1           | 66.6, 66.4       |
| 2           | 120.7, 121.2     |
| 4 (default) | 192.3, 193.2     |
| 8           | 196.2, 194.7     |

Scaling rises to the quota and flattens past it -- 1.82 times at two workers and 2.90 at four,
not the 2x and 4x a linear reading would predict, because the kernels have a serial part and
because four jobs on four CPUs still contend. Eight workers, twice the quota, land 1-2% above
four: inside the spread between runs, so the plateau is flat rather than falling. The automatic
value sits on that plateau rather than inside the climb, which is the property that matters.
`--workers 0` and an explicit `--workers 4` measured 189.4 and 192.3 -- the same within
run-to-run noise, which is what "0 means GOMAXPROCS" should look like.

For scale: the 128k-window Llama 3.2 checkpoint reserves 8 GiB per request that way, against
32 MiB for the synthetic fixtures -- 4096 x 4 x 2 x 128 x 2 x 4 = 33554432 bytes. An earlier
version said 32 KiB, off by the 1024 between the two units; nobody recomputed it because the
sentence only exists to say "much smaller". Any model with a long window should be run with `--blocks`.

That 8 GiB is `window x layers x kv_heads x head_dim x 2 x 4` = 131072 x 16 x 8 x 64 x 2 x 4
= 8589934592 bytes. The factors are written in that order deliberately: an earlier version
of this line ended `x 16` with the 16 meaning layers, right after a paragraph about
`--block-size`, where a trailing 16 reads as a block size.

## The weights are held as float32 by default, which is the memory figure to plan with

The KV cache is not the only resident cost, and on a small quantized model it is not the
largest one. `llama.LoadWeights` widens every tensor into a `[]float32` once at load, so the
forward pass works in plain floats and never decodes a block again. The consequence is that
resident memory follows the model's **parameter count**, not its file size: 4 bytes per
parameter, whatever the file was compressed to.

Measured peak RSS, one request, `orbix run --max-tokens 1`:

| Checkpoint                  | File    | Parameters | Peak RSS | File x |
| --------------------------- | ------- | ---------- | -------- | ------ |
| stories15M Q4_0             | 18 MiB  | 24.4 M     | 136 MiB  | 7.6    |
| Llama 3.2 1B Q2_K/Q3_K/Q4_K | 553 MiB | 1.24 B     | 5.3 GiB  | 9.8    |
| TinyLlama 1.1B Q2_K         | 461 MiB | 1.10 B     | 4.3 GiB  | 9.5    |
| Qwen2.5-0.5B Q8_0           | 644 MiB | 494 M      | 2.87 GiB | 4.6    |

The exact resident figure is four bytes times the parameter count, which is the column to
read; the file-size column is there only to show how little it predicts.

`serve --quantized-weights` (and `bench --quantized-weights`) keeps 2-D Q4_0/Q8_0 matrices in
their encoded block form instead, decoding each block inside the multiply, and keeps a 3-D
Q4_0/Q8_0 expert stack encoded by splitting it into one matrix per expert when each expert's
rows are block-aligned. It is off by default because other formats, F32 tensors and
non-block-aligned stacks still widen, and load is slightly slower; [Performance](performance.md)
has the measured table and the command. A one-sequence quantized `DecodeStep` also uses a spinning
session-scoped worker group: it roughly halves wall time at about twice the CPU time per token.
Plain CPU batches of two or more and the float32 path do not use it; EP batch decode does (see
[Performance](performance.md#ep-batched-decode-in-a-kernel-session)). `--workers` caps the
session participants.

`serve --gpu-device N` and `bench --gpu-device N` move the same single-row projections onto
CUDA device `N`. `-1` is the default and means every path stays on the CPU; `0` is a real device
and not a second spelling of off. The flag implies `--quantized-weights`, because the device
consumes the encoded matrices the fused path keeps, and it is linux/amd64-only. There is no
silent fallback: a missing driver, an unusable device, a PTX load failure or a checkpoint with
no encoded matrices stops the load with an error naming the device. Prefill and batches of two
or more stay on the CPU. A device process skips the quantized decode's spinning session only when
every encoded matrix is on the device; a selective upload keeps the session for the projections
that remain on the CPU. The device path is opt-in because it was
measured, not because it is presumed faster: on Qwen2.5-0.5B Q4_0 the one output projection the
size floor selects measured about 15% faster for a single stream, while broader uploads are
slower. [Performance](performance.md) has the numbers.

`--gpu-fast` is the second, larger opt-in. It dequantizes every encoded matrix to FP32 once,
keeps the copies in device memory (2.35 GiB for Qwen2.5-0.5B) and sends every single-row
projection through cuBLAS; attention, normalization, sampling, prefill and batches stay on the
CPU. It requires `--gpu-device` and is explicitly **not bit-exact**: FP32 weights plus cuBLAS's
accumulation order differ from the exact row dot, and the tests compare with a 1e-3 relative
tolerance. The exact row-dot path is unchanged and remains the default. Measured on
Qwen2.5-0.5B Q4_0 with parallel attention and concatenated qkv/gateup groups, the fast path
reaches about 87.5 tok/s at 128 workers and 92.3 at 32, against a 55 tok/s CPU session; the
2x-old-CPU / 86 tok/s target is met. The
[performance page](performance.md#parallel-single-stream-attention) has the breakdown. Unlike libcuda, the
distroless container image does not contain `libcublas.so.12`: run it on a host with the CUDA
toolkit, or mount the library into a derived container image, or the fast path fails at load.

**The `--max-tokens 1` in the caption is part of the measurement, not a throwaway.** The KV cache
grows with what is generated, so a longer budget peaks higher: re-measured 2026-11-29 on the
stories row, `--max-tokens 1` gave 134/137/138 MiB over three runs (the table's 136 MiB sits in
that range) while `--max-tokens 200` gave 143 MiB. The second reading is not 200 tokens: this
checkpoint's window is 128 positions, so the run says "200 exceeded the 126 positions left, so at
most 126 tokens will be generated" and generates 126. The cache is therefore bounded by the window
and not by the budget, which is what caps the difference here at 5 MiB -- 143 against the highest
of the three short runs, 138; against the table's 136 the gap reads 7. A larger window would show
a larger one. A reader planning resident memory for long generations should add the KV figure from
the section above rather than reuse this column.

Do not try to derive one from the other by a single ratio. Radically compressed files grow more (TinyLlama 1.1B
Q2_K is 3.5 bits per weight over the whole file and expands 9.5x) and lightly compressed ones
less (Qwen2.5-0.5B Q8_0 is 10.9 bits and expands 4.6x), but neither is
`32 / bits_per_weight`, because every file also carries
tensors that were never quantized -- the per-layer norms and often the output projection are
F32 already and do not grow at all. Applying `32 / bits_per_weight` to the four rows gives
5.2x, 8.6x, 9.1x and 2.9x where 7.6x, 9.8x, 9.5x and 4.6x were observed. All four are
under-predicted, by 32%, 13%, 4% and 36% respectively. The Qwen row is the one that shows the
effect most plainly: 10.9 bits per weight on disk but 494 M parameters, so roughly a tenth of
its parameters are stored as F32 and widen from 32 bits instead of 8.5.

Those four predicted figures are computed from the table by `32 / (size * 8 * 2^20 /
parameters)`, not remembered: an earlier version of this sentence gave "7.1x, 12.3x and
3.8x" against three of the four rows, and none of the three can be reproduced from the
sizes and parameter counts in the table above.

A 7B Q4_0 checkpoint is roughly 3.7 GiB on disk and needs about 26 GiB resident **for the
weights alone**, before any KV cache -- which is more than most hosts have. That is a property
of this design, not a misconfiguration, and it is why the project runs small checkpoints.

The weights-only figure is the round number `parameters x 4 bytes`: 7.6 B parameters (what the
Qwen2.5-7B family actually carries) comes to 28.3 GiB, and a checkpoint advertised as 7B ranges
from about 6.7 to 7.7 B, so 26-29 GiB is the band. The floor is rounded up: 6.7 B multiplies out
to 25.0 GiB, and a sizing figure that understates the need by a gibibyte is worse than one that
overstates it by that much. Measured calibration on this host: the
Qwen2.5-0.5B above is 494 M parameters, so 1.84 GiB of weights, and a single short request
peaks at 2.87 GiB -- the extra gibibyte is the contiguous KV cache reserving the whole context,
which is the second number to add rather than a rounding error.

A mixture-of-experts file is worth calling out separately, because its file size is the least
predictive of all: every expert is held even though only `expert_used_count` of them run per
token, and without `--quantized-weights` each expert is widened to F32. Measured on TitanML's
101 MiB Tiny Mixtral test file, which has 8 experts at 2 per token, the default startup banner
reports `weights: 942.1 MiB` -- nine times the file, and all of it resident for a model that
computes with a quarter of it. With `--quantized-weights` a block-aligned Q4_0/Q8_0 expert
stack stays encoded per expert, so that inflation shrinks to the encoded size of those stacks.

Planning a deployment means adding the two costs: the widened weights above, plus whatever
`--blocks` sets aside for KV. On Llama 3.2 1B the weights alone are 4.6 GiB
(1.24 G parameters x 4 bytes) before any cache exists, so the 8 GiB-per-request contiguous
figure further up is on top of that, not instead of it. The measured 5.3 GiB peak for that
model is those weights plus however many KV pages a single short request happened to touch --
the reservation is virtual, so a longer prompt makes the same server larger.

How virtual is worth a number, because the banner's arithmetic is alarming by design. On Llama
3.2 1B with the default slots it prints:

```text
kv cache:   contiguous, about 8.0 GiB per request, 576.0 GiB for 8 active + 64 queued
```

Measured on that server: resident memory was 5355 MiB with nothing in flight and 5445 MiB after
eight concurrent requests finished -- a 90 MiB delta against a 576 GiB figure, because Linux
commits a page when it is written and a four-token reply touches four positions of a 128k
window. The figure is what the address space would hold if every accepted request ran to the end
of its context at once; it is the right thing to size `--max-active` by and the wrong thing to
compare against `free`.

`--blocks` does not change that. The pool is sized ahead but committed lazily too: a server
reporting `paged, 4096 blocks x 16 positions, 4.0 GiB shared` sat at 5422 MiB with nothing in
flight and 5458 MiB after a 200-token request -- 36 MiB against a 4 GiB pool, because only the
blocks a sequence fills are ever written. What `--blocks` buys is a bound: the process cannot
exceed that pool however many requests arrive, where a contiguous cache reserves a whole context
per accepted request and the sum is the banner's figure.

Keeping the model in its quantized form and decoding per matmul would remove the expansion at
the cost of speed, since each weight would be decoded once per use rather than once per load.
That trade is not taken here: a decoder in the inner loop is a different engine, and this one
is written to be read.

## Tracing covers requests that reach the engine

`--otlp-endpoint` posts OTLP/HTTP+JSON to a collector. What arrives is one span per **sequence**,
and the attributes are the OpenTelemetry `gen_ai` ones plus a few of this engine's own, which split
the duration into the parts an operator has to tell apart.

One span per sequence rather than per request, because a request with `n: 3` is three sequences:
the server submits one per choice so they share a batch. `best_of` adds more, since its candidates
are sequences too. The spans of one HTTP request share `gen_ai.response.id`, and
`orbix.choice_index` is what tells them apart -- without it a trace reader could count three spans
and learn nothing from any of them. The attribute is absent when the request had a single sequence,
where an index of 0 would say nothing.

| Attribute                    | Meaning                                             |
| ---------------------------- | --------------------------------------------------- |
| `gen_ai.request.model`       | The name the request asked for                      |
| `gen_ai.response.model`      | The name this server answers as                     |
| `gen_ai.request.max_tokens`  | The budget the request asked for                    |
| `gen_ai.usage.input_tokens`  | Prompt tokens, counted after tokenization           |
| `gen_ai.usage.output_tokens` | Tokens actually generated                           |
| `orbix.queue_ms`             | Milliseconds from span start until work began       |
| `orbix.prefill_ms`           | Milliseconds from work starting until prefill ended |
| `orbix.decode_ms`            | Milliseconds from prefill until the span ended      |
| `orbix.choice_index`         | Which of the request's sequences this span is       |
| `orbix.choice_count`         | How many sequences the request generated            |

Measured against a live collector on Llama 3.2 1B with a 7-token prompt and `max_tokens: 8`:
`input_tokens` 7, `output_tokens` 8, `prefill_ms` 238, `decode_ms` 797.

The three do not sum to the span's duration. Each is truncated to whole milliseconds
independently, so the three truncations can lose up to 3 ms against the nanosecond timestamps on the
span itself -- measured on four requests against a live collector, the losses were 0.86, 1.37, 1.48
and 1.58 ms. Round rather than truncate does not fix it: three roundings lose up to 1.5 ms the other
way, and a trace reader comparing two spans cares about the direction being consistent rather than
about which one. Treat the parts as attribution -- which phase the time went to -- and the span's own
start and end as the total.

The three timing attributes are what make a slow answer attributable instead of a guess, and they
have to be three: the span starts when the request is submitted, so a request that waits for a slot
spends part of its span doing nothing, and measuring prefill from the span's start would make a
saturated server look like a slow model. `queue_ms` is that wait; `prefill_ms` and `decode_ms` are
measured from the moment the first forward pass began. Measured on the test fixture with one active
slot, a request queued behind a 2000-token prefill reports `queue_ms` 317, `prefill_ms` 0, while the
request that went first reports `queue_ms` 1, `prefill_ms` 316.

A request that never began — cancelled while queued, or failed before its first pass — reports its
whole lifetime as `queue_ms` and omits the other two, because those are the requests whose wait
matters most and reporting nothing would hide them.

There is one span per sequence, not one per scheduling round, so this is where the attribution
ends. The two views of the token counts agree: `usage.completion_tokens` in the response body
counts every sequence generated, and the sum of `gen_ai.usage.output_tokens` over a request's
spans is the same number. Measured with `n: 3` and `max_tokens: 4`, the usage block said 12 and
three spans said 4 each.

A request the server refuses before it reaches the engine produces **no span at all**. A pool
that cannot hold the request, a missing prompt, a bad sampler value: all are refused with a 400
and never become a sequence, so nothing is recorded. Measured on one server with one collector:
a request refused for needing 126 KV blocks from a 32-block pool posted nothing, while an
accepted request beside it posted its one span. Tracing is not an audit log, then;
`/metrics` counts refusals, and the access log records the status, but a per-request trace of a
rejected call needs one of those rather than this.

The exporter never blocks the request path. Spans are queued in memory and dropped when the
queue is full or a send fails, with `orbix_trace_spans_dropped_total` as the record. Measured
against a collector that accepted connections and never replied: ten requests stayed at about
20 ms each and the server kept serving; a 300-request flood across 16 clients still answered
every request and dropped 139 of 300 spans in one run and 235 in another. The count is a race
between the sender and the flood rather than a fixed number, so plan for a large fraction to be
dropped under load and read the counter rather than assuming a rate.
