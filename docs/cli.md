# CLI reference

`orbix chat` runs on a paged cache with prefix reuse, so each turn re-attaches the blocks the
previous one computed instead of prefilling them. Reuse is whole-block only, so a conversation
shorter than one block has nothing to attach -- `/stats` reports the positions actually reused,
which is 0 until the history outgrows a block.

**Figures marked "measured" in this document are snapshots, not thresholds.** They came from one
machine at one time and move with the checkpoint, the host's load and the allocator. What does not
move -- a status code, a header, a bound, an arithmetic relation -- is stated as such and has a
test; the snapshots do not, and deliberately so: a guard that reddened when a latency changed
would redden on unrelated commits and then be skipped out of habit. To reproduce one, run the
command the paragraph names, with the flags and checkpoint it names; where a paragraph gives a
figure without a command, treat it as the shape to expect rather than a target.

Measured 2026-11-29 on gemma-3-270m with `--max-tokens 6` and two turns: an opening message of
one word reports `reused: 0`, while a twenty-word opening reports `reused: 16` -- one block of
16 positions, which is the block size. A `--system` prompt has the same effect, since it is
present verbatim in every turn's prompt. The number is the answer to "did reuse happen", not a
measure of whether the flag is on: a two-turn session of short messages legitimately reuses
nothing, and reading that as a broken flag sends you looking in the wrong place.

`/stats` also reports the KV pool, `N of M blocks free (S positions each, T total)`, because
running out is one of two failures a session hits repeatedly, the other being the conversation
outgrowing the window. Both errors say retrying changes nothing and which flag is the way out.
The overflow advice separates the two ways to reach it: `/clear` helps when the history is
what outgrew the window, and does not when a single message -- usually `--system` -- never fit
it. Measured on the 128-position fixture with a 120-word system prompt: the first turn
overflowed at 131 tokens and `/clear` followed by the same input overflowed again, because the
system prompt is re-sent every turn.

Each of those is explained in full once per conversation; every later attempt in the same
conversation prints the numbers and `(unchanged; /clear starts over)` instead of repeating the
paragraph, and `/clear` restores the full version for the next one. The rule covers both
failures, since both repeat until the conversation is cleared. Measured before it: 40 inputs
against the 128-position fixture produced 34 copies of the overflow paragraph, and eight inputs
against `--blocks 4` produced six copies of the pool one.
The total is there because the free count alone misleads: a session refused every turn may show
all blocks free, meaning the request is larger than the pool can ever hold.

`/clear` forgets the conversation and nothing else. Published blocks stay in the prefix index,
so the next prompts still attach what they share with the old history -- which is what makes it a
way out of a full window rather than a fresh start.

A turn the window cut short says so, once per conversation: `(the 128-token window is full, so the
128-token budget was cut to 104; /clear or lower --max-tokens)`. Without it a cut reply is
indistinguishable from one the model ended itself, since both stop mid-sentence. The note is
printed once rather than under every later turn, because the limit is a property of the
conversation and every turn after the first cut runs into it; `/clear` resets it with the
conversation, so a fresh conversation that gets cut again says so again. `run --stats` prints
the same figures as a `note:` line, and `bench` reports them in its `NOTE` column.

The Status column names the release each command ships in. Four have been tagged (`v0.1.0`,
`v0.2.0`, `v0.3.0`, `v0.4.0`), so every release marker in the table below names a release that
exists; `gpu-info` arrived after the last tag and is marked `unreleased`. Every command in it
works today, and the marker says when it arrived rather than whether it is usable.

| Command                      | Description                                                                                                                                                   | Status     |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `orbix model inspect <path>` | Print GGUF metadata, tensor types, quantization, and whether this build reproduces the model's pre-tokenizer; `--gpu` adds the per-mode GPU capability matrix | v0.1       |
| `orbix run "<prompt>"`       | One-shot inference                                                                                                                                            | v0.1       |
| `orbix version`              | Print version and build info; `--json` for a machine-readable object                                                                                          | v0.1       |
| `orbix chat`                 | Interactive REPL with conversation history                                                                                                                    | v0.3       |
| `orbix serve`                | Start the OpenAI-compatible inference server                                                                                                                  | v0.3       |
| `orbix healthcheck`          | Probe a running server's `/healthz`; the probe for a container that has no curl                                                                               | v0.3       |
| `orbix bench`                | Run a built-in throughput/latency benchmark                                                                                                                   | v0.2       |
| `orbix gpu-info`             | Print the CUDA driver version and the devices it reports; `--json` for a machine-readable object                                                              | unreleased |

`orbix gpu-info` is an inventory command, not a model capability report: it reports what the
driver exposes and runs no inference itself; `orbix model inspect --gpu` (below) prints which
GPU modes a checkpoint passes. The optional device path is `--gpu-device` on `serve` and `bench`.
It prints one line per device -- index, product name, total memory and compute
capability -- and `--json` prints the same fields as an object. The memory figure is
`cuDeviceTotalMem`, which is the memory the driver makes available rather than the capacity on
the box, so it reads below a card's nameplate. The binding exists only on linux/amd64; on any
other platform, or on a host without libcuda, the command fails with that reason instead of
printing an empty device list, because an empty list would read as a working driver with no
cards.

`version` reports what `-ldflags` baked in at build time, which only `just build` and the release
workflow do. A binary from the README's `go install ...@latest` prints `orbix dev` with
`commit: none` and `built: unknown` -- those are the zero values of the injected variables, not an
error. The `go`, `platform` and `cgo` lines come from the runtime and are correct either way.

```bash
orbix run --model ./model.gguf "Once upon a time"
orbix run --model ./model.gguf --stats --max-tokens 64 "Explain KV caching."
orbix run --model ./model.gguf --workers 32 "Explain KV caching."   # see below on the ratio
orbix run --model ./model.gguf Once upon a time    # the same prompt, unquoted
orbix run --model ./model.gguf -- "-5 degrees outside"   # a prompt that starts with a dash
echo "Once upon a time" | orbix run --model ./model.gguf --stdin   # prompt from a pipe

orbix chat --model ./model.gguf

orbix bench --model ./model.gguf --concurrency 4 --max-tokens 32
orbix bench --model ./model.gguf --suite     # every scenario in one table

orbix model inspect ./model.gguf
orbix model inspect --gpu ./model.gguf          # per-mode GPU capability matrix
orbix model inspect --json ./model.gguf         # machine-readable; see the note on arrays below
orbix model inspect --gpu --json ./model.gguf   # adds gpu_modes and gpu_model_features
```

`orbix model inspect --gpu` is the capability matrix. It reads the checkpoint and reports one
row per GPU mode -- `gpu-device`, `gpu-fast`, `gpu-full`, `pp`, `tp`, `dcp`, `ep` and
`ep-full` -- with the CLI flags that select it, the checkpoint properties the mode refuses, and
whether this checkpoint passes those model gates. The refusal list and the verdict are built
from the same rules the load path runs, so a `compatible` row means the model gates pass and a
`refused` row names the first gate that fails; devices, `libcublas`/`libnccl` and free device
memory are checked at load and are not part of the matrix. The common feature set (attention
softcap, QK norm, post-norms, sliding windows, GELU) is printed once. `--json` adds `gpu_modes`
(each entry has `mode`, `flags`, `refuses`, `compatible` and, when refused, `reason`) and
`gpu_model_features`; without `--gpu` the JSON document keeps its five top-level keys. The
flags and per-mode behavior are described under `--gpu-full` below and
[Performance](performance.md#whole-layer-device-forward),
[PP](performance.md#pipeline-parallel), [TP](performance.md#tensor-parallel),
[DCP](performance.md#decode-context-parallel) and
[EP](performance.md#expert-parallel).

`bench --gpu-device N` prices the same run with the single-row Q4_0/Q8_0 projections on CUDA
device `N`; `serve --gpu-device N` serves them the same way. `-1`, the default, is the CPU path.
The flag implies `--quantized-weights`; on its own it changes only a one-sequence decode, with
prefill and batches of two or more on the CPU (under `--gpu-full` or a parallel mode the device
handles those too). It is linux/amd64-only and fails at load rather than falling back when the
device cannot be used. On the measured Qwen2.5-0.5B Q4_0 the one output projection it moves
measured about 15% faster for a single stream, while moving the feed-forward projections as well
is slower; [Performance](performance.md) has the numbers and why.

`--gpu-fast` is the larger opt-in: it requires `--gpu-device` (or `--gpu-devices` with a
parallel mode), dequantizes every 2-D matrix to FP32 in device memory and runs projections
through cuBLAS. It is explicitly **not bit-exact** -- the fast path is compared with a tolerance
while the exact row-dot path stays bit-identical and remains the default. On the measured
Qwen2.5-0.5B Q4_0, with parallel single-stream attention and concatenated qkv/gateup groups, it
reaches about 87.5 tok/s at 128 workers and 92.3 at 32 against a 55 tok/s CPU session, meeting
the 2x-old-CPU target; [Performance](performance.md#parallel-single-stream-attention) has the
breakdown.

`--gpu-full` is the opt-in that removes the CPU attention segment: it requires `--gpu-fast` and
`--gpu-device` (or `--gpu-devices` with `--parallel`), keeps device KV/attention on the GPU for up
to eight live sequences, and is explicitly **not bit-exact**. On the dense single-device path and
PP/TP/DCP it also keeps the whole layer (RMSNorm/residual, qkv/o, FFN and final norm/lm_head) on
the device; on EP rank 0 owns the device attention/KV while the expert FFN stays on the owner
ranks. It implements attention softcap (tanh(score/cap)*cap), Qwen3's per-head QK normalization,
Gemma's post-norms, per-layer sliding windows and the GELU gate; sampling remains on the host.
`orbix model inspect --gpu` lists which model features each mode refuses -- a dense
mixture-of-experts model outside EP, a head dim above 128 or not divisible by 4, and the
per-mode layer, FFN, expert and encoding requirements -- and whether a checkpoint passes them.
The dense
single-device path also prefills on the GPU, as do PP, TP, DCP and EP (EP's prefill runs each
layer's attention on rank 0 and each selected expert on its owner); a prefix-indexed cache uploads
its adopted whole host blocks into the device slot, runs the suffix on the device and writes the
new positions back into fresh host blocks.
TP device prefill requires NCCL; without NCCL TP prefills on the CPU and uploads KV. On the
measured Qwen2.5-0.5B Q4_0 the dense path reaches a median 285.9 tok/s single-stream and 309.8
tok/s for batch 8 at `--workers 32`; [Performance](performance.md#whole-layer-device-forward)
has the table.

`--gpu-devices 4,5,6,7 --parallel pp` splits the layers into contiguous pipeline stages, one
device each. Every stage uploads only its own projections and KV; the hidden row crosses stages
through host memory, so a single stream pays the pipeline bubbles rather than gaining throughput.
It still requires `--gpu-fast` and `--gpu-full`; the last stage owns the final norm and lm_head.
Batch decode overlaps one sequence per pipeline slot; see
[Performance](performance.md#pipeline-parallel) for the PP2/PP4 batch numbers and the per-card
memory split.

`--parallel tp` shards q attention heads (7/7 for TP2; 4/3/4/3 for TP4 when KV is split, else
4/4/3/3) and the FFN: each rank projects and attends only its local heads, uses the o columns for
those heads, and runs a local gate/up→SiLU→down shard. With NCCL the q-head split is
group-aligned, each rank keeps only the KV heads its q heads attend, and lm_head is split by
vocabulary; without NCCL the KV cache, KV projections and lm_head stay on rank 0/replicated. Two
NCCL in-place all-reduces per layer sum the attention and FFN partials, with host all-reduce as
the fallback when `libnccl.so.2` is unavailable.
With NCCL, prefill also runs on the device: each rank computes its q-head slice and local FFN
shard against its local KV (the full replicated KV unless NCCL splits it by KV head), and
all-reduces both partials per layer; rank 0 writes the logits. Without NCCL TP prefills on the
CPU and uploads KV. Decode queues a whole step in one dispatch and, for a batch, groups each
layer's all-reduce across the sequences: batch-1 measured TP2 266 tok/s and TP4 254 against 284
on one device (medians), and batch-8 measured 451 and 467 against 318, so TP is faster than one
card at batch 8; lm_head is sharded across the ranks when NCCL is present and the vocabulary
divides evenly. Prefill gains from the shard: at 4k, TP2 measured 448 ms and TP4 334 ms against
699 ms on one device. [Performance](performance.md#tensor-parallel) has the numbers, the
per-token all-reduce byte count, and the remaining work.

`--parallel dcp` is the decode-context-parallel path: ranks split the KV heads evenly (the
common case is two ranks, one KV head and the mapped q heads each on Qwen2.5-0.5B; four ranks
work when the model has at least four KV heads), the o partials are NCCL-all-reduced, and the
FFN/norm are replicated. DCP prefill also runs on the device with the same Q16/K32 FlashAttention
kernel and a per-layer o all-reduce; [Performance](performance.md#decode-context-parallel) has
the 4k/8k correctness and prefill numbers.

`--parallel` rejects any other value, including the retired `pcp` prototype; only `pp`, `tp`, `ep`
and `dcp` are accepted.

`--parallel ep` is the mixture-of-experts prototype: `--gpu-devices 4,5` gives each rank a
contiguous half of the experts. Encoded dense projections and lm_head run on rank 0's GPU; the
router, residual and sampling stay on the CPU. Without `--gpu-full` attention and its KV stay on
the CPU; with `--gpu-full` rank 0 owns the device attention kernels and up to eight device KV
slots, and its prompt prefill runs the attention half on rank 0 before each layer's selected
experts on the owner ranks (a prefix-indexed cache uploads its adopted whole blocks into the
device slot and prefills the suffix on the device). It
requires `--gpu-fast`. With `libnccl.so.2` present, rank 0 exchanges each expert's rows with its
owner through grouped NCCL Send/Recv on the primary context, and the banner names
`NCCL Send/Recv`; without the library the host routes each selected expert's input to its owner
instead and sums the returned hidden rows.
[Performance](performance.md#expert-parallel) has the TinyMixtral correctness/memory/throughput
data and the dispatch bottleneck.

A one-off `bench` prints `first token:` -- the same latency the suite's FIRST column reports --
and, when `--gpu-device` is on, a closing `gpu:` line with the device's dispatch, kernel and row
counts and the time it spent in jobs. Those are the counters a reader uses to confirm the
projections ran where the flags said, rather than inferring it from throughput.

An empty prompt is accepted by `run` and refused by `serve`, and the difference is deliberate.
`run ""` encodes to the model's BOS token alone -- `--stats` reports `prompt: 1 tokens` -- and
generates from there, which is a completion from scratch and a thing this command can do.
`serve` answers `400` with `missing_required_parameter` on `prompt`, because an HTTP request
whose prompt is empty or whitespace-only is a client that sent nothing, and generating a story
from it is work nobody asked for. `chat` sidesteps the question: a line that is empty or only
whitespace is skipped before it becomes a turn, so the model is never asked to answer nothing.

In the `--json` output a scalar keeps its GGUF type: integers stay numbers, strings stay
strings, booleans stay booleans, and a non-finite float becomes the string `"NaN"` or `"+Inf"`
because JSON has no token for either. An **array** does not: it is rendered as the summary string
the human table shows, such as `"[151936 string]"` for the token list of a Qwen2 vocabulary or
`"[262144 float32]"` for a SentencePiece model's scores. That is a count and an element type, not
the elements, which is deliberate for vocabularies whose token list runs to six figures -- but it
means a script that wants the entries cannot read them from this output, and `--json` is not a
full fidelity dump of the file.

Both examples are from checkpoints this repository was run against: `qwen2-tiny.gguf` gives
`[151936 string]` for `tokenizer.ggml.tokens` and `[151936 int32]` for `tokenizer.ggml.token_type`,
and `gemma-3-270m-it-Q8_0.gguf` gives `[262144 string]` and `[262144 float32]`. An earlier version
of this paragraph used `"[151387 uint32]"`, which no file here produces -- 151387 is the length of
the *merges* array, a string array, so the example paired a real count with the wrong element type
and neither checkpoint could have contradicted it.

`orbix model inspect` prints the GGUF layout readably. Its tables cut a metadata value or tensor
name at 60 bytes with a rune-safe `...`, since one long name otherwise pushes the later columns
off screen; `--json` carries the whole name. `--json` also keeps each value the type the file
declares, with two exceptions: a NaN or infinite float becomes the string `"NaN"`, `"+Inf"` or
`"-Inf"` because JSON has no token for either and one such key would otherwise fail the whole
document, and an array becomes a summary string like `"[151936 string]"` rather than a JSON array
-- see the note above on what that costs a script. A `general.name` or `general.architecture` that
is present but not a string prints `(unreadable: ...)` with the stored type and value instead of
falling back to the file's base name or `(unknown)`, which is reserved for a missing key.

`orbix bench --suite` prints every scenario as one table, pairing each mechanism with a control
row -- paged against contiguous, prefix reuse against none, shortest against FIFO -- so a
difference is attributable to that mechanism. How much reuse is worth depends on the mix: the
pair shares 41 prompt tokens against 8 generated, and raising `--max-tokens` dilutes the saving
because reuse does not touch generation.

The suite fixes the settings its rows compare -- concurrency, request count, admission policy,
cache shape -- so those flags are refused when `--suite` is given. `--model`, `--max-tokens`,
`--prompt` and `--workers` still apply: they describe the machine and the workload. So does
`--repeat`, which decides how many samples the `ELAPSED` column's median comes from and is the one
flag that changes the table's precision rather than its content -- with `--repeat 2` every row's
`NOTE` grows a `median of 2 runs for ELAPSED, spread N%` clause, which is how a reader can tell
whether a difference between neighbouring rows is larger than the run-to-run noise.

The median covers `ELAPSED` alone, and the clause says so because the rest of the row keeps the
first run's values. That matters most for `FIRST`: measured on qwen2 0.5B over three suite runs,
`ELAPSED` held within 5% while `FIRST` ranged 127 to 173 ms, so it is the column with the least
stability and the one the median does not touch.

One measurement, with everything needed to judge it -- stories15M q4_0, 41-token prompt, 8
generated per request, 8 workers, 128-core EPYC 7742, Go 1.27.3. A live run prints its own
conditions, so a table you produce can be compared against this one:

```text
SCENARIO         TOKENS  ELAPSED  TOK/S  FIRST  NOTE
single stream    8       78ms     102.3  41ms   baseline: one request, contiguous cache
batch x4         32      266ms    120.4  159ms  batched decode, contiguous caches
batch x16        128     1001ms   127.8  637ms  where batched decode stops scaling
paged x16        128     1015ms   126.2  651ms  same batch, block cache instead of whole-context reservations
prefix no reuse  32      317ms    101.0  42ms   four requests sharing one prompt, one after another, reuse off
prefix reuse x4  32      229ms    139.5  41ms   the same four one after another, reuse on
policy shortest  63      401ms    156.9  41ms   MaxActive 1, a short request queued behind a long one
policy fifo      63      415ms    151.7  401ms  the same queue without reordering
```

Those are medians of nine interleaved runs: a single run moves by more than the difference
between neighbouring rows.

**The absolute numbers are a snapshot from 2026-11-20 and have aged; the ratios are what the table
is for.** Re-running the same command on 2026-11-29 (same checkpoint, Go 1.27.4 rather than the
1.27.3 in the caption, three runs) put `single stream` at 180.0/189.7 tok/s and `batch x16` at
310.9/324.6 -- 76% to 85% faster than the recorded `single stream`, and 143% to 154% faster than
the recorded `batch x16`. The policy rows at the bottom of the table were not re-measured, so no
range covers them. What did not move is the comparison each pair exists to make: `paged x16` over
`batch x16` was 0.99 when written and 0.98 now, and `prefix reuse` over `prefix no reuse` was 1.38
and is 1.46. Read the pairs, not the columns; if you need a current absolute figure, run the
command, which prints its own conditions. The `NOTE` column in a live run is longer -- it also
reports the block pool's shape and the positions reused, trimmed here to fit.

`FIRST` is a latency of a different request depending on the row: on a throughput row it is
how long until *any* request produced a token, and on the two policy rows it is the **short**
request's own first token. Three rows need a word because their numbers look flat or backwards:

- **Paged vs contiguous** is a memory trade, and on this fixture it is not a throughput one: the
  same batch at the same speed, with 16 sequences sharing one pool instead of each reserving a
  whole context. **That is a property of the fixture, not of the layouts.** stories15M has a
  256-position window, so a contiguous reservation costs 3.5 MB per sequence and sixteen of them
  cost 57 MB -- nothing. On a model with a real window the same comparison measures both at once:
  measured 2026-11-29 on gemma-3-270m (32768 positions, 1.21 GB reserved per sequence, 19.3 GB
  for sixteen), `batch x16` reported 64.1 and 67.8 tok/s against `paged x16` at 91.9 and 91.5 --
  1.35x to 1.43x, in two runs of the same command. At that size the reservation is being faulted
  in and contended for, which is what the throughput is showing. Read the row as "the two layouts
  cost the same when the window is small enough that reserving it is free".
- **The policy rows do the same work and can exceed `--max-tokens`.** A policy reorders a fixed
  quantity of work, so `TOK/S` and `ELAPSED` there are machine load rather than a property of
  the scheduler. The round in `NOTE` is the property, and what it has to show is the ordering:
  under `shortest` the short request's first token arrives within the first handful of rounds,
  under `fifo` it waits behind the long one for a number of rounds that scales with that
  request's budget. The exact round is not worth comparing against a table -- measured
  repeatedly at `--max-tokens 60` on the 256-position fixture, `shortest` landed on round 3 or 4
  and `fifo` on 64 or 65, so the run-to-run noise is a round or two even on one machine. Read
  the two figures as "a few rounds" against "one round per token of the long request". The rows
  raise any budget below 60 tokens so there is a queue to order, which the `NOTE` says when it
  happens.
- **The prefix rows run their four requests one after another.** A concurrent burst prefills
  them together, so no request arrives after another cached its prefix. Both rows repeat the
  prompt until it spans two blocks, because a block is published only once its last position
  is written.

A row can show fewer tokens than its budget without being a measurement failure: the model
emitted its end-of-sequence token, and the `NOTE` column says so. A single measurement reports
the same kind of shortfall as a `note:` line for the case the suite cannot hit -- a window that
leaves less room than `--max-tokens` asks for -- naming both counts, because `finish: length`
reads as "the budget was reached" either way.

## Metrics

`orbix serve` exports these numbers over `/metrics` in Prometheus text format, so a suite's
baseline and a live deployment's behaviour are the same measurements:

```text
# TYPE orbix_tokens_generated_total counter
orbix_tokens_generated_total 6
# TYPE orbix_requests_queued gauge
orbix_requests_queued 0
# TYPE orbix_kv_pool_used_fraction gauge
orbix_kv_pool_used_fraction 0
```

The full set:

| Family                                         | Type      | Present when                    | What it says                                                                    |
| ---------------------------------------------- | --------- | ------------------------------- | ------------------------------------------------------------------------------- |
| `orbix_requests_submitted_total`               | counter   | always                          | Requests accepted into the engine                                               |
| `orbix_requests_finished_total`                | counter   | always                          | Requests that reached their end, whatever the reason                            |
| `orbix_requests_finished_by_reason_total`      | counter   | always                          | The same, split by `reason` label                                               |
| `orbix_tokens_generated_total`                 | counter   | always                          | Tokens the engine produced, including a cancelled stream's                      |
| `orbix_rounds_total`                           | counter   | always                          | Scheduling rounds that advanced at least one sequence                           |
| `orbix_prefix_positions_reused_total`          | counter   | always                          | Prompt positions served from a shared KV prefix                                 |
| `orbix_requests_active`                        | gauge     | always                          | Accepted and unfinished: advancing plus queued                                  |
| `orbix_requests_queued`                        | gauge     | always                          | Accepted requests waiting for a slot                                            |
| `orbix_round_max_active`                       | gauge     | always                          | Sequences a round can advance                                                   |
| `orbix_requests_refused_queue_full_total`      | counter   | always                          | 503s because the backlog was full                                               |
| `orbix_requests_refused_pool_total`            | counter   | always                          | Refusals because the KV pool had no room, in either delivery                    |
| `orbix_kv_pool_blocks`                         | gauge     | paged                           | Blocks in the shared pool                                                       |
| `orbix_kv_pool_free`                           | gauge     | paged                           | Unused blocks                                                                   |
| `orbix_kv_pool_block_size`                     | gauge     | paged                           | Positions one block holds                                                       |
| `orbix_kv_pool_used_fraction`                  | gauge     | paged                           | Share of blocks in use                                                          |
| `orbix_trace_spans_dropped_total`              | counter   | `--otlp-endpoint`               | Spans discarded, for any of the four causes the text names                      |
| `orbix_model_info`                             | gauge     | always                          | Constant 1, labelled `model` with the checkpoint being served                   |
| `orbix_gpu_matrices`                           | gauge     | GPU backend                     | Encoded matrices resident, per `rank` GPU context                               |
| `orbix_gpu_fast_matrices`                      | gauge     | GPU backend                     | Dequantized cuBLAS matrices resident, per `rank`                                |
| `orbix_gpu_weight_bytes`                       | gauge     | GPU backend                     | Encoded weight bytes resident, per `rank`                                       |
| `orbix_gpu_fast_weight_bytes`                  | gauge     | GPU backend                     | FP32 weight bytes resident, per `rank`                                          |
| `orbix_gpu_calls_total`                        | counter   | GPU backend                     | Device jobs handled, per `rank`                                                 |
| `orbix_gpu_kernels_total`                      | counter   | GPU backend                     | Kernels launched, per `rank`                                                    |
| `orbix_gpu_rows_total`                         | counter   | GPU backend                     | Output rows computed, per `rank`                                                |
| `orbix_gpu_device_ms_total`                    | counter   | GPU backend                     | Cumulative worker time inside GPU jobs, per `rank`                              |
| `orbix_auth_failures_total`                    | counter   | `--api-key` or `--api-key-file` | Requests refused for a missing or wrong API key                                 |
| `orbix_rate_limited_total`                     | counter   | `--rate-limit`                  | Requests refused with 429 by the token bucket                                   |
| `orbix_weights_resident_bytes`                 | gauge     | always                          | Resident weight bytes: 4 per float32 parameter, encoded bytes for kept matrices |
| `orbix_kv_pool_bytes`                          | gauge     | paged                           | K and V bytes reserved by the shared KV pool                                    |
| `orbix_http_responses_total`                   | counter   | always                          | Responses by `status` code, including 401/429/504                               |
| `orbix_http_request_duration_seconds`          | histogram | always                          | Whole-handler duration, 1 ms to 120 s buckets                                   |
| `orbix_time_to_first_token_seconds`            | histogram | always                          | Streamed first content; blocking replies have no sample                         |
| `orbix_http_endpoint_request_duration_seconds` | histogram | always                          | Whole-handler duration split by the `endpoint` route pattern                    |

The GPU families use one label, `rank`: the fixed context index (the single device, or each PP
stage / TP rank / EP rank / DCP rank). A CPU server omits them entirely rather than exporting
zeroes that look like a device. Their counters are cumulative and survive a scrape unchanged.

The exposition is written by hand rather than through a client library, for the same reason
the GGUF parser is: a family is three lines, and the encoder is read by code review rather than
trusted as a dependency. A paged server with no optional feature exports twenty-two families;
the table covers every family, including the conditional tracing, auth, rate-limit and GPU
ones. The line count is not fixed: a histogram writes one `_bucket` line per bound, and the
status counter writes one line per code seen. Read the current number from the server rather
than from this page:

```sh
curl -s http://127.0.0.1:8080/metrics | wc -l
```

The count depends on the configuration: a contiguous server omits `orbix_kv_pool_bytes` and the
four `kv_pool_*` gauges without a pool (a zero would read as "the pool is empty"; the paged
figure above includes those five), `--otlp-endpoint` adds one more, `--api-key` or
`--api-key-file` adds the auth counter, and `--rate-limit` adds the rate-limit counter.
Families are omitted, never exported as zero: a counter that exists but stays zero because the
feature is off is a number an alert would trust.

The HTTP families are always present, because a server with no keys, no limiter and no
deadline still answers requests; their zeros are measurements. `/metrics` itself is not counted
(a scrape would make every sample a function of the scrape interval), and a blocking completion
records request duration but no time-to-first-token sample -- its total duration is the whole
answer, and reporting that as TTFT would poison the SLO. The streamed paths record the first
chunk carrying content or a tool call; a replay of the prompt in an `echo` response does not
count.

`orbix_http_endpoint_request_duration_seconds` splits the same whole-handler duration by an
`endpoint` label bounded to the route patterns (`/v1/chat/completions`, `/v1/completions`,
`/v1/models`, `/v1/models/{model}`, `/v1/embeddings`), the two probes (`/healthz`, `/readyz`)
and `other` for any path that matches no route. A dynamic segment collapses to its pattern, so
`/v1/models/foo` and `/v1/models/bar` share one series, and a raw path never becomes a label
value. Classification is by path, so a wrong-method request on a known route lands under that
route's label even though the fallback writes the 405. The unlabeled
`orbix_http_request_duration_seconds` is unchanged, so existing dashboards and alerts keep
working.

Three exist because their failure mode is invisible in latency until it is already failing.
`orbix_requests_queued` growing against a steady round rate is capacity, not a slow model;
`orbix_kv_pool_free` reaching zero is a paged deployment about to refuse requests. The third,
`orbix_requests_finished_by_reason_total`, is what catches clients leaving: a disconnect looks
entirely healthy in every other number, and shows up here as `reason="cancel"` or
`reason="abandoned"` growing against `reason="stop"`. The label's value comes from
`engine.FinishReason.String`, so the label vocabulary is the engine's: `stop`, `length`,
`cancel`, `abandoned` and `error`. The response schema is a separate translation -- a cancelled
stream ends with `finish_reason: "error"`, and a cancelled blocking request answers 503 -- so
`cancel` need not appear in a client's own response. An `abandoned` reason is one the client never
sees at all: it disconnected before the terminal event reached it, which is why this counter is
where that shows up. The parts always sum to `orbix_requests_finished_total`, and
the tests assert it: the engine increments the total and one reason's slot in the same critical
section, and a reason it does not recognise is left out of the split rather than guessed at, so a
part smaller than the total is the signal that something produced an unknown reason.

`orbix_requests_refused_queue_full_total` and `orbix_requests_refused_pool_total` count the
requests a full backlog or an exhausted KV pool turned away. They are the server's own counters
rather than the engine's, since a refused request never enters the engine and counting it as
submitted would flatter the admission rate. A full backlog is always decided before a response
exists, so every one of those is a `503`; a pool can also run out after a stream has begun, where
the refusal has no status code left and arrives as a final chunk with `finish_reason: "error"`. Two families rather than one, because the fixes differ: a full backlog wants a deeper
`--max-queued` or more replicas, an exhausted pool wants more `--blocks` or shorter prompts.

## The access log

`serve --log-format json` writes one record per request to **stderr**, not stdout -- the
startup banner is the thing on stdout, so a platform that captures only stdout gets the
banner and none of the requests. The banner names the stream for that reason. `text` is the
same record rendered for a terminal, and `off` disables it: the banner still prints, but the line
naming the access log is gone, because there is no log for it to point at.

```json
{"time":"2026-11-20T12:09:28.085356937+08:00","level":"INFO","msg":"request",
 "method":"POST","path":"/v1/completions","status":200,"duration":7033502,"bytes":232}
```

Five fields answer "what happened to that request": the method, the path, the status, the
duration and the body's byte count. A sixth, `key_fingerprint`, appears only when the request
authenticated: the first eight bytes of SHA-256 of the accepted key, as 16 lowercase hex
characters. It is the same identifier the rate limiter uses for a caller's bucket, stable across
reloads and restarts, and never the key itself or a prefix of it. A 401 has no fingerprint
because no key matched, and a server without authentication has none because there is no key.
The fingerprint is an identifier, not a secrecy guarantee: a short or guessable key's digest can
be found by guessing, so keys still have to be high-entropy secrets. Two details are worth
knowing before charting the rest of the record.

`duration` is **nanoseconds**, as a bare integer. That is `slog.Duration`'s JSON encoding,
not a choice made here, and it is the field most likely to be misread -- a dashboard that
assumes milliseconds is off by 1e6, and one that assumes microseconds by 1e3. The `text` format
prints it with a unit (`643.921µs`) precisely because a bare number has none.

`bytes` is what the handler actually wrote, which is what makes a streaming record useful:
505 bytes for a five-chunk SSE response is a statement about the response, where a status
alone would not distinguish it from an empty one. A 4xx is logged at `INFO` and only a 5xx
at `WARN`, on the reasoning that a client's mistake is not a server failure and logging
those as warnings teaches a reader to ignore the level. A `503` from a saturated queue
*is* logged at `WARN`: capacity running out is the operator's problem.

**The wrapper forwards `Flush`, which is what keeps SSE unbuffered.** Measured on one server,
a 20-token streaming request arrived as 5 frames spanning 0.56 s with gaps of 49 ms, 306 ms,
172 ms and 31 ms -- incremental, not one buffered dump at the end. It matters because the log
wrapper replaces the `http.ResponseWriter`: a wrapper that does not implement `http.Flusher`
makes every `Flush` a no-op and turns a working stream into one that arrives all at once, which
looks like a proxy problem rather than a server one. Nothing in the repository implements
`Hijacker`, `ReaderFrom` or `Pusher`, so `Flush` is the only of those interfaces the wrapper has
to forward today. `TestRecordingWriterPreservesFlush` covers the one it does: deleting the method
makes that test fail, so a future wrapper cannot drop it silently. A future need for `Hijacker`
or `ReaderFrom` would need both the forwarding and a test like it -- there is nothing to copy.

**The 5xx records also rename their message.** `msg` is `"request"` for a completed request
and `"request failed"` for a 5xx, so counting traffic with `grep 'msg=request'` silently drops
every failed request -- measured on one session, 7 matches against 21 requests actually served.
Count with `grep 'msg="\?request'` or parse the JSON and read `status`; the rename is the one
place where the record's shape depends on its level.
