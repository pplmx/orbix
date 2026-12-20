# Architecture

```text
┌─────────────────────────────────────────────────────────────────┐
│                       orbix serve (HTTP)                        │
│             OpenAI-compatible /v1/chat/completions              │
└────────────────────────────────┬────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────┐
│                            Scheduler                            │
│                continuous batching · admission policy           │
└──────────────┬───────────────────────────────────────────────────┘
               │
┌──────────────▼──────────────────┐   ┌───────────────────────────┐
│           KV cache              │   │     Compute kernels       │
│   BlockPool: refcounted blocks  │   │     quantized matmul      │
│   PagedKVCache: per-sequence    │   │     attention · norms     │
│   PrefixIndex: hashed prefixes  │   │     silu · softmax        │
└─────────────────────────────────┘   └───────────────────────────┘
```

Solid boxes are what the code does today. Two components a project like this usually has are
deliberately *not* drawn:

- **No `Backend` abstraction.** Continuous batching, prefix reuse, and the paged cache all work
  by driving one batched forward pass over local KV blocks. A remote backend can only be asked
  for a prompt and answer with tokens, so the seam would leave the local path with the
  mechanisms and the remote path silently without them -- a difference invisible at the call
  site.
- **No `KVCacheManager` interface and no radix tree.** The paged cache and its hashed prefix
  index cover the job: a shared pool of refcounted blocks plus an index that hands back what a
  repeated prefix already produced. Matching is whole-block, so a radix tree's sub-block
  granularity buys nothing, and eviction is explicit instead: each entry records the block it
  continues, so eviction takes the end of a chain and leaves the head reachable.

**Mixture of experts** is a property of the feed-forward layer rather than a separate
architecture: `expert_count` replaces the single gated FFN with one per expert plus a router,
and `expert_used_count` run per token. **Compute kernels** are the pure-Go work, written to be
read, with no SIMD fast paths. The CUDA row-dot kernels sit beside that box as an optional
backend: the same dispatch reaches them only when a caller opened a device, and the CPU path is
the default in every build. See the package list below for where the seam is.

Dependencies point downward only. Kernels never import the scheduler; the scheduler never
imports the server. The serving layer likewise does not import the model package: the sampler,
log-probability and bias types it works with are declared in `internal/engine`, and
`internal/llama`'s implementations satisfy them structurally. The types moved there because four
server files used to import `internal/llama` for a vocabulary they did not need; the seam is what
keeps that import unnecessary.

The command that shows whether it holds is `.Imports`, not `-deps`:

```bash
go list -f '{{join .Imports "\n"}}' ./internal/server | grep internal/llama
```

`-deps` answers a different question and gives a misleading one here. It prints the transitive
closure, and `internal/server` reaches `internal/llama` through `internal/engine` by design -- the
layer above builds the model and hands it down -- so `go list -deps ./internal/server | grep llama`
matches today, on a tree where the rule holds. Measured 2026-12-09: `-deps` matches one line,
`.Imports` matches none.

## Core interfaces

```go
// Engine is the top-level entry point.
type Engine interface {
	Load(ctx context.Context, modelPath string, opts LoadOptions) error
	Scheduler() Scheduler
	Close() error
}

// Scheduler owns admission and batching. It returns a stream of results.
type Scheduler interface {
	Submit(ctx context.Context, req Request) (<-chan Event, error)
	Stats() SchedulerStats
}

// Event is the streaming unit.
type Event struct {
	Token        int32
	HasToken     bool
	Done         bool
	Err          error
	FinishReason string
}
```

The block above is a target, not a description:

| Interface        | State                                                                                        |
| ---------------- | -------------------------------------------------------------------------------------------- |
| `Engine`         | `engine.Engine`, taking a model path rather than a `LoadOptions` struct                      |
| `Scheduler`      | `Engine.Submit` + `Pump` + `Stats`; the caller drives the round, not a loop                  |
| `KVCacheManager` | Not separate: `llama.BlockPool` allocates, `llama.PrefixIndex` matches prefixes              |
| `Backend`        | Not implemented by decision: one compute path exists, and a remote one could not do this job |

The kernels are real and exported. Their signatures today:

```go
package kernel

func MatMul(dst, a, b []float32, m, n, k int) error
func MatMulTransposed(dst, a, b []float32, m, n, k int) error
func MatVec(dst, a, v []float32, n, k int) error
func RMSNorm(dst, src, weight []float32, eps float32) error

// NewRunner returns a Runner that may use up to workers goroutines.
func NewRunner(workers int) *Runner
func (r *Runner) MatVec(dst, a, v []float32, n, k int) error
func (r *Runner) MatMulTransposed(dst, a, b []float32, m, n, k int) error
```

Decoding a quantized tensor is not a kernel -- it lives in `internal/quant`, so a Q4_0 matrix
arrives already widened. Attention is not one either: it is assembled in `internal/llama` from
`Softmax`, `RMSNorm`, `AddBias` and `AddInPlace`, because the mask and cache layout are model
concerns rather than arithmetic ones.

## Where to read next

Each package has a `doc.go` explaining what the layer is responsible for. Read in this order and
the concepts arrive in the order a request travels through them.

| #   | Package                                                                                | Concept                                          |
| --- | -------------------------------------------------------------------------------------- | ------------------------------------------------ |
| 1   | [`internal/gguf`](../internal/gguf/doc.go)                                             | Model file layout; tensors by offset, not loaded |
| 2   | [`internal/f16`](../internal/f16/doc.go), [`internal/quant`](../internal/quant/doc.go) | Half precision and block quantization            |
| 3   | [`internal/kernel`](../internal/kernel/doc.go)                                         | Matmul, RMSNorm, softmax, SiLU                   |
| 4   | [`internal/tokenize`](../internal/tokenize/doc.go)                                     | Text to ids: byte-level and SentencePiece        |
| 5   | [`internal/chat`](../internal/chat/doc.go)                                             | The Jinja2 subset a template needs               |
| 6   | [`internal/llama`](../internal/llama/doc.go)                                           | Attention, RoPE, KV cache, paged blocks, MoE     |
| 7   | [`internal/engine`](../internal/engine/doc.go)                                         | Continuous batching, admission, a round          |
| 8   | [`internal/server`](../internal/server/doc.go)                                         | OpenAI API, SSE, `/metrics`, access log          |

The order is a dependency order, not just a reading suggestion: `internal/chat` comes before
`internal/engine` because the engine calls the renderer, and before `internal/llama` because
nothing in the forward pass needs it. A package placed above something it imports would send a
reader into code they have not met yet. An import that disagrees with this order is a mistake
`go list` shows in one line: the reader who keeps the order in mind will not meet a package before
the ones it builds on.

Three layers are off that path because nothing in the forward pass goes through them:
[`internal/otel`](../internal/otel/doc.go) exports traces,
[`internal/gguftest`](../internal/gguftest/doc.go) builds the test fixtures, and
[`internal/jsongrammar`](../internal/jsongrammar/doc.go) decides which tokens a constrained reply
may still emit. The last one sits beside `internal/tokenize` in the dependency order rather than on
the reading path because it depends on nothing below it and nothing in the forward pass calls it:
a request that does not ask for JSON never touches it. It is the one package here whose subject
is the *text* of a reply rather than its numbers.

A fourth package is off the path for a different reason: [`internal/leakcheck`](../internal/leakcheck/doc.go)
is not part of a request at all. It wraps Go 1.27's `goroutineleak` profile into a `TestMain` that
fails a package whose suite leaves a goroutine blocked on something nothing can reach, and every
other package with tests installs it -- it does not install itself, because its own tests are what
prove the check reports a leak instead of staying quiet. It is here rather than copied into each
`TestMain` because the way to get the check wrong -- reading `Count` instead of `WriteTo`, or
treating a missing profile as a pass -- is the same in every copy, and a copy that gets it wrong
reports a leaking package as clean.

[`internal/cuda`](../internal/cuda/doc.go) is not another layer: it binds the CUDA driver API
through purego's `dlopen` and carries the PTX for Q4_0/Q8_0 row dot products that is
bit-identical to `quant.BlockCodec.DotRow`, plus the attention kernels used by the batched
device paths. `internal/qmat` owns the device worker goroutine and the uploaded matrices.
`internal/llama` chooses it through one of the GPU modes: the exact row-dot path
(`Options.GPUDevice`), cuBLAS projections (`Options.GPUFast`), or the whole-layer and parallel
paths PP/TP/EP/DCP. `--gpu-full` and PP/TP/DCP run prefill and batches on the device, and EP with
`--gpu-full` runs attention/KV on rank 0 with its experts on the owner ranks; the exact row-dot
path keeps prefill and batches on the CPU. The seam is deliberately inside the existing matvec helpers
rather than a `Backend` interface, for the reason the diagram gives: one path exists, and the
opt-in is a measurement, not a second engine.

[`internal/cublas`](../internal/cublas/doc.go) is the second device mode: a purego binding to the
vendor GEMM library. With `Options.GPUFast`/`--gpu-fast`, qmat keeps FP32 dequantized copies of
every encoded matrix and routes projections through cuBLAS, with SGEMV for single rows and GEMM
for batches, grouped so q/k/v and gate/up share one activation upload. In the projection-only
mode attention, normalization and sampling still run on the CPU; `--gpu-full` adds device
attention/KV, with the dense FFN on the device and the EP FFN on the expert ranks. This mode is
deliberately **not bit-exact** and is compared
with a tolerance; the row-dot path above remains the exact default. Both modes share the same
worker, context and Close lifecycle, and [Performance](performance.md) records the measured
ceiling of each.

[`internal/parallel`](../internal/parallel/doc.go) is a planner, not a backend: it computes
contiguous expert shards and prefill/KV context chunks and is tested without a CUDA context.
`internal/llama` consumes PlanExperts in EP and PlanKVHeads in DCP; PP, TP and DCP's serving
paths stay in `internal/llama`, and PCP remains a sequential CPU prototype. EP exchanges each
layer's expert rows between rank 0 and the owners with NCCL Send/Recv when the library is present
and falls back to host dispatch otherwise; [Performance](performance.md#expert-parallel) records
the backend and its limits.
