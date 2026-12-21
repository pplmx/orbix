# Orbix

**A pure-Go, CGo-free LLM inference engine — built to learn how LLMs actually work.**

GGUF loading, quantized kernels, KV cache, continuous batching, and OpenAI-compatible serving — one layer at a time, in Go.

[![Go Version](https://img.shields.io/badge/go-1.27%2B-00ADD8?logo=go)](https://go.dev)
[![CGo](https://img.shields.io/badge/cgo-disabled-brightgreen)](https://github.com/pplmx/orbix)
[![Status](https://img.shields.io/badge/status-learning--in--public-orange)](https://github.com/pplmx/orbix)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

> **Status: learning project, pre-alpha.** The API will change. The code prioritizes readability and correctness over performance.

Orbix reads GGUF models, runs quantized transformer inference on CPU, schedules requests with
continuous batching, and serves an OpenAI-compatible API — from a single binary with no CGo.
It links glibc (the CUDA binding uses purego's dynamic imports, so `CGO_ENABLED=0` is no longer
static), which is why the container image carries a Debian base. libcuda is optional and only
GPU flags or `gpu-info` ask for it: the default path does not load it and runs on a machine with
no GPU. `serve --gpu-device N` and `bench --gpu-device N` opt single-stream decode into a CUDA
row-dot path. `--gpu-fast` is the larger opt-in: it uses cuBLAS on FP32 device weights and is
explicitly not bit-exact; `--gpu-devices` with `--parallel pp` splits layers into pipeline
stages, while `--parallel tp` splits q attention heads and the FFN across tensor-parallel ranks,
using NCCL for the layer all-reduce when available. `--parallel ep` shards mixture-of-experts
FFNs across GPUs, with replicated dense projections and lm_head on rank 0's GPU; without
`--gpu-full` attention and its KV stay on the CPU, while `--gpu-full` moves device
attention/KV to rank 0. `--parallel dcp` splits the two decode KV heads across two GPUs; prefill
is split the same way and the FFN stays replicated. `--gpu-full` additionally keeps device
KV/attention on the GPU for up to eight live sequences; the dense single-device, PP, TP and DCP
paths also keep the
whole layer (RMSNorm/residual, qkv/o, FFN and final projection) on the device and run prompt
prefill with batched GEMM and causal prefill attention (TP requires NCCL). These opt-ins are
non-bit-exact and off by default; the exact path
is unchanged.

```bash
CGO_ENABLED=0 go install github.com/pplmx/orbix/cmd/orbix@latest

orbix serve --model ./models/qwen2.5-7b-instruct-q4_0.gguf --addr :8080
```

That is the whole quick start, minus the model file: `./models/` is not in the repository and the
path above is a name to put your own checkpoint at, so the command answers `no such file or
directory` until one is there. Any GGUF the architecture table in
[Models](docs/models.md) lists will serve --
[`stories15M-q4_0.gguf`](https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories15M-q4_0.gguf)
is 19 MB and enough to see a reply come back.

`orbix gpu-info` lists the CUDA devices the driver reports, with their memory and compute
capability; `--json` makes it readable by a script. `orbix model inspect --gpu <path>` prints
which GPU modes a checkpoint accepts and which model features each mode refuses, so the mode
matrix does not have to be inferred from the flag descriptions. The device backend itself is opt-in and
measured, not assumed faster: on Qwen2.5-0.5B Q4_0 the output projection it selects measured
about 15% faster for a single stream, while moving the feed-forward or attention projections to
the device is slower because each dispatch pays an upload, a launch, a synchronization and a
copy back.
[Performance](docs/performance.md) has the numbers, the conditions and what would have to change
for the device path to win.

**Size it by parameter count, not by file size.** Weights are widened to float32 once at load,
so a deployment needs about four bytes per parameter however small the file is: the 7B name
above is a 3.7 GiB download that needs 26-29 GiB resident for the weights alone, before any KV
cache, and the 19 MB stories model peaks at 136 MiB. [Configuration](docs/configuration.md#the-weights-are-held-as-float32-by-default-which-is-the-memory-figure-to-plan-with)
has the measured figures and says why every quantized file grows by a different factor.

The server implements `/v1/chat/completions`, `/v1/completions` (streaming and not),
`/v1/embeddings`, and `/v1/models` plus `/v1/models/{id}` for `models.retrieve`, with
`/healthz`, `/readyz` and `/metrics` beside them.

**What "OpenAI-compatible" means here is a field list, not a slogan.** A client works against this
server when it sends the members below; a member belonging to the other endpoint is an unknown one
and is ignored, and a member whose effect this engine cannot deliver is refused with a 400 that
names it. [Usage](docs/usage.md) has the reasoning for each refusal.

- **chat**: `model`, `messages` (each with `role`, `content`, and on the turns that carry them
  `tool_calls`, `tool_call_id`, `name`), `stream`, `stream_options.include_usage`, `max_tokens`,
  `max_completion_tokens`, `n`, `stop`, `temperature`, `top_p`, `top_k`, `seed`, `logprobs`,
  `top_logprobs`, `logit_bias`, `presence_penalty`, `frequency_penalty`, `tools`, `tool_choice`,
  `response_format`, `chat_template_kwargs`.
- **completions**: `model`, `prompt` and the same sampling members, plus `logprobs` (a count here,
  where chat's is a boolean), `suffix`, `echo` and `best_of`.
- **constrained**: `response_format: {"type": "json_object"}` masks every sampling step down to the
  tokens that keep the reply a valid JSON document, so the result always parses. One combination is
  refused because it cannot: `echo`, which puts the prompt ahead of the generated text and so leaves
  the reply outside the document whatever the constraint does.
- **refused, each by name**: `response_format`'s `json_schema` (matching a schema needs its own
  keywords in the mask), `tool_choice: "required"` and a named `tool_choice`, `function.strict`, the
  deprecated `functions`/`function_call` pair, `echo` on chat, and `echo` together with
  `response_format: {"type": "json_object"}` on completions.
- **content parts**: `type: "text"` only. Anything else is refused with the caller's own `type`
  quoted back rather than dropped, because an image part answered from its text alone is a reply to
  a question nobody asked.

This list is a claim about the request structs, and nothing reads it back: renaming or dropping a
`json` tag in `internal/server` means editing this paragraph in the same commit, or it quietly
overstates what the server accepts.

## Container

A published image carries no model -- a checkpoint belongs in a volume, not an image:

```bash
docker run --rm -p 8080:8080 \
  -v /path/to/models:/models:ro \
  ghcr.io/pplmx/orbix:0.4.0 \
  serve --model /models/your-model.gguf
```

Tags are `0.4.0`, `0.4` and `latest`; `linux/amd64` and `linux/arm64` are both in the manifest.

The image is `gcr.io/distroless/base-debian12:nonroot`: the binary needs glibc's loader because
purego's CUDA binding makes it dynamically linked against libdl, libpthread and libc, so
`scratch` cannot run it. Distroless supplies the loader, libc and CA bundle and still has no
shell, curl or package manager -- `orbix healthcheck` is the probe, and it is what the image's own
`HEALTHCHECK` runs. The process is uid 65534 (the base's `nonroot` is 65532; the Dockerfile
overrides it to keep the manifests and volume instructions at the number they already use); a
checkpoint mounted `600` owned by root will not be readable, so either leave it world-readable or
chown it to that uid. The image contains no libcuda: GPU access needs the host's NVIDIA runtime to
inject the driver. [Usage](docs/usage.md#in-a-container) covers both. The base Kubernetes
manifests are CPU deployments; `deploy/kubernetes/overlays/` holds the GPU variants -- `gpu`
(one card, whole-layer), `gpu-dp` (four replicas) and the multi-GPU
`gpu-pp4`/`gpu-tp2`/`gpu-ep2`/`gpu-dcp2` matrix -- each requesting `nvidia.com/gpu` as both
request and limit on the `nvidia` runtime class. They need an image built from this tree with
`Dockerfile.gpu` (the distroless image has neither libcublas nor libnccl); [Deployment](docs/deployment.md#gpu-parallel-deployment-matrix)
has the build, the cluster requirements and the matrix.

**Shutdown has two timeouts and the smaller one wins.** `docker stop` sends SIGTERM, waits ten
seconds by default, then SIGKILLs; `serve` holds in-flight responses for `--shutdown-grace`,
default five seconds. Raising the grace above ten needs a matching `docker stop -t`, or the
process is killed mid-response however the flag is set. [Usage](docs/usage.md) has the
measured timings, under "Behind a reverse proxy".

`just docker` builds the same image locally and prints the version string inside it.

## Documentation

Grouped the way the four modes of technical writing are: what you read to understand, what you
read to do something, what you look things up in, and what records how a decision was reached.

**Understand**

| Document                                     | What it covers                                               |
| -------------------------------------------- | ------------------------------------------------------------ |
| [Architecture](docs/architecture.md)         | How the layers fit, the interfaces, and the reading order    |
| [Performance](docs/performance.md)           | What the numbers are, the roadmap, and the design principles |
| [Roadmap](docs/roadmap.md)                   | The GPU, model, scheduling and delivery work after v1.0      |
| [Modern Go](docs/modern-go.md)               | Which newer language features are used, when to adopt one    |
| [Invariants](docs/invariants.md)             | The properties the code relies on, and how each is checked   |
| [External lessons](docs/external-lessons.md) | What goinfer and yzma teach about GPU boundaries             |

**Do**

| Document                                   | What it covers                                                  |
| ------------------------------------------ | --------------------------------------------------------------- |
| [Usage](docs/usage.md)                     | Serving, reverse proxies, CORS, cross-compiling                 |
| [Deployment](docs/deployment.md)           | Kubernetes, GPU overlay, capacity model, rollout, failure modes |
| [Troubleshooting](docs/troubleshooting.md) | Downloads, stopping servers, verifying a test actually tests    |

**Look up**

| Document                                   | What it covers                                               |
| ------------------------------------------ | ------------------------------------------------------------ |
| [CLI reference](docs/cli.md)               | Every command, benchmark suites, the access log              |
| [Configuration](docs/configuration.md)     | Every flag and what it controls                              |
| [Models and quantization](docs/models.md)  | Supported architectures and formats, checkpoint-gated tests  |

**Record**

| Document                                       | What it covers                                             |
| ---------------------------------------------- | ---------------------------------------------------------- |
| [Engineering notes](docs/engineering-notes.md) | Method lessons: what misled a measurement, and why         |
| [Contributing](CONTRIBUTING.md)                | Build commands, the gates, and the constraints CI enforces |
| [Changelog](CHANGELOG.md)                      | What changed in each release                               |
| [Local RSI ledger](docs/rsi.md)                | Recording and comparing local GPU experiments              |
| [Handover](handover.md)                        | Current GPU/parallel state and how to resume the work      |

## At a glance

| Layer          | Package                                         | What it is                                                                                   |
| -------------- | ----------------------------------------------- | -------------------------------------------------------------------------------------------- |
| GGUF container | [`internal/gguf`](internal/gguf/doc.go)         | Header, metadata, tensor directory, streamed tensor data                                     |
| Half precision | [`internal/f16`](internal/f16/doc.go)           | binary16, every one of the 65,536 patterns                                                   |
| Dequantization | [`internal/quant`](internal/quant/doc.go)       | F32/F16/BF16, Q4/Q5/Q8, IQ4_NL, Q2_K–Q6_K                                                    |
| Kernels        | [`internal/kernel`](internal/kernel/doc.go)     | MatMul, MatVec, RMSNorm, Softmax, SiLU                                                       |
| CUDA driver    | [`internal/cuda`](internal/cuda/doc.go)         | Driver API over dlopen and Q4_0/Q8_0 row-dot kernels; used by the opt-in `--gpu-device` path |
| cuBLAS         | [`internal/cublas`](internal/cublas/doc.go)     | Pure-Go dlopen binding for the opt-in FP32 `--gpu-fast` projections                          |
| Tokenizer      | [`internal/tokenize`](internal/tokenize/doc.go) | SentencePiece and byte-level BPE                                                             |
| Chat templates | [`internal/chat`](internal/chat/doc.go)         | The Jinja2 subset a checkpoint's template needs                                              |
| Engine         | [`internal/engine`](internal/engine/doc.go)     | Continuous batching, admission policy, KV cache                                              |
| Transformer    | [`internal/llama`](internal/llama/doc.go)       | Llama, Qwen2/3 and Gemma 1/2/3 forward passes, RoPE, GQA, MoE                                |
| Tracing        | [`internal/otel`](internal/otel/doc.go)         | OTLP/HTTP+JSON spans, hand-written, no SDK                                                   |
| Server         | [`internal/server`](internal/server/doc.go)     | OpenAI-compatible API, SSE, `/metrics`, access log                                           |

## Why this exists

Most LLM inference code lives in Python + CUDA, wrapped in C++ kernels, and hidden behind
framework abstractions. That is the right choice for production and a hard place to *learn*.
Orbix asks whether inference can be understood by building it in Go, from the file format up.

- **Pure Go, no CGo.** `CGO_ENABLED=0` is a learning constraint here, not a deployment trick: if a
  C library does it, it has to be written out to be understood.
- **Readability over performance.** Kernels are written to be read. Assembly fast paths come later,
  behind the same interface.
- **One layer at a time**, so each can be studied independently.
- **Honest benchmarks.** No cherry-picked numbers; where Orbix is slower than llama.cpp,
  [the performance page](docs/performance.md) says so.

The cost, plainly: pure-Go CPU inference is slower than C++ with hand-tuned SIMD. That is not the
comparison this project is trying to win.

## License

MIT — see [LICENSE](LICENSE).
