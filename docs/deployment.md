# Deploying Orbix

Orbix is one Go binary that serves one GGUF checkpoint over an OpenAI-compatible HTTP API.
A deployment is therefore a set of independent processes: each holds its own copy of the widened
weights and its own KV cache, keeps no state a replica could need, and runs no inference on a
GPU unless the opt-in single-stream `--gpu-device` path is enabled. This page
covers running that process: the capacity arithmetic, the model volume, the Kubernetes manifests
under [`deploy/kubernetes/`](../deploy/kubernetes), the scrape and alert files under
[`deploy/prometheus/`](../deploy/prometheus), rollout and drain, and what each failure looks like.
The flag reference is [Configuration](configuration.md), the request contract is
[Usage](usage.md), and the speed of one process on a given model is
[Performance](performance.md).

Two numbers decide whether a deployment works at all: the weight footprint -- **four bytes per
parameter** in the default load path -- and a KV cache whose size follows the checkpoint's shape
and what is in flight. Both are arithmetic, not measurements, and both are printed by `orbix
serve` at startup in the `weights:` and `kv cache:` lines (with the `weights:` caveat for
`--quantized-weights` below). The rest of the page is about applying them.

## Capacity model

### The default weight footprint is four bytes per parameter

The default load path (`llama.LoadWeights` without `--quantized-weights`) widens every tensor to
`[]float32` once, and the forward pass never decodes a block again. The consequence is the figure
to plan with:

```text
weights_resident_bytes = parameters × 4
```

The file size predicts this badly, because every quantization format expands by a different
factor. [Configuration](configuration.md#the-weights-are-held-as-float32-by-default-which-is-the-memory-figure-to-plan-with)
has the measured expansion factors. The parameter count is not in the banner, but these commands
print it:

```bash
orbix run --model ./model.gguf --max-tokens 1 --stats "hi"
# for the example checkpoint: params: 630167424
```

or, without generating a token, from the tensor directory:

```bash
orbix model inspect --json ./model.gguf |
  jq '[.tensors[].dims | reduce .[] as $n (1; . * $n)] | add'
```

The example checkpoint used throughout this page, Qwen2.5-0.5B-Instruct Q4_0, reports
`630167424` parameters, which is 2,520,669,696 bytes, or 2.35 GiB of weights. In the default path,
`orbix serve` prints the same figure rounded as
`weights: 2.3 GiB resident (4 bytes per parameter, widened from the file at load)`.

`--quantized-weights` (on `serve` and `bench`) changes the trade. It keeps 2-D Q4_0/Q8_0 matrices
in their encoded blocks and decodes each block inside the multiply, and splits a 3-D Q4_0/Q8_0
expert stack into one encoded matrix per expert when each expert's rows are block-aligned; every
other tensor -- F32 norms and biases and other quantization formats -- is still widened. The
resident figure then becomes:

```text
quantized_resident_bytes =
    encoded bytes of the tensors the flag keeps
  + 4 × elements of the tensors it widens
```

The bytes the flag keeps come from the tensor directory by the command below; the measured RSS,
load and throughput trade is in [Performance](performance.md). That trade -- memory for batched
throughput -- makes the flag useful for a memory-bound or low-concurrency deployment, not a free
win. The startup
`weights:` line reports the resident figure for the representation actually loaded -- parameters
× 4 on the default path, the encoded bytes plus the widened tail with the flag -- so it is the
weights' share, not the whole process. Add the KV cache below and the runtime's own footprint, or
read RSS, before setting a container limit.

To recompute the encoded part from the file:

```bash
orbix model inspect --json ./model.gguf |
  jq '[.tensors[] | select((.dims | length) == 2)
       | select(.type == "Q4_0" or .type == "Q8_0") | .bytes] | add'
```

### The KV cache is per position, then per block

For the paged layout that a deployment should use:

```text
head_dim         = hidden / attention_heads
bytes_per_position = layers × kv_heads × head_dim × 2 × 4
bytes_per_block    = bytes_per_position × block_size
pool_bytes         = bytes_per_block × blocks
```

The `2` is one K and one V tensor, and `4` is the float32 width. `kv_heads`, not
`attention_heads`, is the multiplier in a grouped-query model. The banner gives every input to
the formula:

```text
orbix serving qwen2: 24 layers, 896 hidden, 14 heads (2 kv), head dim 64, ffn 4864, ctx 32768,
vocab 151936, ... on http://127.0.0.1:8080
```

For this checkpoint: `24 × 2 × 64 × 2 × 4 = 24,576` bytes per position, or 24 KiB. The whole
32768-position window is 768 MiB for one sequence, and one 16-position block is `24,576 × 16 =
393,216` bytes, or 384 KiB. The Deployment's example pool, 2048 blocks of 16 positions, is
`2048 × 16 × 24,576 = 805,306,368` bytes, or 768 MiB, and holds exactly one full window.

A request needs blocks as it generates:

```text
blocks_for_a_request = ceil((prompt_tokens + max_tokens) / block_size)
```

The two failures this produces are different and are answered differently, which is why the
metrics split them. A request that arrives while the pool is momentarily empty is admitted and
waits for blocks to come back; a running sequence that cannot get the block it needs is refused
with a 503 and `Retry-After`; and a request whose own prompt and budget need more blocks than the
pool can ever hold is refused up front with a 400. The boundary is arithmetic:
[Configuration](configuration.md) works through an example
where 32 positions fit two blocks of 16 and 33 need a third.

The contiguous layout, the default without `--blocks`, reserves a whole context per accepted
request: `context × bytes_per_position` times `--max-active + --max-queued`. That reservation is
virtual, and Linux commits pages only as they are written, so it is the right number to size
`--max-active` by and the wrong number to compare against `free`. A paged pool is bounded and its
blocks are written only as sequences fill them, which is why the manifests use `--blocks`.

### Concurrency, throughput and latency

`--max-active` is the number of sequences one round advances, and therefore the batch size;
`--max-queued` is the backlog accepted behind it (default `8 × --max-active`). Raising
`--max-active` raises total throughput until the CPU is saturated and lowers each request's
speed, because the model is one shared resource; `--max-queued` changes only how large a burst is
queued before it is refused. [Performance](performance.md) measures the shape on two checkpoints:
total throughput rises with concurrency while per-request latency rises with it.

Do not set `--workers` from a node's core count. Its default is `GOMAXPROCS`, and Go's
container-aware default follows the cgroup CPU quota, so a pod with `limits.cpu: 4` gets four
workers even on a 128-core node. [Configuration](configuration.md) measures the `NumCPU` and
`GOMAXPROCS` difference in a four-CPU scope. Set it only when several server processes share one
pod or one CPU quota.

### Sizing a pod

The plan is the sum of three things, with the third measured rather than guessed:

```text
pod_memory = weights_resident_bytes
           + pool_bytes (or the contiguous reservation)
           + Go runtime and transient batch state
```

Use `requests.memory` for the planned figure plus headroom, and `limits.memory` a step above it.
A limit below the weights is an OOMKill on every start; a request below the planned figure makes
the scheduler place the pod on a node that will evict it. The Go runtime's heap does not return
everything to the OS at once, so leave more than the arithmetic needs -- the manifest's 4 GiB
request against 3.1 GiB of weights and pool leaves the rest as runtime headroom, and the 6 GiB
limit is for a GC peak rather than a second model.

CPU is the other half. Inference is CPU-bound, so `requests.cpu` is throughput and
`limits.cpu` is a hard ceiling; a CPU limit that equals the request gives a fixed quota and
(after adding `requests.memory` equal to the limit) Guaranteed QoS -- the example manifest keeps
its memory request below the limit, so it is Burstable, which is a deliberate trade of eviction
protection for schedulability. More cores help until the kernel's weight reads saturate the
memory bus, and the three numbers that decide the useful point -- tokens per second, first-token
latency and per-request latency -- come from [`orbix bench`](#baseline-before-a-rollout), not from
a table here.

`--quantized-weights` adds one CPU-shape rule: a one-sequence quantized decode uses a spinning
session over `min(--workers, GOMAXPROCS/2)` participants. It measured about 1.8x lower wall time
at about 2x CPU time per token, because the participants busy-wait between the dependent
projections. Batches of two or more and the float32 path do not use it. Size `limits.cpu` for
the spinning group plus the HTTP handlers, and benchmark a CPU-limited pod before enabling the
flag; `--workers` is the cap, not a recommendation to raise it.

### The example deployment

The manifests in [`deploy/kubernetes/`](../deploy/kubernetes) are sized for the Qwen2.5-0.5B
checkpoint above, in the default (widened) weight path:

| Item                | Value              | Where it comes from                    |
| ------------------- | ------------------ | -------------------------------------- |
| Weights             | 2.35 GiB           | 630,167,424 × 4 bytes                  |
| KV pool             | 768 MiB            | 2048 × 16 × 24 KiB                     |
| Memory request      | 4 GiB              | planned 3.1 GiB plus runtime headroom  |
| Memory limit        | 6 GiB              | room for a GC peak, not a second model |
| CPU request/limit   | 4 cores            | choose from `orbix bench`              |
| Replicas            | 2                  | availability, not throughput           |
| `--shutdown-grace`  | 25s                | below the pod's 30s termination grace  |

Change the checkpoint and every number changes. A 7B Q4_0 file advertised as 7.6B parameters
multiplies to `7.6e9 × 4 = 30.4e9` bytes, or 28.3 GiB of weights **before any KV cache**, which
is more than most single nodes should hand to one pod; [Configuration](configuration.md) gives
the 26-29 GiB band for checkpoints advertised as 7B. That is a property of the default widening
path, not a misconfiguration, and it is why this project runs small checkpoints. A memory-bound
7B deployment can try `--quantized-weights` instead: it removes most of the expansion for 2-D
Q4_0/Q8_0 matrices and measured faster single-stream and batch-8 decode on the Qwen checkpoint,
but only some tensor formats are kept and load is slower, so measure it on the node class before
changing the manifest. If you do enable it, lower `requests.memory` to the encoded figure plus
the cache and the widened remainder -- the 4 GiB in the table is for the default path.

## The model volume

The image contains no model. A GGUF checkpoint belongs in a volume (or a derived image), and the
`Dockerfile`'s default `CMD` names `/models/model.gguf` as a placeholder so a run without `--model`
fails on a path rather than starting a server with nothing to serve.

The manifests mount a PersistentVolumeClaim read-only at `/models`. Three properties matter:

- **Readable by uid 65534.** The image runs as numeric uid 65534 (the Dockerfile overrides the
  distroless base's 65532 so the manifests and existing volumes keep the number they document;
  no name lookup is involved). A checkpoint owned by `root` with mode `600` is not readable, and
  the process exits before it binds a port -- a CrashLoop whose log names the path it could not
  read. Either leave the file world-readable or `chown` it to 65534.
- **Populated before the first rollout.** Nothing in these manifests downloads a checkpoint.
  Copy it in, then verify the copy: a truncated GGUF fails at load, and a wrong one serves the
  wrong model. `sha256sum` on the host that produced the file is the check.
- **One claim, two replicas.** The example claim uses `ReadWriteMany` because the pods may land on
  different nodes; both mount it read-only. A storage class with only `ReadWriteOnce` forces one
  replica (or a local volume pinned to a node). The access mode describes how nodes mount the
  volume, not what the process may write: the pod's mount and the Deployment's volume are both
  `readOnly: true`.

The checkpoint's `general.name` becomes the model name the server reports and accepts; when the
file has no such key the server answers as `orbix`. A request naming a different model gets
`404 model_not_found`, so a second model is a second Deployment, Service and volume, not a second
`--model` flag on the same process.

## One model per process, and replicas

A process serves exactly one checkpoint. Horizontal scaling is therefore simple in the API sense
-- the endpoints are stateless, and a client may be routed to any replica -- and expensive in the
resource sense: every replica pays the full weights, the full pool and the load time. There is no
shared KV cache and no cross-replica prefix reuse; `--prefix-cache` is a per-process cache that a
restart discards. This is why a replica is a throughput unit, not a high-availability freebie.

The Deployment ships two replicas for node drains and rolling updates. A single replica is a
valid deployment for a lab, but a voluntary disruption then takes the service down; use
`maxUnavailable: 1` (or no PDB) with one replica rather than a PDB that blocks every drain.

### Multiple models

One process serves one checkpoint, and the model name is fixed at load: `general.name` from the
GGUF, or `orbix` when the file has no such key. There is no hot swap. `--model` is read once, the
weights are widened or kept encoded at load, and a request naming another model is `404
model_not_found` -- a boundary of the server, not a missing flag.

Two models are two Deployments (or two processes outside Kubernetes), each with its own
`--model`, volume, resource plan and Service. A Service selects one model's pods; a request sent
to the wrong Service gets that 404. If clients should keep one address, put an ingress or router
in front that maps the request's `model` to the right Service. orbix does not do that routing,
and the per-model capacity model is unchanged: the replicas share no weights, KV cache or prefix
cache, and each pays the full footprint.

Replacing a model file is a restart or a new Deployment, not a reload. The volume is read-only to
the server and the file is opened at startup; a changed file under a running process is not
noticed. Treat a model change and a code change as separate rollouts: verify `/readyz` on the new
pods, then move traffic.

### Horizontal Pod Autoscaling is a weak fit

HPA is not part of the manifests on purpose. The reasons are specific to a CPU inference server:

- **CPU utilization is not a demand signal.** A loaded inference process pins its CPU quota
  whenever it has work, so a utilization target is reached by any nontrivial traffic and the
  autoscaler runs at its maximum, not at the load that actually needs another replica.
- **Scale-up is not cheap.** A new pod reads a multi-gigabyte checkpoint and builds the engine
  before it can answer; the readiness probe's first success is the end of that work, not the
  start of it. A traffic spike is over before a replica that had to load the weights is useful.
- **Memory, not CPU, is often the constraint.** Each replica needs the weights plus its pool;
  two replicas need two copies. A node that fits one 7B model cannot be made to fit two by an
  autoscaler.
- **The useful signal is not an HPA resource metric.** The server exports `orbix_requests_queued`
  and the HTTP duration and TTFT histograms, but HPA v2 cannot read a Prometheus gauge or
  histogram without Prometheus Adapter or KEDA, and CPU is the only resource metric it reads
  natively.

If you still need elasticity, scale on a queue or concurrency metric through Prometheus Adapter
or KEDA, keep `minReplicas` at the availability floor (2), give the autoscaler a long scale-down
stabilization window, and make sure the node pool has room for the extra copy of the weights. The
one CPU-target HPA worth writing down is a fallback for a homogeneous, model-size-fixed fleet:

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: orbix
  namespace: orbix
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: orbix
  minReplicas: 2
  maxReplicas: 4
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 70
  behavior:
    scaleDown:
      stabilizationWindowSeconds: 600
```

This is a sketch, not a recommendation: with CPU pinned by construction, 70% is a traffic switch
more than a capacity measurement.

## Rolling upgrades and draining

A rollout creates a new pod, waits for its readiness probe, then sends `SIGTERM` to the old one.
`serve` stops accepting, lets in-flight responses finish for `--shutdown-grace`, and only then
stops the engine pump; the ordering is in `cmd/orbix/serve.go` and
[Usage](usage.md#behind-a-reverse-proxy) measures what a client sees when it is wrong.

Two timeouts must be ordered, and the pod spec makes both explicit:

```text
terminationGracePeriodSeconds  ≥  --shutdown-grace  +  shutdownSettle (2s)
30s                            ≥  25s               +  2s
```

The kubelet sends `SIGKILL` when the pod grace expires. A `--shutdown-grace` at or above it is
never reached: the process dies mid-drain, the `grace expired` line is never printed, and a
stream ends without `[DONE]`. [Usage](usage.md#behind-a-reverse-proxy) records a controlled pair
showing that this is the ordering of the two numbers, not the length of the generation.

The drain grace must cover a batch, not one reply. Concurrent streams share the engine, so their
remaining time is the batch's; eight 128-token streams on a 1B model need tens of seconds. Size
the pair from the largest `--max-tokens` and `--max-active` you allow, or accept that the last
batch is cut and let clients retry. A cut stream carries a final `finish_reason: "error"` chunk
naming the shutdown and no `[DONE]`; a cut non-streaming request answers 503. Treat "no
`[DONE]`" as incomplete, not as a finished response -- [Usage](usage.md#behind-a-reverse-proxy)
is the full contract.

There is no pre-stop sleep in the manifests because the CPU image is distroless and has no shell
or `sleep` (the GPU image has one, but the manifests use the same probes for both). Endpoint
removal and `SIGTERM` race therefore: a request the network routes to the pod
after the drain has started may be refused or dropped rather than drained. Clients should retry
503s and connection errors, and a stream that ends without `[DONE]` should be re-established
rather than resumed. If your platform needs a delay, add a sidecar or an `exec` pre-stop with a
binary that can wait -- do not assume `/bin/sh` exists.

`maxSurge: 1` with `maxUnavailable: 0` keeps full capacity during a rollout at the price of a
third copy of the weights fitting somewhere while the new pod starts. On a node pool sized for
exactly two copies, use `maxUnavailable: 1` and `maxSurge: 0`: a surge pod that cannot be
scheduled is a rollout that never starts.

## The Kubernetes manifests

[`deploy/kubernetes/`](../deploy/kubernetes) has a root kustomization, a `base/` directory with
the five CPU objects, and one overlay per GPU shape:

| File                              | What it is                                                                |
| --------------------------------- | ------------------------------------------------------------------------- |
| `kustomization.yaml`              | the root CPU entry point; includes `base/`                                |
| `base/namespace.yaml`             | the `orbix` namespace, with restricted pod-security labels                |
| `base/persistentvolumeclaim.yaml` | the model volume, mounted read-only by the pod                            |
| `base/deployment.yaml`            | one container, one model, probes, resources, securityContext              |
| `base/service.yaml`               | ClusterIP on port 80 to the container's 8080                              |
| `base/poddisruptionbudget.yaml`   | one voluntary disruption at a time                                        |
| `overlays/gpu-common/`            | shared GPU fragment: runtime class, node selector, toleration, CUDA image |
| `overlays/gpu/`                   | one GPU per pod on the single-device path; two replicas inherited         |
| `overlays/gpu-dp/`                | four replicas of the single-device path, one GPU each                     |
| `overlays/gpu-pp4/`               | one pod, four GPUs, pipeline parallel                                     |
| `overlays/gpu-tp2/`               | one pod, two GPUs, tensor parallel                                        |
| `overlays/gpu-ep2/`               | one pod, two GPUs, expert parallel, for a mixture-of-experts checkpoint   |
| `overlays/gpu-dcp2/`              | one pod, two GPUs, decode context parallel                                |

Apply them with `kubectl apply -k deploy/kubernetes`, after the storage class, image pull access
and the checkpoint in the volume exist. The Deployment assumes the Dockerfile's entrypoint
(`/orbix`) and overrides only the CMD, so `args` starts at `serve`.

The GPU variants inherit this namespace, volume, Service, PDB, securityContext and probes and
patch only the Deployment. [`overlays/gpu-common`](../deploy/kubernetes/overlays/gpu-common)
carries what all of them share -- the NVIDIA runtime class, the GPU-node selector, the
device-plugin toleration and the CUDA image -- and is not an apply target on its own.
[GPU Kubernetes deployment](#gpu-kubernetes-deployment) has the single-device apply command and
the cluster prerequisites; [GPU parallel deployment matrix](#gpu-parallel-deployment-matrix)
chooses between the shapes and covers the image, the cache trade and the runbook.

The directory is checked rather than read: `just deploy-check` parses every manifest and rule
file, composes each overlay the way kustomize would (resources, images transformer, patches),
and asserts the relationships this page relies on -- selector against pod template, probe
path and port against the container, `terminationGracePeriodSeconds` against `--shutdown-grace`
plus the settle above, claim names against the claims, PDB selector against the pods, and per
overlay the GPU request/limit, runtime class, parallel flags, non-root/read-only context, probes
and replica count -- then runs `promtool check rules`. It needs uv and promtool, so it is
separate from `just check`.

The container is deliberately locked down: `runAsNonRoot` with uid and gid 65534, a read-only
root filesystem, all capabilities dropped, `allowPrivilegeEscalation: false`, and the
`RuntimeDefault` seccomp profile. The 65534 is the image's numeric `USER`; the Dockerfile
overrides the distroless base's `nonroot` uid 65532 so the image, this manifest and the volume
permissions above all use the same number. The process needs none of that: it reads the checkpoint, binds
a port above 1024, and writes only to stdout and stderr. If a future feature needs a writable
path, add a small `emptyDir` at that path rather than dropping `readOnlyRootFilesystem`.

**The image tag is the release, and a release is not this tree.** The repository's release
workflow builds `ghcr.io/pplmx/orbix:<version>` and `<major>.<minor>` from a version tag, for
linux/amd64 and linux/arm64; `0.4.0` is the latest published release. It predates `/readyz`,
`--api-key`, the other hardening flags and the HTTP SLO families, so a Deployment that
points readiness at `/readyz` and pulls `0.4.0` stays NotReady forever, and this page's alerts
have no HTTP series to read. Build and publish an image from the commit
you are deploying (the Dockerfile is the build), replace the Deployment's image tag, and pin the
digest; or, while deploying `0.4.0`, point the readiness probe at `/healthz` (startup and
liveness already use it) and accept that authentication is the ingress's job. There is no
immutable tag for an unreleased tree, and inventing one here would be a tag that does not pull.

### Probes

| Probe     | Path       | Why that path                                                                                                  |
| --------- | ---------- | -------------------------------------------------------------------------------------------------------------- |
| startup   | `/healthz` | a slow load must not be mistaken for a dead process                                                            |
| liveness  | `/healthz` | only "the process can answer" should trigger a restart                                                         |
| readiness | `/healthz` | the shipped manifest pins `0.4.0`, which has no `/readyz`; `/healthz` already implies the weights are resident |

`serve` builds the engine before it calls `net.Listen`, so a `200` from `/healthz` already means
the weights are resident. `/readyz` is the loading-aware route added after `0.4.0`: it answers 503
with `{"status":"loading"}` until the server calls `MarkReady`, then 200. `serve` marks itself
ready before the HTTP server starts accepting, so a normal process answers 200 from its first
request; the 503 branch exists for an embedded caller that has not marked the server ready, or
for a future asynchronous load. The manifest uses `/healthz` for readiness because its pinned
image predates `/readyz`; switch the probe path to `/readyz` in the same commit that republishes
the image.

Both routes are exempt from `--api-key` and from `--rate-limit`, so the kubelet needs no Secret
and a probe never spends a bucket token. The startup probe allows 5 minutes (`60 × 5s`) -- raise
it for a checkpoint on cold or network storage.

The CPU image has no shell, so use `httpGet` probes as above or an `exec` probe that runs
`/orbix healthcheck --addr http://127.0.0.1:8080 --quiet`. The exec form is what
[Usage](usage.md#probing-it) documents for a loopback-bound server and it checks the body's
`status`, not just the status code. The `httpGet` form checks the status code only, which is
enough because nothing else should be listening on the pod's port.

## Authentication, TLS and rate limiting

The server has four independent, opt-in controls: authentication, TLS, rate limiting and a
per-request deadline. With none of them set, it behaves exactly as it did before they existed.
`orbix help serve` is the authority for the spelling and the current defaults; this table is the
deployment reading.

| Flag                      | Default | What it does                                                                                                                            |
| ------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `--api-key`               | empty   | require `Authorization: Bearer <key>`; repeatable or comma-separated; `ORBIX_API_KEY` is the fallback only when neither key flag is set |
| `--api-key-file`          | empty   | file of keys, newline or comma separated; mutually exclusive with `--api-key`; reloaded on SIGHUP and every 30s                         |
| `--tls-cert`, `--tls-key` | empty   | serve HTTPS (TLS 1.2+); both or neither; reloaded on SIGHUP and every 30s                                                               |
| `--rate-limit`            | 0       | token bucket in requests per second, per API-key fingerprint or per client IP                                                           |
| `--rate-burst`            | 0       | bucket size; 0 means one second of the rate, at least one                                                                               |
| `--request-timeout`       | 0       | per-request deadline; non-streaming answers 504, a stream ends in band                                                                  |

When authentication is enabled the surface is default-deny: `/healthz` and `/readyz` are exempt,
**`/metrics` is not**. A Prometheus scrape with `--api-key` set must carry a bearer token or it
receives 401 with `WWW-Authenticate: Bearer` and `invalid_api_key`. The 401 response does not echo the presented
key, and neither does the log.

For a Kubernetes deployment, inject the key from a Secret rather than a flag so it does not
appear in the pod spec:

```yaml
env:
  - name: ORBIX_API_KEY
    valueFrom:
      secretKeyRef:
        name: orbix-api-key
        key: api-key
```

The manifests in this repository leave authentication off and terminate TLS at an ingress: the
server has no built-in authorization model (one key grants every endpoint) and no per-key quota
beyond the per-key rate bucket. For an audit trail, each authenticated access-log record carries
`key_fingerprint` (the first 8 bytes of the key's SHA-256, 16 hex characters); the raw key is
never logged, a rejected request has no fingerprint, and the limiter keys its buckets on the
same fingerprint rather than on the secret. That identifier is stable across reloads and
restarts, so it correlates one key's requests without exposing the key; it is still a digest of
the key, so use high-entropy keys rather than passwords.
Per-key scopes and token quotas are a deliberate non-goal of the current server: they would
need a key/tenant configuration format and a per-tenant share of the single engine, and the
existing `--api-key-file` only lists keys. Use a gateway for tenant quotas or give each tenant
its own process and Service; treat the per-key rate bucket as a rate bound, not a quota. If the
ingress is not an option, use `--tls-cert`/`--tls-key` and change
the Service protocol and the probes' scheme together, then test the pair on a staging cluster; a
probe that speaks HTTP to a TLS port fails closed and a restart loop follows.

For the single-host four-replica pool, terminate TLS at Caddy instead of at each backend and give
every backend `--api-key-file`; [Secure pool](#secure-pool) has the profile and the verification
commands.

When a stream has already sent its 200 and headers, `--request-timeout` cannot answer 504. The
engine request is cancelled and the stream ends with an in-band chunk carrying
`finish_reason: "error"` and no `[DONE]`; non-streaming completions and embeddings answer 504.
A client must read the in-band error rather than infer success from the 200.

### Rotating keys and certificates

A running process reloads both controls on SIGHUP and by polling the configured files every 30
seconds; there is no restart in the normal rotation. The poll compares mtime, size and the
resolved symlink target, so a Kubernetes Secret volume update -- the `..data` symlink swap -- is
noticed even when the new file has the same size. A file that fails to read or parse at reload
time logs the reason and keeps the previous keys or certificate; only a failure at startup
refuses to start.

For keys, use `--api-key-file` (a Secret mounted as a file) rather than `--api-key` or
`ORBIX_API_KEY` when the rotation must not restart a pod. The latter two are startup snapshots:
SIGHUP does not re-read flags or the environment, because those values live in the pod spec.

1. Write the Secret with the old and new keys (one per line or comma separated), and wait for the
   server's 30-second poll -- or send SIGHUP where you have a way to signal the process. Every
   pod now accepts both; clients still use the old key.
2. Move clients and the Prometheus scrape to the new key and confirm `auth_failures_total` and
   401s stop. The scrape's bearer token is a client credential too, so it moves in this step.
3. Write the Secret with only the new key; the next poll or SIGHUP removes the old one.

The Secret has to be mounted as files, not consumed through `env`:

```yaml
# Deployment fragment
args: ["serve", "--api-key-file", "/etc/orbix/keys/api-key"]
volumeMounts:
  - name: api-keys
    mountPath: /etc/orbix/keys
    readOnly: true
volumes:
  - name: api-keys
    secret:
      secretName: orbix-api-key
```

A request already accepted keeps running; key changes affect the next request that authenticates.
Pods poll independently, so during the 30-second window they can briefly disagree about the set:
keep both keys in the Secret until every pod has picked up the new file, then remove the old one.
If a reload is attempted with an empty or malformed file, the old key set stays active -- visible
as a `keeping previous API keys` line on stderr -- so an operator can fix the Secret without
losing the working configuration. The startup rule is stricter: an empty or unreadable file fails
the process and names the path.

If you use `--api-key` or `ORBIX_API_KEY` instead, a change needs a pod restart or rollout. Add the
new key beside the old one, roll the Deployment, move clients, then remove the old key and roll
again. A Kubernetes Secret consumed through `env` is copied into the container at start, so
updating it alone does not reach a running pod. During that rollout the old pods still accept only
the old key, so a client using the new key gets a 401 until every pod has rolled; `maxUnavailable:
0` keeps each old pod until its replacement is Ready, making the overlap a rolling window rather
than a gap. Prefer the file Secret over a flag in the pod spec, where the value is visible in the
object.

TLS rotates through the same file/poll machinery: mount `--tls-cert` and `--tls-key` from a
Secret, replace the pair, and wait for the poll or send SIGHUP. A successfully parsed pair
replaces the certificate new handshakes use; connections already established keep the certificate
they negotiated, so a long stream is not interrupted. A malformed pair logs `keeping previous TLS
certificate` and leaves the old one serving; the startup path still validates the pair before the
model is opened and exits fast if it is unusable. Keep the old certificate trusted by clients or
the ingress until the poll has replaced it on every pod. If TLS terminates at the ingress, rotate
the ingress certificate independently and leave the backend and its probes on plain HTTP. If the
server itself serves TLS, change the Service protocol and the probe scheme in the same change and
test it on staging; a probe speaking HTTP to a TLS port fails closed.

## Metrics and alerting

`/metrics` carries the engine families and the HTTP families in Prometheus text format. The
full list is in the [CLI reference](cli.md#metrics); the HTTP families are the ones an SLO is
written against:

- `orbix_http_responses_total{status="<code>"}` -- every finished HTTP response, split by the
  status the handler wrote, including the 401, 429 and 504 written by the auth, rate-limit and
  deadline layers. A `/metrics` scrape is not counted.
- `orbix_http_request_duration_seconds` -- a histogram of whole-handler time; for a stream this
  is the whole stream, not a first-token figure. Bounds are 1, 2.5, 5, 10, 25, 50, 100, 250,
  500ms and 1, 2.5, 5, 10, 30, 60, 120s.
- `orbix_time_to_first_token_seconds` -- a histogram fed only by a stream that wrote its first
  content chunk. A blocking (`stream=false`) request and a stream that ended before its first
  chunk record no sample at all. Bounds are 10, 25, 50, 100, 250, 500ms and 1, 2.5, 5, 10, 20,
  30, 60s.
- `orbix_http_endpoint_request_duration_seconds{endpoint="<pattern>"}` -- the same duration
  split by a bounded endpoint label: the five v1 route patterns, `/healthz`, `/readyz` and
  `other` for unmatched paths. `/v1/models/{model}` is one series whatever the model id, and a
  raw path never becomes a label. The unlabeled histogram above is unchanged.

The HTTP families are always present, so a zero is a measurement rather than "the feature is
off"; they are exported by `internal/server/httpmetrics.go`. `/metrics` is excluded on
purpose: a scrape would make every sample a function of the scrape interval, and a scrape's
latency is the scraper's, not a client's. Health probes are *not* excluded -- `/healthz` and
`/readyz` are ordinary counted requests -- which matters on a low-traffic deployment where the
kubelet's 200s can dominate the denominator and the p95.

The engine families are still conditional: the pool gauges and `orbix_kv_pool_bytes` without
`--blocks`, the trace counter without `--otlp-endpoint`, and the auth and rate-limit counters
without those flags. An omitted family is not a zero: a dashboard that treats "no data" as
"zero" reports a healthy server that is not being measured.

Two planned-memory gauges are exported for sizing: `orbix_weights_resident_bytes` (always) and
`orbix_kv_pool_bytes` (paged only). They are the configured footprint -- weights at four bytes
per widened parameter (or the encoded size for a kept quantized matrix) plus the pool -- not
the process's RSS; the Go runtime and transient batches sit on top. Alert on a config ratio with
`OrbixPlannedMemoryNearLimit`, and on the live working set with cAdvisor's
`OrbixContainerMemoryNearLimit` below.

A minimal scrape configuration against the Service, with authentication enabled:

```yaml
scrape_configs:
  - job_name: orbix
    scrape_interval: 15s
    metrics_path: /metrics
    scheme: http
    authorization:
      type: Bearer
      credentials_file: /etc/prometheus/orbix-api-key
    static_configs:
      - targets: ["orbix.orbix.svc:80"]
```

Without `--api-key`, delete the `authorization` block. With TLS at the server, change `scheme` and
the target as well. The alert rules group by `namespace` and `pod`; a Kubernetes service-discovery
scrape supplies both through relabeling, while a static target has only `instance` and the rules
still evaluate with empty grouping labels. `/metrics` is not one of the probe paths, so it is
subject to `--rate-limit`:
a 15-second interval is well inside any sensible bucket, and the probes do not spend tokens, but
size the bucket with the scrape in mind or terminate limiting at the ingress.

### The rules

[`deploy/prometheus/orbix.rules.yml`](../deploy/prometheus/orbix.rules.yml) contains the alerts
whose expressions use only orbix families:

| Alert                                 | Fires when                                                   |
| ------------------------------------- | ------------------------------------------------------------ |
| `OrbixHTTP5xxRatioHigh`               | 5xx responses exceed 1% of all HTTP responses over 10m       |
| `OrbixHTTPRequestDurationP95High`     | whole-handler p95 above 10s over 15m                         |
| `OrbixHTTPRequestDurationP99High`     | whole-handler p99 above 60s over 15m                         |
| `OrbixEndpointRequestDurationP95High` | one inference endpoint's p95 above 10s over 15m              |
| `OrbixTTFTP95High`                    | stream TTFT p95 above 2.5s over 10m                          |
| `OrbixQueueFullRefusals`              | the queue-full counter is moving -- 503s with `Retry-After`  |
| `OrbixKVPoolRefusals`                 | the pool counter is moving -- 503 or an in-band stream error |
| `OrbixServerErrorRatioHigh`           | `reason="error"` exceeds 0.2% of submitted sequences         |
| `OrbixQueueBacklog`                   | the backlog is longer than one full scheduling round         |
| `OrbixActiveSaturated`                | every scheduling slot has been busy for fifteen minutes      |
| `OrbixKVPoolNearlyFull`               | less than 5% of the pool is free (paged servers only)        |
| `OrbixAuthFailures`                   | the 401 counter is moving (only with `--api-key`)            |
| `OrbixRateLimited`                    | the 429 counter is moving (only with `--rate-limit`)         |
| `OrbixTraceSpansDropped`              | traces are incomplete (only with `--otlp-endpoint`)          |

`OrbixHTTP5xxRatioHigh` is the SLO symptom rule. Its denominator is every finished HTTP response
(probes included, `/metrics` excluded), and `clamp_min(..., 1e-9)` guards the division by zero:
with no traffic the numerator has no series either, so the rule is absent rather than `0/0`. The
threshold is 1%, twice the 99.5% availability target below. The `status` label says what to do:
503 points at OrbixQueueFullRefusals or OrbixKVPoolRefusals, 504 at `--request-timeout`, and 500
at the access log. Status 401 and 429 are 4xx and deliberately outside the ratio; they have their
own counters and their own rules.

The latency alerts use `histogram_quantile` over the histograms above. A quantile that lands
inside a wide bucket is only as precise as that bucket, so the shipped thresholds sit on bucket
boundaries where possible: TTFT at 2.5s, duration at 10s and 60s. The unlabeled duration
histogram has no path, method or stream label and a stream contributes its whole duration, so
the p95/p99 rules are fleet-wide regression signals;
`OrbixEndpointRequestDurationP95High` reads the endpoint-labelled histogram instead and names
the generation route (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`) whose p95
crossed 10s, while `/v1/models` and probes stay out of it because their latency is not a
generation SLO. A per-endpoint SLO can be written against that label without the ingress. The
TTFT rule has samples only from streams that delivered content: a blocking request, or a stream
that ended before its first chunk, is absent rather than zero, and a deployment serving only
blocking requests has no TTFT data and never fires it.

`OrbixServerErrorRatioHigh` is the engine's view, not a second copy of the HTTP ratio. A
non-streaming failure usually appears in both; a stream that already sent its 200 appears only
here, and in OrbixKVPoolRefusals when the cause is capacity. The cause rules intentionally fire
beside the 5xx ratio -- they name the flag to change while the ratio names the symptom.

[`deploy/prometheus/container.rules.yml`](../deploy/prometheus/container.rules.yml) covers memory.
`OrbixPlannedMemoryNearLimit` compares orbix's planned footprint
(`orbix_weights_resident_bytes` plus `orbix_kv_pool_bytes` when paged) against
`kube_pod_container_resource_limits` -- a config ratio that catches a limit too small for the
weights and pool before any traffic. The live pressure rules use `container_memory_working_set_bytes`
from cAdvisor and `kube_pod_container_status_last_terminated_reason` from kube-state-metrics;
together they catch an OOMKill after the fact and a working set within 10% of the limit before
it. The orbix series need `namespace` and `pod` labels from service discovery for the ratio rule
to fire, so adjust the selectors to your scrape labels.

`just deploy-check` runs the rule check below; validate both files with the same Prometheus
version that will load them:

```bash
promtool check rules deploy/prometheus/orbix.rules.yml deploy/prometheus/container.rules.yml
```

## Failure modes

| What you see                                    | What it is                                                | What to do                                                                                          |
| ----------------------------------------------- | --------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Pod restarts, `OOMKilled` in `kubectl describe` | weights plus pool exceeded the memory limit               | raise the limit, lower `--blocks`, or use a smaller checkpoint; recompute weights as parameters × 4 |
| CrashLoop with `no such file`                   | the checkpoint is not at `--model`                        | fix the volume and the path; check the file is readable by uid 65534                                |
| CrashLoop with a permission error               | the GGUF is root-owned mode 600                           | chmod or chown it to 65534                                                                          |
| Readiness never turns green                     | the model is still loading, or `/readyz` is 404           | raise the startup allowance; use an image with `/readyz` or probe `/healthz`                        |
| `OrbixHTTP5xxRatioHigh` firing                  | 500, 503 or 504 in `http_responses_total`                 | split by `status`; 503 -> queue/pool rules, 504 -> `--request-timeout`, 500 -> access log           |
| TTFT or duration p95/p99 alert                  | queue wait, prefill/decode slowdown, or a long stream     | check queue and pool first, then `orbix bench`; TTFT covers streams only                            |
| 503 with `Retry-After`, queue counter moving    | the backlog is full                                       | raise `--max-queued`/`--max-active`, add replicas, or shed load                                     |
| 503 or an in-band error, pool counter moving    | a running sequence could not get a block                  | raise `--blocks`, lower `--block-size`, shorten prompts or `max_tokens`                             |
| 400 naming "blocks"                             | the request needs more blocks than the pool can ever hold | raise `--blocks` or make the request smaller; retrying does not help                                |
| A stream ends without `[DONE]`                  | the drain grace expired or the pod was killed             | check the error chunk for the shutdown cause, raise `--shutdown-grace` below the pod grace, retry   |
| 504 `request_timeout`                           | `--request-timeout` expired                               | raise it, lower `--max-tokens`, or shrink the batch                                                 |
| 401 next to a new client                        | auth is on and the token is missing or stale              | fix the client; check the access log for the path and source                                        |
| 429 with `Retry-After`                          | the rate bucket for that key or IP is empty               | raise `--rate-limit`/`--rate-burst`, or move limiting to the ingress                                |
| `OrbixTraceSpansDropped` firing                 | collector down, slow, or rejecting inside a 200           | check the collector's own metrics first; requests keep succeeding                                   |
| CPU throttling while latency climbs             | `limits.cpu` is below what the batch needs                | remove the limit or raise it and add CPU; check `--max-active`                                      |

Two of these deserve a second sentence. An OOMKill after a deploy is usually a copied
`--blocks`: the pool's size follows the block count, not the checkpoint. And a stream cut on a
rolling update still has a 200 status: the body ends with a `finish_reason: "error"` chunk naming
the cause and stops before `[DONE]`, so clients must treat the sentinel as the completion signal
rather than the status code.

## SLOs without a GPU

Orbix's inference path is CPU by default; the base deployment requests no GPU resource and needs
no CUDA driver at run time. The GPU overlays are opt-in, and the CPU SLOs below are what the
default deployment can be held to. The linux/amd64 binary can enumerate CUDA devices for an
operator (`orbix gpu-info`), and the GPU paths move a decode layer, or several cards' worth of
layers, heads or experts, onto the device. They are measured prototypes, not a different
product: data-parallel across four cards measured 3.36x
([below](#data-parallel-multi-gpu)), and PP4 measured about twice the batch rate of one card,
while TP and DCP are slower than one card and exist for memory and correctness reasons
([Performance](performance.md)). Every parallel path is single-node, and the cuBLAS/whole-layer
paths are non-bit-exact. That is a positioning statement as much as a deployment fact: for a 7B
model at high concurrency, a CPU deployment is not a cheaper version of a GPU one, it is a
different scale. The capacity plan and the SLOs should say so; [GPU parallel deployment
matrix](#gpu-parallel-deployment-matrix) is where a GPU deployment starts, and the CPU targets
below remain the ones with a measured baseline.

| SLO                 | Suggested target                      | Where the number comes from                                                                                                                   |
| ------------------- | ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Availability        | 99.5% of responses answer without 5xx | `30 × 24 × 0.005 = 3.6` hours of budget a month; `orbix_http_responses_total{status=~"5.."}`; probes included                                 |
| Capacity refusals   | < 0.25% of requests over 30 days      | `OrbixQueueFullRefusals`/`OrbixKVPoolRefusals` and `status="503"`; the 5xx alert fires at 1%, twice the total budget                          |
| In-band errors      | < 0.1% of sequences                   | `reason="error"` counter; the alert fires at 0.2%                                                                                             |
| First-token latency | p95 from `orbix bench`                | `orbix_time_to_first_token_seconds` p95; streams only, blocking replies have no sample                                                        |
| Request duration    | p95/p99 from `orbix bench`            | `orbix_http_request_duration_seconds` (whole handler, whole stream) or per route via `orbix_http_endpoint_request_duration_seconds{endpoint}` |
| Inter-token latency | client-side only                      | Not derivable from `/metrics`; use the client or the bench                                                                                    |
| Throughput          | peak measured tokens/s × 0.5 headroom | `orbix bench` median                                                                                                                          |

The percentages are policy choices, not measurements. The latency and throughput targets must be
set on the host and checkpoint that will run; the histograms give you p95/p99 and TTFT once there
is traffic. The unlabeled duration histogram mixes blocking and streaming requests, so use the
`endpoint`-labelled histogram for a per-route SLO. TTFT is stream-only: a
blocking-only deployment has no samples and the TTFT alert cannot fire, so write its latency SLO
against request duration. The shipped thresholds are starting points -- 2.5s for TTFT and 10s/60s
for duration, all on bucket boundaries -- and should be moved to the baseline from the next
section. The practical reading of the CPU-only constraint is to keep the model small, keep
`--max-active` below the point where per-request latency misses the target, and add replicas for
throughput rather than expecting a bigger node to behave like a GPU.

### GPU containers

There are two images. `Dockerfile` is the CPU image: distroless, dynamically linked against
glibc because the CUDA binding in `internal/cuda` uses purego's dynamic imports, and with no
CUDA library beyond what the host injects. `Dockerfile.gpu` is the GPU image: the same binary
on `nvidia/cuda:12.9.1-runtime-ubuntu24.04`, which supplies libcublas and libnccl for
`--gpu-fast`, `--gpu-full` and the parallel modes. Neither image contains libcuda, the NVIDIA
driver or the container toolkit; those are injected by the host or the cluster. `gpu-info`
works in both, because it needs only the injected libcuda. With an image built from this tree,
the two checks are:

```bash
# CDI: works when the toolkit has generated a spec and the runtime supports its version.
podman run --rm --device nvidia.com/gpu=all orbix-gpu:dev gpu-info

# Or the NVIDIA OCI runtime directly.
podman run --rm --runtime /usr/bin/nvidia-container-runtime \
  -e NVIDIA_VISIBLE_DEVICES=all orbix-gpu:dev gpu-info
```

Without either, `gpu-info` exits 1 rather than crashing. The specific surfaces:

- Docker: install the NVIDIA Container Toolkit and pass `--gpus all` (or
  `--device nvidia.com/gpu=0` on a CDI-configured host). Without it, `docker run <image>
  gpu-info` exits 1 with `CUDA driver unavailable: dlopen libcuda.so.1: ...`.
- Kubernetes uses the overlays in [GPU parallel deployment matrix](#gpu-parallel-deployment-matrix);
  the base manifests stay CPU-only.
- The embedded PTX targets `compute_80`; the injected driver must be recent enough to JIT it
  (measured with 595.45.04 / CUDA 13.2). A driver that is too old fails module load with
  `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`, which the load reports rather than falling back.
- `serve --gpu-device N --gpu-fast` dequantizes the encoded matrices to FP32 and runs the
  single-row projections through cuBLAS; adding `--gpu-full` keeps device KV/attention on the
  device, and the dense path also keeps RMSNorm/residual, FFN and lm_head there. EP uses device
  attention/KV on rank 0 with its expert FFN on the owner ranks. `--gpu-device` implies
  `--quantized-weights`, the default (no flag) never opens the driver, and a requested GPU that
  cannot be opened is a load failure rather than a silent CPU fallback. Without `--gpu-full`
  prefill and batches stay on the CPU; under `--gpu-full` prefill runs on the device and
  sampling stays on the host. [Performance](performance.md) has the measured results.
- The overlay keeps the base `runAsUser: 65534`, read-only root filesystem and dropped
  capabilities. Device nodes and driver libraries are injected by the NVIDIA runtime/device
  plugin, not granted by adding a privileged container or a hostPath; do not relax the base
  securityContext to make GPU access work.

**One process owns its GPUs; which GPUs and what it does with them is the matrix.** The
single-device path (`--gpu-device`) opens one CUDA context and holds the whole decode layer on
one card, so scaling across cards is data-parallel: one replica per GPU behind the Service
(`gpu-dp`). The parallel paths instead give one process several cards: `--parallel pp` splits
layers into pipeline stages, `tp` shards attention heads and the FFN, `ep` puts expert slices on
separate cards, and `dcp` splits KV heads evenly across the requested ranks (DCP2 and DCP4, when the model has enough heads). All four are wired into the engine
and measured on one node; the numbers, per-card memory and restrictions are in
[GPU parallel deployment matrix](#gpu-parallel-deployment-matrix).

### GPU Kubernetes deployment

The base manifests request no GPU because the CPU path is the default. The simplest GPU variant
is a kustomize overlay, [`deploy/kubernetes/overlays/gpu/`](../deploy/kubernetes/overlays/gpu),
applied instead of the base:

```bash
kubectl apply -k deploy/kubernetes/overlays/gpu
```

The overlay inherits what every GPU shape needs -- the `nvidia` runtime class, the device-plugin
resource, the node selector and toleration, and the CUDA image -- and the prerequisites for all
of them are listed once under [GPU, node and NCCL requirements](#gpu-node-and-nccl-requirements).
The single-device path needs only libcuda; the image is still `Dockerfile.gpu`'s, because an
overlay is chosen per deployment, not per flag.

The patch requests and limits exactly one `nvidia.com/gpu` per pod, so each replica consumes one
whole GPU. The base `replicas: 2` therefore needs two GPUs, and the rolling update's
`maxSurge: 1` needs a third while the new pod starts; on a two-GPU pool set `maxUnavailable: 1`
and `maxSurge: 0` (see [Rolling upgrades and draining](#rolling-upgrades-and-draining)). The
overlay appends `--gpu-device 0` to the base args -- the device plugin makes the assigned card
the only visible one, so index 0 names it; `--gpu-device` implies `--quantized-weights`, and a
model that cannot be opened on the device fails the load rather than silently using the CPU.
For four one-GPU replicas use `gpu-dp`, which also sets `maxSurge: 0`; for several cards in one
process use the matrix below. Remove the overlay and run the base Deployment for the CPU path.

The overlay does not touch the base `runAsUser: 65534`, the read-only root filesystem, dropped
capabilities, or the readiness probe: device nodes and driver libraries are injected by the
NVIDIA runtime/device plugin, so no privileged container or hostPath is needed. Readiness stays
`/healthz`; a pod whose GPU cannot be opened never reaches it. `just deploy-check` renders every
overlay and validates the runtime class, GPU request/limit, parallel flags, replica count,
rolling update, PDB, Service selector, and the inherited non-root/read-only context and probes.

### Data-parallel multi-GPU

For a local or bare-metal GPU node, start one whole-layer replica per GPU and put Caddy's
least-connections proxy in front:

```bash
for spec in "4 18110" "5 18111" "6 18112" "7 18113"; do
  set -- $spec
  ./bin/orbix serve --model /models/model.gguf --addr 127.0.0.1:$2 \
    --workers 32 --max-active 8 --max-queued 16 \
    --gpu-device $1 --gpu-fast --gpu-full &
done
caddy run --config deploy/gpu-parallel/Caddyfile
```

The Caddyfile sends each request to the replica with the fewest in-flight connections, health
checks `/healthz` every five seconds, and sets `flush_interval -1` so SSE chunks are not
buffered. The four-GPU smoke measured 594 requests in 60 s at concurrency 32, all 200, against
177 requests for one GPU at concurrency 8; p95 was 5.91 s against 4.90 s. That is **3.36x**, not
4x: Caddy's snapshot of in-flight work can be uneven, and the mixed load includes embeddings.
That smoke predates device prefill, so the gap it attributes to CPU prefill is no longer measured;
re-run the soak before using 3.36x as a current figure. All four backends must return their device
KV slot on a finished or cancelled request; the embedding path had to be fixed to do so before
the pool stopped returning 500s.

#### Secure pool

The Caddyfile above is the loopback development profile: it terminates no TLS and the backends
require no key. For a pool that clients reach over a network, use
[`Caddyfile.secure`](../deploy/gpu-parallel/Caddyfile.secure) and give every backend the same key
file, so a key rotation reaches all four through the existing file reload:

```bash
install -m 600 /dev/null /etc/orbix/api-keys
printf '%s\n' "$ORBIX_API_KEY" > /etc/orbix/api-keys
for spec in "4 18110" "5 18111" "6 18112" "7 18113"; do
  set -- $spec
  ./bin/orbix serve --model /models/model.gguf --addr 127.0.0.1:$2 \
    --workers 32 --max-active 8 --max-queued 16 \
    --api-key-file /etc/orbix/api-keys --rate-limit 20 --rate-burst 40 \
    --gpu-device $1 --gpu-fast --gpu-full &
done
ORBIX_TLS_CERT=/etc/orbix/tls/fullchain.pem \
ORBIX_TLS_KEY=/etc/orbix/tls/privkey.pem \
  caddy run --config deploy/gpu-parallel/Caddyfile.secure
```

The proxy terminates TLS and forwards `Authorization` unchanged; authentication, the key file's
30-second reload, `/metrics` auth and the per-key rate buckets stay in orbix. `/healthz` and
`/readyz` are exempt from both auth and the rate limit, so Caddy's health check needs no key.
Keep the backends on `127.0.0.1` and do not expose ports 18110-18113: they speak plain HTTP and
only the proxy holds the certificate.

Two consequences of putting a proxy in front are worth knowing before choosing the rate limit:

- The bucket is keyed by the authenticated key's fingerprint when auth is on, else by the peer address
  (`internal/server/guard.go`). Behind Caddy every unauthenticated request appears to come from
  `127.0.0.1`, so a proxied pool must require keys if it wants per-client limits; otherwise all
  clients share one bucket per replica.
- The limit is per process. Four replicas with `--rate-limit 20` admit up to 80 requests/s
  across the pool, and least-connections can move one client between replicas between requests,
  so treat the aggregate as the bound and keep the per-replica number generous enough for one
  client's burst.

Check the front end before pointing clients at it (use `--cacert` with a real certificate
instead of `-k`, which is for a self-signed test pair):

```bash
curl -sk -o /dev/null -w '%{http_code}\n' https://127.0.0.1:8443/healthz     # 200
curl -sk -o /dev/null -w '%{http_code}\n' https://127.0.0.1:8443/v1/models   # 401
curl -sk -o /dev/null -w '%{http_code}\n' \
  -H "Authorization: Bearer $ORBIX_API_KEY" https://127.0.0.1:8443/v1/models  # 200
```

`caddy validate` checks the profile without binding a listener:
`ORBIX_TLS_CERT=... ORBIX_TLS_KEY=... caddy validate --config deploy/gpu-parallel/Caddyfile.secure`.
Replace the certificate files and run
`ORBIX_TLS_CERT=... ORBIX_TLS_KEY=... caddy reload --force --config deploy/gpu-parallel/Caddyfile.secure`
to rotate TLS. The environment variables must be present on the reload as well: the profile
references them as `{$ORBIX_TLS_CERT}`, so a reload without them fails at adaptation ("wrong
argument count ... after 'tls'") and keeps the old certificate. `--force` is not optional: the
adapted configuration is identical when only the files change, and a plain reload answers
"config is unchanged" and keeps serving the old certificate. The admin endpoint
that reload needs stays on `localhost:2019`, so do not expose it. The key file needs only a
SIGHUP (or the 30-second poll) on each backend.

A GPU-pool check (2026-12-15): two TP2 backends with `--api-key-file` behind this profile on
:8443: no key got 401, the configured key got 200, and 160 authorized completions with one backend
killed all returned 200; the restarted backend was re-admitted by the health check. Rewriting the
key file and sending SIGHUP gave old-key 401 / new-key 200, and reloading a fresh certificate
changed the served serial while requests stayed 200. Rate limiting was exercised on the CPU
replicas earlier; on this pool see the per-backend note below.

Rate limits are per backend process, not per pool. One TP2 backend with `--rate-limit 1
--rate-burst 1` answered 200/429/429/429 to four immediate requests, while two replicas behind
Caddy gave one 200 each before their buckets tripped. For a pool-wide rate R, set
`--rate-limit R/N` on each of the N replicas, or enforce the limit at the proxy.

#### Replica failure

Both Caddyfiles retry a failed upstream on another replica for two seconds
(`lb_try_duration 2s`, `lb_try_interval 100ms`) and eject it for 30 seconds after a connection
failure (`fail_duration 30s`), while the active probe runs every two seconds. This is not
cosmetic. `least_conn` sees a dead replica as the least loaded one -- it has zero in-flight
connections -- so without retries a kill produces a burst of 502s until the next health check
removes it. Measured with 300 completions at concurrency 8 and one of four replicas killed three
seconds in:

| profile                                   | 200 | 502 |
| ----------------------------------------- | --- | --- |
| health check only, 5 s interval, no retry | 76  | 224 |
| retry + 2 s check (the committed profile) | 300 | 0   |

The four-replica baseline for the same workload was 1058-1096 tok/s at p50 345 ms; with one
replica down the remaining three kept answering 200, and after a restart Caddy logged
`host is up` and the resumed replica took its share again. Two limits are worth stating: the
retry replays the request on another replica, and completions are not idempotent -- a retry after
a backend accepted the request can produce a second generation, so the proxy's retry is only safe
while the failed attempt cannot have been processed (a connect failure is; a backend that dies
after accepting may still truncate the client's stream, and Caddy does not retry once the response
has started). The client is the only layer that can decide whether re-sending a cut stream is
acceptable, using no `[DONE]` as the incomplete signal (see
[Usage](usage.md#behind-a-reverse-proxy)). The other limit: the probe checks the HTTP process, not
the GPU -- a hung engine that still answers `/healthz` is not ejected. Verify that a restarted
replica owns its port: a duplicate start fails with `bind: address already in use` and the old
process keeps serving.

The same pattern was checked with multi-GPU replicas: two TP2 processes
(`--gpu-devices 4,5` and `6,7`) behind one Caddy instance. The two-replica baseline was
628.6 tok/s at p50 560 ms (80 completions of 48 tokens, concurrency 8); killing one TP2 process
under 300 requests left 300/300 at 200 with no errors, the survivor kept serving, and the killed
process released both of its cards. After restarting it, Caddy logged `host is up` and the pool
returned to 663.5 tok/s at p50 557 ms. Replica redundancy therefore does not require single-GPU
servers. PP4 replicas were then checked for correctness with both four-stage processes running on
cards 0-3 and 4-7: the two-replica baseline was 842.9 tok/s at p50 437.8 ms, killing one under
300 requests left 300/300 at 200 and the survivor kept serving, and after restart Caddy logged
`host is up` with 80 requests back at 843.2 tok/s and p50 437.9 ms. The post-kill throughput
sample (153 tok/s) is not interpreted because the survivor sat on cards 0-3, which another
tenant was using. DCP2 replicas were checked the same way: two-replica baseline 243.3 tok/s at
p50 1384 ms, 300/300 after killing one, and 288.1 tok/s at p50 1250 ms after its restart.

SSE is not buffered by this profile: `flush_interval -1` is what keeps chunks moving, and a
64-token stream through Caddy produced 66 `data:` events plus `[DONE]` with time-to-first-byte
13-15 ms (146 ms cold) against 238-410 ms totals. A buffering proxy would show the first byte
only at the end.

A kill during an active stream behaves differently: the process drains the request, so the client
still gets HTTP 200 and the final `finish_reason` chunk, but in two runs the `[DONE]` sentinel
never arrived (an unkilled request on the same pool does send it). Treat a closed stream without
`[DONE]` as a possible truncation and retry the request; Caddy cannot retry once the response has
started, because the request may already have run on the backend and the 200 committed the reply.
That measurement predates the current cut shape -- a `finish_reason: "error"` chunk naming the
shutdown and no `[DONE]` (see [Usage](usage.md#behind-a-reverse-proxy)) -- and the omission is
deliberate either way: the completion handler withholds `[DONE]` when the stream was cancelled, so
the sentinel is exactly what tells a client whether it may keep the reply.

In Kubernetes the same shape is
[`overlays/gpu-dp`](../deploy/kubernetes/overlays/gpu-dp): one GPU per pod, four replicas, the
Service balancing connections, and `maxSurge: 0` with `maxUnavailable: 1` so a four-GPU pool can
roll without a fifth card. This is data parallelism: every pod holds the full checkpoint, so
memory and time-to-first-token do not shrink with more GPUs.

## GPU parallel deployment matrix

Six overlays differ in how many GPUs one pod owns and what the process does with them. They all
include [`gpu-common`](../deploy/kubernetes/overlays/gpu-common) for the runtime class, node
selector, toleration and CUDA image, and all inherit the base namespace, model volume, Service,
PDB, securityContext and probes. `just deploy-check` renders each one and asserts the GPU count,
flags and pod-level fields below, so a changed matrix fails the gate rather than a cluster.

| Overlay    | GPUs/pod | Replicas | Args added to the base                                                   | Model                                                       |
| ---------- | -------- | -------- | ------------------------------------------------------------------------ | ----------------------------------------------------------- |
| `gpu`      | 1        | 2        | `--gpu-device 0 --gpu-fast --gpu-full`                                   | dense; whole decode layer on one card                       |
| `gpu-dp`   | 1        | 4        | inherited from `gpu`                                                     | dense; four replicas behind the Service                     |
| `gpu-pp4`  | 4        | 1        | `--gpu-devices 0,1,2,3 --parallel pp --gpu-fast --gpu-full --workers 32` | dense; measured on Qwen2.5-0.5B                             |
| `gpu-tp2`  | 2        | 1        | `--gpu-devices 0,1 --parallel tp --gpu-fast --gpu-full`                  | dense; q heads and FFN split; measured on Qwen2.5-0.5B      |
| `gpu-ep2`  | 2        | 1        | `--gpu-devices 0,1 --parallel ep --gpu-fast`                             | mixture-of-experts only; measured on TinyMixtral-4x248M MoE |
| `gpu-dcp2` | 2        | 1        | `--gpu-devices 0,1 --parallel dcp --gpu-fast --gpu-full`                 | dense; even q/KV head split (DCP2/DCP4); Qwen2.5-0.5B       |

The flag rules are the server's, not the manifest's: `--gpu-devices` is exclusive with
`--gpu-device` and every parallel mode needs `--gpu-fast`; pp/tp/dcp also require `--gpu-full`,
and ep accepts it to keep attention and its KV on rank 0's device (without it they stay on the
CPU). The model restrictions come from the load path; `orbix model inspect --gpu <path>` prints
the per-mode refusal list and whether a checkpoint passes it, and
[CLI](cli.md#cli-reference) is its reference. DCP accepts any rank count that divides the q and
KV heads (two for Qwen2.5-0.5B, four for a model with four or more KV heads) and requires NCCL.
TP device prefill requires NCCL; without NCCL TP prefills on the CPU and uploads KV. EP
exchanges rows between rank 0 and the expert owners with grouped NCCL Send/Recv when
`libnccl.so.2` is present and falls back to the host dispatch without it.
[Performance](performance.md#pipeline-parallel) has the measured throughput and per-card memory
for each path. The shapes are Qwen2.5-0.5B Q4_0 (EP: TinyMixtral Q8_0) on A100-SXM4-80GB, so
they size a deployment; they do not promise it.

### The GPU image

Every overlay in the matrix deploys `ghcr.io/pplmx/orbix-gpu:dev` (the `images` transformer in
`gpu-common`), built from [`Dockerfile.gpu`](../Dockerfile.gpu). The CPU image is not usable
here: it is distroless and has neither library, so `--gpu-fast` fails with `qmat: open cuBLAS:
cublas: dlopen libcublas.so.12: ...` and DCP fails with `llama: DCP requires libnccl.so.2 for
the o all-reduce`.

`Dockerfile.gpu` keeps the same build stage as `Dockerfile` and swaps the runtime for
`nvidia/cuda:12.9.1-runtime-ubuntu24.04`, pinned by version tag. That base already installs the
two libraries, so the Dockerfile runs no package installation and has no floating apt step:

| Library           | Base package                   | Used by                                          |
| ----------------- | ------------------------------ | ------------------------------------------------ |
| `libcublas.so.12` | `libcublas-12-9=12.9.1.4-1`    | `--gpu-fast`/`--gpu-full` (`internal/cublas`)    |
| `libnccl.so.2`    | `libnccl2=2.27.3-1+cuda12.9`   | `--parallel tp`/`dcp` (`internal/nccl`)          |

The versions are the base image's own `NV_LIBCUBLAS_PACKAGE` and `NV_LIBNCCL_PACKAGE` values; a
CUDA base bump can change them, which is why the verification is a command.

```bash
just gpu-image
```

The recipe runs `podman build --format docker -f Dockerfile.gpu -t orbix-gpu:dev .` and then
`scripts/verify_gpu_image.sh orbix-gpu:dev`. The first build pulls about 2.3 GiB, almost all of
it cuBLAS. `--format docker` keeps `HEALTHCHECK`, which buildah's default OCI export drops.
On a host whose default podman storage is unusable, pass the store flags through
`PODMAN_STORE_ARGS`; the recipe forwards them to the build and the verifier, so both see the
same image.
The script checks what the Dockerfile promises: `Config.User` is `65534:65534`, `STOPSIGNAL` is
`SIGTERM`, the entrypoint is `/orbix` with the healthcheck probe, and `ldconfig` resolves both
libraries *inside the image* with every `ldd` dependency resolved. It then runs `orbix gpu-info`
with a CDI device or the NVIDIA runtime when one is present; without either it says `skip`
rather than pretending, and `--require-gpu` turns that into a failure. The device check needs
the injected driver; the library checks do not.

To publish, tag and push what you built, then point the overlay at the digest rather than the
tag -- a tag is mutable, and a rollout that silently changes server code is the one thing an
incident review cannot reconstruct:

```bash
podman tag orbix-gpu:dev registry.example.com/orbix-gpu:0.5.0
podman push registry.example.com/orbix-gpu:0.5.0
# gpu-common's images entry (or the same block in the overlay you apply):
#   images:
#     - name: ghcr.io/pplmx/orbix
#       newName: registry.example.com/orbix-gpu
#       digest: sha256:<digest>
```

The base tag is a multi-arch manifest (amd64 and arm64); a digest pins one architecture. The
image keeps uid/gid 65534, a read-only root filesystem (the healthcheck and the server write
nothing) and `SIGTERM`, and it contains no libcuda, no model and no NVIDIA entrypoint. The base's
`NVIDIA_REQUIRE_CUDA` was only a warning from that entrypoint; the real driver floor is the PTX
below.

### GPU, node and NCCL requirements

None of this is created by the repository:

- **Driver.** libcuda is injected from the host by the NVIDIA container runtime (`nvidia`
  runtime class in Kubernetes, CDI or `--gpus` for one container). The embedded PTX targets
  `compute_80`, so the driver has to JIT it: measured with 595.45.04 / CUDA 13.2. An older
  driver fails the load with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`, which the load reports
  rather than falling back to the CPU.
- **Device plugin.** An NVIDIA device plugin or GPU Operator that advertises
  `nvidia.com/gpu` on the nodes, and a `RuntimeClass` named `nvidia`. The overlay requests the
  resource as both request and limit; Kubernetes rejects an extended resource where they
  differ.
- **Nodes and labels.** A selector matching the GPU nodes. The shipped
  `orbix.example.com/gpu-node: "true"` is a placeholder; replace the key with the one the pool
  carries (GPU Feature Discovery's `nvidia.com/gpu.product` is one candidate). The overlay
  tolerates `nvidia.com/gpu` with `operator: Exists`, `effect: NoSchedule`.
- **Devices in the pod.** The container sees only the cards the device plugin assigned, and CUDA
  numbers them from 0 in that order. `--gpu-devices 0,1` therefore means "the two cards this pod
  was given", not host indices 0 and 1; a four-GPU pod gets all four as 0-3. Do not widen the
  set with `NVIDIA_VISIBLE_DEVICES` overrides or a hostPath to `/dev/nvidia*`.
- **NCCL and `/dev/shm`.** NCCL's intra-node handshake goes through shared memory, and a pod's
  default `/dev/shm` is 64 MiB. `gpu-tp2` and `gpu-dcp2` mount a 1 GiB `emptyDir` with
  `medium: Memory` at `/dev/shm`; a data-parallel or PP deployment does not need it (PP stages
  communicate through host memory). DCP fails without NCCL; TP falls back to a host all-reduce
  and names the backend in the banner.
- **The mount.** Every overlay reads `/models/model.gguf` from the `orbix-models` claim. Put
  the row's checkpoint there (readable by uid 65534) or change `--model` in the patch. The
  claim and the image are the two places a wrong choice shows up only at load.

### Capacity, replicas and the cache

Measured resident device memory while serving Qwen2.5-0.5B Q4_0 with `--blocks 512
--block-size 16 --max-active 8`, after the health check and without load, on 2026-12-15:

| shape  | cards | MiB per card                  |
| ------ | ----- | ----------------------------- |
| single | 1     | 9201                          |
| tp2    | 2     | 4853 / 4853                   |
| tp4    | 4     | 4409 / 4387 / 4409 / 4387     |
| pp4    | 4     | 2335 / 2335 / 2335 / 2855     |
| dcp2   | 2     | 5689 / 5169                   |

These are the KV arena plus the resident weights, so they move with `--blocks`, context length and
`--max-active`; tp2 splits the projections across two cards, and pp4 holds only its stage's
layers, while the KV arena stays per rank.

- **Cards the pool needs.** `gpu` 2, `gpu-dp` 4, `gpu-pp4` 4, `gpu-tp2`/`gpu-ep2`/`gpu-dcp2` 2,
  plus host CPU and memory for the model process. GPU request == limit, so a pod schedules only
  when all of its cards are free on one node.
- **Rollouts.** `gpu-dp`, `gpu-pp4`, `gpu-tp2`, `gpu-ep2` and `gpu-dcp2` set `maxSurge: 0` and
  `maxUnavailable: 1`, so a pool sized exactly to the overlay can still roll: the new pod
  starts after the old one releases its cards. Raising `maxSurge` buys a smoother hand-off and
  costs one replica's GPUs of spare capacity. `gpu` keeps the base's `maxSurge: 1`, so a roll
  needs a third card; change it or use `gpu-dp`.
- **Drains.** The single-replica overlays switch the base PDB from `minAvailable: 1` to
  `maxUnavailable: 1`; the base value refuses every voluntary eviction when there is one pod.
  `gpu-dp` keeps `minAvailable: 1`.
- **Eight device KV slots, not `--max-active`.** The single-device whole-layer path and
  PP/TP/DCP own eight device KV slots per rank, allocated when the model is opened. The device
  footprint does not shrink when `--max-active` is lowered, and `engine.New` refuses
  `--max-active` above 8 on those paths. The base passes exactly 8. EP without `--gpu-full`
  keeps attention and its KV on the CPU and is not bound by 8; with `--gpu-full` rank 0 owns
  eight device KV slots and the same limit applies.
- **Paged versus contiguous.** The base passes `--blocks 2048 --block-size 16`, a paged cache:
  blocks are shared across sequences, the pool bounds memory instead of every request
  reserving a context, and `--prefix-cache` can reuse blocks. Both layouts fill the device
  slots: device prefill writes each rank's KV directly, a reused prefix uploads its adopted host
  blocks into the slot and writes the new positions back into fresh host blocks, and a
  CPU-prefill fallback copies the cache once before decode. Removing `--blocks` switches to the
  contiguous arena, where every
  sequence reserves the whole context at Submit: at `--max-active 8` a 32k checkpoint reserves
  eight 32k arenas (24 KiB per position on the example), which is why the manifests keep paging on. TP
  replicates KV on each rank without NCCL and splits it by KV head when NCCL is present, DCP
  halves it per rank, PP splits it by layer, and EP with `--gpu-full` keeps one device KV copy
  on rank 0; those differences, not `--blocks`, drive the per-card figures in
  [Performance](performance.md#tensor-parallel).
- **Host memory.** The widened CPU weights (the fallback and reference) live in host memory on
  every path; on EP the router and the CPU attention/KV fallback (without `--gpu-full`) stay
  there too, and device prefill does not remove the host weights. The replicated dense weights
  and lm_head are also uploaded to rank 0's GPU.
  `gpu-pp4` and `gpu-tp2` inherit the 0.5B base's 4-6 GiB; `gpu-ep2` starts from 8-12 GiB
  because the default load widens the expert stacks to float32 before upload; with
  `--quantized-weights` a block-aligned Q4_0/Q8_0 stack stays encoded in host memory and each
  expert is uploaded dequantized only on its owner rank. Measure inside the pod the way
  [Baseline before a rollout](#baseline-before-a-rollout) says, not on the build host.

### Runbook

**A GPU pod never becomes Ready.** `serve` builds the engine -- opens the device, uploads the
weights -- before it listens, so a device failure is an exit, not a hung probe: `kubectl logs`
has the sentence and the pod shows `CrashLoopBackOff`. The startup probe allows five minutes; a
GPU load is seconds on the measured checkpoints, so a pod still starting after that is loading a
larger model or stuck in upload. `kubectl describe pod` saying `insufficient nvidia.com/gpu` is
a pool-size or node-selector problem, not an inference one. A Ready pod's startup banner names
the active path: `gpu-device`/`gpu-full`, `gpu-pp: stage ...`, `gpu-tp: rank ...`, `gpu-ep:
rank ...` or `gpu-dcp: rank ...`; a TP banner also says `(NCCL)` or `(host all-reduce)`, and
the EP `gpu-full` line names `NCCL Send/Recv` or `host dispatch` and, with `--gpu-full`,
`rank 0 device attention/KV`.

**Device out of memory.** Each GPU mode checks every rank before uploading any weights: the
estimate covers that rank's encoded or FP32 weights plus device-attention K/V and scratch, and
keeps 64 MiB of runtime headroom. The refusal names the mode, rank, device, required and free
MiB, for example `llama: TP rank 1 on device 5 needs ... MiB (...) but only ... MiB of ... MiB
is free; reduce the model or context, or use a larger device`. The eight KV slots are fixed,
so lowering `--max-active` does not recover memory: lower the context in the model file, shard
the weights with `gpu-tp2`/`gpu-pp4`, or use `gpu-dcp2` for a long-context model whose per-rank
KV is halved. A memory query the driver cannot answer skips the check and leaves the CUDA
out-of-memory as the error. A host OOM instead shows `OOMKilled` and the container limit in
`kubectl describe`; raise `resources.memory` (the `ep2` values are a starting point) and
re-measure in the pod.

**NCCL fails to initialize.** DCP refuses to load without the library (`llama: DCP requires
libnccl.so.2 for the o all-reduce`); TP and EP fall back to their host paths only when the
library is *missing*, and fail the load on a real NCCL error (`llama: TP NCCL rank N: ...`,
`llama: EP NCCL rank N: ...`). Common
causes are a `/dev/shm` below what NCCL needs (fix with the overlay's memory emptyDir), a driver
and CUDA runtime that do not agree, or the ranks not seeing the same cards. `NCCL_DEBUG=INFO` on
the container prints NCCL's own diagnosis; a working TP pod then banners `NCCL`.

**libcuda, libcublas or libnccl missing.** The three failures have different sentences;
[Troubleshooting](troubleshooting.md#gpu-libraries) maps each to its cause and fix.

## Baseline before a rollout

Run the benchmark on the deployment's own node class and checkpoint before choosing resources or
SLO targets. `orbix bench` prints the conditions it ran under; the first sample of a session reads
lower than the rest, so discard it or run twice and read the second
([Performance](performance.md#performance-expectations) records the gap).

```bash
# Every scenario in one table, with medians over three samples.
orbix bench --model /models/model.gguf --suite --repeat 3

# The concurrency levels the deployment will actually serve at, one run each,
# then repeat the command three times and compare medians.
orbix bench --model /models/model.gguf --concurrency 1 --max-tokens 128 --requests 8
orbix bench --model /models/model.gguf --concurrency 4 --max-tokens 128 --requests 16
orbix bench --model /models/model.gguf --concurrency 8 --max-tokens 128 --requests 16
```

Record the node's CPU model, `nproc`, memory, load average and the Go version with the numbers.
The suite's absolute figures age; its paired rows -- paged against contiguous, reuse against
none, shortest against FIFO -- are the comparisons to carry into a sizing decision. A benchmark
run outside the cluster answers a different question from one inside the pod: run the same command
in a one-off pod or Job with the production image, model volume and CPU limit, so `GOMAXPROCS` and
the memory ceiling are the deployment's. The CPU image has no shell, so the command is `/orbix` itself
rather than a shell wrapper; do not run it against a pod that is serving traffic, where the
benchmark and the server compete for the same quota.

Finally, size the pool from the baseline and the request mix, not from the context window alone.
The pool must hold at least `ceil(context_length / block_size)` blocks for one request to be able
to use the whole window, and enough blocks for the concurrent requests the SLO assumes. With
`--prefix-cache`, add the index's retained prefixes: the pool is the working set for in-flight
requests plus the index, and sizing it for concurrency alone leaves the free-block floor near a
handful ([Configuration](configuration.md) measures the paged cache's floor).

## Soak and mixed load

A benchmark runs a burst; a soak asks whether the process still drains after hundreds of mixed
requests and whether any served path returns something outside 2xx. The harness is
[`scripts/soak.py`](../scripts/soak.py) -- standard library only -- and `just soak` is the same
script with the environment defaults below. It drives an **already running** server: the
checkpoint, API key, rate limit and lifetime belong to the deployment under test, so the recipe
does not start or stop one.

Start the server under the flags the soak should exercise, then point the script at it:

```bash
orbix serve --model /models/qwen2.5-0.5b-instruct-q4_0.gguf --addr :8080 \
  --quantized-weights --api-key "$ORBIX_API_KEY" \
  --rate-limit 500 --rate-burst 500 \
  --blocks 2048 --block-size 16 --max-active 8 --max-queued 64 --prefix-cache &
SOAK_PID=$!
export SOAK_ADDR=http://127.0.0.1:8080
export SOAK_API_KEY="$ORBIX_API_KEY"
export SOAK_MODEL=qwen2.5-0.5b-instruct
export SOAK_PID
just soak
```

The recipe reads `SOAK_ADDR`, `SOAK_DURATION` (default `5m`), `SOAK_CONCURRENCY` (8),
`SOAK_MAX_TOKENS` (64), `SOAK_MODEL`, `SOAK_API_KEY` and `SOAK_PID` (0 disables process
sampling). The equivalent direct invocation is:

```bash
python3 scripts/soak.py --addr http://127.0.0.1:8080 --api-key "$ORBIX_API_KEY" \
  --model qwen2.5-0.5b-instruct --duration 5m --concurrency 8 --max-tokens 64 --pid "$SOAK_PID"
```

Each worker cycles through five shapes: a non-streaming chat completion, a streaming chat read
to `[DONE]`, a streaming chat closed after its first data event, a chat with
`response_format: {"type": "json_object"}` whose content is parsed as JSON, and an embeddings
request. The early disconnect is intentional and is a 2xx: the point is to make the engine
cancel a sequence, which appears in
`orbix_requests_finished_by_reason_total{reason="cancel"|"abandoned"}`. The script prints a
warning if disconnects produced none, because then the cancel path was not exercised. A run
shorter than a few seconds is a smoke test: it may not reach every shape, and the default 5m is
what gives all five roughly equal counts.

At the end it reads `/metrics` with the same bearer token (a scrape without one is a 401 and a
failed run), waits up to `--drain-timeout` (120s) for `orbix_requests_active` and
`orbix_requests_queued` to reach zero, and prints the server deltas for
`requests_finished_by_reason`, `http_responses_total`, `tokens_generated_total`,
`auth_failures_total`, `rate_limited_total` and the two refusal counters. With `--pid` on Linux
it also samples `/proc/<pid>/status` and reports max RSS and thread count. That is a process on
the same host: the PID inside a Kubernetes container namespace is not the host PID, so run the
script from the pod (or use the container metrics from cAdvisor) when measuring a cluster pod.

The exit status is part of the contract:

- **0** -- every client request was 2xx, no server-counter 5xx, no transport or protocol failure,
  and active/queued returned to zero.
- **1** -- any non-2xx (4xx included), a transport error, an invalid JSON/embeddings body, an SSE
  stream without `[DONE]`, a 5xx visible in the server's status counter, or a drain timeout.
- **2** -- argument or address error before any load.

A rate limit below the soak's offered rate therefore produces 429s and a failed run. That is
deliberate: raise `--rate-limit`/`--rate-burst` above the mixed load, or lower
`SOAK_CONCURRENCY`; do not treat 429 as an expected soak result. The soak does not replace
`just check` or `orbix bench`: it checks drains and errors on a real process, and the benchmark
is what measures throughput.

### One recorded run

A single run on 2026-12-12 against the quantized-weight path, recorded here as a shape to compare
when rerunning, not as a threshold. The host is shared; its load average was about 25 during the
run, so the latency figures are this machine at that moment.

| Item          | Value                                                                                                                                                           |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Server        | Qwen2.5-0.5B-Instruct Q4_0, `--quantized-weights --blocks 2048 --block-size 16 --max-active 8 --max-queued 64 --prefix-cache --rate-limit 500 --rate-burst 500` |
| Soak          | `--duration 300s --concurrency 8 --max-tokens 64`, 517 requests over the five shapes                                                                            |
| Client result | 517 2xx, 0 4xx, 0 5xx, 0 transport, 0 protocol; 103 intentional disconnects                                                                                     |
| Latency       | p50 3.02s, p95 10.97s, max 14.26s for the whole request/stream                                                                                                  |
| Engine result | `cancel=103`, `stop=312`, `length=0`, `error=0`; 8,423 tokens generated                                                                                         |
| Drain         | `active=0`, `queued=0`, reported after 0.0s of polling                                                                                                          |
| Process       | max RSS 1.81 GiB, max threads 133 (Go runtime threads, not request concurrency)                                                                                 |
| Counters      | `auth_failures_total=0`, `rate_limited_total=0`, both refusal counters 0                                                                                        |

The RSS is the encoded-weight path: roughly 0.39 GiB (422 MB) of encoded weights plus the pool's
768 MiB virtual reservation (committed lazily) and the Go runtime, not the
four-bytes-per-parameter figure. The `cancel=103` count is
the point of the disconnect shape -- one cancelled sequence per early close -- and the final
`active=queued=0` is the drain check. A run with a 429, a 404 or a non-zero final gauge exits 1;
see the exit-status list above.

### GPU parallel soak

The same mixed harness against a four-GPU PP deployment on one A100 host, Qwen2.5-0.5B Q4_0,
`--gpu-devices 0,1,2,3 --parallel pp --gpu-fast --gpu-full --workers 32 --max-active 8
--max-queued 64 --blocks 2048 --block-size 16`. Both runs drained to `active=0 queued=0` with
every offered request 2xx:

| Concurrency | Requests in 60 s |     p50 |     p95 | 2xx/5xx |
| ----------- | ---------------: | ------: | ------: | ------- |
| 8           |              175 |  2.72 s |  5.74 s | 175 / 0 |
| 32          |              194 | 12.47 s | 17.24 s | 194 / 0 |

The important sizing result is the 503 path, not the second latency row: with `--max-queued 16`
the 32-request run was refused with `too many requests waiting (16 queued for 8 active slots)`.
Raising the queue to 64 removed the 5xx but moved the cost into queueing latency. Size
`max-active + max-queued` for the offered concurrency, then set a rate limit or add replicas when
the latency target binds. `/metrics` exposes the per-rank `orbix_gpu_calls_total`,
`orbix_gpu_kernels_total` and `orbix_gpu_device_ms_total` families, so a scrape can confirm that
every PP stage is doing work rather than one rank carrying the token.

## Limits

- **CPU inference by default; the GPU paths are prototypes.** `internal/cuda` binds the driver and
  carries Q4_0/Q8_0 row-dot kernels; `--gpu-device`/`--gpu-fast`/`--gpu-full` move one process's
  decode onto one card, and `--parallel pp/tp/ep/dcp` spread it across several. The base
  deployment requests no GPU resource, so every GPU deployment is an explicit overlay choice from
  [GPU parallel deployment matrix](#gpu-parallel-deployment-matrix). The parallel paths are
  single-node prototypes measured on 0.5B-class checkpoints; TP and DCP are slower than one card,
  and the whole-layer paths are non-bit-exact. Benchmark the matrix on the deployment's own node
  class and checkpoint before choosing one.
- **One checkpoint per process.** Multi-model serving is several Deployments and Services, not a
  router inside orbix.
- **The weight footprint depends on the load path.** `serve` widens to float32 by default: four
  bytes per parameter at rest, whatever the file size. `--quantized-weights` keeps 2-D Q4_0/Q8_0
  matrices encoded (about 5.6x less RSS on the example) and measured faster decode on both the
  single-stream and batch-8 shapes, at a small load-time cost; it is not a drop-in default
  because other formats and non-block-aligned expert stacks still widen, so measure the
  checkpoint first.
- **HTTP latency endpoint labels are route patterns, not raw paths.** The labelled duration
  histogram is still whole-handler and includes an entire stream; a wrong-method request is
  classified by its path, so a 405 on a known route lands under that route. `/v1/models` and
  probes have their own labels. TTFT covers streams only, and a blocking-only deployment has no
  TTFT samples.
- **Probe traffic is in the HTTP SLO.** `/healthz` and `/readyz` are counted in the status and
  duration families; only `/metrics` is excluded. On a low-traffic deployment the kubelet's 200s
  are a material share of the denominator.
- **`/metrics` carries planned memory, not RSS.** `orbix_weights_resident_bytes` and
  `orbix_kv_pool_bytes` are the configured footprint; the Go runtime and transient batches are
  invisible there, so live working-set pressure still comes from cAdvisor and kube-state-metrics.
- **Authentication is one global key set.** Every key may call every endpoint; there is no
  per-tenant model or token quota (see the evaluation under [Authentication, TLS and rate
  limiting](#authentication-tls-and-rate-limiting)). Authenticated requests are identified in
  the access log by `key_fingerprint`, a non-secret SHA-256 prefix, and the per-key rate bucket
  is keyed on it. Keys and certificates reload through SIGHUP and the 30-second file poll
  described under [Rotating keys and certificates](#rotating-keys-and-certificates).
- **HPA cannot see queue depth without an adapter.** CPU is a poor proxy; see the section above.
- **This is a learning project.** The API is pre-alpha and may change; pin the image by digest
  for anything that has to be reproducible.
