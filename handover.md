# Orbix GPU 交接文档

- 日期：2026-12-15
- 状态：**开发进行中，所有 Orbix 服务已停止**
- 当前分支：`main`，工作区干净
- 领先/远端状态以 `git status --short --branch` 和 `git log --oneline --decorate` 为准

这份文档面向接手的人，说明已经做到哪、怎么验证、怎么启动、以及哪些方向已经确认走不通。

---

## 1. 一句话结论

单卡 Qwen2.5-0.5B Q4_0 的 GPU decode 和 GPU prefill 都已跑通：

- decode：约 **275–299 tok/s**（batch-8 约 310–321）
- prefill：4k **0.86s**、8k **2.19s**（CPU 分别约 66s / 215s）
- TP prefill：4k TP2 **448ms**、TP4 **334ms**（单卡 GPUFull 约 699ms；3 次中位数）
- TP decode：lm_head 词表分片 + TP2/TP4 KV head 分片（TP4 改为 4/3/4/3 分组 q 切分）；batch-1 TP2 **298**、TP4 **291**（单卡 287），batch-8 **442/420**（单卡 315，范围 372–452），约 1.33–1.40×；每卡显存 TP2 4853、TP4 4409/4387 MiB
- serve（并发 8、48 token 输出）：单卡 **281**、TP2 **352**（319–367）、TP4 **349**（294–367）、PP4 **511**、DCP2 **149** tok/s；2201-token prompt 分别 0.36–0.39 / 0.24–0.38 / 0.20–0.35 / 0.40–0.46 / 0.31–0.35s；每卡显存 TP2 4853、TP4 4409/4387 MiB
- PP4 batch-8：**647.7 tok/s**
- DCP2 prefill 4k：**594ms**
- EP2 TinyMixtral：单流 **113 tok/s**，batch-8 **115–121**，CPU 约 45；serve 已端到端验证（16 token 非流式 0.35s、SSE 18 事件 + `[DONE]`）
- 多卡副本：2×TP2 / 2×PP4 / 2×DCP2 经 Caddy kill 一个进程再重启，均 **300/300 200**；2×TP2 在并发 16 饱和约 **750 tok/s**（约 2.1× 单 TP2）
- 安全与代理：`Caddyfile.secure` 在 2×TP2 GPU 池验证 TLS+API key（401/200、key SIGHUP、证书 reload）；SSE 不被缓冲（TTFB 13–15ms）；限流按后端进程计

低精度 tensor-core（FP16/TF32/BF16x9/int8/FP8）在 A100 上没有同时满足 1e-3 精度和 ≥10% 收益的路径；int4 MMA 原型验证后关闭（N=8 比 cuBLAS FP16 慢 2–2.5×、N=64 慢 4×/20×）。默认 FP32 不是当前的主要瓶颈。

---

## 2. 硬件与环境

| 项          | 值                                                |
| ----------- | ------------------------------------------------- |
| GPU         | 8 × NVIDIA A100-SXM4-80GB                         |
| 驱动 / CUDA | 595.45.04 / CUDA 13.2                             |
| nvcc        | 12.9（只用于生成 PTX）                            |
| Go          | 1.27                                              |
| 常用 GPU    | 4/5/6/7；0–3 经常被其他任务占用                   |
| 关键库      | `libcublas.so.12`、`libnccl.so.2`、`libcuda.so.1` |

测试时用 `ORBIX_CUDA_DEVICE=4`（或 5/6/7）选卡，避免碰 GPU0。

---

## 3. 模型

| 模型                        | 路径                                                | 用途                      |
| --------------------------- | --------------------------------------------------- | ------------------------- |
| Qwen2.5-0.5B-Instruct Q4_0  | `/tmp/orbix-models/qwen2.5-0.5b-instruct-q4_0.gguf` | 主测试模型，409 MiB       |
| TinyMixtral-4x248M-MoE Q8_0 | `/tmp/orbix-models/tiny-mixtral-q8.gguf`            | EP 真实 MoE 测试，712 MiB |

注意：这两个模型在 `/tmp`，**不是仓库内容**，重启/清理后可能丢失。TinyMixtral 来自
`mradermacher/TinyMixtral-4x248M-MoE-GGUF`；Qwen 模型需从原有来源恢复。

---

## 4. 功能矩阵

| 路径                  | CLI                                                           | 模型            | 状态                                                                     | 关键数字/限制                                                                                                                                                                        |
| --------------------- | ------------------------------------------------------------- | --------------- | ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| CPU/exact             | 默认                                                          | 任意支持架构    | 稳定，逐位                                                               | Qwen0.5B 55.4 tok/s（workers128）                                                                                                                                                    |
| GPU exact output-only | `--gpu-device N`                                              | Qwen            | 稳定，逐位                                                               | 63.5 tok/s                                                                                                                                                                           |
| GPU fast              | `--gpu-device N --gpu-fast`                                   | Qwen            | 非逐位，1e-3                                                             | 87–92 tok/s                                                                                                                                                                          |
| GPU full 单卡         | `--gpu-device N --gpu-fast --gpu-full`                        | Qwen            | decode + prefill 全 GPU                                                  | 287–300 tok/s；4k prefill 0.86s                                                                                                                                                      |
| PP4                   | `--gpu-devices 4,5,6,7 --parallel pp --gpu-fast --gpu-full`   | Qwen            | 正确；batch 有收益                                                       | batch8 647.7；单流 236（气泡）；serve 并发8 511 tok/s（单卡 281 的 1.82×）                                                                                                           |
| TP2/TP4               | `--gpu-devices 4,5[,...] --parallel tp --gpu-fast --gpu-full` | Qwen            | 正确；prefill/decode 都已 GPU 化；lm_head 词表分片；TP2/TP4 KV head 分片 | prefill 4k TP2 448ms / TP4 334ms；decode batch-1 298/291、batch-8 442/420（single 287/315）；每 batch step 96/192 次 NCCL + 每行一次 AllGather；TP2 每卡 4853 MiB、TP4 4409/4387 MiB |
| EP2                   | `--gpu-devices 4,5 --parallel ep --gpu-fast`                  | TinyMixtral MoE | 正确                                                                     | 113/115–121 vs CPU 45                                                                                                                                                                |
| DCP2                  | `--gpu-devices 4,5 --parallel dcp --gpu-fast --gpu-full`      | Qwen            | 正确；prefill 已 GPU 化                                                  | 4k prefill 594ms；decode 51.7ms/step(4k)；serve 并发8 149 tok/s（0.53×，长上下文原型）                                                                                               |
| PCP2                  | 仅内部函数                                                    | Qwen            | 顺序原型，未 wired                                                       | 4k 51.0s vs CPU 64.9s；**不是并行 rank**                                                                                                                                             |
| DP 4 副本             | 4 个 `serve --gpu-device N` + Caddy                           | Qwen            | 生产吞吐形态                                                             | 4 卡约 3.36×；见 §7                                                                                                                                                                  |

---

## 5. GPU 实现要点

### 5.1 fast weights

- `internal/qmat/fast.go`
- Q4_0/Q8_0 在加载时 dequantize 为 FP32，常驻 device；Qwen0.5B 约 2.35 GiB。
- qkv、gate/up 各拼成一个连续矩阵，每组一次 cuBLAS GEMV。
- `internal/cublas` 用 purego dlopen `libcublas.so.12`，无 CGo。

### 5.2 whole-layer decode

- `internal/qmat/device_attn.go`
- device KV cache、RMSNorm、RoPE、decode attention、residual、SiLU、FFN、final norm/lm_head 全在 device。
- PTX：`internal/cuda/kernels/attention.cu` / `attention.ptx`
- 单流 CPU 只剩 embedding、logits 下载、sampling。

### 5.3 GPU prefill

- `internal/qmat/prefill.go`
- rows>1 cuBLAS GEMM + FlashAttention 风格 causal kernel。
- Q16 × K32 tile，K/V 32-key tile 载入 shared，每 query online softmax，float4 向量化，FP32。
- `DevicePrefillTP`（本地 q 头 + FFN 分片 + 每层两次 NCCL all-reduce）、`DevicePrefillDCP`（本地 q/KV 头 + o all-reduce）、`DevicePrefillHidden`（PP 非末段）共用同一循环。
- `attention_prefill` 带 `qHeadStart`：q 头切片跨 GQA group 时（如无 NCCL 时的 TP4 4/4/3/3 回退）也能映射到正确 KV 头；NCCL 下 TP4 改为 4/3/4/3 分组切分。
- `ORBIX_PREFILL_PROFILE=1` 打印 per-stage CUDA event 计时。
- 4k profile：总 820ms，attention 577ms（70%），gate/up 109ms，qkv 54ms，down 56ms。

### 5.4 并行策略

| 策略 | 核心文件                                                | 说明                                                                                                          |
| ---- | ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| PP   | `internal/llama/gpu.go`、`batch.go`                     | 按层切 stage；batch>1 每序列一 goroutine 重叠；单流仍串行                                                     |
| TP   | `internal/llama/tp.go`、`qmat/tp.go`、`qmat/prefill.go` | q-head + FFN 分片；decode 每 step 一次 dispatch，batch 内每层一次 collective（`DeviceTPTokensNCCL`）；KV 复制 |
| EP   | `internal/llama/ep.go`、`qmat/ep.go`                    | expert 分片；attention/router CPU；NCCL Send/Recv（无 NCCL 时 host dispatch）                                 |
| DCP  | `internal/llama/dcp.go`、`qmat/prefill.go`              | 2 rank，7 q/1 KV head；prefill FlashAttention + o all-reduce                                                  |
| PCP  | `internal/llama/pcp.go`                                 | 顺序 K/V all-gather 原型，未接 CLI                                                                            |
| DP   | `deploy/gpu-parallel/Caddyfile`                         | 多副本，不是单进程张量并行                                                                                    |

---

## 6. 精度契约

必须保留：

- CPU/exact：逐位一致（`Float32bits`）。
- GPU fast/full：**非逐位**，相对 logits 容差 **1e-3**；真实 Qwen prefill/decode 测试覆盖。
- GPUFull 单序列、PP、TP、EP、DCP 都沿用 fast-path 容差，不承诺 bit-exact。
- A100 低精度结论（详见 `docs/external-lessons.md`）：
    - FP8：sm80 无硬件，`CUDA_R_8F_E4M3` cuBLAS 返回 `INVALID_VALUE`
    - cuBLAS int4：`INVALID_VALUE`，需要自定义 MMA
    - FP16：4k 737ms（1.17×）但 logits rel **1.5e-2**
    - TF32：8.5e-3
    - BF16x9：精度 rel 0，但 4k 1.00×
    - int8 原型 scale 不可信，未接全模型
    - CUDA-core Q4_0 GEMV 原型：lm_head 962–1005µs vs cuBLAS FP32 334–346µs（慢 2.8–3.0×），FFN/down 也慢 2–3×，已否；见 `docs/engineering-notes.md`

不要把“默认 FP32”理解成不能改；它只是当前 1e-3 契约下的默认。若产品接受 1e-2，可另开 opt-in 精度档，但不要静默降低现有测试。

---

## 7. 部署与服务

### 7.1 GPU 镜像

- `Dockerfile.gpu`：`nvidia/cuda:12.9.1-runtime-ubuntu24.04`，自带 cublas/nccl
- 本地构建：

  ```bash
  PODMAN_STORE_ARGS='--root /var/tmp/podman-gpu/root --runroot /var/tmp/podman-gpu/run --storage-driver=overlay' just gpu-image
  ```

- 验证：`scripts/verify_gpu_image.sh orbix-gpu:dev`
- 镜像未 push；overlay 默认 tag 是 `ghcr.io/pplmx/orbix-gpu:dev`，部署前需改 registry/digest。

### 7.2 Kubernetes overlays

`deploy/kubernetes/overlays/`：

- `gpu`：1 GPU/pod
- `gpu-dp`：4 副本，每 pod 1 GPU
- `gpu-pp4`：1 pod 4 GPU，PP4
- `gpu-tp2`：1 pod 2 GPU，TP2
- `gpu-ep2`：1 pod 2 GPU，EP2（TinyMixtral）
- `gpu-dcp2`：1 pod 2 GPU，DCP2

`just deploy-check` 校验 27 文件 / 517 checks。未在真实 K8s 集群 apply。

### 7.3 单机 4 副本（本次实际使用的形态）

```bash
cd /workspace/orbix
for spec in "4 18110" "5 18111" "6 18112" "7 18113"; do
  set -- $spec
  ./bin/orbix serve \
    --model /tmp/orbix-models/qwen2.5-0.5b-instruct-q4_0.gguf \
    --addr 127.0.0.1:$2 --workers 32 \
    --max-active 8 --max-queued 64 \
    --blocks 2048 --block-size 16 \
    --gpu-device $1 --gpu-fast --gpu-full &
done
caddy run --config deploy/gpu-parallel/Caddyfile &
```

入口：`http://10.112.9.49:8080`。**当前已停止**。

生产形态（本次未在 GPU 池实测）：改用 `deploy/gpu-parallel/Caddyfile.secure`，每个后端加
`--api-key-file` 与 `--rate-limit`；Caddy 终止 TLS，证书轮换用
`caddy reload --force --config deploy/gpu-parallel/Caddyfile.secure`。完整命令与验证在
`docs/deployment.md`「Secure pool」。本轮用 4 个 CPU 副本 + Caddy TLS 端到端验证了
401/200、`/metrics` 鉴权、per-key 限流（20 req/s、burst 40 下 100 并发请求 43×200 /
57×429）、key 文件 SIGHUP 轮换和证书 reload。

最近一次 30s 混合 soak（FlashAttention 版本，并发 16）：

- 3072 请求，全部 2xx
- p50 0.18s，p95 0.31s，max 0.43s

这是短 prompt + 混合负载，不代表长上下文。

多卡单进程服务：把单卡命令的 `--gpu-device N` 换成
`--gpu-devices d0,... --parallel pp|tp|dcp`，其余 flag 不变。同一负载（80 请求 × 48 token、
并发 8）分片后复测：单卡 281、TP2 352（319–367，5 次）、TP4 349（294–367，5 次）、
PP4 511、DCP2 149 tok/s；p50 1.36 / 1.06 / 1.08 / 0.73 / 2.56s。2,201-token prompt 分别
0.36–0.39 / 0.24–0.38 / 0.20–0.35 / 0.40–0.46 / 0.31–0.35s：TP4 的长 prompt 最快，PP4
因单序列串过 4 个 stage 反而慢于单卡。`/metrics` 的 `orbix_gpu_*` 按 rank/stage 分组；
服务退出后 GPU 均释放。

单机 DP 池故障切换（Caddy）：4 副本、300 个请求、并发 8，运行 3s 后 kill 一个副本。旧
profile（只有 5s 健康检查）得到 76×200 / 224×502：`least_conn` 把刚死的副本当成最空闲的
后端，直到下一轮探测才摘除。现在两个 Caddyfile 都加了 `lb_try_duration 2s` /
`lb_try_interval 100ms` / `fail_duration 30s` 与 2s 健康检查，同一实验 300×200、0 错误；
剩余 3 副本继续服务，重启的副本会以 `host is up` 重新加入。注意 retry 会重放请求（只在
连接失败时安全），健康探测只看 HTTP 进程、不看 GPU，且这是单机代理。
多卡副本同样可用：2×TP2（GPU4,5 与 6,7）在 kill 一个 TP2 进程时 300 请求全部 200，重启后
Caddy 记录 `host is up`；160 请求下并发 8/16/32 约 668–711 / 743–761 / 747–748 tok/s，
约 2.07× 单 TP2（361），并发 16 起饱和。
2×PP4（0–3 / 4–7）也验证了故障切换正确性：kill 一个 PP4 后 300 请求全部 200，重启后恢复
842.9→843.2 tok/s；故障期间的吞吐样本受 0–3 上其他租户影响，不做解释。
2×DCP2（4,5 / 6,7）同样 300/300 200，基线 243.3 tok/s、重启后 288.1 tok/s；至此四种
多卡形态的单机副本切换都验证过，只剩跨主机编排。

### 7.4 观测

- `/metrics` 有 per-rank：
  `orbix_gpu_matrices`、`fast_matrices`、`weight_bytes`、`calls_total`、`kernels_total`、`rows_total`、`device_ms_total`
- `serve` banner 打印 fast/full/PP stage 信息
- `orbix gpu-info` 打印 driver、设备、cublas/nccl 是否可用

---

## 8. 测试与门禁

```bash
cd /workspace/orbix
CGO_ENABLED=0 go build ./...
ORBIX_CUDA_DEVICE=4 just check
just cross
uvx --from 'rumdl==0.3.4' rumdl check .
just deploy-check
```

真实 GPU 测试：

```bash
MODEL=/tmp/orbix-models/qwen2.5-0.5b-instruct-q4_0.gguf \
ORBIX_CUDA_DEVICE=4 CGO_ENABLED=0 \
go test -count=1 -run 'TestGPUFullPrefillLongPrompt|TestGPUDeviceAttentionMatchesFast' \
  -v ./internal/llama

ORBIX_EP_MODEL=/tmp/orbix-models/tiny-mixtral-q8.gguf \
ORBIX_CUDA_DEVICE=4 CGO_ENABLED=0 \
go test -count=1 -run 'TestExpertParallel' -v ./internal/llama

MODEL=/tmp/orbix-models/qwen2.5-0.5b-instruct-q4_0.gguf \
ORBIX_PP_DEVICES=4,5,6,7 CGO_ENABLED=0 \
go test -count=1 -run 'TestTensorParallelPrefillLongPrompt' -v ./internal/llama

# 不需要真实 checkpoint：合成 Q8_0 fixture，约 5s
ORBIX_PP_DEVICES=4,5,6,7 CGO_ENABLED=0 \
go test -count=1 -run 'TestTensorParallelFixture' -v ./internal/llama

MODEL=/tmp/orbix-models/qwen2.5-0.5b-instruct-q4_0.gguf \
ORBIX_PP_DEVICES=4,5,6,7 CGO_ENABLED=0 \
go test -run '^$' -bench '^BenchmarkTensorParallel$' -benchtime=1x -count=3 -v \
  ./internal/llama
```

当前最新提交上这些门禁均通过。

2026-12-15 在当前 `main` 上用 `gpu-test` 跑过完整 GPU 真模型套件（单卡、PP、TP、DCP、EP
共 25 个测试，同一次运行 1024s）：

```bash
MODEL=/tmp/orbix-models/qwen2.5-0.5b-instruct-q4_0.gguf \
ORBIX_EP_MODEL=/tmp/orbix-models/tiny-mixtral-q8.gguf \
ORBIX_PP_DEVICES=4,5,6,7 ORBIX_CUDA_DEVICE=4 just gpu-test
```

`gpu-test` 配方已带 `-timeout 25m`：`go test` 默认 10m 会在 4k/8k CPU 参考 prefill 上先超时
（不是测试失败），第一次跑就撞到过这个默认值。同轮的 `just check`、`just hooks`、pinned rumdl、`just cross`、
`just deploy-check` 与两个 Caddyfile 的 `caddy validate` 也全部通过。

---

## 9. 已知限制/风险

1. **TP batch-1 已基本追平**：lm_head 词表分片 + TP2/TP4 KV head 分片后 batch-8 442/420 tok/s（单卡 315；该机 run 间波动大，TP2 395–452、TP4 372–425），batch-1 TP2 298、TP4 291（单卡 287）；每秒仍付 48 次 collective（每 step 96/192）。TP2 每卡 7975→4853 MiB，TP4 7485→4409/4387 MiB；TP4 改为 4/3/4/3 分组 q 切分后每 rank 持有一个 KV head；rank 间仍无 overlap。下一步是跨序列 overlap 与 P2P。
2. **PP 单流慢**：流水气泡；batch-8 才有收益；stage 间 hidden 走 host；单条长 prompt 跨 4 stage 串行，serve 长 prompt 反慢于单卡。
3. **EP attention/router 在 CPU**：rank 0 与各 owner 间用成组 NCCL Send/Recv 交换专家行（无 NCCL 回退到 host dispatch），attention 与 router 仍在 CPU。
4. **DCP 固定 2 rank**：FFN/norm 复制；decode 仍需每层 o collective；不是吞吐路径（serve 并发 8 约单卡 0.53×）。
5. **PCP 未 wired**：顺序原型，不是真并行。
6. **prefill 只覆盖单序列**；单卡、PP4、TP2/TP4、DCP2 已 GPU 化，EP 的 attention/prefix 仍在 CPU。开 `--prefix-cache` 时 prefill 会退回 CPU 并在 decode 前 upload，因为 prefix index 共享的是 host KV block。
7. **低精度全部不达标**：见 §6；不要保留未验证开关。
8. **默认 Caddyfile 无 API key/TLS**；生产用 `Caddyfile.secure` + 每个后端 `--api-key-file`。CPU 副本上验证过 401/200/限流/轮换；2026-12-15 又在 2×TP2 GPU 池上验证了 TLS + key + kill 故障切换（160/160 200），并验证 key SIGHUP（旧 key 401、新 key 200）与证书 reload（序列号变化、请求仍 200）；reload 必须带 `ORBIX_TLS_*` 环境变量，否则适配失败保留旧证书。限流**按后端进程**计：单后端 1 req/s、burst 1 时 200/429/429/429，两副本各放行一次，池级目标要除以副本数。
9. **GPU 镜像未 push**；K8s overlay 未实际 apply；Podman 只读根+GPU 未端到端验证。
10. **性能数字是快照**：机器共享，load 会漂；不要当阈值。
11. **DP 池故障切换只验证了单机**：Caddy retry 已实测；跨主机/多副本编排、GPU 挂死检测未做；失败重试对非幂等请求可能重放。
12. **流式请求遇到副本 drain 可能收不到 `[DONE]`**：实测两次 HTTP 200 + 最终 finish_reason chunk 但无 `[DONE]`；客户端应把“流关闭但无 `[DONE]`”当失败重试，代理无法重试已开始的响应。

---

## 10. 下一步优先级

1. **TP 通信优化（已完成六步）**：整 token 单 dispatch + rope 预上传、batch 级 collective、batch 级 final norm/lm_head、lm_head 词表分片（含 AllGather）、TP2 KV head 分片、TP4 4/3/4/3 分组 q 切分 + KV head 分片已完成；batch-8 约为单卡 1.33–1.40×（run 间波动大），batch-1 TP2/TP4 约 298/291 对单卡 287。每 rank 全量 KV 在 32k/8 slot/24 层下为 6.4 GB（4k 768 MiB），分片后 TP2 每卡 7975→4853 MiB、TP4 7485→4409/4387 MiB。下一步：跨序列 overlap、P2P。
2. **自定义 int4 MMA + 残差补偿**：A100 没有库路径；CUDA-core Q4_0 GEMV 原型已在 2026-12-15 被数据否掉（慢 2.8–3.0×）。`mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32` 的 fragment 公式、b32 内 nibble 顺序、`row.col` 映射、K 累加、每 16 行一个 warp 的 grid 与 packed 4-bit A 读取均已由 `TestInt4MMATile`（64×128×8 对 CPU 参考）实测确认。下一步不是直接测延迟：Q4_0 每 32 权重一个 f16 scale，mma 的 K 求和会把 scale 混掉，
   已把量化组改成 64（一个 mma K tile）、每 tile 以 C=0 算 partial 再在 FP32 累加 scale，测试与 CPU 参考在 1e-4 相对容差内一致；plain int4 的模型误差仍远大于 1e-3，必须同时做残差补偿。见 `docs/engineering-notes.md`。
   探针基线（N=8、synthetic、单 warp/16 行）：lm_head ~201µs、FFN ~44µs、down ~194µs；down 的 K=4864 串行 76 个 mma，需先做 K 切分，且不能与 cuBLAS n=1 GEMV 直接比。见 `docs/engineering-notes.md`。
   split-K 原型已把 down 从 ~194µs 降到 split4 ~68-72µs（含每次 28 KB 清零），正确性对 CPU 参考通过；下一步补同形状 cuBLAS 基线与残差补偿。见 `docs/engineering-notes.md`。
   同形状 cuBLAS FP16 batch=8：lm_head 194-202µs、FFN 22.5-22.7µs、down 27.0-27.4µs；int4 探针只在 lm_head 持平，FFN/down 仍慢 2-2.5×。**当前探针不具竞争力**，接入前必须先调优到稳定打赢这个基线，再叠加残差补偿的代价。见 `docs/engineering-notes.md`。
   **结论：这条线关闭。** N=8 下比 cuBLAS FP16 慢 2–2.5×，8 warps/block 无稳定收益（已回退）；N=64 的 A 复用实验仍差约 4×/20×（FFN 123–128µs vs 28.7–30.9µs、down 613–615µs vs 29.8–30.6µs）；残差补偿未做。不再投入，N-tile 代码作为证据保留。见 `docs/engineering-notes.md`。
3. **生产启用安全 profile**：`Caddyfile.secure`、每后端 `--api-key-file`/`--rate-limit` 已就绪；CPU 副本上验证过认证/限流/轮换，2×TP2 GPU 池上验证过 TLS + key + 故障切换；缺生产证书。
4. **K8s 实战**：push/pin 镜像、device plugin、RuntimeClass、overlay 实际 apply。
5. **真多卡服务**：TP2/PP4/DCP2 的 serve 容量已测（并发 8）；单机 DP 池、2×TP2、2×PP4 与 2×DCP2 副本都做过 kill/重启故障切换（均 300/300 200）；只剩跨主机编排未做。

---

## 11. 文件地图

| 关注点             | 文件                                                                                                 |
| ------------------ | ---------------------------------------------------------------------------------------------------- |
| CUDA 驱动绑定      | `internal/cuda/`                                                                                     |
| cuBLAS / NCCL 绑定 | `internal/cublas/`、`internal/nccl/`                                                                 |
| 权重与 GEMV        | `internal/qmat/fast.go`、`gpu.go`                                                                    |
| whole-layer decode | `internal/qmat/device_attn.go`                                                                       |
| GPU prefill        | `internal/qmat/prefill.go`                                                                           |
| PTX kernel         | `internal/cuda/kernels/attention.cu`、`attention.ptx`                                                |
| 并行策略           | `internal/llama/{tp,ep,dcp,pcp,gpu}.go`                                                              |
| 部署               | `Dockerfile.gpu`、`deploy/kubernetes/overlays/`、`deploy/gpu-parallel/Caddyfile`、`Caddyfile.secure` |
| 外部经验           | `docs/external-lessons.md`                                                                           |
| 性能记录           | `docs/performance.md`                                                                                |

---

## 12. 恢复/停止检查表

**停止**：

```bash
pkill -TERM -f '[b]in/orbix serve'
pkill -TERM -f '[c]addy run --config deploy/gpu-parallel/Caddyfile'
sleep 5
pgrep -af 'bin/orbix serve|caddy run' || true
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
```

方括号让 `pkill` 不匹配到执行它的 shell 本身（直接写 `bin/orbix serve` 会把外层命令也一起杀掉）。

**恢复（单机 4 副本）**：按 §7.3。

**恢复后确认**：

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/healthz
curl -s http://127.0.0.1:18110/metrics | grep '^orbix_gpu_'
```

**当前状态**：服务停止；GPU 占用以 `nvidia-smi` 为准（共享机器，0–3 常被其他任务占用）；
工作区与远端状态以 `git status --short --branch` 为准。
