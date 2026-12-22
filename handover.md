# Orbix GPU 交接文档

- 日期：2026-12-20
- 基准提交：`9aa8715 feat(ep): exchange expert rows with NCCL Send/Recv`
- 分支：`main`，工作区干净；本地提交尚未 push
- 状态：开发进行中，所有 Orbix 服务已停止
- 硬件：8 × NVIDIA A100-SXM4-80GB（驱动 595.45.04，CUDA 13.2，nvcc 12.9，NCCL 2.27.3）
- Go：1.27.5；`CGO_ENABLED=0` 是唯一支持的构建方式，禁止引入 CGo
- 模型：`/tmp/orbix-models/qwen2.5-0.5b-instruct-q4_0.gguf` 与
  `/tmp/orbix-models/tiny-mixtral-q8.gguf`（均在 `/tmp`，不属于仓库，可能被清理）

领先/远端状态以 `git status --short --branch` 和 `git log --oneline --decorate` 为准。性能测量和
复算命令统一以 [docs/performance.md](docs/performance.md) 为准；本文只记录当前能做什么、怎么
验收、哪些方向已经关闭，以及接手后先从哪里继续。

## 1. 一句话结论

单卡 Qwen2.5-0.5B Q4_0 的 GPU decode、GPU prefill、PP、TP、DCP，以及 TinyMixtral 的 EP 都已经
有可运行的实现和真实模型/合成 fixture 测试。多设备实现仍是**单机原型**：EP 默认 attention/KV
在 CPU，`--gpu-full` 时 rank 0 持有 device attention/KV、expert FFN 仍在 owner rank；PP 的阶段间
hidden 走 host，DCP 支持满足整除条件的 N rank 且 FFN 复制，TP 每层仍有同步 collective。EP 的
GPUFull 已有空闲机 2/4 rank 的 decode/prefill RSI 记录（`docs/performance.md`）；GPU router 已按
RSI 结果回退。完整候选清单见 [docs/roadmap.md](docs/roadmap.md)。

## 2. 环境与模型

| 项           | 值                                                                         |
| ------------ | -------------------------------------------------------------------------- |
| GPU          | 8 × NVIDIA A100-SXM4-80GB                                                  |
| 驱动 / CUDA  | 595.45.04 / CUDA 13.2                                                      |
| nvcc         | 12.9（只用于重新生成 PTX，见 `just cuda-ptx`）                             |
| Go           | 1.27.5，纯 Go，`CGO_ENABLED=0`                                             |
| 关键库       | `libcuda.so.1`、`libcublas.so.12`、`libnccl.so.2`                          |
| 并行测试选卡 | `ORBIX_PP_DEVICES`（默认 `4,5,6,7`）；单卡 `ORBIX_CUDA_DEVICE`（默认 `0`） |
| GPU 测试门禁 | 无卡/无库时 skip；E2E 需要设置 `MODEL` 和/或 `ORBIX_EP_MODEL`              |

模型文件：

| 模型                        | 路径                                                | 用途                         |
| --------------------------- | --------------------------------------------------- | ---------------------------- |
| Qwen2.5-0.5B-Instruct Q4_0  | `/tmp/orbix-models/qwen2.5-0.5b-instruct-q4_0.gguf` | 单卡、PP、TP、DCP 主测试模型 |
| TinyMixtral-4x248M-MoE Q8_0 | `/tmp/orbix-models/tiny-mixtral-q8.gguf`            | EP 真实 MoE 测试             |

`ORBIX_PP_DEVICES` 给并行测试提供卡列表；测试夹具按实际需要的 rank 数切片（EP/DCP 的现有
fixture 取前两张；DCP 要求 rank 数同时整除 Heads 与 KVHeads，因此真实 Qwen 测试是 DCP2）。
GPU 测试 helper 在没有 CUDA 时 skip，而不是失败。

## 3. 功能矩阵

各 GPU 模式拒绝的模型特性与当前 checkpoint 的判定以 `orbix model inspect --gpu <path>` 为准（`docs/cli.md` 为权威说明；下表只列路径与运行边界）。

| 路径                  | CLI                                                            | 模型               | 当前状态与边界                                                                                                                                                 |
| --------------------- | -------------------------------------------------------------- | ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CPU exact             | 默认                                                           | 任意支持架构       | 稳定、逐位精确；GPU 的参考路径                                                                                                                                 |
| GPU exact output-only | `--gpu-device N`                                               | Qwen               | 单行输出投影等可选路径；不要求 `--gpu-fast`                                                                                                                    |
| GPU fast              | `--gpu-device N --gpu-fast`                                    | Qwen               | FP32 cuBLAS 投影，非逐位，1e-3 容差；默认 attention/prefill/batch 仍在 CPU                                                                                     |
| GPU full 单卡         | `--gpu-device N --gpu-fast --gpu-full`                         | Qwen               | device KV/attention、RMSNorm/residual、qkv/o、FFN、final norm/lm_head；最多 8 个活跃序列                                                                       |
| PP                    | `--gpu-devices d0,... --parallel pp --gpu-fast --gpu-full`     | Qwen               | 按层切 stage；stage 间 hidden 走 host；支持 device prefill；单序列仍串行                                                                                       |
| TP                    | `--gpu-devices d0,... --parallel tp --gpu-fast --gpu-full`     | Qwen               | q-head/FFN 分片；NCCL 可用时做 all-reduce、KV head 分片与 lm_head 词表分片；无 NCCL 回退 host all-reduce                                                       |
| EP                    | `--gpu-devices d0,... --parallel ep --gpu-fast [--gpu-full]`   | MoE（TinyMixtral） | expert 分片；不带 `--gpu-full` 时 attention/KV 在 CPU，带上后 rank 0 持有 device attention/KV（8 slot）；NCCL Send/Recv 专家行交换，无 NCCL 回退 host dispatch |
| DCP                   | `--gpu-devices d0,d1,... --parallel dcp --gpu-fast --gpu-full` | Qwen               | rank 数须整除 Heads 与 KVHeads；按 KV head 切分并做 o all-reduce；需要 NCCL；FFN/norm 复制；长上下文内存原型                                                   |
| —                     | `--parallel pcp` 已拒绝                                        | —                  | PCP 顺序原型已退役，不再保留内部入口                                                                                                                           |
| DP                    | 多进程 replica + Caddy                                         | Qwen               | 进程间副本，不是单进程张量并行；已验证单机故障切换                                                                                                             |

模式约束：

- `pp`/`tp`/`dcp` 需要 `--gpu-fast` 和 `--gpu-full`；`ep` 需要 `--gpu-fast`，并可选 `--gpu-full`：
  不带时 attention/KV 在 CPU，带上时 rank 0 持有 device attention/KV（8 slot）。
- EP rank 数为 2..`Experts`；每 rank 拿连续的 expert slice；TP rank 数为 2..`FFN`。
- PP stage 数为 2..`Layers`；DCP rank 数为大于 1 且同时整除 `Heads` 与 `KVHeads` 的整数（合成 fixture 覆盖 DCP4）。
- 设备 attention 已支持 attention softcap（`tanh(score/cap)*cap`）、post-norm（Gemma 2/3
  的 sub-layer 输出 RMSNorm）、QK normalization（逐 head RMSNorm）、逐层 sliding window 和 GELU
  gate；`validateDeviceAttentionLayers` 不再拒绝任何特性。dense 的 `validateDeviceAttentionModel`
  还拒绝 MoE，因此 GPUFull 的单卡/PP/TP/DCP 只适用于支持的 dense 模型；EP 的
  `validateDeviceAttentionLayers` 允许 MoE（expert FFN 走 owner rank），并要求 head dim ≤128 且被
  4 整除。
- DCP 需要 `libnccl.so.2`（加载即失败）；EP 有 NCCL Send/Recv 时用它交换，无库时回退 host
  dispatch；TP 在没有 NCCL 时有 host 回退，device prefill 需要 NCCL（无 NCCL 时整段 TP 走
  CPU prefill 后 upload KV，banner 标出 `host all-reduce`）。

## 4. 最近做了什么

自 2026-12-15 的上一版 handover 以来，主线变化：

- `9aa8715` `feat(ep): exchange expert rows with NCCL Send/Recv`：`qmat.ExpertFFNExchangeNCCL`
  在 rank 0 与各 owner 之间用成组 NCCL Send/Recv 交换 metadata、输入行和结果行；rank 0 持有
  整个 batch，空 rank 在两侧都跳过空操作；`llama` 侧在 `enableEP` 中并发初始化 communicator，
  按 local expert 升序打包/解包；保留无 NCCL 的 host dispatch。配套测试
  `TestExpertFFNExchangeNCCLMatchesLocalBatches`（2/4 rank、空 rank、非均匀行数）和
  `TestExpertParallelFixture`/`TestExpertParallelHostFallback`。
- `0f87aa4` 的 GPU router 改动已按 RSI 结果回退：2026-12-20 在干净 worktree 上三轮对比
  `ep-router-base-clean-r1..r3` / `ep-router-cand-clean-r1..r3`，delta 为 +1.86%、+0.70%、
  -2.67%，均未达到 5% 门槛；批量 EP 的 router 重新回到 CPU，详情见
  `docs/performance.md` 的 "GPU router RSI check and revert"。
- `8c65ef2` `refactor(parallel): route EP groups and PCP chunks through planners`：
  `internal/parallel` 的 `PlanExperts`/`Route`/`PlanKVHeads` 接入 EP、DCP。
- EP 系列优化已完成：分组 batch dispatch、并发 owner dispatch、kernel session、单行 GPU fast
  path、prefill 专家组上 GPU、同 rank 本地专家合并到一个 `ExpertFFNBatchMany`；`a53da75`
  删除了未使用的单行 EP expert 路径。
- TP/PP/DCP 系列优化与测试补齐：批量 per-layer GEMM、KV append/attention、TP8/PP8、合成 PP/DCP
  fixture（`c99dab0`）、GPU test gate 扩展（`8ff915d`）、LAUNCH/GPUStats 计数修正
  （`1ae29ac`、`6979cd8`）；`8af4561` 增加本地 RSI 实验账本 `scripts/rsi`。
- `616e28e` 绑定 `ncclSend`/`ncclRecv` 与 `ncclGroupStart`/`End`，为 EP 交换提供底层接口。
- 本轮 P0-1：EP 接入 `--gpu-full`，rank 0 用 `SkipFFN` 的 device-attention 状态持有 device
  KV（8 slot），逐层 `DeviceAttentionPrefillLayer`/`DeviceAttentionForwardLayer`/
  `DeviceAttentionForwardBatchLayer`；MoE FFN 仍在 owner rank。`Forward` 在 GPUFull 下经
  `DecodeStep`；prefix-indexed cache 的已 adopt 整 block 上传 device slot 后走 device prefill
  后缀，新位置写回 host paged block。合成 EP fixture 覆盖
  CPU-attention 与 GPUFull、2/4 rank；真实 TinyMixtral batch 1/8 对 CPU 参考的 prefill +
  decode logits/greedy 通过，prefix cache 复用路径也有真模型测试。
- 本轮 P1-5：`attention_prefill` 扩到 128 head dim（shared K/V tile 32x128、`acc4` 每
  query 32 个 float4 group），`qmat`/`llama`（含 EP）的加载守卫从 64 放宽到 128；新增
  kernel 单测（64/128 对 CPU 参考）、`TestGPUFullHeadDim128Fixture`、
  `TestExpertParallelGPUFullHeadDim128Fixture` 和 `TestDeviceAttentionRejectsHeadDimAbove128`。
- 本轮 P1-6（softcap/post-norm/window/GELU）：`attention_decode`、`attention_decode_batch`、
  `attention_prefill` 增加 `softcap` 与 `window` 参数；`DeviceAttentionConfig` 增加
  `Softcap`/`PostNorms`/`GELU`，`DeviceAttentionLayer` 增加 `AttnPostNorm`/`FFNPostNorm`/`Window`；
  内核新增 `gelu_mul`/`gelu_mul_rows`；加载校验不再拒绝 `AttnSoftcap`/`PostNorms`/sliding
  window；新增 `TestAttentionSoftcapKernel`、`TestAttentionWindowKernel`、
  `TestGPUFullAttentionSoftcapFixture`、`TestExpertParallelGPUFullSoftcapFixture`、
  `TestGPUFullPostNormsFixture`、`TestExpertParallelGPUFullPostNormsFixture`、
  `TestParallelPostNormsFixtures`。
- 本轮 P1-6（QK normalization）：内核新增 `qk_norm_rows`（逐 head q/k RMSNorm，q/k 每层共享权重，
  v 不变，bias 后 RoPE 前）；`DeviceAttentionConfig` 增加 `QKNorm`，`DeviceAttentionLayer` 增加
  `QNorm`/`KNorm`，`launchQKNorm` 接入 whole-layer forward、batch decode、prefill、EP 逐层、
  TP、DCP；特性守卫不再拒绝任何模型特性（dense MoE 仍由 `validateDeviceAttentionModel` 拒绝）。
  新增 `TestQKNormKernel`、`TestGPUFullQKNormFixture`、`TestExpertParallelGPUFullQKNormFixture`、
  `TestParallelQKNormFixtures`、`TestDecodeContextParallelQKNormFixture`。
- 本轮 P2-9（Embedding 与批处理边界）：修复 GPUFull/PP/TP/DCP/EP 下 `Embed` 池化错值的缺陷——
  设备 prefill 只返回 logits，`Embed` 却从 host scratch 读残差。新增
  `DevicePrefillResidual`/`DevicePrefillDCPResidual`/`DevicePrefillTPResidual`（跳过 final
  norm/lm_head，下载每个位置的最终残差），`Embed` 走 `prefillResidual`，`copyResidualRows` 校验
  行数；EP 逐层 attention 后 host 残差本来就是完整的。新增 `TestGPUFullEmbedMatchesCPU`、
  `TestParallelEmbedFixtures`（PP/TP/DCP）、`TestExpertParallelEmbedFixture`、
  `TestGPUFullEmbedPagedCache`。
- 本轮 P3-7（能力矩阵命令与文档单一来源）：`llama.GPUModes`/`GPUMode` 与
  `GPUModelFeatures` 报告 `gpu-device`/`gpu-fast`/`gpu-full`/`pp`/`tp`/`dcp`/`ep`/`ep-full`
  的拒绝列表与当前 checkpoint 的模型门槛判定；规则表复用加载校验（head dim 两条限制进入
  `validateDeviceAttentionLayers`，PP/TP/DCP/EP 数量门槛进入 `validatePPMinLayers`/
  `validateTPMinFFN`/`validateDCPHeadSplit`/`validateEPMinExperts`，编码权重检查用
  `keptEncodedShape` 与加载的 `materialize` 同源）。`model inspect --gpu` 打印矩阵（含
  CLI flags、拒绝列表、当前判定与公共支持特性），`--gpu --json` 增加 `gpu_modes`/
  `gpu_model_features`，默认 JSON 五键不变；`docs/cli.md` 为权威说明，configuration/
  deployment/performance/external-lessons 改为指针。测试：`TestGPUModesReportsPerModeRefusals`/
  `TestGPUModesHeadDimRefusal`/`TestGPUModesEncodedProjectionRequirements`/
  `TestGPUModesTiedEmbeddingUsesTheEmbeddingAsOutput`/`TestGPUModesReportsDCPHeadDivisibility`/
  `TestGPUModesReportsShortModelShapeChecks`/`TestGPUModesRefusesListFollowsTheGate`/
  `TestValidateDeviceHeadDimRules`、`TestInspectGPUPrintsModeMatrix`/
  `TestInspectGPUReportsUnsupportedArchitecture`。验证：无 GPU 的 `just check`、`just cross`、
  `just hooks` 与 pinned rumdl 通过；8 张 A100 空闲时的 llama/CLI GPU 测试通过（另一次全量
  `go test ./...` 在 GPU 被外部作业占满时出现 `TestExpertParallelFixtureFourRanks` 超时，属环境
  因素）；真实 `qwen2.5-0.5b-instruct-q4_0.gguf` 与 `tiny-mixtral-q8.gguf` 的
  `model inspect --gpu` 输出已核对（dense 的 EP 两行拒绝，MoE 的 EP/EP-full 接受）。
- 本轮 P3-6（GPU 加载前容量预检覆盖全部模式）：`qmat` 新增 `ProbeDeviceMemory`、
  `DeviceMemoryUse`/`DeviceAttentionUse`/`Shortfall`（权重 + attention KV/scratch + 64 MiB
  余量，并补齐 sharded vocab、output norm、post-norm、QK norm 估算），单卡、TP、EP、DCP、PP
  在上传任何权重、打开各 rank worker 前逐 rank 探测空闲显存并预检；报错含模式/rank/device、
  required/free MiB，查询失败则跳过预检交给真实分配报错。`deviceAttentionConfig` 统一各模式
  配置，避免预检与 Init 漂移。
  测试：`TestGPUPreflightSingleDeviceUse`/`TensorParallelUse`/`DecodeContextParallelUse`/
  `PipelineParallelUse`/`ExpertParallelUse`、`TestGPUPreflightRefusesBeforeOpeningDevice`、
  `TestGPUPreflightSkipsUnavailableProbe`、
  `TestGPUPreflightEstimatesMatchUploadedBytes`，以及 qmat 的
  `TestDeviceAttentionUseSplitsKVAndScratch`/`TestDeviceAttentionUseCountsOptionalBuffers`/
  `TestDeviceMemoryUseShortfall`/`TestProbeDeviceMemoryReleasesContext`。
- 本轮 P3-1（可观测性）：`/metrics` 新增计划内存 gauge `orbix_weights_resident_bytes`（始终，
  `Weights.ResidentBytes`）与 `orbix_kv_pool_bytes`（仅 paged，`BlockPool.Bytes`），以及
  `orbix_http_endpoint_request_duration_seconds{endpoint}`（有界标签：5 个 `v1Routes` pattern、
  `/healthz`、`/readyz`、`other`，按路径分类，路由匹配与 405 回退共用 `matchRoutePath`）；原 status、
  无标签 duration 与 TTFT 三个家族的契约不变，`/metrics` 仍不计入任何 HTTP 家族；告警规则新增
  `OrbixEndpointRequestDurationP95High`（仅三个生成路由）与 `OrbixPlannedMemoryNearLimit`
  （计划内存/limit 的配置比，cAdvisor 规则仍是实际 working-set 压力信号）。测试：
  `TestStatsPlannedMemoryBytes`、`TestEndpointLabelClassifiesPaths`、
  `TestHTTPMetricsSeededEndpointSeries`、`TestLabeledHistogramExpositionArithmetic`、
  `TestMetricsPlannedMemoryGauges`；`parseMetrics`/`histogramProblems` 支持带标签直方图。
  文档：`docs/cli.md` 为指标族权威列表，`docs/deployment.md` 更新 SLO/告警/局限，`docs/roadmap.md`
  标为已完成。

## 5. 实现要点（并行与设备）

### EP

- 核心文件：`internal/llama/ep.go`、`internal/qmat/ep.go`、`internal/llama/batch.go`。
- rank 0 持有批量激活；`runEPGroups` 先按 owner rank 路由，再按 local expert 升序生成
  `epExchangePlan`，打包 rank-major flat 行；结果按原 work 顺序还原，保证路由加权累加顺序不依赖
  通信调度。
- `ExpertFFNExchangeNCCL` 在 `ncclGroupStart/End` 内按阶段（metadata、输入、结果）发成组收发，
  每个阶段都在 `fast.stream` 上入队；rank 0 的本地 expert 直接在 rank 0 计算，不经过传输。
- 每个 rank 的 `gpuState` 记录 `ncclRank`/`ncclRanks`，交换缓冲按需增长并在 `ep.close` 释放。
  有不少于 2 个 rank 才允许 exchange；`widths` 与本地 `EPConfig.Experts` 必须一致。
- 默认 attention、KV 和 router 在 CPU；`--gpu-full` 时 rank 0 加载 `SkipFFN` 的 device-attention
  状态，持有 8 个 device KV slot，逐层跑 RMSNorm/qkv/RoPE/KV append/attention/o/residual；
  router、最终 norm、lm_head 分发和 sampling 仍在 CPU，encoded q/k/v/o 与 lm_head 在 rank 0
  GPU。`Forward` 在 GPUFull 下经 `DecodeStep`，与 device KV 一致；prefix-indexed cache 的已 adopt
  整 block 上传 device slot 后走 device prefill 后缀，新位置写回 host paged block。
- `gate/up` 以 `FastGroup` 上传，`ExpertFFNBatchMany` 在一个 dispatch 内完成多个本地 expert 组；
  EP 的 MoE FFN 永远在 owner rank 的 GPU，不在 rank 0 的 device-attention FFN 里。

### TP

- 核心文件：`internal/llama/tp.go`、`internal/qmat/tp.go`、`internal/qmat/prefill.go`。
- 每 rank 持有局部的 q-head/FFN 分片；NCCL 可用时 kv head 也可分片（TP2 7/7，TP4 4/3/4/3），
  lm_head 词表可整除时分片并 AllGather；否则 rank 0 持有 lm_head 或 KV 复制。
- `DeviceTPTokensNCCL` 在单个 dispatch 内处理整个 batch；每层两次 all-reduce（o 和 FFN），
  单流仍有 48 次 collective 的临界路径开销。
- `OpenGPUPrimary` 用于 NCCL；无 NCCL 时 `enableTP` 走 host all-reduce 回退。

### PP / DCP

- PP 核心在 `internal/llama/gpu.go`、`batch.go`；每 stage 拥有自己的 8 个 device KV slot；
  prefill 通过 `DevicePrefillHidden`/`DevicePrefill` 逐 stage 运行；batch decode 对 n > 1 每
  stage 一次 `DeviceForwardBatch`，stage 间通过 host 传 hidden，没有跨 stage 重叠、row-level
  micro-batch 或 P2P ring。
- DCP 核心在 `internal/llama/dcp.go`、`internal/qmat/prefill.go`、`internal/qmat/tp.go`；2 rank
  各持一半 KV head 和对应 q head；prefill/decode 的 o partial 做 NCCL all-reduce；FFN/norm
  复制；prefix-indexed cache 的已 adopt 整 block 上传 device slot 后走 device prefill 后缀，
  新位置写回 host paged block。

### 设备 attention 与 KV 的约束

- `validateDeviceAttentionModel` 在 `internal/llama/gpu.go`；单卡 GPUFull、PP、TP、DCP、EP 共用
  其中的 `validateDeviceAttentionLayers`（head dim ≤128 且 %4==0 在加载前统一拒绝），dense
  路径额外拒绝 MoE。`orbix model inspect --gpu` 用同一组规则报告各模式的模型门槛。
- `deviceMaxSeqs = 8`（`MaxDeviceSequences`）；`--max-active` 超过 8 时 engine 在启动阶段拒绝
  （EP 带 `--gpu-full` 同样受限，不带时用 CPU KV，不受此限制）。
- prefill attention kernel 要求 head dim <= 128 且能被 4 整除（`internal/qmat/prefill.go`）；
  该约束现在由 `validateDeviceAttentionLayers` 在单卡 GPUFull/PP/TP/DCP/EP 加载前统一拒绝。
- `--prefix-cache` 使用 host KV block；device prefill 无法直接写共享 host block，所以 GPUFull/
  PP/TP/DCP/EP 带 prefix cache 时把已 adopt 的整 block 上传 device slots 后走 device prefill
  后缀，新位置写回 host paged block（上传走 `uploadDeviceCache` 的按模式分派）。

## 6. 验证与门禁

基础门禁（不依赖 GPU 模型）：

```bash
cd /workspace/orbix
CGO_ENABLED=0 go build ./...
just check
uvx --offline --from 'rumdl==0.3.4' rumdl check .
just hooks
just cross
just deploy-check
```

说明：`just docs` 会检查 PATH 上的 rumdl 版本是否等于 `.pre-commit-config.yaml` 的 pin（当前
`0.3.4`）。本机 PATH 上的 `rumdl` 是 `0.4.2`，所以直接跑 `just docs` 会按设计拒绝；用上面的
`uvx --offline --from 'rumdl==0.3.4' rumdl check .`，或安装 0.3.4 后再跑 `just docs`。
`just hooks` 使用 prek 自己的 rumdl pin，仍应通过。

GPU 测试（空闲机、按实际空闲卡调整列表）：

```bash
MODEL=/tmp/orbix-models/qwen2.5-0.5b-instruct-q4_0.gguf \
ORBIX_EP_MODEL=/tmp/orbix-models/tiny-mixtral-q8.gguf \
ORBIX_CUDA_DEVICE=0 ORBIX_PP_DEVICES=0,1,2,3 \
just gpu-test
```

`just gpu-test` 的 `-timeout 25m` 是必要的：默认 10m 可能在 4k/8k CPU reference prefill 上先触发
测试超时。没有设置 `MODEL` 时，Qwen 真模型测试会 skip；没有设置 `ORBIX_EP_MODEL` 时，
TinyMixtral 真模型测试会 skip。

9aa8715 上已经实际确认过的验证：

- `just check`、`just hooks`（含 pinned rumdl check/fmt）、`just cross`、`just deploy-check` 通过。
- `ORBIX_PP_DEVICES=0,1,2,3 ORBIX_CUDA_DEVICE=0 just gpu-test` 通过；未设置 `MODEL`，
  真 Qwen 用例以 skip 计，合成 PP/TP/DCP/EP fixture 和 cuda/cublas/qmat 套件通过。
- TinyMixtral 真模型：
  `ORBIX_EP_MODEL=/tmp/orbix-models/tiny-mixtral-q8.gguf ORBIX_PP_DEVICES=0,1 ORBIX_CUDA_DEVICE=0 go test -count=1 -timeout 10m -run 'TestExpertParallelMatchesCPU|TestExpertParallelBatchMatchesCPU|TestExpertParallelPagedCache' ./internal/llama`
  通过。
- `internal/qmat` 的 `TestExpertFFNExchangeNCCLMatchesLocalBatches` 通过（2/4 rank、非均匀行数、
  空 peer/空 rank）；`TestExpertParallelFixture`、`TestExpertParallelFixtureFourRanks`（4 卡
  一 rank 一 expert）与 `TestExpertParallelHostFallback` 通过。
- `TestExpertFFNExchangeNCCLMatchesLocalBatches` 是真实 NCCL 路径；无 NCCL 回退由子进程
  `TestExpertParallelHostFallback` 用缺失 `ORBIX_NCCL_LIB` 覆盖。
- 2026-12-20 已在 8 张空闲 A100 上重跑带真实模型的完整
  `MODEL=... ORBIX_EP_MODEL=... ORBIX_CUDA_DEVICE=0 ORBIX_PP_DEVICES=0,1,2,3,4,5,6,7 just gpu-test`，
  退出码 0：internal/llama 1432.0s、internal/cuda 8.3s、internal/cublas 3.7s、internal/qmat
  13.8s；0 skip、88 个顶层 PASS，包含 PP8/TP8、GPUFull、EP2/EP4 合成 fixture、真 Qwen 与真
  TinyMixtral、DCP 长上下文和 NCCL EP 交换（PCP2 当时仍在，现已退役）。日志在
  `/tmp/gpu-test-full.log`（临时文件，不入库）。
- P0-1 落地后在同一 8 张空闲 A100 上重跑完整 `just gpu-test`：退出码 0，internal/llama
  1463.7s、cuda 8.3s、cublas 3.7s、qmat 13.7s，0 skip、91 个顶层 PASS；新增
  `TestExpertParallelGPUFullMatchesCPU`（真 TinyMixtral batch 1/8，prefill 与 decode 均对 CPU
  参考比较 logits 和 greedy）、`TestExpertParallelGPUFullPrefixCache`（前缀缓存复用路径
  device KV）和 `TestExpertParallelFixture`/`FourRanks` 的 CPU-attention + GPUFull 两个子测试。
  日志在 `/tmp/gpu-test-epfull-final.log`（临时文件，不入库）。
- P1-5 落地后再次在同一 8 张空闲 A100 上跑完整 `just gpu-test`：退出码 0，internal/llama
  1449.0s、cuda 8.7s、cublas 3.8s、qmat 13.7s，0 skip、94 个顶层 PASS；新增
  `TestAttentionPrefillKernel`、`TestGPUFullHeadDim128Fixture`、
  `TestExpertParallelGPUFullHeadDim128Fixture` 与 `TestDeviceAttentionRejectsHeadDimAbove128`，
  Qwen `TestGPUFullPrefillLongPrompt` 的 512/1024/4096 仍通过。日志在 `/tmp/gpu-test-p15.log`
  （临时文件，不入库）。
- P1-6（softcap）落地后再次跑完整 `just gpu-test`：退出码 0，internal/llama 1458.9s、cuda 9.0s、
  cublas 3.7s、qmat 13.5s，0 skip、97 个顶层 PASS；新增 `TestAttentionSoftcapKernel`、
  `TestGPUFullAttentionSoftcapFixture`、`TestExpertParallelGPUFullSoftcapFixture`。日志在
  `/tmp/gpu-test-p16.log`（临时文件，不入库）。
- P1-6 post-norm/sliding-window/GELU 落地后再次跑完整 `just gpu-test`：退出码 0，internal/llama
  1446.1s、cuda 9.3s、cublas 3.9s、qmat 14.2s，0 skip、100 个顶层 PASS；新增
  `TestGPUFullPostNormsFixture`、`TestExpertParallelGPUFullPostNormsFixture`（gpu-test 正则未含
  `TestParallelPostNormsFixtures`，该项单独跑过）与 `TestAttentionWindowKernel`。日志在
  `/tmp/gpu-test-postnorm.log`（临时文件，不入库）。
- P1-6 QK normalization 落地后再次跑完整 `just gpu-test`：退出码 0，internal/llama 1454.4s、
  cuda 9.7s、cublas 3.7s、qmat 14.2s，0 skip、104 个顶层 PASS；新增 `TestQKNormKernel`、
  `TestGPUFullQKNormFixture`、`TestExpertParallelGPUFullQKNormFixture`、
  `TestDecodeContextParallelQKNormFixture`；`TestParallelQKNormFixtures`（PP/TP）在 gpu-test
  正则之外，单独跑过通过。日志在 `/tmp/gpu-test-qknorm.log`（临时文件，不入库）。
- P1-10（PCP 退役）：删除 `internal/llama/pcp.go` 与 `TestPrefillContextParallel2`、`PlanContext` 的 PCP
  专用测试；CLI 的 `--parallel pcp` 拒绝边界与 `TestParallelRejectsPCP` 保留；README、architecture、
  cli、performance、roadmap、handover 中移除 PCP 原型声明。
- P1-3（EP 专家栈保持编码权重）：`--quantized-weights` 下块对齐的 3-D Q4_0/Q8_0
  `ffn_{gate,up,down}_exps` 由 `splitEncodedExperts` 按 expert 切成编码矩阵，`loadedTensor`
  增加 `qExperts`，`buildWeights` 填充 `qExpertGate`/`qExpertUp`/`qExpertDown`，`Params`/
  `ResidentBytes`/finite 检查与 `quantExpert`/`expertSlice` 支持两种表示，EP `enableEP` 复用
  编码矩阵不再二次 widen。新增 `TestQuantizedMoEKeepsEncodedExperts` 与
  `TestExpertParallelEncodedExpertsFixture`。
- P1-9（DCP 泛化到 N rank）：`enableDCP` 接受任意 ≥2 且同时整除 `Heads` 与 `KVHeads` 的 rank
  数（`parallel.PlanKVHeads`），`uploadDCPKV` 按 `KVHeads/ranks` 计算全局 KV head；DCP4 合成
  fixture（8 q / 4 KV，每 rank 2 q / 1 KV）`TestDecodeContextParallelFourRanksFixture` 覆盖
  prefill/decode，`TestDecodeContextParallelRejectsIndivisibleHeadSplit` 覆盖错误；FFN 分片仍
  为后续可选方向（复制 FFN 需额外 all-reduce）。
- P2-9 Embedding 修复后跑完整 `just gpu-test`：退出码 0，internal/llama 1488.1s、cuda 9.5s、
  cublas 3.7s、qmat 14.3s，0 skip、107 个顶层 PASS；新增 `TestGPUFullEmbedMatchesCPU`、
  `TestExpertParallelEmbedFixture`、`TestGPUFullEmbedPagedCache`（gpu-test 正则未含
  `TestParallelEmbedFixtures`，该项单独跑过 PP/TP/DCP 均通过）。日志在 `/tmp/gpu-test-embed.log`
  （临时文件，不入库）。
- P1-3（编码专家栈）落地后跑完整 `just gpu-test`：退出码 0，internal/llama 1269.0s、cuda 9.4s、
  cublas 3.6s、qmat 14.2s，0 skip、107 个顶层 PASS；新增
  `TestExpertParallelEncodedExpertsFixture`（EP2 GPUFull false/true）。日志在
  `/tmp/gpu-test-p13.log`（临时文件，不入库）。
- P1-7（device prefix cache 增量 prefill）落地后跑完整 `just gpu-test`：退出码 0，
  internal/llama 1260.3s、cuda 9.6s、cublas 3.7s、qmat 14.5s，0 skip、116 个顶层 PASS；新增
  `TestGPUFullPrefixPartialReuseFixture`、`TestGPUFullParallelPrefixIncrementalFixtures`、
  `TestExpertParallelPrefixIncrementalFixture`、`TestGPUFullPrefixPartialBlockUsesDevice`、
  `TestGPUFullPrefixSecondRequestAfterReset`、`TestGPUFullPrefixResumeAfterSlotRelease`、
  `TestDeviceAttentionKVUploadDownloadRoundTrip`，真实 Qwen `TestDevicePrefixCacheUploadsKV` 与
  TinyMixtral `TestExpertParallelGPUFullPrefixCache` 通过。日志在 `/tmp/gpu-test-p17-final.log`
  （临时文件，不入库）。
- P1-9（DCP N rank）落地后跑完整 `just gpu-test`：退出码 0，internal/llama 1280.4s、cuda 9.4s、
  cublas 3.8s、qmat 14.2s，0 skip、109 个顶层 PASS；新增
  `TestDecodeContextParallelFourRanksFixture` 与
  `TestDecodeContextParallelRejectsIndivisibleHeadSplit`，真实 Qwen DCP2（LongPrompt/Prefill/
  BatchMatchesCPU/PagedCache）仍通过。日志在 `/tmp/gpu-test-dcp4.log`（临时文件，不入库）。

`just skips` 已改为带 `-timeout 25m` 运行全套测试（与 `just gpu-test` 一致），并且只对
checkpoint 路径型门禁做相对路径诊断；`ORBIX_CUDA_DEVICE`、`ORBIX_PP_DEVICES`、
`ORBIX_QUANTIZED` 等数值/布尔门禁不会再被误报为 relative path。`docs/models.md` 的
`gates set: N of 18` 约定保持不变。

## 7. 已知限制与风险

1. **EP attention/KV 与 `--gpu-full`**：不带 `--gpu-full` 时 attention/KV 在 CPU；带上时
   rank 0 持有 device attention/KV，但 MoE FFN 仍在 owner rank，router、residual 加权累加和
   采样仍在 CPU；`--gpu-full` 还要求 head dim ≤128 且被 4 整除（attention_prefill kernel 约束），
   并支持 attention softcap、QK norm、post-norm、sliding window 和 GELU。
2. **EP 通信是 rank 0 集中式点对点**：没有 NCCL all-to-all；rank 0 持有整个 batch 并逐 owner
   Send/Recv，4+ rank 时 rank 0 是带宽/同步集中点。单机可用，不是多节点方案。
3. **EP 专家栈编码**：`--quantized-weights` 下块对齐的 3-D Q4_0/Q8_0 expert stack 会按 expert
   切分并保持编码，EP upload 复用编码矩阵并在设备端 dequantize；非 Q4_0/Q8_0 或行未块对齐的
   栈仍 widen 为 F32。
4. **EP host 计划 scratch 无收益**：P1-11 的复用候选在 EP2 batch 8 上 -0.86% 且未达 5% 门槛，
   已回退；不要把 `epExchangePlan`/`epExchangeInputs` 的分配当瓶颈（profile 占比约 3%）。
5. **PP 阶段间走 host**：不是 P2P；单序列串行穿过 stage；batch decode 每 stage 一次
   `DeviceForwardBatch`，没有跨 stage 重叠或 row-level micro-batch。
6. **TP collective 在临界路径**：单流仍付每层 collective；rank 间没有 overlap；无 NCCL 时回退
   host all-reduce 且 KV 不切分；lm_head 分片要求词表整除。
7. **DCP 需头数整除且 FFN/norm 复制**：rank 数须整除 Heads 与 KVHeads（Qwen2.5-0.5B 为 DCP2），
   每层一次 o collective；它是长上下文内存原型，不是吞吐路径。
8. **PCP 原型已退役**：顺序 CPU 原型连同 `PrefillContextParallel2` 与专门测试已删除，`--parallel pcp`
   仍被 CLI 拒绝；位置切分的 `PlanContext`/`PlanKVHeads` 仍由 `internal/parallel` 保留给 DCP 使用。
9. **设备 attention 能力有限**：支持 attention softcap、QK norm、post-norm、逐层 sliding
   window、GELU 与 head dim ≤128 的 prefill；仍拒绝 dense MoE（EP 除外）；device KV 固定 8 slot；
   prefix cache 的整 block prefix 上传 device slot 后走 device prefill 后缀，新位置写回 host
   paged block。
10. **低精度方向已关闭**：A100 上 FP16/TF32/BF16x9/int8/FP8 没有同时满足 1e-3 精度和 ≥10% 收益
    的路径；自写 int4 MMA 探针也不具竞争力。见 `docs/external-lessons.md` 和
    `docs/engineering-notes.md`，不要重新投入，除非精度契约或硬件前提改变。
11. **设备图（CUDA graph）**：旧的 97-dispatch 路径上收益只有约 0.1 ms 量级且要求稳定指针；在
    whole-layer device path 和 profile 证明 launch 开销仍是瓶颈之前不启用。
12. **服务边界**：一个进程一个 checkpoint；认证只有一个全局 key 集合、无 per-tenant 配额或
    scope（评估结论见 `docs/deployment.md#authentication-tls-and-rate-limiting`）；已认证请求
    的访问日志带 `key_fingerprint`（SHA-256 前 8 字节，16 hex），限流桶也按该指纹而非密钥
    建 key，密钥不写日志/配置；`/metrics` 只导出计划内存（weights + pool，非 RSS）且有界
    endpoint 标签（路由 pattern、probe、`other`），实际 working set 仍看 cAdvisor；HPA 看不到
    queue depth（需要 adapter）；probe 流量计入 HTTP SLO；streaming 遇到 drain 以
    `finish_reason: "error"` 且无 `[DONE]` 结束（客户端应按流关闭处理并重试）。
13. **部署尚未闭环**：GPU 镜像未 push；K8s overlay 未在真实集群 apply；Podman 只读根 + GPU
    未端到端验证；DP 池故障切换只在单机验证。
14. **性能数字是快照**：机器共享、load 会漂；GPU router 已按三轮 RSI FAIL 回退并记录在
    `docs/performance.md`；EP NCCL 交换已有 batch 1/8 的 RSI 记录（batch 1 比 host 慢约 15%，
    batch 8 慢约 8%），不要把代码意图当吞吐结论。Rerun 走 RSI 账本（`docs/rsi.md`）。
15. **`just docs` 的版本要求**：PATH 上的 rumdl 不是 pinned 版本时按设计拒绝；CI/本地使用
    `0.3.4` 的 rumdl 或 `uvx --offline --from 'rumdl==0.3.4' ...`。

## 8. 停止、恢复与排查

停止正在运行的服务（当前没有 orbix/caddy 进程；以 `pgrep` 和 `ss` 为准）：

```bash
# 用端口找 pid，不要用 pkill -f 匹配整条命令行
port=8080
pid=$(ss -ltnp 2>/dev/null | grep ":${port} " | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2)
[ -n "${pid:-}" ] && kill -TERM "$pid"
# 如果启动时记录了 pid：
# [ -f /tmp/orbix.pid ] && kill -TERM "$(cat /tmp/orbix.pid)"
pgrep -af 'bin/orbix serve' || true
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
```

不要用裸 `pkill -f bin/orbix serve`：它可能匹配运行清理命令的 shell 本身；`docs/troubleshooting.md`
记录了端口定位法的原因和实测。

恢复单卡：

```bash
./bin/orbix serve \
  --model /tmp/orbix-models/qwen2.5-0.5b-instruct-q4_0.gguf \
  --addr 127.0.0.1:8080 --workers 32 \
  --max-active 8 --max-queued 64 \
  --blocks 2048 --block-size 16 \
  --gpu-device 0 --gpu-fast --gpu-full
```

多卡单进程服务把 `--gpu-device 0` 换成
`--gpu-devices d0,d1,... --parallel pp|tp|dcp`，按模式补 `--gpu-full`；EP 使用
`--gpu-devices d0,d1 --parallel ep --gpu-fast`（需要 device attention/KV 时再加 `--gpu-full`）。完整部署命令、Caddy
secure profile、K8s overlay 与故障切换步骤见 `docs/deployment.md`。

恢复后的健康检查：

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/healthz
curl -s http://127.0.0.1:8080/readyz
curl -s http://127.0.0.1:8080/metrics | grep '^orbix_gpu_'
```

当前状态：服务停止；GPU 占用以 `nvidia-smi` 为准；工作区与远端状态以 `git status` 为准。

## 9. 接手优先级与路线图

先做 [docs/roadmap.md](docs/roadmap.md) 的 P0，再决定 P1：

1. **EP 性能复测**：已完成（`ep-full-b1-r1..r3`、`ep-full-b8-r1..r3`）：EP2 GPUFull 在空闲
   2xA100 上 b1 decode +17.6~25.2%、b8 decode +23.1~25.7%、prefill 约 2x。P1-2 已按 CPU
   profile 评估并关闭通信重叠方向（`ExpertFFNExchangeNCCL` 占 32.2%，其中 `Stream.Sync`
   17.7% 等对端 FFN；见 `docs/performance.md`），无代码改动。
2. **4-rank EP 性能对比**：已完成（`ep4-full-b1-r1..r3`、`ep4-full-b8-r1..r3`）：EP4 GPUFull
   在空闲 4xA100 上 b1 decode +17.0~19.6%、b8 decode +30.5~38.3%、prefill +107~124%；对
   EP2 GPUFull 是 b1 略低、b8 更高（见 `docs/performance.md`）。
3. **下一个 P1 缺口**：按 [docs/roadmap.md](docs/roadmap.md) 的 P1 表选择；P1-5/P1-6/P1-7/
   P1-9/P1-10/P1-11 均已完成，P1-2 已评估关闭；剩余 P1 是 TP collective 重叠（P1-4）与
   PP stage 间 P2P/微批（P1-8）。
4. **不要重开已关闭方向**：GPU router（P0-3 三轮 FAIL 已回退）、低精度与 int4 方向保持关闭；
   任何性能改动先按 RSI 规则量化。
5. **再谈 TP/PP/DCP 的通信重叠与 P2P**；多节点、KV 量化、speculative decoding 等排在 P2/P3，
   不要在单机基线未稳定前铺开。

## 10. 文件地图

| 关注点                          | 文件                                                                                                               |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| CUDA 驱动 / PTX                 | `internal/cuda/`、`internal/cuda/kernels/`                                                                         |
| cuBLAS / NCCL 绑定              | `internal/cublas/`、`internal/nccl/`                                                                               |
| qmat fast weights / EP 设备计算 | `internal/qmat/ep.go`、`fast.go`、`gpu.go`、`tp.go`、`prefill.go`                                                  |
| device attention / KV           | `internal/qmat/device_attn.go`、`internal/llama/gpu.go`                                                            |
| 并行策略                        | `internal/llama/{ep,tp,dcp,gpu}.go`、`internal/parallel/`                                                          |
| 引擎调度与缓存                  | `internal/engine/engine.go`、`internal/llama/{batch,paged,prefix}.go`                                              |
| 服务与 CLI                      | `internal/server/`、`cmd/orbix/`                                                                                   |
| 部署                            | `Dockerfile.gpu`、`deploy/kubernetes/overlays/`、`deploy/gpu-parallel/Caddyfile*`                                  |
| 测试与门禁                      | `justfile`、`internal/llama/gpu_test.go`、`internal/llama/quantized_real_test.go`、`internal/qmat/ep_nccl_test.go` |
| RSI 账本                        | `scripts/rsi/`、`docs/rsi.md`                                                                                      |
| 路线图                          | `docs/roadmap.md`                                                                                                  |
| 性能与历史结论                  | `docs/performance.md`、`docs/external-lessons.md`、`docs/engineering-notes.md`                                     |
