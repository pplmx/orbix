# Orbix 工程路线图（2026-12-20）

这份文档是 [handover.md](../handover.md) 的后续工作清单，描述 **v1.0 阅读路径完成之后** 的工程
路线图。它不是 release 计划，也不替代 [performance.md](performance.md) 的历史测量和设计原则；
每一项只有在对应测试、文档和测量记录落地后才算完成。

- 基准提交：`9aa8715 feat(ep): exchange expert rows with NCCL Send/Recv`
- 环境：8 × NVIDIA A100-SXM4-80GB，NCCL 2.27.3，Go 1.27.5，`CGO_ENABLED=0`
- 当前边界：EP 默认 attention/KV 在 CPU，`--gpu-full` 时 rank 0 持有 device attention/KV，
  expert FFN 仍在 owner rank；TP/PP/EP/DCP 都是单机原型；低精度和 int4 方向已关闭
- 工作方式：一次只推进一个可验证的改动；性能结论走 RSI 账本（[rsi.md](rsi.md)），
  不能用单次运行或未记录的机器状态下结论
- 估算记号：S（小时级/小改动）、M（1-2 天）、L（数天到一周以上）；只是相对大小，不是承诺

## 优先级与完成定义

| 级别   | 含义                                             |
| ------ | ------------------------------------------------ |
| P0     | 当前能力缺口或门禁/文档失真，先做完再扩展功能    |
| P1     | 直接影响现有并行路径的正确性、性能或可用模型范围 |
| P2     | 模型/调度/量化方向，收益明确但需要设计或较大改动 |
| P3     | 服务、部署、可观测性和工程效率                   |
| Closed | 已用数据否掉的方向；只有触发条件变化才重开       |

完成的定义：

- 有对应的回归测试或可重复的真实模型验证；错误路径和边界输入覆盖，不以“只跑过一次”代替。
- 行为改变同步更新 `docs/*.md`、启动 banner/help 和相关注释；性能类的还要有同条件
  `-count=3` 以上或 RSI 记录，并写清复算命令。
- 不违反纯 Go 约束：不加 CGo、不引入没有评审的新依赖；不改默认路径的精度契约。
- `just check` 通过；动 Markdown 时用 pinned rumdl 0.3.4 跑 `just docs`（或
  `uvx --offline --from 'rumdl==0.3.4' rumdl check .`）并跑 `just hooks`。
- 单独的 commit，英文 Conventional Commit 标题；本地提交由作者决定，`git push` 由用户决定。

## P0：收口 EP 与可信门禁

| ID   | 项目                                                 | 规模 | 当前依据                                                                                                                                                                                                                                                                                                                                                                          | 验收                                                                                                                                                                                                                                                                                                                                 |
| ---- | ---------------------------------------------------- | ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| P0-1 | EP 设备 attention/device KV 与解除 `--gpu-full` 限制 | L    | 已完成：`qmat` 新增带 `SkipFFN` 的 device-attention 状态和逐层 `DeviceAttentionPrefillLayer`/`DeviceAttentionForwardLayer`/`DeviceAttentionForwardBatchLayer`；EP 的 `--gpu-full` 在 rank 0 持有 device attention/KV（8 slot），expert FFN 仍走 owner rank；`NewWithOptions`、serve/bench 校验已允许 EP+GPUFull；`Forward` 在 GPUFull 下经 `DecodeStep`，与 rank 0 device KV 一致 | `TestExpertParallelFixture`/`FourRanks`（CPU-attention 与 GPUFull，2/4 rank，计数断言）、`TestExpertParallelGPUFullMatchesCPU`（TinyMixtral batch 1/8，prefill/decode 对 CPU 参考）、`TestExpertParallelGPUFullPrefixCache`（prefix cache 回退上传）均通过；完整 `just gpu-test` 0 skip、91 PASS；banner、CLI 文档和 handover 已更新 |
| P0-2 | EP NCCL Send/Recv 交换的 RSI 性能记录                | M    | 已完成 2 rank 的三轮交错记录：batch 1 NCCL 比 host 慢约 15%，batch 8 慢约 8%；`TestExpertParallelFixtureFourRanks` 覆盖 4 rank 的合成正确性；数字、记录名和 compare 警告写入 performance.md                                                                                                                                                                                       | 4 rank 性能对比尚需单独设备与记录；当前不把 NCCL 宣称为吞吐提升                                                                                                                                                                                                                                                                      |
| P0-3 | GPU router 的测量复核                                | S    | 已完成：干净 worktree 三轮 RSI 为 +1.86%、+0.70%、-2.67%，均 FAIL；已回退 `0f87aa4`，router 回到 CPU，记录写入 performance.md                                                                                                                                                                                                                                                     | 已验证回退后的构建与测试；保留 RSI 记录与复算命令                                                                                                                                                                                                                                                                                    |
| P0-4 | 清理 EP 文案、文档与测试预期                         | S    | 已完成：错误文本、banner、README/CLI/configuration/deployment/performance/external-lessons 已统一为 CPU attention/KV/router、rank 0 GPU dense 投影/lm_head（GPU router 已随 P0-3 回退）；`docs/deployment.md` 的证书 reload 文案已与 TLS 轮换章节对齐；测试断言已更新                                                                                                             | `go build ./...`、`go test ./internal/llama ./cmd/orbix`、pinned rumdl 和 `just hooks` 通过；banner/错误断言已更新                                                                                                                                                                                                                   |
| P0-5 | 修复 `just skips` 的超时和门禁误报                   | S    | 已完成：recipe 使用 `-timeout 25m`，`PATH_GATES` 只保留 checkpoint 路径变量，`scripts/justfile_test.go` 钉住两处行为；`ORBIX_CUDA_DEVICE`/`ORBIX_PP_DEVICES`/`ORBIX_QUANTIZED` 不再误报                                                                                                                                                                                           | 已验证 `just skips` 在相对路径 `MODEL` 下只报告 `MODEL`，在无模型门禁时通过；`go test ./scripts` 通过                                                                                                                                                                                                                                |
| P0-6 | 完整真实模型 GPU 回归与记录                          | M    | 已完成：2026-12-20 在 8 张空闲 A100 上带 Qwen/TinyMixtral 跑完整 gpu-test，退出码 0、0 skip、88 个 PASS，覆盖 PP8/TP8、GPUFull、EP2/EP4、DCP 长上下文（PCP2 当时仍在，现已退役）；结果已写入 handover                                                                                                                                                                             | 日志 `/tmp/gpu-test-full.log` 为临时文件；后续改动后仍需重跑                                                                                                                                                                                                                                                                         |

### P0-1 的落地结果

- 所有权：attention/KV 只在 rank 0；每个 rank 仍只持有自己的 expert slice。rank 0 同时持有
  8 个 device KV slot 和 EP exchange 缓冲，内存按 `MaxSeqs` 固定；`ReleaseDeviceKV` 由 engine
  finish 路径释放 slot。EP 的 decode batch 与 prefill 每层先跑 rank 0 的 device attention，
  再让 `runEPGroups` 走 owner rank 的专家 FFN；所有 GPU 工作在同一 worker/stream 上顺序执行，
  不会出现 device 还在读 KV、host 已覆盖 slot 的问题。
- 内核：`DeviceAttentionConfig.SkipFFN` 让 device-attention 状态只加载 attention 部分；新增
  `DeviceAttentionPrefillLayer`、`DeviceAttentionForwardLayer` 和
  `DeviceAttentionForwardBatchLayer` 在 rank 0 上执行 RMSNorm→qkv→RoPE→KV append→attention→o
  与 residual。MoE FFN 仍由 `runEPGroups` 分派到 owner rank；阶段间 residual 经 host 给 CPU
  router 与加权累加使用。router、最终 norm、lm_head 分发和 sampling 仍在 CPU（encoded lm_head
  可在 rank 0）。
- 开关：EP 不带 `--gpu-full` 保留原 CPU attention/KV 路径；带 `--gpu-full` 时 rank 0 device
  attention + device KV，expert FFN 仍在 owner rank。`validateDeviceAttentionLayers` 允许
  `Experts>0`，已支持 attention softcap、QK norm、post-norm、逐层 sliding window 和 GELU，不再拒绝模型特性；head dim 需 ≤128 且被 4 整除
  （prefill kernel 约束）。
- prefill：非 prefix-indexed cache 走 `prefillEPDevice`（逐层 device attention + owner expert）；
  prefix-indexed cache 仍走 CPU prefill 后 `uploadEPKV`。`Forward` 在 GPUFull 下走 `DecodeStep`，
  保持与 device KV 一致。
- 验收：`TestExpertParallelFixture`/`TestExpertParallelFixtureFourRanks` 以 CPU-attention 与 GPUFull
  两种模式跑 2/4 rank，GPUFull 断言 rank 0 每层每步的 device-attention 调用/launch 数；`TestExpertParallelGPUFullMatchesCPU`
  在 TinyMixtral 上对比 batch 1/8 的 logits 容差与贪心 token。

### P0-3 的记录处理

三轮 `ep-router` compare 已经说明“改完 router 不一定更快”。2026-12-20 在干净 worktree 上重跑
三轮（`ep-router-base-clean-r1..r3` 对 `ep-router-cand-clean-r1..r3`）结果为 +1.86%、+0.70%、
-2.67%，均未达到 5% 门槛；因此按第 3 种处置回退 `0f87aa4`，router 回到 CPU，并在
`docs/performance.md` 记录完整数字和复算命令。若未来 profile 证明 router 是热点，重新开启时
应把 top-k/softmax 或整层 router 放进 device 并重新过 RSI，而不是恢复旧提交。

### P0-5 的记录

已完成并提交。`just skips` 现在用 `go test ./... -count=1 -timeout 25m -v`，超时参数与
`just gpu-test` 对齐；`PATH_GATES` 只包含 checkpoint 路径变量，`ORBIX_CUDA_DEVICE`、
`ORBIX_PP_DEVICES`、`ORBIX_QUANTIZED` 属于 `GATES` 但不参与 relative-path 诊断。
`scripts/justfile_test.go` 钉住这两点，`just skips` 在真实门禁下不再因默认 10m 超时或数字型
变量误报而给出误导性结论。

## P1：并行路径与设备内核

| ID    | 项目                                 | 规模 | 目标与验收                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ----- | ------------------------------------ | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| P1-1  | EP 4 rank 回归与空 rank 覆盖         | S/M  | 已完成：`TestExpertParallelFixtureFourRanks` 覆盖 4 rank、4 experts、一 rank 一 expert 的 CPU-attention 与 GPUFull 两种模式（NCCL 与 host fallback 由 `TestExpertParallelHostFallback` 子进程覆盖），断言 `EPExperts` 切分与 logits；空 rank 交换由 `TestExpertFFNExchangeNCCLMatchesLocalBatches` 覆盖；4 rank 性能对比仍属 P0-2 未完成项                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| P1-2  | EP 通信重叠与 rank 0 负载评估        | M    | rank 0 串行向每个 owner 入队 metadata/payload/return；profile 后决定能否在 metadata 返回时提前发送 payload、或按 owner 流水；验收要有 RSI 记录，不能只通过改 buffer 宣称提速                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| P1-3  | EP 专家栈保持编码权重                | M/L  | 3-D `ffn_{gate,up,down}_exps` 目前 loader widen 为 F32；为 Q4_0/Q8_0 增加按 expert 切片并保持块编码的路径，或明确记录为什么不做；验收含加载内存、逐位/容差对比、`quantExpert`/tests 同步                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| P1-4  | TP collective 重叠与 P2P 实验        | L    | 当前单流每层 48 次 collective 在临界路径；评估跨序列 overlap、rank 间 Send/Recv/P2P 或 fused all-reduce；要求 profile 证据和真实 TP2/TP4 正确性；无收益就记录否掉                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| P1-5  | Prefill attention 支持更大 head dim  | M    | 已完成：`attention_prefill` 的 shared K/V tile 与 accumulator 扩到 128 head dim（每 query 32 个 float4 group，64 宽只用前 16 个），`qmat`/`llama`（含 EP）的加载守卫从 64 放宽到 128；`TestAttentionPrefillKernel`（headDim 64/128 对 CPU 参考）、`TestGPUFullHeadDim128Fixture`、`TestExpertParallelGPUFullHeadDim128Fixture`、`TestDeviceAttentionRejectsHeadDimAbove128` 覆盖；完整 `just gpu-test` 通过（0 skip、94 个顶层 PASS，含 Qwen `TestGPUFullPrefillLongPrompt` 的 4k prompt）；>128 仍在加载时拒绝                                                                                                                                                                                                                                                                                                                                  |
| P1-6  | GPUFull/PP/TP/DCP 支持的模型特性补齐 | M/L  | 已完成：attention softcap（`tanh(score/cap)*cap`）、QK normalization（逐 head RMSNorm，RoPE 前，`qk_norm_rows` 内核）、post-norm（sub-layer 输出 RMSNorm 后再 residual，Gemma 2/3）、逐层 sliding window（decode/batch/prefill 内核按层窗口）和 GELU gate 已实现并接入单卡 GPUFull、PP、TP、DCP、EP；`validateDeviceAttentionLayers` 不再拒绝任何模型特性（dense MoE 仍由 `validateDeviceAttentionModel` 拒绝）。测试：`TestAttentionSoftcapKernel`、`TestAttentionWindowKernel`、`TestQKNormKernel`、`TestGPUFullAttentionSoftcapFixture`、`TestExpertParallelGPUFullSoftcapFixture`、`TestGPUFullPostNormsFixture`、`TestExpertParallelGPUFullPostNormsFixture`、`TestParallelPostNormsFixtures`、`TestGPUFullQKNormFixture`、`TestExpertParallelGPUFullQKNormFixture`、`TestParallelQKNormFixtures`、`TestDecodeContextParallelQKNormFixture` |
| P1-7  | Device prefix cache 的增量 prefill   | M    | 当前 `--prefix-cache` 强制 CPU prefill 后 upload；设计从 CPU prefix 的 device slot 继续 device prefill 后缀，或把 prefix 放入 device cache，验收 logits 一致且不破坏共享 host block 的回收语义                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| P1-8  | PP stage 间 hidden 走 P2P 与微批     | L    | 去掉 stage 间 host memcpy/同步，评估 NCCL Send/Recv（grouped）隐藏行传输和更细的 micro-batch；单序列/多序列正确性与延迟都要记录                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| P1-9  | DCP 泛化到 4 rank 与 FFN 分片评估    | M/L  | DCP 固定 2 rank、FFN 复制；先支持 `KVHeads % ranks == 0` 的 DCP4（选有 4 KV head 的模型或合成 fixture），再评估 FFN 分片是否值得新增 collective                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| P1-10 | PCP：实现真并行或正式退役            | M    | 已完成（退役）：删除 `internal/llama/pcp.go` 与 PCP 专用测试 `TestPrefillContextParallel2`；CLI 继续拒绝 `--parallel pcp`（`TestParallelRejectsPCP`），README、architecture、cli、performance、roadmap、handover 不再把 PCP 列为能力；`internal/parallel` 保留 `PlanContext`/`PlanKVHeads` 供 DCP 使用                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| P1-11 | EP/TP 热路径分配与 host 计划优化     | S/M  | `epExchangePlan`/`epExchangeInputs` 每层分配切片；先 profile 再复用 scratch，保持 plan 升序契约；验收用 RSI 证明有收益或记录为无显著收益                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |

## P2：模型、调度与量化

| ID    | 项目                             | 规模 | 目标与验收                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ----- | -------------------------------- | ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P2-1  | Chunked prefill 与 decode 交错   | L    | 当前 `Engine.Pump` 对每个待 prefill 序列做整段 prefill，一个长 prompt 会阻塞同轮 decode；引入按 token 预算的 chunked prefill，保持 prefix cache、取消、KV pool 错误语义；测 TTFT/ITL/interleaving 公平性                                                                                                                                                                                                                                                                                                                                                  |
| P2-2  | Speculative decoding             | L    | 不改变贪心/采样契约的前提下验证 draft model 或 n-gram 草稿、接受率与回退；先做实验开关和单测，再写 RSI；没有收益或语义风险就关闭                                                                                                                                                                                                                                                                                                                                                                                                                          |
| P2-3  | 模型家族覆盖与家族级 parity 矩阵 | M/L  | 扩展 `archSpecs` 与新架构（先评估 Qwen3 MoE/DeepSeek/Mistral 3 等实际 GGUF 可用性）；每个 family 加真实 checkpoint gate、合成 fixture、参考 logits；把 `docs/models.md` 的状态表和 `just skips` 门禁同步                                                                                                                                                                                                                                                                                                                                                  |
| P2-4  | 缺失量化格式按需补齐             | M/L  | `docs/models.md` 当前列出 15 个仅 sized 无 codec 的格式（如 IQ4_XS、MXFP4、NVFP4 等）；按真实 checkpoint 需求逐个实现，补 `quant_xcheck.py` 独立对拍、块布局测试和 CPU/GPU 路径说明；Q8_K 作为转换中间格式单独判断                                                                                                                                                                                                                                                                                                                                        |
| P2-5  | Tokenizer 与 chat template 覆盖  | M    | 新模型的 SentencePiece/BPE 特例和 Jinja 模板子集；用 `just jinja-diff` 与真实模板交叉核对，错误位置继续带 offset；同步 README/Models 声明                                                                                                                                                                                                                                                                                                                                                                                                                 |
| P2-6  | JSON schema 与严格工具调用       | M/L  | 当前 `json_schema`、`tool_choice: required/named`、`function.strict` 明确 400 拒绝；评估实现 schema 约束或至少部分字段，保持流式/非流式停止原因一致；不能实现就保持明确拒绝                                                                                                                                                                                                                                                                                                                                                                               |
| P2-7  | Rope scaling 类型补齐            | M    | `config.go` 只支持已实现类型并拒绝未知 scaling；按真实模型需求增加（如 linear/动态 NTK 等）并补数值参考、config 校验和 GPU/CPU 一致性测试                                                                                                                                                                                                                                                                                                                                                                                                                 |
| P2-8  | KV cache 量化/压缩               | L    | 目前 device 与 host KV 均为 FP32；评估 Q8/Q4 KV 的精度、内存和带宽收益，先做 opt-in 与容差测试，确认不破坏 bit-exact 默认路径和 RSI 规则；无收益就关闭                                                                                                                                                                                                                                                                                                                                                                                                    |
| P2-9  | Embedding 与批处理边界           | S/M  | 已完成：修复 GPUFull/PP/TP/DCP/EP 下 `Embed` 从 host scratch 读残差而设备 prefill 只返回 logits 的问题——新增 `DevicePrefillResidual`/`DevicePrefillDCPResidual`/`DevicePrefillTPResidual`，`Embed` 走 `prefillResidual` 跳过 final norm/lm_head 并下载每个位置的最终残差；EP 逐层 attention 后 host 残差已完整。测试：`TestGPUFullEmbedMatchesCPU`（长短序列、二次调用、10 序列槽复用）、`TestParallelEmbedFixtures`（PP/TP/DCP）、`TestExpertParallelEmbedFixture`、`TestGPUFullEmbedPagedCache`（paged prefix cache reset 后一致）；文档同步 Embed 契约 |
| P2-10 | 模型/量化加载健壮性              | S/M  | 从 `docs/invariants.md` 的已知限制出发：finiteness 不保证、malicious GGUF 前缀、GGUF 元数据上限等；每项先补可复现用例，再决定是否增加 fuzz 或校验                                                                                                                                                                                                                                                                                                                                                                                                         |

## P3：服务、部署与工程效率

| ID    | 项目                                      | 规模 | 目标与验收                                                                                                                                                                                             |
| ----- | ----------------------------------------- | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| P3-1  | 可观测性：排队、GPU、内存与 endpoint 标签 | M    | `/metrics` 已有排队指标，但 HPA 需要自定义指标 adapter 才能读取；无内存指标、duration 无 endpoint 标签；增加不改变 Prometheus 契约的指标，更新 deployment 的告警规则和测试；避免把 `/metrics` 自身计入 |
| P3-2  | 多 key/租户与审计                         | M    | 当前只有一个全局 key 集合、无 per-tenant 配额；评估 per-key quota/scope 与安全审计日志，保留默认无认证的兼容行为；不把密钥写进日志/配置                                                                |
| P3-3  | 流式 drain 与重试语义                     | M    | 已知流式请求被副本 drain 时可能 HTTP 200 但没有 `[DONE]`；统一 finish/error chunk 语义，给客户端明确的“流关闭即失败”契约，评估代理重试对非幂等请求的限制并加集成测试                                   |
| P3-4  | 真集群 GPU 交付闭环                       | M    | 构建并 push/pin GPU 镜像（含 digest），在真实 K8s apply GPU overlay，验证 device plugin、RuntimeClass、只读根/Podman 边界、探针与 OOM；把实际结果写进部署文档，不提前声称完成                          |
| P3-5  | 跨主机 DP 与共享 prefix                   | L    | 当前 DP 故障切换只验证单机、共享 prefix 仅进程内；设计跨主机健康检查、重试幂等性和可选的共享 prefix cache；先在 staging 验证再改推荐拓扑                                                               |
| P3-6  | GPU 加载前容量预检覆盖全部模式            | S/M  | goinfer 经验要求；当前 device attention 有 `MemInfo` 预检，但 TP/EP/DCP/PP 的分配失败可能留下部分初始化；在加载前用 required/free MiB 明确拒绝，名称和测试覆盖                                         |
| P3-7  | 能力矩阵命令与文档单一来源                | S    | `gpu-info` 目前只报库/设备；增加或提供 `model inspect --gpu` 级别的模式/特性矩阵，列出每个模式拒绝的模型特性，替代散落在文档里的推断；加测试并链接回各模式说明                                         |
| P3-8  | 发布与版本记录                            | S    | 当前最新 tag 是 `v0.4.0`，GPU/并行功能在 `main` 尚未 cut release；决定 v0.5 范围，更新 CHANGELOG、README/Models 状态和 release artifacts；不要提前把未 push 的本地提交当已发布                         |
| P3-9  | RSI 工具与 GPU 门禁整合                   | S/M  | `just skips` 的超时/路径误报已由 P0-5 修复；把 `rsi preflight --require-idle-gpus` 纳入 GPU 测试前置检查，补记录保留/比较的回归，避免 path/load 噪声进入结论                                           |
| P3-10 | 文档一致性与链接检查                      | S    | 本轮 handover/roadmap 暴露了多处“能力变了但文档仍是旧说法”；在提交前按 `docs` 的单一事实源原则核对，必要时增加轻量链接/命令存在性检查，但不复制事实表做会漂移的守卫                                    |

## 研究与已关闭方向

| 方向                                  | 状态   | 关闭依据或重开条件                                                                                                                     |
| ------------------------------------- | ------ | -------------------------------------------------------------------------------------------------------------------------------------- |
| A100 低精度 FP16/TF32/BF16x9/int8/FP8 | Closed | `docs/external-lessons.md`：精度 rel 1.5e-2/8.5e-3 等不满足 1e-3，或 `INVALID_VALUE`；只有换 GPU 或明确修改精度契约才重开              |
| 自定义 int4 tensor-core MMA           | Closed | `docs/engineering-notes.md`：N=8 比 cuBLAS FP16 慢 2-2.5×、N=64 慢 4×/20×；残差补偿未证明划算                                          |
| CUDA graph 捕获整 token               | 暂缓   | 旧 97-dispatch 路径上收益约 0.1 ms，且需要稳定 device 指针；先在 whole-layer/TP/EP profile 证明 launch 是瓶颈，再做 isolated prototype |
| NCCL all-to-all（`ncclAlltoAll`）     | 不需要 | 当前 EP 用 rank0↔owner grouped Send/Recv，绑定也未提供 all-to-all；只有在多节点或 rank0 成为实测瓶颈时才评估 alltoallv/替代实现        |
| PCP 作为吞吐路径                      | Closed | P1-10：已退役；`PrefillContextParallel2` 与专用测试删除，CLI 继续拒绝 `--parallel pcp`                                                 |
| 多节点 GPU 推理                       | 暂缓   | 现有并行路径全部单机；通信拓扑、故障模型和集群编排都未设计                                                                             |
| 跨副本 prefix cache 共享              | 待决策 | 只在测量显示 prefix 复用跨进程有显著收益时考虑，且要有生命周期/一致性设计                                                              |

## 推荐执行顺序

1. **先让门禁可信（P0-5、P0-4、P0-3）**：均已完成；GPU router 已按 RSI FAIL 回退，门禁和文档与当前代码一致。
2. **再补真实测量（P0-2、P0-6）**：`P0-6` 已完成（完整 GPU 套件全绿）；`P0-2` 已记录 2 rank 的
   NCCL 与 host 对照，4 rank 性能对比仍待单独设备。没有这些数字之前不写“EP 更快”。
3. **EP 性能复测**：EP+GPUFull 已通过正确性，但还没有空闲机上的吞吐记录；后续按 RSI 记录
   batch 1/8 与 CPU-attention EP 的对照。
4. **并行内核与模型覆盖（P1）**：优先 P1-1、P1-5、P1-6、P1-7 这些能扩大验证范围或改善
   memory 的方向；TP overlap、PP P2P、DCP4 需要单独 profile，按收益排序。
5. **调度与量化（P2）**：只在 P0/P1 的空闲机和基线稳定后做；chunked prefill 和 speculative
   decoding 都要先有可重复的指标定义。
6. **交付与运营（P3）**：release、K8s 实战、跨主机 DP、可观测性各自是独立工作流，不要与内核
   改动绑成一个超大提交。

每个阶段结束时更新本文件和 [handover.md](../handover.md)：已完成项留下实测结果/commit 链接，
被数据否掉的项移到“研究与已关闭方向”，不要只删掉复选框。
