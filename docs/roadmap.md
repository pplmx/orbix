# Orbix 工程路线图（2026-12-20）

这份文档是 [handover.md](../handover.md) 的后续工作清单，描述 **v1.0 阅读路径完成之后** 的工程
路线图。它不是 release 计划，也不替代 [performance.md](performance.md) 的历史测量和设计原则；
每一项只有在对应测试、文档和测量记录落地后才算完成。

- 基准提交：`9aa8715 feat(ep): exchange expert rows with NCCL Send/Recv`
- 环境：8 × NVIDIA A100-SXM4-80GB，NCCL 2.27.3，Go 1.27.5，`CGO_ENABLED=0`
- 当前边界：EP 的 attention/KV 在 CPU；TP/PP/EP/DCP 都是单机原型；低精度和 int4 方向已关闭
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

| ID   | 项目                                                 | 规模 | 当前依据                                                                                                                                                                                                                                                                                                                                      | 验收                                                                                                                         |
| ---- | ---------------------------------------------------- | ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| P0-1 | EP 设备 attention/device KV 与解除 `--gpu-full` 限制 | L    | [ep.go](../internal/llama/ep.go) 的 attention/KV 走 CPU；`NewWithOptions` 拒绝 EP+GPUFull；`validateDeviceAttentionModel` 拒绝 MoE                                                                                                                                                                                                            | EP 在 TinyMixtral 上可用 `--gpu-full`，与 CPU 参考比较通过；batch 1/8 真实测试和合成 EP fixture 均覆盖；banner/文档更新      |
| P0-2 | EP NCCL Send/Recv 交换的 RSI 性能记录                | M    | `9aa8715` 只有正确性验证；`docs/performance.md` 仍是旧 host dispatch 数据                                                                                                                                                                                                                                                                     | 2 rank 与 4 rank、batch 1/8 的同条件记录；host fallback 对照；compare 结果和未决噪声写进 performance/rsi                     |
| P0-3 | GPU router 的测量复核                                | S    | `.cache/rsi/records/*ep-router-*` 三轮 verdict 为 FAIL：+3.87%（未到 5%）、-0.63%、-2.43%；`0f87aa4` 还没写进 performance.md                                                                                                                                                                                                                  | 在空闲机按相同命令重跑 3 轮；要么回退/缩小改动，要么给出清晰记录与限制；不编造收益                                           |
| P0-4 | 清理 EP 文案、文档与测试预期                         | S    | `forward.go:288`、`gpu_banner.go:87`、`docs/cli.md:167`、`docs/configuration.md:82`、`docs/deployment.md:980/1110/1124`、`docs/performance.md:2288/2292/2317/2334`、`docs/external-lessons.md:35` 仍写 attention/router/lm_head 在 CPU，而 router 与 lm_head 已可上传；`docs/deployment.md:1328` 的“no certificate reload”与 TLS 轮换章节矛盾 | 所有文案与当前代码一致；更新 banner/错误断言测试；保留 `--gpu-full` 的真实边界说明                                           |
| P0-5 | 修复 `just skips` 的超时和门禁误报                   | S    | 2026-12-20 实测 `MODEL=... ORBIX_EP_MODEL=... ORBIX_CUDA_DEVICE=0 ORBIX_PP_DEVICES=0,1,... just skips` 以默认 10m 超时失败于 `TestDecodeContextParallelLongPrompt` 的 CPU prefill，并把数字型门禁误报为 relative path                                                                                                                         | recipe 使用与 `just gpu-test` 一致的 25m 超时；只对路径型变量做相对路径诊断；加一个不依赖模型的 shell/测试用例               |
| P0-6 | 完整真实模型 GPU 回归与记录                          | M    | 2026-12-20 更新 handover 时只复跑了 EP 真模型和合成 GPU fixture；带 Qwen 的完整套件未重新完成                                                                                                                                                                                                                                                 | 用 `MODEL=... ORBIX_EP_MODEL=... ORBIX_PP_DEVICES=0,1,2,3,4,5,6,7 just gpu-test` 全绿；结果写入 RSI 与 handover 的“已验证”段 |

### P0-1 的设计约束

EP 的设备 attention 不是把 dense 的 `enableDeviceAttention` 直接打开：MoE 被
`validateDeviceAttentionModel` 拒绝，EP 的 attention 输入来自 rank 0 的 hidden 行，expert 输出
还要按原 work 顺序回到 host 做加权累加。先确定所有权再做代码：

- attention/KV 放在 rank 0，还是每个 rank 都保留一份 replica；如果只放 rank 0，rank 0 需要同时
  持有 device KV slot 和 exchange 缓冲，内存/同步模型要写清楚。
- `prefill` 和 decode 是否都走 device；`DecodeStep` 的 batch 与 EP 的 `ExpertFFBNatchMany` 如何
  共享 stream，不能引入“GPU 还在读 KV，host 已覆盖 slot”的竞态。
- QK norm/softcap/sliding window 等模型特性要么实现，要么继续在加载时按模式明确拒绝；不要
  静默忽略。
- 设备 KV 固定 8 slot、`--max-active` 上限和 `ReleaseDeviceKV` 的 finish 路径都要覆盖；EP 不能
  破坏当前 `--prefix-cache` 的 CPU prefill 回退。
- 验收至少包含：TinyMixtral 真实模型 batch 1/8 的 logits 容差与贪心 token 一致；合成 EP
  fixture 覆盖 2/4 rank；CUDA 计数断言能证明 expert/attention 没悄悄退回 CPU。

### P0-3 的记录处理

三轮 `ep-router` compare 已经说明“改完 router 不一定更快”。可能的处置只有三种，不要停在
“已提交所以肯定有用”：

1. 把 top-k/softmax 或整层 router 进一步放进 device，重新测量；若 profile 证明收益，再写
   performance 条目。
2. 保留 GPU router 但标注为无收益/未证实，并决定是否为了减少 CPU row dot 而保留。
3. 如果收益不成立且增加复杂度，回退 `0f87aa4`，连同文档和测试一起撤，不只删一行代码。

### P0-5 的定位

`just skips` 当前直接调用：

```bash
go test ./... -count=1 -v
```

它没有 `just gpu-test` 的 `-timeout 25m`，所以设置真实 `MODEL` 后会在
`TestDecodeContextParallelLongPrompt` 的 4k CPU 参考 prefill 上先撞到 10 分钟超时。同时
recipe 的路径检查把 `ORBIX_CUDA_DEVICE=0`、`ORBIX_PP_DEVICES=0,1,...` 这类非路径值也列进
“relative path”。修法应先改执行参数（超时与 `just gpu-test` 对齐）和路径判断（对白名单门禁
只检查 `/` 开头的路径变量），再加最小回归用例，不要通过改环境变量的写法绕过。

## P1：并行路径与设备内核

| ID    | 项目                                 | 规模 | 目标与验收                                                                                                                                                                                                 |
| ----- | ------------------------------------ | ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P1-1  | EP 4 rank 回归与空 rank 覆盖         | S/M  | `TestExpertParallelFixture` 已固定 2 rank；新增 4 rank（4 experts）和空 rank/非均匀行数的 llama 级测试，断言 `EPExperts` 切分、各 rank 计数和 logits；`internal/qmat/ep_nccl_test.go` 的 2/4 rank 夹具保持 |
| P1-2  | EP 通信重叠与 rank 0 负载评估        | M    | rank 0 串行向每个 owner 入队 metadata/payload/return；profile 后决定能否在 metadata 返回时提前发送 payload、或按 owner 流水；验收要有 RSI 记录，不能只通过改 buffer 宣称提速                               |
| P1-3  | EP 专家栈保持编码权重                | M/L  | 3-D `ffn_{gate,up,down}_exps` 目前 loader widen 为 F32；为 Q4_0/Q8_0 增加按 expert 切片并保持块编码的路径，或明确记录为什么不做；验收含加载内存、逐位/容差对比、`quantExpert`/tests 同步                   |
| P1-4  | TP collective 重叠与 P2P 实验        | L    | 当前单流每层 48 次 collective 在临界路径；评估跨序列 overlap、rank 间 Send/Recv/P2P 或 fused all-reduce；要求 profile 证据和真实 TP2/TP4 正确性；无收益就记录否掉                                          |
| P1-5  | Prefill attention 支持更大 head dim  | M    | `devicePrefill` 目前拒绝 `HeadDim > 64`；为 128 head dim（Llama/Qwen3 等）扩展 PTX tile（Q16/K32），保持 1e-3 容差；kernel 单测 + 4k prompt 测试                                                           |
| P1-6  | GPUFull/PP/TP/DCP 支持的模型特性补齐 | M/L  | 按收益排序实现 QK normalization、attention softcap、post-norm、sliding window；每加一项加 `validateDeviceAttentionModel` 反向测试和 fixture；sliding window 要同时处理 device KV/attention 与 prefix cache |
| P1-7  | Device prefix cache 的增量 prefill   | M    | 当前 `--prefix-cache` 强制 CPU prefill 后 upload；设计从 CPU prefix 的 device slot 继续 device prefill 后缀，或把 prefix 放入 device cache，验收 logits 一致且不破坏共享 host block 的回收语义             |
| P1-8  | PP stage 间 hidden 走 P2P 与微批     | L    | 去掉 stage 间 host memcpy/同步，评估 NCCL Send/Recv（grouped）隐藏行传输和更细的 micro-batch；单序列/多序列正确性与延迟都要记录                                                                            |
| P1-9  | DCP 泛化到 4 rank 与 FFN 分片评估    | M/L  | DCP 固定 2 rank、FFN 复制；先支持 `KVHeads % ranks == 0` 的 DCP4（选有 4 KV head 的模型或合成 fixture），再评估 FFN 分片是否值得新增 collective                                                            |
| P1-10 | PCP：实现真并行或正式退役            | M    | PCP2 顺序原型未接 CLI；要么做每层 K/V all-gather 的并行版本并接 `--parallel pcp` + 文档/测试，要么删除/标记为仅在 engineering notes 保留并在 CLI/配置说明边界；不要保留含混能力声明                        |
| P1-11 | EP/TP 热路径分配与 host 计划优化     | S/M  | `epExchangePlan`/`epExchangeInputs` 每层分配切片；先 profile 再复用 scratch，保持 plan 升序契约；验收用 RSI 证明有收益或记录为无显著收益                                                                   |

## P2：模型、调度与量化

| ID    | 项目                             | 规模 | 目标与验收                                                                                                                                                                                                         |
| ----- | -------------------------------- | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| P2-1  | Chunked prefill 与 decode 交错   | L    | 当前 `Engine.Pump` 对每个待 prefill 序列做整段 prefill，一个长 prompt 会阻塞同轮 decode；引入按 token 预算的 chunked prefill，保持 prefix cache、取消、KV pool 错误语义；测 TTFT/ITL/interleaving 公平性           |
| P2-2  | Speculative decoding             | L    | 不改变贪心/采样契约的前提下验证 draft model 或 n-gram 草稿、接受率与回退；先做实验开关和单测，再写 RSI；没有收益或语义风险就关闭                                                                                   |
| P2-3  | 模型家族覆盖与家族级 parity 矩阵 | M/L  | 扩展 `archSpecs` 与新架构（先评估 Qwen3 MoE/DeepSeek/Mistral 3 等实际 GGUF 可用性）；每个 family 加真实 checkpoint gate、合成 fixture、参考 logits；把 `docs/models.md` 的状态表和 `just skips` 门禁同步           |
| P2-4  | 缺失量化格式按需补齐             | M/L  | `docs/models.md` 当前列出 15 个仅 sized 无 codec 的格式（如 IQ4_XS、MXFP4、NVFP4 等）；按真实 checkpoint 需求逐个实现，补 `quant_xcheck.py` 独立对拍、块布局测试和 CPU/GPU 路径说明；Q8_K 作为转换中间格式单独判断 |
| P2-5  | Tokenizer 与 chat template 覆盖  | M    | 新模型的 SentencePiece/BPE 特例和 Jinja 模板子集；用 `just jinja-diff` 与真实模板交叉核对，错误位置继续带 offset；同步 README/Models 声明                                                                          |
| P2-6  | JSON schema 与严格工具调用       | M/L  | 当前 `json_schema`、`tool_choice: required/named`、`function.strict` 明确 400 拒绝；评估实现 schema 约束或至少部分字段，保持流式/非流式停止原因一致；不能实现就保持明确拒绝                                        |
| P2-7  | Rope scaling 类型补齐            | M    | `config.go` 只支持已实现类型并拒绝未知 scaling；按真实模型需求增加（如 linear/动态 NTK 等）并补数值参考、config 校验和 GPU/CPU 一致性测试                                                                          |
| P2-8  | KV cache 量化/压缩               | L    | 目前 device 与 host KV 均为 FP32；评估 Q8/Q4 KV 的精度、内存和带宽收益，先做 opt-in 与容差测试，确认不破坏 bit-exact 默认路径和 RSI 规则；无收益就关闭                                                             |
| P2-9  | Embedding 与批处理边界           | S/M  | 检查 embedding 路径的 GPU/CPU 行为、batch 复用、max sequences 和 prefix cache 交互；加真实/合成测试并修文档中的差异                                                                                                |
| P2-10 | 模型/量化加载健壮性              | S/M  | 从 `docs/invariants.md` 的已知限制出发：finiteness 不保证、malicious GGUF 前缀、GGUF 元数据上限等；每项先补可复现用例，再决定是否增加 fuzz 或校验                                                                  |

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
| P3-9  | RSI 工具与 GPU 门禁整合                   | S/M  | 当前 `just skips` 有超时/路径误报（P0-5）；把 `rsi preflight --require-idle-gpus` 纳入 GPU 测试前置检查，补记录保留/比较的回归，避免 path/load 噪声进入结论                                            |
| P3-10 | 文档一致性与链接检查                      | S    | 本轮 handover/roadmap 暴露了多处“能力变了但文档仍是旧说法”；在提交前按 `docs` 的单一事实源原则核对，必要时增加轻量链接/命令存在性检查，但不复制事实表做会漂移的守卫                                    |

## 研究与已关闭方向

| 方向                                  | 状态   | 关闭依据或重开条件                                                                                                                     |
| ------------------------------------- | ------ | -------------------------------------------------------------------------------------------------------------------------------------- |
| A100 低精度 FP16/TF32/BF16x9/int8/FP8 | Closed | `docs/external-lessons.md`：精度 rel 1.5e-2/8.5e-3 等不满足 1e-3，或 `INVALID_VALUE`；只有换 GPU 或明确修改精度契约才重开              |
| 自定义 int4 tensor-core MMA           | Closed | `docs/engineering-notes.md`：N=8 比 cuBLAS FP16 慢 2-2.5×、N=64 慢 4×/20×；残差补偿未证明划算                                          |
| CUDA graph 捕获整 token               | 暂缓   | 旧 97-dispatch 路径上收益约 0.1 ms，且需要稳定 device 指针；先在 whole-layer/TP/EP profile 证明 launch 是瓶颈，再做 isolated prototype |
| NCCL all-to-all（`ncclAlltoAll`）     | 不需要 | 当前 EP 用 rank0↔owner grouped Send/Recv，绑定也未提供 all-to-all；只有在多节点或 rank0 成为实测瓶颈时才评估 alltoallv/替代实现        |
| PCP 作为吞吐路径                      | 待决策 | P1-10：要么实现真并行，要么退役；在决定前不要把 PCP2 计入能力矩阵                                                                      |
| 多节点 GPU 推理                       | 暂缓   | 现有并行路径全部单机；通信拓扑、故障模型和集群编排都未设计                                                                             |
| 跨副本 prefix cache 共享              | 待决策 | 只在测量显示 prefix 复用跨进程有显著收益时考虑，且要有生命周期/一致性设计                                                              |

## 推荐执行顺序

1. **先让门禁可信（P0-5、P0-4、P0-3）**：修 `just skips`，清理文案/测试预期，重新核对 GPU
   router 记录。这几项便宜，且能避免后面的性能与文档建立在错误事实上。
2. **再补真实测量（P0-2、P0-6）**：在空闲机上跑 EP NCCL 交换（2/4 rank）和完整 GPU 套件，
   把结果写入 `.cache/rsi/` 与 `docs/performance.md`。没有这些数字之前不写“EP 更快”。
3. **推进 EP 设备 attention（P0-1）**：这是当前功能矩阵里最明确的缺口；先写设计约束和失败/
   边界测试，再改 `qmat`/`llama`，最后开放 `--gpu-full`。
4. **并行内核与模型覆盖（P1）**：优先 P1-1、P1-5、P1-6、P1-7 这些能扩大验证范围或改善
   memory 的方向；TP overlap、PP P2P、DCP4 需要单独 profile，按收益排序。
5. **调度与量化（P2）**：只在 P0/P1 的空闲机和基线稳定后做；chunked prefill 和 speculative
   decoding 都要先有可重复的指标定义。
6. **交付与运营（P3）**：release、K8s 实战、跨主机 DP、可观测性各自是独立工作流，不要与内核
   改动绑成一个超大提交。

每个阶段结束时更新本文件和 [handover.md](../handover.md)：已完成项留下实测结果/commit 链接，
被数据否掉的项移到“研究与已关闭方向”，不要只删掉复选框。
