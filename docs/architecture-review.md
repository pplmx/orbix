# 架构深入分析（2026-11-24）

本文是对当前代码库的一次结构性分析，不是路线图。所有数字都来自这一轮在工作区里跑出的命令，命令附在每节末尾，便于复算。

**本文标着重测、实测或带具体耗时的数字都是快照，不是门槛。** 它们来自某一台机器、某一个时刻，随 checkpoint、宿主负载和分配器变化。不变的东西——一个返回值、一条上界、两格之间的算术关系——会写成那样并配有测试；快照不配，而且是有意的：延迟一变就变红的守卫会在无关提交上变红，然后被习惯性跳过。要复算就运行该节点名的命令；只给了数字没给命令的句子，当作「该有的形状」，不是目标。

口径说明：**代码行数只统计非测试文件**（`ls internal/*/*.go cmd/orbix/*.go | grep -v '_test.go$'`），测试行数为 `*_test.go` 之和。函数计数用 `go/ast` 遍历 `*ast.FuncDecl`，方法计入、测试文件不计入。

## 一、规模与形状

| 包                  | 代码行    | 函数（含方法） | 顶层函数 | 测试行    | 测试/代码 |
| ------------------- | --------- | -------------- | -------- | --------- | --------- |
| `internal/server`   | 5640      | 121            | 60       | 15229     | 2.70      |
| `internal/tokenize` | 4898      | 139            | 110      | 7415      | 1.51      |
| `internal/llama`    | 5119      | 139            | 42       | 14853     | 2.90      |
| `cmd/orbix`         | 4093      | 91             | 86       | 9566      | 2.34      |
| `internal/chat`     | 3744      | 90             | 49       | 5904      | 1.58      |
| `internal/engine`   | 2140      | 48             | 21       | 6708      | 3.13      |
| `internal/gguf`     | 1516      | 51             | 14       | 3307      | 2.18      |
| `internal/quant`    | 989       | 28             | 21       | 4718      | 4.77      |
| `internal/gguftest` | 864       | 24             | 14       | 469       | 0.54      |
| `internal/otel`     | 830       | 35             | 14       | 1817      | 2.19      |
| `internal/kernel`   | 737       | 28             | 20       | 2228      | 3.02      |
| `internal/f16`      | 154       | 4              | 4        | 446       | 2.90      |
| `internal/arch`     | 14        | 0              | 0        | 9104      | 650.29    |
| **合计**            | **30738** | **798**        | **455**  | **81764** | **2.66**  |

**重构后的同一张表**（三项重构提交之后实测，是历史快照，不是当前值——上面的表才是）：

| 包                | 代码行 | 函数（含方法） | 变化                                                                                         |
| ----------------- | ------ | -------------- | -------------------------------------------------------------------------------------------- |
| `internal/llama`  | 4666   | 123            | -20 行；函数 +2（新增 `embedRow`/`addBiasTo`/`outputWeight`/`capLogits`，删掉 6 个重复函数） |
| `cmd/orbix`       | 3457   | 74             | +28 行；`model_files.go` 是新增的装配层，`chat.go` 净减 80 行                                |
| `internal/engine` | 1789   | 40             | +96 行；`drive.go` 与它的测试                                                                |
| `internal/gguf`   | 1488   | 51             | +29 行；`OpenCount`                                                                          |
| `internal/server` | 4038   | 89             | +5 行注释，判断改到 engine 哨兵                                                              |

行数变化不大，因为这次重构换掉的不是代码量而是**同一件事写了几遍**：`cmd/orbix` 少了三处重复装配、`llama` 少了六份重复函数、`engine` 多了两个共享入口。判断收益要看重复度而不是行数。

三个观察：

1. **仓库的重心在 token 与提示词，不在算子。** `tokenize` + `chat` 合计 8642 行，是 `kernel`（737 行）的 11.7 倍；`llama` 里真正属于"数学生成"的部分（attention、feedForward、rope、logprob）约 900 行。这与 README 的自述一致——这是学习工程，难点被有意放在"文件格式与模型格式"上。
2. **测试密度随"契约有多硬"上升，不随代码量上升。** `quant`（4.77）、`kernel`（3.02）、`engine`（3.13）最高，因为它们和外部参考逐值比对；`tokenize`（1.51）与 `chat`（1.58）最低，因为 `pre.go` 是 34 个预分词族的表驱动实现，单族覆盖成本高。`gguftest`（0.54）是测试夹具包，这个比值没有信息量。
3. **`cmd/orbix` 的 86 个顶层函数里只有 8 个是命令入口**，其余是渲染、校验与错误解释。CLI 不是薄壳，它持有真实的业务规则（见第五节）。

复算命令：

```bash
go run ./scripts/count.go -table   # 上面那张表的原始数据，可直接对照
grep -c "func Test" internal/*/*_test.go cmd/orbix/*_test.go
```

## 二、依赖图：分层是真的，曾经的两处渗透已修掉

`go list` 给出的实际内部导入边：

```text
cmd/orbix      → engine, gguf, llama, otel, server, tokenize
internal/server → engine, otel, tokenize
internal/engine → chat, gguf, llama, otel
internal/llama  → gguf, kernel, quant
internal/quant  → f16, gguf
internal/tokenize → gguf
internal/chat, kernel, f16, otel → （无内部依赖）
```

无环，且 kernel 层不依赖任何上层。

**这一节最初写的两个"渗透"都已经修掉了，记录保留是因为它们解释了现在为什么是这个形状：**

- `internal/server` 曾经直接导入 `llama`，用到 9 个符号（`Greedy`、`Temperature`、`Biased`、`Sampler`、
  `TokenBias`、`TokenLogprobs`、`Alternative`、`ErrPoolExhausted` 和 `Config` 的字段）。其中
  `ErrPoolExhausted` 是存储层错误穿过调度层：`server` 用 `errors.Is(err, llama.ErrPoolExhausted)` 把它
  翻成 400/503，而 `engine` 自己也做同样的判断——一个错误类型需要两个上层分别识别，说明"池耗尽"没有
  在 engine 边界上被翻译成领域错误。

  现在这些类型都住在 `internal/engine`（`Sampler`、`Alternative`、`TokenBias`、`Engine.ErrPoolExhausted`），
  `engine.ErrPoolExhausted` 的注释记着这段来历，`poolAwareErr` 把存储层的错误转成能匹配该 sentinel 的形状。
  `internal/server/imports_test.go` 拒绝任何文件（含测试）导入 `internal/llama`，所以这条边不会悄悄回来。

- `internal/engine` 的 `Request.Sampler` 字段类型曾是 `llama.Sampler`，现在是 engine 自己的 `Sampler`。
  `ChatRenderer` 仍住在 engine 包里（`chat.go`，330 行），是唯一一个"engine 里不做调度"的文件——那个
  位置保留着，理由在文件头部：渲染器要读 checkpoint 的模板，而它只依赖 `chat` 与 `gguf`，不构成向上依赖。

复算命令：

```bash
go list -f '{{.ImportPath}}: {{join .Imports " "}}' ./internal/... ./cmd/...
# 现在应该输出 0：server 不导入 llama。
go list -f '{{join .Imports "\n"}}' ./internal/server | grep -c "internal/llama"

# 上一步用 grep 扫 "llama.某导出名" 是行不通的：doc.go 和测试文件里的**注释**会命中，
# 看起来像渗透，实际是解释这件事为什么不能发生。
grep -rn "llama\.[A-Z][A-Za-z]*" internal/server/*.go
```

## 三、最大的结构问题：一次前向被写了三遍

`internal/llama` 有**三条各自独立、逐行重复**的前向实现（合并进展见本节末尾）：

| 路径         | 入口                                                            | 规模         | 使用方                                                               |
| ------------ | --------------------------------------------------------------- | ------------ | -------------------------------------------------------------------- |
| 单 token     | `Forward` → `attention`/`feedForward`/`finish`                  | 77+30+11 行  | 只有 `Model.Generate`，而 `Generate` 只有 `cmd/orbix run` 一个调用方 |
| 批量 prefill | `Prefill` → `attentionBatch`/`feedForwardBatch`/`finishBatch`   | 126+3+16 行  | engine 的 prefill 阶段                                               |
| 批量 decode  | `DecodeStep` → `decodeBatch.attention`/`.feedForward`/`.finish` | 80+4+18 行   | engine 的 decode 阶段                                                |

（这三组数字是 2026-11-26 复测的。`feedForwardBatch` 只有 3 行，原因见本节末尾的合并记录。）

`feedForward` 三个版本的核心体逐字相同：

```text
MatMulTransposed(gate, xn, wGate) → MatMulTransposed(up, xn, wUp)
→ activateGate(gate) → MulInPlace(up, gate) → MatMulTransposed(attnOut, up, wDown)
→ postNormRows(attnOut, ffnPostNorm) → AddInPlace(x, attnOut)
```

差别只有两点：单 token 版用 `MatVec`，两个批量版用 `MatMulTransposed`；归一化一个走 `kernel.RMSNorm` 循环、一个走 `normRows`。（这一句原来说 `moeRowsFromBatch` 与 `moeRowsFromDecode` 是逐字相同的两个 8 行适配函数。它们后来并进了一个 `ffnRows` 接口，`feedForwardMoERows` 直接吃它，两个名字在源码里已经不存在——2026-11-29 核对。）

代价不是行数，是**改一处必须记得改三处**，而仓库的文档已经记录了被这件事咬过的证据：

- `llama/doc.go` 写着 Qwen3 的 QK 归一化"应用在四个地方——单 token、批量 prefill、批量 decode，以及复用提示词重算的 cached query——每一处都有对照参考的测试"。
- `docs/models.md` 记录过一个真实缺陷：Gemma 2 的 output softcap "被加到了单 token 和批量 decode 的投影上，但没加到 prefill 的，于是每次回复的第一个 token 来自另一个分布"。这正是三份实现的必然产物。
- `addBias` 有三个版本、`embed` 有三个版本、`finish` 有三个版本，每个都要记得调 `kernel.Softcap`。

**这一节列出的重复已经处理掉了四分之三。** 三份 `embed`、三份 `addBias`、三份"选 tied 权重"和三份 softcap 合并成 `embedRow`、`addBiasTo`、`outputWeight`、`capLogits`，`internal/llama` 从 88.4% 覆盖率升到 88.7%（删掉的是重复语句）。

两处注入验证证明这个合并不是只在行数上有益：把 `capLogits` 从 prefill 路径删掉，`TestFinalSoftcapBoundsTheLogits` 立刻红——复现的正是 `docs/models.md` 记录的那个历史缺陷；把 `embedRow` 的边界从 `token < 0 || token >= VocabSize` 放松成只查上界，`TestEmbedRejectsNegativeToken` 以 `slice bounds out of range [-32:]` panic——正是那条注释解释了三遍的失败。

`feedForward` 的三份里，**两个批量版已经合并**（`6d554da`）。它们原本是同一段 25 行写了两遍：`batch` 与 `decodeBatch` 的字段名和布局完全一致，差别只是哪个结构体装着切片。`ffnRows`（原本叫 `moeRows`，MoE 路径已经在用它做同一件事）现在是两者共同的参数，`feedForwardRows` 是唯一实现，两个调用点各变成三行。

这次合并没有牺牲对齐保证：`TestDecodeStepMatchesForward` 与 `TestBatchMatchesSequential` 都用 `!=` 直接比对逐 token 参考，不是容差。把 gate 激活从共享实现里删掉，**15 个测试同时变红并横跨两条路径**——合并前，prefill 那份里的同一个缺陷会让所有 decode 测试保持绿色，那正是 `docs/models.md` 记录的 Gemma 2 softcap 缺陷的形状。

`attention` 的三份仍然**没有合并，这是判断而不是遗漏**：

- `attentionBatch` 写一个 cache、按位置顺序、**并行**处理位置；
- `decodeBatch.attention` 读每个序列自己的 cache、在自己的末尾、因每序列只有一个位置而**串行**；
- `attentionCached` 是第三种形状——它只为 cache 已有内容的提示词重算 query，连 key 和 value 都不投影。

把三种压进一个函数需要把 mask、cache 归属和并行性都变成参数，而结果会比现在任何一份都更难与参考核对。单 token 的 `feedForward` 同理保持独立：它是另外两条路径的参考。

顺带合并的一处：attention 与 feed-forward 的子层归一化本来是四份（prefill 一份、decode 两份），现在统一走 `normRowWise`（`bceb10c`）。注入错误的 epsilon 会让 11 个测试变红（原文没记注入的具体值；2026-11-26 试了 `eps * 1.5` 得 4 个、`eps = 1e-2` 得 14 个，
落在 11 两侧，说明这个数对 epsilon 的量很敏感。原数保留，注入的参数补记在这里。）

**更正（当轮复查时发现，上一轮的建议是错的）。** 这里原本写着"单 token 路径只剩 `run` 一个用户，把 `run` 迁到 engine 就能删掉这条腿约 190 行，把扇出从 3 降到 2"。前半句关于**生产**调用点是事实，结论却错了：单 token 路径不是遗留物，而是整个包唯一的**独立参考实现**。

- `internal/llama/reference_test.go` 与 `reference_real_test.go`（后者是 numpy 交叉验证，六个 checkpoint 门禁）都是**逐 token 调 `Forward`**，并把每层的 residual 抓出来定位分叉点。它们是这个包唯一与外部实现对齐的证据。
- `TestBatchMatchesSequential`、`TestQwen2PrefillMatchesForward`、`TestQwen3PrefillMatchesPerTokenForward`、`TestDecodeStepMatchesForward`、`TestDecodeStepContinuesLikeForward`、`TestPagedPrefillMatchesContiguous`、`TestMoEDecodeMatchesPrefill` 全部以 `Forward` 为 `want`。`qwen3_test.go:144` 的注释把理由写得很清楚：numpy 参考只走单 token，所以它**看不见**批量路径漏掉一步；批量路径的正确性靠与 `Forward` 对齐来保证。
- 实测：`Forward(cache, …)` 在测试里 **41 处**（2026-11-29 复算；写这一节时是 35），这些就是那些
  断言的参考侧。非测试代码里另有 2 处，但其中一处是 `forward.go` 的定义，真正的生产调用只有
  `generate.go` 里的 `m.Forward(cache, …)` 一行——这就是上表说的"只有 `Model.Generate`，
  而 `Generate` 只有 `cmd/orbix run` 一个调用方"。复算：
  `grep -rn "Forward(cache" --include=*_test.go internal | wc -l`（41）与
  `grep -rn "Forward(cache" --include=*.go internal | grep -v _test`（2 行，一行是定义）。

所以删掉它会同时抽掉三层地基——numpy 对齐、prefill 对齐、decode 对齐——换来 190 行。**这个交换不成立，建议作废。**

真正的问题因此换了个形状：三份实现里，**两份是被验的、一份是验的**。合理的做法不是删掉参考，而是把"三份"变成"一份可直接读的标量实现 + 一份批量实现"，并让批量实现与标量实现逐位对齐。那是一次真正的重构（要把 `batch` 与 `decodeBatch` 的 scratch 合并、把 `MatVec` 与 `MatMulTransposed` 的差别收进一个参数），不是删代码。是否值得做，取决于"三份"已经造成的缺陷率——按 `docs/models.md` 的记录是至少一次真实缺陷（Gemma 2 softcap），这个证据支持做，但不支持用"删掉一条腿"的方式做。

复算命令：

```bash
grep -n "^func (m \*Model) Forward\|^func (m \*Model) Prefill\|^func (m \*Model) DecodeStep" internal/llama/*.go
grep -rn "\.Forward(\|\.Generate(" --include=*.go internal cmd | grep -v _test
```

## 四、entry point 的重复（已处理，见本节末尾的结果）

### 4.1 一次 `serve` 打开模型三次（已处理，见 4.4）

The line numbers below are from the revision this analysis was written against. After 4.4 they
no longer point at `gguf.Open` -- `serve.go` has none -- and are kept because they say where the
problem was, not where the code is.

```text
cmd/orbix/serve.go:241   gguf.Open          （--prefix-cache 校验 --block-size）
cmd/orbix/serve.go:256   gguf.Open          （tokenizer + chat 模板）
engine.New → llama.NewWithOptions → LoadWeights → quant.OpenLoader → gguf.Open + os.Open   （权重）
```

三次解析 GGUF 目录、两次真正的 `os.Open`。`gguf.Open` 在 `gguf.go:84` 读完目录就立刻 `Close`，所以重复打开不是资源泄漏，是**三次同样的解析工作**和**三处可能各自失败的入口**。`serve` 里那段为了提前校验 `--block-size` 而先开一次文件的注释自己写着"the model is opened first"，是把"参数校验要先于加载"的要求翻译成了"多开一次"。

### 4.2 每个命令各写一遍装配（已处理，见 4.4）

`run`、`chat`、`bench`、`serve` 四处的装配序列几乎相同，但各自手写：`gguf.Open` → `tokenize.New` → `llama.LoadConfig`（其中三处）→ `engine.New` → `NewChatRenderer`（两处）。同一条规则——"`--block-size` 大于模型上下文时拒绝"——在 `serve.go:249`、`bench.go:136`、`chat.go:187` 写了三遍，连错误消息的措辞都几乎一样。`defaultBlockSize = 16` 在 `llama/paged.go:132` 有定义，`chat.go:162` 又硬编码了一次 `blockSize = 16`。

### 4.3 五个 pump 循环（已处理，见 4.4）

`engine.Pump` 必须由单一 goroutine 驱动，于是每个调用方都自己写循环：

```text
internal/server/server.go:245       带 ctx/stop 与 1ms<<idle 退避
cmd/orbix/chat.go:548               drain-then-pump，带最后的 dec.Flush()
cmd/orbix/bench.go:240              ↑ 独立 goroutine drain + for eng.Pump() > 0
cmd/orbix/bench_suite.go:378/464/566   三处几乎相同
```

These are historical too: after 4.4 the command-line loops live in `engine.Drive`, `chat.go` is
shorter than 548 lines, and only `server.go:245` still points at the line it names. What survives
is the argument, not the offsets -- `grep -rn "eng.Pump()" internal cmd` now finds three sites
where it found five.

这不是"重复几行"的问题：`server` 那份处理了取消、退避和关闭；`bench` 那几份假定 `chans` 会在 Pump 返回零之前关闭；`chat` 那份多了一个 `Flush()`（丢弃跨 token 的半个字符会改变输出）。这些差异**没有任何测试交叉覆盖**——测 `bench` 的循环不会发现 `server` 的退避写错。

### 4.4 处理结果

三项都做了，改动分别是 `9831e01`、`d67b949`、`da9ec9d`。结论与原先的预测有出入，按实际测量写：

- **`serve` 是 3 → 2，不是 3 → 1。** `openModel` 把"校验用的那次"和"tokenizer 那次"合成一次，于是元数据只解析一次；但 `engine.New → llama.LoadWeights → quant.OpenLoader` 还要再解析一次并另开一个 `os.Open`，因为它读张量字节需要一个定位在数据段的 reader，而元数据要同时可用。这是结构性的，不是遗漏。`bench` 与 `chat` 本来就在 2，它们的变化是"检查搬进 `planCache`、硬编码的 16 换掉"，不是"少解析一次"。
- **`chat` 的 `cfgForBlocks` 是死路径。** 它在文件没写 `context_length` 时回退 2048，而 `openModel` 先调 `llama.LoadConfig`，后者把该键当必需——所以在当前结构下那个分支不可达。删掉，它的测试改成断言用户真能看到的拒绝。
- **`--block-size` 的三处检查条件确实不一致**：`serve` 要求 `blocks>0` 且 `block-size>0`，`bench` 只要求 `block-size>0`，`chat` 无条件（因为它默认开复用）。现在统一在 `planCache`，按"是否真的会有池 + 是否真的会复用"判断——这才是这个检查真正的主题。
- **`engine.Drive` 收掉了四处，不是五处。** 命令行侧四个循环共用同一个骨架（每序列一个 drainer → pump 到零 → join），差异只在 drainer 里的计数。`internal/server` 那份**保留**：它要轮询、空闲退避、响应 ctx 与关闭信号，是另一种循环，硬套 `Drive` 会把它需要的三件事塞进参数。`chat` 那份是**同步** drain（不能阻塞，否则与 pump 互锁），也不是同一形状。

回归被测试钉住而不是写在注释里。`TestDriveDrainsBeyondTheEventBuffer` 要 200 token 对着 64 事件的缓冲；把 `Drive` 换回"先 pump 后读"，它恰好收到 64 并报出缺的 136——正是 `bench` 修复前产生的数字。

复算命令：

```bash
# Pump call sites that are code, not prose: the raw grep also matches two comment lines in
# engine.go that describe the sites, so it prints five where there are three.
grep -rn "eng.Pump()" --include=*.go internal cmd | grep -v _test | grep -v "//"
# Four real openings remain, and each has a reason: run.go and bench_suite.go open for
# metadata only, model.go for `model inspect`, and model_files.go is the shared openModel.
grep -rn "gguf.Open(" cmd/orbix/*.go | grep -v _test
```

Measured 2026-11-29: three Pump sites (`engine/drive.go:42`, `internal/server/server.go:245`,
`cmd/orbix/chat.go:418`) and four `gguf.Open` call sites. The bare `grep -rn "eng.Pump()"`
prints five lines because two of them are comments in `engine.go` that name the callers; a
reader checking this claim without stripping comments concludes the document is wrong.

## 五、`cmd/orbix` 是第四个"逻辑层"

CLI 层 3900 行里有大量不属于"解析参数并打印"的内容（行数是快照，写成时记的是 3429）：

- **窗口与预算的算术**：`chat.go:405` 的 `room := cfg.ContextLen - len(ids)` 一处，`bench.go` 又自己算了一遍并打印 `note:`，`run.go` 则用 `cache.Len() == cache.Cap()` 反推它是不是被窗口截断的。三处各写一遍，判据还不一样。
- **错误消息的领域解释**：`chat.go` 的 `explainChatError` 把 `ErrPoolExhausted`、`errContextFull` 翻译成带建议的段落，并在同一会话里"解释一次，之后只打印数字"。

这些是有价值的 UX，但它们的输入（`ContextLen`、`PoolBlocks`、`PoolBlockSize`、`errContextFull`）全部来自 engine/llama，所以**每加一个缓存布局或一条限制，就要回到三个命令里各改一次**。`engine.Stats` 已经把池字段聚合好了，而 `chat`/`run` 仍在通过 `eng.Model().Config()`、`pool.Blocks()`、`cache.Cap()` 自己拼装同一个判断。

The three line numbers this section used to cite -- `server.go:1402`, `chat.go:520`, `chat.go:441` -- no longer point at any of that; only `run.go:189` still does. They are dropped rather than corrected, because a coordinate that has to be rewritten every time a file moves is not worth reading. The claim is checkable without them: `grep -rn "windowCutTheBudget\|explainChatError" cmd/orbix`.

## 六、并发模型：一处状态机，多处手写

- **engine 的核心是正确的**：`Submit` 把队列检查与插入放在同一个临界区（注释记录了过去 TOCTOU 的实测：MaxActive 1 + MaxQueued 2 时 12 个并发提交全部被接受）；`Stats()` 在一个锁内取快照；`Pump` 用 `pumping` 标志而不是锁来保证排他。
- **`server` 是并发原语最集中的文件**：`server.go` 里 9 处 `sync.Once`/`sync.WaitGroup`/`atomic.Uint64`，另有 3 个 `chan struct{}`，而整个 engine 只有 2 个 `sync.Mutex`（`engine.go` 里守调度状态的那个、`chat.go` 里守渲染原因的那个；
不写行号，本节上文刚说过坐标不值得读）。竞争点分散在"请求计数、拒绝计数、id 生成、模板告警一次性、pump 生命周期"五件事上，各用各的机制。engine 少而 server 多，方向是对的——调度器本身不启动 goroutine，计数与生命周期归网络边界——但五种机制没有共同的抽象，新增一个计数器就要重新选一次工具。
  这句话原本用 `grep "go func\|wg.Go" internal/engine` 为空来作证。那条命令现在会命中
  `drive.go:40` —— `Drive` 是给调用方用的辅助函数，它起 goroutine 消费事件通道，不在
  调度核心（`Submit`/`Pump`/`Stats`）里。论断仍然成立，作证的方式失效了，所以改成直接
  说哪三个方法不启动 goroutine，不再依赖一条会随重构变化的 grep。
- **每个 reader 一个 2 秒放弃窗口**（`engine.go:938` 的 `abandonGrace`）是全局常量，不可配置，也不在 `engine.Options` 里。文档里把它写成契约（"drain as you go"），但部署方无法按自己的慢客户端调它。

## 七、公共 API 面：宽、且有一部分只为测试存在

`internal/llama` 的导出面（2026-11-29 复算，三种口径都给出，因为"20"这个数没写清它是哪种）：

- 顶层导出名 **26** 个：8 个函数（`DefaultBlockSize`、`LoadConfig`、`LoadWeights`、`New`、
  `NewBlockPool`、`NewKVCache`、`NewWithOptions`、`TokenLogprobs`）+ 18 个类型。
- 加上导出方法，去重后 **50** 个名字。
- 本节最初写的"20 个类型/函数"对不上任何一种；按现在的代码它偏小，而下面的表才是这一节的论点所在，
  四个符号的计数已单独复算，所以这里只把口径写清楚。

其中这些在生产代码里**零调用**：

| 符号                      | 生产调用点 | 测试调用点 | 真实性质          |
| ------------------------- | ---------- | ---------- | ----------------- |
| `PagedKVCache.BlocksHeld` | 0          | 4          | 块核算的观察口    |
| `BlockPool.RefCount`      | 0          | 16         | 引用计数的观察口  |
| `BlockPool.Positions`     | 0          | 1          | 池容量的观察口    |
| `Model.Logits`            | 0          | 2          | 前向结果的读取口  |

（2026-11-29 复算：四个符号的生产调用仍是 0；`RefCount` 的测试调用从 15 增到 16，其余不变。
`PrefixIndex.Key` 确已删除，`grep -rn "func (p \*PrefixIndex) Key"` 无输出。）

**这一节最初把"零生产调用"当成了缺陷，这是错的，复查后保留全部四个。** 判断要分两步：
`PrefixIndex.Key` 是**整个仓库零调用，连测试都没有**，注释还描述了一个不存在的行为，那是死代码；
上面这四个**有测试在依赖**，删掉它们等于删掉对应的测试能力——`RefCount` 撑起 prefix eviction 的
引用计数断言，`BlocksHeld` 撑起"释放后块全部归还"和"驱逐前缀后尾部仍被持有"这两条，而那正是
块泄漏仅有的两个发生点，泄漏在生成结果里不可见，要等池在几十个请求之后枯竭。

`Model.Logits` 是唯一有歧义的：它本身是前向输出的唯一读取口，但注释花了四行讲"第一次前向之前是
VocabSize 个零而不是 nil"——那个陷阱只对测试有意义。注释留着是对的，它是给测试读者的警告。

所以处理方式是**把观察口的性质写在代码上**，而不是删掉它们：`Positions` 与 `BlocksHeld` 的注释现在
各自写明了为什么没有生产调用方、以及它们守住的是哪个缺陷。`RefCount` 原本就有"for tests and
diagnostics"。

真正被处理掉的是 `PrefixIndex.Key`：曾整个仓库零调用（包括测试），注释却说"so a caller can pass it
as the next block's parent"，而实际实现是包内未导出的 `chainRoot`（写这段时在 `paged.go:439`，2026-11-29 在 `paged.go:454`；
按名字找，别按行号）。它已删除，
`Remember` 那段依赖它的注释同时改成描述真实契约——parent 是链上前缀的 key，由 `rememberFullBlock`
折叠得出。覆盖率里那条 `prefix.go:201 Key 0.0%` 随之消失，`internal/llama` 仍是 88.4%（分母小了，
比例没动，说明删掉的正是从未执行的语句）。

`Model.Forward`/`Generate` 则相反：有调用方（`run`），但那个调用方让整条单 token 路径活着（见第三节）。删它需要先迁移 `run`。

### 用扫描器找死导出符号，结论是零个

试过一次自动化：遍历所有 `.go`，对每个导出的函数/方法统计它在**非测试**文件里被 `SelectorExpr`
引用的次数，为 0 就报出来。25 个结果，逐个查下来**没有一个是能删的**：

| 误报来源     | 例子                                               | 真实情况                                                                                         |
| ------------ | -------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| 同包内调用   | `kernel.MatMul`、`kernel.Dot`、`llama.LoadWeights` | 脚本只数跨包的 `x.Name`，漏掉包内直接调用                                                        |
| 接口实现     | `MarshalJSON`、`UnmarshalJSON`、`Unwrap`           | 通过接口调用，永远不会出现字面的 `SelectorExpr`                                                  |
| 测试对拍基准 | `MatMul`/`MatVec`/`Dot`                            | `ops.go:112` 原话是 "This is the serial reference"；生产走 `Runner` 的并行版，串行版就是拿来比的 |
| 测试观察口   | `RefCount`、`BlocksHeld`、`Positions`              | 见上表                                                                                           |

`MatMul` 的例子最典型：跨包的 `SelectorExpr` 一个都没有——它的引用全在包内（定义、`checkMatMul`、几处注释）和
`ops_test.go` 里，所以扫描器把它当成了零引用。一个看上去完全清白的"可删"信号。而它的文档写着"Tests compare against this one with a tolerance"，删掉它
等于删掉并行实现的正确性基准。

**结论：这类扫描能列出待查清单，不能给出结论。** 判断一个导出符号该不该删，要问的是"删掉之后
谁的断言失去依据"，而不是"有多少个 `x.Name`"。这条和 AGENTS.md 里"判定不可达之前先看函数的参数"
是同一个道理：静态计数看到的是引用图，不是用途。

覆盖率快照（`go test -cover ./...`，2026-11-28 复测）：kernel 99.5%、f16 100.0%、quant 98.4%、tokenize 96.9%、server 97.5%、engine 96.5%、chat 94.0%、gguf 96.0%、otel 95.3%、llama 91.0%、gguftest 88.2%、cmd/orbix 88.2%。`internal/arch` 没有可测代码——它只有测试。`llama` 与 `cmd` 的低点集中在 `cmdServe`
（39.4%，模型加载后的编排难以在测试里跑完整）。

`llama` 已无 0% 的函数，最低是 `feedForwardRows` 的 64.7%，其次 `forward.go` 里
`Model.feedForward` 的 66.7%。**这句话曾经不成立，而它是被自己的测量方式掩盖的：**
`DefaultBlockSize` 在 `go test -cover ./internal/llama` 下报 0%，唯一的调用方在
`cmd/orbix`，所以它既没有本包测试也不在这个数字里。补一条断言之后它到 100%，`llama` 从
90.9% 升到 91.0%——正是 AGENTS.md 说的「跨包覆盖率假象」：0% 不等于没人调用，也可能等于
调用方在另一个包里。同名的还有 `batch.go` 的 `decodeBatch.feedForward`，
那个是 100%，因为它只是把行交给 `feedForwardRows`——不写清楚是哪一个，读的人会在两个
66.7% 之间找不着北。

这一轮把 `outputWeight`（66.7% → 100%）、`sameTokens`（66.7% → 100%）和 `rememberPrefix`
（66.7% → 83.3%）补上了测试。三个函数共同点不是"没测"，而是**它们各自的两种输出都说得通**：
tied 模型的投影矩阵该用 embedding 还是 Output、同长不同内容的 token 串算不算同一个前缀、
没有 prefix index 时该不该记块——写错任一个都会得到看起来合理的数字，所以既有测试看不出差别。
`feedForwardRows` 的 64.7% 没有补：那是它的错误分支，属于算术而不是信息。

**这一行是快照，不是断言。** 它没有守卫，因为它随每次改动变化，守它的测试会在无关提交上变红。复算只要一条命令，数字对不上时信命令。写下这一版时 `chat` 从 93.4% 降到 92.2%：`2605ec3` 给该包加了 Qwen3 需要的求值与解析代码（测得 91.3%），同一次复算又发现 `evalStringMethod` 里一段没人能走到的 `join` 分支，删掉后（`65c0a61`）回到 92.2%。**这两个百分点不是同一把尺子上的加减**：91.3% 与 92.2% 各自是在当时的测试集上测的。
删 `join` 这一步单独的账是分母少 11 条语句、已覆盖的只少 4 条（1073/1170 → 1069/1159，
两组剖面都在当前测试集上跑），即真正删掉的是 7 条永远不及的语句。`cmdServe` 从 39.2% 到
39.4% 同理。

这一行上一次（同一天上午）写的是 kernel 99.0、f16 98.1、quant 98.0、tokenize 96.8、engine 96.0、server 95.7、gguf 94.8、chat 92.2、otel 92.9、llama 90.1，逐项复算后**每一项都偏低或持平**（kernel→99.5、f16→100.0、quant→99.0、tokenize→96.9、engine→96.5、server→96.6、gguf→96.0、chat→94.3、otel→95.3、llama→90.8），差额来自当天下午补的测试。`gguftest` 89.1 与 `cmd/orbix` 88.0 未变。

再往前一版写的是 2026-11 末的一组数，也是全部偏低（engine 94.7→96.0、server 94.9→95.7、otel 91.5→92.9），同样的原因。**`cmdServe` 是唯一反向的一项：上一版写 50.4%，实测 39.2%**，连续两次 `go tool cover -func` 都是这个数。同段的结论（`cmd/orbix` 的低点集中在 `cmdServe`）仍然成立，错的只是那个百分点。

## 八、门禁与验证现状

| 门禁                                     | 本轮结果                                                                                                                                                              |
| ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `go vet ./...`                           | 通过                                                                                                                                                                  |
| `go test -count=1 ./...`                 | 通过，24 秒；engine 占 22.7 秒                                                                                                                                        |
| `just lint`                              | 通过，0 issues（自动选中 v2.15.0）                                                                                                                                    |
| `just docs`（rumdl）                     | 通过，14 个文件（含本文）                                                                                                                                             |
| `just hooks`（prek）                     | 通过                                                                                                                                                                  |
| `just cross`（5 目标）                   | 通过；2026-11-29 复跑时另外查了产物本身：三个平台的二进制里都能 `grep` 到 `CGO_ENABLED=0`，`ldd` 报 `not a dynamic executable`——静态链接，不是"编译过了就叫 CGo-free" |
| `just check` 整体                        | **通过**（本文写完后修好了下面两条）                                                                                                                                  |
| `just test-race`                         | 通过，无 `DATA RACE`；server 47.1 s，f16 54.6 s                                                                                                                       |
| `just isolate`（`-count=2 -shuffle=on`） | 通过，13 个包全绿，无顺序依赖、无状态泄漏                                                                                                                             |
| `just FUZZTIME=10s fuzz`                 | 通过，10 个 target 无崩溃（2026-11 末复算：3 个在 tokenize，server 两个，其余 chat、gguf、kernel、llama、quant 各一）                                                 |

后三条是 CI 的独立 job 或辅助配方，`just check` 不跑它们，所以容易被忘。**2026-11 末一次完整跑**的结果记在这里，因为此前没有任何地方写过它们跑过——一个"CI 会跑"的门禁和一个"实际跑过"的门禁不是一回事。

fuzz 的 seed 语料只有两个**文件**，都在 `internal/gguf/testdata/fuzz/FuzzRead/`，其余九个 target 一个都没有。
这不是缺口：语料还有另一处来源——`f.Add` 调用。`go test` 会把两者都重放，实测 `FuzzRead` 在一次
`go test` 里跑 9 个种子：7 个来自 `f.Add`（`seed#0`…`seed#6`），2 个来自文件（`60af3bf0617b7dbf`、
`7174cbb272da981e`，都是 fuzz 自己发现的畸形 GGUF，不是手工写的）。其余 target 的种子同理，全部来自
`f.Add`——`tokenize` 与 `chat` 的最多，分别是 23 和 35 条（读它们的 `seeds` 切片长度，别用 `grep -c 'f.Add'`，
那数的是行数）。

**数重放的种子时，模式要覆盖两种命名。** `grep -c "=== RUN   FuzzRead/seed"` 只数到 `seed#N`，把哈希命名的
语料文件全漏掉，于是"移走文件后仍然是 7"看起来像文件没被重放。实际是 9 → 7。判据：断言"某个文件没被用到"
之前，先把 `go test -v` 的完整 `=== RUN <Fuzz>/` 列表打出来看，而不是对着一个自己写窄了的模式数。

初测时 `just check` 在这台干净的树上还是红的，两个原因都不是代码：

1. **`just lint` 只看了 `PATH` 上的第一个 `golangci-lint`**。那一个是 mise 装的 v1.64.8，而 `.golangci.yml` 是 v2 配置，于是门槛报告"工具缺失"——同时一个能用的 v2.15.0 就排在 `PATH` 第三位。这比不检查更糟：它把一个可用的环境判成不可用，而错误信息指向版本号，不指向"还有别的候选"。
   现在改成用 `type -ap` 枚举全部候选、逐个探测、取第一个 major 为 2 的；一个都没有时把每个候选的版本和路径都列出来。三条路径都实测过：正常（选中 v2）、只有 v1（列出 `1  /…/golangci-lint` 并退出 1）、完全没有（提示安装）。

   写这段踩了两个 bash 与 just 的交互坑，都记在 justfile 注释里：字符串里的字面换行会**结束 recipe**（just 按缩进读正文），而想用 `$(printf '%s\n' …)` 绕开时，命令替换会**吃掉末尾换行**，最后一行和下一句粘在一起。最终用 bash 数组。

2. **`scripts/jinja_diff.py` 的期望表过期**：`inline_if` 被列在"应当拒绝"里，而 `internal/chat` 在 `6da2e26` 之后已经支持内联条件（Gemma 3 模板需要它）。门槛因此长期出口 1，报的是一个**已经实现**的构造——一个不随功能更新的期望表，会把真实的回归藏在它后面。
   现在 `inline_if` 移入 SUBSET 并扩成五个用例（两个分支、字段条件、与比较/连接的优先级、嵌套），空出的"应拒绝"位置换成文档确实承诺拒绝的短式 `a if cond`。结果：**598 例，588 与 Jinja2 一致，10 例按设计拒绝，exit 0**（此后补齐 `is none`、`is string` 的缺陷与 `-`、`%` 的对照，扩到 712 例、700 一致、2 例按设计发散；再后来 Qwen3 模板带来六个构造，语料随之补到 908 例、896 一致；DeepSeek-R1 与两个模板资产又补了一层，现在是 967 例、954 一致、3 例按设计发散，数字见第十节后的复算清单）。

   这个坑此后又踩了一次，而且是同一条路径的镜像：`namespace()` 在 `2605ec3` 之后已经实现，却仍留在 `UNSUPPORTED` 表里，门槛从那一刻起报的是一个**已经渲染成功**的构造。上一段自己写着"期望表不随功能更新，是让门槛长期报假回归的原因"，而它没有阻止第二次——因为它只说了要更新，没有让"没更新"变得可见。

   真正修掉这一点的是给新构造逐个补上语料条目，并各做一次注入。四种改动当时**全都不让门槛变红**：`<` 改成 `<=`、切片的负起点当成 0、`split` 按首字符切、`namespace` 写回当前帧。原因是旧语料里没有相等边界、负索引、多字符分隔符，也没有 loop 之外的字段赋值。补上这些用例后再注入，四种都被抓住。语料条目是对照的判别力所在，不是例数。

覆盖率与 checkpoint 门禁：71 处 `t.Skip` 分布在 30 个测试文件里（2026-11-29 复算；比上一版的 67/26 多一处，来自 `czversion_test.go`——它在没有 tag 的 checkout 里跳过，理由与 `clistatus_test.go` 相同：发布号相对 tag 才成立）。此前的读数依次是 75/27、76/28、77/29、76/29、
75/28、74/28、73/28、64/24，写下时是 65 和 24。，由 **14** 个环境变量控制——`MODEL`、`QWEN2_MODEL`、`QWEN3_MODEL`、`GEMMA_MODEL`、`GEMMA2_MODEL`、`GEMMA3_MODEL`、`MISTRAL_MODEL`、`MIXTRAL_MODEL`、`MODEL_KQUANT`、`MODEL_Q4_1`、`MODEL_Q5_0`、`MODEL_Q5_1`、`MODEL_IQ4_NL`、`CODER_MODEL`。复算当时本机没有任何 `.gguf`，所以那一轮**所有与真实权重相关的结论都没有被复测**；CI 的 skipped-tests 报告行存在的意义就是这个。

**2026-11-29 补测了这一点。** 本机凑到六个真实 checkpoint（stories15M-q4_0、`hf_to_gguf.py` 转出的
Qwen2 F32、gemma-2-2b、gemma-3-270m-it-Q8_0、同 gemma-2 作 `MODEL_KQUANT`、一份真 Q4_1），六个门禁
设齐后跑 `go test ./...`：**13 个包全部 ok、0 个 FAIL**，其中 `internal/llama` 用了 193 秒。也就是说
那些与真实权重相关的结论现在被复测过了，不是"因为跳过所以看不见"。剩下 9 条顶层 skip 仍然是本机
没有的文件（三个 dump 开关、GEMMA/MISTRAL/MIXTRAL/CODER 四个门禁、
`TestGenerateReferenceInputs`、需要 Qwen3 0.6B 形状的 `QWEN3_MODEL`），它们的状态仍是**未验证**，
不要读成"通过"。

少掉的那一处是 `TestParseScalesLinearlyInTagCount` 里的计时器精度保护：判据从「两个规模的时间比」改成「20000 个标签的绝对预算」之后，零值分支落进比较本身，不再需要单独 `t.Skip`。那次改写的原因见那条测试的注释——比值形式的阈值在共享 runner 上把机器负载报成了回归，两次。

再少一处（76/28，2026-11-28 当轮）：`TestTCPResetStopsGeneration` 的 `MODEL` 门禁换成了 fixture 兜底。它原先的理由是「fixture 生成太快，reset 落不进流的中段」，实测是错的——fixture 上 reset 落在两个 SSE 块之后、40 个预算里还剩 38 个没生成，注入 `Cancel: nil` 后八次跑八次失败（31 到 35 个 token 越过 reset）。门禁只让这条性质在没 checkpoint 的机器上一次都没被检查过。连带把预算从 200 收到 40：fixture 的窗口是 64 个位置、prompt 占 20，200 预算下注入后只跑到 35 到 41 个，而判据是 `budget/4 = 50`，窗口永远够不到那个数，于是那条测试无论取消接得对不对都会绿。

“本机没有 `.gguf`”是复算当时的环境，不是永久事实：后来本机装上了 checkpoint，本文后面那些与真实权重相关的结论就是在有文件的情况下重测的。

这一处从 74/29 降到 73/28，是因为 `TestEveryRecipeHasASummary`（它当时是另一条守卫，后来改写）的 `t.Skipf` 改成了 `t.Fatalf`：它原先在 `just` 缺席时静默跳过，而 CI 的 `test-darwin` job 只装 Go，于是那个守卫在 macOS 上一直跑着却什么也没检查。改成失败后 `test-darwin` 补装了 just。**这是本轮唯一一个"守卫自己失效"的例子，也是最难从外部发现的一类。**
`ORBIX_REFERENCE_DIR` 与 `ORBIX_PREDUMP`、`ORBIX_QUANTDUMP`、`ORBIX_ROPEDUMP` 不算在这 14 个里：它们
不是 checkpoint 门禁，而是让跨实现对照脚本拿到输入或 Go 侧输出的开关，没有它们时那几个测试自己跳过。

这一句原先写「11 个」，列出的名单也少了 `MODEL_Q4_1`、`MODEL_Q5_0`、`MODEL_Q5_1`、`MODEL_IQ4_NL`。
四个都读不到 `os.Getenv("...")` 的字面量——它们是 `internal/quant/formats_real_test.go` 那张表的行，
由 `os.Getenv(g.env)` 间接读取——所以只 grep `Getenv` 会漏掉，而 `docs/models.md` 的对照表一直是对的
（它由 `TestModelsDocGateTableMatchesTheCode` 双向校验）。**同一份事实写在两份文件里，只有一份有守卫，
另一份就烂了。** 这份文档里这两个数当时确实没有守卫，也是在那一节上第二次出错——后来补上了：
`TestArchitectureReviewStatesTheSkipCounts` 按同一套口径（`_test.go` 里的 `t.Skip`/`t.Skipf`/`t.SkipNow`
调用，注释先剥掉）重数一遍，读不出那句话时先报「这条测试读不出那个数了」而不是比数字。

**后续（2026-11 同日）：上面「本机没有任何 `.gguf`」是那一轮的事实，不是当前状态。** 本机有
Hugging Face checkpoint 目录，用仓库自己的转换器就能造出 GGUF，于是真实权重这条路不再依赖下载：

`/models/Qwen2.5-0.5B-Instruct`（`model_type` 为 `qwen2`，494,032,768 个参数，
`tie_word_embeddings: true`，所以安全张量里没有 `lm_head.weight`）。

```bash
uv run --offline --with numpy python3 scripts/hf_to_gguf.py \
  /models/Qwen2.5-0.5B-Instruct /tmp/orbixreal/qwen2-f32.gguf
# loaded 290 tensors / wrote 290 mapped tensors / vocab 151665 / 1979340608 bytes
```

`QWEN2_MODEL` 指向它之后，与真实权重相关的结论**这一轮全部复测过**，每条都有输出：

| 检查           | 命令                                                                                  | 结果                                                           |
| -------------- | ------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| 端到端生成     | `orbix run --model … "The capital of France is"`                                      | `Paris. It is the largest city in Europe…`                     |
| 服务端 chat    | `curl` 打 `/v1/chat/completions`                                                      | `content: "Paris"`，`finish_reason: stop`，`prompt_tokens: 44` |
| 模板是真的在用 | `serve` 启动横幅                                                                      | `chat: model template`                                         |
| 独立解析器对照 | `MODEL=… just xcheck`                                                                 | `290 tensors compared; all agree on type, shape and SHA-256`   |
| numpy 参考     | `QWEN2_MODEL=… go test ./internal/llama/ -run TestMatchesNumPyReferenceOnRealWeights` | `qwen2` PASS，3 层 residual 全一致                             |
| 架构门禁       | `QWEN2_MODEL=… go test ./internal/llama/ -run Qwen2`                                  | 6 个 PASS（bias、NeoX rope、prefill 对齐等）                   |
| 真实模板对照   | `uv run --with jinja2 --with gguf python3 scripts/jinja_diff.py --template-file …`    | `18 cases compared, 18 agree with Jinja2`                      |
| 竞态混合负载   | `MODEL=… just stress`                                                                 | `ok -- no races, no 5xx, active returned to 0, 3 cancelled`    |

两条数字值得单独记，因为它们以前只有推断：

- **`orbix run --stats` 报 `params: 494032768`**，与 safetensors 头里逐张量求和的参数数一致。
  转换器写 F32，290 个张量全部 F32，`model inspect` 报 `1.84 GiB`，峰值 RSS 实测 2,787,124 kB
  （约 2.66 GiB）——即 `docs/configuration.md` 说的「常驻内存跟参数走，不跟文件大小走」在真实
  checkpoint 上成立，且扩张比 1.4x 是因为这份文件本来就是 F32。
- **转换出的词表是 151665 个 piece，而 `config.json` 声明 `vocab_size: 151936`。** 差 271 个来自
  `tokenizer.json` 的 `added_tokens`：最大 id 151664，中间没被定义的位置由转换器补成
  `<unused{i}>`。生成的 token 落进这些洞里的概率极低，但 `logits` 的宽度是 151936 而不是词表长度，
  所以两者不是同一个数——`model inspect` 与 `run --stats` 都报 151936，读的人容易以为词表就是那么长。

竞态那一条要看清它证明了什么：`just stress` 的 3 次 cancel 来自排队中被挂断的客户端，判据是
日志无 `DATA RACE`、无 5xx、`orbix_requests_active` 归零，脚本另外要求取消数非零，否则报失败而
不是 ok。这台机器 `load average` 在 10–47 之间波动（128 核，`nproc`），所以**这一轮没有做任何
计时类结论**；18.5 tok/s 是单次观测，不作为性能结论引用。

## 八之二、一次系统性审计的方法与结果

2026-11 的一次会话按下面这套顺序把仓库过了一遍，从第 62 轮到第 157 轮，约 96 轮。记在这里
是因为**方法本身可以重复**，而结论会变。

### 方法

每一轮只做一件事，并且必须留下证据：改代码的要注入验证，改文档的要跑文档自己写的复算命令，
改配方的要在一个干净 clone 里跑一遍。判据一律是命令输出，不是读代码得出的推断。

找缺口的入口按收益排序：

| 顺序 | 入口                                              | 为什么排在这里                           |
| ---- | ------------------------------------------------- | ---------------------------------------- |
| 1    | 每行覆盖率剖面 → 未覆盖分支                       | 直接给候选，且能区分「没测」与「不可达」 |
| 2    | 注入一个能编译的变异，看测试变不变红              | 唯一能证明断言有判别力的办法             |
| 3    | `grep` 测试集里的 `err == nil` 却不看消息的调用点 | 一次能出几十个候选，人工筛有价值的       |
| 4    | 干净 clone 里跑每一条 just 配方                   | 只有在没有缓存与产物的机器上才会暴露     |
| 5    | 文档里的数字与代码对照                            | 快照没有守卫，只能靠人复算               |

### 结果

这个表记的是**当轮发现了什么**，不是"还剩什么没修"。下面每一行的代表项都在当轮修掉了，提交见
本节末的清单；读的时候不要把"十余处"当成待办。

| 类别           | 数量     | 代表                                                                      |
| -------------- | -------- | ------------------------------------------------------------------------- |
| 真实缺陷       | 2        | `RenderChatPrompt` 写出非法 UTF-8；`docs/usage.md` 的 Docker 示例缺子命令 |
| 测试缺口       | 十余处   | `key_length` 边界、softcap 守卫、模板拒绝的 15 条消息、前缀索引的替换路径 |
| 注释与文档纠错 | 十余处   | 「三个调用方」实际四个；`-workers` 的 tok/s 无法复现；覆盖率快照整体过期  |
| 配方缺陷       | 2        | `xcheck-fixture` 缺二进制守卫；`commits` 空范围报 tool 失败               |
| 确认「不该改」 | 十余处   | 不可达的错误臂、靠调度竞争才走到的分支、跨包覆盖率假象                    |

代表项的修复提交，可以逐个核对：

| 发现                                                     | 提交      | 判据                                                       |
| -------------------------------------------------------- | --------- | ---------------------------------------------------------- |
| `RenderChatPrompt` 把非法 role 的原始字节写进 transcript | `8bc75d1` | 那个分支过 `strings.ToValidUTF8`；两条新用例回退修复即变红 |
| `docs/usage.md` 的 docker 示例缺 `orbix` 子命令          | `49daa69` | 示例现在写 `orbix serve --model /models/…`                 |
| `attention.key_length` 与 `value_length` 的边界          | `70889f7` | 三个用例，每个断言消息里的数字而不只是键名                 |
| 两个 softcap 的守卫                                      | `49310e6` | 三个用例；NaN 那条单独有效，去掉 `IsNaN` 分支只它变红      |
| 模板拒绝消息                                             | `638b906` | 用例各带一句必须出现的话，塌成 "syntax error" 会红         |
| `PrefixIndex.Remember` 的替换路径                        | `4cb9999` | 断言被替换的块回到调用方那一个引用，不泄漏                 |
| `xcheck-fixture` 缺二进制守卫                            | `2a80781` | 配方里 `test -x {{BIN}}`，缺二进制时说实话而不是抛 Python  |
| `commits` 空范围报 tool 失败                             | `d4af9b6` | 空范围打印原因并 exit 0，不再从 cz 的退出码里猜            |

这四类里"十余处"是当轮计数的总量，没有逐条列成表，也没有守卫——它描述的是那次会话做了多少，
不是仓库的当前状态，所以不要拿它跟任何一次 `go test` 的输出对照。

上表第二个"判据"列也一样：它写的是那条修复当时证明了什么，不是今天的用例数。举例，
模板拒绝表当时是 15 条，现在是 13——`selectattr` 后来实现了（Mistral 模板要用），那条
"应当拒绝"的用例也就跟着删了。`{{ x | selectattr('role') }}` 现在渲染而不是报错，这正是
一张会随功能更新的期望表该有的行为；把它当成"用例数必须永远是 15"的断言就会读错。

### 三条判据

1. **注入之后先 `go build`，再跑测试。** 编译失败时 `go test` 跑的是上一次的二进制，报的是旧结果。
2. **注入后先确认测试真的跑了。** 本会话有三次 `-run` 模式匹配不到任何测试，零失败被误读成通过；
   另有两次为空输出其实是编译错误。跑一次未改动的代码，确认输出里有 `=== RUN`。
3. **覆盖率数字和人写的断言都要有判别力。** 前者不升说明没测到；后者要能抓住一个具体的变异。
   一条「用错误理由通过」的测试比没有更糟。

### 边界

- 覆盖率快照**不设守卫**，因为它每次都变，守卫会在无关提交上变红然后被习惯性跳过。代价是没人跑
  那条命令它就过期——本次会话正是被自己的测试推高了十个百分点而无人发现。
- 计时类结论只在机器空闲时做。这台机器 128 核，`load average` 在 10–47 之间波动，跨条件比较
  没有意义。
- 有些分支**测不了也不该测**：`engine.emit` 的 `abandonGrace` 臂、`server` 的 fan-in cancel 臂、
  `quant` 里 `os.Open` 与 `Stat` 的失败臂。理由写进各自的注释，不写测试。

## 九、结论与建议的下一步

**本轮已做**（三项小时级的，全部有实测验证）：

1. ~~**删 `PrefixIndex.Key`**~~ — 已删，`Remember` 的注释改成描述真实契约，`internal/llama` 里再无 0% 的函数。
2. ~~**修 `jinja_diff.py` 的期望表**~~ — 已修，门槛从 exit 1 回到 exit 0（598 例 → 712 例 → 908 例 → 967 例；此后再长，当前值见「复算清单」的实跑记录）。顺带把内联条件补成五个用例，并明确写进注释：期望表不随功能更新，是让门槛长期报假回归的原因。**这条修正自己又复发了一次**：`namespace()` 实现了但没从 `UNSUPPORTED` 移出，门槛在 `2605ec3` 之后一直是红的而无人发现。第二次的教训与第一次不同——文档里写着"要更新期望表"没有用，有用的是每个新构造都配一条语料、每一条都做一次注入验证，以及把它接进 CI。
3. ~~**修 `just lint` 的候选解析**~~ — 已修，`just check` 在这台机器上首次全绿。

**其余建议项**（半天级，有测试面扩张）：

4. ~~**把 `run` 迁到 engine**~~ — **已作废**，理由见第三节的更正：单 token 路径是 numpy 参考与两条批量路径的对齐基准，删它等于抽掉三层验证。替代方向是"标量参考 + 批量实现"的合并，见下。
5. ~~**合一个 `cmd/orbix` 的装配函数**（`openModel`/`planCache`）~~ — 已做，见 4.4。
6. ~~**在 `engine` 边界上翻译 `ErrPoolExhausted`**~~ — 已做，见下。

**本轮做掉的第 6 项，连同它的代价一起记下来。**

`engine` 现在有一个 `ErrPoolExhausted` 哨兵，`poolAwareErr` 在 prefill 与 decode 两处把存储层的错误翻译成
`poolExhaustedError`：它 `Unwrap() []error` 成 `{engine 哨兵, 原始原因}`，所以 `errors.Is` 对两者都成立，
而 `Error()` 直接返回原始原因的文本——客户端看到的仍是 `llama: block pool exhausted (4 blocks of 4 positions)`，
块数与块大小都在。`internal/server` 的两处判断和 `cmd/orbix` 的两处判断都改到 engine 哨兵上。

两个必须说清的限制：

- **`server` 已经不再导入 `llama`。** 这一段原先写的是它还用
  `Greedy`、`Temperature`、`Biased`、`Sampler`、`TokenBias`、`TokenLogprobs`、`Alternative` 七个符号，
  所以只能消除"用存储层错误做调度判断"而不能消除整个 import 边。那些类型后来搬进了
  `internal/engine`，`llama` 的实现以结构化方式满足它们，所以这条边如今不存在——
  `grep -rn "internal/llama" internal/server/*.go | grep -v _test` 只找到一行注释。
  `internal/server/imports_test.go` 把这件事钉成了会失败的测试。

- **这处改动无法被测试区分，我没有假装它可以。** 注入验证的结果是：把 `chat.go` 的判断改回
  `llama.ErrPoolExhausted`，`TestExplainChatError` 仍然通过——因为在真实错误上两条链都成立，
  `errors.Is` 两种写法都是 true。这是**行为等价的接口收窄**，价值在于依赖方向而不是输出。
  新加的 `TestPoolExhaustionIsRecognisableWithoutTheCachePackage` 能区分三件事，都做过注入验证：

    - `Unwrap()` 只返回原因、不返回 engine 哨兵 → 红（"a caller would have to import
      internal/llama to recognise the cause"）；
    - 错误文本被改成 engine 哨兵的措辞（`"engine: block pool exhausted: llama: ..."`）→ 红。
      这一条最重要：它锁住的正是**我第一版写错的那个形态**——用 `fmt.Errorf("%w: %v", ...)` 包装，
      `errors.Is` 两条链都成立，但客户端看到的句子多了一层前缀。上一轮的断言只查 `errors.Is`，
      对文本完全无感；
    - 把判断改回 `llama.ErrPoolExhausted` → **不红**，因为真实错误上两条链都成立。这一条无从
      测试，也不该假装能测。

第 5 项也已做完。三项重构（`9831e01`、`d67b949`、`da9ec9d`）覆盖了本节原本列的 5 与 6，以及第三节"三份实现"里逐字重复的四分之三。

**没做的，以及为什么。**

- `attention` 的三份没有合并，`feedForward` 的单 token 版也没有并入批量实现。前者的差别是驱动方式（写一个 cache 并行 / 读各自 cache 串行 / 只重算 query），后者是参考实现必须保持独立。`feedForward` 的两个批量版**已合并**，见第三节。
- `run` 仍走 `llama.Model` + contiguous cache，没有迁到 engine。这不是被排除，而是**待定**：迁过去会改变它测的东西（它现在直接测 `llama` 的生成路径），也可能改变 `--stats` 里那几个数字的含义。要做的话应当先明确它到底该测什么。
- ~~`internal/server` 仍导入 `internal/llama`~~ — **已切掉**（`5619da2`）。`Sampler`、`Alternative`、`TokenBias` 现在声明在 `internal/engine`；`llama` 的实现结构化地满足 `Sampler`，所以没有牺牲能力。三个构造函数（`NewBiased`/`Greedy`/`NewTemperature`/`TokenLogprob`）转调 `llama`，没有重新实现——第一版我给 `Biased` 写了个拷贝 logits 的版本，那会改变一个原实现用整段注释解释过的每 token 成本。
  这条边现在由 `internal/server/imports_test.go` 强制：它解析包内每个 `.go` 文件（含测试），命中 `internal/llama` 就失败并给出原因。用 grep 不行——那个包里有好几处注释引用 `llama.cpp` 作为 FIM 与模板分词的对拍参考，那些应当留下。

## 十、函数级失控：本轮按当下代码做的分解

第九节的三项是小时的清理，第三节到第七节是结构问题。这件事两者都不是，却是最影响阅读的：
**22 个函数在 100 行以上**（2026-11-30 复算；本轮拆分前是 18，详见本节末尾的清单；
用 AST 按 `FuncDecl` 的起止行数，不用括号计数——注释里的花括号会把
统计骗成几千行；798 个函数）。本轮按当下代码逐个处理，每改一个都核对错误字符串
与字段赋值是否逐字保留。

| 函数                      | 之前 | 之后 | 拿出来的部分                                                                        |
| ------------------------- | ---- | ---- | ----------------------------------------------------------------------------------- |
| `llama.LoadConfig`        | 315  | 45   | 六个阶段方法 + `configParser`（`get` 一个必填正整数读取器）                         |
| `server.generate`         | 282  | 208  | `resolvePrompt`（预算校验、按端点编码、窗口检查）                                   |
| `cli.cmdBench`            | 279  | 246  | `validateBenchFlags`（拆分时 59 行，2026-11-29 是 69 行；9 条错误串逐字一致）       |
| `cli.cmdServe`            | 307  | 273  | `validateServeFlags`（97 行，9 条错误串逐字一致）                                   |
| `server.blockingResponse` | 201  | 141  | `choiceObject`（拆分时 68 行，2026-11-29 是 96 行；两种 schema / echo / stop 截断） |
| `server.streamResponse`   | 168  | 96   | `eventWriter`（帧头、对象名、usage 标记、编码、flush）                              |

`cmdServe` 与 `cmdBench` 仍在 200 行以上：剩下的部分是"装配 + 运行"，是一条连续流程，再切只会
把一步拆成两半而不减少读者要在脑中持有的东西。

**现存 22 个 >=100 行函数**（`go run ./scripts/count.go -long` 实测，798 个函数）：`chat.evalExpr`
316、`cli.cmdServe` 273、`tokenize.preFamilyOf` 277、`cli.cmdBench` 246、`server.streamOneChoice`
333、`server.generate` 208、`cli.runTo` 182、`tokenize.loadPreTokenization` 157、`server.blockingResponse`
141、`cli.chatSession` 135、`llama.attentionBatch` 127、`tokenize.splitKimiK2` 123、`engine.Submit`
127、`server.handleChat` 122、`gguftest.kvs` 123、`server.resolvePrompt` 108、`gguf.Read` 107、
`chat.lex` 103、`chat.parseCompare` 105、
`chat.evalStringMethod` 112、`chat.evalFilter` 118、`chat.collectReads` 102。

**这份清单按总行数排，会误导一部分判断。** 2026-11-29 量了一次注释占比：`streamOneChoice` 的
333 里 **169 行是注释、164 行是代码**，注释密度 51%——它排第一，但按代码行它和 `evalExpr`
（251 行代码 / 316 总行）不在一个量级。前十名按代码行重排后顺序变了不少：

```text
代码行 / 总行   函数
  164 /  333   streamOneChoice      ← 注释占一半，拆分只会把论证搬到另一个文件
  251 /  316   evalExpr             ← 按代码行它是最大的那个
  141 /  277   preFamilyOf
  116 /  208   generate
  106 /  157   loadPreTokenization
```

这条不是给 `streamOneChoice` 辩护。"333 行"确实是阅读负担，但负担的性质是**要读完 169 行论证
才能安全改这 164 行代码**，不是"代码太长"。两者的处理方式不同：前者要么把论证压成文档里的指针，
要么承认这段逻辑本来就该有人完整读一遍；后者才靠抽函数。上一轮试过用 `tokenLedger` 重构掉这套
状态，差分探测给出旧代码 6 处不一致、新代码 10 处，那次正是把"读起来乱"当成了"结构该换"。

判据：排名表要写清它按什么排。按总行数排出来的第一名，可能只是一个被注释密集保护的短函数。

全仓非测试代码的注释占比是 `internal/` **42%**、`cmd/` **37%**（25055 行非空里 10405 行注释），
所以"长"这个判断必须写清口径。**复算时有两种做法，结论差很多，而这不是阈值之争，是量法之争：**

- **剥掉注释与字符串后数括号**（本节的数字来自这个）：`streamOneChoice` 是 333 行里 164 行代码。
- **用 AST 的 `FuncDecl` 起止行减去空行**：同一函数是 278/333，因为 `fd.Body.List` 的语句区间
  **包含夹在语句之间的注释行**。照这个量法，代码行几乎等于总行数，这一节整段论证会消失。

2026-11-29 先用了第二种，写下一版"22 个按总行数 / 11 个按代码行"的对比，随后发现它是错的：
同一个口径下用括号计数漏掉了 `chat.lex`（字符串里的花括号），于是连 `>=100` 的成员集都算错了。
用 `count.go` 的 AST 逐个函数核对之后，`>=100 行` 的数字回到 **23**（797 个函数，比 `count.go`
的 792 多 5 个是因为扫描根不同），而"代码行"这个口径只有剥注释才成立。

判据：**同一个数字换一种量法会变，而两种量法都说得通时，要写下用的是哪一种。**
一个函数进了这张表，第一件该看的是它的注释占比，而不是它的排名——注释多说明这段代码有前因后果
要交代（往往是踩过的缺陷），那和"代码太长该拆"是两个问题。

这一份上一版写的是「十九个」，逐项复算后变的不只是总数：

- `chat.parseCompare`（100）是本轮新进入的一项，而且正好卡在线上——多一行就出、少一行就进。
  它变长是 `is not defined` 的代价：否定形式要在比较运算符的分派里多一个分支。这条最该
  提醒的是**「>=100 行」这个阈值有多随意**：一个 100 行的函数和一个 99 行的函数在阅读负担
  上没有区别，而这份清单会对前者计数、对后者视而不见。它的价值在于趋势和命名，不在于数字。
- `chat.parsePostfix` 上一版新进入清单（113 行）。它后来被拆成 `parsePostfix` 与
  `parseBracket`——加 `[a:b:c]` 都要落在这里，两个函数各管一段比一个函数管三种形式清楚——
  于是它降回 100 行以下、离开清单，而 `chat.evalExpr` 从 310 涨到 316。**这条值得留着**：它是
  这份清单最常见的一次真实变化，加一个语法形态会长在一个函数上，拆开就消失。
- `chat.evalExpr` 从 271 涨到 310，`cli.cmdServe` 从 261 涨到 279（本轮提取 `chatFormatNote` 后回落到 275），`server.generate` 从 192
  涨到 199，`cli.runTo` 从 165 涨到 177，`server.blockingResponse` 从 131 涨到 141；其余几项
  未变。函数总数从 751 涨到 759。
- 上一版漏过 `server.handleChat`（122 行），它和表里列出的 `engine.Submit` 一样长；
- `cli.cmdRun` 已改名为 `cli.runTo`（`cmdRun` 现在只是把 `os.Stdout` 传进去的一行）。它一度是
  174 行，因为流式输出直接写在函数体里；把那段移到 `generateStreaming` 之后是 165，仍比改写前的
  147 长，多出来的是新增的窗口预算提示与写入错误检查；
- `cli.validateServeFlags` 是新进入清单的一项，101 行。

`validateServeFlags` 进入清单是这套拆分的必然结果：从 `cmdServe` 切出来的部分自己也长到了
一百行。这不说明拆分做错了，但说明「>=100 行」是个会自我复发的阈值，对它的计数要当作体检
指标而不是任务清单。

这份清单原先写的是"十二个"，因为生成它的脚本只打印前 12 行（`if i >= 12 { break }`），
而总数行写的是真实值 17。两个数字都在同一份输出里，被截断的那个进到了文档。补上的五个是
`Submit`、`kvs`、`resolvePrompt`、`Read`、`lex`。

复算用 `go run ./scripts/count.go -long`：计数行和列表来自同一个切片，不会再各说各话。

**而且现在有守卫了。** `TestArchitectureReviewLongFunctionCountsMatchTheCode` 跑同一条命令，把这份
文档里的两组数字（本节开头的「N 个函数在 100 行以上 / M 个函数」和清单上方的「现存 N 个 / M 个函数」）
以及整份名单逐项对上。这条测试存在的原因是这份清单已经悄悄过期两次，而每次都是靠人重新跑一遍才
发现的；文档里写「数字可复算」并不能让数字保持正确，让某个测试去复算才行。

它读文档的数字而不只是比名单，是因为两者会各自错：删掉一个名字而数字不变时，只比数字的守卫看不
出来；数字改了而名字没改时，只比名单的守卫看不出来。所有四种情况都用注入验证过——改左边的数字、
改右边的数字、从名单里删一个、往名单里加一个不在清单里的函数——每种都会红。把 `HEAD` 上那份旧
文档放回去，它同时报出三条：`751 → 759`、`19 → 20`、以及 `parsePostfix` 没被列出。

逐个判断如下，而不是笼统地"改动面大"：

- **`preFamilyOf`（271）是数据不是逻辑。** 34 个 `case`，每个返回一个 `preRule` 字面量，注释是那个
  家族的预分词正则原文。改成 `map[preType]preRule` 同样 271 行，注释还得逐条贴，而且 `(preRule, bool)`
  的 `bool` 正是"这个家族是否已知"的判定，表驱动能保留它——所以改与不改都不改变读者要读的量。
  **行数是数据密度，不是复杂度。**
- **`evalExpr`（310）的骨架是分派。** 20 个 case 里 15 个只有 2–20 行"求子节点再合并"，拆成 20 个
  方法只增加间接层。有独立规则的那一个已经拆出去了（`evalArithmetic`，见下节）。它这一轮又长了
  39 行，全部是 Qwen3 模板要的构造；下一个该从这里拿出去的是字符串方法（`strip` 族与 `split`），
  它们已经有自己的 `evalStringMethod`，而分派那一支仍留在 `evalExpr` 里。
- **`chat.parsePostfix`（原 113，现不在清单里）** 处理 `.field`（含方法调用）、`|filter`（含
  关键字参数）和方括号。加 `[a:b:c]` 时它被拆开：`parseBracket` 用一个扫描器读三种方括号形式
  （索引 / 切片 / 带步长），`parsePostfix` 只负责把后缀串起来。**这是这份清单里唯一一次
  "拆开真的让两个函数都变短"的例子**——因为切开的边界正好是一次后缀的完整解析，而不是把一步
  分成两半。
- **`cmdServe`/`cmdBench`/`cmdRun`/`chatSession`** 剩下的都是连续装配流程，只跑一次、只失败一次。
- **`attentionBatch`（126）** 我在第三节判断过不该合。`LoadWeights` 当时还是 134 行，现在是 78，
  已经不在本表里了。
- **`generate`/`streamOneChoice`/`blockingResponse`/`loadPreTokenization`** 是前几轮拆到一半的产物，
  再拆一层会把一步分成两半而不减少要同时握住的东西。
- **补上的五个**：`engine.Submit`（122）与 `server.resolvePrompt`（108）都是"校验 + 组装"的连续
  流程，每一步的失败要带自己的参数名，拆开会让那个名字离校验两跳远；`gguf.Read`（107）与
  `chat.lex`（103）是各自格式的单一状态机，分段的边界只在函数内成立；`gguftest.kvs`（119）是
  测试夹具的元数据表，和数据一样不可压缩（同 `preFamilyOf`）。

这一轮只处理了"拆开后能给出一个可命名的单元"的那种。

`LoadConfig` 的六段是 `dimensions`、`headGeometry`、`rotation`、`experts`、`window`（含
`localLayers`）、`vocabulary`。`dimensions` 顺手改成了表驱动；把 `block_count` 映射到错误的字段
会让 117 个测试变红，这是那张表能改的前提。（这个数依赖具体映射到哪个字段，原文没记；
2026-11-26 用 `&cfg.Hidden` 重做得到 584 个，`internal/llama` 单包 160 个——量级对得上，
精确值对不上，所以保留原数并注明出处缺失，而不是拿一个新数替掉它。）

### 这一轮最重要的两个发现

**一、有些改动在测试层面不可观测，写测试会得到一条通过但无判别力的用例。**

`generate` 里把预算截到窗口的那一行（`ContextLen - len(promptTokens)`）就是。把它改成
`ContextLen`，响应完全不变——实测两种实现都返回 `completion=253`、`finish_reason="length"`，
因为 `engine.decode` 自己也会在窗口处停。这行代码改变的是 `usage` 报告的数字，不是模型生成的东西。

我先写了断言 `completion_tokens == 253` 的测试，注入之后它**照样通过**，于是把它删了，改成在代码
注释里写清这行为什么存在、以及为什么没有测试。留一条为错的理由通过的测试，比没有测试更糟。

**二、注入验证必须先确认构建成功。**

两次给 `validateBenchFlags` 注入 `if false` 都显示"测试没抓住"，实际上那次编辑让 `ignored`
成了未使用变量，**包根本没编译过**，`go test` 跑的是上一次的测试二进制。改成能编译的
`if !usedBySuite[f.Name] && false` 之后，测试立刻红。

此后每次注入都先 `go build`。这条和 AGENTS.md 里"注意同一段文本可能出现在多处"是同一类错误：
验证手段本身失效时报出的"通过"没有意义。

### 第二轮：五个函数，以及"数量没降"这个结果

（下表是那一轮拆完时的尺寸，不是现在的。`streamOneChoice` 拆完是 157，后来长回 205，2026-11-29
是 **333**——本节开头那份现存清单里记的就是 333，两处以它为准。`chatSession` 仍是 135，`cmdRun`
已降到线下。留原始数字是为了让"只少了 4 行"这句话可信，不是为了报当前尺寸。）

| 函数                     | 之前 | 之后 | 拿出来的部分                                          |
| ------------------------ | ---- | ---- | ----------------------------------------------------- |
| `server.streamOneChoice` | 161  | 157  | `stopGate`（与上游对齐的文本保持状态机）              |
| `cli.chatSession`        | 178  | 135  | `openChatSession`（51 行，开模型、定容量、打 banner） |
| `cli.cmdRun`             | 175  | 147  | `validateRunFlags`（41 行，12 条错误串逐字一致）      |

**`streamOneChoice` 只少了 4 行，而且 >=100 行的函数总数仍是 18。** 这两个数字都对，原因是新增的
小函数（`stopGate` 的 `push`/`flush`、`openChatSession`、`validateRunFlags`）本身不短，而 `chatSession`
与 `cmdRun` 仍在一百行以上。把一行数当成进度指标是错的：这一轮的收益是**`stopGate` 第一次让流式路径里
的一段逻辑可以脱离引擎测试**，不是行数。

`stopGate` 五个测试覆盖：部分匹配被扣留、普通文本不延迟、无匹配时尾部最终释放、匹配后丢弃停止串及其后、
空停止列表立即释放。注入验证：去掉扣留逻辑红三个，去掉 `sent` 推进红一个。

第三个注入找出了一处死代码：`flush` 里 `if g.sent >= len(g.seen) { return "" }` 拿掉后行为不变，
因为真正保证幂等的是 `g.sent = len(g.seen)`。guard 已删，注释写明哪一行才是性质所在。

### 第三轮：`tokenize.New` 与"总数仍是 18"

| 函数           | 之前 | 之后 | 拿出来的部分                                        |
| -------------- | ---- | ---- | --------------------------------------------------- |
| `tokenize.New` | 274  | 31   | `loadTokenMetadata`(98)、`loadPreTokenization`(157) |

切分点是文件本身换命名空间的地方：前半段读 `tokenizer.ggml.*` 里关于单个 token 的事实（字符串、分数、
类型、特殊 id、字节级探测），后半段读文本怎么切块（pre-tokenizer 家族、merges、前缀空格）。

预分词器那个 `switch` 没有拆：它是查表，注释记录了每个名字属于 llama.cpp 的哪个分组、以及某个别名
为什么是精确的，拆开会让这些理由与它们解释的分支分离。

**这一轮又把函数总数从 18 保持在 18。** 三拆分后 `New` 少了 243 行，但两个新函数一个 98、一个 157，
前者没超线、后者超了。三轮下来的净结果是 21 → 18。这个指标对"拆成两个中等函数"这类改动不敏感，
它只对"拆成一个短函数加几个短函数"敏感。

### 一次真实的破坏，以及为什么测试没发现

`tokens` → `t.tokens` 的正则替换**也打到了两条错误消息**：

```text
tokenize: %d scores for %d t.tokens
tokenize: %d token types for %d t.tokens
```

`just check` 全绿，`internal/tokenize` 全部测试通过。原因是那两条的测试只断言了数字：

```go
for _, want := range []string{"1", "3"} {
    if !strings.Contains(err.Error(), want) { ... }
}
```

数字对，句子错，断言成立。这正是 AGENTS.md 那条"断言消息里的数据，不要断言模板文字"的镜像：
断言了数据，模板文字就可以被自由改坏。

处理方式是把两条消息整体比较（`err.Error() != "tokenize: 1 scores for 3 tokens"`），然后把同样的
损坏注入回去确认会红——它红了，报的正是 `error = "tokenize: 1 scores for 3 t.tokens"`。

这个破坏不来自重构的逻辑，来自重构的**手法**。批量文本替换在移动代码时会连字符串一起改，而字符串
里恰好有同名标识符。

### 第四轮：`evalExpr` 里唯一有独立规则的那个 case

`evalExpr` 的 20 个 case 里，19 个是"求子节点再合并"，唯一的例外是 `arithExpr`：43 行，包含减法的
溢出检查、模零拒绝、负数模拒绝，每条都带实测注释。它现在是一个独立函数 `evalArithmetic(op, left,
right)`，`evalExpr` 从 275 行降到 242。

判断依据不是行数而是**有没有自己的规则**。`indexExpr` 的"括号按操作数分两种含义"也有规则，但它与
两次递归求值耦合在一起，提取后剩 10 行；`sliceExpr` 的越界钳制只有 8 行且已有测试。这两个没动，
`arithExpr` 动了，因为它的规则有 43 行且几乎没测过——整个包里只有一条 `{{ 1 % 0 }}`。

补的六个测试覆盖了注释记录但无测试的两个真实缺陷：

- `MinInt64 - 1` 曾渲染成 `9223372036854775807`，`MaxInt64 - (-1)` 反向回绕。两个方向都断言，
  外加边界本身（`MaxInt64 - 0` 必须仍然通过），因为一端写了守卫通常漏另一端。
- 取模的负操作数被拒绝而不是计算，因为 Go 的截断除法与 Jinja 的地板除法在这些操作数上结论不同。
  三种符号组合都覆盖。

注入验证：关掉溢出比较红两个测试，关掉负数检查按名字红掉 divisor 那条。

### 第五轮：`LoadWeights` 终于降到线下，以及一个测不到的注释

`LoadWeights` 134 行里塞着三件互不相关的事：读 rope 频率张量、推导张量名清单、逐层装配。名清单先拆
（`tensorNames`，33 行），rope 张量后拆（`loadRopeFreqs`，23 行），**134 → 78**，四轮以来第一次让
"≥100 行"的总数从 18 掉到 17。

规模不是这轮的重点。重点是 `tensorNames` 此前**一个测试都没有**：所有现有测试都通过 `NewWithOptions`
加载真实文件，而名字清单是 `LoadConfig` 与文件之间的契约——它决定了"缺张量"是被命名报错还是在第一次
前向时空指针崩溃。现在五个测试直接覆盖它：四个可选组各自增减对应的张量、专家分支是**替换**稠密 FFN
而不是追加、没有重名、数量随层数线性增长、每个层内张量都是 `blk.<n>.<name>` 形状。

其中"没有重名"那条是永远不会自己报错的缺陷：重复的名字会让加载器把同一个张量读两遍、第二次覆盖第一次，
唯一的症状是内存占用看起来不对。

顺带补上 `rope_freqs` 的**零值**检查。它有注释和实测记录（`freqs {1, 0}` 时 `cos[pos=1][1]` 是 NaN），
兄弟分支（读取、长度、NaN）各有子测试，唯独这条没有。它是 `checkFinite` 覆盖不到的那类：零是有限值。
关掉检查后测试红，报的正是注释警告的那句话。

四个注入全部先 build 再跑，全部命中。

### 第六轮：把"零引用"当作待查清单，而不是结论

前一节记录过用扫描器找死导出符号，25 个结果零个可删。这一轮用同样的方法查 `preRule` 的规则
字段：统计每个字段在 `pre_test.go` 里的字面引用，写这一节时 40 个字段里 **12 个为 0**。
（2026-11-26 复测：字段是 **37** 个，字面零引用的是 **27** 个。两个数都变大了——字段随
新家族增长，而"补测试"并没有像这一节结论暗示的那样做，所以零引用面反而扩大。下面的结论
不受影响，它靠的是注入，不是引用计数。）

逐个注入验证（把 `field: true` 改成 `field: false`，先 build 再跑）：

| 字段                                                   | 设置点 | 变红测试数 |
| ------------------------------------------------------ | ------ | ---------- |
| `newlineChunk`                                         | 19     | 14         |
| `contractionSuffix`                                    | 4      | 5          |
| `deepseekLLM`                                          | 1      | 4          |
| `digitsFromRight`                                      | 3      | 4          |
| `cjk`                                                  | 3      | 1          |
| `kimiK2`、`asian`、`leadingNewlinePass`、`newlineRuns` | 各 1   | 各 1       |

**12 个里 11 个被测试守着**——静态扫描是误报，因为字段通过 family 测试间接覆盖，测试里不会出现
字段名本身。这条和上一节的结论一致：扫描器给待查清单，不给结论。

剩下两个 `digitsRightBoundary` / `digitsRightDecimal` 是唯一真的例外，而原因在 history 里：
`git log -S` 显示它们为 tiny_aya 引入，又被 `85e9e22` 删掉——那次提交把这个家族拆成它两个表达式
本来的两趟，字段却留了下来。**从此没有任何 family 设过它们，也没有任何测试构造过。**

所以两个调用点的实参恒为 `(false, false)`。现在字面上就是这样：`splitDigitsFromRight(text, false,
false)`。分支保留（注释里有实测："123a" 在尾部 `\b` 下是一个 chunk），但文档不再假装它们活着。

覆盖率确认了"死"而不是"没测"：`splitDigitsFromRight` 83.7%，未覆盖的正是那三个实参门后的三行。

**后续进展（2026-11-26 复测）：那两个字段 `digitsRightBoundary`、`digitsRightDecimal` 已经从
`preRule` 里删掉了；字面零引用的字段从当时的 12 个升到 27 个。`splitDigitsFromRight` 的两个
bool 参数仍在，两处调用仍是 `(text, false, false)`，那三行依然不可达——但这一次是**有意保留的**，
不是漏删：函数的文档注释写明理由（分支带着 "123a" 整体成块、`\p{N}` 而非 `\d` 的字符不切断
gap 这些实测），并说下一个带 `\b` 的家族会用到它们。

我按上一版这句话去删过参数，删完 build 通过、测试也过，然后读到那段注释才发现删的是别人写清楚
理由的代码，已全部还原。**"可删"和"该删"是两件事，而判断前者可以靠编译器，判断后者只能靠读
写下来的理由。**

### 顺带补的一个有注释无测试的函数

查"哪些 family 测试最薄"时发现 `preWhitespace`：34 个家族里，16 个有从 llama.cpp 表达式生成的
参考用例，其余有手写表，唯独它以 `preRule{whitespaceOnly: true}` 一行交给 `splitWhitespaceRuns`，
而那个函数的注释记着一个真实缺陷（丢掉分隔符把 `"a  b"` 变成 `["a","b"]`），**零测试**。

补两条，各查一件事：分块形状（连续空格是一个 chunk、tab 与空格同属一类），以及把所有 chunk 拼回去
必须等于输入。第二个不是冗余——注入"丢弃分隔符"让第一条红三个用例而第二条全绿（拼起来仍然对，只是
切在错的位置）；注入"丢弃尾部"让两条都红。

### 第七轮：`attentionBatch` 的核心正确性已经锁住了

上一轮说要去查 `attentionBatch`（133 行）——那是我列出的最后一个"有大段逻辑但没系统验证"的函数。
查完的结论是：**它的两个核心保证已经被 10 和 23 个测试锁住，不需要额外补测。**

**每个位置用自己的 rope 表项。** 把 `pos := startPos + i` 改成 `pos := startPos`（每行都用第一个
位置），**10 个测试变红**，首个是 `TestBatchMatchesSequentialTokens`——那个逐 token 对拍的测试。原因
是参考实现（单 token 前向）也是按位置调 `rope.apply`，批量版用错位置，两边就不等了。

**因果 mask。** mask 的强制点在 `m2 := pos + 1`：每行只向 cache 请求到自己位置为止的 span，所以一行
看不到后面的位置。把它改成 `m2 := pos + 1 + n`，**23 个测试变红**。

这两个数字说明一件事：`TestBatchMatchesSequential` 这类对拍测试**不是只查数值近似**，它锁住的是整条
路径的结构性质。这也是为什么第三节那个"不要删单 token 参考实现"的判断是对的——它是对拍的另一端。

真正缺的只有并发缓冲的算术，本轮补上了：

| 提取           | 行数     | 新测试                | 注入命中                                                          |
| -------------- | -------- | --------------------- | ----------------------------------------------------------------- |
| `scoreBuffers` | 分配逻辑 | 4 个（含 6 个子用例） | 去掉 `min` → 3 个用例红；固定宽度 → 报出宽度；共用切片 → 报出别名 |

`scoreBuffers` 的注释记着真实缺陷：`Parallel` 把 n 个位置分给 `min(workers, n)` 个 goroutine，
所以高于这个数的缓冲没有任何人索引——"a deliberately large --workers on a long-context model
reserved gigabytes of score buffers per layer and made a single request tens of times slower"。
请求仍然正确，只是慢，所以它在输出里看不出来。

其中"切片互不别名"那条是计数型测试会漏的：每个条目都指向第一个，长度对、并发错，race detector
会报而错误结果可能不报。

### 第八轮：文档里有一条错的，而且它说了谎的方式很具体

上一轮把依赖方向变成了门禁。这一轮先用同一个方法查另一条只写在散文里的承诺——"每个包都有
`doc.go`，讲清这一层负责什么"。

十二个包全都有 `doc.go`。但顺着读下来发现 **`docs/architecture.md` 的阅读顺序是错的**：

```text
文档: gguf(1) f16/quant(2) kernel(3) tokenize(4) llama(5) engine(6) chat(7) server(8)
实际: engine → chat
```

文档把 `engine` 排在第 6、`chat` 排在第 7，而 `internal/engine` 导入 `internal/chat`。它自己是
这么解释这个顺序的："the concepts arrive in the order a request travels through them"——那是一个
依赖顺序，所以按它读，读者会在遇到渲染器之前先遇到调用它的调度器。

改成 `chat(5) llama(6) engine(7)`，并加了一条守卫：
`TestArchitectureDocAgreesWithTheLayerTable` 读那张表，对每一对有序的包断言两件事——层级表同意这个
先后，且**前面的包不导入后面的包**。把旧顺序改回去，它同时报出两条：

```text
the layer table has them the other way round
internal/engine imports internal/chat -- a reader meets the caller first
```

两个细节让这条守卫值得写：只比相对顺序而不比编号（文档把 f16 和 quant 放在同一行，因为读者是一起
遇到的）；同名的包出现在两行时取最早的（重复链接不该看起来像矛盾）。

顺带补了 `internal/engine/doc.go`：它描述了调度轮次、两种缓存布局和 pump 规则，却**没提**那三个
为了让 server 不导入 llama 而存在的类型（`Sampler`、`Alternative`、`TokenBias`），也没提
`ErrPoolExhausted` 的边界和 `Drive`。`Drive` 那段带的数字是查过的：读端先于 pump 会在 64 个事件处
卡住（缓冲大小），实测 `--max-tokens` 65/100/200 每次都只生成 64 个 token 且不打印 finish 行。

还查了其余文档的失效引用：所有 `doc.go` 里反引号引用的符号都能在对应包里找到（0 个失效），
`docs/cli.md` 覆盖了全部实际命令。

### 第九轮：flag 全表也没有门禁

上一轮查了 `doc.go` 与阅读顺序。这一轮查另一条"文档承诺"：`docs/configuration.md` 开头写着
"Every setting is a flag today"，然后列了 44 个 flag。

**核对结果是完全一致**——两个方向、44 个 flag、零差异。但那次核对是我手工做的，没有任何测试会
因为漂移而失败。

现在有了：

| 检查                                     | 抓什么                        | 注入验证                        |
| ---------------------------------------- | ----------------------------- | ------------------------------- |
| `TestConfigurationDocListsEveryFlag`     | 命令接受但文档没列的 flag     | 把 `--shutdown-grace` 改名 → 红 |
| `TestConfigurationDocNamesOnlyRealFlags` | 文档列了但没有命令接受的 flag | 编造 `--drain-timeout` → 红     |

第二个方向**故意比能做的更弱**。按命令归因是显然的下一步，但它不成立：文档的表按**功能**分节，
"Paged cache, on serve, chat and bench" 是一张覆盖三个命令的表。我按 `##`/`###` 分节 + "以冒号
结尾且提到命令名的句子"做归因，**报了 11 个 flag 归错命令，全是误报**。于是退到并集检查：文档
提到的每个 flag 必须被某个命令接受。它抓不住"这个 flag 属于别的命令"，但抓得住文档侧改名和代码侧
删 flag——这两个才是"表承诺了没人能传的东西"的实际形态。

实现上跑 `go run ./cmd/orbix <cmd> -h` 而不是把 flag 注册抽成函数。我试过抽成
`defineServeFlags` 并改好了 `serve.go`（44 行改动），然后**撤回**了：抽出来后没有消费者，四个命令
都要为同一个测试改一遍。实测四次调用共 1.2 秒，够便宜。

守卫里 `if len(union) < 25` 的 25 是照实测的 26 留的余量，不是猜的。

### 第十轮：端到端跑了一遍，以及一次"重复"的复核

前九轮改的多是结构，`just check` 只证明单元与集成测试通过。这一轮用合成 fixture 起真服务跑了一遍：

```bash
# 合成一个 185 KiB 的完整模型，起服务
./bin/orbix serve --model /tmp/e2e/tiny.gguf --addr 127.0.0.1:19871 --blocks 64 --block-size 16
```

| 路径                                   | 结果                                                           |
| -------------------------------------- | -------------------------------------------------------------- |
| `/healthz`                             | `{"model":"tiny","status":"ok"}`                               |
| `/v1/completions` 非流式               | `finish_reason: length`，`completion_tokens` 与请求一致        |
| `/v1/chat/completions`                 | 正常，`prompt_tokens` 随模板变化                               |
| SSE 流式 + `[DONE]`                    | 逐 chunk 到达                                                  |
| `stream_options.include_usage`         | usage 块携带完整计数                                           |
| `chat_template_kwargs`（无模板的模型） | 400，`param: chat_template_kwargs`，消息说明模型没有可评估模板 |
| `max_tokens: -5`                       | 400，`param: max_tokens`，`code: invalid_value`                |
| `/metrics`                             | `orbix_tokens_generated_total 14`、`orbix_kv_pool_free 64`     |
| SIGTERM                                | 日志 `shutting down`，端口释放                                 |

顺带一个自己的错误：`nohup ... &` 记下的 `$!` 是**子 shell** 的 pid，kill 它不会停服务——第一次测关闭时得到
`STILL UP`，看起来像缺陷。按端口取 pid 后正常。这正是 AGENTS.md 里那条不要按名字找进程的同一类。

**重复代码复核**：用一个按函数切分的 8 行窗口散列扫全仓，跨函数重复 5 处，逐个查过**无一该合并**：

| 位置                                  | 为什么不是重复                                                                           |
| ------------------------------------- | ---------------------------------------------------------------------------------------- |
| `gguf.intAs` / `uintAs`               | 有符号与无符号的定义域不同，注释写明为什么分开；合并会让 uint64 超过 MaxInt64 的值被误拒 |
| `llama.attention` / `forward`         | 前几轮已判定：差别在驱动方式而非算术                                                     |
| `llama.newBatch` / `newDecodeBatch`   | 字段相似，但 scores 的类型不同（`[]float32` vs `[][]float32`）                           |
| `bench.runRequests` / `runSequential` | 套件要对比的就是并发与串行两种测量                                                       |
| `cmdBench` / `cmdServe`               | 滑窗假阳性，实际内容不同                                                                 |

API 面也复核了：`engine` 的导出签名里只出现 `Sampler`（`Greedy()` 返回它）和 `*gguf.File`（渲染器要读文件里的模板）；`server` 只出现 `*engine.Engine` 与 `*tokenize.Tokenizer`，都是它该接收的。没有下层实现类型泄漏到上层签名里。

### 第十一轮：四个怀疑，四次证伪

这一轮没有改代码，因为查的四件事都经得起检验。记录在这里是为了让后来者不必重查。

**「`best_of` 失败时每个 channel 起一个 goroutine，是无界的。」** 不是。
`streamChoices` 里那个 `for i, ch := range chans` 循环确实每 channel 起一个 goroutine，但
`maxChoices = 8`（`server.go:872`）且 `maxBestOf = maxChoices`（`bestof.go:14`），两个字段都在
`invalid` 表里校验，所以循环最多 8 次。另外两处 `go func()`：`streamChoices` 的 `wg.Wait` 一个，
`serve.go` 的 `httpSrv.Serve` 一个。三处都有界。

（这条原本引 `server.go:1581`，2026-11-29 复算时那一行是一条注释，循环已移到 `server.go:2020`。
上文的其它 `file:line` 是写分析时的位置，4.4 节已经说明偏移；这一条是本节唯一声称"当前"的引用，
所以改成了按函数名定位——常量 `maxChoices` 和 `maxBestOf` 才是这条论证的依据，行号不是。）

**「`preFamilyOf` 的 271 行里应该有可合并的重复。」** 没有。34 个 `case` 全部返回 `preRule`
字面量（非字面量返回 0 个），按空白归一化后是 **33 条不同的规则**，只有 `preQwen2` 与
`preBailingMoE` 共享一条。这不是可以压缩的逻辑，是 34 条各自独立的数据。
（2026-11-29 逐条复算：34 个 case、0 个非字面量、33 条规则、共享的正是那两个 family，与上面
逐字吻合。函数本身那时是 277 行，不是 271——见第十节的行数表。）

**「`bench` 的表格用 `\t` 分隔，而 `docs/cli.md` 的样例是空格对齐。」** 一致。
`bench_suite.go` 里是 `tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)`，`\t` 展开成至少两空格的列对齐，
文档样例就是它输出的样子。（写这段时它在第 215 行，2026-11-29 在第 261 行；按调用找，别按行号。）

**「`/stats` 的 `kv pool:` 行没有测试。」** 有。`chat_test.go:1288` 断言了它的四个组成部分：
`kv pool:`、`of 4 blocks free`、`16 positions each`、`64 total`。

四件事里最有价值的是第一条：**"每个 X 起一个 goroutine"看起来像无界，但上界由请求校验决定，
而不是由循环本身决定。** 判断并发是否安全，要看的是那个校验，不是循环的形状。

### 第十一轮之二：`serve` 默认连续缓存的三个怀疑，三次证伪

2026-11-29 复算连续缓存的代价时（见 `docs/performance.md`：每序列 1.21 GiB），产生过三个怀疑，
逐个查完都不成立。记在这里是因为每一个都会让下一个人重查一遍。

**「`serve` 不传 `--blocks` 时走连续缓存，不善。」** 事实成立，判断不成立。`serve` 确实传
`planCache(..., false, ...)` 而 `chat` 传 `true`，所以 `serve` 不自动开池。但启动横幅把代价算给
操作员看，实测输出：

```text
kv cache:   contiguous, about 1.1 GiB per request, 81.0 GiB for 8 active + 64 queued
warning:    this reservation is virtual, and Linux only commits a page when it is written, ...
```

`reservationWarning` 的阈值是 `1 << 30`，判的是 `perRequest * (maxActive + queued)` 而不是单个
请求——所以 81 GiB 必然触发。`docs/configuration.md` 也写了「prints the figure it computed at
startup and warns past a gibibyte」。默认值的代价是**可见的**，这才是这条该不该改的判断依据。

**「81 GiB 这个数字算错了：排队中的 64 个请求还没有缓存。」** 不是算错。`contiguousMemoryNote`
的注释写明「A sequence reserves its whole context **the moment it is accepted**」，而排队中的请求
正是已接受的，所以它报的是上界而不是当时占用。同一段注释还提醒这个数是**虚拟内存**：Linux 只在
第一次写入时提交页，所以进程可以看起来健康而持有一个永远换不进来的预留。这个区分写进了警告文本
本身。

**「`--blocks` 没有默认值说明它被忽略了。」** 没有默认值是因为零值有语义：`Blocks == 0` 是连续
布局，不是"没配置所以挑一个合理值"。`engine.Options` 的注释把两种布局的取舍写在那里，而
`planCache` 的 `autoBlocks` 参数决定命令要不要替用户挑一个——`chat` 替（一个 REPL 一次只有一个
请求，池要装一整个对话），`serve` 不替（并发数由 `--max-active` 和 `--max-queued` 决定，
自动的池大小会随这两个值变得难以解释）。

判据：**"默认值不安全"和"默认值的代价没被说出来"是两个问题，只有第二个是缺陷。** 上一个"旗标没有
默认值"时，先看零值有没有语义，再看启动横幅有没有把代价打印出来。

### 第十二轮：默认值与守卫，用注入量了一遍

`LoadConfig` 给六个键提供默认值，`workers()`、`SoftcapValue`、`dataStart` 各有一处守卫。方法
是同一个：把值改错或把守卫放松，跑整包，数失败的测试。目的是分清「有测试盯着」和「只是看起来
合理」。

| 改动                                 | 当时 | 2026-11-29 整仓 |
| ------------------------------------ | ---- | --------------- |
| `HeadDim = Hidden/Heads` → `Hidden`  | 130  | 710             |
| `RopeScale = 1` → `2`                | 9    | 14              |
| `RopeBase = 10000` → `1000`          | 8    | 21              |
| `EmbedScale = sqrt(Hidden)` → `1`    | 6    | 6               |
| `RopeDim = HeadDim` → `HeadDim/2`    | 3    | 3               |
| `KVHeads = Heads` → `1`              | 1    | 1               |
| `RMSNormEps = 1e-5` → `1e-9`         | **0**| 1               |
| `workers()` 的 `n <= 0` → `n == 0`   | **0**| 1               |
| `SoftcapValue` 的 `c <= 0` → `c < 0` | 13   | 33              |
| `dataStart` 去掉 `nbytes < 0`        | 1    | 1               |

两列的口径必须一起看，否则这些数字没有意义：**"当时"那一列没写清是哪个范围**，而范围决定数字。
同一个 `HeadDim` 注入，`go test ./internal/llama` 是 152、`go test ./...` 是 710；`SoftcapValue`
在 `internal/kernel` 里是 1，整仓是 33（因为别的包也在测它）。2026-11-29 把十项全部用
`go test ./...` 重做了一遍，那一列才是可比的。

两处从 0 变成 1，正是这一节说的"补了测试"：`RMSNormEps` 现在由
`TestMissingEpsilonTakesTheDefault` 盯着，`workers()` 的负数由
`TestNegativeWorkersFallsBackLikeZero` 盯着。把这两条注入重放一遍就会各红一个，测试名直接对应
空白描述的那样。其余八项计数上升是测试变多，不是判别力变强——这一列回答的是"有多少条测试会红"，
不是"这个默认值被锁得多紧"。

两处 0 是真实的空白，都补了测试：

- **`RMSNormEps`** 的默认值只在文件**不写** `attention.layer_norm_rms_epsilon` 时生效，而每个
  fixture 都写了它。缺失该键合法（llama.cpp 同样当可选），且这个值决定 RMSNorm 里怎么防除零，
  写错是静默的数值偏差而不是崩溃。
- **`workers()` 的负数**：三层下游守卫（`scoreBuffers` 把 slots 夹到 1、`split` 对 `parts <= 1`
  退化、`Runner.Workers` 对 nil 返回 1）都能兜住崩溃，但兜不住「悄悄变成串行」。CLI 会照报调用方
  给的值，而实际 fan-out 是 1。

`KVHeads` 只有 1 是合理的：它只在文件省略 `head_count_kv` 时生效，而那个省略很罕见。

排除掉的一处：`RMSNorm` 里 `n == 0` 提前返回，删掉后零测试失败——但那是因为 `for i := range n`
在 `n=0` 时本就不执行，删掉只是多算一次 NaN 再丢弃。它是微优化不是正确性守卫，不必为它写测试。

### `run` 仍然不迁到 engine

第九节把这件事列为待定。本轮看了它到底要什么，结论是**不迁**，理由比上一轮具体：

- 它现在用 `llama.NewKVCache`，`--stats` 报 `cache: N/M positions, S reserved`，三个数都来自
  contiguous cache 的 `Len()`/`Cap()`/`Bytes()`。engine 只有一个共享的 `BlockPool`
  （`Blocks()`/`BlockSize()`/`Bytes()`），语义不同——报出来的不会是同一个量。
- 它还靠 `cache.Len() == cache.Cap()` 判断"是不是窗口用尽"，据此打印预算被截断的提示。paged
  pool 没有等价的判断。
- 迁过去会让 `run` 测的不再是 `llama` 的生成路径，而它现在正是那条路径唯一的生产使用者。剔掉它
  之后，`llama.Generate` 只剩测试在用，那等于把一个有生产调用方的接口变成测试专用接口。

要做的话，先得回答"`run --stats` 应该报什么"，那是产品决定，不是重构决定。

## 注入与变异：几处细案（从 AGENTS.md 移来）

AGENTS.md 有加载字节预算，细节留在这里，那边只留判据。

**把注入写成脚本批量跑时，脚本自己判读输出也要验证。** 2026-11 想一次审完 `generateParams` 的
24 个字段，三轮脚本都是错的：(1) `grep -c "^--- FAIL"` 只数顶格行，子测试的 FAIL 是缩进的，
只有子测试失败时数出 0；(2) 把 `timeout` 的退出码当成「零失败」，而超时那次根本没有输出可数——
`maxTokens: 0` 会让一条 pool-refusal 测试永久阻塞（那是注入造出的非法状态，真实请求里
`max_tokens: 0` 让 `maxTokensGiven` 为 false 而走默认值）；(3) 从正则里取类型判空值，取到带空格
和逗号的一段，查表失败就静默跳过，报出一个不存在的字段。三条都是手工重跑同一个注入、读输出才发现。
判据：脚本报「某字段零覆盖」时，先手跑一次确认那个注入真的让包变红了。

**注入执行了、也改了代码，但改变的量本身不可观测，是第三种「绿」。** 2026-11 给 `RMSNorm` 的八处
调用点做注入，两轮下来三处一直是绿的，追下去是两个不同原因，都不是测试弱：(1) 把 `eps` 改成 0——
`eps` 是 1e-5 而 `mean` 在 1 附近，差三个数量级，改完结果一模一样；(2) 把 `layer.ffnNorm` 换成
`layer.attnNorm`——`gguftest` 把所有 norm 权重都填成 1（有意为之，注释说明随机 norm 会让残差流
饱和或衰减），于是两个不同的 norm 在 fixture 里是同一个数。验证方式是把注入后的中间量打出来看一眼，
而不是只看测试的红绿。为此改 `gguftest` 让 norm 接近 1 但各不相同，回头看代价：`output_norm[0] = 1.06,
want 1` 这类断言和 NumPy 参考值都会跟着变，三个包变红——取舍，不是缺陷。

**覆盖率看不到配置面：一个字段绑死在另一个字段上，行跑到了，但造不出有意义的输入。** 2026-11-28
连续两轮各找到一个，都在 `internal/gguftest` 这个 fixture builder 上：(1) `Model.HeadDim` 写入了
`<arch>.attention.key_length`，但 `attn_q.weight` 和 `attn_output.weight` 的形状仍硬编码成 `{h, h}`，
于是设了 `HeadDim=16` 的文件自相矛盾，加载器拒绝「attn_q.weight has shape [64 64], want [64 128]」——
这个字段整棵树里零处设置，所以从没被发现；(2) `rope.dimension_count` 被无条件写成 `m.headDim()`，
而 `llama.Config.RopeDim` 的注释写着「usually but not always equal to HeadDim」，于是「只旋转一部分
维度」这条加载器路径永远造不出来。两处的行都在覆盖率里执行过，`headDim()` 还显示 66.7%，那个
66.7% 只说明有个分支没跑，不说明这个字段没人用。具体查法有两个：列出资深字段逐个 grep 测试里有没有
设置过；把 builder 写入的元数据 key 与加载器读取的 key 求差集。第二问的结果是 5 个 key
（`sliding_window_pattern`、`rope.freq_base`、`rope.freq_base_swa`、`rope.scale_linear`、
`rope.scaling.type`）builder 写不了——但这 5 个都由 `config_test.go` 和 `gemma2_test.go` 直接构造
kv 列表覆盖了，是「builder 表达不了、测试仍覆盖到」，不是缺口。区分这两者要看测试，不能只看差集。

**「零生产调用」是问题而不是结论，先查三种正常解释。** 2026-11-28 用 AST 扫出五个没有非测试调用点
的导出函数（`kernel.MatMul`、`kernel.Dot`、`f16.FromFloat32`、`gguf.OpenCount`、`gguftest.Path`），
五个都正常：(1) 测试对拍基准——`MatMul`/`MatVec`/`Dot` 是生产并行版的串行参照；(2) 注释写明
for tests——`OpenCount` 的文档第一句就是「It is exported for tests」；(3) 被测试辅助调用——
`FromFloat32` 的零调用是扫描方式造成的，我的 AST 统计把 `_test.go` 排除在「生产」之外，而
`internal/quant/dequant_test.go` 的 `encodeF16` 正调着它。第三种最容易误判，因为它读起来和死代码
一模一样。

## 守卫失效的七种形态

AGENTS.md 的「守卫自己会失效」一节只留判据，形态与案例在这里。

这些形态的共同点：**守卫在跑、是绿的、但它已经不看原来那件事了**。没有一条能靠读代码发现，
七次全是靠「故意把文档改错，再看守卫红不红」找到的。

**一、前提变了就自己跳过。** `TestDocsExplainTheirVersionMarkers` 原来在「仓库没有 tag」时检查
文档里的版本号是计划，写完直接 `if len(tags) > 0 { t.Skip(...) }`。这个仓打了三个 tag，于是它
从第一个 tag 起就不再检查，而两份文档一直写着「no release has been tagged yet」。跳过信息里甚至
写着「the markers are now history and could be checked against the tag list」——它知道自己该改成
什么，但选择了不做。

**二、只守了行，没守合计。** 尺寸表逐行比对代码，`**合计**` 行因为不带包名被 `sizeTableRows`
跳过。改一行之后合计停在上一次的读数上，而所有行都是对的。那条合计守卫补上之后立刻又红了一次——那次是补它的这个测试让 `internal/arch` 自己的行变长。

**三、合计只守了两格，另外两格一样会过期。** 上一条的守卫只复算代码行与测试行，`顶层函数` 与
`测试/代码` 两格没有任何测试读。2026-11-28 复算发现它们早错了：顶层函数写 448，13 行加起来 451；
比例写 2.32，同行两数相除是 2.35。两处都是没人算的，不是当天改坏的。现在五格全查，比例按同行
两格重算，逐格注入五次都红。

**四、只守名字，不守参数。** 一条只查「配方被提到过」的守卫，遇到把参数写成大写 `FILE`/`PKG`
也算「提到了」，而实际参数是位置参数 `file`/`pkg`，照抄得到 `no such file`。

**五、守卫里写了恒真的条件。** 上一条的守卫第一版用 `strings.CutSuffix(arg, "")` 判断参数是不是
`NAME=value`，而它永远返回 `(arg, true)`，于是所有比较都被 `continue` 跳过——守卫对刚写下的
错误文本报绿。

**六、测量方法挡住了被测对象。** `go test -cover ./pkg` 只 instrument 自己，被别的包调用的函数
显示 0%。`llama` 的 `DefaultBlockSize` 就是如此，而「`llama` 已无 0% 函数」这句话正是用这个测量
得出的。`just coverage` 用 `-coverpkg=./...` 给出另一个数。

**七、读的是描述修正的那句话，不是当前值。** 2026-11-30 把 xcheck-rope 的语料量从 AGENTS.md 搬到
本文档的复算清单，守卫立刻报「记录 6 组，代码表有 8 组」。原句写的是「RoPE 的 6 cases 实际 8」——
一句关于**修正过程**的叙述，守卫却把它当成当前值来读。守卫和散文自洽，和代码不一致：这是最难从
外部发现的一种，因为句子读起来完全正确。

还有一条不在这七种里，但同样值得记：**数字从没被任何一个工具算出来**。`AGENTS.md` 曾说
xcheck-quant 对照 17770 个值，脚本只打印逐格式的行和一个不含总数的汇总，实测是 14750。
那个数是写的人自己加的，不是任何命令的输出。

## CI 的十三个 job 各自验证什么

AGENTS.md 只留「CI 调用 just 配方」这条规则，逐个 job 的分工与例外在这里。

Go 相关 job 调用 just 配方，不另写 `go build` 命令；**四处例外各有原因**：

- **docs** 用 rumdl 官方 action——它是 linter 本身，不是安装器。
- **prek** 用 `j178/prek-action`，同上。
- **test-darwin** 直接跑 `go test ./... -count=1`：`just test` 固定 `CGO_ENABLED=0`，对 macOS 原生
  测试没有额外价值，该 job 也不需要 justfile 里的其他变量。
- **docker** 手写 `docker build` 而不用 `just docker`：本地配方只建本机架构并读一次版本号，CI 还要验
  镜像声明了非 root 的 65534、容器真能转 healthy，那是 sha 与 tag 的差。

十三个 job 各自验证一件事：

| job          | 验证什么                                                                                                                                                                                                                                      |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| gate         | 格式 / vet / 测试 / lint                                                                                                                                                                                                                      |
| cross-build  | 5 个平台的 `CGO_ENABLED=0` 构建；编译后读回产物里的 `build\tCGO_ENABLED=0` 标记，所以「没带上 cgo」也被验了——不能运行的目标也能这样查，标记在文件里                                                                                           |
| test-darwin  | 唯一非 Linux 的可执行测试环境                                                                                                                                                                                                                 |
| test-race    | 需要 cgo，`just test-race` 单独覆盖                                                                                                                                                                                                           |
| isolate      | `-shuffle=on -count=2`，抓 gate 抓不到的两种失败：依赖前一条测试留下状态的，和不幂等的。配方自己不并进 `check`，因为 shuffle 失败给的是种子不是 bug，而 gate 要回答是或否                                                                     |
| stress       | `just fixture` 造出够大的合成 checkpoint，再用竞态版二进制跑混合负载；四条判据是 DATA RACE、5xx、active 未归零、以及「什么都没被取消」——最后一条防止在什么都没测到时报 ok                                                                     |
| prek         | 补 `check` 看不见的非 Go 文件格式问题                                                                                                                                                                                                         |
| commits      | 按提交范围校验提交信息格式                                                                                                                                                                                                                    |
| docs         | `just docs`                                                                                                                                                                                                                                   |
| docker       | 构建 `Dockerfile` 并真的启动容器等它 healthy。`scratch` 镜像没有 shell，`HEALTHCHECK` 跑的就是 `/orbix healthcheck`，所以这个 job 同时验证了镜像能建和那个命令在镜像里能用；静态读 Dockerfile 确认不了 `FROM golang:1.27` 这个 tag 能不能拉到 |
| xcheck       | 用 Python 的 gguf 包独立解析同一个文件，逐张量比对类型、维度和 SHA-256。用它是因为这是唯一一个不是本项目写的实现对读，与自己的 fixture 构造器互相印证的 reader 遮不住问题                                                                     |
| jinja-diff   | 用真实 Jinja2 渲染 `internal/chat` 的模板子集并逐字比对。加它是因为这个门槛之前只靠手工跑，`2605ec3` 把期望表弄红之后整整一版都没人发现                                                                                                       |
| xcheck-parts | `just xcheck-pre`/`-quant`/`-rope`/`-fixture`，把预分词器、反量化、RoPE 和合成 fixture 各自对着仓库外的实现比一遍。四个之前也只在本地跑过；合在一个 job 里是因为每个都只要一两秒，分拆只多出四份 checkout 与 setup                            |

## CLI 体量的复算史

AGENTS.md 的依赖判断只留当前值（8 个命令、4087 行非测试代码、13 个文件、`serve` 13 个 flag），
历次复算记录在这里。

这句原来写「6 个命令、约 3400 行」，与同句末尾的 3607 行自相矛盾；命令数漏了 `healthcheck` 和
`model`，而 `model` 还有 `inspect` 子命令。

- **2026-11-26**：`orbix serve -h | grep -cE '^  -[a-z]'` 是 13，未变。行数从记录下的 3607 涨到
  3951——`ls cmd/orbix/*.go | grep -v _test` 有 **14** 个文件，`model_files.go` 是后来加的；
  `cgo_enabled.go` 在 `CGO_ENABLED=0` 下不编译，排除它之后是 13 个文件 3951 行，全算上是 3957 行。
- **2026-11-28**：`inspect` 的超参数表补了若干 key，行数比上一版记录的 3907/3913 各增 23；同日把
  `--workers` 的帮助文本从一段内部测量记录换成它实际保证的行为，又增 5 行；下一轮发现那段替换文本
  点名了 `--max-active`，而 `run` 与 `chat` 都没有这个 flag，改成不点名任何 flag 后再增 6 行。
  这两个数当时没有守卫，靠人复算，所以复算日期写在这里。
- **同日再两笔**：`healthcheck` 的 `--addr` 拒绝不带 scheme 的值时给出可操作的消息，13 个文件口径
  变成 3960；`bench --repeat` 的 59 行，变成 4019；`run` 与 `chat` 各自手写的三个采样 flag 与四段
  校验收进 `registerSamplingFlags`，变成 4056。
- **2026-11-29**：给 `cmdServe` 的 select 注释补了四行，说明它的语句覆盖为什么没有判别力
  （`settleHandlers` 换空实现后全套仍绿），变成 4068；`helpFor` 里冗余的 `case "model"` 并进普通分支
  （行为等价，实测输出逐字节相同），净减 4 行，变成 4072；提成 `chatFormatNote` +13、
  `kvBytesPerRequest` +11，4096。
- **2026-11-30**：删 `serveFlags` 两个只写不读的字段与一段悬空注释，4096 → 4088；删 `modelFiles.path`
  一个字段，4088 → 4087。

两句现在都有守卫：`TestAgentsDocCLISizeFiguresMatchTheTree` 与 `TestAgentDocCLIScaleMatchesTheTree`
分别读 13 个文件的口径与 4087 这个数。

## 测量的几次教训

AGENTS.md 的「判断一条测量有没有意义」只留判据，案例在这里。

**基线选错，比算术错更常见。** 同一轮里出现三次：(1) 量化 matvec 的 1.68x 加速，基线把「解码」
算进了每次调用；真实设计只在加载时解码一次，换成按次成本后是**慢 4.14x**，方向相反。
(2) `--block-size` 对复用的测量，所有请求打同一个 server，计数器把前面 prompt 的复用带了进来；
每行起独立 server 后结论反了。(3) `-cover` 只看某个包，而该包的函数被别的包的测试调用时仍显示 0%。

**结论对，理由不一定对，而改措辞验不出后者。** 2026-11 给 `cmdServe` 的 `select` 写「为什么这两个
case 只有一个进得去」，连续四轮都在改理由：(1)「唯一入口是进程信号」；(2)「`Shutdown` 只有信号分支
调用」——两处都调，事实就错了；(3)「两处都调，但顺序不同」——顺序不是关键；(4) 写了个独立程序实测，
从外部关掉 listener 后 `Serve` 返回的是 `use of closed network connection` 而不是 `ErrServerClosed`。
真正的理由是**listener 在本函数内创建、从不外传**，外面关不掉它。四轮结论从没变，变的是理由。

**调参常量的注释要能被一条 benchmark 复现。** `kernel.minParallelWork` 的注释说「27k multiply-adds
时打平、8k 时慢 1.2x」，而常量是 32768，当时 benchmark 的最小规模是 82944——**它声称的证据覆盖不到
自己**。补了 8k/27k 两档后实测 parallel 只慢 1.004x/1.005x，且都在阈值以下、`parts()` 返回 1，量的
是那次检查的开销而非并行对比。`kernel.workPerWorker` 说「41k 时两个 worker 赢 1.18x、十六个会输」，
仓库里没有任何 benchmark 变动过 worker 数；补上后 1.18x 分毫不差，但发现 `parts()` 的守卫让 41k 永远
只分 2 份，所以「十六个会输」在新代码里**无法复现**——它是这个常量存在的理由，不是当前行为。

**样本量要够。** 2026-11 用 `-benchtime=50x` 从 34452 ns 和 29127 ns 算出「两个 worker 快 1.18x」，
写进了注释；换成 `-benchtime=2s` 连跑三次，两个 worker 反而慢 20–40%，方向相反。`-benchtime=1x` 更
不可用：同一个 serial 用例连跑三次得到 76833、75611、435647 ns，**6 倍方差**。2026-11-28 又一次：
`just bench` 默认值（`-benchtime=1s -count=1`）报 5.09x，换成 `docs/performance.md` 记录的
`-benchtime=3s -count=3` 取中位数得 6.84x，文档写的是 6.30x——**默认参数给出的那个数才是错的**。

**跑 benchmark 之前先看机器闲不闲。** 2026-11 在一台 128 核机器上反复测 `Runner` 的并行路径，三次
结果都对不上：一次 parallel 快 22%，另一次慢 29%，再测持平。`uptime` 是 131.87、CPU 空闲 0.1%——
机器满载。此前两轮写的「两个 worker 快 1.18x」「慢 20–40%」都出自这台机器，方向互相矛盾，两次都
不可信。单线程 benchmark 在满载机器上相对可用，多线程的则只在空闲时才有意义。

**重构前先量一次它要改善的那个指标。** 2026-11-28 把 `internal/server` 流式路径的两层闸门
（`stopGate` 与 `toolCallGate`）换成按字节区间记账的 `tokenLedger`：构建通过、既有测试全绿、注释也
更清楚，但拿同一组差分矩阵（6 个回复 × 7 个 stop 列表 × 2 种结束原因）去比，**旧代码 6 处不一致，
新代码 10 处**。如果只看「测试绿了、代码更对称」就提交，这是一次净退步。

## 测试方法的几次教训

AGENTS.md 的「测试」一节只留判据，每条判据背后的失败案例在这里。

**`grep -c` 数的是行数，不是执行次数。** 2026-11-28 想估 fuzz 的 seed 覆盖，跑
`for f in internal/*/fuzz_test.go; do grep -c 'f.Add' "$f"; done`，得到 `tokenize` 和 `chat` 各 1 个，
据此写下「各只有 1 个 seed，很少」。实际两个都是 `for _, s := range seeds { f.Add(s) }`，切片长度
分别是 **23** 和 **35**，是全仓最充分的两个。这类数字（seed 个数、子测试个数、参数组合数）通常
等于某个切片或表的长度，去读那个表比 grep 可靠。

**「这个测试没有断言」要先查三种写法。** 2026-11-28 写了个脚本扫 `Test*` 函数体找 `t.Error`/`t.Fatal`，
报出五个「零断言」的测试。五个都有断言，分布在脚本看不到的三个地方：(1) **helper 里**——
`TestNonASCIILatinSurvivesDecode` 的函数体只有一行 `latin1SurvivesDecode(t, realTokenizer(t))`；
(2) **子测试里**——`TestMatchesNumPyReferenceOnRealWeights` 在 `t.Run` 循环中断言，父函数体里一个都没有；
(3) **隐式断言**——`TestStartPumpIsIdempotent` 没有 `t.Error`，它的断言是「在 `-race` 下跑并发请求
而不报 DATA RACE」。所以判据要改写成「这个测试在实现被改坏时会红吗」——后者只能靠注入回答。

**注入的分配可能被编译器优化掉。** 2026-11 想验证一条分配次数的断言，往 `MatVec` 里加
`_ = make([]byte, 64)`，测试照常通过，我据此认为断言没有判别力。实际上那行被完全消除了——
没有被使用的 `make` 不产生任何效果。换成写入包级变量 `sink = make(...)` 之后，分配数从 23 变成 38，
测试立刻变红。

**注入之后先 `go build`，再跑测试。** 2026-11 两次给 `validateBenchFlags` 注入 `if false`，都得出
「测试没抓住」的结论。实际上那次编辑让 `ignored` 成了未使用变量，**包没有编译过**，`go test` 跑的是
上一次的二进制。改成能编译的 `if !usedBySuite[f.Name] && false` 后测试立刻变红。

**有些改动在测试层面根本不可观测。** `server.generate` 里把预算截到窗口那行
（`ContextLen - len(promptTokens)`）：改成 `ContextLen` 后响应完全不变，实测两种实现都返回
`completion=253`、`finish_reason="length"`，因为 `engine.decode` 自己也在窗口处停。先写了
`completion_tokens == 253` 的断言，注入后照样通过，于是删掉它，改为在代码注释里写清这行为什么存在。

**用模型输出验证功能之前，先确认那个模型有能力展示它。** 2026-11-28 手工验 `orbix chat` 的多轮记忆，
用 gemma-3-270m 问「记住 BANANA」再问「我刚才让你记什么」，它答「我不记得你要我记的词」。读起来像
历史没传过去。读代码是相反的：`chat.go:373` 每轮都用 `chatTurns(system, history, user)` 从整个历史
重建 prompt，顺序也是 system → history → 新 user，全对。换成 gemma-2-2b 问同样的问题，它答「4271」。
所以缺陷在模型不在代码。

**判定「这里没有测试」之前，先搜完所有测试文件。** 曾加过一条「warm prefill 与 cold 结果相同」的测试，
理由是 `prefix_test.go` 只测了跳过工作。`batch_test.go:1381` 的
`TestLogitsForCachedMatchesAFreshPrefill` 早就在测同一件事，而且更强——用带 attention bias 的 Qwen2。
两个证据确认重复：加上和删掉它，`logitsForCached` 的覆盖率都是 71.4%；同一个注入两条都能抓住。

**统计结构体字段的使用率时，`Field:` 和 `x.Field =` 是两种写法。** 只 grep 前一种会漏掉赋值写入的
地方。2026-11 查 `tinyConfig` 的死字段时，`ropeFreqs` 和 `tied` 都显示 0，实际各有 4 处和 1 处赋值。
字段也可能通过位置初始化写入（`T{1, 2, 3}`），那时连名字都不出现。

**用模型输出与时序验证之前，先确认被测对象本身具备那种能力。** 同一条也适用于反向：270m 能正确执行
`--system`（答出了 ZORBLAX），说明模板和系统消息链路是通的，而这一条不依赖它记住任何东西。

**断言错误消息时，断言消息里的数据。** `strings.Contains(err, "tokens")` 对
`"prompt is too many tokens"` 成立而没有任何尺寸；`strings.Contains(err, "does not implement")` 是
模板前缀，与它后面拼进去的原因无关。2026-11 连着修了四处这类：上下文溢出只断言 `"tokens"` 没断言两个
数字，413 只断言 `"too large"` 没断言字节上限，形状字段拒绝只断言字段名没断言原因，词表并行数组的两条
长度检查则一条都没测。

**靠调度器竞争才走到的分支，先放弃真实时间，再看 `testing/synctest`。** `engine.emit` 的 select 有
三条臂，真实时间下第三条测了两轮都够不到——缓冲区满之后关闭 cancel，只有**下一次** emit 才看得见
这个关闭，而那时两秒的 deadline 往往已经赢了 select。`docs/go127.md` 记的正是这条路：Go 1.27 的
`synctest` 让虚拟时钟只在所有 goroutine 都阻塞时才前进，两条臂于是不再竞争，
`TestEmitTakesTheCancelArmBeforeTheDeadline` 还能断言耗时分别为 0 和恰好 `abandonGrace`。判据：
放弃一条臂之前，先问「是不是缺少一个可控时钟」，而不是「是不是要靠运气」。

**逐字段合并的测试辅助函数会静默丢字段。** `newTestServerConfig` 用一串
`if extra.X != 0 { conf.X = extra.X }` 合并调用方的 `Config`，写法是有意的（测试设一个参数不必重述
模型名），但列表漏了 `TopP` 和 `ContextLen`——设了这两个字段的测试拿到的是零值，没有任何提示。
检查方式是把辅助函数处理的字段与被合并类型的字段列表对照一遍。

**批量文本替换会改到字符串字面量里的同名标识符。** 2026-11 把 `tokens` 换成 `t.tokens` 来移动代码，
同时把两条错误消息改成了 `"1 scores for 3 t.tokens"`；`just check` 全绿，因为那两条测试只断言数字。

**真实模型的交叉验证用独立参考实现**（`uv run --with gguf`）解析同一文件，逐张量比对 SHA-256。

**`internal/chat/testdata/*.jinja` 是 checkpoint 里 `tokenizer.chat_template` 的逐字节副本**，不是源
文本。标签外的文本会被渲染，所以多一个换行就进了 prompt。`.gitattributes` 标了 `-text`，
`.pre-commit-config.yaml` 把三个空白钩子排除在该路径外，`TestTemplateAssetsAreExact` 用长度与
SHA-256 兜底。新增模板资产时沿用这三处，不要为了让钩子通过而裁剪文件。

**`just test-race` 只覆盖测试里出现的并发。** 整机验证用 `just MODEL=<真实 gguf> stress`：编出竞态版
二进制，起 `serve`（`--max-active 1` + 共享缓存），再打混合负载——非流式、SSE 流式，以及排队中被客户端
放弃的请求。判据是日志里没有 `DATA RACE`、没有 5xx、且 `orbix_requests_active` 归零。

**验证取消路径时，先确认请求真的在跑。** 2026-11-28 三次尝试三次都没测到取消，每次都看起来像引擎的
问题：(1) `timeout 0.08 curl …` 在连接建立前就杀掉，`submitted` 一动不动；(2) `max_tokens: 300` 而池
只有 8 个 block，请求要 20 个，直接 400 拒绝；(3) 换成能装下的 100 token，可小 fixture 只要 72 ms 一个
请求，`timeout 0.3` 到点时它早已生成完。真正的读数来自第四次：池扩到 64 个 block、`max_tokens: 800`
（实测 1.37 s）、`timeout 0.3`，这才拿到 `cancel=1` 且 `active` 归零。**判据：先看 `submitted` 有没有加、
再看 `finished_by_reason` 里是哪个 reason 加了一**——三个计数器分别对应「没发出去」「被拒了」「跑完了」。

**脚本里的每个时间上限，都是按当时用过的那种文件标定的。** 2026-11 用 gemma-2-2b-it（1.5 GB）跑
`just MODEL=... stress`，三处上限同时不够，每次失败都报成引擎缺陷：(1) 等服务就绪只给 120 s，而 race 版
冷读这个文件要 155 s；(2) holder 请求给 300 s，但脚本自己排了三个 120-token 客户端在 `--max-active 1`
后面，实测 414.9 s，于是 503 且 duration 正好 300038 ms；(3) `orbix_requests_active` 只轮询 10 s，而排队
那三个是在 holder 结束后才开始被推进的，实测 20 s 才归零。三处都改成按最坏规模留余量。

**「零生产调用」是问题而不是结论**，先查三种正常解释：测试对拍基准（`kernel.MatMul`/`MatVec`/`Dot` 是
并行版的串行参照）、注释写明 for tests（`gguf.OpenCount`）、以及被测试辅助调用（`f16.FromFloat32` 只被
`dequant_test.go` 的 `encodeF16` 调）。

## 文档守卫该留哪些：一次分类判断，2026-11-30

起因是一条原则：**易变的数值不该写进文档**，写了就要有人复算。那么为文档数字设的守卫，是这条原则的
正确补丁，还是它想避免的负担？`internal/arch` 有 92 个守卫测试、9366 行，而它守护的生产代码是 14 行。
先分类，再判断。

### 三类守卫，只有一类与那条原则冲突

| 类型         | 例子                                                                                                                               | 守的是什么                         | 与「不写数字」的关系           |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- | ------------------------------ |
| **集合成员** | `TestModelsDocListsEveryImplementedArchitecture`、`TestDocsCiteRealPaths`、`TestDocsCiteRealTestNames`、`TestMarkdownLinksResolve` | 文档列的东西在代码里存在、引用没断 | 无关。这是链接完整性，不是计数 |
| **结构一致** | `TestArchitectureReviewSizeTableTotalsAreSummed`、`TestPerformanceWorkerTableIsArithmeticallyConsistent`                           | 文档内部的算术自洽                 | 无关。它不读代码，只读文档自己 |
| **计数对照** | `TestArchitectureReviewCIJobCountMatchesTheWorkflow`、`TestAgentsDocCLISizeFiguresMatchTheTree`                                    | 文档写的 N 与代码数出来的 N 相等   | **正是冲突点**                 |

前两类应当保留，且与那条原则不冲突——它们不做「用数字描述代码」这件事。真正要判断的是第三类，大约
占 53 个。

### 计数型守卫确实抓到过真实漂移

不是假想。`18905c5` 的提交信息：「That sentence moved twice in one session -- nine jobs became ten
when the jinja-diff job landed, eleven when the four xcheck recipes were folded into one」。两次都是
加了 job、没人回头改那句话。这类漂移的特征是：**引入漂移的提交和读到错误的地方毫无关联**，review
时看不见。这正是一条守卫能覆盖、人不能覆盖的场景。

注入验证的两个方向都做了：把 `docs/models.md` 的 `gemma3` 改成 `gemmaX`，`TestModelsDocListsEveryImplementedArchitecture` 报「llama.archSpecs implements "gemma3" but docs/models.md's architecture
table does not list it」；把 `AGENTS.md` 的「十三个 job」改成「十四个」，CI job 守卫报
「AGENTS.md says 十四 jobs; ci.yml defines 13」。两者都精确指出事实与位置。

### 但它们的代价也是真的

1. **守卫自己会腐。** 同一份文档里记了六次「守卫还在、还是绿、但已经不看原来那件事」，每次都是靠
   故意改坏文档才发现。一个守着数字的测试，其自身正确性没有守卫——它坏了只表现为永远绿。
2. **维护成本 ≥ 被守护数字的价值。** `internal/arch` 占全仓 1160 个提交中的 128 个（11%）。这些提交
   大多不是「发现代码有 bug」，而是「守卫红了，因为某行数变了」。本轮就为删 7 行代码改了 5 处文档数字。
3. **它把「文档该不该写这个数」的问题变成了「怎么守住这个数」。** 一处数字一旦有了守卫，删掉它就
   显得像在削弱质量保证，于是没人删。这是**承诺升级**：本来只是「暂时写一下」，加上守卫之后变成
   永久负担。

### 判据：按「还原成本」决定，不按「能不能守」决定

一条数字值不值得写进文档，取决于**读者需要它的频率**对**它漂移的频率**：

| 情形                                                             | 处理                                                                                                    |
| ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| 漂移极频繁（行数、覆盖率、测试数）                               | **不写进文档**，改为指向命令（`just --list`、`just coverage`、`go run ./scripts/count.go`）。守卫也不加 |
| 漂移不频繁且漂移时**必须同步改**（架构列表、可解码格式、路由表） | 写，且**加守卫**。这是集合成员型，漏了会误导读者去用一个不存在的东西                                    |
| 漂移频率中等、读者偶尔需要（job 数、recipe 数）                  | 写，加守卫，但只在**一处**写。同一事实的第二份副本一律改成指针                                          |
| 纯快照（覆盖率百分比、吞吐、内存）                               | 不设守卫，写明「这是某日快照 + 复算命令」                                                               |

第 1 行是本轮那条原则的落点；第 2 行是它的**例外**，而且是必须保留的例外——一个列出了不存在的
架构的文档，比一个没写数字的文档更有害。

### 本轮据此做了什么

- `CONTRIBUTING.md` 三处漂移的计数删掉，改成不含数字的说法（`e13644c`）。
- 本轮删掉 `internal/arch` 之外的重复副本：`AGENTS.md` 的 CLI 体量历史移进本文档，那边只留当前值
  与指针。
- **没有删除任何既有守卫。** 第 2、3 行那两种情形下，守卫的收益大于成本；第 1 行那些数字已经写在
  文档里了，现在删掉守卫只会让它们静默烂掉，不如按第 3 行先合并副本、再考虑删数字本身。
- 留给下一轮的问题是：第 3 行（job 数、recipe 数）能否也降到第 1 行——即文档完全不写这些数，
  统一指向 `just --list` 与 CI 配置。那样守卫可以一起删掉。**这件事没做，因为它会同时改动
  `TestEveryRecipeHasASummary` 等一批守卫的判断依据，值得单独一轮。**

## 复算清单

每条命令自己打印当前值，运行日志里那些数字是**快照**。下表是当前值，**由测试复算**，因为
`docs/architecture-review.md` 是它们唯一被写下的地方：

| 命令                | 当前值                        | 由哪条测试复算                                     |
| ------------------- | ----------------------------- | -------------------------------------------------- |
| `just xcheck-rope`  | RoPE 的 8 cases、2560 值      | `TestAgentDocRopeCrossCheckCountMatchesTheCorpus`  |
| `just xcheck-quant` | quant 14 formats/14750 values | `TestAgentDocQuantCrossCheckCountMatchesTheCorpus` |

其余几条（jinja 的 1016、预分词器 10 families/1200 inputs、fixture 18 keys/21 tensors）仍是
**没有守卫的快照**，只在这里记录最近一次实测。2026-11-28 一次复算把三处过期的改了过来——jinja
的 967 实际 1016、预分词器的「2 families, 104 inputs」实际 10 families 1200 inputs、RoPE 的
6 cases 实际 8——三处都是「没人跑那条命令」，不是跑错了。值数随用例增长，比 case 数更容易过期，
因为它也跟着每个 case 的 head_dim 变。

**"0 differ" 本身不是证据，除非知道脚本会报出差异。** 2026-11-29 对 `quant_xcheck.py` 做了一次注入：
把 dump 里 Q4_K 的**一个值的最低尾数位**翻掉（`bits[100] ^ 1`，能构造出的最小误差），脚本报
`13 agree, 1 differ`；再把 Q2_K 前 50 个值整体改成同一个 float32 位模式，报
`DIFFER Q2_K at index 0 of 2560: python -75.990234375 (0xc297fb00) go 0xfd17fb00 (50 of 2560 differ)`。
两次都精确指出了格式、索引、两侧的值和差异个数。所以下面那行 "14 formats, 14 agree, 0 differ,
14750 values" 是**比较过的 0**，不是没比较的 0。

**dump 这一半也查过，因为对照的另一半是它。** `TestDumpDequant` 导出的 `bits` 是 `Decode` 的真实
输出（循环里直接调 `Decode(f.typ, s, dst)`，不是测试自己重算一遍），覆盖 14 种格式——与
`dequant.go` 注册的 14 个解码器逐一对上，没有漏项。每个格式喂两个语料：算术模式
`byte = i*37+11` 两块，固定种子的随机 8 块。随机那一份不是装饰：注释记着算术语料太规律，"measured,
it produced 64 values for the 32-weight formats and 512 for the 256-weight ones"。实测 Q4_K 的
1920 字节是 13 个 144 字节超块，各块的 scale 字节互不相同，所以"每块有独立 6 位 scale"这条路径确实
被走到了——一个只喂单块参数的语料会让子块索引的 bug 整个漏掉。

`rope_xcheck.py` 同样验过：把某个 case 的 `pos` 列表改一个值，它报
`DIFFER normal-64-64-10000-1 at pos 1 dim 0: python np.float32(-1.0968063) (0xbf8c6426) go
0.5910404324531555 (0x3f174e6d); 64 of 256 differ`，也是 case 名、位置、维度和两侧的值都点了名。
（`pre_xcheck.py` 没有做这一步；它的输入是 `TestDumpPreSplit` 的切分结果，改一处就会让字符串本身
不再对应，所以"改一个字节再看它报错"这条路不适用。）

这不是多余的一步：同类的"0 差异"报告有三种失效方式——脚本没读到 dump、两个实现引了同一段代码、
或者比较被跳过——而三种都会打印出同样的 0。翻一位是最便宜的分辨办法。

```bash
go test -count=1 ./...                                    # 24s
go test -cover ./...
golangci-lint run                                         # 需 v2
just docs && just cross
uv run --offline --with jinja2 python3 scripts/jinja_diff.py   # 1016 cases, 1003 agree, 4 diverge by design, 9 refused, exit 0
# 注入验证：把 trim 从 TrimSpace 改成 TrimLeft 后 agreement 从 1003 掉到 981，exit 1，
# 报告逐条给出用例名与两侧输出（`subset/expr_trim/quoted` 一侧 `[x  ]`、一侧 `[x]`）。

# 跨实现对照：三个脚本各自从上游写期望值，不复述 Go 的读法
ORBIX_PREDUMP=/tmp/pre.json go test ./internal/tokenize/ -run TestDumpPreSplit
uv run --offline --with regex python3 scripts/pre_xcheck.py /tmp/pre.json   # 10 families, 1200 inputs

ORBIX_QUANTDUMP=/tmp/q.json go test ./internal/quant/ -run TestDumpDequant
uv run --offline python3 scripts/quant_xcheck.py /tmp/q.json               # 14 formats, 14750 values

ORBIX_ROPEDUMP=/tmp/rope.json go test ./internal/llama/ -run TestDumpRope
uv run --offline --with numpy python3 scripts/rope_xcheck.py /tmp/rope.json # 8 cases, 2560 values

uv run --offline --with gguf python3 scripts/fixture_xcheck.py   # 18 keys, 21 tensors
```

```bash
# 依赖边
go list -f '{{.ImportPath}}: {{join .Imports " "}}' ./internal/... ./cmd/...
# 前向入口：标量四条（Forward / Prefill / PrefillWithPrefix / DecodeStep），批量四条
# （decodeBatch 的 embed / attention / feedForward / finish）。总数 8，不是早年记的「三份」：
# PrefillWithPrefix 是 Prefill 的包装，四条 batch 方法是一步批量 decode 的四个阶段。
grep -nE "^func \(m \*Model\) (Forward|Prefill|PrefillWithPrefix|DecodeStep)\(|^func \(b \*decodeBatch\) (embed|attention|feedForward|finish)\(" internal/llama/*.go
# 打开位置：现在是每命令一次 gguf.Open（openModel），engine.New 里一次 OpenLoader 读张量。
# 「三次」是合并前的读数（serve 两次 gguf.Open + 一次 OpenLoader），见 cmd/orbix/model_files.go 的注释。
grep -rn "gguf.Open\|OpenLoader" --include=*.go internal cmd | grep -v _test
# 五个 pump
grep -rn "eng.Pump()" --include=*.go internal cmd | grep -v _test
# 零调用导出
grep -rn "\.Key(\|\.BlocksHeld(\|\.RefCount(\|\.Positions(\|\.Logits(" --include=*.go . | grep -v _test
```

### CI 十三个 job 的逐个核对（2026-11-28）

`.cache/`、`bin/`、编译产物这些东西在开发机上早已存在，所以「本机能跑」证明不了 CI 能跑。2026-11 给 `just stress` 加了 CI job，本地验证通过；但那台机器的 `.cache/` 从会话开始前就在，而全新 clone 里没有它，`go build -o .cache/orbix-race` 会直接失败。

查法很短：

```bash
git clone . /tmp/ci && cd /tmp/ci && <the recipe>
```

`build` 和 `fixture` 本来就有 `mkdir -p`，`stress` 漏了——不是因为谁知道要做，而是因为写它的时候目录恰好存在。**同一个仓库里同类配方要一起看**：只检查自己正在改的那个，会漏掉它和邻居的差别。

2026-11-28 把 ci.yml 的十三个 job 逐个核对了一遍，十一个通过、两个这台机器验不了。
在全新 `git clone` 里跑的是九个：`check`、`cross`、`isolate`、`docs`、`race`（`just test-race`）、`stress`、`xcheck`、`jinja-diff`、`xcheck-parts`（后者的四个配方 `xcheck-pre`/`-quant`/`-rope`/`-fixture` 各跑一次）。
其中 `stress` 用的是 `just fixture` 造出的 `.cache/stress.gguf`，输出 `no races, no 5xx, active returned to 0, 3 cancelled`——取消计数非零，所以它确实测到了取消路径，不是「什么都没测到就说 ok」；`xcheck` 比对了 39 个张量。
另两个在主仓跑：`prek`（`just hooks`，未改写任何文件）与 `commits`（`just commits`）。
验不了的两个是 `docker`（这台机器没装 docker）和 `test-darwin`（需要 macOS）。

2026-11-29 复跑了 `stress`，这是九个里唯一一个此前只有 11-28 一次读数的：
`just MODEL=.cache/stress.gguf stress` 输出 `ok -- no races, no 5xx, active returned to 0, 3
cancelled`，与上面记的那一行逐字相同。三条判据（无 DATA RACE、无 5xx、active 归零）都满足，
且 `3 cancelled` 非零，所以它确实打断了请求而不是什么都没测到就报 ok。

同一轮里在全新 `git clone` 中跑过 `go build ./...`、`go test ./... -count=1`、`just check`、
`just docs`、`just hooks`、`just cross`（五个平台）、`just isolate`，以及四个免 checkpoint 的
cross-check（`xcheck-pre` 1200 输入、`xcheck-quant` 14750 值、`xcheck-rope` 8 组、
`xcheck-fixture` 18 键 21 张量），全部通过。

`just test-race` 在工作树里又单独跑了一次：13 个包全部 `ok`，`DATA RACE` 零命中，最慢的两个是
`internal/server` 53.284s 与 `internal/tokenize` 19.155s。这一条值得单独记，因为它要
`CGO_ENABLED=1`，而本仓唯一支持的构建方式是 `CGO_ENABLED=0`——所以它平时不在 `just check` 里，
是最容易长期没人跑的一个。

`just isolate`（`-count=2 -shuffle=on`）同样复跑通过：13 个包 `ok`，无 FAIL，最慢的是
`internal/arch` 12.548s 与 `cmd/orbix` 11.849s。配方不加 `-v`，所以种子没有打印——失败时它才会
出现在输出里，而没有失败就没有一个数字可记。

这条记录的用途是「上一次真跑过是什么时候、当时绿不绿」，不是「它们永远不会坏」——没有守卫，换机器就要重跑。写之前算错过一次：先写了「十二个全部通过」，而 13 减去两个验不了是 11，多出来的那个是我把 `prek` 和 `commits` 也算进了「在干净 clone 里跑」的那一组。

**"grep 找不到" 的三种不同原因，2026-11-29 一日之内各踩一次，每次都被误读成"这东西不存在"。**
(1) 单引号里的反引号被 shell 当命令替换，`grep -rn 'orbix run'` 变成先执行 `orbix`——报
`command not found` 到 stderr，stdout 是空的；(2) 范围写窄了，只查 `docs/usage.md`，而那条命令在
`docs/cli.md`；(3) 管道后续命令提前退出，grep 收到 SIGPIPE。三次都得到"零命中"，而零命中和"确实
没有"的输出完全一样。

正确做法是用 `grep` 工具而不是 shell 的 grep：它不经过 shell，所以没有引号与命令替换的问题，也不
受 SIGPIPE 影响。需要 shell 时，反引号内容用双引号包住并转义，或直接写不含反引号的片段。

判据：**一条"不存在"的结论落笔前，先确认那条命令本身跑成功了**——看 stderr、看退出码、看它到底
打开了几个文件。AGENTS.md 里有同一类的一条（`2>/dev/null` 吞掉整个循环的输出），这次的三个变体是
它的近亲。

**只读半句也会造成同样形态的误判，2026-11-29 踩了一次。** `docs/usage.md` 的 Docker 一节里有
"`scratch` has no certificate store" 这个短语，我据此认为文档在说镜像没有 CA 证书，去查
`Dockerfile` 发现第 65 行确实复制了 `ca-certificates.crt`，几乎要报「文档与实现不一致」。实际
整句是 "`scratch` has no certificate store -- **so without it** every span fails with
`x509: certificate signed by unknown authority`"，讲的是一个容易忽略的坑，而 Dockerfile 正是
按它做的。

漏读的部分就在同一个句子内：我看到的是关键词命中的那一截，不是那句话。判据：**结论落笔前，把那句
话从主语读到句号**，尤其注意 "so"、"because"、"without" —— 这些词之后才是方向。"没有 X" 和
"因为没有 X，所以要 Y" 在 cut 掉后半句之后长得完全一样。

**管道吃退出码：2026-11-29 之内踩了三次，三次都差点写成缺陷。** 第一次是
`... | grep -E "..." ; echo exit=$?`，读到的是 `grep` 的状态；第二次是
`orbix serve ... 2>&1 | tail -3; echo exit=$?`，读到的是 `tail` 的状态；第三次是
`orbix help nosuch 2>&1 | head -2; echo "exit: $?"`，读到的是 `head` 的状态——报 exit 0，
于是「`orbix help nosuch` 打印错误却返回成功」这条看起来像真的不一致，去读代码反而发现
`helpFor` 的 default 分支一直返回错误。去掉管道直接跑，退出码是 1，缺陷不存在。

三次里有两次的结论是「产品有 bug」，实际都是测量错误。第一次尤其说明问题：我当天早些时候
刚在同一份提交信息里记过这件事。第三次的新形态是 `| head`：它比 `grep`/`tail` 更容易被
当成「只是截几行看看」，而截取和读状态在同一行里，就会把截取工具的状态当成被测程序的。

正确写法是**先落文件再读状态**，中间不经过任何管道：

```bash
orbix serve --model M --addr 127.0.0.1:19395 >/tmp/out.log 2>&1
echo "exit=$?"          # 这里读的是 orbix 自己
cat /tmp/out.log
```

要同时看输出与状态又不想落文件，用 `set -o pipefail` **并**把管道放在子 shell 里读：

```bash
( set -o pipefail; orbix serve ... 2>&1 | tail -3 ); echo "exit=$?"
```

判据不是"记得别用管道"——那条已经写在 AGENTS.md 里而照样失效——而是**凡是报"某命令 exit 0"之前，
先问这一行里 `$?` 属于谁**。一行里有几个 `|`，就有几个可能被读错的对象。

**服务端的错误响应面探测过一遍，2026-11-29，没有发现缺陷。** 用 `serve` 打十五种输入：
缺 `Content-Type`、空 body、未知路径、错误方法、坏 JSON、`max_tokens` 的 0/负数/超大、
`n` 的 2/9、`stream` 配 `n=2`、`temperature` 的 -1/3、`top_p` 的 0/2/-0.5、`tools` 形状错误、
`tool_choice` 无 `tools`、42 token 的 prompt。全部返回预期状态码，错误消息带具体数字与字段名
（`max_tokens must not be negative, got -1`、`n must be at most 8, got 9`、
`top_p must be between 0 and 1, got 2`、`this request needs 2048 KV cache blocks of 16 positions`）。

两处看起来像问题、读过代码后确认是有意的：

- **不带 `Content-Type` 也照常处理**（200）。`server.go` 有一段专门论证这个不对称：媒体类型只
  声明字节是什么，不改变解析；拒绝它会让 `curl -d`（它设的是
  `application/x-www-form-urlencoded`）这种最常见的示例写法失效。代价也写了——跨源页面发
  `text/plain` 是不触发预检的"简单请求"，能让服务器生成但读不到回复，实测 `--max-active 2` 时
  六个请求被接受、共生成 240 token——结论是"保留宽松是决定"，关闭方式是绑 loopback 或前置鉴权。
- **`tool_choice` 没有 `tools` 时被忽略**（200），与 OpenAI 一致。

`docs/usage.md` 那一节（`code`/`param` 的语义、415 与 400 的分工、503/400 的重试差异）已经把
这些讲清了，所以这条只作为"探过、没坏"的记录，不下新结论。

**守卫依赖三种外部命令：`go`、`just`、`git`。它们在命令不在时的行为，2026-11-29 逐个验过。**

`internal/arch` 里**没有任何 `t.Skip`**，所以问题不是"静默跳过"，而是"依赖缺失时是红还是假绿"。三个都对：

- `TestEveryRecipeHasASummary`（当时是另一条同主题的守卫）用 `exec.Command("just", "--list")`，`just` 不在时是 `t.Fatalf`，消息开头
  为 `just is not available`，末尾给出安装办法并说明「本仓每道门槛都是 just 配方」。把 `just` 从 PATH 里
  摘掉实测：FAIL。这条正是 `test-darwin` job 里那两段注释的由来——它曾是 `t.Skip`，于是 macOS job 在
  没有验证过 justfile 任何一条的情况下报绿。
- `TestDocsExplainTheirVersionMarkers` 用 `git tag --list`。本仓有三个 tag，把 `docs/models.md` 里的一行
  从 `v0.1.0` 改成 `v0.0.1` 后它报 `marks a row v0.0, which is at or below the newest tag (v0.3) but
  has no tag of its own; either the marker is wrong or the release was never made`——把两种可能都说出来
  了，而不是只报"数字不对"。
- `docsymbols_test.go`、`flagdocs_test.go`、`longfuncs_test.go` 走 `go doc` / `go run`，`go` 在跑测试时必然
  存在，这一条无从单独验。

判据：**一条依赖外部命令的守卫，"命令不存在"和"检查通过"必须输出不同的东西。** 前者应该红并说清缺什么，
后者才可以绿；`t.Skip` 把两者合并成同一个绿。

### `just check-guard` 做的是这件事，2026-11-29 复验了两条

上面所有"改坏文档看守卫红不红"的实验，现在由
`just check-guard <doc> <pattern> <replacement> <guard>` 一行完成：它先确认 pattern 在文档里真的
命中（落空就退出码 2，因为改不动文档的"验证"什么都证明不了），再按函数声明找到测试所在的包并跑它，
最后报 RED 还是 GREEN。找不到测试声明也退 2——`go test -run` 匹配不到任何测试时退出 0，不查这一条
就会把"守卫不存在"读成"守卫通过"。

2026-11-29 用它复验了 `AGENTS.md` 里两条计数守卫，都是 RED：

```text
just check-guard AGENTS.md '14 种格式、14750 个值' '14 种格式、14751 个值' \
  TestAgentDocQuantCrossCheckCountMatchesTheCorpus      -> RED
just check-guard AGENTS.md '8 组参数' '9 组参数' \
  TestAgentDocRopeCrossCheckCountMatchesTheCorpus       -> RED
```

这两条守的是"交叉验证覆盖了多少个值、多少组参数"，数字只在这两处与世界对账，写错不会有别的工具发现。

**搜完整消息文本会得出"没有测试"，而测试断言的是片段。** 2026-11-29 认为 `run --ctx` 的
拒绝消息在骗人：它说 "going beyond it needs rope scaling in the model file, and this one does
not carry it"，而 rope 表由 `newRope(cfg, cfg.ContextLen)` 构建，与 `rope.scale_linear` 无关，
所以带 scaling 的模型也该被同样拒绝。查过有没有测试守这条消息：

```text
grep -rn "does not carry it\|past this model's trained" --include=*_test.go .   -> 0 hits
```

零命中，于是按"没有测试"改了消息。`just check` 立刻红了两条已有测试
（`TestRunRefusesContextPastTheTrainedWindow`、`TestRunRefusesContextAndPromptThatDoNotFit`），
它们断言的是 `strings.Contains(err, "rope scaling")` —— 消息里的一个片段，不是整句。
换成搜片段：`grep -rn "rope scaling" --include=*_test.go cmd/orbix` 有 **3** 处。

改动已整体撤销。真正的问题是判断错了而不是消息错了：rope scaling 的模型文件本身声明更大的
`context_length`，`cfg.ContextLen` 因此更大，rope 表也跟着大——`Options` 里根本没有 ctx 字段，
这层关系不在消息里而在配置加载里。

判据：**"这条消息没有测试"要先搜它的关键名词**，`rope scaling`、`--ctx`、`rotation table` 这类
会出现在断言里的词。搜整句只在你记得写这一句的人怎么拼时才管用，而断言通常是别人后加的、
按片段写的。

### 覆盖率清单的两份分解加起来不等于总数，2026-11-29

`just coverage` 的注释和 `AGENTS.md` 的 `just coverage` 一行都在讲"还剩哪些函数是 0%"，而且讲法不同：

- `AGENTS.md` 说「剩的六个是三个 `main`（测试调不到）和 scripts/count.go 的四个辅助函数」；
- justfile 的注释说「Two of the six remaining are `main` in cmd/orbix and scripts/genfixture」，
  下一句又说「The other four are scripts/count.go's own helpers」。

第二份加起来是 2 + 4 = 6，第一份是 3 + 4 = 7，而它自己写的总数是六。
`count.go` 自己的 `main` 同时落进了两个分组——`just coverage` 印出来的清单是
`cmd/orbix/main.go:main`、`scripts/count.go:main`、`scripts/genfixture/main.go:main`
以及 `count.go` 的 `printTable`、`printLong`、`relTo`，六个。所以 AGENTS.md 那半句是错的，
justfile 那半句是对的，而**没有任何东西读过其中任何一份**。

修的是 AGENTS.md 那一句（改成「三个 `main`」+「count.go 的另外三个函数」），并补上
`internal/arch/coverageclaim_test.go` 的 `TestCoverageClaimsMatchTheUncallableFunctions`：
它不跑覆盖率，而是从树里数出**测试够不到**的函数——`main`，加上没有 `_test.go` 的包里的每一个函数——
再把两份文档的三个数和这个集合对账，外加"两份加起来的和等于它们各自写的总数"。

两处注入，都 RED：

```text
AGENTS.md  三 -> 四   -> splits 6 functions into 3 `main` and 4 more in count.go; that is 7, not the 6
justfile   four -> five -> the justfile names 2 and 5 functions; that is 7, not the 6 it says remain
```

两条限制写在该测试的注释里：这条守卫只看能从树里静态判定的那部分，所以它是 `just coverage`
输出清单的**子集**——一个有测试的包里没人调用的函数仍是 0%，它不会发现；另外它读的是两份文档的
措辞，改写句子会让它报"读不出那个数了"而不是"数字不符"，这是有意的，因为后者会被误读成算术错。

顺带把这一节的尺寸表更新了一次：新增的测试文件让 `internal/arch` 的测试行从 3183 到 3536，
合计从 73105 到 73458，试/代比从 227.36 到 252.57。**这次更新是 `TestArchitectureReviewSizeTableMatchesTheCode`
自己报出来的**，不是有人记得去改——那正是那张表该有的样子。

### `just mutate` 的判定范围，2026-11-29

`just mutate` 原本只跑 `go test ./<pkg>`，并把「套件绿」读成「没有测试察觉这个翻转」。对一个被下游包依赖的包，这句话是错的，而且不是边角情形：

`internal/gguftest` 生成 llama、engine、server 测试所用的 GGUF 文件，而它自己的测试几乎不读那些权重的值。把 `isNorm` 里的 `return true` 翻成 `false`（这个函数决定一个张量拿到 1 还是伪随机值）之后，`go test ./internal/gguftest` 仍是绿的，而 `go test ./...` 在 `internal/llama` 与 `internal/server` 都失败。于是该函数两个位点都读作存活，读的人会把它记成「仓库测试的缺口」。

recipe 现在有 `SCOPE`：`pkg`（默认，快）与 `all`（全仓）。同一文件实测：

```text
SCOPE=pkg  internal/gguftest/gguftest.go: 2 candidate site(s), tests from ./internal/gguftest
  line 484: SURVIVED / line 487: SURVIVED    -> 2 of 2 survived
SCOPE=all  internal/gguftest/gguftest.go: 2 candidate site(s), tests from ./...
  line 484: caught   / line 487: caught      -> 0 of 2 survived
```

**全仓范围有它自己的假象。** `SCOPE=all` 会跑 `internal/arch`，那里的观众守卫按行数比对文档，而 `return true` 与 `return false` 字符数不同——一次翻转若改变了文件里某些被统计的量，就能让尺寸表守卫失败，报出 `caught`。这一轮踩了一次：`internal/server/server.go` 的一个翻转读作 caught，失败的却是 `internal/arch` 说「the document says 3536 test lines, measured 3694」，而那个数是我新增一个测试文件造成的、与翻转无关。基线先绿、再看失败的包是哪个，才能把 `caught` 读成「这个翻转被抓住了」。

修好尺寸表后串行复验：`server.go` 的 2028 与 3574 两条在全仓范围下**确实存活**，与文档原有记载一致。这也说明上一轮「跨包测试能抓 gguftest」不能推广到 server.go——那是 fixture 包的特性，不是通则。

另一个坑：**`just mutate` 不能并发跑。** 它临时改写源码并跑全套测试，两个实例同时跑会互相看到对方的注入。这一轮先并行跑了两个 mutate，那批 `caught` 全部作废，重做了一遍。

守卫是 `internal/arch/mutatescope_test.go` 的两条：一条读 recipe 文本，确认 `SCOPE` 走的是 `{{SCOPE}}` 插值而不是 `${SCOPE}`（`env()` 声明不会导出成 shell 变量，实测 `SCOPE=all` 因此静默退回窄范围）、`all` 分支同时指向 build 与 test、非法值 `exit 2`；另一条真的用 `SCOPE=not-a-scope` 跑配方并断言退出码是 2。三条注入（改回 `${SCOPE:-pkg}`、删掉 `all` 分支、把兜底改成静默回退）分别变红，其中第三条正是静态读文本会漏掉的那种——文本在、但不生效。

### `just check-guard` 从没被真正跑过，2026-11-29

`internal/arch/checkguard_test.go` 把那个配方守得很细：不写死包路径、不插值 `{{...}}`、`grep -cF "=== RUN   ${guard}"` 的确切形态、`set positional-arguments` 在场、以及发现用的正则能匹配树里每一条测试声明。全是**读文本**。没有任何一条测试执行过这个配方。

先把四个退出码分支手工验了一遍，都对：

| 场景                           | 退出码 | 输出                                      |
| ------------------------------ | ------ | ----------------------------------------- |
| 守卫真的察觉（改坏它会读的数） | 0      | `RED after breaking it -- <name> notices` |
| 守卫读不到这次改动             | 1      | `GREEN ... has no teeth`                  |
| pattern 在文档里落空           | 2      | `the substitution would be a no-op`       |
| 守卫名没有任何文件定义         | 2      | `no _test.go file ... defines <name>`     |

`ran < wanted`（编辑已做、但有包没执行到）那条也实测可达：`TestRenderChatPrompt` 同时定义在 `cmd/orbix` 与 `internal/engine`，给 `internal/engine` 塞一个未定义符号后，配方报 `the guard ran 1 time(s) across 2 package(s)` 并退 2——**编译失败不会被读成 RED**。

然后补了 `TestCheckGuardRecipeReportsBothVerdicts`，真的调用 `just` 并断言四个退出码。选 `AGENTS.md` 的 xcheck-quant 计数句配 `TestAgentDocQuantCrossCheckCountMatchesTheCorpus`，因为一次完整 RED 实测 0.38 s，能进普通套件；慢的主体就只好加门禁，而加门禁的守卫等于不跑。

**注入时发现自己的断言过窄。** 先把 `if [ "$before" -eq 0 ]` 那段 no-op 拒绝删掉，测试红了，但报的是措辞不符——因为后面 `if cmp -s "$doc" "$backup"` 也拦得住，退出码仍是 2。把两处拒绝全部删掉后才是真红：配方对一份**根本没被改动**的文档报 `GREEN ... has no teeth`。所以这两处保护缺一不可，而只断言退出码 + 一条宽容的措辞检查（`no-op` 或 `changed nothing`）才既抓得住又不误报。

第三条注入（删掉「没有文件定义这个守卫名」的拒绝）退的也是 2——被 `ran < wanted` 兜住，因为 0 个包、0 次运行。这说明两条防线真的叠在一起：守卫名找不到时，即使前一道被删，运行计数那道仍会拒绝。

**这个配方能担保的范围比它读起来窄。** 拿 `TestRenderChatPrompt` 去验 AGENTS.md 里一句与它无关的话，它报 GREEN「没有牙齿」——那是**正确的**回答（这个守卫确实读不到那次改动），但也是假警报的形状，因为那句话由另一个守卫在读。配方只能担保「这一个具名守卫，对这一次编辑」；分辨该用哪个守卫是调用者的事，测试里写明了这条边界而不是假装能测。

### `just skips` 的门禁计数是第二处没人复算的数，2026-11-29

`docs/models.md` 的阶梯表按「设了几个门禁 → 跳过几个测试」读。那个「几个门禁」由 `just skips` 打印，而配方里的两个事实都是**手写**在 justfile 里的：十四个变量名，和 `printf 'gates set: %d of 14'` 里那个分母。

已有的 `TestModelsDocStatesTheSameGateCount` 只比对 **models.md 引用的那句话**与模块里的 `modelGateEnvVars`，从不看 justfile。两处实测：

```text
把 justfile 里的 of 14 改成 of 99         -> go test ./... 全绿
从扫描列表删掉 CODER_MODEL                -> 全套仍绿
  CODER_MODEL=/tmp/x.gguf just skips      -> gates set: 0 of 14   （正确是 1 of 14）
```

第二条不是数字不好看，是**静默少算**：一台有 code checkpoint 的机器会报少一个门禁，而它旁边的 `skipped: M` 属于阶梯表的另一行。读者照着选行，正是那张表要防的事。

修法是 `internal/quant/skipsrecipe_test.go` 的 `TestSkipsRecipeScansEveryGateVariable`，复用了同一个包的 `modelGateEnvVars`——两侧用同一个来源，就不会朝两个方向漂。查三件事：扫描列表缺了谁、多了谁、分母与模块读到的个数是否一致。

写这条测试时被自己的正则抓了两次。第一版 `([A-Z][A-Z0-9_]*_MODEL|MODEL_[A-Z0-9_]+)` 漏掉裸 `MODEL`（它不带 `_MODEL` 后缀），守卫立刻报「does not count MODEL」。放宽成 `([A-Z][A-Z0-9_]*)` 后又抓到 `EXIT` 和 `SKIP`——那是 printf 格式串与 `grep '^--- SKIP'` 里的词。最后改成只读 `for v in ... ; do` 之间那段：那段里的每个字段按构造就是变量名，不用猜形状。

三条注入全红：分母改 99、删 `CODER_MODEL`、加 `MADE_UP_MODEL`（第三条同时报「counts MADE_UP_MODEL, which no test reads」与「scans 15 ... reads 14」）。

### `just clean` 与 `.gitignore` 是同一份清单写两遍，2026-11-29

配方自己的注释说「this list mirrors that one」。没有任何东西比对它们，所以往 `.gitignore` 加一个产物模式而不加对应的删除行，结果是那个文件被 git 忽略、永远留在磁盘上——正是 `.gitignore` 本来要避免的结局。

注释里已经记过一次同类事故：`coverage.html` / `coverage.txt` 被 `.gitignore` 的 `coverage.*` 忽略，而配方只删 `*.out`，于是可浏览的覆盖率报告留在了树里。实测 2026-11-29：把配方里 `find . -name 'coverage.*'` 那行删掉，全套测试仍绿，而仓库根的 `coverage.html` 能活过 `just clean`。

`internal/arch/cleanrecipe_test.go` 的 `TestCleanRecipeCoversEveryIgnoredArtifact` 按 `.gitignore` 的产物段逐条要求配方里有一条对应的删除。

**写这条守卫时，解析器自己错了两次。** 第一版按段头注释跟踪「当前是否在产物段」，而 `.gitignore` 的 `# Build output` 段被四行解释性注释劈开：

```text
# Build output
/bin/
# `go build ./...` writes the command's binary ... so it is
# ignored by name rather than left to be noticed.
/orbix
```

于是 `/orbix` 被算成不在产物段。注入「删掉 `@rm -f orbix`」时守卫**通过**了，我差点把它当成「这条已覆盖」记下来。改成按名字排除（模型文件、编辑器状态、`*.swp` 那些），其余全收——这个读法挺得住重新注释。

两处设计上的取舍写在测试里：它查的是**模式覆盖**，不是删除本身（`find` 跑错目录、`-delete` 失败的守卫它看不见，真正跑一遍配方会删掉工作区里的东西，不适合放进普通套件）；另外 `*.out` 不算覆盖 `coverage.*`，这个区分正是配方注释花了整段解释的那件事，当成更宽的扩展名去覆盖更窄的名字，就恰好会放过产生这条测试的那个案例。

三条注入全红：删 `coverage.*` 行、删 `@rm -f orbix`、往 `.gitignore` 加 `*.log` 而不加删除行。

### CI 与 Dockerfile 的 Go 版本从来没和 go.mod 对过，2026-11-29

`go.mod` 写 `go 1.27.0`，这个数字是**自守**的：泛型方法是 1.27 的特性，把那行改成 1.26，`go build` 立刻拒绝——实测 `generic method requires go1.27 or later (-lang was set to go1.26)`。

但同一个版本还写在另外十三个地方，那些地方不被编译：`ci.yml` 十个 job 各一个 `go-version: "1.27"`，`release.yml` 两个，`Dockerfile` 的 `FROM golang:1.27`。实测把 `ci.yml` 里十处全改成 `"1.20"`，`go test ./...` **全绿**——仓库自己的套件会心甘情愿地放行一个构建不了自己的 workflow，而失败要等到推送之后落在 runner 上。

`internal/arch/goversion_test.go` 的 `TestEveryGoVersionDeclarationAgreesWithGoMod` 读 `go.mod` 的语言版本，再逐条比这三个文件里的声明。四条验证：

| 改动                                | 结果                   |
| ----------------------------------- | ---------------------- |
| `ci.yml` 十处 → `"1.20"`            | 红，逐条报出           |
| `Dockerfile` → `golang:1.21`        | 红                     |
| `ci.yml` → `"1.28"`                 | **绿**                 |
| `Dockerfile` → `golang:1.27-alpine` | 绿（变体后缀正确解析） |

判据是「**不低于** `go.mod`」而不是相等。一个 job 故意钉更新的工具链是正当选择，把它判红只会逼人削弱 pin 而不是去想过这件事。同一个理由让 Dockerfile 的 tag 走同一条比较：`golang:1.27` 写的是 minor，`go.mod` 写的是完整版本。

还有一条兜底：某个文件里读不到任何声明时测试报错，而不是默默通过——pin 换了写法要在这里补上，不是删掉检查。版本号解析失败时按 0 处理（比任何真实的 `go.mod` 行都旧），所以一个 `$( {matrix} )` 表达式落在版本字段里会响，而不是悄悄过。

### CI 调用的配方从没和 justfile 对过，2026-11-29

`internal/arch/recipes_test.go` 读 `ci.yml`，但只数顶层 job 键——它从不看一个 job 跑的是什么。所以配方改名或拼错之后，workflow 会调用一个 justfile 里不存在的东西，本地毫无察觉，失败落在 runner 上的 `Justfile does not contain recipe`。实测 2026-11-29：把 `ci.yml` 里 `$(just skips)` 改成 `$(just skips-typo)`，`go test ./...` 全绿。

和上一轮的 Go 版本是同一种形状：事实写在一个不被编译的文件里，本地套件是唯一可能发现它的东西，而它没在看。

`internal/arch/cirecipes_test.go` 的 `TestCIInvokesOnlyRecipesThatExist` 把两个 workflow 里的每个 `just <recipe>` 对 just 自己列出的配方名校一遍。名字由命令给出而不是解析 justfile：这个名字是 just 说了算的。

**写这条守卫时，三段散文和一处 GitHub 表达式先后把它带偏。** 第一版扫整个文件，报出三个不存在的配方：

```text
ci.yml     calls `just is`         <- "just is the entry point for every command"
ci.yml     calls `just github`     <- `just RANGE="origin/${{ github.base_ref }}..HEAD" commits`
release.yml calls `just inspected` <- "not just inspected"
```

前两个和第三个改成只扫 `run:` 行（含块标量的正文）之后就消失了。`github` 那个不行：`just RANGE="…"` 是 just 的变量形式，而它的值里带空格和引号，`[A-Z_]+=\S+` 停在第一个空格，把 `github.base_ref` 当成了配方名。改成按完整的 shell 词匹配赋值——裸值或成对引号，引号内允许空格。带连字符的 flag 靠「配方名必须以小写字母开头」排除：Go 的 regexp 没有否定前瞻，但 `-` 匹配不上 `[a-z]`。

参数不做检查，理由写在测试里：workflow 传的参数含 `${{ github.base_ref }}`，那个表达式在 GitHub 替换之前不是合法 just 语法，钉住它换不到多少东西。

两处注入：`ci.yml` 的命令替换里改成 `skips-typo`、`release.yml` 的 `run: just check` 改成 `check-release`，都红。

### 一条注释说「该报警」，代码却在跳过它，2026-11-29

`cmd/orbix/cli_test.go` 的 `TestVersionJSONReportsCgoConsistently` 比对 `version -json` 里的两个 cgo 字段。注释写得很明确：

> The test binary is built the same way the package is, so build info is present; if it ever is not, the assertion below should say so rather than pass vacuously.

而代码是 `t.Skip("this build carries no CGO_ENABLED setting, ...")`。**skip 就是它自己说的那种 vacuous pass**：`go test` 报运行成功，那一行只是被列进跳过清单，没有人读。

改成 `t.Fatalf`，与 `TestEveryRecipeHasASummary` 的前身从 skip 改成 fatal 的先例同一个理由——一个在不该跳过时闭嘴的守卫，等于没有守卫。

判别力用对照实验证明。在 `version.go` 里把设置 `CgoEnabled` 的那段删掉（字段带 `omitempty`，于是它回到 nil），同一个注入分别跑新旧两版：

```text
旧版（t.Skip）  --- SKIP: TestVersionJSONReportsCgoConsistently   PASS
新版（t.Fatalf） --- FAIL: ... FAIL
```

一红一绿，说明改动的确改变了这件事的结论，而不是把一条一直绿的测试改写成另一条一直绿的测试。

这条是这一轮唯一站得住的发现。另外两条被证伪，都记下来，因为它们看起来同样像缺口：

- **CI 的「verify no CGo」循环在 `bin/orbix-*` 无匹配时会静默退 0？** 不会。bash 默认把未匹配的 glob 留作字面量，所以循环执行一次、`f="bin/orbix-*"`、`go version -m` 失败、`failed=1`、退 1。我在 `/tmp` 里空目录复现，`::error::bin/orbix-* was not built with CGO_ENABLED=0` 加退出码 1。**先怀疑自己推的机制，再怀疑配方**——这条与 AGENTS.md 里「先怀疑检查工具本身」同一类，只是这次被怀疑的是我的推理。
- **十个 shebang 配方里有缺 `set -euo pipefail` 的？** 没有，实测十个全有。

### 三处 `t.Skip` 是死代码，2026-11-29

`internal/tokenize/roundtrip_test.go` 的 `TestInvalidByteRunsBecomeReplacementRunes` 里有三处 `t.Skip`，理由都是「the fixture has no piece for byte 0xXX」。这个理由不成立：`bpeFixture` 用 `gguftest.Model{TokenizerModel: "gpt2"}`，而 `gguftest` 除非显式设 `NoBytes`，否则一定写出全部 256 个 byte piece。实测确认 0xEF、0x4D、0xE4、0xB8、0xAD 全在。

所以那三处是真死代码——但「不可达」不等于「无害」。它们把「fixture 坏了」这件明确的事，写成了「这个用例不适用」。上一轮那条 `TestVersionJSONReportsCgoConsistently` 是同一形态，这轮换了个理由继续出现。

改成 `t.Fatalf`，判别力做了一次对照实验。往 `bytePieces()` 里把 0xEF 那一项换成 0x00 的副本（于是 0xEF 没有 piece），同一注入跑新旧两版：

```text
旧版（t.Skip）   --- SKIP: TestInvalidByteRunsBecomeReplacementRunes   PASS
新版（t.Fatalf） --- FAIL: ... the fixture has no piece for byte 0xEF   FAIL
```

第一次注入写错了：`ps[:255]` 去掉的是 index 255（0xFF），不是 0xEF，于是新旧两版都 PASS，看起来像「改动没有判别力」。`bytePieces` 按 index 顺序生成，要删哪个 byte 得按它的 index 删。

数字随之变化：树里的 `t.Skip` 站点从 73 降到 70，仍是 25 个文件。`TestArchitectureReviewStatesTheSkipCounts` 报出来的。

**剩下六处这类 skip 是正当的。** `roundtrip_test.go` 里还有 `is not a byte-level vocabulary` 与 `MODEL and QWEN2_MODEL are the same file` 两种，它们看的是**环境变量指向的 checkpoint 的属性**，不是本仓 fixture 的常量——一台机器上的 `MODEL` 是不是 byte-level 词表，这里决定不了。判据是「这个条件能不能由本仓的代码决定」：能，就该失败；不能，才该跳过。

### 又三处 `t.Skip` 是死代码，2026-11-29（第二轮）

上一轮清掉 `roundtrip_test.go` 的三处之后，把剩下的 skip 按理由分了类，另有三处同样看的是**本仓 fixture 的属性**：

| 位置                                                             | skip 理由                                            | 实测                                                |
| ---------------------------------------------------------------- | ---------------------------------------------------- | --------------------------------------------------- |
| `stream_test.go` `TestStreamDecoderSingleToken`                  | the fixture has no piece for `▁the`                  | `gguftest.DefaultVocab` 里就有这一项                |
| `tokenize_test.go` `TestEncodeAddsTheDummyPrefixUnconditionally` | this fixture does not use a SentencePiece vocabulary | `newTestTokenizer` 建的词表 `addSpacePrefix = true` |
| `tokenize_test.go` 控制标记那个测试                              | the fixture vocabulary has no control pieces         | 实测 2 个                                           |

三处都改成 `t.Fatalf`。前两处的判别力用注入各自验过：

```text
从 DefaultVocab 删掉 ▁the          -> FAIL: the fixture has no piece for "▁the"
把 newTestTokenizer 的 addSpacePrefix 置 false -> FAIL: built a vocabulary without add_space_prefix
```

第三处**没能**用同样的方式单独验证：把 `tok.types[1] = Control` 那两行删掉之后，同一个测试先红在另一条断言上（`Decode of two adjacent markers = "<s><s>", want empty`），所以那次注入证明不了 skip 分支的判别力。它仍然算有据可依——`controls == 2` 是实测的，而这个测试与 `newTestTokenizer` 之间没有别的输入——但这两件事的强度不同，写在这里而不是混为一谈。

数字：skip 站点 70 → 67，测试文件 25 → 24（`roundtrip_test.go` 之外，`tokenize_test.go` 仍在这个计数里，只是站点少了）。由 `TestArchitectureReviewStatesTheSkipCounts` 报出。

### 又三处 skip 押在「token 不够」上，而 fixture 保证够，2026-11-29（第三轮）

`internal/engine/engine_test.go` 三处 skip 的理由是生成的 token 太少。三处的 fixture 都带 `NoEOS: true`——`loadModelPath` 直接建的就是它，第三个用例自己写的也是它。`NoEOS` 的定义就是把 EOS 写成词表外的哨兵，于是生成**必然**跑满预算：

| 测试                                   | 预算 | 实测                                       |
| -------------------------------------- | ---- | ------------------------------------------ |
| `TestStopTokenIsNotDeliveredOrCounted` | 6    | 注释记着 `[107 342 184 107 342 184]`，六个 |
| 另外两处                               | 3    | 探针实测 `tokens=3 reason=length`          |

`TestModelEOSStopsGeneration` 的注释甚至写着 stop 是「deterministically, on any weights」——而它下面三行就是一个「token 可能不够」的 skip。

三处改成 `t.Fatalf`。

**这次的判别力证据比前两轮弱，写清楚区别。** 前两轮的改动都有注入对照：注入让条件成立，旧版 SKIP+PASS、新版 FAIL。这三处没有——去掉 `NoEOS` 之后那个 fixture 在预算内依然没命中 EOS，`len(full)` 仍是 3，新版照样通过。所以支持这三处改动的证据是「`NoEOS` ⇒ 跑满预算」这个机制，加上上面两次实测读数，不是一次注入。两者强度不同，混在一起写会让后来的人以为这里也验过。

（写探针时还错了一次：在 `e.Pump()` 之前 `range` 事件 channel，直接死锁，60 秒后被挪到后台。探针文件已删。）

### 五条门槛本轮实跑（2026-11-29）

这几条不并进 `just check`，各自有独立配方，也就最容易长期没人跑。本轮把它们全部执行了一次，输出逐条记在这里：

```text
just cross          5 targets built: linux/amd64, linux/arm64, darwin/amd64,
                    darwin/arm64, windows/amd64; each passed the recipe's own
                    CGO_ENABLED=0 readback. Spot-checked three artifacts with
                    `go version -m`: linux/amd64, windows/amd64.exe and
                    darwin/arm64 all report CGO_ENABLED=0 next to their GOOS/GOARCH.
just xcheck-fixture 18 metadata keys, 21 tensors, 0 differences
just xcheck-pre     10 families, 1200 inputs, 1200 agree, 0 differ
just xcheck-quant   14 formats, 14 agree, 0 differ, 14750 values
just xcheck-rope    8 cases, 8 agree, 0 differ
just jinja-diff     1016 cases compared, 1003 agree, 4 diverge by design,
                    9 refused as designed, 1 skipped (Jinja2 itself rejects
                    gemma2-it.jinja's system role)
```

每个数字与本节「复算清单」里记的期望值一致，没有一处过期。`jinja-diff` 的那条 skip 值得单独看一眼：它是**对照方**表达不了这个模板，不是本仓渲染出错——Jinja2 自己抛了 `System role not supported`，脚本把它计为 skip 而不是 pass 或 fail，这个区分是对的。

`cross` 的产物留在 `bin/` 下，五个都被 `.gitignore` 的 `/bin/` 覆盖，工作区仍然干净。要做的是「跑过并记录输出」，不是「新增守卫」——这五条的判据都是外部实现给出的数字，本仓写一条测试去复述那些数字只会多一处会过期的地方。

### 三条观察里的数字全部过期，2026-11-29

尺寸表有三段编号观察，它们重复了表里已经有的数字，而**没有一个有守卫**。逐条复算：

| 观察 | 文档写的                                                        | 实测             |
| ---- | --------------------------------------------------------------- | ---------------- |
| 1    | `tokenize`+`chat` 合计 8170 行，是 `kernel`（705 行）的 11.6 倍 | 8603、718、12.0  |
| 2    | quant 4.14、kernel 2.86、engine 2.93                            | 4.48、3.09、2.96 |
| 2    | tokenize 1.46、chat 1.60、gguftest 0.46                         | 1.49、1.58、0.54 |
| 3    | `cmd/orbix` 的 **100** 个顶层函数                               | 84               |

第三条最值得看：差 16，不是舍入漂移，是一个从没被复算过的数。照那句估 CLI 规模的人会以为命令层比实际大五分之一。

`internal/arch/observations_test.go` 的 `TestArchitectureReviewObservationsMatchTheTable` 让这三段读 `count.go` —— 表格自己的复算命令 —— 而不是复述数字。两边于是变成同一次计算的两次应用，重写任何一侧都不会自己跟自己对上。

三条注入全红：把 8603 改回 8170、把 84 改回 100、把 quant 的 4.48 改回 4.14。

写这条守卫时犯了两个错，都是同一类：`sizeCounts` 没有 `path` 字段，我按 `.path` 取路径，编译失败；修好后正则的捕获组索引又错位 —— 观察 2 的 pattern 有 **12** 组（包名与数字交替），我按 8 组去取，于是拿 `"kernel"` 这个字符串当比值去解析。

### `just test-race` 与 `just isolate` 本轮实跑，2026-11-29

这两条同样不进 `check`，本会话此前也没跑过：

```text
just test-race   64s, 13 packages ok, 0 DATA RACE (server 53.2s, tokenize 19.4s)
just isolate     46s, 13 packages ok, -shuffle=on -count=2
```

两条都退出 0。`test-race` 慢在 `internal/server`（53 秒）与 `internal/tokenize`（19 秒），与文档里记的量级一致。

### 本轮没找到缺口，验过四件事，2026-11-29

前几轮每次都能找到一处无守卫的事实。这一轮扫了 `docs/` 里剩余的可复算数字和几条既有守卫，四处都验完了，没有发现新的：

**1. `pre.go` 的「34 个预分词族」。** 上一轮补的三段观察守卫没有覆盖这个数，所以它看起来是同一类缺口。实测 `preFamilyOf` 有 34 个 `case pre*`，正确。

**2. `docs/cli.md` / `configuration.md` / `usage.md` 里的数字。** 用 `[0-9]+ 个 (flag|命令|参数|子命令|endpoint|行)` 扫，三份文件零命中——它们的数字是计时、内存这类**快照**，按 AGENTS.md 「快照不设守卫」的规则本就不该有一条。

**3. `AGENTS.md` 里「6 个命令」与「8 个命令」并存。** 前者在引号内，是引用改之前的旧文本（同一句里解释了为什么改），不是自相矛盾。`4056` 行非测试代码实测仍是 4056，`TestAgentDocCLIScaleMatchesTheTree` 有效。

**4. 守卫被改写时报什么。** AGENTS.md 要求守卫「在文档被改写时报『读不出那个数了』，而不只是报数字不符」。把 `**8** 个命令（` 改成 `**8** 条命令（` 之后：

```text
recipes_test.go:234: AGENTS.md no longer states the CLI scale as
"**N** 个命令（…）、**M** 行非测试代码"; restore that shape or update this pattern
```

报的正是那一条，不是「数字不符」。

顺带核对的两项：`internal/arch` 的 38 条守卫全部 PASS，零 FAIL 零 SKIP；文档引用的 21 个提交哈希全部存在（`TestReviewedCommitsExist`）。

**一轮没找到缺口也是结果。** 把它写下来，是因为下一个人读这份记录时会想知道哪些方向已经扫过、结论是什么——而不是把同样的四处再验一遍。

### 三处存活数经干净复测确认，2026-11-29

第 2 轮并行跑过两个 `mutate`，得到 `engine.go 0/12`、`prefix.go 0/6` 全部捕获——与本节记的 5 和 1 矛盾。那批结果当时就被判为作废（`mutate` 会临时改写源码并跑全套测试，两个实例互相看到对方的注入），但没有在干净基线上重测过。

这轮补齐了。基线先确认 13 包全绿，然后逐个串行跑：

```text
internal/engine/engine.go: 12 sites -> 5 survived (888, 922, 925, 928, 933)
internal/llama/prefix.go:  6 sites -> 1 survived (248)
```

与本节原本记的数字一致。五个 `engine.go` 位点全部落在 `emit` 的 select 三条臂上（写进缓冲区 / cancel 关闭 / deadline 到点），正是那段注释写明的「The cancel arm of that select is the one branch here without a test」；`prefix.go:248` 是 `entries[key]` 查不到时的 `return false`，而 `pick` 取自 `x.order`、`order` 与 `entries` 同步维护，所以不可达。

**这条记录的价值不在数字复现，而在它推翻了一个曾经像发现的读数。** 第 2 轮那批「0 存活」如果被当成结论写下来，会得出「engine 与 prefix 已被测试全部锁住」——一个比实际乐观得多的判断。当时只写了「作废重做」，现在有了重做的结果。

### AGENTS.md 的六个存活数全部复核完毕，2026-11-29

上一轮补了 `engine.go` 与 `prefix.go`。这轮把剩下的也跑了，全部在干净基线上串行执行：

| 文件                 | 记录           | 本轮实测                        |
| -------------------- | -------------- | ------------------------------- |
| `server/server.go`   | 20 位点 2 存活 | 2/20（2028、3574）              |
| `engine/engine.go`   | 12 里 5        | 5/12（888、922、925、928、933） |
| `llama/prefix.go`    | 6 里 1         | 1/6（248）                      |
| `gguf/scalar.go`     | 全捕获         | 0/4                             |
| `server/logprobs.go` | 全捕获         | 0/4                             |
| `chat/expr.go`       | 全捕获         | 0/3                             |

六项全部吻合。`server.go` 里存活的两个位点与 AGENTS.md 写的是同两个：2028 是 `streamOneChoice` 被忽略的返回值，3574 是 `send` 里 `json.Marshal` 失败。

要记的一点方法问题：这轮 `scalar.go` 与 `logprobs.go` 我又并行跑了。它们改的是不同文件、测的是不同包，实际没有互相干扰——但 `mutate` 的干扰来自「临时改写源码 + 跑全套测试」，两个实例只要有一个的测试范围覆盖到另一个正在改的文件就会串。这次没有覆盖，所以结果可用；判据是**两者改的文件是否落在对方的测试范围里**，而不是「并行就一定错」。

下一轮把最后三项也跑了：`chat/parse.go` 0/4、`tokenize/tokenize.go` 0/3、`tokenize/pre.go` 0/14，全部与记录一致。**AGENTS.md 里那九个存活数至此全部在干净基线上复核完毕，无一偏离。**

### 两项顺带验证，2026-11-29

复核存活数之外，这轮还验了两处一直没人碰的：

**1. 文档里的 `go test -run` 示例真的能匹配到测试。** `TestDocsCiteRealTestNames` 守的是名字在树里存在，而它注释里描述的那种失败是「`-run` 匹配不到任何测试，`go test` 仍然退出 0 并打印 ok」。两件事不同：名字存在不等于那条命令会跑到它。实测 `docs/models.md` 里的两条：

```text
go test -run '^TestGenerateReferenceInputs$' -v ./internal/llama/
  === RUN   TestGenerateReferenceInputs
  --- SKIP: TestGenerateReferenceInputs        (ORBIX_REFERENCE_DIR 门禁，文档有说明)
go test -run '^TestMatchesNumPyReferenceOnRealWeights$' -v ./internal/llama/
  === RUN   TestMatchesNumPyReferenceOnRealWeights
  === RUN   TestMatchesNumPyReferenceOnRealWeights/gemma3-270m
```

两条都跑到了。这一条不设守卫：要把每条文档命令都执行一遍，代价是跑整个套件，而能被 `-run` 匹配到这件事已经由名字存在性守卫间接保证了大半——一个真存在且有 `func TestX(t *testing.T)` 签名的名字，`-run` 不会匹配不到。

**2. `docs/configuration.md` 的默认值与代码一致。** `--addr` 那条写「`:8080` by default」，实测 `orbix serve -h` 报 `address to listen on (default ":8080")`。`--timeout` 的 3s 与 `--max-queued` 的 8x 没有逐条核对——它们是这一轮没扫到的部分，不写成「都验过了」。

### 代码侧这轮也扫了，四项都正常，2026-11-29

前几轮大多在文档与配方之间找缺口。这轮转去看引擎代码本身。

**1. `internal/engine` 在竞态检测下干净。** 覆盖率 96.5% 不说明并发正确，所以单独跑了一次：

```text
CGO_ENABLED=1 go test -race -count=1 ./internal/engine   ->  ok  34.066s
```

它已有 71 个测试，其中八个直接针对取消/并发（`TestCancelStopsASequence`、`TestQueueFullHoldsUnderConcurrentSubmit`、`TestPrefixCacheSharedWhileConcurrent`、`TestCancellationLeavesThePoolWhole` 等）。无竞态。

**2. `feedForward` 的 66.7% 仍是错误分支。** 那 33.3% 是四个 `MatVec`/`kernel` 调用的错误返回，与本节早已写下的判断一致（「那是它的错误分支，属于算术而不是信息」）。这轮读过代码确认没有新的可达分支被漏掉。

**3. `MaxTokens` 的两个边界都有处理。** `0` 被接受（`engine_test.go:215` 有测试，且注释解释了为什么三次拒绝里只有它通过）；负数在 `engine.go:418` 被拒。没有未定义行为。

**4. 三条文档↔代码守卫都是双向的。** `TestDocsCiteRealPaths`（路径）、`TestModelsDocListsEveryArchitecture`（架构表，代码→文档与文档→代码两个方向）、`TestDocsCiteRealTestNames`（测试名）——都是「两边任一侧改了另一侧会红」，不是只比一边。

这轮没找到新缺口。**把它写下来，是因为「这一轮验证了哪些方向、结论是什么」本身是下一轮的起点**——否则同样的四处会被再验一遍。

### 想给「注释点名的函数」做守卫，放弃了，2026-11-29

上一轮发现 `moeRowsFromBatch` / `moeRowsFromDecode` 在源码里已不存在，而三处注释与文档还在描述它们。那看起来该有个守卫：测试名有 `TestDocsCiteRealTestNames` 守、文件路径有 `TestDocsCiteRealPaths` 守，为什么「注释里点名的函数」没有。

试了三种判据，都不成立。

**一、注释里所有 camelCase 标识符，减去已声明的。** 851 个标识符、1372 次出现；减去声明后还有 448 个「未声明」。它们绝大多数是类型名（`float32` 106 次、`int64` 57 次）、架构名（`qwen2` 48 次、`llama3` 43 次）、Unicode 转义（`u00b2` 18 次）、格式名（`binary16` 24 次）。声明集合本身也不好取：`minParallelWork` 出现在 `const` 块里，只匹配 `^func`/`^type` 会把它算成未声明，于是这个「缺失」是判据的缺陷而不是代码的缺陷。

**二、加一层「像函数名」的过滤。** 307 个候选，仍然混着 `stories15M`（模型名）、`jinja2`（库名）、`base64`、`utf8`、`index0`。

**三、只查复合动词式（`xxxFromYyy` / `xxxToYyy` / `xxxByYyy` 等）。** 这条最接近：9 个命中，但 7 个是**局部变量名**（`digitsFromRight`、`finishedByReason`、`cfgForBlocks`、`usedBySuite`），另外 2 个是我上一轮有意保留的历史说明。

第三种判据的 7/9 误报率说明问题不在阈值，而在这条路本身：**注释里的标识符没有语法角色**，`x` 是函数、是变量、是别人的 API 名字，靠形状分不出来。一个误报率七成的守卫会被习惯性跳过，那比没有更糟——`TestDocsExplainTheirVersionMarkers` 跳过之后的事已经证明了这一点。

所以这条不做。替代做法是上一轮那种：发现一处就修一处，并在 `docs/architecture-review.md` 里记下「注释与文档里的函数名没有守卫」这件事，让下一个人知道这是已知缺口而不是没想到。

（另有两条门槛这轮顺手跑了：`just release-preview` 报 `version 0.3.0 → 0.4.0`、`increment detected: MINOR`，因为区间里有 `feat(just)` 那条提交；它只是 `cz bump --dry-run`，不写任何东西。）

### 启动横幅的文本实测过了，2026-11-29

`chat: model template` 这串文本在文档里出现四次（本节一处、`docs/models.md` 两处、`docs/usage.md` 一处），作为「模板是真的在用」的证据。它从没被实测过——之前每一次都是引述，不是读数。

用两个 fixture 起服务实测：

```text
无 chat_template 的模型：chat:       neutral transcript (the model declares no tokenizer.chat_template)
带 chat_template 的模型：chat:       model template
```

第二种是文档声称的那一条，逐字相符。第一种给出的是 `serve.go:304` 的另一条分支，顺带确认了「模型没声明模板」时的措辞。

**两处怀疑都验伪了。** 实测横幅里 `chat:` 后面是 7 个空格（`serve.go:302` 的格式串如此），而 `docs/models.md:360` 写的是 `orbix serve:        chat: model template`——看起来像把启动行前缀混进来了。读那一段的上下文才明白，那是一个**标签+摘要的汇总块**（左边是命令、右边是结果），`orbix serve:` 是标签不是逐字输出，`/v1/chat/completions:` 那一行同理。块里五行长度 40 到 90 不等，本就不是对齐的输出。

差一点又写出一个「文档写错了」的结论。判据是：**一段文本在文档里扮演什么角色，要先看它的上下文**，而不是拿它跟程序输出逐字比。

**但上一轮漏了一处，这一轮补上了。** 上面那次实测只比了 `docs/models.md` 与横幅，没看 `docs/usage.md`——那份里三条引述全是单空格（`chat: model template` 一处、`chat: neutral transcript` 两处），而且 `neutral transcript` 那条还把原因的前缀顺序写反了。

顺序反的原因查清楚了：`internal/chat/eval.go:546` 产生 `chat: index 99 outside a sequence of 1`，`render.go:176` 用 `fmt.Errorf("render: %w", err)` 再包一层，所以读出来是 **`render: chat: ...`**。文档写的 `chat: render: ...` 是把两层的顺序弄反了，不是笔误——它读起来更自然，而自然顺序恰好是本仓包边界反过来的那个。

**根因是这段文本没有测试。** 横幅原先直接写在 `cmdServe` 里的两个 `fmt.Printf`，测试碰不到它，于是文档可以随便引述。现在提成 `chatFormatNote(renderer)` 并加了 `TestChatFormatNote`：三种状态（有模板、无模板、模板渲染失败）逐个逐字比对。文档里的三条引述现在都对着这个函数写。

这与本文件反复记的那条同型：**没有守卫的稳定事实会静默过期**，而这里的「稳定事实」是一串带空格的界面文本——越像噪音，越没人核对。

（测试用的两个 server 已停，`/tmp/tmpl.gguf` 与生成脚本已删，`ss -ltnp` 确认无 orbix 监听。）

### 十个 fuzz target 本轮实跑，2026-11-29

`just fuzz` 按时间跑、默认 30 秒一个，不并入 `check`，本会话此前没跑过。这轮用 `FUZZTIME=15s` 跑了一轮（约 2.5 分钟），**10 个 target 全部 PASS，`fuzz: ok`，无崩溃、无新语料落盘**：

```text
==> internal/chat      FuzzParse
==> internal/gguf      FuzzRead
==> internal/kernel    FuzzMatVecShapes
==> internal/llama     FuzzLoadConfig
==> internal/quant     FuzzDecode
==> internal/server    FuzzChatContentUnmarshal
==> internal/server    FuzzDecodeJSON
==> internal/tokenize  FuzzDecode
==> internal/tokenize  FuzzEncodeDecodeRoundTrip
==> internal/tokenize  FuzzPreSplit
```

顺带核了两个数。`testdata/fuzz/` 下只有 2 个文件，都在 `internal/gguf/testdata/fuzz/FuzzRead/`——与文档一致，其余 target 的种子全部来自 `f.Add`。用 `go test -run <Fuzz> -v` 数重放的种子，`FuzzParse` 35 条、`FuzzChatContentUnmarshal` 15 条，也与文档记的 35 一致。

**15 秒这个值的取舍写清楚**：默认 30 秒跑全套要 5 分钟以上，15 秒能覆盖 seed 重放加相当一段变异，代价是变异深度减半。它不是「跑过 fuzz」的证明——真出问题的那次运行可能比这更长。要更强的保证把 `FUZZTIME` 调回去。

另外看了 `internal/server` 的错误体：`errorBody` 的四个字段（`message`/`type`/`param`/`code`）各有注释说明理由，`writeErrorParam` 与 `writeError` 分开是因为前者要带字段名。这一处没有缺口。

### `mem_other.go` 从不在这台机器上编译，2026-11-29

`internal/llama/mem_linux.go` 与 `mem_other.go` 是同一个函数的两个实现，靠构建标签二选一。在 Linux 上 `mem_other.go` **一次都不会被编译**，所以它的正确性由 CI 的 darwin job 与 cross-build job 承担，本地套件完全看不到它。

这轮单包验证了四个目标：

```text
GOOS=darwin  GOARCH=amd64  go build ./internal/llama   OK
GOOS=darwin  GOARCH=arm64  go build ./internal/llama   OK
GOOS=windows GOARCH=amd64  go build ./internal/llama   OK
GOOS=linux   GOARCH=arm64  go build ./internal/llama   OK
```

`GOOS=darwin go vet ./internal/llama` 也过。

语义那一半也核对了。`availableMemory()` 在非 Linux 上返回 0，而它的两个调用点都是 `budget > 0 && ...`：

```text
cache.go:75    if budget := availableMemoryHook(); budget > 0 {
paged.go:180   if budget := availableMemoryHook(); budget > 0 && total > budget {
```

两处都把 0 当作「预算未知，跳过检查」，与 `mem_other.go` 的注释一致——「a wrong estimate would turn a legitimate model into a refusal, which is the worse failure」。两处都有测试（`cache_test.go` 与 `paged_test.go` 都设 `availableMemoryHook`）。

`just cross` 已经覆盖了构建这一半，所以这条没有做成守卫：新增一条只为 `mem_other.go` 的构建测试，与 cross-build job 重复。值得记的是**为什么本地看不见它**，而不是再加一条会重复现有门槛的检查。

### 三个新判据扫过，都没找到东西，2026-11-29

前二十轮把「文档↔代码的同一事实」和「skip 静默失效」两条线扫得差不多了。这轮换了三个判据，都是第一次用：

**1. 吞错模式。** 搜 `if err != nil { return nil, nil }` 这类把错误扔掉再返回零值的写法。命中 10 处 `return nil, nil` / `return "", nil` / `return 0, nil`，逐个读过，全部是「空输入 → 零值，无错误」的正常语义，注释也都写了理由：

```text
server.go:1286  chatTemplateVars   len(raw)==0  -> 没有可设置的变量
server.go:3153  logitBias          len(raw)==0  -> 没有 bias
server.go:3189  checkPenalty       v==nil      -> 用默认值
```

**2. 布尔返回的 mutate 扫描。** 非测试文件里带 `return true`/`return false` 的只有 9 个文件，前几轮已经扫过 8 个。剩下的 `kernel/pool.go`（2 位点）、`gguftest`（2）、`engine/chat.go`（1）、`chat/render.go`（1）、`chat/eval.go`（2）也各自跑过，全部被捕获或已记录为不可达。

**3. 守卫文件里的条件跳过。** AGENTS.md 记过 `TestDocsExplainTheirVersionMarkers` 因为「仓库没有 tag 就 skip」而长期失效。查 `internal/arch/` 与 `internal/quant/gatesdoc_test.go`：**没有一处真实的 `t.Skip` 调用**，`grep` 命中的全是注释里提到 `t.Skip` 这个词。

另外核了一处：`errorTypeFor` 的注释说「No request path does this today: every writeRequestError call site passes 400」。实测 `writeRequestError` 的调用确实全部传 `http.StatusBadRequest`，且 `server_test.go:10106` 有测试直接断言三个 `type` 字符串，所以这个函数被改坏会被发现。

三个判据都没有产出。**这一轮的价值是把它们排除掉**——下一个读这份记录的人不必再试同三条。顺带说明这轮没做任何计时测量：`uptime` 显示 load average 16.96（前一分钟 60.13），任何计时读数都不可信。

### `just stress` 本轮实跑，2026-11-29

这条门槛需要竞态版二进制 + 一个能生成足够久的模型，本会话此前没跑过。用 `just fixture` 造的 scaled checkpoint：

```text
$ just MODEL=.cache/stress.gguf stress
stress: model tiny
stress: plain requests
stress: streams
stress: one long request holds the engine
stress: queued clients that hang up
stress: ok -- no races, no 5xx, active returned to 0, 3 cancelled
```

四条判据全部满足：无 `DATA RACE`、无 5xx、`orbix_requests_active` 归零、**取消数为 3（非零）**。最后一条是脚本特意设的——小 fixture 生成只要几毫秒，取消窗口容易错过，脚本没有取消计数会「在什么都没测到的情况下报 ok」。

它覆盖的是 `test-race` 覆盖不到的部分：单元测试只能 race 它们自己写出来的并发，而这条把部署时真正会混在一起的三条路径——普通请求、SSE 流、中途挂断的客户端——压到同一个引擎上，KV 块回收和 goroutine 拆卸正是在那里相撞。

跑完之后 `ss -ltnp` 无 orbix 监听，`.cache/` 里只有 `orbix-race` 与 `stress.gguf`，两者都被 `.gitignore` 的 `/.cache/` 覆盖，工作区干净。

**性能那几条这轮没复核。** 机器负载降到了可以计时的水平（`load average` 4.52 / 128 核），但 `docs/performance.md` 里两个主要结论都要求真实 checkpoint：`BenchmarkPrefillByLength` 要 gemma-3-270m-it-Q8_0，6.30x 那条要 `MODEL` 指向的任意真实权重。本机没有这些文件，而用 fixture 代跑会得到一个**shape 不同、不可比**的数字——那比不跑更糟，因为结果看起来像复核过了。

### 一次跑绿的注入，注释早就写了原因，2026-11-29

`internal/server` 的错误码是散落的字符串字面量（`invalid_value` 26 处、`unsupported_parameter` 12 处），没有常量。测试也写字面量断言（`server_test.go` 里 27 处 `"invalid_value"`），这本身是对的——AGENTS.md 要求断言写字面值，否则被测代码和测试引同一个常量时拼错两边一起变。

于是想做一次注入验证判别力：把 `server.go:532` 的 `"invalid_value"` 改成 `"invalid_val"`，看套件红不红。**结果全绿**：

```text
$ go build ./... && go test ./internal/server -count=1
ok  github.com/pplmx/orbix/internal/server  7.843s
```

第一反应是缺口。读那行上方的注释才明白不是：

> Every value here arrives already parsed by the outer decoder, so the bytes are valid JSON and the only failure either branch can actually see is a type error. The bare `return err` arms are the honest fallback for a decoder that grew another failure mode, not a case this server can reach; **they are left uncovered rather than forced**.

`chatContentPart` 只有两个 `string` 字段，`b[0] == '['` 且 JSON 已由外层校验过时，`json.Unmarshal` 到 `[]chatContentPart` 的唯一失败形态就是 `*json.UnmarshalTypeError`，而上一行已经用 `errors.As` 把它接走了。所以 532 行确实是不可达的兜底，**跑绿是对的**。

这条记下来，是因为它和「注入跑绿 = 没判别力」那条规则正面冲突，而区分二者的判据只看一个：**那行代码能不能被任何输入执行到**。注释在这里写清了不能，并且给出了理由（字段全 string、JSON 已合法），不是一句「这行大概进不去」。

### 错误码的断言是完整的，2026-11-29

上一轮把 `server.go:532` 那处 `invalid_value` 改错，套件全绿，查明是不可达兜底。这一轮为了确认「不是整个错误码体系都没断言」，做了一次批量注入：把 `internal/server` 里**全部 15 处** `"invalid_value"` 一次性改成 `"invalid_val"`。

```text
server_test.go:6730: body does not contain "\"code\":\"invalid_value\"":
    {"code":"invalid_val"}, param "temperature"
--- FAIL: TestEveryErrorCarriesACode/negative_budget
    server_test.go:6856: code = "invalid_val", want "invalid_value"
```

大量变红。所以上一轮那处跑绿确实只因为它不可达，不是判据失效——**批量注入和单点注入给出的两个答案共同定位了问题**：单点绿说明那一处没断言，批量红说明其余处都有。

顺着这次注入又核了一遍覆盖面。`TestEveryErrorCarriesACode` 是表驱动的，覆盖 9 个码：`body_too_large`、`invalid_json`、`invalid_value`、`method_not_allowed`、`missing_required_parameter`、`model_not_found`、`unknown_endpoint`、`unsupported_encoding`、`unsupported_parameter`。生产代码里另外两个码不在那张表里，但各有专门断言：

```text
context_length_exceeded   server_test.go:2745, 6039, 6536
invalid_type              server_test.go:246, 1236, 1342
```

两个来源合起来把生产代码里出现的每个码都覆盖到了。**这一处没有缺口。**

（批量注入后立刻 `cp` 复原并确认 `git status --short` 干净。要注意的是全量替换会同时改到注释里引用的同名字符串——这次 `server.go` 的注释里没有，但 `grep -c` 显示 15 处与 `newParamError` 的调用数一致，不是 26，说明 26 那个计数里含注释与文档。）

### `finishReasonFor` 的两个映射方向都有测试盯着，2026-11-29

`finishReasonFor` 是引擎的五种结束原因（`stop`/`length`/`cancel`/`abandoned`/`error`）到 OpenAI 三值 schema 的映射。它的注释末尾写着这条函数存在的理由：

> One function rather than two copies, which is what the duplicated expression had become: the streaming and non-streaming paths must agree, and a mapping written twice is a mapping that can disagree.

从「有没有缺口」的角度看，这正是我在找的那类位置的**已修复版本**。于是验它的判别力，两个方向各一次。

**整体映射错位**（`length, cancel` 一起返回 `stop`）：

```text
--- FAIL: TestStreamingEndsWithFinishReason
--- FAIL: TestMaxTokensZeroGeneratesNothing
--- FAIL: TestFinishReasonMapping
--- FAIL: TestChoiceObjectShapes/chat_schema
--- FAIL: TestChatHonoursStop
```

六个测试变红。

**只错 `cancel` 那一条**（把 `cancel` 从 `length` 里拆出来映射到 `stop`，`length` 不动）：只有 `TestFinishReasonMapping` 变红。

第二个注入比第一个有信息量。注释特意论证了 `cancel` 为什么映射到 `length` 而不是 `stop`（「the generation did not complete on its own ... any choice is wrong about the cause」），这是一条会被「看起来更自然」的直觉改掉的规则。**有专门的测试只盯这一条**，说明它不是只靠在六个测试的总体覆盖里顺便得到保护。

两个方向都验过，这一处没有缺口。

### `codecs` 与 gguf 的尺寸表确实被绑在一起，2026-11-29

`internal/quant/dequant.go` 的 `codecs` 表每个量化类型带 `block`（一个编码块含多少权重）与 `size`（一块占多少字节）两个数，注释写着：

> Adding a type is a two-step change: implement its block layout here, and add it to gguf's size table. The two must agree, which TestCodecsMatchGGUF enforces by comparing against the declared block size.

这类「两处必须一致」的声明最容易变成只说了没做，所以两个字段各注入一次（都是 Q4_0，正常值 `{32, 18}`）。

**改 size**（18 → 19）：

```text
--- FAIL: TestCodecsMatchGGUF
--- FAIL: TestDecodeQ4_0Layout
--- FAIL: TestDecodeQ4_0MultipleBlocks
--- FAIL: TestDecodeRejectsMismatchedSizes/q4_0_long_source
```

**改 block**（32 → 16）：

```text
--- FAIL: TestCodecsMatchGGUF
--- FAIL: TestDecodeQ4_0Layout
--- FAIL: TestDecodeQ4_0MultipleBlocks
--- FAIL: TestDecodeRejectsMismatchedSizes/q4_0_partial_block
```

两个方向都红，且 `TestCodecsMatchGGUF` 每次都在里面——注释点名的那个测试确实在做它说的事。

顺带记一次自己的失误：第一次注入用 `{32, 18` 两个空格去匹配源码里的三个空格，`assert` 挡住了，但**如果没挡住**，`go build` 与 `go test` 会因为「什么都没改」而全绿，读起来正好是「守卫没有判别力」。这跟 AGENTS.md 里「一次注入的可信度不超过它的构建结果」是同一件事的另一面：**注入没生效和守卫没判别力，输出完全一样**。判据是替换后先用 `git diff` 或 `grep` 确认文件真的变了，再跑测试。

### Qwen3 的 QK norm 四处确实各有测试，2026-11-29

`llama/doc.go` 说这件事应用在四处，且每一处都有对照测试：

> The norm is applied in four places -- the single-token pass, the batched prefill, the batched decode, and the cached query a reused prompt recomputes -- and each has a test that compares that path against a reference it must agree with.

四条路径对照现有测试：

| 声称的位置        | 测试                                     |
| ----------------- | ---------------------------------------- |
| single-token pass | `TestQwen3PrefillMatchesPerTokenForward` |
| batched prefill   | `TestQwen3CachedPrefillMatchesAFreshOne` |
| batched decode    | `TestQwen3DecodeStepMatchesForward`      |
| norm 本身         | `TestNormQKNormalisesEachHead`           |
| （参考值）        | `TestQwen3MatchesReferenceLogprobs`      |

第四处「the cached query a reused prompt recomputes」最容易变成只有名字没有内容——缓存路径的测试可以跑一遍却根本不走缓存。这一条不是：`TestQwen3CachedPrefillMatchesAFreshOne` 断言 `second.ReusedPositions() == len(prompt)`，**先证明缓存路径真的被走了**，再比 logits。少了这个断言，一个从不复用的实现也能让「fresh 与 cached 相同」通过。

声称成立，没有缺口。

（这一处的记账方式和前几处不同：那几处是注入改代码看测试红不红，这处是读测试确认它断言的是不是它名字说的事。前者验判别力，后者验「测试跑到的地方是不是它声称的地方」。两种都需要——上一轮的 `bpeUnescapeBytes` 守卫就是被后者救回来的。）

### `splitDigitsFromRight` 的两个死参数：注释的每一条都属实，2026-11-29

`internal/tokenize/pre.go` 的 `splitDigitsFromRight(text, needWordBoundary, decimalOnly)` 带两个参数，注释说它们「both false at every call site, and the branches behind them are unreachable」，并给出保留而不是删除的理由。这类注释值得核，因为「不可达」是最容易只说了没做的一类声称。

三条逐一实测：

| 声称                   | 实测                                                                                     |
| ---------------------- | ---------------------------------------------------------------------------------------- |
| 每个调用点都传 `false` | 只有两处，`pre.go:75` 与 `pre.go:90`，都是 `(text, false, false)`                        |
| 没有测试构造过它       | `grep splitDigitsFromRight internal/tokenize/*_test.go` 零命中                           |
| 分支确实不可达         | 由上两条推出：参数是编译期常量，`decimalOnly` 与 `needWordBoundary` 的选择永远走默认分支 |

三条都成立。

**这一处没有缺口，但它和本轮之前几处的区别值得写下来。** 前几处是「注释声称有测试，去数测试确实在」，这一处是「注释声称没测试，去确认真没有」——方向相反，而后者同样需要核：一条写着「这里没人测」的注释，如果其实有人测，会把下一个人从该看的测试处引开。

保留这两个参数的理由也检查了：注释说它们携带的测量（`"123a"` 保持一块、`\p{N}` 而非 `\d` 的字符不结束空隙）描述了原表达式的真实行为，且「the next family with a \b will want them」。这不是「以后可能有用」的空泛理由——它指名了具体行为，删除会一并删掉那两条测量。按 AGENTS.md「注释写明不可达的分支是已记录的取舍」这条，它是合规的。

### 一条代码注释准确声明了自己的测试没有判别力，2026-11-29

`TestStartPumpAfterShutdownDoesNothing` 的注释里有一句罕见的自我限定：

> This test has no discriminating power against removing the once, and says so rather than implying otherwise: with the guard gone the second start also returns immediately and also does not panic ... What catches that mutation is TestStartPumpIsIdempotent, whose concurrent requests give the extra pump something to race on.

两条声称都注入了 `StartPump` 把 `s.pumpOnce.Do(func(){...})` 换成裸 `s.wg.Go(...)`：

**整体**（`-race`，两个测试一起跑）：

```text
104 DATA RACE reports, FAIL
```

**单独跑 `TestStartPumpAfterShutdownDoesNothing`**（同一注入）：

```text
ok  github.com/pplmx/orbix/internal/server  1.064s
```

第二条正是注释说的那件事——它在同一个变异下**照样通过**。

这值得记，因为它是 AGENTS.md 那条规则的代码侧样本：「一条对着错误值仍然绿的守卫，必须写清为什么」。这里的写法比「已记录的取舍」更进一步：它不只说明自己没有判别力，还**指名了哪个测试有**（`TestStartPumpIsIdempotent`），所以读的人不会停在「这条没用」，而会去看那条有用的。

注释里「四个 DATA RACE」与本轮实测的 104 个量级不同，但那是同一现象的计数差（并发请求数、调度不同），不是声称被推翻——结论「去掉 once 会产生竞态」成立。

### 同一个「两种写法」陷阱，本轮又踩了一次，2026-11-29

AGENTS.md 记过 `newTestServerConfig` 曾经静默丢字段（`TopP` 与 `ContextLen` 设了不生效），并给出检查方式：把辅助函数处理的字段与被合并类型的字段列表对照一遍。

照做，写了个脚本比对：**第一版报了 `ChatFallbackAnnounced` 未处理**。

```python
handled = set(re.findall(r'extra\.(\w+)\s*!=', block))   # 只认 extra.X != 0
```

假阳性。那个字段是布尔，写法是 `if extra.ChatFallbackAnnounced {`，`!=` 根本不出现。把判据放宽成 `extra\.(\w+)` 之后：

```text
Config fields: 10  handled: 10  MISSING: []
```

十个字段全处理，零遗漏。

这跟 AGENTS.md 里「`Field:` 和 `x.Field =` 是两种写法」是同一条规则，而本轮是它在**同一次会话里第三次生效**——前两次是查死字段和数 seed 个数。判据：**扫「某字段是否被处理」时，不能只匹配一种语法形态**；`x != 0`、`if x {`、`x: v`、位置初始化 `T{1,2,3}` 都是写入，而位置初始化连字段名都不出现。

顺便确认了这处本身没有缺口：`TopP` 与 `ContextLen` 早就在列表里，`ChatFallbackAnnounced` 也在。上面那次报警是**判据的缺陷，不是代码的缺陷**——这个区别在本会话里已经出现过数次（`minParallelWork` 被算成未声明、文档里的尖括号占位符被当成真测试名），每次的处置都是修判据而不是改代码。

### 浮点转整数确实拒绝而不是静默截断，2026-11-29

`gguf/scalar.go` 的注释给了一个具体对照：「float32(3) converts to 3 but float32(3.5) is reported as unrepresentable rather than silently truncated」。这类「拒绝而不是静默变形」的声称，最容易在实现里悄悄变成截断而没人发现——因为两边的返回值都是 `ok=false`，不跑一遍看不出来。

用 `scalarAs[int32]` 直接测五种输入：

```text
3      -> 3 ok
3.5    -> rejected
-2     -> -2 ok
+Inf   -> rejected
NaN    -> rejected
```

五条都与注释一致。`3.5` 被拒、`+Inf` 与 `NaN` 被拒，都不是截断后的值。

注释里那段还有一个已修的缺陷记录值得一并确认：它说无符号源以前走 int64 中转，导致 `Get[uint64]` 拒绝 `9223372036854775808` 与 `18446744073709551615`，后来改走 `uintAs`。这条属于历史记录，判据是「那段代码现在存在且走对路」——`scalarAs` 里确实有 `if v.Type.isUnsigned() { return uintAs[T](v.Uint) }` 这一支，与注释描述一致。

没有缺口。

### `tool_calls` 与 `invalid_value` 两个协议值都有断言，2026-11-29

前一轮用批量注入验过 `invalid_value`（15 处）。这轮对 `tool_calls` 做同一件事——它是客户端据以决定「要不要执行工具」的值，错了不会报错，只会让客户端当成普通回复。

把 `server.go` 里全部 9 处 `"tool_calls"` 改成 `"tool_call"`：

```text
--- FAIL: TestChatServesFunctionCalling/a_tool_conversation
--- FAIL: TestFinishReasonMapping
--- FAIL: TestFinalChoiceCarriesCalls
--- FAIL: TestStreamOneChoiceCarriesCallsToTheTerminalChunk
--- FAIL: TestHandleChatRoutesEveryToolErrorToTheResponse
```

五个测试变红，其中三个名字直接点名 calls。协议值被充分覆盖。

两个协议关键值至此都验过：`invalid_value` 15 处、`tool_calls` 9 处，批量注入都变红。这类值的共同点是**改错了不报错**——错误码错一个字符客户端分支失效，`tool_calls` 错一个字符工具不被执行——所以它们值得单独确认断言存在，而不是靠「套件绿」推断。

### `unsupported_parameter` 的 12 处也全有断言，2026-11-29

前两轮批量注入了 `invalid_value`（15 处）与 `tool_calls`（9 处），都对。这一轮补第三个：`unsupported_parameter`，分布在 `server.go`（10 处）与 `tools.go`（2 处）。

两个文件一起改（`"unsupported_parameter"` → `"unsupported_param"`）后：

```text
29 个测试 FAIL
```

包括 `TestChatAcceptsContentParts/image_part`、`TestSuffixWithoutMarkersIsRefused`、`TestSuffixAndEchoAreRefusedTogether`、`TestBestOfIsValidated/stream_is_refused_with_the_way_out` 等。

**值得注意的是这次要改两个文件才覆盖全。** 只改 `server.go` 时那 10 处已经变红一片，看起来就够了；`tools.go` 那 2 处如果换成别的值、且无人断言，是查不出来的。判据：***同一个契约值分布在几个文件里，就得把几个文件都算进去***——按文件切分的搜索会漏，这与 AGENTS.md 里「范围太窄」那几条同类。

三个错误码至此全部验证：`invalid_value` 15 处、`unsupported_parameter` 12 处、`tool_calls` 9 处，批量注入都变红。

### 服务端错误码的断言到此全部验完，2026-11-29

前三轮分批验了 `invalid_value`（15）、`unsupported_parameter`（12）、`tool_calls`（9）。这轮把剩下九个码一次注入完，仍然是 `server.go` + `tools.go` 两个文件一起改：

```text
missing_required_parameter   server.go x3, tools.go x4
model_not_found              server.go x1
unknown_endpoint             server.go x1
invalid_json                 server.go x1
context_length_exceeded      server.go x2
invalid_type                 server.go x1
unsupported_encoding         server.go x1
body_too_large               server.go x1
method_not_allowed           server.go x1
                             ------------------
                             16 处
```

**42 个测试变红。**

合计：`invalid_value` 15 + `unsupported_parameter` 12 + `tool_calls` 9 + 这批 16 = **52 处，全部有断言**。服务端能发出的每个错误码与协议值都验过了，没有一处改错能悄悄溜过测试。

这一系列到此结束。前面几轮每次只管一个值，看不出「整体是否有遗漏」；把它们合起来看才成立：**单点绿（`server.go:532` 那处不可达）+ 各样批量红**，两个方向合起来才说明「断言是完整的，且唯一的缺口是不可达代码」。

### 反向核对：哪些 decoder 没有真实权重门禁，2026-11-29

`TestEveryGatedFormatHasADecoder` 守的是「每个 gate 都有 decoder」。反向没有守卫：**有 decoder 但没有 gate 的格式，它的真实权重路径永远不会被跑到**。

14 个 decoder 逐个对：

| 有门禁（9）                                                      | 无门禁（5）    |
| ---------------------------------------------------------------- | -------------- |
| Q4_1、Q5_0、Q5_1、IQ4_NL（`formatGate`）                         | F32、F16、BF16 |
| Q2_K、Q3_K、Q4_K、Q5_K、Q6_K（`kquant_real_test.go` 的 `MODEL`） | Q4_0、Q8_0     |

无门禁的五个里，F32/F16/BF16 是最简单的布局，缺真实权重门禁没什么信息损失。**Q4_0 与 Q8_0 值得单独说**：它们是最常用的两个格式，`xcheck-quant` 每次都在验（14 种格式、14750 个值对 ggml 的 `quantize.c`），但那是解包布局的对照，不是「一个真 checkpoint 里的权重能解出合理分布」。

这一处不算缺口，判据是**同一个性质在别处有更强的检查**：手工块测试（`TestDecodeQ4_0Layout`、`TestDecodeQ8_0`）验布局，`xcheck-quant` 验与独立实现的逐值一致，两条合起来覆盖了真实权重门禁想覆盖的东西。真实权重门禁能多给的只有「分布形状合理」，而那是 `TestRealWeightMatrixStats` 的判据（std 与 mean 范围），对 Q4_0/Q8_0 各自的 scale 编码没有额外区分力。

写这条是因为**反向核对本身值得做一次**：正向守卫（gate → decoder）存在会让人以为「表是一致的」，而它只保证了一个方向。

### 层级守卫有判别力，`allowed` 表是空的，2026-11-29

AGENTS.md 把「依赖只能向下」列为硬约束，由 `TestInternalPackagesOnlyImportDownward` 强制。`allowed` 表（例外清单）**一条都没有**——`var allowed = map[[2]string]string{}`。零例外意味着每条向上的边都该被抓。

注入一条：让 `internal/f16`（layer 2）import `internal/kernel`（layer 4）。选这一对是因为它向上但**不构成循环**（kernel 不 import f16），所以包能编译，守卫才有机会说话——第一次试的 `kernel` import `llama` 直接撞上 import cycle，`go build` 先失败，测试根本没跑。

```text
layers_test.go:133: f16 (layer 2) imports kernel (layer 4): dependencies may only point
down. If this edge is deliberate, add it to the allowed map with the reason.
```

报出了两侧的层级号和修法。

**顺带记一次方法失误**：第一次注入选错了方向，`go build` 报 import cycle。那时如果只看「测试没红」就下结论，会得出「守卫没有判别力」——而真相是注入的东西根本编译不过。这与 AGENTS.md 里「注入之后先 `go build`，再跑测试」是同一条，只是那次踩的是「编辑让变量未使用」，这次是「编辑造成循环依赖」。两次的共同点是**必须先确认包能构建**。

### 层级守卫的三件套：主守卫、元守卫、文档一致性，2026-11-29

上一轮验了主守卫 `TestInternalPackagesOnlyImportDownward` 有判别力。同一文件里还有两条，这轮一并验完。

**元守卫 `TestTheGuardSeesRealImports`**——它拿 `internal/engine` 当探针，要求解析器看见 `llama`/`chat`/`gguf` 三条真实 import，并且**看不见** `server` 那条不存在的。正例防「解析器什么都没看到」，反例防「解析器什么都报看见」。把 `packageImports` 改成返回空 map：

```text
layers_test.go:159: internal/engine imports internal/llama but the guard did not see it;
    the checker is broken, not the code
（同样两行 for chat 与 gguf）
```

消息里那句「the checker is broken, not the code」是关键——它把「守卫失效」和「代码违规」两种失败区分开了，读者不需要自己判断是哪一种。

**文档一致性守卫 `TestArchitectureDocAgreesWithTheLayerTable`** 的注释记着一个真实历史缺陷：`docs/architecture.md` 曾把 engine 排在 chat 之前，而 engine 依赖 chat，读者按列表走会先看到调度器再看到它调用的渲染器。注释还说明了为什么只查相对顺序不查编号——文档把 f16 与 quant 放在同一行，要求每个包一个独立编号会否掉一张正确的表。

**三条各有分工**：主守卫查代码，元守卫查守卫，文档守卫查「两处副本是否一致」。只做第一条会漏掉后两种失效，而这两种失效的共同点都是**主守卫还在、还绿、已经不看那件事了**——正是 AGENTS.md 「守卫自己会失效」那一节的主题。

## 2026-11-29 一轮长会话的小结

这一轮从「找一处可验证的缺口」开始，做了 145 次提交。这里的合计数字本身有守卫（尺寸表、skip 计数、job 数），但**哪些工作真正改了代码、哪些只是验证过**需要人读，所以写在下面。

### 真正改了代码或测试的

二十处，按性质分四类：

**补上缺失的守卫**（原本没有任何测试盯着的事）：CI 的 `just` 调用对 justfile、十三个 Go 版本声明对 `go.mod`、`clean` 与 `.gitignore` 的两份清单、`skips` 打印的门禁清单、`check-guard` 的四个退出码、覆盖率清单的两处分类、CLI 横幅与分发表、`gguf` 的 `MaxInt64` 偏移守卫、`chat` 的计数断言、`llama` 的 `DecodeStep` 用例，以及 `bpeUnescape`/`bpeUnescapeBytes` 两个实现必须一致这条声明。

**删掉静默失效的 `t.Skip`**：九处，全部是「拿本仓 fixture 的属性当『这个用例不适用』用」。`internal/tokenize` 六处、`internal/engine` 三处。判据是：**这个条件本仓的代码能否决定**——能，就该 `t.Fatalf`；只有 checkpoint 属性这类环境决定的条件才留 `t.Skip`。

**修掉过期的注释与文档**：`moeRowsFromBatch`/`moeRowsFromDecode` 三处描述已删函数；`--workers` 那段「The numbers below」指向了没有数字的帮助文本；`minParallelWork` 的「8k 时慢 1.2x」与 `MatMulTransposed` 的「2.2x」都缺可复现条件。

**修一份错了 16 个数的文档**：尺寸表下三段编号观察里的九个数字**全错**，最离谱的 `cmd/orbix` 顶层函数写 100、实际 84。补了 `TestArchitectureReviewObservationsMatchTheTable`。

### 验证过但没有改动的

包括：十个 fuzz target、`just stress`、`just test-race`、`just isolate`、六条不并入 `check` 的对照门槛、九项 mutate 存活数（含一次推翻旧读数的重测）、五种错误码的批量注入（52 处全部有断言）、`finishReasonFor` 两个方向的映射、Qwen3 的四处 QK norm、层级守卫三件套、`mem_other.go` 的交叉编译。这些的价值在于**把「猜」换成「测过」**，而下一步不需要再验一遍。

### 三次否定的结论，也值得留

- 给「注释点名的函数」做守卫：三种判据的误报率都太高（最高 7/9），**不做**。
- `server.go:532` 的注入跑绿：那是不可达兜底，注释早写明了理由。
- `TestStartPumpAfterShutdownDoesNothing` 在去掉 `sync.Once` 后仍通过：它自己的注释就写着没有判别力，并指名了哪个测试有。

### 方法上被反复咬到的

「两种写法」（`x != 0` / `if x {` / `x: v` / 位置初始化）、「搜索范围太窄」、「注入没生效与守卫失效输出相同」、「从一张表构造的探针测不到表查不到时的分支」。每一条在 `AGENTS.md` 里都有条目，而这一轮里它们**各自又生效了两到三次**——说明这类规则写下来之后仍需在读代码时主动想起来，光有文档不够。

### 「只剩六个 0% 函数」这条复算过了，2026-11-29

AGENTS.md 说 `just coverage` 的结果是「引擎各包已无 0% 函数，剩的六个是三个 `main`（测试调不到）和 `count.go` 的另外三个函数（开发工具，不是引擎的一层）」。

跑一遍：

```text
cmd/orbix/main.go:17        main
scripts/count.go:29         main
scripts/count.go:111        printTable
scripts/count.go:155        printLong
scripts/count.go:178        relTo
scripts/genfixture/main.go:22  main
```

六个，完全吻合：三个 `main`、三个 count.go 的打印辅助。

**这轮里我先用错了两次方法。** 第一次用 `go test ./internal/X -coverpkg=./...`，得到 `engine zero-cov-funcs=413` 之类的数字——那个命令把全仓函数都 instrument 了，单个包的测试当然够不到别的包，数字与「哪些函数没人调用」无关。第二次 grep 用了 `0\.0%`，把 `100.0%` 也数了进去，得出 658。

判据：**复算一条声称时，测法要与声称的测法一致**。AGENTS.md 那条明确写的是 `just coverage`（`-coverpkg=./...` 跑全仓后合并），用别的命令得到的数既不能证实也不能否证它。

### 路由表与 mux 是两份清单，两向漂移都静默，2026-11-29

`internal/server` 的 `New` 里那六行 `mux.HandleFunc` 是路由**注册**，而 `handleUnimplemented` 查的是另一个 `var v1Routes`，那是路由**识别**。两份清单，没有任何测试比对它们。

两个方向各注入一次，套件两向都绿：

- **注册了、没进查询表**：往 mux 加一条不动 `v1Routes` 的路由，错方法答 **404 `unknown_endpoint`** 而不是 405。用 `/v1/embeddings` 时套件会红，但那是**巧合**——`TestModelRetrieveAndUnknownEndpoints/unimplemented_endpoint` 正拿它当「未实现路径」断言 404。换成没有任何测试提过的 `/v1/tokenize` 后，导入照旧、构建通过、整个 `internal/server` **全绿**，而 `GET /v1/tokenize` 实际答 404。这个方向确有覆盖，但覆盖来自 `TestModelObjectFields` 顺手断言的 models.retrieve 状态码，不是为路由表写的。
- **进了查询表、没注册**：往 `v1Routes` 加 `/v1/embeddings`，`GET /v1/embeddings` 答 **405 `Allow: POST`**，而那个方法打到的是 fallback 的 `handleUnimplemented`，什么也没接到。套件全绿。

第二个方向更糟：`Allow` 头是在叫调用方换个动词重试一条走不通的路。

顺带查了原实现里按前缀匹配的动态度：`strings.HasPrefix(path, "/v1/models/")` 让 `/v1/models/` 和 `/v1/models/a/b` 都算「是路由」，而 mux 两个都不路由。实测这个偏差当前不改变状态码（`POST /v1/models/a/b` 本来也是 405），但它是靠巧合对齐的，不是靠规则。

改法是把注册与识别收进**一张表**：`v1Routes()` 返回 `[]v1Route{path, method, handler}`，`New` 用 `mux.HandleFunc(r.method+" "+r.path, r.handler)` 循环注册，`handleUnimplemented` 用同一个切片判断。`{model}` 段的匹配规则写进 `allowsMethod`，与 mux 的「一段非空」对齐——实测两边对 `/v1/models/`、`/v1/models/x`、`/v1/models/x/y` 判定一致，对 `/v1/models//x` 都是 307 前的重定向。

补 `TestEveryV1RouteIsRegisteredAndReachable`，四次注入全部变红：

| 注入                             | 报出什么                             |
| -------------------------------- | ------------------------------------ |
| 从表里删掉 models.retrieve 一行  | 表的长度断言先红（3 条）             |
| 删掉 `allowsMethod` 的花括号分支 | `DELETE /v1/models/some-model = 404` |
| 去掉动态段「非空」判断           | `DELETE /v1/models/ = 405`           |
| 让 fallback 只看表的前三条       | `DELETE /v1/models/some-model = 404` |

只删一条路由时先红的是 `len(routes) < 4`，这是个弱判据——它抓住的是「表变短了」，不是「表与 mux 不一致」。真正有判别力的是后两列那两条：它们把「这个路径是路由」这个事实分别从 mux 和 fallback 两边问一遍，任一边没接上就红。

这次改动让尺寸表的四个格子与两处函数总数过期（`internal/server` 5588→5634 行、119→121 个函数、14100→14188 测试行，全仓 793→795 个函数），四处都是守卫先红、再复算、再改文档。**这是这两条守卫第一次在本会话里挡住一次真实改动**，此前它们只被手工注入验过。

### 文档里的路由清单与代码是两份，README 漏了一条，2026-11-29

路由表收进一张表之后（上一节），代码侧只剩一处描述。文档侧仍有两处：`README.md` 与 `docs/usage.md` 各写一句「服务实现了哪些路径」。两处都没有守卫。

`README.md` 已经漏了 `/v1/models/{id}`——那是 OpenAI SDK 的 `models.retrieve` 调的路径，读者只能从一次 404 里发现它。`docs/usage.md` 写的是带 `{id}` 的版本，所以两份文档在这一点上并不一致。

补 `TestDocsListEveryServedRoute`，直接从 `internal/server/server.go` 的路由表读出已注册路径，再与两份文档里反引号包着的 `/v1/...` 比，两个方向都查。用 AST 而不是 grep：正则会把 fallback 的 `"/v1/"` 与注释里引用的路径一起算进去，而这条要查的是注册集合。

动态段两侧都归一化成 `{}`：文档写 `{id}`、代码写 `{model}`，参数名是 handler 的事，不是路径形状的事。**第一版只归一化了文档那一侧**，于是报「README 不写 `/v1/models/{model}`」又「写了 `/v1/models/{}`，没有路由注册它」——同一条路由被报了两次互相矛盾的东西。守卫的两侧用不同的规范化，等于在比较两个不同的东西。

三次注入：

| 注入                             | 报出什么                                                        |
| -------------------------------- | --------------------------------------------------------------- |
| README 恢复成漏 `{id}` 的旧句    | `README.md does not name /v1/models/{}`                         |
| README 多写一条 `/v1/embeddings` | `README.md names /v1/embeddings, which no route registers`      |
| 从代码的表中删掉 models.retrieve | 先红的是 `len(served) < 4` 的下限，去掉下限后才是文档不一致断言 |

第三条值得记：删一条路由时先红的是数量下限，那只能说明「表变短了」。把下限临时去掉再跑，两条文档都报出了缺失的路线——说明真正的不一致断言也有判别力，只是被下限挡在了后面。**同一类事在上一节的 `TestEveryV1RouteIsRegisteredAndReachable` 上也出现过一次**：数量下限先红，掩盖了后面更精确的判据。下限是防「测试读错了地方」的，不该被当成主要判据。

这次改动只让 `internal/arch` 的测试行从 4441 增到 4561，尺寸表那一行与合计随之复算更新；代码行与函数总数不变（测试文件不计入）。

### 三个上限的测试只验接线，不验数字，2026-11-29

`docs/usage.md` 把三个上限写成了具体数字：completions 的 `logprobs` 最多 5、chat 的 `top_logprobs` 最多 20、`n` 最多 8。代码里对应 `maxCompletionLogprobs`、`maxChatTopLogprobs`、`maxChoices`。

已有的三条测试都是从常量**推导**出请求体的：`fmt.Sprintf(..., maxChatTopLogprobs+1)`，再把响应消息与 `fmt.Sprintf("at most %d", maxChatTopLogprobs)` 比。这验的是「拒绝路径接上了」，验不了数字——把常量一起改掉，两边同时变，套件照绿。

实测：把三个常量改成 9 / 47 / 13，`just check` 全仓绿，而文档仍写着 5 / 20 / 8。**文档里的数字当时没有任何东西读。**

补 `TestDocumentedCapsAreTheOnesEnforced`，三个上限各测两侧：等于文档那个数必须 200，加一必须 400 且消息里出现文档那个数字。数字写成字面量是这条测试的全部意义——从常量推导就把要查的东西又交回给了被测对象。

注入四次，逐次变红：

| 注入                          | 报出什么                                                            |
| ----------------------------- | ------------------------------------------------------------------- |
| 三个一起改大（9 / 47 / 13）   | 三条子测试都报「6 / 21 / 9 answered 200, want 400」                 |
| `maxChoices` 8 → 7            | 「at the documented maximum 8 the request answered 400」            |
| `maxChatTopLogprobs` 20 → 19  | 「message "must be at most 19" does not name the documented bound」 |
| `maxCompletionLogprobs` 5 → 4 | 同上，`logprobs` 那一行                                             |

调大与调小两个方向都测了，是因为它们由不同的断言抓：调大让「加一被拒」失败，调小让「等于上限被接受」失败。只测一个方向会漏掉一半。

这类「测试与文档读同一个来源」的写法在 AGENTS.md 里已经有一条（「测试和被测代码引同一个常量，把常量改成错误值两边一起变」），这次的实例是它落在**文档声称**上：文档说 5，代码说 5，测试说 `maxCompletionLogprobs+1`——三处看着一致，其实只有两处是真的，测试只是把代码抄了一遍。

### `settleHandlers` 是空实现也不会红，而注释正说它有覆盖，2026-11-29

`cmd/orbix/serve.go` 里 `cmdServe` 的 select 注释写着「What the signal case does -- drain first, stop the pump after -- is covered through drainAndStop, which has its own tests and **full statement coverage**」。这句是真的：`drainAndStop` 的测试确实跑到了 `settleHandlers` 的每一行。

但它不是「有覆盖就有判别力」。把 `settleHandlers` 的函数体换成 `_ = httpSrv`（保留 `ctx` 的声明以免未使用变量，这样就还能编译），`go test ./cmd/orbix` 全绿，整个 `just check` 也只红了尺寸表那条行数守卫。

`settleHandlers` 的作用是第一次 `Shutdown` 超时返回之后再做一次 `Shutdown`，等被取消的 handler 把响应写出去——没有它，进程退出会带走那次写，客户端看到的是连接直接断掉（注释里记的 curl exit 52）。这个差别在进程内可观测：handler 在 `<-r.Context().Done()` 之后写一个 503，比较「handler 结束时刻」与「`drainAndStop` 返回时刻」。

实测两种实现：

```text
有 settleHandlers：drainAndStop returned 18.35ms after the handler finished
换成 _ = httpSrv ：handler had NOT finished when drainAndStop returned
```

补 `TestSettleHandlersLetsACancelledHandlerAnswer`，注入后稳定变红（连跑 8 次正常实现都 PASS，不是闪断）。原来的两个 `drainAndStop` 测试没抓到它，原因很具体：它们用的是**慢 handler**（`time.Sleep` 撑过 grace），而慢 handler 是被 drain 切断的那一类；`settleHandlers` 只对被 `cancelRequests` 唤醒、随即返回的 handler 起作用。**同一段代码，两种 handler，覆盖的是不同分支。**

注释里那句「full statement coverage」改成了事实：语句覆盖是真的，判别力不是，并把新测试的名字指过去。这条和 AGENTS.md 里「覆盖率按包看」那条是同一族，但方向相反——那条说覆盖率低不等于没人用，这条说覆盖率高不等于测得出来。

三处被守卫挡下的数字随之复算：`cli.cmdServe` 275 → 279（两处：长函数清单与拆分表）、`AGENTS.md` 的 CLI 非测试行数 4064 → 4068。

### `Handler` 与 `StartPump` 的 doc 注释各被写了两次，2026-11-29

两处都是历史编辑留下的：新说明写在旧说明旁边而不是替换它。

- `Handler`：`// Handler returns the server's HTTP handler, for serving or for tests.` 紧接 `// Handler returns the server's routes, wrapped ...`。`go doc` 把两行连成一段输出，读起来是同一句话说了两遍。是加访问日志那次（`769fcff`）换了函数体、又添了第二行注释。
- `StartPump`：新段落直接接在旧段落后面，没有空行，`go doc` 输出「StartPump runs the pump ... StartPump starts the goroutine ...」中间没有分隔。

两处都不影响构建，测试也全绿——只有读 `go doc` 的人会看到。所以它需要机械检查：门槛里没有任何东西读散文。

补 `TestDocCommentsDoNotDescribeTheSameThingTwice`：解析每个 `internal/`、`cmd/`、`scripts/` 的 Go 文件，对每个带 doc 注释的声明，数「以该声明自己的名字开头、后接一个 documenting 动词」的行数；超过一行就报。

三次注入，这次记录的是**失败的那两次**：

| 尝试                                                | 结果                                     |
| --------------------------------------------------- | ---------------------------------------- |
| 只数每段第一行                                      | `Handler` 那处漏掉——两行在同一段里       |
| 每行都数，但命中第一行就 `break`                    | 仍然漏掉，因为 break 跳出了同一段        |
| 每行都数、不 break                                  | 两处都红                                 |

第一版的规则还用一个更宽的判据：任何「大写词 + 动词」开头的段落都算。它报了 `MatVec` 的误报——那段以「This is the serial reference」开头，和 `MatVec computes ...` 都落在 `This`/`MatVec` 之外。判据改成只看**被注释的那个标识符本身**，代词不算。

**一个试过又放弃的方向也记在这里**：注释被空行与声明分开时，`go doc` 会丢弃前面那一组、只渲染最后一组。这是同一个笔误的另一种形状，也值得查。试过按「注释组结束行与声明行的距离」定位孤儿注释组，注入复现后没有变红，于是删掉了那条分支，把这种形状写进测试注释里说明不覆盖。**一条对注入无反应的检查比没有更糟——它会让人以为这一类已经守住了。**

两个被守卫挡下的数字：`internal/server` 代码行 5634 → 5633、`internal/arch` 测试行 4561 → 4725，连同合计一起复算。

### 「两个调用点」是三个，两处注释都写错，2026-11-29

`renderPiece` 的注释说「Both callers test byteLevel before they get here -- Decode and StreamDecoder.Token」，`stream_test.go` 里也重复了这句。实际调用点是**三个**：`Decode`、`PieceBytes`、`StreamDecoder.Token`。`PieceBytes` 是后来加的，加它的时候没人回去改那两句话。

`grep -n 'renderPiece(' internal/tokenize/*.go | grep -v _test` 直接给出四个匹配，其中一个是定义本身。这是「数调用次数要看代码结构」那一条的又一例：句子里的数字没人复算，就会停在它被写下时的状态。

改法是把两处都改成三个，并写明这句为什么值得写准确——读者按它去核对会立刻发现不成立。

**顺带发现一件更要紧的事：那个 byte-level 分支其实与 `bpeUnescapeBytes` 等价。** 先写的守卫要求「每个调用点必须测 byteLevel」，注入第四个不测的调用点后确实变红。但再往里走一步，把 `PieceBytes` 的分流整个去掉，`TestPieceBytesConcatenateToDecode` 与全套 4.5 s 的测试**一个都不红**——因为 `renderPiece` 的 byte-level 分支返回的就是同一个字节串（`renderPiece("ä")` = `"\xe4"` = `bpeUnescapeBytes("ä")`），分流省下的是分配而不是行为。

所以那条守卫是错的：它把**性能优化**写成了正确性约束，会让未来一个合理的简化（去掉重复实现）变成红灯。删掉，换成 `TestPieceBytesFastPathAgreesWithRendering`——断言快路径与慢路径对每个 id 给出相同字节。注入「让 `renderPiece` 的 byte 分支直接返回 piece」后它立刻红，报出 id 3 到 11 逐个分叉。

这条的教训与 `settleHandlers` 那条相反：那条是「有覆盖没判别力」，这条是「有判别力但守错了东西」。**注入变红只证明测试能分辨变化，不证明它拦的是缺陷。**

### `PrefillWithPrefix` 也写着「both callers」，实际是一个，2026-11-29

`internal/llama/batch_test.go` 的注释说「both callers that share the paged path are library users」。生产代码里 `PrefillWithPrefix` 只有**一个**调用点：`engine.go:724`。其余全在测试里。

同一条注释的另一半「The engine refuses an empty prompt before this layer」是真的，已核对：`engine.Submit` 里有 `if len(req.Prompt) == 0 { return nil, fmt.Errorf("engine: empty prompt") }`。

两处数字已改，并把「空 prompt 由谁拒绝」写成可查的事实（函数名加错误串），而不是「这一层之前」。

这次改动带出四处守卫读数：`internal/llama` 测试行 14848 → 14850、`internal/tokenize` 4897 → 4900 与 7319 → 7366、比例 1.49 → 1.50，以及尺寸表下的两条编号观察（合计 8603 → 8606、同一比例）。**四条守卫全部先红、后复算、再改**——一处注释改动牵出五处数字，正是「同一事实写在几处就守几处」那条在起作用。

### flag 的默认值写在文档里，没有任何守卫，2026-11-29

`docs/configuration.md` 的 flag 表里有四处写了具体默认值：`--addr` 的 `:8080`、`--shutdown-grace` 的 `5s`、`healthcheck --timeout` 的 `3s`，以及 `--max-queued` 那句「0 means 8x max-active」。

`TestConfigurationListsEveryFlag` 守着这张表，但它的注释自己写明了边界：「Only the names are compared, not the descriptions: what a flag does is prose, and a check that graded it would be guessing.」

**默认值不是散文。** 把 `5s` 改成 `30s` 之后 `internal/arch` 整套 7.5 s 全绿。这个数字是会把人引到错误结论的那一类：`README` 与 `usage.md` 都说过「`--shutdown-grace` 要和 `terminationGracePeriodSeconds` 一起决定」，而读者拿一个文档写着、二进制里没有的数字去配那两个值，配出来的东西不会报错，只会在发布那天切掉响应。

补 `TestConfigurationStatesDefaultsThatTheCommandsUse`，四条声明逐条比两侧：文档里那一行要写出这个默认值，`cmd -h` 的输出里也必须是同一个值。

**第一版有两个真实的漏判，都是注入时才发现的：**

- `--addr` 那行同时含 `127.0.0.1:8080`（示例）与 `:8080`（默认）。用 `strings.Contains(line, want)` 时，把默认值改成 `:9090` 仍然匹配示例里的那个 `:8080`，测试照绿。改成「值必须紧邻 `by default` / `default` / `; X,` 三种写法之一」才红。
- 字符串 flag 的 help 输出把默认值带引号（`(default ":8080")`），数字与时长不带。守卫第一版没去引号，于是报 `":8080"` ≠ `:8080` —— 那次是守卫自己错，不是文档错。

**守卫还发现文档少写了一个数。** `--max-active` 的默认 8 从来没写进表格，而下一行的 `--max-queued` 却说「0 means 8x max-active」——读者要算出实际队列深度就得先知道那个 8，却没有任何一行给他。已补。

八次注入，两个方向各四次，全部变红：

| 注入                                  | 结果      |
| ------------------------------------- | --------- |
| 文档 `:8080` → `:9090`                | 红        |
| 文档 `5s` → `30s`                     | 红        |
| 文档 `3s` → `9s`                      | 红        |
| 文档补的那个 `8` → `9`                | 红        |
| 代码 `shutdownGrace` 5s → 30s         | 红        |
| 代码 `healthcheck` timeout 3s → 9s    | 红        |

这张表只列了六行：另外两次是上一条里描述的第一版漏判，它们的作用是证明「看着像在查」的写法可以连续放行两次错误值。

### metrics 一节自述的三个数字，改错后一个测试都不红，2026-11-29

`docs/cli.md` 的 metrics 一节除了那张 17 行的表，还给了三个关于**自己尺寸**的数字：

- 「Sixteen families come to 52 lines on a paged server」
- 「a contiguous server exports twelve families」

`TestMetricsDocListsEveryMetric` 守着表里的**名字**（对着一次真实 scrape 双向比），这三个数它一个都不读。实测：把 52 改成 53、Sixteen 改成 Fifteen、twelve 改成 eleven，`internal/server` 整套全绿。

先测了一遍三个数是不是对的：paged 16 族 52 行、contiguous 12 族 40 行，都对。所以这是「当前正确但没人守」，不是过期。

补 `TestMetricsDocStatesTheCountsAScrapeProduces`。它真的起两种 server 再数——paged 与 contiguous 各一次，因为那四个 `kv_pool_*` gauge 只在有池时出现，contiguous 的 12 就是 16 减 4。

**这个守卫写了四版才对，每一版都是被注入否掉的：**

| 版本 | 写法                                  | 注入什么，结果                                                           |
| ---- | ------------------------------------- | ------------------------------------------------------------------------ |
| 1    | 把数字写进短语（`"52 lines"`）再比    | 改成 `53 lines` 时红，但报的是「这个短语没了」——数字比较那条分支根本没跑 |
| 2    | 短语与数字分开，数字用 `strconv.Atoi` | 英文数字（`Sixteen`）解析失败，报「读不出数字」                          |
| 3    | 加英文数字表                          | 表里是小写，文档里是 `Sixteen`，大小写不匹配                             |
| 4    | 比较前 `ToLower`                      | 三种注入都打到「文档说 X，scrape 给出 Y」这条消息上                      |

第 1 版和第 3 版的失败方式特别值得记：**它们都红了，但红的不是那条该红的断言**。一个守卫因为「找不到我认识的文本」而红，与因为「数字不对」而红，在 CI 输出里看起来都是红。区别在于前者在数字错误**恰好等于文档里另一个数**时会放行。这不是假想——第 1 版就是这个形态，`"52 lines"` 既是短语又承担了期望值，两边一起变就无所谓。

代码侧也注了一次：往 builder 里加一个族，守卫立刻报 scrape 给出的族数不对。

这条与本会话早先那条「注入变红只证明测试能分辨变化，不证明它拦的是缺陷」是同一件事的延伸：**还要看红在哪一行**。

### 一轮没有找到缺口的核对，2026-11-29

这一轮按上一轮的方法（先注入、看红在哪一行）扫了七处，全部**当前正确且已有守卫或不需要守卫**。记下来是因为「查过、没问题」与「没查」在事后看不出区别。

| 核对对象                                                                      | 结论                                                                                                     |
| ----------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `doc.go` 的「param 在一个字段出错时存在、body 级错误时缺席」                  | 成立。`server.go:3000` 传空 param，`errorBody.Error.Param` 带 `omitempty`，实测响应体里确实没有这个字段  |
| body 级错误的三个码（`invalid_json`/`body_too_large`/`unsupported_encoding`） | 与 `doc.go` 列的八个码一致，`TestEveryErrorCodeIsDocumented` 已守                                        |
| `internal/chat/doc.go` 的「eight filters」                                    | 七个 `case` 覆盖八个名字（`first`/`last` 共用一个分支），且 `TestDocumentedFiltersMatchTheParser` 双向守 |
| `supportedFilters` 与 `evalFilter` 两份清单                                   | 一一对应。从 `supportedFilters` 删掉 `selectattr` 后 5 个测试变红                                        |
| `internal/chat/doc.go` 的七个 is-tests 枚举                                   | 准确：`defined`/`none`/`mapping`/`iterable`/`string`/`true`/`false` 全部在 `expr.go` 与 `eval.go` 里     |
| 12 个 internal 包是否都有 `doc.go`                                            | 全部都有                                                                                                 |
| 生产代码与文档里引用的 138 个测试名                                           | 全部存在，0 个失效                                                                                       |

最后一项值得展开：`TestDocsCiteRealTestNames` 的注释写明它只读 `docs/*.md` 与
`internal/*/doc.go`，并说「if you find a stale name outside these documents, the check to
extend is this one」。按这个提示把范围扩到**所有非测试 .go 文件**再跑一遍，138 个引用
全部有效。

全仓扫描（含测试文件）曾有六个名字找不到定义。逐个看过去，五个是测试**故意引用**的
反例：`internal/arch/testnames_test.go` 用两个不存在或写错的名字说明 `go test -run` 匹配
不到时仍打印 ok；`checkguard_test.go` 用它自己的演示名字；另有 `TestMain` 与被截断的
半截前缀各一。第六个在 `engine_test.go:3517`，那条注释自己就写着「no such test exists,
and searching the package for what it described turned up none」——是已记录的更正，不是
失效引用。

这一节一开始把这些名字照抄了过来，`TestDocsCiteRealTestNames` 立刻报红：它读
`docs/*.md`，而文档里出现一个不存在的 `Test...` 就是它要防的那件事。**举反例不能把反例
写成正文里的引用**——改成描述而不点名之后才通过。

所以「注释里的测试名会失效」这个担心，在产品代码与文档这一半**已经守住了**，不需要扩范围。真要扩到测试文件，得先处理那 5 处故意引用，而那正是 `TestDocsCiteRealTestNames` 的注释里说的「an exclusion list that would itself go stale」。

### 差分探测扫流式路径，四处等式都在，第五处是一条注释，2026-11-29

按 `AGENTS.md` 那条「差分探测的判据要写成等式」重新扫了一遍流式路径，想找**没有测试的数得出的不一致**。

四处都已有等式断言，且都有判别力：

| 不变量                                                       | 守卫                                                        |
| ------------------------------------------------------------ | ----------------------------------------------------------- |
| 流式累积的 logprob 条目描述客户端累积的文本                  | `TestStreamedLogprobsCoverExactlyTheStreamedText`，七个用例 |
| 流式与非流式对同一 seed 请求给出相同文本、相同偏移、相同概率 | `TestStreamingLogprobsMatchBlocking`                        |
| `n > 1` 时按 index 重组等于非流式的对应 choice               | `TestStreamingSeveralChoices` 及其 stop 变体，两个端点      |
| `best_of` 的选择 = 按响应里报告的那些 token 的均值排序       | `TestBestOfReturnsTheBestCandidates` 独立算一遍再比         |

`n > 1` 那条专门注入了一次：把 `streamOneChoice` 的 index 参数固定为 0，三条测试同时变红（`TestStreamingSeveralChoices`、`TestStreamingSeveralChoicesWithStop`、`TestFeatureInteractions`）。所以这一侧不是「有覆盖没判别力」。

**第五处不是一个缺失的等式，而是一条读起来像一件事的注释。** `scoreShown` 的重心判定是

```go
if shown <= 0 || shown > len(c.samples) {
    return math.Inf(-1)
}
```

两个条件共用一个返回值，注释只用一句话解释了「没有每 token 分数的候选排最后」。核对之后：

- `shown <= 0` 可达——stop 字符串吃掉整段文本时 `keptTokens` 返回 0，`TestShownTokensAppliesTheStopCut` 已经断言过。
- `shown > len(c.samples)` 不可达——`shown` 只来自 `shownTokens`，它是 `keptTokens` 的 `keep`，循环上界就是 `len(described)`，而 `described` 由 `c.samples` 派生。

这条分支保留是对的（去掉之后越界的切片表达式会 panic，而不是让候选排最后），但注释里没写明哪个可达哪个不可达，而两者的返回值相同，读的人会以为它们是同一类情况。补了四行说明，并写清「保留是因为它把 panic 换成排最后」。

这条按 `AGENTS.md` 的约定处理：**不可达的错误路径说明它所在的层是对的，不为它伪造内部状态去凑覆盖率**，但要说清楚是哪一半不可达。

顺带一个探测脚本的错误值得记：我自己构造 `choiceResult{out: [...]}` 而不填 `samples` 的 id，`shownTokens` 返回 0，看起来像「`shown <= 0` 才对」。实际是 entries 没有字节可数，与判定无关。现成的 `TestShownTokensAppliesTheStopCut` 注释里正好写着这个坑：「a zero id is outside the vocabulary, so the described entries would have no bytes and the count would be zero for a reason that has nothing to do with the cut」。

### `helpFor` 的 `case "model"` 是冗余的，而它的注释说反了，2026-11-29

`cmd/orbix/main.go` 的 `helpFor` 原本是

```go
case "run", "chat", "serve", "bench", "healthcheck", "version":
    return run([]string{command, "-h"})
case "model":
    return run([]string{"model", "-h"})
```

注释解释这个单独的分支说：「The only case that is not `-h`-able is `model`, whose help lives on the subcommand.」

**这句话两个方向都错了。** `model -h` 能工作；而且两个分支的行为完全相同——第一个分支就是 `run([]string{command, "-h"})`，`command` 在这一支里恰好也是 `"model"`。实测把两支合并，`orbix help model` 的输出逐字节相同。

合并后删掉四行，注释改成事实。

这一处是「给未测分支补测试」时发现的：`helpFor` 的两个独立分支（`model`、`help`）此前没有任何测试，`TestHelpForACommandPrintsThatCommandsFlags` 只驱动 `run(["help", cmd])` 走第一个分支。补测试时先合并 `model` 试了一下，发现不该红的没红，顺着查下去才看到分支本身多余。

**补的测试只留了能判别的那一半。** `help help` 那支断言它在打印总览，但注入验证时把一个显然错误的实现换上去——`return run([]string{"help", "-h"})`——测试仍然绿，因为那条路径最终也走到 `usage()`。按 `AGENTS.md` 那条「有些改动在测试层面根本不可观测，这时不要写一条通过但无判别力的测试」，删掉这半，把「为什么不可观测」写进测试注释。

`help model` 那半有判别力：把 `model` 从 case 列表里整个去掉，测试报 `help model: unknown command "model"`。

四处守卫读数随之复算：`cmd/orbix` 代码行 4074 → 4078（合并净减 4 行，测试注释净增 8 行）、测试行 9337 → 9371、比例 2.29 → 2.30、合计 30638 → 30642，以及 `AGENTS.md` 的 CLI 非测试行数 4068 → 4072。

### 一百行的纯校验函数，零测试，2026-11-29

`validateServeFlags` 从 `cmdServe` 里拆出来后有一百行、八条拒绝条件，而它**没有任何测试**。`cmdServe` 自己的覆盖率是 39.4%，注释里写明原因是「要跑完整模型加载再阻塞在 listener 上」，所以那八条拒绝只能靠手工触发。

补 `TestValidateServeFlagsRefusesEachBadValue`，九个子测试（`--otlp-endpoint` 两种坏法各一条），每条断言**消息里的数据**：flag 名，以及消息里带的值。

**写测试时核出一处不直观的设计。** `--addr` 会检查两次：

```go
if _, err := net.ResolveTCPAddr("tcp", v.addr); err != nil { ... }
if _, port, err := net.SplitHostPort(v.addr); err == nil {
    if _, perr := strconv.Atoi(port); perr != nil { ... }
}
```

读起来像第二条是第一条的兜底，实测不是：

```text
127.0.0.1:http         ResolveTCPAddr=<nil>  | Atoi("http") = invalid syntax
127.0.0.1:notaport     ResolveTCPAddr=lookup tcp/notaport: unknown port | Atoi 也会失败
:http                  ResolveTCPAddr=<nil>  | Atoi("http") = invalid syntax
```

`ResolveTCPAddr` 会把**已知服务名**（`http`、`ssh`）解析成端口号，所以它对 `:http` 返回 nil；拦住它的是 `Atoi`。反过来 `notaport` 这种未知名字两条都会拒。**只留第一条会让 `:http` 一路走到 `net.Listen`**，而那正是第二条消息写着要防的事。

九次注入逐条验证判别力。两次注入本身有问题，都记下来：

| 注入                               | 结果                                                                        |
| ---------------------------------- | --------------------------------------------------------------------------- |
| 删掉 `SplitHostPort`/`Atoi` 那整段 | **编译失败**——`strconv` 成了未使用 import。改成 `&& false` 才编译通过并变红 |
| `shutdownGrace < 0` → `< -1000`    | **没红**——`-1000` 是纳秒，`-1 * time.Second` 仍然小于它。用 `&& false` 才红 |

第一条正是 `AGENTS.md` 里那条「注入之后先 `go build`」：删掉一个有副作用的 import 会让包编不过，而 `go test` 会跑上一次的二进制报告旧结果。第二条更隐蔽——**注入得太弱**，改了条件但没改到能落进测试覆盖的那一段。

八条拒绝条件全部有判别力：`--max-active`、两种 `--otlp-endpoint`、`--shutdown-grace`、两种 `--addr`、`--max-queued`、`--max-tokens`、`--prefix-cache`。

### 一个测试的注释说「覆盖每个分支」，实际少了两个，2026-11-29

`internal/chat/template_test.go` 里 `TestSelectAttrTestsAreNotTheOnesTheIsOperatorTakes` 的注释写着：

> Each case is one branch of applyNamedTest, including the argument-count refusals, which are the reason the function is a switch rather than a table.

`applyNamedTest` 的四个测试名里，三个不接受参数（`defined`、`none`、`boolean`），一个接受一个（`equalto`/`eq`/`sameas`）。实际覆盖的拒绝只有 `defined` 与 `equalto` 两条——**`boolean` 和 `none` 的参数个数检查没有任何断言**。

这两个分支都可达：实测 `{{ messages|selectattr("role", "boolean", "extra")|list|length }}` 报 `chat: the boolean test takes no argument`，`none` 同理。所以这不是死代码，是没测到的活代码。

补两条子测试后，注释里的说法才成立。同时给注释补了一段，写明「四个拒绝都是用例，不是最先写的那两个」以及注入验证的结果。

逐个注入确认判别力：把 `boolean` 和 `none` 的 `if len(rest) != 0` 分别改成 `&& false`，对应的子测试各自变红。第一次尝试直接删掉整个 `if`，编译失败——`fmt` 变成未使用 import——这正是上一轮记下的同一个坑，改 `&& false` 才编译通过。

**这类「注释宣告的范围大于测试实际覆盖的范围」值得单独记一笔。** 它与「守卫过期」是同一族但方向相反：守卫过期是测试还在跑却不看原来那件事；这一条是注释说了一件测试从没做过的事。两者在 CI 里都表现为绿，区别只在于读注释的人和读测试的人是不同的人。

`internal/chat` 测试行 5849 → 5867，比例仍是 1.58；合计 75597 → 75615。

### 同一分支，`run` 层面测不出来，`helpFor` 层面测得出，2026-11-29

上一轮删掉了 `help help` 那半测试，理由是「把分支换成 `run([]string{"help","-h"})` 后测试仍绿」。这个结论对**那一层**成立，对本轮这一层不成立。

`helpFor` 的 `help` 支现在直接调用 `usage()` 并返回 nil。改测法：

```go
out := captureStdout(t, func() {
    if err := helpFor("help"); err != nil { t.Errorf(...) }
})
```

注入 `return fmt.Errorf("probe: wrong")`，这条立刻红。上一轮那种写法——`run([]string{"help", "help"})`——不会红，因为顶层分发器已经先选中了路径，`helpFor` 的返回值不再影响结果。

**这是本会话第三次遇到「不可观测」的判断只在某一层成立。** 前两次是 `settleHandlers`（`drainAndStop` 测不出）与 `scoreShown` 的不可达半支；那两次的结论是「换一层也测不到」，这次是「换一层就测得到」。判据要写成带范围的：不是「这个分支不可观测」，而是「在 `run` 这一层不可观测」。

顺带核对了覆盖率清单里其余的低分函数，都没有新发现：

| 函数                       | 覆盖率      | 结论                                                                       |
| -------------------------- | ----------- | -------------------------------------------------------------------------- |
| `checkTools`               | 96.4%       | `TestCheckToolsRefusesWhatItCannotHonour` 的注释逐条对上，每条拒绝都有断言 |
| `checkToolChoice`          | 100.0%      | 无缺口                                                                     |
| `jsonAsks`                 | 100.0%      | 无缺口                                                                     |
| `shapeName`                | 75.0%       | 末支注释已写明不可达且说明不作为测试目标，是已记录的取舍                   |
| `NewTraceID` / `NewSpanID` | 80.0%       | 未覆盖支是 `crypto/rand` 失败；不可在测试中稳定触发，按仓库约定不伪造      |
| `uintAs` / `floatAs`       | 80% / 87.5% | 余下是 `uint`/`float32`/`float64` 目标类型与 `n > MaxInt64`，低频路径      |

`cmd/orbix` 测试行 9465 → 9479，合计 75615 → 75629。

### 实跑四个不进 `check` 的门槛，数字全部对上，2026-11-29

这一轮把「外部对照」与「跨平台构建」两类门槛实跑了一遍，逐项对着 `AGENTS.md` 与文档里的说法核。

| 门槛                | 实跑输出                                         | 文档说法              | 结论         |
| ------------------- | ------------------------------------------------ | --------------------- | ------------ |
| `just xcheck-quant` | `14 formats, 14 agree, 0 differ, 14750 values`   | 14 种格式、14750 个值 | 一致         |
| `just xcheck-rope`  | `8 cases, 8 agree, 0 differ`                     | 8 组参数              | 一致         |
| `just xcheck-pre`   | `10 families, 1200 inputs, 1200 agree, 0 differ` | 未写数字              | 无声明可核对 |
| `just cross`        | 5 个目标全部构建成功                             | 5 个平台              | 一致         |

`xcheck-quant` 的 14750 是本会话早先修过的一个数（原写 17770），现在实测吻合。`xcheck-pre` 的 1200 在 `AGENTS.md` 里没有对应说法，所以不存在可核对的声明——**「没有声明」也是一种状态**，值得与「声明错了」分开记。

`just cross` 那段配方比单纯「能编译」严：五个目标编译完之后逐个用 `go version -m` 回读 `CGO_ENABLED=0` 标记，所以一个「悄悄带上 cgo」的构建会被抓住。实测五个产物都是这个标记，而且携带的 `vcs.revision` 与 `HEAD` 逐个一致。

顺带核了两处路线图声明：

- `performance.md` 的 `v0.4` 说 `Q8_K` 是「唯一未解码的 K-quant」。实测 `Decode(Q8_K, ...)` 返回 `quant: cannot decode Q8_K`——明确拒绝，不是静默跳过。
- `performance.md` 的 `v1.0` 说「A CI matrix building five targets and testing two」。CI 里只有 `ubuntu-latest` 与 `macos-latest` 两个 job 在运行测试，`cross-build` job 在 ubuntu 上交叉编译五个目标，与「five targets and testing two」吻合。

也核了 `performance.md` 的快照纪律：第 11 行与第 268 行给出的都是带 `-benchtime=3s -count=3` 的完整复算命令，符合 `AGENTS.md` 那条「快照要写明复算命令」。这两个数本轮没有再跑（一次要几分钟，且 `AGENTS.md` 记过同一份对比用不同 benchtime 会差 19%），只核对它们**声称的复算方法**是否写清。

四处门槛、两处路线图声明、一处快照纪律，全部成立。这一轮没有改动。

### 「现在是 N 例」这类写法会自己过期，2026-11-29

实跑 `just jinja-diff` 得到 `1016 cases compared, 1003 agree with Jinja2, 4 diverge by design, 9 unsupported constructs refused, 1 skipped`，与「复算清单」两处记录（第 1217、1676 行）逐字一致。

但同一份文档的第 529 行还写着另一种说法：「门槛从 exit 1 回到 exit 0（当时 598 例，后来 712 例，Qwen3 的构造补进来之后是 908 例，**现在是 967 例**）。」

**同一份文档里两个「当前值」，一个 967 一个 1016。** 三段数字（598 → 712 → 908）是历史，最后那个「现在」在写下时正确，之后语料增长就没人回来改。

改成「598 例 → 712 例 → 908 例 → 967 例；此后再长，当前值见「复算清单」的实跑记录」——保留演化史，把「当前」指向唯一一处会被实跑更新的地方。

判据：**「现在是 X」是一个会过期的断言，而且过期时不报错。** 要么写成带日期的历史（「2026-11 时为 967 例」），要么指向单一事实源。这一处两者都没做，所以它同时是对的（写的时候）和错的（现在）。

同轮还实跑了两个门槛：

- `FUZZTIME=5s just fuzz`：十个 target 全部 PASS。注意配方参数写法——`just fuzz FUZZTIME=5s` 会报 `justfile does not contain recipe FUZZTIME=5s`，因为 `FUZZTIME` 是 `env()` 读的，要作为环境变量传。`TestFuzzRecipeFindsEveryFuzzTarget` 守的是「配方能找到每个 target」，比守数量更强。
- `just jinja-diff` 的四个数字没有任何测试读取（`just check-guard` 查一个不存在的守卫名时退出 2，说明该名字没有测试）。它们靠人实跑更新，这次核对了，与记录一致。

### 排除项没有理由时，它不是配置，是谜，2026-11-29

`.rumdl.toml` 的 `exclude` 从初始提交起就有两条，没有一行注释说明理由：

```toml
exclude = [
    "CLAUDE.md",
    "AGENTS.md",
]
```

后果是每轮核对都要重新调查一次。本轮实际走的弯路：`just docs` 报 `12 files`，`git ls-files '*.md'` 数出 13 个，`git check-ignore` 说没被忽略，我以为找到 bug 了。逐个文件单独 lint，13 个每个都报 `1 file`；合起来仍是 12。把 `USAGE-VALIDATION.md` 改坏，它**会被报错**——所以不是漏扫，只是计数口径不同。最后才发现是这两条排除：13 减 AGENTS.md 等于 12。

两条排除的实情不同，写进注释时才分清楚：

- `CLAUDE.md` **不在仓库里**。这条是给「把个人 agent 指令软链进来」的贡献者用的，对自己目录下不存在的文件排除。
- `AGENTS.md` 在仓库里，但**过不了 Markdown 规则也不该硬过**。实测 `rumdl check --no-exclude AGENTS.md`：36 个问题，其中 25 个是外观（表格对齐、列表项间空行），11 个是 `MD013` 超长行。那些长行每一条都是**一段完整的论证**，为满足 512 字符上限而折行会把一个论证拆到两行，在指令文件里换不到什么。

`rumdl fmt` 能修掉那 25 个。我试过：它不仅改表格对齐，还重排了列表空行，然后在 11 个 `MD013` 上停住。**净结果是留下一份半自动半手工的差异，而门槛仍然是红的**，所以我回滚了格式改动，改为把取舍写进配置。代价明确：改 AGENTS.md 不会有 Markdown 检查。这个代价写在注释里，而不是留成一个需要每轮重新调查的谜。

三个数字（36 / 25 / 11）都在注释里，都实测核对过。

**这一轮的教训是可操作的**：一条排除、一个 `disable`、一处 `skip`，都是「有人判定过某事」，判定本身该留在文件里。仓里其它守卫写得都很细，唯独配置层的这两条只有结论没有依据。

### 配置层的注释可以逐条核对，这本轮做了，两处是错的，2026-11-29

沿用上一轮 `.rumdl.toml` 的做法，把 `.golangci.yml` 里每条抑制逐条核了一遍。先确认四条排除**都不是空操作**——删掉整个 `rules` 块，`just lint` 报 15 个问题（14 个 errcheck + 1 个 staticcheck），四类各有着落。然后读理由。

**两处数字与事实不符：**

1. QF1002 那条说「三个空白字节」。`lexExpr` 的 switch 实际是 `c == ' ' || c == '\t' || c == '\r' || c == '\n'`——**四个**。已改。
2. `depguard` 那条说「Two leaves have no reverse edge to close」，紧挨着一份列了**五个**包的 `files` 列表。读起来像这五个都需要各自的规则，实际 `deny` 只有两条（`tokenize`、`quant`）；其余三个（`chat`、`kernel`、`otel`、`gguf`、`f16` 里的几个）是因为「从它们出发不能碰到兄弟叶子」，不是因为各自要一条规则。已把两者分开说清，并补上 `chat` 与 `otel` 已经在 `layers_test.go` 的层级表里（`chat` 第 6 层、`otel` 第 0 层），`depguard` 补的是那张表表达不了的同层情况。

顺带发现一处**注释正确、是我查错了**：那两条 `errcheck` 排除说「Flush 每段检查一次」。我先用 `grep 'if err := tw.Flush'` 数出 0 处，几乎要判成「注释声称的错误处理不存在」。实际三个 `tw.Flush()` 后面各有一行 `ew.err` 检查（`inspect.go:69`、`:218`、`:241`），`errWriter` 记住首次写错误，Flush 之后统一返回。**这就是「搜索方法挡住被测对象」的又一例**：`if err := x` 只是错误处理的一种写法。

修正后的注释把这层机制指名到行，并说明两条排除缺一不可。

`depguard` 规则本身也注入验证过：往 `internal/chat` 加一条对 `internal/quant` 的 import 并在代码里真用上，`just lint` 报 `depguard: 1`。**第一次注入失败**——只加 import 不使用时 `go build` 因为未使用 import 先失败，`depguard` 根本没机会跑；补上一行使用才测到目标。这与 `AGENTS.md` 记的「注入之后先 go build」是同一件事的变体：**编译不过时，被测的检查器没有运行，而不是通过了。**

### Markdown 的三个空白属性，由不同的钩子分别守着，2026-11-29

`.pre-commit-config.yaml` 里 `trailing-whitespace` 排除了**所有** `.md`：

```yaml
exclude: (internal/chat/testdata/.*\.jinja|\.md)$
```

注释解释了为什么正则不能锚定（要同时匹配 `docs/usage.md` 与模板资产），但没说明**排掉整个 Markdown 之后谁来管它**。这轮把三种空白属性逐一实测：

| 改法               | `trailing-whitespace` | `rumdl`               | `mixed-line-ending` |
| ------------------ | --------------------- | --------------------- | ------------------- |
| `.md` 行尾三个空格 | Passed                | **MD009，并自动修复** | —                   |
| `.md` 末尾无换行   | Passed                | **报错**              | —                   |
| `.md` 用 CRLF      | Passed                | **No issues**（不管） | **Failed，改成 LF** |

所以三种属性都还有人守，只是分工不同。第三条尤其值得记：**rumdl 不看行尾**，CRLF 完全靠 `mixed-line-ending`，而那个钩子恰好**没有**排除 `.md`。两个排除项的范围差一格，拼起来才是全覆盖；去掉 rumdl 那对钩子，第一个排除就变成真缺口。

## 两次测试方法错误，都出在「工具扫的范围」

这轮有两次差点写出错误结论，原因相同——**被测对象不在工具扫的范围内**。

**第一次**：在仓库根创建 `probe_ws.md`（未跟踪），写入尾随空格，`just hooks` 报 `trim trailing whitespace ... Passed`，据此几乎判定「Markdown 的尾随空格无人管」。

实际这不是缺口：`just hooks` 跑的是 `prek run --all-files`，而 `--all-files` 指**git 跟踪的文件**。未跟踪的探针文件根本没被扫。换成已跟踪的 `CONTRIBUTING.md` 再测，`mixed line ending` 立刻报 `Failed` 并改写了文件（`od -c` 确认全是 `\n`）。

**第二次**是同一个错的另一半：我用未跟踪的 `probe_crlf.md` 测 `mixed-line-ending`，也得到 Passed，于是有了「CRLF 无人管」的错误印象。`prek run mixed-line-ending --files probe_crlf.md` 显式指定文件时才报 `Fixing`。

判据与 `AGENTS.md` 里那条「搜索范围太窄」是同一类，只是这次的「范围」是**工具的默认文件集**而不是 grep 的路径参数。写探针文件时要么先 `git add`，要么用 `prek run <hook> --files <path>` 显式指名——否则「未跟踪」和「未检查」在输出上完全一样。

**第三次是这一轮的 `just check` 红，而且红得对。** 我把 `prek run --all-files` 写进上面这段叙述，`TestConfigurationDocNamesOnlyRealFlags` 立刻报「architecture-review.md names --all-files, which no command accepts」。它扫的是 `docs/*.md` 全文，防的是文档杜撰出不存在的 flag——我恰好杜撰了一个（`--all-files` 属于 prek，不属于 orbix）。

`notOurFlags` 白名单就是为这类情况准备的，已有三条：docker 的 `--build-arg`、llama.cpp 转换脚本的 `--template-file`，以及 `--drain-timeout`（那条的注释说它「根本不是 flag」，是这个测试证明自己能咬人时虚构的）。加第四条 `--all-files`，去掉它测试重新变红，确认载荷有效。

值得记的是**这条守卫的形状**：它不检查「文档里提到的 flag 是否存在」这种笼统命题，而是把 `docs/*.md` 全文当输入、维护一张显式的他人 flag 白名单。这样一个 `prek` 选项混进中文段落也会被抓住，而不是靠人记得「写外部工具时别带反引号」。

### gofmt 不接受 CRLF，而注释说它接受，2026-11-29

`.gitattributes` 的 `*.go text eol=lf` 给出的理由是：

> Go sources: **gofmt accepts CRLF**, but every diff then shows whole-file changes when a Windows contributor touches a line, and `gofmt -l` reports clean while the file differs.

实测（三行、CRLF 结尾的文件）：

```text
$ gofmt -l m.go
m.go                     <- 报告的正是这个文件，不是「干净」
$ gofmt -d m.go
-package main            <- 每一行都要重写
```

**gofmt 不接受 CRLF。** 它把 `\r` 当作行尾的一部分，整行都需重写。更关键的是 `just check` 里就有 `gofmt -l .`（`justfile:373`），所以一个 CRLF 的 Go 文件会让**门槛直接失败**，而不是像注释说的那样「只是 diff 变大、`gofmt -l` 仍报干净」。

顺带确认 `gofmt -w` 会把 CRLF 改成 LF（`od -c` 显示全是 `\n`），所以 `just fmt` 能修好它。这条配置本身是对的，错的只是它给自己的辩解——而辩解指向的后果比真实后果轻得多。

### Markdown 尾随空格：MD009 允许恰好两个，`.editorconfig` 的 `false` 与门槛一致

另一处注释说「Markdown 尾随空格可能是硬换行，pre-commit 因同样理由排除 Markdown」。上一轮差点据此判它过时，因为这轮我一度以为 MD009 禁止全部尾随空格。

逐个数实测（已跟踪文件，末尾 N 个空格）：

| N   | `rumdl check`                  |
| --- | ------------------------------ |
| 1   | MD009                          |
| 2   | **无问题**（硬换行形式，允许） |
| 3   | MD009                          |
| 4   | MD009                          |

所以 `.editorconfig` 的 `trim_trailing_whitespace = false` **正好等于门槛接受的行为**，不是放宽。原注释的措辞（「pre-commit 因同样理由排除」）读起来像两个独立决定，实际是同一个决定的两处记载：pre-commit 把 `.md` 交给 rumdl，rumdl 允许恰好两个。已改写为含实测数字的版本，并注明本仓目前没有一处硬换行（`grep -rn '  $' docs/*.md README.md AGENTS.md` 无输出）。

### 一条为将来写的规则，应当说明它现在没有东西可测

`.editorconfig` 的 `[go.mod] indent_style = tab` 理由是「go 命令用 tab 缩进 require 块」。而 `go.mod` 现在只有三行、**没有 require 块**——AGENTS.md 的依赖表也写着「目前没有 require 行」。

规则留着是对的（第一个依赖加进来时那条双向 diff 就会开始），但读者无法验证它。补了两行说明：本仓今天没有任何东西检验这条设置。

### CHANGELOG 的开头说「这是第一个 tag 发布」，而文件里列着三个，2026-11-29

`CHANGELOG.md` 第 3 行：

> **this is its first tagged release**

这句话写于 `v0.1.0` 时，之后经过 `v0.2.0`、`v0.3.0` 两个发布都没回来改。同一个文件 30 行下面就是 `## v0.3.0`、`## v0.2.0`、`## v0.1.0` 三个小节——**开头和正文互相矛盾**。

它旁边的 `generated from 1393 commits` 也过期了：`git rev-list --count HEAD` 现在是 **1721**。

### 为什么守卫没抓到

`TestDocsExplainTheirVersionMarkers` 守的是同类问题，但它扫的名单是：

```go
for _, name := range []string{"models.md", "cli.md", "performance.md"} {
```

`CHANGELOG.md` 不在里面，而且**加不进去**：那个测试找的是 `v0.N` 形式的行标记（`versionMarker`），而 CHANGELOG 用的是 `## v0.N.M` 小节标题，正则不匹配。所以它不是「漏了一行配置」，是那个守卫的形状覆盖不到这份文件。

补 `TestChangelogHeaderNamesTheNewestRelease`，只查 CHANGELOG 开头段（`strings.Cut` 到第一个 `\n## `）的两件事：不能出现「first tagged release」或「no release has been」，且必须提到最新 tag。两次注入各自变红——写错版本号报「does not name v0.3.0」，把那句话加回来报「contradicts the body」。

### 修文档时踩到守卫，而守卫是对的

第一版修法把原文引进了正文：

> This paragraph used to say “this is its first tagged release”, which was true when v0.1.0 was cut…

守卫立刻红。这不是守卫过严——**它没法区分「你没这么说」和「你引用了自己不该引用的句子」**，而这正是 `AGENTS.md` 里记过的 `TestDocsCiteRealTestNames` 那次（举反例不能把反例写成正文里的引用）。改成描述而不引用，守卫绿。

顺带确认手改这段是安全的：`just release` 跑的是 `cz bump --yes`，它只在文件顶部插入新版本小节，不重写正文。`cz bump --dry-run` 实测不改动任何文件。

`internal/arch` 测试行 4888 → 4929，合计 75631 → 75672。

### README 的三条承诺逐条实跑，都对，2026-11-29

`AGENTS.md` 要求「README 里承诺的 CLI 命令和 just 配方必须真的可用」。README 只承诺三条命令，全部实跑：

| 承诺                                                                                     | 实跑                                                                           |
| ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| `orbix serve --model ./models/... --addr :8080` 在缺文件时报 `no such file or directory` | `orbix: serve: open ./models/nope.gguf: no such file or directory`，退出码 1   |
| `orbix healthcheck` 是镜像的探针                                                         | 对真实 server 返回 `ok: http://127.0.0.1:19999/healthz serving tiny`，退出码 0 |
| `just docker` 在本地建同一镜像并打印版本                                                 | 本机**没有 docker**，无法验证；CI 的 docker job 覆盖它                         |

README 的包表也逐条核了两处具体数字：`internal/f16` 说「every one of the 65,536 patterns」，`f16_test.go:234` 与 `:264` 都是 `for h := range 0x10000`，属实；`internal/tokenize` 说「SentencePiece and byte-level BPE」，`tokenize.go` 里 `bpeBytes`（GPT-2 字节表）、`bpeKeep`、以及 BPE 的预切分都在。

### 有一处时间花在了自己的测试方法上

测 `serve` 缺文件时先写成：

```bash
./bin/orbix serve --model ./models/nope.gguf --addr :8080 2>&1 | head -3
```

看到的退出码是 **0**。差一点去查「为什么报错还退出 0」——实际是 `head` 的退出码（`AGENTS.md` 里记着这一条，我看到读数立刻改了测法）。去掉管道重测，真实退出码是 **1**。

这类错误的共同点是**测量工具的报告被当成了被测对象的报告**：`head` 的退出码、`2>/dev/null` 吞掉的输出、`|| true` 抹平的状态。本会话已出现四次，每次都是同一条。

### 顺便确认的一件对的事

`docs/usage.md` 说 healthcheck 会继承 `http_proxy`，但 Go 自己的 proxy 解析豁免 `localhost` 与 `127.0.0.1`，所以镜像里那个探针不受影响。实测：起一个真 server，`http_proxy=http://127.0.0.1:1`（死端口）下跑 `healthcheck --addr http://127.0.0.1:19999`，仍然返回 `ok`、退出 0。文档那句「measured, … answers `ok` with `http_proxy` pointing at a dead port」逐字属实。

### 没有加守卫，理由

`internal/arch` 已经有四个测试读 README（doc 路径、符号、链接、路由表），但没有一处检查「README 承诺的命令能跑」。这一项**不该**做成单元测试：它需要起 server、读 fixture，与 `AGENTS.md` 的「单元测试不依赖网络和真实模型文件」冲突。CI 的 docker job 与 smoke 路径覆盖了端到端部分，README 三条命令本轮人工复跑过。

### 第四次复跑同一个 mutate 计数，这次什么都没发现，2026-11-29

上一轮的发现是「一个恒真的断言」（`TestStreamChunksShareOneTimestamp` 断言所有 chunk 的 `created` 相同，而这个相同是构造保证的）。这一轮想用 `just mutate` 系统性地找同类：没有判别力的测试，`mutate` 会报存活。

跑了 `llama/prefix.go`：**6 个位点，1 个存活，第 248 行**，与文档里记的完全一致（本节上面「三处存活数经干净复测确认」与「AGENTS.md 的六个存活数全部复核完毕」两节各记过一次）。那个位点是 `entries[key]` 查不到时的 `return false`，而 `pick` 取自 `x.order`、两者同步维护，且 `evictTail` 自己在上文已经用 `if _, ok := x.entries[key]; !ok { continue }` 过滤过一遍，所以不可达。

**这是一次重复劳动**，记录在此是为了标出这条路已经走到头：AGENTS.md 里九个存活数在本会话内已被串行复测过两轮，`prefix.go` 这一处是第三次。重复跑不会带来新信息，只会花掉一次全套 `just mutate` 的时间。

### 试过但放弃的两条路

**`internal/arch` 8.4 秒的耗时不是浪费。** 最慢的几个测试各约 1 秒（`TestCheckGuardRecipeFindsThePackageOfEveryTest` 1.45s、`TestCLIDocOnlyCitesFlagsThatExist` 1.06s、`TestFlagDocCoversEveryCommand` 1.03s）。前者的循环对 1450 个测试声明逐个 `regexp.MustCompile`——正则里内嵌了各自的名字，无法复用编译结果，**这 1.45 秒就是它要验的东西的成本**。我把循环里的 `os.ReadFile` 加了缓存，从 1.54s 只降到 1.45s，说明文件读取不是瓶颈，随即回滚：没有收益的复杂度不该留下。

**静态扫描找「零判别力断言」失败了。** 写了个 AST 脚本找「断言里有两个以上裸观测值」的 `t.Errorf`，结果 `bench_suite_test.go` 一个文件就报了十几条——全是 `t.Errorf("...got %d want %d", got, want)` 这种**正常**比较。`got` 与 `want` 都是标识符，与「两个观测值互相比」在语法上没有区别，除非知道 `want` 是字面量或常量。判据得写成「这个断言的期望值是否独立于被测代码」，那是语义判断，静态扫描给不出。

### 文档里两条采样承诺没有守卫，补上了，2026-11-29

上一轮确认注入是唯一可靠的检测手段，这一轮用它扫 `docs/usage.md` 里可机械验证的承诺。两条没有对应的测试：

**一、`temperature` 没有上限。** 文档写得很明确：

> `temperature` has a floor but no ceiling: a negative value is refused with `invalid_value`, while `3`, `5` and `100` are all accepted. OpenAI documents 0-2, so a request above 2 that works here would be refused there.

而拒绝表里每一条都是**下界**（negative temperature、top_p below zero、negative top_k），只有 `top_p` 有上界。所以一个“OpenAI 说 0-2，那我们也加个上限”的改动——听起来完全合理——会让套件保持全绿，而页面继续承诺 2.5 可用。

补 `TestTemperatureHasNoCeiling`：两个端点 × 六个值（0、2、2.5、3、5、100）。注入 `if t > 2 { return error }` 之后 **8 个子测试变红**（每端点 4 个超限值）。`2.5` 是要紧的那个：只有它能把「无上限」和「上限在 2」区分开，因为 3、5、100 在后者下也会被拒。

**二、`n > 1` 在 greedy 下返回相同的 choices。** 文档说：

> The choices differ from each other only when sampling is on... at the default `temperature: 0` every choice takes the same argmax and `n` copies of one completion come back... That is not a bug in the seed handling: the per-choice seeds are distinct, but a greedy sampler never reads one.

这条比上一条更值得守，因为它**反直觉**：`n: 4` 读起来是“要四个答案”，拿到一个答案重复四遍看起来就是缺陷。补 `TestChoicesDifferOnlyWhenSamplingIsOn`，成对断言：

| temperature | 实测                      |
| ----------- | ------------------------- |
| 0           | 4 个 choice，**1** 种文本 |
| 0.9         | 4 个 choice，**4** 种文本 |

两个都必须断言，缺一不可：「四个相同」单独成立的话，一个忽略 `n`、无条件返回四份拷贝的实现也能通过。

注入验证：把 `t == 0` 改成 `t = 0.9`（greedy 变采样），测试报 `4 distinct texts across 4 choices, want 1`。

### 一次搜索范围错误，与上一轮同类

我先 grep `at most 8` 找 `n` 上限的测试，只找到一条注释提到它，几乎要判「上限没测」。实际 `TestDocumentedCapsAreTheOnesEnforced` 用表格测了三个上限（5、20、8），而且注释里明确写了「用常量对比会让两边一起变，所以这里写字面值」——比我打算补的还严。

错在**把注释里的措辞当成代码里的措辞**去搜。这与 `AGENTS.md` 记的「按文件名推断实现位置」是同一类：搜索时假设了命名是系统性的。判据仍是那条——说得出这条 grep 看过哪些文件、匹配的是什么模式，说不出来就换一种找法。

### 一个在正确与错误实现下都成立的断言

`docs/usage.md` 说流式与非流式的 usage 都「totals every choice」，并给出 `n=2, max_tokens=6` 时 `completion_tokens: 12`。这条没有测试。

问题不在「没测」，而在**已有的 usage 断言测不到它**。仓库里那条是：

```go
if body.Usage.TotalTokens != body.Usage.PromptTokens+body.Usage.CompletionTokens {
```

这个等式在两种实现下都成立：汇总所有 choice 的（6→12）成立，只报第一个 choice 的（6→6）也成立。它约束的是 usage 内部三格的关系，而文档说的是 `completion_tokens` 与 `n` 的关系。**这是上一轮那个恒真断言的近亲**：不是恒真，而是对要验的那条性质无话可说。

实测三个 n：

| n   | completion | prompt | total |
| --- | ---------- | ------ | ----- |
| 1   | 6          | 3      | 9     |
| 2   | 12         | 3      | 15    |
| 4   | 24         | 3      | 27    |

补的 `TestUsageTotalsEveryChoice` 断言**比值**而不是绝对值（`n=2` 的 completion 是 `n=1` 的两倍，`n=4` 是四倍），这样换 fixture 的分词器不会把它弄红；同时断言 `prompt_tokens` 不随 n 变——prompt 只发一次。取 n=1、2、4 而不是只取 2，是为了让「双倍」不是「翻倍实现」的巧合。

注入验证：把 `for i := range results` 改成只取 `selected[0]` 的长度，测试报

```text
n=2 reported completion_tokens 6, want 12 (twice the 6 of a single choice)
n=4 reported completion_tokens 6, want 24 (6 per choice)
```

### 判据：断言要对着文档说的那个关系

两轮里连着遇到两次同类问题，形态不同但根因一样：

- 上一轮：断言 A 与 B 互相一致（chunks 的 created 相同），但相同是构造保证的。
- 这一轮：断言 `total == prompt + completion`，但这个等式对「漏数 choice」的实现同样成立。

共同点是**断言挑了一个能过的关系，而不是文档承诺的那个关系**。前者通常更容易写——内部一致性、恒等式、邻近字段的比较——正因为容易，它容易被误当成覆盖。判据是：写完一条断言，问它「如果实现按最典型的那种偷懒改坏了，这条会红吗」，答不出来就换一个对着文档措辞的关系。

### 只测一点的边界，让 `<=` 收窄成 `==` 活了下来，2026-11-29

上一轮补了 `reservationWarning` 的 1 GiB 边界，顺手把同一条判据（**断言能不能失败、在哪个输入上失败**）套到其他数值阈值上。

`general.alignment` 的校验是三个条件合取：

```go
if raw != math.Trunc(raw) || raw <= 0 || raw > maxAlignment {
```

上界守得很严：`maxAlignment` 本身必须被接受（`uint32 at the limit` 走的是接受分支），`maxAlignment + 1` 与 `uint32 max` 都断言被拒。注入 `>` 改 `>=` 立刻红。

**下界只有一个点**：`zero`。注入把 `raw <= 0` 收窄成 `raw == 0` 之后，整套对齐测试**仍然全绿**——而负数对齐会被接受。实测 `float32 -32` 加载出 `Alignment=-32`、`TensorDataLoc=64`。负对齐不是“更小的对齐”，拿它做 `align()` 得到的偏移文件头从未描述过。

补两个用例（`-32` 的整数、`-0.5` 的负小数）。`-0.5` 有价值是因为它同时踩中 `raw != math.Trunc(raw)` 与 `raw <= 0`，能区分“哪个条件在起作用”。补完再注入 `== 0`，报：

```text
--- FAIL: TestAlignmentMustBeAWholeNumberInRange/a_negative_whole_number
    alignment -32 was accepted; a negative alignment is not an alignment at all
```

三个条件现在都有注入证据：去掉 `math.Trunc` 一项，`a fraction` 与 `NaN` 都红。

**判据的措辞可以收紧了。** 前面几轮写的是「断言要能失败」；这一轮说明不够——`zero` 这个用例**能**失败，它只是在负方向上不失败。要问的是「**这个条件的每个方向都有用例落在边界上吗**」，而不是「这个条件有没有用例」。

顺带核对过、结论是不用动的两处：`kernel` 的 `minParallelWork` / `workPerWorker` 有一份专门的 `BenchmarkRunnerCrossover`，注释还写明前两个尺寸低于阈值、`parts()` 返回 1，「读成并行与串行对比是错的」——那是本文件另一条经验（注释里的证据要覆盖到常量自身）已经处理过的结果。`humanBytes` 的三个刻度与两个边界也都已覆盖。

### `intAs` 的四种宽度组合，各自缺的是不同的东西，2026-11-29

上一轮把 `general.alignment` 的下界补上了。这一轮把同一条判据（**条件的每个方向都有用例落在边界上吗**）套到 `intAs`——它按目标类型分八支，每支都是 `n < min || n > max` 的形状，注释写明「off-by-one 会让某个值回绕成看起来合理的小数字」。

`TestIntAsEveryTargetWidth` 已经是专门为这件事写的，但逐支核对后有三种不同的缺口：

| 分支                          | 缺什么   | 去掉对应那半之后                                              |
| ----------------------------- | -------- | ------------------------------------------------------------- |
| `int16` / `int32`             | 整个下界 | 套件全绿，`int16(-32769)` 得到 **32767**                      |
| `uint16` / `uint32` / `uint8` | 零这个点 | 把 `< 0` 放宽成 `< -1`，套件全绿，`uint16(-1)` 得到 **65535** |
| `int`                         | 平台宽度 | 只测了 `7`，两个方向都没测                                    |

三种都补了，注入逐个验证过变红。补 `int` 那条时用 `strconv.IntSize` 分平台断言：64 位上 `MaxInt32+1` 必须被接受，32 位上必须被拒。在 `GOARCH=386` 下跑，去掉 `int64(int(n)) != n` 会让它红，而 amd64 上不会——**这条断言的判别力只在一个这台机器不是的架构上存在**，这一点写进了用例注释。

回绕的具体数值值得记下来，因为它正是注释所说的「看起来合理」：

```text
int16(-32769)     = 32767
int32(-2147483649) = 2147483647
uint16(-1)        = 65535
```

三种缺口形态不同，判据可以再说具体一点：

- **整个方向缺失**最容易发现，因为读一遍表格就能看出某些类型只有 max 侧。
- **贴着边界的那个点被换成了离它一格的值**更隐蔽：`uint16(-1)` 读起来就是「负数会被拒」，而它证明的只是 `< 0` 在某个地方成立过，不证明边界在 0。
- **在 64 位平台上恒真的检查**最难：`int64(int(n)) != n` 在 amd64 上永远为假，测试和实现同时「通过」，只有在 386 上注入才能看见差别。

第三种与前几轮那条「测试和被测代码引同一个常量时两边一起变」同型——**测量环境本身让断言失去了对象**。判据：一个检查依赖平台宽度、构建标签或运行时版本时，它的测试要么在另一个环境下跑过，要么断言里写明这个依赖。

### 又一次「以为缺测试」：测试名是英文句子，grep 消息文本搜不到，2026-11-29

`internal/quant/loader.go` 有一段注释解释检查必须**先于读取**：`gguf` 认识 34 种量化格式的长度，这个包只解码 14 种，不先拒的话另外 20 种会分配并读完整份数据再失败（注释记着实测 5 MB）。

本会话连续两轮在找「注释声称的行为没有测试」，于是想看这条有没有。`grep -rn 'unsupported type\|Supported(' --include=*_test.go internal/quant/` 找到四条，全是断言**错误消息文本**的。据此判断「顺序没有被测」，还写了一个 4096 元素、40 字节文件的探针。

判断是错的。文件里已有：

```go
func TestTensorRefusesAnUndecodableTypeBeforeReading(t *testing.T)
```

一个 40 字节文件配一个 4096 元素的 Q8_1：先读的话 `ReadAt` 会因数据不足失败，先检查类型则得到 `unsupported type`——正是我那个探针要做的事，而且还多做了一件我没想的：它接着用 `TensorReader` 断言同一个张量**以原始字节读是合法用法**，所以检查不能挪到 `tensorBytes` 里去。

**判据早已写在 `AGENTS.md`：判定「这里没有测试」之前先 `grep -rn "func Test" <包>` 把测试名列全。** 这轮违反它的原因很具体：我 grep 的是**错误消息的措辞**（`unsupported type`），而测试名是一句英文描述（`RefusesAnUndecodableTypeBeforeReading`），两者不共享任何词。断言消息文本的测试同时也测别的东西时，用消息去反推测试覆盖会系统性地漏掉它们。

所以这条的补充是：**grep 消息文本只能回答「有没有人断言过这句话」，不能回答「这件事有没有被测」**。前者是字符串检索，后者要按行为读测试名。一个测试名写着 `...BeforeReading` 就已经是答案了。

本轮没有产出改动。记下来是为了下次省掉这段路——本文件已经因为「重复造已有测试」记过两次，这是第三次。

### 四个包逐个核对后没有发现缺口，2026-11-29

上一轮踩了「grep 消息文本→误判缺测试」的坑，这轮改成**先把测试名列全、按行为读**，然后逐包核对。四个包、四次探测、四次落空：

| 包         | 想的问题                                                    | 已有的答案                                                                                                     |
| ---------- | ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `otel`     | `Encode` 的两个 skip 条件（id 无效 / 时间无效）是否都测了？ | `TestEncodeSkipsInvalidSpans` 里有个 `backdated` 用例，注释写明「只测 zero 会让删掉 `End.Before(Start)` 全绿」 |
| `otel`     | 两个 `Drops` 开头的测试是否重复？                           | 不是。一个测队列满时 `Record` 不阻塞，一个测 5xx 时 spans 被丢且队列清空                                       |
| `gguftest` | `Bytes` 的两条形状校验和 `NaNScaleTensor` 校验有没有测试？  | `TestModelRejectsBadShapes`（还断言了消息里的具体数字）与 `TestNaNScaleTensorMustNameARealTensor`              |
| `llama`    | 滑动窗口在 decode 路径（`attentionCached`）上测了吗？       | `TestSlidingWindowOnThePagedPath` 与 `TestSlidingWindowOnTheBatchPaths`                                        |

四个包的语句覆盖率是 89.5% 到 96.0%，剩下那些行按 `AGENTS.md` 的分类大多是防御性分支与平台相关路径。

**这一轮记录的是分布，不只是结论。** 从第 20 轮左右开始，每轮的探测命中率在下降：前几轮几乎每次都能找到一个真缺口（恒真断言、无判别力的断言、边界只测一侧），这几轮是 0/4。原因不是探测方法失效——本轮第一次探测如果按老办法 grep 消息文本，会第四次误判。原因是**可发现的那类缺陷已经被找完了**，剩下的要么需要真实 checkpoint（几个 `*_MODEL` 门禁后面的路径），要么是注释里已经写明取舍的防御性分支。

下一次要取得进展，方向应该换：不是继续找「断言写得不够严」，而是找**注释承诺了但代码没做的事**，或者把已有的交叉验证（`just xcheck` 系列、`jinja-diff`）扩到还没覆盖的输入上。这两类都还没系统扫过。

### 复算了「引擎各包已无 0% 函数」这句话，以及两次 grep 自身的错，2026-11-29

`AGENTS.md` 里 `just coverage` 那段写着「实测引擎各包已无 0% 函数，剩的六个是三个 `main`（测试调不到）和 `count.go` 的另外三个函数（开发工具，不是引擎的一层）」。这是本会话早期写的，一直没复算过。

跑 `just coverage` 数了一遍，**六个，逐个对上**：

```text
cmd/orbix/main.go:17      main
scripts/count.go:29       main
scripts/count.go:111      printTable
scripts/count.go:155      printLong
scripts/count.go:178      relTo
scripts/genfixture/main.go:22  main
```

三个 `main` 测试确实调不到，`count.go` 的三个是 `-table`/`-long` 输出的格式化函数，只有 `go run` 会走到。这句话现在是复算过的，不是断言。

**过程中抓了自己两次。** 第一次数成 664：`grep -c '0\.0%'` 把 `100.0%` 也匹配了——`100.0%` 里含 `0.0%` 这个子串。换成 `awk '$NF == "0.0%"'` 数对，但得到 12 行，因为配方内部跑了不止一遍，每行重复；`sort -u` 后才是 6。

两次都是同一个毛病：**把工具的输出当成被测事实**。第一次是正则写宽了，第二次是没注意同一份数据被打印了多遍。本文件记过好几回同类（`grep -c` 数的是行数不是次数、`cmd | head` 之后 `$?` 读的是 `head` 的），这次是它在 `awk` 与 `sort -u` 上的新形态。

判据不变：一个计数落笔前，先问「这条命令有没有可能把同一件事数两遍，或者把别的东西数进来」。`grep '0.0%'` 与 `grep -c '0.0%'` 看上去在数覆盖率，实际在数字符串。

### 序列上调字符串方法返回了空串而不是报错，2026-11-29

`internal/chat` 的 `evalStringMethod` 开头只拒绝了一种接收者：

```go
if !recv.isList && !recv.isMap && !recv.isNone && recv.isBool {
	return value{}, fmt.Errorf("chat: method %q called on a boolean", t.name)
}
```

列表、映射与 `none` 都被这个条件**放行**，然后落到 `s := recv.text`——对它们来说那是空串。于是：

| 模板                             | 本包修复前               | 真实 Jinja2                                                   |
| -------------------------------- | ------------------------ | ------------------------------------------------------------- |
| `{{ messages.startswith('x') }}` | 渲染出 `"False"`，无错误 | `UndefinedError: 'list object' has no attribute 'startswith'` |
| `{{ messages.strip() }}`         | 渲染出 `""`，无错误      | 同一个 `UndefinedError`                                       |

Jinja2 那一列是用 `uv run --with jinja2` 对同样两个表达式实测的，不是按文档推的。

**为什么这是缺陷而不是取舍。** 同一个文件里 `isMap` 的注释自己写着「这样在缺失键上访问属性会报错，而不是静默返回空串」——作者为属性访问专门做了这种区分，只是没覆盖到方法调用。而且静默答案比报错更糟：半渲染的 prompt 看起来合理，正是 `doc.go` 里反复强调要避免的那种失败。

**当前 5 个真实模板不受影响**，实测它们调用字符串方法的对象全是字符串（`content.lstrip(`、`content.split(`、`message.content.startswith(`、`message.content.endswith(`、`reasoning_content.strip(`）。所以这是给未来模板埋的坑，不是现网缺陷。

修复加了一个 `stringMethods` 集合来门控类型检查，**这一点是被测试逼出来的**：第一版把检查放在方法分派之前，`TestJoinIsRefusedAtTheRightStage` 立刻红了——它要求 `{{ messages.join('-') }}` 报 `not implemented`（在说这个功能没有），而我的检查把它改成了 `called on a sequence`（在说接收者不对）。两个诊断对调用者是不同的事：一个要改模板，一个要换实现。所以检查只对**已实现的方法名**生效，未实现的仍落到兜底。

判据：**一个新加的拒绝有多容易误伤已有诊断，取决于它插在分派的哪一层。** 这条测试存在之前，两种写法都能让 chat 套件变绿。

### `trim` 是同一个形状的第二个实例，2026-11-29

上一轮修了 `evalStringMethod` 对容器静默取 `recv.text`。这一轮问「这个形状还有几处」，`evalFilter` 的 `trim` 是第二处：

```go
case "trim":
	return strValue(strings.TrimSpace(v.text)), nil
```

`v.text` 对列表和映射是空串，所以 `{{ messages | trim }}` 渲染出 `[]`（在外层方括号之间什么都没有），无错误。

**但这一处与上一处不同，差异决定了修法。** 上一处 Jinja2 直接报 `UndefinedError`，所以照它报错就行。这一处 Jinja2 **有答案**——`do_trim` 的第一句是 `soft_str(value)`，对列表返回 Python 的 repr：

| 表达式                   | 本包（修复前） | 真实 Jinja2                                 |
| ------------------------ | -------------- | ------------------------------------------- |
| `{{ messages \| trim }}` | `[]`           | `[[{'role': 'user', 'content': '  hi  '}]]` |

所以不能简单照抄。本包的 `printErr` 已经写明：dict 在 Jinja2 里打印成 Python repr，而「这在 chat prompt 里没有用处，且本包未实现」。让 `trim` 去产出 repr 会引入这个包刻意不支持的形式。

**取的是第三条路：拒绝，并说明为什么。** 既不是静默给空串（错答案），也不是模仿 repr（引入不想要的形式）。

顺带发现 `none` 是这一处独有的：`soft_str(None)` 是 `"None"`，而本包原来的 `v.text` 给空串。一并按 Jinja2 改，实测对齐。

### 判据：同一个形状，修法要看参考实现对它的答案是什么

两次遇到「容器落到 `v.text`」，但一次该报错、一次该拒绝，还有一次（`| string` filter）保持不动——因为它的契约就是「像打印一样渲染」，而打印对容器已经由 `printErr` 负责。

所以「找到同类缺陷」只完成一半，还要问参考实现在这个输入上的行为是三种里的哪一种：

- **它报错** → 照它报错（`startswith` 那处）
- **它有答案但答案用的是本包刻意不支持的形式** → 拒绝并说明（`trim` 这处）
- **该 filter 的契约本来就是「渲染」** → 让它走已有的 `printErr`，不要在这里重复拒绝（`string` 那处）

三处都在 `internal/chat`，同一行 `v.text` 读法，三种不同处理。把它统一成一种会有一处是错的。

### 差一步把已记录的取舍当成第三个 bug，2026-11-29

前两轮在 `internal/chat` 找到两个同一形状的缺陷（方法调用与 `trim` 都对容器静默取 `v.text`）。这一轮顺手看第三处候选：算术运算。实测：

| 表达式                  | 结果                                |
| ----------------------- | ----------------------------------- |
| `{{ messages + 1 }}`    | `"1"`，无错误                       |
| `{{ messages[0] + 1 }}` | `"1"`，无错误                       |
| `{{ messages - 1 }}`    | 报错 `arithmetic on non-numeric ""` |

`+` 与 `-` 不一致，看起来是第三个缺口。**它不是。** `parseConcat` 的注释写着：

> Concatenation stays the answer when either side is not a number, because that is what every template in the corpus actually writes... Jinja2 raises a TypeError for "a" + 1 instead; rendering it as text here is the documented divergence and the one real templates depend on, since a prompt half-rendered and then abandoned is worse than one whose parts were simply joined.

`-` 走 `evalArithmetic`（要求两侧都是整数），`+` 走 `concatExpr`（两侧非数字就拼接）——两条不同的路径，各自有理由，而 `+` 那条的分歧是**写下来的**。列表的 `text` 是空串，所以 `messages + 1` 拼成 `"1"`，这与 `"user: " + m.content` 是同一个行为，只是前者的空串部分看不见。

### 判据：缺陷与取舍的分界，是评论区里有没有一个能解释这个行为的理由

三轮里三次遇到「某个值被静默替换或拼接」，两次是缺陷、一次不是。区分方式不是看行为像不像 bug——三次看起来都一样——而是**去读那段代码旁边的注释**：

- `evalStringMethod` 与 `trim`：注释要么没提容器（方法那处只解释了 bool），要么提的是别的概念（`trim` 那段讲 `soft_str` 的返回值）。**没有一句话解释「容器为什么得到空串」。**
- `parseConcat`：注释直接回答了三件事——Jinja2 怎么做、为什么这么选、哪一个真实模板依赖它。

所以判据可以写成一句：**如果一个行为可以被解释，解释会写在代码里；找不到解释的静默行为，才是缺陷。**

这条也解释了为什么本会话前面几轮反复强调「注释要能被一条命令复现」——注释里的理由如果只是断言而没有依据，它就与「没有注释」一样不能用来区分这两类。

### 「包内覆盖率」与「全量 instrument」在这两个函数上差 100 个百分点，2026-11-29

`AGENTS.md` 反复讲 `go test -cover ./pkg` 只 instrument 自己，`Float32s` 是它举的例子。这次把两个数字并排量了一遍：

| 函数            | `go test -cover ./internal/gguf` | `just coverage`（`-coverpkg=./...`） |
| --------------- | -------------------------------- | ------------------------------------ |
| `gguf.Float32s` | **0.0%**                         | **100.0%**                           |
| `gguf.Int32s`   | **0.0%**                         | **100.0%**                           |

差 100 个百分点，而不是一点点。`Float32s` 只被 `internal/tokenize` 的测试调用，在 `gguf` 自己的测试里一次都不出现，所以包内视角看到的是一行「零覆盖」的代码。

**这个差距之所以值得记，是因为它的方向。** 一个 0% 通常读作「这条代码没人用，可以删」，而两个测量之间的差恰好是「有人用，只是用的那个人不在这个包里」。判断「有没有生产调用方」与判断「这个包自己的测试覆盖了吗」是两个问题，只有前者能决定删不删。

同一次测量还确认了 `cmdServe` 的 40.2% 属于已解释的取值：275 行里有 160 行在 `httpSrv.Serve` 之后，而那段函数的注释写明「The select below is the one part of this command without a test, and it stays that way rather than being restructured for one」——`signal.Notify` 是进程级的，测试发 SIGTERM 会结束测试二进制。按上一轮写下的判据（能找到解释就不是缺陷），这里不动。

### 十一个包的包内覆盖率，2026-11-29

顺带记下当前快照，供以后判断「这次改动让哪个包掉了」：

```text
f16 100.0  kernel 99.5  quant 98.7  server 97.6  tokenize 97.0
engine 96.5  gguf 96.0  otel 95.3  chat 94.2  llama 91.0  gguftest 89.5
```

这是快照，不设守卫。`gguftest` 最低是合理的：它是 fixture 构造器，没走到的分支是给下游包准备形态的选项。

### 一条没标机器的并行加速比，在 128 核上差了一个数量级，2026-11-29

`internal/llama/batch.go` 的 `decodeBatch.attention` 注释用一组具体数字解释「先并行 attention 换不到什么」：

> Measured, medians of five interleaved runs over 64 tokens: 3.031 s at `--workers 1` and 2.513 s at `--workers 128`, 17% faster.

本机有 `stories15M-q4_0.gguf`（正是注释点名的那份），于是照原样复现：同一模型、同一 64 tokens、同样五次交错取中位数。

| workers | 五次读数                                    | 中位数          |
| ------- | ------------------------------------------- | --------------- |
| 1       | 66.1 / 64.5 / 60.7 / 63.8 / 61.6 tok/s      | **63.8 tok/s**  |
| 128     | 245.3 / 246.7 / 242.9 / 241.1 / 246.5 tok/s | **245.3 tok/s** |

**约 3.8 倍，不是 17%。** 换一组再测是 64.8 与 260.0（4.0 倍），负载 10–33 之间波动。

原因不神秘：这台机器是 128 核 EPYC 7742，`--workers 128` 有 128 个真核可用；写下 17% 的那台机器不是。**两个数字对各自的机器都是真的。**

值得注意的是**结论的形状还活着，数量级不活了**：注释真正要论证的是「并行换来的远少于 projections 的 ~98% 占比」，17% 与 380% 都支持这一点。所以这段论证不需要重写，但它需要说明那个百分比的适用范围。

同文件里 `kernel/pool.go:139` 那处就做对了——「Measured on an EPYC 7742 at 2s x2」。两处相隔不过几百行，一处标了机器一处没标。

### 判据：跨机器数字必须标机器，这是本文件自己的规则，而它写在别处

`AGENTS.md` 早有这条：「写下这类数字时标明机器，否则读的人会以为它是这个 shape 的属性」。这一轮是它的一个**实例**，而不是新规则：同一个仓里一处遵守、一处没遵守，差别只在写的人当时有没有想起这条。

一次复现能同时说明三件事，值得记下来：

- 注释里的数字**方向对、量级错**比全错更难发现——读者会用「大概是机器不同」把它滑过去，而这句话正是注释应该自己说的。
- 复算这类数字需要真实 checkpoint，这次本机刚好有，所以能做。没有 checkpoint 时至少可以核对**注释有没有标机器**，那是纯文本检查。
- 「五次交错中位数」这种做法是可复现的，我照它的做法测出了自己的数——**测量方法被写下来之后才会被重复**。如果注释只写「快 17%」，我只能猜它怎么测的。

### 记录五次没有阻止第六、第七次，但注入阻止了，2026-11-29

这一轮想核对 `config.go` 里三处「非有限值必须拒绝」的守卫有没有测试。三处的形状完全一样：

```go
if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v <= 0 {
```

`rope.freq_base`、`rope.freq_base_swa`、`attention.layer_norm_rms_epsilon`。

`grep -c 'freq_base_swa' config_test.go` 得 **0**，据此判断 `freq_base_swa` 与 `rms_epsilon` 的非有限检查都没有测试。于是先去改代码验证——把 `math.IsNaN || math.IsInf` 从这两处删掉——**两处都立刻变红**：

```text
--- FAIL: TestRopeFreqBaseSWAIsRefusedWhenNotFinite
--- FAIL: TestLoadConfigRejects/NaN_epsilon
```

两处都有测试。`grep` 数到 0 的原因是测试名与错误消息不共享字面量：`TestRopeFreqBaseSWAIsRefusedWhenNotFinite` 定义在 **`gemma2_test.go`**（不在我 grep 的 `config_test.go` 里），而 epsilon 那条是 `TestLoadConfigRejects` 表格里的一个子测试，名字写在 `t.Run` 的参数里。

**本文件先前已经记过五次同一条教训**（「判定这里没有测试之前先 `grep -rn "func Test" <包>` 把测试名列全」）。这是第六次和第七次。记录没有起作用。

起作用的是一分钟都不到的注入。两次注入既给出了结论，也给出了证据——而两次 grep 都给出了错的结论，且看不出错。

**所以这条要从「记住一个教训」改成「执行一个动作」：**

> 想断言「这里没有测试」时，不要先搜，先删掉被测代码那一行、`go build`、跑包内测试。
>
> 绿了才是缺测试。红了就有测试，测试名是什么已经不重要。

理由是两者失败时的表现不同：搜错了一个字面量，输出是「零命中」，与「确实没有」完全一样；而注入错了，测试会红，你看得见。**能失败的动作才会给你信息。**

顺带一句：`docs/architecture-review.md` 里同一个教训记五遍这件事本身，是这条判据最有说服力的证据——**写下来的规则不改变行为，改变行为的是一次会失败的检查。**

### 两个上限只测了远侧，而我的第一版修复也是错的，2026-11-29

`internal/gguf/reader.go` 有两处上限：`maxArrayElements` 与 `maxMetadataBytes`，都是 `64 << 20`，判定都是 `if n > limit`。

**第一件事：两处都有拒绝测试。** 用注入确认过——删掉任一检查，`TestRefusesOversizedArrayCount` 与 `TestRefusesOversizedMetadataValue` 会红。这一步花了两分钟，比 grep 可靠。

**第二件事：边界只测了远侧。** 两个测试都拿 `1 GiB` 与 `64 MiB` 上限比，没有一条用例落在上限本身。把两处 `>` 一起改成 `>=`，整套 gguf 测试**全绿**——于是一个恰好等于上限的值会被无理由拒绝。

**第三件事是我自己的修复失败了一次。** 第一版这样写：

```go
for _, c := range []struct{ claimed uint64; refused bool }{
	{maxMetadataBytes - 1, false},
	{maxMetadataBytes, false},
	{maxMetadataBytes + 1, true},
} {
	if got := c.claimed > maxMetadataBytes; got != c.refused {
```

注入 `>=` 之后仍然全绿。原因是 `c.claimed > maxMetadataBytes` **与被测的守卫是同一个表达式**——两边一起变，恰好是 `AGENTS.md` 记过的「测试和被测代码引同一个常量」那条，只是这次引的是同一个**比较**。

改法是不复制比较，而是走真实路径并**断言错误种类**。两者在边界上的行为不同：

| 声明量                  | 读到的错误                                           |
| ----------------------- | ---------------------------------------------------- |
| 恰好 `maxArrayElements` | `array element 4: EOF`（计数被接受，读元素时失败）   |
| `maxArrayElements + 1`  | `array of ... elements is too large`（计数本身被拒） |
| 恰好 `maxMetadataBytes` | `unexpected EOF`（被接受，读字节时截断）             |
| `maxMetadataBytes + 1`  | `refusing to allocate ... for one value`             |

改完之后再注入 `>=`，两处都红，消息分别是「a value of exactly maxMetadataBytes (67108864) was refused by the size guard」与「an array of exactly maxArrayElements (67108864) was refused as too large」。

顺带把 `maxMetadataBytes` 从 `bytes()` 内部提到包级，与 `maxArrayElements` 一致——测试够不到函数内的常量，这也是那条边界当初写不出用例的原因。

### 判据：断言要落在「行为可区分」的地方，不要复述条件

`AGENTS.md` 那条是「测试和被测代码引同一个常量，改常量两边一起变」。这一轮是它的加强版：**引同一个比较表达式**时，改比较符也是两边一起变。

判据可以合成一句：**测试里不应该出现被测代码的那行条件。** 要么喂真实输入看输出，要么断言一个只有在某个分支执行时才会出现的**种类**（错误消息、返回的形态、副作用）。

第一次修复时我以为「用数组展开写成表格」就算独立了——它只是把同一个表达式写得更长。

### 一个「曾经加过又被丢掉」的用例，和它留下的注释，2026-11-29

上一轮修了 `reader.go` 两个上限的接受侧。同一包里 `uintAs` 还有五处 `n > MaxUintN`，用同一动作扫了一遍：把四处 `>` 一起改成 `>=`，三处红、一处绿。逐个隔离后发现是 `uint8` 与 `uint32`。

这两处没有用例。而 `uint16` 那个子测试的注释写着：

> uint16 holds up to 65535, so 256 is not a boundary for it -- an earlier version of this table said it was, confusing the uint8 edge with this one.

**这句话说明 `uint8` 曾经被测过**——早期版本里那行 `{256, false}` 本意是测 uint8 的上界，被误当成 uint16 的就地改掉了。修的方式是把错的那行改对（`256` 对 uint16 确实不越界），而没有把它挪到 uint8 名下。于是 uint8 从那以后没有用例，注释替它记着这件事，`git log -S 'MaxUint8' -- internal/gguf/scalar_test.go` 返回空——**文件里从来没出现过这个名字**。

补了 `uint8`（254/255/256）与 `uint32`（MaxUint32-1/MaxUint32/MaxUint32+1）两个子测试，注入 `>=` 两处都红。

### 判据：注释里说「早期版本搞错了 X」时，要问 X 现在还有没有用例

这条注释写得很好——它精确说明了一个曾经存在的错误和它错在哪。但它记录的是**修改动作**，不是**覆盖状态**。两者容易混：读到一个诚实的历史说明，人会以为这件事已经处理完毕。

同类形态本会话出现过几次（`AGENTS.md` 记的「守卫在原地但已不看原来那件事」是它的另一种表现）。这里的判据是：

> 一条说明「过去错了，现在改成对的了」的注释，要配一条现在仍然盯着那个输入对的用例。没有用例的话，注释说明的是过去，代码面对的是现在。

`256` 这个值现在只在 uint16 的表里出现，而它对 uint16 是**合法**的——所以那行的存在不再能发现 uint8 的任何问题。

### `scalar.go` 的十三处比较守卫逐个注入，全部有测试，2026-11-29

上一轮在 `uintAs` 里找到两个漏掉的边界（uint8、uint32），当时只是逐个发现的。这一轮把 `internal/gguf/scalar.go` 的守卫**穷尽式**扫了一遍：全文 `if n >` / `if n <` 共 13 处，分四组注入。

| 注入                                  | 结果                                                                                 |
| ------------------------------------- | ------------------------------------------------------------------------------------ |
| 四个 `n > MaxUintN` 改 `>=`（uintAs） | 三处红、`uint8`/`uint32` 绿 —— 上一轮已补                                            |
| 九处 `>`/`<` 一起翻转（intAs）        | 14 个子测试红，`int8`/`int16`/`int32`/`uint8`/`uint16`/`uint32` 两侧都在             |
| 删掉 `case uint64` 的 `n < 0` 整段    | `TestIntAsEveryTargetWidth/uint64_negative` 与 `TestGetSignedness` 红                |
| 删掉 `floatAs` 的 float32 溢出守卫    | `TestFloatAsNarrowingOverflow` 与 `TestGetFloatDestinationRoundsInsteadOfFailing` 红 |

**结论：这个文件现在没有覆盖缺口。** 记下来是为了下次不必重扫——`scalar.go` 是转换层，它的每个守卫都能在 `Value` 层面被触发，所以它的测试密度应当是全仓最高的几个之一，实测也如此。

三处值得单独说：

- `case uint64` 的 `n < 0` 看起来像死代码（无符号类型怎么会小于 0），但 `n` 的类型是 `int64`，**负数进不来的是 uint64，不是这个参数**。删掉它，负的 int64 会被 `uint64(n)` 转成一个巨大的数。这条测试叫 `uint64_negative`，第一次扫时我没搜到这个字面量，靠注入才看见。
- `floatAs` 的守卫只处理一种情况：float64 有限、转 float32 之后变成 Inf。这是**精度丢失**而不是范围检查，两件事容易混。删掉它之后 `TestFloatAsNarrowingOverflow` 与 `TestGetFloatDestinationRoundsInsteadOfFailing` 同时红，第二个名字里甚至没有 overflow。
- 13 处里没有一处是「注释说测过了但其实没有」。这个文件与前几轮遇到的情况相反。

**这轮的 0 命中是复算出来的，不是没找到。** 上一轮之后本文件记过「命中率在下降」，这一轮是把那句话说实的第一次：一个完整的文件，逐守卫注入，没有缺口。

### `gguf.go` 那个四条件守卫，三个条件不可达，第四个才是有用的，2026-11-29

上一轮穷尽扫了 `scalar.go`。这一轮同样处理 `TensorData` 里的这一行：

```go
if start < 0 || start > size || n < 0 || n > size-start {
```

逐个条件删掉再跑，只有**一个**变红：

| 删掉的条件       | 包内测试 |
| ---------------- | -------- |
| `start < 0`      | 绿       |
| `start > size`   | 绿       |
| `n < 0`          | 绿       |
| `n > size-start` | **红**   |

三个绿的不是缺口，是**不可达**，各自有一条独立理由：

- `start < 0`：`start = TensorDataLoc + int64(ti.Offset)`，而它前面有一道 `ti.Offset > math.MaxInt64` 的检查。过了那道，`int64(ti.Offset)` 非负，`TensorDataLoc` 也非负（它是 `align()` 的结果），所以和不会为负。
- `start > size`：`n > size-start` 在 `start > size` 时也成立（此时 `size-start` 为负，而 `n` 非负），所以后者先拦住。
- `n < 0`：`n` 来自 `TensorInfo.Bytes()`，而 `N()` 在乘积溢出时**饱和到 `math.MaxInt64`** 而不是回绕。

所以这四个条件是三层防御叠在一起，只有最里层在当前代码里能触发。**保留它们是对的**——`start < 0` 依赖的是另一个函数里的检查，`n < 0` 依赖 `N()` 的饱和行为，两者都是「如果上游改了就会变成真的」的那类正确性。

注释也站得住：那句 “an offset of 2^64-1 produced a tensor that 'read' 16 bytes successfully from before the data section” 明确写着 “Measured **before this check**”，描述的是修复前的状态，用来解释为什么要排序。

### 判据：删掉一个守卫测试仍绿，有两种完全不同的解释

前几轮和这一轮都遇到「注入后测试不变红」，但含义相反：

- **缺测试**：条件可达，但没有用例喂到它。这时要补用例（`uint8`、`uint32` 那两处，以及 `reader.go` 两个上限的接受侧）。
- **不可达**：另一个守卫已经拦住了同一个输入。这时补用例是**做不到的**，写一个出来只能靠伪造内部状态。

区分方式不是读代码猜，而是**找到让它可达的输入**：为每个条件写下「什么值会让它为真」，然后试。这一轮三个条件各写出一句理由之后就不用试了——`start < 0` 需要 `Offset` 绕过前置检查，`n < 0` 需要 `N()` 不饱和，两者都得先改上游。

`AGENTS.md` 里那条「判定不可达之前先看函数的参数」在这里用上了两次：`start` 与 `n` 都是**从别的函数算出来的**，它们的范围由那些函数决定，不由这里的条件决定。

### `Size()` 的两道守卫都没有用例，而上一轮我说错了一处推理链，2026-11-29

上一轮判断 `TensorData` 里 `n < 0` 不可达，给的理由是「`n` 来自 `TensorInfo.Bytes()`，而 `N()` 在溢出时饱和到 `MaxInt64`」。这个理由**不完整**：`Bytes()` 是 `t.Type.Size(t.N())`，`N()` 只保证**元素数**非负，真正保证**字节数**非负的是 `Size()` 里的第二道守卫。

补全那条链之后，顺手验证了 `Size()` 的两道守卫，两处都没用例：

| 守卫                                    | 删掉之后         |
| --------------------------------------- | ---------------- |
| `n%block != 0` 拒绝非整块元素数         | 包内测试**全绿** |
| `blocks > MaxInt64/size` 拒绝字节数溢出 | 包内测试**全绿** |

两处都是可达的。用 `F64`（每权重 8 字节，比值最大）算：`F64.Size(math.MaxInt64)` 通过块检查（1 整除一切），然后 `MaxInt64 > MaxInt64/8` 成立，应当返回 `(0, false)`。删掉第二道守卫时它会回绕成一个负数——注释写着这正是要避免的：「a negative byte count is worse than an unavailable one: a `bounds check like start + nbytes > fileSize` passes for it」。

补了 `TestQuantSizeRefusesWhatItCannotSize`：`Q4_0.Size(33)`、`Q4_0.Size(4095)` 两处非整块，`F64.Size(MaxInt64)` 一处溢出，外加 `F64.Size(MaxInt64/8 - 1)` 证明边界下方仍能作答。两道守卫分别注入 `&& false` 都红。

### 注入写错了会得出「测试没意义」的错误结论

第一版注入把两道守卫各改成 `... && n >= 0`，两处**都还是绿的**。差一步就写成「测试没有判别力」。实际原因是 `n >= 0` 对 `33` 恒为真，守卫照旧生效——注入没打到目标。

换成 `&& false` 才红。这是 `AGENTS.md` 那条「注入验证要确认打到了目标」的又一次实例，只是这次的形式更隐蔽：`&& n >= 0` 看起来是个合理的收窄（与源码里 `n < 0` 的写法呼应），而它对这个输入不起作用。

判据：**注入之后先问「新条件对这个输入求值为真还是假」**，答不出来就换成不可能为真的注入（`&& false`），或者先 print 一下。

上一轮那条推理链的错误也属于同一类：**「A 保证了 B」这句话里，B 必须真的是 A 的输出属性。** `N()` 保证的是元素数，`Size()` 才保证字节数，而代码里判的是字节数。

### 第四次「上限只测了远侧」，这次是维度数，2026-11-29

`readTensorInfo` 用 `if nDims > 8` 拒绝过多维度。测试里有一个 `impossible dimension count` 用例，用的是 **9 维**。

把 `>` 改成 `>=` 之后，整套 gguf 测试**全绿**——于是 8 维这个合法的上限会被拒绝，而没有任何用例发现。

补了接受侧：8 维必须解析成功且 `len(Dims) == 8`。注入 `>=` 后报「Read refused an 8-dimensional tensor: ... has 8 dimensions; 8 is the limit, not the first count rejected」。

**这是同一形态在本会话的第四次**，前三次是：

| 位置                 | 上限        | 测试用的值 | 缺的是      |
| -------------------- | ----------- | ---------- | ----------- |
| `reservationWarning` | 1 GiB       | 远高/远低  | 恰好 1 GiB  |
| `reader.go` ×2       | 64 MiB      | 1 GiB      | 恰好 64 MiB |
| `uintAs` ×2          | MaxUint8/32 | 无         | 全部        |
| `readTensorInfo`     | 8           | 9          | 恰好 8      |

四次里有三次的测试**都写了这个上限的名字**，只是把用例放在了远侧。这说明「测了这个条件」与「测了这个边界」在写法上差别很小，而在语义上差着一整个输入。

判据已经写过几次，这次可以定成一个更机械的问法：

> 看到 `if x > N`，问：**N 本身有没有一条用例？N+1 有没有一条用例？**

两个都要有，因为 `>` 与 `>=` 的区别只在这一个值上。只看「是不是测了这个条件」——测试里出现 `9`、出现上限常量、出现错误消息——全都无法回答这个问题。

### 两条 `m=1` 用例把 `m <= 1` 这个守卫挡住了，2026-11-29

`splitOverRows` 的注释写着「This function exists so that decision is a single named predicate a test can pin」，而它有两个守卫：

```go
if parts <= 1 { return false }
if m <= 1    { return false }   // 一条输出行没法按行分
return m > n
```

`parts <= 1` 改成 `< 1` 立刻红。`m <= 1` 改成 `m < 1` —— **全绿**。

原因是那三条用例的取值碰巧绕过了它：

| 用例                            | m   | n     | 真实现        | `m < 1` 版本          |
| ------------------------------- | --- | ----- | ------------- | --------------------- |
| single-stream decode            | 1   | 32000 | false（守卫） | false（`m > n` 为假） |
| serial product                  | 1   | 8     | false（守卫） | false（`m > n` 为假） |
| **one row, no columns**（新增） | 1   | **0** | false（守卫） | **true**              |

`m > n` 在 `n > 0` 时对 `m=1` 已经是假，所以删掉守卫、放宽它，两种做法下那两条用例都返回 false。**它们通过的原因是另一条路径也返回同一个值**——这类「巧合覆盖」比完全没测更隐蔽，因为它出现在一个看起来在测这个条件的表里。

补的用例是 `m=1, n=0`。注入 `m < 1` 后只有这一条红，其余全绿，正好印证了上面的分析。

### 判据：一个守卫有测试，要看它是不是**唯一**返回那个值的路径

上一轮那条是「N 和 N+1 各要有用例」。这一轮补上另一半：

> 边界两侧都有用例还不够，还要确认**期望值是被测的那条路径给出的**，而不是别的路径恰好也给出同一个值。

做法是最小化的：把守卫改弱（`<=` → `<`），如果测试仍绿，说明它在那些输入上本来就不起作用。这是 `mutate` 干的事，但手工一次只要半分钟，比 `just mutate` 跑一整个文件快。

`splitOverRows` 这个函数名与注释都说自己「是一个测试能钉住的谓词」。它确实被钉住了——`parts` 那条钉住了——但 `m` 那条没有。**一个函数被写了专门的可测谓词，不等于它的每一行都被测到。**

### `pool.go` 剩下三处守卫，两处等价变异一处不可观测，2026-11-29

上一轮补了 `splitOverRows` 的 `m <= 1`。这一轮把同一文件剩下三处也用注入走了一遍，**三处都不变红**，但没有一处是缺口：

| 守卫                            | 注入           | 为什么不红                                         |
| ------------------------------- | -------------- | -------------------------------------------------- |
| `Parallel` 的 `count <= 0`      | 改 `count < 0` | `count == 0` 时两种写法结果相同                    |
| `split` 的 `parts <= 1`         | 改 `parts < 1` | `parts == 1` 时 `chunk == n`，一次迭代覆盖 `[0,n)` |
| `splitRows` 的 `parts > n` 钳制 | 删掉           | `parts > n` 时 `chunk` 已经是 1，循环恰好 `n` 次   |

前两处各写了个独立小程序实测，不是推的：

```text
count=0 loop iterations: 0        min(128,0) = 0
parts=1, n=4 -> [[0 4]]           （一次迭代，与 fn(0,n) 等价）
parts=8   n=3 clamp=[[2 3] [0 1] [1 2]]  noclamp=[[2 3] [0 1] [1 2]]
parts=128 n=4 clamp=[[3 4] [0 1] [1 2] [2 3]]  noclamp=同样
parts=64  n=1 clamp=[[0 1]]              noclamp=[[0 1]]
```

第三处是这次唯一值得多看一眼的：删掉钳制会让 `chunk` 从 `n` 变成 1，听起来像是把一次大块拆成多块，应当有区别。实测下来循环次数恰好还是 `n`，切出的区间逐字节相同——因为 `chunk = ceil(n/parts)` 在 `parts >= n` 时恒为 1，而 `lo` 每次只前进 1。**钳制省掉的是这个恒等计算，不是行为。**

### 判据：不变红的注入有三种，而处理方式完全不同

到这一轮，注入后测试仍绿已经出现过十几次，原因分成三类，处理各不相同：

| 原因         | 例子                                                        | 该做什么                         |
| ------------ | ----------------------------------------------------------- | -------------------------------- |
| **缺用例**   | `uint8`/`uint32` 的边界、`m <= 1`、两个 64 MiB 上限的接受侧 | 补用例                           |
| **等价变异** | 上面三处                                                    | 什么都不做，但要能说清为什么等价 |
| **不可达**   | `TensorData` 的 `start < 0`/`n < 0`                         | 什么都不做，写清是哪个上游保证的 |

三者的区分不能靠读代码猜，只能靠**构造一个能让两种实现产生不同输出的输入**。这一轮三处都在两分钟内用独立小程序试出了结论：`count=0` 的循环体执行 0 次、`parts=1` 的 `chunk` 等于 `n`、`parts>=n` 的 `chunk` 恒为 1。

这比补一条假的测试好得多。`AGENTS.md` 早就写过「有些改动在测试层面根本不可观测，这时不要写一条通过但无判别力的测试」——等价变异和不可达分支都属于这一类。

**值得补的是「缺用例」那一类**，而它在这三处都不是。所以这一轮的 0 命中与上一轮的 0 命中不是一回事：上一轮是穷尽扫完确认覆盖完整，这一轮是逐条确认了三次「不该有测试」。

### 五个可执行核查逐条复跑，五条读数全部一致，2026-11-29

`docs/architecture-review.md` 里有一处写着「cross-check（`xcheck-pre` 1200 输入、`xcheck-quant` 14750 值、`xcheck-rope` 8 组、`xcheck-fixture` 18 键 21 张量）」，`AGENTS.md` 也带着 `xcheck-rope` 「8 组参数（2026-11-29 复算，曾写 6）」这样的注记。这一轮把这几个配方真的跑了一遍：

| 配方                  | 实测输出                                         | 文档            |
| --------------------- | ------------------------------------------------ | --------------- |
| `just xcheck-rope`    | `8 cases, 8 agree, 0 differ`                     | 8 组 ✓          |
| `just xcheck-quant`   | `14 formats, 14 agree, 0 differ, 14750 values`   | 14750 值 ✓      |
| `just xcheck-pre`     | `10 families, 1200 inputs, 1200 agree, 0 differ` | 1200 输入 ✓     |
| `just xcheck-fixture` | `18 metadata keys, 21 tensors, 0 differences`    | 18 键 21 张量 ✓ |
| `just jinja-diff`     | `1016 cases compared, 1003 agree with Jinja2`    | 1016 / 1003 ✓   |

**五条全对。** 这个结果本身值得写下来，因为前面几轮记的多是过期的数字（§suite 计时的 7.0s、§`Float32s` 的两种覆盖率、§并行加速比 17%）。同一份文档里有一整段是准确的，说明「过期」不是这份文档的常态，而是那些**没有被复跑过**的段落的常态。

`jinja-diff` 那条 skip 也核对过了：`1 cases skipped because Jinja2 itself failed: asset/gemma2-it.jinja/system_user (JinjaTemplateError: System role not supported)`。这是对照方表达不了这个模板，不是本仓渲染出错。脚本把它单独计为 skip 而不是 pass 或 fail——这个三分法是对的，否则一条「Jinja2 自己不会做」的用例会被读成「本仓不支持」。

### 判据：可执行的声称要跑，不可执行的声称要问「谁复算过」

这一轮能验的五条都属于前一类。它们的特点是**一条命令、一个退出码、一行可比的数字**，所以复核成本是几十秒。前面几轮那些过期的数字则都属于后一类：

| 类型     | 例子                          | 复核方式                                                  |
| -------- | ----------------------------- | --------------------------------------------------------- |
| 可执行   | 上面五条                      | 跑那条配方，比一行输出                                    |
| 不可执行 | 「8.06s 降到 7.0s」「快 17%」 | 需要真实 checkpoint、需要知道机器、需要知道测的是哪个范围 |

后者不是不重要，而是**复核的前提条件比数字本身更容易丢失**——写下的时候知道是在哪台机器、用什么命令测的，过后就只剩一个百分数。所以这一类要么补上前提与复算命令（§并行加速比、§suite 计时这两处已经这么做），要么就别写数字。

**先跑能跑的那一类。** 一个下午能核完所有可执行声称，而不可执行的每一条都要单独重建测量条件。顺序反了，就会把时间花在最难验的几条上，而最容易验的几十条从没跑过。

### 差一步用同一个文件顶六个门禁，去推翻正确的阶梯表，2026-11-29

`AGENTS.md` 说各档 skip 数是「0 个 → 26、4 个 → 17、5 个 → 11、6 个 → 9/10」，`docs/models.md` 的阶梯表只列了 none → 26、six → 10、six → 9、all → 0。两处对不上，于是想实测一遍。

手上只有一个 `/tmp/stories15M-q4_0.gguf`。于是把它赋给每个门禁变量，逐档跑 `just skips`：

| 门禁数 | 实测 skipped |
| ------ | ------------ |
| 0      | 26           |
| 1      | 23           |
| 2      | 19           |
| 3      | 19           |
| 4      | **17**       |
| 5      | 14           |
| 6      | 14           |

「4 个 → 17」吻合，5 和 6 不吻合。差一步写成「`AGENTS.md` 的 5→11、6→9/10 是错的」。

**这个读数无效，原因就在 `AGENTS.md` 自己身上**：

> 换一个 checkpoint 顶同一门禁会假红——HF 现成的 Q4_0 当 `QWEN2_MODEL` 会让 `TestMatchesNumPyReferenceOnRealWeights/qwen2` 报 layer 0 分叉。

同一个 stories15M 顶六个门禁，实测确实红：

```text
--- FAIL: TestGemma3PredictsEnglishPastTheWindowBetterThanTheWrongPattern
--- FAIL: TestPrefixCacheReuseOfRepeatedContent
--- FAIL: TestQwen2Config
--- FAIL: TestQwen2AttentionBiasIsApplied
--- FAIL: TestQwen2GreedyContinues
--- FAIL: TestQwen2PrefillMatchesForward
```

失败计为 fail 不计为 skip，所以 skipped 卡在 14 不动——这就是 5 和 6 出现同一个数的原因。**它是失败的证据，不是文档错的证据。**

### 判据：复算一个数字之前，先复算它的测量条件

上一轮写下「可执行的声称要跑」。这一轮的教训是那条的一半：**跑得起来不等于条件相同**。

这一轮的条件差异有三处，任何一处都足以让数字不可比：

- 六个门禁用的是**同一个**文件，而表中那几档是用六个各自匹配的 checkpoint；
- 那些 checkpoint 是 2026-11-25 / 11-29 下载的特定文件，不是任意同架构文件；
- `just skips` 只数 skip，不计 fail；顶错文件时结果是 fail 而非 skip。

所以复算一条数字之前要能回答三个问题：**用什么输入、在什么机器上、跑哪条命令**。答不出来的，实测一个数并不能否定原来那个。

这与前面几轮记的「基线选错」是同一类，只是这次差点自己犯：量化 matvec 把解码算进每次调用、`--block-size` 复用了前一个 prompt 的计数、`-cover` 只看一个包——那三次都是**数字算对了，比错了对象**。这一次也一样。

### 「99 仍大于六门禁行」这句话验证过了，`f16` 的三处边界也扫了，2026-11-29

上一轮把 `docs/models.md` 阶梯表的 `none` 行从 26 改成 99，全套件仍绿，于是写下「99 仍大于六门禁行，所以不变量成立」。**那是推的，不是测的。**

这一轮补测另一侧：把 26 改成 **5**（低于六门禁行的 10 和 9），`TestModelsDocSkipTableRowsAreConsistent` 立刻红。

| 改成 | 结果                           |
| ---- | ------------------------------ |
| 99   | 绿 —— 99 > 10，不变量成立      |
| 5    | **红** —— 5 < 10，不变量被破坏 |

两边都有读数，那句解释才算落实。

### `internal/f16` 的三处边界：两处有测试，一处等价变异

同一天顺手穷尽扫了 `f16.go`（126 行，五处 `if`）。三处是真正的边界：

| 注入                   | 结果   |
| ---------------------- | ------ |
| `e >= 0x1f` → `> 0x1f` | 红     |
| `e <= 0` → `< 0`       | 红     |
| `e < -10` → `e < -11`  | **绿** |

第三处不是缺口。差异只在 `e == -11`，而那一位上两种写法都产出 `0x0000`：

- `e < -10` 时它走「下溢为 0」的提前返回；
- `e < -11` 时它走次正规路径，而 `shift = 14 - (-11) = 25`，`mant` 最多 24 位有效，`mant >>= 25` 得 0，`round` 取 `1<<24` 位也是 0，所以结果是 `sign | 0`。

实测 `2^-26`、`1.5×2^-26`、`1.9×2^-26` 三个输入，两种写法都给 `0x0000`。写成算式验的：

```text
e=-11: after shift mant=0 round=0 rem=16777215
  round!=0 && (rem!=0 || mant&1!=0) = false
  -> mant stays 0, so result is sign|0 either way
```

这条边界确实有测试（`f16_test.go:162` 断言 `FromFloat32(2^-25) == 0x0000`），只是那个测试落在 `e == -10` 上，而 `e == -10` 在两种写法下都走次正规路径，本来就不区分子句边界。

**三轮下来，「注入不变红」的分类表已经稳定：缺用例（补）、等价变异（说明）、不可达（说明上游）。** 这一轮后两类各出现一次，第一类零次。

### 判据：解释也要有两侧读数

上一轮那句「99 仍大于六门禁行」是对的，但它是在只测了 99 的情况下写的——一个「因为 A 所以 B 通过」的解释，如果从没测过「非 A 时失败」，它和事后编的理由长得一样。

**补测反面比复核正面便宜。** 这一轮只改了一个数字、跑了一个包，就把「猜的解释」变成了「读到的行为」。同类便宜测试还有：把不变量破坏掉、把上界改到低于下界、把排序键换成一个已经有序的键。

### 三个文档守卫用 `just check-guard` 抽验，全部有判别力，2026-11-29

`AGENTS.md` 记了六次「守卫还在跑、还是绿的、却已不看原来那件事」，每次都是手工改坏文档再看。`just check-guard` 就是为这件事写的，但本会话此前从没用它跑过一次——它自己也记着「do by hand 是为什么只有三个守卫被这样检查过」。

这一轮用它抽了三个，覆盖三种不同形态：

| 守卫                                               | 破坏方式                              | 结果    |
| -------------------------------------------------- | ------------------------------------- | ------- |
| `TestDocsCiteRealTestNames`                        | 把一个真实测试名换成不存在的名字      | **RED** |
| `TestAgentDocQuantCrossCheckCountMatchesTheCorpus` | `14750 个值` → `99999 个值`           | **RED** |
| `TestArchitectureReviewStatesTheMarkdownFileCount` | `通过，13 个文件（含本文）` → `99 个` | **RED** |

三条都是 RED，说明这三个守卫仍在看它们声称在看的东西。三次调用之后 `git status --short` 是干净的，配方自己的 `trap 'cp "$backup" "$doc"' EXIT` 恢复了文件——这一点值得确认，因为一个不恢复的破坏性工具会让下一次读数变成假的。

### 这个工具比手工好在哪，一处具体的

手工破坏文档有三个坑，`check-guard` 各挡掉一个：

- **pattern 落空时静默**。本会话踩过：想替换「14 个门禁」，文档实际写的是「由 **14** 个环境变量控制」，替换没发生，守卫当然绿，于是报「这条守卫没有判别力」——对一份**没被改过**的文档下的结论。配方现在 `exit 2`。
- **包路径写死**。初版只查 `internal/arch` 和 `internal/quant`，而 `go test -run` 匹配不到任何测试时退出 0，于是 `internal/llama` 里的守卫和不存在的测试名都报 GREEN。现在按函数声明找文件、推 package。
- **`{{...}}` 被 when 求值**。带反引号的 pattern 会被 just 当命令替换执行，实测把 `` `BF16` `` 变成空串、报 GREEN。

三个坑的共同点是**失败长得像成功**，而这正是手工做这件事最贵的地方——每一次都要先证明「改动真的发生了」。

### 判据：能用工具证明的，不要用推理证明

这一轮的三个红是在一分钟内拿到的。同样的结论靠读代码要多久：找到守卫、读它的正则、确认正则能吃到我改的那段文本、确认它比较的正是我改的那个数——每一项都可能出错，而错了不会报错。

`AGENTS.md` 里那条「每加一条守卫，立刻把文档改成它该抓的错误值」现在的执行成本是**一条命令**，其余读文档的守卫都可以照这个办法逐个过一遍。

### fuzz 分布的括号补了守卫，一处数字因此又动了，2026-11-29

门禁表最后一行写着「10 个 target 无崩溃（…3 个在 tokenize，server 两个，其余 chat、gguf、kernel、llama、quant 各一）」。**总数有守卫，括号里的分布没有**——把括号改成「5 个在 tokenize，server 零个」，总数仍是 10，套件照绿。实测确认过：这条改动下 `TestArchitectureReviewStatesTheFuzzTargetCount` 通过，新加的 `TestArchitectureReviewStatesTheFuzzTargetDistribution` 才红。

分布和总数是同一类事实：它由哪些包声明了 fuzz target 决定，除新增或搬动以外不变。所以守卫也按同一口径写——逐包比数量，再比「括号点名的包」与「树里真有 target 的包」这两个集合，这样整个包从句子掉出去也会被抓住。

三条注入都红：`3 个在 tokenize` → `2 个`、`server 两个` → `一个`、以及从「其余」名单里删掉 `quant`。

**这条新守卫自己是 81 行测试，于是 `internal/quant` 的测试行从 4433 涨到 4514。** 尺寸表、合计行、观察 2 里的 `quant` 比例三处同时过期（4.48 → 4.56、76308 → 76389、2.48 → 2.49），`just check` 立刻报红。这正是那几条守卫存在的理由：一处改动牵出四个数字，全部被它们找到，没有一处靠人眼。

### 「剩下那 46 个守卫」这个数字有两个错，2026-11-29

上一节末尾写过「本轮之后，剩下那 46 个守卫也可以用同一条命令逐个过一遍」。那个 46 没有工具算过，这一轮去复算，发现它错在两处：

**第一处是「剩下」。** 那三个刚被 `check-guard` 验过的守卫——`TestDocsCiteRealTestNames`、`TestAgentDocQuantCrossCheckCountMatchesTheCorpus`、`TestArchitectureReviewStatesTheMarkdownFileCount`——**本身就在这 46 个里面**。实测在 `14ea136` 上按「测试直接或经同包 helper 读到某个 `.md`」这个定义数，集合是 46 个，三个都在其中（`grep -c` 得 3）。所以「剩下」是 43。

**第二处更根本：46 这个数取决于怎么定义「读文档的守卫」，而那句话没说。** 同一棵树上有三个都说得通的口径：

| 口径                                                         | `14ea136` | 现在 |
| ------------------------------------------------------------ | --------- | ---- |
| 测试体里直接出现 `.md` 字面量                                | 44        | 45   |
| 再把同包 helper 传递进去（`readDoc(t, "models.md")` 这种）   | 46        | 47   |
| 按测试名匹配 `Doc`/`README`/`Recipe`/`Markdown` 等           | 49        | 49   |

只有传递那一档给出 46，而它也没有明显更对：`TestEveryErrorCodeIsDocumented`、`TestInspectJSONShapeIsTheDocumentedContract`、`TestMaxArrayElementsIsTheDocumentedBound` 名字里都有 `Documented`，但它们是拿常量跟 `doc.go` 的注释比，不读任何 `.md`——名前缀那一档（49）把它们算进来，前两档把 `TestMetricsDocListsEveryMetric` 这种连读两个文件的算成一个。

**写成哪个数都会在下一次有人加守卫时过期，而它过期没有任何东西会红。** 这正是本节反复在讲的那件事，只不过这次犯在讨论它的那段话里。改成不写数——「其余读文档的守卫都可以照这个办法逐个过一遍」——保留的是那个可执行的动作，去掉的是那个没人能复算的计数。

### 同一句话的另外三份副本没有守卫，2026-11-29

`TestArchitectureReviewCIJobCountMatchesTheWorkflow` 只读 `AGENTS.md` 里「十三个 job 各自验证一件事」这一句。同一个数字在仓库里写了**四份**，用 `just check-guard` 逐个破坏，结果：

| 位置                                                                   | 改动           | 结果      |
| ------------------------------------------------------------------     | -------------- | -------   |
| `AGENTS.md`「十三个 job 各自验证一件事」                               | 十三 → 十二    | **RED**   |
| `AGENTS.md`「CI 十三个 job 的逐个核对记录」                            | 十三 → 十五    | **GREEN** |
| `docs/architecture-review.md` 标题「CI 十三个 job 的逐个核对」         | 十三 → 十五    | **GREEN** |
| `docs/architecture-review.md`「把 ci.yml 的十三个 job 逐个核对了一遍」 | 十三 → 十五    | **GREEN** |

三条 GREEN 就是 `AGENTS.md` 里那句「同一事实写在两份文档里，两份都要守」每次被违反时的样子。后两条尤其没什么借口：它们就在 `docs/architecture-review.md` 审计一节的标题和第一句里，紧挨着正文反复讲的那件事。

守卫现在读四份，每条 pattern 单独捕获数字。**三条新 pattern 的第一版全都不匹配**，因为我在中文数字和量词之间放了空格（`十三个` 是连写的，不是 `十三 个`）——四份副本里已有那条写成了 `?个`，而新写的三条没有。这正是「pattern 落空时静默」的形态，只是这次它在自己身上发生：三条 `t.Fatalf` 立刻把这个错误报成「文档不再以这种形式陈述」，而不是报成 GREEN。

修正后四条注入全 RED，而且确认红的是**数字比较**而不是 pattern 落空——把标题改成「十五个」时，报出的是 `docs/architecture-review.md says 十五 jobs; ci.yml defines 13`。

代价照例记一下：`internal/arch` 的测试行 4929 → 4960，比例 352.07 → 354.29，合计 76389 → 76420。三处都由尺寸表自己的守卫先红、后复算、再改。

### CLI 的命令数也有两份副本，2026-11-29

上一条的同一形状：`TestAgentDocCLIScaleMatchesTheTree` 读 `AGENTS.md` 里「**8** 个命令（…）、**4096** 行非测试代码」那一句，而同一个数字在**依赖表**里又写了一遍——`cobra` / `urfave/cli` / `kong` 那一行的理由是「8 个命令用 `flag` 加 `cmd/orbix/flags.go` 的共用注册已经够」。用 `just check-guard` 把后者改成 9，套件**全绿**。

那一行不是闲话：一个人要不要引入命令树框架，是照那一行判断的，而它引用的数字没人复算。守卫现在读两处，两个 pattern 分别锚在各自的措辞上（正文是 `**8** 个命令（`，依赖表是 `8 个命令用 \`flag\` 加`），所以改一处不会盖住另一处。

注入确认两处都红：正文改 9 报 `AGENTS.md says 9 commands; the dispatch in main.go has 8 (…)`，依赖表改 9 报 `the dependency table says 9 commands; the dispatch in main.go has 8 (…)`。两条都是数字比较，不是 pattern 落空。

`internal/arch` 测试行再涨 19 行（4960 → 4979，比例 355.64，合计 76439），照例由尺寸表守卫先红、复算、再改。

### 同一句里的第三个数：`serve` 的 13 个 flag，2026-11-29

`AGENTS.md` 那句「**8** 个命令（…）、**4096** 行非测试代码的 CLI 不需要命令树框架；`serve` 的 13 个 flag 是单命令最多的一处」里有三个数。前两个已经有守卫（命令数这次补上了依赖表那份副本），第三个没有：`just check-guard` 把它改成 14，套件全绿。

它同样是「要不要引入命令树框架」这个判断的输入，而且它比行数更直接——「单命令最多的一处」就是那个框架要解决的问题的规模。

守卫用读者复算它的同一条命令：`go run ./cmd/orbix serve -h`，再数 `helpFlag` 的行数。`helpFlag` 是 `TestConfigurationListsEveryFlag` 用的那个正则，两处共用，所以不会有一边认为某一行是 flag、另一边不认。

注入改成 14 → 红，报的是 `AGENTS.md says serve has 14 flags; \`orbix serve -h\` lists 13`，是数字比较。同时确认了另一件事：这个数字**当前是准的**（13），只是没人守。

`internal/arch` 测试行 4979 → 5014，比例 358.14，合计 76474。这一轮已经因为同类新增改动改过五次这张表——每次都是它自己先红。

### 错误码名单的第二份副本漏了一个码，2026-11-29

`TestEveryErrorCodeIsDocumented` 从 `server.go` 抽出服务端会发的错误码，逐个在 `doc.go` 里查。`USAGE-VALIDATION.md` 的验证记录表里还有一行同样列着这些码，**没人读**：`just check-guard` 把其中一个码改坏，套件全绿。

加上守卫之后它第一次跑就红了，而且是真的过期，不是测试写错：

```text
USAGE-VALIDATION.md's error-code row omits "unsupported_parameter", which the server can send
```

服务端发 11 个码，那张表写 10 个。`doc.go` 覆盖全了，所以已有守卫一直是绿的——**它守的那一份是对的，坏的是没人看的那一份**。在一份「哪些码验过」的记录里漏掉一个码，读的人会以为那个码没有测试覆盖。

守卫两个方向都查：表里少一个报「omits」，表里多一个报「lists X, which server.go never sends」。两次注入都 RED，第二条报的是 `lists "bogus_code", which server.go never sends`。

顺带发现同一张表里还有两行过期，一起改了：`just docs` 写「绿（10 文件）」实际 13，`just fuzz` 写「9 个 target…server 各一」实际 10 个、server 两个。这两行同样是快照，按本节前面那条规矩没有守卫，靠复算。

`internal/server` 测试行 14676 → 14715，比例 2.60 → 2.61，合计 76513。

### README 的层表里有两格是代码事实，没人读，2026-11-29

README 的层表每层一行，其中两行的右列在**列举代码里有什么**：反量化那行列出可解码的格式，Transformer 那行点名实现了哪些架构。这两份名单在 `docs/models.md` 里也有，而且各有守卫（`TestModelsDocListsEveryDecodableFormat`、`TestModelsDocListsEveryArchitecture`）。**README 是第三份副本，没有任何东西读它**：用 `just check-guard` 把反量化格的 `Q2_K–Q6_K` 改成 `Q2_K–Q6_X`、把 Transformer 格的 `Qwen2` 改成 `Qwen2X`，两条都报 GREEN。

新增 `TestReadmeLayerTableNamesWhatTheCodeHas`，两格分别处理，因为它们不是同一种东西：

- **反量化格是一个集合**，写成简写（`F32/F16/BF16, Q4/Q5/Q8, IQ4_NL, Q2_K–Q6_K`）。每段按 **codec 名做前缀匹配**展开——`Q4` 落到 `Q4_0`/`Q4_1`，`Q8` 落到 `Q8_0`——落不到任何 codec 的片段报出来。这样既不需要在测试里抄一份「Q4 指哪两个」，也不会把简写当成一个真叫 `Q4` 的格式。
- **Transformer 格是摘要不是清单**：它写「Llama, Qwen2/3 and Gemma 1/2/3 forward passes」，故意没提 `mistral`。所以只查它**点到的**每个家族与版本在 `archSpecs` 里有条目，不要求它列全。

**这条守卫的第一版有牙但是假的。** 家族正则写成 `([A-Z][a-z]+)\s*(\d+(?:/\d+)*)?`，`Qwen2X` 被切成 `(Qwen, "2")`，那个 `X` **被丢掉**，于是看起来就是合法的 `qwen2`——注入 `Qwen2/3` → `Qwen2X/3` 报 GREEN。同一轮的另外四条（范围、`IQ4_NL`、`Gemma 1/2/9`、`F16→BF64`）都是 RED，只有这一条是假的，正好落在最不显眼的位置。

修法不是改正则去吞掉后缀，而是**要求整段被消费完**：把匹配到的部分抹成空格，剩下的词只允许 `and` 与分隔符，其余每个词都报错。现在五条注入全 RED。

这条与 `AGENTS.md` 里那六次「守卫还在、还绿、却不看原来那件事」是同一种形态，只是这次是**刚写下的**守卫：不注入那五下，它看起来和真的一样。

`internal/arch` 测试行 5014 → 5263，比例 375.93，合计 76762，总比例 2.49 → 2.50。

### 「34 个预分词族」是代码事实，只有人眼看过，2026-11-29

尺寸表下面第二条观察用「`pre.go` 是 34 个预分词族的表驱动实现」解释 tokenize 的低测试密度。上一节记着这个数**实测正确**（`preFamilyOf` 有 34 个 `case pre*`），但那次是手工读的，没有守卫：`just check-guard` 把它改成 35，套件仍绿。

现在由 `TestArchitectureReviewObservationsMatchTheTable` 的 observation 2 子测试复算，**数的是 `preType` 常量块而不是 switch 的 case**。两者今天都等于 34，但它们量的不是同一件事：`preNone` 是 iota 种子、不是族、也没有 case，所以「case 数」和「族数」只是恰好相等。常量块才是这个包声明它认识什么；switch 与常量的对应关系另有测试（`TestKnownPreNamesAllReachAFamily`）管。

注入改成 35 → 红，报的是 `the observation says pre.go implements 35 pre-tokenizer families; the preType constants declare 34`。

顺带一提：写这段注释时我先引了一个不存在的测试名，真名叫 `TestKnownPreNamesAllReachAFamily`。这正是 `TestDocsCiteRealTestNames` 守的那件事，所以改成真名再提交。

`internal/arch` 测试行 5263 → 5309，比例 379.21，合计 76808。

### `docs/performance.md` 里唯一能守的东西：表内的算术，2026-11-29

`docs/performance.md` 的 `--workers` 表有两列：ms/token 和 speed-up。**两列都是快照**，那份文档自己写得很清楚——共享机器、同样 checkpoint 两次跑出方向相反的曲线——所以拿测试去比 ms/token 会在任何别的机器上报红，那种守卫只会被习惯性跳过。

能守的是**表内算术**：speed-up 列是第一行 ms/token 除以各行。这一列此前没有任何东西读，而文档紧接着就有一整段解释「为什么 32 个 worker 比 16 个慢」——读者被邀请把两列互相对照，却没人确认它们对不对得上。这和尺寸表那个「最后一列由旁边两格重算」是同一条，那条已经抓到自己漂过两次。

容差取打印精度（0.02）：最慢那行三位的 ms/token，比值本身就有约 0.005 的余地。基线行断言是 1 个 worker——只验比值不验谁是 1，一次重排就能让整列对着错的行算。

两条注入 RED：`16 workers` 的 10.31x → 10.99x，`2 workers` 的 2.23x → 3.23x。

`internal/arch` 测试行 5309 → 5435，比例 388.21，合计 76934。

### 两条测试的注释说「doc.go 和 docs/usage.md 都这么说」，而它们谁都没读，2026-11-29

`TestEventBufferMatchesTheDocumentedSize` 断言 `cap(ch) == 64`，报错消息里写着「but doc.go and docs/usage.md both say 64」；`TestAbandonGraceIsTwoSeconds` 断言 `abandonGrace == 2*time.Second`，注释写着「the value appears in two documents as "two seconds"」。**两条都没有打开过任何一份文档。** 用 `just check-guard` 把 usage.md 的 `64 events buffer per sequence` 改成 99、把 `two seconds of grace` 改成 nine seconds，套件全绿。

这是「守卫描述的范围比它实际检查的宽」的一种形态：报错消息替它做了声明，而消息不是检查。`AGENTS.md` 里记的六次「守卫还在、还绿、却不看原来那件事」大多是这个形状。

现在两条都读两份文件。四条注入全红：

| 文件                       | 改动                                    | 结果    |
| -------------------------- | --------------------------------------- | ------- |
| `docs/usage.md`            | `64 events buffer` → `99`               | **RED** |
| `internal/engine/doc.go`   | `64-event buffer` → `99`                | **RED** |
| `docs/usage.md`            | `two seconds of grace` → `nine seconds` | **RED** |
| `internal/engine/doc.go`   | `waits two seconds` → `waits nine`      | **RED** |

两个文件用不同的措辞说同一件事（`64-event buffer` 与 `64 events buffer per sequence`；`waits two seconds for it to drain` 与 `two seconds of grace`），所以 pattern 是一个带两个分支的组，取非空的那个捕获组——一条只认一种措辞的正则会在另一份文件上静默落空。

`internal/engine` 测试行 6382 → 6466，比例 2.99 → 3.03，观察 2 里 `engine` 那个数也跟着改，合计 77018，总比例 2.51。

### `doc.go` 把修好前的测量写成了现在式，2026-11-29

`internal/gguf/doc.go` 有一段讲不可信长度字段，原文：

> …measured at 1024 MiB for one string claim and 6144 MiB for an array claim, both from a file under a kilobyte.

这句话**用现在时描述了一个已经不成立的行为**。6144 MiB 是数组上限改成 64 Mi 元素、slice 改成随到随长**之前**的读数。实测当前代码：一个 51 字节的文件声明 64 Mi 元素（正好在上限内），`Read` 分配 0.0 MiB，报 `array element 0: EOF`。读者照那句话理解，会以为现在仍会分配 6 GiB。

改成「measured before the bounds existed」，并把当前行为也写进去。同一段补了一句为什么光有上限不够（上限内的声明一次预留全部长度，八个字节仍能换一个 GiB），那是 `reader.go` 里分块读取存在的理由，此前只有 `reader.go` 的注释写了，`doc.go` 没写。

顺带发现这两个数**没有任何测试读**：`TestMaxArrayElementsIsTheDocumentedBound` 只把两个常量比字面量（`67108864`），`doc.go` 里写 64 还是 65 都无所谓——`just check-guard` 把「one metadata array at 64 Mi」改成 65 Mi、把「at 64 MiB」改成 32 MiB，两条都绿。现在该测试读 `doc.go` 并核对两处措辞，两条注入 RED。

`internal/gguf` 代码行 1505 → 1512、测试行 3259 → 3300、比例 2.17 → 2.18，合计 30740 / 77059，总比例 2.51。

### `measuredQwenParams` 失败时静默跳过，2026-11-29

`TestConfigurationMemoryTableIsArithmeticallyConsistent` 有一段交叉验证：表格里 Qwen 那一行的参数数要跟 `docs/models.md` 里 `orbix run --stats` 记的 `494032768` 对得上。取数函数这样写：

```go
if m, ok := measuredQwenParams(); ok && strings.HasPrefix(...) {
```

`ok` 在三种情况下是 false——文件读不到、正则没匹配、解析失败——**而调用方会静默跳过整段检查**。文件一改名，这一半守卫就关掉了，套件仍是绿的。这是 `AGENTS.md` 记了六次的同一形状：守卫还在跑、还是绿的、不看原来那件事。

改成失败：读不到就 `t.Fatalf`，并说明「读不到」与「通过」不是一回事。

改的过程中又发现第二个问题：`measuredParams` 用的是 `FindSubmatch`，**只取第一处**。而 models.md 里这个数出现两次——引用的 `orbix run --stats` 那行，和紧下面「`params 494032768` matches the safetensors header」那句。改第二处，套件全绿（实测 494032769 → PASS）。现在读全部出现处并要求彼此一致，另外要求**至少两处**：只剩一处说明有一处被改名了。

两条注入都 RED：把两处都改名 → 报「records a `params <n>` figure 0 time(s)」；只改第二处 → 报「states the parameter count twice and the copies disagree: 4.94032768e+08 and 4.94032769e+08」。

`internal/arch` 测试行 5435 → 5457，比例 389.79，合计 77081。

### `newTestServerConfig` 现在覆盖全部字段，而这件事没有守卫，2026-11-29

`AGENTS.md` 记着一个真缺陷：`newTestServerConfig` 用一串 `if extra.X != 0 { conf.X = extra.X }` 合并调用方的 `Config`，而列表漏了 `TopP` 和 `ContextLen`——设了这两个字段的测试拿到的是零值，没有任何提示。

核对当前状态：`Config` 有 10 个字段，helper 逐个读了 10 个，**没有遗漏**。也就是那个缺陷已经修好了。

但**没有任何东西保证它下次不复发**。这个形状的失败天生安静：少一行 `if`，测试照跑，断言的是默认值产出的结果。读代码也看不出来——列表要么对要么不对，两种样子一样。加一个 `Config` 字段而忘了加合并，同样静默。

新增 `TestNewTestServerConfigMergesEveryField`：反射出 `Config` 的字段名，用 `go/ast` 解析 `newTestServerConfig` 的函数体，取出所有 `extra.<Field>` 选择器，两边比对。解析而不是 grep，因为 grep 分不清一次读取和一句提到字段名的注释。

两条注入都 RED，第一条正是 `AGENTS.md` 记的那个原始缺陷：

- 删掉 `TopP` 的合并 → `Config has the field TopP and newTestServerConfig never reads extra.TopP: a test that sets it gets the zero value with nothing reporting it`
- 给 `Config` 加一个 `NewKnob` 字段 → 同一句话报 `NewKnob`

`internal/server` 测试行 14715 → 14839，比例 2.61 → 2.63，合计 77205。

### `--policy` 的默认值写在散文里，两个方向都没人查，2026-11-29

`docs/configuration.md` 的 flag 表里 `--policy` 只有一句定义，默认值写在下面第 199 行的散文里：「`fifo`, the default, is submission order」。已有的 `TestConfigurationStatesDefaultsThatTheCommandsUse` 只认四种 flag 的默认值（`shutdown-grace`、`addr`、`max-active`、`timeout`），**`--policy` 不在其中**，而它的默认值就是调度行为。

加进去时发现匹配器的三个句式都吃不到这句话：「`fifo`, the default,」是值在前、`default` 在后，与三种（`X by default`、`default X`、`; X,`）都不同。补了第四个句式。

两个方向都注入验证过：

- 文档改成「`fair`, the default」→ `docs/configuration.md does not state --policy defaults to "fifo"`
- 代码默认值改成 `shortest` → `serve --policy defaults to "shortest" according to its help text, but docs/configuration.md says "fifo"`

顺带记一笔没做的事：`--top-k` 的帮助文本写 `(default 40)`，而文档表格只写「0 disables it」。文档**没有陈述**默认值，所以不算过期；补一句反而会让这一格再需要一个守卫，而这条的判据是语法糖还是行为——这里它只是默认采样参数，不是安全或兼容契约，先不动。

`internal/arch` 测试行 5457 → 5465，比例 390.36，合计 77213。

### `just mutate engine.go`：3 个存活位点全在 `emit`，三条都补了用例，2026-11-29

`AGENTS.md` 记的读数是「12 个里 5 个存活」。重跑：

```text
internal/engine/engine.go: 12 candidate site(s)
  line 888: SURVIVED     line 892: caught
  line 929: SURVIVED     line 932/935: caught
  line 940: SURVIVED     line 943: caught
  其余 6 处 caught
3 of 12 survived
```

三处都在 `emit` 的**成功出口**上：

| 行  | 代码                                            | 为什么原来没测到                                                                                                                           |
| --- | ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| 888 | `if s.abandoned { return false }`               | 没有用例连着 emit 两次；已放弃的序列只测过「第一次被拒」                                                                                   |
| 929 | 有 cancel 时 `case s.events <- ev: return true` | 现有用例在两端：读得跟得上（缓冲区从不填满，进不了 wait）和从不读（只能走 deadline）。**中间那档「现在满、稍后有位置」没有任何用例构造过** |
| 940 | 无 cancel 时同一个出口                          | 同上                                                                                                                                       |

929/940 这两处正是 `abandonGrace` 存在的理由——它给「慢但活着」的调用方一个追上来的机会——而唯一覆盖这条路径的行为没有任何测试。

补三条，都用 `testing/synctest`（和 `TestEmitTakesTheCancelArmBeforeTheDeadline` 同一套办法）：边界是**确定的**而不是靠猜时序，因为虚拟时钟只在所有 goroutine 都阻塞时才前进，所以「发送在宽限期内成功」这条臂赢过定时器是必然的，不是竞争。

重跑 mutate：**0 of 12 survived**。`go test -race ./internal/engine -run` 三个 emit 用例也绿。

这一处的价值不在于覆盖率数字，而在于原来那 3 个存活位点**全都是「把成功报成失败」或「把已结束的序列当成还活着」**——前者会截断每一条遇到突发负载的流，后者会让 token 在终止事件之后继续涌入。

`internal/engine` 测试行 6466 → 6593，比例 3.03 → 3.09，观察 2 跟着改，合计 77340，总比例 2.52。

### `just mutate` 扫六个文件：3 个存活，三处都是缺用例，2026-11-29

逐个跑（`SCOPE=pkg`）：

| 文件                 | 位点 | 存活  | 判读                                  |
| -------------------- | ---- | ----- | ------------------------------------- |
| `engine/engine.go`   | 12   | **0** | 曾记 5 个；这一轮补了三条用例（见上） |
| `server/server.go`   | 20   | 2     | 都不是缺用例                          |
| `llama/prefix.go`    | 6    | 1     | 不是缺用例                            |
| `gguf/scalar.go`     | 4    | 0     | —                                     |
| `kernel/pool.go`     | 2    | 0     | —                                     |
| `chat/render.go`     | 1    | 0     | —                                     |
| `chat/eval.go`       | 2    | 0     | —                                     |
| `server/logprobs.go` | 4    | 0     | —                                     |

三处存活的判读，逐个说明为什么不是缺口：

- **`server.go:2071`**——`select { case items <- it: return true; case <-done: return false }` 的闭包返回值，而调用点是 `g, c, _ := s.streamOneChoice(...)`，**用 `_` 接住**。翻成 false 没有观察者。
- **`server.go:3626`**——`json.Marshal(payload)` 失败后的 `return false`。代码注释自己写着「Unreachable with the payloads built here」，payload 是字符串/整数/嵌套 map，编不出错。
- **`prefix.go:248`**——`evictTail` 里 `entry, ok := x.entries[key]; if !ok { return false }`。键刚从 `x.order` 里取出来，两处由同一把锁维护，这个 ok 为 false 只在结构被破坏时成立。

**这张表本身没有守卫**，也没有必要有：位点随代码变动，守卫会在无关提交上变红。但它应当被**复算**，所以 `AGENTS.md` 那句「谁在哪存活」改成了指向本节，避免两份数字各自过期。

判据仍然成立：**没读过的存活位点**一定是没查过的角落；读过之后写清「为什么不可测」，才把它关掉。

### `just coverage` / `just isolate` / `just test-race` 本轮复跑，2026-11-29

三条不进 `check` 的门槛，这一轮都跑了：

```text
just coverage    functions at 0%: 6
                 cmd/orbix/main.go:17 main, scripts/count.go:29 main,
                 scripts/count.go:111 printTable, :155 printLong, :178 relTo,
                 scripts/genfixture/main.go:22 main
just isolate     go test -count=2 -shuffle=on ./...  13 packages ok
just test-race   CGO_ENABLED=1 go test -race -tags race ./...  13 packages ok，无 DATA RACE
```

**`coverage` 的 6 个 0% 与 `AGENTS.md` 的说法逐条对上**：三个 `main`（测试调不到），加 `count.go` 的另外三个函数（`printTable`、`printLong`、`relTo`，开发工具不是引擎的一层）。这一轮新增了「反射 + AST 守卫」和三个 `synctest` 用例，没有新增 0% 函数。

**`isolate` 值得单独看**，因为这一轮加了三个 `testing/synctest` 测试。`synctest` 的保证是「bubble 内所有 goroutine 都阻塞时」才推进虚拟时钟，而 `-shuffle=on -count=2` 会把测试顺序打乱、每条跑两遍——如果哪个 bubble 泄漏了 goroutine 或共享了包级状态，这里会红。全绿说明没有。

**`test-race` 里 `internal/f16` 用了 61.4 s**，比别的包慢得多，而它只有 154 行代码。原因不在被测代码：`race` 版对每次内存访问插桩，f16 的测试是 65536 个位模式逐个比对，本身是纯循环。记下来免得下次把它当成回归。

三条都不是「跑过就算」：`coverage` 的数与文档声明做了逐条对照，`isolate` 的失败模式是顺序依赖（这一轮正好有新测试可能引入），`test-race` 的失败模式是数据竞争（`emit` 的改动直接相关）。

### `just bench` 这一轮没跑，因为机器满载，2026-11-29

准备跑 `just bench` 时先看了机器：

```text
uptime: 00:58:59 up 75 days, load average: 170.52, 78.33, 37.79
nproc: 128
```

load 170 在 128 核上意味着 CPU 已饱和。`AGENTS.md` 里那条「跑 benchmark 之前先看机器闲不闲」正是为这种情况写的：同一台机器上三次测 `Runner` 的并行路径，一次快 22%、一次慢 29%、一次持平，查下去 load 131、空闲 0.1%——**方向反复时先看 `uptime`，再看代码**。

所以这一轮**不跑 bench，也不引用任何历史数字**。`docs/performance.md` 的数是快照，`just bench` 会在当前负载下产出另一组快照，两者都说明不了引擎的性能。等机器空闲时重跑并记录当时的 `uptime`，才是有意义的读数。

这条记在审计页而不是悄悄跳过：一轮「没跑某个门槛」如果不写下来，下一轮读的人会以为它跑过且通过。

### `docs/usage.md` 的三条错误信封承诺，一条都没人读，2026-11-29

`usage.md` 有三段相邻的文字，各给客户端一条可以据此分支的契约：

1. 一个不会被展开的 `Content-Encoding` 答 **415 + `code: unsupported_encoding`**；
2. 因容量被拒的请求答 **503 + `type: service_unavailable_error` 且没有 `code`**，缺 `code` 本身就是「该重试而不是改请求」的信号；
3. **只有 503 计入** `orbix_requests_refused_pool_total`，那个永远装不下的 400 不计。

三条都没有测试读。`just check-guard` 把第一段的 `unsupported_encoding` 改成 `unsupported_codec`，套件全绿——`TestEveryErrorCodeIsDocumented` 查的是**码的集合**对不对得上 `doc.go`，不是 `usage.md` 承诺的状态码、也不是「`code` 为空」这件事。

新增 `TestUsageDocStatesTheErrorShapesItPromises` 三个子测试，各自用不同的方式核对：

- **415 那条读代码**：从 `writeDecodeError` 的 `errUnsupportedEncoding` 分支正则取出它赋的码与状态常量，与文档里的字面值比。
- **503 那条真的发一个**：`writeError(rec, 503, ...)` 之后读响应体，确认有 `"type":"service_unavailable_error"` 且 `"code"` 为空。这是写入器的性质，不是常量的性质，所以只能用真实输出验。
- **计数那条读两处增量**：`refusedPool.Add(1)` 一共两处（阻塞路径、流中路径），每处前面 600 字节内必须有 `errors.Is(`。

四条注入全 RED：

| 注入                                               | 结果                                                         |
| -------------------------------------------------- | ------------------------------------------------------------ |
| `unsupported_encoding` → `unsupported_codec`       | **RED**                                                      |
| `type: service_unavailable_error` → `server_error` | **RED**                                                      |
| `and no \`code\`` → `and a \`code\``               | **RED**                                                      |
| 把 `refusedPool.Add(1)` 移到 `errors.Is` 外面      | **RED**（报「no errors.Is within the preceding 600 bytes」） |

第四条是这三条契约里最容易被破坏的一条：把计数挪出守卫，403/400 就会开始计入告警指标，而文档说只有 503 该计。

`internal/server` 测试行 14839 → 15016，比例 2.63 → 2.66，合计 77517，总比例 2.52。

### 「0 表示 8x max-active」这条规则写了两遍，两遍都没人读，2026-11-29

`docs/configuration.md` 的 flag 表相邻两行各写了同一个乘法：

```text
| `--max-active` | ... 8 by default, so `--max-queued` starts at 64 |
| `--max-queued` | ... 0 means 8x max-active                       |
```

代码里是 `cmd/orbix/serve.go` 的 `return 8 * maxActive`。**这一处代码有测试**（`TestDefaultQueued` 断言 `defaultQueued(0, active) == 8*active`），但那条断言两边都引同一个字面量 `8`——把常量改成 9，测试和实现一起变，照常通过。没人读的是**读者被告知的那个数**：`just check-guard` 把「8x」改成「9x」，套件全绿。

补 `TestConfigurationStatesTheBacklogMultiplier`，同时守三件事：

1. `--max-queued` 行的「Nx」必须等于 `defaultQueued` 里那个乘数（从源码正则取，不是抄一份）；
2. `--max-active` 行的「N by default, so --max-queued starts at M」；
3. **第三件事是前两条守不住的**：两行可以各自对上代码，却互相对不上——比如把「starts at 64」改成「72」而「8x」保持不变。所以按同行两数相乘复算 `M = N × 乘数`。

三条注入全 RED：`8x` → `9x`、`starts at 64` → `72`、以及把 64 改成一个不构成乘积的数。

这一条是尺寸表那条「最后一列由旁边两格重算」的又一个形态：**同一页上两个数互相约束时，只守各自与代码的一致性还不够**。

`internal/arch` 测试行 5465 → 5532，比例 390.36 → 395.14，合计 77584。

### 请求体上限的三个数写在文档里，都没人读，2026-11-29

`docs/usage.md` 有一句给出请求体上限的三个数：

> Request bodies are bounded to `ContextLen` x 48 bytes with a 1 MiB floor -- 6 MiB at 128k context.

代码里是 `maxBodyBytes()` 的 `bytesPerToken = 48` 与 `minLimit = 1 << 20`，而且**那条函数有一张很完整的表测试**（`TestMaxBodyBytesScalesWithContext`，含 int64 溢出落在 floor 上的两条）。但文档里的三个数一个都没被读：`just check-guard` 把「6 MiB at 128k」改成 7，套件全绿。

补 `TestUsageDocStatesTheBodyBound`，三件事：

1. 每 token 的字节数从 `maxBodyBytes` 的源码取（正则 `bytesPerToken = (\d+)`），与文档比；
2. **派生值复算**：`131072 × 48 ÷ 1 MiB = 6`，所以「6 MiB at 128k」必须等于另外两个数算出来的结果；
3. floor 从 `minLimit = 1 << 20` 取，比文档写的「1 MiB」。

第 2 条是关键：三个数可以各自对上代码却互相对不上，这正是「6 MiB at 128k」这种句子的典型坏法。

写这条时踩了两个单位陷阱，都是同一个来源——**我按十进制理解 `k` 和移位**：

- `128k` 我当成了 128000，算出来 5.86 MiB，测试报「128000 x 48 bytes is 5 MiB」。实际这个仓里 128k 指 131072（2^17），与 `TestMaxBodyBytesScalesWithContext` 那一行用的同一个数。
- `minLimit = 1 << 20` 我用 `\d+` 捕获后当成字节数，得到 20。它捕获的是**移位数**，要 `1 << 20`。

两条都是「解析出来的是数，但单位不是我以为的那个」——测试红了才发现，这正是守卫该做的事：它自己也可能是错的，而错的时候它会红。

三条注入全 RED：`6 MiB` → `7 MiB`、`1 MiB floor` → `2 MiB floor`、`x 48 bytes` → `x 64 bytes`。

`internal/server` 测试行 15016 → 15095，比例 2.66 → 2.68，合计 77663，总比例 2.53。

### metrics 表的行数：「seventeen rows」没人读，2026-11-29

`docs/cli.md` 的指标表有 **17 行**，正文说「the table above lists seventeen rows」。守卫 `TestMetricsDocStatesTheCountsAScrapeProduces` 读了三处数——paged 的 16 families / 52 行、contiguous 的 12 families——**但没有读这一句**。`just check-guard` 把 seventeen 改成 eighteen，报 GREEN。

这一格和旁边三格不同类：那三个是**从一次真实 scrape 数出来的**，这一格是**数文档自己的表格**。文档自己解释了为什么不是 16：「the table above lists seventeen rows because it also covers the one family that only a traced deployment has」——多出来的那行是 `--otlp-endpoint` 才有用的。两者可以各自正确却互相对不上，所以两种都查：

- 改数字 → 红（`seventeen` → `eighteen`）
- 删一行 → 红（`says the table lists 17 rows; it has 16`）

第二条是这条守卫真正的价值：只守数字时，删掉一行而数字不动照样绿；只守行数时会漏掉句子被改写。**两种注入都跑过才算守住了**，这跟尺寸表「逐行 + 合计」是同一个理由。

`internal/server` 测试行 15095 → 15138，合计 77706。

### README 的容器示例里那个镜像 tag，没人读，2026-11-29

README 的容器一节：

```bash
docker run --rm -p 8080:8080 \
  -v /path/to/models:/models:ro \
  ghcr.io/pplmx/orbix:0.3.0 \
  serve --model /models/your-model.gguf
```

`0.3.0` 正是当前版本（`git tag` 是 `v0.3.0`，`.cz.toml` 的 `version = "0.3.0"`，`CHANGELOG.md` 也这么写）。**但它没有任何守卫**：`just check-guard` 改成 `0.3.9`，套件全绿。

`TestDocsExplainTheirVersionMarkers` 守的是 `docs/models.md`、`cli.md`、`performance.md` 三个文档里的版本**标记**，README 不在其中——那三个是表格里的「哪一版引入」，README 这一格是**读者会原样复制的一行命令**。两者过期方式不同：标记写错，读者读到一条错的历史；tag 写错，`docker run` 报 `manifest unknown`，而读者分不清是 tag 错了还是仓库挂了。

新增 `TestReadmeContainerTagIsARelease`：取 README 里的 tag，与 `git tag --list` 取的交集比对。**不拿 `.cz.toml` 的字面量做对照**——那样两边可以一起改、一起错；git tag 是发布时真正推上去的东西，也是 `release.yml` 唯一会产出的依据。

注入 `0.3.9` → 红，报 `pulls ghcr.io/pplmx/orbix:0.3.9, and no git tag v0.3.9 exists; a reader copying that line gets "manifest unknown". Tags present: [v0.1.0 v0.2.0 v0.3.0]`——把现有 tag 一起打出来，读者不用再查。

`internal/arch` 测试行 5532 → 5569，比例 395.14 → 397.79，合计 77743。

### README 容器一节另外两个数：uid 与 grace，也都无人读，2026-11-29

上一节补了镜像 tag 的守卫，同一段里还有两个可复算的事实：

- **「The process is uid 65534」**——来源是 `Dockerfile` 的 `ARG UID=65534`。读者照这句话 `chown` 一个 checkpoint，uid 写错就等于挂载读不到。
- **「`serve` holds in-flight responses for `--shutdown-grace`, default five seconds」**——来源是 `cmd/orbix/serve.go` 的 `const shutdownGrace = 5 * time.Second`。读者照这句话调 `docker stop -t`，秒数错就等于进程在响应中途被 KILL。

两个都报 GREEN（`just check-guard` 改成 65535 / six seconds）。`TestReadmeContainerFactsMatchTheImageTheyDescribe` 现在从**两个方向**核：uid 与 `Dockerfile` 的 `ARG UID=` 比、grace 与 serve 的常量比。

写这条时踩了一个措辞问题：README 把 5 写成英文单词 `five`，而常量是数字 `5`，第一次跑报 `says ... defaults to five seconds; serve.go declares 5`——**这是守卫在告诉我它读不懂，不是文档错了**。加了一个小词表（one..ten），并在注释里写明它到哪儿为止。

四条注入全 RED：README 的 uid、README 的 grace、Dockerfile 的 `ARG UID`、以及 serve 的常量。

**明确不守的一条**：「`docker stop` waits ten seconds by default」是 Docker 自己的默认值，本仓没有东西能复算它。写一条测试只会把这句话再抄一遍——`AGENTS.md` 里「守卫只覆盖能机械判定的部分」说的就是这个。这一条写进了测试注释，免得下一个人以为漏了。

`internal/arch` 测试行 5569 → 5647，比例 397.79 → 403.36，合计 77821。

### 复算命令的「三份前向」注释过期了：实际是 4 + 4，2026-11-29

审计页的复算命令块里有这么两行：

```text
# 三份前向
grep -n "^func (m \*Model) Forward\|^func (m \*Model) Prefill\|^func (m \*Model) DecodeStep\|^func (b \*decodeBatch)" internal/llama/*.go
```

**「三份」与实际不符，而且那条 grep 只写了一半的 pattern。** 实测：

- `*Model` 有 **4** 个前向入口：`Forward`、`Prefill`、`PrefillWithPrefix`（`Prefill` 的包装）、`DecodeStep`；
- `*decodeBatch` 有 **4** 个方法：`embed`、`attention`、`feedForward`、`finish`，是一步批量 decode 的四个阶段；
- 原 grep 的 `b \*decodeBatch` 分支没有列方法名，会把它自己那一行的所有方法都算进来，而读者看不出「批量几个」。

改成两个数字都写清、pattern 都列全：

```text
# 前向入口：标量四条（Forward / Prefill / PrefillWithPrefix / DecodeStep），批量四条
# （decodeBatch 的 embed / attention / feedForward / finish）。总数 8，不是早年记的「三份」
grep -nE "^func \(m \*Model\) (Forward|Prefill|PrefillWithPrefix|DecodeStep)\(|^func \(b \*decodeBatch\) (embed|attention|feedForward|finish)\(" internal/llama/*.go
```

`TestArchitectureReviewForwardEntriesMatchTheCode` 守两个数：从 `llama/*.go` 数出这两组声明，与页面上「标量四条」「批量四条」比。两条注入 RED。

**写这条时先写了一个更"聪明"的守卫，然后删掉了。** 想法是：任何名字里带 Forward/Prefill/Decode 的 `*Model` 方法都必须被 pattern 覆盖。跑起来立刻报了五条——`feedForward`、`feedForwardBatch`、`feedForwardMoE`、`feedForwardMoERows`、`feedForwardRows`。它们都是层内的辅助函数，不是前向**入口**。判据写错了会制造一份永远红的守卫，而永远红的守卫和永远绿的守卫同样没用。删掉它，在正文里写清「入口」指的是什么。

`internal/arch` 测试行 5647 → 5758，比例 403.36 → 411.29，合计 77932，总比例 2.54。

### 同一块复算命令里，「三次打开」也已经过期，2026-11-29

上一节修完「三份前向」，同一代码块里紧跟着一条 `# 三次打开`：

```text
grep -rn "gguf.Open\|OpenLoader" --include=*.go internal cmd | grep -v _test
```

这行执行起来现在报 **17 条**，而注释说三次。两者都不是错的——注释说的是**一个命令装配一次模型文件打开几次**，命令数的是**全仓所有调用点**。问题是注释没写口径，读者按那条 grep 跑一遍会得到 17，然后不知道该信哪个。

「三次」本身是**合并前**的读数：`cmd/orbix/model_files.go` 的注释记着，`serve` 当年 `gguf.Open` 两次、再经 `engine.New` 走 `quant.OpenLoader` 第三次。合并成 `openModel` 之后是：元数据一次 `gguf.Open`，权重一次 `OpenLoader`（那一步留在 `engine.New` 里，因为模型住在那里）。

所以把注释改成说清口径，并把历史标注出来。

**可以守的不是这个数字，是它背后的性质**：`openModel` 必须只调一次 `gguf.Open`。`modelFiles` 存在的理由就是「每条命令只解析一次元数据」，多一次打开会把引入它时消掉的那类不一致重新装回去，而审阅时它看起来只是多了一次无害的 open。

`TestOpenModelOpensTheMetadataFileOnce` 用花括号配对取出 `openModel` 的函数体，数里面 `gguf.Open(` 的出现次数，并要求返回值里带着那个句柄（`file: f`）——**只数次数不够**：开一次然后丢掉、让 tokenizer 自己再开，次数是 1 而性质已经没了。

注入一次多余的 `gguf.Open` → 红：`openModel calls gguf.Open 2 times; modelFiles exists so that every command parses the metadata once...`。

`internal/arch` 测试行 5758 → 5821，比例 411.29 → 415.79，合计 77995。

### 零生产调用的导出方法里，有一个没说自己零调用，2026-11-29

`AGENTS.md` 有条判据：「零生产调用」是问题而不是结论，先查三种解释——测试对拍基准、注释写明 for tests、被测试辅助调用。这一轮把它当扫描跑了一遍：`internal/llama` 有 35 个导出方法，**4 个没有生产调用方**：

| 方法                      | 注释怎么说                                                                                 |
| ------------------------- | ------------------------------------------------------------------------------------------ |
| `BlockPool.Positions`     | 「No production code calls this: /metrics reports Free...」                                |
| `BlockPool.RefCount`      | 「for tests and diagnostics」                                                              |
| `PagedKVCache.BlocksHeld` | 「No production code calls this. It exists for the tests that assert block accounting...」 |
| `Model.Logits`            | **没说**                                                                                   |

前三个都把「谁在用」写清楚了。`Logits` 的注释解释的是缓冲区的所有权规则（「the slice is owned by the model and is overwritten by the next forward pass」）——读起来像生产代码在用它，实际只有 `batch_test.go` 的两处调用。

补上那句声明，并说明为什么留着：包内调用方直接读字段，上面的 engine 读的是 `Forward`/`Prefill`/`DecodeStep` 的返回值；留着是因为批量路径要靠它跟串行路径比，也因为包外将来的调用方不该自己去猜所有权规则。

新增 `TestExportedLlamaMethodsWithNoProductionCallerSaySo`：扫 `internal/` 与 `cmd/` 的**非测试**文件拼成一份文本，对 `llama` 的每个导出方法数 `.Name(` 的出现次数；零次的方法，它紧邻上方的注释必须匹配 `No production code calls this` 或 `for tests and diagnostics`。

注入：把 `Logits` 新加的那段删掉 → 红，报 `forward.go.Logits has no production caller and its comment does not say so`。

判据里有一处值得记：守卫要求**至少报出一个**这样的方法（`documented == 0` 就 `t.Fatal`）。否则一次重构把方法名都改了、扫描文本对不上时，它会以「没有方法缺声明」的样子通过——这正是本会话反复遇到的「失败长得像成功」。

`internal/llama` 代码行 5118 → 5123（那条声明），`internal/arch` 测试行 5821 → 5924，合计 30745 / 78098。

### `orbix help` 的命令清单与分发表之间没有守卫，2026-11-29

`orbix help` 的命令表是一段**手写的 raw string**（`main.go` 里 `Commands:` 那一块），而分发是另一个 `switch`。两者独立维护，没有任何东西比对：

```text
help:     bench chat healthcheck help model run serve version
dispatch: bench chat healthcheck help model run serve version
```

**今天一致**，所以这是一条「在漂移之前写的守卫」，比事后写便宜。两个方向都查：

- 分发里有、帮助里没有 → 那个命令读者发现不了；
- 帮助里有、分发里没有 → 打出来直接 `unknown command`。

`TestHelpTextListsEveryDispatchedCommand` 复用已有的 `dispatchCases`（它就是尺寸观察守卫用的那个解析器），再解析 `Commands:` 块里的第一列。子命令 `model inspect` 按第一个词算，与 switch 的键一致。

两条注入 RED：

```text
help 删掉 healthcheck 行  → main.go dispatches "healthcheck" and `orbix help` does not list it
help 加一行 embeddings    → `orbix help` lists "embeddings" and main.go does not dispatch it
```

第二条是单向守卫会漏掉的那半：只查「分发的都在帮助里」时，一段保留了已删除命令的帮助文本照样通过。

`internal/arch` 测试行 5924 → 6010，比例 423.14 → 429.29，合计 78184。

### `usage.md` 里的 `healthcheck --addr` 示例，带不带 scheme 没人查，2026-11-29

`usage.md` 的探测一节有两条读者会复制的命令：

```bash
orbix healthcheck --addr http://127.0.0.1:8080          # prints ok and the model name
orbix healthcheck --addr http://127.0.0.1:8080 --quiet  # exit status only
```

两条都带 `http://`。**这个 scheme 是必需的**：`--addr` 与 `serve` 同名而值形状相反，`healthcheck` 拒绝裸 `host:port` 并给出 `--addr is a base URL such as http://127.0.0.1:8080, got "..."; the bare host:port that serve accepts is not a URL`。`just check-guard` 把第一条的 scheme 去掉，套件全绿——读者复制那一行会拿到一个正好在解释他没犯的错的拒绝。

`TestUsageDocHealthcheckExamplesCarryAScheme` 做两件事：

1. 抓出 `usage.md` 里所有 `orbix healthcheck --addr <值>`，每个值都必须以 `http://` 或 `https://` 开头；
2. **再跑一次裸形式**，确认它真的失败、且消息里带着一个可照抄的正确形状。

第 2 步是必要的：如果哪天 `healthcheck` 改成接受裸 `host:port`，第 1 步会变成一条没有理由的约束——守卫会继续绿，而它在守的那件事已经不存在了。

写的时候第一版断言错误消息里有 `"scheme"`，实测那句话里没这个词（它说的是 `base URL`）。改成断言消息里出现了 `http://`——**判据要断言消息里的具体内容，不是我以为消息里会有的词**，这是 `AGENTS.md` 那条「断言错误消息时，断言消息里的数据」。

注入去掉第一条的 scheme → RED。

`internal/arch` 测试行 6010 → 6064，比例 429.29 → 433.14，合计 78238。

### `fair` 的「约 len(active)/MaxActive 轮」这个界，只被说、没被量，2026-11-29

`docs/configuration.md` 说：

> `fair` takes whichever sequence has gone longest without a turn, and is the one with a bound to quote: no sequence waits more than about `len(active)/MaxActive` rounds in a row.

`policy.go` 的注释说同一件事。而 `policy_test.go` 里已有的三条 `fair` 测试都只查**单轮挑选**：谁先、谁没跑过先、全都装得下时不动。**没有一条量过多轮之后的等待界**——也就是读者被邀请去规划的那个数。

补 `TestFairBoundsHowLongASequenceWaits`：模拟引擎的轮循环（`admit` `MaxActive` 个 → 推进 → 打上本轮编号 → 再来），逐序列记录「连续被跳过的回合数」，断言最大值不超过 `ceil(ready/MaxActive)`。

这一条**必须双向断言**：

- 上界：没人等超过 4 轮（7 个就绪、`MaxActive 2`）；
- **下界**：最长等待至少 2 轮——否则一个「每轮把所有序列都推进」的模拟会让上界平凡成立，测试看起来在测界，实际什么都没测。

第二点是这类仿真测试最常见的坏法：只写上界时，被测函数退化成「全都返回」也能过。

判别力验证：把 `fair` 的比较分支退化掉（`lastServed` 不再参与排序）→ 立刻报 `sequence 2 was passed over 100 rounds in a row; with 7 ready and --max-active 2 no sequence should wait more than 4`。

`internal/engine` 测试行 6593 → 6651，比例 3.09 → 3.12，观察 2 跟着改，合计 78296，总比例 2.54 → 2.55。

### `shortest` 的「不设界」也是断言，也可以测，2026-11-29

上一节给 `fair` 补了等待界的测量。同一句话里还有另一半：

> `shortest` takes the least remaining work first ... and **reorders without bounding anything**.

这是个**否定性断言**——「不设界」听起来没法测，其实可以：构造一个短请求持续到达的场景，长请求应该被无限推迟。现有的三条 `shortest` 测试只查「最小的先被选中」，那是排序，不是界。

`TestShortestCanStarveALongSequence` 用与 fair 那条相同的轮循环：一个 1000 token 的长序列在队列里，每轮服务一个 1 token 的短请求并立刻补一个新的。断言 50 轮里长序列一次都没被选中。

这不是缺陷，是**写明的取舍**：`fifo` 才是默认，选 `shortest` 需要显式指定。测试存在的理由是让那句话继续成立——如果哪天策略改了，这条会红，读者不会继续相信一个已经不对的文档。

写的过程中有两次失败值得记：

1. **第 0 轮就红了**，因为循环开始时队列里只有长序列，`shortest` 正常地选了它。修法是先放一个短请求再进循环——**测试的前置状态没搭好，和策略有问题长得一样**。
2. 最后那条断言 `long.out == nil` 是**恒真的**：序列从未被推进时 `out` 本来就是 nil，跟有没有被 admit 无关。删掉了它，改为在注释里写明循环里的断言已经覆盖。

判别力验证：把 `shortest` 的比较分支退化 → 立刻报 `round 0 served the long sequence`。

`internal/engine` 测试行 6651 → 6708，比例 3.12 → 3.15，合计 78353。

### 两条 503 路径的 `Retry-After`，一条守了值、一条只守了存在，2026-11-29

服务端有两处 503 会带 `Retry-After: 1`：队列满（`server.go:1645`）和池耗尽（`server.go:1773`）。文档对两条都要求「`503` + `Retry-After`，back off and retry」。

守卫状态不对称：

| 路径   | 原来的断言                                                  |
| ------ | ----------------------------------------------------------- |
| 队列满 | `resp.Header.Get("Retry-After") == ""` 就算错——**只查存在** |
| 池耗尽 | 根本不看这个头，只收集状态码与消息                          |

补上两边之后：

- 队列满那条改成断言值为 `"1"`；
- 池耗尽那条把 `Retry-After` 一起收进 channel，每个 503 都要是 `"1"`。

**为什么值也值得守**：客户端照这个头退避。`0` 会引发立即重试的风暴，`60` 会让毫秒级就能排空的队列看起来像故障，而「有某个 Retry-After」这条断言对两者都通过。

两处分别注入验证（把第一处改成 `"5"`、再把第二处改成 `"5"`），各自只有对应的那条测试红：

```text
站点 1 → --- FAIL: TestQueueFullReturns503
站点 2 → a pool refusal answered with Retry-After ["5" ×12] on 12 of the 503s, want "1"
```

**一次注入只能证明一个站点。** 这条教训在 `AGENTS.md` 里记过（`str.replace` 不加限定会打到第一个），这次两处文本完全相同（都是 `w.Header().Set("Retry-After", "1")`），所以必须改完第一处、恢复、再改第二处，否则第二次注会静默地又打到同一个位置。

`internal/server` 测试行 15138 → 15157，比例 2.68 → 2.69，合计 78372。

### `configuration.md` 有 31 段「measured」，但没有一段声明它们是快照，2026-11-29

`AGENTS.md` 的规矩是：稳定事实要有守卫，**快照不设守卫但要写明它是快照、以及复算命令**。`docs/configuration.md` 里有 31 段以「measured」开头的结论——延迟、tok/s、常驻内存——**一段都没写自己是快照**，开篇也没有总声明。读者无从判断「3.62 秒」是门槛还是某一次的量。

在开篇补一段声明，说清三件事：

1. 标了「measured」的数是快照，不是门槛；
2. **为什么不给它们设守卫**——延迟一变，守卫会在无关提交上变红，然后被习惯性跳过；
3. 怎么复算——按段落里点名的命令跑，带时长的那些同时点名了 flag 组合。

修完 configuration.md 之后把守卫改成**扫所有文档**，因为它一跑就报了另外四份：

```text
docs/usage.md                38 处 measured
docs/models.md               32
docs/architecture-review.md  16
docs/performance.md          15
docs/cli.md                   8
```

五份都补了同一段声明（英文四份、审计页用中文）。`TestDocsWithMeasuredFiguresDeclareThemSnapshots` 由**文档本身驱动**而不是一张写死的清单——后者正是会过期的东西。每个 `measured` 出现超过 5 次的 Markdown 都必须带那段声明，所以一份新的满是测量的页面只会在本次测试之前缺声明。

三种措辞分别接受中英两种写法（`are snapshots, not thresholds` / `都是快照，不是门槛` 等），因为审计页是中文而面向读者的四份是英文。

**不守的那部分，理由写进注释**：逐段判断「上下文够不够」需要一条会过期的排除名单——`measured below` 这种指代句会被规则误判。这与 `testnames_test.go` 记下的取舍是同一条。

写这条时踩了一个「守卫看起来通过、实际没检查」的例子：第一版只 `strings.Contains(preamble, "reproduce")`，而全文有 **5 处** `reproduce`——把宣言里那句替换掉，测试照样绿。改成匹配 `To reproduce` 这个句首形式才抓住。**同一个词在别处出现，`Contains` 就变成了空操作**，这和 `AGENTS.md` 那条「pattern 落空时静默」是同一个形状。

五份文档各注入一次，全部 RED（英文四份改 `are snapshots, not thresholds`，中文那份改「都是快照，不是门槛」）。

`internal/arch` 测试行 6064 → 6128，比例 433.14 → 437.71，合计 78436。

### `architecture.md` 的两个「故意不画」，没人查，2026-11-29

`docs/architecture.md` 开篇一张图，然后点名两个**故意不存在**的组件：

> - **No `Backend` abstraction.** …
> - **No `KVCacheManager` interface and no radix tree.** …

这两句是**否定性断言**，比肯定性的更容易烂：加一个 `Backend` 接口是个看起来很正常的重构，而文档会继续断言它不存在。此前没有任何测试读过这两句。

`TestArchitectureDocAbsencesAreStillAbsent` 守的不是措辞而是**缺席本身**：

| 断言                | 检查                                                                             |
| ------------------- | -------------------------------------------------------------------------------- |
| 无 `Backend`        | 全仓非测试 Go 文件里没有 `^type Backend`                                         |
| 无 `KVCacheManager` | 同上                                                                             |
| 无 radix tree       | 没有 `^type \w*Radix\w*`——匹配名字而不是精确名，因为「有 RadixNode」同样证伪那句 |

扫的是**源码文本而非编译产物**：注入一个 `type Backend interface{...}` 到包顶部（包本身因此编译不过），守卫照样报红并指出是哪个文件。这一点值得记——`AGENTS.md` 强调「注入之后先 go build 再跑测试」，因为有些守卫跑的是二进制；**这条不是**，它读文件，所以编译失败不影响它的判断。

两条注入都 RED，分别报 `a Backend type is declared in internal/engine/policy.go` 与 `internal/engine/policy.go declares one`。

`internal/arch` 测试行 6128 → 6217，比例 437.71 → 444.07，合计 78525。

### AGENTS.md 的「另外十七个是辅助配方」，没人算过，2026-11-29

`AGENTS.md` 的入口一节说：

> 上面是门槛和发布入口。**另外十七个**是辅助配方，不进门槛，但会用得上。另有 `default`，不带配方时等价于 `just check`。

`just --summary` 给出 **31** 个配方；前面那段点名了 **13** 个门槛/发布配方；31 − 13 − 1（`default`）= **17**。今天是对的。

但没人算过它，而这份文档在同类数字上已经过期两次（`longfuncs_test.go` 的开头就记着一次「说十七、脚本打出来是别的数」）。所以给它加守卫。

那条被删掉的「配方计数」守卫的做法值得说明：**门槛清单从文档里读，不写进测试**。「哪些算门槛」是判断，该留在散文里；把清单抄进测试会让两边由构造而一致，于是加一个配方时两边一起变、守卫什么都不说。

三条判据：

1. 从 `just --summary` 数出总数（少于 20 个就 Fatal——格式变了要说出来）；
2. 从前言里抓 `just <name>`，得到门槛集合（少于 8 个就 Fatal）；
3. 辅助 = 总数 − 门槛 − `default`，与「另外（中文数字）个是辅助配方」比。

两条注入 RED：

```text
文档改十八个   → RED
justfile 加一个 probe-recipe → AGENTS.md says 17 auxiliary recipes (十七); the justfile has 18: 32 total minus 13 gates minus default
```

第二条同时验证了判据的分解是自洽的——报错里把 32、13、default 三个数都写出来，读者不用重算。

`internal/arch` 测试行 6217 → 6288，比例 444.07 → 449.14，合计 78596，总比例 2.55 → 2.56。

### AGENTS.md 里的 CLI 体量，四个数靠手算且自己承认没守卫，2026-11-29

依赖一节用 CLI 的体量论证「不引入命令树框架」：

> **8** 个命令……**4096** 行非测试代码的 CLI 不需要命令树框架；`serve` 的 13 个 flag 是单命令最多的一处。

后面那串历史记录里明写着「**这两个数都没有守卫**，靠人复算」。本轮实测四者全对：

| 数                                | 文档 | 实测                              |
| --------------------------------- | ---- | --------------------------------- |
| 命令数                            | 8    | 8（`orbix help` 的 Commands 块）  |
| CLI 行数（不含 `cgo_enabled.go`） | 4096 | 4096                              |
| CLI 非测试文件数                  | 14   | 14（排除 `cgo_enabled.go` 是 13） |
| `serve` 的 flag 数                | 13   | 13                                |

**前三格里两格已经有守卫**（命令数由 `TestHelpTextListsEveryDispatchedCommand`、flag 数由 `flagdocs_test.go`），所以新守卫只查行数与文件数——再查一遍只会让三处由构造而一致。

`TestAgentsDocCLISizeFiguresMatchTheTree` 直接扫 `cmd/orbix/*.go` 并 `strings.Count(src, "\n")` 数行。用 `wc -l` 的口径（数换行）而不是 `len(split)`，这样读者手工复算得到同一个数。

三条注入 RED，第三条最值得看——**真的往 `cmd/orbix` 加一个文件**：

```text
AGENTS.md says the CLI is 4096 lines without cgo_enabled.go; the tree has 4099
AGENTS.md says cmd/orbix has 14 non-test files; the tree has 15
```

两条消息同时报出，说明这两个数虽然共用一个扫描，判断是独立的。

写这条时踩了两个小错，都是 Go 与 Python 的转义差异：`strings.Count(src, "\n")` 经 Python heredoc 变成了真实换行（Go 报 `string literal not terminated`）；`strconv.Atoi` 返回的是 `error` 不是 `bool`（报 `operator ! not defined on ok`）。两处都是构建期失败，不是守卫语义问题。

`internal/arch` 测试行 6288 → 6364，比例 449.14 → 454.57，合计 78672。

### `go-version` 的**数量**没人守，只有每个值被守，2026-11-29

`TestEveryGoVersionDeclarationAgreesWithGoMod` 检查每个 `go-version: "1.27"` 的值不低于 `go.mod`，但它不数**有几个**。所以「`ci.yml` 十个 job 各一个 `go-version`，`release.yml` 两个」这句话没有守卫：新增一个 job 却漏写 pin 时，剩下十个值全对，那句话静默过期。

补上计数，**数字从审计页读**——那句话是读者能核对的原文，在测试里再抄一份就成了第三处会过期的地方。

count 检查直接抓出一个真问题：

```text
ci.yml declares 11 Go versions; the document says 10.
```

查下去发现是**我的新代码**把 `ci.yml` 里 docker job 的一条注释当成了声明：

```yaml
# whether the image builds at all: `FROM golang:1.27` names a tag, and a tag either resolves on
```

那行是解释用的散文，不是构建指令。修法不是加注释剥除器，而是**只在 `Dockerfile` 里查 `FROM golang:` 形式**——那里它总在行首。两处限定都必要：不加文件名限定，`ci.yml` 的注释会被算成第十一个；不加行首限定，任何引用了这句的注释都会被算上。

## 一个字符类少了一个字

`release.yml` 那半边一直报「states no pin count」，而文档里明明写着「`release.yml` 两个」。原因是字符类 `[一二三四五六七八九十]` **不含「两」**——口语里说「两个」，表格里写「二」。补进字符类，并在 `chineseNumerals` 里补 `"两": 2`。

这条值得记：**中文数字的字符类不能只照数字表抄**，「两」和「二」是同一个数的两种写法，而「十」开头的表根本没列个位数。

三条注入 RED：文档改「九个」、删掉一个 job 的 `go-version` 行（报 `declares 9 Go versions; the document says 10`）、以及上面那条注释误报（修之前）。

`internal/arch` 测试行 6364 → 6430，比例 454.57 → 459.29，合计 78738。

### 模板资产的字节精确性，靠两个配置文件维持，两个都没守卫，2026-11-29

`internal/chat/testdata/*.jinja` 是 checkpoint 里 `tokenizer.chat_template` 的**逐字节副本**。`real_templates_test.go` 的注释写明靠两处维持：

> `.gitattributes` marks them `-text` so a checkout does not rewrite line endings, and `.pre-commit-config.yaml` excludes them from end-of-file-fixer, trailing-whitespace and mixed-line-ending. Both were needed: restoring the gemma 2 asset to the checkpoint's 591 bytes and running `just hooks` rewrote it to 592.

**两个配置文件都没有守卫。**

`TestTemplateAssetsAreExact` 用 SHA-256 兜底，所以文件被改坏**最终**会被发现——但报的是「资产不对」，修的人会去更新哈希，而真正该做的是把排除项恢复回来。两者报错的样子差得很远，而测试跑的时候根本不执行钩子：实测去掉 `end-of-file-fixer` 的排除项，整套测试全绿。

`TestTemplateAssetsAreExcludedFromEveryWhitespaceHook` 查三件事：

1. `.gitattributes` 里 `internal/chat/testdata/*.jinja -text` 还在；
2. 三个空白钩子（`end-of-file-fixer`、`trailing-whitespace`、`mixed-line-ending`）的 `exclude` 里都有这个路径；
3. `rumdl` 与 `rumdl-fmt` 两个钩子还在。

第 3 条是从注释里读出来的**依赖关系**：`trailing-whitespace` 的排除项顺带覆盖了所有 `.md`，而注释明说「Excluding every .md here does not leave Markdown unchecked; the rumdl hook below covers it」。所以 rumdl 被删掉时，那个排除项就从「有替代」变成「有缺口」——两条事实分别在两个文件里，任一条单独看都合理。

三条注入 RED：改 `-text`、删 `end-of-file-fixer` 的排除项（报 `exclude: ""`）、把 `rumdl` 改名（报「那个排除项靠 rumdl 覆盖」）。

`internal/arch` 测试行 6430 → 6533，比例 459.29 → 466.64，合计 78841。

### 容器镜像的四条性质，文档都写着，文件都没人读，2026-11-29

`docs/usage.md` 的 docker 一节有四处读者依赖的断言：

1. `.dockerignore` 排除 `.git`——这是 `-buildvcs=false` 的前提；
2. 构建真的传了 `-buildvcs=false`；
3. CA bundle 被复制进镜像（`scratch` 没有证书库，OTLP over HTTP 要 TLS）；
4. **`HEALTHCHECK` 探测的端口与 `serve` 默认监听端口相同**，而文档自己强调这两个是独立事实：「Changing the server's port therefore means changing the probe's, or the container reports unhealthy while serving correctly」。

第 4 条是这里唯一值得写成规则的一条：两个常量在两个文件里，各自都对，失败只在运行中的容器里出现。

`TestDockerfileKeepsTheFourPropertiesUsageDocStates` 四条都查，第 4 条从 `serve.go` 的 `fs.String("addr", ":8080", …)` 读出端口再比。

## 一条注入暴露了判据太松

第一版第 2 条用的是 `strings.Contains(df, "-buildvcs=false")`。注入把**参数**改成 `-buildvcs=auto`，测试**照样绿**——因为 Dockerfile 上方有一段注释也在解释这个 flag：

```dockerfile
# -buildvcs=false because .dockerignore excludes .git: without it the go command fails with
```

`Contains` 撞上了注释。改成行首锚定的参数形态 `^\s+-buildvcs=false\s*\\?\s*$`，再注入就红了。

**这与前面记录过的「同一个词在别处出现时 `Contains` 变成空操作」是同一类**，只是这次的「别处」是同一文件里的注释——比跨文档的那种更难发现，因为 `grep` 起来就在眼前。

修正则时又踩了一次：`-buildvcs=false\\?\s*$` 里的 `\\?` 只允许**紧邻**一个反斜杠，而实际行是 `-buildvcs=false \`（等号后先有空格），所以匹配不上。改成 `-buildvcs=false\s*\\?\s*$`。

四条注入 RED：`.git/` 删除、`-buildvcs=false` 参数改名、CA bundle 的 `COPY` 删除、探测端口改成 9090（报 `probes port 9090 and serve listens on 8080`）。

`internal/arch` 测试行 6533 → 6617，比例 466.64 → 472.64，合计 78925，总比例 2.56 → 2.57。

### README 说的三个容器 tag，第三个在 release.yml 里找不到，2026-11-29

README 的容器一节：

> Tags are `0.3.0`, `0.3` and `latest`; `linux/amd64` and `linux/arm64` are both in the manifest.

`release.yml` 的 tags 配置只有两行：

```yaml
type=semver,pattern={{version}}
type=semver,pattern={{major}}.{{minor}}
```

**第三个 `latest` 不是这两行产生的。** 扫一遍 `release.yml` 的人会得出「README 写错了」的结论。

它是 `docker/metadata-action` 对 semver 模式的默认行为。查了上游文档（`v5` 那个 pin 对应的 README）确认：

```text
| push tag | refs/tags/v1.2.3        | 1.2.3, 1.2, latest |
| push tag | refs/tags/v2.0.8-beta.67 | 2.0.8-beta.67      |
```

仓库里 `release.yml` 自己的注释也写着这件事，但它只是注释。

补上守卫，把 README 的三个 tag 与配置的两条 pattern 绑起来：

- `release.yml` 里必须有 `docker/metadata-action@v5`（那条默认行为的出处，换大版本要重查）；
- 两条 semver pattern 都在；
- **没有裸 `{{major}}` pattern**——注释解释了为什么：`0.y.z` 可能非兼容变更，打 `0` 标签会承诺更多；
- README 的三个 tag 都要在，且恰好三个；
- `platforms:` 恰好两个，且是 amd64 与 arm64。

写的时候两个解析问题：最先用「按逗号切」，而句子是「`0.3.0`, `0.3` and `latest`」，最后一段带着「and」粘在一起；改成按反引号取 span，句子改措辞也不会坏。

三条注入 RED：README 去掉 `0.3`、`platforms` 改成单个、`release.yml` 删掉 `{{major}}.{{minor}}` 那行（报「so the tags README lists cannot all exist」）。

`internal/arch` 测试行 6617 → 6724，比例 472.64 → 480.29，合计 79032。

### `--shutdown-grace 0` 是文档推荐的配置，但没有测试说它被接受，2026-11-29

`docs/usage.md` 给出两个方向明确的选择：

```bash
# A service whose clients retry: restart fast and let them.
orbix serve --model ./model.gguf --shutdown-grace 0

# A batch service that would rather finish the reply than restart promptly.
orbix serve --model ./model.gguf --shutdown-grace 60s
```

`validateServeFlags` 有八条例外的表驱动测试，其中一条是「negative `--shutdown-grace`」，断言消息里含 `"must not be negative"` 和 `"0 means do not wait"`。

**但没有任何测试断言 `shutdownGrace = 0` 被接受。** 断言的只是那句拒绝消息里**出现了「0」这个字**——这与「零是合法的」是两件事。

补一个子测试。注入 `v.shutdownGrace <= 0` 之后测试确实会红，但**红在基线检查上**：

```text
serve_test.go:1206: the baseline is rejected, so every case below would be measuring it
```

因为基线本来就把 `shutdownGrace` 留成零值，把边界改成 `<= 0` 会直接打掉基线。这说明零值**间接**被覆盖了，新子测试在这一点上重复。

仍然保留它，并在注释里写明这层关系：基线失败的消息说的是「测试自己的前置状态坏了」，而不是「文档里那条配置被拒了」。两者都红，但读者看到的是不同的话。

顺带记一个自己的搜索错误：一开始用 `grep "must not be negative" --include=*_test.go` 找负值检查的测试，没找到 `--shutdown-grace` 的，据此准备补一条——实际它就在 `serve_test.go:1227`，只是那条 case 的 `want` 里写的是 flag 名而不是完整消息的前缀。**按错误消息搜索会漏掉任何测试，只要它断言的是消息的另一部分。**

`cmd/orbix` 测试行 9549 → 9567，合计 79050。

### 默认值是 0 的那几个 flag，文档说的「0 就是默认」没人查，2026-11-29

`flagdefaults_test.go` 已有的守卫覆盖五个**有具体数值**的默认值（`5s`、`:8080`、`8`、`3s`、`fifo`）。采样表的四行不在其中，因为它们的默认值都是 `0`：

| flag        | 文档怎么说                             |
| ----------- | -------------------------------------- |
| `--temp`    | `0 means greedy, which is the default` |
| `--top-k`   | `0 disables it`（默认 40）             |
| `--top-p`   | `0 disables it`（默认 1）              |
| `--workers` | `0 means one per available CPU`        |

默认值是 0 时，「值为 0」和「没设」在比较里长得一样，所以数值守卫在这里没有着力点。要守的是另一半：**文档说零就是默认值**，而代码里注册的确实是 0。

`TestConfigurationStatesWhichZeroValuesAreMeaningful` 分两类查：`--temp` 与 `--workers` 说「0 是默认」，去源码里读注册值；`--top-k` 与 `--top-p` 说「0 关掉它」，只查那半句还在（它们的默认非零，是另一个故事）。

## 一个工具的行为让判据失效

第一版用已有的 `helpDefault` 去读默认值，两处都返回 `""`——**Go 的 flag 包只在默认值非零时打印 `(default ...)`**，而这里要查的恰好全是零默认值。

所以 `helpDefault` 在这个问题上**结构性地无法回答**，不是「返回了假值」。改成从源码读注册语句（`fs.Float64Var(&s.temp, "temp", 0, ...)` 的第三个参数），并把这条不对称写进注释——下一个想用帮助文本查零默认值的人会撞同一堵墙。

两条注入 RED：把 `--temp` 的注册值改成 `0.8`（报 `registered with a default of "0.8"`）、把文档的「which is the default」改掉。

`internal/arch` 测试行 6724 → 6835，比例 480.29 → 488.21，合计 79161。

### 测试注释里「counted from the two tables」的三个数，没人算过，2026-11-29

`quant/loader_test.go` 的 `TestSizedButUndecodableTypeIsNamed` 有一段注释为它自己选的例子辩护：

> A type this package can size but has no codec for -- IQ1_S, Q8_K, MXFP4 and **seventeen** others ...
>
> Seventeen rather than a round number: gguf names **34** types and this package decodes **14**, counted from the two tables rather than estimated.

三个数，`just check-guard` 改任一个都不会让测试失败。**注释里写了「counted from the two tables」也还是注释。**

实测三者都对：`internal/gguf/types.go` 有 34 个 `QuantType` 常量，`internal/quant/dequant.go` 的 `codecs` map 有 14 项。

`TestLoaderTestCommentCountsTheTwoTypeTables` 从两张表复算。

## 三次失败，每次的「错」都不一样

**第一次**：`quantAtoi` 只能读数字，而注释写的是英文单词 `seventeen`，那条分支被静默跳过——注入 `eighteen` 报 GREEN。加了 `quantNumberWord`。

**第二次**：正则 `MXFP4 and (\w+) others` 匹配不到，因为注释在「seventeen」处**换行**了，下一行是 `// others -- passes that check...`。加 `(?s)` 不够，因为跨过的是 `//` 而不是空白；改成 `\s*(?://\s*)?others`。

**第三次最有意思**：守卫报

```text
the comment says "and seventeen others"; 34 named minus 14 decoded is 20
```

**文档是对的，是我的算术错了。** 那句先点名了三个类型（`IQ1_S, Q8_K, MXFP4`），再数「and seventeen others」，所以 17 = 34 − 14 − 3。我按 `named − decoded` 算，得到 20，把一句正确的注释报成错的。

这与本会话反复记的「先怀疑检查工具本身」是同一条，只是这次怀疑的对象是我刚写的守卫而不是别人的工具。

三条注入最终都 RED。

`internal/quant` 测试行 4514 → 4632，比例 4.56 → 4.68，合计 79279，总比例 2.57 → 2.58。

### bench 示例表的场景名与顺序，没人查，2026-11-29

`docs/cli.md` 的 bench 一节贴了一段真实输出：

```text
SCENARIO         TOKENS  ELAPSED  TOK/S  FIRST  NOTE
single stream    8       78ms     102.3  41ms   baseline: one request, contiguous cache
batch x4         32      266ms    ...
```

**时序是快照**（页面明写了来源与日期），但**第一列不是**：`bench_suite.go` 跑一份固定顺序的场景清单，读者拿自己的运行结果按名字与位置对行。改一个场景名、换一个次序，这张表就在描述一个不再存在的套件。

`TestCLIDocBenchExampleNamesEveryScenarioInOrder` 只比名字与次序，不比任何耗时——这正是本仓对「测得的数字」与「固定结构」的分界。

三条注入：

```text
文档改 policy fifo → policy lifo   → RED
代码改 policy fifo → policy lifo   → RED，报 row 8
文档把两行对调                    → RED，报 row 7 与 row 8 两处
```

第三条是关键：对调后**名字集合完全相同**，只有按位置比较才抓得住。这也是为什么守卫比的是有序切片而不是集合。

顺带一个判据边界：把 `single stream 8` 改成 `9` 不报红，因为守卫不看数字。这是设计，不是遗漏——如果哪天要守 `TOKENS` 那一列，它同样是套件的固定属性（每个场景的请求数 × `max-tokens`），可以另加，但 `ELAPSED`/`TOK/S` 永远不该守。

`internal/arch` 测试行 6835 → 6895，比例 488.21 → 492.50，合计 79339。

### `Event.FinishReason` 的注释写着三种原因，实际有五种，2026-11-29

`internal/engine/engine.go` 的字段注释：

```go
// FinishReason says why generation stopped: "length", "stop", or "error".
FinishReason string
```

实际有 **5** 种：`stop`、`length`、`cancel`、`abandoned`、`error`。`cancel` 和 `abandoned` 是后来加的，注释没跟着改。

**`docs/cli.md` 那边是对的**（第 243 行列全了五个），而且它把这件事当成一个卖点：「the two cannot drift: `stop`, `length`, `cancel`, `abandoned` and `error`」——说的是指标标签与 HTTP `finish_reason` 字段来自同一个 `FinishReason.String`，因此不会分叉。

所以是**同一份事实写了三处**（`stats.go` 的 `String()` 实现、`engine.go` 的字段注释、`cli.md` 的句子），只有中间那处烂了。

`TestCLIDocNamesEveryFinishedReason` 以 `stats.go` 里 `FinishReason.String()` 的 `case` 为源，比对另外两处。两处分别注入 RED：

```text
文档改成三种   → RED
注释改成三种   → Event.FinishReason's comment names 3 reasons ([stop length error]); the engine has 5
```

守卫里有个小细节：`cli.md` 用反引号包名字，Go 注释用双引号，所以 `reasonQuoted` 两种都认 `[`"]([a-z]+)[`"]`。不加这一条时注释侧一直报「names 0 reasons」——**守卫读不到，而不是文档错了**。

顺带：修注释把 `internal/engine` 的代码行从 2132 推到 2135（注释写成三行），比例随之从 3.15 变成 3.14，观察 2 也要改。三处数字都是守卫在起作用。

`internal/engine` 代码行 2132 → 2135，`internal/quant` 测试行 4632 → 4715，比例 4.68 → 4.76，合计 30748 / 79422。

### AGENTS.md 里「这两个数都没有守卫」这句，自己过期了，2026-11-29

上一轮我给 `AGENTS.md` 的 CLI 体量数字加了守卫（`TestAgentsDocCLISizeFiguresMatchTheTree`）。**同一段文字里还留着两句关于「有没有守卫」的陈述**：

> 这两个数都没有守卫，靠人复算，所以复算日期写在这里。
> ……正文那个有守卫，这一句没有。）

守卫加上之后这两句就假了，而它们是**关于守卫本身的陈述**——比数字更隐蔽，因为读者没法靠看数字发现它在骗人。

改成「这两个数当时没有守卫」（历史事实）与「两句现在都有守卫」（当前事实）。

## 这类句子最容易烂

`AGENTS.md` 里有多处这种形状：某个数「有守卫」「没有守卫」「曾经没有」。它们的真假取决于**测试是否存在**，而写这句话的人和加守卫的人通常是两次不同的编辑。

其中可机械判定的部分曾由一条守卫负责：**AGENTS.md 里每一个用反引号写出的 `Test*` 名字，都必须真的有一个 `_test.go` 定义它**。`TestDocsCiteRealTestNames` 早已对审计页做了这件事，AGENTS.md 不在它的范围内。2026-11-30 精简之后 AGENTS.md 不再引用任何测试名，这条守卫失去了对象，因此删除。

注入把 `TestArchitectureReviewStatesTheSameGateCount` 改成不存在的名字 → RED。

**明确不守的那半**：「没有守卫」这种不带测试名的陈述无法机械验证——「某个测试不存在」需要一个「该找哪些测试」的名单，而那份名单本身就会过期。这一条写进了守卫注释。

## 一次差点写出坏守卫的经历

本轮先怀疑 `renderChatTurns` 的注释「the HTTP server and the REPL cannot drift apart」是个缺口，读了代码才发现 `RenderWith` 就是 `RenderConversation(turns, nil, vars)`，两端本来就走同一个函数——**等价性由构造保证**。写测试只会重复既有事实。

判据记在这里：一条「这里没有测试」的结论，先确认那个性质**是否可能被破坏**。由构造保证的同一性不需要守卫，需要守卫的是两处独立维护的副本。

`internal/arch` 测试行 6895 → 6960，比例 492.50 → 497.14，合计 30748 / 79487。

### 「新增包必须写 doc.go」这条规矩，没有测试，2026-11-29

`AGENTS.md` 的分层一节：

> README 承诺每层都有 `doc.go` 解释概念和设计取舍。**新增包时必须写 `doc.go`**，讲清“这一层在推理里负责什么”，而不是复述代码。

现状：12 个 internal 包全都有 `doc.go`。**但没有测试在查这件事**——删掉 `internal/otel/doc.go`，整套测试全绿，一个新包不写 doc.go 也会一直这样。

`layers_test.go` 的层表守卫抓的是「新包没登记进 `layer` 表」，那是更要紧的一类。这里补的是另一半：**包登记了，但什么都没说明**。

`TestEveryInternalPackageHasADocGo` 查两级：

1. 有 Go 文件的目录必须有 `doc.go`；
2. 那个文件的 `package` 子句上方必须有注释——**裸的 `package f16` 满足文件名，完全不满足要求**。

两条注入 RED：

```text
删掉 internal/otel/doc.go  → internal/otel has Go files and no doc.go
f16/doc.go 只留 package 行 → internal/f16/doc.go has no package comment
```

第 2 条是这条守卫的关键。只查文件存在的话，「有 doc.go」会退化成「有这个文件名」，而这正是最容易伪造的那半。

顺带记一次操作失误：第一次用 `cat >> file <<'EOF' || cat >> other <<'EOF'` 的写法想加后备路径，heredoc 嵌套把花括号吞了，在一个多余的 api_test.go 里写了一半内容就中断，而目标文件没改。用 `git status --short` 看到多出的未跟踪文件，删掉重来。**heredoc 里再套 heredoc 不是后备语法**，出问题时应先看工作区状态再判断代码有没有被改。

`internal/arch` 测试行 6960 → 7016，比例 497.14 → 501.14，合计 30748 / 79543。

### 「go.mod 没有 require 行」是整个依赖一节的前提，没有守卫，2026-11-29

`AGENTS.md` 的依赖表开头：

> 外部依赖可用，逐个判断，不是禁令。`go.mod` 目前没有 require 行，这是结论不是前提：每一处被考虑过的依赖都记录在下面的表里，包括没被采用的。

下面八行全是「不采用」，每一条的理由都是「标准库覆盖了」「规模不匹配」。**这些论证都建立在「当前一个依赖都没有」之上。** 如果哪天出现一行 `require`，那张表里每一条都得重读——而没有东西会提醒。

`TestGoModStaysDependencyFree` 查两个信号：

1. `go.mod` 里没有 `require` 行；
2. 没有 `go.sum` 文件。

第 2 条是必要的冗余：`go.sum` 是工具链一联网就会创建的，所以它出现就说明某个模块被下载过，即使 `go.mod` 被人手工改回去了。

两条注入 RED：

```text
追加 require github.com/spf13/cobra v1.8.0  → has a require line ("require ...")
touch go.sum                              → a go.sum exists
```

报错都指向「重读那张表」而不是「删掉这行」。这条守卫拦的不是错误，是**一个需要重新做判断的时刻**。

`internal/arch` 测试行 7016 → 7049，比例 501.14 → 503.50，合计 79576。

### `-tags race` 与 `raceBuild` 之间没有绑定，2026-11-29

`internal/chat` 有一对文件：

```go
// race_enabled_test.go:  //go:build race      → const raceBuild = true
// race_disabled_test.go: //go:build !race     → const raceBuild = false
```

原因写在注释里：**go 工具不会给 `-race` 自动设 build tag**，而这条时间断言必须知道自己在不在被插桩的二进制里（CI 实测 76ms 对 60ms 预算失败，同一段代码未插桩时 9-12ms）。

`justfile` 的 `test-race` 配方传 `-race -tags race`，两者配合才生效。**但没有任何东西把这两处绑起来**：删掉 `-tags race`，`raceBuild` 在 `-race` 构建里也是 `false`，那条预算就回来了，而所有测试照常绿——常量注释里描述的东西已经不成立了。

`TestRaceRecipePassesTheTagTheSourcesRead` 查三件事：

1. `test-race` 配方里有 `-race` 且紧跟 `-tags race`；
2. `race_enabled_test.go` 带 `//go:build race`；
3. `race_disabled_test.go` 带 `//go:build !race`——**两个条件必须互补**，否则常量在其中一种构建下未定义。

两条注入 RED：删掉 `-tags race`、把 `!race` 写成 `!racex`。

## 本轮先排除的几处

按「先查有没有」的顺序排除的，都没写测试：

- `go.mod` 零依赖——上一轮已加守卫；
- CLI 退出码：`report()` 已有完整测试（`flag.ErrHelp` → 0，普通错误 → 1），`main` 只有一行 `os.Exit(report(...))`；
- `internal/arch/doc.go` 只有 14 行，但写得完整，短不等于差；
- 两处绝对时长上限（10s 对历史 19s、2s 对 17s）没查 `raceBuild`，是**回归上限**而非性能断言，余量 2-8 倍，实测 `-race` 下通过。

`internal/arch` 测试行 7049 → 7123，比例 503.50 → 508.79，合计 79650。

### 「没有 merges 的文件会 tokenize 出不同结果」这句，没有测试，2026-11-29

`internal/tokenize/doc.go` 有一段解释一种真实状态：

> `scripts/hf_to_gguf.py` produces exactly such a file, because it exists to cross-check forward passes over known token ids rather than to be served. The cost is that a file like that **tokenizes text differently from the model it was converted from**, and nothing reports it: `tokenize.New` cannot fail on it...

三个主张：能加载（不报错）、能 round-trip、**结果与有 merges 时不同**。前两个已有测试（`TestNoMergeListFallsBackToScores`），第三个没有——而第三个才是读者需要据此行动的那一条。

`TestNoMergeListTokenizesDifferentlyFromAMergeList` 用同一个词表造两个 tokenizer，只有 merges 有无之别，断言 `Encode` 结果不同，再各自 round-trip（证明差异是**分段不同**而不是某一条路坏了）。

## 两次才选对被测串

第一版用 `"abcd"`，测试报「两条路径都编码成 `[12]`」。原因是 `abcd` 本身就在词表里，两条路径都直接命中，没有任何分歧。

换成 `"bcd"`——它在词表里，但**没有任何单字符 piece 能拼出它**，所以只有走 merge 表才能一步到达。这才是有差异的串。

## 注入也要打到对的分支

第一次注入把 `rank, ok := t.merges[key]` 后面加 `ok = false`，测试**仍然通过**。因为那个 `ok` 只影响当前这一对，外层还有 `if t.merges != nil` 决定走哪条路。

改成 `if false && t.merges != nil` 才真正让有 merges 的 tokenizer 走分数路径，测试立刻红：`both paths encoded "bcd" as [11]`。

**这是「注入必须打到目标」的又一个形态**：改动落在同一个函数里、看着相关，但不是决定分支的那一行。

`internal/tokenize` 测试行 7366 → 7415，比例 1.50 → 1.51（观察 2 跟着改），合计 79699。

### `.golangci.yml` 的注释引用了层表里的两个数字，没人查，2026-11-29

lint 配置的 depguard 一节写着：

> chat and otel do already sit in `layers_test.go`'s table (**chat at 6, otel at 0**), so an upward import into either is caught there. depguard adds the same-level case that table cannot express.

这是**写在 YAML 注释里的跨文件引用**。重排层号之后，注释会继续断言一个它已经不再描述的文件的形状——而**没有测试读 YAML 注释**。

`TestLintConfigCommentsCiteTheRealLayerNumbers` 解析 `(name at N)` 形式的引用，与 `layers_test.go` 里 `"name": N,` 的条目比对。两个方向都注入：

```text
配置改 chat at 7   → .golangci.yml says chat sits at layer 7; layers_test.go puts it at 6
层表改 chat 为 9   → .golangci.yml says chat sits at layer 6; layers_test.go puts it at 9
```

两边都要改才一致，所以两边都要能单独报错。只查一侧的话，另一侧自由漂移。

## 为什么这条值得守

这份配置的注释密度很高，而且每条都带复算日期，说明写的时候是认真的。**认真的注释和过期的事实可以共存**——注释里的数字不会因为写得仔细就自动更新。

仓里其他跨文件引用（`docs/` 引用测试名、路径、符号）都有守卫，YAML 注释一直是空白区。这一条补上之后，配置里其余带数字的注释也值得按同样的方式处理，但本轮只做了这一处：**先确认一个可行，再推广**比一次改五处安全。

`internal/arch` 测试行 7123 → 7186，比例 508.79 → 513.29，合计 79762。

### 「删光排除项后 15 issues，其中 14 个 errcheck」——这个数可以复算，之前没人复算，2026-11-29

`.golangci.yml` 的 errcheck 段末尾：

> Measured 2026-11-29 by deleting every exclusion in this block -- **15 issues, 14 of them errcheck**.

三个数。实测（把 `rules` 块清空后跑 v2 的 golangci-lint）**完全一致**：15 总数，errcheck 14，staticcheck 1。

`TestLintConfigExclusionCountIsReproducible` 重跑那次测量：复制配置、把 `rules` 清空、跑 lint、比对两个数。**这是本仓第一条真的要跑工具的守卫**（其余都是读文件），所以带 `testing.Short()` 跳过，耗时约 2.2 秒。

## 一个环境陷阱，与 justfile 里记录的是同一个

`PATH` 上第一个 `golangci-lint` 是 **v1.64.8**，而 `.golangci.yml` 是 v2 配置，v1 会报「please use golangci-lint v2」然后什么都不查。直接 `exec.Command("golangci-lint", ...)` 拿到的是这句错误，而不是 issue 数。

守卫改成和 `justfile` 的 lint 配方同一策略：`type -ap golangci-lint` 列全部候选，取第一个报 major 2 的。**这不是新发现，是把配方里已有的知识搬进测试**——配方注释里连「实测 v1.64.8 第一、v2.15.0 第三」都写着。

第一次写的时候匹配 `"version v2."`，而 v2.15.0 输出的是 `version 2.15.0`（无 `v` 前缀），于是所有候选都被判成 v1，守卫 Skip 了。**Skip 而不是 Fail 是对的**（缺工具链不是注释错了），但它看起来和「守卫通过」一模一样，所以注释里写清了 Skip 的条件。

## 两个守卫的分工，用注入验证过

```text
改注释为 16 issues      → RED
改注释为 12 errcheck    → RED
删掉一个排除项（3 条改 2 条）→ 本守卫绿 —— 这是对的
```

第三条看起来像漏，其实不是：注释记录的是「删掉**所有**排除项」之后的数，删掉一条不改变那个总数。而「排除项被误删」由另一条守卫负责——实测删掉 staticcheck 那条后 `just lint` **立刻红**（`staticcheck: 1`）。

**两条守卫分工正确**：`just lint` 管「每个排除项仍然必要」，新守卫管「删光之后的数字是这几个」。两者各自注入都验证过。

`internal/arch` 测试行 7186 → 7320，比例 513.29 → 522.86，合计 79896，总比例 2.59 → 2.60。

### 加了一条守卫，把「skip 计数」这条守卫自己弄红了，2026-11-29

上一节那条新守卫带一个 `t.Skipf`（PATH 上没有 golangci-lint v2 时跳过）。`just check` 立刻红在另一条守卫上：

```text
architecture-review.md says 64 t.Skip sites; the tree has 66
architecture-review.md says the skips are in 24 test files; the tree has 25
```

**加一个 skip，被数 skip 的守卫抓到。** 这是那两条数字存在的全部意义——它们不是估算，是有测试在数的实数，所以任何新增（包括守卫自己的）都会让它变红。

改成 66/25，并把上一版读数追加进历史序列。

顺带记这一条的性质：`docs/models.md` 的阶梯表**故意没有守卫**（数字随 gated 测试增删而变，是快照），而 `t.Skip` 的**站点数与文件数**有守卫（它们是代码结构，不随 checkpoint 有无而变）。同一个主题下两种待遇，判据是「这个数会因为什么而变」——前者因环境变，后者因代码变。

`internal/quant` 那条守卫的读数现在是 66/25。

### `.golangci.yml` 引用的三个行号，没人查，2026-11-29

lint 配置里那条 errcheck 排除项用行号解释自己：

> The error is not dropped: every function here takes an `*errWriter`, which remembers the first write error, and each one returns `ew.err` right after its `Flush` -- **inspect.go:69, :218 and :241**.

三个行号，实测全部准确：都指向紧跟在 `tw.Flush()` 之后的 `if err := ew.err; err != nil` / `return ew.err`。

**行号是注释里最脆的一种跨文件引用**：上面任何一处编辑都会让它们全部偏移，而句子会继续指着现在那里的东西。

`TestLintConfigLineReferencesPointAtFlushes` 检查的是**句子描述的性质**，不是数字本身：每个被引用的行必须是 `ew.err` 检查，且**紧邻上一行是 `tw.Flush()`**。

这样设计的好处很实际：代码移动、行号没人改 → 红；代码移动、有人改了行号 → 绿。**后者正是读者想要的**，而如果直接比对一个固定数组，改对行号也会红。

两条注入：

```text
注释改成 :70                 → RED
inspect.go 顶部插一行        → RED，"cites inspect.go:69 ... that line reads \"tw.Flush()\""
```

第二条最有说明性：插入一行后 `:69` 落到了原来 `:68` 的 `tw.Flush()` 上，报错直接说出它现在读到的是什么。`:241` 没报，因为插入点在它之后——**报错够用，不需要每个都报**。

## 一个小坑

正则有两个捕获组（`inspect.go:(\d+)` 和 `:(\d+)`），而续写形式 `:218` 只填第二个。第一版读 `r[1]` 得到空串，报 `cites inspect.go:, which is not a line`——**报错没有数字**，一眼能看出是解析问题而不是行号问题。

`internal/arch` 测试行 7320 → 7381，比例 522.86 → 527.21，合计 79957。

### 测试注释里引用的 `server.go:1936`，也没人查，2026-11-29

`server_test.go` 有一段说明**哪条断言更有判别力**：

> Comparing the chunks with each other catches nothing. `eventEnvelope` is built once, at the top of `streamResponse` (**server.go:1936**), before any event is read, so every chunk reuses that one envelope and no code path can produce a second value.

这段论证的力量完全依赖那个行号指的东西：**envelope 在 `streamResponse` 顶部构造一次**。如果哪天改成每个事件构造一个，这段论证就塌了，而注释会继续指着现在那里的东西。

第 1936 行实测正是 `ew, ok := newEventWriter(w, ..., eventEnvelope{...})`。

`TestServerTestCitesTheEnvelopeConstructionLine` 沿用上一轮的做法：**守性质不守数字**——被引用的行必须同时含 `newEventWriter` 与 `eventEnvelope{`。代码移动且行号已更新 → 绿；只移动不改 → 红。

两条注入：

```text
注释改成 :1937  → RED
server.go 顶部插一行 → RED，"cites server.go:1936 as where eventEnvelope is built; that line reads \"func (s *Server) streamResponse(...) {}\""
```

第二条的报错**把读到的整行贴了出来**——是个函数签名，读者立刻知道偏移了一行。

到这一轮为止，「注释里的行号引用」在仓里有四处（`.golangci.yml` 三处 + 这一处），全部有守卫。检查过没有第五处：`grep -rnE "\.go:[0-9]+"` 在非测试与测试文件里只命中这些。

`internal/arch` 测试行 7381 → 7428，比例 527.21 → 530.57，合计 80004。

### 文档符号守卫只认反引号，裸引用是它的盲区，2026-11-29

`TestDocSymbolsExist` 的匹配模式是**反引号包裹**的 `pkg.Symbol`：

```go
ref := regexp.MustCompile("`(" + strings.Join(names, "|") + `)\.([A-Z][A-Za-z0-9_]*)` + "`")
```

这个限制是**有意的**：放开之后 `context.Context`、`bytes.Buffer`、`req.Suffix` 都会被读成本仓的包引用。但代价没写在任何地方——实测文档里有 **10 处裸引用**：

```text
engine.Options（usage.md）、gguf.Open、llama.LoadWeights、quant.OpenLoader、
tokenize.Tokenizer、engine.New、engine.Engine、gguf.File、llama.ErrPoolExhausted、
llama.NewWithOptions（均在 architecture-review.md）
```

逐个核对**全部存在**。但改名之后它们会变成死指针，而**没有东西会报**。

`TestUnbacktickedPackageSymbolsExist` 把它们纳入覆盖，用一条判据保证安全：**包名必须是本仓定义的，且标识符以大写开头**。`context`/`bytes` 不是本仓包名，而大写的结构体字段由变量限定而非包。后一个限制由前一个正则的 `[^`\w]` 前缀再加一层（反引号紧跟的形式已被上面那条守卫覆盖，跳过以免同一次失败报两遍）。

## 用同一条注入证明缺口是真的

```text
docs/usage.md 把 `engine.Options` 改成一个不存在的符号（追加 Typo）
  → TestUnbacktickedPackageSymbolsExist: RED
  → TestDocSymbolsExist:                GREEN
```

**同一个错误值，旧守卫看不见。** 这比「新守卫能变红」更有说服力——它同时证明了新守卫有效、且旧守卫的盲区确实存在。

## 写完日志之后，守卫把日志本身抓红了

新守卫越过 `go test ./...` 之后立刻红在这一行：

```text
architecture-review.md cites <package>.<Symbol> without backticks, and internal/<package> does not export it
```

（真实消息里写的是具体包名与一个不存在的符号名。）**那是我刚写下的日志**——它用「把某个包的一个导出符号改成错名」来说明注入，而守卫把这个示例当成了真实引用。

这是文档里已知的限制（「illustrative reference 不做区分」）的实例，而且**它第一次发作就在写这条限制的那个文件里**。修法是把示例改成不含裸引用的措辞，而不是给守卫开例外：一旦允许「某些位置可以是错的符号」，判据就不再有边界。

顺带把两条校验共用的符号收集逻辑从 `TestDocSymbolsExist` 里提成 `exportedSymbolsByPackage`，否则两处各写一份 `go doc` 解析，迟早对同一个包给出不同的符号表。

`internal/arch` 测试行 7428 → 7492，比例 530.57 → 535.14，合计 80068。

### 内存带的算术链，两处文档各写一遍，都没守卫，2026-11-29

`docs/configuration.md` 与 README 都给出同一个结论：

> 7.6 B parameters ... comes to 28.3 GiB, and a checkpoint advertised as 7B ranges from about 6.7 to 7.7 B, so **26-29 GiB is the band**.

README 把它当作「按参数量而非文件大小估算」的**唯一依据**。这是纯算术：`参数 × 4 字节 / 2^30`。没人复算过。

`TestMemoryBandArithmeticRecomputes` 复算并核对两处文档一致。**它一跑就发现一个真问题**：

```text
configuration.md says the band starts at 26 GiB, more than 1 GiB above the 25.0 GiB that 6.7 B implies
the band's floor is above the product of parameters and four bytes, and the paragraph does not say
the floor is rounded up; a reader who recomputes it has no way to tell which figure to trust
```

`6.7 B × 4 = 25.0 GiB`，而文档写 26。**向上取整是对的方向**（低估内存需求比高估危险），但文档没说这件事——重新算一遍的读者会得到 25，然后不知道该信哪个。

补上那句解释后守卫才绿。判据允许**最多 1 GiB 的向上取整**，因为那是安全方向；再多就是文档没解释的数。

## 三次正则调试，每次的错法不同

1. `([\d.]+) B parameters[^.]*comes to` —— 括号里 `Qwen2.5-7B` 有个点，`[^.]*` 走不过去；
2. 改成 `.{0,80}?` 不够，因为那段跨了换行，需要 `(?s)`；
3. README 那侧我按 `needs about` 写，实际是 `needs` 直接跟数字（`about` 在别的句子里）。

三次都是**守卫读不到文本**，不是数字错。区分方法：报错消息里如果出现 `no longer states` 就是解析问题，出现具体数字不符才是内容问题。这一轮两条消息混在一起，所以前两次我按内容问题去想。

三条注入 RED：改 band 下界、删掉取整解释、改 README 的同一格数字。

`internal/arch` 测试行 7492 → 7588，比例 535.14 → 542.00，合计 80164，总比例 2.60 → 2.61。

### KV cache 的两条逐因子算式，也没人乘过，2026-11-29

`configuration.md` 用「列出每个因子」的方式给出两个内存数——这是诚实的写法，读者能跟着算——**也正是抄错一个因子看不出来的写法**：

```text
4096 x 4 x 2 x 128 x 2 x 4 = 33554432 bytes        (合成 fixture 的 32 MiB)
window x layers x kv_heads x head_dim x 2 x 4 = 131072 x 16 x 8 x 64 x 2 x 4   (8 GiB)
```

两处实测都对：`4096×4×2×128×2×4 = 33554432`（32.0 MiB），`131072×16×8×64×2×4 = 8589934592`（8.0 GiB）。

`TestKVFormulasMultiplyOut` 的做法值得说明：**不跟常量比，而是把句子里列的因子乘一遍**。这样「因子改了但右边没改」和「右边改了但因子没改」都会红——如果写成与 `33554432` 比较，改一个因子再改回右边就查不出来了。

另外要求乘积是**整数 MiB**：KV cache 落在分数个块上，通常意味着句子漏了一个因子。

三条注入 RED：

```text
改一个因子（128 → 256）       → RED
改右边的总数（...432 → ...433）→ RED
改 8 GiB 那条的因子（8 → 9）   → RED
```

## 顺带核对通过的表格

同一页的内存表有一列 `File x`（Peak RSS ÷ File），是纯算术。实测四行分别是 7.56、9.81、9.55、4.56，与表中 7.6、9.8、9.5、4.6 全部相符——而且**这一列早有守卫**（`memtable_test.go`），不需要补。

同一份文档里，有的表有守卫、有的算式没有，差别不在「重要性」而在「有没有人写过」——这正是这一轮补上的原因。

`internal/arch` 测试行 7588 → 7665，比例 542.00 → 547.50，合计 80241。

### `performance.md` 的 paged 内存那一行，1.3 MB 对不上任何配置，2026-11-29

文档给出 checkpoint 的形状和三个由此推出的成本：

```text
contiguous, per sequence      1.21 GB     (18 x 1 x 256 x 2 x 32768 x 4 bytes)
contiguous, 8 concurrent      9.7 GB
paged, per sequence at 34 positions   1.3 MB
```

逐个乘开：1.21 GB ✓、9.66 GB ✓（文档写 9.7）、**paged 那一行 ✗**。

34 个位置按 16 个一块需要 `ceil(34/16) = 3` 块，每块 `18 × 1 × 256 × 16 × 4 × 2 = 589824` 字节，三块是 **1.77 MB**。文档写 1.3 MB——**既不是 2 块（1.18 MB）也不是 3 块（1.77 MB）**，对不上任何一种配置。

改成 1.77 MB，并把 9.7 写成 9.66（与算式一致），同时补一段说明：**三行都是算式而非读数**，乘同样的因子就该得到同样的数。

`TestPerformanceKVTableIsArithmetic` 从**句子里的形状**（`18 layers, 1 KV head, head dim 256 and a 32768-token window`）重算三行——不把因子复述进测试，否则测的是自己。

三条注入 RED，其中「1.77 MB → 1.3 MB」正好把文档改回原来的错值，也变红——**这直接证明那个数确实是错的**，不是我看错。

## 这一轮的性质

前几轮补的守卫大多是「数没变但没人查」。**这一条是数本身就是错的**，而且错得很安静：三个数里两个对、一个像是同一次测量里的另一个读数。

判据可以写下来：**一行带括号算式的表格，它声称的是算术，不是读数**。要么把括号去掉并说明是实测，要么就必须能被算式验证。混着写的时候，读者无法判断该信算式还是信数字。

`internal/arch` 测试行 7665 → 7760，比例 547.50 → 554.29，合计 80336。

### bench 示例表的 TOK/S 列，与旁边两列没有约束，2026-11-29

`docs/cli.md` 贴的那段 bench 输出有三列，彼此是算术关系：`TOKENS / ELAPSED` 就是 `TOK/S`。八行实测全部相符（102.6/102.3、120.3/120.4、127.9/127.8、…、157.1/156.9），差异都在亚毫秒舍入范围内。

上一轮给这张表的**场景列**加了守卫（名字与次序），但**数值列之间的算术**没有。两者是不同性质的断言：

- 场景列：套件的固定结构，改了就是套件变了；
- 速率列：同一行内的一致性，改一个数只说明抄错了。

`TestBenchTableRateColumnRecomputes` 用 2% 容差，**容差的来源是 `ELAPSED` 取整到毫秒**：78 ms 上 1 ms 是 1.3%，所以一致的四舍五入能产生约 2% 的偏差。

## 容差的两个方向都验过

```text
102.3 → 202.3   → RED（差一倍）
127.8 → 147.8   → RED（差 16%）
102.3 → 102.6   → 绿  —— 这正是 8/0.078 的值，落在舍入带内
```

第三条是**刻意的**：如果把它也判红，就等于要求文档记录未取整的中间值，而它是从一次真实运行抄下来的。守卫要能区分「抄错了」和「用别的精度写的」。

## 本轮排除的

- `performance.md` 的 `65 → 235 tok/s`：修饰性叙述，没有表格可复算，不设守卫是对的；
- `6.30x / 6.84x / 6.99x` 三个读数：文档已详细解释是一次对比的三次测量，各自都是快照；
- worker 表：已有 `TestPerformanceWorkerTableIsArithmeticallyConsistent`，注入验证仍有效。

`internal/arch` 测试行 7760 → 7814，比例 554.29 → 558.14，合计 80390。

### `just check` 到底跑哪四步，没有守卫，2026-11-29

`AGENTS.md` 用一行描述本地门槛：

```bash
just check   # 本地门槛：vet + test + lint + gofmt
```

**贡献者靠这一行判断「绿了」意味着什么。** 如果哪天有人从配方里删掉 `lint`，这句话就开始承诺命令没做的事——和「守卫停止看原来那件事」是同一个失败，只是上升了一层。

`TestCheckRecipeStillRunsTheFourStepsAgentsDocNames` 两侧都查：配方的依赖列表（`check: vet test lint`）与体内的 `gofmt` 调用，以及文档那四项的名字。

两条注入 RED：

```text
配方改成 check: vet test   → `just check` no longer depends on "lint"
文档改成 vet + test + lint → RED
```

删掉了一个步骤时，报错误的是**文档那句话**，不是配方——配方删了照样能跑，只是少做一件事。这类「命令变弱但不出错」的改动，只有文档侧能发现。

## 顺带核对的

`just coverage` 的 0% 函数仍是四个（`scripts/count.go` 的 `printTable`、`printLong`、`relTo` 和 `genfixture` 的 `main`），与前几轮记录一致——这些是开发工具与被 `os.Exit` 包裹的 `main`，测试到不了。

`internal/arch` 测试行 7814 → 7890，比例 558.14 → 563.57，合计 80466，总比例 2.61 → 2.62。

### 四个门槛配方的参数，也没有守卫，2026-11-29

上一轮守了 `just check` 的四步组成。同一类事实还有四个：

| 配方        | 关键参数                 | 丢了会怎样                     |
| ----------- | ------------------------ | ------------------------------ |
| `test`      | `-count=1`               | 命中缓存，报一个没真跑过的通过 |
| `test-race` | `-race -tags race`       | tag 是 `raceBuild` 判断依据    |
| `isolate`   | `-count=2 -shuffle=on`   | 退化成更慢的 `test`            |
| `fuzz`      | `-fuzztime {{FUZZTIME}}` | 要么跑不停，要么不跑           |

`TestGateRecipesKeepTheFlagsTheirDescriptionsName` 四条都守。三条注入 RED。

## 写这条时踩了两个坑，都是本会话记过的类型

**1. 变量遮蔽。** 第一版写成

```go
body := recipeBody(t, body, c.recipe)   // body 被自己覆盖
```

Go 先求值右侧再赋值，所以第一轮用的是正确值、之后每轮用的是上一轮返回的配方体。表现是「测试一直绿，注入不生效」——**看起来像注入没打到，实际是测试自己坏了**。改名成 `recipe` 后正常。

**2. `Contains` 命中了注释。** 修好遮蔽后注入仍然全绿。查下去发现 `isolate` 的配方里有这一行注释：

```text
@# -shuffle=on runs each package's tests in a different order. ...
```

我删掉的是命令行里的 `-shuffle=on`，而 `strings.Contains(body, "-shuffle=on")` 命中了**注释里解释它**的那一处。

这是本会话第四次遇到同一个形状（前面分别是跨文档、同文件注释、`reproduce` 五个出现处）。修法是加 `recipeCommands`，剥掉注释行再匹配，并把原因写在函数注释里。

两次失败都指向同一条：**「注入不生效」的第一嫌疑应当是检查工具，而不是被测对象。**

`internal/arch` 测试行 7890 → 7965，比例 563.57 → 568.93，合计 80541。

### CI 里的 `just <recipe>` 调用，没有守卫，2026-11-29

`AGENTS.md` 说 CI 的 Go job 调 just 配方、不另写 `go build`，三处例外各有原因。**没有测试核对这条**：某个 job 里把 `just check` 打成 `just chek`，会一路跑到 runner 上才失败——正是这套两段式门槛想避免的。

`TestCIOnlyCallsRecipesThatExist` 从 `just --summary` 取全部配方名，扫两个 workflow 里的调用。

## 一个假阳性教了怎么区分调用与散文

第一版用 `just [a-z][a-z-]+` 抓全部出现，结果把这一行读成一个叫 `is` 的配方：

```yaml
# just is the entry point for every command in this repository, so each job that runs
```

**配方的名字恰好是英文常用词，散文里就会撞上。** 改成要求前置位置（`run:` 之后、step 的 `- name:` 里、或行首），散文那句不在任何命令位置。

这条与前面几轮记的「`Contains` 命中同词」是同一类，但结论不同：那里的修法是**换个更精确的锚**（剥注释、锚行首），这里也一样——判据从「出现过」收紧为「在一个能被执行的位置出现」。

注入 `just check` → `just checkk` 变红。

`internal/arch` 测试行 7965 → 8017，比例 568.93 → 572.64，合计 80593。

### AGENTS.md 说 CI「三处例外」，实际是四处，2026-11-29

`AGENTS.md` 写「CI 的 Go 相关 job 调用 just 配方……**三处例外**：docs、test-darwin、docker」。

按命令位置逐 job 扫一遍（不是数 "just" 这个词出现过几次），真正不调 just 的有**四个**：docs、**prek**、test-darwin、docker。

漏掉的是 `prek`：它用 `j178/prek-action`，那是同一个 `prek run --all-files` 包在 action 里，确实没调 `just hooks`，属于例外。文档自己在十三个 job 的清单里写着「prek（`just hooks`，……）」，**两句话互相矛盾**。

## 同一处数字第三次写错

那句话的历史是：先写「两处」，后改成「三处」，现在是「四处」。三次都是**改这句话时只数了手边那几条路**——两处那次是在数 Go 代码里的路径，三处那次是补上 docker，这次才发现 prek 从来没被算进来。

这也是为什么那句话后面挂了一句「此前写过三处、两处，每次都只数了手边的路」：数字会继续错，但下次改的人至少知道自己接手的是一处反复出错的句子。

## 一个不会红的错

这条没有任何守卫会抓到。上一轮加的 `TestCIOnlyCallsRecipesThatExist` 只查「调用的配方存在」，不查「例外有几处」——后者需要判断「这个 job 为什么不用 just」，不是机械可判定的。

按 AGENTS.md 自己的规矩（「守卫只覆盖能机械判定的部分。哪些函数该拆、哪个 job 验证什么，是判断，写进注释让人读，别假装能测」），这里该做的是把事实写对，不是造一条只会数 job 名的测试——那样它会把 docs job 里提到 `just docs` 的那行算成一次调用，又一次数错。

## 顺带

`AGENTS.md` 有 64 KiB 加载预算（`TestAgentsDocFitsTheLoadBudget`），改这句话时超了 94 字节，压掉两处冗余表述才过。**这是预算在起作用**：它不允许往这个文件里追加而不删东西。

### README 承诺的端点，与路由表没有比对过，2026-11-29

README 那句话对读者是承诺：

> The server implements `/v1/chat/completions`, `/v1/completions`（streaming and not）, `/v1/models` plus `/v1/models/{id}` for `models.retrieve`, `/healthz` and `/metrics`

六个路径。实测全部有路由（`v1Routes()` 四条 + 两条 `HandleFunc`），**但没有测试比对**。

`TestReadmeEndpointsAreRouted` 补上。

## 第一版抓到的路由只有三个，因为看错了地方

`server.go` 的注册分两种写法：

```go
for _, r := range s.v1Routes() { mux.HandleFunc(r.method+" "+r.path, r.handler) }
mux.HandleFunc("GET /healthz", s.handleHealth)
mux.HandleFunc("GET /metrics", s.handleMetrics)
mux.HandleFunc("/v1/", s.handleUnimplemented)          // 兜底
```

**四个 v1 端点由一张表驱动**，`HandleFunc` 的实参是变量。只扫 `HandleFunc("...")` 的字面量，拿到的是 healthz、metrics 和兜底 `/v1/`——三个，而实际有六个。

这是「搜索范围挡住了被测对象」的又一例，和前面记的几次同类：扫描文本能看到的只是**写得像字面量**的那些。改成同时读 `v1Routes` 的 `v1Route{"/v1/…", …}` 字面量表，并排除兜底。

## 两条注入，一条绿是设计而不是漏

```text
README 的 /v1/models 改成 /v1/modelfiles  → RED
删掉 v1Routes 里的 /v1/models/{model}      → RED，报「README advertises /v1/models/{id}, which server.go does not route」
README 删掉 /healthz                       → 绿
```

第三条刻意的：**检查是单向的**。路由多于 README 是正常的（内部路径），README 多于路由才是问题。同理 `{id}` 改成 `{idx}` 也绿——承诺的是路径形状，不是参数名，读者两种写法都能请求成功。

这两条「应当绿」的注入都写进了测试注释，因为一条对着错误值仍绿的判据必须说明原因。

`internal/arch` 测试行 8017 → 8116，比例 572.64 → 579.71，合计 80692。

### README 说「两个架构」，守卫只数了有几个，没看是哪两个，2026-11-29

`TestReleaseWorkflowProducesTheTagsReadmePromises` 本来就在查架构，但判据是**计数**：

```go
archs := 0
for _, p := range strings.Split(platforms[1], ",") {
    if strings.Contains(p, "/amd64") || strings.Contains(p, "/arm64") { archs++ }
}
if archs != 2 { ... }
```

`arm64` 换成 `riscv64` 之后 `archs` 是 1，会红——**但换成 `riscv64` + `amd64` 就是 2，绿**，而 README 仍然告诉 arm64 读者可以拉取原生镜像。

这正是 AGENTS.md 记的「只守数字时，删掉一个名字数字不变」。补上按集合比对名字。

## 旧判据和新判据报的不是同一件事

同一个注入（`arm64` → `riscv64`），两条断言各自的话：

```text
release.yml builds 1 of the two architectures README names (linux/amd64,linux/riscv64)   ← 旧
README says linux/arm64 is in the manifest; release.yml builds map[linux/amd64:true linux/riscv64:true]  ← 新
release.yml builds linux/riscv64, but README does not say so                            ← 新
```

旧的那条说「有问题」，新的两条说「**哪个方向**有问题」——一个名字多出来、一个名字少了。双向比对的价值就在这里，单向只会报一半。

## 调试时测错了函数

新判据写进了 `TestReleaseWorkflowProducesTheTagsReadmePromises`，而我最初对着 `TestReadmeContainerTagIsARelease` 注入——那是另一个测试，自然一直绿。**「注入不生效」的第二次误判**（第一次是变量遮蔽，前几轮记过）。

判据：注入不生效时，先确认 `-run` 的名字指向的是不是刚改的那个函数。`go test -run` 匹配不到时退出 0，和「测试通过」长得一样。

`internal/arch` 测试行 8116 → 8147，比例 579.71 → 581.93，合计 80723。

### `justfile` 里的脚本路径，不在文档路径守卫的范围内，2026-11-29

`TestDocsCiteRealPaths` 扫的是 `AGENTS.md`、`README.md` 和 `docs/*.md` 里的路径。**`justfile` 不在其中**，而它里面有 8 处脚本路径：

```text
scripts/count.go  scripts/fixture_xcheck.py  scripts/gguf_xcheck.py  scripts/jinja_diff.py
scripts/pre_xcheck.py  scripts/quant_xcheck.py  scripts/rope_xcheck.py  scripts/stress.sh
```

实测八个全部存在。但改一个名字，对应配方就在**最需要它的时刻**报 `no such file`——比如 `just xcheck` 是那四个对外参考实现比对里唯一常跑的入口。

`TestJustfileScriptPathsExist` 补上。注释行里的路径也一并检查：注释指向一个已删除的文件，和命令里这么做是同一类陈旧指针，只是后果小一点。

注入（把其中一个脚本名加一个字符）变红，报错说出「the recipe that runs it fails with "no such file" whenever someone needs that gate」。

## 为什么这条值得单独一条守卫

前面已经有好几条「文档引用路径」的守卫（`TestDocsCiteRealPaths`、`TestDocsCiteRealTestNames`、行号引用那三条）。它们的共性是**读者**会被误导。这一条不同：**命令自己会坏**。

按 AGENTS.md 的分层，能机械判定的就该测。脚本存在性完全机械，7 行就能查完，没有任何判断成分。

`internal/arch` 测试行 8147 → 8195，比例 581.93 → 585.36，合计 80771。

## 又一次，新守卫抓到了写它的那篇日志

`TestJustfileScriptPathsExist` 加完之后，`just check` 红在 `TestDocsCiteRealPaths` 上——因为上面那节用「把脚本名加一个字符」举了例，而那个假路径被文档路径守卫当成了真实引用。

**这与上一轮裸包符号守卫抓到自己的日志是同一件事**，而且两次都是在写「这类引用要小心」的那一节里犯的。修法同样是改措辞，不是给守卫开例外。

值得记的是这两条的差别：`TestDocsCiteRealPaths` 早就在防这个，它拦下的是**文档里的死路径**；而本轮新加的 `TestJustfileScriptPathsExist` 防的是**配方里的死路径**。两者互补，而这次是旧的那条抓住了新的我。

### `justfile` 引用的根配置文件，与脚本路径不是同一类，2026-11-29

上一轮补了 `scripts/*` 的存在性。同一条线上还有四个根配置文件的引用：

```text
Dockerfile（1 处）  .golangci.yml（2 处）  .cz.toml（1 处）
```

**都不是命令的实参**：golangci-lint 自己找 `.golangci.yml`，docker 自己找 Dockerfile，cz 自己找 `.cz.toml`。所以改名不会让配方失败——让步的是**注释在解释什么**。四处里三处是注释，讲「为什么这条配方这么写」。

`TestJustfileConfigFilesExist` 覆盖这半边，并在注释里写明它比脚本那条**弱**：命令不会坏，只是读者被指到不存在的东西。这是 `TestDocsCiteRealPaths` 的规则应用到它没过目的一个文件上——那条只检查含分隔符的路径，而这四个都在根目录。

## 一个 `\b` 的坑，两次修正才过

第一版用 `\b(Dockerfile|\.golangci\.yml|…)\b`，只匹配到 `Dockerfile` 一个。原因：**`.` 前面没有词边界**，`\b` 要求一侧是词字符。三个带前导点的名字全被静默跳过。

第二版改用 `(?<![\w.])`，Go 的 RE2 **不支持后行断言**，直接 panic：`invalid named capture`。第三版用消费式边界 `(?:^|[^\w.])` 才正确。

这类「正则在报错前就已经漏了一半」的错误，本轮没被 `seen < 3` 拦住——4 处降到 1 处仍然 ≥3 才是它该拦的，而 1 < 3，实际是拦住了的。

## 注入

```text
删除 .cz.toml          → RED
把 Dockerfile 拼错       → 绿
```

第二条是单向检查的固有性质：**名字拼错后就不再是这个文件**，正则不匹配，等于没引用过它。这不是漏，任何「检查引用是否指向存在的对象」的断言都只能覆盖它认得出来的引用形式。`seen` 阈值防的是「正则整个失效」，防不了「某个名字被写坏」——后者读起来是另一次编辑，不是这一条能判断的。

`internal/arch` 测试行 8195 → 8239，比例 585.36 → 588.50，合计 80815。

### 六个方向查过，都没有缺口，本届这一轮不提交，2026-11-29

延续「引用是否指向存在的对象」这条线，逐个排除：

| 查的方向                               | 结论                                                                                       |
| -------------------------------------- | ------------------------------------------------------------------------------------------ |
| `just clean` 与 `.gitignore`           | 已有 `TestCleanRecipeCoversEveryIgnoredArtifact`，且 `*.gguf` 等豁免有注释说明理由         |
| justfile 内配方互相调用                | **这个类别不存在**——全文的 `just xxx` 都在注释或 `echo` 提示里，没有一行真的调用另一个配方 |
| 配方依赖目标（`check: vet test lint`） | 只有这一条，三个目标都是配方，trivial                                                      |
| README 提到的配方是否存在              | 只有 `just docker` 一处，反向已由 `TestEveryRecipeHasASummary` 覆盖                        |
| 文档相对链接的锚点                     | **rumdl 的 MD051 已经完整覆盖**                                                            |
| CI 例外数                              | 上一轮已修                                                                                 |

## 两处值得单独记

**第一，MD051 实测能抓锚点。** 把 `architecture.md#core-interfaces` 改成 `#core-interfacez`，`just docs` 报：

```text
docs/usage.md:952:42: [MD051] Link fragment 'core-interfacez' not found in 'architecture.md' (did you mean '#core-interfaces'?)
```

比我自己写一条正则去比标题 slug 要完整得多——它知道 GitHub 的 slug 规则（大小写、空格、标点），而手写一份一定会和它分歧。**这类「linter 已经做了」的检查不该重写。**

**第二，`justfile` 里没有跨配方调用，这是设计使然。** 组合是靠在配方名后面列依赖实现的（`check: vet test lint`），不是配方体内再调 `just`。所以「配方 A 调用配方 B」这个类别在这里不存在，写一条守卫只能测到注释里的散文。

## 为什么不交一条也能算推进

按 AGENTS.md 记过的规则：「有些改动在测试层面根本不可观测，这时不要写一条『通过但无判别力』的测试。留一条为错的理由通过的测试比没有更糟。」

六个方向里没有一个能写出有判别力的守卫。**这一轮的产出是这份排除记录**——它让下一轮的人不必再查这六处，也把「justfile 没有跨配方调用」这个容易误判的事实写下来。

### 这一轮把几个独立门槛全都真跑了一遍，2026-11-29

上一轮只查了引用，一个缺口都没找到。这轮改成**跑**——那些不进 `check` 的配方，实际执行看它们过不过：

```text
just isolate        13 个包全部 ok（-count=2 -shuffle=on）
just jinja-diff     1016 cases, 1003 agree, 4 diverge by design, 9 unsupported, 1 skipped
just xcheck-pre     10 families, 1200 inputs, 1200 agree, 0 differ
just xcheck-quant   14 formats, 14 agree, 0 differ, 14750 values
just xcheck-rope    8 cases, 8 agree, 0 differ
just xcheck-fixture 18 metadata keys, 21 tensors, 0 differences
just xcheck         39 tensors compared; all agree on type, shape and SHA-256（MODEL=.cache/stress.gguf）
```

**全部通过。** 其中 xcheck-quant 的 14750 与 xcheck-rope 的 8 与 AGENTS.md 记录的一致（那两个数早有守卫）。

## 一个我差点误判的数字

`xcheck-fixture` 报 **21 tensors**，而 AGENTS.md 说 `just fixture` 的合成文件「39 个张量全对」。看上去像文档错了。

实测两个都对，但它们说的是**不同文件**：

- `xcheck-fixture` 比的是 `internal/gguftest` 的 2 层 fixture（21 个）；
- AGENTS.md 那句说的是 `just fixture` 写的 4 层 `stress.gguf`（39 个）。

直接问 Python 的 gguf 读者：`GGUFReader('.cache/stress.gguf')` 的 `len(r.tensors)` 是 **39**，其中 3 个全局（`token_embd`、`output_norm`、`output`）、9 个属于每一层（attention norm/q/k/v/output + ffn norm/gate/up/down）。`3 + 9 × 4 = 39`。

## 39 这个数没有守卫，现在有了

它是**算出来的**，不是谁选的：`3 + 9 × layers`，而 `layers` 来自 `genfixture` 的 `-layers` 默认值 4。改那个默认值，AGENTS.md 就开始描述一个 `just fixture` 不再生成的文件。

`TestFixtureGeneratorTensorCountMatchesTheLayout` 从生成器自己的 flag 重算，两条注入 RED：

```text
文档改 38                    → RED
genfixture 默认层数 4 → 5    → RED，"3 global + 9 per layer x 5 layers is 48"
```

每层 9 个是单独写的常量而不是从层数推的，因为**布局变化和层数变化是两件事**：前者改每层的数量，后者只改倍数。

`internal/arch` 测试行 8239 → 8306，比例 588.50 → 593.29，合计 80882。

### 这一轮把剩下的独立门槛也跑完了，`just cross` 的 5 个平台没有守卫，2026-11-29

上一轮跑了 isolate、jinja-diff 和四个 xcheck。这轮补齐剩下的：

```text
just test-race   全部 ok（-race -tags race）
just fuzz        六个 target 各 30 s，全部 PASS
just cross       5 个平台全部构建成功
```

对 `just cross` 的产物做了 AGENTS.md 描述的那件事——读回标记：

```text
orbix-linux-amd64       CGO_ENABLED=0  命中 2 次
orbix-darwin-arm64      CGO_ENABLED=0  命中 2 次
orbix-windows-amd64.exe CGO_ENABLED=0  命中 2 次
```

**「没带上 cgo」这个结论在不能运行的目标上也能验证，因为标记在文件里。** 这句是 AGENTS.md 的原话，实测成立。

跑完 `just clean` 清掉 `bin/`，工作区干净。

## 5 这个数没有守卫

`justfile` 第 26 行：

```make
CROSS_TARGETS := "linux/amd64 linux/arm64 darwin/amd64 darwin/arm64 windows/amd64"
```

AGENTS.md 说「cross-build（**5 个平台**的 CGO_ENABLED=0 构建）」，两者没比对过。

加一个平台而不改文档，会让那句话描述的比实际跑的**窄**；删一个而不改，会让它声称 Recipe 已经不做的覆盖——**后者才危险**，读者正是靠这句话判断某平台是否支持。

`TestAgentsDocCrossTargetCountMatchesTheJustfile` 从列表本身重算。顺带查每项**恰好一个斜杠**，因为配方的循环靠 `split` 一次得到 GOOS/GOARCH。

三条注入 RED：

```text
文档改 6                    → RED
列表加 freebsd/amd64        → RED，"holds 6"
列表加一个畸形项 linux      → RED，"\"linux\", which has 0 slashes"
```

第三条是顺带检查的价值：**计数对不上只是症状，畸形项才是病因**，两条都报了。

`internal/arch` 测试行 8306 → 8373，比例 593.29 → 598.07，合计 80949。

### AGENTS.md 说 test-darwin「有对应的 just 配方」，而它没有，2026-11-29

同一份文件里两句话互相矛盾：

- 第 90 行：「test-darwin job 直接跑 `go test ./... -count=1`」，列为四处 just 例外之一；
- 第 92 行：「hooks、docs、cross、test-race、**test-darwin** 是需要额外工具或平台的独立门槛，**各自有对应的 just 配方**」。

`just --summary` 里没有 `test-darwin`（`grep -x` 退出码 1），而另外四个都在。

修正第 92 行：把那四项之后补一句「test-darwin 无配方，就是 `go test ./...`」。**修完再验一次四个配方都存在、test-darwin 不存在。**

## 这已经是同一段文字的第二次自相矛盾

上一轮把「三处例外」改成「四处例外」时，漏掉的 `prek` 同样是**同段文字内部的不一致**（十三个 job 的清单里写着 `prek（just hooks）`）。两次都是读者按那一句去找一个不存在的东西。

这类错误的共同形状：**一段话里同时有「清单」和「承诺」，清单改了承诺没改**。它不是数字过期，而是同一文件内两处说法打架——而 `AGENTS.md` 有 64 KiB 加载预算（`TestAgentsDocFitsTheLoadBudget`），没有守卫能覆盖语义。

## 改这句话花了六轮压缩

预算上限 59083 字节，原文件 59074。加入修正语后依次是 59198 → 59133 → 59112 → 59088 → 59088 → 59082。

前几轮我删的是**别处**的内容（`prek` 的解释、docker 的解释），那属于为本轮目标牺牲无关事实。发现后撤回，改成只压缩**同一句里原有的冗余**（「需要额外工具或平台的独立门槛」→「需要额外工具或平台」），最终 59082 过线，其余内容一字未动。

### `gates set: N of 14` 有四个拷贝，只有两个有守卫，而 AGENTS.md 声称它有，2026-11-29

这个数出现在四处：`docs/models.md` 的阶梯表旁、`docs/architecture-review.md` 的门禁句、`just skips` 打印的那一行，以及 **AGENTS.md 描述 `just skips` 的那一段**。

`internal/quant/gatesdoc_test.go` 里有一条守卫的注释明确写着「这是第三个拷贝」，并把它守住了。**第四个拷贝不在，而 AGENTS.md 自己那句「有守卫的是旁边那句 `gates set: N of 14`」说得像有。**

实测确认：

```text
把 AGENTS.md 的 14 改成 15 → internal/arch 与 internal/quant 全绿
```

那条同门禁数的守卫补上，逻辑复用同一个 `modelGateEnvVars`（不另写一份解析，否则两处迟早对同一个包给出不同的门禁集）。注入 14 → 15 变红。它后来随 AGENTS.md 不再引用这句话而删除，`TestModelsDocStatesTheSameGateCount` 与 `TestSkipsRecipeScansEveryGateVariable` 覆盖同一件事。

## 顺手核对通过的

这一轮把剩下的门槛也跑了：

```text
just skips        gates set: 0 of 14 / skipped: 26   ← AGENTS.md 的「0 个 → 26」正确
just docker       docker not found：本机装不了，条件不足
```

门禁数 `14` 与 workflow 的 `13 个 job`、`CROSS_TARGETS` 的 `5 个平台` 是三个不同的数，都已分别有守卫。`countCIJobs` 只在 `jobs:` 块内计数，`on:` 下的 `push:` 触发器不会被误算——这一点也核对了。

## 尺寸表联动

加测试让 `internal/quant` 的测试行 4715 → 4743，比例 4.76 → 4.79，于是 observation 2 里那个 `quant（4.76）` 也过期了，一并更新。**一个测试行数变了，会同时打到尺寸表和三条 observation**，这是它们有用的地方。

`internal/quant` 测试行 4715 → 4743，比例 4.76 → 4.79，合计 80977。

### 这一轮量了一次守卫的判别力，2026-11-29

前几轮补的都是文档守卫。这轮换问题：**测试本身能不能分辨代码改动**。`just mutate` 回答这个，而它此前只在少数文件上跑过。

抽查三个本轮之前没测过的：

```text
internal/kernel/pool.go        2 处布尔翻转，2 caught
internal/tokenize/pre.go      14 处布尔翻转，14 caught
internal/llama/forward.go      用 TestExportedLlamaMethodsWithNoProductionCallerSaySo 反验
```

`pre.go` 是 34 个预分词族的实现、271 行 `preFamilyOf`，此前只靠 xcheck-pre 对着上游正则比。**14 处全捕**说明那个对照确实在起作用，不是摆设。

`forward.go` 那条不是 mutate 测的：把 `Model.Logits` 注释里的「No production code calls this」删掉，`TestExportedLlamaMethodsWithNoProductionCallerSaySo` 立刻红，报出方法名与 AGENTS.md 的那条规矩。这条守卫**自动扫描**——不是硬编码清单，所以新增一个无调用方的导出方法时它也会管。

## 为什么这一轮不提交守卫

也查了两侧的数字：AGENTS.md 的「8 个命令」「5 个平台」「39 个张量」「34 个预分词族」「798 个函数」逐个用 `check-guard` 注入，**全部变红**——都有守卫。`docs/models.md` 的 26 个 skip 站点按 AGENTS.md 自己的判据属于快照，不设守卫是对的。

唯一还没有守卫的一处是 `window_test.go` 注释里的「four places, one per attention implementation」。它可数，但「一处」的定义需要判断（`attention.go` 有三处 `reach(cfg.WindowLen)`，`batch.go` 两处，而注释说的是四个实现而非五处调用点）。**硬写一条只会把「实现」编码成「调用点计数」，读的人反而更糊涂。**

按 AGENTS.md 记过的规矩——「留一条为错的理由通过的测试比没有更糟」——这一轮不交守卫，交一次测量。

## 三次注入的结论

```text
Model.Logits 注释去掉说明      → RED，点名 forward.go.Logits
kernel/pool.go   2 处翻转      → 2/2 caught
tokenize/pre.go 14 处翻转      → 14/14 caught
```

**0 of 14 survived 与 0 of 2 survived 都是好消息**，但它们说的是「这个文件里的布尔判断被测试覆盖」，不是「这个文件对」。前几轮记过 mutate 的局限：拒绝路径的返回值常在写出响应之后才被读，存活的未必是缺陷，全捕的也未必没缺陷。

### 上一轮说「判不了」的那条，其实能判，2026-11-29

上一轮我写下：`window_test.go` 的「four places, one per attention implementation」可数，但「一处」的定义需要判断，硬写只会把「实现」编码成「调用点计数」——所以不写守卫。

**这个判断错了一半。** 数清楚之后：

```text
internal/llama/forward.go:239   func (m *Model) attention(
internal/llama/attention.go:252 func (m *Model) attentionCached(
internal/llama/batch.go:246     func (m *Model) attentionBatch(
internal/llama/batch.go:575     func (b *decodeBatch) attention(
```

**正好四个，各是一个函数**，不是五个调用点。上一轮我把 `attention.go` 里三处 `reach(cfg.WindowLen)` 当成了反证，但那三处是 `attentionParams` 内部的三个分支（按层判断窗口），不是三个实现。

真正该守的也不是「有四个」，而是**它们都从同一个地方取窗口**：`forward.go:284`、`batch.go:295`、`batch.go:603` 都调 `attentionParams(cfg, l)`。这一条才是让四个窗口测试有意义的原因——四个测试各证一条路径遵守窗口，而四条路径遵守的是同一条规则。

`TestEveryAttentionPathReadsTheWindowFromOnePlace` 查两件事：四处都调 `attentionParams`，且都不直接读 `cfg.WindowLen`。**只数四个是弱判据**：四个函数可以各算各的窗口，仍然是四个。

三条注入 RED：

```text
forward.go 的 attention 里加 `_ = cfg.WindowLen`   → "reads the window field itself"
batch.go 的 attentionBatch 去掉 attentionParams    → "does not call attentionParams"
attentionCached 改名                                → "no longer exists in attention.go"
```

## 一次注入的清理不彻底

第二次注入改的是 `batch.go`，我用 `sed -i 's|m.attentionCached(...)|...|g' internal/llama/*.go` 时连带改到了它，而 `git checkout internal/llama/attention.go` 只恢复了那一个文件。`git status --short` 显示 `M internal/llama/batch.go`，才补上恢复。

**这正是 AGENTS.md 要求的「注入后立刻复原并跑 `git status --short`」存在的理由**，而我第一次跑时确实看到了它、却先去看测试结果了。

`internal/arch` 测试行 8373 → 8457，比例 598.07 → 604.07，合计 81061。

### 同一份测试文件里的两句话互相矛盾，2026-11-29

`window_test.go` 有两段注释，写于不同时候：

```text
第 278 行  There are two attention implementations that each trim for a window: forward.go's
           attention ... and attention.go's attentionCached ...
第 339 行  A window has to be applied in four places, one per attention implementation: ...
           and batch.go's attentionBatch and its decode sibling ...
```

第 278 行写于 batch 路径还没有窗口测试的时候，第 339 行是后来补上的。**两句话都还在，而第一句读起来像一个总数断言。**

更实际的问题在别处：`decodeBatch` 这个名字在 `window_test.go` 里出现 **0 次**。测试确实走到了它（`DecodeStep` 会进 `decodeBatch.attention`），但**从文件里看不出来**——读者想确认 decode 路径有没有窗口测试，只能去读 `batch.go`。

## 守卫从「数对」改成「点得出名」

上一轮那条守卫查「四个实现都调 `attentionParams`」，是行为性质的。这轮补的是另一半：**`window_test.go` 里必须出现这四个名字**。

注入验证：

```text
把注释里的 `decodeBatch.attention` 改回「the decode sibling」 → RED, "never names decodeBatch"
```

这条判据有意写得宽——**名字出现在注释里就够**。理由是这条守卫回答的问题是「读者能不能从测试文件看出哪条路径被覆盖」，而读者看的是注释；要求代码里出现名字会变成另一件事（断言测试直接调用了那个函数），而那已经被 `DecodeStep` 的行为测试覆盖。

第 278 行改成「Two of the four window-bearing attention paths are compared here and in ...」，并补一句指向 `TestSlidingWindowOnTheBatchPaths`，让两段注释不再像在互相否定。

## 尺寸表连带

`internal/llama` 的测试行 14850 → 14853（注释改长），`internal/arch` 8457 → 8472，合计 81079。改这张表时我先只更新了 `internal/arch` 一行，`TotalsAreSummed` 立刻红——**它守的正是「改了行忘了合计」这件事**。

### `ErrNoTensor` 声明了、注释解释了、没有一处代码返回它，2026-11-29

扫全仓 119 个导出符号里哪些从未被任何测试文件点名，得到 5 个。逐个看：四个有生产调用方、经别的路径被覆盖，**只有 `ErrNoTensor` 是真的死代码**——全仓（含测试）搜它只命中它自己的注释和 `var` 行。

它的注释写着「is returned when a required tensor is missing from a file」，而真正缺张量时走的是：

```go
ti, ok := f.Tensor(name)
if !ok {
    return nil, fmt.Errorf("gguf: no tensor named %q", name)   // 顺手糊了一条新错误
}
```

`quant/loader.go` 里还有两处同样的手写。**哨兵错误的意义是让调用方用 `errors.Is` 分支，而四处缺张量没有一处能这样判。**

改成 `fmt.Errorf("gguf: no tensor named %q: %w", name, ErrNoTensor)`：消息文本不变（四条断言 `"no tensor named"` 的测试仍然过），多的是可判性。

## 三次「注入不生效」，第三次的原因又是测错了东西

第一次用 `-run 'Tensor'`，注入后绿；第二次改用 `-run 'TestTensorData/unknown_tensor_name'`，还是绿。

真实原因：**那个子测试属于 `TestParserRejectsStructuralCorruption`，不在 `TestTensorData` 里**。我加的 `errors.Is` 断言位置是对的，但一直用错误的名字去 `-run`，所以它从未被执行。

`go test -run 'TestTensorData/unknown_tensor_name'` 之所以不报错，是因为 Go 会按斜杠逐段匹配，第一段 `TestTensorData` 匹配上了，子测试名匹配不上就静默跳过——**退出码 0，和通过无法区分**。换成正确的父测试名后注入立刻红。

这是本会话第三次同一形状（前两次：变量遮蔽、改错函数）。判据已经写在 AGENTS.md 里，但这次是我在读到自己写的条目之前又犯了一次：**报「注入不生效」时，先确认 `-run` 命中的是刚改的那个测试。**

`internal/gguf` 代码行 1512 → 1516、测试行 3300 → 3307，`internal/arch` 8472，合计 81086。

### 这一轮把服务器真起来打了一遍，边界都对，2026-11-29

前几轮多在读代码和文档。这轮改成跑：`just build` + `just fixture` + 起 `serve`，逐条打边界。

```text
GET  /healthz                    200  {"model":"tiny","status":"ok"}
GET  /v1/models                  200  list，一条
GET  /v1/models/tiny             200  {"id":"tiny","object":"model","owned_by":"orbix"}
GET  /v1/models/nope             404  「The model "nope" does not exist; this server serves "tiny"」
GET  /v1/nosuch                  404  「The endpoint GET /v1/nosuch is not implemented by this server」
POST chat  messages:[]           400  「messages is required」，带 param 与 code
POST chat  非法 JSON             400  「invalid JSON: invalid character 'n' ...」
POST comp  max_tokens: 0         200  finish_reason "length"，空文本
POST comp  max_tokens: -1        400  「max_tokens must not be negative, got -1」
POST comp  max_tokens: 100000    400  报出需要的 256 个 block 与 4096 位置的窗口
POST comp  stream:true           SSE，逐块 data: 行，finish_reason 最后才非 null
```

**全部符合预期，没有找到缺陷。** 三条值得记的：

1. **`max_tokens: 0` 返回空响应而不是服务器默认值**。代码用 `maxTokensGiven` 而不是 `!= 0` 区分「没发这个字段」和「发了 0」，注释里记着曾经量到「max_tokens: 0 came back with a full-length paragraph」。这与本会话反复出现的「零值既表示未设置又表示设置为零」是同一类，这里已经处理对了。

2. **404 的两条消息都带可操作信息**。模型不存在时说出服务器实际提供哪个（`"tiny"`），端点不存在时说出方法加路径。不是一句「not found」。

3. **`created` 与 `date +%s` 逐秒一致**，`id` 前缀就是 `created`（`cmpl-1795981673470103076-2`）。这不是巧合——它是同一个时间戳的两处使用。

## 一个我差点当成缺陷的

`max_tokens: 0` 返回 200 而非 400。OpenAI 的 API 对 0 会拒绝。读代码后确认这是**有意的**：注释说「zero 是唯一可区分的『没发送』」，所以显式 0 表示「不要生成任何 token」，返回空文本加 `length` 是诚实的答复。

这与 AGENTS.md 记的另一条一致：**一个「行为看起来不对」的结论，先读代码看它是不是取舍。**

## 环境清理

`kill $(cat /tmp/orbix.pid)` 之后 `curl /healthz` 仍通——pid 文件里的进程已经不是监听者。改用 AGENTS.md 的做法按端口找：

```bash
ss -ltnp | grep 19731 | grep -oE 'pid=[0-9]+' | cut -d= -f2 | while read p; do kill "$p"; done
```

杀掉 4182172 后才真停。**`nohup ... & echo $!` 记下的 pid 不一定是最终监听的那个**，这条值得知道。

### 上一轮手工打的两个 404，已写成测试，2026-11-29

上一轮起服务器实测，看到两条有用的 404 消息，当时没有任何测试覆盖它们：

```text
/v1/models/nope   404  The model "nope" does not exist; this server serves "tiny"
/v1/nosuch        404  The endpoint GET /v1/nosuch is not implemented by this server
```

`TestUnknownRoutesSayWhatTheServerDoesServe` 补上。断言的是**消息里的数据**——被问的 id、服务器实际提供哪个 id、方法与路径——而不是外层模板。

## 第一版断言错了，原因值得记

写成 `strings.Contains(body, `"nope"`)`，测试立刻红：body 是 JSON，id 出现在字符串里，引号被转义成 `\"`，所以线上正确的响应**匹配不上**字面的 `"nope"`。

改成 `json.Unmarshal` 进 `errorBody` 再读 `Message` 字段。这不是洁癖：转义层让子串匹配失去意义，而解析出来的字段才是客户端真正读到的东西。

## 两次注入，第二次通过是合理的

```text
把「; this server serves %q」整段去掉     → RED，说消息没给出实际可用的 id
把 %s %s 换成 %s%s（参数还在，位置变了）  → 绿
把参数改成 "" ""                          → RED，说消息没给出方法与路径
```

**中间那次绿是对的**：消息里仍然有方法名和路径，只是顺序变了。守卫断言的是「数据在不在」，不是「模板长什么样」——这条边界划对了，否则任何文案调整都会假红。

第一次注入还踩了一个必须记的坑：我先把格式串里的 `%q` 删掉，`fmt.Sprintf` 的参数变成多余，**包编译不过**，`go test` 跑的是上一次的二进制，报的是旧结果。改成保留参数个数能编译的版本后才看到真正的 RED。这正是 AGENTS.md 那条「注入之后先 `go build`，再跑测试」。

`internal/server` 测试行 15157 → 15211，比例 2.69 → 2.70，合计 81140。

### 两条有测试但断言太弱的错误消息，2026-11-29

上一轮补了两个 404。这轮看同一片区域的另两条，发现它们**有测试但断言的是模板而不是数据**：

```text
messages: []          →  if !strings.Contains(msg, "messages")        // 只查单词
max_tokens: -1        →  code == "invalid_value"                       // 只查错误码
```

第一条的 `"messages"` 在「part without a type」那条错误里也出现，所以把空消息列表改坏成别的消息**照样绿**。第二条更直接：错误码对了，消息里丢掉了 `-1`，一个客户端看不出自己发的值。

## 改法

- `messages: []` 改成断言完整消息 `"messages is required"`，并加上 `Param == "messages"`——SDK 靠 `param` 指向字段，空着就等于没指。
- `max_tokens: -1` 所在的那张表加了一个可选 `message` 字段，只有需要的那行填；断言 `Contains(msg, "-1")`。

两条注入 RED：

```text
消息改成 "max_tokens must not be negative"（丢数字）  → 「does not contain "-1"」
消息改成 "messages are required"                      → want "messages is required"
```

## 三次注入尝试才编译过

第一次改 `"max_tokens must not be negative, got %d", p.maxTokens` → 删掉 `%d` 但留着参数，`go vet` 报 `Sprintf call has arguments but no formatting directives`，**包没有编译过**；第二次改成 `Sprintf("...", -1)` 也一样。第三次换成不带 `Sprintf` 的普通字符串才编译通过、看到真正的 RED。

**这是同一个坑在第三轮里第二次踩到**（上一轮删 `%q` 时也编译不过）。两次的表现完全相同：`go test` 输出 `FAIL [build failed]` 而我先去看断言有没有红。判据：注入后先 `go build ./<pkg>`，不通过就说明注入无效，不是测试无效。

`internal/server` 测试行 15211 → 15227，合计 81156。

### 补上错误码清单的反方向，2026-11-29

上一轮的守卫只查一个方向：代码生产的每个 code 必须在 `doc.go` 里出现。它答不了另一半——**文档列着、代码已经不生产的 code**，那会让客户端作者写一条永远不发的分支，正是「Two more codes」那段当初要修的形状反过来。

补成双向之后遇到两件事：

## 一、整篇扫会把字段名当成 code

第一版把所有 `//` 注释拼起来扫 `[a-z]+_[a-z_]+`，报出 `completion_tokens`、`top_p`、`max_tokens` 三个「文档列了但代码不生产」的 code——它们是**请求字段名**，形状和 code 一样。改成只扫两段清单句（以 `carries a "code":` 与 `from validation, and carry` 开头，各自以句号结尾），两个方向才都落在正确范围里。

## 二、生产的 code 有三种写法，漏了第三种

正向收集原来只认 `newParamError(...)` 和 `Error.Code = "..."`。补反向时暴露出 `invalid_json`、`unsupported_encoding`、`body_too_large` 三个「不生产」，实际是它们走**局部变量**：

```go
code := "invalid_json"
switch {
case errors.Is(err, errUnsupportedEncoding): code = "unsupported_encoding"
case errors.Is(err, errBodyTooLarge):         code = "body_too_large"
}
```

加上 `\bcode\s*(?::=|=)\s*"([a-z_]+)"` 之后三个都对上。**这是「`Field:` 与 `x.Field =` 是两种写法」那条的第三个形态**：同一个事实在代码里有多种拼写，只按最眼熟的那种去扫会把其余判成不存在。

## 三次注入

```text
删掉清单里的 context_length_exceeded   → RED "never names it"
清单里插入 bogus_code                  → RED "no longer produces it"
代码里把 body_too_large 改成 invalid_json → RED "no longer produces it"
```

第二次第一次没红，因为 `sed` 的 pattern `unsupported_parameter,` 在文档里不存在（实际是 `missing_required_parameter, unsupported_parameter,`），改动等于没做——`check-guard` 的退出码 2 就是为这种静默空操作设的，手工 sed 时得自己数命中行数（`grep -c` 确认是 1 才叫打到了）。

`internal/arch` 测试行 8548 → 8601，比例 614.36，合计 81287。

### `tokenize/doc.go` 那段有四个手写数字，一个都没被复算，2026-11-29

```text
Thirty-four families are implemented here, covering all hundred names ...
Sixteen of the thirty-four have a reference table (pre_reference_cases.go, 126 cases)
```

审计里记过「34」被手工核过一次——那次只是因为有人发现它没守卫。另外三个**从没被任何东西算过**。

四个数全部正确（34 / 100 / 16 / 126），守卫现在钉住它们。

## 写这条守卫时数错了三次，每次都是我的正则，不是文档

**一、「16 个族有参考表」量成 14。** 我用的族名正则 `[a-z0-9-]` 不允许下划线，而 `spark2_5` 和 `tiny_aya` 是真实族名。文档对，量错了。

**二、「34 个族」量成 21。** 用 `grep -c` 数 `case pre...:` 的行数。而有些臂写在一行里（`case preA, preB:`），`grep -c` 数的是**行**不是匹配。换成 `grep -o` 立刻得到 34——这就是 AGENTS.md 里「`grep -c` 数的是行数，不是执行次数」那条，换个场景我又踩了一次。

**三、同一个数又量成 79。** 正则改成在整个 `preFamilyOf` 函数体里抓 `pre[A-Z]\w*`，把参数类型 `preType` 和返回的 `preRule` 值也算进去了。改成只扫 **case 标签**才回到 34。

三次的共同点：**被测对象没错，测量方法错了，而错的测量和「确实不符」长得一模一样。** floor check（`families < 30` 就 fail）挡住了前两次，第三次靠读输出里那个 79 发现的。

## 四次注入

```text
Thirty-four → Thirty-five   RED  "not a word this test knows"（wordNumbers 查不到，先报这个）
hundred     → sixty         RED  同上
Sixteen     → Fifteen       RED  同上
126 cases   → 127 cases     RED  "doc.go says 127 reference cases; the code has 126"
```

前三个走的是 `t.Fatalf`「短语不认识」分支而不是「数字不符」分支——守卫仍然红，但**报的是另一件事**。这意味着把 `wordNumbers` 里的映射改错会让这三个数字**完全不被检查**，而不是报错。这是个已知弱点：数字用英文单词写，就没法同时做到「改错时报数字不符」和「改措辞时报读不出来」。

`internal/arch` 测试行 8601 → 8738，比例 624.14，合计 81424。

### 上一轮加的 `errorcodes_test.go` 是重复的，删掉，2026-11-29

`internal/server/server_test.go:10158` 的 `TestEveryErrorCodeIsDocumented` 早就在做同一件事，而且**做得更多**：

|            | 旧测试                                               | 我加的                    |
| ---------- | ---------------------------------------------------- | ------------------------- |
| 收集来源   | `server.go`                                          | 整个 `internal/server` 包 |
| 写法       | `newParamError` / `Error.Code` / `code =` 三种       | 同样三种                  |
| 检查的文档 | `doc.go` **与** `USAGE-VALIDATION.md`                | 只有 `doc.go`             |
| 方向       | 两个方向都有（最后一个循环查「文档列了但代码不发」） | 两个方向都有              |

唯一看似多出来的「扫整个包」没有价值：`grep -l 'newParamError\|Error\.Code' internal/server/*.go` 只命中 `server.go` 一个文件。

**我为什么会写它**：上一轮从「doc.go 的错误码清单」出发，没先 `grep -rn "func Test.*ErrorCode" internal/server/` 就动手。AGENTS.md 里恰好有一条写着这个教训（「判定『这里没有测试』之前，先搜完所有测试文件」），而我自己在上一轮把它复述进了提交信息里，下一轮就违反了。

删掉。`internal/arch` 测试行 8738 → 8609。

## 顺带记一条工具行为

`git rm internal/arch/errorcodes_test.go`、`rm -f` 都报了「执行过」，但文件仍在——两条命令的 `&&` 链在中间失败，退出码没被检查。第三次加 `-v` 与 `echo "rm exit=$?"` 才看见真实结果。**`rm -f` 成功与否不看退出码是看不出来的**，它对不存在的文件也返回 0。判据：删文件后立刻 `test -f` 确认，不要靠命令「没报错」。

### `pre_xcheck.py` 说覆盖四个族，实际是十个，2026-11-29

先跑了三条之前只在 CI 里跑的交叉检查，全部通过：

```text
just xcheck-quant   14 formats, 14 agree, 0 differ, 14750 values   ← 与 AGENTS.md 记录一致
just xcheck-rope    8 cases, 8 agree, 0 differ
just xcheck-pre     10 families, 1200 inputs, 1200 agree, 0 differ
```

读最后一行时注意到 `10 families`，而脚本 docstring 第一段写着「**Four** families are covered: gpt2, llama3, qwen2 and tekken」。

查下去发现**两者说的是不同的事**，但读者不会知道：

- `PATTERNS` 有 6 个键（gpt2、llama3、qwen2、bailingmoe、jais2、tekken）
- `TWO_PASS` 有 4 个键（youtu、tinyaya、superbpe、laguna）
- 合计 10，正是运行时打印的数

「Four families」写于只有那四个的时候，后来加了六个，句子没改。**这是典型的手写快照过期，而唯一的真数只出现在一次运行的最后一行。**

改成点名 10 个并说明分组（6 个单表达式 + 4 个两趟），补 `TestPreCrossCheckDocstringCountsTheFamiliesItCovers`。

## 两次注入

```text
docstring 改回 Four        → RED「says 4; the tables hold 10 (6 single, 4 two-pass)」
往 PATTERNS 加一个假族     → RED「says 10; the tables hold 11」
```

第二个方向重要：**只查文档不够**，往表里加族也会让句子过期，而那是更常见的改动。

## 又一次文件没建成

这轮 `cat > internal/arch/prexcheck_test.go <<'EOF'` 写了两遍都没落盘（`git status` 里没有未跟踪文件），改用 write 工具一次成功。**heredoc 在本会话里已经失败过四次**，判据是写完立刻 `test -f`。

`internal/arch` 测试行 8609 → 8693，比例 620.93，合计 81379。

### 五个交叉检查全部实跑，2026-11-29

上一轮跑了三个，这轮补齐剩下两个，并把五个的结果放在一起：

```text
just xcheck-quant     14 formats, 0 differ, 14750 values
just xcheck-rope      8 cases, 8 agree, 0 differ
just xcheck-pre       10 families, 1200 inputs, 0 differ
just jinja-diff       1016 cases, 1003 agree, 4 diverge by design, 9 refused, 1 skipped
just xcheck-fixture   18 metadata keys, 21 tensors, 0 differences
```

**五个的数都与文档记录一致，没有过期。** `jinja-diff` 那四个数在审计页里出现过四次（1185、1220、1682、2720 行），这次实跑逐字相同。

## `xcheck-fixture` 的两个坑

**一、它要 `bin/orbix` 先存在，而且守卫是硬退出。**

```text
xcheck-fixture: bin/orbix not found; run `just build` first
error: recipe `xcheck-fixture` failed on line 256 with exit code 1
```

这是**守卫正确**的例子：它没有在缺依赖时静默跑出一个「0 差异」——那正是本会话反复记的「什么都没测到时报 ok」。`xcheck-pre`、`xcheck-quant`、`xcheck-rope`、`jinja-diff` 四个都不需要二进制。

**二、两个 fixture 不是同一个东西。**

| 配方                           | 用的是                      | 规模                         |
| ------------------------------ | --------------------------- | ---------------------------- |
| `just xcheck-fixture`          | `gguftest` 的内建小 fixture | 18 个元数据键、**21** 个张量 |
| `just fixture` + `just xcheck` | 生成的合成 checkpoint       | 几 MB、**39** 个张量         |

AGENTS.md 里「39 个张量全对」说的是后者（`just xcheck`），而 `xcheck-fixture` 验的是前者。两个数都对，但读者容易把它们当成同一个文件的两种说法。

## 一次 `just build` 看起来没生效

第一次 `just build` 之后 `bin/orbix` 不存在，再跑一次就有了。那是 `&&` 链前半段的输出被 `tail -1` 吃掉、没有检查退出码。**这类「命令跑了但结果不在」在本会话里已出现多次**，判据统一：跑完 `ls` 一下产物，不看命令是否打印了成功字样。

### `docs/cli.md` 的命令状态列没人复算，2026-11-29

那张表给每个命令标了它出现的版本：`inspect`/`run`/`version` 是 v0.1，`bench` 是 v0.2，`chat`/`serve`/`healthcheck` 是 v0.3。这是读者会据以计划的说法——「我装的这个版本有没有这条命令」——而**没有任何东西核对它**。仓库里只有 `v0.1.0`/`v0.2.0`/`v0.3.0` 三个 tag，表里写的是 `v0.1` 记法，两者都要对得上。

`TestCLIDocCommandStatusesNameRealReleases` 补上：把状态列里的每个版本拿去和 `git tag --list` 比，`v0.1` 认 `v0.1.0`。

## 写这条守卫时整行正则只命中 1/7

第一版用一条正则匹配整行：

```text
(?m)^\| `(orbix [^`]+)` \|[^|]*\| (v[0-9]+\.[0-9]+) +\|$
```

测试报「found 1 rows」。逐行验证发现**只有 `model inspect` 那一行匹配**，其余 6 行都不匹配，而它们的结尾逐字节相同（`| v0.1   |`）。

试了三种修法都不行，最后放弃整行正则，改成 `strings.Split(line, "|")` 取第 2 和第 4 格。**7 行立刻全读到了。**

这件事的教训不是正则写得不对，而是**「1 行」和「模式写坏了」输出长得一样**。floor check（`< 5` 就 fatal）把它们区分开了——如果没有它，这条守卫会对着 1 行报绿，说「所有版本都存在」。

## 三次注入与一个边界

```text
把三个 v0.3 改成 v0.9 → RED，三条都报「no tag v0.9」，证明读到了全部 7 行
删掉 bench 那一行      → 仍然绿（6 行 ≥ 下限）
```

第二条是**已知边界**：这条守卫只管版本号真不真，不管命令有没有被删掉。删命令行由 `TestHelpTextListsEveryDispatchedCommand` 负责。

`internal/arch` 测试行 8693 → 8774，比例 626.71，合计 81460。

### `docs/go127.md` 说「全仓没有具名函数类型」，实际有一处，2026-11-29

那份文档讲 Go 1.27 的第三个语言特性（泛型函数类型推断推广到所有赋值语境）时，结论是「本仓库用不上」，理由是：

> 全仓没有具名函数类型定义（`type X func(...)`），`internal/llama/generate.go` 的 `NextFloat func() float64` 与 `OnToken func(token int32) error` 是结构体字段上的匿名函数类型，不参与泛型推断。

**理由是错的**：全仓有一处具名函数类型，`cmd/orbix/bench_suite_test.go` 的 `writerFunc`。查下去发现写的人只查了生产代码（那里确实 0 处），句子却写成了「全仓」。

结论本身仍然成立——`writerFunc` 不参与泛型推断，所以这个特性确实用不上——但一个用不上的结论不需要错误的理由。

改成区分两句：生产代码里没有，全仓唯一一处是测试里的 `writerFunc`，它不参与推断。

## 守卫查两个方向

`TestGo127DocStatesWhereTheNamedFuncTypeIs` 同时验：

```text
生产代码有 0 处具名函数类型        ← 结论的立足点
测试代码有且仅有 1 处，就是文档点名的那个
```

两次注入 RED：

```text
文档改说 writerFunc2                        → 「no such declaration exists any more」
往 internal/f16/f16.go 加一个 type probeFunc → 「declares 1 named function types」
```

第二条重要：只查文档不够，**往生产代码加一个具名函数类型会让「用不上」这个结论失效**，而那是更可能发生的改动。

`internal/arch` 测试行 8774 → 8891，比例 635.07，合计 81577。

### `go127.md` 里「5 处 errors.As」这个数写了两遍，只守了一处，2026-11-29

那份文档讲迁移到 `encoding/json` v2 时，说 v2 把类型错误换成 `*json.SemanticError`，所以

> 这个仓库有 5 处 `errors.As(err, &te)` 配 `*json.UnmarshalTypeError`……（`server.go:511`、`:525`、`:625`、`:636`、`:2800`）

结尾又说「那 5 处 `errors.As` 的目标类型要一起换」。**同一个数在两句话里各写一遍**，论证因此分两步：第一句给位置，第二句给结论。

先写的守卫只抓第二句（`那 5 处`），把第一句改成 7 处**仍然绿**。改成两处都查之后，两次注入分别红。

## 这条守卫为什么值得有

它守的是一个**与代码行号绑定**的说法。`internal/server/server.go` 里 5 处 `var te *json.UnmarshalTypeError` 的行号写在文档里（511/525/625/636/2800），而没有别的东西核对它们。移动其中一个函数，文档就会指向无关的行，而「5 处」这个数仍然对。

所以守卫查两件事：

```text
两处计数都等于 server.go 里 var x *json.UnmarshalTypeError 的条数
文档引用的每个 :NNNN 行号上确实还有这样一个声明
```

## 三次注入，前两次各命中一句

```text
第一句 5 -> 7     → RED「says 7 errors.As sites ... has 5」
第二句 5 -> 9     → RED「says 9 errors.As sites ... has 5」
:2800 -> :2999    → RED「no *json.UnmarshalTypeError declaration is there any more」
```

前两次分别只命中一句，这正是「同一事实写两遍就守两遍」那条规则的具体例子（AGENTS.md 记的是 `docs/models.md` 与 `architecture-review.md` 各有一份门禁数，这里则是同一文件内两句）。

## 写这条守卫时踩的三个坑

1. **`s[1]` 越界 panic**：`typeCheckSite` 没有捕获组就索引 `s[1]`。改成先算行号。
2. **引用格式有两种**：第一处写 `server.go:511`（路径与行号同一反引号），后面是 `` `:525` `` 独立反引号。只匹配一种会找到 1 处。
3. **`sed` 改不动带反引号的文本**：`s/`:2800`/.../` 命不中，改用 python `str.replace` 才生效。前面几轮也踩过这个，**含反引号的注入一律用 python**。

`internal/arch` 测试行 8891 → 8994，比例 642.43，合计 81680。

### `just cross` 五平台实跑通过，2026-11-29

```text
building bin/orbix-linux-amd64
building bin/orbix-linux-arm64
building bin/orbix-darwin-amd64
building bin/orbix-darwin-arm64
building bin/orbix-windows-amd64.exe
```

逐个读回 `CGO_ENABLED=0` 标记，三个抽查目标（linux/amd64、darwin/arm64、windows/amd64）**各命中 2 处**。这与 `TestAgentsDocCrossTargetCountMatchesTheJustfile`、`TestReleaseWorkflowProducesTheTagsReadmePromises` 的名单一致。

「不能运行的目标也能这样查」——标记写在二进制文件里，读得到。这是 cross-build 这个 job 唯一能对 macos/windows 做的事。

## 本轮顺带核对的三处

1. **哨兵错误都有真实返回点。** 全仓 4 个 `errors.New` 哨兵：`gguf.ErrNoTensor`（上一轮补的 `%w`）、`llama.ErrPoolExhausted`、`engine.ErrPoolExhausted`、`engine.ErrQueueFull`。后三个都在生产路径上返回，且都有 `errors.Is` 消费方；`engine.ErrPoolExhausted` 与 `llama.ErrPoolExhausted` 是从两层同名哨兵，`engine.go:694` 让两个都能命中，`engine_test.go:3468` 与 `:3472` 分别断言，这是有意设计而不是漏写。

2. **README 的 `At a glance` 表逐行可核对。** 其中「binary16, every one of the 65,536 patterns」对应 `f16_test.go:234` 的 `for h := range 0x10000`，穷举测试真实存在。

3. **没有 `TODO`/`FIXME`/`XXX`/`HACK` 遗留标记**（唯一命中的是 `render.go:363` 注释正文里的单词）。

## 一次 `&&` 链导致的静默失败

`for f in ...; do ...; done && just clean` 这条链里，`grep -c` 对不存在的文件返回 1，于是整条 `&&` 短路，`just clean` 没跑。`bin/` 于是留着五个交叉编译产物，下一轮 `ls bin/` 才发现。

**判据：清理命令单独一条，不挂在 `for` 循环后面。**

### 14750 这条守卫复算了格式数，但块数是手写的，2026-11-29

`TestAgentDocQuantCrossCheckCountMatchesTheCorpus` 会从 `qdump_test.go` 的表里读每个格式的 `blockSize`，乘以块数得到总值，再和 AGENTS.md 的「14750」比。公式那一半是真复算，另一半不是：

```go
const blocksPerFormat = 2 + 8 // the arithmetic run plus the eight seeded blocks
```

`2` 和 `8` 是**写下来的**。对着 `qdump_test.go` 核过，它们确实等于那里两处 `make([]byte, f.size*N)` 的乘数（第 79 行 `*2`、第 86 行 `*8`），所以数没错——但哪天有人把随机语料从八块改成九块，守卫会继续用 10 算，然后报「文档说 14750，14 × 10 = 14750」，**绿着**。

这正是 AGENTS.md 那条「测试和被测代码引同一个常量，把常量改成错误值两边一起变」的变体：这里不是两边一起变，而是一边变了另一边不动，结果**恰好也一致**。

## 改成从代码里读

```go
blocksPerFormat := 0
for _, b := range quantBlockCount.FindAllStringSubmatch(string(src), -1) {
	blocksPerFormat += archAtoi(t, b[1])
}
```

`quantBlockCount` 抓 `f\.size\*(\d+)`，把两处乘数相加。加一条下限（`< 2` 就 fatal），否则正则落空时 `blocksPerFormat` 是 0，乘积变成 0，报「文档说 14750，14 × 10 = 0」，看起来像文档错。

## 一次注入，改前改后结果不同

```text
qdump_test.go 的 f.size*8 改成 *9   → RED「14 formats x 11 blocks gives 16225」
```

改之前那版对着同一个注入是**绿的**（它仍然用 2+8=10，而 14750/14/10 正好等于表里的 blockSize 和，所以算出来还是 14750）。

`internal/arch` 测试行 8994 → 9009，比例 643.50，合计 81695。

### 八个命令逐个跑 `-h`，外加两条真实行为，2026-11-29

AGENTS.md 的依赖表里说 CLI 有 **8** 个命令（`run`/`bench`/`chat`/`serve`/`healthcheck`/`model`/`version`/`help`），这个数有守卫。守卫查的是 `main.go` 的 dispatch 与文档是否一致——它不证明每条命令真能跑起来。

```text
run bench chat serve healthcheck model version help   → 八个全部 exit 0
```

再验两条不是「打印帮助」的行为：

```text
$ orbix version --json
{
  "version": "v0.3.0-446-g4bd7b7c",
  "commit": "4bd7b7c",
  ...

$ orbix healthcheck --addr 127.0.0.1:19999
orbix: healthcheck: --addr is a base URL such as http://127.0.0.1:8080, got
"127.0.0.1:19999"; the bare host:port that serve accepts is not a URL
```

第二条值得单独说：它**没有**只说「invalid addr」，而是点出 `serve` 接受的那种写法在这里不成立，并给出一个能照抄的例子。`serve` 与 `healthcheck` 的 `--addr` 语义不同（一个要监听地址，一个要 URL），这个差异只有踩过的人知道，消息把差异写出来了。

## 一个我原以为能用的统计方法不成立

先想用 `grep -rl "orbix <cmd>" cmd/orbix/*_test.go` 数每个命令的测试覆盖，结果八个里七个是 0。**那个数是假的**：测试把命令名作为字符串参数传给 dispatch 函数，不会出现 `case "<cmd>":` 这种形式。

改成实际运行每个子命令才得到真结果。这与 AGENTS.md 里「数行不是数事件」那条同源——**grep 命中的是某种拼写，不是某种行为**。

### `.cz.toml` 的 version 没人核对，而 `cz bump` 正是从它算下一版的，2026-11-29

`just release-preview` 实跑输出：

```text
cz bump --dry-run --yes
bump: version 0.3.0 -> 0.4.0
tag to create: v0.4.0
increment detected: MINOR
```

这次是对的：最新 tag 是 `v0.3.0`，`.cz.toml` 里 `version = "0.3.0"`，两者一致，所以从 0.3.0 出发算出 0.4.0。

**但没有任何东西核对这一致性。** `.cz.toml` 在 `justscripts_test.go:55` 只是作为「配置文件存在」被检查，`version` 字段本身没有守卫。如果它停在 0.2.0，`cz bump` 会算出 0.3.0 而已有的 tag 就是 v0.3.0——预览和实际发布对不上，而全部测试是绿的。

发布号在三个地方各写一份：`.cz.toml` 的 `version`、`CHANGELOG.md` 的标题、README 的容器示例。后两个已有守卫（`TestChangelogHeaderNamesTheNewestRelease`、`TestReadmeContainerTagIsARelease`），第一个没有。

## 顺带守住 `major_version_zero`

同一份配置里 `major_version_zero = true` 决定 0.x 期间 `feat` 只升 MINOR（0.3.0 → 0.4.0，而不是 1.0.0）。翻成 false 会让下一次 `feat` 直接变 v1.0.0，而**没有任何测试会因此失败**——`release-preview` 的输出不对，但它不进门槛。

守卫因此查两件事：

```text
.cz.toml 的 version == 最新 tag 去掉 v 前缀
major_version_zero = true 仍然在
```

## 两次注入，一次改版本一次改语义

```text
version 改成 0.2.0            → RED「newest tag is v0.3.0」
major_version_zero = false    → RED「no longer sets major_version_zero」
```

排序按 semver 而不是字符串，这样 `v0.10.0` 会正确地排在 `v0.9.0` 之后——字符串排序会把 0.10.0 判成更旧。

`internal/arch` 测试行 9009 → 9140，比例 652.86，合计 81826。

### 「已发布哪些 tag」这句话写在三份文档里，一份都没有守卫，2026-11-29

三份文档各自需要读者知道哪些版本标记是历史、哪些是计划：

```text
docs/models.md:4    Three have been tagged -- `v0.1.0`, `v0.2.0` and `v0.3.0` --
docs/cli.md:52      Three have been tagged (`v0.1.0`, `v0.2.0`, `v0.3.0`)
docs/performance.md:329  Three of them are tagged -- `v0.1.0`, `v0.2.0`, `v0.3.0` --
```

三处都对，但**一处守卫都没有**。README 那一个 tag 有 `TestReadmeContainerTagIsARelease`，`.cz.toml` 的版本号有 `TestCzVersionMatchesTheNewestTag`，这两条都不看这三份清单。打 `v0.4.0` 时三处会同时过期，而全部测试仍然绿。

`TestDocsAgreeOnWhichReleasesAreTagged` 补上：名字集合与 `git tag --list` 逐字比对，计数词也与实际个数比对。

## 三份文档的句式不同，这是第二个坑

`models.md` 与 `cli.md` 是「Three **have been** tagged」，`performance.md` 是「Three **of them are** tagged」。第一版正则只匹配前一种，`performance.md` 报「no longer states ... in the form this test reads」——那**不是**文档错了，是模式覆盖不全。

两条路径合进一个 alternation 之后三份都读到。这与前面几轮「测量方法挡住被测对象」同源：一条「读不出来」的消息，先怀疑模式。

## 第三个坑：`FindAllString` 会把反引号一起带出来

`tagInProse` 是 `` `(v[0-9]+\.[0-9]+\.[0-9]+)` ``，反过来写的是 `` `v0.1.0` `` 带反引号。第一次比对得到 `[`v0.1.0` `v0.2.0` `v0.3.0`]` vs `[v0.1.0 v0.2.0 v0.3.0]`，**看起来像文档错了**，实际是我取了 `FindAllString` 而不是 `FindAllStringSubmatch`。

## 两次注入，名字与计数各一次

```text
models.md 的 v0.3.0 改成 v0.9.9   → RED「repository has [v0.1.0 v0.2.0 v0.3.0]」
cli.md 的 Three 改成 Four         → RED「says Four releases are tagged」
```

后两次是同一模式的两个方向（名字、计数），都红。

`internal/arch` 测试行 9140 → 9227，比例 659.07，合计 81913；`t.Skip` 计数 68/27 → 69/28。

### CHANGELOG 的每个已发布 tag 都有章节，这件事没人查，2026-11-29

发布号有三处守卫了（`.cz.toml` 的 version、README 的容器 tag、三份文档的 tag 清单），加上 `TestChangelogHeaderNamesTheNewestRelease`——但那条**只看最新 tag 与开头段落**。

没有人查：**每个已打的 tag 在 CHANGELOG 里是否真有对应章节**。删掉 `## v0.2.0` 那一节，或者漏写一个中间版本，全部测试仍然绿，而 CHANGELOG 就不再是完整历史。事后从 commit 里补回一段发布说明，比重写一行 version 难得多。

`TestEveryTagHasItsOwnChangelogSection` 补上，两个方向：

```text
tag 有、章节没有        → 错（历史缺页）
章节有、比第一个 tag 更旧 → 错（声称一个从未发布的版本）
```

**章节有、tag 还没有**是允许的：`cz bump` 先写 CHANGELOG 再打 tag，两者之间那个状态是正常的，所以不报错。

两次注入：

```text
删掉 v0.2.0 那一节       → RED「CHANGELOG.md has no section for v0.2.0, which is tagged」
末尾加一个 v0.0.9 节     → RED「older than v0.1.0, the first tag」
```

## 章节正则要求日期

`^## (v\d+\.\d+\.\d+) \(\d{4}-\d{2}-\d{2}\)$` —— 日期是必需的，不是装饰。它把「已发布」的章节与将来可能加的 `## Unreleased` 分开：后者没有日期，也不该被当成一个发布版本的章节。

`internal/arch` 测试行 9227 → 9293，比例 663.79，合计 81979；`t.Skip` 69/28 → 70/29。

### 没有任何门槛看 Python，而七个交叉检查脚本都是 Python，2026-11-29

`just check` 是 vet + test + lint + gofmt，全在 Go 上；`just hooks` 管 YAML/TOML/JSON 与空白。
`scripts/*.py` 七个脚本**一个字节都没被检查过语法**：

```text
fixture_xcheck  gguf_xcheck  hf_to_gguf  jinja_diff
pre_xcheck      quant_xcheck rope_xcheck
```

其中五个是审计里反复引用的交叉检查。语法错误只会在有人真跑那条配方时暴露——而「只在有人跑的时候才暴露」正是这份文档记了一整节的那类失效。

`TestScriptsParse` 用 `python3 -m py_compile` 逐个解析。**不执行**：这些脚本要模型文件或网络，跑起来会把门槛绑到它不该依赖的东西上；解析是能无条件检查的那部分。

注入：往 `rope_xcheck.py` 末尾追加 `def broken(:` → RED「rope_xcheck.py does not parse」。

## 三处细节

1. **没有 python3 就跳过**，不失败。脚本是通过 `uv run` 跑的，它自带解释器；一个没有裸 `python3` 的 checkout 仍然是好的，只是这件便宜的事做不了。跳过比让贡献者以为自己环境坏了准确。
2. **`py_compile` 会留下 `scripts/__pycache__`**，测试末尾 `RemoveAll` 掉。留下它会让跑完测试的工作区变脏，而变脏的门槛迟早被关掉。
3. **下限 `len(files) < 5`** —— 目录改名或脚本被删时，这条守卫要报「读不到」，而不是对着零个文件报绿。

`internal/arch` 测试行 9293 → 9360，比例 668.57，合计 82046；`t.Skip` 70/29 → 71/30。

## 同一轮里一次范围错误

先跑 `grep -c <script> justfile .github/workflows/*.yml`，`hf_to_gguf.py` 得 0，几乎要判它孤儿。实际它在 `docs/models.md` 里被引用四次，包括一条完整的复现命令（`hf_to_gguf.py <src> <out>` 与脚本读的 `sys.argv[1]`/`sys.argv[2]` 对得上）。

**搜索范围只有 justfile 和 workflow，而文档也是消费者。** 这是 AGENTS.md 那条「范围错误的输出和确实没有长得一模一样」的又一次具体形态。

### `_, _ = arch, f`：`LoadConfig` 拆分时留下的五处空操作，2026-11-30

`c7520a0` 把 `LoadConfig` 拆成六个命名阶段时，五个阶段函数开头各留了一行：

```go
func (p configParser) headGeometry(cfg *Config) error {
	arch, f := p.arch, p.file
	_, _ = arch, f          // ← 空操作
	// ...下面每一行都在用 arch 和 f
```

`_, _ = arch, f` 把一个已经声明并会被使用的变量再赋值给空标识符，编译后完全消失，读起来
却像在抑制「声明未使用」。**它抑制的是一个不存在的问题**：这五处紧接着都用了 `arch` 和 `f`。
第六个阶段 `localLayers` 没有这一行——它直接使用两个变量，说明这行为从来不是必需的模式。

删掉五行之后 `go build` 报 `config.go:794: declared and not used: arch`，暴露出第六处：
`vocabulary` 里 `arch` 真的没被用，是这行空操作在替它挡住编译器。那一段的注释也一并过时了——
它说「arch 和 f are aliased here because this stage mixes both namespaces」，而这个阶段只读
`f`（词表来自张量、特殊 token 来自 `tokenizer.ggml.*`，两者都不看架构名）。改成一个 `f := p.file`
加一句说明它为什么绕过 `p.get`。

**这类残留为什么值得单独记：它不触发任何门槛，而且这是实测的，不是推断的。** 把
`_, _ = arch, f` 加回 `headGeometry` 之后跑 `just lint`，输出 `0 issues`。再狠一点：让 `arch`
在加了这行之后确实不被使用（这正是 `vocabulary` 删掉空操作后编译器报的那个错），同时把空操作
留着，`go build` 与 `just lint` 同样都过。`.golangci.yml` 是 `default: standard`，不含
`ineffassign`，而 `unused` 在 `_ = x` 这里看到的一次引用就满足了它。删掉这五行之前 vet、lint、
测试全绿，删掉之后也全绿——**唯一的信号是读代码时那行说不通**。

判据：一个 `_ = x` 只有在两种情况下成立，一是真在丢弃一个会返回错误或值的调用结果
（`_ = f.Close()`），二是显式标明某个参数或变量有意不用。给它挂一个下一秒就被读的变量，
它不是抑制警告，是把警告藏起来。

顺带记一条工具行为：`rg '^func [A-Z]'` 之类的形状搜索找不到这类东西，因为它在函数体里且不带
任何可搜索的语义。这一处是靠 `rg '_ = '` 逐条读出来的，十二条命中里十一是合理的
（`Close`、`Fprintln`、`release`），第十二条是这五处里的第一处。

`internal/llama` 代码行 5123 → 5119，比例 2.90（14853/5119 仍是 2.90），合计 30752 → 30748。

### 七处文档注释粘到了下一个函数头上，2026-11-30

一个函数被删、被合并或被移到别处时，它的文档注释可能留在原地，于是下一段 `func` 顶上了两段
说明。七处都是同一个形状，**注释本身没写错，只是挂错了函数**：

| 文件                        | 注释描述的是                    | 实际挂到了       |
| --------------------------- | ------------------------------- | ---------------- |
| `internal/tokenize/pre.go`  | `splitRunsOf`                   | `prevRuneStart`  |
| `internal/server/server.go` | `cutAtStop`                     | `safePrefixLen`  |
| `internal/server/server.go` | `stopTokenIDs`（60 行外的方法） | `safePrefixLen`  |
| `cmd/orbix/serve.go`        | `contiguousMemoryNote`          | `chatFormatNote` |
| `cmd/orbix/bench_suite.go`  | `runSuite`                      | `rowNote`        |
| `internal/chat/parse.go`    | `parseFor`                      | `forNames`       |
| `internal/server/server.go` | `paramError.Error`              | `isNumberType`   |

`splitRunsOf`、`cutAtStop`、`stopTokenIDs`、`contiguousMemoryNote`、`runSuite`、`parseFor`、
`paramError.Error` 七个函数**完全没有（或只剩一行）文档注释**，因为它们的那段被上面那个函数占着——读者看到的是「一个函数有两段
说明，下一个函数什么都没有」，而 `go doc` 会把错误的说明归到错误的函数上。

## 怎么找到的

按 Go 惯例，一个函数的文档注释以函数名开头。判据是：**紧邻 `func F` 的注释块，首行应该以 F
开头**。不满足时报出来，再逐个读。

第一版按「注释块的最后一行」看，报了 200 多处——因为多段注释本来就以句子结尾，这是正常的。
改成「首行」之后降到 14 个，其中 7 个是真粘连、7 个是首行提到别的函数作对比的正常写法
（"It is shapeName plus the one case shapeName does not cover"）。**判据的选择比判据的执行更
重要**：两种写法都满足「不以函数名开头」，区别只有读一遍才看得出来。

## 这处为什么值得修而不只是记

`go doc` 与编辑器悬停都按这条规则取注释。挂错之后，`go doc safePrefixLen` 会先讲一段
`cutAtStop` 的语义再讲自己，而 `go doc cutAtStop` 什么都不给。这不是风格问题：`cutAtStop` 的
「earliest match wins」是 stop 列表的关键行为，读者在它的文档里找不到。

**修法只能是移动，不能重写。** 四段被粘的注释都完整（有函数名开头、有理由、有测量），所以
把上半段剪下来贴回它描述的那个函数即可。只有 `vocabulary` 那段是例外——上一轮删空操作时发现
它描述的行为本身也过时了（说「mixes both namespaces」而它只读 `f`），那次是重写。

顺带核了两个数：删注释让 `internal/tokenize` 从 4900 行降到 4898，尺寸表守卫与 observation 守卫
立刻报红（前者说 tokenize 行不符，后者说 8647 应为 8645），改完都对上了。**断行会把一个测试名
拆成两个**：这里原本在连字符后面换行，守卫报出「cites 前半截, which no _test.go file defines」——
它读对了，是我把名字拆开了。换行只该落在空格处，不能在标识符内部。

### 五个「有赋值、没读取」的结构体字段，2026-11-30

判据是：一个字段在构造处被赋值，而全仓没有任何一处读它。编译器不报错（字段本来就可以只写不读），
测试也不会失败——除了 `Template.source` 那条注释，没有任何东西暗示这里少了什么。

| 类型             | 字段        | 它声称的用途                               | 实际情况                                  |
| ---------------- | ----------- | ------------------------------------------ | ----------------------------------------- |
| `cli.serveFlags` | `logFormat` | 传给 `validateServeFlags`                  | 该函数不读它；`cmdServe` 直接用 flag 变量 |
| `cli.serveFlags` | `policy`    | 同上                                       | 同上                                      |
| `chat.Template`  | `source`    | 「保留给错误消息，让失败能指出是哪个模板」 | 没有任何错误消息读它                      |
| `quant.Loader`   | `path`      | 报错时指明文件                             | 所有错误只提张量名                        |
| `cli.modelFiles` | `path`      | 同上                                       | 同上                                      |

`Template.source` 是这五个里最值得单独记的：**它的注释在为一件不存在的功能辩护**。一段「为什么
保留这个字段」的说明会让人跳过它，比完全没注释更难发现。而且 `Template` 每个 checkpoint 一个、
在引擎生命周期内常驻，等于一直留着一整份模板文本。

`serveFlags` 的两个能藏住，是因为 `serve_test.go` 的基线也设了 `policy`——**测试里的赋值让字段
看起来还活着**。删掉时那个赋值也必须一起删，否则编译不过，这是唯一的提示。

## 两次没做成的

**`attentionParams(cfg, l)` 的 `l`** 删掉了，但方法值得记：真正随层变化的是 window，而那个已经
拆到 `windowFor(cfg, l)` 里，`l` 在那里被使用。两个函数挨着，一个用一个不用，很容易看成「都该用」。
三个生产调用点加五个测试调用点都传 `l`，这使它看起来像接口的一部分。

**`engine.cancelled()` 的 nil 守卫**没有删。先试的是给 `TestNilCancelNeverFires` 补一条直接断言，
想让它有判别力——注入验证（去掉 nil 守卫后重跑）显示新断言照样通过，因为它验的是 Go 语言行为：
nil channel 在 select 里永远不 ready，`default` 直接返回 false。这条改动整体撤销，没有提交。
最后只改注释，说明守卫是冗余的、删掉后全套测试仍绿（实测），保留是因为它把规则写在函数开头。
