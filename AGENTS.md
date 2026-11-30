# AGENTS.md — Orbix 仓库约定

本仓是纯 Go 的 LLM 推理引擎，从 GGUF 到 OpenAI 兼容服务逐层实现。这里是给 agent 的仓库级补充；跨仓的个人习惯见 `~/.agents/AGENTS.md`，冲突时本文件优先。

## 硬约束

- **NEVER** 引入 CGo。`CGO_ENABLED=0` 是唯一支持的构建方式，`import "C"` 直接拒绝。
- **NEVER** 为了对齐 llama.cpp 的数值而引入 C 依赖；参考实现必须能在纯 Go 下读懂。
- 依赖方向只能向下：kernel 不 import scheduler，scheduler 不 import server。这条由 `internal/arch/layers_test.go` 强制——它遍历每个 internal 包的**非测试**文件，遇到层级表判定为反向或同层的边就失败。新包必须加进 `layer` 表，否则守卫报「not in the layer table」而不是静默跳过；某个边确实需要例外时写进 `allowed` 并给出理由。
- 模型文件（`*.gguf`）不进仓库，测试用合成 fixture。

## 入口

命令一律走 justfile，不另起入口。配方清单、参数和每条的用途由 `just --list` 给出，本文件不抄第二份。

门槛：`just check`（vet + test + lint + gofmt）、`just docs`（Markdown）、`just hooks`（非 Go 文件的
空白与语法）。动到非 Go 文件加跑 `hooks`，动到 Markdown 加跑 `docs`。

几个容易踩的点：

- **`just hooks` 会改写文件**（`rumdl --fix`、`end-of-file-fixer`、`mixed-line-ending`），改完以非零
  码退出。所以 `just docs` 红了之后跑 `hooks`，文件可能已被改好，要重新 `git add`。逐条看过再决定
  要不要，比盲信自动修复安全——`rumdl fmt` 也会重排表格对齐。
- **提交钩子要 `prek install` 装一次**。`commitizen` 钩子只看写下的那一条，`just commits` 检查一整段；
  `prek run --all-files` 不触发 commit-msg 阶段，两条路不能互相替代。
- **`just fuzz` 不进 `check`**（按时间跑），但 seed corpus 由 `just test` 重放，修好的崩溃会一直防住回归。
- 配置单一事实源：`go.mod`、`.golangci.yml`、`.rumdl.toml`、`.pre-commit-config.yaml`、`.gitattributes`、
  `.editorconfig`、`justfile`、`.cz.toml`、CI 的两个 workflow。

CI 调用 just 配方，不另写 `go build`。十三个 job 各自验证一件事，分工与四处例外见
`docs/architecture-review.md`「CI 的十三个 job 各自验证什么」。

## 目录

```text
cmd/orbix/          CLI 入口：参数解析、输出渲染
internal/gguf/      GGUF 容器解析：头部、元数据、张量目录、张量数据
internal/f16/       binary16 与 float32 互转（量化 scale 的基础）
internal/quant/     反量化：F32/F16/BF16/Q4_0/Q8_0 + 张量加载器
internal/kernel/    参考算子：matmul / RMSNorm / softmax / SiLU
internal/tokenize/  SentencePiece 分词，对齐 llama.cpp 的 SPM 实现
internal/llama/     Llama 架构：超参数校验、RoPE、KV cache、前向推理、采样
internal/engine/    调度：批量 prefill、批量 decode、每序列独立 logits 与 KV cache
internal/server/    HTTP：OpenAI 兼容 API、SSE 流式、断连取消、Prometheus /metrics
internal/otel/      OTLP/HTTP+JSON 追踪导出，不依赖 SDK
internal/gguftest/  合成 GGUF fixture：几 KB 的完整可跑模型，供各包测试使用
internal/<层>/      后续层按 README 的阅读顺序添加
```

## 分层与阅读顺序

README 承诺每层都有 `doc.go` 解释概念和设计取舍。新增包时必须写 `doc.go`，讲清"这一层在推理里负责什么"，而不是复述代码。

顺序：GGUF → kernels → KV cache → scheduler → server。新代码顺着这个顺序加，上层可以依赖下层。

## Go 版本与现代化写法

`go.mod` 声明 `go 1.27.0`，工具链低于 1.27 无法构建。用不上旧写法的地方就用新特性：

- **泛型方法**（Go 1.27 新增）：替代 `(T, bool)` 一族的访问器。见 `gguf.File.Get[T]` / `GetArray[T]`，由目标类型选择转换，越界或类型不符返回 `false`。
- **`iter.Seq` / `iter.Seq2`**：遍历用迭代器。`File.All()` 按 key 排序产出 `(string, Value)`，`File.Tensors()` 按文件顺序产出 `TensorInfo`；需要 `len` 时用 `TensorCount()` / `MetadataCount()`，不要为了 `len` 退回返回切片。
- **`slices` / `maps`**：排序、查找、转换用泛型版本。`slices.Sorted(maps.Keys(m))` 替掉"收集 key + sort.Strings"，`slices.SortFunc` 替掉 `sort.Slice`。
- **`strings.CutLast`**（Go 1.27 新增）：切最后一个分隔符用 `CutLast`，不要手算索引。
- **`sync.WaitGroup.Go`**（Go 1.25）：并发任务用 `wg.Go(fn)`，不需要 `wg.Add(1)` + `defer wg.Done()`。并发必须有界，用带缓冲 channel 当信号量，不做无界 fan-out。
- 能用的还有 `min` / `max` 内建、`for range N`、泛型容器。

新增普通访问器时先想想能否用 `Get[T]`；只有需要"缺失时返回默认值"这类语义时才另写方法，并在注释里说明原因。

## 代码风格

- 注释、日志、报错信息用英文，只解释非显而易见的约束和原因，不复述签名。
- 错误返回带上下文：`fmt.Errorf("gguf: read %q: %w", key, err)`，不吞异常。
- 数值常量（量化块大小、字节数）必须在测试里用独立的算术复算一遍，防止抄错后只在推理出垃圾输出时才暴露。
- 解析器遇到未知枚举值要如实报告类型，不猜、不静默跳过。

## 测试

- 单元测试不依赖网络和真实模型文件。要跑推理就用 `internal/gguftest` 造 fixture，按需选 `NoEOS`
  与 `ContextLen`，别靠猜 token 数。断言写相对关系（等待多久、轮次多少），不写某个 checkpoint 的绝对值。
- 解析器的错误路径要测：截断、幻数错误、版本不符、越界张量。
- 覆盖率按**包**看，不按仓库看。`go test -cover ./pkg` 只 instrument 自己，别的包的测试调过来的代码
  仍显示 0%。判断真缺口要问「这个函数有没有生产调用方」，不是「这个数字是不是 0」。丢 0% 之前先跑
  `just coverage`，并确认那个包是不是只低在没设 checkpoint 上。
- 剩下的低覆盖多半是**防御性分支**，不为它伪造内部状态去凑数。判「不可达」要看**函数的参数**，
  不要凭调用链推断；真正够不到的只有从内部状态派生、且没有调用方的条件。
- **注入之后先 `go build` 再跑测试**，否则读的是上一次的二进制。注入的东西必须能被观测到才算生效。
- 有些改动在测试层面不可观测，这时**不要**写一条「通过但无判别力」的测试，改为在代码注释里说明
  为什么没有测试。留一条为错的理由通过的测试比没有更糟。
- 断言错误消息时断言**消息里的数据**（数字、上限、原因短语、计数），不要断言它周围的模板文字。
- 新增测试前先搜完所有测试文件：`grep -rn "func Test" <包>` 列出测试名，按被测函数与断言性质筛。
  判定「这里没有测试」之前，说得出这条命令看过哪些路径。
- 细节与失败案例见 `docs/architecture-review.md`「测试方法的几次教训」一节。

## 文档
- README 是门面和索引，权威正文放在各包 `doc.go`。
- README 里承诺的 CLI 命令和 just 配方必须真的可用；改接口时同步更新 README。
- Markdown 过 `rumdl check`，表格用对齐样式。

### 数字要有人复算，否则会静默过期

文档里的**稳定事实**（有几个 job、几条门禁、几处 skip、长函数清单）必须有测试复算，**快照**（覆盖率、吞吐、内存）不设守卫但要写明它是快照、以及复算命令。

这条不是洁癖：2026-11 一次会话里，同一份 `docs/architecture-review.md` 有三处独立过期——长函数清单（19→20，漏了 `parsePostfix`）、门禁数（11→14，四个变量在表格里而 `grep Getenv` 搜不到）、覆盖率（chat 93.4%→92.2%）。外加 `AGENTS.md` 自己的 job 数（9→10→11）和 `scripts/jinja_diff.py` 的期望表。**每一处都是「没人跑那条命令」，不是「跑错了」。**

守在哪一层有讲究：

- 能跑工具的，就调工具。`TestArchitectureReviewLongFunctionCountsMatchTheCode` 直接 `go run ./scripts/count.go -long`，文档的复算命令与守卫是同一条，不会各说各话。
- 数字和名单都要守。只比数字时，删掉一个名字数字不变；只比名单时，数字改了名字没改。两者都查才抓得住。
- 同一事实写在两份文档里，两份都要守。`docs/models.md` 的门禁表一直有守卫，`architecture-review.md` 那句话当时没有，于是后者烂了三次；现在两边都有（`TestArchitectureReviewStatesTheSameGateCount`、`TestArchitectureReviewStatesTheSkipCounts`），补守卫时顺手把「这份文档里的数字没有守卫」那句也改成了事实。
- 守卫只覆盖能机械判定的部分。哪些函数该拆、哪个 job 验证什么，是判断，写进注释让人读，别假装能测。
- 守卫要在文档被**改写**时报「这条测试读不出那个数了」，而不只是报数字不符——否则下次重构文档时，守卫自己先失效。

### 守卫自己会失效，而且失效时不出声

上面那条讲的是数字过期。更麻烦的是守卫过期：它还在跑、还是绿的，但它已经不看原来那件事了。2026-11-28 一轮会话里出现六次，每次都是靠**故意把文档改错再看守卫红不红**发现的：

- **前提变了就自己跳过。** `TestDocsExplainTheirVersionMarkers` 原来在「仓库没有 tag」时检查文档里的版本号是计划，写完直接 `if len(tags) > 0 { t.Skip(...) }`。这个仓打了三个 tag，于是它从第一个 tag 起就不再检查，而两份文档一直写着「no release has been tagged yet」。跳过信息里甚至写着「the markers are now history and could be checked against the tag list」——它知道自己该改成什么，但选择了不做。**前提变化时应该改成新的检查，不是关掉旧的。**
- **只守了行，没守合计。** 尺寸表逐行比对代码，`**合计**` 行因为不带包名被 `sizeTableRows` 跳过。改一行之后合计停在上一次的读数上，而所有行都是对的。`TestArchitectureReviewSizeTableTotalsAreSummed` 补上之后立刻又红了一次——那次是补它的这个测试让 `internal/arch` 自己的行变长。
- **合计只守了两格，另外两格一样会过期。** 上一条的守卫只复算代码行与测试行，`顶层函数` 与 `测试/代码` 两格没有任何测试读。2026-11-28 复算发现它们早错了：顶层函数写 448，13 行加起来 451；比例写 2.32，同行两数相除是 2.35。两处都是没人算的，不是当天改坏的。现在五格全查，比例按同行两格重算，逐格注入五次都红。
- **只守名字，不守参数。** 一条只查「配方被提到过」的守卫，遇到把参数写成大写 `FILE`/`PKG` 也算「提到了」，而实际参数是位置参数 `file`/`pkg`，照抄得到 `no such file`。
- **守卫里写了恒真的条件。** 上一条的守卫第一版用 `strings.CutSuffix(arg, "")` 判断参数是不是 `NAME=value`，而它永远返回 `(arg, true)`，于是所有比较都被 `continue` 跳过——守卫对刚写下的错误文本报绿。
- **测量方法挡住了被测对象。** `go test -cover ./pkg` 只 instrument 自己，被别的包调用的函数显示 0%。`llama` 的 `DefaultBlockSize` 就是如此，而「`llama` 已无 0% 函数」这句话正是用这个测量得出的。`just coverage` 用 `-coverpkg=./...` 给出另一个数。
- **数字从没被任何一个工具算出来。** `AGENTS.md` 说 xcheck-quant 对照 17770 个值，脚本只打印逐格式的行和一个不含总数的汇总，实测是 14750。那个数是写的人自己加的。

判据：**每加一条守卫，立刻把文档改成它该抓的错误值，确认它真的红。** 这跟代码注入是同一条规则，但守卫有个额外陷阱——它对错误值绿有两种原因（没判别力，或那条分支根本没走到），而代码注入至少还能靠 `git diff` 确认打到了目标。这一步花不到一分钟，上面六次里没有一次是靠读代码发现的。

还要给守卫留退路说明：**一条对着错误值仍然绿的守卫，必须写清为什么**（分支不可达、等价变异、或已在别处覆盖）。反例同样值得记：`emit` 曾被记成「5 个存活，都在 cancel/deadline 臂上」，一篇文档还替它写了「这条分支没法测」，而 2026-11-29 实测那三处都是缺用例。**没读过的存活位点**一定是没查过的角落——读过之后说「不可测」，也要有证据。

设计守则时同时想清楚它**不该**覆盖什么。覆盖率快照就不该有守卫：它每次都变，守卫会在无关提交上变红，然后被习惯性跳过——那比没有守卫更糟。

## 依赖

外部依赖可用，逐个判断，不是禁令。`go.mod` 目前没有 require 行，这是结论不是前提：每一处被考虑过的依赖都记录在下面的表里，包括没被采用的。

判断标准：**这个库替我们承担的复杂度，是否大于它自身的复杂度**。四条参照：

1. 标准库已经覆盖的，用标准库。`flag`、`encoding/json`、`net/http`、`crypto/rand` 覆盖了 CLI 参数、GGUF 中的 JSON、HTTP 服务端和追踪 id。
2. 库的能力要有实际去处。viper 的价值在多格式配置文件和配置来源合并；本项目只有 `ORBIX_MODEL` 一个环境变量、没有配置文件，引入它等于让库承担它无从发挥的工作。
3. 规模匹配。**8** 个命令（`run`/`bench`/`chat`/`serve`/`healthcheck`/`model`/`version`/`help`）、**4087** 行非测试代码的 CLI 不需要命令树框架；`serve` 的 13 个 flag 是单命令最多的一处。命令数或单命令参数数显著增长时重新评估。复算史见 `docs/architecture-review.md`「CLI 体量的复算史」。

4. 维护状态看**默认分支的最新提交**，不看 `pushed_at`（它会被无关推送刷新）。2026-11 核对：

   | 库 | 最新提交 | 判断 |
   | --- | --- | --- |
   | `urfave/cli` | 2026-11（v3.14.0） | 活跃 |
   | `kong` | 2026-11 | 活跃 |
   | `spf13/cobra` | 2026-07 | 四个月无提交，放缓 |
   | `spf13/viper` | 2025-10 | 十三个月无提交，停滞 |

   cobra 与 viper 都是成熟稳定的库，低提交量本身不等于不可用；但「最近在动」要求这两者时，urfave/cli 和 kong 是更实际的选择。

| 依赖 | 状态 | 理由 |
| ---- | ---- | ---- |
| （无） | — | 见上 |
| `viper` | 不采用 | 只有 1 个环境变量、0 个配置文件，没有多来源合并的需求 |
| `cobra` / `urfave/cli` / `kong` | 不采用（当前规模） | 8 个命令用 `flag` 加 `cmd/orbix/flags.go` 的共用注册已经够；命令数或单命令参数数增长后重新评估 |
| OpenTelemetry SDK | 不采用 | 只用到一个 protobuf 消息的 JSON 编码，`internal/otel` 自行实现且已被真实 collector 验证 |
| `log/slog` | **采用（标准库）** | 服务端访问日志。要的只是分级结构化记录和可换 handler，`slog` 就是；配置见 `serve --log-format text\|json\|off` |
| `urfave/cli` + `Koanf` | 不采用 | Koanf 的价值在多来源配置合并，本项目 0 个配置文件、1 个环境变量；CLI 规模见上 |
| `Kong` + `cleanenv` | 不采用 | cleanenv 默认分支最近提交 2025-09，已 14 个月未动 |
| `go-playground/validator` | 不采用 | flag 的校验是十几行显式判断，引入反射驱动的校验器换不到等价的可读性 |

新增依赖时：在 `go.mod` 之外同步本表，写明替我们承担的复杂度；**NEVER** 为了少写几十行样板而引入一个框架。

## 下载真实 checkpoint

`dl` 是 `aria2c -c -x 16 -s 16 -k 1M` 的封装。**不要写「它比 curl 快 N 倍」这类结论**：同一个 18.2 MiB 文件在本机测了四轮，`dl` 两次分别是约 12 s 和 257 s，`curl` 两次是 32.8 s 和 133 s，同一时段 `curl` 甚至更快。链路抖动比工具差异大得多，任何单次对比都不能支撑速度结论。

可复现的是这两条：

- **`-c` 断点续传。** `timeout 6 dl` 中断后留 `.aria2` 控制文件，再跑一次接着下完，最终 19,077,344 字节与完整文件一致。`curl` 不带 `-C -` 时中断即全废，1820 万字节重头开始——下载中断时这是实质差别。
- **多连接能吃到不稳定链路。** `dl` 的 `CN:` 会从 16 掉到 2–7（HF 的 CDN 限制并发），但掉到 0 之后还能恢复；curl 单连接遇到 `CONNECT tunnel failed, response 503` 就直接失败，什么都没下到。

所以用 `dl` 的理由是**中断可续、失败可重试**，不是速度。需要速度结论时先跑同条件下的对照，别引用历史数字。

两个坑：

- **`-o` 的路径是相对 cwd 的。** `dl -o /tmp/x.gguf URL` 落在 `$PWD/tmp/x.gguf`，不是 `/tmp/x.gguf`——实测确认。用 `dl -d /tmp -o x.gguf`，或先 `cd` 到目标目录。
- **`-q` 会把进度条一起吞掉**，看不到卡住还是在下。调试时去掉 `-q`，让它打印 `CN:`/`DL:` 那一行。

HF 的 `models/` 路径会 302 到 `models-moved/` 再到 CDN，`dl` 的重定向日志很长但不代表出错；判断是否成功看最后的 `STATUS:OK` 和文件字节数。

## 判断一条测量有没有意义

- **条件不同就先改成同条件。** 写结论前问：这个数字是被比较的两边各自在什么条件下跑出来的？
  基线选错比算术错更常见。
- **结论对不等于理由对。** 为一个「为什么不可达」的解释改到第三版措辞时，停下来写个最小程序去测，
  不要继续换说法。
- **否定上游的说法要读上游源码**，不要读本地装的包：`uv run --offline` 用的是缓存那一版，
  它缺一个名字不证明上游没有。
- **注释里的「faster/slower/Nx」要答得出「跑哪条命令能看到这个数」**，答不上来就补 benchmark。
- **benchmark 样本量要够。** `-benchtime=1x` 的方差可达 6 倍。比较两个实现要用同一个足够长的
  benchtime、重复至少三次看方向，并标明机器。
- **跑并行 benchmark 前先看机器闲不闲**（`uptime`、`nproc`）。满载时测的是抢不抢得到核。
- **重构前先量它要改善的那个指标**，不要先相信结构更干净。判据要写成等式（「拼起来必须等于」），
  不要写成印象（「看起来没问题」）。
- 被数据否掉的方向要连注释一起撤，`git checkout` 整个文件比逐段删安全。
- 案例见 `docs/architecture-review.md`「测量的几次教训」。

## 临时文件与后台进程

- **不要用 `pkill -f` 清服务器进程。** 它匹配的是完整命令行，而发起清理的那个 shell 自己的命令行里就含要匹配的字符串——`bin/orbix serve` 也好、`bin/orbix ser[v]e` 也好，只要 bash 的 `-c` 参数里出现过这些字面量，`pkill` 就会把自己一起杀掉，后面的命令一条都不执行。带方括号的写法不解决问题：那是给正则留的转义，而 shell 命令行里的字面量是 `serve`，匹配依然成立。这条在本会话里踩了十几次。

  按监听端口找 pid，不按名字：

  ```bash
  ss -ltnp 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u |
  while read p; do
      case "$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)" in
          *orbix*) kill "$p" ;;
      esac
  done
  ```

  或者起服务时把 pid 记下来（`nohup ... & echo $! > /tmp/orbix.pid`），清理时 `kill "$(cat /tmp/orbix.pid)"`。
- 起 server 用 `nohup ... &` 加 `sleep` 加 `/healthz` 轮询，不要用固定长 sleep。端口用 `--addr 127.0.0.1:19xxx` 手工编号，`--blocks`/`--block-size` 按测试意图显式给。
- **轮询循环必须有一条「等不到」的出路，否则它无条件报成功。** 2026-11-28 起了两个 server 想比 `--workers 1` 与 `128`，就绪判断写成 `for i in $(seq 1 120); do curl -sf A && curl -sf B && break; sleep 1; done; echo 就绪`。其中 B 的端口号是我拼错的（`193$w` 在 `w=128` 时成了 `193128`），那个 server 根本没起来，`curl` 一路失败，而循环跑满 120 次之后**照样打印「就绪」**——`break` 只在成功时执行，正常结束和超时结束走的是同一条路。于是我把一个只起了一个 server 的状态当成两个都好了，下一步的对比就会把一个不存在的对端算进去。真正发现它是因为读日志时看到 `orbix: serve: --addr "127.0.0.1:193128" is not a host:port to listen to: address 193128: invalid port`。判据：等待循环里要么在超时后 `exit 1`，要么记录是否真的 `break` 过（`ok=0; ... ok=1; break; ... done; [ $ok = 1 ] || exit 1`）。打印一句「就绪」不构成等待成功的证据。
- **端口号不要用参数拼。** 同一个错误的另一半：`--addr 127.0.0.1:193$w` 在 `w` 是一位数时看着没问题，`w=128` 时拼出 193128。端口要么写字面量，要么用 `$((19000 + w))` 这样的算术。
- 注入验证（改代码看测试是否失败）之后**立刻复原**，并在同一条命令里跑 `git status --short` 确认工作区干净。用 `cp file /tmp/file.bak` 保存原件，不要靠 `git stash`。

## 注入验证要确认打到了目标

验证一条测试有没有判别力，靠改动被测代码后重跑，不靠读代码推断。改的时候注意**同一段文本可能出现多处**：`str.replace` 不加限定会命中第一个，于是测出「注入不生效」，实际是没打到目标。改完先 `git diff` 看命中位置再跑测试。

反过来的情况也发生过：测试和被测代码引**同一个常量**，把常量改成错误值两边一起变，测试照常通过。断言写字面值。

CI 十三个 job 的逐个核对记录（哪个在干净 clone 里真跑了、打印了什么、哪两个这台机器验不了）放在 `docs/architecture-review.md` 的「复算清单」一节——那是审计记录该待的地方，本文件只留指针。
