# AGENTS.md — Orbix 仓库约定

纯 Go 的 LLM 推理引擎，从 GGUF 到 OpenAI 兼容服务逐层实现。本文件是仓库级补充；跨仓个人习惯与 Git、安全基线见 `~/.agents/AGENTS.md`。冲突时以本文件为准，但不得放宽那里的 Git、外部系统、生产环境与密钥规则。

## 硬约束

- **NEVER** 引入 CGo：`CGO_ENABLED=0` 是唯一支持的构建方式，`import "C"` 直接拒绝。也不为对齐 llama.cpp 数值引入 C 依赖；参考实现必须能在纯 Go 下读懂。
- 依赖方向只能向下：kernel 不 import scheduler，scheduler 不 import server。顺序与各层职责见 `docs/architecture.md`。违反它通常是设计没想清楚，不是等着被测试抓的疏漏——写完一个包用 `go list -deps` 看一眼比加一条守卫便宜。
- 模型文件（`*.gguf`）不进仓库，测试用合成 fixture。

## 入口

命令一律走 justfile，不另起入口；配方清单见 `just --list`。

- 改完跑 `just check`；动到 Markdown 或非 Go 文件再跑 `just docs`（Markdown 过 rumdl）、`just hooks`（会改写文件）。
- 各配方何时跑、哪些不进 `check`：`CONTRIBUTING.md`「The gates, and where they differ」。
- CI 的十四个 job 各自验证一件事；分工与四处例外见 `.github/workflows/ci.yml` 与本仓的历史记录。
- 配置各有单一事实源（`go.mod`、`.golangci.yml`、`.rumdl.toml`、`.pre-commit-config.yaml`、`justfile`、`.cz.toml`、两个 CI workflow），不另建副本。
- `deploy/kubernetes/` 的 CPU base 与 GPU overlay 都由 `just deploy-check` 校验；GPU overlay 依赖集群侧的 NVIDIA device plugin 和 `RuntimeClass`，清单本身不创建它们。
- 本地起服务、清进程、验证测试判别力的坑：`docs/troubleshooting.md`。

## 分层

包清单与依赖走向见 `docs/architecture.md`。阅读与新增顺序：GGUF → kernels → KV cache → scheduler → server。

新增包要写 `doc.go`，讲这一层在推理里负责什么，不复述代码。

## 现代化写法

`go.mod` 声明 `go 1.27.0`，工具链低于它无法构建。能用新写法就用，标准是「有没有更好的」，不是「有多新」：被官方标明不推荐、或有更清晰替代的才换掉。各特性的引入版本、实测与不采用的决定（如 `encoding/json/v2`）见 `docs/modern-go.md`。

- `slices` / `maps` / `min` / `max` / `clear` / `for range N` / `strings.Cut` 取代手写循环、`sort.Slice` 与手算索引；从末尾切分用 `strings.CutLast`（1.27 起）。键集合用 `slices.Sorted(maps.Keys(m))`。
- 遍历返回 `iter.Seq` / `iter.Seq2`，需要长度时另给 `Count()`，不为 `len` 退回返回切片（见 `gguf.File.All()`、`Tensors()`）。
- 类型化访问器用 `Get[T]` 泛型方法（1.27 起支持），由目标类型决定转换，取不到返回 `false`；只有「缺失返回默认值」才另写方法，注释说明原因。
- 并发用 `wg.Go(fn)`；必须有界，带缓冲 channel 当信号量，不做无界 fan-out。

## 代码风格

- 注释、日志、报错用英文。
- 错误带上下文，不吞：`fmt.Errorf("gguf: read %q: %w", key, err)`。
- 数值常量（量化块大小、字节数）必须在测试里用独立算术复算，否则抄错只会在推理输出垃圾时才暴露。
- 解析器遇到未知枚举值如实报告类型，不猜、不静默跳过。

### 注释

唯一判据：**删掉它，读者会做错什么？** 答不上来就删。

- 该写：非显而易见的约束、反直觉的取舍（附复算命令）、契约（并发安全、零值、panic 条件、所有权）、外部世界的坑。
- 不写：复述代码；改动历史（归 commit message；限制今天仍成立时只写约束本身）；自指散文；对读者喊话。
- 改写历史措辞的注释时**把仍成立的约束提出来**，不要整段删：多数「历史」里包着唯一一句说明为什么这样的话。
- 注释比函数体长，先怀疑函数该拆或名字不好。
- 能被测试表达的用测试表达；注释只用于解释为什么测不了。
- `doc.go` 讲这一层负责什么、边界、为何这样分层；导出符号的契约就地写，让 `go doc` 读得到。

## 测试

- 单元测试不依赖网络和真实模型文件；要跑推理用 `internal/gguftest` 造 fixture，按需选 `NoEOS` 与 `ContextLen`，不靠猜 token 数。断言写相对关系（等待多久、轮次多少），不写某个 checkpoint 的绝对值。
- 解析器错误路径要测：截断、幻数错误、版本不符、越界张量。
- 断言错误消息时断言**消息里的数据**（数字、上限、原因短语、计数），不断言周围模板。消息里的两个数必须能被区分——失效全是「写了数字但用例让它们相等」（`{VocabSize, VocabSize}`、`best_of: 2, n: 2`）。自问：**把这个数挪到另一个槽，测试会红吗？** 不会就换输入，或断言整句。
- 改动在测试层面不可观测时，不写「通过但无判别力」的测试，在代码注释里说明为什么没有。
- 注入后先 `go build` 再跑测试，否则读的是上一次的二进制；注入的东西必须能被观测到才算生效。

### 覆盖率

按包看：`go test -cover ./pkg` 只 instrument 自己，别包测试调过来的代码仍显示 0%。丢 0% 之前先跑 `just coverage`，并确认那个包是不是只低在没设 checkpoint。判真缺口问「这个函数有没有生产调用方」，不是「数字是不是 0」。剩下的多是防御性分支，不伪造内部状态凑数；判「不可达」看**函数的参数**，不凭调用链推断。

### 说「存在 / 没有」之前

- 引用标识符前先确认它存在：`grep -rnE 'func (\([^)]*\) )?<Name>[(\[]' <包>` 有输出再用。这个形式能匹配带接收者的方法和泛型函数，字面的 `func Name(` 两者都找不到（如 `gguf.File.All`）；`rg -n` 接受同一个正则。凭印象写的名字，搜出的「没有」不是证据。写进文档的测试名同样要真的存在——`go test -run` 匹配不到任何东西时照样退出 0 并打印 ok。
- 判「没有测试」：先 `grep -rn "func Test" <包>` 列出测试名，按被测函数与断言性质筛；不要 grep 消息文本（测试只断言数字，不写整句模板）。终判是**删掉实现再跑，看红不红**。

失败案例见 `docs/engineering-notes.md`「测试方法的几次教训」。

## 文档

**一个事实只有一个权威位置，其余只能是指针，不能是副本。** 副本没有守卫的那一边先烂，而且不报错；分叉之后 agent 会同时读到两个版本，还通常信错的那个。

- `README.md`：是什么、怎么跑、去哪读下一层。
- `AGENTS.md`：命令、硬约束、非显然约定、指针。
- 各包 `doc.go`：这一层负责什么、边界、为什么分层。
- `docs/*.md`：该主题的权威正文。
- `docs/engineering-notes.md`：审计性质的**档案**（失败案例、注入验证），可以长，但不得成为任何规则的唯一出处。
- 代码注释：代码说不出来的约束与取舍。

收录标准，对文档（含本文件）每一段问：**谁会来读它？删掉它，这个人会做错什么？** 答案是「他会去读代码或另一个文件得到同样结论」，就是冗余。具体不收：

- 能从代码或工具读出来的：函数签名、目录树、包清单、`just --list`、`go doc`。
- 经过与快照：「上一轮试了 X 改成 Y」归 commit message；只留判据加一条复算命令。
- 工具已经强制的（gofmt、linter、CI）及其运行结果（「`just check` 全绿」）。
- 通用编程常识；全局文件已有的通用规则（本文件只写本仓特有的细化）；本文件已有内容的重复。
- 同一事实的第二份副本（README 抄 `just --list`、文档抄配置默认值）。

规则要可判定：写判据或命令，不写「要写清楚」。

README 承诺的 CLI 命令和 just 配方必须真的可用，改接口时同步 README。本文件与 `~/.agents/AGENTS.md` 共享 64 KiB 的加载预算，超了 loader 会丢掉尾部；超预算时把记录搬到 `docs/`，不要压缩论证，也不要在本文件里再写行数阈值。

### 数字

写不写，看**读者需要它的频率**对**它漂移的频率**。漂移频率要量，不靠感觉：

```sh
# 某数字在最近 300 个提交里变了几次：把 PATH 和 PATTERN 换成要查的那一行
git log -300 --pretty=format:%H | while read c; do
  git show "$c:PATH" 2>/dev/null | grep -oE 'PATTERN' | head -1
done | awk 'NR==1{p=$0;n=1;next}{n++; if($0!=p)ch++; p=$0}
  END{printf "%d 次变化 / %d 次出现\n", ch, n}'
```

- 漂移快（行数、测试数、覆盖率、函数清单）：不写进文档，写成命令让读者取当前值，如 `go run ./scripts/count.go -table`。
- 漂移少但必须同步改（架构列表、可解码格式、路由表、命令 / flag 数）：写，**只写一处**，并在改它的提交里同步。
- 纯快照（覆盖率百分比、吞吐、内存）：不写，或标明「某日快照 + 复算命令」。

**不为文档里的数字建测试守卫。** 仓库 2026-12 删掉了这样一整套东西（双向比对文档与代码的测试，连同 `check-guard`、`mutate` 这两个已不存在的配方）：每个守卫都在测试里存一份事实的副本，副本会烂，而守着它的测试仍然绿。判据换成「这个数字能否被一条命令算出来」——能就把命令写进文档，不能就不写这个数字。

### 文档与代码同次提交

一次提交 = 一个能单独通过 `just check` 的改动。文档是这次改动的后半段，不是下一次提交，否则中间态是红的，`git bisect` 落在那里没意义。提交单位是改动，不是会话。

- 文档里写的数字，与让它变的代码同一次提交。
- 记录这次改动的手记小节并入这次改动，不单开 `docs(notes)` 提交。
- 单独提交只留给没有对应代码改动的文档修正：事实写错、引用失效、整页重写。

## 依赖

外部依赖逐个判断，不是禁令。`go.mod` 目前只有一个 require（`purego`，理由见第 5 条），这是结论不是前提。判据：**库替我们承担的复杂度，是否大于它自身的复杂度**。

1. 标准库已覆盖的用标准库：`flag`、`encoding/json`、`net/http`、`crypto/rand`，服务端访问日志用 `log/slog`（`serve --log-format`）。
2. 库的能力要有实际去处。本项目 0 个配置文件、只有 `ORBIX_MODEL` 与 `ORBIX_API_KEY` 两个生产环境变量（后者仅 `serve` 认证用），配置合并类库无从发挥；测试用 `ORBIX_CUDA_DEVICE` 选卡，GPU 库的非常规安装位置用 `ORBIX_CUDA_LIB_DIR`/`ORBIX_CUBLAS_LIB`/`ORBIX_NCCL_LIB` 覆盖，不引入配置层。
3. 规模匹配。**9** 个命令（`run`/`bench`/`chat`/`serve`/`healthcheck`/`model`/`version`/`gpu-info`/`help`），`serve` 的 **26** 个 flag 是单命令最多（2026-12-12 新增 6 个 opt-in 生产 flag、`--quantized-weights`、`--api-key-file`、`--gpu-device`、`--gpu-fast`、`--gpu-full`、`--gpu-devices` 与 `--parallel`）；`flag` 加 `cmd/orbix/flags.go` 的共用注册已够，新增项由 `cmd/orbix/serve_guard.go` 单独注册与校验，仍未需要框架。命令数或单命令参数数显著增加时重新评估。
4. 维护状态看**默认分支的最新提交**，不看 `pushed_at`（会被无关推送刷新）。低提交量的成熟库不等于不可用。
5. 采用 `github.com/ebitengine/purego`（v0.11.3，Apache-2.0）：它是 `CGO_ENABLED=0` 下调用 CUDA 驱动 API 的唯一实用路径。`libcuda.so.1` 的 `cu*` 函数只有 C ABI，而硬约束禁止 `import "C"`；purego 用 `dlopen`/`dlsym` 加 syscall 汇编完成加载与调用，承担了「自己写各平台 C ABI 绑定」这件事。它只被 `internal/cuda` 的 `linux && amd64` 文件 import，其他平台编译 stub，不链接它；也没有额外的运行时初始化步骤——第一次调用 `Available`/`Devices` 才 dlopen。升级或替换前先确认它仍支持 `go.mod` 的 Go 版本与五个交叉编译目标。

已评估、不采用：

- `viper` / `koanf` / `cleanenv`：见第 2 条。
- `cobra` / `urfave/cli` / `kong`：见第 3 条。
- OpenTelemetry SDK：只用到一个 protobuf 消息的 JSON 编码，`internal/otel` 自行实现且已被真实 collector 验证。
- `go-playground/validator`：flag 校验是十几行显式判断，反射驱动的校验器换不到等价的可读性。

新增依赖时同步上面的清单，写明替我们承担的复杂度。**NEVER** 为少写几十行样板而引入框架。

## 测量

通用的测量纪律（同条件比较、重复次数、环境记录、结构稳定与计算漂移、先量再重构）见 `~/.agents/AGENTS.md`「测量与性能结论」。本仓特有的部分：

- Go benchmark：`-benchtime=1x` 的最大值与最小值能差 5.8 倍。比较两个实现用同一个足够长的 `-benchtime`，配 `-count`（至少 3），标明机器。
- 「这个数落在结构允许的区间里吗」的本仓案例。结构决定、稳定：关停 5 s grace + 2 s settle，两次实测 8.2 与 7.99 s；池 8 块 × 16 位置 = 128 个位置，128 位置通过、129 需要 9 块而被拒，两次完全一致。`blocksNeeded(n, 16)` 是 `(n+15)/16`，所以边界落在 128 与 129 之间，不是 127 与 128。计算决定、会漂：同一个 prefill 扫描，负载 2.3 时 16.7 s，负载 9.45 重跑得 9.1 s。
- 撤回被数据否掉的方向：连注释整份撤，不逐段删。先确认该文件没有别人的未提交改动，再用 `git checkout -- <文件>`。

更多案例见 `docs/engineering-notes.md`「测量的几次教训」。
