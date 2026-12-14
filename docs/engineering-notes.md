# 工程手记

这份文档记的是**做这个仓库的过程中学到的方法**：什么判据骗过人、哪些数字靠不住、一次注入为什么
没生效、一条检查为什么会静默失效。

`AGENTS.md` 里的规则各配一句判据，完整的失败案例在这里。

**这一页只装判据，不装过程。** 每一轮的经过（试了几次、注入打在哪、哪句话当时写错了）不抄
进来：`git log` 已经是那份记录，再存一遍就是第二份副本。追加内容时先问一句：读到这行的人会
照着改什么？答不出来的那部分属于 commit message。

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

## 检查失效的样子

这些形态的共同点：**检查在跑、是绿的、但它已经不看原来那件事了**。没有一条能靠读代码发现，
全是靠「故意把被检查的东西改错，再看它红不红」找到的。仓库的自建守卫已经全部删除（见 `AGENTS.md`
「数字」一节），但这几种失效方式对任何检查都成立——包括现在依赖的 `go vet`、lint 和测试本身。

**前提变了就自己跳过。** 一条守卫在「仓库没有 tag」时只检查文档里的版本号是计划，写法是
`if len(tags) > 0 { t.Skip(...) }`。这个仓打了 tag 之后它就不再检查，而两份文档一直写着「还没有
发布」。跳过信息里甚至写着该改成什么——它知道自己该改，但选择了不做。**`t.Skip` 一个旧前提等于
让守卫永远沉默。**

**只守了一部分，剩下的没人读。** 一张表逐行比对代码，合计行因为格式不同被解析器跳过；补上合计
之后又发现合计只复算了四格中的两格，另外两格早就错了。不是当天改坏的，是从没人算过。判据：
**这张表有几格，就有几格需要有人读**，而不是「主要的对了就行」。

**只守名字，不守参数。** 一条只查「配方被提到过」的守卫，遇到把参数写成大写 `FILE`/`PKG` 也算
「提到了」，而实际参数是位置参数 `file`/`pkg`，照抄得到 `no such file`。

**守卫里写了恒真的条件。** 同一条守卫第一版用 `strings.CutSuffix(arg, "")` 判断参数是不是
`NAME=value`，而它永远返回 `(arg, true)`，于是所有比较都被 `continue` 跳过——守卫对刚写下的
错误文本报绿。

**测量方法挡住了被测对象。** `go test -cover ./pkg` 只 instrument 自己，被别的包调用的函数
显示 0%。`llama` 的 `DefaultBlockSize` 就是如此，而「`llama` 已无 0% 函数」这句话正是用这个测量
得出的。`just coverage` 用 `-coverpkg=./...` 给出另一个数。

**读的是描述修正的那句话，不是当前值。** 2026-11-30 把 xcheck-rope 的语料量从 AGENTS.md 搬到
本文档的复算记录，守卫立刻报「记录 6 组，代码表有 8 组」。原句写的是「RoPE 的 6 cases 实际 8」——
一句关于**修正过程**的叙述，守卫却把它当成当前值来读。守卫和散文自洽，和代码不一致：这是最难从
外部发现的一种，因为句子读起来完全正确。

还有一条不在这几种里，但同样值得记：**数字从没被任何一个工具算出来**。`AGENTS.md` 曾说
xcheck-quant 对照 17770 个值，脚本只打印逐格式的行和不含总数的汇总，实测是 14750。
那个数是写的人自己加的，不是任何命令的输出。

**跨实现检查也要试一次红灯。** 五个不需要 checkpoint 的 `just xcheck-*` 比的是两条独立实现，
它们失效的方式与上面几种不同：不是漏了要守的东西，而是**比对的那一对被改偏**。2026-12-11 逐个
注入，五条都退出非零：

| 检查             | 注入                                  | 结果                  |
| ---------------- | ------------------------------------- | --------------------- |
| `xcheck-quant`   | 改掉转储里一个块的一个字节            | `1 differ`，退出 1    |
| `xcheck-rope`    | 改掉一个用例的 `pos`                  | `1 differ`，退出 1    |
| `xcheck-pre`     | 从一个 family 的结果里删掉一个片段    | `1 differ`，退出 1    |
| `xcheck-f16`     | 去掉次正规的 ties-to-even（或正规的） | 打印不一致值，退出 1  |
| `xcheck-fixture` | 让 `inspect --json` 反转张量维度      | 8 行 `DIFFER`，退出 1 |

fixture 那条注入的正是它注释里记录过的缺陷：以前用 `sorted()` 比较维度，反转后的多重集相同，
所以 `differ` 恒为 0。要判断一条新检查有没有判别力，最小做法是改坏一处看它红不红，而不是读它的
代码——这五行里任何一行都不需要读懂对应脚本。

需要 checkpoint 的 `just xcheck` 也验过一次：把 `inspect --json` 的维度反转，39 个张量里 14 个
不一致、退出 1。它比的是 SHA-256，所以连偏移错一个字节都会红，判别力本来就是这几条里最强的，
只差「跑过一次红的」。

## CI 的十四个 job 各自验证什么

AGENTS.md 只留「CI 调用 just 配方」这条规则，逐个 job 的分工与例外在这里。

Go 相关 job 调用 just 配方，不另写 `go build` 命令；**四处例外各有原因**：

- **docs** 用 rumdl 官方 action——它是 linter 本身，不是安装器。
- **prek** 用 `j178/prek-action`，同上。
- **test-darwin** 直接跑 `go test ./... -count=1`：`just test` 固定 `CGO_ENABLED=0`，对 macOS 原生
  测试没有额外价值，该 job 也不需要 justfile 里的其他变量。
- **docker** 手写 `docker build` 而不用 `just docker`：本地配方只建本机架构并读一次版本号，CI 还要验
  镜像声明了非 root 的 65534、容器真能转 healthy，那是 sha 与 tag 的差。

十四个 job 各自验证一件事：

| job          | 验证什么                                                                                                                                                                                                                                                                                                                                                                             |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| check        | 格式 / vet / 测试 / lint                                                                                                                                                                                                                                                                                                                                                             |
| cross        | 5 个平台的 `CGO_ENABLED=0` 构建；编译后读回产物里的 `build\tCGO_ENABLED=0` 标记，所以「没带上 cgo」也被验了——不能运行的目标也能这样查，标记在文件里                                                                                                                                                                                                                                  |
| test-darwin  | 唯一非 Linux 的可执行测试环境                                                                                                                                                                                                                                                                                                                                                        |
| race         | 需要 cgo，`just test-race` 单独覆盖                                                                                                                                                                                                                                                                                                                                                  |
| isolate      | `-shuffle=on -count=2`，抓 check 抓不到的两种失败：依赖前一条测试留下状态的，和不幂等的。配方自己不并进 `check`，因为 shuffle 失败给的是种子不是 bug，而 check 要回答是或否                                                                                                                                                                                                          |
| stress       | `just fixture` 造出够大的合成 checkpoint，再用竞态版二进制跑混合负载；四条判据是 DATA RACE、5xx、active 未归零、以及「什么都没被取消」——最后一条防止在什么都没测到时报 ok                                                                                                                                                                                                            |
| prek         | 补 `check` 看不见的非 Go 文件格式问题                                                                                                                                                                                                                                                                                                                                                |
| commits      | 按提交范围校验提交信息格式                                                                                                                                                                                                                                                                                                                                                           |
| docs         | `just docs`                                                                                                                                                                                                                                                                                                                                                                          |
| docker       | 构建 `Dockerfile` 并真的启动容器等它 healthy。运行阶段是 distroless（没有 shell），且 `CGO_ENABLED=0` 现在不再是静态链接——purego 的 `cgo_import_dynamic` 让 ELF 依赖 libdl/libpthread/libc 与 glibc loader——所以这个 job 同时验证了基础镜像的 loader、`HEALTHCHECK` 跑的 `/orbix healthcheck` 和镜像能建；静态读 Dockerfile 确认不了 `FROM golang:1.27` 与 distroless tag 能不能拉到 |
| xcheck       | 用 Python 的 gguf 包独立解析同一个文件，逐张量比对类型、维度和 SHA-256。用它是因为这是唯一一个不是本项目写的实现对读，与自己的 fixture 构造器互相印证的 reader 遮不住问题                                                                                                                                                                                                            |
| jinja-diff   | 用真实 Jinja2 渲染 `internal/chat` 的模板子集并逐字比对。加它是因为这个门槛之前只靠手工跑，`2605ec3` 把期望表弄红之后整整一版都没人发现                                                                                                                                                                                                                                              |
| xcheck-parts | `just xcheck-pre`/`-quant`/`-rope`/`-f16`/`-fixture`，把预分词器、反量化、RoPE、binary16 转换和合成 fixture 各自对着仓库外的实现比一遍。五个之前也只在本地跑过；合在一个 job 里是因为每个都只要一两秒，分拆只多出五份 checkout 与 setup                                                                                                                                              |
| deploy       | `just deploy-check`：PyYAML 校验 Kubernetes 清单的 selector/探针/securityContext/grace/PVC/PDB，`promtool` 解析 Prometheus 规则；不连集群，抓的是清单之间的引用与约束                                                                                                                                                                                                                |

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
不可用：同一个 serial 用例连跑三次得到 76833、75611、435647 ns，**最大值是最小值的 5.8 倍**。2026-11-28 又一次：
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

**空 dispatch 的成本不等于 decode 的瓶颈。** 2026-12-12 做生产化时，`Runner.Parallel`/`split` 每次
调用最多 spawn 128 个 goroutine，Qwen 每 token 约 169 次 projection，空 dispatch 实测约 150µs，
于是做了进程级持久 worker pool。池本身正确（测试/race/leakcheck 全绿、输出逐位不变），分配数降了
94.5%，但 decode 吞吐没有变化：batch1 19.0 vs 19.5 tok/s、batch8 46.4 vs 46.5，全在基线波动内；
把空 dispatch 从 150µs 降到 72µs，decode 仍是 19.0 tok/s。profile 显示 82% 的 CPU 在
`quant.dotRowQ4_0`/`qmat.matMulColsRow`，worker 从 16 加到 128 也只快 1.31x。结论：空 microbenchmark
只能给出上限，不能证明它在关键路径上的份额；先 profile 实际 wall-clock，再决定是否合入。池因此
回退，只保留 `internal/kernel/dispatch_bench_test.go` 作为可复跑的调度成本基线。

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

**一个用例通过的理由，可以和它看起来在测的那件事无关。** `jsongrammar` 的 `TestRefusesWhatCannotBePrefixed`
里有一条 `{"surrogate utf8", "\"\xED\xA0\x80\"x"}`，读起来是「代理区码点被拒」。把 `validRune` 整条
改成 `return true` 之后它照样通过：拒绝发生在那三个字节**之后**的 `x` 上——文档已经完成，`Step` 拒绝
任何后续非空白字节。也就是说这条用例一直在断言「文档完成后不能追加」，而不是断言编码合法性。
2026-12-10 按码点边界重写（U+D7FF / U+E000 / U+10FFFF 接受，U+D800 / U+DFFF / U+110000 拒绝）后，
三种改坏 `validRune` 的变异体全部变红。判据：给一条用例做变异时，先问它因为什么才通过，再看它写着在测什么。

**单向扫描只能杀死一类变异体。** 同一轮里给 `jsongrammar` 的数字状态机写了一版扫描：枚举字母表上
长度 ≤4 的全部字符串，要求「被接受的每一条都必需能 `Finish` 成 `encoding/json` 读得懂的文档」。
它杀死了四个把 `return false` 改成 `return true` 的变异体，却漏掉了两个把 `return true` 改成 `return false`
的（`numZero` 与 `numFrac` 不再接受指数）——**收紧型变异体让语法拒绝得更多，而拒绝得更多的语法
永远不会产出一个无法解析的前缀**。改成与参考实现双向比对（`json.Valid` 接受的必必需被接受，被接受
且 complete 的必必需被 `json.Valid` 接受）之后 6 个全红。单向断言要问一句：往哪个方向改坏它看得见。

**只 grep 5xx 的门禁，等于声明 4xx 不是问题。** `scripts/stress.sh` 的判据是
`grep -q '"status":5'`，而它发出的请求用 `curl -s -o /dev/null` 且没有 `-f`——curl 对 400 也返回 0。
两件事合起来是一个静默的洞：把四条 prompt 换成三个空格（服务端必答 400），旧脚本仍然打印
`stress: ok -- no races, no 5xx, active returned to 0` 并退出 0，而同一次运行的访问日志里有四条
`"status":400`。**这类门禁要给两个方向都定判据**：请求侧看到非 2xx 就算失败（`curl -f`，逐条计数），
日志侧 grep `[45]` 而不是 `5`。判据：一个「无 5xx 即通过」的门禁，先问它凭什么认为 4xx 无害。

**用模型输出验证功能之前，先确认那个模型有能力展示它。** 2026-11-28 手工验 `orbix chat` 的多轮记忆，
用 gemma-3-270m 问「记住 BANANA」再问「我刚才让你记什么」，它答「我不记得你要我记的词」。读起来像
历史没传过去。读代码是相反的：`cmd/orbix/chat.go` 的 `chatTurns(system, history, user)` 每轮都从整个历史
重建 prompt，顺序也是 system → history → 新 user，全对。换成 gemma-2-2b 问同样的问题，它答「4271」。
所以缺陷在模型不在代码。

**判定「这里没有测试」之前，先搜完所有测试文件。** 曾加过一条「warm prefill 与 cold 结果相同」的测试，
理由是 `prefix_test.go` 只测了跳过工作。`internal/llama/batch_test.go` 的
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
这个关闭，而那时两秒的 deadline 往往已经赢了 select。`docs/modern-go.md` 记的正是这条路：Go 1.27 的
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

## 低精度 Q4_0 GEMV：一次被数据否掉的方向

2026-12-15 在 A100-SXM4-80GB 上验证「不做 MMA，直接用 CUDA core 读 Q4_0 权重做 GEMV」能否
替代 cuBLAS FP32。原型是一个 warp 处理一个输出行，lane 负责一个 32 权重的 block：读取
18 字节（F16 scale + 16 字节 nibble），解码后与 activation 做 FMA，warp shuffle 归约。
随后试了每 warp 4 行以复用 activation。基准是同形、同 `1s x 3`、同一次 `ctx.Sync` 计费
的一次性 harness（shape 与
`BenchmarkGemvQwenShapes` 相同）。代码没有保留：它必须放进 `rowdot.ptx`，而那个镜像的
`TestRowDotPTXEmbedded` 会拒绝新增的 `fma.rn.f32`（保护 exact 路径的 `-fmad=false` 契约），
也不该为了一个已被否掉的内核放宽。

| shape (rows x cols) | Q4_0 warp, 3 runs | Q4_0 warp x 4 | cuBLAS FP32, 3 runs |
| ------------------- | ----------------- | ------------- | ------------------- |
| 151936 x 896        | 962-1005 us       | 962 us        | 334-346 us          |
| 4864 x 896          | 45.1-45.3 us      | 55.8 us       | 21.3-21.8 us        |
| 896 x 4864          | 70.5-70.6 us      | 128.6 us      | 22.9-23.0 us        |
| 896 x 896           | 23.5-23.6 us      | 34.1 us       | 20.9-21.0 us        |

Q4_0 的权重字节少 4 倍，lm_head 仍慢 2.8-3.0 倍：每个输出行只有 896 个 MAC，解码 18 字节
block 的标量 nibble 操作把内核压在约 0.28 TFLOP/s（136M FMA / 0.96 ms），而 cuBLAS FP32
在同一 shape 上按 1.6 TB/s 的带宽上限运行。4 行/warp 复用 activation 没有改变结论，
FFN/down 反而更慢（并行度下降）。真正的低精度路径必须是 int4 tensor core（`mma.sync` s4）
加 packed layout，而不是 CUDA-core GEMV；下次直接从那一步开始，不要重复这次测量。

## int4 tensor-core MMA 的可用性探测

2026-12-15 用仓库同一套 nvcc 12.9 在 sm_80 上确认指令存在，而不是只凭文档：

```cuda
asm volatile(
    "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
```

`nvcc -arch=sm_80 -cubin` 编译通过（约 3 KB cubin），说明形状与操作数个数可用：A 是 4 个
32-bit 寄存器（每寄存器 8 个 s4），B 是 2 个，C/D 是 4 个 s32。这只证明指令存在与寄存器
数量，fragment 内元素排布、`row.col` 的 B 转置约定与 packed 权重的对应关系仍需单独验证；
下一步是单个 GEMM 的数值原型，不是直接接入模型。

### Fragment 布局（m16n8k64，s4）

PTX ISA 的 m16n8k64 页面给出了每个 lane 的元素公式，可直接作为打包器的规格。设
`groupID = laneid >> 2`、`tid = laneid % 4`：

- **A（16×64，row-major）**：每 lane 32 个 s4，装在 4 个 b32；元素 `ai`（i=0..31）的
  `row = groupID`（`i<8` 或 `16<=i<24`），否则 `groupID+8`；
  `col = tid*8 + (i&7)`（`i<16`），否则再加 32。
- **B（64×8，col-major）**：每 lane 16 个 s4，装在 2 个 b32；`bi`（i=0..15）的
  `row = tid*8 + (i&7)`（`i<8`），否则再加 32；`col = groupID`。
- **C/D（16×8）**：每 lane 4 个 s32；`ci` 的 `row = groupID`（`i<2`），否则
  `groupID+8`；`col = tid*2 + (i&1)`。

来源：PTX ISA「Matrix Fragments for mma.m16n8k64」，
<https://ptx.poole.ai/docs/09-instruction-set/16-warp-level-mma/mma/mma-fragments/m16n8k64>。

上述假设已用 `internal/cuda/mma_test.go` 的 `TestInt4MMATile` 实测确认：grid 每 16 行一个
warp，A 为 M×K、B 为 K×8，测试用 64×128×8（K 为 64 的倍数，越界行有 guard），与 CPU
int32 参考逐元素相等（A/B 取 [-8,7]），即 fragment 公式、每个 b32 内低→高的 nibble
顺序、`row.col` 的元素映射、K 方向累加与多行 tiling 全部正确。
`kernels/mma.cu` 由 `just cuda-ptx` 编成 `mma.ptx`，只在该测试里 embed，不进服务二进制。
权重的 packed 4-bit 读取也已验证：A 按行主序每字节两个 s4（偶数列在低 nibble），测试
64×128×8 仍与 CPU 参考逐元素相等。下一步是在真实 GEMM 形状（lm_head/FFN）上测延迟与
FP32 的相对 logits 误差，再谈接入；单个输出 tile 目前固定 16×8 且一个 warp，warp 内/间
的 K 切分与更多输出列还没做。

**scale 已按每 64 权重一个组实现。** 最初探针直接把 s4 值累加，而 Q4_0 每 32 个权重有
一个 f16 scale；mma 的 K 维求和会把 scale 混掉。现在把量化组改成 64 个权重（正好一个
mma K tile）：每个 k-tile 用 C=0 单独算 partial，再在 FP32 里
`acc += scale[row][tile] * partial`。测试 64×128×8 与 CPU float32 参考（同一 q*scale
反量化）在 1e-4 相对容差内一致，验证了 per-row/per-tile scale 索引与累加路径。代价是
mma 数量翻倍加每组标量乘加。plain int4 的模型误差仍远大于 1e-3，必须按 handover 的
“残差补偿”设计（高精度通道、per-group correction 等）才能谈接入。真实形状的延迟基线见
下一节，但它不是收益结论。

### 探针基线（不是收益结论）

2026-12-15，A100（device 4），`-benchtime=1s -count=3`，synthetic packed int4 + per-tile
scale，N=8，一个 warp 处理 16 行、一个 mma 处理 64 宽 K，每次调用一次同步：

```sh
ORBIX_CUDA_DEVICE=4 go test -run '^$' -bench 'BenchmarkInt4MMATileShapes' \
  -benchtime=1s -count=3 ./internal/cuda
```

| shape（rows×K，N=8）  | 三次 ns/op             |
| --------------------- | ---------------------- |
| 151936×896（lm_head） | 210171, 201162, 201041 |
| 4864×896（FFN）       | 44506, 44360, 44365    |
| 896×4864（down）      | 194155, 194326, 194320 |
| 896×896（hidden）     | 43316, 43292, 43456    |

只能当调优基线：N=8 和 cuBLAS 的 n=1 GEMV 不是同一负载，不能拿 201µs 对 333µs 说“更快”。
形状差异已经指出下一步：down 的 K=4864 让每个 warp 串行跑 76 个 mma，需要 K 方向多
warp/多 stage 切分；FFN/hidden 需要更多输出列或 warp 级 tiling。等这些做完，再补同形状的
cuBLAS batch GEMM 基线，才能谈收益。

**split-K 的第一版**：`orbix_int4_mma_tile_splitk` 用 `blockIdx.y` 把 K tile 分给多个
block，partial 用 FP32 `atomicAdd` 累加（D 必须先清零；原子顺序使末位不可复现）。32×128×8、
ksplit=2 与 CPU 参考在 1e-4 相对容差内一致。down 形状（896×4864，N=8）三次两次均值：

| 版本          | ns/op          |
| ------------- | -------------- |
| 单 block 串行 | 194332, 198669 |
| ksplit=2      | 117403, 116941 |
| ksplit=4      | 68158, 72120   |

split4 约 2.8× 于串行版本，但计时包含了每次迭代的 28 KB D 清零 H2D。同形状 cuBLAS 对照
见下一节；残差补偿仍未做。

### 同形状 cuBLAS 对照（N=8）

用已有的 `BenchmarkGemmBatch`（FP16 权重、FP32 累加，列主序 activation，每次调用同步）测
batch=8，与上面的 int4 探针比较：

| shape（N=8） | cuBLAS FP16 三次 ns/op     | int4 探针（三次/两次） |
| ------------ | -------------------------- | ---------------------- |
| lm_head      | 201864, 194929, 193920     | 210171, 201162, 201041 |
| FFN          | 22745, 22532, 22630        | 44506, 44360, 44365    |
| down         | 27364, 27092, 27029        | split4 68158, 72120    |

结论要按同一把尺子读：cuBLAS 用 2 字节权重、FP16 精度（约 1e-2，已不满足本项目的 1e-3），
int4 用 0.5 字节权重但仍差 2-2.5×（FFN/down）；lm_head 只是持平。也就是说 **当前探针没有
竞争力**，int4 要成立，kernel 必须先证明能稳定打赢这个 FP16 基线（再谈精度补偿的额外代价）。
下一步是 warp 级 tiling/K 切分的调优，而不是接模型。

**试过 8 warps/block（每 block 128 行）并回退。** 每 block 从 1 个 warp 加到 8 个，减少
block 数、提高占用率：FFN 44.4→42.1-42.8µs、down 194→185µs、hidden 43.3→40.6-40.8µs
（约 5-6%），lm_head 201-210→211-219µs（退约 5%），split4 71µs 基本不变；相对 cuBLAS FP16
的 22.5/27.0/194-202µs 仍差 2-2.5×。占用率不是主因，这版没有稳定收益，已回退不保留。
继续在 N=8 GEMV 形状上微调收益有限；若要继续 int4，应先看 prefill 的大 N 是否能摊薄
scale/atomic 开销，或换一种输出 tile（更多 N 列复用一次 mma）。

**暂缓决定（2026-12-15）。** 现有证据：int4 探针在 N=8 下 lm_head 与 cuBLAS FP16 持平、
FFN/down 慢 2-2.5×；提高占用率没有稳定收益；残差补偿尚未开始，而它的额外代价只会让差距
更大。因此不再投入这个 GEMV 形状的 kernel 调优；prefill 大 N 的验证见下一节，也不成立，
所以这条线关闭，维持 FP32 fast path。这个结论不否定 tensor-core 原型本身——fragment、
packed、scale 都已验证，代码留在测试里供复用。

**N=64 也没救回来（2026-12-15）。** 新增 `orbix_int4_mma_tile_n`：一个 warp 的一次 A
fragment 读取服务八个 8 列 tile（N=64），16×128×64 与 CPU 参考一致。基准（device 4，
`BenchmarkInt4MMATileN` / `BenchmarkGemmBatch`，1s×3）：

| shape（N=64） | int4 三次 ns/op          | cuBLAS FP16 batch=64 三次 ns/op |
| ------------- | ------------------------ | ------------------------------- |
| FFN 4864×896  | 127860, 123115, 122717   | 30876, 28720, 28711             |
| down 896×4864 | 614604, 612791, 613548   | 30586, 30348, 29804             |

大 N 的 A 复用不足以抵消单 warp 串行 mma、标量打包与 scale 累加：FFN 仍慢约 4×，down 约
20×。暂缓结论不变；N-tile kernel 与测试保留，作为“大 N 也不成立”的实测证据。
