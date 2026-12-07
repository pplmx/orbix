# 工程手记

这份文档记的是**做这个仓库的过程中学到的方法**：什么判据骗过人、哪条守卫会静默失效、哪些数字
靠不住、一次注入为什么没生效。

它和 [架构深入分析](architecture-review.md) 的分工：

|      | 架构深入分析                 | 本文                                 |
| ---- | ---------------------------- | ------------------------------------ |
| 回答 | 这个代码库现在是什么形状     | 改动它的时候怎样才不会被自己骗       |
| 时效 | 某次审计的快照，写完就固定   | 只留仍然成立的判据与案例             |
| 读者 | 想知道结构问题在哪的人       | 要在这里改代码、写测试、加守卫的人   |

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

**「零生产调用」是问题而不是结论**，先查三种正常解释：测试对拍基准（`kernel.MatMul`/`MatVec`/`Dot` 是
并行版的串行参照）、注释写明 for tests（`gguf.OpenCount`）、以及被测试辅助调用（`f16.FromFloat32` 只被
`dequant_test.go` 的 `encodeF16` 调）。

## 复算清单

每条命令自己打印当前值，运行日志里那些数字是**快照**。下表是当前值，**由测试复算**，因为
`docs/architecture-review.md` 是它们唯一被写下的地方：

| 命令                  | 当前值                           | 由哪条测试复算                                     |
| --------------------- | -------------------------------- | -------------------------------------------------- |
| `just xcheck-rope`    | RoPE 的 8 cases、2560 值         | `TestNotesDocRopeCrossCheckCountMatchesTheCorpus`  |
| `just xcheck-quant`   | quant 14 formats/14750 values    | `TestNotesDocQuantCrossCheckCountMatchesTheCorpus` |
| `just xcheck-pre`     | 预分词器 10 families/1200 inputs | `TestPreCorpusMatchesTheDocumentedFigures`         |
| `just xcheck-fixture` | fixture 18 keys/21 tensors       | `TestFixtureSizeMatchesTheDocumentedFigures`       |

四条都由测试从产生数字的那张表复算出来，不需要跑脚本。**预分词器与 fixture 这两条是后来补的**
（2026-12-06）：这一节原先写它们「仍是没有守卫的快照」，而两个数都能从 Go 侧机械得出——
`predump_test.go` 的 families 与去重后的 inputs，以及 `gguftest` 写完再解析回来的 key 与
tensor 数。判据是「这个数能不能从产生它的代码推出来」，能推就没理由只记一次。

预分词器那条有个容易写错的细节：语料切片里有 131 个字面量，而去重后是 120 个输入。dump 是
按输入文本做 key 的 map，重复的串会合并，所以 `len(inputs)` 不是文档里那个数——守卫数的是
去重后的个数，与 dump 自己一致。

`just jinja-diff` 的四个数仍是**没有守卫的快照**：它不像上面四条那样从 Go 侧的表推得出来，
语料建在 `scripts/jinja_diff.py` 里，只有跑一次 Python 才知道。实测记录按时间从新到旧记在本节
末尾的「jinja-diff 的实跑史」，**那里是当前值**，别处的数字都是当时的读数。

2026-11-28 一次复算把三处过期的改了过来——jinja 的 967、预分词器的「2 families, 104 inputs」、
RoPE 的 6 cases——三处都是「没人跑那条命令」，不是跑错了。值数随用例增长，比 case 数更容易过期，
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

```text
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

**第四次，2026-12-06。** 测 `orbix healthcheck` 时我把参数名写错了（把 addr 写成了 url），
命令报 `flag provided but not defined` 并在下面打印用法。我那一行是：

```bash
./bin/orbix healthcheck --url http://... 2>&1 | head -4; echo "--- exit=$? ---"
```

读到 `exit=0`，**第一反应是「参数错误的命令不该返回 0」**——一条与上面三次同形的假缺陷。

这一次是同一个配方里刚写下的那句话救的：**先看 `$?` 属于谁**。那一行末尾是 `head`。去掉管道
直接跑，退出码是 1；坏命令名也是 1；连不上服务器也是 1。三条都对。

同一次里还有一处相关的：错误的参数名让 `flag` 包**先打印用法再返回非零**，所以输出看起来像正常
的用法提示，而退出码才说明这是一次失败。**输出正常与命令成功是两件事**，这与持续几轮记的
「PASS 不说明覆盖了什么」是同一条。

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

这一段原来说 `internal/arch` 里**没有任何 `t.Skip`**。写下这句的那一轮它确实成立，但 2026-11-30 的五个提交
（`cf24f4c`、`6c6243d`、`77f4ea7`、`fb318bd`、`cda7be4`）与 `50f29bd` 先后加了 7 处：四条是「这个 checkout
没有 tag，无从比较」（`changelogsections_test.go`、`clistatus_test.go`、`czversion_test.go`、`taggedset_test.go`），
一条是「`-short` 下不重跑 golangci-lint」（`recipes_test.go`），两条是「PATH 上没有那个工具」
（`pythonscripts_test.go` 的 `python3`、`recipes_test.go` 的 golangci-lint v2）。所以问题不只是"依赖缺失时
是红还是假绿"，也包括这 7 处在什么条件下会跳过——下面三条讲的是**不跳过的**那三种依赖，它们的结论仍然成立：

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
The two guards below are reproduced with a pattern taken from the row itself:

```text
$ just check-guard docs/engineering-notes.md \
    '<the xcheck-quant table row, verbatim>' '<same row with 14750 changed to 14751>' \
    TestNotesDocQuantCrossCheckCountMatchesTheCorpus
RED after breaking it -- TestNotesDocQuantCrossCheckCountMatchesTheCorpus notices (looked in ./internal/arch)
```

**The pattern cannot be written out here literally.** Any command printed in this file becomes a
second copy of the text it edits, so check-guard reports exit 2 ("contains it in 2 places") rather
than a verdict -- and it is right to: an edit hitting two copies would describe a different one
from the copy the guard reads. Take the row from line 398 with `grep -n 'xcheck-quant'` and edit
it in place. Measured 2026-12-05: with the row as the pattern, both guards report RED; with the
value alone as the pattern, both report exit 2 and print the two lines.

That refusal is itself the documented exit-2 case, so reproducing these two guards means accepting
one round of narrowing first.

```text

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

然后补了 `TestCheckGuardRecipeReportsBothVerdicts`，真的调用 `just` 并断言四个退出码。选 `docs/engineering-notes.md` 的 xcheck-quant 计数句配 `TestNotesDocQuantCrossCheckCountMatchesTheCorpus`，因为一次完整 RED 实测 0.38 s，能进普通套件；慢的主体就只好加门禁，而加门禁的守卫等于不跑。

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

教训是**文档里的数字要能复算，或者不要写**。当时补的守卫让那三段读 `count.go` 而不是复述数字；
后来这些守卫连同尺寸表一起删了，因为它们在每三次提交里就有两次变红（见 AGENTS.md「数字要有人复算」）。
今天这三段观察里的数字已经不在文档里，`count.go -table` 是唯一的来源。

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

**3. `AGENTS.md` 里命令数的两处写法。** 旧的写法在引号内引用的是改之前的文本，不是自相矛盾。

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

六项**不再全部吻合**。2026-12-03 串行复测（`SCOPE=pkg`，一次一个文件）的结果是：

| 文件                 | 记录           | 复测                            |
| -------------------- | -------------- | ------------------------------- |
| `server/server.go`   | 20 位点 2 存活 | 2/20（2077、3626）              |
| `engine/engine.go`   | 12 里 5        | **0/12**                        |
| `llama/prefix.go`    | 6 里 1         | 1/6（255）                      |
| `gguf/scalar.go`     | 全捕获         | 0/4                             |

`engine.go` 那一行变了，而且不是漂移：`internal/engine/emit_arms_test.go` 现在覆盖了 `emit` 的三条 select 臂，把那五个存活位点锁住了。

**这同时修正了一个曾经的归因。** 上文记着「第 2 轮并行跑过两个 `mutate`，得到 `engine.go 0/12`……那批结果当时就被判为作废」。这次是串行跑出的同一个 0/12——当时的并发确实让那批读数不可信，但「0/12 不可能」这半个理由不成立：那时确实还没有 `emit_arms_test.go`，后来补上了。作废是对的，解释要改。

`server.go` 的存活位点仍是同一对，只是行号从 2028、3574 移到 2077、3626：前者是 `streamOneChoice` 被忽略的返回值，后者是 `send` 里 `json.Marshal` 失败。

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

**3. 守卫文件里的条件跳过。** AGENTS.md 记过 `TestDocsExplainTheirVersionMarkers` 因为「仓库没有 tag 就 skip」而长期失效。查 `internal/quant/gatesdoc_test.go`：**没有一处真实的 `t.Skip` 调用**，`grep` 命中的全是注释里提到 `t.Skip` 这个词。`internal/arch/` 当时同样为零，此后加了 7 处（2026-11-30 的五个提交与 `50f29bd`，逐条列在本文前面「守卫依赖三种外部命令」那一节），所以这句现在只对 `gatesdoc_test.go` 成立。**这一条本身值得记：一次判定被写成「A 和 B 都没有」时，B 的一份新拷贝就会把它变成假的；分开写，就只会烂掉一半。**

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

过程记录不在这里：每一轮怎么找到的、注入了几次，用 `git log` 追溯。这一页只有判据与结论。
