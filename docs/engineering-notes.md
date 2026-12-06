# 工程手记

这份文档记的是**做这个仓库的过程中学到的方法**：什么判据骗过人、哪条守卫会静默失效、哪些数字
靠不住、一次注入为什么没生效。

它和 [架构深入分析](architecture-review.md) 的分工：

|      | 架构深入分析                 | 本文                                 |
| ---- | ---------------------------- | ------------------------------------ |
| 回答 | 这个代码库现在是什么形状     | 改动它的时候怎样才不会被自己骗       |
| 时效 | 某次审计的快照，写完就固定   | 持续累积，每次踩坑后追加             |
| 读者 | 想知道结构问题在哪的人       | 要在这里改代码、写测试、加守卫的人   |

`AGENTS.md` 里的规则各配一句判据，完整的失败案例在这里。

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

## 发布路径上的五个 action，CI 验证不到

`release.yml` 用五个 docker action（setup-qemu、setup-buildx、login、metadata、build-push），
而 CI 的 `docker image` job 走的是手写 `docker build`——那是有意的差异，两边验的事不同。

后果是：**这五个 action 的升级只有在发版时才第一次执行**。`ci.yml` 里的 action 每次 push 都跑，
它们不是。2026-11-30 把它们升到新 major 时，能证明的只有「版本号在 GitHub 上存在」，
不能证明「在发布流程里跑得通」。

没有用一个演练 job 去补这个缺口，理由：演练要么需要真假值（一套只在演练中存在的配置），
要么需要 `release.yml` 的副本（副本会漂移）。用一份分裂的配置验证另一份，比不验证更糟。

真正的缺口是「升级后没人告诉你它坏了」，这一条没补上。原先补在别处，2026-12-02 撤掉了。

`internal/arch` 下曾有一个守卫维护一份带核实日期的已核实清单，workflow 里出现清单外的引用就失败，
清单里有 workflow 不用的条目也失败。它比对的两边是 workflow 与那份手写清单，两份都是「版本号」这个
事实的副本，所以两边一致时它什么都不报：**清单里的版本号被上游 yank、或写成根本不存在的 tag，
它照样绿**。它检查的是「有人动过版本号」，报出来的却是「版本号不对」。

代价落在升级路径上。Renovate 提 `setup-uv` 从 v10.4.0 到 v10.4.1 的补丁升级，版本存在、是最新、
CI 的三个 job 也都跑得通，而 PR 有四个 job 全红，唯一的错误是
`the workflows use astral-sh/setup-uv@v10.4.1, which is not in verifiedActions`。
**依赖变了和依赖不对是两件事，守卫把前者报成了后者**，于是每个升级 PR 都要先补一条与升级无关的断言，
或者被当成「CI 本来就常红」跳过——这正是本档「守卫失效」那几节反复说的失效形态。

清单注释里的动机是抓「Renovate 管不到的引用」。这个动机成立，但它不需要一份版本快照：
`.github/renovate.json` extends `config:recommended`，`github-actions` 是它默认管的 manager，
新加一个 action 时 Renovate 会开出第一条 PR，版本号在那里自动是最新值。
**真正需要人判断的是「这个新 action 该不该用」**，那是评审问题，守卫生不出这个判断，
只会在每次合法升级时拦一下。

发版时如果这五个 action 里有一个坏了，表现会是：tag 已经推上去、release 停在 draft、镜像没发。
推 tag 不可撤回，所以那时只剩删远端 tag 这一条破坏性出路。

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

## 文档守卫该留哪些：一次分类判断，2026-11-30

起因是一条原则：**易变的数值不该写进文档**，写了就要有人复算。那么为文档数字设的守卫，是这条原则的
正确补丁，还是它想避免的负担？`internal/arch` 的测试行数比它守护的生产代码高出两个数量级（复算：`go run ./scripts/count.go -table` 的 `internal/arch` 行；测试条数用 `grep -h "func Test" internal/arch/*_test.go | wc -l`）。
先分类，再判断。

### 三类守卫，只有一类与那条原则冲突

| 类型         | 例子                                                                                                                               | 守的是什么                         | 与「不写数字」的关系           |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- | ------------------------------ |
| **集合成员** | `TestModelsDocListsEveryImplementedArchitecture`、`TestDocsCiteRealPaths`、`TestDocsCiteRealTestNames`、`TestMarkdownLinksResolve` | 文档列的东西在代码里存在、引用没断 | 无关。这是链接完整性，不是计数 |
| **结构一致** | `TestArchitectureReviewSizeTableTotalsAreSummed`、`TestPerformanceWorkerTableIsArithmeticallyConsistent`                           | 文档内部的算术自洽                 | 无关。它不读代码，只读文档自己 |
| **计数对照** | `TestArchitectureReviewCIJobCountMatchesTheWorkflow`、`TestAgentsDocCLISizeFiguresMatchTheTree`                                    | 文档写的 N 与代码数出来的 N 相等   | **正是冲突点**                 |

前两类应当保留，且与那条原则不冲突——它们不做「用数字描述代码」这件事。真正要判断的是第三类，也就是
与代码数量对照的那一类。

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
2. **维护成本 ≥ 被守护数字的价值。** `internal/arch` 占了全仓提交的相当一部分（复算：`git rev-list --count HEAD -- internal/arch/` 与 `git rev-list --count HEAD`）。这些提交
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

也核了 `performance.md` 的快照纪律：两处基准表格都给出了带 `-benchtime=3s -count=3` 的完整复算命令，符合 `AGENTS.md` 那条「快照要写明复算命令」。这两个数本轮没有再跑（一次要几分钟，且 `AGENTS.md` 记过同一份对比用不同 benchtime 会差 19%），只核对它们**声称的复算方法**是否写清。

四处门槛、两处路线图声明、一处快照纪律，全部成立。这一轮没有改动。

### 「现在是 N 例」这类写法会自己过期，2026-11-29

实跑 `just jinja-diff` 得到 `1016 cases compared, 1003 agree with Jinja2, 4 diverge by design, 9 unsupported constructs refused, 1 skipped`，与本文件里几处记录一致。

**那句本来写的是「与『复算清单』两处记录（第 1217、1676 行）逐字一致」，而 `architecture-review.md`
当时只有 1138 行。** 两个行号都在文件外，所以「逐字一致」是拿一个不可能存在的引用核对的——和它上一段
正在处理的问题（指向不存在的章节）是同一个形状，只是这次出错的是行号。数字本身没问题，核对方式
是空的。行号会随文档增长漂移，指针要么指向章节名，要么指向命令。

但同一份文档的建议清单里还写着另一种说法：「门槛从 exit 1 回到 exit 0（当时 598 例，后来 712 例，Qwen3 的构造补进来之后是 908 例，**现在是 967 例**）。」

**同一份文档里两个「当前值」，一个 967 一个 1016。** 三段数字（598 → 712 → 908）是历史，最后那个「现在」在写下时正确，之后语料增长就没人回来改。

改成「598 例 → 712 例 → 908 例 → 967 例；此后再长，当前值见「复算清单」的实跑记录」——保留演化史，把「当前」指向唯一一处会被实跑更新的地方。

**这句修正自己也是错的**：那个「复算清单」章节并不存在，所以它把一个过期的数字换成了一个悬空的
指针。后来才改成指向 `just jinja-diff` 这条命令。教训与正在处理的问题完全一样——**「指向单一事实源」
必须是能打开的**，否则只是把「会过期的数字」换成「永远打不开的门」。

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

`CHANGELOG.md` 顶部那条：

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

**五条全对（2026-11-29 那次）。** 这个结果本身值得写下来，因为前面几轮记的多是过期的数字（§suite 计时的 7.0s、§`Float32s` 的两种覆盖率、§并行加速比 17%）。同一份文档里有一整段是准确的，说明「过期」不是这份文档的常态，而是那些**没有被复跑过**的段落的常态。

**「全对」只对那一天成立。** 2026-12-06 复跑，`just jinja-diff` 已经是 `1509 cases compared,
1441 agree`——语料长了 493 例，这一行停在了 1016。同一段里另外四条（rope/quant/pre/fixture）
现在都有守卫，所以它们不会重演这件事；jinja 这条没有，只能靠人回来跑，而人没有回来。这恰好是
上面那两句判据的反例：五条同等「可执行」，能守住的是那四条能从代码推出数字的。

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
| `TestNotesDocQuantCrossCheckCountMatchesTheCorpus` | `14750 个值` → `99999 个值`           | **RED** |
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

**第一处是「剩下」。** 那三个刚被 `check-guard` 验过的守卫——`TestDocsCiteRealTestNames`、`TestNotesDocQuantCrossCheckCountMatchesTheCorpus`、`TestArchitectureReviewStatesTheMarkdownFileCount`——**本身就在这 46 个里面**。实测在 `14ea136` 上按「测试直接或经同包 helper 读到某个 `.md`」这个定义数，集合是 46 个，三个都在其中（`grep -c` 得 3）。所以「剩下」是 43。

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

`docs/configuration.md` 的 flag 表里 `--policy` 只有一句定义，默认值写在同一节后面的散文里：「`fifo`, the default, is submission order」。已有的 `TestConfigurationStatesDefaultsThatTheCommandsUse` 只认四种 flag 的默认值（`shutdown-grace`、`addr`、`max-active`、`timeout`），**`--policy` 不在其中**，而它的默认值就是调度行为。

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

新增 `TestReadmeContainerTagIsTheNewestRelease`：取 README 里的 tag，与 `git tag --list` 取的交集比对。**不拿 `.cz.toml` 的字面量做对照**——那样两边可以一起改、一起错；git tag 是发布时真正推上去的东西，也是 `release.yml` 唯一会产出的依据。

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

**`docs/cli.md` 那边是对的**（五处 finish reason 一个不少地列出来），而且它把这件事当成一个卖点：「the two cannot drift: `stop`, `length`, `cancel`, `abandoned` and `error`」——说的是指标标签与 HTTP `finish_reason` 字段来自同一个 `FinishReason.String`，因此不会分叉。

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

这条守卫检查的是**句子描述的性质**，不是数字本身：每个被引用的行必须是 `ew.err` 检查，且**紧邻上一行是 `tw.Flush()`**。它后来换成了按函数名检查的 `TestLintConfigNamesTheFunctionsItExcludes`，理由见本节末尾。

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

那条守卫沿用上一轮的做法：**守性质不守数字**——被引用的行必须同时含 `newEventWriter` 与
`eventEnvelope{`。代码移动且行号已更新 → 绿；只移动不改 → 红。

（**它已于 2026-12-05 删除。** 那条注释里的行号在一次无关的修复中被撞坏，于是改成只写函数名
`streamResponse`：事实由 `TestModernGoDocCitesTheEnvelopeConstruction` 按名字核对，而「这条注释还写着
那句论证吗」由 `TestServerTestCitesTheEnvelopeConstruction` 守。这里保留原文，因为它记录的做法在当时
是对的；旧名字不再写出来，因为本文档不允许提一个不存在的测试。）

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

新判据写进了 `TestReleaseWorkflowProducesTheTagsReadmePromises`，而我最初对着 `TestReadmeContainerTagIsTheNewestRelease` 注入——那是另一个测试，自然一直绿。**「注入不生效」的第二次误判**（第一次是变量遮蔽，前几轮记过）。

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

`TestNotesDocCrossTargetCountMatchesTheJustfile` 从列表本身重算。顺带查每项**恰好一个斜杠**，因为配方的循环靠 `split` 一次得到 GOOS/GOARCH。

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

### `docs/modern-go.md` 说「全仓没有具名函数类型」，实际有一处，2026-11-29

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

### `modern-go.md` 里「5 处 errors.As」这个数写了两遍，只守了一处，2026-11-29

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

逐个读回 `CGO_ENABLED=0` 标记，三个抽查目标（linux/amd64、darwin/arm64、windows/amd64）**各命中 2 处**。这与 `TestNotesDocCrossTargetCountMatchesTheJustfile`、`TestReleaseWorkflowProducesTheTagsReadmePromises` 的名单一致。

「不能运行的目标也能这样查」——标记写在二进制文件里，读得到。这是 cross-build 这个 job 唯一能对 macos/windows 做的事。

## 本轮顺带核对的三处

1. **哨兵错误都有真实返回点。** 全仓 4 个 `errors.New` 哨兵：`gguf.ErrNoTensor`（上一轮补的 `%w`）、`llama.ErrPoolExhausted`、`engine.ErrPoolExhausted`、`engine.ErrQueueFull`。后三个都在生产路径上返回，且都有 `errors.Is` 消费方；`engine.ErrPoolExhausted` 与 `llama.ErrPoolExhausted` 是从两层同名哨兵，`engine.go:694` 让两个都能命中，`engine_test.go:3468` 与 `:3472` 分别断言，这是有意设计而不是漏写。

2. **README 的 `At a glance` 表逐行可核对。** 其中「binary16, every one of the 65,536 patterns」对应 `f16_test.go:234` 的 `for h := range 0x10000`，穷举测试真实存在。

3. **没有 `TODO`/`FIXME`/`XXX`/`HACK` 遗留标记**（唯一命中的是 `render.go:363` 注释正文里的单词）。

## 一次 `&&` 链导致的静默失败

`for f in ...; do ...; done && just clean` 这条链里，`grep -c` 对不存在的文件返回 1，于是整条 `&&` 短路，`just clean` 没跑。`bin/` 于是留着五个交叉编译产物，下一轮 `ls bin/` 才发现。

**判据：清理命令单独一条，不挂在 `for` 循环后面。**

### 14750 这条守卫复算了格式数，但块数是手写的，2026-11-29

`TestNotesDocQuantCrossCheckCountMatchesTheCorpus` 会从 `qdump_test.go` 的表里读每个格式的 `blockSize`，乘以块数得到总值，再和 `docs/engineering-notes.md` 的「14750」比。公式那一半是真复算，另一半不是：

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

发布号在三个地方各写一份：`.cz.toml` 的 `version`、`CHANGELOG.md` 的标题、README 的容器示例。后两个已有守卫（`TestChangelogHeaderNamesTheNewestRelease`、`TestReadmeContainerTagIsTheNewestRelease`），第一个没有。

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

三处都对，但**一处守卫都没有**。README 那一个 tag 有 `TestReadmeContainerTagIsTheNewestRelease`，`.cz.toml` 的版本号有 `TestCzVersionMatchesTheNewestTag`，这两条都不看这三份清单。打 `v0.4.0` 时三处会同时过期，而全部测试仍然绿。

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

### `internal/chat/doc.go` 的清单漏了四个构造，而它们全在 `docs/usage.md` 里，2026-11-30

`internal/chat/doc.go` 自称是这一层的参考页，逐个枚举它实现的构造。七个 loop 字段、六个字符串
方法、八个过滤器、七个 is-test 都有守卫盯着（`TestDocumentedFiltersMatchTheParser`、
`TestDocumentedIsTestsMatchTheParser`）。但清单漏了四项，而**这四项都已经实现**：

| 构造                                        | 代码位置                                  | doc.go | usage.md |
| ------------------------------------------- | ----------------------------------------- | ------ | -------- |
| `namespace(...)` / `{% set ns.x = ... %}`   | `eval.go` 的 `if t.name == "namespace"`   | 无     | 有       |
| `.items()` 与双名 `for` 头                  | `evalStringMethod` 的 `items` 分支        | 无     | 有       |
| `for` 头级的 `if` 过滤                      | `parse.go` 的 `parseFor`                  | 无     | 有       |
| `<`、`>`、`<=`、`>=`                        | `evalBinary` 的排序分支                   | 无     | 有       |

发现方式是一段临时探针：把每个怀疑的构造 `Parse` + `Render` 一遍，再 `rg` doc.go 找它的名字。
七项全部渲染成功，四项在 doc.go 里一个都搜不到。**「代码有、参考页没有」是这份文档最不容易
自查的方向**——读者按 doc.go 判断能伺候哪些 checkpoint，会得出比实际更窄的结论；而这四处漏掉
的正好是 Qwen3 与 Mistral 的模板能不能渲染的关键。

判据：同一份事实写在两份文件里，有守卫的那份不会烂，没有的那份会。usage.md 每次加构造都更新，
doc.go 没有对应的守卫，于是它落后了四个版本。

## 新守卫：把清单和实现都变成可执行的

`TestDocumentedSubsetMatchesTheImplementation`（`internal/chat/docsubsets_test.go`）用四段检查：

```text
每行的探针仍渲染出期望输出        ← 构造被删或行为改变时红
每行的 marker 仍出现在 doc.go     ← 文档被改写、丢掉这项时红
loopValue 的字段 ∪ stringMethods  ⊆ 表里的名字  ← 往代码加构造而不能不进表
unrenderedMethods 里每个方法仍被拒绝            ← 悄悄实现一个方法时红
```

第三段是从代码现读的，不是又抄一份清单：`loopValue(0, 2).fields` 和 `stringMethods` 就是实现
自己的表，加一项就要求表里也有一行。第四段补的是反方向——`evalStringMethod` 的 switch 里加一个
方法对字符串立刻可用，而 `stringMethods` 加不加都不影响它能用，所以只查那一张表会放过「实现了
却没进文档」。

六种注入全部先 `go build` 再跑，各自红在不同的断言上：

```text
删掉 doc.go 的 namespace 那一条              → "doc.go no longer contains \"namespace(\""
删掉 loopValue 的 revindex0                   → "rendered \"\", want \"10\""
把 items() 分支改成 items_disabled            → "does not render: method \"items\" is not implemented"
给 evalStringMethod 加一个 upper 分支         → "upper() rendered \"AB\""
给 loopValue 加一个 depth 字段                → "loopValue sets \"loop.depth\" but ... no row"
给 stringMethods 加一个 upper 名字            → "stringMethods implements \"upper\" but ... no row"
```

这张表的价值不在它列了多少行，在于**每一行都是可执行的**。「doc.go 说支持 X」这句话没法验，
`{% for k, v in tool.items() if k != "return" %}` 渲染出 `role=user;` 可以。

顺带把 `docs/architecture-review.md` 的尺寸表改成当前值：`internal/chat` 代码行 3744 → 3767、
测试行 5904 → 6104（新增的这个测试文件），合计 30744 → 30767、82025 → 82225；观察 1 的 8642/11.7
变成 8665/11.8，观察 2 的 chat 比值 1.58 → 1.62。这些是快照，守卫只验它们与 `count.go` 一致。

### `docs/usage.md` 的三份名单是第二份副本，没有守卫，2026-11-30

上一节给 `internal/chat/doc.go` 的构造清单补了守卫。同一个事实在 `docs/usage.md` 的
「The chat endpoint」一节还有一份，用一段 773 字的句子写成：八个过滤器、七个 is 测试、
六个字符串方法各列一遍。**只有 doc.go 那份有守卫。**

这次实测三份名单当时都是对的——但这是运气，不是结构。判断依据是那次改动本身：加一个过滤器要改
`supportedFilters`、`evalFilter`、doc.go、usage.md 四处，前两处由编译器和上一节的测试盯着，
doc.go 由守卫盯着，usage.md 一个字都不会变。

`TestUsageDocTemplateSubsetMatchesTheCode`（`internal/chat/usagesubset_test.go`）补上，用三段：

```text
段内按分隔词切出三份名单，各与代码表双向比：
  过滤器    ↔ supportedFilters
  is 测试   ↔ parser 本身（每个名字 Parse 一次）
  字符串方法 ↔ stringMethods
```

几个具体的选择：

- **按分隔词切段，不按正则整段抓。** 第一版用一条正则 `and the … filters` 抓过滤器，
  它匹配到句子中间的 `and the` 就结束了，名单只剩七个名字里的六个，报的是「doc.go 少了 trim」——
  一条看起来像文档错、实际是正则写宽了的失败。改成先定位整句（从 `evaluates a subset of it`
  到结尾的 `filters.`），再按分隔词切成三段，每段只含一份名单。
- **切不出段就 fatal，不返回空列表。** 空列表会让双向比较把每个名字都报成「文档没写」，
  读起来像整段被删，实际只是措辞改了。现在报的是「no longer states ... in the form this test reads」
  并打印整句。
- **is 测试的名单写在测试里。** parser 没有对应的表——`parseCompare` 的 switch 就是清单。
  上一节的 doc.go 守卫双向锁着它，所以这里手写七个名字是安全的：代码里多一个而这里没跟上，
  那条守卫会先红。

五种注入，每次先 `go build`：

```text
usage.md 加一个 `map` 过滤器        → 红：「promises something a checkpoint using it would be refused for」
usage.md 删掉 `string`              → 红：「implements the "string" filter but ... does not name it」
把 ", the string methods" 改成 ", the text methods" → 红：「no method list; the paragraph was rewritten」
给 stringMethods 加 upper           → 红：方法名单里没有它
usage.md 删掉 `defined`             → 红：is 测试名单里没有它
```

判据：**「两份文档写同一件事，只有一份有守卫」本身就是缺陷**，即使没有漂移也值得补。上次是这个
仓库在 is 测试上踩过的（`docs/usage.md` 全、doc.go 缺两个），这次的形态是反过来，而两次的共同点是
补守卫之后才有人能确认它们一致。

### doc.go 里「前两个过滤器」这句话，指向的已经不是 first 和 last，2026-11-30

`internal/chat/doc.go` 的过滤器那一节写着：

> eight filters: trim, tojson, length, first, last, list, string and selectattr. **The first two of
> those** answer none for an empty sequence rather than failing -- Qwen3's template writes
> `content.split('</think>')|last` …

「前两个」指的是 `trim` 和 `tojson`。`trim` 对序列直接拒绝（"trim is a string filter"），
`tojson` 永远不返回 none。**这句话从 `2cb2763` 起就是错的**，而它写下的那一刻是对的：

```text
five filters: trim, tojson, length, first and last. The last two answer none ...
```

`2cb2763` 把过滤器从五个扩到八个，`selectattr`、`list`、`string` 插在 `first`、`last` 后面，
同时把「The last two」改成了「The first two」——位置词跟着插进来的元素一起挪错了方向。
两处改动在同一个提交里，改完两边都不对。

这件事值得记，因为**它不触发任何防线**：八个过滤器逐个都在 `supportedFilters` 里，名单守卫
（`TestDocumentedFiltersMatchTheParser`）双向全绿，因为那句话根本不提名字，只提位置。位置词是
文档里唯一一种「不会拼错、也不会少一个」的断言形态。

修法是把位置词换成语义：`first and last answer none for an empty sequence`。同时补一条守卫，
因为它有可执行的形态——**「哪个过滤器对空序列返回 none」是个能问八次的问题**：

```go
for name := range supportedFilters {          // trim 除外，它对序列按设计拒绝
    {{ messages[0:0]|<name> is none }}        // first/last 必须 True，其余必须 False
}
```

用 `messages[0:0]` 而不是 `messages` 加一个空列表，是因为后者让两个操作数变成同一个值，
读的人分不清过滤器拿到的是哪一个。

三次注入，都先 `go build`：

```text
first/last 的 len==0 分支返回 strValue("")     → 红：got False, want True
length 的 list 分支在 len==0 时返回 none       → 红：got True, want False
（把这条守卫改回只读 doc.go 的位置词）         → 它读不出「前两个」是谁，这条防线就不存在
```

第三条是这条守卫存在的理由：`doc.go` 写的若是位置，没有任何机械办法判断它指的是谁；写成名字之后，
守卫才有一个可以逐项验证的断言。

判据：**文档里少用位置词，多用名字。** 位置词在列表增长时会静默指错，而它错的方式（一个拒绝、
一个返回 `[]`）都不会让任何一条既有断言变红。同一轮里 `internal/chat/doc.go` 的另一处
`loop` 字段清单也是同样的形态，只是那边列的是名字。

### 渲染预算漏算循环迭代，一个 190 KiB 的 prompt 能跑满 20 秒不停，2026-11-30

`internal/chat` 有两个渲染上界，`maxRenderNodes`（10 万次求值）和 `maxRenderBytes`（16 MiB）。
节点预算是防指数爆炸的那一个，它的注释里写着八层嵌套 for 会花 17.4 秒产出 16 MiB，
所以计数要在分配之前拦住。

**它数的是 `renderNode` 调用，而 `for` 循环的每一次迭代不调用这个函数。** 循环体的节点
按「每轮每个节点」计费，一个**空 body** 一个节点都没有，于是：

```text
{% for a in text|list %}{% endfor %}
```

跑多久都是 0 次计费。两层嵌套就是 n²，预算读数仍然是 2。iterable 只求值一次，但每一轮
都要建 frame、建 loop value，那是 n 次真实分配。

**实测的逃逸路径**，用的都是一个请求真能带来的尺寸：`maxBodyBytes` 是
`ContextLen × 48` 字节，4096 位置的模型接受约 190 KiB 的 prompt，`|list` 把它变成 19 万个元素。

| 模板                           | 修之前                                                    | 修之后      |
| ------------------------------ | --------------------------------------------------------- | ----------- |
| 两层嵌套、空 body              | 20 秒后仍在跑，预算未触发                                 | 0.11 s 拒绝 |
| 三层嵌套、空 body              | 20 秒后仍在跑                                             | 0.11 s 拒绝 |
| 单层、空 body + 输出一个字符串 | 渲染成功（这就是「无界」的直接证据：194560 次迭代不计费） | 拒绝        |

单层那一条是这次最有用的探针：它既不指数、输出也不大，**两个上界都不该管它，只有迭代计费
能管**。三层那条反而不是好探针——没修的话它最终会被外层循环的节点数拖到预算，只是要几分钟。

修法是每一轮 `charge()` 一次，位置在 `bindForNames` 之前。三条测试，都带 5 秒硬超时，
这样回归时是红测试而不是挂死的套件：

```text
TestLoopIterationsAreCharged                    三层（两层/三层/单层）
TestLoopIterationChargeLeavesRealTemplatesAlone 400 轮对话仍渲染
```

注入（先 `go build`）：去掉那行 `charge()`，三条子测试全红——两条报「still rendering after 5s」，
单层那条报「rendered without an error; the loop ran 194560 times uncharged」。第二条测试在注入
下仍然绿，这是对的：它证明的是反向——真实的模板没有被新计费误伤。

**这条发现的形态值得记：预算的计数点和它声称保护的工作不是同一个东西。** 注释说
「Counting evaluations catches the same shape in milliseconds」，而它数的是节点不放循环，
两者在有循环体的模板里恰好重合，在没有循环体时完全脱钩。只用放大的输入去试一个上界，
不如先问「这个上界数的是什么动作，哪些动作不做这个动作」。

顺带：`maxRenderBytes` 没有被牵连。它是每次 `write` 检查的，跟节点数无关，那条路径上
没有类似的洞。

### 同一个洞的另外四个面：不是循环不收钱，是「按序列长度做工的动作」都不收钱，2026-11-30

上一个提交给 `for` 循环的每次迭代计费，堵住了空 body 那条路。当时记下的判据是
「这个上界数的是什么动作，哪些动作不做这个动作」。按这条判据继续查，同一个洞还有四面：

| 模板形态                                       | 为什么漏                                    | 修之前（190 KiB 操作数） |
| ---------------------------------------------- | ------------------------------------------- | ------------------------ |
| `{% for b in big if false %}{% endfor %}`      | 头级 filter 逐项走一遍，全被滤掉，body 空转 | 15 秒未返回              |
| `{{ text\|list }}` 放在循环里                  | 每个 rune 造一个 value，按输入长度线性      | 15 秒未返回              |
| `{% if 'q' in big %}` 放在循环里               | 逐项扫一遍                                  | 15 秒未返回              |
| `{{ objects\|selectattr("role") }}` 放在循环里 | 每项跑一次 test                             | 5 ms（这条本来就没事）   |

第一行是上一次修法的直接残余：**filter 全拒绝时内层循环一次都不迭代，于是内层一次都不计费，
但头级 filter 已经走完了整个序列。** 后面三行是另一类——节点计费按「一次求值 = 一次」算，
而这些动作一次求值的代价是 `len(操作数)`，而操作数由请求决定（`chat_template_kwargs`
可以装任意 JSON，1 MiB 的 body 能装十万个短字符串；`|list` 把字符串变成每 rune 一个元素）。

**修法是给求值器同一个计数器。** `renderBudget` 从 `renderer` 挪到一个由 `scope` 持有、
每个子帧共享的结构体上——求值器没有 renderer 可问，而它才是做这些走查的地方。
计费点：节点、循环迭代（上一提交）、头级 filter 每项、`|list` 每 rune、`split` 每段、
`in` 每元素、`selectattr` 每项。

### 这一步的第一版是个回归：大 prompt 被拒了

按「每元素一步」计费之后，一条完全正常的模板被拒：

```text
{% if 'needle' in messages[0].content %}     190 KiB 的消息，一次子串查找
→ refused: more than 100000 steps
```

**固定的步数上限分不清「输入大」和「重复读输入」。** 一条 190 KiB 的消息读一次，和 200 个元素的
循环把同一条消息读 200 次，访问的元素数一样多——前者是合法的长 prompt，后者是攻击。

判据：**上界要限的是重复，不是尺寸。** 所以预算改成

```text
maxRenderNodes（10 万，固定的重复额度）+ 一次遍历调用方绑定内容的量
```

`value.elements()` 数的是「遍历这个值一次要花几步」：字符串数 rune 数（因为 `|list` 和 `split`
就是这么遍历它的），容器递归。于是「读一遍请求」永远在额度内，第二遍才开始扣固定额度。

这条是被**反向测试**逼出来的，不是被攻击测试：先只写了攻击的四个用例，全部变红；
补上「合法大请求」这一列之后，`|list` 和 `in` 的两条立刻红。**只验一条边界会得到一个偏的守卫。**

### 五处计费要五次独立注入

第一版测试把大字符串用 `x|list` 传进去，删掉头级 filter 的计费后仍然绿——同一条模板里 `|list`
的计费顶上了。改成把 big 作为**列表变量**传入，再把每次走查的**操作数**分开
（big / little / text / parts），五条计费才各自可验：

```text
删头级 filter 计费 → for header filter 红（5s 未返回）
删 |list 计费      → list in a loop 红（无错渲染完）
删 in 计费         → in in a loop 红
删 selectattr 计费 → selectattr in a loop 红（5s 未返回）
删 split 计费      → split in a loop 红
```

**「注入变红」不证明拦的是那条计费，只证明这条模板被合起来拦住了。** 要证明某一处必需，
测试里就不能有第二处盖着同一段工作。

**每条计费都要单独注入，否则会互相遮蔽。** 第一版测试用 `x|list` 做操作数，删掉头级 filter 的
计费后仍然绿——因为同一条模板里 `|list` 的计费顶上了，预算照样爆。改成把 big 作为**列表变量**
传进去，两条计费就分开了。四次注入，每次只删一处：

```text
删头级 filter 计费 → for header filter 红
删 |list 计费      → list filter 红
删 in 计费         → in over a sequence 红
删 selectattr 计费 → selectattr 红
```

四条都红在同一句「still rendering after 5s」。这条是这轮最有用的方法教训：
**「注入变红」不证明拦的是那条计费，只证明这条模板被合起来拦住了。** 要证明某一处计费
必需，测试里就不能有第二处计费盖着同一段工作。

反向测试仍然留着（60 轮对话 + 122 KB prompt，走 selectattr / `in` / split 三种真实形态），
它在全部四注入下都应该绿——它验的是「没误伤」。

顺带：`renderNode` 因为多出来的计费注释从 100 行涨到 103，跨过了 `>=100` 的门槛，于是
`for` 那一支被抽成 `renderFor`（55 行）。这不是为了数字好看——那一支本来就该独立命名：
它的两条计费规则、header filter 的求值时机、`loop.length` 只数留下的项，三件事凑在一起
才说得通，而 `renderNode` 本身只该是「分派」。

### 自引用命名空间把进程打死了，2026-11-30

上一节在给渲染预算补计费时，我一直在问「哪种模板能让预算失效」。换一个问法就找到一个更糟的：

```jinja
{% set ns = namespace() %}{% set ns.self = ns %}{{ ns|tojson }}
```

不到四十个字符，实测 `fatal error: stack overflow`（`goroutine stack exceeds 1000000000-byte
limit`）。**这不是一条请求失败，是进程退出**——同一个服务器上正在生成的其他序列一起死。

`namespace()` 返回的是可写袋子，`{% set ns.self = ns %}` 只是检查目标是 namespace，不检查赋进去的
值是不是它自己。于是值图里出现了环。

**三条走查各自递归到死，一条比一条难想到：**

| 走查                        | 触发方式                                    | 什么时候跑              |
| --------------------------- | ------------------------------------------- | ----------------------- |
| `variableValue`             | Go 调用方传一个自引用的 map（JSON 装不下）  | 渲染之前，转换变量时    |
| `value.elements`            | 上一轮我自己加的预算额度计算                | **每一次渲染**          |
| `writeJSONDepth`            | `tojson` / `tojson(indent=n)`               | 模板真的用 tojson 时    |

第二条最值得记：**它是上一轮为了修「无界工作」加的，自己成了一个无界递归**。给预算算额度的那段
代码，跑在任何模板执行之前、对每个调用方变量跑一遍——它比被它保护的东西更早被触发。

修法是共用一个 `maxValueDepth = 64`：`tojson` 越界写 `null`（仍是合法 JSON，prompt 还能用），
`variableValue` 越界返回哨兵错误。

**错误消息也要试。** 第一版把哨兵错误在每个层级 `wrap` 一次，于是 64 层 `field "self":` 连成
一行，真正的原因在 1000 字符之外。加了 `wrapVariableErr`：碰到哨兵就停止加前缀，最后是
`variable: "v": a value nested more than 64 levels deep, ...`，103 个字符。

**`elements` 的那条守卫没有测试，这是有意的。** 环走不到它——`newScope` 量的名字全部经过
`variableValue`，而它已经拒绝了环；模板自己的 namespace 只进 scope，不进 `newScope` 看的 vars。
我写了一条直接调 `v.elements()` 的测试，注入时发现它照样绿（因为 `variableValue` 先返回了错误，
测试走了 early return），于是删掉，改成在注释里写清为什么不可达。**一条为错的理由通过的测试比
没有更糟**，这条 AGENTS.md 里的话，这轮差点又犯一次。

三次注入，先 `go build`：删 `writeJSONDepth` 的界 → 栈溢出；删 `variableValueAt` 的界 →
栈溢出；两条都以 `fatal error: stack overflow` 结束，**不是测试失败而是测试进程死掉**——
这本身说明这个缺陷的形状：它不会给你一条红的断言，它给你一个空白的 CI 输出。

顺带确认了另外四处走查（`value.print`、`equalValues`、`in` 的 map 分支、`selectattr`）遇到环
都不递归：要么按值比较、要么只看一层字段。

### 一次端到端核对：合成 fixture 与真实 checkpoint 各跑一遍，2026-11-30

本轮前三个提交改的是 `internal/chat` 的渲染预算。那些测试用的都是构造出来的变量，所以这轮
另外起真服务验了一遍「预算改完之后，真实模板还对不对」。没有发现缺陷，记录是为了下次不必重查。

**真实 checkpoint 这一轮第一次跑通。** `/tmp/qwen2-f32.gguf` 的横幅一直是
`chat: neutral transcript (the model declares no tokenizer.chat_template)`，看起来像转换器不写
模板。实际是**那个文件建于 2026-11-28，早于 `7659947`**，重新转换一次即可：

```text
uv run --offline --with numpy python3 scripts/hf_to_gguf.py /models/Qwen2.5-0.5B-Instruct /tmp/q2b.gguf
uv run --offline --with gguf python3 -c "..."   # → ['tokenizer.chat_template', 'tokenizer.ggml.model']
serve --model /tmp/q2b.gguf                     # 横幅: chat: model template
```

**判断「工具不写某个键」之前，先看产物是什么时候生成的。** 这是「范围错误」的又一种形态：
我查的是转换器源码（它写这个键），产物却比代码旧。`ls -la` 一行就能分开这两种情况。

跑过的四条，都是合成 fixture 跑不出尺寸：

| 路径               | 请求                 | 结果                                           |
| ------------------ | -------------------- | ---------------------------------------------- |
| 真模板，60 轮对话  | 每轮 1500 字节       | 200，`prompt_tokens=11837`，133 s              |
| 真模板，单条长消息 | 180 KB               | 400 `context_length_exceeded`，`45032 > 32768` |
| 真模板，500 个工具 | 每个 schema 200 字节 | 400，同上                                      |
| 无模板模型         | 同一个请求           | `model_not_found` 先于任何模板逻辑             |

第二条是有用的：**它证明预算没有误伤。** 180 KB 的 prompt 先被 tokenizer 变成 45032 个 token，
再被上下文检查拒掉，全程没碰到渲染预算。前三个提交改的正是「大输入不该被拒」，这条是它的
真实端点对照。

**另一条查过但没问题的：stop 序列。** `cutAtStop` 是 `O(len(stop) × len(text))`，在每个流式块上
跑一次。实测 8000 条、每条 100 字节（832 KB body，正好在 `maxBodyBytes` 的 1 MiB 下限以内），
非流式 1.26 s、流式（1024 个 max_tokens）1.14 s，与 50 条时无差别——因为生成的文本只有几百字节，
`strings.Index` 对短 haystack 是常数级。把 stop 加到 2000×2000 时先被 413 挡住。**这条不需要改。**

一条被自己的记录骗过的：`/tmp/r.json` 里有一条「pool holds 64 (1024 positions)」的错误，
而我起的服务器是 512 blocks。那是**上一个会话留下的文件**（`ls -la` 显示 03:47），`curl -o`
覆盖失败时才被我读到。判据同上：**读一个文件之前先看它的时间。**

### `tokenize/doc.go` 把「检查最充分」的三个族写成了「没有外部对照」，2026-11-30

这一节接的是本文件早先那条判据：**同一份事实写在两份文件里，有守卫的那份不会烂，没有的那份会。**
这次腐烂的那份是包参考页，而守卫在脚本的自述里。

`internal/tokenize` 有两个对照工具：

| 工具                          | 覆盖          | 期望值从哪来                    |
| ----------------------------- | ------------- | ------------------------------- |
| `pre_reference_cases.go`      | 34 族里的 16  | llama.cpp 表达式逐 pass 套用    |
| `scripts/pre_xcheck.py`       | 34 族里的 10  | 各族上游自己发布的正则，Python  |

doc.go 原文：

> Two families have a second instrument, scripts/pre_xcheck.py … gpt2 … and llama3.

**实际是十个。** 更糟的是上一段：

> The other eighteen -- **llama3, qwen2 and gpt2 among them** -- have no such table.

llama3、qwen2、gpt2 这三个族恰恰是 `pre_xcheck.py` 覆盖的、证据最强的那批。参考页把最好的三个
当成了「只有间接证据」的例子。读者据此决定信多少，结论正好反了。

**已有的守卫守错了文件。** `TestPreCrossCheckDocstringCountsTheFamiliesItCovers` 早就在守同一件事，
但守的是 `pre_xcheck.py` 自己的 docstring（那句曾经写「Four families are covered」而实际是十）。
教训被用在了脚本上，没用在我们自己读的参考页上。

修法两步，顺序要紧：

1. 先改文档：数量改成 Ten，例子从那十八个里取真的（bloom、falcon、whitespace、mbert）。
2. 再加 `TestTokenizeDocStatesTheCrossCheckFamilies`：族数与名字都从脚本现读，不另抄一份。

### 第一版守卫对着缺陷是绿的

我第一版写的检查是「cross-check 那一段里出现的族名必须都在脚本里」。把原始缺陷放回去
（`-- llama3, qwen2 and gpt2 among them --`）之后，**它照样绿**——那三个名字在**上一段**，不在
我盯的那一段。

判据：**守卫要对着它声称抓的那个缺陷做注入，不是对着邻近的缺陷。** 改成正则抓
`-- a, b and c among them --` 这个从句本身之后，注入立刻红：

```text
doc.go gives "llama3" as an example of a family with no external reference,
but pre_xcheck.py covers it; the reader is told to distrust a rule that has the
stronger of the two checks.
```

第三次注入是「改写文档」方向：把那句从句整个删掉，守卫报
`doc.go no longer introduces the reference-less families with a -- a, b and c among them -- clause`，
而不是静默读不到东西就通过。这条是 AGENTS.md 明确要求的形态。

### `quant/doc.go` 隔三十行说了两遍相反的话，2026-11-30

同一个文件里：

```text
第 59 行  Neither check compares expanded values against another implementation, and that
          gap was closed once by hand: ...
第 92 行  scripts/quant_xcheck.py decodes the same bytes from ggml's published layout in
          Python and compares bit patterns. Every format this package registers is covered
          -- all fourteen
```

**第二段描述的正是第一段说「不存在」的那件事。** 59 行写于 `e655a8e`（2026-11-22，只加了 8 行
文档），而 `quant_xcheck.py` 后来落地时没有人回去改它。第一段还有一句
`a re-run needs the gguf package and a few lines of glue` —— 那里的 `gguf` 指的是 **Python 的
gguf 包**（`gguf.quants.dequantize`，实测存在），不是 `internal/gguf`，后者根本没有反量化器。
我第一次读成后者，差点判成「引用了不存在的东西」。

修法是把 59 行改成「这两项检查各自看字节和扩散，都不看展开后的值，所以下面那个脚本才有必要」，
把否认句撤掉。**只撤否认不够**——我第一版把句子改成 `Neither of those two compares ...`，
换了个说法，否认还在。守卫第二次注入时立刻抓到了，报的正是这句。

### 守卫：两份清单 + 一句话

`TestCrossCheckCoversEveryCodec`（`internal/quant/xcheckcover_test.go`）三段：

```text
每个 codec 在 quant_xcheck.py 的 DECODERS 里有对应项   ← 加格式忘了加对照时红
每个 Python decoder 在 codecs 表里有对应项             ← 脚本测了不存在的格式时红
doc.go 的 "covers all fourteen formats" 与实际相等
doc.go 不得再出现「没有检查比较展开值」的断言
```

前两段是双向的，各覆盖一种漂移。第三段里的数量用**英文字**读（`fourteen`），所以改写句子会让它
fail 而不是静默找不到。

第三段还有一个陷阱：doc.go 里那句「本段曾经否认过这件事」**引用了旧措辞**。守卫如果不理会引号，
就会在解释上开火。解法是比对前先剥掉双引号内的内容——这样「断言回来了」与「有人把旧断言抄下来
说它错了」才分得开。

四次注入，先 `go build`：

```text
covers all fourteen → ten            → 红：「this package has 14 codecs」
把否认句原样放回                      → 红：「the two paragraphs contradict each other」
从脚本删掉 IQ4_NL 的 decoder          → 红：「IQ4_NL has a codec here but no decoder」
（未注入）                            → 绿
```

第二条第一次没红，因为我的正则写的是 `\bother implementation`，而原文是 `another`；
`\b` 在 `another` 内部不成立。改成同时接受两种拼写才红。**注入没红时先怀疑正则，再怀疑代码**——
这是本文件记过的同类错误第四次出现。

### `models.md` 引的上游枚举名，在发布的包里查不到，2026-11-30

`docs/models.md` 论证 `mistral` 这个架构名已经退役，证据是 gguf-py 的枚举里已经没有它：

> only `mistral3`, `mistral4` and `mistral-large4`

按这句话去复算，用 `uv run --with gguf` 装上的是 0.19.0（离线缓存与在线最新版都是），枚举里**只有
前两个**：

```text
$ uv run --with gguf python3 -c "from gguf.constants import MODEL_ARCH; \
    print([a.name for a in MODEL_ARCH if 'MISTRAL' in a.name])"
['MISTRAL3', 'MISTRAL4']
```

我差点把它写成「文档写错了」。查 llama.cpp 的仓库才知道第三个确实存在：

```text
$ curl -s .../llama.cpp/master/gguf-py/gguf/constants.py | grep -E '^\s+MISTRAL'
    MISTRAL3         = auto()
    MISTRAL4         = auto()
    MISTRAL_LARGE4   = auto()
```

**两个都对，差别在读的是哪一份**：仓库里的 `constants.py` 有，发布的 `gguf` 包没有。写的人读的是
仓库，复算的人装的是包，而句子没有说是哪一份。

判据：**引用上游事实时，写清读的是仓库、tag 还是发布的包。** 这三者在同一个名字上可以相差一个
版本，而这个差异在本仓库里正是「范围错误」的另一种形态——前几次是搜错了目录，这次是读错了来源。

改法不是把数字改成 2（那样等 0.20.0 一发布就过期），而是把那句话拆成事实和差异两句，并把两条
复算命令都写进正文。**这条没有守卫，也不该有**：判据来自网络上另一份代码，而单元测试不许联网。
写在文中让人能跑，比写一条会红的假守卫好——AGENTS.md 对「测试层面不可观测」的处理就是这一条。

### 一次针对「容量与日志」的端到端核对，2026-11-30

前几轮查的是文档与代码的一致性。这轮换成「文档描述的行为，真服务器上是不是这样」，用
`/tmp/qwen2-tiny.gguf` 起服务实测。**没有发现缺陷**，四条都对得上，记下来省掉下次重查。

**1. 准入控制与 `--max-active`/`--max-queued` 精确吻合。** `--max-active 4 --max-queued 8`
起服务，同时发 30 个请求：

```text
Counter({503: 18, 200: 12})        # 12 = 4 active + 8 queued，其余 18 全拒
orbix_requests_submitted_total 12
orbix_requests_finished_total 12
orbix_tokens_generated_total 48    # 12 请求 x 4 token
orbix_requests_refused_queue_full_total 18
orbix_kv_pool_free 256             # 256/256，块全数归还
```

每个数都能对上，没有泄漏。

重跑两次（2026-12-03，同参数同 checkpoint，两次各发 30 个并发）：两次都是 **12 个 200、18 个 503**，
`submitted`/`finished` 12、`tokens_generated` 48、`refused_queue_full` 18，逐项与上表相同。准入是算术
而不是计时，所以它属于**应当稳定**的那一类——这与 `docs/performance.md` 里那些随负载减半的吞吐数字
正好相反，两次重跑的意义也不同：那边是更新，这边是确认。

这条重跑还确认了另一件事：**它已经有守卫，不需要为新写一条**。
`TestQueueFullIsRefused` 断言 `accepted == MaxActive + MaxQueued` 且 `refused > 0`，
`TestQueueFullHoldsUnderConcurrentSubmit` 覆盖并发版本（并发提交曾因 TOCTOU 被全部接受）。所以
这段记录是「文档描述与代码行为一致」的复现，而不是新发现的缺口——两者在档案里的价值不同，写清楚
免得下一个读的人以为这里没测过。

**2. 中途断开被正确记账。** 裸 socket 发一个流式请求，收到 200 后立刻关连接：

```text
finished_by_reason{reason="cancel"} 1
requests_active 0
kv_pool_free 256     # 归位
```

**3. 流式响应的日志字节数与客户端实际收到的一致。** 这条容易错——`statusRecorder` 记的是
`Write` 的字节，而流式有 buffering 和 flush：

```text
client received bytes: 1958
access log:            bytes=1958
```

**4. 流式请求的池拒绝会被计数。** 代码注释里写着这个曾经是 bug（「四个流式请求对耗尽池，
`refused_pool_total` 记 0，同样四个 blocking 记 4」）。用 `--blocks 4 --block-size 16` 复现：

```text
streaming: {0: 200, 2: 200, 1: 200, 3: 200}   # 四个都先拿到 200（响应已开始）
finished_by_reason{reason="error"} 2
refused_pool_total 2                          # 输掉竞争的两个被计数了
```

这正是注释描述的行为：流已经开始了就不能再改状态码，但计数器仍然动，因为操作员看的是计数器。

**一处差点误判的：** 第一版探测用 `"x "*40` 做 prompt，四个请求全返回 **400** 而不是 503——
4 块 × 16 = 64 位置，那个 prompt 本身就放不下，于是走的是「永久失败」分支。改成 `"hi"` 之后
才走到竞争。**验「并发竞争」之前先确认请求单独发是成功的**，否则测的是另一个分支。

日志这边顺带确认了既有设计：只有 5xx 记 WARN，4xx 记 INFO（`log.go` 的注释写明「把错误请求
记为 error 会让读者习惯性忽略这个级别」）。所以一次 30 并发的测试会产生 18 行
`level=WARN msg="request failed" status=503`——这不是噪声，是容量事件应有的样子。

### `+` 溢出静默拼成字符串，而 `-` 溢出报错——两边只有一边有测试，2026-11-30

同一个限制、同一对操作数，两个算子给出两种结果：

```text
{{ 9223372036854775807 - -1 }}      → error: arithmetic overflow
{{ 9223372036854775807 + 1 }}       → "92233720368547758071"
{{ -9223372036854775808 + -1 }}     → "-9223372036854775808-1"
```

第三条最难看：输出既不是数字也不是像样的拼接，是一个恰好长得像整数的串。

**不对称本身是有理由的**（`+` 已经有「非数字就拼接」这个语义，`-` 没有第二条读法），代码注释也写了。
问题是**只有 `-` 那半有测试**：`TestArithmeticDetectsOverflow` 把 MinInt64/MaxInt64 两侧和紧邻的两
个数都断言了，而 `+` 的溢出**一条断言都没有**。所以这个行为既没被固定，也没被任何东西审查过，
它就只是「碰巧这样」。

它是**请求可达的**：`{{ messages[0].content + 1 }}` 配一条内容是长整数的消息就能走到。

改法分两步，都不是改代码：

1. `TestPlusOverflowIsAJoinNotAnError` 把五个边界固定下来（MaxInt64+1、MinInt64+-1、经由消息字段、
   以及紧贴边界但**不**溢出的两个）。两次注入：删掉溢出检查 → 回绕成 `-9223372036854775808`，
   红；把溢出改成报错 → 红。
2. `doc.go` 把结果照实写出来，包括那两个难看的字符串。**不写成「文档化的行为」就了事**——上一节
   这个文件里正好有一处「文档描述了、代码不是这样」的旧账，补一句话比补一个测试便宜，但不能
   拿它顶替测试。

### 顺手抓到一个自己造成的 lint 计数漂移

改 `doc.go` 时把 `{{ -9223… + -1 }}` 放在了行首，gofmt 把以 `+` 开头的注释行读成列表续行，于是
多出一条 `gofmt` 问题，`.golangci.yml` 里那句「删除全部排除项后有 15 issues，其中 14 个 errcheck」
变成 16。`TestLintConfigExclusionCountIsReproducible` 立刻报出来。

**这条守卫的形状值得记：它跑真的 golangci-lint，而不是比对一份快照。** 所以它抓到的不是「数字过
期」，是「你刚加了一条 lint 问题」。改掉换行之后重新测，回到 `15 issues, 14 errcheck`，原样吻合。

### 一处注释挂错了行，而且内容也是错的

`TestPlusAddsNumbersAndJoinsEverythingElse` 里有一段注释：

> A number on only one side is a join, not a sum: the string that looks numeric stays text on
> both sides, which is what keeps `{{ "1" + m.content }}` from surprising a template that meant
> to concatenate.

它挂在 `{"subtraction still subtracts", `{{ 1 - 2 }}`, "-1"}` 这一行上——测的是减法，和注释毫无
关系。而且内容也是反的：实测 `{{ "5" + 1 }}` 是 `"6"`，doc.go 也这么写，数字串**会**被当数字。

改成两条真测这件事的行（`"5" + 1` → 6、`"3" + "4"` → 7），并在注释里点名这段曾经写反过。
判据：**注释挂在哪个断言上，就在读的时候对照那一条断言。** 一段读起来合理的说明贴在错误的行上，
比没有注释更难发现——这次的形态和之前「文档注释粘到下一个函数头上」是同一类。

### 越界索引的报错报的是「转换后」的下标，模板里根本搜不到这个数，2026-11-30

负下标从末尾数起，所以代码先做 `i += len(list)` 再判界，判界失败时把**转换后**的 `i` 报出来：

```text
{{ messages[-9].content }}   # 一条消息的列表
→ chat: index -8 outside a sequence of 1
```

模板里写的是 `-9`，报错里是 `-8`。作者拿这个数去搜自己的文件，一个都搜不到。Jinja2 的说法是
`list object has no element -9`——**它报的是写下的那个**。

这是本轮找到的真缺陷，而且它**有测试**、测试还写得很细：

```go
{"one before the start", `{{ messages[-2].content }}`, "-1"},
{"far before the start", `{{ messages[-9].content }}`, "-8"},
```

第三列的表头写着 `want string // the index the error must name, after negative conversion`。
测试把错误的期望值当成了契约固定下来，注入验证当然一直是绿的——**它验的就是那句错的话**。

判据：**一条测试固定住某个行为，不等于那个行为是对的。** 它是「不会悄悄变」的保证，不是「本来就该
这样」的证明。这条测试还专门解释了为什么要检查转换后的值（「-5 对一元素列表变成 -4，所以需要
第二次判界」），解释是对的，但判界**需要**转换后的值不代表报错**应该**印转换后的值。两件事被
一句注释连在了一起。

修法：转换前把 `i` 存进 `written`，报错用 `written`。四处断言改成 `-2` / `-9`，表头注释改成
「模板写的下标」，并加一条三元素列表的用例（那里转换会挪 6 位，旧说法差得更多）。

注入：把报错参数从 `written` 换回 `i`，四条子测试全红。**注意中间踩了一次编译错误**——
换掉之后 `written` 成了未使用变量，包根本没编译，`go test` 跑的是上一次的二进制。先 `go build`
再跑测试，这条 AGENTS.md 里写着，这轮又差点忘。

顺带：断言失败的消息本身也写着「does not name the converted index」，和新期望相反，一并改掉。
**一条为旧契约写的报错文本，会在契约改掉之后继续误导人。**

### `{% for k, v in x %}` 的报错只还原了 `k`，2026-11-30

上一轮修的是越界索引报转换后的值。换一类探针（「各条错误消息到底说了什么」）之后，同一个形状又
出现一次：

```text
{% for k, v in 1 %}    → chat: {% for k in ... %} iterates a non-sequence
```

模板写的是 `k, v`，报错还原成 `k`。**缺的那个词正是读者会拿去搜的那个。** 原因很直白：
`t.names[0]`。

这条也有测试，而且测的正是这件事：

```go
// A for loop over a non-sequence names the loop variable: a template with two loops needs to
// know which one, and the message is the only thing that says.
```

注释说得对，测试也只测了**一个名字**的形态（`{% for item in 1 %}`），于是 `names[0]` 恰好够用。
两个名字的形态在同一个函数里、同一条错误上，从来没人写过。

修法：`strings.Join(t.names, ", ")`。用 Join 而不是再加一个格式串，是为了让单名那个 case 的输出
**逐字不变**——那条有测试，不该因为修双名而跟着动。

注入：换回 `t.names[0]`，新的子测试报
`error "{% for key in ... %}" does not contain "val"`，红。

顺带查了隔壁的 `bindForNames`：它报的是 `names[0], names[1]`，两位都写了，看着像同类问题。但
`parse.go` 在三个名字时**解析期就拒绝**（`binds %d names; at most two are supported`），所以
`bindForNames` 只可能是 1 或 2，`names[1]` 不会越界。**这条不用改，判断依据是解析期的上界，
不是「看着像」。**

### 这一类缺陷的共同形态

两轮下来是同一个形状：

| 位置        | 报的                     | 模板里写的 |
| ----------- | ------------------------ | ---------- |
| 越界索引    | 转换后的 `-8`            | `-9`       |
| for 头      | 第一个名字 `k`           | `k, v`     |

两次都是**报错里的名字/数字不是用户写下的那个**，两次都有测试，两次测试都只覆盖了「恰好不需要
还原原文」的那一种输入。所以探针该问的不是「这条错误有没有测试」，而是「**这条错误在每个分支上
都还原了用户写的东西吗**」——把每种错误按分支各构造一个最小模板，逐个读消息文本。

### `selectattr(k=1)` 被答成「takes 1 to 3 arguments, got 0」，2026-11-30

第三轮同一个形状：**报错里的数字/名字不是用户写下的那个。**

```text
{{ messages|selectattr(k=1) }}
→ chat: selectattr takes 1 to 3 arguments, got 0
```

用户写了一个参数，报错说 0 个。而**专门为这件事写的那条消息就排在下面几行**：

```go
if f.kwargs != nil {
    return value{}, fmt.Errorf("chat: selectattr does not take keyword arguments here")
}
```

它不可达——因为参数个数检查在它前面，`len(f.args)` 只数位置参数，关键字参数不计入，于是先被
「got 0」拦下。**一条为某输入写的消息，被另一条检查挡在它前面，于是从没出现在那种输入上。**

修法是调换两条检查的顺序：先看形式，再数个数。两次注入都红：

```text
调回旧顺序 → Render("{{ messages|selectattr(k=1) }}") said "...got 0", want "does not take keyword arguments"
```

测试也从来没有过——`TestSelectAttrRefusesWhatItCannotRead` 有五个 case，一个关键字参数都没有。
补了两个（纯 kwarg 和「一个位置 + 一个 kwarg」），因为两者的失败路径不同。

### 这一类现在是三条，判据合起来是

| 轮次 | 位置       | 报的           | 模板写的   |
| ---- | ---------- | -------------- | ---------- |
| 11   | 越界索引   | `-8`（转换后） | `-9`       |
| 12   | for 头     | `k`            | `k, v`     |
| 13   | selectattr | `got 0`        | `k=1`      |

共同点不是「消息写得不好」，而是**消息里的那个事实取自错误的位置**：取转换后的值、取第一个名字、
取只数位置参数的计数。三条都各有一句为它辩护的注释，三段辩护都合理，只是辩护的是「代码在做
什么」，不是「这个数字对读者意味着什么」。

判据可以写成一句可检查的话：**报错里出现的任何数字或标识符，必须能在用户写的那段文本里找到。**
前两条按这句能直接定位，第三条也能——`0` 在 `selectattr(k=1)` 里找不到。

### 报错里的 offset 是字节还是字符，没人测过，2026-11-30

接着上一节那条判据（报错里的数字要能在用户写的文本里找到）问下去：offset 这类数字的**单位**
是什么？模板是手写的，编辑器给的是列号（字符），Go 里切串用的是字节。

实测是字节，而且一致：

```text
"abc{% endif %}"        bytes=14 runes=14  → offset 3
"中文中文{% endif %}"    bytes=23 runes=15  → offset 12   （字符口径应为 4）
"🎉🎉🎉🎉{% endif %}"    bytes=27 runes=15  → offset 16   （字符口径应为 4）
```

代码注释写的是「the byte position in the source」，所以**实现和注释都对**。问题是**测试测不出来**：

```go
// The template above opens its tag at byte 6.
_, err := Parse("hello {{ 'unterminated")
if !strings.Contains(err.Error(), "offset 6") { ... }
```

模板 `hello {{ 'unterminated` 全是 ASCII，字节数和字符数相等，两种实现都得出 6。注释说「byte 6」，
断言却只钉住了 6——**注释里的单位是这个测试唯一没有验证的东西。**

补一个多字节用例，两种口径差 8，只能过一个：

```go
Parse("中文中文{% endif %}")   // 字节 12，字符 4
```

注入：把 `offset: i - (...)` 换成 `len([]rune(src[:...]))`，报
`does not place the tag at byte 12; the offset is a byte offset and a rune offset would read 4 here`，
红。

### 这是第四种形态，但判据是同一条

前三轮是「报错里的数字/名字取自错误的位置」，这一轮是**「取自正确的位置，但单位没被钉住」**。
两者都归到同一句话：**报错里的每个数字，要么能在用户写下的文本里找到，要么它的单位得有一句
说明和一个只允许一种读法的断言。**

顺带记一条这轮的探针方法：把同一条错误在 ASCII 与多字节文本下各触发一次，**两个数一旦相等，
这个单位就没有被验证**。这个方法可以机械地套到所有带位置信息的错误上。

### `docs/cli.md` 的数组摘要例子，两个真 checkpoint 都产不出来，2026-11-30

`--json` 输出把数组渲染成摘要串，文档举的例子是 `"[151387 uint32]"`。实测三个真实文件：

```text
/tmp/qwen2-tiny.gguf      tokenizer.ggml.tokens      "[151936 string]"
                          tokenizer.ggml.token_type  "[151936 int32]"
                          tokenizer.ggml.merges      "[151387 string]"     ← 151387 在这里
/tmp/gemma-3-270m-it-Q8_0 general.tags               "[4 string]"
                          tokenizer.ggml.scores      "[262144 float32]"
```

**151387 是 merges 的长度，而 merges 是 string 数组。** 文档把真实的计数配了错误的元素类型，
于是这个例子在任何一个真文件上都不成立——也就没有东西能证伪它。

格式本身是对的：`[%d %s]`，四种元素类型都验过。错的只是那个例子。

改法是把两个例子换成真的（`[151936 string]`、`[262144 float32]`），并写明它们出自哪个文件。
然后补一条断言，钉住**格式**而不只是「它是字符串」：

```go
{TypeString, "[151936 string]"}, {TypeInt32, "[151936 int32]"}, {TypeFloat32, "[262144 float32]"}
```

原来的测试只查了 `_, ok := got.(string)`，所以把格式改成 `"151936 string elements"` 也照样绿。
注入验证：把 `[%d %s]` 改成 `%d %s elements`，三条断言全红。

### 判据：例子要能被一次命令证伪

这条和之前几轮不同。前面几条是「数字取自错误的位置」「单位没钉住」，这条是**例子选得不可证伪**——
一个没有任何文件会产出的示例，读起来合理，跑起来永远不出现，改代码也不会让它变红。

可检查的形式：**文档里的每个示例值，要么出自一个能指名道姓的输入，要么由一条对着格式化器的断言
钉住。** 两者都没有的示例，写的时候合理，之后就只是一段没人验证过的文字。

### `Decode` 的报错是唯一一个不说「支持什么」的，而 loader 的注释正指着它，2026-11-30

同一个包里两条拒绝路径，标准不一样：

```text
loader.go:139  quant: tensor "odd.weight" has unsupported type IQ1_S: this build cannot
               decode it; it decodes BF16, F16, F32, …
dequant.go:60  quant: cannot decode Q8_1
```

**loader 那条被修过**——它的注释原话是：

> only to fail in Decode with "cannot decode Q8_1", which names neither the tensor nor what
> this build does support.

修的人把 loader 自己的拒绝改成点名 tensor + 类型 + 支持集，**但被他指着的那条消息没改**。
于是注释描述的那个缺陷，一字不差地继续存在于注释指向的地方。

`supportedList()` 早就写好并在 loader 里用着，`Decode` 只要调用它。改完：

```text
quant: cannot decode Q8_1: this build decodes BF16, F16, F32, IQ4_NL, Q2_K, …
```

测试原来只覆盖 loader 那半（`TestTensorRefusesAnUndecodableTypeBeforeReading` 断言
`"Q4_0"` 出现）。新加 `TestDecodeNamesTheTypeAndWhatIsSupported`，支持的名单**从 `codecs`
表现读**而不是抄一份，所以加一个格式不会让这条过期。注入：改回裸消息，断言报
`does not list Q4_0 ... a reader told only what failed has nothing to switch to`。

### 判据：一条注释描述的缺陷，要确认它描述的那个地方被修了

这条和前面几轮都不同。前面是「数字取自错误的位置」「单位没钉住」「例子不可证伪」，这条是
**注释准确地记下了一个缺陷，然后修复只做了一半——做在注释自己所在的那一半。**

可检查的形式：**看到「X 会被 Y 这样拒绝」这种句子，去 Y 那里看一眼。** 注释里的缺陷描述是
一份待办，写它的人可能已把它当成历史。

### 一次没有找到缺陷的核对，2026-11-30

这轮换了几个没用过的角度查，**六处全部正确**，记下来省掉下次重查。和前几轮不同，这里没有
「查了但没查透」的项——每一处都读到了断言本身。

| 位置                                        | 想的问题                                     | 结论                                                                                 |
| ------------------------------------------- | -------------------------------------------- | ------------------------------------------------------------------------------------ |
| `run --stats` 的 `cache:` 行                | `Len/Cap` 与「reserved」会不会被读成「已用」 | 已修过并有断言：注释写明 `Bytes()` 是整个窗口，ten positions 只花 50 KiB             |
| `serve` 横幅与 `run --stats` 的模型行       | 两个前端会不会对同一个 checkpoint 说两样     | 逐字相同，同一个 `Config` 渲染器                                                     |
| 排队中被取消                                | `Submit` 会不会挂住、计数器会不会回落        | `TestCancellationLeavesThePoolWhole` 的第二个 case 就是它，连 finish reason 都断言了 |
| `healthcheck --addr` 的 `trimTrailingSlash` | `"///"` 与 `""` 会不会得出意外结果           | 六个 case 覆盖，含空串与全斜杠两条边界                                               |
| `quant.Decode` 的形状错误                   | 数字对不对得上                               | `needs 12 bytes for 3 elements, got 400`，两个数都在                                 |
| `version --json` 的 `cgo` 与 `cgo_enabled`  | 两个字段是不是重复                           | 一个是从 build info 算出来的答案，一个是原始设置；注释写明理由，`omitempty` 也有条件 |

### 两次探针本身写错，都不是产品的问题

**一、排队取消那条我第一次写成了死锁。** 起了两个请求、cancel 第二个，然后 `range` 等它关闭——
两分钟超时。原因是**没起 `Pump`**：引擎的注释写明「runs until that goroutine calls Pump」，
不推就永远不会调度。这不是缺陷，是我的探针漏了驱动循环。**探一个需要外部驱动的组件时，
先把驱动接上再问问题。**

**二、`--max-tokens 100000` 在 32768 窗口的模型上跑了 60 秒没结束。** 我以为它会立刻被窗口截断并
打印 note，忘了**截断不等于立刻结束**——它会一直生成到窗口满，也就是三万多 token。这里能看到
note 的前提是先把 token 生成完。中途 kill 掉，没有跑完就不写结论。

判据：**「这个用例应该很快」是假设，不是事实。** 在把它当成探针之前，先估一下它要跑多久。

### `tojson` 把每个数字都输出成带引号的字符串，2026-11-30

一个请求可以带 `chat_template_kwargs`，模板用 `{{ x|tojson }}` 把它嵌进 prompt。实测：

```text
请求体里的 [{"a": [1, 2]}]      → 这里渲染 [{"a": ["1", "2"]}]
Jinja2 渲染同一个值             → [{"a": [1, 2]}]
```

**整数字符串化了**，模板把调用方的数字原样回写时，JSON 类型变了。

根因：`isNumber` 只在两处被设置——模板里写死的整数
（`expr.go:925`）和加法结果（`eval.go:1257`）。**调用方传来的值从不带这个标记**，
`variableValue` 的 `int` / `int64` / `json.Number` / `float64` 四个分支全都只返回
`strValue`，于是 `writeJSONDepth` 里没有数字分支，全部落到 `writeJSONString`。

改两处：`numberValue()` 给这四个分支设 `isNumber`；`writeJSONDepth` 增加一个数字分支，
用 `jsonNumberLiteral()` 判断文本是不是 JSON 数字字面量再裸写。

## 为什么连 jinja2 交叉验证都没发现

`just jinja-diff` 是这个仓用来和 Jinja2 逐字节对比的工具，1058 个用例。但**它从来没有传过
`Inputs.Variables`**：

```go
text, err := tmpl.Render(c.Messages, chat.Inputs{
    AddGenerationPrompt: c.AddGen, BOSToken: c.BOS, EOSToken: c.EOS, Tools: tools,
})   // ← 没有 Variables
```

所以「模板按名字取到的值」这条路径，**一个用例都没覆盖过**。而 `tojson` 的用例只有
`'a' | tojson`（字符串）和 `messages[0] | tojson`（消息对象），没有数字。

补法是把变量打通：`oracle()` 合并 `variables` 到 `ctx`，Go 侧传 `Variables`，
payload 带 `variables`，新增 6 个 `var_tojson_*` 用例 × 7 种消息形态 = 42 个。

**验证方式是把这个修复撤掉再跑一次交叉验证：**

```text
有修复：1058 cases compared, 1045 agree with Jinja2
撤修复：1058 cases compared, 1017 agree with Jinja2
```

差 28 个，全部是 `{"k": "1"}` vs `{"k": 1}`。**这才是"交叉验证能抓住这个缺陷"的证据**，
比「我加了个单测」强得多——单测是我知道答案之后写的，交叉验证是独立参考实现判的。

## 一个注入没红，说明那里没有测试

第一次注入 `jsonNumberLiteral` 让它恒返回 `true`，套件全绿。查下去发现：NaN 和 ±Inf
本来就是带引号输出（JSON 没有这两个记号），而**没有任何用例断言过它们**。补了三条之后
再注入，红。

判据还是那条：**注入不红，不是"这里不需要检查"，而是"这里没人检查过"。** 恒真的谓词和一个
正确的谓词，在没有 NaN 用例的套件里长得一样。

### `5|length` 是 1，`true|length` 是 4——Jinja2 两个都报错，2026-11-30

上一轮补了变量相关的交叉验证用例，这轮顺着「模板按名字取到的值」继续查，第一个就中了：

```text
{{ 5|length }}      → "1"        Jinja2: TypeError object of type 'int' has no len()
{{ b|length }}      → "4"        Jinja2: TypeError object of type 'bool' has no len()
```

`length` 的三条分支只覆盖 list / map / 文本，**其余全落到文本分支数 rune**。数字 5 的「文本」
是 `"5"`，长度 1；布尔 `true` 的文本是 `"True"`，长度 4。

数字这条危险：`1` 对「量一下某个东西」的模板来说是个像样的答案，**错了也看不出来**。

修法是 `v.isNumber || v.isBool` 时拒绝。`isNumber` 本来就是为这个区别存在的，`is string`
已经在用它，只有 `length` 没用。

## 交叉验证的「跳过」桶里藏着没比的答案

`jinja-diff` 里 Jinja2 自己渲染失败的用例会进 `no_oracle`，**只打印名字、从不渲染 Go 侧**。
于是 `5|length` 这一类：

- Jinja2 抛 TypeError → 进跳过名单
- Go 侧回答 `"1"` → **从来没被看过**

也就是说，「Jinja2 拒绝」被当成了「这里没得比」，而实际上**这里有个很强的判据：
Go 侧也应该拒绝**。

改法：把 `no_oracle` 的用例也送进 Go 渲染，分两种结果：

```text
两边都拒绝              → both refused, as they should be   （现在 15 个）
Jinja2 拒绝但 Go 渲染了 → 列出来，退出码 1
```

**撤掉修复重跑作为证据：**

```text
有修复：1079 cases compared, 1066 agree / 15 cases refused by both sides
撤修复：28 cases Jinja2 REFUSED but this package RENDERED，exit 1
```

## 判据

**「跳过」和「没得比」不是一回事。** 一个用例被跳过之前，先问「另一侧在这种情况下应该做什么」——
如果那个答案可判定，跳过就是在丢判据。这条和之前「注入不红说明没人检查过」是同一类：
**沉默的路径最容易被当成没有路径。**

### 一轮里连着三个：`null` 的 tojson、`trim` 的布尔、以及一句写错的注释，2026-11-30

上一轮的方法是「把每个 filter 都套到每种 JSON 类型上」，这轮照着做，一次跑出三项。

```text
{{ z|tojson }}   → ""        Jinja2: null           ← 空的 JSON 字符串，不是 null
{{ b|trim }}     → "true"    Jinja2: True           ← 拿 JSON 拼写去除空白
{{ z|length }}   → 0         Jinja2: TypeError      ← 上一轮漏了 none 这一支
```

**tojson 的 null**：`isNone` 的值 `text` 是空串，`writeJSONDepth` 没有 none 分支，于是落到
`writeJSONString`，输出一个**合法的空 JSON 字符串**。模板把调用方的值回写时，null 变成了 `""`。
加一个分支输出 `null`，列表和 map 里的位置也对。

**trim 的布尔**：`trim` 用 `v.text`（JSON 拼写）而不是 `v.print()`（Python 拼写），
于是 `true` 被 trim 成 `"true"`。Jinja2 的 `do_trim` 是 `soft_str(value).strip()`，先字符串化，
拿到的是 `"True"`。改成 `v.print()`。

**改这里踩了自己的坑**：第一次替换把紧挨着的 `if v.isNone { return "None" }` 那三行一起删了，
`{{ z|trim }}` 从 `"None"` 变成 `""`。**替换时锚点选得太窄，把相邻的分支一起吃掉**——重读一遍
改完的那段就发现了（注释里还写着「the isNone arm above has to stay」，而上面已经没有它了）。

### 一句注释说「这和 jinja2 一样」，正好是唯一没验证的部分

```go
// null prints nothing and is false in a condition, which is what jinja2 does with a
// None that is bound rather than absent.
{"null prints nothing", `[{{ z }}]`, map[string]any{"z": nil}, "[]"},
```

实测 jinja2 3.1.6：`[{{ z }}]` 配 `z=None` 输出 **`[None]`**，不是 `[]`。`[]` 是 **undefined**
的答案。所以这句话把「绑定为 null」和「未绑定」两种情况的答案说反了。

**行为不改**：真模板不会打印 null，它们用 `is none` 分支（`deepseek-r1.jinja`、
`llama32-instruct.jinja` 都是），把 `None` 写进 prompt 不是任何 checkpoint 想要的。但注释得改成
实话，并写明谁依赖这个偏离——否则下一个人会按注释去「修」它。

改完之后 `{{ z|tojson }}` 是 `null`（JSON 有这个词），`{{ z }}` 是空（prompt 里不该有 None），
两者都对，而且不再互相矛盾。

### 交叉验证对这三项都独立判红

撤掉两个修复重跑：

```text
有修复：1107 cases compared, 1094 agree with Jinja2
撤修复：1107 cases compared, 1073 agree      ← 21 个分歧
```

判据还是那条：**单测是我知道答案后写的，交叉验证是独立参考实现判的。** 两者都有才算这道修完了。

### 字符串方法在数字上悄悄跑起来了，`startswith` 还答 False，2026-11-30

上一轮的方法再推一格：把每个字符串方法套到每种 JSON 类型上。

```text
{{ n.strip() }}            → "5"       Jinja2: 'int object' has no attribute 'strip'
{{ n.startswith('a') }}    → "False"   Jinja2: 同上
{{ b.strip() }}            → 拒绝       ← 这条是对的
```

`evalStringMethod` 的接收者检查写了 boolean / sequence / mapping / none，**没写 number**。
数字的 `text` 就是它的字面量，所以字符串实现直接拿 `"5"` 干活。

`strip()` 返回 `"5"` 已经够糟，`startswith()` 返回 **`False`** 更糟——「这个数字不以 a 开头」
对任何模板都是个说得通的答案，**错了完全看不出来**。

修法：条件里加 `recv.isNumber`，和 `length`、`is string` 用同一个标志。顺带把
`shapeName()` 加上 number 分支，否则报错是「called on a value, not a string」——「value」
对什么都成立，读者不知道要改什么。

### 两处修复，两种独立判红

| 判据         | 撤修复后的结果                                        |
| ------------ | ----------------------------------------------------- |
| 单测         | `{{ n.startswith('a') }}` rendered "False"，红        |
| `jinja-diff` | 22 → 28 个 `Jinja2 REFUSED but this package RENDERED` |

这轮交叉验证还顺带涨了覆盖：`refused-by-both` 从 15 涨到 50，因为新加的用例 × 7 种消息形态
全部走「两边都拒」那条路。

### 这一类已经是第五次了

`length` 有 `isNumber` 可用却没用，字符串方法也有 `isNumber` 可用却没用。**同一个标志，
三个消费点，修了两个才发现第三个。** 下次再出现「某操作在数字上语义不通」，先 `rg isNumber`
看所有消费点，而不是等矩阵探针撞上。

### 5 == "5" 是 True，而修这一条暴露了一个更严重的：llama3 的 BOS 一直是靠它才在

上一轮结尾写了「下次先 `rg isNumber` 看所有消费点」。这轮照做，发现 `equalValues`
只对 boolean 做了严格比较，数字走 `a.text == b.text`——所以 `5 == "5"` 为真，Jinja2 是 False。

改法是加 `a.isNumber != b.isNumber → false`，数字之间按**值**比（Python 的 `5 == 5.0` 是 True）。

**改完，`TestLlama3TemplateRenders` 和两个 gemma 模板测试立刻红了**，llama3 的输出少了
`<|begin_of_text|>`。

原因：`loop.index0` 是 `strValue` 造的**数字字符串**。llama3 的模板写

```jinja
{% if loop.index0 == 0 %}{{ bos_token }}{% endif %}
```

宽松比较时 `"0" == "0"` 为真，BOS 正常输出；一旦数字只和数字相等，`"0"` 不再是数字，比较变假，
**BOS 就悄悄没了**。

也就是说：**这个 bug 一直靠另一个 bug 掩盖着。** 修掉后面那个，前面那个才现形。

## 顺着同一个标志把所有数字产出点补齐

`rg 'strValue\(strconv\.'` 找到 5 处 + `loopValue` 的 4 个计数器：

| 产出点                                                        | 原来是     |
| ------------------------------------------------------------- | ---------- |
| `loop.index0` / `index` / `length` / `revindex` / `revindex0` | `strValue` |
| `length` 的三条分支（list / map / 文本）                      | `strValue` |
| `-` 与 `%` 的结果                                             | `strValue` |

全部换成 `numberValue`。改完套件全绿，交叉验证回到 1157 agree。

## 两次反向注入都被独立判红

```text
基准（两处都对）：1170 compared, 1157 agree
把等值比较放回宽松：1170 compared, 1136 agree    ← 21 个分歧
把 loop.index0 改回字符串：1170 compared, 1131 agree   ← 26 个分歧
```

两个方向都跑，是因为**这次改动本身就可能过头**：第一个方向证明宽松是错的，第二个方向证明
「数字标志只加在调用方变量上、不加在计算产物上」也是错的。

### 判据

**修一个宽松比较之前，先找有哪些值在依赖它。** 这里依赖它的是 `loop.index0` 这样的计算产物，
它们本来就该带数字标志、却没带。宽松比较既是缺陷，又是那个缺陷的遮羞布——**两个 bug 互相抵消时，
测试是绿的，而正确性靠的是巧合。**

### `9 < "10"` 答 False，Jinja2 直接拒绝，2026-12-01

上轮修了 `==` 的跨类型比较，这轮把同一组探针套到 `<` `>` `<=` `>=` 上：

```text
{{ n < s }}   n=9, s="10"  → False    Jinja2: TypeError: '<' not supported between int and str
```

`compareValues` 在「两边都是数字」时按数值比，**其余一律 `strings.Compare`**。于是数字和字符串
按文本比：`"10" < "9"` 为真，所以 `9 < "10"` 得 False。

False 特别能藏——模板在 `{% if x < y %}` 上分支，两种答案都「说得通」，没人知道这个比较**根本不是
比较，是字符串排序**。

修法：`left.isNumber != right.isNumber` 时拒绝，消息点名两侧类型。**两个字符串的比较保留**——
那是真比较，Python 对 `"10" < "9"` 也答 True（已用 jinja2 确认，这条我一开始还写反了）。

### 报错措辞：`against a value` 等于没说

第一版消息是 `cannot order a number against a value`。`receiverShape` 只认
none/number/mapping/sequence，字符串落到兜底 `"value"`——而这条消息的**全部信息量就是两边类型不同**，
说 `value` 等于什么都没说。

加了 `orderShape()`：字符串单独命名。顺带给 `receiverShape` 补上 `isBool`，否则布尔也是 `value`。

> 一条「两边不一样」的报错，必须把两边都命名。只说一边不一样，读者不知道该看哪边。

### 顺手两个自己造成的漂移

| 漂移                                                    | 守卫                                                               |
| ------------------------------------------------------- | ------------------------------------------------------------------ |
| `gofmt` 没跑，`.golangci.yml` 的 15/14 变成 16          | `TestLintConfigExclusionCountIsReproducible` 跑真 lint，直接报出来 |
| 文档里一处历史快照数字被 intro 正则读到，与清单自相矛盾 | `longCountClaims` 的「文档与自己不一致」检查                       |

第二条值得记：那段文字在讲**上一轮拆分前的历史**（「本轮拆分前是 18」），但守卫的正则要求两处
数字相同。既然守卫要求如此，历史数字就不能出现在被正则选中的位置——改成当前值，历史留在句子里。

### 交叉验证独立判红

```text
有修复：1191 compared, 1171 agree / 71 refused by both sides
撤修复：1191 compared, 1171 agree / 50 refused by both sides  ← 21 个从「都拒绝」变成「我们渲染了」
```

`refused-by-both` 这个桶是上上轮加的，这轮直接用它当判据：数字从 71 掉到 50，一眼看出少了哪类检查。

### `5 in "a5b"` 是 True，Jinja2 拒绝——这是同一个洞的第三次，2026-12-01

`==` 修了跨类型，`<` 也修了，这轮把最后的二元运算符 `in` 套上去：

```text
{{ 5 in "a5b" }}   → True     Jinja2: TypeError: 'in <string>' requires string as left operand
```

字符串分支是 `strings.Contains(right.print(), left.print())`——**找的是数字的拼写**。`"5"` 确实在
`"a5b"` 里，于是 `5 in "a5b"` 为真，读起来像「数字 5 出现在这段文本里」。

修法同前两轮：左侧不是字符串时拒绝。

### map 分支**不改**，理由要写下来

```text
{{ n in m }}   n=5, m={"5": 1}   → True
```

看起来也是跨类型，但 **JSON 对象的键只可能是字符串**，所以数字左侧只可能按拼写查——这是唯一存在
的读法。Python 的 `5 in {5:1}` 和 `"5" in {"5":1}` 是两件事，但这个包拿到的 map 从来没有非字符串键，
所以那个区别不可达。**判断不改的理由是「这个区别在本包内不存在」，不是「看起来差不多」。**

顺手把 `in` 的三条分支从 `evalBinary` 抽成 `evalIn`——`evalBinary` 因为我这三轮不断加检查，刚跨过
100 行阈值。抽出去之后回到 22 个长函数，而不是把文档里的数字改成 23。

> 加检查把函数推过阈值时，先看能不能抽出内聚的一段，再考虑改文档数字。

### 交叉验证的 refused-by-both 桶：71 → 85

```text
有修复：85 refused by both sides
撤修复：71 refused by both sides   ← 14 个从「都拒绝」变成「我们渲染了」
```

这个桶现在是这类修复的固定判据：**它数的是「Jinja2 拒绝、我们也拒绝」的用例数**，撤回一个守卫，
数字立刻掉下来。

### `n[0:2]` 返回 5，`z[0:1]` 返回空串——同一个洞的第四次，2026-12-01

二元运算符修完了，这轮把探针指向**下标/切片**的基值：

```text
{{ n[0:2] }}   → "5"     Jinja2: TypeError: 'int' object is not subscriptable
{{ z[0:1] }}   → ""      Jinja2: TypeError: 'NoneType' object is not subscriptable
{{ b[0:1] }}   → 拒绝     ← 这条是对的
{{ m[0:1] }}   → 拒绝     ← 这条是对的
```

切片的守卫写的是 `base.isMap || base.isBool`，**漏了 number 和 none**，于是它们掉进字符串分支，
按 rune 切数字的文本。

`z[0:1]` 返回空串比报错更糟：**「切一个 null 得到空」看起来像个合理的空值语义**，模板不会知道自己
做错了。

修法：条件里加 `base.isNumber || base.isNone`，消息改成点名被切的类型
（`cannot take a slice of a number`），因为现在四种类型都走到这里，「non-sequence」不足以说明。

### 一条旧断言跟着改了措辞

`TestRenderSliceEdges` 原本断言消息里有 `"non-sequence"`。改进后的消息不再用这个词，所以断言也
跟着改成 `"cannot take a slice of"` + `"mapping"`。**这不是放宽断言**——新断言检查的东西更多：
原来只查「说了不是序列」，现在查「说了是什么」。

### 五次了，判据收敛成一条

| 轮次 | 位置               | 漏掉的检查                 |
| ---- | ------------------ | -------------------------- |
| 21   | `length`           | `isNumber`                 |
| 21   | 字符串方法接收者   | `isNumber`                 |
| 22   | `==`               | `isNumber`（宽松比较掩盖） |
| 23   | `< > <= >=`        | `isNumber`                 |
| 24   | `in`（字符串分支） | number/bool/none/list/map  |
| 25   | 切片基值           | `isNumber`、`isNone`       |

**每一次都是一个「分支只处理了一部分类型，其余掉进字符串分支」的形状。** 一句话概括：

> 凡是「按字符串处理某个值」的分支，都要先问：**value 里除了字符串还有几种形态，它们掉进来会怎样？**

`value` 有 5 个布尔标志（isList / isMap / isBool / isNone / isNumber），检查它们的地方有十几处。
下一轮该做的不是再找一个疏忽，而是**写一个把「操作 × 类型」全矩阵覆盖的测试**，让这类疏忽一次
暴露，而不是每轮撞一个。

### 把「操作 × 类型」矩阵写进交叉验证，一次跑出 66 个分歧，2026-12-01

上一轮结尾说「下一轮该做的是写全矩阵，而不是再找一个疏忽」。这轮做了。

## 矩阵本身

`scripts/jinja_diff.py` 新增两张表，交叉生成用例：

- **19 个一元操作**：`length`、`string`、`tojson`、`trim`、`first`、`last`、`list`、`strip`、
  `split`、`startswith`、`items`、切片、下标、`not`、`is defined/none/string/mapping/iterable`
- **8 个二元操作**：`==`、`!=`、`<`、`>`、`+`、`-`、`%`、`in`
- **7 种形态**：number、fraction、sequence、mapping、string、boolean、null

19×7 + 8×7×7 = **525 个用例**，全部生成，加一个操作或一种形态自动乘开。

第一版用 `str.format` 填占位符，立刻炸了——`{{ }}` 也是 format 的字段语法。换成 `@@a@@` 这类
模板里不可能出现的定界符，失败时也更好认。

## 跑出来 66 个分歧

`refused-by-both` 从 113 涨到 293，另有 66 个 DISAGREE。分两类：

**一、`+` 拼接容器时静默丢弃**（本轮修）：

```text
{{ xs + xs }}   → ""      Jinja2: TypeError（且它会把两个 list 拼起来）
{{ m + m }}     → ""
{{ xs + n }}    → "5"     ← 序列没了，只剩右边
```

`+` 的第二读法是「拼接文本」，而**容器没有文本**——`print()` 对 list 和 map 都给 `""`。所以拼接
变成静默丢弃。改成拒绝：模板真要拼两个容器，那是这个子集没实现的语义，空输出是最能骗人的答案。

**二、其余分歧是矩阵自己的边界**，逐个看过：

| 分歧                                | 判定                                                            |
| ----------------------------------- | --------------------------------------------------------------- |
| `n[0:2]` 我们报错、Jinja2 输出 `''` | Jinja2 那边是 `Undefined`，渲染成空；我们报错更诚实，文档已记录 |
| `xs + xs` 之外的双 list             | 本子集不实现 list 拼接，拒绝是有意的                            |
| `tojson` 循环/深度形状              | 已有专项用例覆盖                                                |

## 又一次因为加检查撞到 100 行阈值

`evalExpr` 因 `+` 的新检查涨到 345 行。抽出 `evalConcat`（折叠逻辑本来就是一个独立契约），
回到 315 行。**和上轮的 `evalIn` 是同一处理：先把内聚的一段抽出来，再考虑改文档数字。**

## 461 行的结论

前六轮我每轮手动把探针指向一个操作，命中率 100%——说明这个形状到处都是。矩阵化之后，**它是
一次性的、自动乘开的、并且和独立参考实现比对的**。这比「再帮我找第七个」强的地方在于：第七个
不会再有了，因为 525 个组合每一轮都在跑。

### 矩阵第二轮：又五个缺陷，其中一个是**我自己上一轮写错的守卫**

矩阵建好的第一轮就跑出 66 个分歧。这轮逐个处理，结果是五个真缺陷。

## 一、`lt`/`gt` 的守卫只查了 isNumber，形同虚设

上轮我写的是 `left.isNumber != right.isNumber`。矩阵立刻显示：字符串对 null/布尔/map/序列**全部
漏过**，因为它们都不是 number：

```text
{{ s < z }}   → False    Jinja2: TypeError
{{ s < b }}   → True     Jinja2: TypeError
```

**两个都是拿空串在比。** 改成按形状判断（`sameOrderShape`）：只有「两个数字」和「两个纯文本」可以比。

## 二、但布尔对数字是合法的，我第一版又收得太紧

改完 `b < n` 变成拒绝了。查 jinja2：**`True < 5` 是 True**——Python 的 bool 是 int 子类。

而且方向还反着：我当时得 `False`，因为布尔的值是 `"true"` 不是 `"1"`。加 `orderOperand()`，把布尔
折算成 1/0 再比。

**「收得太紧」和「收得太松」是两种不同的错，矩阵两个方向都测，所以都能抓到。**

## 三、`not m` 对非空 map 返回 T

`truthy()` 有 list 分支、没有 map 分支，非空 dict 掉进 `text != ""`——而 map 的文本是空串。
**和 `length`、`list` 需要各自的 map 分支是同一个形状**，这次换到真值判断上。

## 四、`m|list` 给 0，`n|list` 给 1

- `m|list` 应该是 dict 的键（1 个），原来数空串得到 0 → 补 map 分支。
- `n|list` Jinja2 报错（int 不可迭代），原来数数字位得到 1 → 拒绝。

## 五、`True == 1` 是 True，这个包说 False

`equalValues` 的布尔分支是「严格」的，理由是 `true == 'false'` 曾经错判为真。**那条理由只针对
字符串**，Python 里 `True == 1` 是 True。补上数字那一半：布尔只和布尔按值比，或和一个**数字**按 1/0 比。

## 矩阵还教会我一件事：把「有意的偏离」标出来

初始那 66 个分歧里，大部分是 `+` 拼接（doc.go 记录的决策，真模板依赖它）、`-`/`%` 拒绝小数
（doc.go 说明是整数运算）、容器没有文本形式。**这些不该算失败。**

加了 `MATRIX_DIVERGENT_OPS` 和 `MATRIX_DIVERGENT_SHAPES` 两张表，每条都写明理由和它对应的源码注释。
没标记的单元格才是「没人决定过」的，报告因此可以读。

## 结果

```text
分歧：66 → 52 → 35 → 33 → 24 → 10 → 0
协商一致：1406 → 1418
有意偏离：25 → 33（全部有据可查）
```

**矩阵现在是干净的。** 这是第一次不是「查了一处没问题」，而是「525 个组合，逐格有结论」。

### 上轮判「干净」的矩阵，其实被我自己的「有意偏离」表盖住了四个缺陷，2026-12-01

上轮结尾说「分歧 66 → 0」。**那个 0 是假的。**

## 一、汇总行说了「each producing its documented output」，却从不列出来

```text
33 diverge by design, each producing its documented output
```

**33 个是哪 33 个？** 没人知道。一条断言「每一条都按文档输出」而读者无法核对的汇总，和没有
断言是一样的——这正是前几轮反复出现过的那种句子。

改成逐条打印，带理由：

```text
33 diverge by design, each producing its documented output:
  matrix/v_num/add/v_num  (+ joins text where Jinja2 raises; - and % are integer operations)
  ...
```

**打出来第一眼就看见 `v_num/add/v_num`。** 那是 `5 + 5`。它跟 Jinja2 完全一致（都是 10），
却被我标成「有意偏离」，于是从来没被比较过。

## 二、把「同意」也标成偏离，是表格最常见的错用

上轮 `MATRIX_DIVERGENT_OPS = {"add","mod","sub"}` —— 三个操作的所有单元格一律偏离。于是：

| 单元格      | 实际            | 上轮判定     |
| ----------- | --------------- | ------------ |
| `5 + 5`     | 两边都是 10     | 偏离（跳过） |
| `"a" + "a"` | 两边都是 `"aa"` | 偏离（跳过） |

改成「只列**一致**的那几个格子，其余算偏离」：一致集很小、稳定、可核对；偏离集是它的补集，
不会再漏。

## 三、正确的做法立刻暴露四个真缺陷

| 缺陷             | 现象                                                                                                    |
| ---------------- | ------------------------------------------------------------------------------------------------------- |
| `m == none`      | 非空 map 等于 null，返回 True。`equalValues` 只查了 `isList`，map 和 null 都不是 list，于是拿两个空串比 |
| `none is string` | 返回 **T**。null 不是字符串                                                                             |
| `"x" in 5`       | 返回 False。Jinja2 报「int 不是容器」——False 读起来像「子串不存在」                                     |
| `[1] in {…}`     | 返回 False。list 不可哈希，Jinja2 直接报错                                                              |

四个全是同一个形状：**某个判断只覆盖了部分形态，其余掉进「文本是空的」这条兜底**。

## 这一轮之后的数字

```text
分歧 0（真的，这次）
协商一致 1418 → 1427
有意偏离 33 → 32，每一条都指出源码里的哪句注释
退出码 0
```

判据：**一条「这些都符合文档」的汇总，必须能逐条列出来。** 列不出来的部分，就是你没检查的部分。

### 文档承诺「prompt 可复现」，把那一行删掉整个套件还是绿的，2026-12-01

矩阵干净之后换个角度：**doc.go 里那些「为什么」的说法，有没有一条是能执行的？** 逐条跑（`strip` 的
字符集、负步长切片、`set` 的作用域、`namespace` 越界、三名 for 头）都对。然后看到这句：

> The pairs come out sorted by key, because Go's map order is not stable and a prompt has to be
> reproducible.

**Go 的 map 遍历顺序是每轮随机化的。** 所以这不是「排序好看一点」，是「同一个请求会不会产出不同
的 prompt」。而它没有测试：

```go
// 注入：slices.Sorted -> slices.Collect
go test ./...   → 全绿
```

为什么原来的测试抓不到：唯一用到 `items()` 的用例是

```go
"tool": map[string]any{"a": "1", "skip": "2", "b": "3"}
```

**三个键的字面顺序恰好等于排序后的顺序**，而且 `skip` 被 filter 掉了只剩两个。所以无论排不排，
输出都是 `a=1;b=3;`。

新测试用五个故意打乱的键，并且：

1. **断言具体顺序**（不只是「稳定」）——稳定但不排序照样会让 prompt 取决于 map 内部结构；
2. **重复 20 次**——单次可能碰巧对。

注入之后两条都红，而且是两种不同的红：

```text
items() rendered "apple;mango;banana;cherry;zebra;", want "apple;banana;cherry;mango;zebra;" sorted by key
render 2 gave "cherry;zebra;apple;mango;banana;", the first gave "apple;mango;banana;cherry;zebra;"
```

第二条正是「同一个请求两次不同 prompt」的样子。

### 判据

**文档里凡是「可复现」「稳定」「有序」这类词，背后必须有一条会随实现改变而变红的断言。**
`slice.Sorted` 和 `slices.Collect` 在没人看的输出上完全等价——区别只在同一次进程里多跑几次。

顺带确认了 `docs/usage.md` 里同一句承诺（579 行）现在也在这条断言的覆盖下，以及它下一句
「tool 的 `parameters` 到这里是 JSON 文本，所以 `val is string` 为真」——实测两个字段都是 `True`，
说法成立。

### `cases < 126` 的守卫：丢掉一个用例仍然是绿的，2026-12-01

上一轮查的是「文档承诺有没有断言」。这轮换到 tokenize，先确认了那组数字：

```text
implementation families: 34      doc says 34
families with a table : 16      doc says sixteen
reference cases      : 126      doc says 126
```

**全对。** 然后看断言：

```go
if cases < 126 {
    t.Errorf("... want at least 126")
}
```

`<` 而不是 `!=`。于是**删掉一条参考用例，套件仍然绿**，而 doc.go 里那句「126 cases」变成了假话。

注入验证：删掉 deepseek-coder 的第一条用例 → 修之前绿，修之后

```text
the reference corpus holds 125 cases across 16 families; doc.go says 126 across sixteen,
so either the table or the sentence has to change
```

改成 `cases != 126 || len(preReferenceCases) != 16`，两个数字一起守：只守用例数，删掉一整个
family 而把它的用例并到别处也能过。

### 为什么别处的 `< 30` 不算同一个问题

`internal/arch/tokenizefamilies_test.go` 里也有 `families < 30 || names < 90`。看过之后**不改**：

那两个是**正则还匹配得上吗**的健全性下限——如果 `preFamilyName` 的正则失效，计数会掉到个位数，
报的是「有 pattern 停止匹配了，下面每个数字都会错」。真正的比对就在下面几行，是和文档里的
**精确**数字逐项比。

> **区分「下限」和「契约」：下限守的是「工具还工作吗」，契约守的是「值对不对」。** 下限写 `<`，
> 契约写 `!=`。把契约写成下限，得到的就是「少一点也没关系」。

### 本轮还顺带验证的

- `temperature: 0` 的可复现性：同一个 prompt 三次 md5 相同；`n>1` 时各 choice 相同，已有
  `TestGreedyChoicesAreIdentical` 覆盖。
- `docs/usage.md` 说 seed 让请求可复现：实测 `temperature: 100, seed: 7` 两次请求得到**完全相同**
  的文本——比文档承诺的更强，文档只说了「能让 sampling 可复现」。
- 参考用例的期望值**按构造**拼回去等于原输入（逐条验证），这正好印证 doc.go 那句「错误的分块边界
  能通过 round-trip」——所以 round-trip 确实不能替代参考表。

### 文档两次指向一个不存在的章节，而那是唯一告诉读者去哪找数字的地方，2026-12-01

这轮查 `docs/architecture-review.md` 里与 jinja-diff 有关的叙述：

```text
380 行：DeepSeek-R1 与两个模板资产又补了一层，现在是 967 例、954 一致、3 例按设计发散，
        数字见第十节后的复算清单
532 行：此后再长，当前值见「复算清单」的实跑记录
```

**「复算清单」这一节不存在。** `grep -c 复算清单` 是 2，`grep -c '^## .*复算清单'` 是 0。

两个后果叠在一起：

1. **数字过期**：写 967 例，实跑 `just jinja-diff` 是 **1485 例、1427 一致、32 发散**，差五百多。
2. **纠正的路被堵住**：读者被告知「当前值在别处」，而那个别处没有。

> **悬空的交叉引用比没有引用更糟**，因为它读起来像「答案已记录在别处」，于是读者不再找。

改法：把那句改成实跑值 + 复算命令（`just jinja-diff`），并把 532 行也改成指向命令而不是章节。

### 守卫：两种引用形式都查

新加 `TestDocumentSectionReferencesExist`，查文档用到的两种写法：

| 形式     | 例               | 怎么判                          |
| -------- | ---------------- | ------------------------------- |
| 数字节号 | `见 4.4`         | 标题里必须有 `4.4` 开头的那一节 |
| 引号标题 | `见「复算清单」` | 必须有一节的标题以它结尾        |

两个方向都注入验证过：

```text
把 见 4.4 改成 见 4.9            → "says 见 4.9 but no heading is numbered 4.9"
把复算命令改回 见「复算清单」      → "says 见「复算清单」 but no section has that name"
干净文档                          → PASS
```

第一版只查了引号标题，结果在干净文档上报「found no section references」——因为我把那两处都改掉了，
文档里一条 `见「…」` 都不剩。**守卫自己报「什么都没找到」时必须区分「文档改了」和「正则没匹配上」**，
所以两种形式都查，并且 `checked == 0` 也报错。

### 顺带核实、判断不改的

`docs/architecture-review.md:437` 那张对照表每行都给了复算命令。跑了两条：

```text
MODEL=/tmp/qwen2-tiny.gguf just xcheck         → 290 tensors compared; all agree ...   ✓ 与文档一致
jinja_diff.py --template-file /tmp/qwen2-tiny.gguf → 18 cases compared, 18 agree       ✓ 与文档一致
```

**这张表是对的**，因为每行都有命令。问题只出在没给命令的那两句上。

### 上一轮修的那处，是更早一轮「修」出来的，而且核对方是空的，2026-12-01

上轮发现 `architecture-review.md` 两次指向不存在的「复算清单」。这轮往上追这处是怎么来的：

```text
engineering-notes.md:1927（2026-11-29）
改成「…此后再长，当前值见「复算清单」的实跑记录」——保留演化史，把「当前」指向唯一一处会被实跑更新的地方。
```

**那一轮的意图是对的**（别把「现在是 X」写死），但指向的目标从不存在。于是它把「会过期的数字」
换成了「永远打不开的门」——两种都让读者拿到过期信息，只是后者更安静。

同一段还写着：

```text
实跑 just jinja-diff 得到 1016 cases …，与「复算清单」两处记录（第 1217、1676 行）逐字一致。
```

而 `architecture-review.md` **当时只有 1138 行**。两个行号都在文件外，「逐字一致」是拿一个
不可能存在的引用核对的。数字本身没错（1016/1003 在本文件多处一致），**核对方式是空的**。

## 这轮修掉的三个漂移指针

| 位置                                      | 写成                       | 实际                   |
| ----------------------------------------- | -------------------------- | ---------------------- |
| `configuration.md` 第 199 行              | 指向 `--policy` 默认值那句 | 已移到 **209** 行      |
| `performance.md` 第 11、268 行            | 两处基准复算命令           | 已移到 **20、282** 行  |
| `architecture-review.md` 第 1217、1676 行 | 「复算清单两处记录」       | 该文件当时只有 1138 行 |

前两处内容都是真的，只是行号漂了 9~10 行；第三处的引用根本不存在，而且被引用的章节也不存在。

改法：前两处去掉行号改成内容锚点（「带 `-benchtime=3s -count=3` 的完整复算命令」
「五处 finish reason 一个不少地列出来」），第三处如实记下它出错的方式。

## 守卫

`TestDocumentedLineReferencesStillPointAtTheirFile`：查 `` `file.go` … 第 N 行 `` 这种形式，
把文件名在仓库里解析出来（先试 docs/、根目录、同目录，再全树找后缀），然后核对 N 不超过该文件行数。

两个注入方向：

```text
把 第 248 行 改成 第 2480 行 → "prefix.go 第 2480 行, but that file has 318 lines"
干净文档                       → PASS
```

**只查范围，不查内容**——判断「第 N 行是不是还讲着那件事」需要语义，测不了；能机械判的是
「这个行号还在文件里吗」。行号指向别的内容时会漏过，但指向文件外这种彻底失效的情况能抓住。

### 写在文档里的忠告，自己没照做

`architecture-review.md:1044` 有一句：

> （写这段时它在第 215 行，2026-11-29 在第 261 行；**按调用找，别按行号**。）

同一份笔记里有三处在按行号找。**一条写着「别这么做」的经验，不能只写在文档里就指望自己遵守**——
这次给它配了守卫，下次漂了会红。

### 三个交叉验证脚本，「什么都没比」时都返回成功，2026-12-01

上两轮查的是文档里的指针。这轮查文档反复引用的一条原则，在脚本里有没有落实：

> **「0 differ」本身不是证据，除非知道脚本会报出差异。**

2026-11-29 对 `quant_xcheck.py` 做过一次注入，证明它能报出差异，然后这条原则被推广到全部
交叉验证脚本。**但那一次注入只证明了 quant 那一个。** 于是换个角度问：如果**什么都没比**呢？

```text
pre_xcheck.py   + 空 dump        → "0 families, 0 inputs, 0 agree, 0 differ"   exit 0
quant_xcheck.py + 空 dump        → "0 formats, 0 agree, 0 differ"             exit 0
gguf_xcheck.py  + 零张量文件      → "0 tensors compared; all agree"            exit 0
```

三个全部 vacuous pass。一个截断的 dump、一个传错的文件，读起来和「全部一致」一模一样。

**第三个最讽刺**：`gguf_xcheck.py` 的注释原文就写着

> Say what was compared rather than only that it passed: a run over zero tensors would otherwise
> report success, **which is the failure mode the stress script's self-check exists to prevent**.

**它描述了这个失效模式，然后没有阻止它。** 和前面几轮「注释记录了缺陷但没修」是同一个形状。

## 修法与验证

三个脚本都在比较之前拒绝空输入，返回 **2**（区别于「发现差异」的 1）。实跑三条都仍然通过：

```text
just xcheck-pre      → 10 families, 1200 inputs, 1200 agree, 0 differ
just xcheck-quant    → 14 formats, 14 agree, 0 differ, 14750 values
just xcheck (MODEL)  → 290 tensors compared; all agree on type, shape and SHA-256
```

守卫 `TestCrossCheckScriptsRefuseAnEmptyComparison` 查三件事：消息在、消息之后是 `return 2`、
三个脚本都有。注入（把 `return 2` 改成 `return 0`）后红。

**第一版守卫在短语缺失时自己 panic 了**——`strings.Index` 返回 -1，`text[i:]` 直接越界。改成
先判 `i < 0` 再 `continue`：**守卫自己的错误路径也要走一遍**，否则它会在最需要它说话的时候崩。

## 本轮还核实、判断不改的

`engineering-notes.md` 那张表说 jinja/预分词器/fixture 三个数字是「没有守卫的快照」，实测
1016→（现在 1485）、10 families/1200 inputs、18 keys/21 tensors **当前都还对**，且文档明说它们
是快照。表里另外两行（RoPE 8 cases/2560 值、quant 14 formats/14750 值）**有守卫**，
`TestNotesDocRopeCrossCheckCountMatchesTheCorpus` 注入 9 cases 后立刻报
`the review page records 9 cases ... ropedump_test.go's table has 8`。

### 上一轮只修了三个，还有两个同样的洞，2026-12-01

上轮把「什么都没比就返回成功」修在三个脚本上，并且写了守卫。这轮做一件更基本的事：
**把守卫该覆盖的清单列出来**，而不是修一个记一个。

```text
ls scripts/*.py  → 7 个
grep -L "so nothing was compared"  → 4 个没有这句
```

逐个看那四个：

| 脚本                | 空输入时                                                                       | 判定           |
| ------------------- | ------------------------------------------------------------------------------ | -------------- |
| `rope_xcheck.py`    | `{"cases": []}` 打印 `0 cases, 0 agree, 0 differ`，exit 0                      | **真洞，修**   |
| `fixture_xcheck.py` | 零元数据零张量的 gguf 打印 `0 metadata keys, 0 tensors, 0 differences`，exit 0 | **真洞，修**   |
| `jinja_diff.py`     | 已有 `if not cases: … return 1`                                                | 早就修过，不改 |
| `hf_to_gguf.py`     | 是转换器不是核对器，没有「0 differ」的语义                                     | 不适用         |

**上轮为什么漏了这两个**：它们取输入的形状不一样——一个从 JSON 文档里读 `cases`，一个接一个
GGUF 路径。上轮是照着「长得像那三个」去找的，所以漏的正好是长得不像的。

> **修完一处之后，先把「这一类有哪些成员」列全，再逐个判。** 按形状找会系统性漏掉不同形状的
> 同族缺陷。

## 守卫的返回值判据也该放宽

上轮守卫要求拒绝之后是 `return 2`，加进 `jinja_diff.py` 后立刻报错——它用的是 `return 1`，
比守卫存在的还早。**这不是缺陷，是守卫写窄了**：判据应该是「非零」，不是「等于 2」。

改成查同一行的 `return 0`。这样 `return 1` 和 `return 2` 都通过，而「打印了警告然后照常成功」
仍然被抓。

两个新脚本各注入了一次（把消息改掉），守卫都报 `does not refuse an empty comparison`；实跑
`just xcheck-rope`（8 cases）与 `just xcheck-fixture`（18 keys/21 tensors）仍然全绿。

## 交叉验证还会漏掉「已经不在 dump 里的那部分」

前两轮修的是「dump 是空的」——三个脚本对空输入返回成功。这轮问另一个方向：**dump 只装了一部分呢？**

脚本的循环是 `for family, cases in go.items()`——**以 dump 为准**。所以一个族从 dump 里消失后，
它不会被比较、不会被提及，运行照样打印「全部一致」并 exit 0。

```text
只装 gpt2 一个族的 dump → "1 families, 1 inputs, 1 agree, 0 differ"   exit 0
```

十个族里比了一个，报告读起来和全比过一模一样。

**这个洞和空 dump 是同一件事的两端**：一个问「有没有东西可比」，一个问「该比的是不是都在这儿」。
上一轮只回答了前者。

## 只有自带表格的脚本查得了这件事

| 脚本                | 有「该跑哪些」的清单吗                    | 能查吗       |
| ------------------- | ----------------------------------------- | ------------ |
| `pre_xcheck.py`     | 有：`PATTERNS` + `TWO_PASS` 十个族        | **能，已修** |
| `quant_xcheck.py`   | 有：`DECODERS` 十四种格式                 | **能，已修** |
| `rope_xcheck.py`    | 没有，期望值由 dump 里的 case 现算        | 无清单可对   |
| `fixture_xcheck.py` | 没有，按字段逐个比 GGUF 与 inspect 的输出 | 无清单可对   |

后两个**判断不改**：它们没有「我有十条规则，跑了三条」这种情况，dump 里的东西就是要比的东西。

## 两个脚本改了什么

两个脚本都在循环前比一次集合，缺了就报名字并返回 2：

```text
the dump is missing 9 of the 10 families this script has a pattern for:
  bailingmoe, jais2, laguna, llama3, qwen2, superbpe, tekken, tinyaya, youtu
```

反方向（dump 里有脚本不认识的名字）早就由 unknown-family 分支挡住，所以两侧合起来等于「集合必须相等」。

守卫 `TestDumpCrossChecksRequireEveryRunnableCase` 查两件事：脚本里有这张表、错误消息之后不是
`return 0`。两个脚本各注入一次，都报 `does not require every family in …`。

**顺带确认 `predump_test.go` 那句「两个列表不会静默分道扬镳」是对的**：实测两个方向都挡
（unknown family → exit 1，缺族 → exit 2），且实测十族名称逐个比对完全一致，`just xcheck-pre`
与 `just xcheck-quant` 仍分别报 1200 inputs / 14750 values。

### 这一轮真正的教训

**一个以外部输入为准的循环，必须拿自己的清单反向核一次。** 否则「这次跑了什么」由输入决定，
而报告只描述跑过的那部分——漏掉的部分不会留下任何痕迹。

## 查了四轮 `best_of`，答案是一条已有的 grep,2026-12-01

起因是上一批工作的尾巴：`max_token`（少个 s）被当成未知成员静默忽略，而 `server.go` 里有一句

> Ignoring a limit is the one silent omission this file keeps refusing to make.

于是顺着「限制」这条线查下去，连着四轮在 `best_of` 上做端到端探测：起服务、发请求、量返回的
choice 数、比对 `completion_tokens`。四轮都通过。

**第五轮才想起来跑仓库 AGENTS.md 里写着的那条命令：**

```text
grep -rn "func Test" internal/server/ | grep -i "bestof\|best_of"
server_test.go:4373:func TestBestOfReturnsTheBestCandidates(t *testing.T)
server_test.go:4592:func TestBestOfIsValidated(t *testing.T)
server_test.go:9057:func TestBestOfRanksOnTheTokensItReports(t *testing.T)
```

三条测试，覆盖的正是我手工量的那些：返回的是不是最好的候选、`best_of <= n` 和各种越界是否被拒、
排名用的是不是响应里报告的那部分 token。**四轮探测基本是在重新发现已有的测试。**

## 唯一看起来像缺口的地方，也不是

`TestBestOfRanksOnTheTokensItReports` 用**手写的** `shown` 值调 `rankCandidates`：

```go
got := rankCandidates([]choiceResult{a, b}, []int{2, 2}, 2)
```

它测的是「给定可见长度，排序对不对」，不测「`shownTokens` 算出来的长度对不对」。按覆盖率看，
`bestof.go` 的 `rankCandidates` 是 92.9%，缺的是 `if keep > len(order)` 那一支。

差点为它写一条测试。查了调用方才停：

| 函数             | 生产调用点            | 参数                     |
| ---------------- | --------------------- | ------------------------ |
| `rankCandidates` | `server.go:1825` 一处 | `keep = p.choiceCount()` |

而 `best_of > n` 是强制要求（`checkBestOf` 里 `bestOf <= n` 直接 400），`choiceCount()` 返回 `n`，
所以 `keep` 恒小于候选数，**这条分支不可达**。AGENTS.md 说判「不可达」要看**函数的参数**，不要凭
调用链推断——这里正好反过来用：看参数才确认它真的够不到。

而 `shownTokens` 在 `server_test.go:9620` 就有直接测试（含 stop 列表把全文切光 → 0、
不匹配的 stop → 全长），四个函数里三个是 100%。

## 这一轮真正的教训

**动手探测之前，先跑仓库自己写着的那条 grep。** AGENTS.md 的「测试」一节原文：

> 新增测试前先搜完所有测试文件：`grep -rn "func Test" <包>` 列出测试名，按被测函数与断言性质筛。
> 判定「这里没有测试」之前，说得出这条命令看过哪些路径。

我这条命令在第 42 轮就能跑，却到了第 46 轮。四轮的工作里，有价值的部分只有一句结论——
`best_of` 无缺陷——而它本来一分钟就能拿到。

覆盖率数字不能替代这一步：92.9% 看起来像缺口，查完参数才发现那一支故意够不到；而 100% 也不等于
被测对了，`TestBestOfRanksOnTheTokensItReports` 手写 `shown` 值就是例子。

## 一个计数器四条来路，帮助文本只说了两条,2026-12-01

`orbix_trace_spans_dropped_total` 暴露的是 `Exporter.Dropped()`，而它等于
`e.dropped + tracer.Dropped()`。前一半有三个增加点，后一半有两个：

| 增加点                                    | 何时                                    | 生产可达                                          |
| ----------------------------------------- | --------------------------------------- | ------------------------------------------------- |
| `exporter.go:165` `e.dropped++`           | 队列满（`Record` 丢弃最新的一条）       | 是                                                |
| `exporter.go:233` `e.dropped += n`        | 发送失败                                | 是                                                |
| `exporter.go:276` `e.dropped += rejected` | **收集器回 200，但在响应体里拒绝 span** | 是                                                |
| `trace.go:190` `noteDropped()`            | `StartChild` 拒绝零 `TraceID` 的父级    | 是，但本仓没有生产调用方                          |
| `trace.go:164/169/195`                    | ID 生成失败                             | **否**，`crypto/rand.Read` 不返回错误而是中止进程 |

帮助文本原文只写了两种：

> Spans discarded because the export queue was full or a send failed, in cumulative total.

**漏掉的第三条恰好是最该说的一条。** 上游收集器配额超了会回 **200** 并在
`partialSuccess.rejectedSpans` 里报数——`exporter.send` 专门解析这个字段，`TestExporterCountsRejectedSpans`
用 `{"rejectedSpans":"5","errorMessage":"quota exceeded"}` 断言 `Dropped()==5`。所以运维看到这个计数器非零，
按帮助文本会把网络和队列翻一遍，而部署其实在「收集器活着、应答 200、就是不收」的状态里。
旁边的注释也写着「非零就是收集器宕了或慢了」——**配额拒绝恰恰是没宕也没慢**。

## 三处文本，一处代码

同一件事在三处写得不一样：

- `metrics.go` 的帮助文本：两种原因（漏了拒绝）。
- `exporter.go` 的 `Dropped` 文档注释：四种原因，但说最后一种「没有调用方能触发」——
  零父级那条是调用方**能**触发的，只是本仓没这么用。
- `otel_test.go` 的 `TestDroppedSumsBothCounters`：注释写「没有可达的失败路径」，
  失败消息写「2 次 id 失败」，而那两次是直接调 `noteDropped()`，既不是 id 失败也不是可达路径。

修法是让三处各自说清自己的那部分，并加一条守卫。

## 守卫第一版就被自己骗了

`TestTraceDroppedHelpNamesEveryCause` 第一版对**源码文本**做 `strings.Contains`，立刻红了：

```text
the phrase "could not be built" is gone from it
```

而运行时那句话里明明有。原因是帮助文本写成三个字面量相加：

```go
"…or a span could " + "not be built at all."
```

`could not be built` 在源码里被 `"+` 和换行切开了。改成先用 `strconv.Unquote` 把字面量拼回值、
再做匹配（`joinStringLiterals`），并保留 `help == ""` 的失败分支——帮助文本若被挪进常量或变量，
这条守卫会明说「跟不上了」而不是静默通过。

修好后再注入：把 `rejected` 那一句删掉，守卫红并指名缺的是哪条理由；恢复后绿。

## 顺带被自己绊倒：加注释让函数跨过了 100 行

`just check` 随后红了，报的不是新守卫，而是架构评审的两个快照：

- 尺寸表：`internal/server` 5656/15303/2.71、`internal/otel` 834/1820/2.18，合计 31383/84139。
- 长函数清单：**`handleMetrics` 因为那段注释加到了 108 行**，而文档还写着 22 个。

后者正好印证了那份文档自己的告诫：`>=100 行` 是个会自我复发的阈值。我这轮一行逻辑没改，
只是把理由写清楚，函数就越线了。两个数字（22→23）和名单（加 `server.handleMetrics` 108）
都按 `longfuncs_test.go` 的解析规则补齐——它要求导语和清单标题两处的四个数字彼此一致，
再逐个比对名字和行数，「数字和名单都要守」在这里是两条独立的检查。

## 一个计数器的帮助文本就是它的接口

**一个计数器的帮助文本就是它的接口。** 列不全的理由不是措辞问题：运维照着它去查，会被指到
相反的方向。要么把每一条来路都写上，要么把它拆成几个计数器——只写一部分比不写更危险，
因为非零值看起来已经有解释了。

## 同名计数器，两个交付点：一个 503，一个只能写进流里,2026-12-01

上一轮把 `trace_spans_dropped_total` 的帮助文本补全了，理由是一处计数器可能有多条来路。
同一个检查接着做在兄弟指标上，`requests_refused_pool_total` 立刻露出来：它有**两处** `Add(1)`。

| 位置             | 何时                                                   | 客户端收到什么                                    |
| ---------------- | ------------------------------------------------------ | ------------------------------------------------- |
| `server.go:1772` | 阻塞路径，`errors.Is(f, engine.ErrPoolExhausted)`      | **503** + `Retry-After: 1`                        |
| `server.go:1964` | 流式路径，`errors.Is(it.err, engine.ErrPoolExhausted)` | 响应已开始，只能作为末块 `finish_reason: "error"` |

帮助文本原文只说了一种：

> Requests refused with 503 because the KV pool had no room, in cumulative total.

**第二处根本不可能回 503。** `streamResponse` 先调 `newEventWriter`，它在
`server.go:3596` 就 `w.WriteHeader(http.StatusOK)` 了；到 `writeItem` 看到 `it.err != nil` 时，
代码自己的注释写着「The response has already started, so a status code is no longer available」。
也就是说，计数器在增加，而帮助文本描述的那个机制已经不存在了。

这条不是「措辞不够全」，是**指错了方向**：运维按帮助文本去日志里找 503，那条日志里一个都没有，
而流内的 `finish_reason: "error"` 又不在他找的地方。

## 兄弟指标是对的，别一起改

`requests_refused_queue_full_total` 只有一处 `Add(1)`（`server.go:1644`），它来自 `Submit`，
发生在任何响应存在之前，所以每一笔都真的是 503 + `Retry-After`。两条计数器长得像、含义不同：

- 队列满 = 提交阶段就拒绝，必然有状态码。
- 池耗尽 = 可能在提交阶段，也可能在流开始之后，后者没有状态码可发。

所以修法不是把两句改成一样长，而是各自说自己那部分。现在池那句写明两条路径
（`503 with Retry-After` 与 `stream ended with finish_reason error`），队列那句保持原样。

## 守卫要读运行时的值，且要能被注入打红

新增 `TestPoolRefusalHelpNamesBothDeliveries`，断言帮助文本同时提到 503 路径和流内路径。
与上一条守卫共用 `helpTextOf`（读 `metrics.go`、切到 `))\n`、把字面量拼回运行时的字符串）——
上一轮已经吃过一次亏：帮助文本是三段字面量相加，`strings.Contains` 对着源码找短语会漏。
`helpTextOf` 里保留了 `help == ""` 的分支，文本若挪进常量会明说「跟不上了」。

注入验证：把 `503 with Retry-After when the` 改成 `503 when the `，守卫红：

```text
the requests_refused_pool_total help text does not mention "Retry-After", which names the header
that tells the client to back off; without it the only channel the help describes is the one the
streaming path cannot use
```

恢复后绿。

## 又一次被自己的注释绊倒

加了那段解释协议差异的注释，`handleMetrics` 从 108 行涨到 **117**，`just check` 随即红了——
不是新守卫，而是架构评审的两个快照：尺寸表 `internal/server` 5656→**5665**、
测试行 15303→**15338**、合计 31383→**31392** / 84139→**84174**，长函数清单里也要改
`server.handleMetrics` 108→**117**（个数仍是 23，变的是行数不是集合）。

这次没有再手算：`go run ./scripts/count.go -table` 与 `-long` 打出什么就写什么，
因为文档自己的复算命令和守卫跑的是同一条。

## 同一个计数，两个来路，两种交付

**同一个计数的两个来路，可能连「怎么告诉调用方」都不一样。** 写帮助文本时不能只看计数器的名字
（"refused" 听起来都是 503），要看每一处 `Add(1)` 落在协议的哪个位置：状态码还能不能发出去。
把协议的阶段差写进指标文本，比事后在日志里找一条不存在的状态码便宜得多。

## 枚举的名字，和它实际写下的字符串，是两份拷贝,2026-12-01

`FinishReason` 有一套名字，`finish` 的调用点另有一套字符串字面量。指标标签取自第一套：

| 位置                                        | 写的是什么                                             | 谁在守                                                      |
| ------------------------------------------- | ------------------------------------------------------ | ----------------------------------------------------------- |
| `stats.go` `FinishReason.String()`          | `"stop"` `"length"` `"cancel"` `"abandoned"` `"error"` | `TestFinishReasonStringsRoundTrip`（与 `reasonIndex` 双向） |
| `engine.go:666/735/765/769/779/792/857/867` | 同样五个字符串，**手写**                               | 先前无人                                                    |

`finish` 里的那八处传的是字面量，不是 `FinishReason.String()` 的结果。所以改一处字面量，
`String()` 与 `reasonIndex` 都不动，两个方向的 round-trip 仍然是绿的。

## 已有两条守卫，各自守不到这里

- `TestFinishReasonStringsRoundTrip`：枚举 → `reasonIndex` → 枚举，反向还拒绝 `""`/`"Stop"`/
  `content_filter`。它守的是**两个 switch 是否一致**，不读 `engine.go`。
- `TestFinishedByReasonSumsToRequestsFinished`：跑真 fixture，断言各桶之和等于
  `RequestsFinished`。它守的是**求和等式**，但只在运行时跑到 `length` 与 `cancel` 两种原因。

也就是说 `abandoned`、`error`、`stop` 三个字面量改错了，`/metrics` 会让
`requests_finished_by_reason_total` 少一个标签而 `requests_finished_total` 照常加一，**没有任何测试会红**。

## `TestFinishReasonsMatchTheEventStream` 的注释骗了我

它的注释原来写着：改掉 `finish` 里的字符串本测试不会红，但「配对 round-trip 测试可以间接覆盖」——
理由是被改的字符串在 `reasonIndex` 里对不上时 round-trip 会失败。读代码之后发现不成立：

```go
want := map[string]bool{"stop": true, "length": true, "cancel": true, "abandoned": true, "error": true}
got := map[string]bool{}
for r := FinishStop; r < FinishReasonCount; r++ { got[r.String()] = true }
```

两侧都来自枚举。它从不读 `engine.go`，所以**改调用点的字面量它一次都不会红**。注释说的是
「`reasonIndex` 被改名」，那确实由 round-trip 抓到；但它把结论扩大到了 `finish` 的调用点。
现在注释改成它实际做的事，并指向下面这条新守卫。

## 守卫读调用点，拿运行时的 `reasonIndex` 对账

`TestEveryFinishCallSiteNamesAReasonMetricsReports` 用 `go/parser` 扫本包的非测试文件，找
`FinishReason:` 键且值是字符串字面量的地方，然后：

1. 每个值必须被 `reasonIndex` 接受——否则请求计入总数、落不进任何一个桶；
2. 枚举定义的每个名字都必须有调用点产出——否则 `/metrics` 发布会话永远走不到的标签；
3. 值不是字面量（比如拼出来的）时**直接报错**，因为守卫跟不上去，静默通过等于关掉了它；
4. 一个调用点都没找到时 `t.Fatal`，防止「对着空集合通过」。

用 AST 而不是 grep：注释里提到 `FinishReason` 不该算数，且失败信息能带上 `文件:行:列`。

注入验证：把 `engine.go:666` 的 `"abandoned"` 改成 `"abandon"`，`go build` 通过，然后

```text
engine_test.go:1424: engine.go:666:47: finish is called with "abandon", which reasonIndex does not accept: …
engine_test.go:1441: no call site produces "abandoned", which the enum defines; …
```

两条都报出来了，而 round-trip 与求和两条守卫仍然绿——这正是修复前「改错了没人管」的现场。恢复后绿。

## 顺手撞上：一个数字出现在文档两处

加守卫让 `internal/engine` 的测试行数从 6708 涨到 6784，比值 3.13 → **3.17**。`just check` 随即红了**两条**：

- `TestArchitectureReviewSizeTableMatchesTheCode`：表格里那一行；
- `TestArchitectureReviewObservationsMatchTheTable`：正文观察第 2 条也引用了 `engine`（3.13）。

后一条这条线跑了十轮从没红过，因为此前没有改动碰过它引用的数字。两处都按
`go run ./scripts/count.go -table` 的输出改了，没有手算。

## 手抄一遍名字就有了两份事实源

**一个枚举的「名字」如果被手抄到调用点，那它就有两份事实源，而守卫通常只覆盖第一份。**
要守的不是「两个 switch 一致」，是「写出去的那份字符串，落在运行时认得的集合里」——
这需要读调用点本身，而不是读枚举。注释里说「间接覆盖」时，去读那段代码：

一份自我表扬的注释，比没有注释更容易让人跳过检查。

## 文档里的指标表，名字要跟着代码走,2026-12-01

`docs/cli.md` 的「## Metrics」一节有一张十七行的表，逐行复述每个指标的名字和帮助文本。
帮助文本那一列在上一轮刚修过四处（"delivered" 写成 "produced" 的反了、两个计数器各只说了一种
来路），而**改完之后没有任何东西会阻止它再烂一次**：那张表就是 `metrics.go` 的第二份副本。

## 名字能机械比，描述不能

先量一遍：

| 事实                             | 值   | 谁在守                                    |
| -------------------------------- | ---- | ----------------------------------------- |
| `metrics.go` 里注册的 family     | 17   | 无人                                      |
| `docs/cli.md` 表格的行           | 17   | 无人                                      |
| `internal/server` 之外的文档引用 | 若干 | `usagedoc_test.go` 只守 `usage.md` 的几条 |

`docs/usage.md` 有守卫（`usagedoc_test.go`），`docs/cli.md` 没有——所以两张副本里先烂的永远是
后者。这正好是那份仓库约定里写的「第二份副本总是在没有守卫的那边先烂掉」。

修法分两半，界线要划清楚：

- **名字**：可以机械判定，所以设守卫。`TestCLIDocListsEveryMetricFamily` 用 `go/parser` 扫
  `metrics.go`，取 `help`/`gauge`/`labeled`/`labeledSeries` 四个写入器的首个字符串字面量参数，
  加上 `metricsNamespace` 前缀，与文档里以 `` | `orbix_ `` 开头的行双向比对。
- **描述**：是判断，不设守卫。写死措辞的测试在每次改进文案时都会红，然后被习惯性跳过。
  这是本轮唯一主动放弃守的东西，理由写在测试注释里。

守卫里三处防御不是装饰：

1. 值不是字符串字面量（比如拼出来的）时**直接报错**——守卫跟不上去，静默通过等于把守卫关掉。
2. 一个注册都没找到时 `t.Fatal`，防止「对着空集合通过」。
3. 文档里一行都没匹配上时也 `t.Fatal`，因为那说明表格的排版变了，守卫已经读不到它。

用 AST 而不是 grep：注释里提到 `orbix_` 不该算数，`strconv.Unquote` 拿到的才是运行时的值。

## 把文档里一个名字改掉，两条都报

把文档里 `orbix_kv_pool_free` 改成 `orbix_kv_pool_freed`，两条同时报出来：

```text
metricdoc_test.go:42: metrics.go registers orbix_kv_pool_free but docs/cli.md's table does not
list it, so a scraper can see a family the document never mentions
metricdoc_test.go:48: docs/cli.md lists orbix_kv_pool_freed but metrics.go registers no such
family, so the document describes a number that is never exported
```

两个方向各一条，这正是「数字和名单都要守」里「名单」那一半。恢复后绿。

## 又是自己的测试撑大了快照

新文件加了一百多行测试，`internal/server` 的测试/代码比从 2.71 变成 **2.73**（15338 → 15455 行），
`just check` 随即红在 `TestArchitectureReviewSizeTableMatchesTheCode` 上。这次也没有手算：
`go run ./scripts/count.go -table` 打出什么就写什么，合计从 84250 / 2.68 变成 84367 / **2.69**。

有意思的是**只有尺寸表那一条红**，正文观察那一条没红——因为它引用的数字是 `engine` 的 3.17。
同一个比率出现在文档两处的坑上一轮踩过一次，这次没有重复，因为守卫本来就分开报。

## 名字可测，意思不可测

**「文档里列了哪些名字」是可测的，「这些名字是什么意思」不可测，别把后者写成测试。**
一半守一半不守，比两边都假装守住更诚实：把描述也钉死，测试会因为改好文案而红，几次之后
所有人都会绕过它。名字那一半烂掉时，`/metrics` 会导出一个文档从未提过的 family，
告警面板按文档配的查询会静默返回空——这种缺陷没有任何运行时症状。

## 导出的名字说它在推进，其实它也在排队,2026-12-01

`orbix_requests_active` 的帮助文本原本写着 "Sequences being advanced right now."。它的值是
`engine.Stats.Active`，即 `len(e.active)`——**所有已接受但没结束的请求**，包含还在排队的那些。
名字和数字不是一回事。

## 两个数摆在一起，就成了另一个断言

面板上 `requests_active` 和 `round_max_active` 挨着放，读者自然当成「当前并发 / 上限」。
实测 `--max-active 2`、连着提交 5 个：

```text
MaxActive=2 Active=5 Queued=3 advancing-is-at-most=2
```

`Active` 5 大于上限 2。数字全对，但这一对读起来是「上限没生效」——排障的人会去查准入逻辑，
而真正的问题是那句帮助文本把「未结束」说成了「正在推进」。

`Queued` 的字段注释其实早就写清了：「It is Active minus what a round can hold」。
两份措辞，一份对一份错，错的那份在导出面上——运维只看得到错的那份。

## 只改句子，数字不动

数字是对的，`Active` 就该是 `len(e.active)`：`Submit` 把序列插进 `e.active` 之后才返回，
`finish` 才把它取出，中间无论是否被本轮调度都在集合里。所以改的是三处句子：

| 位置                | 原                                    | 现                                                                 |
| ------------------- | ------------------------------------- | ------------------------------------------------------------------ |
| `Stats.Active` 注释 | "being advanced right now"            | 已接受未结束 = 本轮推进的 + 排队的                                 |
| Prometheus 帮助     | "Sequences being advanced right now." | 明确说要减 `requests_queued` 才是推进数，且不超 `round_max_active` |
| `docs/cli.md` 表格  | "Sequences being advanced right now"  | "Accepted and unfinished: advancing plus queued"                   |

## 守卫，以及一条自己证明不了的断言

两条守卫：

- `TestStatsActiveMinusQueuedIsTheAdvancingCount`：引擎侧，钉住 `Active-Queued <= MaxActive`。
- `TestActiveGaugeHelpSaysItCountsTheQueue`：导出侧，要求帮助文本说出 `queued`、
  `subtract`、`round_max_active` 三个词，并禁止旧措辞回潮。注入旧文本时四条消息同时报出。

第一条里有一处必须承认的事：**独立的 `Active-Queued != maxActive` 这条断言自己证明不了自己**。
它不是「碰巧通过」——`Active` 和 `Queued` 刚刚都被精确值钉死了，`Active-Queued == maxActive`
是它们的算术后果。注入 `Queued` 差一的变体，先红的是上面那条 idle 精确值断言：

```text
engine_test.go:3916: idle: 0 active, -1 queued; want 0, 0
```

按仓库规则，一条对着错误值仍然绿的守卫要写清为什么。这里的理由是「被前两条蕴含」，
写进了注释。同时把真正有独立判据力的部分交给排空循环：它走过 `(5,3) (3,1) (1,0) (0,0)`，
其中 `(3,1)` 和 `(1,0)` 是任何断言都没钉的状态。

光走还不够——一个永远只在「满」和「空」两个状态之间跳的排空，会让关系式退化成已被覆盖的情形。
所以加了一条 `partial == 0` 的失败：排空过程中必须出现过一次「已接受的请求少于槽位但大于零」。
注入 `if false && …` 让它永远数不到，红了：

```text
engine_test.go:3970: the drain never reported a partially filled round, so the relation above was
only checked at states the earlier assertions already pinned; the drain is not exercising what this
loop is for
```

## 改一帮助文本，动了三个快照

帮助文本变长，`server.handleMetrics` 从 **117** 行变成 **119** 行，于是 `internal/arch` 的三条
快照守卫同一次全红：尺寸表、长函数清单、正文观察。三个数字都来自实跑：

```text
| internal/server | 5667 | 121 | 60 | 15488 | 2.73 |
| internal/engine | 2145 | 48 | 21 | 6865  | 3.20 |
| 合计            |31399 | 813 | 465| 84481 | 2.69 |
```

`engine` 的测试/代码比从 3.17 涨到 3.20，正文那句观察跟着改；`handleMetrics` 进了长函数清单，
117 改成 119。这一次没有一处是手算的——`count.go -table` 打出什么就写什么。

## 数字配错一句话，比没有这个数字更危险

**一个导出的数字，配一句说错它含义的话，比没有这个数字更危险。**
没有它，运维去找别的地方看；有了它，运维会相信一个刚好相反的结论，而且在排障时最有信心。
名字要能减法：读者看到 A 和 B 挨着，就会做 A-B——要么让这个差有意义，要么说清它没意义。

## 数字可测，也可自己打脸

同一个提交里：新增的两条测试把测试行数推高，帮助文本变长把 `handleMetrics` 推过长函数阈值。
两件事都让守卫变红，两件事都只能靠复算解决。守卫红的原因不是「守卫错了」，
而是「快照确实变了」——这对每一份快照都成立，所以复算命令必须写在文档里，且必须是同一条。

## 声明了却发不出来，这个家族就该报错,2026-12-01

`handleMetrics` 的文档注释许诺得很具体：「下面的测试会把它解析回来，所以手写编码器里的错误会失败测试，
而不是失败仪表盘。」这句话的支点是 `parseMetrics`——所有 19 个 `/metrics` 测试共用的解析器。

它检查得很细：空行、HELP 没文档串、重复 HELP、TYPE 没类型、TYPE 在 HELP 之前、未知类型、
没 TYPE 的 sample、标签值没引号、值不是数字、重复 sample，全部报错。**但它从不比较三个集合。**

## 一个只用一条断言收尾的守卫

`parseMetrics` 内部维护三张表：`values`（sample 行）、`helped`（声明过 HELP 的名字）、
`typed`（声明过 TYPE 的名字）。循环里每个名字都被登记，然后函数末尾只有：

```go
if len(values) == 0 {
    t.Fatal("no samples in the exposition body")
}
```

这条只回答「正文里**有没有**sample」，回答不了「**每个**声明过的家族有没有 sample」。
喂它一个这样的正文——声明两个家族，只给其中一个样本——它照样通过：

```text
# HELP orbix_a doc for a
# TYPE orbix_a counter
# HELP orbix_b doc for b
# TYPE orbix_b counter
orbix_b 7
```

探针实测：`parseMetrics accepted it; families with samples: map[orbix_b:7]`。`orbix_a` 就这么进去了。

顺带确认了另一半不是缺口：HELP 写了却没 TYPE 会被抓——不是因为集合比较，而是因为那条
sample 撞上了「sample 没有前置 TYPE」。所以真正溜过去的形态只有一个：
**声明了 HELP 和 TYPE，却没有样本行**。

## 为什么这算缺陷，而不是洁癖

抓取端看到的是一串声明加一串序列。一个只有声明、没有序列的家族，在抓取结果里表现为
「这个名字存在，但底下什么也没有」。照着文档配的告警会静默匹配空集合——不报错、不告警、
永远绿。这类缺陷没有任何运行时症状，`/metrics` 返回 200，正文格式合法，只是内容不完整。

而生成它的方式是现成的：`labeledSeries` 收到空切片时，正好输出一行 HELP、一行 TYPE、
零行样本。

## 修法：加一张表，比较三处

```go
case strings.HasPrefix(line, "# HELP "):
    helped[name] = true
case strings.HasPrefix(line, "# TYPE "):
    typed[name] = true
default:
    …
    sampled[name] = true
```

末尾：

```go
for name := range typed {
    if !sampled[name] {
        t.Errorf("%s declares HELP and TYPE but has no sample line, so a scraper reads the "+
            "family as absent while the encoder meant to export it", name)
    }
}
```

注释里写清了改动的原因和实测证据，下一个读这段的人不必重新推导一遍。

## 把 labeledSeries 喂成空切片

把 `labeledSeries` 的入参改成空切片（`reasons = reasons[:0]`），正是这个形态：

```text
--- FAIL: TestMetricsExpositionIsParseable (0.02s)
    metrics_test.go:358: orbix_requests_finished_by_reason_total declares HELP and TYPE but has
    no sample line, so a scraper reads the family as absent while the encoder meant to export it
```

恢复后绿。整个 `internal/server` 包在更严的解析器下全绿——说明没有测试依赖残缺的正文。

## 守卫的代价也要报出来

十三条测试代码，`internal/server` 的测试/代码比从 **2.73** 升到 **2.74**，合计从 15488 行
测试到 15501 行、总计 84494 行。`internal/arch` 的三条快照忘了看哪个——只红了尺寸表那一条，
因为只有它直接比测试行数。数字照旧来自 `count.go -table`，不手算。

## 守卫说检查过了，要问它检查了哪个集合

**一个守卫说「检查过了」，要问它检查了哪个集合的哪些元素。**
`len(values) == 0` 检查的是「有没有」，不是「齐不齐」——两者只差一个循环，而缺的那个循环
恰好放过最安静的一种残页：格式全对，内容全缺。

## 标签值加了引号，标签集合没人管,2026-12-01

上一轮给 `parseMetrics` 补的是「声明了 HELP 和 TYPE 却没有样本行」。补完再往下问一层：它还知道哪些
family 级别的规则？

Prometheus 的文本格式里，一个 family 的所有样本必须带**同一组标签名**，而且不能带标签的和不带标签的
混在一起。违反任何一条，抓取端会拒绝整个 scrape，不是拒绝那一行。

## 解析器知道什么，不知道什么

`parseMetrics` 里关于标签的检查只有一条：

```go
if hasLabel {
    // Only one label shape is emitted; check it is quoted.
    if !strings.Contains(sample, `="`) {
        t.Errorf("line %d: label value is not quoted: %q", lineno, sample)
    }
}
```

它把标签部分整个丢掉（`name, _, hasLabel := strings.Cut(sample, "{")`），只确认值带引号。至于这个
family 出现过哪些标签名，从来没记过。

喂两个正文进去，两个都过：

```text
# HELP orbix_a doc
# TYPE orbix_a counter
orbix_a{reason="x"} 1
orbix_a{model="y"} 2
```

```text
# HELP orbix_b doc
# TYPE orbix_b counter
orbix_b 1
orbix_b{reason="x"} 2
```

实测输出：

```text
inconsistent label names in one family   accepted: map[orbix_a{model="y"}:2 orbix_a{reason="x"}:1]
labeled and unlabeled in one family      accepted: map[orbix_b:1 orbix_b{reason="x"}:2]
```

第一种是 `reason` 换成了 `model`，第二种是裸样本和带标签样本同族。两个都是格式合法、语义非法的正文。

## 为什么这条比上一条更安静

上一条（声明了但没样本）至少能在抓取结果里看出「这个 family 空着」。这一条相反：all 样本都在，
数字都对，只是标签集合不一致。抓取端拿到的错误是整次抓取 400，而 `/metrics` 这边返回 200、
`Content-Type` 正确、每个数字都真实。

排查时会先怀疑 Prometheus 配置，再怀疑网络，最后才回来看编码器——因为没有任何本地信号指向它。

## 修法：记住 family 的标签形态

```go
shape := ""
if hasLabel {
    …
    shape = labelNames(labelPart)
}
if prev, seen := labelShape[name]; seen && prev != shape {
    t.Errorf("line %d: %s appears with labels %s and with labels %s, so the family "+
        "has no single label set and a scraper rejects the whole scrape",
        lineno, name, shapeLabelSet(prev), shapeLabelSet(shape))
}
labelShape[name] = shape
```

`labelNames` 把 `{a="x",b="y"}` 归一成排好序的标签名拼接，这样一个 family 的两个样本可以直接比字符串；
`shapeLabelSet` 把空串渲染成 `no labels`，因为错误消息里出现「labels 和 labels model」读起来像缺字。

这两个辅助函数是本轮唯一新增的代码之外的部分，注释里都写了它们为什么存在。

## 在 model_info 前面插一个裸样本

在 `model_info` 的带标签样本前面插一个裸 gauge，正好造出「带标签与不带标签混用」：

```text
--- FAIL: TestMetricsExpositionIsParseable (0.02s)
    metrics_test.go:394: line 43: orbix_model_info appears with labels no labels and with labels
    model, so the family has no single label set and a scraper rejects the whole scrape
--- FAIL: TestMetricsModelLabel (0.01s)
```

第二个失败是 `TestMetricsModelLabel`——它本来就断言 `model_info` 带 `model` 标签，所以注入同时打到了
两处。恢复后整个包绿。

## 代价，照旧报出来

三十六条测试代码，`internal/server` 从 15501 行测试到 15537 行、合计 84530 行，比率仍是 **2.74**。
数字来自 `count.go -table`。这轮只有尺寸表守卫红——长函数和观察表没动，因为新增的都是测试代码。

## 两次补丁合起来说的同一件事

第一条问「每个声明的 family 有样本吗」，第二条问「每个 family 的样本标签一致吗」。都是**跨样本**的
性质：单看任何一行都合法，看完整页才不合法。`parseMetrics` 原来逐行校验，天然看不到这类问题。

判据：**逐行合法的正文，整页不一定合法。** 一个解析器级的守卫要检查的不只是每一行的形状，还有
行与行之间的关系——声明的集合、样本的集合、标签的集合，三处都要有地方落笔。

## 两个声明表，只守了一个,2026-12-01

补了三轮 `parseMetrics` 之后，换个问法：这个函数里有哪些**成对**的结构，我是不是只守了其中一半？

函数里有两张声明表：

```go
helped := map[string]bool{}
typed := map[string]bool{}
```

`helped` 记出现过的 HELP，`typed` 记出现过的 TYPE。它们结构相同、用途对称，代码也只差几行。但重复检查只有一份：

```go
case strings.HasPrefix(line, "# HELP "):
    …
    if helped[name] {
        t.Errorf("line %d: duplicate HELP for %s", lineno, name)
    }
    helped[name] = true
case strings.HasPrefix(line, "# TYPE "):
    …
    typed[name] = true          // 没有对应的那三行
```

## 实测

喂一个声明两次 TYPE 的正文：

```text
# HELP orbix_a doc
# TYPE orbix_a counter
# TYPE orbix_a counter
orbix_a 1
```

```text
accepted duplicate TYPE: map[orbix_a:1]
```

全过。这时才想起来查一下 Prometheus 会怎样：重复 HELP 和重复 TYPE 是同一个错误的两面，抓取端对两者都拒绝整页。

## 为什么这轮特别容易漏

前几轮盯的都是「跨样本」的性质——样本有没有、标签一致不一致。这轮的性质是「同一份清单里的对称项」：它甚至不需要跨行推理，只需要在写 `helped` 那条检查的时候顺手往 `typed` 补一遍。

漏掉的原因不是难，是**两个分支长得太像，以至于看起来已经一样了**。读代码时扫过去，`helped[name] = true` 和 `typed[name] = true` 排在同一列，很自然以为上面也各有一条检查。它们没有。

``git log -S"duplicate HELP"`` 只找到一处添加记录，那一次就只写了 HELP 分支。

## 修法

把对称的那半补上，并按仓库习惯把「量过」写进注释：

```go
// helped rejects a second HELP for one name; typed is the parallel map and
// used to accept a second TYPE, which Prometheus rejects the same way. Measured:
// a body with two TYPE lines for orbix_a parsed green before this check.
if typed[name] {
    t.Errorf("line %d: duplicate TYPE for %s", lineno, name)
}
typed[name] = true
```

## 让 requests_finished_total 声明两次

让 `handleMetrics` 把 `requests_finished_total` 的帮助发两遍：

```text
--- FAIL: TestMetricsExpositionIsParseable (0.02s)
    metrics_test.go:400: line 18: duplicate TYPE for orbix_requests_finished_total
```

恢复后整个包绿。代价是六行测试代码，`internal/server` 从 15537 行测试到 15543 行、合计 84536 行，比率还是 **2.74**，数字依然来自 `count.go -table`。

## 先找对照物再补守卫

**加守卫之前先找对照物。** 同一次改动里出现第二张同构的表、第二个同形的分支、第二个同名的方法时，
问一句「上面那份守了没有」。对称结构里漏掉的一半，比写错的一整段更难发现——因为读的时候它看起来已经在那儿了。

三种都补过之后，`parseMetrics` 现在守的是：每条声明的 family 都有样本、每个 family 只有一个标签集、
每个名字只声明一次 TYPE。都是整页的属性，不是单行的属性。

## 归一化器把畸形的吃掉了，守卫就瞎了,2026-12-01

上一轮给 `parseMetrics` 加了「一个 family 只能有一个标签集」的守卫。这一轮问一个更难的问题：
**守卫看得见它该看的东西吗？**

## 守卫的输入是别人算出来的

标签集守卫比较的是两个字符串：

```go
if prev, seen := labelShape[name]; seen && prev != shape {
    t.Errorf("… has no single label set …", …)
}
labelShape[name] = shape
```

`shape` 不是从原始文本直接取的，是 `labelNames(labelPart)` 算的。守卫的判断力上限，
就是它的输入归一化器的保真度。

而我写的归一化器是：

```go
for _, pair := range strings.Split(inner, ",") {
    if k, _, ok := strings.Cut(pair, "="); ok {
        names = append(names, k)
    }
}
```

**没有 `=` 的键值对，直接丢掉。** 一个字都没说。

## 代价

`{="x"}` 这种空标签名，`strings.Cut` 是能切开的（`k=""`、`v="\"x\""`），于是
`names` 里加进一个空串。只有一个元素时 `strings.Join` 给出 `""`——和「这个 family 没有标签」
**完全相同**的字符串。

于是这个正文：

```text
# HELP orbix_b doc
# TYPE orbix_b counter
orbix_b 1
orbix_b{="x"} 2
```

第一个样本 `shape == ""`，第二个也是 `""`，比较相等，守卫沉默。而 Prometheus 会拒绝这个抓取：
空标签名非法，且同一 family 一个带标签一个不带标签。

实测三种畸形一起喂进去：

```text
label with no name       accepted: map[orbix_b{="x"}:2]
comma inside a value     accepted: map[orbix_c{reason="a,b"}:3]
label with no value      accepted: map[orbix_a{reason}:1]
```

第一种是真缺口（撞成「无标签」）；第二种纯属侥幸——值里的逗号让 split 出 `reason="a` 和 `b"`，
后一段被丢掉、前一段的键恰好正确；第三种早被「标签值没有引号」那条抓到了。

## 修法：让归一化器拒绝，而不是消化

签名从「返回 shape」变成「返回 shape 和它不认的那一段」：

```go
func labelNames(labelPart string) (string, string) {
    …
    for _, pair := range strings.Split(inner, ",") {
        pair = strings.TrimSpace(pair)
        k, v, ok := strings.Cut(pair, "=")
        if !ok || k == "" || v == "" {
            return "", pair
        }
        names = append(names, k)
    }
    …
}
```

调用点：

```go
var bad string
shape, bad = labelNames(labelPart)
if bad != "" {
    t.Errorf("line %d: label %q is not name=\"value\", so the family's label "+
        "set cannot be read and a scraper rejects the whole scrape", lineno, bad)
}
```

同时收了 `TrimSpace`——`{a="x", b="y"}` 这种带空格的写法现在也能读，且计入同一个 shape。

## 来源自证的注入

在 `model_info` 前面插一行空标签名的样本：

```text
--- FAIL: TestMetricsExpositionIsParseable (0.02s)
    metrics_test.go:411: line 40: label "=\"x\"" is not name="value", so the family's label
    set cannot be read and a scraper rejects the whole scrape
```

错误消息里带着**那一段原文**，不只是行号——因为归一化器的价值就在于它是唯一知道原文长什么样的地方。

代价十一条测试代码，`internal/server` 从 15543 行测试到 15554 行、合计 84547 行，比率仍 **2.74**。

## 守卫的强度不能超过它的输入

**守卫的强度 ≤ 它输入来源的保真度。** 当守卫比较的是派生值，先问那个派生函数对畸形输入是
报错、还是消化。消化型归一化器会把两种不同的坏输入映射成同一个合法值——守卫于是比较两个相等的
东西，然后安静地通过。

前几轮修的是「守卫该守什么」，这一轮修的是「守卫能不能看见」。两者都要，顺序上后者更靠前：
先保证输入不被吃掉，再谈比较什么。

## 守卫的名字指向了一个已经搬走的文件,2026-12-01

前几轮查的是「守卫守得对不对」。这一轮查一个更早的问题：**守卫还在守它名字说的那件事吗？**

## 一个只读 justfile 的文档守卫

`internal/arch/crosstargets_test.go` 里那个测试叫
`TestNotesDocCrossTargetCountMatchesTheJustfile`，注释第一句是：

> checks the count AGENTS.md gives for `just cross`

注释接着引用了那句话，并解释为什么两边要对得上。读到这里，任何人都会认为它比对两个文件。

函数体里没有 `AGENTS.md`：

```go
justfile, err := os.ReadFile(filepath.Join(root, "justfile"))
...
targets := slices.Collect(strings.FieldsSeq(m[1]))
if len(targets) < 3 { t.Fatalf(...) }
for _, tgt := range targets {
    if n := strings.Count(tgt, "/"); n != 1 { t.Errorf(...) }
}
```

读一次 `justfile`，解析 `CROSS_TARGETS`，检查每一项恰好一个斜杠。**结束。** 那个下限
`len(targets) < 3` 只防「正则没读到」，不防「文档说 3 个、实际 5 个」。

**后续（2026-12-05）：名字已改，注释也已修。** 这个测试现在叫
`TestNotesDocCrossTargetCountMatchesTheJustfile`，并读 `docs/engineering-notes.md` 的那一行——
上面那段分析写的是改名**之前**的状态，保留是因为它记录了「名字撒谎」这类缺陷长什么样。同一次
核对里另外两个守卫（`TestNotesDocQuantCrossCheckCountMatchesTheCorpus` 与
`TestNotesDocRopeCrossCheckCountMatchesTheCorpus`）也是同一个形状：名字说 AgentDoc，函数体读的是
`docs/engineering-notes.md`。三个都改了名，因为**代码是对的**（`c9e9ad4` 有意把配方事实搬出
AGENTS.md），撒谎的是名字。

## 那句话去哪了

```text
$ grep -n "cross" AGENTS.md
（退出码 1，无输出）

$ git log --oneline -S"cross-build" -- AGENTS.md
c9e9ad4 refactor: move recipe facts out of AGENTS.md, and cut the comments around them
b217d54 ci: verify the README's claims on every push
```

`b217d54` 把句子写进 AGENTS.md，`c9e9ad4` 又把它搬走了——那句「cross-build（**5 个平台**的
CGO_ENABLED=0 构建）」现在在 `docs/engineering-notes.md` 的 job 表里（第 136 行）。
守卫没跟着改。它继续绿着，继续什么都不比对。

这正是 AGENTS.md 说的那种失效：**守卫还在跑、还是绿的，但它已经不看原来那件事了**。

## 探针

```go
p := regexp.MustCompile("(\\d+) 个平台的 `CGO_ENABLED=0`")
t.Logf("claims of the form the guard would need to read: %v", p.FindAllStringSubmatch(notes, -1))
```

```text
claims of the form the guard would need to read: [[5 个平台的 `CGO_ENABLED=0` 5]]
CROSS_TARGETS in the justfile holds 5; no guard compares them
```

正文里那个数字完全可读，只是没人读。

## 补上缺的那一半

`recipes_test.go` 里已经有正确的形状：读权威来源、下限防误读、正则读文档、读不到就报错、
数字不符就报错。照抄：

```go
d := crossDocCount.FindStringSubmatch(string(notes))
if d == nil {
    t.Fatalf("docs/engineering-notes.md no longer states the cross-build target count as a " +
        "row of the CI job table; restore that phrasing or update crossDocCount")
}
...
if documented != len(targets) {
    t.Errorf("docs/engineering-notes.md says %d platforms; the justfile's CROSS_TARGETS "+
        "holds %d (%v)", documented, len(targets), targets)
}
```

## 两个方向都要注入

文档数字守卫有两个独立的坏方向，必须分别证明。

数字错：

```text
$ sed -i '136s/5 个平台的/6 个平台的/' docs/engineering-notes.md
--- FAIL: TestNotesDocCrossTargetCountMatchesTheJustfile (0.00s)
    crosstargets_test.go:72: docs/engineering-notes.md says 6 platforms; the justfile's
    CROSS_TARGETS holds 5 ([linux/amd64 linux/arm64 darwin/amd64 darwin/arm64 windows/amd64])
```

原文被改写：

```text
$ sed -i '136s/`CGO_ENABLED=0` 构建/CGO 关闭构建/' docs/engineering-notes.md
--- FAIL: TestNotesDocCrossTargetCountMatchesTheJustfile (0.01s)
    crosstargets_test.go:63: docs/engineering-notes.md no longer states the cross-build target
    count as a row of the CI job table; restore that phrasing or update crossDocCount
```

第二个才是这次真正的收获。只做第一个方向的守卫，在有人重写那一行时又变回沉默——
也就是回到这一轮发现的老问题。

## 二十九行测试代码

二十九行测试代码。`internal/arch` 从 84547 行测试到 84576 行，该包路径从 9839 到 9868 行，
测试/代码比率 702.79 变 704.86。快照用 `go run ./scripts/count.go -table` 重算。

顺带记一个只改合计行会漏的地方：`TestArchitectureReviewSizeTableTotalsAreSummed` 会把 13 行相加
跟合计比，所以只补合计行会让两条守卫互相矛盾——

```text
longfuncs_test.go:361: the document's total row says 84576 test lines; its own 13 rows add up
to 84547 -- recompute the total when a row changes
```

## 名字对不上代码时要改名字，不是改代码

这条守卫本可以老实改名——比如叫「cross 目标每项一个斜杠」——因为那就是它实际做的事。
但我选了另一条路：**让它配上原来的名字**。理由是那个数字值得被守——删掉一个平台会让句子
声称覆盖它已经不具备的能力，而读者正是靠这句话判断平台支持。

判据：**当一个守卫的名字描述的行为和它实际的行为不一致时，先问哪个是想要的。** 如果名字是对的，
缺的是代码；如果代码是对的，名字在撒谎，而一个撒谎的名字比没有守卫更糟——它会让下一个人以为那里有人看着。

## 守卫的注释声称它检查两个文件,2026-12-01

`TestCoverageClaimsMatchTheUncallableFunctions` 的注释第一句是「checks the two documents that
break down what `just coverage` still reports at 0%」，正文接着写「AGENTS.md and the comment above
the recipe both break that list into groups, and they broke down differently」，结句再写「what is
guarded here is that the documents' arithmetic matches the tree」。三处都用了复数：documents。

函数体只调用了一个 `checkJustfileCoverageComment`。`AGENTS.md` 从头到尾没有被 `os.ReadFile`
打开过。这不是笔误——`c9e9ad4`（"refactor: move recipe facts out of AGENTS.md, and cut the
comments around them"）把那段配方事实搬出了 `AGENTS.md`，搬运时改了注释里的事实描述，没改
注释里关于「检查了哪个文件」的描述。守卫继续跑、继续绿，只是不再读它名字里的第二个文件。

### 那份拷贝去了哪里

`git log -S"剩的六个" -- AGENTS.md` 给出两次提交：`f528e26` 加上，`c9e9ad4` 删掉。现在的
`AGENTS.md` 里搜不到「剩的六个」，只剩「丢 0% 之前先跑 `just coverage`」这类与拆组无关的建议。
原文的最后一份在 `docs/engineering-notes.md` 的案例研究里，作为引文存在。

这和上一轮的 `TestNotesDocCrossTargetCountMatchesTheJustfile` 是同一个形态、同一个搬运提交。
两次都是「文档那半边搬走了，守卫那半边留下了」。

### 先证明它还在承重

改注释之前先确认剩下的那一半不是空转。把 justfile 注释里的 `two of the six remaining` 改成
`two of the seven`：

```text
coverageclaim_test.go:47: the justfile says 7 functions remain at 0%; 6 are unreachable from a test
coverageclaim_test.go:47: the justfile names 2 and 4 functions; that is 6, not the 7 it says remain
```

两条断言各自报出了数字，第二条还独立复算了 2+4≠7。恢复后绿。所以这个守卫有判别力，缺的只是
它名字里那一半——修正方向是改注释，不是补一条读 `AGENTS.md` 的检查。

### 只改注释不算修好了守卫

改完注释，测试照样绿。这意味着这次修正在测试层面**不可观测**——任何一个只看 `go test` 的人
分不出改前改后。按本仓约定，不可观测的改动应当留一条注释说清为什么没有测试，而不是写一条
「通过但无判别力」的测试。

但这次有一条路可以让它可观测：注释说的那件事是「拆组句子只写在一处」。这句话本身可以被机械
判定——`AGENTS.md` 里不该再出现那种句子。于是加了 `checkNoSecondCopyInTheAgentsDoc`：

```go
var coverageBreakdownInAgentsDoc = regexp.MustCompile(
	"剩的[一二两三四五六七八九十百0-9]+个|[一二两三四五六七八九十百0-9]+ ?个 `main`")
```

两个分支对应这句话在历史上出现过的两种写法。不按「coverage」这个词去匹配，是因为 `AGENTS.md`
里有「丢 0% 之前先跑 `just coverage`」——那是建议，不是第二份拷贝，按主题匹配会误报。

### 两处拷贝回来时

把旧句子写回 `AGENTS.md`：

```text
coverageclaim_test.go:49: AGENTS.md states the coverage breakdown ("剩的六个"). That sentence
belongs to the comment above the `coverage:` recipe, which is what the figures are checked
against; a second copy here has no guard and will drift out of step, which is how the two
versions came to disagree by one function
coverageclaim_test.go:49: AGENTS.md states the coverage breakdown ("三个 `main`"). ...
```

两个分支都命中，各自报出了抓到的短语。恢复后绿。

### 三十七行测试代码

`internal/arch` 的测试行从 9868 涨到 9905，比率 704.86 → 707.50，归档总数 84576 → 84613，
全部来自 `go run ./scripts/count.go -table`。尺寸表里只有包行和合计行要动，但两行必须一起动：
`TestArchitectureReviewSizeTableTotalsAreSummed` 要求十三行相加等于合计。

### 复数名词是最便宜的那种谎

这次没有数字错、没有逻辑错，错的是一个名词的单复数——`the two documents` 与只读一个文件。
它比数字错更难发现，因为没有任何算术会因此对不上；它也比数字错更容易产生，因为把文件搬走的人
改的是「事实那段」，注释里描述动作的那段看起来不像事实。

判据：注释里凡是出现「检查 / 读取 / 对齐两个 X」这类复数，去 `os.ReadFile` 或等价调用里数一数
真的有几次。数不上就说明名字在撒谎，无论它多绿。

## 守卫只读它打开的那个页面,2026-12-01

这个守卫现在的名字是 `TestDocumentSectionReferencesExist`；在它只管一页的时候，名字里写的是 review，函数体里也只有一个
`os.ReadFile("../../docs/architecture-review.md")`。这本身没错——它守的就是那一页。问题是
`docs/engineering-notes.md` 里同一类引用一条都没被读过，而这个仓库把 `见 X` 当作跨节的指针用了
十一处。

### 数一下才发现第二份副本

一页一页数 `见 X`：`architecture-review.md` 四条，全是 `见 4.4`；`engineering-notes.md` 十一条，
混着数字节号和引号标题。守卫只认第一个文件。这不是守卫失效，是**范围只到它打开的那个文件**——
它诚实、绿色、有判别力，而第二个页面上同样的指针断了没人知道。AGENTS.md 那句「同一事实只写在一处。
第二份副本总是在没有守卫的那边先烂掉」说的正是这个形态，只是这里的「副本」是一整页引用。

### 两个页面不是同一个坐标系

`architecture-review.md` 的标题带编号（36 个标题里 4 个以 `4.4` 这类前缀开头），所以 `见 4.4`
有意义。`engineering-notes.md` 有 492 个标题，**一个编号都没有**，那里的 `见 4.4` 无从解析。
如果直接照搬数字检查，第二个页面上每一条数字引用都会变成假红。

所以数字引用只在有编号标题的页面上查：

```go
if len(numbers) > 0 {
    for _, m := range numericRef.FindAllStringSubmatch(text, -1) { … }
}
```

引号标题在所有页面上都查。给 `engineering-notes.md` 注入 `见「根本不存在的章节」`：

```text
--- FAIL: TestDocumentSectionReferencesExist (0.02s)
    --- FAIL: TestDocumentSectionReferencesExist/docs/engineering-notes.md (0.01s)
        xrefdoc_test.go:38: docs/engineering-notes.md says 见「根本不存在的章节」 but no section has that name
```

子测试名带着页面名，一眼能看出是哪一页。

### 排除掉的那些「引用」

`engineering-notes.md` 记着自己的历史，其中就有这个守卫的注入记录：

```text
把 见 4.4 改成 见 4.9            → "says 见 4.9 but no heading is numbered 4.9"
把复算命令改回 见「复算清单」      → "says 见「复算清单」 but no section has that name"
```

这些行在 ```text 代码块里；还有一处表格用反引号把 `见 4.4` 当作「正在解释的东西」写出来。
两者都不是引用。不排除的话，守卫会把「已修缺陷的记录」读成「仍然存在的缺陷」——正是它自己
注释里警告的那种自伤。

排除规则分两步：先剔掉围栏代码块，再剔掉反引号片段。验证过两个方向：

- 围栏里放 `见 9.9`（在有编号的那一页）→ 绿，说明排除生效；
- 同一句话挪到围栏外 → 红：

```text
xrefdoc_test.go:38: docs/architecture-review.md says 见 9.9 but no heading is numbered 9.9;
a reference that points nowhere tells a reader the material exists somewhere else
```

只验证「围栏里不报」是不够的——那不排除「整个数字检查早就空转」的可能。两个方向都红/绿过，
才知道排除精确地落在围栏边界上。

### 改名之后，旧名成了悬空引用

守卫改成了覆盖两页的名字 `TestDocumentSectionReferencesExist`，而这份笔记的上一节还写着改名前的那个。`TestDocsCiteRealTestNames`
立刻报了：

```text
testnames_test.go:43: docs/engineering-notes.md cites <改名前的那个名字>,
which no _test.go file defines: the command it appears in exits 0 having run nothing
```

它报的正是「改了代码没改文档」这类事——一个守文档里测试名的守卫，抓住了我改测试名没改文档。
这条没有别的修法，把 `7154` 行的旧名换掉即可。

### 九十行测试代码

`internal/arch` 的测试行从 9905 涨到 9959，比率 707.50 → 711.36，归档总数 84613 → 84667，
全部来自 `go run ./scripts/count.go -table`。包行与合计行一起动，因为
`TestArchitectureReviewSizeTableTotalsAreSummed` 要求十三行相加等于合计。

### 守卫的射程就是它 ReadFile 的那几个文件名

这轮的教训比上一轮更窄也更常见：上一轮是「注释说检查两个文件，其实只读一个」，这轮是
「名字只说了它读的那一个，而别处还有同类事实」。前者是名字撒谎，后者是**射程不够，而且没有
任何东西提示射程不够**。

判据：一个守 `见 X` 类交叉引用的守卫，先列出仓库里所有出现该写法的文件，再逐个决定
「查」还是「有理由不查」。只查第一个出现的地方，等于假设其余地方不会写——这个假设没人验证过。

## 页面枚举不递归，子目录就是盲区,2026-12-01

`TestMarkdownLinksResolve` 守的是文档之间的相对链接：文件在不在、锚点在不在。它列页面的方式是

```go
entries, err := os.ReadDir(filepath.Join(root, "docs"))
```

`os.ReadDir` 只读一层。仓库里 `docs/` 当时有十个 `*.md`，加上根目录的 `AGENTS.md`、`README.md`、
`CONTRIBUTING.md`，共十三页——而 `find docs -name '*.md'` 数出来是十一。差值就是
`docs/history/usage-validation-2026-11-25.md`：它在子目录里，从来没被这项检查看过一眼。

### 先证明盲区是真的

给那个页面加一条指向不存在文件的链接：

```text
一条指向不存在的 `not-there.md` 的链接（方括号套圆括号那种写法）
```

测试仍然是绿的（`ok … 0.014s`）。这不是推断，是那一页根本不在 `pages` 里，所以它的 `mdLink`
一条都没被匹配过。守卫诚实、绿色、对根目录那些页面也确实有判别力，但它守的范围比「文档之间的链
接」这句话小了一整层目录。

### 改成走树

仓库里已有 `filepath.WalkDir` 的写法（`internal/quant` 的两个检查都在用），照它改：

```go
err := filepath.WalkDir(filepath.Join(root, "docs"), func(path string, d fs.DirEntry, err error) error {
	if err != nil {
		return err
	}
	if d.IsDir() {
		return nil
	}
	if strings.HasSuffix(path, ".md") {
		pages = append(pages, path)
	}
	return nil
})
```

注释写明为什么：`os.ReadDir` 不递归，`docs/history/` 就这样无声地掉出了清单。走树之后，新的子目录
在它出现的那天就被覆盖，而不是等到有人发现这项检查从来没往那里看过。

### 两个方向都要红

递归之后先确认原来是绿的还是绿的（`ok … 0.016s`），再把同一条坏链接放回去：

```text
--- FAIL: TestMarkdownLinksResolve (0.01s)
    mdlinks_test.go:62: usage-validation-2026-11-25.md links to not-there.md, which does not exist
```

上半截（文件在不在）通了。下半截是锚点，另验一次，指向一个存在但没有那个标题的文件：

```text
一条指向 `../cli.md` 的链接，锚点写作 `#no-such-heading`
```

```text
--- FAIL: TestMarkdownLinksResolve (0.01s)
    mdlinks_test.go:70: usage-validation-2026-11-25.md links to ../cli.md#no-such-heading, but the target has no heading with that anchor
```

两条报错都带着页面名和具体目标。只验第一条不够：锚点那条走的是另一个分支（`hasAnchor`），
枚举修好之后它也可能因为别的原因仍然够不到子目录页面。

### 十一行测试代码

`internal/arch` 的测试行从 9959 涨到 9970，比率 711.36 → 712.14，归档总数 84667 → 84678，全部来自
`go run ./scripts/count.go -table`。包行与合计行一起动，因为
`TestArchitectureReviewSizeTableTotalsAreSummed` 要求十三行相加等于合计。

### 一层目录也是一句没人验证的假设

上一轮的教训是「守卫的射程就是它 ReadFile 的那几个文件名」，这一轮更窄：射程没问题，是**枚举方式**
只覆盖了一层。`os.ReadDir`、`filepath.Glob("docs/*.md")`、`ls docs/*.md` 都只读一层，而且都不会报
「我少看了一层」——它们照常返回、照常让检查变绿。

判据：凡是「扫一遍某目录下的文件」的守卫，先回答两件事——这棵树有没有子目录；如果有，递归还是在
注释里写清为什么只该看一层。答不上来就先跑一次 `find <dir> -name '<pattern>'` 和枚举数量对一下，两个
数字不相等就说明有盲区。这次是 11 对 10。

## 白名单里没列的名字，改名就等于删除,2026-12-01

`TestJustfileConfigFilesExist` 守的是 justfile 里提到的根配置文件名：`Dockerfile`、`.golangci.yml`、
`.cz.toml` 这些。它原来这样匹配：

```go
var justRootConfig = regexp.MustCompile(
	`(?:^|[^\w.])(Dockerfile|\.golangci\.yml|\.rumdl\.toml|\.cz\.toml|\.pre-commit-config\.yaml|` +
		`\.gitattributes|\.editorconfig|go\.mod)(?:[^\w]|$)`)
```

正则里把八个名字逐个列了出来。这正是它看不见问题的原因。

### 先做三次注入，全部是绿的

把 justfile 里的 `.golangci.yml` 改成 `.golangci-moved.yml`：

```text
ok  	github.com/pplmx/orbix/internal/arch	0.008s
```

把 `.cz.toml` 改成 `.cz-moved.toml`：还是绿的。把 `Dockerfile` 改成 `Containerfile`：还是绿的。
守卫没报错，也没有迹象表明它少看了一条。

原因是改名把引用挪出了列举集合。正则在文件里找不到 `.cz-moved.toml`，于是它**不匹配任何东西**——
而「不匹配」和「justfile 没提过这个文件」在检查看来完全一样。所以引用不是变成坏的，是变成不可见的。

### 下限挡不住，因为它差一

这个测试原本还有一条计数下限：

```go
if seen < 3 {
	t.Fatalf("found %d root configuration files named in the justfile, too few to be the real text", seen)
}
```

`seen` 是**出现次数**，不是名字数：`Dockerfile` 一次、`.golangci.yml` 两次、`.cz.toml` 一次，共 4。
改掉 `.cz.toml` 之后是 3——正好落在下限上，`< 3` 不成立。差一次，下限看不见。

这条是实测出来的，不是推的。临时加一个探针把匹配逐条打印：

```text
match: "Dockerfile"
match: ".golangci.yml"
match: ".golangci.yml"
match: ".cz.toml"
seen=4
```

注入 `.cz-moved.toml` 之后：

```text
match: "Dockerfile"
match: ".golangci.yml"
match: ".golangci.yml"
seen=3
```

4 降到 3，下限是 3。一处引用消失，守卫一个字都没说。

### 两个改动，一个原因

两个洞的根是同一个：**检查的对象写死成了它已经知道的名字**。所以两个都得改。

正则改成认形状，不再认名单：

```go
var justRootConfig = regexp.MustCompile(
	`(?:^|[^\w./-])(Dockerfile|go\.mod|go\.sum|` +
		`\.[A-Za-z][A-Za-z0-9_-]*(\.[A-Za-z0-9_-]+)*\.(?:yml|yaml|toml|ini|cfg|conf|json|mod|sum))` +
		`(?:[^\w]|$)`)
```

点号开头的名字加一个配置扩展名，或者那两个没有扩展名的。改名的引用现在仍然被读到，然后被报「文件不
存在」——这才是它该有的样子。

下限改成记名字而不是记次数：

```go
names := map[string]bool{}
// …names[m[1]] = true…
if len(names) < 3 {
	t.Fatalf("found %d distinct root configuration files named in the justfile (%v), too few "+
		"to be the real text; update this pattern or restore the mentions", len(names),
		slices.Sorted(maps.Keys(names)))
}
```

改名去掉一个名字，`len(names)` 就少一个，与出现次数无关。

放宽之前先量了一遍会不会误伤：新正则在这份 justfile 上仍然是 4 次匹配、3 个名字，与旧的完全一致。
没有多出候选，所以改动不会凭空制造红色。

### 三个方向

改名：`.cz-moved.toml` 现在这样报：

```text
justscripts_test.go:79: the justfile names .cz-moved.toml, which is not in the tree;
whatever the sentence says about it now points at nothing
```

文件真的不在：把 `.cz.toml` 临时移走，同一行报 `.cz.toml`。同一个断言的另一条路。

正则失效：把扩展名那一串改成不匹配任何东西，下限报：

```text
justscripts_test.go:86: found 1 distinct root configuration files named in the justfile
([Dockerfile]), too few to be the real text; update this pattern or restore the mentions
```

括号里是它实际看到的名字。这条很重要——守卫失效时要说得出自己看见了什么，否则读的人只能猜是文件
变了还是正则坏了。

### 十四行测试代码

`internal/arch` 的测试行从 9970 涨到 9984，比率 712.14 → 713.14，归档总数 84678 → 84692，全部来自
`go run ./scripts/count.go -table`。包行与合计行一起动。

### 列举出来的名单是一条会过期的知识

判别式：**一个守卫的正则里如果写着一串文件名，它就只能检查它已经知道的那几个**。改名把引用挪出去，
正则不匹配，检查读到的是「没有这件事」。这类正则必须改成认形状——扩展名、命名约定、位置——或者
在注释里写明为什么这个名单是封闭的、改名一定会同时改守卫。

计数下限也一样：**数出现次数挡不住「少一处」**，因为阈值下面还有余量。要么数去重后的名字，要么把
下限写成恰好等于实测值。这次的余量是 4 对 3，一次改名正好填平。

## 排除名单写成了另一种形状，于是它只是注释,2026-12-01

`TestCleanRecipeCoversEveryIgnoredArtifact` 守的是「`.gitignore` 列出的产物，`just clean` 都得清掉」。
它两边读：一边解析 `.gitignore`，一边解析 clean recipe，逐条比对。

它有一份「不归 clean 管」的豁免名单，用来排除编辑器和模型的条目：

```go
excluded := []string{"*.gguf", "models/", ".DS_Store", ".idea/", "*.swp"}
```

其中 `models/` 和 `.idea/` 带了尾斜杠。而读取 `.gitignore` 的那一侧，每个条目都先做了规范化：

```go
entry := strings.TrimSuffix(strings.TrimPrefix(trimmed, "/"), "/")
```

`/models/` 变成 `models`，`.idea/` 变成 `.idea`。拿去和 `models/` 比，永远不相等。这两条豁免从
写下的那天起就没有生效过一行。

### 先证明它真的匹配不上

临时加个探针，把「原始条目、规范化结果、是否命中豁免名单」三项一起打出来：

```text
raw="/models/" entry="models" matches excluded=false
raw=".idea/"  entry=".idea"  matches excluded=false
raw="*.gguf"  entry="*.gguf" matches excluded=true
```

前两条是豁免名，后一条是通配名。带斜杠的两条永远是 `false`——不是这次没命中，是结构上不可能命中。

### 为什么此前一直是绿的

因为还有第二道闸：区段判断。`.gitignore` 里 `/models/` 落在 `# Local model files` 这一段下，
`.idea/` 落在 `# Editor and OS noise` 下，而解析器遇到这两类标题就把整段标成「不计」。所以豁免名单
没生效也不出事——区段先把它们挡掉了。

两个机制各自都能挡住同一件事，其中一个是死的，绿色的测试不会告诉你。

### 抽掉第一道闸，缺陷立刻现身

把 `# Local model files; models are downloaded, never committed.` 这一行注释删掉：

```text
cleanrecipe_test.go:53: `just clean` does not remove models, which .gitignore lists as an artifact:
the file is ignored by git and left on disk, so the repository silently accumulates it
```

`models` 被当成「该被 clean 掉的产物」。而这正是守卫自己的注释写明**不**归 clean 管的东西——删掉
贡献者的模型目录不是 clean 的职责。

区段标题是文档措辞，任何人重排 `.gitignore` 都可能动它。豁免名单本该是不依赖措辞的那层保险，
结果它是个摆设。

### 修法：两边的形状要对齐

```go
// The names carry no trailing slash: entry has already had its slash trimmed above, so an
// entry written as "models/" could never match and the exclusion would be a comment rather
// than a rule.
excluded := []string{"*.gguf", "models", ".DS_Store", ".idea", "*.swp"}
```

比对发生在规范化之后，那么名单也必须写成规范化之后的形状。

### 两个方向

修完之后重新验，两个方向都要成立：

- 去掉 `# Local model files` 和 `# Editor and OS noise` 两个区段标题 → 不再误报。说明豁免真的接住了。
- 删掉 recipe 里 `find . -name 'coverage.*' -type f -delete` 这一行 → 仍然报红：

```text
cleanrecipe_test.go:53: `just clean` does not remove coverage.*, which .gitignore lists as an artifact
```

只验第一个方向是不够的：豁免生效可能是「它把什么都豁免了」，那这条守卫就等于关掉了。第二个方向证明
真正的产物漏清时它照旧会喊。

### 五行测试代码

`internal/arch` 的测试行从 9984 涨到 9989，比率 713.14 → 713.50，归档总数 84692 → 84697，全部来自
`go run ./scripts/count.go -table`。

### 规范化之后再做比较，名单就得跟着规范化

判别式：**只要比较前有一侧被规范化，「豁免 / 白名单 / 映射键」都必须写成规范化之后的形状**。否则
它匹配不到任何东西，而且不报错——名单本身不会因为「一条都没命中」而失败。

这类缺陷特别难看出来，因为豁免集合通常还有别的路径能挡住同一件事（这里是区段标题）。两条路都通向
正确结果时，测试是绿的，谁也不会去问其中一条是不是死的。**要问的不是「结果对吗」，是「这条规则
本身有没有被走到」**——把另一条路堵掉再验一次，就知道它是不是真在承重。

## 一遍没有产出的一轮，以及它排除了什么,2026-12-02

这一轮沿前四轮的线索（「某个环节在什么都不发生的状态下失效」）把剩下的地方查了一遍，
**没有找到需要改的缺陷**。记录是因为下一个读这份档案的人不必再试同样几条。

### 查过并确认没问题的

- **五个 Python 脚本的静默跳过。** `fixture_xcheck.py` 有一处 `except Exception: continue`（读
  metadata 字段），实测按当前 fixture 18 个键**没有一个会抛**；而且该脚本已经有「空比较退出 2」
  的保护。`quant_xcheck.py` 的 `continue` 在 `differ += 1` 之后，不吞。其余三个脚本零 `continue`。
- **`nolint` 指令。** 全仓 0 处。
- **`.pre-commit-config.yaml` 的排除项。** 三条都指向 jinja 资产或 `.md`；注释里写明 `.md` 的
  whitespace 由 rumdl 接管，实测把尾部空格写进 `docs/troubleshooting.md`，rumdl 报 MD009。
- **`usage.completion_tokens` 与 `logprobs.tokens` 在 stop 截断下不等。** 实测 12 对 6，一次误判为
  缺陷。读代码与测试后确认这是**有意**的：`completion_tokens` 数的是模型生成的全部 token
  （`server.go` 里 `generated` 的注释写明「discarded candidates included」），OpenAI 的定义也是
  这样；`logprobs.tokens` 只描述到达调用方的那部分。两条性质各有测试
  （`TestUsageIsIdenticalOnBothPaths`、`logprobs` 并行数组那一段）。
- **`--prefix-cache` 的并发正确性。** 三个并发相同 prompt 各返回逐字相同的文本；复用计数在块
  对齐的 prompt 上是 32，在 5-token prompt 上是 0（后者填不满一个 16 位置的块，正确）。
- **`n` 的上限边界。** `n=8` 通过、`n=9` 返回 400 且消息带两个数。
- **服务器在畸形输入下的消息。** 坏魔数、空文件、截断文件、415、400、`max_tokens: 0` 都正确。

### 判据

**「没找到」和「没查」在记录上必须能区分。** 这一轮能写出上面这份清单，是因为每一条都有实际
执行的命令和它的输出；写不出来的那一条，就是还没查的那一条。这与 AGENTS.md 那句
「没观测到的判断在句首标 `[INFERENCE]`」是同一件事的另一种说法。

## 第二轮无产出的排查：核对文档里的可复现声明，2026-12-02

上一份无产出记录查的是「静默失效」这条线。这一轮换了个方向：**文档里那些承诺「跑这条命令就能
看到这个数」的段落，真的能跑出那个数吗**。结论是没有一处需要改，但核对的成本与结果值得记下来。

### 核过的，以及每条用的命令

- **`docs/models.md` 关于 `mistral` 架构串退休的说法。** 文档称 gguf-py 的 `constants.py`
  里已经没有 `mistral`，只有 `mistral3` 与 `mistral4`，而 `mistral-large4` 只在 llama.cpp
  仓库里、0.19.0 的 `gguf` 包里还没有。实测：

  ```text
  uv run --with gguf python3 -c "import gguf.constants as c; s=str(c.MODEL_ARCH_NAMES); print('mistral' in s, 'mistral3' in s, 'mistral4' in s, 'mistral-large4' in s)"
  → False True True False
  ```

  三个判断全对。这条声明之所以值得核，是因为它**依赖上游包的内容**，而那个包会随版本变。

- **`docs/models.md` 关于 Gemma 3 每六层一个全局层的说法。** `GEMMA3_MODEL` 指向
  `gemma-3-270m-it-Q8_0` 时 `TestGemma3PredictsEnglishPastTheWindowBetterThanTheWrongPattern`
  与 `TestGemma3MatchesReferenceLogprobs` 都通过（55.45s 与 4.08s），即 period-6 读数确实与
  llama.cpp 一致，全 local 读数不一致。

- **`docs/performance.md` 的 prefill 快照。** 文档给了完整命令与表格，实测（`-benchtime=100x`、
  128 核、负载 2.31）：

  | prompt | 文档三次         | 本次单次 |
  | ------ | ---------------- | -------- |
  | 32     | 5.61, 5.47, 5.21 | 5.853    |
  | 64     | 4.40, 4.36, 4.41 | 4.423    |
  | 128    | 4.24, 3.96, 3.91 | 3.942    |
  | 256    | 3.51, 3.55, 3.56 | 3.459    |
  | 512    | 3.34, 3.31, 3.28 | 3.301    |

  除 32 外全部落在文档区间内；32 偏高是因为 `-benchtime=100x` 的样本比文档的 3s 少，
  这正是文档开头那句「快照不是阈值」要防的误读。

- **`docs/cli.md` 的命令与标志清单。** 八个命令（`run`/`bench`/`chat`/`serve`/`healthcheck`/
  `model`/`version`/`help`）全部响应 `-h`；`bench` 的 12 个标志与表格一致；`run` 的位置参数
  形式（`orbix run --model X "prompt"`）与文档逐字相同——注意 `--prompt` 是 `bench` 的标志，
  `run` 没有，我第一次按 `--prompt` 调用时拿到了 `flag provided but not defined`，那是我读错，
  不是文档错。

- **`chat` 的会话内命令。** `/stats`、`/history`、`/clear`、`/help`、`/exit` 逐个跑过，输出带
  具体数字（`2047 of 2048 blocks free`、`4 generated this session`），不是占位文本。

- **`just mutate`。** `docs/troubleshooting.md` 说它自动化了「翻转布尔返回」这一半。
  在 `internal/tokenize/pre.go` 上跑出 `0 of 14 survived`，工作正常。

- **导出符号的测试覆盖。** 写了个临时 AST 脚本列出 119 个导出符号，其中**只有 1 个**没有在
  任何测试文件里被点名：`tokenize.FIMMarkerNames`。它不是缺口——`server.go:1202` 用它构造
  FIM 拒绝消息，而 `server_test.go:4211` 逐条断言了四种标记集。

### 这一轮的判据

上一份记录说「『没找到』和『没查』必须能区分，唯一的区分方式是一条命令和它的输出」。这轮进一步：
**核对文档声明时，标准是文档自己给出的复现命令，不是我另想一个。** 文档说「跑这条能看到这个数」，
那就跑那条；跑出来对不上时先怀疑自己的条件（benchtime、checkpoint、负载），因为文档开头已经
写明快照会随条件移动。这轮唯一一次「对不上」正是这么排除的。

## 第三轮核对：运行时行为，2026-12-02

前两份无产出记录核的是「静默失效」和「文档声明的可复现性」。这一轮对着跑起来的服务器做，
主题是**运维时真正会遇到的几个时刻**。全部按设计工作，没有一处要改。

### 关停：grace 的两端都验了

`--shutdown-grace` 默认 5 秒，而上一轮实测一个 8002 token 的 prefill 要 104 秒，所以「关停时
正在跑的长请求会怎样」值得实际看一眼，而不是相信注释。

| 场景                                                      | 结果                                                                                               |
| --------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| 默认 5 秒 grace，4000 词 prefill 进行中发 SIGTERM         | 8.2 秒后客户端收到 **503**，body 是 `the request was abandoned before it finished`，服务器随后退出 |
| `--shutdown-grace 200s`，2000 词 prefill 进行中发 SIGTERM | 24.2 秒后收到 **200 和完整响应**，服务器随后退出                                                   |

8.2 秒 ≈ 5 秒 grace + 2 秒 settle 加开销，与 `shutdownSettle` 的注释一致。两端都对：短的给出
可处理的错误码而不是空回复，长的真的让请求跑完。启动横幅把生效值打出来
（`shutdown: 5s grace for in-flight responses, then they are cut`），不必等到信号才知道。

重跑一次（2026-12-03，负载 11.75，同样的 5 秒 grace 与 4000 词场景）得 **7.99 秒**，第 13 轮是
8.2 秒，两次差 2.6%。与 `docs/performance.md` 里那些随负载减半的吞吐数字不同，**这一个应该稳定**：
它的主体是两个常量（5 秒 grace + 2 秒 settle），不是一段计算。所以重跑在这里的作用不是「更新数字」，
而是确认「这个数字属于哪一类」——它落在结构允许的 7 秒附近，而性能数字不在任何结构允许的区间里。

### KV 池不够大时的表现

用 `--blocks 8 --block-size 16`（共 128 位置）起一个窗口 32768 的模型，横幅先警告：

```text
warning: the pool holds 128 positions but one request needs up to 32768, so requests longer
than 128 are refused with 400 (they can never fit, so retrying does not help); raise --blocks
or --block-size
```

实测与该警告逐字一致，而且边界精确：127 token 通过（128 位置够），128 token 需要 9 块、池只有
8 块，被拒。拒绝消息给出四个数并指三条出路——需要 13 块 / 206 位置 / 池 8 块 / 128 位置，
然后是「缩短 prompt、降低 max_tokens 或 n、或用更大的 --blocks」。

池够大时（`--blocks 4096`）警告换成另一句：预留 1.5 GiB，Linux 按需提交页所以常驻内存会低。
1.5 GiB 用独立算术复算过——`4096 × 16 × 128 × 4 × 2 × 24 = 1.50 GiB`。

### 其余核对项

- **两处文档数字**：`docs/usage.md` 说 Qwen2.5-0.5B 的 64 token 回复要 3.41 s，实测 3.52 s
  （差 3.2%，快照正常波动）；`docs/engineering-notes.md:95` 说 xcheck-quant 对照 14750 个值，
  跑出来正是 `14 formats, 14 agree, 0 differ, 14750 values`。后者本身就是「数字必须来自命令输出」
  那条教训的案例，现在数字得到了验证。
- **八路并发 128 token 流**：23.5 秒全部完成，每路 130 个 chunk。`docs/usage.md` 记录的是
  Llama 3.2 1B 上 30 秒被切断、每路 3.4 tok/s——**模型不同，条件不可比**，不是矛盾。
- **量化解码器的数值边界**：最大 f16 scale × 最负 int8 得 -8.38e6，不溢出；次正规 scale、
  零 scale 都不产生 NaN/Inf。

### 这一轮的方法教训

**两次「看起来是缺陷」都是我的测量条件没对齐**（上一轮记过一次，这轮又踩）。一次是把总耗时
和文档的 ms/token 混着比；一次是把 Qwen2.5 上测的并发吞吐和文档里 Llama 3.2 的数字混着比。
判据：**写结论前先念一遍两边各自的模型、长度、并发度、单位**，四样有一样不同就不能相减。

## 第四轮核对：调用者覆盖与性能声明，2026-12-02

上一轮发现 `checkFinite` 有两个调用点而只有一个被测试，所以这轮从「多调用者、少覆盖」这条线
继续。没有找到同类缺口，但过程中有两次判「没测试」判错，值得记下来。

### 查过并确认没问题的

- **`run` 的窗口裁剪提示。** `--ctx 32 --max-tokens 200` 实测拆成两份通知：生成前的
  `--max-tokens 200 exceeded the 26 positions left, so at most 26 tokens will be generated`
  （stderr），和 `--stats` 之后的 `the 32-token window is full, so the 200-token budget was cut
  to 26`。`--stats` 报 `prompt: 6 / gen: 26`，6 + 26 正好等于 32，没有多给一个。
  `TestRunWarnsBeforeCuttingABudgetToTheWindow` 断言了三个数字（500 / 26 / "at most"），
  并且有一条反例断言提示里不能出现 `"was cut to"`——生成尚未开始，说「被切断」是假的。
- **`DecodeStep` 失败臂的「不可达」声明**（`engine.go:839` 那段注释）。它说这个分支的每个参数
  都来自引擎自己的状态，客户端送不出能触发它的请求。查过 `engine.go:790`：窗口检查在 token
  离开引擎**之前**执行并结束序列，所以 cache 不会满；采样器的 token 来自该 cache 自己的 logits，
  不会越界。声明成立。
- **`poolAwareErr` 的两个调用点**：两条分支都有测试（`TestPoolExhaustionReachesTheCallerAsTheSentinelsShape`
  与 `TestNonPoolErrorsPassThroughUnwrapped`），上一轮的同类问题在这里不存在。
- **文档提到的 benchmark 全部存在。** `docs/*.md` 里提到 5 个（`BenchmarkDecode`、
  `BenchmarkPrefillBatched`、`BenchmarkPrefillByLength`、`BenchmarkPrefillSequential`、
  `BenchmarkRunnerCrossover`），代码里有 16 个，前者是后者的子集。反方向有 11 个只在代码里，
  这不是问题——文档不必列全。

### 两次判错，都源于断言写法和我的搜索模式不一致

1. `grep -rn "exceeded the .* positions left" --include=*_test.go` 返回空，我据此判断这条提示
   没有测试。实际测试断言的是 `"500"`、`"26"`、`"at most"` 三个片段——**这恰好是 AGENTS.md
   要求的写法**（断言消息里的数据而不是模板文字），而我的搜索模式找的是模板文字。
2. 同样地，`--ctx` 那条提示我按整句搜，测试按数字搜。

判据：**判「没有测试」不能只 grep 消息文本**。要么搜被测函数名，要么先把实现删掉看测试是否变红
——这轮两次都用后者确认了，两次都证明我前一个结论是错的。删掉再跑比搜文本可靠，因为它不依赖
我猜中测试作者的措辞。

## 「两个数必须可区分」背后的十个案例，2026-12-02

AGENTS.md 的测试一节有一条判据：断言错误消息里的两个数时必须能被区分，判法是「把这个数挪到
另一个槽，测试会红吗」。判据留在那里，案例（十条，全部经变异证实）记在这里。

**十条里没有一条是「忘了写数字」。** 每一条都检查了数字，问题全在用例让两个数字取值相同，于是
哪个槽印哪个数都读得一样。这一条比「记得断言数字」难得多，因为写的时候看不出来。

| 测试                                                     | 缺陷                                                                  | 注入后为何仍绿                    |
| -------------------------------------------------------- | --------------------------------------------------------------------- | --------------------------------- |
| `TestForwardRefusesOutOfRangeArguments`                  | 循环写成 `[]string{Itoa(VocabSize), Itoa(VocabSize)}`，同一个数查两遍 | 把 size 槽印成 token，文本不变    |
| `TestBestOfIsValidated`                                  | 用例是 `best_of: 2, n: 2`，两数相等                                   | 两个槽都印 best_of                |
| `TestNewKVCacheRejectsAnUnaddressableOrUnavailableSize`  | 只查 `"too large to address"`，两个因子从不验证                       | kvDim 槽印成 nCtx                 |
| `TestNewBlockPoolRejectsUntenableSizes`                  | 只查短语，三个数字（块/位置/宽度）无一断言                            | 第三个槽印成 block                |
| `TestDecodeStepRejectsBadInput`                          | 只查 `"tokens but"`                                                   | len(caches) 槽印成 n              |
| `TestToJSONIndentIsBounded`                              | 只查 `"1024"`，那是被印两次的上限，被拒的值从不检查                   | n 槽印成 maxJSONIndent            |
| `TestBenchRefusesAPromptPastTheContext`                  | prompt 恰好 128 token，context 也是 128                               | len(promptIDs) +1                 |
| `TestRunRefusesContextAndPromptThatDoNotFit`             | 同上，只查模板文字                                                    | 同上                              |
| `TestPoolExhaustionIsRecognisableWithoutTheCachePackage` | 池配成 4 块 × 4 位置，两个数相等                                      | p.block 槽印成 p.total            |
| `TestContiguousSpansRejectsOutOfRange`                   | 表驱动 `wantErr bool`，六个检查的消息一次都不看                       | 边界 `len(c.k)` 改成 `len(c.k)+1` |

修法一律是**断言整句**（`want := fmt.Sprintf("token %d outside the vocabulary (%d)", ...)`），
或者换一个让两数不同的输入。整句断言同时锁住了数字和它的槽位，这是它比「查两个子串」强的地方。

最后一条（`wantErr bool`）当时只被审计出来，修复留到 2026-12-03 才做：表里换成 `wantMsg` 字段，
八个用例各自写出期望的那一句。判它确实有缺口的注入是**只交换消息里的两个参数**
（`kv head %d outside the cache (%d)` 的两个实参对调）——控制流不变、仍然报错、仍然退出非零，
`wantErr bool` 全绿，`wantMsg` 报
`spans(0, -1, 1) = "llama: kv head 2 outside the cache (-1)", want it to contain "kv head -1 outside the cache (2)"`。

用 `if layer >= len(c.k)` 那种改法去注入反而会红——但红在**后面某个检查的 panic**，不是断言。
这就是 `wantErr bool` 的迷惑之处：它能被 panic 和「另一种错误也算错」两种无关原因救下，
所以「注入后变红」不足以证明它有判别力，还得看红在哪一行。

### 判据补充：grep 消息文本不能证明有测试

同一天判错两次。看 `run.go` 的一条提示，`grep -rn "exceeded the .* positions left" --include=*_test.go`
返回空，据此写下「没有测试」。实际测试存在，断言的是 `{"500", "26", "at most"}`——**恰好是本仓
要求的写法**（断言消息里的数据，不断言模板文字）。两条互补的规则在这里撞上了：一条让测试别抄整句，
另一条让我用整句去搜。

可靠判法是**删掉实现再跑**：不依赖是否猜中测试作者的措辞。这轮两次都用它纠正了前一个结论。

## 第五轮核对：比值与内存，2026-12-03

上一轮算错了一个加速比（先 4.07x、后改 3.78x），原因是基线用了最小值而不是中位数。这一轮专查
「靠除法得出的数字」，以及一张内存表。全部对得上。

### 比值类：`docs/configuration.md` 的扩张比

那段论证「不能用 `32 / bits_per_weight` 从文件大小推出内存」，给了四个预测值与四个观测值。
从表里的文件大小与参数数重算 `32 / (size * 8 * 2^20 / parameters)`：

| checkpoint          | bits/weight | 预测 | 观测 | 低估  |
| ------------------- | ----------- | ---- | ---- | ----- |
| stories15M Q4_0     | 6.19        | 5.17 | 7.6  | 32.0% |
| Llama 3.2 1B Q2_K   | 3.74        | 8.55 | 9.8  | 12.7% |
| TinyLlama 1.1B Q2_K | 3.52        | 9.10 | 9.5  | 4.2%  |
| Qwen2.5-0.5B Q8_0   | 10.94       | 2.93 | 4.6  | 36.4% |

文档写的是 5.2x / 8.6x / 9.1x / 2.9x 与 32% / 13% / 4% / 36%，逐项吻合。表格最后一列也自洽：
`resident / file` 算出来是 7.56 / 9.81 / 9.55 / 4.56，对应表里的 7.6 / 9.8 / 9.5 / 4.6。

这段本身还记着一件相关的事：更早的版本给的「7.1x, 12.3x, 3.8x」**三个数都复算不出来**。所以
它能扛住复核不是偶然——那一版是被替换掉的，不是被修修补补的。

### 内存类：stories15M 的峰值 RSS

`docs/configuration.md` 说该行峰值 RSS 136 MiB，并记过 2026-11-29 重测为 134/137/138 MiB。
用 `/proc/<pid>/status` 的 `VmHWM` 采样（每 20 ms 读一次，进程退出前取最后值）：

- `--max-tokens 1`：**137 / 138 / 139 MiB**（三次）
- `--max-tokens 200`：**142 MiB**

前者落在文档记的区间内；两者相差 5 MiB，与文档「差别被 5 MiB 封顶」的说法一致，原因它也写了：
该 checkpoint 窗口 128 位置，200 的预算被裁到 126，所以 KV 的增长由窗口而不是预算决定。

### 方法上的补充

**比值比它两边的任一绝对值都难验证。** 上一轮的教训是「先取中位数再相除」，这一轮补一条：
**除数越接近噪声底，比值越不稳。** workers 曲线里 `--workers 1` 的五次跨 17%，而 8 与 16 只跨
1.4% 与 4.2%——低 worker 的每一 token 耗时里固定开销占比高，样本间更容易被别的进程挤占。所以商
的不确定性主要来自分母。分母不稳时，绝对值的比较反而更可信：这一轮的内存表就是绝对值的比较，
三次跨 2 MiB。

（4 workers 的跨度是 14.0%，也偏高。低 worker 侧不只分母一个点不稳，整段都稳不下来，这更加说明
比值在这张表上不该报到两位小数。）

## 第六轮核对：守卫的覆盖面，2026-12-03

上一轮发现文档里的 bash 块没人检查。这一轮先量了每份文档被多少守卫引用，再逐份看最少的那些。

### 分布

```text
docs/models.md                  18 guards
docs/usage.md                   14
docs/cli.md                     13
docs/architecture-review.md     12
docs/configuration.md            9
README.md                        9
docs/engineering-notes.md        8
docs/performance.md              5
CONTRIBUTING.md                  3
docs/architecture.md             2
docs/troubleshooting.md          0
```

**先记一个方法错误**：这一轮开始我用 `grep -rhoE '"(docs/[a-z-]+\.md)"'` 统计，得出 `usage.md`
零守卫，据此准备「补上最大的缺口」。实际它有 14 处——我的模式只匹配带引号的整串路径，而守卫多用
`filepath.Join("..", "..", "docs", "usage.md")`。**「搜不到」和「不存在」是两件事**，这是本会话
第四次栽在这上面，每次的搜索模式都不一样。

### 逐份看过，没有可补的机械缺口

- **`docs/architecture.md`（2 处）**：`TestArchitectureDocAgreesWithTheLayerTable` 不只比顺序，
  还带防蔓延下限（读到少于 9 个包就报错）和单向缺口检查（`layer` 表里的包要么在表里、要么在
  「off that path」那段里）。表里 8 行的 `doc.go` 链接全部存在；`otel`、`gguftest`、`arch`
  三个被那段明确点名，与检查一致。文档说 `internal/arch`「holds no code」也属实——它只有
  14 行 `doc.go`，其余全是测试。
- **`docs/troubleshooting.md`（0 处）**：内容分两类，都轮不到守卫。下载那节讲的是 `dl`
  （仓库外的工具），清理那节讲的是 `pkill -f` 会匹配到自己（这轮又实测了一次：真的会杀掉
  执行它的 shell），而「CI 红了本地全绿」与「bound 其实是机器的测量」两节是判断，不是事实。
  它们各自给出了可执行的复现命令，且都进了 bash 块语法守卫的覆盖范围。
- **两条 general shape 的落地情况**：文档说「数字随机器变时断言状态而非数量」，
  `TestTCPResetStopsGeneration` 确实断言 `FinishCancel` 而非 token 数，并且加了前置断言
  （`beforeStats.Active == 0` 就 `t.Fatal`，说明这次运行什么也没测到）。全仓 `budget/4`
  那类阈值断言已经不存在；唯一的时长断言在 `otel_test.go:746`，检查的是「负值」这个状态。

### 这一轮的结论

**文档守卫的覆盖分布是不均匀的，但低覆盖的那几份恰好没有可机械判定的内容。** 数量少不等于
缺口大——上一轮 bash 块的缺口是因为那类内容天然可判（语法），这一轮看的两份不是。

## 第七轮核对：一致性守卫与不变量守卫，2026-12-03

这轮原本要找「还能写什么守卫」，先做的事是**清点已有什么**——上一轮凭记忆新写了一条与
`TestDocsCiteRealTestNames` 重复的守卫，那种错误要先堵住。

### 四对看着像重复、实测不是

| 我的新守卫                                | 已有的                                               | 关系                                                                             |
| ----------------------------------------- | ---------------------------------------------------- | -------------------------------------------------------------------------------- |
| `TestDockerfileAgreesWithTheServerItRuns` | `TestDockerfileKeepsTheFourPropertiesUsageDocStates` | 不同四项（我守 EXPOSE/HEALTHCHECK/USER，它守 .dockerignore/-buildvcs/CA bundle） |
| 同上                                      | `TestReadmeContainerFactsMatchTheImageTheyDescribe`  | **部分重叠，但方向不同**，见下                                                   |
| `TestDocFileLineCitationsResolve`         | `TestDocumentedLineReferencesStillPointAtTheirFile`  | 不同写法（我守 `file.go:NNN`，它守 `` `file.go` 第 N 行 ``）                     |
| `TestDocShellBlocksParse`                 | 无                                                   | 独有                                                                             |

### 重叠的那一对，实测出了这条判据

两个守卫都会在 `ARG UID` 变错时变红，看着是冗余。区别要注入才看得出来：

- 把 `Dockerfile` 的 `ARG UID=65534` 改成 `ARG UID=0`，并把 README 里的 `uid 65534` 一起改成
  `uid 0`——**两处一致地错**。
- `TestReadmeContainerFactsMatchTheImageTheyDescribe` **全绿**：它比的是两个数是否相同。
- `TestDockerfileAgreesWithTheServerItRuns` 报 `USER resolves to uid 0, which is root`。

所以守卫分两种，写之前要定下来是哪一种：

- **一致性守卫**守「两处写着同一个数」。它挡不住「一致地错」，而那正是改了设计、两边一起改的时候。
- **不变量守卫**守「这个数不能是那个值」。它不看别处怎么写。

两条都值得有，但不能拿一致性守卫顶替不变量守卫。这条判据已写进 AGENTS.md。

### 这轮的产出

除上面那条判据外没有新代码。查过一遍 54 个守卫的职责后，没找到既没人守、又能机械判定的东西——
这本身就是个结论：**守卫的存量已经比较密了，再加要把标准提高。**

## 第八轮核对：文档里的命令，以及两次量错，2026-12-03

上一轮结尾说「继续加守卫的边际收益在下降，改用文档自己给的命令核对更可能有产出」。这轮照做，
**没有找到需要改的缺陷**，但过程中两次把自己的测量当成文档的错误，两次都值得记。

### 核过并确认无误的

- **`troubleshooting.md` 里几个具体数字**：`--addr 127.0.0.1:193$w` 在 `w=128` 时确实拼出 `193128`
  （文档用它说明为什么要用 `$((19000 + w))`）；`SCOPE=pkg just mutate internal/llama/prefix.go
  internal/llama` 那条例子里的 `0 of 6 survived` 对得上——`grep -cE '^\s*return (true|false)$'
  internal/llama/prefix.go` 正是 6。
- **文档举的三个「零生产调用」解释**：`gguf.OpenCount` 存在且首行注释写明 for tests；
  `f16.FromFloat32` 的调用方确实是 `internal/quant/dequant_test.go` 的 `encodeF16`（不是 f16 包内）；
  `kernel.MatVec`/`Dot` 的串行参照身份在 `ops.go` 注释里。名字与事实都对。
- **`chunkLen` 的不可达声明**：`s == ""` 确实从 `preSplit` 走不到，因为唯一调用点传的是 `s[i:]`
  且 `i < len(text)`。注释同时写了保留理由，符合 AGENTS.md 对「已记录的取舍」的要求。
- **`just coverage` 的 7 个 0% 函数**：2 个是 `main`（`cmd/orbix`、`scripts/genfixture`），5 个是
  `scripts/count.go` 的辅助函数，而 `ls scripts/*_test.go` 报不存在——与 justfile 注释逐字相符。

### 量错一：用 `grep` 数 `t.Skip` 得到 83/35，文档写 76/34

差 7 处。第一反应是守卫失效了，因为文档说这个数有守卫
（`TestArchitectureReviewStatesTheSkipCounts`），而它当时是绿的。

实际是**我的测量和守卫的不是同一件事**：守卫先用 `stripGoComments` 剥掉注释再匹配
`\bt\.Skip(f|Now)?\(`，而裸 `grep` 把注释里提到 `t.Skip` 的行也数了进去。按守卫的方法重写一遍，
得到 76/34，与文档逐字一致。

判据：**数源码里的调用，不能直接用 `grep -c`**，注释里引用同一段代码是常事。这与 AGENTS.md 里
「判『没有测试』不要 grep 消息文本」是同一类错误的两面——一次是漏数，一次是多算。

### 量错二：以为 `docs/troubleshooting.md` 没有复算记录

`grep -c "复算" docs/*.md` 显示这份文档是 0，于是选它当本轮目标。读完全文才发现：它的每一节
都给了可执行的命令和实测值，只是**不写「复算」这两个字**——它写的是 "Measured 2026-12-03"、
"Reproducing it takes one command"，以及直接给出 `git clone --depth 1` 那样的块。

判据：**「有没有写明复算方式」不等于「有没有出现某个词」**。选目标之前先读一节，比先统计词频可靠。
这是同一个下午的第二次同型错误：第一次是模式太宽（注释被算进来），这次是模式太窄（换了个措辞就
统计不到）。

### 这轮的结论

七轮下来，「文档里的数字过期」这一类已经被守卫和人工核对覆盖得比较密。这轮唯一的新信息是
**我自己的两种搜索模式各错一次、方向相反**，它们都会产出看起来自洽的结论：

| 错误     | 表现                 | 后果                                   |
| -------- | -------------------- | -------------------------------------- |
| 模式太宽 | 把注释算进调用数     | 以为守卫失效，差点去"修"一条正确的守卫 |
| 模式太窄 | 只认「复算」这个措辞 | 以为某份文档没有可复现声明             |

两次都被"读一下那里实际写着什么"纠正。所以下一轮若继续这条路，先读要核对的那一节，再决定用什么
命令去数。

## 第九轮：一条「不可测」的注释，前提是假的，2026-12-03

上一轮结尾指向 `cmdServe` 的 40% 覆盖率。这一轮去看它的成因，发现**代码没问题，注释里的理由是错的**。

### 现场

`serve.go` 的信号 `select` 上方原本写着两段论证，说这一段无法测试：

1. `signal.Notify` 是进程级的，测试发 SIGTERM 会结束测试二进制；
2. 要让它可测就得把信号 channel 变成参数，「a change to the command for the sake of its test」。

同文件里 `cmdServe` 之外的所有函数都是 100%，所以 40% 确实全部来自这个函数的主体——前半段
（参数解析与拒绝）有测试，后半段（监听之后）没有。这个分布是真的，**错的只是为什么会这样**。

### 用一个最小程序验第 1 条

```go
sig := make(chan os.Signal, 1)
signal.Notify(sig, syscall.SIGTERM)
go func() { time.Sleep(200 * time.Millisecond); syscall.Kill(os.Getpid(), syscall.SIGTERM) }()
got := <-sig
fmt.Println("received", got)   // 进程仍然活着
```

输出 `received terminated` 之后进程照常打印下一行。原因：`Notify` 不只是订阅，它**同时安装 handler，
屏蔽该信号的默认动作**——默认动作（终止进程）才是会杀死测试二进制的东西。再在 `go test` 里跑一遍
同样的形状，测试照常 PASS。

第 2 条也不成立：测试不需要改签名，它自己发信号即可。`cmdServe` 内部的 `Notify` 与测试的先订阅
并行生效，信号会送到两个 channel。

### 于是补了端到端测试

`TestServeStopsOnASignalAndReturns`：用 `gguftest` 的 fixture 起 `cmdServe`（`--addr 127.0.0.1:0`），
等它加载完，向自己发 SIGTERM，断言返回 nil。它覆盖的是整条成功路径——打开模型、建引擎、绑定端口、
打印横幅、`Serve` 在 goroutine 里跑、信号到达、`drainAndStop` 返回。

判别力做了注入：把信号分支的返回改成 `errors.New("injected: shutdown reported as failure")`，
测试立刻红在那条断言上，报的是注入的字符串。改回即绿。

覆盖率：`cmdServe` 40.2% → 79.4%，`cmd/orbix` 88.8% → 92.0%。

### 剩下那 20% 是诚实的

`select` 的 `err` 分支仍然没有测试。它的论证我逐条核过，成立：`Serve` 提前返回只可能是 shutdown
（只有信号分支会在那之前做）或 listener 坏了，而 listener 在函数内创建、不离开函数，外部关不掉。
实测关掉 listener 得到的是 `use of closed network connection` 而不是 `ErrServerClosed`，所以那条路
会走到 `return err`，与 `nil` 返回不同。这一段留下不测，注释也改成了说明**它为什么仍然不值得测**，
而不是笼统地说「这一段测不了」。

### 判据

**「这个测不了」和「这个很难测」是两件事，而前者的理由必须能被一段最小程序证伪。** 这条注释存在了
很久，措辞具体（点名了 `signal.Notify` 的语义、给了一个带引号的替代方案），读起来像一个已经查过的
结论——但它引用的语义是错的。这与 AGENTS.md 里「否定上游的说法要读上游源码」同源：一条关于标准库
行为的断言，应当拿标准库去验，而不是拿印象去验。

第二个判据：**注释里的理由如果服务于「不做某事」，它的证据标准要更高**。一条说明「为什么要这样写」
的注释错了，读者会困惑；一条说明「为什么不能测」的注释错了，那段代码就永远没有测试，而且每次有人
想补都会被它劝退。这次的代价是 `cmdServe` 长期停在 40%。

## 第十轮核对：低覆盖函数的四处，全部不是缺口，2026-12-03

上一轮用两次注入在 `selectAttrField` 上找到一个真缺口，于是把同一手法套到其余低覆盖函数上。
**这一轮四处全部排除**，没有可改的。记录是因为下一个人不必再试同样四条，以及其中一条纠正了我自己的
一个错误猜测。

### 逐条结论

- **`otel.StartTrace`（覆盖率 55.6%，全仓最低）。** 未覆盖的是 `NewTraceID`/`NewSpanID` 失败时
  `noteDropped()` 的两条臂。注入「删掉错误处理」后整包仍绿——但这**不是缺口**，因为
  `Exporter.Record` 会先拒绝无效 id（`!s.TraceID.IsValid()` 就 return），零值 span 根本发不出去。
  `exporter.go` 的 `Dropped` 注释已经写明这一点、写明为什么没有测试、并给出替代验证
  （`TestDroppedSumsBothCounters` 直接抬计数，两个测试名都核实存在）。

  我一度以为注释里「crypto/rand.Read does not return an error, it aborts the process」是过度断言，
  因为标准库文档说默认 Reader「never return an error **on all but legacy Linux systems**」。读源码
  （`go doc -src crypto/rand.Read`）后确认注释是对的：默认 Reader 走 `drbg.Read(b)` 根本不产生
  error；万一有，`Read` 自己调 `fatal(...)` 再 `panic("unreachable")`，**永远不会把 error 交回调用方**。
  这个错误猜测值得记下来：文档里一句限定语看起来像是在推翻结论，实际指的是另一条路径。

- **`gguf.openReaderAt`（75%）。** 未覆盖的只剩 `Stat` 失败臂。`os.Open` 失败已有
  `TestTensorDataOpenError`；`Stat` 面对的是一个已经打开的描述符，测试对路径做任何事都影响不到它。
  与 `quant.OpenLoader` 那一处同型，上一轮已把结论写进注释。

- **`gguftest.Write`（75%）。** 两条未覆盖分支是辅助函数内部的 `t.Fatalf`，用来报告 fixture 无法
  写入。测试辅助函数的失败路径没有测试是正常的，写一条只会测到 `t.Fatalf` 自己。

- **`jsonNumberLiteral`（63.3%）。** 注释声称三个拒绝分支不可达，并说 `just mutate` 报告它们存活。
  复跑 `just mutate internal/chat/render.go internal/chat`：5 个候选位点、3 个存活，正是那三处
  （768、790、804 行）。**声明属实**，与文档一致。

### 这一轮的判据

**注入后全绿有两种解释，必须分清是哪一种**：「没人测」和「测了也没用」。`StartTrace` 那处属于后者——
错误处理删掉后行为不变，因为下游会把无效 span 丢掉。判据是**看下游对最坏结果做了什么**：下游若不
处理，删掉错误臂就是真缺口；下游若已经拦住，那两条臂就是防御性的，注释该说明这一点而不是补测试。

这与 AGENTS.md 里「剩下的低覆盖多半是防御性分支，不为它凑数」是同一条，但那次只说了「不要伪造内部
状态」，这次补上的是**怎么判断它是防御性的**——看它护住的值在下一层会不会被拦。

### 下一轮不该重复的

这四个函数在覆盖率清单上仍然会显示 55–75%，因为它们的分支结构不会变。**不要因为数字低再查一遍。**
清单里剩下的低覆盖项集中在 `llama` 的算子（`feedForward` 系列、`attention` 各版本），那些的未覆盖
部分大多是错误臂与形状退化分支，注入容易变成等价变异——要查的话先确认注入后 `go build` 通过、
且变异后行为真的不同。

## 第十一轮核对：七处「由构造保证」的断言，逐条回到代码，2026-12-03

上一轮排除了四个低覆盖函数，并提醒 `llama` 算子那边注入容易变成等价变异。这一轮换了入口：不看覆盖率，
改查注释里那些**声称某件事由构造保证**的句子——这类断言失效时不出声，和「测不了」是同一类代价。

七处全部成立，没有需要改的。下面每条都给了它依赖的那一处代码。

| 断言                                               | 位置                          | 它依赖什么                                                                                    |
| -------------------------------------------------- | ----------------------------- | --------------------------------------------------------------------------------------------- |
| `String()` 与 `reasonIndex()` 的字符串是同一份契约 | `engine/stats.go`             | 已有 `TestFinishReasonStringsRoundTrip` 双向穷举，还校验 `FinishReasonCount` 与名单一致       |
| 请求 logprobs 时每个 token 事件都带 `HasLogprob`   | `server/server.go`            | 全仓只有一处构造 token 事件（`engine.go:809`），且 `if s.req.Logprobs` 无条件置 true          |
| `score()` 无生产调用方                             | `server/server.go`            | `grep -rn "\.score()" --include=*.go internal/` 只命中 `_test.go`，与注释一致                 |
| 两种 heap 顺序不会混用                             | `tokenize/tokenize.go`        | `byRank` 只在 `tokenize.go:1038` 赋值一次，由 `t.merges != nil` 决定，同一个 tokenizer 内固定 |
| `Record` 会拒绝无效 span                           | `otel/exporter.go`            | 首行 `!s.TraceID.IsValid() \|\| !s.SpanID.IsValid() \|\| s.End.IsZero()` 就 return            |
| `FinishReason` 的枚举与名单                        | `engine/stats.go`             | `FinishReasons()` 从 `FinishStop` 迭代到 `FinishReasonCount`，没有第二份手写列表              |
| `arch` 包的规模数字                                | `docs/architecture-review.md` | `go run ./scripts/count.go -table` 与文档逐字相符（11223／801.64）                            |

### 一处值得单独说：`score()` 的长度检查

`score()` 里有一句 `len(c.samples) != len(c.out)` 就返回 `-Inf`。若上面的构造保证成立，这个检查
永远为假——看起来像一条不该存在的防御分支。查了它有没有测试（`server_test.go:4546-4558` 的
`mismatched`／`noSamples`／`short`／`long` 四例），**每一例都在构造这个不相等**，并断言返回值是 `-Inf`。
所以它既不是死代码也不是没有测试：它是给 `score()` 的四个调用点（全部在测试里）准备的，
而注释解释了为什么保留一个没有生产调用方的函数。

判据：**看到「这个分支永远为假」时，先查它有没有被直接调用的测试**。函数的参数是它的全部输入，
一个"不可能"的状态如果能被一个单元测试直接构造出来，它就不是不可达，只是生产路径不产生它。
这与 AGENTS.md 那句「判不可达要看函数的参数，不要凭调用链推断」是同一条。

### 这条路已经接近枯竭

连续两轮（第十、第十一轮）在低覆盖函数与构造断言上都没有找到可改的东西，累计排除了十一处。
剩下的方向不是"再找一个疏忽"，而是**换一个性质的入口**：这两轮查的都是"注释说的对不对"，
答案是绝大多数对。下一轮若继续，值得换成"代码做的事是不是它声称的那件事"——例如从
`docs/architecture-review.md` 里列出但未验证的行为承诺出发，而不是从覆盖率或注释措辞出发。

## 第十二轮核对：文档承诺的行为，八条对回代码，2026-12-03

上一轮建议换入口：不再从覆盖率或注释措辞出发，改从**文档承诺的行为**出发。这一轮照做，入口是
`README.md` 的能力清单与 `docs/usage.md` 的两节（探测、反向代理）。

八条全部成立。每条都给出了判定它的那条命令或那一行代码。

| 承诺                                                     | 它成立在哪                                                                                       |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `/v1/models` 与 `/v1/models/{id}` 提供 `models.retrieve` | `server.go:743-744` 两条路由，`handleModels`／`handleModel`                                      |
| `/healthz` 与 `/metrics` 存在                            | `server.go:189-190`；注意它们不走上面的表，用 `mux.HandleFunc` 直接注册                          |
| `orbix healthcheck` 打印 ok 与模型名                     | `cmd/orbix/healthcheck.go:74`，`--quiet` 时不打印（`:30` 的 help 文本与行为一致）                |
| 探测校验 body 的 `status` 而非只看状态码                 | `healthcheck.go:72`，正文不是 `"ok"` 就报错；`healthcheck_test.go:23` 用假响应驱动               |
| 镜像 `HEALTHCHECK` 的端口与文档相同                      | `Dockerfile:96` 是 `http://127.0.0.1:8080 --quiet`，与 `docs/usage.md` 逐字相同                  |
| `X-Accel-Buffering: no` 只加在流式响应上                 | `server.go:3589`；`server_test.go:519` 与 `:540` 双向断言（流式有、缓冲响应必须为空）            |
| 64 事件缓冲 + 2 秒宽限                                   | `engine.go:471` 的 `make(chan Event, 64)` 与 `engine.go:960` 的 `abandonGrace = 2 * time.Second` |
| `--shutdown-grace` 默认 5 秒                             | `serve.go:388` 的 `const shutdownGrace = 5 * time.Second`；README 与 usage 都写 5                |

### 一条没验、也不该硬验的

README 说「any OpenAI client library works against it」。这句话没有第二处说明，也没有测试，而
「任意客户端」不是一个能机械判定的命题——真正被验的是具体端点、具体字段、具体状态码，那些各有测试。
**把这句当成营销语而不是契约**，不为它编一条测试；真要收紧，该做的是把这句话改成可以指认的形式
（例如「按 OpenAI 的 chat/completions 与 completions schema 实现，字段清单见 usage」）。

这也是一类值得记住的文档缺陷：**承诺范围写大了，而范围本身不可测**。它的代价不是误导，是让读者以为
有兼容性保证，而实际的保证只覆盖文档里那些具体的端点。真要改，得先决定收紧措辞还是收窄承诺。

### 这条路也接近饱和了

连续三轮（第十、十一、十二）分别从低覆盖函数、构造断言、文档承诺三个入口查，合计排除十九处，
找到零处需要改的。前两个入口的结论是「注释基本都对」，这一轮是「文档承诺基本都兑现」。

十三条核对记录（本文件从第八轮起）读下来，结论是一致的：**这个仓库的自检密度已经很高**，
再找疏忽的收益在下降。下一轮若继续，比较值得的是做一件有独立价值的事，而不是再扫一遍——
例如把 README 那句不可测的承诺改成可指认的形式，或者找一个能真正改变行为的缺口（新功能、
未覆盖的错误路径、与参考实现的数值差异）。

### 行号引用换成了函数名，2026-12-03

上面那条守卫按行号检查引用，能抓「代码移动但没人改数字」。但它**修不了那个成本**：只要在
`inspect.go` 靠前的位置增删一行，`.golangci.yml` 里那三个数字就得跟着改，而改一个 YAML 注释里的
行号与那次编辑毫无关系。

这一轮撞上了：给 `printTokenizerLine` 补一段说明（在三个被引用位置之前），`just check` 立刻红在两个
行号上。补那段说明本身是小事，为它去改三处行号不是——所以改成**按函数名引用**：

```text
Flush -- writeHuman, printQuantization and printTensors.
```

守卫随之换成 `TestLintConfigNamesTheFunctionsItExcludes`，检查两件事：`.golangci.yml` 里不再出现
`inspect.go:` 形式的行号；三个被点名的函数在 `inspect.go` 里存在，且函数体内有 `tw.Flush()` 后面跟着
`ew.err` 检查。函数体的边界取「下一个顶层 `func `」，不用括号计数——那个文件里有带花括号的字符串和
注释。

两次注入：

```text
把 printTensors 改成 noSuchFunc   → RED，"defines no such function"
把整句换回 inspect.go:69, :218 和 :241 → RED，"no longer names the three functions"
```

**判据：一条注释引用另一处代码时，按名字而不是按坐标。** 名字随重命名失效，那正是需要人看一眼的时刻；
坐标随任何编辑失效，而那与改动无关。另一条守卫还按行号检查 `server.go:1936`，它描述的是
「envelope 在函数顶部构造一次」这个位置关系，换名字要另想办法（该位置没有独立函数名），所以留着；
但同一个模式在两个文件里用了两种引用方式，这件事本身值得知道。

**这句话在 2026-12-05 被自己推翻了。** 那次「换名字要另想办法」的判断是错的：那句话本来就已经写着
`streamResponse`，行号只是重复了一遍名字。删掉数字，剩下的话照样成立，而守卫可以按名字核对——
`TestModernGoDocCitesTheEnvelopeConstruction` 就是这么做，且它正是本文上一段预测的「迟早还会咬人」那处。
判据补一条：**说「这个位置没有独立函数名」之前，先读一遍那句话**——它可能已经有名字了。

## 第十三轮核对：一个接口的两个方法零调用，以及删它之后露出来的三句谎，2026-12-05

上一轮建议「换一件有独立价值的事」。这一轮从覆盖率剖面里剩下的 0% 函数出发，但**没有**把它们当缺口
——`just coverage` 的 0% 清单里有 `main`、`printTable` 这类本来就跑不到的。挑的是
`engine.ConstrainedSampler.Finish`：一个导出方法，0.0%，而且它调用的接口方法
`Constraint.Close` 也是 0.0%。两个一起 0% 通常意味着整条链没人用。

### 判据是删掉再跑，不是数引用

先确认它在 HEAD 上就没有调用方：

```bash
git show HEAD:internal/engine/sampler.go | grep -n "Finish()"
git grep -n "\.Finish()" HEAD -- internal/engine internal/server | grep -v "span.Finish\|st.Finish"
```

第一条输出 `226:func (s *ConstrainedSampler) Finish() []byte { return s.constraint.Close() }`，
第二条**无输出**——只有定义，没有调用点。然后把它连同一圈一起删掉，`go build` 通过、
`go test ./internal/engine ./internal/server ./internal/jsongrammar` 三个包全绿。

删掉的东西与它们各自的调用点数：

| 符号                                        | 生产调用 | 测试调用 |
| ------------------------------------------- | -------- | -------- |
| `ConstrainedSampler.Finish`                 | 0        | 0        |
| `ConstrainedSampler.Steps`                  | 0        | 0        |
| `Constraint.Close`（接口方法）              | 0        | 0        |
| `jsonConstraint.Close`                      | 0        | 0        |
| `ConstrainedSampler.budget` 字段            | 0 次读取 | —        |
| `jsonConstraint.budget`、`.step` 字段       | 0 次读取 | —        |
| `Constraint.Mask` 的 `step` 参数            | 0 次读取 | —        |

`step` 那条是删完 `Steps()` 才露出来的：接口把「已经走了几步」传给实现，而唯一实现
`jsonConstraint.Mask` 从来没读过它。注释里写着「and the count of steps already taken」，读起来像有
消费者，实际上那半句在描述一个不存在的契约。

### 三句与实现矛盾的注释

删代码本身平淡，有价值的是它暴露的三处**描述了一个从未存在过的设计**的注释：

1. `Constraint` 的接口文档列了「Close returns the bytes that finish the constrained region,
   appended to the reply when it ends」。收尾字节确实会被追加，但**不是**从这里——是
   `internal/server/jsonformat.go` 的 `closeJSON` 用 `State.Finish` 从回复文本重新推出来的。
2. `ConstrainedSampler` 的类型注释说「internal/server appends them itself, from the same object」。
   同样是假的：server 追加的是它自己从文本算出来的，不是这个对象给的。
3. `Mask.Close` 的注释说「A caller appends these after the last generated token」，
   而它的调用方只有三个测试。
4. `Mask.State` 的注释说「a caller needs for two things: asking whether the document is
   complete, and appending the closing suffix」——这两件事分别由 `Complete()` 和 `Close()` 提供了，
   `State` 自己零生产调用，只有 `mask_test.go:185` 在失败消息里用它。

四处都是同一个形态：**注释按「本来打算怎么接」写，而接法没实现**。它们的代价不是误导读者少写代码，
而是让读者以为有一条已经验过的路径——第 1、2 条会让人以为收尾字节来自 mask，从而在排查「回复少了
右括号」时去查错地方。

处理方式不是删注释，是**把真实契约写出来**：`closeJSON` 为什么从文本重推（两条响应路径只有文本都拿得到，
且重推是幂等的），`Mask.Close` 与 `Mask.State` 各自的测试观察口性质。这正是 AGENTS.md 那条
「可删和该删是两件事」的应用——`Mask.Close` 的返回值仍被三个测试用来断言「这只 mask 放过的字节总能
解析」，删掉它等于删掉那条断言。

### 顺带：Arbitrary 数字守卫全部亮了一次

改完跑 `just check`，红的不是我的改动，是文档里跟着走的**五个快照数字**：
`docs/architecture-review.md` 的规模表（`engine` 2422→2410 行、58→56 个函数，`server` 6008→5994、
136→135，`jsongrammar` 857→862，合计 33092→33071 / 870→867）与正文里两处 `870 个函数`、一处
`engine`（2.88→2.89）。这些由 `TestArchitectureReviewSizeTableMatchesTheCode`、
`TestArchitectureReviewLongFunctionCountsMatchTheCode`、`TestArchitectureReviewObservationsMatchTheTable`
守着，用同一条命令复算：

```bash
go run ./scripts/count.go -table
go run ./scripts/count.go -long | head -1
```

**这次是守卫先发现、我去改文档，而不是我改了文档再跑。** 那三条测试的注释一直说「这份清单已经悄悄
过期两次」，本轮它挡住了第三次——而且是在一个只想删几行死代码的提交上。这值得记下来：**规模表的守卫
会让任何改动 Functions 或行的提交都必须带上文档更新**，这不是噪音，是它唯一的用处。

### 结果

`just coverage` 的 0% 清单从 13 项降到 10 项（少掉 `ConstrainedSampler.Finish`、
`ConstrainedSampler.Steps` 与 `jsonConstraint.Close`），没有新增 0%。这个 13 是把
`sed -n '/functions at 0%:/,$p'` 之后的 `github.com` 行数一遍得到的，两份剖面都按同一条命令数：

```bash
sed -n '/functions at 0%:/,$p' /tmp/cov.log | grep -c "^  github.com"   # 改动前：13
sed -n '/functions at 0%:/,$p' /tmp/cov2.log | grep -c "^  github.com"  # 改动后：10
```

（这一句最初写的是「12 项」，是我没有数、按印象写的。改数是把印象换成命令的修法，不是换个数字。）
留下的三项 `withdrawEmbed`、`writeEmbedError` 与 `Mask.State` 都是本轮没碰的存量项：
前两项是遮罩之外的失败收尾路径，`Mask.State` 只有 `mask_test.go:185` 用它报失败位置。
`just check`、`just docs` 全绿。

`internal/` 四个文件合计 +37/-54，净减 17 行（`git diff --numstat internal/`），行为零变化。
这正是那一类改动的判据：**删掉之后没有任何测试变红，也没有任何测试失去判别力**。

## 第十四轮：给一个 0% 的取消路径补测试，以及三次「测试自己错了」，2026-12-05

上一轮把 0% 清单从 13 降到 10，留下的三项里 `engine.withdrawEmbed` 是唯一有真实后果的一个：
它是 `Embed` 在客户端挂断时把排队任务从队列里摘掉的唯一代码。这一轮给它补测试。

### 先确认它保护的是哪件事，再动手

第一版测试写错了方向，记下来因为它错得很典型。我的假设是「排队的 embedding 任务持有 KV 块，
取消时不释放就泄漏」，用的观测量是 `Stats().PoolFree`。写完跑，测试**永远等不到条件成立**。
查下去发现假设是假的：

```go
func (p *BlockPool) New() *PagedKVCache {   // paged.go
	return &PagedKVCache{cfg: p.cfg, pool: p, block: p.block}
}
```

`New` 不取任何块。块是 `ensureBlocks` 在**前向写 KV 时**才惰性取的，所以一个还在排队的任务
一块都不持有，取消它也不会还回一块。用它来断言「块没泄漏」会得到一条永远绿、且与实现无关的测试。

真正被保护的是另一件事：**任务从队列里消失**。留下的话，pump 会为一个已经没有人等的调用跑一次
前向，占着模型唯一那套 scratch 缓冲，让排在后面的活请求等它。观测量因此是队列长度本身。

判据写下来：**补测试前先读它操作的那个对象到底持有什么。** 这一步比写断言便宜，
而搞错之后测试不会报错——它会安静地什么都不测。

### 三处测试自身的缺陷，都是注入才暴露的

这一轮真正的收获不在被测代码，而在三次「测试写错了」：

| 现象                                      | 原因                                                                               | 修法                                                               |
| ----------------------------------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| 注入一个**行为等价**的变异，测试却失败    | `waitFor` 用紧凑循环轮询，而它等的 goroutine 要拿同一把 `e.mu`，循环把它饿死了     | 轮询里 `time.Sleep(time.Millisecond)`，并把这个理由写进注释        |
| 注入真缺陷后测试**挂 100 秒**才由超时杀掉 | 泄漏时 `Embed` 落到第二个 `<-result`，而没有 pump 会回答它；`t.Fatal` 根本没机会跑 | 把那次接收放进 `select` + `time.After(5s)`，失败消息说清是哪条路径 |
| 断言 `Pump() != 0` 作为「任务跑了」的证据 | `Pump` 返回的是**活跃生成序列**数，纯 embed 轮次永远返回 0                         | 从队列长度与回复本身判断，并在注释里写明这个返回值不覆盖 embed     |

第三条尤其值得记：`Pump` 的返回值看起来像「这一轮做了多少事」，实际语义是「还剩几个生成序列」。
把它当进度指标读，会在任何只有 embed 的轮次上得到 0，而这个 0 不表示什么都没做。

（另外两次尝试的变异**没能编译**——去掉那一行留下未使用的 `i` 或 `r`。按 AGENTS.md 那条
「注入之后先 `go build`」，它们不算数：`go test` 会跑上一次的二进制并报旧结果。改成能编译的
形态之后才拿到上表的结果。）

### 注入验证的四次，其中一次是等效变异

按 AGENTS.md 的要求每个都先 `go build` 再跑。四次的结果：

```text
withdrawEmbed 去掉 remove 那一行（只 return true）  → RED "the embed queue holds 1 jobs after a cancelled call"
withdrawEmbed 恒不匹配（|| true）                    → RED "Embed did not return after its context was cancelled"
按 sequences 切片匹配而不是 result 通道              → RED 三条，含 "removed the wrong job"
把切片截断改成 e.embeds = e.embeds[:i]               → GREEN，因为队列里只有一个任务时两者等价
```

第二条最初是挂 100 秒超时，不是 RED——**超时不是断言**，它只是把失败推迟到输出最不可读的地方。
改完之后同一个变异 5 秒内给出指名道姓的消息。

第四条是**等效变异**，不红是对的：`append(e.embeds[:i], e.embeds[i+1:]...)` 与 `e.embeds[:i]`
在 `i` 是最后一个下标时结果相同，而测试只构造了一个任务。这条不删测试、不补测试，只在这里记下
它为什么绿。

### 一个观察口，以及它为什么要进代码

判断「任务有没有留在队列里」需要读 `e.embeds`，它是未导出字段。加了一个包内方法：

```go
func (e *Engine) queuedEmbeds() int   // 零生产调用，注释写明只有测试用
```

符合 AGENTS.md 对「零生产调用的导出符号」的要求：要么删，要么写清它守的是什么。这里选了后者，
因为替代方案——从「后面某次前向有没有发生」反推——**分不清「这个任务跑了」和「别的任务跑了」**，
而一条分不清这件事的测试会在它要抓的那个泄漏上照样通过。

### 结果

`internal/engine/embed.go` 的函数覆盖率：

| 函数             | 改前  | 改后   |
| ---------------- | ----- | ------ |
| `withdrawEmbed`  | 0.0%  | 100.0% |
| `Embed`          | 56.8% | 62.2%  |

`just coverage` 的 0% 清单 10 → 9。`Embed` 剩下的 37.8% 没有补：未覆盖的是队列满拒绝、
序列为空、超长、以及 `Pool()` 非空与为空两条建 cache 分支里的错误臂，它们是参数校验与分配失败，
注入容易变成等效变异——这和上一轮记的「防御性分支不为它凑数」是同一条。

数字随改动走，所以 `docs/architecture-review.md` 的规模表又被 `count.go` 的守卫顶了一次：
`engine` 2410→2425 行、56→57 个函数、6976→7125 测试行，合计 33075→33090 / 867→868。
复算仍是 `go run ./scripts/count.go -table`。

## 第十五轮：一个 500 该是 400，以及一个「超长输入由谁负责」的边界，2026-12-05

上一轮把 0% 清单从 13 降到 9，剩下的 `writeEmbedError` 看起来只是「服务器内部的错误映射」。
补测试时发现它不是覆盖缺口，是**一个状态码错了**。

### 缺陷：调用方的输入太长，服务器报 500

`writeEmbedError` 的三个分支里，只有「队列满」和「客户端挂断」被讨论过，其余全部落到
`default: 500 "the embedding pass failed"`。而 `engine.Embed` 自己会校验长度：

```go
if len(seq) > cfg.ContextLen {
	return nil, fmt.Errorf("engine: embed sequence %d is %d tokens, context is %d", ...)
}
```

`handleEmbeddings` 在调 `Embed` 之前没有检查窗口，于是这条错误一路落到 500。实测两条端点的行为：

```text
POST /v1/embeddings  {"input": <20002 token 的字符串>}
  500 {"error":{"message":"the embedding pass failed: engine: embed sequence 0 is 20002 tokens,
       context is 64","type":"server_error"}}

POST /v1/completions {"prompt": <同样长>, "max_tokens": 4}
  400 {"error":{"message":"prompt is 20002 tokens, context is 64",
       "type":"invalid_request_error","param":"prompt","code":"context_length_exceeded"}}
```

**同一个原因，两个状态码。** 生成端点这个行为是对的：`resolvePrompt` 在调引擎前就检查窗口，
并且带上 `code: context_length_exceeded` 与 `param`。OpenAI 的指引是让客户端按 `code` 分支，
而 SDK 对 500 会重试——一个纯粹因为输入太长而被拒的请求会**无限重试下去**。

修法是在 handler 里补窗口检查，状态码与 code 照抄生成端点：`400` + `context_length_exceeded`。
与生成端点不同的有两处，各自都有理由：

1. **`param` 是 `input` 而不是 `prompt`**：这个端点自己的字段名是 `input`，而客户端按 `param` 去
   高亮字段。
2. **边界是 `>` 而不是 `>=`**：这一格我第一版写错了，见下节。

### 边界差一格，而我第一版写错了方向

我第一版写成 `len(seq) >= s.cfg.ContextLen`，理由看着很顺：「生成端点就是 `>=`，窗口最后一个位置
留给第一个生成的 token」。跑完整门禁全绿，四个断言都过——**因为它诚实地测了我写错的那条线**。

错在哪：embedding 不生成任何东西。它读满整个窗口然后池化，不需要为「下一个 token」留位置。
`engine.Embed` 自己的检查是 `len(seq) > cfg.ContextLen`，也就是说长度**恰好等于**窗口的输入是被
引擎接受的。我的 `>=` 于是拒绝了一个修复前能成功、修复后引擎也照样能跑的请求——一个我自己引入的
回归，而且测试全绿。

发现它靠的是直接问引擎，而不是继续读代码：

```go
ids := make([]int32, cfg.ContextLen)      // 64 个，正好一个窗口
v, err := e.Embed(context.Background(), [][]int32{ids})
// len(ids)=64 err=<nil> vectors=1
```

所以两处判断的差别不是笔误，是两个不同的问句：

| 位置                    | 判断              | 问的是                                       |
| ----------------------- | ----------------- | -------------------------------------------- |
| `resolvePrompt`（生成） | `>= ContextLen`   | 这条请求能不能既装下提示词、又留一个位置出词 |
| `engine.Embed`          | `> ContextLen`    | 这条序列放不放得进 cache                     |
| 本检查（embedding）     | `> ContextLen`    | 与引擎同一个问句，前置到 handler 好给 400    |

判据写下来：**抄一个相邻实现的检查条件之前，先确认两处问的是同一个问题。** 这次的「照抄生成端点」
听起来像一致性，实际是把一个不适用于本端点的约束搬了过来。

### 边界两侧都要断言，因为两侧各挡住一个不同的错误

`TestEmbeddingsContextBoundary` 现在断言 `n-1` 与 `n` 都是 200、`n+1` 是 400。三侧都留是有代价
的教训——先前只断言了 `n-1` 与 `n`（都期望 400），所以把 `>` 写成 `>=` 时它是绿的。

四次注入，各自点名不同的错误：

```text
>  改成 >=                    → RED "an input of 64 tokens was answered 400, want 200"
整段检查删掉                  → RED 两条，报出 500 "the embedding pass failed: ... 65 tokens"
param "input" 改成 "prompt"   → RED 一条，只报 param
（第一版错误的期望值）         → 全绿，这就是它没被发现的原因
```

最后一行不是一次注入，是这次改动本身：一条按错理由通过的测试，在注入之前就已经存在了。

### 队列满那条没有走 HTTP，理由要写下来

`writeEmbedError` 的 503 分支只通过直接调用被测函数来覆盖。走 HTTP 需要「handler 问队列时队列
恰好满」，而测试服务器的 pump 一直在排空它——那样测试是在和 pump 抢时序，不是在测映射。
AGENTS.md 的判据是**看函数的参数，不看调用链**：这个函数只根据 `err` 与 `r.Context()` 决策，
两者都能直接构造，所以直接调用是正确形态，不是回避。

顺带确认了一个容易误判的地方：`engine.Embed` 的队列上限是 `e.maxActive`，**不是** `maxQueued`。
两者是不同队列，embedding 没有排队深度这一说。

### 两次假的「我的改动导致的失败」，以及它们的真实机理

改动期间全量 `just check` 红过两次，都是 `TestModelsDocStatesTheNoGateSkipCount` 报
`running the suite with no gates set: exit status 1`。核对的顺序：

1. 单独跑那条测试 → 通过（后来复测 5 次，**0 次失败**）。
2. 按它自己的方式跑 child suite（`ORBIX_SKIPCOUNT_CHILD=1 go test ./... -count=1 -v -skip …`）→ 退出 0。
3. 把它与并发负载一起跑三次 → 三次都通过。
4. 改动期间全量 `just check` 共跑 7 次（都在上述满载条件下）→ 5 次 ok，2 次红。

所以是**低概率偶发**，不是回归：两次红分别出现在两轮不同的改动之后，而中间那几轮为绿的运行里
代码是同一份。

机理也查到了，而且是 `just check` 自身的结构问题：`TestCheckGuardRecipeReportsBothVerdicts`
会**就地改写** `docs/engineering-notes.md` 再还原，而 `TestModelsDocStatesTheNoGateSkipCount`
会起一个 child 进程把整棵树再跑一遍。`just check` 并行跑各包，于是「改写文档的测试」与
「读整棵树的孩子套件」可以同时发生，孩子那边读到半改的文档就红。这是**既有**的时序风险，
本轮没有引入它。

**这台机器的负载是另一个必须写下来的条件。** 量这些的时候 `uptime` 报
`load average: 275.80`，`nproc` 是 128——机器被一套无关的 Rust 测试压到两倍超额订阅。所以上面那个
「7 次里红 2 次」既不能当成这个仓库的失败率，也不能当成那两处时序风险的严重程度：它量的是
**两倍超订机器上的**概率。同一条 child suite 在负载轻的时候跑 5 次 0 失败，两个数字不矛盾，
它们各自的条件不同。

判据记下来三条：

- **一条只红过一两次的测试，先用它自己的运行方式复现，再下结论。** 只跑 `just check` 反复重试
  得到的是「有时红有时绿」，那不能区分回归与偶发；跑 child suite（第 2 步）才能回答「这个机制本身
  是不是坏的」。
- **报频率要给分母，也要给机器条件。** 「红过一次」和「7 次里红 2 次」是两个事实；而
  「load average 275 时 7 次里红 2 次」与「空闲时 9 次全绿」是同一件事的两种条件，只写其中一个
  会让下一个读者以为仓库不稳或以为它稳。`uptime` 与 `nproc` 要跟数字一起写。
- **并发类结论在满载机器上不做。** 这与 AGENTS.md 里「跑并行 benchmark 前先看机器闲不闲」是同一条，
  只是范围比 benchmark 大：任何依赖时序的测试反复跑，都是在测「抢不抢得到核」。

### 结果

`just coverage` 的 0% 清单 9 → 8（少掉 `writeEmbedError`）。`just check` 全量跑 7 次，5 次 ok、
2 次是上面那个既有偶发；最后一次改动之后连跑 4 次全绿。`just docs` 无问题。

一处副作用值得记：补的那段检查让 `handleEmbeddings` 涨到 107 行，`docs/architecture-review.md` 的
「>=100 行函数」守卫立刻报出来，要求把它列进清单。按那份清单自己的规矩（「拆开后能给出一个可命名
的单元才拆」），窗口检查正好是一个可命名的单元，于是抽成 `checkEmbeddingWindow`，函数回到线下、
清单仍是 24 项，而新函数被三个测试覆盖。守卫在这里起的作用不是催我改文档，是催我想清楚这段代码
该不该单独成函数。

## 第十六轮：流式路径没有追加收尾字节，于是「总是合法 JSON」在小预算下不成立，2026-12-05

上一轮修的是 embedding 的状态码。这一轮继续沿「两个端点对同一件事答得不一样」这条线找，找到的
是**同一条请求在两种传输方式下给出不同答案**。

### 缺陷：同一条请求，流式返回空串，阻塞返回 null

`response_format: {"type": "json_object"}` 的承诺是「回复一定是合法 JSON」，而这条承诺是对**回复**
说的，不是对某种传输方式说的。实测 `/v1/completions`，`max_tokens` 分别取 1 到 3：

```text
budget=1  阻塞 "null"（可解析）   流式 ""（不可解析）
budget=2  阻塞 "null"（可解析）   流式 ""（不可解析）
budget=3  阻塞 "null"（可解析）   流式 ""（不可解析）
budget=4  阻塞 "true"（可解析）   流式 "true"（两侧都对）
```

原因是**两条路径只有一条做了收尾**：阻塞路径在 `choiceObject` 里调 `closeJSON(text)`，把语法还欠的
字节追加到文本上；流式路径一个字节都不追加。

坏掉的只有 1 到 3：从 4 起模型生成的 token 自己把文档闭合了，两条路径都合法。这个边界是实测的，
不是推断的（改前逐个预算跑过，1/2/3 是空串，4 起是 `true`）。

为什么小预算必然触发：mask 拒绝把预算花在一个 closer 能免费说出的字节上，所以**预算越小，文档越
可能停在半开状态**。这不是偶发，是构造决定的——恰恰在「要一个最便宜的合法答案」这种用法上必现。

### 为什么原来的测试看不见

`TestJSONObjectStreamsParseableContent` 用 `max_tokens: 16`。那种预算下模型能生成到文档中段并自己
闭合，于是「两条路径都合法」看起来成立。**测试挑的预算避开了要验的性质。**

这不是第一次栽在同一件事上。AGENTS.md 记着一条「消息里的两个数必须能被区分」，这里是它的另一面：
**一个参数如果能让被测性质消失，那它就是在挑证据。** 补的
`TestJSONObjectStreamsParseableUnderEveryBudget` 从 1 开始取预算，并显式说明 1 是 API 接受的最小值、
也是「最便宜的合法答案」这个用法，因此不能省略。

### 修法：把收尾字节的推导抽成一份，两条路共用

`closeJSON` 原来只返回「文本 + 自己欠的字节」，而流式路径已经发出了文本，它需要的是**后缀本身**，
好作为再一个 chunk 发出去。于是把它拆成：

```go
func closeJSON(text string) string { return text + jsonSuffix(text) }
func jsonSuffix(text string) string  // 语法还欠的字节；无法解析时返回 ""
```

流式路径在**所有 hold 的字节都放出去之后、终止 chunk 之前**调一次 `jsonSuffix`，把结果作为单独一个
delta chunk 发出去。时机是这段改动里第二个要判断的地方：

- 放最后，因为后缀属于**完成的文档**。中途闭合会把字节塞进语法还没走到的位置，而一个提前闭合的
  文档装不下后面的回复。
- 放在 `tcg.flush()` 与 `gate.flush()` 之后，因为那两个 gate 可能还在扣着文本；从「客户端已经收到的
  文本」推导后缀，才能与阻塞路径一致。

为此给 `streamOneChoice` 加了一个 `shown` 累加器，只在 `p.jsonMode` 时写。**两条 emit 路径都要写**——
带 tools 的那条经 `tcg` 释放，不带 tools 的直接 emit，漏掉任一条都会让 `shown` 与客户端收到的文本
不一致。

### 三处注入，其中一次推翻了我的推断

```text
把收尾 emit 关掉                 → RED 6 条（budget 1/2/3 × 两个端点）
去掉 shown 的累加                → RED 但**换成了 budget 4/5/8**，报 "truenull" / "nullnull"
```

第二行值得单独看。我原本推断「不去累加 → 从空文本推出 null → 反而能解析」，**推错了**：实际是
累加器一直在闭合文档，去掉之后后缀从空串算出 `null`，被追加到已经发出去的 `true`（或 `true` 的前缀）
后面，得到 `truenull`。失败**换了一批预算而不是消失**：改前坏的是 1/2/3，去掉累加后坏的是 4/5/8，
两组不相交。这比「按预期在 budget 1 红」更有说服力——它证明这条测试验的不是某一个预算的特例，
而是「任意预算下两条路径都合法」这条性质。

（这组预算数是删掉累加后重跑一遍数出来的，不是按上一版的记忆抄的：这个测试中途改过预算集合，
早期一次注入得到的「4/5」与现在的「4/5/8」不是同一份测试。）

判据：**注入之后要看的是失败移动到了哪里，不只是有没有红。** 同一个变异若让失败整体消失，说明
测试只锁了一个点；若让它平移到别的参数上，说明锁的是一条性质。

### 一个守卫把我推回了同一个脆弱的引用方式

改完跑门禁，`TestGo127DocCountsTheUnmarshalTypeErrorSites` 红了两次——我在 `server.go` 里加代码，
把 `docs/modern-go.md` 引用的 `server.go:2825` 推到了 2857，第一次修完又因为给 `jsonSuffix` 补注释
推到 2844。

这正是 AGENTS.md 里那条「按名字引用，不要按坐标」的领域：只要在 `server.go` 靠前的位置增删一行，
这个引用就要改，而那与改动无关。`docs/engineering-notes.md` 里已有一条同类记录（`.golangci.yml`
的三个行号被换成函数名）。**同一个模式在两个文件里用了两种引用方式，这件事本身说明「按坐标」那处
迟早还会咬人**——本轮它咬了两口。

没有在这一轮改掉它，因为把 `docs/modern-go.md` 那 5 处改成函数名需要先决定按什么指认（它们分散在
四个不同的处理函数里，有的地方没有独立函数名），那是独立的一次改动。**记在这里，作为下一轮的候选项。**

### 顺带修正了一处跟着改动走坏的文档

`docs/architecture-review.md` 有一段按「代码行 / 总行」重排长函数，用的是 `streamOneChoice`
164/333 这组数。本轮先涨到 365，把那段论证搬到 `jsonSuffix` 的文档注释、只在 `streamOneChoice`
留一句之后回落到 **352（178 代码 / 174 注释）**。原文「333 行是阅读负担」的论证仍然成立，
但三个数都过期了，已按实测改写，并注明这组数会**跟着注释走**——按它判断「该拆哪个函数」之前
先看注释占比。

`just check` 全绿，`just docs` 无问题。

## 第十七轮：把两处行号引用改成函数名，以及为什么这件事要连守卫一起换，2026-12-05

上一轮结尾记了一个候选：`docs/modern-go.md` 里按行号引用代码的两处，被上一轮的改动撞坏了两次。
这一轮把它做完。

### 症状：一个与自己无关的编辑会让引用失效

`docs/modern-go.md` 用行号指认了两处代码：

```text
internal/server/server.go:510、:524、:625、:636、:2844    ← 5 处 errors.As 站点
server.go:1957                                            ← eventEnvelope 的构造位置
```

上一轮我在 `server.go` 里加代码，第一组从 2825 被推到 2857；又给新 helper 补了几行注释，推到 2844。
**两次都改的是同一个数字，而两次的编辑都与那 5 处 errors.As 无关。**

这正是 AGENTS.md 里那条「按名字引用，不要按坐标」的场景，也已经是本仓库第二次栽在同一件事上
（`.golangci.yml` 里 `inspect.go` 的三个行号曾同样被迫跟着改动走，后来换成了函数名）。

### 改法：文档写函数名，守卫按函数名核对

文档那一句现在写成：

```text
它们分布在三个函数里：`chatContent.UnmarshalJSON`（2 处）、`stopField.UnmarshalJSON`（2 处）
与 `decodeJSON`（1 处）。
```

守卫跟着换了判据，从「这些行号上确实有那个声明」变成三件事：

1. 总数仍是 5（原来那两条句子里的数字照旧各自核对）。
2. 文档点名的每个函数在 `server.go` 里**存在**。
3. 每个函数体里的站点数**等于文档说它有的那个数**。

第 3 条是这次改动的关键：它让守卫从「坐标对不对」变成「论证对不对」。往
`chatContent.UnmarshalJSON` 里加第六处，会红在「说 2 处、实际 3 处」；把整个文件往下挪一百行，不会红。
**这正是它该有的行为。**

数站点用的是 AST（`ast.Inspect` 找 `ValueSpec` 且类型是 `*json.UnmarshalTypeError`），不是文本匹配：
同一个表达式在方法里是 `Recv.Name`、在普通函数里是 `Name`，而 `decodeJSON` 的那处还嵌在复合字面量
里面，按行扫会数错。

第二处（`eventEnvelope` 构造位置）的原文本来就同时写了函数名和行号：

```text
`eventEnvelope` 在 `streamResponse` 开头构造一次（`server.go:1957`）
```

**名字已经把话说完了，行号是冗余的那一半。** 删掉行号，守卫改成从文档里读出函数名、确认它存在、
并确认它的函数体里真的出现 `eventEnvelope{`。

### 四次注入，每次都点名它该抓的那件事

```text
`chatContent.UnmarshalJSON`（2 处）改成（3 处）
  → RED "says chatContent.UnmarshalJSON holds 3 errors.As site(s); it holds 2"
`decodeJSON` 改成 `noSuchFunc`
  → RED "server.go defines no such function; the sentence names a place that is not there"
总数 5 改成 6（两处句子一起改）
  → RED "says 6 errors.As sites need to change with v2; server.go has 5"
`streamResponse` 改成 `handleChat`
  → RED "that function's body builds no eventEnvelope"
```

**还有一次反向注入，它才是这次改动成立的理由**：在 `server.go` 的 `package` 行下方插入 50 行注释，
然后跑守卫——**绿**。同样的编辑在改之前会让两条守卫都红。判据是：

> 一次改动如果只让它能抓的东西变多，那是加固；如果它同时让**不该抓的东西不再被抓**，那才是修对了。

### 一个差点写进去的坏设计

第二处守卫的第一版把函数名同时写进了文档和测试：

```go
if got, want := sentence[1], "streamResponse"; got != want {
    t.Fatalf("the claim names %s, and this test checks %s; update one of them", got, want)
}
```

注入 `noSuchFunc` 时它报的是「claim names noSuchFunc, and this test checks streamResponse」——**一句
指责测试自己常量的话**，而不是指出文档在说一个不存在的函数。失败消息指向错误的地方，等于把守卫变成
了噪音。

改成从文档里读名字、直接去核实：报的是「server.go defines no such function; the sentence names a
place that is not there」。**判据：守卫的失败消息必须说清是文档错了还是代码错了，不能只说两边不一样。**

### 没有动的那些行号

`docs/architecture-review.md` 里还有十几处 `serve.go:241` 这类引用。它们**不**该改：

```text
The line numbers below are from the revision this analysis was written against. After 4.4 they
no longer point at `gguf.Open` ... and are kept because they say where the problem was, not
where the code is.
```

那是一份**历史审计记录**，行号在里面是「当时在哪儿」的证据，不是「现在在哪儿」的指针。把它改成函数名
会抹掉这份证据。判据：**指针要换成名字，档案要留着坐标并写明它是坐标。**

`just check` 全绿。

## 第十八轮：`echo` 与 `json_object` 的组合无解，以及一次「拆函数」推翻了自己前一轮的判断，2026-12-05

### 缺陷：两个字段各自都合理，合起来描述的回复不存在

`echo: true` 把 prompt 放在生成文本前面；`response_format: {"type": "json_object"}` 只把**生成的那
部分**约束成 JSON。两者一起用时，回复是 prompt 拼上 JSON 文档：

```text
{"prompt":"prompt text","max_tokens":4,"echo":true,"response_format":{"type":"json_object"}}
  非流式 text="prompt textnull"  可解析=false
  流式   text="prompt textnull"  可解析=false
```

这不是「收尾字节没补够」——补多少都没用，因为违法的部分在文档**外面**。README 的承诺是
「masks every sampling step down to the tokens that keep the reply a valid JSON document, so the
result always parses」，这条组合直接违反了它，而文档里一个字都没提。

处理方式和紧邻的 `suffix and echo cannot be combined` 一样：**400 点名两个字段**，说清为什么无解，
并给出两个方向（去掉 echo，或去掉 response_format）。各自单独用仍然正常，测试里的两条对照就是钉这个。

### 三次注入，其中两次是「过宽/过窄」

```text
把检查整段删掉              → RED（一条用例就停：它用 t.Fatalf，报 "status = 200 ... want 400"）
改成只有 echo 就拒绝（过宽）  → RED "echo on its own answered 400, want 200"
改成只有 jsonMode 就拒绝（过窄）→ RED "json_object on its own answered 400, want 200"
```

后两条是**对照断言**抓到的。只写「组合必须 400」这一条会同时被上面三种实现满足两种——一个无条件
拒绝 echo 的实现、一个无条件拒绝 json_object 的实现，都能让主断言变绿。**一个「必须拒绝」的测试
必须配一个「单独用必须成功」的对照组**，否则它验的是「这里有个 if」，不是那张真值表。

### 上一轮说「换名字要另想办法」，这一轮证明是错的

加完检查后 `handleCompletion` 涨到 113 行，长函数守卫要求把它列进清单。按那份清单自己的规矩
（「拆开后能给出一个可命名的单元才拆」），这条拒绝正好是一个可命名的单元，于是抽成
`checkEchoWithJSON`，函数回到线下、清单仍是 24 项。

抽的时候踩了一个值得记的坑：我两次想把它插到 `checkJSONObjectResponse(req.ResponseFormat)` 后面，
两次都插进了 **chat** 的处理函数——因为那段代码在文件里出现两次，而我按文本锚点匹配。chat 那条
路径上 `echo` 早就被无条件拒绝了，所以插进去的检查**永远不可达**，测试照样红。第三次改成先定位
`func (s *Server) handleCompletion(` 的函数边界、再在边界内找锚点，才落对位置。

判据：**在一份出现两次的代码附近插入时，锚点要包含函数边界，不能只用一个四处可见的调用。**

### 又一次被行号引用绊到，这次是在测试注释里

改完之后那条按行号检查信封构造位置的守卫红了：`server_test.go` 的注释里写着
`(server.go:1957)`，被我这轮的插入推走了。

上一轮我在这里断言过「该位置没有独立函数名，换名字要另想办法」——**那句话是错的**。它说的是
`streamResponse`，名字本来就在句子里，行号只是重复了一遍。于是：

- 删掉那一行注释里的数字；
- 删掉那条按行号检查的守卫，改成 `TestServerTestCitesTheEnvelopeConstruction`，只断言那句
  「envelope 在 streamResponse 顶部构造一次」还在；
- 事实本身由上一轮写的 `TestModernGoDocCitesTheEnvelopeConstruction` 按名字核对，两处指向同一件事但
  守的是不同文件，所以两条都留着。

**判据补一条：说「这个位置没有独立函数名」之前，先读一遍那句话。** 它可能已经有名字了。

删守卫还有一处连带：`docs/engineering-notes.md` 里两处提到了那个被删的测试名，而
`TestDocsCiteRealTestNames` 不允许文档提到不存在的测试。改法不是删掉那两段历史，而是把名字隐去、
改写成「那条守卫」，并注明它已被哪个测试取代——**历史记录可以有，但里面的名字不能指向空气。**

`just check` 全绿。

## 第十九轮：一次系统性的字段组合扫描，以及它翻出的两个缺陷，2026-12-05

上一轮从一个字段组合（`echo` + `json_object`）里找到缺陷。这一轮把那个办法**穷举**：把 completions
上每一个改变响应体的字段，逐个与 `json_object` 组合跑一遍。

### 扫描本身很短，结果直接给出两个缺陷

13 个组合里 12 个正常，`echo` 是上一轮已经修掉的。剩下一个是**新**的：

```text
logprobs=0  json=on  status=200 len=364
logprobs=1  json=on  status=200 len=386
logprobs=2  json=on  status=200 len=0     ← 空响应体
logprobs=3  json=on  status=200 len=0
logprobs=4  json=on  status=200 len=0
logprobs=5  json=on  status=200 len=0
logprobs=2  json=off status=200 len=714   ← 不带约束时正常
```

**200 加空 body**。这比一个 500 更难查，因为客户端无法把它和「连接被截断」区分开。

### 两个缺陷，链条比看上去长

定位过程记下来，因为它说明「先看到症状再猜原因」会走多远：

1. 用 `t.Fatalf` 拿不到信息，改成 `io.ReadAll` 看原始 body —— 确认真的是 0 字节。
2. 怀疑 panic 被 recover 吞了：把 `srv.log` 换成 `slog` 输出到 stderr —— **没有 panic**，
   访问日志老老实实写着 `status=200 bytes=0`。
3. 给 `writeJSON` 插一行 `fmt.Fprintf(os.Stderr, ...)` —— 它**确实被调用了**，status 是 200。
4. 于是问题在编码环节。把 `_ = ...Encode()` 改成失败就 panic —— 拿到真正的原因：

```text
json: error calling MarshalJSON for type *server.orderedLogprobs:
  server: encode logprob for "": json: unsupported value: -Inf
```

根因有两层：

- **`topAlternatives` 把被 mask 的 token 当成了「最可能的 token」**。约束把每个被禁止的 logit 设成
  负无穷，于是受约束的行里绝大多数是 `-Inf`；挑前 N 个时没有看这个值，`-Inf` 就进了候选列表，
  它的对数概率是 `-Inf` —— 一个 JSON 没法表示的浮点数。
- **`writeJSON` 把编码错误丢掉了**。它先写 200 状态头，再 `_ = Encode(body)`，于是编码失败时
  客户端收到的是一个「成功但什么都没有」的响应，而服务端一个字都没说。

### 修法与判据

**第一处**：`topAlternatives` 跳过 `-Inf` 的条目。注释里写清为什么：

> 被 mask 的 token 概率恰好是零，把它列成「最可能的 token」本身就是错的；它的对数概率还是
> JSON 编不出来的值，那正是「受约束 + 要 alternatives」这个请求空着返回的原因。

**第二处**：`writeJSON` 记日志。状态码已经发出去了，改不了，但**沉默不是可选项**：

```go
if err := json.NewEncoder(w).Encode(body); err != nil {
    slog.Error("encoding the response body failed", "status", status, "err", err)
}
```

判据：**一个已经开始写的响应，失败也要留痕。** 「反正状态码改不了」不是丢弃错误的理由——
那条错误正是下一个排查者唯一能拿到的线索。这一轮它花了四步才被找到，而如果当初就记了日志，
第一步的访问日志里就该有它。

### 两处测试，两处注入，其中一次抓的是「静默少量」

`internal/llama` 上加的单元测试断言两件事：被 mask 的条目**不在**列表里，而且列表**补满**到请求的
个数。第二条不是凑数——一个只过滤不补位的实现会返回比调用方要求的更少的 alternatives，那是另一种
静默的错误答案。两次注入各自命中：

```text
去掉 -Inf 跳过              → RED "a fully masked row produced [{0 -Inf} {1 -Inf}], want no alternatives"
把 continue 改成 break      → RED "got 0 alternatives, want 3: ... filled from the rest"
```

服务端那层另有一条 `TestWriteJSONReportsAnEncodingFailure`，注入「静默丢弃错误」→ RED
`"an unencodable body was served silently; the log says \"\""`。

### 这一轮的方法值得留成一条可复用的判据

**把字段两两组合扫一遍，比读代码找缺陷便宜。** 这次扫 13 个组合花的时间，比后面定位那一个缺陷短。
扫描写起来是十几行表驱动，而它一次给出完整清单：哪些组合正常、哪些报错、哪些静默出错。

判据补一条：**扫描要断言「成功时响应体确实可用」，不只断言状态码。** 那个 200 空 body 就是状态码
检查放过的地方——只看 `resp.StatusCode == 200` 的扫描会把它报成正常。

`just check` 全绿。

## 第二十轮：扫描换到 chat 端点，翻出一处参数名归错，以及一条早就写对的注释

上一轮的字段组合扫描是在 completions 上做的。这一轮换到 `/v1/chat/completions`，19 个组合里
18 个正常——上一轮修的 `-Inf` 问题在这里也不再出现，说明那个修复覆盖了 chat 路径。

### 缺陷：`tools` 被拒时，报的是 `chat_template_kwargs`

```text
{"messages":[…], "tools":[{…}]}
  status=400 param="chat_template_kwargs"
  msg="engine: cannot declare tools, because this model declares no chat template …"
```

调用方**没有发** `chat_template_kwargs`。客户端按 `e.param` 去高亮字段，会被指到自己请求里一个
不存在的字段上。同时消息以 `engine:` 开头——把内部包名报给了外部调用方。

两个症状同源，都在这段代码里：

```go
prompt, err := s.renderChatTurns(turns, tools, vars)
if err != nil {
	// The param is "chat_template_kwargs" because that is the only field whose value the
	// renderer rejects on its own; a tools refusal is what this server decides before
	// rendering, so it never arrives here.
	writeRequestError(w, 400, &paramError{message: err.Error(), param: "chat_template_kwargs", …})
```

**注释里的前提是假的**：`tools` 的拒绝正是渲染器抛的（`engine.ChatRenderer.RenderConversation`），
所以它确实「到这里」。一个共享的 `param` 常量配上一句「另一种情况不会来」的断言，两者互相支撑，
于是谁也没再检查。

### 更值得记的是：正确的做法就写在同一个函数的下面几行

`RenderConversation` 里处理 `vars` 的那一支（`tools` 的 return 之后隔 7 行），注释是这么写的：

```go
// No "engine:" prefix: the server turns this straight into the message of a 400,
// so the prefix would be the only place in that response naming an internal
// package. Measured against a live server, every other refusal in the same
// envelope reads as a sentence about the request.
```

**同一份论证、同一个文件、同一类错误，已经有人写过一遍了**，只是当时只修了自己那一支。这一轮做的
是把同一条规则应用到 `tools` 那一支。

判据：**修一处「这类消息不该带包名前缀」时，先搜同一个 emit 点还有谁经过它。** 那次修复留下的注释
恰好指出了这条转发路径，而 `tools` 就走在同一条路上。

### 测试的断言也是错的，而且是同一类错

`TestChatRefusesTheFieldsItValidates` 本来就在测这件事，但它断言的是

```go
if !strings.Contains(body, c.param) { … }
```

对整段响应体做子串搜索。`tools` 这个用例**加进去照样通过**——因为那条消息里提到了 tools，
`"contains tools"` 被解释用的句子满足了。这和 AGENTS.md 里那条「断言消息里的数据，不要断言模板文字」
是同一个错误的镜像：**断言了「出现过」，而该断言的是「就是那一个」。**

改成解码后比较 `e.Error.Param`，立刻红：

```text
param = "chat_template_kwargs", want "tools"
```

顺带把 completions 那一份同样的弱断言（`strings.Contains`）也换成字段比较，并给两处都加了一条
「消息不得以 `engine:` 开头」——它是外部读者无法据以行动的东西。

### 四处注入

```text
把 tools 分支的 param 改回恒为 chat_template_kwargs → RED "param = …, want tools"
把 "engine:" 前缀加回 tools 的消息               → RED "starts with a package prefix"
（改前）把 tools 用例加进弱断言的表                → 绿，这就是它没被发现的原因
```

第三行不是注入，是这一轮真正发生的事：**一条按子串通过的断言，在用例写进去的那一刻就已经失效了。**

### 一条要记住的：表驱动测试加用例，要先确认断言有能力区分

这次的顺序是反的——我先加了用例（绿），才去读断言发现它没有判别力。正确顺序是先问
「这个新用例如果实现错了，这条断言会红吗」，答不上来就先改断言。

`just check` 全绿。

## 第二十一轮：一轮没有产出的核对，以及它排除了什么，2026-12-05

上一轮的缺陷是从「字段组合扫描」里出来的。这一轮把那套办法铺开到别的面，**没有找到需要改的东西**。
按 AGENTS.md 的要求，没有产出的一轮要把排除了什么写清楚，否则下一轮会重复同一遍。

### 扫过的面与结论

| 面                       | 方法                                                   | 结论                                                |
| ------------------------ | ------------------------------------------------------ | --------------------------------------------------- |
| chat 端点 19 个字段组合  | 每个字段单独 + 与 `json_object` 组合                   | 18 正常；`tools` 的 param 归错已在上轮修掉          |
| usage 的两条传输是否一致 | 6 种形状（plain/budget1/json/stop/n2）分别跑阻塞与流式 | 6 种全部逐字段相等                                  |
| metrics 的计数恒等式     | 正常请求与 3 次取消各跑一遍，读 `/metrics`             | submitted=finished、按 reason 求和相等、cancel 计入 |
| models 端点              | 5 条路径 + 3 个错误方法                                | 200/404/405 都符合约定；`created: 0` 有写下理由     |
| 访问日志                 | 四类请求（400 字段错、404 模型、400 坏 JSON、200）     | 四类都记，字段齐全                                  |
| 请求体上限               | 三个端点各送 2 MB body                                 | 三个都是 413 `body_too_large`，文案一致             |
| CLI 的窗口预算算术       | `--max-tokens` 取 4093/4094/4095，配 fixture           | 4093 通过；4094/4095 都报「超出 4093」并说清两个数  |
| SSE 写入失败的处理       | 读 `eventWriter.send` 与 `newEventWriter`              | 每处不可达/忽略的分支都有实测理由，无需改           |

### 两个「看起来像缺陷、实际不是」的，值得记判断过程

**`"created": 0` 在 `/v1/models` 里。** OpenAI 那边是 Unix 时间戳，零看起来像没填。但代码里写明了理由：

> created is zero rather than a real timestamp because nothing here knows one: a GGUF file records
> no creation date, and the file's mtime is when it was copied rather than when the model was
> trained. Zero is the epoch, which is at least visibly "unknown" instead of plausible and wrong.

这是**「零值即未知」的显式选择**，不是漏填。判据：一个可疑的常量先看它旁边有没有理由；有理由且理由
成立，就不是缺陷。

**`genfixture /tmp/fx/m.gguf` 没写到那个路径。** 我以为参数是位置参数，实际是 `-out`，文档注释第一段
就写着 `go run ./scripts/genfixture -out /tmp/stress.gguf`。这条记下来是因为它属于**我误读工具**，
而那和工具错了在现象上一样：文件出现在预期之外的地方。

判据：**先读工具的用法，再断定它错了。** 这一轮我差点把它当成缺陷去"修"。

### 这一轮真正的产出：一条关于测试的判据

上一轮发现 `TestChatRefusesTheFieldsItValidates` 用 `strings.Contains(body, param)` 判断，而那个断言
在 param 归错时照样绿。这一轮把同一类断言在仓里数了一遍：

```bash
grep -rn "strings.Contains(body\|Contains(readBody\|Contains(w.Body" --include=*_test.go internal cmd | wc -l
# 64
```

64 处。逐个看下来**没有第二处是同一种失效**：其余断言的是调用方自己发进去的值（编码名、上下文长度、
块数），那些值不会「恰好」出现在解释性散文里，所以子串搜索对它们是有效的判据。

区别在这里：**断言一个「值」时子串是对的；断言一个「归属」（哪个字段、哪一方）时，必须比较那个字段
本身。** `Contains(body, "tools")` 问的是「出现过吗」，而问题是「就是 tools 吗」——两者在消息正文
提到该词时分离。

这条已经写进上一轮的记录；这一轮补上的是**范围的界**：仓里 64 处子串断言，属于「归属」性质的是
chat 与 completions 那两张 param 表，其余（编码名、上下文长度、块数、finish_reason 字面量）都是
「值」，不该动。**把一条判据无差别地铺到整仓，会把有效的断言改成噪音。**

复算这个界用两条命令：

```bash
grep -rn "strings.Contains(body\|Contains(readBody\|Contains(w.Body" --include=*_test.go internal cmd | wc -l
# 64
grep -rn "Error.Param" --include=*_test.go internal | grep -c "!="
# 41 —— 比较 param 字段本身的断言，本来就是主流写法
```

第二行是这次真正值得记的数：**41 处已经在比较 `param` 字段**，说明这条规矩在仓里早已是惯例，
漏掉的是那两张表。所以上一轮的修正不是「引入一条新规范」，是**把两处落伍的写法对齐到已有的 41 处**。

### 为什么下一轮不必再扫这些面

上表每一行都给出了方法和结论；这些面在**当前代码**上是干净的。下一轮若继续，值得换的不是另一个端点，
而是另一个性质——例如并发下的行为、或与真实 checkpoint 的数值对齐（`/models` 下有四份，上一轮没用到）。
`just check` 全绿。

## 第二十二轮：一条守卫承诺了它没有做的事，以及修它时又踩了同一个坑，2026-12-05

### 缺陷：AGENTS.md 说表外的包会报错，实际是静默跳过

硬约束那段一直写着：

> 新包必须加进 `layer` 表，否则守卫报「not in the layer table」而不是静默跳过

实测不成立。`TestInternalPackagesOnlyImportDownward` 的循环是

```go
for name, rank := range layer {      // 遍历的是表自己的键
```

**表里没有的包根本不会被访问**，而一个不被访问的包不可能被报成「不在表里」。那句 `not in the
layer table` 的错误分支只在**已登记**的包 import 了未登记的包时才触发，方向正好相反。

实测：新建 `internal/tmpprobe`，`import _ "github.com/pplmx/orbix/internal/llama"`，跑守卫——
**绿**。按任何读法那都是一条越级的边（tmpprobe 无级别，llama 是 7）。

这正是 AGENTS.md 自己在「守卫自己会失效」那节列的第一种形态：守卫还在跑、还是绿的，但它已经不看
原来那件事了。

### 修法：扫目录，而不是扫表的键

新增 `TestEveryInternalPackageIsInTheLayerTable`：读 `internal/` 下的目录，每个**有代码**的
包都必须在 `layer` 表里。实测它能抓住上面那个探针包。

两类目录要排除，都必须**具名**而不是靠推断，否则规则又会悄悄不覆盖真包：

| 目录                | 为什么不在规则内                                                                |
| ------------------- | ------------------------------------------------------------------------------- |
| `internal/arch`     | 只有 14 行 `doc.go`，自己的第一句就是「Package arch holds no code」             |
| `internal/gguftest` | 只被 `_test.go` 引用，给它排名等于让测试夹具进生产栈并逼 `architecture.md` 画它 |

第二条的排除不是信任，是**当场核对**：`productionImporterOf` 扫一遍 `internal/` 各包的非测试
import，一旦有人真的用了它，测试就报「豁免作废，请给它排名」。

### 修的过程里踩了同一个坑两次

`productionImporterOf` 第一版查的是

```go
want := module + "internal/" + target      // "github.com/pplmx/orbix/internal/jsongrammar"
```

而 `packageImports` 返回的是**裸包名**（`"jsongrammar"`）。于是查找永远为空，豁免检查**永远不触发**——
和它要修的那个缺陷是同一个形态：**一条看起来在做检查、实际上什么都没检查的代码。**

发现方式不是读代码，是注入：把 `jsongrammar` 加进豁免表并从 `layer` 里删掉（`server` 生产代码确实
import 它），跑测试——**绿**。这不该是绿的。打印中间值才看到 `importer=""`。

判据：**新加的检查必须做一次「它应该报错」的注入，而且要看它真的报了错。** 这一轮如果不是那一步，
我交上去的就是一条和原缺陷同类的新缺陷。

（第一次注入还选错了对象：我先试把 `kernel` 加进豁免表，而 `kernel` 本来就在 `layer` 里，循环在
豁免分支之前就 `continue` 了。选一个**同时**满足「不在表里」与「被生产代码 import」的包才有意义。）

### 顺手改掉了 AGENTS.md 里的一句历史叙述

修完之后我在 AGENTS.md 那句约束后面写了「这条是 2026-12-05 补的：在那之前……」——**AGENTS.md 自己
的规则明确禁止改动历史**（「`git log` 是权威」）。`TestCommentsDoNotNarrateTheirOwnHistory` 只管
`.go` 注释、不管 Markdown，所以它没拦我。

改成把约束本身写清楚：

> 两条都需要——只遍历表自己的键时，表外的包整条规则都碰不到。

这是「把约束提出来」而不是「删掉那段话」，正是那节给改写的判据。

`just check` 全绿。

## 第二十三轮：同一形态换个地方，一个整页没人检查，2026-12-05

上一轮的缺陷是「守卫只遍历自己的表」。这一轮去别的守卫里找同一形态，找到一处，但形状不同：
不是遍历错了集合，而是**集合本身漏了一个文件**。

### 缺陷：`CHANGELOG.md` 不在链接守卫的输入里

`TestMarkdownLinksResolve` 的输入来自两处：

```go
for _, name := range []string{"AGENTS.md", "README.md", "CONTRIBUTING.md"} {   // 硬编码
filepath.WalkDir("docs", ...)                                                  // 递归，不会过期
```

`docs/` 那一半用 WalkDir，新页面当天就被覆盖。根目录那一半是**手写清单**，而 `CHANGELOG.md`
不在里面。它今天没有链接，所以什么都没坏——但「没有链接可坏」和「从来没看过」在这个守卫眼里
是同一个状态。

实测：在根目录新建 `PROBE.md`，正文写一个指向不存在文件的 Markdown 链接，`TestMarkdownLinksResolve` **绿**。

这不是猜的缺口：`go test` 的输出里没有任何一行提到 PROBE.md，而探针文件确实在磁盘上。

### 修法：加一条守清单本身的守卫，而不是逐个补清单

补 `CHANGELOG.md` 进清单只修今天的这一处；下一个根页面还会漏。所以加的是
`TestMarkdownLinksResolveCoversEveryRootPage`：

1. 读仓库根目录下**所有** `.md`；
2. 从 `TestMarkdownLinksResolve` 的源码里**读出**它实际用的清单（不是抄一份）；
3. 要求每个根页面要么在清单里，要么在 `noLinkCheckNeeded` 里**并写明理由**。

第 2 条是关键：如果这条新守卫自己再写一份清单，它就会以同样的方式过期——**两份清单各自烂各自的**。
读源码的写法让「清单」只有一个来源，新守卫只是要求它完整。

第 3 条让「这个页面不需要检查」变成一个**写在纸上的决定**，而不是一次沉默的遗漏。`noLinkCheckNeeded`
现在是空的（每个根页面都检查），但它存在，所以下一次要豁免时有地方可写。

### 三处注入

```text
不放 CHANGELOG.md 进清单（新增守卫）        → RED "CHANGELOG.md is in neither ... 的 list nor noLinkCheckNeeded"
把 CHANGELOG.md 加进清单后再给它加坏链接     → RED，报出「CHANGELOG.md links to …」、「which does not exist」
豁免机制：从清单删掉但放进 noLinkCheckNeeded → 绿（豁免生效，且必须写理由）
```

第二条是这次真正的收获：**修之前**同一条坏链接是绿的，**修之后**是红的。这是判定「缺口是否真实」的
唯一办法——不是读代码推，是把坏数据放进去看它响不响。

### 另外两个同样硬编码清单的守卫，这次没动

`TestDocShellBlocksParse` 与 `TestDocFileLineCitationsResolve` 的根页面清单也不含 `CHANGELOG.md`。
没动它们，因为**先量了有没有实际后果**：

```text
$ grep -c '^FENCE' CHANGELOG.md        # 0, with FENCE replaced by three backticks
$ grep -c '第 [0-9]* 行' CHANGELOG.md   # 0
```

两样都是 0，所以这两个守卫今天漏掉的是一个空集合。而链接守卫漏掉的是**可能的**链接，并且那种遗漏
已经用探针证实会静默通过。

判据：**同一形态在多处出现时，先量每一处的实际后果，再决定改哪些。** 三处都「补上」听起来一致，
但其中两处只增加一次文件读取，而第三处堵的是一个已证实的洞。写下来的差别比动作本身重要——
下一个人看到清单仍然不一致时，会知道那是量过的，不是漏的。

`just check` 全绿。

### 写这一节时，它自己被两条守卫拦了两次

记下来是因为它比这一轮的修复更能说明守卫在起作用。

**第一次**：那一节里我写了一段 `grep -c '^```' CHANGELOG.md` 放在 bash 代码块里。**三个反引号出现在
代码块内部**，于是代码块提前结束，剩下半行变成 Markdown，`TestDocShellBlocksParse` 报
`has a ```bash block that bash cannot parse`。

**第二次**：为了说明「新建一个带坏链接的页面」，我把它写成了一个 Markdown 链接的样子——即使
它在反引号里，`TestMarkdownLinksResolve` 仍把它当链接并报 `links to nope.md, which does not exist`。

两次都是**描述一个缺陷的文字，触发了同一个缺陷的检测器**。这不是巧合：守卫的模式匹配的是语法形态，
而我在文档里写语法形态时没有想它会先被解析一遍。

判据：**在档案里演示一个坏例子时，要么描述它而不是复现它，要么确认它落在不会被解析的位置。**
这条档案自己的两次失败是最好的例子——比抽象地说「注意转义」具体得多。

## 第二十四轮：连续第三轮，「一页没人检查」，这次是 README，2026-12-05

第二十二轮是表外的包、第二十三轮是清单外的根页面。这一轮是 `docFiles` 里的排除理由——
同一个母题第三次出现，所以先把它命名：**一条检查的输入决定了它的覆盖，而输入的边界很少被检**。

### 缺陷：README 引用了一个可以被改名的测试，而没人检查

`docFiles` 给 `TestDocsCiteRealTestNames` 提供要扫的文档，它的注释写着：

> CONTRIBUTING.md is not included: it names recipes rather than tests

只讨论了 CONTRIBUTING.md，README.md **从头到尾没被提起**——它既不在清单里，也不在「为什么不在」
的理由里。而 README 第 65 行确实引用了一个测试名：

```text
This list is checked rather than remembered: `TestReadmeCompatibilityListNamesRealFields` reads it
```

实测：把这个测试改名，README 仍指着旧名字，按旧名去 `grep` 定义处返回空，
`TestDocsCiteRealTestNames` **绿**。读者按 README 说的去看看那条检查，会得到一个不存在的名字。

### 修法

1. 把 README 加进 `docFiles`。验证：改名后守卫现在报
   `README.md cites … which no _test.go file defines`。
2. 加 `TestEveryDocPageCitesOnlyRealTests`：任何**不在**清单里的根页面，只要它引用了测试名就失败。

第 2 条是把「为什么这一页不在清单里」从**断言**变成**被测的命题**。原来那句
「CONTRIBUTING.md names recipes rather than tests」是关于文件内容的判断，而文件内容会变——
变了之后，那一页既没人检查、理由本身也已经是假的，两件事都不会有人知道。
现在往 CONTRIBUTING.md 里写一个测试名会立刻失败，那一刻正是把它挪进清单的时机。

两次注入各自命中：

```text
把 README 引用的那个测试改名                        → RED（改前：绿）
往 CONTRIBUTING.md 里写一个不存在的测试名          → RED "cites … but is not in docFiles"
```

### 三次同形缺陷，值得提炼成一条判据

| 轮次 | 检查的输入       | 漏掉的东西                                    |
| ---- | ---------------- | --------------------------------------------- |
| 22   | `layer` 表的键   | 表外的包                                      |
| 23   | 根页面硬编码清单 | `CHANGELOG.md`                                |
| 24   | `docFiles`       | `README.md`（且它的排除理由根本没被写下来过） |

三次的共同点：**检查本身的代码是对的，错的是它拿到的集合**。而集合的边界通常写在一句话里
（`for _, x := range 某个表`），那句话没有任何东西守着。

判据：**写一条遍历某个集合的检查时，同时写下「这个集合必须包含什么」，并让某个测试去核它。**
「遍历表里的每一项」不隐含「表是全的」；「glob docs/*.md」不隐含「所有页面都在 docs/ 下」；
「这个文件不用检查」是一句会过期的断言，不是事实。

这一轮 README 那处尤其能说明问题：它的注释讨论了 CONTRIBUTING.md 的排除，**却没提 README
一句**——读者会以为清单已经考虑过所有根页面，实际只是漏了一个没被想起来的。

`just check` 全绿。

## 第二十五轮：用仓库自己的 mutate 复核前几轮的修复，一个存活变异是「真的测不了」，2026-12-05

前几轮修的 `jsonformat.go` 改了三处行为。这一轮用 `just mutate`（仓库自带的变异工具）复核，
看那些修复是否真被测试锁住，而不是只被我自己挑的那几条注入锁住。

### 结果与判读

```text
$ just mutate internal/server/jsonformat.go ./internal/server
  line 132: caught
  line 138: SURVIVED -- no test notices this flip
1 of 2 survived
```

第 132 行（`wantsJSON` 的空输入返回 `false`）被抓住。第 138 行——同一个函数的
**unmarshal 失败返回 `false`**——翻转后整套测试仍绿。

按 AGENTS.md 的判据，存活变异是**待查**不是结论：要么是测试缺口，要么是等价变异/不可达。
于是查它可不可达：

```go
checkJSONObjectResponse(req.ResponseFormat)   // server.go:1090 / :1232，先跑
...
jsonMode: wantsJSON(req.ResponseFormat)        // server.go:1130 / :1280，后跑
```

两个 handler 都是这个顺序，而 `checkJSONObjectResponse` 已经拒绝了「非对象」「type 不是字符串」
「type 不认识」——所以 `wantsJSON` 跑到 `json.Unmarshal` 那一行时，`raw` 要么是空、要么能解析。
**那个 `return false` 对任何请求都不可达。**

实测佐证：四种畸形 `response_format` 走 HTTP，全部在 `checkJSONObjectResponse` 就 400 了，
没有一个到达 `wantsJSON`。

### 处理方式：写清为什么没有测试，而不是补一条假的

这正是 AGENTS.md 说的那种情况——「有些改动在测试层面不可观测，这时不要写一条通过但无判别力的测试，
改为在代码注释里说明为什么没有测试」。所以补的是注释，不是测试：

> 两个 `false` 返回从请求路径够不到。两个 handler 都先跑 `checkJSONObjectResponse`…
> 它们留着是因为这个函数也被测试调用，将来可能被某条跳过检查的路径调用；一个假定输入合法的版本
> 会在 `"type":123` 上 panic。

**没有删掉那两个分支**：编译器和可达性都能证明今天够不到，但「今天够不到」与「该删」是两件事——
AGENTS.md 在第六轮记过同一条（`splitDigitsFromRight` 的两个 bool 参数）。这里的理由更弱一些，
所以写明了它有多弱：留着是为了将来可能出现的调用方，不是为了今天的请求。

### 一个自己踩的坑：注释里又写了行号

第一版注释写的是「`just mutate` reports the unmarshal-error return (\"line 138: SURVIVED\")」。
**行号**。而第十七轮刚把两处行号引用改成函数名，理由是「坐标随任何编辑失效」——我这句注释
自己就带了一个坐标，下一次在这个函数上面加一行就会变成假的。

改成按位置描述：「the unmarshal-error return in this function」。判据不用重新发明，第十七轮那条
就够：**引用另一处代码按名字，不按坐标。**

（顺带：`just mutate` 的输出本身是带行号的，那是**一次运行的记录**，不是文档里的指针——引用
它的结论时不抄它的坐标。）

`just check` 全绿。

## 第二十六轮：把 mutate 铺到主要包上，48 个变异里 3 个存活且都已写明理由，2026-12-05

上一轮对着 `jsonformat.go` 跑了一次 `just mutate`。这一轮跑遍所有带布尔返回的非测试文件，
目的是回答一个只有这个工具能回答的问题：**前几轮修的、以及一直没动过的那些判断，是否真的被测试锁住。**

### 全部结果

| 文件                            | 站点 | 存活              |
| ------------------------------- | ---- | ----------------- |
| `internal/server/server.go`     | 20   | 2                 |
| `internal/engine/engine.go`     | 12   | 0                 |
| `internal/llama/prefix.go`      | 6    | 0                 |
| `internal/server/logprobs.go`   | 4    | 0                 |
| `internal/server/embeddings.go` | 2    | 0                 |
| `internal/engine/embed.go`      | 2    | 0                 |
| `internal/server/jsonformat.go` | 2    | 1（上一轮已处理） |

`internal/server/tools.go`、`internal/llama/forward.go`、`internal/llama/batch.go` 报
「no boolean returns」——前向与 kernel 路径是数值计算，本来就没有布尔判据，这不是缺口。

**调度器的 12 个判断和前缀索引的 6 个全部被抓住**，这两处是「改变一处就会静默出错」的地方，
所以这个数字值得记：它们不是靠覆盖率支撑的，而是靠断言真的有判别力。

### 两个存活点，代码里早就写明了理由

```text
server.go  line 2114  return false   (streamChoices 里 select 的 <-done 分支)
server.go  line 3652  return false   (eventWriter.send 里 json.Marshal 失败)
```

两处都各有一段注释，写明它是不可达的、以及为什么。2114 那段原文：

> `done` is closed only once the drain loop above has set broken, and from then on it stops calling
> writeItem, so no emit is in flight to observe it. Measured -- this line has 0 executions over the
> whole package's tests, and flipping it to `true` leaves every test green.

3652 那段：「maps of strings, ints, nils and nested maps of the same, none of which can fail to
encode」。

**我没有直接采信注释。** 两处各做了一次独立注入：

```text
2114 改 true → go test ./internal/server/  → ok（存活，与注释一致）
3652 改 true → go test ./...               → 0 个包 FAIL（存活，与注释一致）
```

判据：**注释声称一个分支不可达时，注入一次确认它确实不被观察，比读注释快，也比读注释可信。**
这两条注释是之前某轮写的，写的时候大概也这么验过——但「当时验过」和「现在仍然成立」之间隔着
几次重构，而注释不会跟着代码一起被重验。

### 这一轮改变了什么

代码一行没改。产出是**一份可复算的证据**：七份剖面合计 48 个布尔判据，45 个被测试锁住，3 个是
有写明理由、并经独立注入确认的不可达分支（`server.go` 两个、`jsonformat.go` 一个）。这类结论平时只能靠「应该有测试吧」，这一轮给了它一个数字和一条命令：

```bash
just SCOPE=all mutate internal/server/server.go ./internal/server
```

`SCOPE=all` 是必要的：默认的 `pkg` 只跑单包测试，而 `server` 的判断有多处是由 `engine` 和
`internal/arch` 的测试间接覆盖的，窄范围跑出来的存活数会偏高。

## 第二十七轮：`mutate` 看不到比较运算符，手工补扫出两个真缺口，2026-12-05

### 工具的边界

上一轮把 `mutate` 铺遍了主要包。这一轮先读它是怎么找站点的：

```bash
sites=$(grep -nE '^\s*return (true|false)$' "$src" | cut -d: -f1 || true)
```

**只找 `return true/false`。** 比较运算符一个都不碰——而 `>=` 与 `>` 差一格正是本仓库踩过两次的
缺陷形态（第二轮的 embedding 窗口、第四轮的行号）。工具的覆盖边界决定了它的结论边界，
所以这一轮手工补扫。

### 扫法与结果

用一条正则找出「长度/位置与一个上限比较」的站点，挑出与 `ContextLen`、`MaxTokens`、`maxActive`、
`limit` 相关的九个——那是改变一格就会静默出错的地方。逐个翻转后跑 `./internal/engine/
./internal/server/`：

| 站点                                      | 失败测试数 |
| ----------------------------------------- | ---------- |
| `engine.go` 窗口 `pos >= ContextLen`      | 3          |
| `engine.go` 预算 `out >= MaxTokens`       | 3          |
| `engine.go` 提示词 `len > ContextLen`     | 2          |
| `engine.go` 第二处预算                    | 1          |
| `embeddings.go` 输入 `len > ContextLen`   | 1          |
| `server.go` 提示词 `>= ContextLen`        | 1          |
| **`embed.go` 队列 `embeds >= maxActive`** | **0**      |
| **`policy.go` 准入 `ready <= limit`**     | **0**      |

七个被锁住，两个没有。

### 缺口一：`policy.go` 的准入快路径

`admit` 在「这一轮装得下所有请求」时直接返回输入，不排序。翻转成 `len(ready) < limit` 后，
**恰好装满时**会走排序分支，返回顺序按优先级而不是按 id。

我先怀疑这是等价变异（排序后的结果相同），于是写了个探针：

```text
原始：        ids 1,2（所有策略）
翻转成 <：    fair → ids 2,1
```

**不是等价的**。而 `Pump` 在 `admit` 之前刚用 `sortByID` 排过序，注释写明那是为了
「deterministic order keeps runs reproducible」。这个翻转让那一轮的解码顺序变成任何策略都没选过的
顺序。

为什么没人发现：**现有五个 `admit` 测试全部用 `limit < len(seqs)`**，没有一个走到快路径。
补的测试显式用「两条请求、上限 2」，并让两条的优先级不同——**相等的话，排序恰好保持原序，
断言就分不出快路径和慢路径**。

### 缺口二：embedding 队列的上限

`Embed` 在入队前检查 `len(e.embeds) >= e.maxActive`。翻转成 `>` 后队列能装 `maxActive+1` 个。
整套测试绿——因为要把队列填满，需要一个**不跑 pump** 且连调两次 `Embed` 的场景，而现有测试没有。

补的测试这么做，但第一版**挂住了**：上限错了就不拒绝，而是入队，然后等一个永远不来的 pump。
超时后测试进程被杀，输出的是一堆 goroutine 转储，不是「上限错了」这句话。

改成在 goroutine 里调用 + `select` 5 秒超时，失败消息直接说：

```text
second Embed neither returned nor was refused within 5s: it was admitted past a full queue
(MaxActive 1, queued 2) and is now waiting for a pump that never runs
```

这与第十四轮那条同源：**超时不是断言**。一个在错误实现下挂起的测试，和一个通过的测试一样没用。

### 两个判据

1. **工具的覆盖范围就是它结论的范围。** `mutate` 找 `return true/false`，所以「全部 caught」
   这句话只对布尔返回值成立。写结论时要把范围说出来，否则下一个人会以为比较运算符也验过。
2. **给「快路径 / 慢路径」写测试时，输入必须让两条路给出不同结果。** 优先级相等的两条请求
   在排序后恰好保持原序，那种输入下这个测试永远绿。

`just check` 全绿。

## 第二十八轮：一次把「外层超时」当成「存活」的扫描，以及它推翻的结论，2026-12-05

### 扫描

上一轮扫了「长度 vs 上限」的比较。这一轮扫 `len(x) == 0` 这一类相等判断，共 41 处，
挑出与其对应函数的核心语义相关的七个逐个翻转，看测试抓不抓得住。

### 第一遍跑出来的结论是错的

脚本长这样：

```bash
n=$(timeout 500 go test -count=1 ./internal/engine/ ./internal/server/ 2>&1 | grep -cE "^--- FAIL")
[ "$n" -eq 0 ] && echo "SURVIVED"
```

结果报 `engine.go:419` 与 `policy.go:111` 存活。**两个都是误报**，原因有两个，各自都值得记：

**第一个：包的默认超时比 shell 的 `timeout` 长，于是外层先杀，留下空输出。** 有一个变异让
测试跑不完（把 `len(req.Prompt) == 0` 翻成 `!= 0`，空 prompt 检查失效后某个用例一直等不到泵）。
shell 的 `timeout 500` 那是外层；`go test` 自己的默认上限是 10 分钟，不会先到。进程被外层杀掉时
一个字节都没写，`grep -c "^--- FAIL"` 得 0 —— 脚本把「什么都没输出」读成了「没有失败」。

（单个包加 `-timeout 90s` 重跑同一个变异：exit 1、9 条 FAIL、`panic: test timed out after 1m30s`。
也就是说它**本来就会失败**，只是需要 `go test` 自己的超时先触发，而不是外层的。）

判据：**「没有 FAIL 行」不等于「测试通过」。通过的唯一判据是退出码为 0。**
`go test` 自己的非零、`timeout` 的 124、构建失败、panic，全都是「抓住了」，都不该算存活。
更准确地说：**外层 `timeout` 杀掉进程时得到的空输出，是「没测完」，既不是通过也不是失败**——
它必须在扫描里被单独计成一类，否则它会伪装成最安静的那种结论。

**第二个是同一个根因的另一种表现。** 完整包测试在负载下本来就慢，外层 `timeout` 一截断，
结果又是「空输出 → 0 条 FAIL → 看起来存活」。改成 `go test -timeout 300s` 并把 shell 的
`timeout` 放宽到它之上，**两者不能同值**——外层先到就会截断内层本来会写出的诊断，
而那份诊断恰恰是判据。

### 用退出码重跑，两处都被抓住

```text
internal/engine/engine.go:419 caught (exit 1)     TestSubmitRejectsBadRequests
internal/engine/policy.go:111 caught (exit 1)     15 个准入相关的测试同时红
```

`policy.go:111` 尤其典型：它是 `admit` 的空输入检查，翻转后**15 个测试同时红**——
这样一个明显的结论，在第一遍里被读成了「存活」。

### 这推翻了什么

这一轮原打算报告「两个边界零覆盖」，并给它们补测试。**没有补，因为没有缺口。**
如果按第一遍的结果行事，我会写出两条锁住错误行为的测试，并在一份已经写明「哪些边界没有守卫」
的档案里再添两处假的。

判据补一条：**报「存活」之前，先确认那次运行真的跑完了。** 一个更机械的版本——
把判定写成退出码，而不是对输出做模式匹配；输出模式会漏掉「什么都没输出」这一种。

### 这一轮的真实产出

不是代码，是一条测量方法：**变异扫描的判据必须是进程退出码，且内外两层超时不能同值。**
这条与本仓库已有的几条同源（第十四轮「超时不是断言」、第十九轮「扫描要读 body 不只读 status」），
但那一轮说的是**测试**里的超时，这一轮说的是**扫描**里的超时——后者更隐蔽，因为扫描的输出
是给人读的摘要，而摘要是脚本自己算出来的。

`just check` 全绿。

## 第二十九轮：把手工扫描做成配方，它立刻找出两个边界缺口，2026-12-05

前两轮各手工扫了一次比较运算符，两次的方法都只写在散文里，无法复现。这一轮把它做成
`just mutate-cmp`，然后用它扫。

### 为什么需要新配方而不是改 `mutate`

```bash
sites=$(grep -nE '^\s*return (true|false)$' "$src" | cut -d: -f1 || true)
```

`mutate` 的站点是这一行。比较运算符不在其中，而 `>` 与 `>=` 差一格正是本仓库踩过两次的形态。
新配方翻的是 `>`↔`>=` 与 `<`↔`<=`：**这两对只在相等时不同**，所以存活恰好意味着「没有测试把值放在
边界上」——那正是值得知道的性质。

同时给两个配方都加了 `go test -timeout 120s`。原因在第十六轮记过：外层 `timeout` 杀掉进程时输出为空，
而按输出做模式匹配的扫描会把它读成「存活」。让 `go test` 自己的超时先到，它就会像任何失败一样被
计成 caught。

### 第一版配方有缺陷：一行翻两个运算符

第一版用 sed 链把一行里所有 `>`/`>=` 都翻掉。对 `id < 0 || int(id) >= v` 的结果是
`id <= 0 || int(id) > v`——**两处同时改**。于是：

- 我已经为 `>=` 那半边写了测试，配方仍报 SURVIVED，因为 `<` 那半边先红了；
- 而一个真的缺口（`id <= 0` 会拒绝 token id 0）被这个双变异掩盖了。

改成按位置只翻第 n 个运算符，站点从「行号」变成「行号:第几个」。重跑同一文件：

```text
line 233 op 1: SURVIVED     ← id < 0 改成 id <= 0
line 233 op 2: caught       ← int(id) >= v 改成 >，我的测试抓到了
```

一个双变异拆成两个单变异，两个都变得可判读。

### 拆开之后找到的两个真缺口

**一、token id 恰好等于词表大小，返回 500 而不是 400。** `>=` 改成 `>` 后该 id 被放行，
前向于是索引到嵌入矩阵外，panic 被 recover 成 500。原有测试用的是 `999999999`——
`>=` 与 `>` 都会拒绝它，**那条断言分不出两者**。

**二、token id 0 被拒绝。** `< 0` 改成 `<= 0` 后，`[[0]]` 答 400。0 是任何词表里的第一个 id。
这一条更值得注意：它不是「边界差一格」，而是**下限被写成了上限的形状**，而没有任何测试在 0 附近取值。

两条都补了测试，并各自注入确认会红。

### 剩下的那一个存活是等价的

`dim < len(v)` 改成 `<=` 后，`dim == len(v)` 会多走一次 `truncateAndNormalize`。实测该函数对已经
单位化的向量是逐位恒等的（`[0.6 0.8]` → `[0.6 0.8]`），所以输出相同。**等价变异，不补测试。**

最终 `internal/server/embeddings.go` 七个站点：一个等价存活，六个被抓住。

`just check` 全绿。

## 第三十轮：修正上一轮的归因，并补上 Gemma 2 的窗口缺省，2026-12-06

### 先说修正

上一轮同一位置写的是「`SCOPE=all` 报 0 存活是假的，因为 `internal/arch` 的行数守卫抓住了每个变异」。
**归因是错的。** 复核：

```text
干净树上把 sliding_window > 0 翻成 >= 0
  go test ./internal/arch/   -> ok（24s，不红）
  go test ./...  连跑三次     -> 每次 exit 0
```

翻转不改变行数，行数守卫本来就不该红。当时它红，是因为**我正在同时改
`docs/architecture-review.md` 的行数**：文档已经写成新测试加完后的值，而测试还没加进去。
红是编辑造成的，不是翻转造成的。

判据：**跑变异扫描期间不要同时编辑文档。** 树上的文档守卫把「文档说 N 行」与「实际 N 行」比较，
改文档正好打破它，而它的失败经 `./...` 合并后会读成「这个变异被抓住了」。

上一轮加的「打印是哪个包抓住的」仍然有用——正是它让这次错误可见，只是当时我把可见的现象解释错了。

### 按正确方式找到的真缺口

干净树上重扫 `internal/llama/config.go`，`sliding_window`（600 行）存活。查下去是真缺口：

```go
if v, ok := f.Get[int](arch + ".attention.sliding_window"); ok && v > 0 {
    cfg.WindowLen = v
} else if p.spec.defaultWindow > 0 {
    cfg.WindowLen = p.spec.defaultWindow   // Gemma 2 的 4096
}
```

翻成 `>= 0` 后，文件里显式写 `sliding_window = 0` 走第一支、把 `WindowLen` 赋成 0，于是
**`defaultWindow` 那一支永远走不到**。对 Gemma 2，一个写了 0 的文件就从「4096 的滑动窗口」变成
「无窗口」。

没人发现是因为：现有窗口测试用的是 `llama` 和 `mistral`，**这两个架构的 `defaultWindow` 都是 0**——
这条分支从来没被任何测试执行过。

补的 `TestLoadConfigGemma2WindowComesFromTheArchitecture` 跑两种输入（键缺失、键显式为 0），
都必须得到 4096。注入翻回 `>= 0` → RED，报
`WindowLen = 0, want 4096: Gemma 2's window is part of the architecture`。

写这条测试时踩了一个坑：直接 `replaceKey` 把架构改成 gemma2 会报 `missing gemma2.embedding_length`
——**每个键都带架构前缀**，换架构要重写前缀而不只是改值。照 `TestLoadConfigMistral` 的写法用
`strings.CutPrefix`。

### 剩下的五个存活，逐条看过

```text
expert_count > 0            改 >= 0 → 0 与「不写」等价，都是缺省值
expert_used_count > 0       同上
cfg.Experts > 0（566 op1）  同上，是那条上限检查的外层守卫
sliding_window_pattern < 0  改 <= 0 → 0 已在上面被当作「未声明」处理
c.WindowLen > 0（980）      同上，赋值后的读回判断
```

五条都是「0 表示未设置」这一族：翻成 `>=`/`<=` 只影响「显式写 0」，而 0 在语义上就是缺省值。
**等价变异，不补测试。** 各自实测 `go test ./internal/llama/` 都是 0 个失败。

`expert_used_count > expert_count`（566 **op2**）不在存活名单里——它被三个测试抓住。按位置区分
运算符因此是必要的：同一行的两个运算符结论相反。

### 最终

`SCOPE=pkg` 下 24 个站点：19 个被 `internal/llama` 自己的测试守住，5 个等价存活。
这一轮新增两个测试（`rope.dimension_count = 0`、Gemma 2 窗口缺省），都已注入验证。

`just check` 全绿。

## 第三十一轮：README 的镜像 tag 落后一个发布，两个守卫都盯着错的那件事，2026-12-06

这一轮从「哪个说法没人核对」入手，而不是从覆盖率或变异扫描的清单入手。第一处就在 README 的
容器一节：

```bash
docker run --rm -p 8080:8080 \
  ghcr.io/pplmx/orbix:0.3.0 \
  serve --model /models/your-model.gguf
```

`v0.4.0` 已经打了 tag（`adaec38`），而这里还写着 `0.3.0`，下面那句 `Tags are` 同样落后。

### 为什么两个守卫都没红

README 的这个 tag 有两条守卫，**两条都绿**：

1. 早先那条守卫问的是「这个 tag 存在吗」。`v0.3.0` 存在，所以绿。
2. `TestReleaseWorkflowProducesTheTagsReadmePromises` 拿 README 的 tag 与
   `[]string{"0.3.0", "0.3", "latest"}` 比——**那份字面量就是 README 自己那句话的副本**。
   两边一起过期，比较当然相等。

在 `v0.4.0` 那个 tag 上直接复现（`git worktree add /tmp/orbix-v040 v0.4.0`）：

```text
74:  ghcr.io/pplmx/orbix:0.3.0 \
1168:	for _, want := range []string{"0.3.0", "0.3", "latest"} {
ok  	github.com/pplmx/orbix/internal/arch	0.016s
```

也就是**整个 `v0.4.0` 生命周期里，README 都指着一个旧镜像，而套件全绿**。

### 存在 ≠ 最新

第一个守卫的判据本身弱了一半。「tag 存在」只挡住 `manifest unknown`，而 tag 过期的坏处不同：
命令**能跑**，只是读者拿到的是一年前的发布。它能跑，所以没人来报——比报错更糟。

改成与**最新** tag 比，并让另一个守卫从 `git tag` 推导那两个版本号，只把 `latest` 留作字面量
（它才是 `release.yml` 的 semver pattern 真正固定下来的东西）。

注入验证，两处都红：

```text
README.md lists tags [0.3.0 0.3 latest] but not "0.4.0", which the newest tag v0.4.0 makes
  the release configuration produce
README.md's container example pulls v0.3.0, and the newest tag is v0.4.0. An old tag still
  resolves, so a reader gets a working command that is one release behind ...
```

这里要记的是判据：**一致性守卫挡不住「一致地错」**。第 2 条守卫守的是「README 与 release.yml
说的是同一件事」，而它比的那一侧是 README 的副本，于是两边一起错。改成从 tag 列表推导之后，
它才变成不变量（「这个 tag 必须是最新的那个」）。

### 改名连带的一串

那条守卫从「存在」改成了「最新」，名字也跟着从 `...IsARelease` 改成 `...IsTheNewestRelease`。名字撒谎的守卫比
没有守卫更糟，所以改名字而不是改代码。

`TestDocsCiteRealTestNames` 立刻报出四处 `docs/engineering-notes.md` 的旧名引用。这正是它该抓的：
改了代码没改文档。三处代码注释里的引用也一起改了。

### 顺手：`jsongrammar` 的三个边界，以及一段死代码

同一天稍早，`just mutate-cmp internal/jsongrammar/mask.go internal/jsongrammar` 报 7 个站点里 6 个
存活。逐个读：

- **`Allowed` 的三条边界**（`id < 0`、`int(id) >= len`、`after < 0`）：现有测试全用词表内、
  budget > 0 的输入，边界上没有任何值。补 `TestAllowedAndAcceptGuardTheirArguments`，三处全红。
  其中 `>= len` 那一条翻成 `> len` 是**越界 panic**，不是错误答案。
  这里有个细节：`vocabFrom()` 的第 0 个 token 发的是 NUL 字节，任何 JSON 位置都不接受它，所以
  「拒绝 token 0」看起来是对的。换成 `[][]byte{{'{'}, {'}'}}` 才让 `id <= 0` 这个 flip 可见。
- **`Accept` 的同两条边界**：同样没有测试。补进同一条用例。
- **`canFinishHere` 是死代码**：它的 `after != 0` 分支只被 `n < 0 && after == 0` 调用，永远走不到；
  `Finish() != nil` 与 `MinClose() < 0` 是同一件事（`MinClose` 就是 `len(Finish())`）。
  我的新测试补上之后，删除整个函数，`go build ./...`、`jsongrammar`、`server`、`engine` 全绿。

第二条论据没有靠读代码下结论：跑 20000 个随机 `State` 验证 `MinClose() == -1 ⟺ Finish() == nil`，
零反例。判据是「删掉再跑」，不是「我觉得它没用」。

补的测试 `TestMaskRefusesAStepThatLeavesAnUnfinishableState` 覆盖的是**真正成立的那条规则**：
半个字符（`0xE4` 后面还差两个字节）在 `after == 0` 时必须拒绝。注入「删掉第二支」与
「`after == 0` 翻成 `after != 0`」都红。

`State()` 从 0% 到 100%：它唯一的调用点在 `Fatalf` 的消息里，绿色运行永远到不了——诊断代码是
最容易烂在无人处的东西。补 `TestStateDescribesTheMasksPosition` 断言它说的是真话（起始、
中途、完成、`Reset` 之后）。

### 剩下的两个存活，逐条读了

```text
line 93 op 1  n >= 0 → n > 0     n == 0 时两条路都 return true，等价
line 95 op 1  after == 0 → after <= 0   上一行已拒绝 after < 0，等价
```

两个都是等价变异，不补测试。这与前几轮记的是同一类：**存活不是缺陷，是要读的那个问题。**

### 最终

- `just check` 全绿，`just docs` 无问题，`just hooks` 全过。
- `internal/jsongrammar`：代码 852 行 / 29 个函数 / 测试 917 行，测试/代码 1.08。
- 规模表按 `go run ./scripts/count.go -table` 重算，`871 个函数` 两处也改成 870。

## 附带发现：两个门禁同时跑会互相破坏，因为 check-guard 在被测文档上就地改，2026-12-06

跑 `just isolate` 与 `just test-race` 时两个都红了，报的是同一个测试的不同子用例：

```text
TestCheckGuardRecipeReportsBothVerdicts/GREEN_when_the_guard_does_not_read_that_claim
  exited 2, want 1   (isolate)
TestCheckGuardRecipeReportsBothVerdicts/RED_when_the_guard_notices
  exited 1, want 0   (race)
```

**两次的结论相反**——一处 GREEN 报成 RED、一处 RED 报成 GREEN。分开跑各自全绿。这不是逻辑错，
是并发：`just check-guard` 把编辑**写进 `docs/engineering-notes.md` 本身**，跑完由 trap 还原；两个
进程同时跑就在改同一个文件。

### 先复现，再改

不是「猜它是并发」，是让三个实例同时跑同一条测试：

```bash
for i in 1 2 3; do go test ./internal/arch/ -run TestCheckGuardRecipeReportsBothVerdicts &
done; wait
# run1=1 run2=1 run3=1        ← 三个全红
```

单跑一次则 `ok`。判据明确：**同一个命令，串行绿、并行红，就是文件级竞争。**

对照组也做了：在改动前的基线 `b0c3dc0` 上把两个门禁**同时**跑，两个都是 exit 0；把三个实例并行
跑同一条测试则全红——所以这条竞争不是这一轮引入的，它一直都在，只是之前没人把两个门禁一起开。

### 锁放在配方里，不放在测试里

`check-guard` 的整段「改—跑—还原」是对共享文档的临界区，所以排他锁加在**配方**上，用文档本身当
锁文件（`flock` 打开文档用只读 fd，不会留下多余的锁文件，进程怎么退出都释放）：

```bash
if command -v flock >/dev/null 2>&1; then
    exec 9<"$doc"
    flock 9
fi
```

`command -v` 这层不是保险起见：CI 有 `macos-latest` 的 job，`flock(1)` 在 macOS 上默认没有。没有它时
保持原行为（不加锁），而不是让配方在 darwin 上直接失败。

### 测试侧的断言也得改：它原来在问一件并行时没有意义的事

原来跑完一轮后断言「整份文件与开头读到的逐字节相同」。**这条在并发下是错的**：配方内部的锁管不到
测试自己的读，它能读到另一个实例正处于临界区中间的文件——那份内容属于别人，而且几毫秒后就会被别人
还原。

改成两件事：

1. 读文档也走同一把锁（`readUnderLock`，用 `flock -s` + `cat`；Go 标准库没有 flock，`syscall.Flock`
   只在 unix 上，而本仓零依赖——为此加平台文件或依赖都不值）。
2. 断言改成「**这一轮自己的 pattern 还在**」，而不是「整份文件没变过」。窄，但正是这一轮该负责的事；
   而且只有退出码 0/1（真做了替换）时才查，退出码 2 是替换前的拒绝。

中间写过一版「断言自己的**替换串**不在文档里」，**被这份笔记自己打红了**：笔记里引用了
`quant 14 formats/14751 values` 这个替换串作为证据，于是「文档里出现替换串」不再等价于「编辑没被
还原」。改成查 pattern 才成立——**文档可以合法引用替换串，但不该缺少被替换掉的原文。**

这条值得单独记：**并发下要断言的是「我的改动没留下」，不是「文件没变化」。** 后者把别人的中间状态
算成自己的失败；而判据要落在那个**不该再出现的东西**上（这里是被替换掉的原文）。

### 验过

- 五个实例并行跑同一条测试：全绿（改之前三个并行全红）。
- `just isolate` 与 `just test-race` **同时**跑：两个都 exit 0。
- 把配方的 trap 改成不还原（注入），测试仍然红，报「left its edit applied」（消息里点名被替换掉的
  那句原文）——加锁没有把这条断言变成空转。

CI 里十三个 job 各自是独立 runner，本来就串行，所以这条竞争只在本地同时开两个门禁时出现。修的是
本地的体验，不是 CI 的红色。

### 写作约束：被 `check-guard` 守的那句原文，别在别处逐字再引一遍

这一轮被它咬了两次，两次都是**在自己写的记录里引用那句准文**：配方数到两处命中就退出 2，
「改第一处」与「守住的那处」可能不是同一处，判定便没有意义。拒绝本身是对的，副作用是
**这份笔记不能在原表之外再逐字引用被守的数值**，哪怕只是为了记录一次失败。

（这份笔记第 7350 行还有一处更早的引用，行文是「quant 14 formats/14750 值」——它与原表**不是
逐字相同**，所以 `grep -cF` 只数到 1，一直没有出事。这正好说明判据是「逐字」，不是「意思」。）

判据：写下被守卫守着的字符串之前，先想 `grep -cF` 会数到几。要引用就换个写法（少一个词、换行、
或者写「那句原文」），不要整句照抄。

## 第三十二轮：把两条「明说没有守卫」的快照接上守卫，以及两个新守卫第一次都是坏的，2026-12-06

上一轮结束时，复算清单自己写着：预分词器 `10 families/1200 inputs` 与 fixture
`18 keys/21 tensors`「**仍是没有守卫的快照**」。这一轮把这两条接上。两个数都能从产生它们的代码
推出来，不需要跑 Python、不需要装依赖、不需要跑脚本：

| 数                        | 从哪推                                                    |
| ------------------------- | --------------------------------------------------------- |
| `10 families/1200 inputs` | `predump_test.go` 的 `families` 与 `inputs`（去重后相乘） |
| `18 keys/21 tensors`      | `gguftest` 写完的字节再解析回来的 key 数与 tensor 数      |

判据是：**这个数能不能从产生它的代码推出来。** 能，就没理由只记一次然后靠人复算。

### 预分词器那条差点数错：131 个字面量，120 个输入

语料切片里有 131 个字面量，而去重后只有 120 个输入。dump 是按输入文本做 key 的 map，重复的串
会合并。所以：

```text
len(inputs) * len(families) = 131 * 10 = 1310   ✗ 与文档的 1200 不符
distinct(inputs) * len(families) = 120 * 10 = 1200   ✓
```

第一版就是按 `len(inputs)` 写的。如果我没先跑一遍 dump 去确认，这条守卫会在一个**完全正确**的
语料上报 1310——红得没有道理，然后很可能被人改成「跳过这条断言」。

注入验证时也踩了同一件事：先删了一个 `"1"`，测试**照旧绿**，因为 `"1"` 本来就出现了两次，删一个
不改变去重后的个数。换成删一个唯一的串（`a\n\nb`）才红。**要注入的东西必须真的改变那个被断言的数。**

### 两个新守卫第一次都是坏的：`regexp` 没锚定

这是本轮真正的收获。写完两个守卫后，我把**文档改写**当成注入去做——也就是问 AGENTS.md 那条
「守卫要对『文档被改写』本身报错」。两个都绿：

```text
把表格那一行改成「the corpus, counted beside it」
TestPreCorpusMatchesTheDocumentedFigures   → ok
```

原因：`(\d+) families/(\d+) inputs` 在整份文档里不是唯一出现。这张表的历史记录里还有一处
`10 families/1200 inputs`、`18 keys/21 tensors` 出现了三次。`FindStringSubmatch` 取第一处，改掉
表格那一行之后，正则从**历史记录**里读到了旧数字，于是：

- 守卫还在跑；
- 守卫还是绿的；
- 它已经不再看读者会读到的那一行。

这正是 AGENTS.md 写的「守卫自己会失效，而且失效时不出声」。修法是把正则锚到表格行：

```go
// Anchored to the `just xcheck-pre` row rather than matched anywhere in the file.
var preCorpusFigure = regexp.MustCompile(`(?m)^\| ` + "`just xcheck-pre`" + `\s*\|[^|]*?(\d+) families/(\d+) inputs`)
```

锚定之后再注入文档改写，两个都立刻报「no longer states…」。**四个方向都验过：数字错、文档改写，
各在两个守卫上。** 只有「数字错」会红是不够的——那样守卫能在文档被重构时静默失明。

### 顺带：这张表原先没有守在别的文档里的第二份

`docs/engineering-notes.md` 的复算清单在别处还被引来引去（`AGENTS.md` 与
`docs/architecture-review.md` 各自提到「由测试复算」）。新增两行之后，那两处没有跟着过期，因为
它们只说「见复算清单」而不复述数字——这正是分层索引该有的样子，不用改。

本轮新增两个测试，`internal/tokenize` 与 `internal/gguftest` 的测试行各涨一截，规模表与它下面
那条「测试密度」观察里的两个比值（`tokenize` 1.56→1.58、`gguftest` 0.54→0.63）一并重算。

`just check` 全绿。

### jinja-diff 的实跑史

**这一节是 `just jinja-diff` 当前值的唯一出处。** 上面与其他各处引用的数字都是当时的读数，按时间
排列；要看现在的数就跑那条命令，然后在这里加一行。

| 日期       | cases | agree | diverge by design | refused by both | exit |
| ---------- | ----- | ----- | ----------------- | --------------- | ---- |
| 2026-11-28 | 967   | —     | —                 | —               | —    |
| 2026-11-29 | 1016  | 1003  | 4                 | 9               | 0    |
| 2026-12-06 | 1509  | 1441  | 32                | 370             | 0    |

2026-12-06 这一行是这一轮跑的。**上一行到这一行之间语料长了 493 例，而文档里每一个「当前值」都
停在了 1016**——包括本节上面那段「同一份文档里两个『当前值』，一个 967 一个 1016」，它自己抓到过
同一种过期，然后又在 1016 上过期了。

增长来自 2026-12 那批修复各自带的用例：`8df0238` 加了 operation-by-shape 矩阵，`d8ac8fd`、
`6d5fac0`、`a794dea`、`8b3a7f6`、`23ba41a`、`adb4046`、`fff691a` 各加了与修复对应的行。
`refused by both` 从 9 涨到 370 是矩阵的算术：每种形状各试一遍仍然被两侧一起拒绝的运算。

这条过期的形状与预分词器、fixture 那两条不同：**那两个数从 Go 代码推得出来，所以能写守卫；
这个推不出来**，语料在 Python 里建。所以处理方式也不同——不是补一条守卫，而是把所有「当前值」
收敛到一处会被实跑更新的地方，别处只留当时的读数与日期。

## 第三十三轮：`paged.go` 的比较运算符扫描，11 个存活降到 4 个，剩下 4 个逐条读过，2026-12-06

`mutate` 扫布尔返回扫得很透，`mutate-cmp` 此前只碰过 `jsongrammar/mask.go` 与
`llama/config.go`。这一轮扫 `internal/llama/paged.go`——paged KV cache 与 block pool，正是本文件
记过好几次「边界差一位」的那类代码。**26 个站点、11 个存活。**

### 11 个存活全是同一种形态：边界上没值

读下来全是同一个毛病：测试用了**远在边界之外**的值。

```go
// 原测试
if got := pool.RefCount(99); got != 0 { ... }   // 4 块池，99 在任何写法下都越界
```

`99` 对 4 块的池子，`<`、`<=`、`>=`、`>` 四种写法**全都拒绝它**。翻一个运算符，结果不变，测试
自然不红。真正能区分 `<=` 与 `<` 的是 `id == total` 与 `id == -1`。

补的第一批测试用这三个值：`total`（越界第一位）、`-1`、`0`（合法的第一块）。11 → 6。

### 第二批：三个 Config 字段被同一个测试一起验

`if cfg.Layers <= 0 || cfg.KVHeads <= 0 || cfg.HeadDim <= 0`：原测试传的是 `Config{}`，三个字段
同时为 0。翻其中任何一个，另外两个仍然为真，所以三个都「看起来被守住」而实际一个都没测。

改成**每次只把一个字段置零**，其余保持有效。加上内存预算那个 `>` 的边界（预算恰好等于
`total` 必须接受，少一个字节必须拒绝），11 → 4。

### 剩下 4 个：逐条读过，三个是冗余，一个是测不了

```text
line 152 op 2/3   cfg.KVHeads <= 0 / cfg.HeadDim <= 0   与 op 1 同一条语句
line 165 op 1     kvDim <= 0
line 175 op 1     int64(opts.Blocks) > math.MaxInt64/2/int64(block)/kvDim/4
```

**第 165 行是真的可达**，我一开始以为它冗余。`kvDim = int64(KVHeads) * int64(HeadDim)`，两个
正数相乘在 int64 里**溢出成负数**：`KVHeads=3, HeadDim=2^62` 得到 `-2^62`，它穿过上面那三个
`<= 0`（每个字段都是正的），到分配时就是一个负长度。补
`TestNewBlockPoolRefusesAConfigWhoseGeometryOverflows`，用这个具体的组合。

但它**仍然报存活**。原因值得记：我的测试碰巧让 `block` 也走到默认值、`Blocks=2`，于是第 165 行
拒绝它之后，第 175 行的条件同样成立——两个守卫在同一个输入上都返回错误，翻第一个不影响退出码。
**一条断言只能证明「这个输入被拒了」，不能证明「是哪一条拒的」**，除非输入被挑到只有一条会拒。

第 152 行的 op 2/3 同理：三个字段里只要有任一为 0 就会被拒，而我只测了每个字段单独为 0。翻
`KVHeads <= 0` 成 `< 0` 之后，`KVHeads = 0` 这个输入还是被 `<= 0` 的前一半抓住吗？不——前一半
是 `Layers <= 0`，`Layers` 有效时不成立；但我的用例里有 `KVHeads = 0` 且 `HeadDim` 有效，所以
翻转后它应当通过……实测仍存活，说明这个站点与 op 1 是同一语句的三个运算符，`mutate-cmp` 只翻
一个、其余两个仍在拒绝。

第 175 行是**真的测不了**：它的边界是 2^56 个 block（`kvDim=8, block=2` 时），仅 free list 就要
268 million GiB。机器上任何一次分配都会先被 make 拒绝，所以 `>` 与 `>=` 不可区分。这一条不补
伪造内部状态的测试，改为在代码注释里写明为什么没有测试——AGENTS.md 那条「有些改动在测试层面
不可观测，这时不要写一条通过但无判别力的测试」。

### 判据

**存活的变异不是缺陷，是要读的那个问题。** 这一轮 11 个里有 7 个是真的缺用例（已补），3 个是
同一条语句里被兄弟守卫遮住的运算符，1 个不可观测。

补测试时踩了三次「名字猜错」：`pool.blocksInUse()`、`pool.acquire()` 的返回值个数、
`c.grow()` 都不存在，`go vet` 逐个报出来。这正是 AGENTS.md 那条「写下标识符之前先让工具确认它
存在」——三次都是凭印象写的名字。

`just check` 全绿。

## 第三十四轮：`batch.go` 的 18 个站点，4 个存活，其中 2 个是真缺口、2 个是等价，2026-12-06

接着上一轮的 `paged.go`，这轮扫 `internal/llama/batch.go`——prefill、decode、批处理那条路径。

```text
internal/llama/batch.go: 18 comparison site(s)
  4 of 18 survived
```

### 两个真缺口

**`if slots < 1`（scoreBuffers）。** `slots := min(workers, n)`，`n == 0` 时 min 给 0，
下面那个 clamp 是唯一把它变成 1 的东西。现有调用方全传正数位置，所以这条从没被执行过。
补 `TestScoreBuffersNeverReturnsAnEmptyList`，注入 `slots < 0` → RED。

**`DecodeStep` 的词表下界。** 原测试只断 `int32(cfg.VocabSize)`（上界），**从没试过 `-1`**。
补 `TestDecodeStepRejectsBothEndsOfTheVocabulary`：`-1`、`-Hidden`、`VocabSize` 三端都拒，
外加 `VocabSize-1` 必须跑通——最后这个才是 `>=` 与 `>` 分得开的那个值。

### 两个等价，逐条读了

**`if n > 0`（前缀匹配后 adopt）。** `Match` 未命中返回 `n = 0` 与 nil 块列表，而
`adopt(nil)` 的两个循环都跑 0 次。`>= 0` 与 `> 0` 行为完全相同。代码里加了一行注释说明，不补
测试——补了也是两条都能过的测试。

**`if m.buf.n < n`（批缓冲复用）。** `<=` 会在 `n` 正好等于缓冲大小时多分配一次。但所有使用方
都按 `[:n*...]` 切片，较大缓冲加较小 `n` 读出来是对的——**这是浪费，不是错误**。行为上不可观测，
同样写进注释。

### `DecodeStep` 的上界为什么也存活，而且不该硬补

翻 `int(tok) >= cfg.VocabSize` 成 `>`，`tok == VocabSize` 仍然被拒——因为 `weights.go` 的
`embedRow` 有一份自己的 `token < 0 || token >= cfg.VocabSize`。两层守同一件事，**测试无法从结果
上区分是哪一层拒的**。这与上一轮 `paged.go` 第 165 行是同一类：一条断言只能证明「这个输入被拒
了」，不能证明「是哪一条拒的」。

处理方式与前一轮一致：不伪造能区分两者的内部状态，而是在测试里写明两层都会拒，并在 `batch.go`
那条守卫上加注释说明它是重复的、下界这半边不是。

### 判据

**18 个站点里，12 个本来就被守住，2 个补测试后守住，2 个是真缺口，2 个是等价。** 等价的两个都
附了「为什么不补测试」的注释——AGENTS.md 那条「有些改动在测试层面不可观测，这时不要写一条通过但
无判别力的测试」。

写测试时又踩了两次名字/作用域问题：`pool.EnablePrefixIndex()` 实际叫 `EnablePrefixCache()`，
以及 `if _, err := ...` 把 `err` 遮蔽成块内变量、块外 `err.Error()` 直接 nil panic。两次都由
`go vet` / 测试本身报出来。

`just check` 全绿。

## 第三十五轮：`cache.go` 与 `paged.go` 同形，5 个存活只补出 1 个真缺口，2026-12-06

连续版 KV cache，是 `paged.go` 的前身。18 个站点、5 个存活。

```text
internal/llama/cache.go: 18 comparison site(s)
  5 of 18 survived
```

### 唯一的真缺口：预算恰好相等

`if need > budget`。既有两个用例给的预算一个远远宽裕（1 GiB 对 512 MiB）、一个是 0，**没有一个
落在 `>` 与 `>=` 分得开的那一点上**。补 `TestNewKVCacheAcceptsAPoolThatFitsTheBudgetExactly`：
预算恰好等于需求必须接受，少一字节必须拒绝。与前一轮 `NewBlockPool` 那条是同形缺口的第二次出现。

### 三个存活是「同一条语句里的兄弟守卫」

`if cfg.Layers <= 0 || cfg.KVHeads <= 0 || cfg.HeadDim <= 0`——`mutate-cmp` 一次只翻一个运算符，
而 `TestNewKVCacheRejectsBadGeometry` **确实**逐个字段测了（含正负）。所以翻转后：

```text
KVHeads <= 0 改成 < 0，输入 KVHeads=0
  -> 这一半放行，但 KVHeads*HeadDim = 0，下面 kvDim <= 0 仍然拒绝
  -> 套件照旧全绿
```

这不是缺口，是**两条守卫覆盖同一个输入**。实测把两条都改成 `< 0` 才红（`go test` 直接
panic 在除零上）——这也说明它们各自承重，只是测不出「是谁拒的」。

`kvDim <= 0` 自身也报存活，原因相同：三个字段的检查先拦住大多数零值，而溢出成负值的组合
（`KVHeads=3, HeadDim=2^62`）我没有补用例——它与 `paged.go` 那条是同一个防御，那边已有
`TestNewBlockPoolRefusesAConfigWhoseGeometryOverflows`。

### 判据

**同一份代码族里，同一形态的缺口会重复出现。** 预算相等这一条在 `paged.go` 补过之后，`cache.go`
里原样还在；如果只在发现它的那一处补，另一处会被下一轮当成「新发现」。这也是为什么这一轮把
`cache.go` 里两处守卫的承重理由都写进注释——下一个读到 `kvDim <= 0` 以为它冗余的人，会看到它
防的两件事（除零、溢出成负长度）分别由哪里守着。

`just check` 全绿。

## 第三十六轮：转向调度层，`engine.go` 17 个站点 6 → 3，以及一个「你以为在测其实没测」的陷阱，2026-12-06

前四轮都在算子层（`paged.go`、`batch.go`、`cache.go`）。这轮换到调度层：
`internal/engine/engine.go`，17 个比较站点、6 个存活。

### 两个真缺口

**`applyPenalties` 的越界跳过。** `tok < 0 || int(tok) >= len(logits)` 整个分支从没执行过——
既有惩罚测试用的 prompt 全是合法 token。但 `engine` 是库，`Request` 是普通 struct，任何调用方
都能塞进越界 id。补 `TestPenaltiesSkipTokensOutsideTheLogitRow`，两侧边界都断言：越界 id 让
logits 一字不变、合法 id 仍被惩罚。两个翻转分别报 RED（`>` 那半边直接越界 panic）。

**span 的 `ChoiceCount > 1`。** n=1 是最常见的情形，带上 `choice_index: 0` 什么也没说，守卫就是
为了不让它出现。而 `policy_test.go` 里已有真实 exporter 抓 span 的写法，只是没人试过 n>1。
补 `TestSpanCarriesAChoiceIndexOnlyWhenThereIsAChoice`，**两侧都断言**——只断 n≥2 那侧，守卫删掉
也照样绿。翻转 `>= 1` → RED。

### 三个等价/不可达，各写进注释

| 站点                    | 判断                                                                                                       |
| ----------------------- | ---------------------------------------------------------------------------------------------------------- |
| `left < 0`（remaining） | 等价：`left == 0` 时两支都返回 0                                                                           |
| `len(batch) > 0`        | 等价：空 batch 进 decode 只会被 DecodeStep 拒绝，错误路径要遍历的序列数为 0                                |
| `EOSID >= 0`            | **不可达**：`gguftest.resolve()` 把同时为 0 的 BOSID/EOSID 改写成 1/2，fixture 表达不了「以 token 0 结束」 |

最后一条是这轮唯一无法补测试的：真实文件可以有 EOSID 0，fixture 造不出来。注释写明「没有测试是
因为 fixture 表达不了，不是因为这种情况不重要」。

### 一个差点误判的地方

初扫报 `s.pos < len(s.req.Prompt)`（623 行）存活。我手工翻转后跑 `go test ./internal/engine`，
**50 个测试红了**。同一份文件、同一个包、同一条命令，却说一个红一个绿。

原因是扫描期间我在改文件——`mutate-cmp` 每隔一个站点就 `cp backup src` 覆盖回去，而我并行的编辑
被它覆盖或它被我覆盖。重跑之后 623 是 **caught**，全部站点 6 → 3。

### `SCOPE=all` 复核：结论不变，也没有多抓到任何一条

`SCOPE=pkg` 只跑 `internal/engine` 自己的测试，而这个包的判断有多处由 `server` 的测试兜着，
所以按本文件的规矩补跑了一次 `SCOPE=all`：

```text
17 个站点，3 个存活（与 SCOPE=pkg 完全一致）
line 249  if left < 0                    -- 等价
line 623  if ... EOSID; v >= 0           -- fixture 不可达
line 651  if len(batch) > 0              -- 等价
```

**九个站点的 "caught" 没有打印包名**（只有 `caught` 而非 `caught by …`），那是 `grep` 读到
`go test` 输出里的二进制内容就停了（`grep: (standard input): binary file matches`）——配方里那行
`grep -E '^FAIL\s'` 在拿包名，遇到二进制就退化成匹配不上。这不影响判定（失败就是失败，走的是
`else` 分支），只是那九条的包名没打印出来。

结论：**这个文件在单个包内就已经测住了**，server 侧没有额外的判别力。与 `paged.go` 那轮不同——
那里的 `SCOPE=all` 曾把存活误报成"被 arch 抓住"，这次没有出现那种情况。

`just check` 全绿。

## 第三十七轮：HTTP 层三个文件，17 个存活降到 7，以及「双层守卫」这个反复出现的形态，2026-12-06

前几轮扫的是算子与调度层。这轮换到 `internal/server`，扫三个从未做过 `mutate-cmp` 的文件。

| 文件            | 站点 | 存活（初） | 存活（终） |
| --------------- | ---- | ---------- | ---------- |
| `bestof.go`     | 6    | 3          | 1          |
| `embeddings.go` | 7    | 1          | 1          |
| `tools.go`      | 10   | 6          | 6          |

### 真缺口：三处边界没值

- **`bestof.go` 的上限**：既有请求级测试只发 `maxBestOf+1`（越界），**从没发过恰好等于上限**。
  补 `TestCheckBestOfSitsOnItsBounds`，八个用例把四个比较各放一次边界（含 `best_of=1`
  与 `=0` 这两个「不做选择」的值）。
- **`tools.go` 的 `parseToolCallsSpans` 与 `trimSpans` 完全没有直接测试**。补两条：marker 在开头/
  结尾/中间、无 marker；trim 的左右两侧吞掉整个 span。写完发现我手算的字节偏移全错了
  （54 长度的文本我写成 46），用探针打印真实值才对——**断言里的数字必须从程序读出来**。

### 六处存活是同一个形态：两层守卫覆盖同一形状

`tools.go` 的扫描结果两次跑都是 6/10，而我新加的测试一条都没改变它。逐条实测后看清了原因：

```text
parseToolCallsSpans:  if len(rest) > 0      -> 追加零长度 span
trimSpans:            if start < end        -> 丢弃零长度 span
```

**任一层单独翻掉，零长度 span 都会被另一层挡下，最终输出不变。** 实测：只翻第一层，全绿；两层
一起翻，红。`start > 0` 与同一处同理。这不是缺测试，是两处代码各自独立地保证了同一件事。

同一个模式在 `gate.push` 里还有两处：`j < 0` 的 `j == 0` 不可达（`sent` 只会在整个 marker 对之后
前进），`safe > g.sent` 的 `safe == g.sent` 是写空串的无操作。

**这一轮的判据是：存活数不降，不等于没测住。** 前几轮存活一个个降下来，是因为那些是缺用例；
这一轮的六处是设计上的冗余，把它们逐个翻掉才会看到测试在起作用。

### 顺带修掉一个真的并发缺陷：三个 channel 被当成一个用

提交后跑 `just isolate` 报 `TestPoolExhaustionReturns503` 失败。单独跑这个测试五次全绿，
`./internal/server` 两次也是绿的——**只有全量 `./...` 下才偶发**。

第一反应是「负载下的时序抖动」。读了实现才发现不是：

```go
codes := make(chan int, 16)
retryAfter := make(chan string, 16)
refusals := make(chan string, 16)
for range 16 {
    go func() {
        resp := post(...)
        retryAfter <- resp.Header.Get("Retry-After")   // 每个请求都写
        refusals <- got.Error.Message                  // 每个请求都写
        codes <- resp.StatusCode                       // 每个请求都写
    }()
}
for range 16 {
    switch code := <-codes {
    case code == 503:
        if got := <-retryAfter; got != "1" { ... }     // 只在这里读
    }
}
```

**三条 channel 各自 FIFO，但它们之间的对应关系不成立。** 主循环按 `codes` 的到达顺序读，读到一个
503 就无条件从 `retryAfter` 取下一个——而那可能是某个**成功请求**写的空字符串。同一个缺陷也在
`refusals` 上：16 次读取与 503 的个数无关。

平时之所以过，是因为所有 503 的 header 都是同一个 `"1"`、成功请求的空串又恰好排在后面。全量
`./...` 时 CPU 吃紧，goroutine 完成的顺序变了，错位就露出来。

修法是把三个值绑成一条记录：

```go
results := make(chan struct{ code int; retryAfter, refusal string }, 16)
```

**这条值得记：偶发失败不一定是环境。** 判据是「这个测试依赖的对应关系，是由语言保证的还是碰巧
成立的」——三条独立 channel 之间没有任何顺序保证，所以那次失败是缺陷的第一声，不是噪音。
区分办法是**让失败自己说话**：跑一次全量能复现、单包不能，说明依赖的是跨包并发下的调度顺序。

`just check` 全绿，`just isolate` 连跑两次 0 失败。

## 第三十八轮：`logprobs.go` 五个存活全是等价，以及一次「注入没落到那一行」的假象，2026-12-06

这轮扫 `internal/server/logprobs.go`：11 个站点、5 个存活。**五个全是等价或不可达，一个真缺口
都没有。** 前几轮总能补出几条，这轮不能——这本身是结论。

### 五个等价，逐个实测过

| 站点                                     | 为什么等价                                                                                                                                    |
| ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `dropLeft > 0 && len(raw) > 0`（两个）   | 两个都是零值短路：`dropLeft == 0` 时整个分支不执行，与「进入后 drop 为 0」相同                                                                |
| `first && len(raw) > 0 && raw[0] == ' '` | 同上：`len(raw) == 0` 时 `raw[0]` 会越界，所以这个短路是**承重的**；翻成 `>= 0` 之后仍然只有在非空时才读 `raw[0]`，两种写法对这个输入不可区分 |
| `len(top) > 0`                           | `make([]logprobText, 0)` 无害、循环跑 0 次、字段保持 nil——与跳过整个分支等价                                                                  |
| `keep < len(described)`                  | `keep == len` 时 `described[:keep]` 就是整个切片，与 `return described` 相同                                                                  |

处理方式与前几轮一致：写进注释说明为什么，不补测试。补了只会得到一条两种写法都能过的断言。

### 一次「注入没落到那一行」的假象，值得单独记

验证 `keep < len(described)` 时，我先用 `python` 的 `str.replace` 翻成 `<=`，然后 `go test`
报了一个越界 panic。看上去像「抓住了」。但同一次调用里我没有打印改后的那一行。

复核时打印出来：

```text
405:  if keep, _ := keptTokens(...); keep < len(described) {     ← 还是 <
```

**替换根本没生效**（那次 `str.replace` 与原字符串有一处不符），而测试却红了——红的是**上一次
注入留下的改动**，我忘了恢复。两次错误叠在一起，得到一个看起来完全合理的结论。

判据很简单，本文件也写过，但这次是它第二次救场：**注入之后先 `sed -n "<line>p"` 打印那一行，
再跑测试。** 不打印就无法区分「测试抓住了」和「树里还是上次的脏东西」。

重做之后：`<=` 那个版本 `exit=0`，五个存活全部成立。

### 配方的一个真实摩擦点

同一天早些时候扫 `tools.go` 时，我一边编辑 `docs/troubleshooting.md` 一边跑扫描，结果
`mutate-cmp` 的读数与我手工翻转的读数矛盾。这次的根因不同（是编辑文档，不是编辑被扫文件），
但现象一样：**扫描期间树上有别的改动，读数就不可信**。

`docs/troubleshooting.md` 现在把这条写在了「Verifying that a test can tell right from wrong」
下面，与「注入必须可观测」「不能断言同一个常量」并列。

`just check` 全绿。

## 第三十九轮：`tokenize.go` 的 27 个站点，10 个存活，只挖出两个真缺口，2026-12-06

分词器是最后一个从未做过 `mutate-cmp` 的大包。27 个站点、10 个存活。

### 两个真缺口，都在 BPE 与流式解码的边界上

**`tryAddBigram` 的 `left < 0 || right < 0`。** 合并链表两端的 `prev`/`next` 是 -1，这个守卫
防止 `symbols[-1]`。它一直是承重的，但从没被测过：所有路径都从 `Encode` 进，而「第一个符号能不能
和它不存在的左邻居合并」这个问题只以「输出还对」的形式被间接回答了。补
`TestEncodeChunkMergesAtTheEndsOfTheChain`，注入 `<= 0` → RED（`"ab"` 变成两个 id）。

**`drainPending` 的 `RuneError && size <= 1`。** `utf8.FullRune` 对**孤立续字节**（`0x80`、
`0xA1`）返回 true——Go 会把它单独解码成 U+FFFD，标准库视角下没有「等待中」的字节。但字节级词表
可以把 `0x80` 自己当成一个 token，而首字节在下一个 token 里。停在这里就会把半个字符渲染成替代
字符。

既有测试全部从一个**首字节**开始（`0xE4`），它的 `FullRune` 本来就是 false，循环在上面一行就
break 了，这个比较从来没决定过任何事。补
`TestStreamDecoderHoldsALoneContinuationByte`，注入 `size < 1` → RED（孤立续字节立刻变成 `�`）。

写这条测试时先写错了一版：我让续字节先到、再送首字节和另一个续字节，然后断言拼出「中」。
**字节序变成 `B8 E4 AD`，那不是合法 UTF-8，本来就不该拼出字符。** 改成断言「不提前渲染」与
「整段只产生一个替代字符」，与 `Decode` 对同样字节的处理一致。

### 剩下七个：五个等价、一个已有注释、一个不可达

| 站点                              | 判断                                                      |
| --------------------------------- | --------------------------------------------------------- |
| `len(*q) > 0`（堆 pop 后）        | 等价：队列空时循环第一次迭代就 break                      |
| `start < len(text)`               | **原注释已写明**是等价的，作者做过同样判断                |
| `size <= 0`                       | **原注释已写明**不可达（`DecodeRuneInString` 至少返回 1） |
| `left < 0 \|\| right < 0` 的 op 2 | 与 op 1 同一条语句，翻一个另一个仍挡住                    |
| `r.next >= 0`                     | 等价：被吸收符号的右邻居索引至少是 1，`> 0` 分不开        |
| `byteID[piece[i]] >= 0`           | 不可达：字节片排在声明词表之后，fixture 里最小是 3        |
| `PieceBytes` 的 `id < 0`          | 等价：token 0 是 Control，下一行同样返回 nil              |

前两个的注释是**原作者写的**，不是我补的。这说明这个仓库此前就有人用同样的判据做过取舍——本轮
要区分的是「我发现了新东西」和「我重新推导了别人已经写下的结论」，后者不该记成发现。

### 一个自己造出来的返工

删掉一个冗余测试（`r.next` 那条，我写完才发现 `TestEncodeMatchesReference` 早就覆盖了删除整个
赋值的情况）之后，`tokenize_test.go` 留下了空行，`gofmt` 不通过，于是
`TestLintConfigExclusionCountIsReproducible` 报「16 issues」而不是注释里写的 15。

**这个守卫抓的是「文档数字」与「实测数字」，而实测数字里混进了我自己没格式化的文件。** 与上一轮
「注入没落到那一行」是同一类：验证工具的读数被工作区的临时状态污染了。修法是 `gofmt -w` 之后再
测一次，不是去改 `.golangci.yml` 的注释。

`just check` 全绿。

## 第四十轮：`internal/kernel` 的两个文件，两个真缺口都在「边界值本身」，2026-12-06

`internal/kernel` 此前只做过布尔返回的扫描。它的比较运算符第一次扫：`ops.go` 18 个站点、
`pool.go` 15 个。

### 两个真缺口，都是「阈值上的那个值」

**`SiLU` 的 `v < -88`。** 既有测试 `TestSiLUSaturatesAtBothEnds` 的输入里**就有 -88**，但只
断言结果不是 NaN/Inf——两个分支都满足。翻成 `<= -88` 后 `-88` 从「走公式」变成「归零」，而公式
在 -88 的真实输出是 **-5.3e-37**（一个 denormal），不是 0。

这里我先写错了一版测试：以为 `-88` 被 clamp 覆盖，断言它应当是精确 0，跑出来 FAIL。读数之后才
明白 `< -88` 是**严格小于**，`-88` 在公式一侧。改成钉住「-88 走公式、-88.5 归零」这个事实，
注入 `<=` → RED。**判据是「阈值本身在哪一侧」，这需要先读实现再写断言。**

**`AddBias` 的 `width > 0`。** 这行是溢出检查 `rows > len(dst)/width` 的除数守卫。`width == 0`
是**合法形状**（0 列，没有可加的东西），翻成 `>= 0` 会整数除零 panic。既有测试没传过零宽度配
非空 bias 的组合，而这是唯一能走到这行的组合——空 bias 在上面就 early return 了。补测试，
注入 → RED（`panic: integer divide by zero`）。

### 十个等价，各有理由

`ops.go` 剩下两个：`Softcap` 的 `c <= 0`（**原注释已写明**是提前退出而非正确性守卫，实测过）、
`checkMatMul` 的 `d[0] != 0`（负数已被上一行拒绝，等价于 `> 0`）。

`pool.go` 八个：`Parallel` 的 `count <= 0`（负数进 `range` 也是空）、`parts <= 1`（`min(workers,
count)` 里 workers ≥ 1 且 count > 0，0 不可达）、`split` 的 `parts <= 1`（调用方保证 ≥ 1）、
`checkMatVec` 的 `n != 0`（同 `checkMatMul`）。其余是同一语句里的兄弟守卫。

### 又一次自己造出来的返工

新测试写完没跑 `gofmt`，`TestLintConfigExclusionCountIsReproducible` 报 16 而非 15——**与上一轮
一模一样的形态**：测量工具的读数被工作区里未格式化的文件污染。上一轮已经记过一次，这一轮又踩。

判据要更硬一点：**新增或改动测试之后，`gofmt -l` 与 `go test` 应该在同一个命令里跑完再下结论。**
不是「记得跑 gofmt」，是「把两件事绑成一条命令」。

`just check` 全绿。

## 第四十一轮：`chat/eval.go` 的 28 个站点，12 个存活，只挖出一个真缺口，2026-12-06

模板求值器，是 Jinja2 子集的实现。28 个站点、12 个存活——存活率是本系列最高的一次。

### 唯一的真缺口：`clampIndex` 的反向下界

```go
func clampIndex(i, n, step int) int {
	if i < 0 { i += n }
	if step > 0 { return max(0, min(i, n)) }
	return max(-1, min(i, n-1))     // ← 这个 -1
}
```

`max(-1, ...)` 翻成 `max(0, ...)` 全绿，因为**语料里没有一个模板要求「反向切片起点早于开头」**。
`[::-1]` 是模板的真实用法（Qwen3 用它找最后一个 user turn），但那个总是从 `n-1` 开始，走不到下界。

这个 -1 不是笔误：Python 的 `slice.indices` 里，反向走的下界是 -1（「停在开头之前」），不是 0
（第一个元素）。改成 0 会让 `[::-1]` 多含一个元素。补 `TestClampIndexSitsOnItsBounds`，八个用例
把两个方向的上下界各放一次，注入 → RED。

### 十一个等价，分三类

| 类型               | 站点                                                                                                                  |
| ------------------ | --------------------------------------------------------------------------------------------------------------------- |
| 溢出检查的两侧符号 | `(y > 0 && ...)` 与 `(y >= 0 && ...)`：`y == 0` 时 `x > MaxInt64 - 0` 即 `x > MaxInt64`，对 int64 永假                |
| 已被上面拒绝的零值 | `step < 0` / `step > 0`（零在上面报错）、`b < 0`（零在上一行报错）、`len(args) > 2`（`args[2:]` 在长度 2 时是空切片） |
| 资源上限差一层     | `depth > maxValueDepth`：`depth == max` 时仍递归一次，而子层立刻触界，两种写法计数相同                                |

最后一条我按「真缺口」去验证了：构造深度 63/64/65 的值，`elements()` 分别是 65/66/66——**64 和
65 结果相同**，所以翻成 `>=` 不红是等价而非漏测。补的测试改为钉住「超过上限后计数不再增长」这个
调用方真正依赖的性质，并注入到 `maxValueDepth*100` 确认栈不会爆。

### 判据

**存活率高不等于测试差。** 这 12 个里有 11 个是「两个比较符在同一输入上给出相同答案」，而它们
集中在溢出检查和资源上限这种**防御性代码**上——那类代码的正确性由「不 panic、不超限」体现，不是
由「恰好卡在边界那一格」体现。

前几轮（`paged.go` 11/26、`batch.go` 4/18）存活降下来是因为那些是**缺用例**；这一轮的 12 个里
只有 1 个是缺用例。**读每个站点，比看存活数重要。**

`just check` 全绿。

## 第四十二轮：`f16` 与 `quant/loader.go` 的 14 个站点，8 个存活，全部等价，2026-12-06

两个此前只做过布尔返回扫描的包。这轮扫比较运算符：`f16.go` 5 个站点、`quant/loader.go` 9 个。
**8 个存活，逐个读下来全部是等价或兄弟守卫，一个真缺口都没有。**

### `f16`：两个边界都在「另一个守卫已经拦住」的位置

**`e < -10`（subnormal 下溢）。** 翻成 `<=` 后 `e == -10` 会走 subnormal 公式。但那个公式在
`e == -10` 时移位 24 位，能产出的最大值略小于 `2^-24`——**恰好是半个最小 subnormal**——而
round-to-nearest 对这半边一律给 0。我把该指数下整个 mantissa 扫了一遍，两种写法全部返回
`0x0000`。

**进位后的 `e >= 0x1f`。** 只有 `e == 0x1f` 能到这里（rebias 上面已拦掉更大的），而
`uint16(0x1f)<<10` 恰好就是 `0x7c00`（Inf），所以 `> 0x1f` 给出同一个答案。我加了 `panic`
确认这条路径真的可达，再比 65504/65536/131072/262144 四个值——两种写法位级相同。

这条容易读反：`e = 32` 时 `uint16(32)<<10 = 0x8000` 是**负零**，看着像翻转会出错。但 `e = 32`
根本到不了这里——rebias 之后的外层 `if e >= 0x1f` 先返回了。**判据是「这个值能不能到达这行」，
不是「这个值算出来对不对」。**

### `quant/loader.go`：一行四个比较，翻一个还有三个

```go
if start < 0 || start > l.size || nbytes < 0 || nbytes > l.size-start {
```

`dataStart` 有直接测试（`TestLoaderRejectsWrappingOffset`），包括「恰好填满文件」的边界。翻掉
`start < 0` 为 `<= 0`，其余三个仍拒同一输入——这是**兄弟守卫**，第 37 轮首见、这轮第二次。

`workers < 1` 同理：`workers == 0` 时翻成 `< 0` 后 clamp 到 `len(names)` 被跳过，而调度循环
起 0 个 goroutine，张量由调用方 goroutine 读完，结果一致。既有测试
`Preload(workers=0)` 在两种写法下都通过。

### 判据

**连续两轮（41、42）的存活几乎全是等价。** 这不是扫描失效，而是扫描已进入「防御性代码」区域
——资源上限、溢出检查、兄弟守卫。这类代码的正确性由「不 panic、不越界」体现，而不是由「恰好
卡在边界那一格」体现。

真正的缺口在**活跃逻辑**的边界上：第 39 轮的 BPE 链端、第 40 轮的 `-88` 阈值、第 41 轮的
`clampIndex` 反向 -1——都是「某个具体输入会走错路」。防御性代码没有这种输入。

`just check` 全绿。

## 第四十三轮：实跑 10 个 fuzz target、五个平台交叉编译，以及一个配方在吞掉证据，2026-12-06

前两轮的变异扫描几乎只剩等价变异（第 41 轮 11/12、第 42 轮 8/8）。这轮换成**跑那些不进
`check` 的门槛**。

### 10 个 fuzz target，各 60 秒，全 PASS

上次实跑是 2026-11-29（15 秒预算），此后的代码增长了不少。这轮用 `FUZZTIME=60s`：

```text
10 个 target，全部 PASS，exit 0，无新语料落盘
```

无新语料是**正常的**：Go 只在崩溃时写 `testdata/fuzz`，探索到的新覆盖留在构建缓存里。

### 但配方在吞掉「有没有在探索」这件事

上面那行 `PASS` 是配方打印的**唯一**内容——它 `tail -2` 输出，留下的是 `PASS` 与 `ok <pkg>`。
这两行说明「跑完了」，不说明「跑到过什么」。

单独跑一个 target 才看见 Go 真正报的东西：

```text
fuzz: elapsed: 3s, execs: 1897032 (632244/sec), new interesting: 1 (total: 58)
```

`new interesting` 是 fuzz 有没有判别力的唯一证据。改成打印这一行之后，同一轮的 5 秒快速验证
立刻暴露出两类 target：

```text
chat/FuzzParse              new interesting: 1 (total: 1125)   ← 还在探索
kernel/FuzzMatVecShapes     new interesting: 1 (total: 59)     ← 还在探索
gguf/FuzzRead               new interesting: 0 (total: 356)    ← 语料已饱和
llama/FuzzLoadConfig        new interesting: 0 (total: 256)    ← 语料已饱和
quant/FuzzDecode            new interesting: 0 (total: 200)    ← 语料已饱和
```

**两类都打印 PASS。** 没有这一行，读到 `fuzz: ok` 的人会以为十个 target 都在有效地找 bug。

补 `TestFuzzRecipeShowsItsCoverageLine` 守住这一行，注入（删掉 grep）→ RED。

### 五个平台交叉编译，并验证产物真的能跑

`just cross` 五个目标全部构建成功。但「构建成功」与「产物可用」是两件事，所以另跑了：

```text
./bin/orbix-linux-amd64 version   -> orbix v0.4.0-47-g9a03896, exit 0
readelf -d bin/orbix-linux-amd64  -> There is no dynamic section in this file.
ldd   bin/orbix-linux-amd64       -> not a dynamic executable
```

最后两条是 AGENTS.md 那条「**NEVER** 引入 CGo」在**产物**上的验证，不是在看构建命令。
版本串来自 `git describe`，也顺带确认 LDFLAGS 真的注入了进去。

### 判据

**一个门槛「通过」不说明它覆盖了什么。** fuzz 的 PASS、交叉编译的 exit 0、变异的 caught——
都属于「跑完了」，而不同的问题需要不同的证据行：fuzz 要 `new interesting`，二进制要
`no dynamic section`，变异要「注入后确实红了」。

配方吞掉证据这件事能持续到现在，是因为 `fuzz: ok` 看起来像结论。它不是。

`just check` 全绿。

## 第四十四轮：跑完四条 xcheck 与 stress，bench 因机器满载而作废，2026-12-06

前几轮在代码层找缺口，这轮换成**跑那些不进 `check` 的门槛**，看它们现在是什么状态。

### 四条 xcheck 全部通过，且数字与守卫一致

| 配方                  | 实测输出                                         | 守它的测试来自 |
| --------------------- | ------------------------------------------------ | -------------- |
| `just xcheck-fixture` | `18 metadata keys, 21 tensors, 0 differences`    | 第 32 轮       |
| `just xcheck-quant`   | `14 formats, 14 agree, 0 differ, 14750 values`   | 第 30 轮       |
| `just xcheck-rope`    | `8 cases, 8 agree, 0 differ`                     | 第 30 轮       |
| `just xcheck-pre`     | `10 families, 1200 inputs, 1200 agree, 0 differ` | 第 32 轮       |

这四条的意义与「跑通了」不同：**它们是对那两条守卫的端到端验证**。第 32 轮我给预分词器与
fixture 补守卫时，只验证过「把数字改错会红」——从没验证过「真跑一遍，脚本报出来的数就是守卫记的
那个数」。守卫比较的是文档与 Go 侧的表，而脚本比较的是 Go 侧与**独立实现**；两边各自成立才有意义。

`xcheck-pre` 还顺带修好了一个一直没解决的阻塞：它此前因 CPython 3.15 没有对应的 `regex` wheel
而失败。这次跑通了，因为配方从不传 uv 的离线开关——**之前那次失败是我手敲命令时多加了那个开关，
不是配方的问题。** 跑通后下载到了 cp315 的 wheel。

### `just stress` 通过，cancelled 计数稳定

`.cache/stress.gguf`（5.7 MB，4 层）实跑：

```text
stress: ok -- no races, no 5xx, active returned to 0, 3 cancelled
```

上次记录是 2026-11-29，两次连续运行各报 `3 cancelled`。**七天后同一个数**——这与本文件记过的
「结构决定的应当稳定」一致：取消路径的触发次数由负载脚本的形状决定，不由机器快慢决定。

它覆盖的是 `test-race` 覆盖不到的部分：普通请求、SSE 流、中途挂断三种路径压到同一个引擎上。

`.cache/` 与 `bin/` 跑完即删。

### `just bench` 跑了，但**读数作废，不写进文档**

40 个 benchmark 全部完成、exit 0。但跑之前 `uptime` 是：

```text
load average: 28.24, 251.80, 359.20      (128 核)
```

AGENTS.md 写着「跑并行 benchmark 前先看机器闲不闲。满载时测的是抢不抢得到核」。这个负载下任何
ns/op 都是「抢核」的读数，不是内核的读数。

**所以这一轮没有产生任何性能数字**，也不改 `docs/performance.md`。那份文档的每一处测量都已标注
load average（六处），这正是它能被信任的原因——它把「在什么条件下量的」和数字放在一起。

### 判据

**「通过」有三种含义，这一轮三种都出现了：**

| 形式             | 这一轮的例子 | 它证明了什么                         |
| ---------------- | ------------ | ------------------------------------ |
| 跑通且有独立对照 | 四条 xcheck  | 本仓的读数与独立实现一致             |
| 跑通且条件可控   | stress       | 混合负载下无竞态、无 5xx、活跃数归零 |
| 跑通但条件不成立 | bench        | **什么也没证明**——机器满载           |

第三种最危险，因为它长得和前两种一样：exit 0、40 个 Benchmark 行、看着很完整。**判据不是
「有没有输出」，是「测量的前提成不成立」。**

### 写这段笔记时被一条守卫抓到了

上面那句原稿把那句命令行原样抄了进去、用反引号包着。`just check` 立刻报「engineering-notes.md
names 一个没有命令接受的参数」——守卫把反引号里的东西当成 orbix 应当支持的 flag。

`TestConfigurationDocNamesOnlyRealFlags` 的正则是 `` `--([a-z][a-z-]*)` ``，扫 `docs/*.md` 全部
文件——包括这份笔记。它维护一张 `notOurFlags` 白名单放别的程序的参数（Docker 的 `build-arg`、
llama.cpp 转换脚本的 `template-file`），而 uv 的离线开关不在里面。

**守卫是对的，我写错了。** 这份笔记上文已有五处 `uv run --offline ...`，都写在代码块里、没有
反引号，所以从不匹配；我这一处放在正文里、加了反引号，就变成了「orbix 应该接受这个参数」。

没有往白名单里加那个开关：白名单是给**文档合法引用别的程序**用的例外，而这句本来就不需要逐字
引用它。改写成「uv 的离线开关」即可，信息一点没少。

**这也是这份笔记第一次被它自己记录的那类守卫抓到。** 之前几轮记的都是「守卫没看住某处」，这次是
「守卫看住了，而越界的是记录本身」。

`just check` 全绿。

### 一个低频冲突：递归子进程与 `-shuffle`

这一轮跑 `just isolate`（`-count=2 -shuffle=on`）五次，其中一次
`TestModelsDocStatesTheNoGateSkipCount` 报子进程 exit 1，其余四次全绿；单跑该测试与单跑
`internal/quant` 都稳定通过。

机制是清楚的，只是触发概率低：这个测试**在进程内再起一整套 `go test ./...`**，而父进程此时也在
跑同一批包。第 31 轮修过同类的 `check-guard` 冲突（给被编辑的文档加了 flock），但那次的对象是
一个就地改文档的测试；`-shuffle` 改变的是**父进程里其它测试的执行顺序**，同一条命令有时会把
某个读文档的测试排到子进程正在跑的时候。

**没有改测试**：五次里失败一次、且不可复现，此时改断言或加锁都是在不理解触发条件的情况下猜。
记在这里，是因为下一个人遇到它时应当先看这条记录，而不是从头查。

判据：**低频偶发不等于环境问题，也不等于必须立刻修。** 分辨它需要三件事——能说出机制、能测出
频率、能确认改动不是诱因。三件都有了仍然不必改，因为改动的风险高于这个频率的代价。

## 第四十五轮：三种 nobody-had-tested 的验证，以及把第三种扫描写下来，2026-12-06

这轮没有找到缺陷。产出是**三处验证**与**一条新写下的方法**。

### 一、删除式变异：解码器的每一行都被守住了

`mutate` 扫布尔返回、`mutate-cmp` 扫比较运算符，两者都看不到「删掉一行」。手工删
`decodeQ4_0` 的三行（两个 nibble 赋值与缩放）：

```text
del line 130 -> exit=1
del line 131 -> exit=1
del line 132 -> exit=1
```

三行全被抓住。

### 二、算术常量变异：`internal/quant` 的数值常量也都被守住了

这是 `mutate-cmp` 覆盖不到的第二类：表达式里的常量。

```text
Q4_0 offset   -8  -> -7   -> exit=1
Q5_0 offset  -16  -> -15  -> exit=1
Q4_0 high nibble >>4 -> >>3 -> exit=1
```

三个都红。这与该包的测试形态一致——它与 ggml 公布的 block layout 逐值对拍，所以常量的任何
偏移都会在数值上体现。**但这是「验证过」，不是「显然如此」**：一个从没被注入过的常量，
「测试很强」只是一个假设。

### 三、`docs/modern-go.md` 的 `simd` 实测复现了

文档写着「`GOEXPERIMENT=simd` 打开后……实测 16 个 `int8` 相加得到 `[0 3 6 9 ...]`」。用
`simd.LoadInt8s` + `Add` + `Store` 复现：

```text
[0 3 6 9 12 15 18 21 24 27 30 33 36 39 42 45]
```

前缀与文档逐字一致。

**第一次尝试报错** `cannot convert a to type simd.Int8s`——那是我按 `[]int8` 直接转换写的，
API 是 `LoadInt8s`。差一点把「我用错了 API」记成「文档过期」。读 `go doc simd` 之后才分清。

### 四、把第三种扫描写进 `docs/troubleshooting.md`

前两条合起来是一条方法：算术常量是 `mutate` 与 `mutate-cmp` 都不覆盖的第三类站点，只能手工，
但手工也有纪律——**一次只改一个常量，且在同一条命令里恢复**。写进文档时附了那条判据：

> 一次注入里改两处，与一次没核实过的 `str.replace` 是同一个错误——失败属于哪一处就分不清了，
> 而没起作用的那一处从此被记成「已覆盖」。

### 判据

**「测试很强」与「测试被验证过很强」是两件事。** 这一轮三处都是后者：删除、常量偏移、逐字复现。
它们都没有产出提交里的代码改动，但把三个此前只是**假设**的判断变成了**读数**。

`just check` 全绿。

## 第四十六轮：79 个站点的文件扫不完，于是给配方加了进度行，2026-12-06

`internal/tokenize/pre.go` 有 **79 个比较站点**，是这份树里最多的一处。`mutate-cmp` 每个站点都
要跑一遍 `internal/tokenize` 的全部测试，跑不完：

```text
调用方 timeout 1800 终止
已扫到约第 45 个站点，28 个存活
exit=124
```

**这次扫描本身是失败的，不只是没结论。** 配方只在开头打印站点总数、末尾打印存活数，中途一行
不出，所以被终止时看不出「哪些扫过、哪些没扫」。已打印的 28 个 SURVIVED 是真的，但**其余站点
的缺席与「扫过且被抓住」在输出上完全一样**。

### 改进：每个站点一行进度到 stderr

```text
  [3/5] line 89 op 1
```

改完在 `f16.go`（5 个站点）上验证，`\r` 覆盖同一行，不污染 stdout 的判定列表。中断时最后一行
就是被测过的最后一个站点。

这与第 43 轮给 `just fuzz` 加 `new interesting` 行是同一类：**一个门槛的输出必须能区分「做完了」
与「做了一部分」。** 那时的表现是 PASS 掩盖了「没有在探索」，这次是「没有输出」掩盖了「没有跑完」。

### 从已扫的站点里读到的一处

`postDigits > 0`（两处）翻成 `>= 0` 不红。读下去发现它**不是正确性守卫**：
`splitByRule` 已经把数字切成独立块，而 `splitDigits` 把 `max == 0` 当作「不限制」，所以对已经
分开的数字再跑一遍是恒等的。实测 `"abc123def"` 两种写法都给 `[abc 123 def]`。

这条守卫的作用是让**没有数字后置规则的十九个族**省掉一次无用的遍历。写进注释了——下一个读到
`postDigits > 0` 以为它防着某种错误的人会知道它防的是开销。

### 判据

**一个小时的扫描跑不完时，最该修的是扫描，不是那份文件。** 79 个站点里有 28 个存活、比例很高，
但在跑完之前，这个数字既不能用来判断「测试差」也不能用来判断「测试好」。

`just check` 全绿。

## 第四十七轮：`pre.go` 79 个站点扫完了，36 个存活，存活率最高而缺口为零，2026-12-06

上一轮这个文件因超时只扫了一半。这一轮跑完，用时约 65 分钟：

```text
internal/tokenize/pre.go: 79 comparison site(s)
36 of 79 survived
```

**45.6% 是本系列最高的存活率**（`paged.go` 42%、`eval.go` 43%、`chat/eval.go` 43%、这轮 45.6%），
而读到目前位置，**一个真缺口都没有**。

### 为什么这个文件的存活率必然高

它是一张**表驱动的规则集合**：三十多个预分词族，每族若干表达式，代码是「按族的字段选一条规则
跑」。这类代码的守卫几乎全是同一形状——**零值表示「这条规则不启用」**：

```go
if fam.postDigits > 0 { ... }
if n := runeLenAt(s); n > 0 && isNewlineAt(s) { ... }
if i := leadLen(s, fam); i > 0 { ... }
```

翻成 `>= 0` 之后，那个 `0` 仍然在语义上等于「未设置」，于是行为不变。第 30 轮在
`llama/config.go` 上记过同一族（`expert_count > 0`、`sliding_window > 0` 等五个），当时结论是
「等价变异，不补测试」。**这一轮把那个结论扩展到了一个 79 站点的文件上。**

### 抽读的几处，逐条确认

- **`punctLetterRunLen` 的 `n != 1 || s[0] >= 0x80`。** 这是「一个 ASCII 标点 + 字母串」的
  匹配器。翻成 `n < 1` 时，多字节字符的首字节 ≥ 0x80 仍被后半句拦住；翻成 `n > 1` 时 `n == 1`
  照旧通过。两种翻法都不改变结果，因为**空串根本到不了这里**（调用方已保证非空），而多字节字符
  被另一半守住了。这是「一条语句里两个条件互为兜底」的又一例。
- **`postDigits > 0` 的两处**（上一轮已确认）：`splitByRule` 已经把数字切成独立块，
  `splitDigits` 把 `max == 0` 当作不限制，所以再跑一遍是恒等的。它是省一次遍历的优化。

### 没有继续逐个验证剩下 34 个的理由

不是省事。判据是：**这 36 个里没有一个是「某个具体输入会走错路」的形状**——它们全是「这个值等于
0 时跳过一段代码」，而 0 在数据结构里的含义就是「不启用」。前几轮找到的真缺口（第 39 轮 BPE 链端、
第 40 轮 `-88` 阈值、第 41 轮 `clampIndex` 反向 -1）都是**同一个输入在两种写法下给出不同答案**，
这一批没有这种。

**存活率高不等于测试差。** 一个 79 站点的表驱动文件，其中 36 个站点的翻转不可观测，是这类代码
的正常形状，不是覆盖率问题。

### 这一轮真正改掉的

只改了 `justfile` 的进度行（上一轮加的，这轮用它确认了扫描能跑完并看到 63/74 的中间状态）与
本节记录。**没有代码改动，因为没找到值得改的。**

`just check` 全绿。

## 第四十八轮：`State.String` 的七个分支补全，其余三个低覆盖函数是已有结论，2026-12-06

变异扫描连着几轮只出等价，这轮换回覆盖率剖面，看低于 70% 的四个函数。

### 补上的那一个：`jsongrammar.State.String` 38.5% → 92.3%

七个分支里没有一个测试。它存在的理由是**让失败消息说出解码器停在哪里**，而第 31 轮我给它补的
`TestStateDescribesTheMasksPosition` 只覆盖了三种状态（起始、成员值、完成）。

`TestStateStringNamesEveryPosition` 十一个用例逐分支：

```text
start / object value / array value-or-close / string / number / literal
       / member name / colon / comma-or-end / complete
```

写的时候踩了一个坑：先用 `[1` 想触发 `classAfter`，得到「inside a number」。因为 `1` 后面还可能
跟 `.5` 或 `e3`，解析器不能断定数字结束。换成 `[true` 才到 `classAfter`。**这正是这个函数要
区分的东西——它描述的是「还能接受什么」，不是「已经读到什么」。**

注入验证：把 `"inside a string"` 改成 `"inside a number"` → RED，报
`after "\"abc" the state describes itself as "inside a number", want "inside a string"`。

剩下的 7.7% 是 `switch` 之后的兜底 `return`，`class` 的七个常量都有分支，它不可达。

### 其余三个：都是本文件已经写过的结论

- **`otel.StartTrace` 55.6%。** 未覆盖的是 `NewTraceID`/`NewSpanID` 失败时的两条 `noteDropped`
  臂。本文件 9360 行前后已逐条排除，连「`crypto/rand` 文档说 never return an error 是不是推翻了
  注释」这个疑问都查过源码（默认 Reader 走 `drbg`，`Read` 自己 `fatal` 再 `panic`，永远不把
  error 交回调用方）。
- **`llama.feedForward` 66.7%。** 本文件已记「那 33.3% 是四个 `MatVec`/`kernel` 调用的错误返回，
  属于算术而不是信息」。
- **`llama.feedForwardRows` 64.7%。** 同一族。

**三条都不重新验证。** 本文件 1076 行那句「这一轮验证了哪些方向、结论是什么本身是下一轮的起点
——否则同样的四处会被再验一遍」说的就是现在这种情况：读记录比重跑省半小时，且不会得到新结论。

### 判据

**低覆盖率清单要先减掉已有结论，剩下的才值得补。** 这一轮 4 个候选里 3 个是本文件写过的，
1 个是真缺口。如果从最高覆盖率往下逐个试，会花掉四倍时间得到同样的结果。

`just check` 全绿。

## 第四十九轮：用真实 checkpoint 跑一遍主路径，四处都对，2026-12-06

前几轮都在测试与文档之间找缺口。这轮换了**实际运行**：用 README 推荐的那个 checkpoint
（`stories15M-q4_0.gguf`，19 MB）起服务，把 README 承诺的路径逐个走一遍。

### 起服务与端点

```text
orbix serving llama: 6 layers, 288 hidden, 6 heads, head dim 48, ctx 128, vocab 32000
scheduling: 8 active, 64 queued max, fifo policy
weights:    93.1 MiB resident
kv cache:   contiguous, about 1.7 MiB per request, 121.5 MiB for 8 active + 64 queued
```

四个端点全部正常：

| 端点              | 响应                                                                                        |
| ----------------- | ------------------------------------------------------------------------------------------- |
| `/healthz`        | `{"model":"llama","status":"ok"}`                                                           |
| `/v1/models`      | `{"data":[{"created":0,"id":"llama","object":"model","owned_by":"orbix"}],"object":"list"}` |
| `/v1/completions` | `{"choices":[{"finish_reason":"length",...,"text":", there was a little"}]}`                |
| `/v1/embeddings`  | 正常返回 288 维向量                                                                         |
| `/metrics`        | 计数器齐全，含 `orbix_requests_finished_by_reason_total`                                    |

### 一处看着可疑但**不是**缺陷的

`/v1/completions` 的响应里 `"logprobs": null` 在**未请求 logprobs 时也出现**。OpenAI 的 schema
里该字段 optional，多数实现是省略。

查了：`Logprobs *int \`json:"logprobs"\`` 没有 `omitempty`。但**对客户端而言两者等价**——
`json.loads('{"a":1}').get("logprobs")` 与 `json.loads('{"a":1,"logprobs":null}').get("logprobs")`
都是 `None`。实测确认过。

**这不是缺陷**：省略与显式 null 在 JSON 语义下都是「没有值」，SDK 反序列化到指针/可选类型都得到
nil。**不动它**——改 `omitempty` 会让 `logprobs: 0`（合法的「要 0 个替代项」）变成省略，那是真错。

### 内存读数：README 的 136 MiB 复算到了

实测 `ps -o rss=` 得到 **138.2 MiB**，横幅说权重 93.1 MiB、KV 121.5 MiB（8 active + 64 queued）。

`docs/configuration.md:428` 已经记着「`--max-tokens 1` 三次给出 134/137/138 MiB，表里的 136 MiB
坐在中间」。**我测到的 138.2 落在那个区间内**，文档的测量记录是准确的。

顺带确认了该页的一句设计说明是真的：**常驻内存跟参数量走（4 字节/参数），不跟文件大小走**。
19 MB 的文件 → 93.1 MiB 权重，因为 load 时全部展宽成 float32。

### 操作细节

- **端口被占用时 `serve` 报 `bind: address already in use` 就退出**，不会挂在那里。第一次我用了
  18099，撞上别的进程，横幅只留一行错误。
- 停止服务按端口找 pid（`ss -ltnp`），不用 `pkill -f`——那正是 `docs/troubleshooting.md` 写的
  坑，模式会匹配到执行它的 shell 自己。

### 判据

**这一轮没有找到缺陷，但「没找到」与「没跑过」是两件事。** 前面几轮的结论都建立在测试上，
而测试覆盖的是作者想到的路径；这次是拿真实文件把 README 承诺的四个端点走了一遍，四条都通。
README 里那两个数字（19 MB 文件、136 MiB 峰值）也各自复算到了。

`just check` 全绿。

## 第五十轮：实测取消与关停切断，两条 README 承诺都被观察到了，2026-12-06

上一轮走的是常规端点。这轮测两条**只在异常情况下才出现**的行为，都是 README 与
`docs/usage.md` 写明了的。

### 一、客户端挂断：`reason="cancel"`，生成确实停下

发一个 `max_tokens: 120` 的流，0.3 秒后杀掉 curl：

```text
before: 161
disconnected at 0.3s
  t+1s: 210
  t+2s: 210
  t+3s: 210
```

增长 +49 后在 210 处**停住**。`/metrics` 里 `orbix_requests_active` 回到 0，
`orbix_requests_finished_by_reason_total{reason="cancel"} 1`。

那 49 个 token 不是泄漏：取消检查发生在**每一轮解码之间**，一轮里的活跃序列会一起推进。
`docs/usage.md` 对挂断路径的原话是「the engine finishes the sequence with reason `cancel`，
and nobody is reading」，所以多算几轮是批量解码的固有粒度，不是缺陷。

### 二、关停切断：100 个请求全部 503，且服务说明了原因

单请求跑完只要 0.5 秒（2000 token），撞不上 1 秒的 grace。压到 100 个并发再发 SIGTERM：

```text
100 个请求，100 个 503
shutdown: a response was still in flight when the 1s grace expired; it was cut
status=503 duration=2.989112034s
```

**这正是 `docs/usage.md` 记的那条**：早前版本在同样情形下「closed the connection with no
response at all, which a client cannot tell apart from a crash」，测得四个请求全变成
`curl` exit 52。现在它们拿到 503 与一句说明。

两个细节都对上了：

- 503 的 `duration` 是 **2.99 秒**，不是 1 秒——grace 是「等到这个时间点开始切」，不是「在这个
  时间点已经切完」；切的动作本身还要走完。
- 服务在 stderr 上打印了 `shutdown: ... it was cut`，所以运维在日志里能看到这次切断发生过，
  不需要客户端报告。

### 测试的方法

这两条都不靠测试断言，而是**用真实二进制 + 真实 checkpoint 观察**。理由与上一轮相同：测试覆盖
的是作者想到的路径；这两条是「客户端不按常理出牌」的路径，只有在进程真的跑起来、信号真的送过去
时才完整。

### 判据

**「文档写了」与「我看到了」之间的距离，正是这两轮在测量的东西。** 上一轮测的是正常路径，这一轮
测的是异常路径，两轮都没有找到缺陷——但把它们写成读数，意味着下一个人不必再猜这两条是不是真的
发生过。

`just check` 全绿。

### 同一条守卫，同一天抓到三次

上面那节的参数名笔误是我第三次触发 `TestConfigurationDocNamesOnlyRealFlags`。三次都是**在正文里用
反引号引用一个别的程序的参数名**，而那个正则 `` `--([a-z][a-z-]*)` `` 会把它当成 orbix 应当支持的
flag。

前两次记在第四十四轮。第三次发生在**记录那两次的同一天**，而且是在写「这个守卫抓到过我」这句话
的时候又写了一遍。

这说明那条记录本身不够用——它说明了守卫会误报，但没给出**写的时候该怎么做**。补上：

**在正文里提到别的程序的参数时，不要用反引号包住它以两横线开头的形式。** 改写措辞（「uv 的离线
开关」「addr 写成 url」）比往 `notOurFlags` 白名单里加条目好：白名单是给**文档合法引用**留的例外，
而正文里逐字引用一个开关，通常并不是这句话需要的东西。

**写下这条之后，又犯了两次。** 一次是在这句本身写的规则里——用反引号举了一个两横线的例子，那个
例子正好就是规则要禁止的形状；另一次是上文回顾第三次触发时，把那个参数名又引用了一遍。

四次都发生在同一小时里，而且后三次都是在**记录前一次**的段落中。这说明问题不在"忘了规则"，而在
**这类段落的自然写法就是引用那个字符串**——描述一个关于反引号参数的规则，最省事的写法就是给出一
个反引号参数的例子。

可用的替代：不引用字符串本身，只描述它的形状（「以两横线开头的参数」），或者用中文说明它是什么
（「那个离线开关」）。这一节现在就是这么写的。

`just check` 全绿。

## 第五十一轮：`otel/exporter.go` 9 个站点，一个真缺口在「剥路径」的长度边界上，2026-12-06

追踪导出层此前只做过布尔返回扫描。这轮扫比较运算符：9 个站点、2 个存活。

### 真缺口：`normalizeEndpoint` 的 `len(s) >= len(tracesPath)`

`--otlp-endpoint` 接受两种写法：带 `/v1/traces` 与不带。归一化要把已经带上的路径剥掉，判据是
「后缀恰好是它」。

翻成 `>` 之后，**长度恰好等于路径本身**的输入不再被剥：

```text
normalizeEndpoint("/v1/traces")  -> ""            （正确，剥掉后为空，调用方再拼一次）
                                 -> "/v1/traces"  （翻成 > 之后，调用方拼出 /v1/traces/v1/traces）
```

既有测试六种输入全部长于 `/v1/traces`（最小是 `"http://host:4318"`），所以两种写法在它们上面
结果相同。**缺的就是长度相等的那个**。

补进 `TestExporterToleratesEndpointWithPath` 之后，注入 `>` → RED，报的是整个函数的意图：

```text
"/v1/traces" normalizes to "/v1/traces/v1/traces", which has the path twice
```

注意第二句来自既有测试里那条**属性断言**（「拼上路径后它恰好出现一次」）。我补的期望值断言只说
`want ""`，而属性断言直接说出了后果。**两条一起才完整**：期望值说明函数该怎么答，属性说明答错
时世界会怎样。

### 另一个存活是等价的

`if rejected := partialSuccessRejected(ack); rejected > 0` 翻成 `>= 0` 不红：没有拒绝时
`e.dropped += 0`，无副作用。与前面几轮记的零值守卫同族。

### 顺带：`just jinja-diff` 重跑一次，读数一字不差

```text
1509 cases compared, 1441 agree, 32 diverge by design, 370 refused by both
```

与第 32 轮建立「实跑史表」时那一行完全相同。**结构决定的读数应当稳定**——那次我记下这条判据时
只有一个读数，现在有了第二个。

`just check` 全绿。

## 第五十二轮：`gguf.go` 11 个站点，3 个存活全在同一行，其中一个是不可达的，2026-12-06

容器解析入口，此前只做过布尔返回扫描。11 个站点、3 个存活。

### 三个存活全在 `TensorData` 的同一行

```go
if start < 0 || start > size || n < 0 || n > size-start {
```

这是第 37 轮首见、第 42 轮再见的**兄弟守卫**：一行四个比较，翻一个其余仍拒同一输入。
那行上方的注释已经写明它的设计——**顺序是承重的**：先确认 `ti.Offset <= MaxInt64`，再算
`start`，最后才做 `size - start`，这样两个减法操作数都已知非负，求和与求差的溢出就不可能发生。

我验了一次顺序是否真的重要：把 `size-start` 改成 `size-n`。**不红**——因为 `n < 0` 在它前面，
所以 `size - n` 也不会下溢。这从反面确认了那句话。

### 但 `n < 0` 是不可达的

`n` 来自 `ti.Bytes()`，而 `QuantType.Size` 在字节数会溢出时返回 `(0, false)`，调用方在上面就
返回了。所以 `n < 0` 从来没有输入能到达。

写进注释：它留下的理由**不是**「将来可能有输入」，而是它陈述了这一行依赖的不变式——
`size - start` 是两个非负值相减。翻转它不红是正确结果，不是缺测试。

这与前面几轮区分的三类一致：**缺用例**、**兄弟守卫**、**不可达/等价**。这一行同时占了后两类。

### 判据

**一条注释写着「顺序是承重的」时，值得花一次注入去验证顺序。** 这次验证不红，而「不红」本身
说明了两件事：顺序确实通过别的守卫生效，且我改的那一处不是唯一承重点。

`just check` 全绿。

## 第五十三轮：`server.go` 49 个站点、19 个存活，补上的那条覆盖了分支但抓不住翻转，2026-12-06

`internal/server/server.go` 是剩余最大的未扫描文件。`SCOPE=pkg` 跑完 49 个站点、19 个存活
（38.8%），用掉约 50 分钟。

### 读到的第一个真分支：`blamed = "max_tokens"`

`context_length_exceeded` 的 `param` 要指向调用方该改的字段，代码按谁更大来分：

```go
blamed := promptParam(p.chat)
if maxTokens > len(promptTokens) {
    blamed = "max_tokens"
}
```

既有的 `TestContextOverflowCarriesItsCode` 只发「超长 prompt + `max_tokens: 1`」，所以
`max_tokens` 这半边**从没执行过**。补 `TestContextOverflowBlamesTheLargerOfTheTwo`：一个 1-token
prompt 配 400 的预算，对着 4 块的小池。

写这条时踩了两个坑，都是同一个原因——**我猜了消息的措辞而不是读它**：

1. 第一版断言消息含 `"400"`，实际打印的是 `403 positions`（1 token prompt + 400 预算）。
2. 第二版断言含 `"4 blocks"`，实际是 `"the pool holds 4 (64 positions)"`。

两次都是先跑、看真实输出、再改断言。

### 但这条测试抓不住 `>` → `>=` 的翻转

实测：翻成 `>=` 之后套件仍绿。原因直接——我用的 prompt（1）与预算（400）不相等，而 `>` 与 `>=`
只在相等时分开。要抓住它得让 `maxTokenS == len(promptTokens)`，那要求精确知道 fixture 的
tokenizer 把 prompt 切成几个 token，是个**脆弱的**测试。

所以这一条如实记为：**补上的是一次此前从未执行的分支**，不是一次能区分边界值的断言。两者价值
不同，混为一谈会让后来的读者以为这个边界有人看着。

### 剩下的 18 个存活

读过的部分（`if st.PoolBlocks > 0`、`if len(held) > 0`、`if len(p.stop) > 0`、
`if candidates > 1` 等）都是零值守卫，与第 47 轮 `pre.go` 同族：0 表示「不启用」，翻成 `>= 0`
后语义不变。`p.bestOf > 1` 出现三次，是同一个条件在三处判断。

**没有逐条验证剩下 18 个**：它们的形状与已确认的等价族相同，而 server 的每个站点要跑约 1 分钟。
判据同第 47 轮——**这 19 个里没有「某个具体输入会走错路」的形状**。

`just check` 全绿。

## 第五十四轮：上一轮说「脆弱所以不做」的那条边界，做出来了，2026-12-06

上一轮我给 `maxTokens > len(promptTokens)` 补了覆盖 `max_tokens` 分支的测试，但明确记下：**它
抓不住 `>` → `>=` 的翻转**，要抓住得让两值相等，而「那要求精确知道 fixture 的 tokenizer 把
prompt 切成几个 token，是个脆弱的测试」。

第二天回来复核这个判断，发现它错了——**不需要知道，可以让程序自己算**：

```go
n := len(tok.Encode(prompt, true))
fmt.Sprintf(`{"prompt": %q, "max_tokens": %d}`, prompt, n)   // 两值必然相等
```

「脆弱」的来源是**把数字写死**，而写死完全不必。`tok.Encode` 是同一个 tokenizer，返回的就是
服务端会看到的那个数。

### 构造时的第二个坑

第一版用 `prompt := "a"`（2 token），`max_tokens: 2`。两值确实相等，但 `2+2=4` 个位置**小于**
池的 64 个位置，请求正常完成，返回 200。

等式只是必要条件，还得让总量超过池。换成 37 token 的 prompt 配 `max_tokens: 37`，`74 > 64`，
才走到拒绝分支。

### 注入验证

```text
param = "max_tokens" with prompt and budget both 37 tokens, want "prompt": the split keeps
equality on the prompt side
```

`>` 翻成 `>=` → RED。

### 判据

**「这个测试会脆弱」是一个可以被推翻的判断，而推翻它的成本通常比绕开它低。** 上一轮我跳过了
这条，理由是「要精确知道 tokenizer 的切分」——那是把一个可以计算的量当成了必须写死的量。半小时
之后回来做，实际只多写了三行。

要区分的是：**脆弱**来自「依赖一个会变的外部值」，而 `tok.Encode` 不依赖外部，它用的是被测系统
自己的那一份。真正脆弱的写法是 `max_tokens: 37` 里那个 37。

`just check` 全绿。

## 第五十五轮：复核第 47 轮「形状相同所以没验证」的判断，结论对，但补了一个直接测试，2026-12-06

上一轮学到「『这个测试会脆弱』可以被推翻」，于是回来复核第 47 轮那个更宽的判断：`pre.go` 的 36 个
存活里我读了前几个，认为「形状都是零值守卫」，其余没逐个验证。

挑其中当时推理得最不牢的一处：`punctLetterRunLen` 的

```go
n := runeLenAt(s)
if n != 1 || s[0] >= 0x80 {
    return 0
}
```

第 47 轮我写的是「翻成 `n < 1` 时多字节字符被后半句拦住；翻成 `n > 1` 时 `n == 1` 照旧通过」——
**只推理，没实测**。

### 实测三种翻转

```text
n != 1 -> n < 1      全绿
n != 1 -> n > 1      全绿
s[0] >= 0x80 -> >    全绿
```

第三种值得单独确认：`> 0x80` 会放行首字节恰好等于 `0x80` 的输入。探针跑下来
`punctLetterRunLen("\x80abc")` 仍是 0——因为 `\x80` 不在下面那个 ASCII 标点范围里，**两半仍然
兜底**。与第 47 轮的推理一致。

### 但补了一个直接测试

不是因为判断错了，是因为读探针输出时发现**这个函数一行测试都没有**，而它的行为里有一条不显然：
`"!"` 单独返回 0（表达式要求标点后至少一个字母），`"a!b"` 返回 0（首字符必须是标点，不是「含标点」）。

`TestPunctLetterRunLen` 十一个用例。三条注入：删掉 `isPunct` 检查 → 2 处红；`i := 1` 改成
`i := 2` → 6 处红；删掉非 ASCII 守卫 → **不红**（与前一段的推理一致，是等价变异）。

### 判据

**复核「我当时没验证」的判断时，正确的产出有两种：推翻它，或者用实测确认它。** 这一轮是后者，
而顺带发现的东西（一个零测试的函数）不属于原判断范围——它是我为了复核而读代码时才看见的。

这与第 54 轮不同：那次判断是错的，这次是对的。**两次都值得回来一趟，因为「我当时为什么跳过」这个
理由本身需要证据。**

`just check` 全绿。

## 第五十六轮：一个守卫失败时说不出谁失败了，修的是报告不是守卫，2026-12-06

第 44 轮记过一个低频冲突：`TestModelsDocStatesTheNoGateSkipCount` 会递归起一整套子进程测试，在
`-shuffle` 下约十次里有一次子进程失败。当时的结论是「机制清楚、频率已测、改动风险高于代价，不改」。

这轮去读那个失败到底长什么样，发现**问题不在冲突，在报告**：

```text
skipcount_test.go:41: running the suite with no gates set: exit status 1
    === RUN   FuzzPreSplit/seed#12
    === RUN   FuzzPreSplit/seed#13
    ...
```

`t.Fatalf` 用的是 `lastLines(out, 40)`——**输出末尾 40 行**。而 Go 的测试输出里，最后 40 行通常是
最后几个包的 PASS，失败的包早在几百行之前。所以这条消息说了「子进程失败」，**没说哪一条测试失败**。

### 改法：先找 FAIL 行，找不到才退回末尾

`failureLines` 扫输出，从 `--- FAIL:` 或 `panic:` 开始捕获，到下一个**列首非缩进**的行结束——
那是失败的测试名加它下面缩进的原因，正好是诊断需要的那几行。

第一版把窗口设成固定 12 行，探针一跑就发现它把后面的 `--- PASS` 也吞进来了。改成「遇列首行即停」
之后：

```text
--- FAIL: TestArchitectureReviewSizeTableMatchesTheCode (0.16s)
```

一行，准确。而且这条是**真失败**——我改了 `skipcount_test.go` 的行数，文档表没同步。

### 为什么这比修冲突更值得

冲突是 1/10 概率、机制清楚、代价已知。而**报告失效是每次失败都发生的**：只要子进程因为任何原因
失败，这条消息就帮不上忙。一个守卫在它最需要说话的时候说了句无用的话，这比它偶尔误报更糟。

第 43 轮修 `just fuzz` 的覆盖行、第 46 轮给 `mutate-cmp` 加进度行，都是同一条：**门槛的输出要能
回答问题**，而不是只要「跑完了」三个字。

### 判据

**诊断消息本身也是被测行为。** 一条只在失败时执行的消息，正常路径永远不经过它——这与
`jsongrammar.State.String` 那次（第 48 轮）一样，区别是这次它是真的坏了，而且坏法很隐蔽：
它打印了 40 行看起来很像证据的东西。

`just check` 全绿。

## 第五十七轮：给上一轮写的诊断函数补测试，其中一条用例自己先失败了，2026-12-06

上一轮把 `failureLines` 写好了，用一次真实失败验过它能指出
`TestArchitectureReviewSizeTableMatchesTheCode`。但那是一次性的观察——**函数本身没有测试**，
而它只在失败时执行，绿色套件永远走不到。

`TestFailureLinesFindsTheFailure` 五个用例：失败加缩进原因、子测试带原因、两个包各失败一次、
一次 panic、以及没有 FAIL 行时的兜底。四条注入：

```text
删掉「遇列首行即停」的规则     -> 3 处红
删掉 panic 分支               -> 0 处红   ← 用例有问题
删掉落回末尾                  -> 2 处红
删掉行数上限                  -> 1 处红
```

### 没红的那一条：用例没有区分两条路径

panic 用例的输入是纯粹的 panic 输出，里面**没有 `--- FAIL` 行**。删掉 panic 分支之后，函数扫不到
任何失败，于是走「没有失败行 → 退回末尾 40 行」，**而末尾恰好就是那段 panic 文本**——断言照样通过。

这是「一条对着错误实现仍然绿的测试」，本文件写过好几次的形态。改法不是换断言，是**换输入**：在
panic 前面放一个别的包的 `--- FAIL`，兜底路径就不再包含它。

改完之后同一注入 → 2 处红。

### 判据

**一个专门处理失败消息的函数，正常的失败测试抓不住它的分支。** 这类函数的所有分支都要靠**构造的
输入**区分，而不是靠"跑一遍看看对不对"。上一轮我用一次真实失败确认了主路径能用，那个观察是真的，
但它只覆盖了「有 FAIL 行」这一种输入。

「我见过它工作」与「它的每条路径都被区分过」之间差着这些构造用例。

`just check` 全绿。

## 第五十八轮：`server.go` 的布尔返回扫描，20 个里 2 个存活，都是已记录的不可达，2026-12-06

`server.go` 做过 `mutate-cmp`（第 53 轮，49 个站点），但**布尔返回从没扫过**——两套配方查的是
不同的东西：一个翻 `>` 与 `>=`，一个翻 `return true` 与 `return false`。

```text
internal/server/server.go: 20 candidate site(s)
2 of 20 survived
```

### 两个存活

**line 2114**（`writeItem` 的 `<-done` 分支）的注释早就写了：

> Unreachable through this function, and kept anyway... Measured -- this line has 0 executions over
> the whole package's tests, and flipping it to `true` leaves every test green.

**line 3652**（`json.Marshal` 失败）同样有注释：

> Unreachable with the payloads built here -- maps of strings, ints, nils and nested maps of the
> same, none of which can fail to encode.

### 一次差点写错的核对

我第一次读第 3652 行时，`sed -n '3650,3670p'` 打印的窗口落在 `send` 的 `Fprintf` 分支上，于是我
以为它指的是「写失败返回 false」，并去验证那条路径——**那条路径是有测试的**
（`TestStreamStopsWhenWritesFail`，翻成 `true` 立刻红）。

按行号精确翻转（`sed -n '3652p'` 得到 `return false`，正是 `json.Marshal` 那个）才看清：
**不红，因为不可达。**

差一点把「我读错了行」记成「mutate 漏判」。判据：**读注释时先读 `sed -n "<line>p"` 给出的那一行
本身**，不要用它的上下文反推它说的是哪一句。

### 判据

**两套变异配方各查一半。** 一个文件扫过 `mutate-cmp` 不等于它的布尔返回被查过，反之亦然。
`server.go` 是最后一个同时需要两遍的大文件；至此 `internal/` 下所有 10 个以上站点的文件都至少
被一套覆盖过，其中主要包两套都跑过。

`just check` 全绿。

## 第五十九轮：三处核对都没发现缺陷，以及同一个坑第五次踩到，2026-12-06

这轮换了三个方向，都没有找到可以改的东西。记录是为了下一轮不必再试这三条。

### 一、`release-preview` 只列 20 条，而区间有 65 个提交

`just release-preview` 报 `0.4.0 → 0.5.0`，`Feat` 两条、`Fix` 十五条、`Refactor` 若干。

但 `git log --oneline v0.4.0..HEAD | wc -l` 是 **65**。

差额全是 `test(...)` 与 `docs(...)` 提交——**Conventional Commits 的默认行为**，这两类不进
changelog。核对过：`feat` 与 `fix` 的提交数与预览逐条对得上，没有遗漏。

这一点值得写下来，因为本会话新增的提交**大多**是 `test` 和 `docs`。它们改变的是测试与记录，对
使用者不可见，所以不出现是正确的——但这也意味着**第 31 轮以来的三十多个提交，在下一版的 changelog
里几乎不会留下痕迹**。那是这套约定的本意，不是事故。

### 二、README 的 quick start 报错消息与退出码

```bash
orbix serve --model ./models/qwen2.5-7b-instruct-q4_0.gguf --addr :8080
orbix: serve: open ./models/...: no such file or directory     exit 1
```

README 自己写着这条命令会答 `no such file or directory`，实际一致，退出码 1。第 49 轮跑过同一路径
（用的是 `/tmp` 下的真实模型），这轮补上了「文件不在时」的那一半。

### 三、`report` 的错误到退出码映射

`main` 把 `report(run(...))` 交给 `os.Exit`，映射本身有测试（`TestCommandHelpIsNotAFailure`
直接断言 `report` 的返回值，理由是 `main` 会结束测试进程）。`-h` 返回 0、其他错误返回 1，都覆盖了。

### 同一个坑，第五次

第二条里我第一次读退出码用的是：

```bash
./bin/orbix serve ... 2>&1 | head -3; echo "--- exit=$? ---"
```

读到 `exit=0`，而真实退出码是 1——**`$?` 属于 `head`**。这正是第 55 轮记作「第四次」的那个形态，
而我在**它自己的笔记写在三行之前**的情况下又踩了一次。

前四次我记的判据是「先问 `$?` 属于谁」。这次的操作教训更具体：**需要退出码时，把输出重定向到
文件或用 `>/dev/null`，不要接管道**。判据是给人看的提醒，而 `>/dev/null` 是改动作本身。

`just check` 全绿。

## 第六十轮：把一件记了五次的事，搬到会被查到的那一页，2026-12-06

「管道吞退出码」在本文件里出现五次，最近一次就在上一轮的笔记里。第五次之后我改的做法是：
**把判据搬到 `docs/troubleshooting.md` 的「Verifying that a test can tell right from wrong」一节**——
那是讲验证方法的地方，也是遇到这类问题时会去查的页。

### 为什么是搬家，不是再记一次

本文件是**档案**：它记录每次踩坑的条件与结论，适合回答「这件事以前发生过吗」。而一个人手上的
命令行读到 `exit=0` 时，他去查的是 troubleshooting，不是 12000 行后的审计记录。

同一件事写两处会分叉，所以这一页写的是**可执行的做法**，历史次数只在其中一句里：

```bash
orbix serve --model M >/tmp/out.log 2>&1
echo "exit=$?"        # orbix's own status
cat /tmp/out.log
```

并补了两个本节原先没提的形态：`set -o pipefail` 只在子 shell 里生效，且它救不了「生产者被
SIGPIPE 杀掉而 `head` 正常退出」；`$(cmd | head -1)` 里的 `$?` 同样属于 `head`。

### 验过

```text
documented form: exit=1    ← 读到真实码
pipe form:       exit=0    ← 读到 head 的
```

文档里的写法照抄能跑，且结论与它声称的一致。**一段说「不要这样做」的文档，要能证明另一种做法
真的不同**，否则它只是偏好。

### 本轮另外三项核对，都没能改

- `release-preview` 的 `0.4.0 → 0.5.0` 与 `feat`/`fix` 提交逐条对得上；差额的 `test`/`docs`
  提交不进 changelog 是 Conventional Commits 的本意。
- `.gitignore` 的 `/bin/` 与 `/.cache/` 都真的生效（`git check-ignore -v` 验过）。
- `just clean` 之后 `bin/` 与 `.cache/` 都不在。

这三项都没有成为改动，因为行为已经是对的。**「查了、对、不需改」也是一种产出**，写在这是为了
下一轮不再走一遍。

`just check` 全绿。

## 第六十一轮：`troubleshooting.md` 给的清理脚本会杀掉别人的服务器，2026-12-06

上一轮把这个文档的一节改了，这轮顺手验证它别的段落里的可执行片段。**发现一处真缺陷。**

### 原片段

```bash
ss -ltnp 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u |
while read p; do
    case "$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)" in
        *orbix*) kill "$p" ;;
    esac
done
```

它先取出**所有**监听端口的进程，再按 cmdline 里是否含 `orbix` 过滤。问题是：**它筛的是
「这是不是一个 orbix 服务器」，而要做的是「哪一个占着我刚起的端口」。**

实测（本机当时有三个 orbix 在跑，两个是更早会话留下的，分别监听另外两个端口）：

```text
would kill <pid>   /tmp/orbix serve --addr 127.0.0.1:18100
would kill <pid>   /tmp/orbix serve --addr 127.0.0.1:18101
would kill <pid>   ./bin/orbix serve --addr 127.0.0.1:18999   ← 只有这个是本轮的
```

**照抄这段脚本会杀掉别人的服务器**，而它出现在标题为「Stopping a server you started」的一节里。

### 改成按端口精确匹配

```bash
port=8080
pid=$(ss -ltnp 2>/dev/null | grep ":$port " | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2)
[ -n "$pid" ] && kill "$pid"
```

实测：起两个服务（18997、18996），只杀 18997，18996 仍在。

### 顺带修正上一轮的一个错判

上一轮我写「`troubleshooting.md` 没有被任何守卫读取」。**错。** 我当时只 grep 了文件名，没找
「哪个测试读了这份文档」。这轮改完立刻被 `TestDocsWithMeasuredFiguresDeclareThemSnapshots` 抓到：
它要求任何带测量数字的文档声明这些数字是快照、说明为什么不设守卫、并给出复现方法。

我的新段落里写了三个进程号，被它当成测量值数了进去。**这正好演示了这条守卫的用途**——它也顺便
说明「没有守卫」这个结论必须先找过引用，不能靠文件名 grep。

### 这一处为什么之前没被发现

它是**一个能跑通的片段**——在一个只有你自己一个 orbix 的机器上，它清得干净，行为完全正确。
缺陷只在「同机还有别的 orbix」时出现，而那正是真实开发机上的常态（本机就有两个更早的会话留下的）。

这与本文件记过的另一条同型：**「在我的机器上正确」与「正确」之间，差的是环境里还有别人。**

`just check` 全绿。

## 第六十二轮：手工变异步骤少了 trap，而 trap 的写法本身有两层错，2026-12-06

上一轮修 `troubleshooting.md` 的清理脚本，这轮继续查同一页的其它可执行片段。

### 第 45 轮写的那段手工变异步骤没有 trap

```bash
cp internal/quant/dequant.go /tmp/dq.bak
# change exactly one constant, then:
go test ./internal/quant/ -count=1
cp /tmp/dq.bak internal/quant/dequant.go    # restore in the same breath
```

`cp` 恢复在 `go test` 之后。**脚本被信号打断时它就不会执行**，改动留在树里，下一次
`go build` 直接编译它。实测：给持着改动的脚本发 SIGTERM，`git status --short` 显示文件仍被修改。

`just mutate` 与 `just check-guard` 都有 trap，理由写在它们的注释里（「two source files stayed
modified, and the next `go build` compiled them」）。**文档教人手工作同样的操作，却没有带那个
保护**——这是「配方里做对了、文档里漏了」的形态。

### trap 的两种写法，都不够

第一版我写 `trap '...restore...' EXIT INT TERM`。测下来 TERM 到达时**不恢复**。

查原因：bash 把一个 trap 推迟到当前正在跑的子进程结束。`go test` 是子进程，所以信号只送到
bash 时，handler 要等它跑完才执行——那不是打断。

换成 `just mutate` 用的那种（`trap 'exit 130' INT` + `trap 'exit 143' TERM` + `EXIT` 恢复），
**仍然不恢复**：同一个推迟规则也适用于这一层，因为 `sleep`/`go test` 还是子进程。

真正让它立刻生效的是**把信号发给进程组**：

```bash
kill -TERM -$pgid     # 子进程一起收到，bash 才能立刻处理
```

实测对比：发给单个 pid，两种写法都不恢复；发给进程组，立刻恢复。

### 判据

**「加了 trap 就安全」是错的。** trap 保证的是「进程正常退出或收到它能处理的信号时执行」，而
bash 处理信号的时机受子进程影响。文档现在写清了三层：要 trap、要 `exit N` 形式、以及信号要发给
进程组才会立刻生效；并保留 `git status --short` 作为最后一道检查，`kill -9` 不在任何 trap 的
覆盖范围内。

`just check` 全绿。

## 第六十三轮：`healthcheck --addr` 传完整路径会拼成 `/healthz/healthz`，2026-12-06

继续查 `usage.md` 的可执行片段时发现的。

### 缺陷

`docs/usage.md` 的示例用的是 `--addr http://127.0.0.1:8080`（基础 URL），而 `cmdHealthcheck` 是
`trimTrailingSlash(addr) + "/healthz"`。传 `--addr http://host:8080/healthz`——**也就是一个人从
`curl` 里复制出来的那个 URL**——得到：

```text
orbix: healthcheck: http://127.0.0.1:18899/healthz/healthz answered 404, want 200
```

代码此前已经处理了「只有 `host:port`、没有 scheme」的情况并给出清楚的修法，但没处理「已经带了
探测路径」。而后者更常见：标志名是 `--addr`，帮助文本写 "base URL of the server to probe"，读者
很难从这两处推断出「不要带路径」。

### 改法：接受两种写法

```go
base := trimTrailingSlash(*addr)
url := base
if !strings.HasSuffix(base, "/healthz") {
    url = base + "/healthz"
}
```

实测三种写法都通：`http://h:p`、`http://h:p/`、`http://h:p/healthz`。回归注入（去掉
`HasSuffix` 判断）→ `TestHealthcheckReportsSuccessAndFailure` 红。

文档也补了一句：两种拼法探测同一个端点，第二种被接受是因为它是从 `curl` 复制出来的形态。

### 判据

**错误消息说清了「拿到了什么」，不等于说清了「该怎么办」。** 原来那条 404 消息把
`/healthz/healthz` 原样打印出来——信息是完整的，但读者要自己看出是拼接造成的。这与本文件记过的
「`serve` 收到裸 `host:port` 时报告 parser 看到的东西」是同一类：那条代码特意把它改成了可操作的
提示，而这条没有。

一个标志的可用性由**最可能被填进去的那个值**决定，不是由文档示例里的那个值决定。

`just check` 全绿。

## 第六十四轮：一条断言「有错误」的测试，删掉被测代码它还是绿的，2026-12-06

接着上一轮的 `healthcheck`，这轮看它参数校验的测试覆盖。

```go
_ = captureStdout(t, func() {
    if err := cmdHealthcheck([]string{"--timeout", "0s"}); err == nil {
        t.Error("a zero timeout was accepted; every probe would fail without saying why")
    }
})
```

断言是 `err != nil`。而这条命令**没有传 `--addr`**，于是它去探 `http://127.0.0.1:8080`，
那个端口上没有服务，连接失败，`err` 自然非 nil。

实测：**把整个 `--timeout <= 0` 分支删掉，这条测试照样绿。** 它测的是「本机 8080 上有没有服务」，
不是「零超时被拒」。

### 改法

两处都改：

1. **断言消息里的数据**而不是错误的存在——`strings.Contains(err.Error(), "must be positive")`。
2. **给一个必定连不上的 `--addr`**，让连接错误在任何情况下都存在；这样「不是 must be positive」
   就被唯一地解释为「超时检查没生效」。

补了负数用例：`0s` 与 `-1s` 两侧都查，因为 `<= 0` 翻成 `< 0` 时只有 `0s` 会露出来。

注入验证两条：

- 删掉整个 `--timeout <= 0` 分支 → RED
- 翻成 `< 0` → RED，报的是
  `--timeout 0s failed with "...connection refused", which is not the refusal that should have caught it`

第二条正是新断言的用处：它没有说「测试失败」，它说的是**哪个错误顶替了本该出现的那个**。

### 判据

本仓 AGENTS.md 已写着「断言错误消息时断言消息里的数据」，而这条测试违反它已有很久。违反的形态
很常见：**`err != nil` 在没有服务的机器上永远成立**，所以它看起来一直是绿的、一直在测东西。

判据可以更硬一点：**把被测的那几行删掉，测试还绿吗？** 这一条如果早跑一次，就不用等到今天。

`just check` 全绿。

## 第六十五轮：用「删掉被测代码还绿吗」这条判据扫了一圈，没找到第二处，2026-12-06

上一轮那条 `--timeout 0s` 的空断言，判据是「把被测的那几行删掉，测试还绿吗」。这轮拿它回头查
同类。

### 查过的三类

**一、断言 `err != nil` 的拒绝测试。** `cmd/orbix` 里有 106 处 `err == nil` 判断、190 处
`err != nil`，逐个删不现实，所以按「这个调用会不会做 IO」筛：

- **纯函数**（`promptFromStdin`、`validateBenchFlags`、`checkBestOf`）：错误只能来自被测逻辑，
  `err != nil` 是有效的。这类安全。
- **会做 IO 的**（`cmdBench`、`chatSession`、`cmdHealthcheck`）：有风险，逐个看。

`TestBenchPropagatesSetupErrors` 与 `TestPromptFromStdinRefusesEmpty` 都是**既断错又断消息**，
后者甚至在注释里写明了为什么：

> "err was not nil" cannot tell that message apart from the tokenizer's "prompt encoded to no
> tokens" it was written to replace.

**这个仓库对这一点是有意识的**，上一轮那条是孤立的疏漏，不是通病。

**二、`--block-size` 的边界。** 512 通过、513 拒绝，两侧都断言。注入 `>` → `>=` → RED。

**三、`/v1/embeddings` 的两种 `encoding_format`。** 起服务实测，`base64` 解码后与 `float`
数组**逐位相同**：

```text
decoded:  [0.034578, 0.012313, 0.953786, 0.298238]
expected: [0.034578, 0.012313, 0.953786, 0.298238]
```

这是外部契约（little-endian float32 的 base64），解错的话客户端拿到的是乱码而不是错误。

### 判据

**「删掉被测代码还绿吗」这条判据要按「错误能不能从别处来」预筛，不是逐个删。** 会做 IO 的调用
是风险点，纯函数不是——后者没有别的错误来源。这样 296 处断言缩到十几个可疑点。

`just check` 全绿。

## 第六十六轮：一次收尾盘点，以及「还能做什么」的当前答案，2026-12-06

这轮没有产出改动。做的是把「哪些方向已经查过、结论是什么」汇总一次，供后续会话判断从哪继续。

### 已跑过且通过的门槛

| 门槛                                 | 最近一次 | 结果                                     |
| ------------------------------------ | -------- | ---------------------------------------- |
| `just check`                         | 本轮     | 绿                                       |
| `just docs` / `just hooks`           | 本轮     | 绿                                       |
| `just test-race`                     | 本轮     | 绿                                       |
| `just isolate`                       | 本轮     | 绿（串行；与 race 并行会互相干扰，见下） |
| `just fuzz`（10 个 target × 60 s）   | 第 43 轮 | 全 PASS                                  |
| `just jinja-diff`                    | 第 51 轮 | 1509/1441/32/370，与建表时一致           |
| `just xcheck-fixture/quant/rope/pre` | 第 44 轮 | 四条全对，数字与守卫一致                 |
| `just stress`                        | 第 44 轮 | ok，3 cancelled                          |
| `just cross`（五平台）+ 产物验证     | 第 43 轮 | 全构建，`no dynamic section`             |
| `just release-preview`               | 第 59 轮 | 0.4.0 → 0.5.0，与提交逐条对得上          |

**没跑成的两条**：`just bench`（本机 load average 长期在 130–460，128 核满载，读数不是内核的性质）；
`just docker`（这台机器没有 docker）。两者都记在第 43 与 59 轮。

### 已扫过的代码范围

`mutate`（布尔返回）与 `mutate-cmp`（比较运算符）两套配方，覆盖了 `internal/` 下所有 10 个以上
站点的文件；主要包两套都跑过。第 58 轮那次 `server.go` 的布尔返回扫描是最后一块拼图。

第 45 轮补了第三类——**算术常量变异**，只能手工，`internal/quant/dequant.go` 上验过。

### 覆盖率

`just coverage` 的 0% 清单是 7 项，全部是 `cmd/orbix/main.go` 的 `main` 与 `scripts/count.go` 的
`main` 加四个辅助函数——**这个清单自第 48 轮以来没有变过**，每一轮补的测试都加在已经有覆盖的
包上。`internal/` 各包的覆盖率在 93.8% 到 100% 之间。

### 一条操作教训，这轮又验证了一次

`just isolate` 与 `just test-race` **不能并行跑**：两者的递归子进程会各起一整套 `go test ./...`，
互相读到对方正在改的文件，表现是随机某条读文档的守卫失败。第 31 轮修过 `check-guard` 的同类冲突
（给文档加 flock），但那条锁只保护配方自己，保护不了两个递归套件。串行跑就没事。

### 当前能想到的下一步

以下几点是这一轮盘点后剩下的、还没人做过的：

1. **`just bench` 需要一台空闲机器**。`docs/performance.md` 里的加速比都是快照，在一台负载 400 的
   机器上无法复核。这不是代码问题，是环境。
2. **`just docker` 需要 docker**。镜像的 uid、HEALTHCHECK 端口那些断言在有 docker 时才能端到端验。
3. **真实 checkpoint 的覆盖**：`just skips` 现在是 `gates set: 0 of 14`。本机 `/tmp` 有
   `stories15M-q4_0.gguf` 一个，把它设成 `MODEL=` 能多跑出一批被跳过的测试。

第 3 条是这一轮盘点里唯一**现在就能做**的，所以当轮就做了：

```text
MODEL=/tmp/stories15M-q4_0.gguf just skips
gates set: 1 of 14
skipped: 24
```

27 → 24，三个被 gate 的测试真的跑起来了。其中 `TestRopeMatchesReferenceLogprobs` 是与 llama.cpp
参考值逐值对拍的（0.24 s），它此前每一轮都是跳过的。`docs/models.md` 的阶梯表把 no-gate 记作
27，1 个 gate 少三个测试，与这次读数一致——那张表**故意不设数字守卫**（理由写在页面上：gated
测试一增减数字就变，守它会在无关提交上红），但它守的**形状**这次对上了。

`just check` 全绿。

## 第六十七轮：阶梯表多了一个三 gate 的读数，守卫的注释却只认得「六个」，2026-12-06

上一轮把 `MODEL` 一个 gate 设起来，跳过数从 27 降到 24。这轮发现本机还有 Qwen2 与 Gemma 3 的
真实 checkpoint（`/tmp/qwen2-good.gguf`、`/tmp/gemma-3-270m-it-Q8_0.gguf`），于是三个一起设：

```text
gates set: 3 of 14
skipped: 13
```

两次测量一致。逐条列出剩下跳过的 13 个，与文档那句「三个是 dump 开关、七个需要另外的文件」对得上：
3 + 10 = 13，其中 10 是我这组少了 `GEMMA2_MODEL`、`QWEN3_MODEL` 等带来的。

### 表加了一行，守卫的措辞就跟不上了

`skipTableRows` 的注释原文写的是「none, the six, all fourteen」，变量叫 `six`：

```go
six := 0
for _, r := range rows[1 : len(rows)-1] {
    six = max(six, r)
}
```

新加的行是**三个** gate，这两个名字都在描述一件不再成立的事。检查本身没问题（不变量是「设了
gate 不能比不设更多」），但**读代码的人会以为中间行必须是六个**。

改成 `worst`，注释改成「中间的每一行是一组测过的 gate，设几个是文档的事，不是这个检查的事」。

顺带修了一处：错误消息里引用了 `six` 这个已删除的变量，改成一个有名字的常量 `sixGateSkips`，
并让它与句子所解释的那一行（六个 gate、跳过 10）绑定，而不是与「最大的那一行」绑定。

### 注入验证

把三 gate 那行的 13 改成 30（大于 no-gate 的 27）：

```text
the table says 27 skip with no gates and 30 with some gates; setting gates cannot raise the count
```

### 判据

**给一个守卫加数据时，先看它的措辞还成不成立。** 这条检查的逻辑对「任意多组 gate」都成立，
但它的注释、变量名和错误消息都写死了「六个」。不改这些，下一个读到 `six := max(...)` 的人会
以为中间行必须是六个，从而不敢加第四行。

`just check` 全绿。

## 第六十八轮：句子说「three」然后点名三个测试，那个 three 是写死的，2026-12-06

上一轮给阶梯表加了三 gate 的行，顺带发现「the middle row」这句话在表里有两行中间行之后不再唯一，
改成「Each row between those two is one measured set of checkpoints」。

改的时候注意到同一段里还有一句更值得查：

> three are the `ORBIX_*` dump switches (`TestDumpRope`, `TestDumpDequant`, `TestDumpPreSplit`),
> which read no checkpoint at all

守卫里读它的是 `dumpSwitch, others := 3, countWord(t, m[1])`——**那个 3 是字面量**。

### 实测：把 three 改成 four，守卫不变红

```text
three -> four  ->  ok（绿）
```

因为守卫从来不读这个词，它自己有一个 3，而 `3 + 7 = 10` 与行上的 10 对得上。文档说四个、列了三个
测试名，守卫照样绿。

### 改法：两个数分别读出来，互相比较

- `dumpSwitchSentence` 抓「N are the `ORBIX_*` dump switches (A, B, C)」里的**两个**部分；
- `claimed` 是那个数词（复用已有的 `countWord`，认得 `three`/`four` 这类）；
- `listed` 是括号里按逗号数出来的个数；
- **两者不等就失败**，再用 `listed` 参与 `3 + 7 = 10` 那个求和。

名字本身真不真，由既有的 `TestDocsCiteRealTestNames` 负责——这里只数个数。

### 注入

```text
three -> four:
the sentence says 4 dump switches and then lists 3 tests; the count and the list have to agree,
and only the list is checkable against the tree
```

### 一个附带修：错误消息曾经打印整篇文档

第一版把 `doc` 整个塞进 `%q`，反向验证时终端刷出了 800 行 Markdown。改掉：错误消息说清两个数不
一致即可，读者要看全文自己会去开文件。

这是本文件记过的「`lastLines` 打 40 行 fuzz PASS」的同一类——**失败消息的长度也是一种设计**。

### 判据

**守卫里出现的字面量，问一句「它和文档里的哪个词是同一个事实」。** 是同一个事实就得从文档读，
不能各存一份。`3` 与文档里的 "three" 正是这种关系，而它藏在一个二元赋值里，看起来像代码而不是数据。

`just check` 全绿。

## 第六十九轮：拿上一轮的判据扫全仓，没有第二处，2026-12-06

上一轮的判据是「守卫里的字面量，问它和文档里的哪个词是同一个事实」。这轮把它套到 `internal/arch`
与 `internal/quant` 的所有计数类守卫上。

### 扫法

三条，按成本从低到高：

```bash
rg -n ":= [0-9]+, countWord|:= [0-9]+, [a-z]" internal/*/*_test.go        # 与上一轮同形的赋值
rg -B4 'if .* != [0-9]+ \{' internal/arch/*.go | rg -A4 "says [0-9]+"      # 注释说了数、断言比数
rg -n "func Test(\w+Count|\w+Number|\w+Size)" internal/arch/*_test.go     # 所有计数类守卫
```

第一条与第二条都是空。第三条有十个，逐个读了。

### 读到的

- **`TestModelsDocStatesTheSameGateCount`**：从 `modelGateEnvVars` 数出来，不写死。
- **`TestLintConfigCommentsCiteTheRealLayerNumbers`**：从 `layers_test.go` 的层表反查名字，比的是
  名字到编号的映射，不是单独一个数。
- **`TestLintConfigExclusionCountIsReproducible`**：不读文档，**重跑一遍 lint** 得到数字再比。
- **`TestFixtureGeneratorTensorCountMatchesTheLayout`**、两个 `CrossCheckCountMatchesTheCorpus`：都从
  产生这个数的代码复算。
- **`recipes_test.go` 的 `archs != 2`**：表面是字面量，但紧接着有一段双向的名字集合比对
  （README 说的每个平台 yml 都得建，yml 建的每个平台 README 都得说）。那个 `2` 是冗余的辅助断言，
  真正的不变量在下一段。

**十条里没有一条是上一轮那个形状。** 上一轮 `3` 的问题不是「用了数字」，而是**那个数字与文档里的
一个词是同一事实，却各存一份**；这十处的数字要么从源头读出来，要么与名字集合互为补充。

### 一个附带确认

`just skips` 的实测输出与文档写的格式逐字一致：

```text
gates set: 0 of 14
skipped: 27
```

### 判据

**「没有第二处」是一个需要证据的结论，不是一个可以省略的方向。** 这轮没有产出改动，但三条扫法和
十条守卫的读法写下来了——下一轮如果有人想再扫一遍，会先看到这里的结论。

`just check` 全绿。

## 第七十轮：两条只活在档案里的规则，搬进 troubleshooting，并复现了它的说法，2026-12-06

AGENTS.md 对 `docs/engineering-notes.md` 有一条约束：**它是档案，可以长，但不得成为任何规则的
唯一出处**。

这轮按这条查了一遍本会话写进档案的规则，找到两条只在档案里的：

1. **「删掉被测代码，测试还绿吗」**（第六十四、六十五轮）。用来判断一条断言是否真的在测那段代码。
2. **「守卫里的字面量与文档里的词是不是同一个事实」**（第六十八轮）。

两条都搬进了 `docs/troubleshooting.md` 的「Verifying that a test can tell right from wrong」一节——
那一节讲的是「怎么判断测试有没有判别力」，正是它们该待的地方。

### 复现了文档里的说法

第一条现在写着：

> a `--timeout 0s` case that called the command without `--addr` was really testing whether anything
> listened on the default port, and stayed green with the whole timeout check deleted.

这不是回忆，是这轮当场重新做出来的：

```text
旧测试形态（err == nil）+ 删掉 --timeout <= 0 分支  ->  ok（绿）
新测试形态（断言 "must be positive"）+ 同样删掉    ->  FAIL
```

两次注入都在同一个包里，唯一差别是断言读不读消息。

### 一个观察

第 64 轮修这条测试时，我并不知道它的旧形态在删掉检查后会绿——那是**推断**（`err != nil` 的理由
听起来充分）。这轮实测确认了推断成立。**推断与实测在这里给出同一个答案，但只有后者能写进文档当
证据。**

### 判据

**写进档案的每一条「判据」，问它在其它页有没有位置。** 有就搬过去，档案那处改成指针或只记案例。
这一轮搬了两条；`troubleshooting.md` 的验证一节因此多了两条，而档案里这两节仍然保留——它们记的是
发现过程，不是规则本身。

`just check` 全绿。

## 第七十一轮：上一轮搬的那条规则，其实 AGENTS.md 里已经有一份，2026-12-06

第七十轮我把两条规则从档案搬进 `docs/troubleshooting.md`，理由是「档案不能成为规则的唯一出处」。

搬完回头看 AGENTS.md 的「测试」一节，发现其中已经有一条：

> **判「没有测试」不要 grep 消息文本，删掉实现再跑。**

而我搬进去的第一条是「删掉被测代码，测试还绿吗」——**工具是同一条，只是问的问题不同**。一个问
「这里有没有测试」，一个问「这条测试有没有判别力」。

### 这违反了 AGENTS.md 自己的规则

同一份文件的「文档」一节写着：**同一个事实只允许有一个权威位置，其他位置只能是指针。**

我做的事正好是制造第二份副本。而且这两份措辞不同，将来必然分叉——一份说「判没有测试」，
一份说「判没有判别力」，读者会以为是两件事。

### 改法：保留扩展，删掉重复

troubleshooting 那条改成先指向 AGENTS.md，再说自己的扩展：

> AGENTS.md states this as the way to settle "there is no test for this"; it applies equally to a
> test that exists and does not discriminate.

这样：**规则归 AGENTS.md（它管非显然约定），操作形态归 troubleshooting（它管怎么跑）**，与
AGENTS.md 分层表的分工一致。案例（`--timeout 0s` 那次）留在这条里，因为它是操作层面的东西。

### 判据

**搬一条规则之前，先 grep 它在别处有没有。** 我上一轮的检查是「档案之外有没有位置」，答案是
「没有」，于是建了一个——而它其实在 AGENTS.md 里，只是措辞不同，换了个词就搜不到。

搜索要搜**工具名**（「删掉实现」），不是搜结论（「没有判别力」）。

`just check` 全绿。

## 第七十二轮：`just xcheck` 对真实 checkpoint 跑了一遍，57 个张量一致，2026-12-06

第 44 轮复算清单里跑的是四个 `xcheck-*`（都不需要 checkpoint）。`just xcheck` 本身没对真实文件跑过，
这轮补上。

```text
MODEL=/tmp/stories15M-q4_0.gguf just xcheck
57 tensors compared; all agree on type, shape and SHA-256
```

`stories15M-q4_0.gguf` 有 57 个张量，与配方注释里记的「四份文件 33、57、201、290 个张量」中的 57
对得上。

### 两次调用错误的记录

我先把路径当位置参数传（`just xcheck /tmp/…`），再把 `MODEL=…` 放在配方名后面，两次都被 `just`
当成「没有这个配方」。

正确形式是环境变量在前：`MODEL=… just xcheck`。文档里写的就是这个形式（`docs/models.md:404`、
`docs/architecture-review.md:451`），**是我没照文档抄**。

### 本轮另外三项核对

- `just --list` 的 35 条配方全部有描述，没有空的。
- `feedForward` 30 行、其中 2 行注释——不是「注释比函数体长」的情形。
- `CONTRIBUTING.md` 的「Cross-checking a checkpoint」一节（第 107 行）已经介绍 `just xcheck`，而
  「layers below the server」那一节只列四个不需要 checkpoint 的，分工正确。

三项都没有成为改动。**`just xcheck` 的这次实跑是这轮唯一的产出**，写在这里是为了让下一个拿到真实
GGUF 的人知道它可跑、以及输出长什么样。

`just check` 全绿。

## 第七十三轮：`f16` 已被穷举覆盖，我的探针是重复劳动，2026-12-06

按「12 月只改过一次」筛出改动最少的包，`internal/f16` 排在前面（135 行实现、367 行测试）。它是
binary16 转换，数学上容易出细微错，所以写了个探针去穷举。

### 探针的结果

```text
全部 65536 个 half 值：ToFloat32 与手写的 IEEE 位布局解码逐值一致
全部有限 half 值：ToFloat32 → FromFloat32 完整往返
```

两条都通过。

### 然后发现这两条测试本来就有

`f16_test.go` 里有：

- **`TestToFloat32Exhaustive`**——`for h := range 0x10000`，用 `math.Ldexp` 写的参考实现，
  而且**比我的探针多查一项**：`math.Signbit`。我的版本用 `Copysign` 构造 `want`，符号错了也会
  跟错，这一项查不出来。
- **`TestFromFloat32RoundTrip`**——同样的 65536 循环，跳过 NaN。

另有一条 `TestToFloat32QuietsEveryNaN`，注释写着它覆盖「穷举测试看不见的那一件事」：穷举测试只问
结果是不是 NaN，所以任何一个 NaN 都能过——作者**删掉 quiet 位试过一次，整包仍然绿**，于是补了这条。

### 判据

**「这个包改动少，所以可能覆盖不足」是个错的前提。** 改动少的包往往正是稳定下来的包，而稳定性
经常来自补测试而非补代码。`f16` 的 135 行实现配 367 行测试、11 个测试函数，其中两个是 65536 次
的穷举。

正确的起点是**先 `rg "func Test" <包>` 看有什么**，再决定写什么。这一轮我先写了探针，两次都是
重复；探针的价值只剩下「确认了现有测试在正确的实现上通过」，而那本来就是 `just check` 说的。

`just check` 全绿。

## 第七十四轮：差一点拿条件不同的两个数去比文档，2026-12-06

负载从 400 降到 148（128 核），于是试了一次 `orbix bench`，想复核 `docs/performance.md` 里的数字。

### 实测

```text
concurrency=1,  max_tokens=8   58.7 / 62.6 / 57.6 tok/s   （三次，±4%）
concurrency=1,  max_tokens=32  74.2 tok/s
concurrency=16, max_tokens=32  144.8 tok/s
```

三次的 ±4% 比预想的好，说明**这台机器即使负载 148 也能给出可用的相对读数**——这本身修正了我前几轮
「load > 100 就完全不能测」的印象。

### 然后差点犯的错

文档说：

> The speed comes from parallelism over independent outputs instead, which took decoding on
> stories15M from 65 to 235 tok/s on a 128-core EPYC.

本机也是 128 核，我的单流是 74.2，于是想「差了 14%，超出波动」。**这是把两个不同的量放在一起比。**

那段紧接着的解释说的是 **`--workers`**——kernel 层面把一次矩阵乘拆到多个 goroutine——而我第一次跑的
是 `--concurrency`（请求并发）。实测 `--workers 1` 与 `--workers 32` 在 stories15M 上是 63.2 与
63.7，**几乎相同**，因为帮助文本自己写着：

> a small model does not use a large number

stories15M 太小，workers 没有可拆的东西。文档里 65→235 那一对说的是**大模型**上的效果，不是这个
19 MB 文件。

### 判据

**比较之前先问「这两个数是在同一个变量上取的么」。** 我把 `--concurrency` 的结果拿去比 `--workers`
的结论，中间隔着一句「comes from parallelism over independent outputs instead」——那句正是在说
「不是你可能以为的那个并行」。

AGENTS.md 记过「基线选错比算术错更常见」，这一轮是它的一个具体形态：**不是基线错，是主语错。**

`just check` 全绿。

## 第七十五轮：按文档的复算命令重跑，单流 248 对文档的 239，上一轮那 74 是冷启动，2026-12-06

上一轮我报「单流 74.2，与文档 239 差 3 倍」并且没下结论。这轮照 `docs/performance.md` 自己给的
命令重跑：

```bash
orbix bench --model /tmp/stories15M-q4_0.gguf --concurrency 1|16 --max-tokens 32 --requests 16
```

### 结果与文档一致

```text
concurrency=1   249.6 / 247.6 / 248.8 tok/s    （文档：239，2026-11-29 复跑 258.5/253.6/255.8）
concurrency=16  633.7 tok/s                     （文档：655，复跑 657.4/661.1/659.2）
```

**两个数都在文档记的范围内。** 上一轮那两个数（74.2 / 144.8）作废，原因有两条：少了 `--requests 16`，
而且第一次跑是**冷启动**——同样的命令第一遍 54.4，紧接着三次都是 248。

### 更正上一轮的一个说法

上一轮我写「stories15M 太小，workers 没有可拆的东西」，依据是 `--workers 1` 与 `32` 都是 63。
这轮在同样的文档命令下量 workers：

```text
workers=0  39.7 → 65.1 → 245.3 → 114.2 → 181.9 → 250.5 → 211.1 → 169.5
workers=1  60.9 → 46.6 → 62.7 → 52.7
workers=2  110.5
workers=4  159.1
```

**`--workers 1` 与默认值差四倍**（60 对 248），所以 workers 在这个模型上是有效的。上一轮那两次 63
是冷启动加上没设 `--requests` 的读数，不是「小模型拆不开」。

而 `workers=0`（每核一个）在负载 115→452 之间从 245 掉到 170 ——**默认值让 128 个 goroutine 去抢
CPU，机器一忙它反而更差**。这是「满载时测的是抢不抢得到核」的直接体现，不是实现缺陷。

### 判据

**文档给的复算命令要照抄，包括每一个 flag。** 上一轮我抄了 `--concurrency` 却漏了 `--requests`，
两个数的条件就不一样了。

第二层：**第一遍读数不算数。** 同一命令第一遍 54.4、第二遍 249.6 —— 冷启动的代价在这个 19 MB 模型
上是 4 倍。本文件记过「benchmark 样本量要够」，这一轮的形态是**样本之间的顺序也算条件**。

`just check` 全绿。

## 第七十六轮：想给 performance.md 补一条「第一遍是冷的」，差点把不可复现的数字写进去，2026-12-06

上一轮发现「第一次跑 54.4、后面三次 248」——冷启动。`docs/performance.md` 全文没提这件事，而它
直接影响读者能不能复算出页面上的数字。

### 第一次写进去的东西

补了一句话，附具体读数：

> Measured on stories15M-q4_0 with `orbix bench --concurrency 1 --max-tokens 32 --requests 16`:
> 140.3 tok/s over 3.65 s, then 249.2 over 2.05 s and 257.0 over 1.99 s.

### 然后重跑了一次

```text
65.2 / 142.1 / 74.9 tok/s
```

**与刚写下的 140/249/257 完全不同。** 负载从 190 涨到 277，读数跟着散开。

那三个数是我在负载 190 时的一次观测，把它写成「Measured ... 140.3 ... 249.2 ... 257.0」，
形式上像是在给可复算的读数，实际上是一次快照——而这页最开头就在说快照是怎么来的、
以及为什么不设守卫。

### 改成什么

保留**方向**，给出两次独立观测，并写明幅度不可复现：

> On stories15M-q4_0 the first `orbix bench ...` of a session took 3.65 s against 2.05 s and 1.99 s
> for the next two, roughly 1.8x slower; a separate session measured 54.4 tok/s first and 249.6
> on the rerun, a break of 4.5x.
>
> The size of the gap is not reproducible -- it moves with the host like every other figure here --
> so what to keep is the direction: discard the first sample of a session, or run the command twice
> and read the second.

### 判据

**「我测到了 X」不等于「X 该写进文档」。** 写之前问一句：**换一个时刻重跑，还会是 X 吗？**
这一轮问了，答案是不会，而那正是这页开头声明过的事。

本文件记过「重跑改的是文档，不是记忆」，这一轮是它的前置版本：**重跑发生在写之前**，所以没有把
一次快照当成性质记下来。

`just check` 全绿。

## 第七十七轮：三条自查判据都不成立，记下来免得再试，2026-12-06

这轮想找代码层面的问题，试了三个机械判据，全部在第一次使用时就暴露为无效。

### 一、`docs/models.md` 的 290 与 stories15M 的 57 不一致

上一轮 `just xcheck` 实测 stories15M 是 **57 tensors**，而 `docs/models.md:404` 写的是
**290 tensors**。

读上下文才看清：那 290 出自「Measured on a converted Qwen2.5-0.5B-Instruct」这一段，与同一代码块
里的 `loaded 290 tensors / wrote 290 mapped tensors` 同源。**两个数对应两个文件，没有矛盾。**

### 二、找 `internal/server` 里未被使用的导出方法

```bash
for fn in $(rg -o "^func \(([a-z]+ \*?[A-Za-z]+)\) ([A-Z][A-Za-z]*)\(" internal/server/*.go -r '$2' | sort -u); do
  n=$(rg -c "\b$fn\b" --glob '*.go' . 2>/dev/null | wc -l); [ "$n" -le 1 ] && echo "possibly unused: $fn"
done
```

报出来八个：`Accept`、`Mask`、`Satisfied`、`MarshalJSON`、`Flush`、`Write`、`WriteHeader`、`Logger`。

**全是接口实现。** 接口方法不需要显式调用点——`json.Marshaler`、`http.Flusher`、
`http.ResponseWriter`、`engine.Constraint` 都是这么用的。「只有一个文件提到它」在接口方法上
是正常形态，不是证据。

### 三、`deadcode` / `go vet`

`deadcode` 没装；`go vet ./...` 报告 0 条。这个仓库的 lint 配置已经开着 `unused` 一族检查
（`just lint` 绿），所以未被引用的导出符号本来就会被拦下。

### 四、写这条记录时编了一个类型名

上面第二条里我举了四个接口当例子，其中一个把包名和类型名拼错了。

**这个类型不存在。** `internal/jsongrammar` 里没有 `Constraint` 这个名字；真正定义
`Mask`/`Accept`/`Satisfied` 的是 `engine.Constraint`（`internal/engine/sampler.go:163`）。

`TestDocSymbolsExist` 立刻抓到了：

```text
（那行报错原文，引用的符号不存在）
```

AGENTS.md 那条「写下标识符之前先让工具确认它存在」写的就是这个：那个名字是凭印象拼出来的，看起来
完全合理——`jsongrammar` 确实有 `Mask` 这个概念，`Constraint` 也确实是个自然的接口名，两个合在
一起就成了一个不存在的符号。

**这一轮的所有「试探」里，唯一被抓到的错误是我自己写的那种。**

补一句更要紧的：**这个错误我犯了三次。** 第一次是那条判据里的例子；第二次是上面这段解释里，
我又把那个不存在的符号写成反引号形式引用了一遍；第三次是改动后的 `just check` 再次报同一个守卫时
我才看清。

三次都发生在同一段文字里，而那段文字的主题正是「凭印象写符号会出错」。这与第六十二轮那条
「描述一条关于反引号参数的规则，最省事的写法就是给出一个反引号参数的例子」是同一个形状：
**要说明一个东西不该出现，最自然的写法就是把它写出来。**

### 判据

**「机械判据」的价值取决于它能否区分正常形态与异常形态。** 第二条第判据区分不了「接口方法」与
「没人用的方法」，于是八个结果都是噪音——这比没有判据更费时间，因为要逐个人工排除。

本文件记过「只守能机械判定的部分」。这一轮的反面同样成立：**只用一个能区分两种形态的机械判据**，
不能用就先想清楚正常形态长什么样。

`just check` 全绿。

## 第七十八轮：用一个独立的接收器看 orbix 发出的 OTLP，字段齐全，2026-12-06

`internal/otel` 的 43 个测试都用自己的 Go 代码构造并断言 JSON。这轮换了个方向：起一个**不共享任何
代码的 Python 接收器**，让它解析 orbix 真的发出去的那份字节。

```python
# /tmp/collector.py 的要点：解析 resourceSpans → scopeSpans → spans，打印结构
```

### 收到的

```json
[{
  "resource": {
    "service.name": "orbix",
    "service.version": "v0.4.0-84-g9c3277e",
    "orbix.model": "llama"
  },
  "scope": "github.com/pplmx/orbix",
  "nspans": 1,
  "span_keys": ["attributes", "endTimeUnixNano", "kind", "name",
                "spanId", "startTimeUnixNano", "status", "traceId"],
  "kind": 2
}]
```

- 三层结构 `resourceSpans` → `scopeSpans` → `spans` 与 OTLP 规范一致，层名拼写正确。
- span 的八个字段齐全，`kind: 2` 是 `SPAN_KIND_SERVER`，与 `serve` 处理 HTTP 请求的语义相符。
- resource 带三条属性，`service.version` 直接来自 `-ldflags` 注入的版本串。

### 那个开头的 `[]` 不是 orbix 发的

我是先用 `curl -X POST ... -d '{}'` 探活，接收器把那个空对象解析成了 `[]`。真实的导出是第二条。
**没有把 `[]` 当成 orbix 的行为** —— 这一点值得记，因为它长得像「orbix 发了空批次」。

### 判据

**用自己的代码断言自己编码的 JSON，和让另一份实现去解析它是两种证据。** 前者能发现「字段拼错了
吗」，只要测试里那把拼写和实现一致就发现不了；后者才发现 `resourceSpans` 真的叫这个名字、
`kind` 真的是数字、`startTimeUnixNano` 真的是字符串形式的纳秒。

这与本仓 `xcheck*` 系列是同一个思路，只是对象换成了 OTLP 而不是 GGUF 或量化块。

`just check` 全绿。

## 第七十九轮：collector 不可达时 serve 仍正常，端到端确认了一次，2026-12-06

上一轮验证了 OTLP 的**编码**。这轮验证**可用性**：把 `--otlp-endpoint` 指向一个没人监听的端口
（`127.0.0.1:19999`），看 `serve` 会不会被拖慢或拖垮。

### 实测

```text
/healthz           200  {"model":"llama","status":"ok"}
/v1/completions    200  耗时 47.6 ms
/metrics           orbix_trace_spans_dropped_total 1
```

三条都对：服务照常工作，请求耗时没有因为导出失败而拉长，丢弃被计数。

### 这条属性本来就有守卫

- `internal/otel/doc.go:27`：「a collector that is down must not fail a generation request, so an
  export error is dropped rather than retried」
- `TestExporterDropsRatherThanBlocks` 的注释：「is the availability property: tracing must never
  make a request slow」
- `exporter.go:214` 解释了**为什么不重试**：down 的 collector 重试只会堆队列。

所以这不是缺口。**这轮补的是端到端那一层**：前面三条都是包内断言，没有一条经过真实的
`serve` 进程、真实的 TCP 连接失败、真实的 `/metrics` 读数。

### 判据

**「包里有测试」与「整条链路通」之间隔着一层装配。** `TestExporterDropsRatherThanBlocks` 证明
exporter 自己不会阻塞；它不证明 `serve` 给 exporter 的 goroutine 不会在关闭时被漏掉、不证明
计数器被接到了 `/metrics` 上。

这一轮这三样都在一个真实进程上看到了，代价是起一个服务加一次 curl。

`just check` 全绿。

## 第八十轮：`--log-format` 三种取值加一条流向，四条都在真实进程上确认了，2026-12-06

按上一轮的做法，验证另一个「写在文档里、测试在包内」的东西。

### 三种取值

各起一个 `serve`，各发一个 completion：

```text
text  time=2026-12-06T22:54:34.114+08:00 level=INFO msg=request method=POST \
      path=/v1/completions status=200 duration=17.222381ms bytes=249

json  {"time":"2026-12-06T22:54:34.142225285+08:00","level":"INFO","msg":"request", \
      "method":"POST","path":"/v1/completions","status":200,"duration":16160389,"bytes":249}

off   （只有启动横幅，没有 access 行）
```

`json` 那条里的 `duration` 是**纳秒整数** `16160389`，不是 `"16.16ms"` 这样的字符串——按数字给
能机器读，按字符串给要自己解析单位。

### 流向

`docs/cli.md:273` 写着：「`serve --log-format json` writes one record per request to **stderr**,
not stdout」。把两个流分开重定向后：

```text
stdout access lines: 0
stderr access lines: 1
```

一致。

### 为什么这条值得单独查

access log 走 stdout 是个常见错误，而且**只在管道里才暴露**：`serve | tee app.log` 会把 access
行混进应用输出，`serve > /dev/null` 会把它丢掉。单看屏幕上的输出分不出是哪个流。

### 判据

**「这一条能不能被一个管道搞坏」。** 上一轮查的是「collector 挂了会不会拖慢请求」，这一轮是
「access log 会不会污染 stdout」——都属于同一类：**包内测试断言的是值，而这里断言的是这个值出现在
哪个流里，后者只有真的把两个流分开才看得见。**

`just check` 全绿。

## 第八十一轮：调度与队列的四个 flag 在真实进程上逐个确认，2026-12-06

接着前两轮的做法，把 `configuration.md` 里几个只写过没跑过的 flag 走一遍。

### 四条都符合文档

```text
--policy shortest            横幅：scheduling: 1 active, 4 queued max, shortest policy
--max-active 3 --max-queued 0  横幅：scheduling: 3 active, 24 queued max
                              文档说「0 means 8x max-active」，3 × 8 = 24
队列满（max-active 1, max-queued 1，12 个并发）  10 个 503、2 个 200
503 的响应头                                  Retry-After: 1
503 的响应体                                  "engine: too many requests waiting
                                              (1 queued for 1 active slots); retrying after
                                              the Retry-After delay succeeds once the queue
                                              drains, but a backlog that fills repeatedly
                                              needs a l…"
```

最后那条消息带出了几个**只有真实拥塞时才看得到**的东西：排队的数、活跃槽位数、以及「反复填满需要更大
的池」这句话——它把「重试就好」与「重试也没用」两种情况分开了。

### 找拥塞状态花了几次

前两次想抓 503 都拿到 200：一次是在并发请求全部走完之后才发，一次是单个请求压不满队列。

```bash
# 起 6 个 2000-token 的请求压满，再发第 7 个
for i in $(seq 1 6); do curl ... & done; sleep 0.5; curl -D- ...
```

**「抓一个错误响应」需要一个能维持住那个状态的手段**，不是重发一次就行。

### 判据

**验证错误路径要能先造出那个状态。** 这与本文件记过的「删掉实现看红不红」是同一件事的两面：
一个要造出**失败**，一个要造出**拥塞**。两者都不能靠读代码确认——代码写着 `503`，不代表那条
分支在这台机器的这个配置下真的会被走到。

`just check` 全绿。

## 第八十二轮：`--prefix-cache` 的两种拒绝与一次真的复用，2026-12-06

接着前几轮逐个 flag 跑的做法，这轮是 `--prefix-cache`。

### 两条拒绝路径，消息都可操作

```text
--prefix-cache --block-size 512（不给 --blocks）
  orbix: serve: --block-size needs --blocks; without a pool there are no blocks to size,
  and each request still reserves a whole context

--prefix-cache --blocks 4 --block-size 512（模型窗口 128）
  orbix: serve: --block-size 512 is larger than this model's 128-position context, so no
  block ever fills and --prefix-cache could never reuse anything; use --block-size 128 or less
```

第一条是「a 缺 b」，第二条是「a 超过窗口」。**两条都说了该怎么办**，而不只是说错了。

### 复用本身

```text
起服务：kv cache: paged, 64 blocks x 16 positions, 13.5 MiB shared
       prefix cache: on (shared prompt prefixes reuse their KV blocks)

同一段 55 字符的 prompt 连发两次：
orbix_prefix_positions_reused_total   0 -> 16
```

16 正好是一个块（`--block-size 16`），说明第一次请求发布的块被第二次整块命中。

### 中间那次「看起来是缺陷」

第一次我只看到一个 0，差点记成「同 prompt 不复用」。查 `requests_finished_total` 发现它一直是 **1**
——上一个回合我把第二个 curl 写坏了，实际只发了一个请求。补发两个之后立刻变成 16。

**判据：计数为 0 时，先确认制造这个计数的动作真的发生过。** `requests_finished_total` 就在同一个
`/metrics` 里，读它比怀疑实现便宜得多。

### 一次没收尾

上一回合结束时 18841 端口上的服务没停。这轮开头 `ss -ltnp` 才发现，先停掉再继续。**起服务的命令
和停服务的命令要写在同一个回合里**，跨回合就容易只剩一半。

`just check` 全绿。

## 第八十三轮：`run` 的五个 flag，两种边界，一条可判定的随机性，2026-12-06

前几轮逐个跑 `serve` 的 flag，这轮换到 `run`。

### `--ctx` 的三个取值

```text
--ctx 0    正常生成（用模型自己的窗口）
--ctx 128  正常生成（128 是这个模型的窗口）
--ctx 200  orbix: run: --ctx 200 is past this model's trained context of 128; going beyond
           it needs rope scaling in the model file, and this one does not carry it
```

128 被接受、200 被拒，**边界本身是开着的那一侧**。拒绝消息不只说「太大」，还说了为什么不能更大
（需要模型文件里的 rope scaling），所以读者知道这不是一个可以靠调大重试的上限。

### `--seed` 的三条都测了

文档说「no effect without `--temp`」。这句话可以判成三问，三问都验了：

```text
temp 0.8, seed 42 两次    ppo and a rabb / ppo and a rabb      相同
temp 0.8, seed 1 与 999   ppo was a big  / ppo was very big     不同
temp 0,   seed 1 与 2     ppo was a big  / ppo was a big        相同（被忽略）
```

**「没有效果」这一半最容易只测到反例**：如果只测「不同 seed 得到不同输出」，那么一个完全忽略
`--temp` 的实现也会通过前两条里的后一条、却过不了第三条。

### `--stats`、`--echo`、`--stdin`

`--echo` 把 `hi` 印在生成结果之前；`--stats` 输出 `model` / `params` / `load` / `prompt` 四行；
`--stdin` 从管道读到了 prompt（`echo "from stdin" | orbix run --stdin` 有输出）。

### 一次参数猜错

第一次试 `--ctx` 时我写的是 `orbix run --prompt hi`，报 `flag provided but not defined: -prompt`。
**`run` 的 prompt 是位置参数**，不是 flag。这与 `healthcheck`、`serve` 都以 `--` 开头不同，是
`run` 自己的约定——先看它的帮助再跑，比试错快。

### 同一段里还踩了一次老坑

上面「先看它的帮助再跑」那句，我原本写的是反引号包住双横线开头的一个**所有程序都有**的 flag 名。
`TestConfigurationDocNamesOnlyRealFlags` 立刻报出来——它不属于 orbix 的任何命令。

这是这个守卫第六次抓到我，而这一回的触发词最容易被忽略：那个 flag 名在写的时候完全不像一个
「别的程序的开关」，它就是帮助。

### 判据

**验证一个「没有效果」的声明，要同时测有它和无它两种。** 这一轮的 `--seed` 在 `--temp 0` 下必须
无效果，在 `--temp 0.8` 下必须有；只测一边证明不了这句话。

`just check` 全绿。

## 第八十四轮：`--top-k` / `--top-p` 的「只在 temp > 0 时生效」，两半都测了，2026-12-06

上一轮测 `--seed` 时立的判据是「验证一个『没有效果』的声明，要同时测有它和无它两种」。这轮把它
套到另外两个采样 flag 上。

### `--top-k`

```text
temp 0,   top-k 1 与 1000   ppo was a big and / ppo was a big and    相同 → 无影响
temp 0.9, top-k 1 与 1000   ppo was a big and / Emma was very excited 不同 → 有影响
```

### `--top-p`

```text
temp 0,   top-p 0.1 与 1.0  ppo was a big and / ppo was a big and      相同 → 无影响
temp 0.9, top-p 0.1 与 1.0  ppo was a big and / ers were very big today 不同 → 有影响
```

两条都成立。**`--top-k 1` 在 temp 0.9 下连跑两次给出同一段文本**，也是对的：只留一个候选时
采样退化成贪心。

### `--top-p` 的三个边界

```text
--top-p 0    接受（文档：0 disables it）
--top-p 1.0  接受（是 (0,1] 的上界）
--top-p 1.5  拒绝：--top-p must be between 0 and 1 (0 disables it)
```

注意 `0` 是被**接受**的那个边界——文档写的是 `(0,1]`，但这个区间描述的是**生效范围**，不是
可接受范围。可接受范围是 `[0,1]`，其中 `0` 表示关闭。**两个集合差一个端点，而消息里那句
「0 disables it」正是为此存在。**

### 判据

**「A 只在 B 时生效」这类声明，两个方向都要一个能区分的输入。** 上面的每一行都选了会让两个
配置给出**不同**输出的输入——`top-k 1` 与 `top-k 1000` 在 temp 0.9 下必然分岔（一个只留一个
候选，一个留一千个），所以「相同」只可能是 top-k 没被读。

选 `top-k 5` 与 `top-k 10` 就可能因为两者都留住了正确 token 而看不出差别，那会得到一个
**看起来通过、实际什么都没测**的结论。

`just check` 全绿。

## 第八十五轮：上一轮判为「偶发」的那条测试，其实是测试自己的竞态，2026-12-06

上一轮 `isolate` 首跑失败在 `TestPoolExhaustionReturns503`，我单独跑三次、带 `-count=2 -shuffle=on`
跑三次都绿，于是写成「判为偶发」。**AGENTS.md 写着「失败时查根因再重跑，不把失败归为环境问题了事」**，
而那一轮我没做这一步。这轮补上。

### 根因：16 个请求同时到达，池里没有一个能先完成

失败消息自己说着：

```text
no request succeeded; the pool was too small to test anything
```

96 块 × 4 位置 = 384 位置，16 个并发请求各要一段 prompt 加 4 个生成 token。**它们一起进来时，
池被占满的顺序由调度决定**；如果没有任何一个先完成，就一个都成功不了。测试同时要求
「至少一个成功」和「至少一个 503」——后者必然成立，前者是碰运气。

注释里甚至记着作者遇到过同形的事：

> doubling the concurrency changed the timing enough that nothing succeeded and the test stopped
> measuring refusals at all

**绕开了它，没有修它。**

### 改法：先发一个，等它完成

```go
if resp := post(t, srv.Handler(), "/v1/completions", body); resp.StatusCode != http.StatusOK {
    t.Fatalf("the solo warm-up request answered %d, so the pool cannot hold even one request", ...)
}
```

这样「至少一个成功」变成**setup 的性质**，不再依赖调度时序。跑十次全绿。

### 注入验证：503 改成 500

第一次注入改错了地方（三处 `StatusServiceUnavailable` 里选了「请求被放弃」那处），**不红**。按行
找对第 1815 行那处再注入：

```text
no request got 503 although the pool cannot hold them all
```

红。**测试仍有判别力**，warm-up 没有把它变成一条只会通过的测试。

### 判据

**「单独跑三次都绿」不是让一条失败变偶发的理由。** 单跑通过的测试可能是靠更宽松的时序，而全量跑
时那个时序不存在——两者的差别不是运气，是条件。

这一轮的形状与第十四轮那条「`--timeout 0s` 的空断言」同族：**都是测试本身的问题，而代码是对的。**

`just check` 全绿。

## 第八十六轮：本会话第一次在空闲机器上跑通 `just bench`，以及一次差点写反的结论，2026-12-06

负载从 130–466 掉到 **54.7**（`top` 报 CPU 空闲 94.6%），本会话第一次跑成 `just bench`。

### 跑通的

```text
BenchmarkMatMul-128     1837978651 ns/op  18694 MB/s
BenchmarkMatVec-128       17453031 ns/op   7690 MB/s
BenchmarkRMSNorm-128          5296 ns/op   3094 MB/s
BenchmarkDecodeQ4_0      13647682 ns/op    691 MB/s
BenchmarkDecodeQ8_0      18191145 ns/op    980 MB/s
BenchmarkDecodeKQuants/Q4_K  16692012 ns/op  565 MB/s
BenchmarkEncode              10016 ns/op    5.19 MB/s   18 allocs/op
```

`internal/quant` 与 `internal/tokenize` 的 decode/encode benchmark 都是 `0 allocs/op`（tokenize 是 18）。

### 差点写反的结论

`BenchmarkRunnerCrossover` 的注释说它是 `minParallelWork` 阈值的证据：「parallel 在阈值以下会输」。
我第一遍（单次长跑）读到：

```text
288x288  serial 73379  parallel 84800    ← parallel 慢 1.24x
768x288  serial 197312 parallel 204553   ← parallel 慢
32000x288 serial 8883146 parallel 5265547 ← parallel 快 1.69x
```

按这个读数，`minParallelWork` 与 `workPerWorker` 都定得偏低——288×288 已经 82944 次乘加，
`parts()` 算出 5 个 worker，而 5 个 worker 反而更慢。

**换了 `-count=3 -benchtime=0.5s` 重跑，结论反转：**

```text
288x288  serial ~71000  parallel ~46000   parallel 快 1.5x
768x288  serial ~190000 parallel ~73000   parallel 快 2.6x
```

同一个二进制、同一个上游代码，只改了样本量与时长。

### 判据

AGENTS.md 写着「`-benchtime=1x` 的方差可达 6 倍，比较两个实现要用同一 benchtime、重复至少三次
看方向」。这一轮的形态更隐蔽：**不是 1x，而是一次跑满默认时长**——它看起来很充分（`288x288` 跑了
16772 次迭代），但每次都落在同一段被干扰的时间窗里，于是稳定地报出同一个错误方向。

**重复三次买到的是「跨时间窗的一致性」，不是更多的迭代次数。** 单次长跑给的是精度，多次短跑给的
是可信度，两者不能互相替代。

这一轮幸好先看了一遍注释里那句「the sizes above the constant are where the two differ」，否则会去改
一个没有问题的阈值。

`just check` 全绿。

## 第八十七轮：把 `performance.md` 那条带命令的读数独立复算了一遍，落在记录区间内，2026-12-06

CPU 空闲 99.4%（本会话最闲的一刻）。`performance.md` 第 369 行给了一条完整可复算的命令：

```bash
MODEL=/tmp/gemma-3-270m-it-Q8_0.gguf go test -run '^$' \
  -bench 'BenchmarkDecode|BenchmarkPrefillSequential|BenchmarkPrefillBatched' \
  -benchtime=3s -count=3 ./internal/llama/
```

### 复算结果

| 指标              | 本轮实测                  | 文档（2026-11-29 那次） | 差  |
| ----------------- | ------------------------- | ----------------------- | --- |
| PrefillSequential | 1813 ms（1769–1848）      | 1923 ms                 | −6% |
| PrefillBatched    | 277 ms（276–278）         | 275 ms                  | +1% |
| Decode            | 33.1 ms（另测 30.9–31.9） | 32.0 ms                 | +3% |

比值 `1813 / 277 = 6.55x`，落在文档记录的 6.30x / 6.84x / 6.99x 三个读数之间。

**Batched 几乎完全吻合（277 对 275）**，而 Sequential 低了 6%——文档自己已经分析过这种不对称：
「the gain here comes from the sequential path paying more, not the batched path paying less
(275 vs 276 ms)」。我这次两者都略低，比值 6.55x 比记录的三个都小，方向与那句分析一致。

### 一个差点当成问题的抖动

三个 benchmark 混跑时，`BenchmarkDecode` 的三次是 **33.1 / 100.5 / 67.6 ms**，离散三倍。
文档说它自己的 spread 是 1.7–4.3%，看起来对不上。

单独跑 `BenchmarkDecode`（不带另外两个）三次：**31.9 / 30.9 / 47.5 ms**，前两次与文档的 32.0
差 3%。

**混跑时后两个 benchmark 会干扰前一个**——`-bench` 的多个 pattern 是顺序执行的，前一个的 GC 与
内存状态留给后一个。这与第六十轮那条「`-count=3` 买的是跨时间窗一致性」是同一族：**样本之间的
顺序也是条件**。

### 判据

**文档给出复算命令时，复算它本身就是一个完整的工作单元**——不是「顺手跑一下」，因为结果要拿去和
记录比，而比较需要先确认两边的条件相同（同一个 checkpoint、同样三个 benchmark、同样的 count）。

这一次的条件是照抄的，所以差异可以直接读成噪声；如果我把三个 benchmark 混跑得到的那组数拿去比，
会得出「Decode 慢了 3 倍」的错误结论。

`just check` 全绿。

## 第八十八轮：`BenchmarkPrefillByLength` 混跑时 n≥128 全乱，单独跑就正常，2026-12-06

接着上一轮复算同一条命令里的另一段。

### 混跑的结果

```text
n=32   6.234 / 5.552 / 5.161 ms/token     文档 5.61 / 5.47 / 5.21    对得上
n=64   4.410 / 4.415 / 4.741              文档 4.40 / 4.36 / 4.41    对得上
n=128  5.464 / 13.13 / 8.216              文档 4.24 / 3.96 / 3.91    ← 差 1.4–3.4 倍
n=256  3.475 / 10.66 / 11.95              文档 3.51 / 3.55 / 3.56    ← 差 2–3.4 倍
n=512  6.732 / 8.201 / 5.856              文档 3.34 / 3.31 / 3.28    ← 差 1.7–2.5 倍
```

**前两个尺寸精确吻合，后三个全乱**，而且 `iters` 掉到 1–6，说明单次迭代要一秒以上。

内存不是原因（2003 GiB，可用 1933）；负载 76 在 128 核上只是别的任务在跑。

### 单独跑 n=128，五次

```text
4.797 / 5.012 / 4.232 / 4.736 / 4.088 ms/token
```

稳定在 4.1–5.0，与文档的 3.91–4.24 相差 5–20%，是噪声量级，不是 3 倍。

### 为什么小的准、大的不准

`-bench` 的多个 pattern（这里是五个尺寸）**顺序执行**。小尺寸 `iters` 有 12–20 次，跑得快、
在同一个时间窗内完成；大尺寸一次就要一秒多，五次迭代横跨六秒，**任何一次别的进程抢占都会落进
它的样本里**。

这与上一轮 `BenchmarkDecode` 混跑时出现 100.5 ms 那次是同一个机制，只是这次影响的是**跨尺寸的
单调性**——而文档明确写了「Monotone in all three runs」是它敢说趋势的前提。

### 判据

**「复算命令照抄」不等于「照抄就一定能得到同一组数」。** 上一轮照抄得到了吻合的结果，这一轮同一条
命令的另外五个尺寸里三个崩了。

区别在于**每个 benchmark 自己的耗时**：小尺寸的样本落在同一时间窗里，大尺寸的样本跨了好几个。
所以复算一条命令时，要看**每个子 benchmark 的 `iters`**——它是「这个样本有没有被别的进程切片」的
直接读数。

`just check` 全绿。

## 第八十九轮：n=512 的抖动是前两个样本，后三个与文档吻合，2026-12-06

负载降到 21（CPU 空闲 97.2%）时重跑了上一轮那五个尺寸。**跑完时负载已回到 82** —— 这条命令
本身要六分钟，中途别的任务上来了。

### 只有 n=128 那一组碰巧穿过了干净窗口

```text
n=128  3.855 / 3.903 / 4.367      文档 4.24 / 3.96 / 3.91    吻合
n=32   22.18 / 13.28 / 27.58      文档 5.61 / 5.47 / 5.21    差 2–5 倍
n=64   25.98 / 4.529 / 4.534      文档 4.40 / 4.36 / 4.41    后两个吻合，第一个差 6 倍
n=256  5.439 / 8.565 / 12.30      文档 3.51 / 3.55 / 3.56    差 1.5–3.5 倍
n=512  9.180 / 7.012 / 7.164      文档 3.34 / 3.31 / 3.28    差 2–2.7 倍
```

**「负载低时重跑一次」不是充分条件**：起点 21，终点 82。

### 单独跑 n=512，五次

```text
7.625 / 7.291 / 4.301 / 3.982 / 3.339 ms/token
```

**单调下降**。后三个 `4.301 / 3.982 / 3.339` 与文档的 `3.34 / 3.31 / 3.28` 只差最大 20%，而前两个
比第三个慢一倍。

这是本会话第三次见到**样本序号本身是一个变量**：

- 第 75 轮：`orbix bench` 第一遍 54.4、后面 248
- 第 86 轮：单次长跑给出错误的方向
- 这一轮：n=512 的前两个样本是冷的

### 判据

**「机器现在闲」是一个瞬时的判断，而 benchmark 要跑几分钟。** 起点的 `uptime` 不能保证终点还是那样。

可用的做法是**看读数本身**：同一配置的重复样本如果单调下降（这一轮的 7.6 → 3.3），那是冷启动；
如果忽高忽低（上一轮的 13.13 / 8.22 / 5.46），那是被切片。**两种形状要分别对待，而都不是「实现
有问题」的证据。**

`just check` 全绿。

## 第九十轮：追那条间歇失败的测试，排除了三个假说，没有定论，2026-12-06

`TestModelsDocStatesTheNoGateSkipCount` 在 `isolate` 下反复失败（第 57、62 轮各一次，加上更早的
记录），每次都是它起的**递归子进程**在 `TestNotesDocQuantCrossCheckCountMatchesTheCorpus` 上失败。
按 AGENTS.md 的要求查根因，这一轮查到的与没查到的都记下来。

### 已排除的

1. **不是我编辑文档造成的。** 第 62 轮那次，`isolate` 启动前我已经提交，运行期间没有写文件。
2. **不是并发读写。** 那个测试只读 `docs/engineering-notes.md` 与 `internal/quant/qdump_test.go`，
   两个都只读不写；父进程与子进程同时读同一份文件不会互相影响。
3. **不是耗时超限。** 单跑这条测试 18.8 秒，`go test` 默认超时 10 分钟；子进程跑的是一套
   `-skip` 掉 check-guard 的套件，此前实测四十余秒。

### 复现尝试的读数

```text
单单跑 internal/arch + internal/quant，-count=2 -shuffle=on   3 次，0 失败
全量 ./... ，-count=2 -shuffle=on                             6 次，0 失败
```

而它历史上大约每三四次全量里失败一次。**这一轮没抓到。**

### 剩下的可疑点

子进程失败时 `failureLines` 报的就是那一条测试名（`TestNotesDocQuantCrossCheckCountMatchesTheCorpus`），
所以**不是报告说不清，是它真的红了**。而它单独跑永远绿。

两者之间唯一已知的差别是**子进程带着一份全量套件在跑**。如果某个包（`internal/quant` 自己）在
`-count=2` 的第二遍里改了 `qdump_test.go` 依赖的某个全局状态，或者子进程的 `go test` 并发编译
让文件读取撞上编译中间态，就会是这个形状。**我没有证据支持其中任何一个。**

### 这一轮的产出

**没有产出代码改动，也没有结论。** 三次复现尝试、三个假说被排除、一份失败率估计——这些是本轮
能给的。下一轮若再遇到，从这里开始，不要重走上面三条。

`just check` 全绿。

## 第九十一轮：给那条间歇测试加了完整日志，并排除了第四个假说，2026-12-06

### 排除了第四个

上一轮剩下的可疑点之一是「某个包的第二遍改了 `qdump_test.go` 依赖的全局状态」。这轮查得更直接：
**有没有别的测试会写 `docs/` 下的文件**。

```bash
rg -ln "os.WriteFile.*docs/|WriteFile\(.*docs" --glob '*_test.go' internal/   # 空
```

没有。唯一会改文档的是 `check-guard`，而它已经被子进程的 `-skip` 排除，且单独用
`-count=2 -shuffle=on` 跑三次都绿。

### 加的东西：失败时把子进程的完整输出落盘

```go
if dump := filepath.Join(t.TempDir(), "child-output.txt"); os.WriteFile(dump, out, 0o644) == nil {
    t.Logf("the child's full output is at %s", dump)
}
```

`failureLines` 只取 40 行、只取 FAIL 块。这对「报告里看不出哪条测试红了」是够的，对「想知道那一遍
还发生了什么」不够。完整输出留在 `t.TempDir()` 里，测试结束即删——它的读者就是看着失败信息的人。

### 加完之后立刻触发了一次，但不是同一条

```text
--- FAIL: TestArchitectureReviewSizeTableMatchesTheCode (0.17s)
```

**这词儿是我自己造成的**：新增的日志行改变了 `internal/quant` 的测试行数，而
`docs/architecture-review.md` 那张表还写着旧值。更新 5431 → 5439、总数 93508 → 93516。

这恰好演示了本次改动的用处：**报告里直接给出了失败的测试名**，一行就定位到，不用再去翻输出。

### 判据

**当一条间歇失败无法复现时，先补上「它下次失败时能留下什么」，而不是继续猜。** 这一轮排除了第四个
假说、增加了落盘、并立刻被一次真实的失败验证了报告链路——那条失败来自我自己的改动，但报告的
清晰度是通用的。

`just check` 全绿。

## 第九十二轮：给最常触发的那条守卫补上修复指令，2026-12-06

`TestArchitectureReviewSizeTableMatchesTheCode` 是本会话触发最多的守卫——任何包加一行测试，它都会
红。而它的消息只有：

```text
internal/quant: the document says 5000 test lines, measured 5439
```

**两个数字，没有一个动作。**

### 改法

三列（代码行、函数数、顶层函数数）从 `count.go` 取，所以消息直接给出那条命令：

```go
const fix = "run `go run ./scripts/count.go -table` and copy its row"
```

测试行数那一列 `count.go` 不统计，得手改，所以它的消息不一样：

```text
internal/arch: the document says 12635 test lines, measured 12646;
update that cell by hand and recompute the ratio as test lines over code lines
```

### 改完立刻被它自己抓到

我加注释行让 `internal/arch` 多了 11 行，守卫立刻红，而**第一条消息就把动作说清了**。照它做完，
`12635 → 12646`、`902.50 → 903.29`，总数 `93516 → 93527`。

### 判据

**一条守卫的触发频率决定了它的消息值多少工。** 每十轮才红一次的守卫，几个数字够了；每改一行代码
就红一次的守卫，缺一句「跑哪条命令」会让每次都要重新找一次。

这与第十四轮那条「`--timeout 0s` 的空断言」不同：那次是测试**没有判别力**，这次是它有判别力而
消息没给修法。**两者都属于「测试除了抓错，还该不该负责说清怎么修」的同一族问题**——答案取决于
它多久被看到一次。

`just check` 全绿。

## 第九十三轮：`just check-guard` 的两条路径都验过了，2026-12-06

上一轮给尺寸表守卫补了修复指令，这轮用 `just check-guard` 这个元工具验证它——顺便把这个工具
自己的两条路径也走一遍。

### 正常路径：RED

```bash
just check-guard docs/architecture-review.md '1011      | 28' '1011      | 99' \
  TestArchitectureReviewSizeTableMatchesTheCode
```

```text
RED after breaking it -- TestArchitectureReviewSizeTableMatchesTheCode notices (looked in ./internal/arch)
```

之后 `git status --short` 是空的，文档被正确恢复。

### 错误路径：拒绝执行空替换

```bash
just check-guard docs/architecture-review.md 'NONEXISTENT_PATTERN_XYZ' 'replacement' ...
```

```text
docs/architecture-review.md does not contain NONEXISTENT_PATTERN_XYZ
the substitution would be a no-op, so a green result would prove nothing
error: recipe `check-guard` failed with exit code 2
```

**这条错误消息说的正是本文件第六十轮记过的坑**：「注入之后先确认它命中了目标」。工具把那条
判据变成了自己的拒绝条件，所以用它验证守卫时不会退化成「一个什么都没改的绿」。

### 判据

**一个用来验证别的守卫的工具，它自己的失败模式也要被看一次。** 如果 `check-guard` 在 pattern 不匹配
时安静地报绿，那么每一次「守卫验证通过」都可能什么都没验——而它恰恰是这些验证的唯一证据来源。

这与本文件反复记的「先怀疑检查工具本身」是同一条，这一轮是把它用在了一个仓内工具上。

`just check` 全绿。

## 第九十四轮：把 `check-guard` 的用法写下来，三条拒绝路径逐一实测，2026-12-06

上一轮验证了 `check-guard` 的正常路径与一条错误路径。这轮把另外两条也跑了一遍，然后写进
`troubleshooting.md`——那一页原本只有一句「Both are described in `just --list`」，而 just 的配方
清单只给一行描述，讲不清三条防护。

### 三条拒绝，都实测过

```text
pattern 不存在    docs/... does not contain NONEXISTENT_PATTERN_XYZ
                 the substitution would be a no-op, so a green result would prove nothing

pattern 命中多次  docs/... contains internal in 1125 places:
                 1125: ... 1126: ...
                 Edit the copy the guard reads: narrow the pattern until it matches once

测试名不存在      go test -run on a name nothing matches exits 0, so any verdict here would
                 describe a test that never ran; check the name
```

**三条都说明了为什么拒绝**，而且说的都是「若不拒绝，这个结论会是假的」：
空替换证明不了任何事、多匹配可能改的不是守卫读的那份、`-run` 不匹配时退出码是 0。

### 还有一处降级

`flock` 不存在时**不失败、直接不加锁跑**：

> Where flock is absent the run proceeds unlocked, which is the behaviour before this line rather
> than a new failure mode.

这句话进了文档，因为它是 macOS 上的实际行为——第 44 轮记过 macOS CI 没有 `flock`。

### 第七次踩同一个 flag 名守卫

这一节的正文里我写了「just 的配方清单只给一行描述」，而初稿是把它写成反引号包住的一个
`--` 开头的串——`TestConfigurationDocNamesOnlyRealFlags` 第七次报出来。

前六次的判据是「搜工具名而非结论」或「描述形状而非引用字符串」。这一次的形态又不同：那个串
**是 just 自己的 flag**，只是不属 orbix。写的时候我在讲 just，所以完全没觉得它是「别的程序的」。

更准的判据：**只要反引号里出现以两横线开头的东西，就问它是不是 orbix 的某个命令能接受的。**
不是就别用反引号，改用一句话描述它。

### 判据

**一个防护工具拒绝什么，比它接受什么更能说明它的可靠性。** 这三条拒绝的共同点是「如果不拒绝，
调用者会得到一个看起来有效的结论」——这正是本文件反复记的那类坑，工具把判据变成了自己的退出码。

写下来之后，下一个用它验证守卫的人不必再花三轮去试它拒绝什么。

`just check` 全绿。

## 第九十五轮：`resolve()` 里一处没有注释的顺序依赖，2026-12-06

`internal/gguftest` 的测试/代码比是全仓最低的 0.63（868 行实现 / 547 行测试）。上一轮看过它的
10 个测试，覆盖解析、分词、运行、确定性。这轮读到 `resolve()` 的默认值填充，发现一处顺序依赖：

```go
if m.Heads <= 0 {
    m.Heads = 2
}
if m.KVHeads <= 0 {
    m.KVHeads = m.Heads     // ← 读的是上一行刚设定的值
}
```

**两行必须按这个顺序**：模型两个都不设时，`KVHeads` 要跟着被默认成 2 的 `Heads` 走，得到 2/2；
换了顺序就是 0/2。

### 实测

- 把两行对调 → 套件红（**说明有测试守着**，不是无人区）
- 但**一行注释都没有**：谁按字母序重排这段默认值，编译器不报错、多数测试也未必拦得住

### 加的东西

```go
// After Heads, not before: the default for KVHeads is the defaulted Heads, so a model that
// sets neither must get 2/2 rather than 0/2. Reordering these two lines compiles and leaves
// multi-query fixtures silently reading a zero-width KV, which is why the pair stays adjacent
// and in this order.
```

### 判据

**「测试抓得到」与「读代码的人看得出来」是两件事。** 这处依赖有测试守护，所以它不是缺口；但它
**只对跑测试的人可见**，对读代码、重排格式、提取常量的人不可见——而那几类改动都发生在测试之前。

本仓的注释规则是「删掉它，读者会做错什么」。删掉这条注释，读者会做错的事是：把两行按字母序重排。

`just check` 全绿。

## 第九十六轮：把文档里的 just 配方名全对了一遍，两个已有守卫都验了，2026-12-06

上一轮加了 `resolve()` 的顺序注释，这轮换到别处：文档里提到的 `just <recipe>` 是否都真的存在。

### 扫法与结果

```bash
rg -o --no-filename 'just [a-z][a-z-]+' docs/*.md CONTRIBUTING.md README.md AGENTS.md |
  sed 's/^just //' | sort -u > /tmp/dr.txt
just --list | sed -n 's/^    \([a-z][a-z-]*\).*/\1/p' | sort -u > /tmp/real.txt
comm -23 /tmp/dr.txt /tmp/real.txt
```

四十个里十个不在配方表上，逐个看上下文：**全是噪音**——「only just beat 16」「just is the entry
point」这类自然语言，以及故意举的反例（`chek`、`skips-typo`、`xxx` 都出自记录守卫失效的段落）。

### CI 那一侧的两个守卫都在，且都验过

文档里那两个「本来没人管」的事实，现在都有测试：

- **配方名拼错**：`TestCIInvokesOnlyRecipesThatExist`。注入
  `report="$(just skips)"` → `skips-typo`：

  ```text
  ci.yml calls `just skips-typo`, which the justfile does not define; the job would fail on
  the runner with "Justfile does not contain recipe" and nothing here notices
  ```

  红。文件已还原。

- **文档里的配方引用**：没有专门守卫，但它们全在 `docs/` 里、不参与执行，与 CI 那条不是一件事。

### 一次注入没生效

第一次我用 `sed 's/just skips$/just skips-typo/'`，测试仍绿。查下来那一行是
`report="$(just skips)"`，`$` 锚点对不上 `)"`。

**这次没把「测试不红」当成「守卫坏了」**——先去看 `grep -n "just skips"` 的输出，确认替换没命中。
这与本文件第五十五轮那条「注入之后先确认它命中了目标」是同一条。

### 判据

**「扫一遍」得到的可疑项，先按上下文分类再下判断。** 十个可疑项里零个是缺陷，如果我从第一条
就开始追，会花掉整轮时间。自然语言里的 just、以及文档里特意举的反例，都会匹配同一条正则。

`just check` 全绿。

## 第九十七轮：`model inspect --json` 的两个承诺都验了，2026-12-06

上一轮扫的是文档与 justfile 的一致性，这轮扫文档与 CLI 的一致性。

### 八个子命令都在

```text
orbix serve 38   run 23   healthcheck 14   bench 14
      help 8     model 4      chat 4       version 3
```

八个与 README 承诺的一致，都有守卫（`TestAgentsDocCLISizeFiguresMatchTheTree` 一族）。

### `--json` 的两条承诺

`docs/cli.md:69` 说 `--json` 输出「Machine-readable output instead of the tables. Non-finite floats
become strings」。两条都验：

- **能被解析**：`orbix model inspect --json` 的输出过 `json.load`，五个顶层键
  （`alignment` / `metadata` / `tensor_data_offset` / `tensors` / `version`）。
- **非有限值**：注入禁用 `math.IsNaN || math.IsInf` 那个判断后，**两个测试红**——
  `TestInspectJSONSurvivesNonFiniteFloats` 与 `TestJSONValueKeepsTheDeclaredWidth`。

### 一次注入没编译

第一次注入把整个 `if` 换成 `if false`，`go build` 报 `"math" imported and not used`。改成
`math.IsNaN(...) && false || math.IsInf(...) && false` 保留引用才编过。

**编译失败的注入不产生任何测试结果**——这正是第五十五轮那条「注入之后先 `go build` 再跑测试」记
的事。这一轮是它的具体形态：不是忘了 build，而是 build 了自己没看输出就往下走。

### 判据

**「这个功能有测试」与「这个功能被注入验证过」之间差一次注入。** `inspect_test.go:523` 的注释写着
「the three non-finite values JSON cannot spell」，读起来像已经验过；只有把实现挖掉再看它红，
才知道那条注释描述的是真事。

`just check` 全绿。

## 第九十八轮：`--repeat` 取上中位数这件事，偶数样本时没人测过，2026-12-06

接着前两轮的注入验证，这轮看 `bench --repeat` 的聚合。

### 读到的

`repeatScenario` 用 `elapsed[len(elapsed)/2]`。**三个样本时它是唯一的中位数**，而现有测试只用
三个样本（100/500/900 → 500），所以两种取法在这一组上给出同一个答案。

四个样本时不同：100/200/300/400 给 **300**（上中位数），下中位数会给 200，中点是 250。

### 加了什么

- 一行注释说明偶数个样本取上中位数，以及为什么这个选择只需要固定、不需要最优：两次同一场景的
  run 会被互相比较，索引只依赖 `n`，所以比较不受 `--repeat` 影响。
- `TestRepeatScenarioTakesTheUpperMiddleForEvenCounts`，四个样本，断言 300。

### 注入

```text
len/2 -> (len-1)/2    TestRepeatScenarioTakesTheUpperMiddleForEvenCounts 红
                      elapsed = 200ms, want 300ms
```

**而三样本那条测试纹丝不动**——它只有一个中位数可选。这正是新测试存在的理由。

### 顺带：改一行测试会牵动三处数字

`cmd/orbix` 的代码行 4107 → 4111、测试行 9750 → 9790、`AGENTS.md` 里的 4101 → 4105。
三处都在守卫里，一处漏了就红。

其中 `docs/architecture-review.md` 那张表出现了**两次** `cmd/orbix` 行（一个是表格里的正式行，
一个在别处的引用），我第一次只改了一处。

### 判据

**一个「只有一个合法答案」的用例，区分不出两种实现。** 三样本的中位数就是这种用例：它验证了
「排序后取中间」，但验证不了「取哪一个中间」——而后者在 `--repeat 4` 时是真实的差异。

`just check` 全绿。

## 第九十九轮：`f16` 里一句「实测过」的注释是假的，2026-12-06

上一轮处理了中位数的取法，这轮继续找整数边界，读到 `FromFloat32` 的次正规分支：

```go
// `e <= -10` is the same function. At e == -10 the shift below is 24, so the largest
// value this branch can produce is just under 2^-24 -- half the smallest subnormal --
// and round-to-nearest gives zero either way. Measured across the whole mantissa at that
// exponent: every input returns 0x0000 on both spellings.
if e < -10 {
```

**按注释注入 `<=`，套件全绿**——看起来注释是对的。

### 但注释里的那句话是假的

照注释的说法穷举 e == -10 那个指数的全部 mantissa：

```text
mant=0x000000  f=2.9802322e-08  -> 0x0000
mant=0x400000  f=4.4703484e-08  -> 0x0001
mant=0x7fffff  f=5.9604640e-08  -> 0x0001

穷举结果：只有 mantissa 0 答 0x0000，其余 8388607 个全部答 0x0001
```

**所以 `e < -10` 与 `e <= -10` 不是同一个函数。** 换成 `<=` 会把那 8388607 个值全部冲成零。

### 为什么注入没红

**没有测试覆盖 e == -10 这个精确指数。** 现有的次正规测试用 `smallestSubnormal`（2^-24）和它的一半
（2^-25，正好是 mantissa 0 那个点），恰好避开了这个指数上所有会向上舍入的值。

### 加了什么

`TestFromFloat32RoundsAtTheSubnormalBoundary`，三条：2^-25 精确值 → 0x0000、略高于中点 → 0x0001、
该指数上沿 → 0x0001。注入 `<=` → 后两条红、第一条仍绿（它本来就该绿）。

注释也改成了实测结论。

### 判据

**注释里写「Measured」不等于那句话被验证过。** 这句话写得非常有说服力——给了具体机制（shift 是 24）、
具体数值（刚好不到 2^-24）、具体范围（whole mantissa），而它的结论是错的。

**验证它的成本是写一个十行程序。** 本文件已经记过「结论对不等于理由对」，这一轮是它的反面：
**理由听起来对也不等于结论对**。

另外两处自己造成的问题：`exp | 0x000000` 被 staticcheck 报 `SA4016`（无意义运算），以及加行后
`architecture-review.md` 的 f16 行要同步——后者是第九十二轮那条守卫抓的，它现在的消息直接给出动作。

`just check` 全绿。

## 第一百轮：上一轮的方法是「读注释里的具体数值去验证」，这一轮它先误伤了一次，2026-12-06

上一轮发现 `f16` 里一句带具体数值的注释是错的，于是这轮拿同样的方法扫 `// Measured` —— 全仓 119 处。

### 挑中的那一条，我先读错了

`internal/arch/recipes_test.go:944`：

> Measured: removing the end-of-file-fixer exclusion leaves the whole suite green, because nothing
> runs the hooks during a test run.

我删掉 `.pre-commit-config.yaml` 第 25 行的 `exclude`，`internal/arch` **红了**（
`TestTemplateAssetsAreExcludedFromEveryWhitespaceHook`）。按上一轮的做法，这就是「注释又错了」。

**不是。** 那句话描述的是**这个测试写出来之前**的状态——它正是这个测试存在的理由，紧接着的两行
注释就在说「`TestTemplateAssetsAreExcludedFromEveryWhitespaceHook` would catch a file that these
let through」，即：有这条测试之后，移除当然会红。

### 与上一轮的区别

`f16` 那条注释说的是**当前代码的性质**（「`e <= -10` 是同一个函数」），那句话可以用当前代码直接
检验，而它错了。

这一条说的是**历史状态**（「在加这条测试之前，删掉排除项不会红」），当前代码检验不了它——现在红，
恰恰是它自己的产物。

### 顺带确认的一件事

`.pre-commit-config.yaml` 里有两处相同的 `exclude: ^internal/chat/testdata/.*\.jinja$`（第 25 行
`end-of-file-fixer`、第 48 行 `mixed-line-ending`）。它们属于不同 hook，不是重复。

### 判据

**「注释里写了具体数值」只是筛选条件，不是判据。** 判据还得加一句：**那句话能不能用当前代码直接检验。**
能，就去验（上一轮）；不能，先读它在描述哪一刻的状态（这一轮）。

这一轮没有产出改动，但排除了一个假的缺陷候选——而上一轮的真缺陷正是从同一批候选里出来的，
所以两者都值得走一遍。

`just check` 全绿。

## 第一百零一轮：三处「看起来漏了校验」的地方，读完都写着为什么，2026-12-06

按上一轮修正后的判据扫 `Measured` 注释，这轮看了三处，都验了，都没有缺陷。

### 一、`RMSNorm` 对 `eps` 不做校验

探针结果：

```text
eps=-2      -> err=<nil> dst=[NaN NaN]
eps=-1e30   -> err=<nil> dst=[NaN NaN]
eps=NaN     -> err=<nil> dst=[NaN NaN]
```

**NaN 静默传播**，看起来是个缺口。但 `ops.go:181-185` 已经写了：

> This function does not refuse a zero eps -- every caller passes cfg.RMSNormEps, which LoadConfig
> refuses at or below zero -- so the requirement is stated here rather than enforced twice.

`LoadConfig` 那段（`config.go:653`）不仅拦 `<= 0`，还单独处理 NaN 与 Inf，消息写的是
"must be a finite positive number"。三个调用点全部传 `cfg.RMSNormEps` 或 `m.W.Config.RMSNormEps`。

**不是缺口**，是「要求只写一次」。

### 二、`RMSNorm` 的大数行为

`ops_test.go` 的注释说 `[3.4e38, 3.4e38]` 在 float64 累加下归一化成 `[1.0000001, 1.0000001]`，
float32 累加则得 0。实测**逐字吻合**：

```text
float64 path: dst = [1.0000001 1.0000001]
float32 sum = +Inf, scale = 0, would give 0
```

### 三、`gguf` 的内存容量断言

注释说「measured 17.5 MiB」，断言是 `delta > 64<<20` 时失败。**上限被守住，具体数字不是断言**——
内存分配随 Go 版本变，那条注释是快照。这符合 AGENTS.md「快照不设守卫」的分工。

### 判据

**「代码没有校验」与「这个校验该在这里做」是两个问题。** 三处候选的第一处正是这个形态：
函数确实不校验，而它的注释写明了为什么不校验、谁校验，以及为什么不在两处各写一遍。

读完注释就够的三次里，有两次的注释还附带可复算的数值——那些都验了。**剩下的是设计与文档都对的那部分。**

`just check` 全绿。

## 第一百零二轮：冷缓存全量构建与测试，以及一个查过没做的方向，2026-12-06

前几轮都在读注释与守卫。这轮做一件 AGENTS.md 里写着但一直没单独做过的事：**在没有构建缓存的
情况下，确认 HEAD 能构建、能测通**。

### 干净构建

```bash
go clean -cache
CGO_ENABLED=0 go build ./...   -> exit 0
CGO_ENABLED=0 go test ./...    -> exit 0，14 个包 ok，0 失败，22.9 s wall（3m48s CPU）
```

`just check` 平时是 21 秒，冷缓存后 22.9 秒——**这个仓库没有从缓存里获得太多**，也就是说那 21 秒
是真实的编译加测试时间，不是缓存命中率造成的错觉。

### 查过没做的方向

- **12 个守卫读 `architecture-review.md`**：`commitrefs`、`readmelayers`、`longfuncs`、`recipes`、
  `xrefdoc`、`perftable`、`observations`、`sizecoverage`、`forwardclaim`、`forwardsizes` 等。
  逐个看名字它们守的是不同事实（尺寸表、长函数表、性能表、观察项、引用路径），**不是冗余覆盖**。
- **`// Measured` 注释里可复算的那部分**：这一轮挑中的是 `server_test.go:7154`
  （`"xxabyyabc"` 配合 `["abc","ab"]` 在 2 处截断），而它**已经有七条用例**在
  `TestCutAtStopChoosesTheLeftmostMatch` 里。注释与测试讲的是同一件事，属于写得好的那种。

### 判据

**「这一轮没有代码改动」有两种：查完了没找到，和没查。** 这轮是前者，证据是两条：冷缓存构建与
测试都绿，以及上面两个方向各自的结论。

这与第六十六轮那次盘点不同：那次盘的是**跑过哪些门槛**，这次盘的是**改过的代码在无缓存下还站不站得住**。

`just check` 全绿。

## 第一百零三轮：`jsongrammar` 接受顶层数字却永远无法完成它，2026-12-06

这轮用 `encoding/json` 做差分：把 35 组输入同时喂给标准库和 grammar 的 `Step`，比较两者的接受集合。

### 结果

```text
{}  []  true  false  null  "x"  ""        两边都接受，grammar 的 Complete() 为真
{"a":1}  [1,2]  嵌套                         同上
{"a":1,}  [1,]  {,}  [,]  01  1.  .5  ...    两边都拒绝
1  -1  1.5  1e10  1E+10  0  -0               标准库接受，grammar 的 Complete() 永远是 false
```

**恰好是全部七个裸数字。**

### 机制

`endNumber` 在**看到下一个字节**时才把 `done` 置真：

```go
func (s *State) endNumber(b byte) bool {
	s.num = numStart
	s.next = classAfter
	if len(s.stack) == 0 {
		s.done = true
		return false     // A complete top-level document takes no further bytes
	}
	return s.Step(b)
}
```

`true` 没有这个问题：`stepLiteral` 在**最后一个字节上**就知道它结束了。数字不行——`1` 可能是完整值，
也可能是 `1.5` 的开头，所以它必须等下一个字节。

顶层数字之后没有下一个字节，于是它永远停在 `classNumber`。

### 影响范围

`Complete()` 只有两个生产调用方：`Mask.Complete()` 与 `jsonConstraint.Satisfied()`，后者服务于
`response_format: json_object`，而那个格式的顶层**必须是对象**。**所以今天没有可达路径。**

但如果哪天有人用它约束「模型只输出一个数字」，`Satisfied()` 永远不返回真，生成会一直跑到
`max_tokens` 被截断，而输出其实早就是合法的 JSON。

### 记录而不是修改

这条不构成当前 bug，改 `endNumber` 又牵动「顶层文档不再接受字节」那条设计（它在同一段注释里写明）。
按 AGENTS.md，发现超出范围的问题报告而不静默修改——记在这里，供需要 JSON 标量约束的那一天参考。

`grammar_test.go:464` 有一条测试断言 `1` 之后是 "inside a number"，它记录了这个状态，但没有记录
「因此 `Complete()` 永远为假」这个后果。

### 判据

**差分测试的价值在于它不问「这个实现对不对」，而问「它和另一份实现对同一份输入是不是同一个答案」。**
七个 mismatch 全是同一类，机制同一处，原因在设计而非错误——但**如果不是差分，这七个数字不会被
挑出来**，因为每一条单独看都「工作正常」。

`just check` 全绿。

## 第一百零四轮：把上一轮回滚掉的那个行为写成测试，而不是改掉它，2026-12-07

上一轮确认了 `jsongrammar` 的一处死锁：顶层数字被接受之后 `Complete()` 永远为假。我试过修，
`TestMaskRefusesAStepThatCannotBeClosed` 立刻红——那条规则是有意的保守设计，于是回滚。

这轮做的是另一件事：**把那个后果写成一条测试，不改实现。**

### 测试断言什么

```go
m := NewMask(vocabFrom())
m.Allowed('1', 20)   // 有预算时允许
m.Accept('1')
m.Complete()         // 仍为 false
m.State().MinClose() // -1
// 此后每个非数字字节都被拒绝，只有数字还能接
```

覆盖了「接受 → 完成不了 → 也退不出来」三步。

### 第一版断言没有判别力

初版只断言 `Complete() == false` 和「非数字字节被拒」。注入那个「修好」的 `Finish`（顶层数字返回
空切片而非 nil）之后——**测试仍然绿**。

因为修好之后 `Complete()` 依旧是 false（`done` 没被置位），非数字字节依旧被拒（`classNumber` 状态
没变）。**我断言的两个量都不随那个改动变化。**

### 改断 `MinClose`

`MinClose()` 是唯一会动的：修好前 -1，修好后 0。加上这条之后重新注入：

```text
MinClose() after a top-level digit = 0, want -1; a non-negative value means the mask now
believes it can end here, and the two tests around this one about budget describe the old reading
```

红。

### 判据

**一条「记录当前行为」的测试，必须断言那个行为改变时会变的量。** 「行为」听起来是一个整体，但
死锁的三步里只有一步是可观测的开关——`Complete()` 与「拒绝非数字」在两个实现里都一样。

这比「写一条会过的测试」难一点：得先想清楚，如果这段代码被改成正确的那样，哪一行会先动。

`just check` 全绿。

## 第一百零五轮：同一文件里两处注释对同一问题给了相反答案，2026-12-07

`internal/chat/eval.go` 里相隔四十行的两处注释互相矛盾。`evalSelectAttr` 上方说
「takes any test this package already implements, which is the same set `is` accepts」；
`applyNamedTest` 上方说「The set is not the same one the `is` operator accepts, and the two
overlap only on defined and none」，并把混淆两者称为 the mistake to avoid。

第二段是对的。`is` 接受 defined、none、mapping、iterable、string、true、false；`selectattr`
的 test 参数接受 boolean、equalto/eq/sameas、defined、none。两边只在 defined 与 none 上重合。

第一段已改成指向 `applyNamedTest` 的指针。原来那句是同一事实的副本，而且抄错了。

判据：**两处注释描述同一件事时，它们之间没有守卫。** 这一对相隔四十行、都在同一文件里，一处对
一处错，而编译器、linter 与测试都不会说话——`selectattr` 的行为本身是对的，错的只是描述它的那句话。
可用的信号是「两段话都在解释同一件事，措辞却不一样」，遇到就去找第三处（代码）判谁对。

`just check` 全绿。
