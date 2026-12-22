# 现代 Go 写法：用了哪些，为什么

「现代化」不是「只用最新一版才有的东西」。只要一个特性仍是最佳选择、还没被官方标为不推荐或
被更清晰的写法取代，它就该用——不管它来自 1.21 还是 1.27。

这份文档记两件事：本仓库在用的现代写法分别来自哪一版，以及几项**评估后没有采用**的决定
（`encoding/json/v2`、`simd`、`crypto/mldsa`）。

工具链 `go1.27.4 linux/amd64`，最近一次核对 2026-11-29。

## 本仓库在用的写法与引入版本

| 写法                             | 引入版本    | 本仓用法                                                        |
| -------------------------------- | ----------- | --------------------------------------------------------------- |
| `min` / `max` / `clear` 内置函数 | 1.21        | 广泛使用（`math.Min` 与方法调用不算）                           |
| `slices` / `maps` 泛型包         | 1.21        | 52 个文件用 `slices`，11 个用 `maps`                            |
| `for range N`                    | 1.22        | 48 处，没有可替换的 `for i := 0; i < N; i++` 遗留               |
| `iter.Seq` / `iter.Seq2`         | 1.23        | `gguf.File.All()` / `Tensors()`                                 |
| `sync.WaitGroup.Go`              | 1.25        | 34 处，无一处 `wg.Add(1)`                                       |
| `strings.Cut` / `CutLast`        | 1.18 / 1.27 | `CutLast` 用于切最后一个分隔符                                  |
| 泛型方法                         | 1.27        | `gguf.File.Get[T]` / `GetArray[T]`，也是 `go 1.27.0` 的硬性原因 |

**判断标准是「有没有更好的」，不是「有多新」。** 被官方标明不推荐、或有更清晰替代的，换掉，
不管它多新；仍是最佳选择的，继续用，不管它多旧。

`go.mod` 声明 `go 1.27.0`。这份文档记录 Go 1.27 相对 1.26 新增的三处**语言**变更、各自的实跑结果，以及本仓库为什么只用了其中一个。工具链是 `go1.27.4 linux/amd64`，验证日期 2026-11-29。

三处变更的权威出处在 <https://go.dev/doc/go1.27>（"Changes to the language" 一节）。本地安装的 `$(go env GOROOT)/doc/initial/2-language.md` **是一份空骨架**，只有一个标题——不要拿它当依据，它看起来像有内容而在这一版里是空的。

## Go 1.27 的语言变更

三处语法变更各自实跑过，只有一处用得上。

### 泛型方法

方法可以声明自己的类型参数。接口方法不行，接口方法也不能由泛型方法实现。

```go
type List[E any] struct{ items []E }

func (l List[E]) Map[R any](f func(E) R) List[R] {
	out := make([]R, len(l.items))
	for i, v := range l.items {
		out[i] = f(v)
	}
	return List[R]{items: out}
}
```

实跑：`List[int]{...}.Map(func(i int) string {...})` 得到 `[2 4 6]`（对 `1 2 3` 各乘 2 再转字符串）。

**这是本仓库唯一用到的一个。** `internal/gguf/gguf.go` 的

```go
func (f *File) Get[T Scalar](key string) (T, bool)
func (f *File) GetArray[T Scalar](key string) ([]T, bool)
```

正是这个特性：它把「按目标类型读元数据」挂在 `*File` 上，而不是散成包级的 `GetFloat32`、`GetInt32` 一族。同文件 `Get` 上方的注释还记着浮点与整数溢出分别怎么处理（2^24+1 与 2^53+1 两个实测点）。

### 这个特性是硬性下限，不是可选升级

```text
$ sed -i 's/go 1.27.0/go 1.26.0/' go.mod && go build ./...
internal/gguf/gguf.go:546:20: generic method requires go1.27 or later (-lang was set to go1.26; check go.mod)
internal/gguf/gguf.go:560:25: generic method requires go1.27 or later (-lang was set to go1.26; check go.mod)
```

两个方法各报一条，都是这个原因；行号会随上方编辑漂移，`File.Get` 与 `File.GetArray` 不会。所以
`go.mod` 那行 `go 1.27.0` 无法下调——删掉这两个方法才能支持 1.26，而那正是这个包的主要接口。

### 结构体字面量的 key 可以是提升字段

嵌入结构体的字段可以直接当 key 用：

```go
type Habitat struct{ Burrow string }

type Gopher struct {
	Name string
	Habitat
}

g := Gopher{Name: "Gopher", Burrow: "Burrow #42"}
```

实跑通过，`g.Burrow` 得到 `Burrow #42`。1.27 之前必须写成 `Gopher{Name: "Gopher", Habitat: Habitat{Burrow: "Burrow #42"}}`。

**本仓库用不上。** 全仓只有五处嵌入：非测试文件一处，测试替身四处。

| 位置                                       | 嵌入的东西             | 为什么不需要                                 |
| ------------------------------------------ | ---------------------- | -------------------------------------------- |
| `internal/server/log.go`                   | `http.ResponseWriter`  | 一个方法包装，字面量只设两个具名字段         |
| `cmd/orbix/chat_test.go`                   | `io.Writer`            | 构造时写 `Writer:` 键，不是提升字段          |
| `internal/llama/batch_test.go`             | `Cache`                | 构造时写 `Cache:` 键                         |
| `internal/server/server_test.go`（两处）   | `http.ResponseWriter`  | 一个写 `ResponseWriter:` 键，一个只补方法    |

用 AST 扫过所有非测试复合字面量：带 key 的结构体字面量 11 处，key 全是标识符；map 字面量
323 处，key 全是字符串常量（261 个字符串 key，数字 key 一处也没有）。也就是说：**这个特性对
本仓库是零收益**，不需要为了用它而改造结构。

### 泛型函数类型推断推广到所有赋值语境

泛型函数赋给匹配的函数类型时可以省略类型实参，复合字面量、类型转换、channel 发送都算：

```go
func GenericFormatter[T any](v T) string { ... }
type IntFormatter func(int) string

formatters := []IntFormatter{GenericFormatter}   // 复合字面量
fn := IntFormatter(GenericFormatter)             // 类型转换
ch := make(chan IntFormatter, 1); ch <- GenericFormatter // channel 发送
```

实跑三条都通过，分别输出 `value: 1`、`value: 2`、`value: 3`。

**本仓库用不上。** 生产代码里没有具名函数类型定义（`type X func(...)`），`internal/llama/generate.go` 的 `NextFloat func() float64` 与 `OnToken func(token int32) error` 是结构体字段上的匿名函数类型，不参与泛型推断。全仓唯一一处具名函数类型是测试里的 `cmd/orbix/bench_suite_test.go` 的 `writerFunc`，它不参与泛型推断，所以本仓库确实用不上这个特性。

## 标准库与工具链的变化

这些不是语法，但影响这个仓库的判断。

### `encoding/json` 换了 v2 后端，但 v1 API 的语义没变

官方说 `encoding/json` 现在由 v2 实现支撑，「marshaling and unmarshaling behavior is preserved」。这句话**容易被读成 v2 的严格默认值也一起生效**，实测不是：

| 输入                   | `encoding/json`（v1 API）  | `encoding/json/v2`（显式用 v2）              |
| ---------------------- | -------------------------- | -------------------------------------------- |
| `{"a":1,"a":2}`        | `err=nil`，得到 `map[a:2]` | `jsontext: duplicate object member name "a"` |
| `"\xff"`（非法 UTF-8） | `err=nil`                  | `jsontext: invalid UTF-8 after offset 1`     |

所以 `internal/server` 里那些 `json.Unmarshal` 的行为**没有**因为升级到 1.27 而改变。要拿到严格默认值得显式 import `encoding/json/v2`，那是一次有意的迁移而不是升级的副作用。

### 新增的包

- `crypto/mldsa`：FIPS 204 后量子签名。实跑 ML-DSA-65：签名 3309 字节，`Verify` 对原文返回 `nil`，对篡改消息返回 `mldsa: invalid signature`。签名 API 是 `Sign(rand io.Reader, msg []byte, opts crypto.SignerOpts)`，`GenerateKey` 返回单个 `*PrivateKey`（带 `.PublicKey()`）。
- `uuid`：生成与解析 UUID。实跑 `uuid.New().String()` 是标准的 36 字符连字符形态（`0bf2fc3d-f08f-4829-b265-e21ef8d194e6`），`uuid.Parse` 往返相等。
- `encoding/json/jsontext`：JSON 的词法层，把 JSON 当作 `Token`/`Value` 序列处理，内部维护状态机。注意 `jsontext.NewEncoder(nil)` 会 panic（`invalid nil io.Writer`）——它需要一个真实 writer，这一点与 `bytes.Buffer` 那类「nil 即新建」的习惯不同。

三个都没有引入：这个仓库不需要签名、不需要生成 UUID，而 JSON 只要 v1 语义。

### 实验性的 `simd`

`GOEXPERIMENT=simd` 打开后 `simd.Int8s` 这类宽度无关的向量类型可用。实测 16 个 `int8` 相加得到 `[0 3 6 9 ...]`。

**没有引入**，两条理由：需要 `GOEXPERIMENT` 构建标签；而 `internal/kernel` 的定位是「纯 Go 参考实现，读得懂比跑得快重要」（见 `docs/architecture.md` 与 README）。宽度依架构而定这一点也与「同一份代码在每个平台上都能跑」冲突。

## 语言变更小结

| 1.27 的语言变更      | 本仓库                                                                    |
| -------------------- | ------------------------------------------------------------------------- |
| 泛型方法             | **在用**，`gguf.File.Get[T]` / `GetArray[T]`，且是 `go 1.27.0` 的硬性原因 |
| 提升字段作字面量 key | 零收益（AST 扫过，没有适用位置）                                          |
| 泛型函数类型推断推广 | 零收益（没有具名函数类型）                                                |

前几版 Go 引入、本仓库已在用的：`iter.Seq`（`File.All()` / `File.Tensors()`）、`slices.Sorted(maps.Keys(...))`、`strings.CutLast`（`internal/gguf/gguf.go` 的 `BaseName`）、`sync.WaitGroup.Go`（生产代码里已取代 `Add(1)` + `defer Done()` 的写法）、`for range N`（没有可替换的 `for i := 0; i < N; i++` 遗留）。这些是 `AGENTS.md` 的「现代化写法」一节要求的内容，复算方式是 `grep -rn "wg.Go(" --include=*.go internal/ cmd/ | grep -v _test.go`。

## 迁移到 `encoding/json/v2` 的代价，实测

上面记了 v1 API 的语义没有变。这一节记的是**反过来**：如果真的改用 v2，会失去什么。这是这个仓库里离「可采纳」最近的一项，所以值得量清楚。

### 大小写不敏感的字段匹配

v1 匹配 JSON key 与结构体字段时忽略大小写。实测三种拼法都到达同一个字段：

```text
{"max_tokens":1}   -> MaxTokens=1
{"Max_Tokens":1}   -> MaxTokens=1
{"MAX_TOKENS":1}   -> MaxTokens=1
{"maxTokens":1}    -> MaxTokens=0   // 下划线敏感，这个不行
```

v2 的默认值是**精确匹配**：

```text
{"max_tokens":1}   -> MaxTokens=1
{"Max_Tokens":1}   -> MaxTokens=0, err=<nil>
{"MAX_TOKENS":1}   -> MaxTokens=0, err=<nil>
```

**注意 `err=<nil>`。** 不是报错，是字段被安静地丢弃。一个把 `max_tokens` 写成 `Max_Tokens` 的客户端在 v2 下会拿到默认的 256 个 token，而响应是 200，没有任何提示。

这条把「迁移到 v2 拿到更严格的默认值」从免费升级变成了需要逐项核对的决定：v2 拒绝重复 key 与非法 UTF-8 是真的（上面记了），但它同时收紧了字段名匹配，而这个收紧**不报错**。

### 类型化错误换了一个类型

这个仓库有 5 处 `errors.As(err, &te)` 配 `*json.UnmarshalTypeError`，用来把「字段类型不对」翻成 OpenAI 的 `invalid_type` 错误码。它们分布在三个函数里：`chatContent.UnmarshalJSON`（2 处）、`stopField.UnmarshalJSON`（2 处）与 `decodeJSON`（1 处）。

v2 用的是 `*json.SemanticError`，实测：

```text
$ jv2.Unmarshal([]byte(`{"N":"str"}`), &S{})
*json.SemanticError: json: cannot unmarshal JSON string into Go int within "/N"
```

`SemanticError` 的信息**比 `UnmarshalTypeError` 多**，不是少：它有 `JSONPointer`（`jsontext.Pointer`）、`JSONKind`、`JSONValue`、`GoType`、`ByteOffset`。`UnmarshalTypeError` 只有 `Value`、`Type`、`Offset`、`Struct`、`Field`。

所以迁移不是能力下降，但那 5 处 `errors.As` 的目标类型要一起换，`jsonTypeName`/`goTypeName` 两个辅助函数也要按新字段重写。这是有工作量、有回归风险的一次改动，不是改个 import。

### 一个顺带核对过的地方

`jsonTypeName` 的注释说「the decoder reports the value as "string", "number 1.5" or "object"」。实测 `UnmarshalTypeError.Value` 的取值：

| 输入    | `Value`        |
| ------- | -------------- |
| `"str"` | `"string"`     |
| `1.5`   | `"number 1.5"` |
| `{}`    | `"object"`     |
| `[]`    | `"array"`      |
| `true`  | `"bool"`       |
| `null`  | 不产生错误     |

注释准确，`strings.Cut(value, " ")` 取首词的实现也对；`jsonTypeName` 在取词前把 Go 拼写的 `bool` 翻成 `boolean`，所以错误消息对调用方只说 JSON 的词。

### 加了守卫

`TestJSONFieldNamesMatchCaseInsensitively`（`internal/server/server_test.go`）把大小写不敏感固定下来。它走 handler 而不是只调 `json.Unmarshal`，并且断言 `usage.completion_tokens == 1`——因为**只断言状态码 200 是没有判别力的**：字段被丢弃时响应仍然是 200。三种拼法各自返回 1、不传时返回 256（默认值），这才是能区分「读到了」与「忽略了」的读数。

判别力验证：把测试里的 key 改成不存在的名字，模拟大小写敏感的解码器，测试报

```text
Max_Tokens: completion_tokens = 256, want 1; the key did not match any field,
so the request ran with the default budget instead
```

这正是迁移到 v2 之后会发生的事。

## `goroutineleak`：先把基线修到 0，再让它当断言

Go 1.27 把 1.26 的实验特性 `goroutineleak` 转正了，`runtime/pprof` 里多出一个 profile，`net/http/pprof` 也多了 `/debug/pprof/goroutineleak`。它报告的是「阻塞在一个并发原语上、且 GC 能证明该原语从任何可运行 goroutine 都不可达」的 goroutine——也就是永远醒不过来的那些。

这个形状和本仓库的取消路径正好相关：`engine.emit` 的 select 里，一个丢掉的 send 会阻塞在那里而不留别的症状，所以值得试。

（写这段时 `abandonGrace` 那条臂**没有测试**，真实时间里够不到。后来这一节的 `synctest` 办法把它变成了可测的——见下文「synctest 把等待型测试从秒级降到毫秒级」。2026-11-29 又补了 `emit` 另外两条缺用例的成功出口。）

### 在独立程序里它工作得准确

```go
leak := make(chan int)
go func() { <-leak }()      // 永远阻塞
// ... 一个正常结束的 goroutine 也在跑
pprof.Lookup("goroutineleak").WriteTo(os.Stdout, 1)
```

```text
goroutineleak profile: total 1
```

只有那个真泄漏的被计入。独立二进制的基线是 **0**。

### 在 `go test` 里它报的是测试留下的 goroutine，不是框架

完整跑一遍 `internal/engine` 的套件之后，同一个 profile 报 **5**（同一棵树连跑三次都是 5）。这 5
个的 dump 里每一块都带 `(leaked)` 标记，而且每一块的栈都落在本包的某个测试上，不是一个：

| 来源测试                                           | 泄漏块数 | 栈顶                                         |
| -------------------------------------------------- | -------- | -------------------------------------------- |
| `TestQueueFullHoldsUnderConcurrentSubmit`          | 3        | `chan receive`（排空 `ch` 的匿名 goroutine） |
| `TestStatsConserveRequestsUnderRandomInterleaving` | 1        | 同上                                         |
| `TestEmbedRefusesWhenItsQueueIsFull`               | 1        | `select`，在 `(*Engine).Embed` 里            |

这些测试结束时引擎里还有没跑完的请求，它们起的排空 goroutine 就永远等在一个再也不会有人发送的
channel 上——profile 报的是这个，而且报得**对**。`testing` 框架自己的 goroutine 在同一份 dump 里
是 `[running]` 和 `[chan receive]`，没有 `(leaked)`，不计入 5。

所以「这个包没有泄漏」在 `go test` 里不能写成 `total == 0`，原因和文档原先写的相反：不是框架污染了
基线，而是测试自己留下了真的泄漏。

**已经修掉，现在能断言了。** 三处测试各自在末尾加了一句 `for e.Pump() > 0 {}`，把在途请求跑完，
排空 goroutine 随之退出。此后每个有测试的包都从 `TestMain` 调
`leakcheck.Run(m)`（`internal/leakcheck`）：整套跑完之后读一次 profile，非零就以退出码 1 报出来并附
`debug=2` 的栈。实测：修完连跑三次都是 `total 0`；把其中一处的 `Pump` 循环删掉再跑，报
`leaked goroutines after the suite (3)` 并让包变红——断言在，且它能红。往十三个包各注入一个永久
阻塞的 goroutine，十三个全部变红。

**接线之前每个包的基线都量过是 0**，包括 `just isolate` 的 `-count=2`。这条顺序不能反：先接线再
发现基线非零，看到的是上一个测试留下的泄漏，而不是新写的那个。`leakcheck` 自己的测试就是例子——
其中一条要故意留一个泄漏来验证报告，第一版把它留在同一个二进制里，`-count=2` 时污染了同包的
「干净基线」断言，`just isolate` 抓到之后才改成在重新执行的子进程里泄漏。

**读 profile 要用 `WriteTo`，不要用 `Count()`。** `Count()` 返回的是上一次 GC 记下的
`work.goroutineLeak.count`（`runtime/proc.go` 的 `goroutineleakcount`），在这一轮 GC 之前一直是旧值：
同一段代码里 `Count()` 读到 0 而紧接着的 `WriteTo` 报 `total 1`。用 `Count()` 写的探针会把真有泄漏
的包报成干净。

### 试过但不可行的两条路

1. **控制组 + 断言组放同一个二进制**：控制组故意留下一个永久阻塞的 goroutine，它此后一直计入（实测
   加一次泄漏后报 1，再 GC 两次仍是 1），断言组的绝对值就被污染。改用 delta 可以让控制组自身正确，
   但断言组仍是绝对值。
2. **只数栈里含本包路径的块**：按路径过滤会把**正在写 profile 的那个 goroutine**（栈里带着测试文件名）
   一起数进来，它和真泄漏在路径上无法区分。

另一个形式是「在独立进程里起 engine、取消请求、再读 profile」，它需要真实模型与端口，与仓库「单元
测试不依赖网络和真实模型文件」冲突，所以走的是上面那条。

### 结论

**采纳，但前提是基线先归零。** 这条断言能立住，靠的不是 profile 本身，而是那三处测试不再留下在途
请求。`AGENTS.md` 那条「一条时灵时不灵的测试比没有更糟」在这里的含义是：先修掉被测代码（这里是测试
自身）留下的泄漏，再断言 0；反过来的顺序会得到一个基线随测试数量漂移的断言。

## synctest 把等待型测试从秒级降到毫秒级

上一节记了它让一条「无法测试」的分支变得可测。这一节记它更普通的用处：已经写对的测试，只要等的是 `abandonGrace` 这类真实时长，就可以整个搬进 bubble，语义不变而耗时归零。

改了三个地方，全部在 `internal/engine`：

| 测试                                                                                   | 之前  | 之后  |
| -------------------------------------------------------------------------------------- | ----- | ----- |
| `TestAbandonedSequenceIsCountedAsAbandoned`                                            | 2.01s | 0.02s |
| `TestTerminalEventReportsGeneratedTotal/an_abandoned_sequence_sends_no_terminal_event` | 3.01s | 0.01s |

整个 `internal/engine` 套件从约 23s 降到 17.7s（2026-11-29 复测两次是 18.44s 与 18.02s，同一量级；这是快照，复算用 `go test ./internal/engine -count=1`）。

### 关键证据：它等的是真时间，不是绕过

把 `Pump` 循环包进 bubble 后，在循环前后取 `time.Since`：

```text
fake elapsed during Pump: 2s (abandonGrace=2s)
--- PASS (0.02s)
```

**假时钟推进了整整 2s——正好 `abandonGrace`——而真实耗时 0.02s。** 如果测试是靠某条捷径跳过等待，这里会读到 0。读到 2s 说明 `emit` 真的进了那个 select 的 deadline 臂，只是时间被压缩了。

### 那个 `time.Sleep(3 * time.Second)` 不能删

`an_abandoned_sequence_sends_no_terminal_event` 里有一句 `time.Sleep(3 * time.Second)`，注释说它是「load-bearing」。在 bubble 里它不再花真实时间，读起来像是可以删掉的遗留物。

**删掉会红**，实测：

```text
an abandoned sequence delivered a terminal event; received 897 tokens
```

897 正是原注释里记录的那个原始失败数——一删掉 sleep，缓冲区被持续排空，`emit` 每次都能成功，abandon 根本不发生。所以它在 bubble 里的作用变成「把假时钟推过 `abandonGrace`」，而不是「等 3 秒」。注释已改成这个说法。

### 为什么 engine 能这么用

`synctest` 的文档要求「避免与 bubble 外的 goroutine 交互」。`Engine.Pump()` 是同步方法，在被调用的 goroutine 里完成一轮调度、不开子 goroutine，所以整轮都在 bubble 的时钟下。这一点是它能搬进来的前提，写在这里供以后判断别的包能不能同样处理。

`internal/server` 与 `internal/otel` 里那些 `case <-time.After(...)` 没有动：它们是超时保护（测试卡死时给出失败而不是挂住），不是被测行为，假时钟对它们无意义。

## 一个恒真的断言，换成对参数断言才有判别力

`TestStreamChunksShareOneTimestamp` 用 `time.Sleep(time.Until(下一整秒) + 50ms)` 让两个 chunk 落在不同秒，然后断言所有 chunk 的 `created` 只有一个值。注释说这是唯一能发现「每个 chunk 各自取时钟」的办法。

注入验证推翻了这个说法。两件事：

**一、`len(created) != 1` 恒为真。** `eventEnvelope` 在 `streamResponse` 开头构造一次，构造时**还没有读任何事件**，之后所有 chunk 复用同一个 envelope。所以不存在能产出第二个值的代码路径。实测：把这句 `time.Sleep` 整个删掉，测试照常通过；把 `created: created` 换成 `created: time.Now().Unix()`，测试**也照常通过**——因为那次读取只发生一次，与传进来的值同一瞬间。

**二、换一种断言就有判别力了。** 改成「每个 chunk 的 `created` 必须等于**传进来的参数**」之后，同样的注入立刻红：

```text
0 of 3 chunks carried created=1700000000, the value passed in; the rest carry
something else, which means the writer did not use the timestamp it was given:
map[946684800:3]
```

`946684800` 是 bubble 的起点（2000-01-01）。**这个数字本身就说明了问题**：writer 用了自己的时钟，而不是被交给的值。

这条改动把测试从「断言 A 与 B 互相一致」变成「断言 A 等于已知的期望值」。两者在正常路径上都能过，但只有后者能分辨「用了错误的值」——自洽只能证明代码内部一致，不能证明它用了应该用的那个输入。

## synctest 在这条测试上的实际收益

跨秒边界在 bubble 里是确定的：代码里那句 `time.Until(下一整秒)` 在假时钟下恰好推进 1.05 秒，而真实耗时 0.02 秒（2026-11-29 复测，两次运行仍是 1.05s）。

整包耗时是快照，不是承诺。搬进 bubble 那天记的是「8.06s → 7.0s」，2026-11-29 复测同一命令两次是 **8.13s 与 7.92s**，2026-12-03 再测两次是 **7.75s 与 7.69s**（负载 18.98）——四次跨 0.4s，数字回来了，结论不变：省掉的是那条用例真实的 1 秒等待，而不是包的整体时长，后者被别的用例的波动盖住了。复算用 `go test ./internal/server -count=1`，一次不够，至少跑两次看范围。

不过要分清因果：**让这条测试变得有判别力的是那个新断言，不是 bubble。** bubble 只负责让它快且确定。这两件事在同一次改动里，但收益来源不同，混在一起记会让下一次读的人以为把测试搬进 bubble 就自动有判别力了。
