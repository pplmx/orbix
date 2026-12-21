package llama

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/pplmx/orbix/internal/kernel"
	"github.com/pplmx/orbix/internal/parallel"
	"github.com/pplmx/orbix/internal/qmat"
)

// Model is a loaded Llama model ready to run a forward pass.
//
// It is not safe for concurrent use: the forward pass writes into scratch
// buffers held on the Model so that decoding a token does not allocate. A
// scheduler would give each in-flight sequence its own Model state, which is
// what the KV cache split already anticipates.
//
// Close releases the optional GPU backend. A model without one is closed by doing nothing,
// and Close is idempotent, but it is not safe concurrently with a forward pass: like every
// other Model method it assumes one driver.
type Model struct {
	W    *Weights
	rope *rope
	// ropeLocal is the rotation for the layers the file bounds with a sliding window, when it
	// asks for a different frequency there than everywhere else. Nil on every model that
	// rotates all layers alike, which today is everything but Gemma 3.
	//
	// The two tables are interchangeable -- same layout, dims and head width -- so the choice
	// is a pointer per layer, and ropeFor is the only place that makes it.
	ropeLocal *rope

	// run splits the partitionable kernels across goroutines. Decoding a token is a
	// chain of matrix-vector products bounded by memory bandwidth, not arithmetic, so
	// they parallelize well. The split is over independent output elements -- rows or
	// columns depending on the product -- which keeps every result bit-identical to the
	// serial kernel.
	run *kernel.Runner

	// parallelAttention runs a single-sequence decode's head loop through run. It is on by
	// default; serialAttention is the benchmark/test switch that restores the serial loop
	// without changing the arithmetic.
	parallelAttention bool
	// deviceAttention keeps the single-sequence qkv projection, RoPE, KV append, attention and
	// output projection on the device. It requires GPUFast and is an unexported experiment
	// switch: the single-device, PP, TP, DCP and EP-GPUFull paths prefill on the device too; a
	// host prefix cache uploads its adopted whole blocks into the device slot and writes the new
	// positions back into host blocks, keeping only a partially filled block on the CPU path.
	// Decode uses the device cache. For EP, rank 0 owns the attention kernels and KV
	// while the MoE FFN stays on the expert ranks. Exact and CPU paths are unaffected.
	deviceAttention bool
	// pp holds one pipeline stage per entry; ppRanges are the global [start,end) layer ranges
	// and the last stage owns the final norm/lm_head.
	pp       []*qmat.GPU
	ppRanges [][2]int
	// tp holds one tensor-parallel rank per device. Every rank has the full attention and a
	// shard of the FFN; rank 0 owns the final norm/lm_head.
	tp []*qmat.GPU
	// ep holds one GPU per expert-parallel rank; each rank owns a contiguous expert slice.
	ep []*qmat.GPU
	// epDenseFast marks the replicated dense weights uploaded to the first EP rank's fast
	// state, so a batch step can run their GEMMs there instead of the quantized CPU path.
	epDenseFast map[*qmat.Matrix]struct{}
	// epQKVGroup is each layer's concatenated q/k/v fast group on the first EP rank, indexed
	// by layer; one grouped GEMM serves a batch's three attention projections.
	epQKVGroup map[int]*qmat.FastGroup
	// dcp holds the two decode-context-parallel ranks, each with half the KV heads.
	dcp        []*qmat.GPU
	dcpQHeads  int
	dcpKVHeads int
	epStarts   []int
	epWidths   []int
	epOwner    []int
	epLocal    []int
	epShards   []parallel.ExpertShard
	// epNCCL reports that EP exchanges expert rows with NCCL Send/Recv instead of the host
	// dispatch. It is set only when every rank initialized its communicator.
	epNCCL bool
	// tpWidths is each rank's local FFN width; the counters describe host all-reduce work.
	tpWidths         []int
	tpHeads          []int
	tpKVShard        bool
	tpKVStarts       []int
	tpKVCounts       []int
	tpNCCL           bool
	tpAllReduceCalls uint64
	tpAllReduceBytes uint64
	// deviceSlots and deviceSlotFree map a cache to one of the fixed device KV slots. A Model is
	// not safe for concurrent use, but ReleaseDeviceKV is called from the engine's finish path,
	// so the map has its own lock.
	deviceSlots    map[Cache]int
	deviceSlotFree []bool
	deviceSlotsMu  sync.Mutex

	// gpuFastSession is set for GPUFast: on the fast path the session is what dispatches the
	// parallel attention heads without a spawn per layer, and the count-five measurement
	// favored it (86.02 vs 81.24 tok/s median). The off switch is gpuFastSessionOff.
	gpuFastSession bool

	// Scratch buffers, sized once. Reusing them across tokens is what keeps the
	// per-token cost to the kernels' own allocations rather than to growing these.
	//
	// Reuse keeps the per-token cost to the kernels' own allocations rather than to growing
	// these, but it does not reach zero. Measured on the two-layer fixture
	// (`testing.AllocsPerRun` over Forward at successive positions): 23 allocations per token.
	// Every one comes from a kernel (MatVec contributes about three per call, and a layer makes
	// six), because `Runner.splitRows` takes a closure -- the escape analysis sends that closure
	// to the heap on every call, at every size, including the serial path. The buffers below do
	// not allocate; the kernels they are handed to do.
	//
	// Removing those 23 would mean changing the kernel's shape, and the allocation count alone is
	// what justifies it today: on the machine the count was taken, the load average was above 13
	// throughout, so no timing claim from that run is trustworthy.
	x       []float32 // [hidden] residual stream
	xn      []float32 // [hidden] normalized input to a sublayer
	q       []float32 // [heads*headDim]
	k       []float32 // [kvHeads*headDim]
	v       []float32 // [kvHeads*headDim]
	attn    []float32 // [heads*headDim] attention output before wo
	attnOut []float32 // [hidden] after wo
	gate    []float32 // [ffn]
	up      []float32 // [ffn]

	// MoE scratch. routerLogits holds one score per expert before selection, and
	// expertOut accumulates the weighted sum of the chosen experts' outputs; both are
	// sized from the config and nil for a dense model.
	routerLogits []float32 // [experts]
	expertOut    []float32 // [hidden]
	scores       []float32 // [ctx] attention scores for one head
	logits       []float32 // [vocab]

	// layerTrace, when set, receives a copy of the residual stream after each block. It exists
	// for the comparison test against the numpy reference: that test needs to say which layer
	// began to disagree, and the alternative -- re-deriving the layer states from the final
	// logits -- is what made the sliding window take several rounds to find. Nil in every
	// production path, and the check below is a pointer comparison.
	layerTrace [][]float32

	// buf holds the multi-row scratch used by Prefill. It is allocated on first
	// use and grows to the largest batch seen, so a single-token run never pays
	// for it.
	buf *batch

	// dbuf holds the scratch DecodeStep uses to advance several sequences in one
	// pass. It is allocated on first batched decode and grows to the largest
	// batch seen, so a single-sequence run never pays for it.
	dbuf *decodeBatch

	// gpu, when non-nil, runs single-row Q4_0/Q8_0 projections on a CUDA device. It is set
	// once by NewWithOptions and cleared by Close, so a nil check needs no lock for the same
	// reason the other fields do: the model has one user.
	gpu *qmat.GPU

	// gpuCoversAll reports that every encoded matrix lives on the device, so a one-sequence
	// DecodeStep has no CPU row dots left for the spin session to accelerate. With the
	// selective upload it is false and the session stays on for the q/k/v/o projections.
	gpuCoversAll bool

	// gpuMats is the set the model uploaded. The forward dispatch consults it before sending a
	// job, so a matrix that stays on the CPU costs a map lookup instead of a channel round trip
	// to the device worker. It is written once at load and read-only afterwards.
	gpuMats map[*qmat.Matrix]struct{}

	// gpuFast selects the non-bit-exact cuBLAS path: every encoded projection is dequantized to
	// FP32 on the device, and gpuFastMats is that set. It is independent of gpuMats because the
	// fast path uploads every projection, not the exact path's size-filtered subset.
	gpuFast     bool
	gpuFastMats map[*qmat.Matrix]struct{}
}

// Options controls how a Model runs. The zero value is the default: one worker
// per available CPU, which is what a standalone CLI wants.
type Options struct {
	// Workers is the number of goroutines the partitionable kernels may use.
	// 0 means runtime.GOMAXPROCS(0) and 1 means serial. A scheduler that already
	// has its own parallelism sets this lower, so the two do not oversubscribe
	// the machine fighting each other.
	Workers int

	// QuantizedWeights keeps Q4_0 and Q8_0 projections in their GGUF block form and decodes
	// them inside each matvec/matmul instead of widening them at load.
	//
	// Memory drops by the ratio between float32 and the encoded block (4/0.5625 = 7.11x for
	// Q4_0, 4/1.0625 = 3.76x for Q8_0). Throughput is a smaller result and depends on the shape:
	// the fused loop decodes every weight on every call, so one sequence reading a large matrix
	// gains only when the row dots keep several accumulators in flight; a batch amortises one
	// widened read over several rows, and the fused path has to interleave those rows to keep up.
	// On Qwen2.5-0.5B Q4_0 with 128 workers, a one-sequence DecodeStep measured 42-44 vs about
	// 19 tok/s after the kernel session removed the spawn-and-wake cost of its dependent
	// projections (23.5 without the session); eight sequences measured 56.31 vs 46.30. The
	// session keeps half the Ps spinning, so the single-sequence number costs about twice the
	// CPU time per token. internal/qmat's package comment has the conditions and the command.
	// The numbers never change: the fused path decodes each block to the same float32 values the
	// widening path holds and accumulates in the same order, and its tests compare bit patterns.
	//
	// 2-D Q4_0/Q8_0 tensors whose row ends on a block boundary are kept, and a 3-D expert stack
	// is split per expert when each slice is block-aligned; everything else (F32 norms and
	// biases, other formats) is widened exactly as before.
	// That coverage, plus the slower load, is why the option stays off by default even where the
	// fused path wins; a deployment should measure its own checkpoint. False selects the float32
	// reference path, which is what every existing test runs.
	QuantizedWeights bool

	// GPUDevice, when non-nil, runs single-row Q4_0/Q8_0 projections on that CUDA device.
	//
	// The pointer is what makes the zero value mean "off". Device 0 is a valid index, so an
	// int field would make every existing Options{} select it; a pointer keeps the CPU default
	// and still lets a caller choose device 0. A non-nil device implies QuantizedWeights,
	// because this path consumes qmat matrices and a widened model has none.
	//
	// Load fails when the driver, device, PTX image or an upload is unusable. It does not fall
	// back to the CPU, because a run that silently used the CPU after being asked for the GPU
	// would report numbers for the wrong thing. Only MatVec, MatVecMany and the one-row
	// MatMulTransposed dispatch to the device, and only for matrices above the size floor;
	// prefill, batches of two or more and every non-Q4_0/Q8_0 tensor stay on the CPU. DecodeStep
	// skips the kernel spin session only when every encoded matrix is resident on the device;
	// the selective upload keeps it for the projections that remain on the CPU.
	GPUDevice *int

	// gpuAll uploads every encoded matrix instead of the selective set. It is a measurement hook
	// for the benchmark and the performance page's comparison, not a user option: the all-matrix
	// upload was the slowest configuration measured (170 matrices, 97 dispatches per token,
	// 30-32 tok/s against 42-44 for the CPU session), while the shipped floor selects one
	// matrix on Qwen2.5-0.5B. Not settable from the CLI.
	gpuAll bool

	// serialAttention disables the n == 1 parallel head loop for the benchmark comparison. It
	// does not change the arithmetic: each head still runs the same attend with its own buffer.
	serialAttention bool
	// gpuFastSessionOff disables the spin session on the fast path for the measurement
	// comparison. Without it GPUFast keeps the session, which dispatches the parallel attention
	// heads; the fast path issues no qmat CPU jobs, so the session's only work is that dispatch.
	gpuFastSessionOff bool

	// GPUFast runs every 2-D Q4_0/Q8_0 projection through cuBLAS on FP32 device copies of the
	// dequantized weights. It is explicitly non-bit-exact: FP32 weights and cuBLAS's accumulation
	// order differ from quant.BlockCodec.DotRow, so callers compare with a tolerance. It requires
	// GPUDevice and leaves attention, normalization and sampling on the CPU; batch and prefill
	// still use the CPU path. The exact row-dot path is unaffected and remains the default.
	GPUFast bool

	// GPUDevices selects the devices for the multi-device strategy in Parallel, one CUDA device
	// per rank or stage. It requires GPUFast and Parallel "pp", "tp", "ep" or "dcp"; GPUDevice
	// must stay nil. The exact/CPU paths do not see it.
	GPUDevices []int
	// Parallel selects the multi-device strategy: "pp", "tp", "ep" or "dcp"; empty means the
	// single-device GPUDevice/GPUFull path.
	Parallel string

	// GPUFull keeps attention and its KV on the device for up to eight live sequences. The
	// dense whole-layer path also runs RMSNorm, qkv/o, the FFN segment, residual adds and the
	// final norm/lm_head on the device, including a batched device prefill. EP uses the same
	// device attention/KV on rank 0, while its mixture-of-experts FFN stays on the expert ranks.
	// GPUFull requires GPUFast and is explicitly non-bit-exact; a dense mixture-of-experts
	// model is refused outside EP. The exact and CPU paths do not see it.
	GPUFull bool
}

// New loads a model from a GGUF file and prepares its scratch buffers.
func New(path string) (*Model, error) {
	return NewWithOptions(path, Options{})
}

// NewWithOptions is New with explicit run options.
func NewWithOptions(path string, opts Options) (*Model, error) {
	if opts.GPUFast && opts.GPUDevice == nil && len(opts.GPUDevices) == 0 {
		return nil, fmt.Errorf("llama: GPUFast requires GPUDevice or GPUDevices")
	}
	if opts.GPUFull && !opts.GPUFast {
		return nil, fmt.Errorf("llama: GPUFull requires GPUFast")
	}
	if opts.Parallel != "" && len(opts.GPUDevices) == 0 {
		return nil, fmt.Errorf("llama: Parallel=%q requires GPUDevices", opts.Parallel)
	}
	if len(opts.GPUDevices) > 0 {
		if opts.GPUDevice != nil {
			return nil, fmt.Errorf("llama: GPUDevices and GPUDevice are mutually exclusive")
		}
		if opts.Parallel != "pp" && opts.Parallel != "tp" && opts.Parallel != "ep" && opts.Parallel != "dcp" {
			return nil, fmt.Errorf("llama: GPUDevices requires Parallel=pp, tp, ep or dcp, got %q", opts.Parallel)
		}
		if !opts.GPUFast {
			return nil, fmt.Errorf("llama: GPUDevices requires GPUFast")
		}
		if opts.Parallel != "ep" && !opts.GPUFull {
			return nil, fmt.Errorf("llama: PP/TP/DCP requires GPUFull")
		}
		if len(opts.GPUDevices) < 2 {
			return nil, fmt.Errorf("llama: %s parallel needs at least two devices, got %d", opts.Parallel, len(opts.GPUDevices))
		}
	}
	quantized := opts.QuantizedWeights || opts.GPUDevice != nil || len(opts.GPUDevices) > 0
	w, err := loadWeights(path, quantized)
	if err != nil {
		return nil, err
	}
	cfg := w.Config
	r, err := newRope(cfg, cfg.ContextLen)
	if err != nil {
		return nil, err
	}
	local, err := newLocalRope(cfg, cfg.ContextLen)
	if err != nil {
		return nil, err
	}
	m := &Model{
		W:                 w,
		rope:              r,
		ropeLocal:         local,
		run:               kernel.NewRunner(workers(opts.Workers)),
		parallelAttention: !opts.serialAttention,
		gpuFastSession:    opts.GPUFast && !opts.gpuFastSessionOff && !opts.GPUFull,
		x:                 make([]float32, cfg.Hidden),
		xn:                make([]float32, cfg.Hidden),
		q:                 make([]float32, cfg.Heads*cfg.HeadDim),
		k:                 make([]float32, cfg.kvDim()),
		v:                 make([]float32, cfg.kvDim()),
		attn:              make([]float32, cfg.Heads*cfg.HeadDim),
		attnOut:           make([]float32, cfg.Hidden),
		gate:              make([]float32, cfg.FFN),
		up:                make([]float32, cfg.FFN),
		// Only a MoE model needs these, and their size comes from the config rather
		// than from a guess: a model with no experts gets nil and never allocates.
		routerLogits: make([]float32, max(cfg.Experts, 0)),
		expertOut:    make([]float32, cfg.Hidden),
		scores:       make([]float32, cfg.ContextLen),
		logits:       make([]float32, cfg.VocabSize),
	}
	if len(opts.GPUDevices) > 0 {
		switch opts.Parallel {
		case "pp":
			if err := m.enablePP(opts.GPUDevices); err != nil {
				return nil, errors.Join(err, m.Close())
			}
		case "tp":
			if err := m.enableTP(opts.GPUDevices); err != nil {
				return nil, errors.Join(err, m.Close())
			}
		case "ep":
			if err := m.enableEP(opts.GPUDevices, opts.GPUFull); err != nil {
				return nil, errors.Join(err, m.Close())
			}
		case "dcp":
			if err := m.enableDCP(opts.GPUDevices); err != nil {
				return nil, errors.Join(err, m.Close())
			}
		default:
			return nil, fmt.Errorf("llama: unsupported parallel mode %q", opts.Parallel)
		}
		return m, nil
	}
	if opts.GPUDevice != nil {
		if err := m.enableGPU(*opts.GPUDevice, opts.gpuAll, opts.GPUFast, opts.GPUFull); err != nil {
			return nil, err
		}
	}
	if opts.GPUFast {
		if err := m.enableGPUFast(); err != nil {
			return nil, errors.Join(err, m.Close())
		}
	}
	if opts.GPUFull {
		if err := m.enableDeviceAttention(); err != nil {
			return nil, errors.Join(err, m.Close())
		}
	}
	return m, nil
}

// workers resolves the configured fan-out, defaulting to every available CPU.
func workers(n int) int {
	if n <= 0 {
		return runtime.GOMAXPROCS(0)
	}
	return n
}

// Config returns the model's hyperparameters.
func (m *Model) Config() Config { return m.W.Config }

// Runner returns the kernel scheduler this model uses, for reporting the
// fan-out a run actually got.
func (m *Model) Runner() *kernel.Runner { return m.run }

// Logits returns the logits from the most recent successful forward pass.
//
// The slice is owned by the model and is overwritten by the next forward pass,
// so a caller that needs values past that point must copy.
//
// Before the first pass it holds VocabSize zeroes rather than nil, because the buffer is
// allocated once in New and reused. A caller cannot use "nil" to tell whether a pass has
// happened -- sampling those zeroes would return token 0, which is a valid-looking id --
// so anything that must not run before a forward pass should be ordered by its own state
// rather than by inspecting this slice.
//
// No production code calls this: every caller inside the package reads the field directly, and
// the engines above it read the return value of Forward/Prefill/DecodeStep instead. It is kept
// because the tests compare a batched pass against a serial one through it, and because a future
// caller outside this package would otherwise have to take the field's ownership rules on trust.
func (m *Model) Logits() []float32 { return m.logits }

// Forward runs one token through the model at the given position and returns
// the logits over the vocabulary.
//
// The returned slice is owned by the model and is overwritten by the next call;
// callers that need to keep it must copy. cache must have exactly pos positions
// written, so the first token is pos 0.
//
// A returned error means the forward pass did not complete and the cache was not
// advanced, so the model is still consistent with the positions it had before.
//
// The block structure is the standard pre-norm transformer: each sublayer adds
// its output to the residual stream instead of replacing it.
//
//	x = embed(token)
//	for each layer:
//	    x += attention(rmsnorm(x))
//	    x += ffn(rmsnorm(x))
//	logits = output(rmsnorm(x))
//
// The returned slice is m.logits, one VocabSize row that every forward pass rewrites: it stays
// readable until the next Forward, Prefill or DecodeStep on the same model, and a caller that
// needs it longer has to copy. The internal callers all use it immediately -- Generate samples
// from it and moves on -- so the sharing is deliberate rather than an oversight, but nothing in
// the signature says so and a test in this package records the behaviour only in passing.
func (m *Model) Forward(cache Cache, token int, pos int) ([]float32, error) {
	cfg := m.W.Config
	if token < 0 || token >= cfg.VocabSize {
		return nil, fmt.Errorf("llama: token %d outside the vocabulary (%d)", token, cfg.VocabSize)
	}
	if pos < 0 || pos >= cache.Cap() {
		return nil, fmt.Errorf("llama: position %d outside the cache (%d)", pos, cache.Cap())
	}
	if cache.Len() != pos {
		return nil, fmt.Errorf("llama: cache holds %d positions, forwarding at %d", cache.Len(), pos)
	}
	if pos >= len(m.rope.cos) {
		return nil, fmt.Errorf("llama: position %d outside the rope table (%d)", pos, len(m.rope.cos))
	}

	// GPUFull owns the decode KV on the device; the CPU cache was not written by the device
	// prefill. Route the single-token call through DecodeStep so the two public single-token
	// entry points cannot disagree about which KV a sequence is attending over. A caller that
	// uses Forward only (Generate does) never has a CPU cache that a later CPU read would need;
	// the device slot in the model's map is what keeps the device KV authoritative.
	if m.deviceAttention {
		out, err := m.DecodeStep([]Cache{cache}, []int32{int32(token)})
		if err != nil {
			return nil, err
		}
		copy(m.logits, out)
		return m.logits, nil
	}

	if err := m.embed(token); err != nil {
		return nil, err
	}
	for l := range cfg.Layers {
		if err := m.attention(cache, l, pos); err != nil {
			return nil, err
		}
		if err := m.feedForward(l); err != nil {
			return nil, err
		}
		if m.layerTrace != nil && l < len(m.layerTrace) {
			copy(m.layerTrace[l], m.x)
		}
	}
	// The cache length advances only once the position is fully written, so a
	// failure part-way through leaves the cache consistently short.
	cache.setLen(pos + 1)

	if err := m.finish(); err != nil {
		return nil, err
	}
	return m.logits, nil
}

// embed copies the token's embedding row into the residual stream.
func (m *Model) embed(token int) error {
	return m.embedRow(m.x, token)
}

// attention runs one block's self-attention and adds it to the residual.
func (m *Model) attention(cache Cache, l int, pos int) error {
	cfg := m.W.Config
	layer := &m.W.Layers[l]

	if err := kernel.RMSNorm(m.xn, m.x, layer.attnNorm, cfg.RMSNormEps); err != nil {
		return err
	}
	// Three projections of the same normalized input, in one dispatch when all three tensors
	// are encoded. wq is [hidden, qDim] and MatVec produces one output per row.
	if err := m.matVecQKV(m.q, m.k, m.v, m.xn, layer); err != nil {
		return err
	}
	if err := m.addBias(layer, 1); err != nil {
		return err
	}

	// Normalise each head, then rotate it. The order matters: Qwen3 normalises the projections
	// as produced and rotates the result.
	if err := m.normQK(layer, m.q, m.k, cfg.Heads, cfg.KVHeads); err != nil {
		return err
	}
	// Rotate each head's query and the corresponding key at this position, at the frequency
	// this layer uses.
	rot := m.ropeFor(l)
	for h := range cfg.Heads {
		if err := rot.apply(m.q[h*cfg.HeadDim:(h+1)*cfg.HeadDim], pos); err != nil {
			return err
		}
	}
	for h := range cfg.KVHeads {
		if err := rot.apply(m.k[h*cfg.HeadDim:(h+1)*cfg.HeadDim], pos); err != nil {
			return err
		}
	}

	if _, _, err := cache.appendKV(l, m.k, m.v, pos); err != nil {
		return err
	}

	params := attentionParams(cfg)
	group := cfg.Heads / cfg.KVHeads
	n := pos + 1

	for h := range cfg.Heads {
		// Grouped-query attention: several query heads share one KV head. The
		// mapping is contiguous, so head h reads KV head h/group.
		kv := h / group
		keys, values, err := cache.spans(l, kv, n)
		if err != nil {
			return err
		}
		// A sliding-window model reads only the recent positions, which bounds
		// attention rather than storage: the cache still holds the whole context.
		if w := windowFor(cfg, l); w > 0 {
			keys = trimSpans(keys, w)
			values = trimSpans(values, w)
		}
		nWin := spanRows(keys)
		qh := m.q[h*cfg.HeadDim : (h+1)*cfg.HeadDim]
		out := m.attn[h*cfg.HeadDim : (h+1)*cfg.HeadDim]
		if err := attend(qh, keys, values, nWin, m.scores, out, params); err != nil {
			return err
		}
	}

	if err := m.matVec(m.attnOut, layer.wo, layer.qwo, m.attn, cfg.Hidden, cfg.Heads*cfg.HeadDim); err != nil {
		return err
	}
	if err := m.postNorm(m.attnOut, layer.attnPostNorm); err != nil {
		return err
	}
	return kernel.AddInPlace(m.x, m.attnOut)
}

// postNorm normalizes a sub-layer's output in place when the architecture asks for it.
//
// The usual pre-norm block hands the sub-layer output straight to the residual add; Gemma 2
// normalizes it first, which is the "sandwich" in the name. weight is nil on every architecture
// that does not, and the flag is what decides rather than the nil check -- a Gemma 2 file whose
// norm tensors were missing should be reported by the loader, not silently downgraded to a
// Llama-shaped block.
func (m *Model) postNorm(v, weight []float32) error {
	return m.postNormRows(v, weight, 1)
}

// postNormRows is postNorm for a batch, one normalization per row.
func (m *Model) postNormRows(v, weight []float32, rows int) error {
	if !m.W.Config.PostNorms {
		return nil
	}
	if len(weight) == 0 {
		// Unreachable from a loaded model: weights.go appends both post-norm tensors to the
		// required list when PostNorms is set, so a file without them is refused before a
		// Model exists. Kept as the local statement of that invariant -- the check above reads
		// a config flag, and the flag alone does not prove the tensor was loaded.
		return fmt.Errorf("llama: post-norm weight is missing on a model that normalizes sub-layer outputs")
	}
	h := m.W.Config.Hidden
	// Checked rather than assumed: a short buffer here is a shape bug somewhere upstream, and a
	// slice-bounds panic inside a forward pass names neither the layer nor the tensor.
	if len(v) < rows*h {
		return fmt.Errorf("llama: post-norm received %d values for %d rows of %d",
			len(v), rows, h)
	}
	for r := range rows {
		row := v[r*h : (r+1)*h]
		if err := kernel.RMSNorm(row, row, weight, m.W.Config.RMSNormEps); err != nil {
			return err
		}
	}
	return nil
}

// feedForward runs one block's gated feed-forward network.
func (m *Model) feedForward(l int) error {
	cfg := m.W.Config
	if cfg.Experts > 0 {
		return m.feedForwardMoE(l)
	}
	layer := &m.W.Layers[l]

	if err := kernel.RMSNorm(m.xn, m.x, layer.ffnNorm, cfg.RMSNormEps); err != nil {
		return err
	}
	// Llama's FFN is gated: up(x) * silu(gate(x)), then down(). Gate and up share x, so they
	// take one fused dispatch when both are encoded.
	if err := m.matVecGateUp(m.gate, m.up, m.xn, layer); err != nil {
		return err
	}
	m.W.Config.activateGate(m.gate)
	if err := kernel.MulInPlace(m.up, m.gate); err != nil {
		return err
	}
	// wDown is [ffn, hidden], so the output width is hidden.
	if err := m.matVec(m.attnOut, layer.wDown, layer.qDown, m.up, cfg.Hidden, cfg.FFN); err != nil {
		return err
	}
	if err := m.postNorm(m.attnOut, layer.ffnPostNorm); err != nil {
		return err
	}
	return kernel.AddInPlace(m.x, m.attnOut)
}

// finish normalizes the residual stream and projects it onto the vocabulary.
func (m *Model) finish() error {
	cfg := m.W.Config
	if err := kernel.RMSNorm(m.xn, m.x, m.W.OutputNorm, cfg.RMSNormEps); err != nil {
		return err
	}
	if err := m.matVec(m.logits, m.outputWeight(), m.outputQuant(), m.xn, cfg.VocabSize, cfg.Hidden); err != nil {
		return err
	}
	m.capLogits(m.logits)
	return nil
}

// feedForwardMoE runs one mixture-of-experts block.
//
// The block is a dense gated FFN per expert plus a router that decides which experts a
// token uses:
//
//	logits = router @ xn                    [experts]
//	top    = the ExpertUsed highest logits
//	weight = softmax over exactly those top logits
//	out    = sum over top of weight * expert(xn)
//
// Renormalising over the selected experts is what makes the weights sum to one:
// a softmax over every expert and then renormalising the kept ones gives the same
// result, because the discarded terms cancel, and computing it the direct way avoids
// exponentiating experts whose values are thrown away.
//
// Routing is per token and per layer, so there is no stable expert choice for a
// prompt: which experts run depends on the hidden state at that position.
func (m *Model) feedForwardMoE(l int) error {
	cfg := m.W.Config
	layer := &m.W.Layers[l]

	if err := kernel.RMSNorm(m.xn, m.x, layer.ffnNorm, cfg.RMSNormEps); err != nil {
		return err
	}

	// Score every expert. The router is small -- one row per expert -- so this is
	// cheap next to the experts it selects between.
	if err := m.matVec(m.routerLogits, layer.router, layer.qRouter, m.xn, cfg.Experts, cfg.Hidden); err != nil {
		return err
	}
	selected, weights := selectExperts(m.routerLogits, cfg.ExpertUsed)

	// Accumulate the chosen experts' outputs. clear rather than overwrite, because
	// each expert adds in.
	clear(m.expertOut)
	for i, e := range selected {
		if err := m.matVec(m.gate, expertSlice(layer.expertGate, e), quantExpert(layer.qExpertGate, e), m.xn, cfg.FFN, cfg.Hidden); err != nil {
			return err
		}
		if err := m.matVec(m.up, expertSlice(layer.expertUp, e), quantExpert(layer.qExpertUp, e), m.xn, cfg.FFN, cfg.Hidden); err != nil {
			return err
		}
		m.W.Config.activateGate(m.gate)
		if err := kernel.MulInPlace(m.up, m.gate); err != nil {
			return err
		}
		// Reuse attnOut as this expert's hidden-width output, then scale it by the
		// routing weight and add it to the running sum.
		if err := m.matVec(m.attnOut, expertSlice(layer.expertDown, e), quantExpert(layer.qExpertDown, e), m.up, cfg.Hidden, cfg.FFN); err != nil {
			return err
		}
		for j := range m.attnOut {
			m.expertOut[j] += weights[i] * m.attnOut[j]
		}
	}
	return kernel.AddInPlace(m.x, m.expertOut)
}

// selectExperts picks the top-k logits and turns them into softmax weights.
//
// The returned experts are in descending score order, which makes the choice
// deterministic: two experts that tie are separated by their id, so a model with equal
// router scores for two experts always runs the lower one first instead of picking
// whichever the scan happened to visit.
func selectExperts(logits []float32, k int) (selected []int, weights []float32) {
	if k <= 0 || len(logits) == 0 {
		return nil, nil
	}
	if k > len(logits) {
		k = len(logits)
	}
	selected = make([]int, 0, k)
	chosen := make([]bool, len(logits))
	for range k {
		best := -1
		for i, v := range logits {
			if chosen[i] {
				continue
			}
			// Strict greater-than keeps the earlier (lower-id) expert on a tie.
			if best < 0 || v > logits[best] {
				best = i
			}
		}
		chosen[best] = true
		selected = append(selected, best)
	}

	// Softmax over the selected logits only, subtracting the maximum first so a large
	// logit does not overflow the exponential.
	weights = make([]float32, len(selected))
	peak := logits[selected[0]]
	for _, e := range selected {
		peak = max(peak, logits[e])
	}
	var sum float32
	for i, e := range selected {
		w := exp32(logits[e] - peak)
		weights[i] = w
		sum += w
	}
	if sum > 0 {
		for i := range weights {
			weights[i] /= sum
		}
	}
	return selected, weights
}

// exp32 is float32 exp.
func exp32(x float32) float32 { return float32(math.Exp(float64(x))) }
