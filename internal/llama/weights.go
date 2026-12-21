package llama

import (
	"fmt"
	"maps"
	"math"
	"slices"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/kernel"
	"github.com/pplmx/orbix/internal/qmat"
	"github.com/pplmx/orbix/internal/quant"
)

// layer is the weight set of one transformer block.
//
// Weights are stored dequantized, in ggml's row-major layout: a projection is a
// slice of out rows, each holding in contiguous weights. That is the orientation
// the kernels expect, so the forward pass never transposes anything.
type layer struct {
	attnNorm []float32 // [hidden]
	// attnPostNorm and ffnPostNorm are [hidden], and nil on architectures that add sub-layer
	// outputs to the residual without normalizing them first.
	attnPostNorm []float32
	ffnPostNorm  []float32
	wq           []float32 // [hidden, heads*headDim]
	wk           []float32 // [hidden, kvHeads*headDim]
	wv           []float32 // [hidden, kvHeads*headDim]
	wo           []float32 // [heads*headDim, hidden]

	// qBias, kBias, and vBias are added to the projections before attention. They
	// are nil for architectures that do not use them (Llama) and present for those
	// that do (Qwen2). Keeping them separate from the weights rather than folding
	// them into the matrices is what makes a nil check the only branch the forward
	// pass needs.
	qBias []float32 // [heads*headDim]
	kBias []float32 // [kvHeads*headDim]
	vBias []float32 // [kvHeads*headDim]

	ffnNorm []float32 // [hidden]
	// qNorm and kNorm are [head dim]: one vector per layer, applied to every head's query and
	// key before the rotation. Nil on architectures that do not normalise them, which is why
	// the forward pass branches on Config.QKNorm rather than on these being present.
	qNorm []float32
	kNorm []float32
	wGate []float32 // [hidden, ffn]
	wUp   []float32 // [hidden, ffn]
	wDown []float32 // [ffn, hidden]

	// MoE fields. Those experts are nil for a dense layer, which is what the forward
	// pass branches on: the presence of a router is the difference between running one
	// FFN and selecting several.
	//
	// The expert tensors are stored per expert rather than as one block, so the forward
	// pass hands matmul a contiguous matrix instead of a slice with an expert stride to
	// explain. Splitting them costs one pass over the weights at load and saves an
	// offset calculation in the inner loop of every token.
	router []float32 // [hidden, experts]

	// expertGate, expertUp, and expertDown are indexed by expert id. Each entry is one
	// expert's slice of the corresponding stacked tensor.
	expertGate [][]float32 // [hidden, ffn] each
	expertUp   [][]float32 // [hidden, ffn] each
	expertDown [][]float32 // [ffn, hidden] each

	// The encoded forms of the matrix fields above. Each is non-nil only when LoadWeights kept
	// that tensor quantized, and the float32 field of the same name is then nil; the forward
	// pass picks whichever one the tensor has, so a model can mix the two. A tensor is widened
	// rather than kept when it is not Q4_0/Q8_0, when it is not a 2-D matrix, or when its row
	// does not end on a block boundary.
	//
	// A 3-D Q4_0/Q8_0 expert stack is split into one encoded matrix per expert when every
	// expert's rows are block-aligned; the widened slice fields above then stay nil. A stack
	// whose geometry does not divide cleanly is widened and the per-expert encoded fields stay
	// nil, so quantExpert and expertSlice each read whichever form the loader kept.
	qwq, qwk, qwv, qwo *qmat.Matrix
	qGate, qUp, qDown  *qmat.Matrix
	qRouter            *qmat.Matrix
	qExpertGate        []*qmat.Matrix
	qExpertUp          []*qmat.Matrix
	qExpertDown        []*qmat.Matrix

	// fastQKV and fastGateUp are the cuBLAS fast path's concatenated device matrices. When
	// non-nil, one GEMV serves the whole group; the component q matrices above are then not in
	// the individual fast upload, though they remain in the exact row-dot dispatch.
	fastQKV    *qmat.FastGroup
	fastGateUp *qmat.FastGroup
}

// Weights is a fully loaded Llama model.
type Weights struct {
	Config Config

	// TokenEmbedding is [hidden, vocab]: one embedding per token.
	TokenEmbedding []float32

	// OutputNorm is [hidden].
	OutputNorm []float32

	// Output is [hidden, vocab]. It is nil when the model ties embeddings, in
	// which case TokenEmbedding serves as the output projection.
	Output []float32

	Layers []layer

	// quantTokenEmbedding and quantOutput are the encoded forms of the two matrices above,
	// set only when LoadWeights kept them quantized (TokenEmbedding and Output are then nil).
	quantTokenEmbedding *qmat.Matrix
	quantOutput         *qmat.Matrix
	// quantizedTensors counts the matrices kept encoded, so Quantized can answer without
	// walking every layer.
	quantizedTensors int
}

// LoadWeights reads every tensor the forward pass needs, widening each one to float32.
//
// This is the reference representation: every matrix arrives already dequantized, so a kernel
// only ever sees ordinary floats. That costs the model's float32 size in memory -- 4 bytes per
// weight instead of the quantized size -- which is the wrong trade for serving a checkpoint
// whose weights are mostly Q4_0. NewWithOptions with Options.QuantizedWeights keeps those
// tensors encoded instead and fuses the decode into the multiply, producing identical bits
// (internal/qmat's tests compare patterns rather than a tolerance).
func LoadWeights(path string) (*Weights, error) {
	return loadWeights(path, false)
}

// loadedTensor is one tensor in the form the loader kept it: widened float32, or encoded blocks
// with a qmat.Matrix view over them. An expert stack kept encoded has one matrix per expert in
// qExperts and no widened slice; exactly one representation is populated.
type loadedTensor struct {
	f32 []float32
	q   *qmat.Matrix
	// qExperts is one encoded matrix per expert when a 3-D expert stack was kept encoded. The
	// stack's first dimension is the contiguous input width, the second the output rows and the
	// third the expert count, so the per-expert slices are contiguous block-aligned runs.
	qExperts []*qmat.Matrix
}

// loadWeights is LoadWeights with the representation choice made by the caller.
//
// The two paths share the tensor list, the rope frequencies and the finite-value check; they
// differ only in what a tensor becomes as it is read. The quantized path keeps Q4_0/Q8_0 bytes
// for a 2-D matrix whose rows end on a block boundary, splits a 3-D expert stack of the same
// formats into one encoded matrix per expert, and widens everything else -- F32 norm vectors and
// formats the fused path does not keep -- so one model can legitimately hold both forms.
func loadWeights(path string, quantized bool) (*Weights, error) {
	l, err := quant.OpenLoader(path)
	if err != nil {
		return nil, err
	}
	defer func() {
		// The loader is only needed during this call; its tensors are copied
		// into plain slices by the time LoadWeights returns.
		_ = l.Close()
	}()

	cfg, err := LoadConfig(l.File())
	if err != nil {
		return nil, err
	}

	if err := loadRopeFreqs(l, &cfg); err != nil {
		return nil, err
	}

	names := tensorNames(cfg)

	tensors, err := loadTensors(l, names, quantized)
	if err != nil {
		return nil, err
	}
	// A single non-finite weight does not stay local: it flows through the layer norms into
	// every logit, and the model then answers with whatever token 0 is -- tens of thousands of
	// perfectly valid ids that happen to spell nothing. The run exits 0, so nothing downstream
	// reports a problem, and the user concludes the model is bad rather than the file.
	//
	// Checking here costs one pass over the weights that were just decoded, against a load
	// that already read and dequantized them, and it turns that failure into a message that
	// names the tensor.
	if err := checkFiniteTensors(tensors); err != nil {
		return nil, err
	}

	w := buildWeights(cfg, tensors)
	w.quantizedTensors = w.countQuantized()
	return w, nil
}

// loadTensors reads the model's tensors in the requested representation.
//
// The widening path is the original one: every tensor is decoded by the loader's worker pool.
// The quantized path asks every worker to make the keep-or-widen decision as the tensor
// arrives, because that decision is what bounds memory -- a tensor kept encoded costs its file
// bytes, a widened one replaces them -- and converting after the whole file was read would hold
// both representations at once for a model with many tensors that cannot be kept.
func loadTensors(l *quant.Loader, names []string, quantized bool) (map[string]loadedTensor, error) {
	if !quantized {
		widened, err := l.Preload(names, 4)
		if err != nil {
			return nil, err
		}
		out := make(map[string]loadedTensor, len(widened))
		for name, values := range widened {
			out[name] = loadedTensor{f32: values}
		}
		return out, nil
	}
	return quant.PreloadEach(l, names, 4, materialize)
}

// materialize keeps a tensor's encoded bytes when the fused path can multiply them, and widens
// it otherwise.
//
// The decision is deliberately conservative. Q4_0 and Q8_0 are the formats whose bytes dominate
// real checkpoints; every other format goes through quant.Decode exactly as it did before, so a
// Q4_K or F16 file still loads and only goes without the memory saving. A 3-D stack is kept
// encoded only when each expert's slice is a whole number of blocks and the stacked byte length
// divides evenly by the expert count; otherwise it is widened as before. A row that is not a
// whole number of blocks is widened because a fused row decode would have to share a block with
// the row above it.
func materialize(name string, raw quant.RawTensor) (loadedTensor, error) {
	ti := raw.Info
	if enc, ok := keptEncodedShape(ti); ok {
		if enc.experts == 0 {
			m, err := qmat.New(enc.rows, enc.cols, ti.Type, raw.Bytes)
			if err != nil {
				return loadedTensor{}, fmt.Errorf("llama: weight %q: %w", name, err)
			}
			return loadedTensor{q: m}, nil
		}
		if mats, err := splitEncodedExperts(enc.rows, enc.cols, enc.experts, ti.Type, raw.Bytes); err == nil {
			return loadedTensor{qExperts: mats}, nil
		}
	}
	if !quant.Supported(ti.Type) {
		// TensorRaw can hand back the bytes of any layout whose encoded size is known, which
		// includes formats this build cannot expand. Naming both the tensor and the type is
		// what turns that into an error a reader can act on.
		return loadedTensor{}, fmt.Errorf("llama: weight %q has unsupported type %s: this build "+
			"cannot decode it", name, ti.Type)
	}
	n := ti.N()
	if n <= 0 {
		return loadedTensor{}, fmt.Errorf("llama: weight %q has invalid element count %d", name, n)
	}
	values := make([]float32, n)
	if err := quant.Decode(ti.Type, raw.Bytes, values); err != nil {
		return loadedTensor{}, fmt.Errorf("llama: weight %q: %w", name, err)
	}
	return loadedTensor{f32: values}, nil
}

// encodedShape is the shape the quantized loader keeps for one tensor: experts is zero for a
// 2-D matrix and the stack height for a 3-D expert stack.
type encodedShape struct {
	experts, rows, cols int
}

// keptEncodedShape reports the shape materialize keeps encoded for ti, or ok=false when it
// widens the tensor.
func keptEncodedShape(ti gguf.TensorInfo) (encodedShape, bool) {
	if !quantizedTensor(ti.Type) {
		return encodedShape{}, false
	}
	codec, ok := quant.BlockCodecFor(ti.Type)
	if !ok {
		return encodedShape{}, false
	}
	if rows, cols, ok := matrixDims(ti); ok && cols%codec.Block == 0 {
		return encodedShape{rows: rows, cols: cols}, true
	}
	if experts, rows, cols, ok := stackDims(ti); ok && cols%codec.Block == 0 {
		return encodedShape{experts: experts, rows: rows, cols: cols}, true
	}
	return encodedShape{}, false
}

// quantizedTensor reports whether the fused path keeps t encoded.
//
// The fused loop itself is generic over block layouts -- qmat asks quant for the codec -- so
// adding a format here is the whole change, not a second multiply. The K-quants are left out
// until a fixture decodes one: their 256-weight blocks and packed sub-block scales are exactly
// what a synthetic test exists for, and a format kept without that comparison would be the one
// path nothing checks against the widened form.
func quantizedTensor(t gguf.QuantType) bool {
	switch t {
	case gguf.Q4_0, gguf.Q8_0:
		return true
	}
	return false
}

// matrixDims reads a 2-D tensor's rows and columns, in ggml order.
//
// The dimensions come from the file and are uint64. A value that does not fit in an int cannot
// describe a matrix this process could allocate, so it is reported as not-a-matrix and widened;
// the loader's own size check then produces the out-of-range error.
func matrixDims(ti gguf.TensorInfo) (rows, cols int, ok bool) {
	if len(ti.Dims) != 2 {
		return 0, 0, false
	}
	cols64, rows64 := ti.Dims[0], ti.Dims[1]
	if cols64 > math.MaxInt || rows64 > math.MaxInt {
		return 0, 0, false
	}
	return int(rows64), int(cols64), true
}

// stackDims reads a 3-D expert stack's shape: the expert count and each expert's matrix dims.
// GGUF lists dimensions fastest-first, so dims[0] is the contiguous input width, dims[1] the
// output rows and dims[2] the expert count.
func stackDims(ti gguf.TensorInfo) (experts, rows, cols int, ok bool) {
	if len(ti.Dims) != 3 {
		return 0, 0, 0, false
	}
	cols64, rows64, experts64 := ti.Dims[0], ti.Dims[1], ti.Dims[2]
	if cols64 > math.MaxInt || rows64 > math.MaxInt || experts64 > math.MaxInt {
		return 0, 0, 0, false
	}
	if cols64 == 0 || rows64 == 0 || experts64 == 0 {
		return 0, 0, 0, false
	}
	return int(experts64), int(rows64), int(cols64), true
}

// splitEncodedExperts slices a 3-D Q4_0/Q8_0 expert stack into one encoded matrix per expert.
//
// The stacked tensor is expert-major: each expert occupies a contiguous run of rows*cols weights
// encoded as whole blocks. A stack whose byte length does not divide exactly by the expert count,
// or whose per-expert run exceeds what an int can index, returns an error so the caller widens it
// instead of keeping a misaligned split.
func splitEncodedExperts(rows, cols, experts int, format gguf.QuantType, raw []byte) ([]*qmat.Matrix, error) {
	codec, ok := quant.BlockCodecFor(format)
	if !ok || codec.Block <= 0 || codec.Bytes <= 0 || cols%codec.Block != 0 {
		return nil, fmt.Errorf("llama: expert stack of %s must have block-aligned columns", format)
	}
	rowBytes := int64(cols) / int64(codec.Block) * int64(codec.Bytes)
	expertBytes := int64(rows) * rowBytes
	if rowBytes <= 0 || expertBytes <= 0 || expertBytes > int64(math.MaxInt) {
		return nil, fmt.Errorf("llama: expert stack geometry %dx%dx%d is out of range", experts, rows, cols)
	}
	total := int64(len(raw))
	if total <= 0 || total%expertBytes != 0 || total/expertBytes != int64(experts) {
		return nil, fmt.Errorf("llama: expert stack has %d bytes, want %d experts of %d",
			total, experts, expertBytes)
	}
	per := int(expertBytes)
	out := make([]*qmat.Matrix, experts)
	for e := range experts {
		m, err := qmat.New(rows, cols, format, raw[e*per:(e+1)*per])
		if err != nil {
			return nil, fmt.Errorf("llama: expert %d: %w", e, err)
		}
		out[e] = m
	}
	return out, nil
}

// buildWeights assembles the model from loaded tensors.
//
// Every name came from tensorNames and the loader refuses a missing one, so the zero-value
// lookups below are the shape's absent tensors (a tied output projection, a layer norm a given
// architecture does not have) rather than a tensor the load forgot.
func buildWeights(cfg Config, tensors map[string]loadedTensor) *Weights {
	w := &Weights{
		Config:              cfg,
		TokenEmbedding:      tensors["token_embd.weight"].f32,
		quantTokenEmbedding: tensors["token_embd.weight"].q,
		OutputNorm:          tensors["output_norm.weight"].f32,
		Output:              tensors["output.weight"].f32, // nil when tied
		quantOutput:         tensors["output.weight"].q,
		Layers:              make([]layer, cfg.Layers),
	}
	for i := range cfg.Layers {
		p := fmt.Sprintf("blk.%d.", i)
		t := func(suffix string) loadedTensor { return tensors[p+suffix] }
		l := layer{
			attnNorm:     t("attn_norm.weight").f32,
			wq:           t("attn_q.weight").f32,
			qwq:          t("attn_q.weight").q,
			wk:           t("attn_k.weight").f32,
			qwk:          t("attn_k.weight").q,
			wv:           t("attn_v.weight").f32,
			qwv:          t("attn_v.weight").q,
			wo:           t("attn_output.weight").f32,
			qwo:          t("attn_output.weight").q,
			ffnNorm:      t("ffn_norm.weight").f32,
			qNorm:        t("attn_q_norm.weight").f32,
			kNorm:        t("attn_k_norm.weight").f32,
			attnPostNorm: t("post_attention_norm.weight").f32,
			ffnPostNorm:  t("post_ffw_norm.weight").f32,
			qBias:        t("attn_q.bias").f32,
			kBias:        t("attn_k.bias").f32,
			vBias:        t("attn_v.bias").f32,
		}
		if cfg.Experts > 0 {
			l.router = t("ffn_gate_inp.weight").f32
			l.qRouter = t("ffn_gate_inp.weight").q
			gateStack, upStack, downStack := t("ffn_gate_exps.weight"), t("ffn_up_exps.weight"), t("ffn_down_exps.weight")
			l.qExpertGate, l.qExpertUp, l.qExpertDown = gateStack.qExperts, upStack.qExperts, downStack.qExperts
			l.expertGate = splitExperts(gateStack.f32, cfg.Experts)
			l.expertUp = splitExperts(upStack.f32, cfg.Experts)
			l.expertDown = splitExperts(downStack.f32, cfg.Experts)
		} else {
			l.wGate = t("ffn_gate.weight").f32
			l.qGate = t("ffn_gate.weight").q
			l.wUp = t("ffn_up.weight").f32
			l.qUp = t("ffn_up.weight").q
			l.wDown = t("ffn_down.weight").f32
			l.qDown = t("ffn_down.weight").q
		}
		w.Layers[i] = l
	}
	return w
}

// checkFinite reports the first tensor holding a NaN or an infinity.
//
// Names are sorted so the message is the same on every run rather than depending on map order,
// which matters because a user comparing two load attempts would otherwise see a different
// tensor named each time -- the difference between "this file is corrupt" and "these files are
// corrupt in different places".
// embedInto copies one token's embedding row into dst, applying the architecture's input scale.
//
// The scale is applied here rather than folded into the matrix because the same matrix is
// usually the tied output projection, and that has to see the unscaled weights. For every
// architecture but Gemma the factor is 1 and the multiply is the copy.
func embedInto(dst, row []float32, scale float32) {
	if scale == 1 {
		copy(dst, row)
		return
	}
	for i, v := range row {
		dst[i] = v * scale
	}
}

// embedRow copies one token's embedding into dst, checking the bounds first.
//
// The three forward paths -- single token, batched prefill, batched decode -- each had their own
// copy of this check, and their own comment apologising for it: "this is the third copy of the
// check and it was missed when the first two were corrected". The comment was right about the
// cause and the copies were right about the rule; what was missing is that the rule has one
// home.
//
// The bound is on the token rather than on the computed offset, and that is the whole point. A
// check written as `off+Hidden > len(embedding)` cannot see a negative token: off becomes
// negative, off+Hidden stays below the slice length, and the copy that follows panics on a slice
// expression starting below zero. Computing the offset only after the token is known to be in
// range also keeps it from overflowing on a 32-bit int.
func (m *Model) embedRow(dst []float32, token int) error {
	cfg := m.W.Config
	if token < 0 || token >= cfg.VocabSize {
		return fmt.Errorf("llama: token %d outside vocabulary of %d", token, cfg.VocabSize)
	}
	if q := m.W.quantTokenEmbedding; q != nil {
		// The row is decoded straight into dst, then scaled the way embedInto scales a widened
		// row: one multiply per element, in the same order, so the result is bit-identical.
		if err := q.Row(dst, token); err != nil {
			return fmt.Errorf("llama: token %d embedding: %w", token, err)
		}
		if cfg.EmbedScale != 1 {
			for i := range cfg.Hidden {
				dst[i] *= cfg.EmbedScale
			}
		}
		return nil
	}
	off := token * cfg.Hidden
	if off+cfg.Hidden > len(m.W.TokenEmbedding) {
		return fmt.Errorf("llama: token %d embedding outside %d values", token, len(m.W.TokenEmbedding))
	}
	embedInto(dst, m.W.TokenEmbedding[off:off+cfg.Hidden], cfg.EmbedScale)
	return nil
}

func checkFinite(tensors map[string][]float32) error {
	for _, name := range slices.Sorted(maps.Keys(tensors)) {
		values := tensors[name]
		for i, v := range values {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nonFinite(name, int64(i), v, int64(len(values)))
			}
		}
	}
	return nil
}

// checkFiniteTensors is checkFinite over either representation.
//
// A quantized tensor is decoded a block at a time into a scratch buffer to be checked, which is
// the load-time price of the fused path: the same decode work the widening path did once, but
// without keeping the result. Names are sorted here for the same reason they are in checkFinite
// -- a user comparing two load attempts should see the same tensor named each time.
func checkFiniteTensors(tensors map[string]loadedTensor) error {
	for _, name := range slices.Sorted(maps.Keys(tensors)) {
		t := tensors[name]
		if t.q != nil {
			if index, value, ok := t.q.FirstNonFinite(); ok {
				return nonFinite(name, index, value, t.q.Elems())
			}
			continue
		}
		if len(t.qExperts) > 0 {
			var total int64
			for _, q := range t.qExperts {
				total += q.Elems()
			}
			base := int64(0)
			for _, q := range t.qExperts {
				if index, value, ok := q.FirstNonFinite(); ok {
					return nonFinite(name, base+index, value, total)
				}
				base += q.Elems()
			}
			continue
		}
		for i, v := range t.f32 {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nonFinite(name, int64(i), v, int64(len(t.f32)))
			}
		}
	}
	return nil
}

// nonFinite is the message both checks produce. It is one function so the two representations
// cannot drift into different reports of the same corrupt file.
func nonFinite(name string, index int64, value float32, total int64) error {
	return fmt.Errorf("llama: weight %q has a non-finite value %v at index %d of %d;"+
		" the file is corrupt or truncated", name, value, index, total)
}

// splitExperts cuts a stacked expert tensor into one contiguous slice per expert.
//
// GGUF lists dimensions fastest-first and stores the outermost one as a contiguous
// run, so a [in, out, experts] tensor is experts blocks of in*out floats. Splitting
// costs one pass at load time and leaves the forward pass with plain matrices: the
// alternative is an expert stride threaded through every matmul call.
func splitExperts(stacked []float32, experts int) [][]float32 {
	if experts <= 0 || len(stacked) == 0 {
		return nil
	}
	per := len(stacked) / experts
	if per*experts != len(stacked) {
		// A stacked tensor whose element count is not divisible by the expert count
		// means the metadata and the weights disagree; validate catches this at load.
		return nil
	}
	out := make([][]float32, experts)
	for e := range experts {
		out[e] = stacked[e*per : (e+1)*per]
	}
	return out
}

// Params returns the number of weights the model holds.
//
// The expert tensors count too. A mixture-of-experts layer replaces the three dense matrices with
// one router and a stack of per-expert ones, so summing only wGate/wUp/wDown reports a few percent
// of the true figure for a model whose entire size is in the experts -- and this number is printed
// by `orbix run --stats` and `orbix bench`, which makes it a claim about the model rather than an
// internal counter.
func (w *Weights) Params() int64 {
	n := paramsOf(w.TokenEmbedding, w.quantTokenEmbedding) + int64(len(w.OutputNorm)) +
		paramsOf(w.Output, w.quantOutput)
	for _, l := range w.Layers {
		n += int64(len(l.attnNorm)) + paramsOf(l.wq, l.qwq) + paramsOf(l.wk, l.qwk) +
			paramsOf(l.wv, l.qwv) + paramsOf(l.wo, l.qwo)
		n += int64(len(l.qBias) + len(l.kBias) + len(l.vBias))
		n += int64(len(l.ffnNorm)) + paramsOf(l.wGate, l.qGate) + paramsOf(l.wUp, l.qUp) +
			paramsOf(l.wDown, l.qDown)
		n += paramsOf(l.router, l.qRouter)
		n += expertParams(l.expertGate, l.qExpertGate)
		n += expertParams(l.expertUp, l.qExpertUp)
		n += expertParams(l.expertDown, l.qExpertDown)
	}
	return n
}

// expertParams counts a stacked expert tensor from whichever representation the loader kept:
// widened slices or one encoded matrix per expert. Exactly one form is populated, so summing
// both never double-counts.
func expertParams(f [][]float32, q []*qmat.Matrix) int64 {
	n := int64(0)
	for _, e := range f {
		n += int64(len(e))
	}
	for _, m := range q {
		if m != nil {
			n += m.Elems()
		}
	}
	return n
}

// ResidentBytes is the memory the loaded weights occupy: four bytes per widened float32 and
// the encoded byte count for a matrix kept in its block form.
//
// It is the figure a deployment plans around, and it differs from Params()*4 exactly when
// QuantizedWeights kept something encoded. The banner used to print Params()*4 unconditionally,
// which over-reported a quantized load by the widening ratio of every matrix it kept (5.97x on
// Qwen2.5-0.5B Q4_0): the operator saw 2.3 GiB next to a process whose RSS was 0.53 GiB.
func (w *Weights) ResidentBytes() int64 {
	n := w.Params() * 4
	saved := func(q *qmat.Matrix) {
		if q != nil {
			n -= q.Elems()*4 - int64(q.Bytes())
		}
	}
	saved(w.quantTokenEmbedding)
	saved(w.quantOutput)
	for i := range w.Layers {
		l := &w.Layers[i]
		saved(l.qwq)
		saved(l.qwk)
		saved(l.qwv)
		saved(l.qwo)
		saved(l.qGate)
		saved(l.qUp)
		saved(l.qDown)
		saved(l.qRouter)
		for _, q := range l.qExpertGate {
			saved(q)
		}
		for _, q := range l.qExpertUp {
			saved(q)
		}
		for _, q := range l.qExpertDown {
			saved(q)
		}
	}
	return n
}

// paramsOf counts one tensor's weights from whichever form the loader kept it in.
//
// The float32 path still counts len, so Params remains a reading of the slices the model holds;
// the encoded form is asked for its element count because the raw bytes do not divide by four.
func paramsOf(f []float32, q *qmat.Matrix) int64 {
	if q != nil {
		return q.Elems()
	}
	return int64(len(f))
}

// Quantized reports whether the model keeps at least one matrix encoded.
//
// A caller that asked for Options.QuantizedWeights can use this to tell "the option took" from
// "the checkpoint had nothing this build keeps encoded": an all-F32 or Q4_K file loads through
// the same widening path with the option set.
func (w *Weights) Quantized() bool { return w.quantizedTensors > 0 }

// countQuantized counts the matrices kept encoded, once, at load.
func (w *Weights) countQuantized() int {
	n := 0
	for _, q := range []*qmat.Matrix{w.quantTokenEmbedding, w.quantOutput} {
		if q != nil {
			n++
		}
	}
	for i := range w.Layers {
		l := &w.Layers[i]
		for _, q := range []*qmat.Matrix{
			l.qwq, l.qwk, l.qwv, l.qwo, l.qGate, l.qUp, l.qDown, l.qRouter,
		} {
			if q != nil {
				n++
			}
		}
		for _, qs := range [][]*qmat.Matrix{l.qExpertGate, l.qExpertUp, l.qExpertDown} {
			for _, q := range qs {
				if q != nil {
					n++
				}
			}
		}
	}
	return n
}

// outputWeight returns the matrix the logits are projected through.
//
// A tied model reuses the embedding matrix, which has the same shape as an output projection:
// [hidden, vocab]. Three forward paths had this choice written out, and a fourth that forgot it
// would silently project through a nil slice or skip a real matrix.
func (m *Model) outputWeight() []float32 {
	if m.W.Output != nil {
		return m.W.Output
	}
	return m.W.TokenEmbedding
}

// outputQuant returns the encoded form of the matrix outputWeight selects, or nil when that
// matrix was widened.
//
// The selection is by the config's tied flag rather than by Output being nil, because an untied
// model whose output tensor stayed encoded has a nil Output too. Getting that wrong would project
// the logits through the embedding matrix, which has the same shape and would only show up as
// different text.
func (m *Model) outputQuant() *qmat.Matrix {
	if !m.W.Config.TiedEmbeddings {
		return m.W.quantOutput
	}
	return m.W.quantTokenEmbedding
}

// matVec computes dst = w @ v, through the encoded form when q is set.
//
// This is the one place the forward pass chooses a representation per tensor, which is what lets
// one model mix them: a Q4_0 projection, a widened F32 norm vector and an encoded or widened
// expert stack all live in the same layer. The two arms return the same bits -- internal/qmat
// decodes a block to the values quant.Decode would produce and accumulates in the kernel's order.
func (m *Model) matVec(dst, w []float32, q *qmat.Matrix, v []float32, n, k int) error {
	if q != nil {
		if handled, err := m.epFastMatVec(q, dst, v, n, k); handled || err != nil {
			return err
		}
		if m.gpuFastHas(q) {
			handled, err := m.gpu.FastMatVec(q, dst, v, n, k)
			if handled || err != nil {
				return err
			}
		}
		if m.gpuHas(q) {
			handled, err := m.gpu.MatVec(q, dst, v, n, k)
			if handled || err != nil {
				return err
			}
		}
		return q.MatVec(m.run, dst, v, n, k)
	}
	return m.run.MatVec(dst, w, v, n, k)
}

// matVecQKV projects x into the query, key and value buffers.
//
// When all three tensors are encoded, one qmat dispatch covers the three matrices: they share x,
// and a decode step was paying a dispatch-and-join barrier for each. A mixed layer -- one tensor
// widened because the file stored it as F32, or one format this build does not fuse -- falls back
// to the per-tensor calls, which is the only route that handles a widened weight anyway. The
// fused dispatch is bit-identical to those calls, so the choice is invisible in the output.
func (m *Model) matVecQKV(dstQ, dstK, dstV, x []float32, layer *layer) error {
	cfg := m.W.Config
	qdim, kvdim := cfg.Heads*cfg.HeadDim, cfg.kvDim()
	if layer.qwq != nil && layer.qwk != nil && layer.qwv != nil {
		targets := [3]qmat.MatVecTarget{
			{Dst: dstQ[:qdim], Matrix: layer.qwq},
			{Dst: dstK[:kvdim], Matrix: layer.qwk},
			{Dst: dstV[:kvdim], Matrix: layer.qwv},
		}
		if m.gpuFast && layer.fastQKV != nil {
			handled, err := m.gpu.FastGroupMatVec(layer.fastQKV,
				[][]float32{dstQ[:qdim], dstK[:kvdim], dstV[:kvdim]}, x)
			if handled || err != nil {
				return err
			}
		}
		if m.gpuFast && m.gpuFastHas(layer.qwq) && m.gpuFastHas(layer.qwk) && m.gpuFastHas(layer.qwv) {
			handled, err := m.gpu.FastMatVecMany(x, targets[:])
			if handled || err != nil {
				return err
			}
		}
		if m.gpu != nil && m.gpuHas(layer.qwq) && m.gpuHas(layer.qwk) && m.gpuHas(layer.qwv) {
			handled, err := m.gpu.MatVecMany(x, targets[:])
			if handled || err != nil {
				return err
			}
		}
		return qmat.MatVecMany(m.run, x, targets[:])
	}
	if err := m.matVec(dstQ, layer.wq, layer.qwq, x, qdim, cfg.Hidden); err != nil {
		return err
	}
	if err := m.matVec(dstK, layer.wk, layer.qwk, x, kvdim, cfg.Hidden); err != nil {
		return err
	}
	return m.matVec(dstV, layer.wv, layer.qwv, x, kvdim, cfg.Hidden)
}

// matVecGateUp projects x into the feed-forward gate and up buffers, in one dispatch when both
// tensors are encoded. It is matVecQKV's pair-shaped counterpart and falls back the same way.
func (m *Model) matVecGateUp(dstGate, dstUp, x []float32, layer *layer) error {
	cfg := m.W.Config
	if layer.qGate != nil && layer.qUp != nil {
		targets := [2]qmat.MatVecTarget{
			{Dst: dstGate[:cfg.FFN], Matrix: layer.qGate},
			{Dst: dstUp[:cfg.FFN], Matrix: layer.qUp},
		}
		if m.gpuFast && layer.fastGateUp != nil {
			handled, err := m.gpu.FastGroupMatVec(layer.fastGateUp,
				[][]float32{dstGate[:cfg.FFN], dstUp[:cfg.FFN]}, x)
			if handled || err != nil {
				return err
			}
		}
		if m.gpuFast && m.gpuFastHas(layer.qGate) && m.gpuFastHas(layer.qUp) {
			handled, err := m.gpu.FastMatVecMany(x, targets[:])
			if handled || err != nil {
				return err
			}
		}
		if m.gpu != nil && m.gpuHas(layer.qGate) && m.gpuHas(layer.qUp) {
			handled, err := m.gpu.MatVecMany(x, targets[:])
			if handled || err != nil {
				return err
			}
		}
		return qmat.MatVecMany(m.run, x, targets[:])
	}
	if err := m.matVec(dstGate, layer.wGate, layer.qGate, x, cfg.FFN, cfg.Hidden); err != nil {
		return err
	}
	return m.matVec(dstUp, layer.wUp, layer.qUp, x, cfg.FFN, cfg.Hidden)
}

// matMulTransposed computes dst = a @ wᵀ for rows activation rows, through the encoded form when
// q is set. It is matVec's counterpart for the batched paths and exists for the same reason.
func (m *Model) matMulTransposed(dst, w []float32, q *qmat.Matrix, a []float32, rows, n, k int) error {
	if q != nil {
		if handled, err := m.epFastMatMul(dst, w, q, a, rows, n, k); handled || err != nil {
			return err
		}
		if rows == 1 && m.gpuFastHas(q) {
			handled, err := m.gpu.FastMatVec(q, dst, a, n, k)
			if handled || err != nil {
				return err
			}
		}
		if m.gpuHas(q) && rows == 1 {
			handled, err := m.gpu.MatMulTransposed(q, dst, a, rows, n, k)
			if handled || err != nil {
				return err
			}
		}
		return q.MatMulTransposed(m.run, dst, a, rows, n, k)
	}
	return m.run.MatMulTransposed(dst, a, w, rows, n, k)
}

// quantExpert returns expert e's encoded matrix, or nil when that expert's stack was widened.
//
// The loader keeps a Q4_0/Q8_0 expert stack encoded when each expert's slice is block-aligned,
// and widens it otherwise, so both arms are reachable on real files. Reading the slice
// defensively keeps a mixed model from indexing past the end.
func quantExpert(mats []*qmat.Matrix, e int) *qmat.Matrix {
	if e < 0 || e >= len(mats) {
		return nil
	}
	return mats[e]
}

// expertSlice returns expert e's widened slice, or nil when the stack is encoded. The forward
// paths index this alongside quantExpert, so both representations stay reachable in one model.
func expertSlice(slices [][]float32, e int) []float32 {
	if e < 0 || e >= len(slices) {
		return nil
	}
	return slices[e]
}

// capLogits applies the output softcap, if the architecture declares one.
//
// This is the single home for a step that exists in three paths -- Forward, Prefill and
// DecodeStep -- and was missed in one of them: docs/models.md records that Gemma 2's cap was
// added to the single-token and batched-decode projections but not the prefill's, so every
// reply's first token came from a different distribution than the rest. The defect was not the
// cap's arithmetic; it was that the arithmetic had three homes and one of them did not know.
//
// Taking the slice rather than reading a field is what makes one call serve all three: the
// prefill path has one row of logits, the decode path has n.
func (m *Model) capLogits(logits []float32) {
	kernel.Softcap(logits, m.W.Config.FinalSoftcap)
}

// tensorNames lists every tensor the weights need, in the order the loader reads them.
//
// The list is derived from the config rather than read from the file, which is what makes a
// missing tensor a named error instead of a nil dereference later: the loader is asked for
// exactly these, and any one it cannot find is reported with its name.
//
// The conditional groups are the model features, and each changes the tensor set rather than
// just a flag: PostNorms adds the two post-normalisation weights Gemma 2 uses, QKNorm adds the
// per-head query/key norms Qwen3 uses, Experts replaces one dense FFN with a router and three
// stacked expert tensors, and AttnBias adds the three projection biases Qwen2 uses. A model whose
// config sets one of these and whose file does not carry the tensors is corrupt, so the list is
// the contract between LoadConfig and the file.
func tensorNames(cfg Config) []string {
	names := []string{"token_embd.weight", "output_norm.weight"}
	if !cfg.TiedEmbeddings {
		names = append(names, "output.weight")
	}
	for i := range cfg.Layers {
		p := fmt.Sprintf("blk.%d.", i)
		names = append(names,
			p+"attn_norm.weight", p+"attn_q.weight", p+"attn_k.weight",
			p+"attn_v.weight", p+"attn_output.weight", p+"ffn_norm.weight",
		)
		if cfg.PostNorms {
			names = append(names, p+"post_attention_norm.weight", p+"post_ffw_norm.weight")
		}
		if cfg.QKNorm {
			names = append(names, p+"attn_q_norm.weight", p+"attn_k_norm.weight")
		}
		if cfg.Experts > 0 {
			names = append(names,
				p+"ffn_gate_inp.weight", p+"ffn_gate_exps.weight",
				p+"ffn_up_exps.weight", p+"ffn_down_exps.weight",
			)
		} else {
			names = append(names,
				p+"ffn_gate.weight", p+"ffn_up.weight", p+"ffn_down.weight",
			)
		}
		if cfg.AttnBias {
			names = append(names, p+"attn_q.bias", p+"attn_k.bias", p+"attn_v.bias")
		}
	}
	return names
}

// loadRopeFreqs reads the per-dimension frequency factors when the file carries them.
//
// They are a tensor rather than metadata, so LoadConfig cannot see them. A model without one
// keeps the field nil, which the rope treats as no scaling -- what every model before Llama 3.2
// relies on.
//
// Three checks guard the tensor, and the last is the one that reads as redundant and is not.
// A wrong length is an out-of-range read on every position, so the length is compared to
// RopeDim/2 before the slice is stored. A non-finite factor poisons the rotation, which the
// generic weight check would catch if this tensor went through that batch -- it does not, so the
// check is repeated here. A zero factor is finite, so that check passes it, and the rope divides
// theta by it: theta/0 is +Inf, math.Cos(+Inf) is NaN, and every position's cos and sin for that
// dimension pair are NaN from the first token on. Measured with freqs {1, 0}: cos[pos=1][1] is
// NaN.
func loadRopeFreqs(l *quant.Loader, cfg *Config) error {
	if _, ok := l.File().Tensor("rope_freqs.weight"); !ok {
		return nil
	}
	freqs, err := l.Tensor("rope_freqs.weight")
	if err != nil {
		return fmt.Errorf("llama: read rope_freqs: %w", err)
	}
	if want := cfg.RopeDim / 2; len(freqs) != want {
		return fmt.Errorf("llama: rope_freqs has %d values, want %d for rope dim %d",
			len(freqs), want, cfg.RopeDim)
	}
	if err := checkFinite(map[string][]float32{"rope_freqs.weight": freqs}); err != nil {
		return err
	}
	if i := slices.Index(freqs, 0); i >= 0 {
		return fmt.Errorf("llama: rope_freqs.weight has a zero at index %d of %d;"+
			" a zero factor divides the rotation angle by zero, so every position's"+
			" cos and sin become NaN -- the file is corrupt", i, len(freqs))
	}
	cfg.RopeFreqs = freqs
	return nil
}
