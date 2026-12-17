package qmat

import (
	"errors"
	"fmt"
	"os"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
)

// DeviceAttentionConfig describes the single-sequence device attention shape. It is independent
// of the projection fast state because the KV cache and attention kernels need the head layout.
type DeviceAttentionConfig struct {
	Layers    int
	Hidden    int
	VocabSize int
	Heads     int
	KVHeads   int
	HeadDim   int
	RopeDim   int
	FFN       int
	MaxPos    int
	Epsilon   float32
	// Final marks the stage that owns the final norm and lm_head. Non-final stages run only
	// their layer range and return the hidden row.
	Final bool
	// OutputNorm is the final RMSNorm weight; LMHead must already be uploaded with UploadFast.
	OutputNorm []float32
	LMHead     *Matrix
	// VocabStart and VocabCount describe this rank's contiguous vocabulary slice when
	// VocabShard is set. The final rank still returns the full VocabSize after the gather.
	VocabStart int
	VocabCount int
	// VocabShard makes every rank run the final norm and its local lm_head slice, then
	// all-gather the logits; Final still names the rank that downloads them.
	VocabShard bool
	// MaxSeqs is how many single-sequence KV slots the device cache owns.
	MaxSeqs int
	// Scale multiplies every q·k score, normally 1/sqrt(HeadDim).
	Scale float32
	NeoX  bool
}

// DeviceAttentionLayer is one layer's weights and biases for the device attention path. QKV must
// have been uploaded with UploadFastGroup and O with UploadFast; the biases are host copies and
// are uploaded by InitDeviceAttention.
type DeviceAttentionLayer struct {
	QKV    *FastGroup
	O      *Matrix
	GateUp *FastGroup
	Down   *Matrix
	// FFN is this layer's local gate/up width and down column count. Zero means the global
	// config FFN; tensor-parallel stages set it to their shard width.
	FFN int
	// QHeads and QStart select the local query heads; zero QHeads means all cfg.Heads.
	QHeads   int
	QStart   int
	AttnNorm []float32
	FFNNorm  []float32
	QBias    []float32
	KBias    []float32
	VBias    []float32
}

type deviceAttentionState struct {
	cfg          DeviceAttentionConfig
	final        bool
	module       *cuda.Module
	qkvBiasK     *cuda.Kernel
	qkvBiasRowsK *cuda.Kernel
	ropeK        *cuda.Kernel
	ropeRowsK    *cuda.Kernel
	appendK      *cuda.Kernel
	appendBatchK *cuda.Kernel
	attnK        *cuda.Kernel
	attnBatchK   *cuda.Kernel
	siluK        *cuda.Kernel
	siluRowsK    *cuda.Kernel
	rmsK         *cuda.Kernel
	residualK    *cuda.Kernel

	layers []deviceAttentionLayerState

	qkvBuf       cuda.Buffer
	attnBuf      cuda.Buffer
	oBuf         cuda.Buffer
	ffnBuf       cuda.Buffer
	ffnOutBuf    cuda.Buffer
	xDev         cuda.Buffer
	xnDev        cuda.Buffer
	logitsDev    cuda.Buffer
	localLogits  cuda.Buffer
	logitsGather cuda.Buffer
	ropeDev      cuda.Buffer
	logitsPin    cuda.HostBuffer
	ropePin      cuda.HostBuffer
	tpMidPin     cuda.HostBuffer
	tpPartialPin cuda.HostBuffer
	outputNorm   cuda.Buffer
	scoresBuf    cuda.Buffer
	cosBuf       cuda.Buffer
	sinBuf       cuda.Buffer
	cosPin       cuda.HostBuffer
	sinPin       cuda.HostBuffer
	kvPin        cuda.HostBuffer
	decodeBatch  *decodeBatchBuffers
	tpProfile    bool
	tpEvents     []*cuda.Event
}

type deviceAttentionLayerState struct {
	qkv      *FastGroup
	o        *Matrix
	gateUp   *FastGroup
	down     *Matrix
	ffn      int
	qHeads   int
	qStart   int
	attnNorm cuda.Buffer
	ffnNorm  cuda.Buffer
	qb       cuda.Buffer
	kb       cuda.Buffer
	vb       cuda.Buffer
	kKV      cuda.Buffer
	vKV      cuda.Buffer
}

// InitDeviceAttention loads the attention PTX and allocates the device KV cache for a single
// sequence. It must run after the projection fast uploads; QKV groups and O matrices are looked
// up in that state, so it does not copy weights again.
func (g *GPU) InitDeviceAttention(cfg DeviceAttentionConfig, layers []DeviceAttentionLayer) error {
	if cfg.Layers <= 0 || cfg.Hidden <= 0 || cfg.Heads <= 0 || cfg.KVHeads <= 0 ||
		cfg.HeadDim <= 0 || cfg.RopeDim <= 0 || cfg.FFN <= 0 || cfg.MaxPos <= 0 ||
		cfg.MaxSeqs <= 0 || cfg.Scale <= 0 || cfg.Epsilon <= 0 ||
		((cfg.Final || cfg.VocabShard) && (cfg.VocabSize <= 0 || cfg.LMHead == nil || len(cfg.OutputNorm) < cfg.Hidden)) ||
		(cfg.VocabShard && (cfg.VocabCount <= 0 || cfg.VocabStart < 0 || cfg.VocabStart+cfg.VocabCount > cfg.VocabSize)) {
		return fmt.Errorf("qmat: device attention config is incomplete: %+v", cfg)
	}
	if cfg.HeadDim > 128 {
		return fmt.Errorf("qmat: device attention head dim %d exceeds the kernel's 128-thread block", cfg.HeadDim)
	}
	if len(layers) != cfg.Layers {
		return fmt.Errorf("qmat: device attention has %d layers, want %d", len(layers), cfg.Layers)
	}
	return g.dispatch(func(st *gpuState) error {
		if _, err := st.ensureFast(); err != nil {
			return err
		}
		if need := deviceAttentionBytes(cfg, layers); need > 0 {
			if free, total, err := st.ctx.MemInfo(); err == nil && free < need+(64<<20) {
				return fmt.Errorf("qmat: device attention needs %d MiB (KV %d MiB, scratch %d MiB) "+
					"but only %d MiB of %d MiB is free; reduce --max-active/--context or use a larger device",
					need>>20, deviceAttentionKVBytes(cfg, layers)>>20, (need-deviceAttentionKVBytes(cfg, layers))>>20,
					free>>20, total>>20)
			}
		}
		state := &deviceAttentionState{cfg: cfg}
		module, err := st.ctx.LoadPTX(cuda.AttentionPTX())
		if err != nil {
			return fmt.Errorf("qmat: load attention PTX: %w", err)
		}
		state.module = module
		names := []struct {
			name string
			dst  **cuda.Kernel
		}{
			{"qkv_bias", &state.qkvBiasK},
			{"qkv_bias_rows", &state.qkvBiasRowsK},
			{"rope_qk", &state.ropeK},
			{"rope_qk_rows", &state.ropeRowsK},
			{"kv_append", &state.appendK},
			{"kv_append_batch", &state.appendBatchK},
			{"attention_decode", &state.attnK},
			{"attention_decode_batch", &state.attnBatchK},
			{"silu_mul", &state.siluK},
			{"silu_mul_rows", &state.siluRowsK},
			{"rmsnorm", &state.rmsK},
			{"residual_add", &state.residualK},
		}
		for _, n := range names {
			k, err := module.Kernel(n.name)
			if err != nil {
				_ = module.Close()
				return fmt.Errorf("qmat: device attention kernel %q: %w", n.name, err)
			}
			*n.dst = k
		}
		qdim := cfg.Heads * cfg.HeadDim
		kvdim := cfg.KVHeads * cfg.HeadDim
		alloc := func(bytes int, what string) (cuda.Buffer, error) {
			buf, err := st.ctx.Alloc(bytes)
			if err != nil {
				return cuda.Buffer{}, fmt.Errorf("qmat: alloc %s (%d bytes): %w", what, bytes, err)
			}
			return buf, nil
		}
		if state.qkvBuf, err = alloc((qdim+2*kvdim)*4, "attention qkv"); err != nil {
			_ = module.Close()
			return err
		}
		if state.attnBuf, err = alloc(qdim*4, "attention output"); err != nil {
			_ = module.Close()
			return err
		}
		if state.oBuf, err = alloc(cfg.Hidden*4, "attention o projection"); err != nil {
			_ = module.Close()
			return err
		}
		if state.ffnBuf, err = alloc(2*cfg.FFN*4, "FFN gate/up"); err != nil {
			_ = module.Close()
			return err
		}
		if state.ffnOutBuf, err = alloc(cfg.Hidden*4, "FFN down"); err != nil {
			_ = module.Close()
			return err
		}
		if state.xDev, err = alloc(cfg.Hidden*4, "whole-layer hidden"); err != nil {
			_ = module.Close()
			return err
		}
		if state.xnDev, err = alloc(cfg.Hidden*4, "whole-layer normed hidden"); err != nil {
			_ = module.Close()
			return err
		}
		if cfg.Final {
			if state.logitsDev, err = alloc(cfg.VocabSize*4, "whole-layer logits"); err != nil {
				_ = module.Close()
				return err
			}
			if state.logitsPin, err = st.ctx.AllocHost(cfg.VocabSize * 4); err != nil {
				_ = module.Close()
				return fmt.Errorf("qmat: alloc pinned logits: %w", err)
			}
		}
		if cfg.VocabShard {
			if state.localLogits, err = alloc(cfg.VocabCount*4, "local vocabulary logits"); err != nil {
				_ = module.Close()
				return err
			}
			if !cfg.Final {
				if state.logitsGather, err = alloc(cfg.VocabSize*4, "gathered logits"); err != nil {
					_ = module.Close()
					return err
				}
			}
		}
		if state.tpMidPin, err = st.ctx.AllocHost(cfg.Hidden * 4); err != nil {
			_ = module.Close()
			return fmt.Errorf("qmat: alloc pinned TP mid: %w", err)
		}
		if state.tpPartialPin, err = st.ctx.AllocHost(cfg.Hidden * 4); err != nil {
			_ = module.Close()
			return fmt.Errorf("qmat: alloc pinned TP partial: %w", err)
		}
		half := cfg.RopeDim / 2
		ropeBytes := 2 * cfg.Layers * half * 4
		if state.ropeDev, err = alloc(ropeBytes, "whole-layer rope tables"); err != nil {
			_ = module.Close()
			return err
		}
		if state.ropePin, err = st.ctx.AllocHost(ropeBytes); err != nil {
			_ = module.Close()
			return fmt.Errorf("qmat: alloc pinned rope: %w", err)
		}
		if state.scoresBuf, err = alloc(cfg.Heads*cfg.MaxPos*4, "attention scores"); err != nil {
			_ = module.Close()
			return err
		}
		if state.cosBuf, err = alloc((cfg.RopeDim/2)*4, "attention cos"); err != nil {
			_ = module.Close()
			return err
		}
		if state.sinBuf, err = alloc((cfg.RopeDim/2)*4, "attention sin"); err != nil {
			_ = module.Close()
			return err
		}
		if state.cosPin, err = st.ctx.AllocHost((cfg.RopeDim / 2) * 4); err != nil {
			_ = module.Close()
			return fmt.Errorf("qmat: alloc pinned cos: %w", err)
		}
		if state.sinPin, err = st.ctx.AllocHost((cfg.RopeDim / 2) * 4); err != nil {
			_ = module.Close()
			return fmt.Errorf("qmat: alloc pinned sin: %w", err)
		}
		if state.kvPin, err = st.ctx.AllocHost(2 * cfg.KVHeads * cfg.HeadDim * 4); err != nil {
			_ = module.Close()
			return fmt.Errorf("qmat: alloc pinned KV: %w", err)
		}
		zeros := func(n int) []float32 { return make([]float32, n) }
		state.layers = make([]deviceAttentionLayerState, len(layers))
		for i, layer := range layers {
			if layer.QKV == nil {
				return fmt.Errorf("qmat: device attention layer %d has no qkv group", i)
			}
			if layer.O == nil {
				return fmt.Errorf("qmat: device attention layer %d has no output matrix", i)
			}
			if layer.GateUp == nil {
				return fmt.Errorf("qmat: device layer %d has no gate/up group", i)
			}
			if layer.Down == nil {
				return fmt.Errorf("qmat: device layer %d has no down matrix", i)
			}
			if _, ok := st.fast.groups[layer.QKV]; !ok {
				return fmt.Errorf("qmat: device attention layer %d qkv group was not uploaded", i)
			}
			if _, ok := st.fast.mats[layer.O]; !ok {
				return fmt.Errorf("qmat: device attention layer %d output matrix was not uploaded", i)
			}
			if _, ok := st.fast.groups[layer.GateUp]; !ok {
				return fmt.Errorf("qmat: device layer %d gate/up group was not uploaded", i)
			}
			if _, ok := st.fast.mats[layer.Down]; !ok {
				return fmt.Errorf("qmat: device layer %d down matrix was not uploaded", i)
			}
			ffn := layer.FFN
			if ffn == 0 {
				ffn = cfg.FFN
			}
			if ffn <= 0 || ffn > cfg.FFN {
				return fmt.Errorf("qmat: device layer %d has FFN width %d outside (0,%d]", i, ffn, cfg.FFN)
			}
			qHeads := layer.QHeads
			if qHeads == 0 {
				qHeads = cfg.Heads
			}
			if qHeads <= 0 || layer.QStart < 0 || layer.QStart+qHeads > cfg.Heads {
				return fmt.Errorf("qmat: device layer %d q heads [%d,%d) outside [0,%d)",
					i, layer.QStart, layer.QStart+qHeads, cfg.Heads)
			}
			ls := deviceAttentionLayerState{qkv: layer.QKV, o: layer.O, gateUp: layer.GateUp,
				down: layer.Down, ffn: ffn, qHeads: qHeads, qStart: layer.QStart}
			uploadBias := func(v []float32, n int, what string) (cuda.Buffer, error) {
				if v == nil {
					v = zeros(n)
				}
				if len(v) < n {
					return cuda.Buffer{}, fmt.Errorf("qmat: device attention layer %d %s has %d values, need %d", i, what, len(v), n)
				}
				b, err := st.ctx.Upload(float32Bytes(v[:n]))
				if err != nil {
					return cuda.Buffer{}, fmt.Errorf("qmat: upload layer %d %s: %w", i, what, err)
				}
				return b, nil
			}
			if ls.qb, err = uploadBias(layer.QBias, qHeads*cfg.HeadDim, "q bias"); err != nil {
				return err
			}
			if ls.kb, err = uploadBias(layer.KBias, kvdim, "k bias"); err != nil {
				return err
			}
			if ls.vb, err = uploadBias(layer.VBias, kvdim, "v bias"); err != nil {
				return err
			}
			if len(layer.AttnNorm) < cfg.Hidden || len(layer.FFNNorm) < cfg.Hidden {
				return fmt.Errorf("qmat: device layer %d norm weights are short", i)
			}
			if ls.attnNorm, err = st.ctx.Upload(float32Bytes(layer.AttnNorm[:cfg.Hidden])); err != nil {
				return fmt.Errorf("qmat: upload layer %d attention norm: %w", i, err)
			}
			if ls.ffnNorm, err = st.ctx.Upload(float32Bytes(layer.FFNNorm[:cfg.Hidden])); err != nil {
				return fmt.Errorf("qmat: upload layer %d FFN norm: %w", i, err)
			}
			kvBytes := cfg.MaxSeqs * cfg.KVHeads * cfg.MaxPos * cfg.HeadDim * 4
			if ls.kKV, err = alloc(kvBytes, "attention K cache"); err != nil {
				return err
			}
			if ls.vKV, err = alloc(kvBytes, "attention V cache"); err != nil {
				return err
			}
			state.layers[i] = ls
		}
		if cfg.Final || cfg.VocabShard {
			if state.outputNorm, err = st.ctx.Upload(float32Bytes(cfg.OutputNorm[:cfg.Hidden])); err != nil {
				_ = module.Close()
				return fmt.Errorf("qmat: upload output norm: %w", err)
			}
			if _, ok := st.fast.mats[cfg.LMHead]; !ok {
				_ = module.Close()
				return fmt.Errorf("qmat: whole-layer lm_head matrix was not uploaded")
			}
		}
		state.final = cfg.Final
		if os.Getenv("ORBIX_TP_PROFILE") != "" {
			state.tpProfile = true
			// Two boundary events plus before/after events for the two all-reduces per layer.
			events := make([]*cuda.Event, 2+4*cfg.Layers)
			for i := range events {
				ev, err := st.ctx.NewEvent()
				if err != nil {
					_ = module.Close()
					return err
				}
				events[i] = ev
			}
			state.tpEvents = events
		}
		st.attn = state
		return nil
	})
}

// UploadDeviceKV copies one layer's prefill K/V for one KV head into the device cache. k and v
// are [n][headDim] row-major. The device cache keeps [maxPos][headDim] per KV head.
func (g *GPU) UploadDeviceKV(seq, layer, kvHead int, k, v []float32, n int) error {
	return g.dispatch(func(st *gpuState) error {
		if st.attn == nil {
			return fmt.Errorf("qmat: device attention is not initialized")
		}
		cfg := st.attn.cfg
		if seq < 0 || seq >= cfg.MaxSeqs {
			return fmt.Errorf("qmat: device attention sequence %d outside [0,%d)", seq, cfg.MaxSeqs)
		}
		if layer < 0 || layer >= len(st.attn.layers) {
			return fmt.Errorf("qmat: device attention layer %d outside [0,%d)", layer, len(st.attn.layers))
		}
		if kvHead < 0 || kvHead >= cfg.KVHeads {
			return fmt.Errorf("qmat: device attention kv head %d outside [0,%d)", kvHead, cfg.KVHeads)
		}
		if n < 0 || n > cfg.MaxPos {
			return fmt.Errorf("qmat: device attention upload %d positions, max %d", n, cfg.MaxPos)
		}
		want := n * cfg.HeadDim
		if len(k) < want || len(v) < want {
			return fmt.Errorf("qmat: device attention upload has %d/%d values, need %d", len(k), len(v), want)
		}
		ls := &st.attn.layers[layer]
		off := ((seq * cfg.KVHeads) + kvHead) * cfg.MaxPos * cfg.HeadDim * 4
		size := want * 4
		if err := st.ctx.CopyTo(ls.kKV.Slice(off, size), float32Bytes(k[:want])); err != nil {
			return fmt.Errorf("qmat: upload K cache layer %d head %d: %w", layer, kvHead, err)
		}
		if err := st.ctx.CopyTo(ls.vKV.Slice(off, size), float32Bytes(v[:want])); err != nil {
			return fmt.Errorf("qmat: upload V cache layer %d head %d: %w", layer, kvHead, err)
		}
		return nil
	})
}

// deviceAttentionKVBytes is the device memory the per-sequence K/V caches take. The two buffers
// are allocated per layer; the weights are already resident when the preflight runs.
func deviceAttentionKVBytes(cfg DeviceAttentionConfig, layers []DeviceAttentionLayer) uint64 {
	perLayer := uint64(cfg.MaxSeqs) * uint64(cfg.KVHeads) * uint64(cfg.MaxPos) *
		uint64(cfg.HeadDim) * 4 * 2
	return perLayer * uint64(len(layers))
}

// deviceAttentionBytes is a conservative load-time estimate of the scratch the whole-layer path
// allocates after the weights. It is deliberately an over-estimate by a small amount: refusing a
// configuration that would have fit is recoverable (raise memory or lower --max-active), while
// allocating half a model and failing is not.
func deviceAttentionBytes(cfg DeviceAttentionConfig, layers []DeviceAttentionLayer) uint64 {
	qdim := uint64(cfg.Heads * cfg.HeadDim)
	kvdim := uint64(cfg.KVHeads * cfg.HeadDim)
	hidden := uint64(cfg.Hidden)
	ffn := uint64(cfg.FFN)
	half := uint64(cfg.RopeDim / 2)
	need := deviceAttentionKVBytes(cfg, layers)
	need += (qdim + 2*kvdim) * 4 // qkv
	need += qdim * 4             // attention output
	need += hidden * 4           // o projection
	need += 2 * ffn * 4          // gate/up scratch
	need += hidden * 4           // FFN down output
	need += 3 * hidden * 4       // hidden, normed hidden, residual scratch
	need += 2 * uint64(cfg.Layers) * half * 4
	need += uint64(cfg.Heads) * uint64(cfg.MaxPos) * 4
	need += 2 * uint64(cfg.RopeDim/2) * 4
	if cfg.Final {
		need += uint64(cfg.VocabSize) * 4
	}
	for _, layer := range layers {
		qHeads := layer.QHeads
		if qHeads == 0 {
			qHeads = cfg.Heads
		}
		need += uint64(qHeads*cfg.HeadDim) * 4
		need += 2 * kvdim * 4
		need += 2 * hidden * 4
	}
	return need
}

// DeviceAttention runs one layer's qkv projection, RoPE, KV append, decode attention and output
// projection on the device, returning the output projection's hidden vector on the host. The
// caller has already normalized its input row.
func (g *GPU) DeviceAttention(seq, layer, pos int, x, cos, sin []float32) (out, kRot, vRot []float32, err error) {
	out = make([]float32, 0)
	err = g.dispatch(func(st *gpuState) error {
		if st.attn == nil {
			return fmt.Errorf("qmat: device attention is not initialized")
		}
		cfg := st.attn.cfg
		if seq < 0 || seq >= cfg.MaxSeqs {
			return fmt.Errorf("qmat: device attention sequence %d outside [0,%d)", seq, cfg.MaxSeqs)
		}
		if layer < 0 || layer >= len(st.attn.layers) {
			return fmt.Errorf("qmat: device attention layer %d outside [0,%d)", layer, len(st.attn.layers))
		}
		if pos < 0 || pos >= cfg.MaxPos {
			return fmt.Errorf("qmat: device attention position %d outside [0,%d)", pos, cfg.MaxPos)
		}
		qdim := cfg.Heads * cfg.HeadDim
		kvdim := cfg.KVHeads * cfg.HeadDim
		if len(x) < cfg.Hidden {
			return fmt.Errorf("qmat: device attention input has %d values, need %d", len(x), cfg.Hidden)
		}
		half := cfg.RopeDim / 2
		if len(cos) < half || len(sin) < half {
			return fmt.Errorf("qmat: device attention rope table has %d/%d values, need %d", len(cos), len(sin), half)
		}
		fast := st.fast
		ls := &st.attn.layers[layer]
		groupBuf, ok := fast.groups[ls.qkv]
		if !ok {
			return fmt.Errorf("qmat: device attention layer %d qkv group disappeared", layer)
		}
		oBuf, ok := fast.mats[ls.o]
		if !ok {
			return fmt.Errorf("qmat: device attention layer %d output matrix disappeared", layer)
		}
		if err := st.fast.ensureX(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		if err := st.fast.ensureOut(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		copy(st.fast.xPin.Float32s()[:cfg.Hidden], x[:cfg.Hidden])
		if err := st.ctx.CopyToAsync(fast.stream, fast.xBuf, fast.xPin, cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: upload attention input: %w", err)
		}
		if err := fast.handle.SgemvRowMajor(uintptr(groupBuf.Ptr()), uintptr(fast.xBuf.Ptr()),
			uintptr(st.attn.qkvBuf.Ptr()), qdim+2*kvdim, cfg.Hidden); err != nil {
			return err
		}
		total := qdim + 2*kvdim
		qkvPtr, qbPtr, kbPtr, vbPtr := st.attn.qkvBuf.Ptr(), ls.qb.Ptr(), ls.kb.Ptr(), ls.vb.Ptr()
		qdimArg, kvdimArg := int32(qdim), int32(kvdim)
		if err := st.attn.qkvBiasK.LaunchOn(fast.stream,
			cuda.Dim3{X: uint32((total + 127) / 128), Y: 1, Z: 1},
			cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{
				unsafe.Pointer(&qkvPtr), unsafe.Pointer(&qbPtr), unsafe.Pointer(&kbPtr), unsafe.Pointer(&vbPtr),
				unsafe.Pointer(&qdimArg), unsafe.Pointer(&kvdimArg),
			}); err != nil {
			return err
		}
		// cos/sin use their own pinned buffers: xPin still holds the activation being consumed
		// by the asynchronous upload, and rewriting it here would race that copy.
		copy(st.attn.cosPin.Float32s()[:half], cos[:half])
		copy(st.attn.sinPin.Float32s()[:half], sin[:half])
		if err := st.ctx.CopyToAsync(fast.stream, st.attn.cosBuf, st.attn.cosPin, half*4); err != nil {
			return fmt.Errorf("qmat: upload cos: %w", err)
		}
		if err := st.ctx.CopyToAsync(fast.stream, st.attn.sinBuf, st.attn.sinPin, half*4); err != nil {
			return fmt.Errorf("qmat: upload sin: %w", err)
		}
		qPtr := st.attn.qkvBuf.Ptr()
		kPtr := devOff(qPtr, qdim*4)
		cosPtr, sinPtr := st.attn.cosBuf.Ptr(), st.attn.sinBuf.Ptr()
		headsArg, kvHeadsArg := int32(cfg.Heads), int32(cfg.KVHeads)
		headDimArg, ropeDimArg := int32(cfg.HeadDim), int32(cfg.RopeDim)
		neoxArg := int32(0)
		if cfg.NeoX {
			neoxArg = 1
		}
		if err := st.attn.ropeK.LaunchOn(fast.stream,
			cuda.Dim3{X: uint32(((cfg.Heads+cfg.KVHeads)*half + 127) / 128), Y: 1, Z: 1},
			cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{
				unsafe.Pointer(&qPtr), unsafe.Pointer(&kPtr),
				unsafe.Pointer(&cosPtr), unsafe.Pointer(&sinPtr),
				unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg),
				unsafe.Pointer(&headDimArg), unsafe.Pointer(&ropeDimArg), unsafe.Pointer(&neoxArg),
			}); err != nil {
			return err
		}
		appendKPtr := devOff(qPtr, qdim*4)
		appendVPtr := devOff(qPtr, (qdim+kvdim)*4)
		seqKVOff := seq * cfg.KVHeads * cfg.MaxPos * cfg.HeadDim * 4
		kCachePtr, vCachePtr := devOff(ls.kKV.Ptr(), seqKVOff), devOff(ls.vKV.Ptr(), seqKVOff)
		kvHeadsArg2, headDimArg2 := int32(cfg.KVHeads), int32(cfg.HeadDim)
		maxPosArg, posArg := int32(cfg.MaxPos), int32(pos)
		if err := st.attn.appendK.LaunchOn(fast.stream,
			cuda.Dim3{X: uint32((kvdim + 127) / 128), Y: 1, Z: 1},
			cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{
				unsafe.Pointer(&appendKPtr), unsafe.Pointer(&appendVPtr),
				unsafe.Pointer(&kCachePtr), unsafe.Pointer(&vCachePtr),
				unsafe.Pointer(&kvHeadsArg2), unsafe.Pointer(&headDimArg2),
				unsafe.Pointer(&maxPosArg), unsafe.Pointer(&posArg),
			}); err != nil {
			return err
		}
		group := cfg.Heads / cfg.KVHeads
		attnQPtr := qPtr
		attnKPtr, attnVPtr := kCachePtr, vCachePtr
		scoresPtr, outPtr := st.attn.scoresBuf.Ptr(), st.attn.attnBuf.Ptr()
		headsArg3, kvHeadsArg3, headDimArg3 := int32(cfg.Heads), int32(cfg.KVHeads), int32(cfg.HeadDim)
		maxPosArg3, nposArg, groupArg := int32(cfg.MaxPos), int32(pos+1), int32(group)
		scaleArg := cfg.Scale
		qStartArg := int32(0)
		if err := st.attn.attnK.LaunchOn(fast.stream,
			cuda.Dim3{X: uint32(cfg.Heads), Y: 1, Z: 1},
			cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{
				unsafe.Pointer(&attnQPtr), unsafe.Pointer(&attnKPtr), unsafe.Pointer(&attnVPtr),
				unsafe.Pointer(&scoresPtr), unsafe.Pointer(&outPtr),
				unsafe.Pointer(&headsArg3), unsafe.Pointer(&kvHeadsArg3), unsafe.Pointer(&headDimArg3),
				unsafe.Pointer(&maxPosArg3), unsafe.Pointer(&nposArg), unsafe.Pointer(&groupArg),
				unsafe.Pointer(&scaleArg), unsafe.Pointer(&qStartArg),
			}); err != nil {
			return err
		}
		if err := fast.handle.SgemvRowMajor(uintptr(oBuf.Ptr()), uintptr(st.attn.attnBuf.Ptr()),
			uintptr(st.attn.oBuf.Ptr()), cfg.Hidden, qdim); err != nil {
			return err
		}
		if err := st.ctx.CopyFromAsync(fast.stream, fast.outPin, st.attn.oBuf, cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: download attention output: %w", err)
		}
		kvOff := qdim * 4
		kvBytes := 2 * kvdim * 4
		if err := st.ctx.CopyFromAsync(fast.stream, st.attn.kvPin,
			st.attn.qkvBuf.Slice(kvOff, kvBytes), kvBytes); err != nil {
			return fmt.Errorf("qmat: download rotated KV: %w", err)
		}
		if err := fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync attention stream: %w", err)
		}
		out = make([]float32, cfg.Hidden)
		copy(out, fast.outPin.Float32s()[:cfg.Hidden])
		kv := st.attn.kvPin.Float32s()[:2*kvdim]
		kRot = append([]float32(nil), kv[:kvdim]...)
		vRot = append([]float32(nil), kv[kvdim:]...)
		g.calls.Add(1)
		g.launches.Add(6)
		g.rows.Add(uint64(cfg.Hidden))
		return nil
	})
	if err != nil {
		return nil, nil, nil, err
	}
	return out, kRot, vRot, nil
}

// DeviceForward runs a complete token through every layer on the device and returns logits.
// The hidden row stays resident between attention and FFN, the two RMSNorms and both residual
// adds are device kernels, and the CPU only supplies the embedding row and receives logits.
//
// cos and sin are indexed by layer: cos[l] is that layer's rotation table for the token's
// position. The device KV slot for seq must already contain the prefill positions.
func (g *GPU) DeviceForward(seq, pos int, x []float32, cos, sin [][]float32) ([]float32, error) {
	out := make([]float32, 0)
	err := g.dispatch(func(st *gpuState) error {
		if st.attn == nil {
			return fmt.Errorf("qmat: whole-layer device forward is not initialized")
		}
		cfg := st.attn.cfg
		if seq < 0 || seq >= cfg.MaxSeqs {
			return fmt.Errorf("qmat: device forward sequence %d outside [0,%d)", seq, cfg.MaxSeqs)
		}
		if pos < 0 || pos >= cfg.MaxPos {
			return fmt.Errorf("qmat: device forward position %d outside [0,%d)", pos, cfg.MaxPos)
		}
		if len(x) < cfg.Hidden {
			return fmt.Errorf("qmat: device forward input has %d values, need %d", len(x), cfg.Hidden)
		}
		half := cfg.RopeDim / 2
		if len(cos) != cfg.Layers || len(sin) != cfg.Layers {
			return fmt.Errorf("qmat: device forward has %d/%d rope rows, need %d", len(cos), len(sin), cfg.Layers)
		}
		var lmBuf cuda.Buffer
		if cfg.Final {
			var ok bool
			lmBuf, ok = st.fast.mats[cfg.LMHead]
			if !ok {
				return fmt.Errorf("qmat: whole-layer lm_head disappeared")
			}
		}
		fast := st.fast
		if err := fast.ensureX(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		if err := fast.ensureOut(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		// Stage all per-layer rotation tables once, then the token's hidden row. Separate pinned
		// buffers keep the asynchronous copies from racing their Go-side sources.
		if st.attn.ropePin.Size() < 2*cfg.Layers*half*4 {
			return fmt.Errorf("qmat: rope pin is %d bytes, need %d", st.attn.ropePin.Size(), 2*cfg.Layers*half*4)
		}
		rope := st.attn.ropePin.Float32s()
		for l := range cfg.Layers {
			if len(cos[l]) < half || len(sin[l]) < half {
				return fmt.Errorf("qmat: layer %d rope table has %d/%d values, need %d", l, len(cos[l]), len(sin[l]), half)
			}
			copy(rope[l*half:(l+1)*half], cos[l][:half])
			copy(rope[(cfg.Layers+l)*half:(cfg.Layers+l+1)*half], sin[l][:half])
		}
		if err := st.ctx.CopyToAsync(fast.stream, st.attn.ropeDev, st.attn.ropePin, 2*cfg.Layers*half*4); err != nil {
			return fmt.Errorf("qmat: upload rope tables: %w", err)
		}
		copy(fast.xPin.Float32s()[:cfg.Hidden], x[:cfg.Hidden])
		if err := st.ctx.CopyToAsync(fast.stream, st.attn.xDev, fast.xPin, cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: upload hidden row: %w", err)
		}
		qdim := cfg.Heads * cfg.HeadDim
		kvdim := cfg.KVHeads * cfg.HeadDim
		hiddenArg := int32(cfg.Hidden)
		epsArg := cfg.Epsilon
		if epsArg == 0 {
			epsArg = 1e-6
		}
		for l := range cfg.Layers {
			ls := &st.attn.layers[l]
			groupBuf, ok := fast.groups[ls.qkv]
			if !ok {
				return fmt.Errorf("qmat: layer %d qkv group disappeared", l)
			}
			oBuf, ok := fast.mats[ls.o]
			if !ok {
				return fmt.Errorf("qmat: layer %d output matrix disappeared", l)
			}
			normArgs := func(in, weight, out cuda.Buffer) []unsafe.Pointer {
				return []unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&weight), unsafe.Pointer(&out),
					unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}
			}
			in, wt, on := st.attn.xDev, ls.attnNorm, st.attn.xnDev
			if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: 1, Y: 1, Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
				normArgs(in, wt, on)); err != nil {
				return err
			}
			if err := fast.handle.SgemvRowMajor(uintptr(groupBuf.Ptr()), uintptr(st.attn.xnDev.Ptr()),
				uintptr(st.attn.qkvBuf.Ptr()), qdim+2*kvdim, cfg.Hidden); err != nil {
				return err
			}
			qkvPtr, qbPtr, kbPtr, vbPtr := st.attn.qkvBuf.Ptr(), ls.qb.Ptr(), ls.kb.Ptr(), ls.vb.Ptr()
			qdimArg, kvdimArg := int32(qdim), int32(kvdim)
			if err := st.attn.qkvBiasK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((qdim + 2*kvdim + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&qbPtr), unsafe.Pointer(&kbPtr), unsafe.Pointer(&vbPtr),
					unsafe.Pointer(&qdimArg), unsafe.Pointer(&kvdimArg)}); err != nil {
				return err
			}
			qPtr := qkvPtr
			kPtr := devOff(qPtr, qdim*4)
			cosPtr := devOff(st.attn.ropeDev.Ptr(), l*half*4)
			sinPtr := devOff(st.attn.ropeDev.Ptr(), (cfg.Layers+l)*half*4)
			headsArg, kvHeadsArg := int32(cfg.Heads), int32(cfg.KVHeads)
			headDimArg, ropeDimArg := int32(cfg.HeadDim), int32(cfg.RopeDim)
			neoxArg := int32(0)
			if cfg.NeoX {
				neoxArg = 1
			}
			if err := st.attn.ropeK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32(((cfg.Heads+cfg.KVHeads)*half + 127) / 128), Y: 1, Z: 1},
				cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qPtr), unsafe.Pointer(&kPtr), unsafe.Pointer(&cosPtr), unsafe.Pointer(&sinPtr),
					unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg), unsafe.Pointer(&headDimArg), unsafe.Pointer(&ropeDimArg), unsafe.Pointer(&neoxArg)}); err != nil {
				return err
			}
			seqKVOff := seq * cfg.KVHeads * cfg.MaxPos * cfg.HeadDim * 4
			kCachePtr, vCachePtr := devOff(ls.kKV.Ptr(), seqKVOff), devOff(ls.vKV.Ptr(), seqKVOff)
			appendKPtr := kPtr
			appendVPtr := devOff(qPtr, (qdim+kvdim)*4)
			kvHeadsArg2, headDimArg2 := int32(cfg.KVHeads), int32(cfg.HeadDim)
			maxPosArg, posArg := int32(cfg.MaxPos), int32(pos)
			if err := st.attn.appendK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((kvdim + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&appendKPtr), unsafe.Pointer(&appendVPtr), unsafe.Pointer(&kCachePtr), unsafe.Pointer(&vCachePtr),
					unsafe.Pointer(&kvHeadsArg2), unsafe.Pointer(&headDimArg2), unsafe.Pointer(&maxPosArg), unsafe.Pointer(&posArg)}); err != nil {
				return err
			}
			attnQPtr := qPtr
			attnKPtr, attnVPtr := kCachePtr, vCachePtr
			scoresPtr, attnOutPtr := st.attn.scoresBuf.Ptr(), st.attn.attnBuf.Ptr()
			headsArg3, kvHeadsArg3, headDimArg3 := int32(cfg.Heads), int32(cfg.KVHeads), int32(cfg.HeadDim)
			maxPosArg3, nposArg, groupArg := int32(cfg.MaxPos), int32(pos+1), int32(cfg.Heads/cfg.KVHeads)
			scaleArg := cfg.Scale
			qStartArg := int32(0)
			if err := st.attn.attnK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32(cfg.Heads), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&attnQPtr), unsafe.Pointer(&attnKPtr), unsafe.Pointer(&attnVPtr),
					unsafe.Pointer(&scoresPtr), unsafe.Pointer(&attnOutPtr),
					unsafe.Pointer(&headsArg3), unsafe.Pointer(&kvHeadsArg3), unsafe.Pointer(&headDimArg3),
					unsafe.Pointer(&maxPosArg3), unsafe.Pointer(&nposArg), unsafe.Pointer(&groupArg), unsafe.Pointer(&scaleArg), unsafe.Pointer(&qStartArg)}); err != nil {
				return err
			}
			if err := fast.handle.SgemvRowMajor(uintptr(oBuf.Ptr()), uintptr(st.attn.attnBuf.Ptr()),
				uintptr(st.attn.oBuf.Ptr()), cfg.Hidden, qdim); err != nil {
				return err
			}
			xPtr, oPtr := st.attn.xDev.Ptr(), st.attn.oBuf.Ptr()
			hiddenArg2 := int32(cfg.Hidden)
			if err := st.attn.residualK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((cfg.Hidden + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&oPtr), unsafe.Pointer(&hiddenArg2)}); err != nil {
				return err
			}
			// FFN norm, gate/up, SiLU, down, residual.
			in2, wt2, on2 := st.attn.xDev, ls.ffnNorm, st.attn.xnDev
			if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: 1, Y: 1, Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
				normArgs(in2, wt2, on2)); err != nil {
				return err
			}
			gateBuf, ok := fast.groups[ls.gateUp]
			if !ok {
				return fmt.Errorf("qmat: layer %d gate/up group disappeared", l)
			}
			downBuf, ok := fast.mats[ls.down]
			if !ok {
				return fmt.Errorf("qmat: layer %d down matrix disappeared", l)
			}
			if err := fast.handle.SgemvRowMajor(uintptr(gateBuf.Ptr()), uintptr(st.attn.xnDev.Ptr()),
				uintptr(st.attn.ffnBuf.Ptr()), 2*ls.ffn, cfg.Hidden); err != nil {
				return err
			}
			siluPtr, ffnArg := st.attn.ffnBuf.Ptr(), int32(ls.ffn)
			if err := st.attn.siluK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((ls.ffn + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&siluPtr), unsafe.Pointer(&ffnArg)}); err != nil {
				return err
			}
			if err := fast.handle.SgemvRowMajor(uintptr(downBuf.Ptr()), uintptr(st.attn.ffnBuf.Ptr()),
				uintptr(st.attn.ffnOutBuf.Ptr()), cfg.Hidden, ls.ffn); err != nil {
				return err
			}
			xPtr2, downPtr := st.attn.xDev.Ptr(), st.attn.ffnOutBuf.Ptr()
			if err := st.attn.residualK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((cfg.Hidden + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&xPtr2), unsafe.Pointer(&downPtr), unsafe.Pointer(&hiddenArg2)}); err != nil {
				return err
			}
		}
		if st.attn.final {
			// Final norm and lm_head, then one download of the logits.
			in3, wt3, on3 := st.attn.xDev, st.attn.outputNorm, st.attn.xnDev
			if err := st.attn.rmsK.LaunchOn(st.fast.stream, cuda.Dim3{X: 1, Y: 1, Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&in3), unsafe.Pointer(&wt3), unsafe.Pointer(&on3),
					unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
				return err
			}
			if err := st.fast.handle.SgemvRowMajor(uintptr(lmBuf.Ptr()), uintptr(st.attn.xnDev.Ptr()),
				uintptr(st.attn.logitsDev.Ptr()), cfg.VocabSize, cfg.Hidden); err != nil {
				return err
			}
			if err := st.ctx.CopyFromAsync(st.fast.stream, st.attn.logitsPin, st.attn.logitsDev, cfg.VocabSize*4); err != nil {
				return fmt.Errorf("qmat: download logits: %w", err)
			}
			if err := st.fast.stream.Sync(); err != nil {
				return fmt.Errorf("qmat: sync whole-layer stream: %w", err)
			}
			out = make([]float32, cfg.VocabSize)
			copy(out, st.attn.logitsPin.Float32s()[:cfg.VocabSize])
			g.launches.Add(uint64(13*cfg.Layers + 2))
		} else {
			if err := st.ctx.CopyFromAsync(st.fast.stream, fast.outPin, st.attn.xDev, cfg.Hidden*4); err != nil {
				return fmt.Errorf("qmat: download stage hidden: %w", err)
			}
			if err := st.fast.stream.Sync(); err != nil {
				return fmt.Errorf("qmat: sync stage stream: %w", err)
			}
			out = make([]float32, cfg.Hidden)
			copy(out, fast.outPin.Float32s()[:cfg.Hidden])
			g.launches.Add(uint64(13 * cfg.Layers))
		}
		g.calls.Add(1)
		g.rows.Add(uint64(cfg.Hidden))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// DeviceForwardBatch runs n independent single-GPU whole-layer forwards in one dispatch:
// the whole batch shares one GEMM per layer for qkv/o/gate-up/down, one rmsnorm per layer,
// one batched KV-append, one batched attention kernel and one batched residual. seqs/poses are
// the device KV slots and positions of the sequences, x is n*hidden row-major, and cos/sin are
// [sequence][layer][]float32 rope rows. It returns one logits row per sequence.
func (g *GPU) DeviceForwardBatch(seqs, poses []int, x []float32, cos, sin [][][]float32) ([][]float32, error) {
	var out [][]float32
	err := g.dispatch(func(st *gpuState) error {
		if st.attn == nil {
			return fmt.Errorf("qmat: whole-layer device forward is not initialized")
		}
		cfg := st.attn.cfg
		n := len(seqs)
		if n == 0 || len(poses) != n || len(cos) != n || len(sin) != n {
			return fmt.Errorf("qmat: device forward batch has %d sequences, %d positions, %d/%d rope rows",
				n, len(poses), len(cos), len(sin))
		}
		if n > cfg.MaxSeqs {
			return fmt.Errorf("qmat: device forward batch of %d exceeds %d device slots", n, cfg.MaxSeqs)
		}
		if len(x) < n*cfg.Hidden {
			return fmt.Errorf("qmat: device forward batch input has %d values, need %d", len(x), n*cfg.Hidden)
		}
		half := cfg.RopeDim / 2
		for i := range n {
			if seqs[i] < 0 || seqs[i] >= cfg.MaxSeqs {
				return fmt.Errorf("qmat: device forward batch sequence %d outside [0,%d)", seqs[i], cfg.MaxSeqs)
			}
			if poses[i] < 0 || poses[i] >= cfg.MaxPos {
				return fmt.Errorf("qmat: device forward batch position %d outside [0,%d)", poses[i], cfg.MaxPos)
			}
			if len(cos[i]) != cfg.Layers || len(sin[i]) != cfg.Layers {
				return fmt.Errorf("qmat: device forward batch row %d has %d/%d rope layers, want %d",
					i, len(cos[i]), len(sin[i]), cfg.Layers)
			}
			for l := range cfg.Layers {
				if len(cos[i][l]) < half || len(sin[i][l]) < half {
					return fmt.Errorf("qmat: device forward batch row %d layer %d rope has %d/%d values, need %d",
						i, l, len(cos[i][l]), len(sin[i][l]), half)
				}
			}
		}
		fast := st.fast
		var lmBuf cuda.Buffer
		if cfg.Final {
			var ok bool
			lmBuf, ok = fast.mats[cfg.LMHead]
			if !ok {
				return fmt.Errorf("qmat: whole-layer lm_head disappeared")
			}
		}
		qdim := cfg.Heads * cfg.HeadDim
		kvdim := cfg.KVHeads * cfg.HeadDim
		qkvStride := qdim + 2*kvdim
		b := st.attn.decodeBatch
		if b == nil {
			b = &decodeBatchBuffers{}
			st.attn.decodeBatch = b
		}
		if err := b.ensure(st.ctx, cfg, n, qkvStride, qdim, cfg.FFN); err != nil {
			return err
		}
		copy(b.xPin.Float32s()[:n*cfg.Hidden], x[:n*cfg.Hidden])
		if err := st.ctx.CopyToAsync(fast.stream, b.x, b.xPin, n*cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: upload device forward batch hidden: %w", err)
		}
		perLayer := 2 * n * half
		rope := b.ropePin.Float32s()
		for l := range cfg.Layers {
			for i := range n {
				copy(rope[l*perLayer+i*half:l*perLayer+(i+1)*half], cos[i][l][:half])
				copy(rope[l*perLayer+n*half+i*half:l*perLayer+n*half+(i+1)*half], sin[i][l][:half])
			}
		}
		if err := st.ctx.CopyToAsync(fast.stream, b.rope, b.ropePin, cfg.Layers*perLayer*4); err != nil {
			return fmt.Errorf("qmat: upload device forward batch rope: %w", err)
		}
		meta := b.metaHost
		metaInt := func(off int, v int) {
			*(*int32)(unsafe.Add(meta.Ptr(), off)) = int32(v)
		}
		for i := range n {
			metaInt(i*4, seqs[i])
			metaInt((n+i)*4, poses[i])
			metaInt((2*n+i)*4, poses[i]+1)
		}
		if err := st.ctx.CopyToAsync(fast.stream, b.seqMeta, meta.Slice(0), n*4); err != nil {
			return fmt.Errorf("qmat: upload device forward batch sequence metadata: %w", err)
		}
		if err := st.ctx.CopyToAsync(fast.stream, b.posMeta, meta.Slice(n*4), n*4); err != nil {
			return fmt.Errorf("qmat: upload device forward batch position metadata: %w", err)
		}
		if err := st.ctx.CopyToAsync(fast.stream, b.nposMeta, meta.Slice(2*n*4), n*4); err != nil {
			return fmt.Errorf("qmat: upload device forward batch npos metadata: %w", err)
		}
		hiddenArg := int32(cfg.Hidden)
		epsArg := cfg.Epsilon
		if epsArg == 0 {
			epsArg = 1e-6
		}
		for l := range cfg.Layers {
			ls := &st.attn.layers[l]
			groupBuf, ok := fast.groups[ls.qkv]
			if !ok {
				return fmt.Errorf("qmat: layer %d qkv group disappeared", l)
			}
			oBuf, ok := fast.mats[ls.o]
			if !ok {
				return fmt.Errorf("qmat: layer %d output matrix disappeared", l)
			}
			xPtr, wt, xnPtr := b.x.Ptr(), ls.attnNorm.Ptr(), b.xn.Ptr()
			if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: uint32(n), Y: 1, Z: 1},
				cuda.Dim3{X: 256, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&wt), unsafe.Pointer(&xnPtr),
					unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
				return err
			}
			if err := gemmRows(fast.handle, groupBuf.Ptr(), b.xn.Ptr(), b.qkv.Ptr(), n, qkvStride, cfg.Hidden); err != nil {
				return err
			}
			qkvPtr := b.qkv.Ptr()
			qbPtr, kbPtr, vbPtr := ls.qb.Ptr(), ls.kb.Ptr(), ls.vb.Ptr()
			qdimArg, kvdimArg, rowsArg := int32(qdim), int32(kvdim), int32(n)
			if err := st.attn.qkvBiasRowsK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((n*qkvStride + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&qbPtr), unsafe.Pointer(&kbPtr), unsafe.Pointer(&vbPtr),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&qdimArg), unsafe.Pointer(&kvdimArg)}); err != nil {
				return err
			}
			cosPtr := devOff(b.rope.Ptr(), l*perLayer*4)
			sinPtr := devOff(cosPtr, n*half*4)
			headsArg, kvHeadsArg := int32(cfg.Heads), int32(cfg.KVHeads)
			headDimArg, ropeDimArg := int32(cfg.HeadDim), int32(cfg.RopeDim)
			strideArg := int32(qkvStride)
			neoxArg := int32(0)
			if cfg.NeoX {
				neoxArg = 1
			}
			if err := st.attn.ropeRowsK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((n*(cfg.Heads+cfg.KVHeads)*half + 127) / 128), Y: 1, Z: 1},
				cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&cosPtr), unsafe.Pointer(&sinPtr),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg),
					unsafe.Pointer(&headDimArg), unsafe.Pointer(&ropeDimArg), unsafe.Pointer(&neoxArg),
					unsafe.Pointer(&strideArg)}); err != nil {
				return err
			}
			kCacheBase, vCacheBase := ls.kKV.Ptr(), ls.vKV.Ptr()
			maxPosArg := int32(cfg.MaxPos)
			seqsPtr, posesPtr, nposPtr := b.seqMeta.Ptr(), b.posMeta.Ptr(), b.nposMeta.Ptr()
			if err := st.attn.appendBatchK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((n*kvdim + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&kCacheBase), unsafe.Pointer(&vCacheBase),
					unsafe.Pointer(&seqsPtr), unsafe.Pointer(&posesPtr),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&strideArg), unsafe.Pointer(&qdimArg),
					unsafe.Pointer(&kvHeadsArg), unsafe.Pointer(&headDimArg), unsafe.Pointer(&maxPosArg)}); err != nil {
				return err
			}
			scoresPtr, attnOutPtr := b.scores.Ptr(), b.attn.Ptr()
			groupArg := int32(cfg.Heads / cfg.KVHeads)
			scaleArg := cfg.Scale
			qStartArg := int32(0)
			if err := st.attn.attnBatchK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32(cfg.Heads), Y: uint32(n), Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&kCacheBase), unsafe.Pointer(&vCacheBase),
					unsafe.Pointer(&scoresPtr), unsafe.Pointer(&attnOutPtr),
					unsafe.Pointer(&seqsPtr), unsafe.Pointer(&nposPtr),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&strideArg),
					unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg), unsafe.Pointer(&headDimArg),
					unsafe.Pointer(&maxPosArg), unsafe.Pointer(&groupArg),
					unsafe.Pointer(&scaleArg), unsafe.Pointer(&qStartArg)}); err != nil {
				return err
			}
			if err := gemmRows(fast.handle, oBuf.Ptr(), b.attn.Ptr(), b.partial.Ptr(), n, cfg.Hidden, qdim); err != nil {
				return err
			}
			if err := residualRows(st, fast, b.x.Ptr(), b.partial.Ptr(), n*cfg.Hidden); err != nil {
				return err
			}
			xPtr, wt, xnPtr = b.x.Ptr(), ls.ffnNorm.Ptr(), b.xn.Ptr()
			if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: uint32(n), Y: 1, Z: 1},
				cuda.Dim3{X: 256, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&wt), unsafe.Pointer(&xnPtr),
					unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
				return err
			}
			gateUpBuf, ok := fast.groups[ls.gateUp]
			if !ok {
				return fmt.Errorf("qmat: layer %d gate/up group disappeared", l)
			}
			downBuf, ok := fast.mats[ls.down]
			if !ok {
				return fmt.Errorf("qmat: layer %d down matrix disappeared", l)
			}
			if err := gemmRows(fast.handle, gateUpBuf.Ptr(), b.xn.Ptr(), b.gateUp.Ptr(), n, 2*ls.ffn, cfg.Hidden); err != nil {
				return err
			}
			gateUpPtr, gatePtr := b.gateUp.Ptr(), b.gate.Ptr()
			ffnArg := int32(ls.ffn)
			if err := st.attn.siluRowsK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((n*ls.ffn + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&gateUpPtr), unsafe.Pointer(&gatePtr),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&ffnArg)}); err != nil {
				return err
			}
			if err := gemmRows(fast.handle, downBuf.Ptr(), b.gate.Ptr(), b.partial.Ptr(), n, cfg.Hidden, ls.ffn); err != nil {
				return err
			}
			if err := residualRows(st, fast, b.x.Ptr(), b.partial.Ptr(), n*cfg.Hidden); err != nil {
				return err
			}
		}
		if !cfg.Final {
			if err := fast.ensureOut(st.ctx, n*cfg.Hidden); err != nil {
				return err
			}
			if err := st.ctx.CopyFromAsync(fast.stream, fast.outPin, b.x, n*cfg.Hidden*4); err != nil {
				return fmt.Errorf("qmat: download device forward batch hidden: %w", err)
			}
			if err := fast.stream.Sync(); err != nil {
				return fmt.Errorf("qmat: sync device forward batch hidden: %w", err)
			}
			host := fast.outPin.Float32s()
			out = make([][]float32, n)
			for i := range n {
				out[i] = append([]float32(nil), host[i*cfg.Hidden:(i+1)*cfg.Hidden]...)
			}
			g.calls.Add(1)
			g.launches.Add(uint64(13 * cfg.Layers))
			g.rows.Add(uint64(cfg.Hidden * n))
			return nil
		}
		// Final norm over every row and one GEMM for the whole batch, then one download.
		in, wt, on := b.x.Ptr(), st.attn.outputNorm.Ptr(), b.xn.Ptr()
		if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: uint32(n), Y: 1, Z: 1},
			cuda.Dim3{X: 256, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&wt), unsafe.Pointer(&on),
				unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
			return err
		}
		if err := gemmRows(fast.handle, lmBuf.Ptr(), b.xn.Ptr(), b.logits.Ptr(), n, cfg.VocabSize, cfg.Hidden); err != nil {
			return err
		}
		if err := st.ctx.CopyFromAsync(fast.stream, b.logitsPin, b.logits, n*cfg.VocabSize*4); err != nil {
			return fmt.Errorf("qmat: download device forward batch logits: %w", err)
		}
		if err := fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync device forward batch: %w", err)
		}
		host := b.logitsPin.Float32s()
		out = make([][]float32, n)
		for i := range n {
			out[i] = append([]float32(nil), host[i*cfg.VocabSize:(i+1)*cfg.VocabSize]...)
		}
		g.calls.Add(1)
		g.launches.Add(uint64(13*cfg.Layers + 3))
		g.rows.Add(uint64(cfg.Hidden * n))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// DeviceFFN runs one layer's feed-forward segment on the device: the caller supplies the
// normalized hidden row, gate/up stay in device memory, the SiLU/mul kernel transforms them in
// place, and down reads that result. Only the down output is downloaded; the caller does the
// residual and post-norm as before.
func (g *GPU) DeviceFFN(layer int, x []float32) ([]float32, error) {
	out := make([]float32, 0)
	err := g.dispatch(func(st *gpuState) error {
		if st.attn == nil {
			return fmt.Errorf("qmat: device FFN is not initialized")
		}
		cfg := st.attn.cfg
		if layer < 0 || layer >= len(st.attn.layers) {
			return fmt.Errorf("qmat: device FFN layer %d outside [0,%d)", layer, len(st.attn.layers))
		}
		if len(x) < cfg.Hidden {
			return fmt.Errorf("qmat: device FFN input has %d values, need %d", len(x), cfg.Hidden)
		}
		fast := st.fast
		ls := &st.attn.layers[layer]
		gateBuf, ok := fast.groups[ls.gateUp]
		if !ok {
			return fmt.Errorf("qmat: device FFN layer %d gate/up group disappeared", layer)
		}
		downBuf, ok := fast.mats[ls.down]
		if !ok {
			return fmt.Errorf("qmat: device FFN layer %d down matrix disappeared", layer)
		}
		if err := st.fast.ensureX(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		if err := st.fast.ensureOut(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		copy(st.fast.xPin.Float32s()[:cfg.Hidden], x[:cfg.Hidden])
		if err := st.ctx.CopyToAsync(fast.stream, st.fast.xBuf, st.fast.xPin, cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: upload FFN input: %w", err)
		}
		if err := fast.handle.SgemvRowMajor(uintptr(gateBuf.Ptr()), uintptr(st.fast.xBuf.Ptr()),
			uintptr(st.attn.ffnBuf.Ptr()), 2*ls.ffn, cfg.Hidden); err != nil {
			return err
		}
		siluPtr := st.attn.ffnBuf.Ptr()
		ffnArg := int32(cfg.FFN)
		if err := st.attn.siluK.LaunchOn(fast.stream,
			cuda.Dim3{X: uint32((cfg.FFN + 127) / 128), Y: 1, Z: 1},
			cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&siluPtr), unsafe.Pointer(&ffnArg)}); err != nil {
			return err
		}
		if err := fast.handle.SgemvRowMajor(uintptr(downBuf.Ptr()), uintptr(st.attn.ffnBuf.Ptr()),
			uintptr(st.attn.ffnOutBuf.Ptr()), cfg.Hidden, ls.ffn); err != nil {
			return err
		}
		if err := st.ctx.CopyFromAsync(fast.stream, fast.outPin, st.attn.ffnOutBuf, cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: download FFN output: %w", err)
		}
		if err := fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync FFN stream: %w", err)
		}
		out = make([]float32, cfg.Hidden)
		copy(out, fast.outPin.Float32s()[:cfg.Hidden])
		g.calls.Add(1)
		g.launches.Add(3)
		g.rows.Add(uint64(cfg.Hidden))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

func (st *deviceAttentionState) close(ctx *cuda.Context) error {
	var errs []error
	if st.module != nil {
		if err := st.module.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	for _, ev := range st.tpEvents {
		if err := ev.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	st.tpEvents = nil
	if st.decodeBatch != nil {
		if err := st.decodeBatch.free(ctx); err != nil {
			errs = append(errs, err)
		}
		st.decodeBatch = nil
	}
	if st.cosPin.Size() > 0 {
		if err := ctx.FreeHost(st.cosPin); err != nil {
			errs = append(errs, err)
		}
	}
	if st.sinPin.Size() > 0 {
		if err := ctx.FreeHost(st.sinPin); err != nil {
			errs = append(errs, err)
		}
	}
	if st.kvPin.Size() > 0 {
		if err := ctx.FreeHost(st.kvPin); err != nil {
			errs = append(errs, err)
		}
	}
	if st.logitsPin.Size() > 0 {
		if err := ctx.FreeHost(st.logitsPin); err != nil {
			errs = append(errs, err)
		}
	}
	if st.ropePin.Size() > 0 {
		if err := ctx.FreeHost(st.ropePin); err != nil {
			errs = append(errs, err)
		}
	}
	if st.tpMidPin.Size() > 0 {
		if err := ctx.FreeHost(st.tpMidPin); err != nil {
			errs = append(errs, err)
		}
	}
	if st.tpPartialPin.Size() > 0 {
		if err := ctx.FreeHost(st.tpPartialPin); err != nil {
			errs = append(errs, err)
		}
	}
	for _, buf := range []cuda.Buffer{st.qkvBuf, st.attnBuf, st.oBuf, st.ffnBuf, st.ffnOutBuf,
		st.xDev, st.xnDev, st.logitsDev, st.localLogits, st.logitsGather, st.ropeDev, st.outputNorm,
		st.scoresBuf, st.cosBuf, st.sinBuf} {
		if buf.Size() > 0 {
			if err := ctx.Free(buf); err != nil {
				errs = append(errs, err)
			}
		}
	}
	for _, ls := range st.layers {
		for _, buf := range []cuda.Buffer{ls.qb, ls.kb, ls.vb, ls.attnNorm, ls.ffnNorm, ls.kKV, ls.vKV} {
			if buf.Size() > 0 {
				if err := ctx.Free(buf); err != nil {
					errs = append(errs, err)
				}
			}
		}
	}
	return errors.Join(errs...)
}

// Helpers building kernel argument storage. The pointed-to values are copied by the driver at
// launch time, so stack locals are enough; keeping them in one place avoids repeating casts.
func devOff(ptr cuda.DevicePtr, bytes int) cuda.DevicePtr {
	return cuda.DevicePtr(uint64(ptr) + uint64(bytes))
}
