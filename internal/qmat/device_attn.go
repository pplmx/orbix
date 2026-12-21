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
	// Softcap, when positive, bounds every scaled score with tanh(score/Softcap)*Softcap,
	// matching kernel.SoftcapValue and the CPU attention path. Zero leaves scores uncapped.
	Softcap float32
	NeoX    bool
	// SkipFFN leaves the feed-forward block to the caller. Expert parallel owns the dense
	// attention projections on rank 0 but runs each selected expert on its owner rank, so its
	// device-attention state needs the attention kernels and KV cache without a dense FFN.
	SkipFFN bool
	// PostNorms makes every attention/FFN output pass through the layer's post-norm weights
	// before the residual add (Gemma 2/3 "sandwich" norms). The CPU path does the same in
	// postNormRows; a device mode that ignored the flag would compute a different model.
	PostNorms bool
	// GELU selects Gemma's tanh-approximated GELU feed-forward gate instead of SiLU. The CPU
	// path activates through Config.activateGate, so a device mode must use the same curve.
	GELU bool
	// QKNorm makes every q/k head pass through Qwen3's per-head RMSNorm before RoPE, matching
	// llama.normQK. The device kernels need the per-layer q/k norm weights.
	QKNorm bool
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
	// AttnPostNorm and FFNPostNorm are the sub-layer output norms; nil unless PostNorms is set.
	AttnPostNorm []float32
	FFNPostNorm  []float32
	// Window is this layer's sliding-window reach (declared window + 1), or 0 for full
	// attention. The CPU path tracks the same number in llama.windowFor; a device mode that
	// ignored it would attend over more keys than the model allows.
	Window int
	// QNorm and KNorm are the per-layer q/k head norm weights; nil unless QKNorm is set.
	QNorm []float32
	KNorm []float32
	QBias []float32
	KBias []float32
	VBias []float32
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
	geluK        *cuda.Kernel
	geluRowsK    *cuda.Kernel
	qkNormK      *cuda.Kernel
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
	qkv          *FastGroup
	o            *Matrix
	gateUp       *FastGroup
	down         *Matrix
	ffn          int
	qHeads       int
	qStart       int
	attnNorm     cuda.Buffer
	ffnNorm      cuda.Buffer
	attnPostNorm cuda.Buffer
	ffnPostNorm  cuda.Buffer
	qNorm        cuda.Buffer
	kNorm        cuda.Buffer
	window       int
	qb           cuda.Buffer
	kb           cuda.Buffer
	vb           cuda.Buffer
	kKV          cuda.Buffer
	vKV          cuda.Buffer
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
		if st.attn != nil {
			return fmt.Errorf("qmat: device attention is already initialized")
		}
		if _, err := st.ensureFast(); err != nil {
			return err
		}
		if use := DeviceAttentionUse(cfg, layers); use.Total() > 0 {
			if free, total, err := st.ctx.MemInfo(); err == nil {
				if short := use.Shortfall(free, total); short != nil {
					return fmt.Errorf("qmat: device attention on device %d %w; reduce the model or context, or use a larger device",
						g.device, short)
				}
			}
		}
		state := &deviceAttentionState{cfg: cfg}
		committed := false
		defer func() {
			if !committed {
				_ = state.close(st.ctx)
			}
		}()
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
			{"gelu_mul", &state.geluK},
			{"gelu_mul_rows", &state.geluRowsK},
			{"qk_norm_rows", &state.qkNormK},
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
		if !cfg.SkipFFN {
			if state.ffnBuf, err = alloc(2*cfg.FFN*4, "FFN gate/up"); err != nil {
				_ = module.Close()
				return err
			}
			if state.ffnOutBuf, err = alloc(cfg.Hidden*4, "FFN down"); err != nil {
				_ = module.Close()
				return err
			}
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
			if !cfg.SkipFFN && layer.GateUp == nil {
				return fmt.Errorf("qmat: device layer %d has no gate/up group", i)
			}
			if !cfg.SkipFFN && layer.Down == nil {
				return fmt.Errorf("qmat: device layer %d has no down matrix", i)
			}
			if _, ok := st.fast.groups[layer.QKV]; !ok {
				return fmt.Errorf("qmat: device attention layer %d qkv group was not uploaded", i)
			}
			if _, ok := st.fast.mats[layer.O]; !ok {
				return fmt.Errorf("qmat: device attention layer %d output matrix was not uploaded", i)
			}
			if !cfg.SkipFFN {
				if _, ok := st.fast.groups[layer.GateUp]; !ok {
					return fmt.Errorf("qmat: device layer %d gate/up group was not uploaded", i)
				}
				if _, ok := st.fast.mats[layer.Down]; !ok {
					return fmt.Errorf("qmat: device layer %d down matrix was not uploaded", i)
				}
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
			if layer.Window < 0 {
				return fmt.Errorf("qmat: device layer %d window %d must be non-negative", i, layer.Window)
			}
			ls := deviceAttentionLayerState{qkv: layer.QKV, o: layer.O, gateUp: layer.GateUp,
				down: layer.Down, ffn: ffn, qHeads: qHeads, qStart: layer.QStart,
				window: layer.Window}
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
			if len(layer.AttnNorm) < cfg.Hidden || (!cfg.SkipFFN && len(layer.FFNNorm) < cfg.Hidden) {
				return fmt.Errorf("qmat: device layer %d norm weights are short", i)
			}
			if ls.attnNorm, err = st.ctx.Upload(float32Bytes(layer.AttnNorm[:cfg.Hidden])); err != nil {
				return fmt.Errorf("qmat: upload layer %d attention norm: %w", i, err)
			}
			if !cfg.SkipFFN {
				if ls.ffnNorm, err = st.ctx.Upload(float32Bytes(layer.FFNNorm[:cfg.Hidden])); err != nil {
					return fmt.Errorf("qmat: upload layer %d FFN norm: %w", i, err)
				}
			}
			if cfg.PostNorms {
				// SkipFFN leaves the whole FFN (including its post-norm) to the caller, so only
				// the attention post-norm belongs to this device state.
				if len(layer.AttnPostNorm) < cfg.Hidden || (!cfg.SkipFFN && len(layer.FFNPostNorm) < cfg.Hidden) {
					return fmt.Errorf("qmat: device layer %d post-norm weights are short", i)
				}
				if ls.attnPostNorm, err = st.ctx.Upload(float32Bytes(layer.AttnPostNorm[:cfg.Hidden])); err != nil {
					return fmt.Errorf("qmat: upload layer %d attention post-norm: %w", i, err)
				}
				if !cfg.SkipFFN {
					if ls.ffnPostNorm, err = st.ctx.Upload(float32Bytes(layer.FFNPostNorm[:cfg.Hidden])); err != nil {
						return fmt.Errorf("qmat: upload layer %d FFN post-norm: %w", i, err)
					}
				}
			}
			if cfg.QKNorm {
				if len(layer.QNorm) < cfg.HeadDim || len(layer.KNorm) < cfg.HeadDim {
					return fmt.Errorf("qmat: device layer %d q/k norm weights are short", i)
				}
				if ls.qNorm, err = st.ctx.Upload(float32Bytes(layer.QNorm[:cfg.HeadDim])); err != nil {
					return fmt.Errorf("qmat: upload layer %d q norm: %w", i, err)
				}
				if ls.kNorm, err = st.ctx.Upload(float32Bytes(layer.KNorm[:cfg.HeadDim])); err != nil {
					return fmt.Errorf("qmat: upload layer %d k norm: %w", i, err)
				}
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
		committed = true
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

// DownloadDeviceKV reads one layer and KV head's K/V rows for positions
// [start, start+n) out of a sequence's device cache. The rows are returned in
// position order, one head-width row per position; it is the inverse of
// UploadDeviceKV and lets a host paged cache stay in sync with a device prefill.
func (g *GPU) DownloadDeviceKV(seq, layer, kvHead, start, n int) (k, v []float32, err error) {
	if n < 0 {
		return nil, nil, fmt.Errorf("qmat: device attention download %d positions", n)
	}
	if n == 0 {
		return nil, nil, nil
	}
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
		if kvHead < 0 || kvHead >= cfg.KVHeads {
			return fmt.Errorf("qmat: device attention kv head %d outside [0,%d)", kvHead, cfg.KVHeads)
		}
		if start < 0 || start+n > cfg.MaxPos {
			return fmt.Errorf("qmat: device attention download [%d,%d) outside the context %d",
				start, start+n, cfg.MaxPos)
		}
		ls := &st.attn.layers[layer]
		off := (((seq*cfg.KVHeads)+kvHead)*cfg.MaxPos + start) * cfg.HeadDim * 4
		size := n * cfg.HeadDim * 4
		outK := make([]float32, n*cfg.HeadDim)
		outV := make([]float32, n*cfg.HeadDim)
		if err := st.ctx.CopyFrom(ls.kKV.Slice(off, size), float32Bytes(outK)); err != nil {
			return fmt.Errorf("qmat: download K cache layer %d head %d: %w", layer, kvHead, err)
		}
		if err := st.ctx.CopyFrom(ls.vKV.Slice(off, size), float32Bytes(outV)); err != nil {
			return fmt.Errorf("qmat: download V cache layer %d head %d: %w", layer, kvHead, err)
		}
		k, v = outK, outV
		return nil
	})
	if err != nil {
		return nil, nil, err
	}
	return k, v, nil
}

// deviceAttentionKVBytes is the device memory the per-sequence K/V caches take: one K and one V
// buffer per layer.
func deviceAttentionKVBytes(cfg DeviceAttentionConfig, layers []DeviceAttentionLayer) uint64 {
	perLayer := uint64(cfg.MaxSeqs) * uint64(cfg.KVHeads) * uint64(cfg.MaxPos) *
		uint64(cfg.HeadDim) * 4 * 2
	return perLayer * uint64(len(layers))
}

// DeviceAttentionUse splits the device-attention estimate into its K/V cache and scratch parts
// so a load preflight can report them separately.
func DeviceAttentionUse(cfg DeviceAttentionConfig, layers []DeviceAttentionLayer) DeviceMemoryUse {
	kv := deviceAttentionKVBytes(cfg, layers)
	total := deviceAttentionBytes(cfg, layers)
	if total < kv {
		return DeviceMemoryUse{KV: kv}
	}
	return DeviceMemoryUse{KV: kv, Scratch: total - kv}
}

// deviceAttentionBytes estimates the device memory InitDeviceAttention allocates beyond the
// weights already uploaded: K/V caches, fixed scratch, norms/biases and final logits. It
// deliberately rounds up the hidden-row scratch rather than risking an undercount. Runtime
// prefill and batched-decode buffers grow after load; Shortfall keeps a fixed headroom for them
// rather than predicting each prompt's scratch.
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
	if !cfg.SkipFFN {
		need += 2 * ffn * 4 // gate/up scratch
		need += hidden * 4  // FFN down output
	}
	need += 3 * hidden * 4 // hidden, normed hidden, residual scratch
	need += 2 * uint64(cfg.Layers) * half * 4
	need += uint64(cfg.Heads) * uint64(cfg.MaxPos) * 4
	need += 2 * uint64(cfg.RopeDim/2) * 4
	if cfg.Final {
		need += uint64(cfg.VocabSize) * 4
	}
	if cfg.VocabShard {
		need += uint64(cfg.VocabCount) * 4 // local logits
		if !cfg.Final {
			need += uint64(cfg.VocabSize) * 4 // gathered logits
		}
	}
	if cfg.Final || cfg.VocabShard {
		need += hidden * 4 // output norm
	}
	for _, layer := range layers {
		qHeads := layer.QHeads
		if qHeads == 0 {
			qHeads = cfg.Heads
		}
		need += uint64(qHeads*cfg.HeadDim) * 4
		need += 2 * kvdim * 4
		need += 2 * hidden * 4
		if cfg.PostNorms {
			need += hidden * 4 // attention post-norm
			if !cfg.SkipFFN {
				need += hidden * 4 // FFN post-norm
			}
		}
		if cfg.QKNorm {
			need += 2 * uint64(cfg.HeadDim) * 4
		}
	}
	return need
}

// gateActivation returns the FFN gate activation kernel the config asks for.
func (st *gpuState) gateActivation() (*cuda.Kernel, *cuda.Kernel) {
	if st.attn.cfg.GELU {
		return st.attn.geluK, st.attn.geluRowsK
	}
	return st.attn.siluK, st.attn.siluRowsK
}

// postNormRows applies the layer's post-norm weight to every row of a sub-layer output before
// the residual add (rows=1 is the single-row case). It is a no-op when PostNorms is off, matching
// llama.postNorm's flag contract.
func (st *gpuState) postNormRows(v cuda.DevicePtr, weight *cuda.Buffer, rows int) error {
	if !st.attn.cfg.PostNorms {
		return nil
	}
	if weight == nil || weight.Size() == 0 {
		return fmt.Errorf("qmat: post-norm is enabled but the layer has no post-norm weight")
	}
	return st.batchRMSNorm(v, weight.Ptr(), v, rows, st.attn.cfg.Hidden)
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
			if err := st.rowRMSNorm(st.attn.xDev.Ptr(), ls.attnNorm.Ptr(), st.attn.xnDev.Ptr()); err != nil {
				return err
			}
			if err := fast.handle.SgemvRowMajor(uintptr(groupBuf.Ptr()), uintptr(st.attn.xnDev.Ptr()),
				uintptr(st.attn.qkvBuf.Ptr()), qdim+2*kvdim, cfg.Hidden); err != nil {
				return err
			}
			qkvPtr := st.attn.qkvBuf.Ptr()
			if err := st.rowQKVBias(qkvPtr, ls.qb.Ptr(), ls.kb.Ptr(), ls.vb.Ptr(), qdim, kvdim); err != nil {
				return err
			}
			if err := st.launchQKNorm(ls, qkvPtr, 1, cfg.Heads, cfg.KVHeads, cfg.HeadDim, qdim+2*kvdim); err != nil {
				return err
			}
			cosPtr := devOff(st.attn.ropeDev.Ptr(), l*half*4)
			sinPtr := devOff(st.attn.ropeDev.Ptr(), (cfg.Layers+l)*half*4)
			if err := st.rowRoPE(qkvPtr, cosPtr, sinPtr, qdim, cfg.Heads, cfg.KVHeads,
				cfg.HeadDim, cfg.RopeDim, cfg.NeoX); err != nil {
				return err
			}
			seqKVOff := seq * cfg.KVHeads * cfg.MaxPos * cfg.HeadDim * 4
			kCachePtr, vCachePtr := devOff(ls.kKV.Ptr(), seqKVOff), devOff(ls.vKV.Ptr(), seqKVOff)
			if err := st.rowKVAppend(qkvPtr, kCachePtr, vCachePtr, qdim, kvdim,
				cfg.KVHeads, cfg.HeadDim, cfg.MaxPos, pos); err != nil {
				return err
			}
			if err := st.rowAttention(qkvPtr, kCachePtr, vCachePtr,
				st.attn.scoresBuf.Ptr(), st.attn.attnBuf.Ptr(),
				cfg.Heads, cfg.KVHeads, cfg.HeadDim, cfg.MaxPos, pos,
				cfg.Heads/cfg.KVHeads, 0, ls.window); err != nil {
				return err
			}
			if err := fast.handle.SgemvRowMajor(uintptr(oBuf.Ptr()), uintptr(st.attn.attnBuf.Ptr()),
				uintptr(st.attn.oBuf.Ptr()), cfg.Hidden, qdim); err != nil {
				return err
			}
			if err := st.postNormRows(st.attn.oBuf.Ptr(), &ls.attnPostNorm, 1); err != nil {
				return err
			}
			if err := residualOneRow(st, fast, st.attn.xDev.Ptr(), st.attn.oBuf.Ptr(), cfg.Hidden); err != nil {
				return err
			}
			if !cfg.SkipFFN {
				// FFN norm, gate/up, SiLU, down, residual.
				if err := st.rowRMSNorm(st.attn.xDev.Ptr(), ls.ffnNorm.Ptr(), st.attn.xnDev.Ptr()); err != nil {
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
				gateK, _ := st.gateActivation()
				siluPtr, ffnArg := st.attn.ffnBuf.Ptr(), int32(ls.ffn)
				if err := gateK.LaunchOn(fast.stream,
					cuda.Dim3{X: uint32((ls.ffn + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
					[]unsafe.Pointer{unsafe.Pointer(&siluPtr), unsafe.Pointer(&ffnArg)}); err != nil {
					return err
				}
				if err := fast.handle.SgemvRowMajor(uintptr(downBuf.Ptr()), uintptr(st.attn.ffnBuf.Ptr()),
					uintptr(st.attn.ffnOutBuf.Ptr()), cfg.Hidden, ls.ffn); err != nil {
					return err
				}
				if err := st.postNormRows(st.attn.ffnOutBuf.Ptr(), &ls.ffnPostNorm, 1); err != nil {
					return err
				}
				if err := residualOneRow(st, fast, st.attn.xDev.Ptr(), st.attn.ffnOutBuf.Ptr(), cfg.Hidden); err != nil {
					return err
				}
			}
		}
		if st.attn.final {
			// Final norm and lm_head, then one download of the logits.
			if err := st.rowRMSNorm(st.attn.xDev.Ptr(), st.attn.outputNorm.Ptr(), st.attn.xnDev.Ptr()); err != nil {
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
			if err := st.batchRMSNorm(b.x.Ptr(), ls.attnNorm.Ptr(), b.xn.Ptr(), n, cfg.Hidden); err != nil {
				return err
			}
			if err := gemmRows(fast.handle, groupBuf.Ptr(), b.xn.Ptr(), b.qkv.Ptr(), n, qkvStride, cfg.Hidden); err != nil {
				return err
			}
			qkvPtr := b.qkv.Ptr()
			if err := st.batchQKVBias(qkvPtr, ls.qb.Ptr(), ls.kb.Ptr(), ls.vb.Ptr(), n, qdim, kvdim); err != nil {
				return err
			}
			if err := st.launchQKNorm(ls, qkvPtr, n, cfg.Heads, cfg.KVHeads, cfg.HeadDim, qkvStride); err != nil {
				return err
			}
			cosPtr := devOff(b.rope.Ptr(), l*perLayer*4)
			sinPtr := devOff(cosPtr, n*half*4)
			if err := st.batchRoPE(qkvPtr, cosPtr, sinPtr, n, cfg.Heads, cfg.KVHeads,
				cfg.HeadDim, cfg.RopeDim, qkvStride, cfg.NeoX); err != nil {
				return err
			}
			kCacheBase, vCacheBase := ls.kKV.Ptr(), ls.vKV.Ptr()
			seqsPtr, posesPtr, nposPtr := b.seqMeta.Ptr(), b.posMeta.Ptr(), b.nposMeta.Ptr()
			if err := st.batchKVAppend(qkvPtr, kCacheBase, vCacheBase, seqsPtr, posesPtr,
				n, qkvStride, qdim, cfg.KVHeads, cfg.HeadDim, cfg.MaxPos); err != nil {
				return err
			}
			if err := st.batchAttention(qkvPtr, kCacheBase, vCacheBase, b.scores.Ptr(), b.attn.Ptr(),
				seqsPtr, nposPtr, n, qkvStride, cfg.Heads, cfg.KVHeads, cfg.HeadDim, cfg.MaxPos,
				cfg.Heads/cfg.KVHeads, 0, ls.window); err != nil {
				return err
			}
			if err := gemmRows(fast.handle, oBuf.Ptr(), b.attn.Ptr(), b.partial.Ptr(), n, cfg.Hidden, qdim); err != nil {
				return err
			}
			if err := st.postNormRows(b.partial.Ptr(), &ls.attnPostNorm, n); err != nil {
				return err
			}
			if err := residualRows(st, fast, b.x.Ptr(), b.partial.Ptr(), n*cfg.Hidden); err != nil {
				return err
			}
			if !cfg.SkipFFN {
				if err := st.batchRMSNorm(b.x.Ptr(), ls.ffnNorm.Ptr(), b.xn.Ptr(), n, cfg.Hidden); err != nil {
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
				rowsArg := int32(n)
				gateUpPtr, gatePtr := b.gateUp.Ptr(), b.gate.Ptr()
				ffnArg := int32(ls.ffn)
				_, gateRowsK := st.gateActivation()
				if err := gateRowsK.LaunchOn(fast.stream,
					cuda.Dim3{X: uint32((n*ls.ffn + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
					[]unsafe.Pointer{unsafe.Pointer(&gateUpPtr), unsafe.Pointer(&gatePtr),
						unsafe.Pointer(&rowsArg), unsafe.Pointer(&ffnArg)}); err != nil {
					return err
				}
				if err := gemmRows(fast.handle, downBuf.Ptr(), b.gate.Ptr(), b.partial.Ptr(), n, cfg.Hidden, ls.ffn); err != nil {
					return err
				}
				if err := st.postNormRows(b.partial.Ptr(), &ls.ffnPostNorm, n); err != nil {
					return err
				}
				if err := residualRows(st, fast, b.x.Ptr(), b.partial.Ptr(), n*cfg.Hidden); err != nil {
					return err
				}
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
		if err := st.batchRMSNorm(b.x.Ptr(), st.attn.outputNorm.Ptr(), b.xn.Ptr(), n, cfg.Hidden); err != nil {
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
		g.launches.Add(uint64(13*cfg.Layers + 2))
		g.rows.Add(uint64(cfg.Hidden * n))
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
		for _, buf := range []cuda.Buffer{ls.qb, ls.kb, ls.vb, ls.attnNorm, ls.ffnNorm, ls.attnPostNorm, ls.ffnPostNorm, ls.qNorm, ls.kNorm, ls.kKV, ls.vKV} {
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
