package qmat

import (
	"errors"
	"fmt"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
)

// DeviceAttentionConfig describes the single-sequence device attention shape. It is independent
// of the projection fast state because the KV cache and attention kernels need the head layout.
type DeviceAttentionConfig struct {
	Layers  int
	Hidden  int
	Heads   int
	KVHeads int
	HeadDim int
	RopeDim int
	FFN     int
	MaxPos  int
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
	QBias  []float32
	KBias  []float32
	VBias  []float32
}

type deviceAttentionState struct {
	cfg      DeviceAttentionConfig
	module   *cuda.Module
	qkvBiasK *cuda.Kernel
	ropeK    *cuda.Kernel
	appendK  *cuda.Kernel
	attnK    *cuda.Kernel
	siluK    *cuda.Kernel

	layers []deviceAttentionLayerState

	qkvBuf    cuda.Buffer
	attnBuf   cuda.Buffer
	oBuf      cuda.Buffer
	ffnBuf    cuda.Buffer
	ffnOutBuf cuda.Buffer
	scoresBuf cuda.Buffer
	cosBuf    cuda.Buffer
	sinBuf    cuda.Buffer
	cosPin    cuda.HostBuffer
	sinPin    cuda.HostBuffer
	kvPin     cuda.HostBuffer
}

type deviceAttentionLayerState struct {
	qkv    *FastGroup
	o      *Matrix
	gateUp *FastGroup
	down   *Matrix
	qb     cuda.Buffer
	kb     cuda.Buffer
	vb     cuda.Buffer
	kKV    cuda.Buffer
	vKV    cuda.Buffer
}

// InitDeviceAttention loads the attention PTX and allocates the device KV cache for a single
// sequence. It must run after the projection fast uploads; QKV groups and O matrices are looked
// up in that state, so it does not copy weights again.
func (g *GPU) InitDeviceAttention(cfg DeviceAttentionConfig, layers []DeviceAttentionLayer) error {
	if cfg.Layers <= 0 || cfg.Hidden <= 0 || cfg.Heads <= 0 || cfg.KVHeads <= 0 ||
		cfg.HeadDim <= 0 || cfg.RopeDim <= 0 || cfg.FFN <= 0 || cfg.MaxPos <= 0 ||
		cfg.MaxSeqs <= 0 || cfg.Scale <= 0 {
		return fmt.Errorf("qmat: device attention config has a non-positive dimension: %+v", cfg)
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
			{"rope_qk", &state.ropeK},
			{"kv_append", &state.appendK},
			{"attention_decode", &state.attnK},
			{"silu_mul", &state.siluK},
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
			ls := deviceAttentionLayerState{qkv: layer.QKV, o: layer.O, gateUp: layer.GateUp, down: layer.Down}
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
			if ls.qb, err = uploadBias(layer.QBias, qdim, "q bias"); err != nil {
				return err
			}
			if ls.kb, err = uploadBias(layer.KBias, kvdim, "k bias"); err != nil {
				return err
			}
			if ls.vb, err = uploadBias(layer.VBias, kvdim, "v bias"); err != nil {
				return err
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
		if err := st.attn.attnK.LaunchOn(fast.stream,
			cuda.Dim3{X: uint32(cfg.Heads), Y: 1, Z: 1},
			cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{
				unsafe.Pointer(&attnQPtr), unsafe.Pointer(&attnKPtr), unsafe.Pointer(&attnVPtr),
				unsafe.Pointer(&scoresPtr), unsafe.Pointer(&outPtr),
				unsafe.Pointer(&headsArg3), unsafe.Pointer(&kvHeadsArg3), unsafe.Pointer(&headDimArg3),
				unsafe.Pointer(&maxPosArg3), unsafe.Pointer(&nposArg), unsafe.Pointer(&groupArg),
				unsafe.Pointer(&scaleArg),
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
			uintptr(st.attn.ffnBuf.Ptr()), 2*cfg.FFN, cfg.Hidden); err != nil {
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
			uintptr(st.attn.ffnOutBuf.Ptr()), cfg.Hidden, cfg.FFN); err != nil {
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
	for _, buf := range []cuda.Buffer{st.qkvBuf, st.attnBuf, st.oBuf, st.ffnBuf, st.ffnOutBuf, st.scoresBuf, st.cosBuf, st.sinBuf} {
		if buf.Size() > 0 {
			if err := ctx.Free(buf); err != nil {
				errs = append(errs, err)
			}
		}
	}
	for _, ls := range st.layers {
		for _, buf := range []cuda.Buffer{ls.qb, ls.kb, ls.vb, ls.kKV, ls.vKV} {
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
