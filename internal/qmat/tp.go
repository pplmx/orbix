package qmat

import (
	"fmt"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/nccl"
)

// DeviceTPLayer runs one layer's replicated attention and local FFN shard on one tensor-parallel
// rank. It returns the post-attention hidden row (mid) and this rank's FFN partial sum; the caller
// adds the partials across ranks and uses mid once. No final norm or lm_head runs here.
func (g *GPU) DeviceTPLayer(seq, layer, pos int, x, cos, sin []float32) (mid, partial []float32, err error) {
	err = g.dispatch(func(st *gpuState) error {
		if st.attn == nil {
			return fmt.Errorf("qmat: device TP is not initialized")
		}
		cfg := st.attn.cfg
		if seq < 0 || seq >= cfg.MaxSeqs {
			return fmt.Errorf("qmat: device TP sequence %d outside [0,%d)", seq, cfg.MaxSeqs)
		}
		if layer < 0 || layer >= len(st.attn.layers) {
			return fmt.Errorf("qmat: device TP layer %d outside [0,%d)", layer, len(st.attn.layers))
		}
		if pos < 0 || pos >= cfg.MaxPos {
			return fmt.Errorf("qmat: device TP position %d outside [0,%d)", pos, cfg.MaxPos)
		}
		if len(x) < cfg.Hidden || len(cos) < cfg.RopeDim/2 || len(sin) < cfg.RopeDim/2 {
			return fmt.Errorf("qmat: device TP input/rope is short")
		}
		if err := st.fast.ensureX(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		if err := st.fast.ensureOut(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		copy(st.fast.xPin.Float32s()[:cfg.Hidden], x[:cfg.Hidden])
		if err := st.ctx.CopyToAsync(st.fast.stream, st.attn.xDev, st.fast.xPin, cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: upload TP hidden: %w", err)
		}
		if err := st.tpAttention(seq, layer, pos, cos, sin); err != nil {
			return err
		}
		if err := st.ctx.CopyFromAsync(st.fast.stream, st.attn.tpMidPin, st.attn.xDev, cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: download TP mid: %w", err)
		}
		if err := st.tpFFN(layer); err != nil {
			return err
		}
		if err := st.ctx.CopyFromAsync(st.fast.stream, st.attn.tpPartialPin, st.attn.ffnOutBuf, cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: download TP partial: %w", err)
		}
		if err := st.fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync TP stream: %w", err)
		}
		mid = append([]float32(nil), st.attn.tpMidPin.Float32s()[:cfg.Hidden]...)
		partial = append([]float32(nil), st.attn.tpPartialPin.Float32s()[:cfg.Hidden]...)
		g.calls.Add(1)
		g.launches.Add(uint64(12*1 + 2))
		g.rows.Add(uint64(cfg.Hidden))
		return nil
	})
	if err != nil {
		return nil, nil, err
	}
	return mid, partial, nil
}

// DeviceTPFinish runs the final norm and lm_head for a TP rank that owns them.
func (g *GPU) DeviceTPFinish(x []float32) ([]float32, error) {
	out := make([]float32, 0)
	err := g.dispatch(func(st *gpuState) error {
		if st.attn == nil || !st.attn.cfg.Final {
			return fmt.Errorf("qmat: device TP finish is not initialized on a final rank")
		}
		cfg := st.attn.cfg
		if len(x) < cfg.Hidden {
			return fmt.Errorf("qmat: TP finish input has %d values, need %d", len(x), cfg.Hidden)
		}
		lmBuf, ok := st.fast.mats[cfg.LMHead]
		if !ok {
			return fmt.Errorf("qmat: TP lm_head disappeared")
		}
		if err := st.fast.ensureX(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		if err := st.fast.ensureOut(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		copy(st.fast.xPin.Float32s()[:cfg.Hidden], x[:cfg.Hidden])
		if err := st.ctx.CopyToAsync(st.fast.stream, st.attn.xDev, st.fast.xPin, cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: upload TP finish hidden: %w", err)
		}
		hiddenArg := int32(cfg.Hidden)
		epsArg := cfg.Epsilon
		in, wt, on := st.attn.xDev, st.attn.outputNorm, st.attn.xnDev
		if err := st.attn.rmsK.LaunchOn(st.fast.stream, cuda.Dim3{X: 1, Y: 1, Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&wt), unsafe.Pointer(&on),
				unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
			return err
		}
		if err := st.fast.handle.SgemvRowMajor(uintptr(lmBuf.Ptr()), uintptr(st.attn.xnDev.Ptr()),
			uintptr(st.attn.logitsDev.Ptr()), cfg.VocabSize, cfg.Hidden); err != nil {
			return err
		}
		if err := st.ctx.CopyFromAsync(st.fast.stream, st.attn.logitsPin, st.attn.logitsDev, cfg.VocabSize*4); err != nil {
			return fmt.Errorf("qmat: download TP logits: %w", err)
		}
		if err := st.fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync TP finish: %w", err)
		}
		out = append([]float32(nil), st.attn.logitsPin.Float32s()[:cfg.VocabSize]...)
		g.calls.Add(1)
		g.launches.Add(2)
		g.rows.Add(uint64(cfg.Hidden))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// tpAttention is the replicated attention half of a TP layer: norm, qkv, bias, RoPE, KV append,
// attention, output projection and the attention residual. The hidden stays in xDev.
func (st *gpuState) tpAttention(seq, layer, pos int, cos, sin []float32) error {
	cfg := st.attn.cfg
	fast := st.fast
	ls := &st.attn.layers[layer]
	groupBuf, ok := fast.groups[ls.qkv]
	if !ok {
		return fmt.Errorf("qmat: TP layer %d qkv group disappeared", layer)
	}
	oBuf, ok := fast.mats[ls.o]
	if !ok {
		return fmt.Errorf("qmat: TP layer %d output matrix disappeared", layer)
	}
	qdim, kvdim := cfg.Heads*cfg.HeadDim, cfg.KVHeads*cfg.HeadDim
	hiddenArg := int32(cfg.Hidden)
	epsArg := cfg.Epsilon
	// attention RMSNorm xDev -> xnDev
	in, wt, on := st.attn.xDev, ls.attnNorm, st.attn.xnDev
	if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: 1, Y: 1, Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&wt), unsafe.Pointer(&on),
			unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
		return err
	}
	if err := fast.handle.SgemvRowMajor(uintptr(groupBuf.Ptr()), uintptr(st.attn.xnDev.Ptr()),
		uintptr(st.attn.qkvBuf.Ptr()), qdim+2*kvdim, cfg.Hidden); err != nil {
		return err
	}
	qkvPtr := st.attn.qkvBuf.Ptr()
	qbPtr, kbPtr, vbPtr := ls.qb.Ptr(), ls.kb.Ptr(), ls.vb.Ptr()
	qdimArg, kvdimArg := int32(qdim), int32(kvdim)
	if err := st.attn.qkvBiasK.LaunchOn(fast.stream,
		cuda.Dim3{X: uint32((qdim + 2*kvdim + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&qbPtr), unsafe.Pointer(&kbPtr), unsafe.Pointer(&vbPtr),
			unsafe.Pointer(&qdimArg), unsafe.Pointer(&kvdimArg)}); err != nil {
		return err
	}
	copy(st.attn.cosPin.Float32s()[:len(cos)], cos)
	copy(st.attn.sinPin.Float32s()[:len(sin)], sin)
	half := cfg.RopeDim / 2
	if err := st.ctx.CopyToAsync(fast.stream, st.attn.cosBuf, st.attn.cosPin, half*4); err != nil {
		return err
	}
	if err := st.ctx.CopyToAsync(fast.stream, st.attn.sinBuf, st.attn.sinPin, half*4); err != nil {
		return err
	}
	qPtr := qkvPtr
	kPtr := devOff(qPtr, qdim*4)
	cosPtr, sinPtr := st.attn.cosBuf.Ptr(), st.attn.sinBuf.Ptr()
	headsArg, kvHeadsArg := int32(cfg.Heads), int32(cfg.KVHeads)
	headDimArg, ropeDimArg := int32(cfg.HeadDim), int32(cfg.RopeDim)
	neoxArg := int32(0)
	if cfg.NeoX {
		neoxArg = 1
	}
	if err := st.attn.ropeK.LaunchOn(fast.stream,
		cuda.Dim3{X: uint32(((cfg.Heads+cfg.KVHeads)*half + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qPtr), unsafe.Pointer(&kPtr), unsafe.Pointer(&cosPtr), unsafe.Pointer(&sinPtr),
			unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg), unsafe.Pointer(&headDimArg), unsafe.Pointer(&ropeDimArg), unsafe.Pointer(&neoxArg)}); err != nil {
		return err
	}
	seqKVOff := seq * cfg.KVHeads * cfg.MaxPos * cfg.HeadDim * 4
	kCachePtr, vCachePtr := devOff(ls.kKV.Ptr(), seqKVOff), devOff(ls.vKV.Ptr(), seqKVOff)
	appendKPtr, appendVPtr := kPtr, devOff(qPtr, (qdim+kvdim)*4)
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
	if err := st.attn.residualK.LaunchOn(fast.stream,
		cuda.Dim3{X: uint32((cfg.Hidden + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&oPtr), unsafe.Pointer(&hiddenArg)}); err != nil {
		return err
	}
	return nil
}

// tpFFN runs the local FFN shard: ffnNorm, local gate/up, local SiLU/mul and local down. The
// result stays in ffnOutBuf; the caller downloads it and all-reduces across ranks.
func (st *gpuState) tpFFN(layer int) error {
	cfg := st.attn.cfg
	fast := st.fast
	ls := &st.attn.layers[layer]
	gateBuf, ok := fast.groups[ls.gateUp]
	if !ok {
		return fmt.Errorf("qmat: TP layer %d gate/up shard disappeared", layer)
	}
	downBuf, ok := fast.mats[ls.down]
	if !ok {
		return fmt.Errorf("qmat: TP layer %d down shard disappeared", layer)
	}
	hiddenArg := int32(cfg.Hidden)
	epsArg := cfg.Epsilon
	in, wt, on := st.attn.xDev, ls.ffnNorm, st.attn.xnDev
	if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: 1, Y: 1, Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&wt), unsafe.Pointer(&on),
			unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
		return err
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
	return nil
}

// DeviceTPAttention runs the local q-head attention half of a TP layer: only the local q rows are
// projected, the full KV is appended, attention runs over the local heads, and the local o
// columns produce this rank's partial hidden. No residual is applied here.
func (g *GPU) DeviceTPAttention(seq, layer, pos int, x, cos, sin []float32) (partial []float32, err error) {
	err = g.dispatch(func(st *gpuState) error {
		if st.attn == nil {
			return fmt.Errorf("qmat: device TP attention is not initialized")
		}
		cfg := st.attn.cfg
		if seq < 0 || seq >= cfg.MaxSeqs {
			return fmt.Errorf("qmat: TP attention sequence %d outside [0,%d)", seq, cfg.MaxSeqs)
		}
		if layer < 0 || layer >= len(st.attn.layers) {
			return fmt.Errorf("qmat: TP attention layer %d outside [0,%d)", layer, len(st.attn.layers))
		}
		if pos < 0 || pos >= cfg.MaxPos || len(x) < cfg.Hidden {
			return fmt.Errorf("qmat: TP attention position/input outside its buffer")
		}
		fast := st.fast
		if err := fast.ensureX(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		if err := fast.ensureOut(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		copy(fast.xPin.Float32s()[:cfg.Hidden], x[:cfg.Hidden])
		if err := st.ctx.CopyToAsync(fast.stream, st.attn.xDev, fast.xPin, cfg.Hidden*4); err != nil {
			return err
		}
		if err := st.tpAttentionLocal(seq, layer, pos, cos, sin); err != nil {
			return err
		}
		if err := st.ctx.CopyFromAsync(fast.stream, st.attn.tpPartialPin, st.attn.oBuf, cfg.Hidden*4); err != nil {
			return err
		}
		if err := fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync TP attention: %w", err)
		}
		partial = append([]float32(nil), st.attn.tpPartialPin.Float32s()[:cfg.Hidden]...)
		g.calls.Add(1)
		g.launches.Add(8)
		g.rows.Add(uint64(cfg.Hidden))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return partial, nil
}

// DeviceTPFFN runs the local FFN shard on a supplied hidden row and returns its partial hidden.
func (g *GPU) DeviceTPFFN(layer int, x []float32) (partial []float32, err error) {
	err = g.dispatch(func(st *gpuState) error {
		if st.attn == nil {
			return fmt.Errorf("qmat: device TP FFN is not initialized")
		}
		cfg := st.attn.cfg
		if layer < 0 || layer >= len(st.attn.layers) {
			return fmt.Errorf("qmat: TP FFN layer %d outside [0,%d)", layer, len(st.attn.layers))
		}
		if len(x) < cfg.Hidden {
			return fmt.Errorf("qmat: TP FFN input has %d values, need %d", len(x), cfg.Hidden)
		}
		fast := st.fast
		if err := fast.ensureX(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		if err := fast.ensureOut(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		copy(fast.xPin.Float32s()[:cfg.Hidden], x[:cfg.Hidden])
		if err := st.ctx.CopyToAsync(fast.stream, st.attn.xDev, fast.xPin, cfg.Hidden*4); err != nil {
			return err
		}
		if err := st.tpFFN(layer); err != nil {
			return err
		}
		if err := st.ctx.CopyFromAsync(fast.stream, st.attn.tpPartialPin, st.attn.ffnOutBuf, cfg.Hidden*4); err != nil {
			return err
		}
		if err := fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync TP FFN: %w", err)
		}
		partial = append([]float32(nil), st.attn.tpPartialPin.Float32s()[:cfg.Hidden]...)
		g.calls.Add(1)
		g.launches.Add(4)
		g.rows.Add(uint64(cfg.Hidden))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return partial, nil
}

// tpAttentionLocal is tpAttention for one rank's q-head slice. The qkv group is
// [local q | full k | full v]; attention maps local head h to global qStart+h for GQA.
func (st *gpuState) tpAttentionLocal(seq, layer, pos int, cos, sin []float32) error {
	cfg := st.attn.cfg
	fast := st.fast
	ls := &st.attn.layers[layer]
	groupBuf, ok := fast.groups[ls.qkv]
	if !ok {
		return fmt.Errorf("qmat: TP layer %d qkv group disappeared", layer)
	}
	oBuf, ok := fast.mats[ls.o]
	if !ok {
		return fmt.Errorf("qmat: TP layer %d o shard disappeared", layer)
	}
	qdim := ls.qHeads * cfg.HeadDim
	kvdim := cfg.KVHeads * cfg.HeadDim
	hiddenArg := int32(cfg.Hidden)
	epsArg := cfg.Epsilon
	in, wt, on := st.attn.xDev, ls.attnNorm, st.attn.xnDev
	if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: 1, Y: 1, Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&wt), unsafe.Pointer(&on),
			unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
		return err
	}
	if err := fast.handle.SgemvRowMajor(uintptr(groupBuf.Ptr()), uintptr(st.attn.xnDev.Ptr()),
		uintptr(st.attn.qkvBuf.Ptr()), qdim+2*kvdim, cfg.Hidden); err != nil {
		return err
	}
	qkvPtr := st.attn.qkvBuf.Ptr()
	qbPtr, kbPtr, vbPtr := ls.qb.Ptr(), ls.kb.Ptr(), ls.vb.Ptr()
	qdimArg, kvdimArg := int32(qdim), int32(kvdim)
	if err := st.attn.qkvBiasK.LaunchOn(fast.stream,
		cuda.Dim3{X: uint32((qdim + 2*kvdim + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&qbPtr), unsafe.Pointer(&kbPtr), unsafe.Pointer(&vbPtr),
			unsafe.Pointer(&qdimArg), unsafe.Pointer(&kvdimArg)}); err != nil {
		return err
	}
	copy(st.attn.cosPin.Float32s()[:len(cos)], cos)
	copy(st.attn.sinPin.Float32s()[:len(sin)], sin)
	half := cfg.RopeDim / 2
	if err := st.ctx.CopyToAsync(fast.stream, st.attn.cosBuf, st.attn.cosPin, half*4); err != nil {
		return err
	}
	if err := st.ctx.CopyToAsync(fast.stream, st.attn.sinBuf, st.attn.sinPin, half*4); err != nil {
		return err
	}
	qPtr := qkvPtr
	kPtr := devOff(qPtr, qdim*4)
	cosPtr, sinPtr := st.attn.cosBuf.Ptr(), st.attn.sinBuf.Ptr()
	qHeadsArg, kvHeadsArg := int32(ls.qHeads), int32(cfg.KVHeads)
	headDimArg, ropeDimArg := int32(cfg.HeadDim), int32(cfg.RopeDim)
	neoxArg := int32(0)
	if cfg.NeoX {
		neoxArg = 1
	}
	if err := st.attn.ropeK.LaunchOn(fast.stream,
		cuda.Dim3{X: uint32(((ls.qHeads+cfg.KVHeads)*half + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qPtr), unsafe.Pointer(&kPtr), unsafe.Pointer(&cosPtr), unsafe.Pointer(&sinPtr),
			unsafe.Pointer(&qHeadsArg), unsafe.Pointer(&kvHeadsArg), unsafe.Pointer(&headDimArg), unsafe.Pointer(&ropeDimArg), unsafe.Pointer(&neoxArg)}); err != nil {
		return err
	}
	seqKVOff := seq * cfg.KVHeads * cfg.MaxPos * cfg.HeadDim * 4
	kCachePtr, vCachePtr := devOff(ls.kKV.Ptr(), seqKVOff), devOff(ls.vKV.Ptr(), seqKVOff)
	appendKPtr, appendVPtr := kPtr, devOff(qPtr, (qdim+kvdim)*4)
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
	headsArg3, kvHeadsArg3, headDimArg3 := int32(ls.qHeads), int32(cfg.KVHeads), int32(cfg.HeadDim)
	maxPosArg3, nposArg, groupArg := int32(cfg.MaxPos), int32(pos+1), int32(cfg.Heads/cfg.KVHeads)
	scaleArg := cfg.Scale
	qStartArg := int32(ls.qStart)
	if err := st.attn.attnK.LaunchOn(fast.stream,
		cuda.Dim3{X: uint32(ls.qHeads), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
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
	return nil
}

// InitNCCL creates this rank's NCCL communicator on the worker that owns the CUDA context.
// Every rank must call it concurrently with the same id; the caller dispatches all ranks at once.
func (g *GPU) InitNCCL(rank, nranks int, id nccl.UniqueID) error {
	return g.dispatch(func(st *gpuState) error {
		if st.nccl != nil {
			return fmt.Errorf("qmat: NCCL communicator is already initialized")
		}
		comm, err := nccl.InitRank(nranks, rank, id)
		if err != nil {
			return err
		}
		if err := st.ctx.MakeCurrent(); err != nil {
			_ = comm.Close()
			return err
		}
		st.nccl = comm
		return nil
	})
}

// DeviceTPAttentionNCCL runs the local q-head attention and all-reduces its o partial in-place on
// the device. When x is non-nil it is uploaded first (the first layer of a token); later layers
// leave the hidden row resident in xDev. The attention residual is applied on the device.
func (g *GPU) DeviceTPAttentionNCCL(seq, layer, pos int, x, cos, sin []float32) error {
	return g.dispatch(func(st *gpuState) error {
		if st.attn == nil || st.nccl == nil {
			return fmt.Errorf("qmat: device TP attention/NCCL is not initialized")
		}
		cfg := st.attn.cfg
		fast := st.fast
		if x != nil {
			if len(x) < cfg.Hidden {
				return fmt.Errorf("qmat: TP input has %d values, need %d", len(x), cfg.Hidden)
			}
			if err := fast.ensureX(st.ctx, cfg.Hidden); err != nil {
				return err
			}
			copy(fast.xPin.Float32s()[:cfg.Hidden], x[:cfg.Hidden])
			if err := st.ctx.CopyToAsync(fast.stream, st.attn.xDev, fast.xPin, cfg.Hidden*4); err != nil {
				return err
			}
		}
		if err := st.tpAttentionLocal(seq, layer, pos, cos, sin); err != nil {
			return err
		}
		if err := st.nccl.AllReduce(uintptr(st.attn.oBuf.Ptr()), cfg.Hidden, fast.stream.Handle()); err != nil {
			return err
		}
		if err := st.ctx.MakeCurrent(); err != nil {
			return err
		}
		xPtr, oPtr := st.attn.xDev.Ptr(), st.attn.oBuf.Ptr()
		hiddenArg := int32(cfg.Hidden)
		if err := st.attn.residualK.LaunchOn(fast.stream,
			cuda.Dim3{X: uint32((cfg.Hidden + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&oPtr), unsafe.Pointer(&hiddenArg)}); err != nil {
			return err
		}
		if err := fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync NCCL attention: %w", err)
		}
		g.calls.Add(1)
		g.launches.Add(9)
		g.rows.Add(uint64(cfg.Hidden))
		return nil
	})
}

// DeviceTPFFNNCCL runs the local FFN shard, all-reduces its partial on the device, and applies the
// FFN residual to the resident hidden.
func (g *GPU) DeviceTPFFNNCCL(layer int) error {
	return g.dispatch(func(st *gpuState) error {
		if st.attn == nil || st.nccl == nil {
			return fmt.Errorf("qmat: device TP FFN/NCCL is not initialized")
		}
		cfg := st.attn.cfg
		fast := st.fast
		if err := st.tpFFN(layer); err != nil {
			return err
		}
		if err := st.nccl.AllReduce(uintptr(st.attn.ffnOutBuf.Ptr()), cfg.Hidden, fast.stream.Handle()); err != nil {
			return err
		}
		if err := st.ctx.MakeCurrent(); err != nil {
			return err
		}
		xPtr, fPtr := st.attn.xDev.Ptr(), st.attn.ffnOutBuf.Ptr()
		hiddenArg := int32(cfg.Hidden)
		if err := st.attn.residualK.LaunchOn(fast.stream,
			cuda.Dim3{X: uint32((cfg.Hidden + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&fPtr), unsafe.Pointer(&hiddenArg)}); err != nil {
			return err
		}
		if err := fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync NCCL FFN: %w", err)
		}
		g.calls.Add(1)
		g.launches.Add(5)
		g.rows.Add(uint64(cfg.Hidden))
		return nil
	})
}

// DeviceTPFinishDevice runs the final norm and lm_head over the resident xDev and downloads logits.
func (g *GPU) DeviceTPFinishDevice() ([]float32, error) {
	out := make([]float32, 0)
	err := g.dispatch(func(st *gpuState) error {
		if st.attn == nil || !st.attn.cfg.Final {
			return fmt.Errorf("qmat: device TP finish is not initialized on a final rank")
		}
		cfg := st.attn.cfg
		lmBuf, ok := st.fast.mats[cfg.LMHead]
		if !ok {
			return fmt.Errorf("qmat: TP lm_head disappeared")
		}
		hiddenArg := int32(cfg.Hidden)
		epsArg := cfg.Epsilon
		in, wt, on := st.attn.xDev, st.attn.outputNorm, st.attn.xnDev
		if err := st.attn.rmsK.LaunchOn(st.fast.stream, cuda.Dim3{X: 1, Y: 1, Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&wt), unsafe.Pointer(&on),
				unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
			return err
		}
		if err := st.fast.handle.SgemvRowMajor(uintptr(lmBuf.Ptr()), uintptr(st.attn.xnDev.Ptr()),
			uintptr(st.attn.logitsDev.Ptr()), cfg.VocabSize, cfg.Hidden); err != nil {
			return err
		}
		if err := st.ctx.CopyFromAsync(st.fast.stream, st.attn.logitsPin, st.attn.logitsDev, cfg.VocabSize*4); err != nil {
			return fmt.Errorf("qmat: download TP logits: %w", err)
		}
		if err := st.fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync TP finish: %w", err)
		}
		out = append([]float32(nil), st.attn.logitsPin.Float32s()[:cfg.VocabSize]...)
		g.calls.Add(1)
		g.launches.Add(2)
		g.rows.Add(uint64(cfg.Hidden))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// DeviceDCPAttentionNCCL runs one rank's local KV-head attention and all-reduces the o partial
// across the DCP ranks. The rank's q heads are all mapped to its one local KV head, so the local
// attention group is the local q-head count.
func (g *GPU) DeviceDCPAttentionNCCL(seq, layer, pos int, x, cos, sin []float32) error {
	return g.dispatch(func(st *gpuState) error {
		if st.attn == nil || st.nccl == nil {
			return fmt.Errorf("qmat: device DCP attention/NCCL is not initialized")
		}
		cfg := st.attn.cfg
		fast := st.fast
		if x != nil {
			if len(x) < cfg.Hidden {
				return fmt.Errorf("qmat: DCP input has %d values, need %d", len(x), cfg.Hidden)
			}
			if err := fast.ensureX(st.ctx, cfg.Hidden); err != nil {
				return err
			}
			copy(fast.xPin.Float32s()[:cfg.Hidden], x[:cfg.Hidden])
			if err := st.ctx.CopyToAsync(fast.stream, st.attn.xDev, fast.xPin, cfg.Hidden*4); err != nil {
				return err
			}
		}
		if err := st.tpAttentionLocal(seq, layer, pos, cos, sin); err != nil {
			return err
		}
		if err := st.nccl.AllReduce(uintptr(st.attn.oBuf.Ptr()), cfg.Hidden, fast.stream.Handle()); err != nil {
			return err
		}
		if err := st.ctx.MakeCurrent(); err != nil {
			return err
		}
		xPtr, oPtr := st.attn.xDev.Ptr(), st.attn.oBuf.Ptr()
		hiddenArg := int32(cfg.Hidden)
		if err := st.attn.residualK.LaunchOn(fast.stream,
			cuda.Dim3{X: uint32((cfg.Hidden + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&oPtr), unsafe.Pointer(&hiddenArg)}); err != nil {
			return err
		}
		if err := fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync DCP attention: %w", err)
		}
		g.calls.Add(1)
		g.launches.Add(9)
		g.rows.Add(uint64(cfg.Hidden))
		return nil
	})
}

// DeviceDCPFFN runs the replicated full FFN on the resident hidden and applies its residual. DCP
// does not shard the FFN, so there is no collective here.
func (g *GPU) DeviceDCPFFN(layer int) error {
	return g.dispatch(func(st *gpuState) error {
		if st.attn == nil {
			return fmt.Errorf("qmat: device DCP FFN is not initialized")
		}
		cfg := st.attn.cfg
		fast := st.fast
		if err := st.tpFFN(layer); err != nil {
			return err
		}
		xPtr, fPtr := st.attn.xDev.Ptr(), st.attn.ffnOutBuf.Ptr()
		hiddenArg := int32(cfg.Hidden)
		if err := st.attn.residualK.LaunchOn(fast.stream,
			cuda.Dim3{X: uint32((cfg.Hidden + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&fPtr), unsafe.Pointer(&hiddenArg)}); err != nil {
			return err
		}
		if err := fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync DCP FFN: %w", err)
		}
		g.calls.Add(1)
		g.launches.Add(5)
		g.rows.Add(uint64(cfg.Hidden))
		return nil
	})
}
