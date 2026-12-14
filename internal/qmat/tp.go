package qmat

import (
	"errors"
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
	return st.tpFFNRow(layer, st.attn.xDev.Ptr(), st.attn.xnDev.Ptr(), st.attn.ffnOutBuf.Ptr())
}

// tpFFNRow is tpFFN with caller-supplied hidden, norm-scratch and output rows. The gate/up
// partial stays in the shared ffnBuf; only the result needs one row per sequence.
func (st *gpuState) tpFFNRow(layer int, x, xn, out cuda.DevicePtr) error {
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
	in, wt, on := x, ls.ffnNorm.Ptr(), xn
	if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: 1, Y: 1, Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&wt), unsafe.Pointer(&on),
			unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
		return err
	}
	if err := fast.handle.SgemvRowMajor(uintptr(gateBuf.Ptr()), uintptr(xn),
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
		uintptr(out), cfg.Hidden, ls.ffn); err != nil {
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

// tpAttentionLocal is tpAttention for one rank's q-head slice. It uploads this layer's rope row
// and runs the local q-head attention half. The qkv group is [local q | full k | full v];
// attention maps local head h to global qStart+h for GQA.
func (st *gpuState) tpAttentionLocal(seq, layer, pos int, cos, sin []float32) error {
	half := st.attn.cfg.RopeDim / 2
	if len(cos) < half || len(sin) < half {
		return fmt.Errorf("qmat: TP rope row has %d/%d values, need %d", len(cos), len(sin), half)
	}
	copy(st.attn.cosPin.Float32s()[:half], cos[:half])
	copy(st.attn.sinPin.Float32s()[:half], sin[:half])
	if err := st.ctx.CopyToAsync(st.fast.stream, st.attn.cosBuf, st.attn.cosPin, half*4); err != nil {
		return fmt.Errorf("qmat: upload TP cos: %w", err)
	}
	if err := st.ctx.CopyToAsync(st.fast.stream, st.attn.sinBuf, st.attn.sinPin, half*4); err != nil {
		return fmt.Errorf("qmat: upload TP sin: %w", err)
	}
	return st.tpAttentionLocalDev(seq, layer, pos, st.attn.cosBuf.Ptr(), st.attn.sinBuf.Ptr())
}

// tpAttentionLocalDev is tpAttentionLocal with the layer's rope row already resident on the
// device; cosPtr and sinPtr each address half floats. The fused token loop uploads every layer's
// row once before its layer loop, which is why this form exists.
func (st *gpuState) tpAttentionLocalDev(seq, layer, pos int, cosPtr, sinPtr cuda.DevicePtr) error {
	return st.tpAttentionRow(seq, layer, pos, st.attn.xDev.Ptr(), st.attn.xnDev.Ptr(),
		st.attn.oBuf.Ptr(), cosPtr, sinPtr)
}

// tpAttentionRow is tpAttentionLocalDev with caller-supplied hidden, norm-scratch and output
// rows. The qkv/attention scratch is shared because a batch runs one sequence at a time; only
// the hidden, its normed form and the o partial need one row per sequence.
func (st *gpuState) tpAttentionRow(seq, layer, pos int, x, xn, out, cosPtr, sinPtr cuda.DevicePtr) error {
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
	in, wt, on := x, ls.attnNorm.Ptr(), xn
	if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: 1, Y: 1, Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&wt), unsafe.Pointer(&on),
			unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
		return err
	}
	if err := fast.handle.SgemvRowMajor(uintptr(groupBuf.Ptr()), uintptr(xn),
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
	half := cfg.RopeDim / 2
	qPtr := qkvPtr
	kPtr := devOff(qPtr, qdim*4)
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
		uintptr(out), cfg.Hidden, qdim); err != nil {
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

// DeviceTPTokenNCCL runs one decode token through the whole TP layer stack in a single dispatch:
// the local q-head attention, the o all-reduce and residual, then the local FFN, its all-reduce
// and residual, for every layer. Only the final rank runs the norm/lm_head and downloads logits;
// the other ranks return nil after enqueuing their last residual, which stays ahead of their next
// stream operation. Collecting the whole token in one dispatch removes the per-phase host
// round-trip and stream synchronization the layer-by-layer calls paid for each layer.
func (g *GPU) DeviceTPTokenNCCL(seq, pos int, x []float32, cos, sin [][]float32) ([]float32, error) {
	var out []float32
	err := g.dispatch(func(st *gpuState) error {
		if st.attn == nil || st.nccl == nil {
			return fmt.Errorf("qmat: device TP token/NCCL is not initialized")
		}
		cfg := st.attn.cfg
		fast := st.fast
		if seq < 0 || seq >= cfg.MaxSeqs {
			return fmt.Errorf("qmat: TP sequence %d outside [0,%d)", seq, cfg.MaxSeqs)
		}
		if pos < 0 || pos >= cfg.MaxPos {
			return fmt.Errorf("qmat: TP position %d outside [0,%d)", pos, cfg.MaxPos)
		}
		if len(x) < cfg.Hidden {
			return fmt.Errorf("qmat: TP input has %d values, need %d", len(x), cfg.Hidden)
		}
		half := cfg.RopeDim / 2
		if len(cos) != cfg.Layers || len(sin) != cfg.Layers {
			return fmt.Errorf("qmat: TP token has %d/%d rope layers, want %d",
				len(cos), len(sin), cfg.Layers)
		}
		for l := range cfg.Layers {
			if len(cos[l]) < half || len(sin[l]) < half {
				return fmt.Errorf("qmat: TP layer %d rope has %d/%d values, need %d",
					l, len(cos[l]), len(sin[l]), half)
			}
		}
		if err := fast.ensureX(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		copy(fast.xPin.Float32s()[:cfg.Hidden], x[:cfg.Hidden])
		if err := st.ctx.CopyToAsync(fast.stream, st.attn.xDev, fast.xPin, cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: upload TP token: %w", err)
		}
		ropeBytes := 2 * cfg.Layers * half * 4
		if st.attn.ropePin.Size() < ropeBytes {
			return fmt.Errorf("qmat: TP rope pin is %d bytes, need %d", st.attn.ropePin.Size(), ropeBytes)
		}
		rope := st.attn.ropePin.Float32s()
		for l := range cfg.Layers {
			copy(rope[l*half:(l+1)*half], cos[l][:half])
			copy(rope[(cfg.Layers+l)*half:(cfg.Layers+l+1)*half], sin[l][:half])
		}
		if err := st.ctx.CopyToAsync(fast.stream, st.attn.ropeDev, st.attn.ropePin, ropeBytes); err != nil {
			return fmt.Errorf("qmat: upload TP rope tables: %w", err)
		}
		hiddenArg := int32(cfg.Hidden)
		reduce := func(buf cuda.DevicePtr) error {
			if err := st.nccl.AllReduce(uintptr(buf), cfg.Hidden, fast.stream.Handle()); err != nil {
				return err
			}
			return st.ctx.MakeCurrent()
		}
		residual := func(add cuda.DevicePtr) error {
			xPtr, addPtr := st.attn.xDev.Ptr(), add
			return st.attn.residualK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((cfg.Hidden + 127) / 128), Y: 1, Z: 1},
				cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&addPtr),
					unsafe.Pointer(&hiddenArg)})
		}
		for l := range cfg.Layers {
			cosPtr := devOff(st.attn.ropeDev.Ptr(), l*half*4)
			sinPtr := devOff(st.attn.ropeDev.Ptr(), (cfg.Layers+l)*half*4)
			if err := st.tpAttentionLocalDev(seq, l, pos, cosPtr, sinPtr); err != nil {
				return err
			}
			if err := reduce(st.attn.oBuf.Ptr()); err != nil {
				return err
			}
			if err := residual(st.attn.oBuf.Ptr()); err != nil {
				return err
			}
			if err := st.tpFFN(l); err != nil {
				return err
			}
			if err := reduce(st.attn.ffnOutBuf.Ptr()); err != nil {
				return err
			}
			if err := residual(st.attn.ffnOutBuf.Ptr()); err != nil {
				return err
			}
		}
		launches := 13 * cfg.Layers
		rows := 2 * cfg.Layers
		if cfg.Final {
			var err error
			out, err = st.tpFinishDevice()
			if err != nil {
				return err
			}
			launches += 2
			rows++
		} else if err := fast.stream.Sync(); err != nil {
			// The next token reuses the pinned upload buffers; this sync is what makes "the
			// copy has consumed them" a fact rather than a timing assumption.
			return fmt.Errorf("qmat: sync TP token: %w", err)
		}
		g.calls.Add(1)
		g.launches.Add(uint64(launches))
		g.rows.Add(uint64(cfg.Hidden * rows))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// tpBatchBuffers are the multi-row buffers a batched TP decode step needs: one hidden row and
// one all-reduce partial per sequence, plus that step's whole rope table. They are allocated on
// first use and grown to the largest batch seen; the single-token path never allocates them.
type tpBatchBuffers struct {
	rows      int
	x         cuda.Buffer
	partial   cuda.Buffer
	rope      cuda.Buffer
	logits    cuda.Buffer
	xPin      cuda.HostBuffer
	ropePin   cuda.HostBuffer
	logitsPin cuda.HostBuffer
}

// ensure grows the buffers to rows sequences. A failed allocation leaves the state empty rather
// than half-sized, so the next call retries from scratch.
func (b *tpBatchBuffers) ensure(ctx *cuda.Context, cfg DeviceAttentionConfig, rows int) error {
	if b.rows >= rows {
		return nil
	}
	if err := b.free(ctx); err != nil {
		return err
	}
	half := cfg.RopeDim / 2
	for _, a := range []struct {
		dst *cuda.Buffer
		n   int
	}{
		{&b.x, rows * cfg.Hidden},
		{&b.partial, rows * cfg.Hidden},
		{&b.rope, rows * 2 * cfg.Layers * half},
	} {
		buf, err := ctx.Alloc(a.n * 4)
		if err != nil {
			_ = b.free(ctx)
			return fmt.Errorf("qmat: alloc TP batch buffer %d floats: %w", a.n, err)
		}
		*a.dst = buf
	}
	pin, err := ctx.AllocHost(rows * cfg.Hidden * 4)
	if err != nil {
		_ = b.free(ctx)
		return fmt.Errorf("qmat: alloc pinned TP batch hidden: %w", err)
	}
	b.xPin = pin
	if pin, err = ctx.AllocHost(rows * 2 * cfg.Layers * half * 4); err != nil {
		_ = b.free(ctx)
		return fmt.Errorf("qmat: alloc pinned TP batch rope: %w", err)
	}
	b.ropePin = pin
	if cfg.Final {
		if b.logits, err = ctx.Alloc(rows * cfg.VocabSize * 4); err != nil {
			_ = b.free(ctx)
			return fmt.Errorf("qmat: alloc TP batch logits: %w", err)
		}
		if b.logitsPin, err = ctx.AllocHost(rows * cfg.VocabSize * 4); err != nil {
			_ = b.free(ctx)
			return fmt.Errorf("qmat: alloc pinned TP batch logits: %w", err)
		}
	}
	b.rows = rows
	return nil
}

// free releases the batch buffers; the zero value is reusable.
func (b *tpBatchBuffers) free(ctx *cuda.Context) error {
	var errs []error
	for _, buf := range []*cuda.Buffer{&b.x, &b.partial, &b.rope, &b.logits} {
		if buf.Size() > 0 {
			if err := ctx.Free(*buf); err != nil {
				errs = append(errs, err)
			}
			*buf = cuda.Buffer{}
		}
	}
	for _, pin := range []*cuda.HostBuffer{&b.xPin, &b.ropePin, &b.logitsPin} {
		if pin.Size() > 0 {
			if err := ctx.FreeHost(*pin); err != nil {
				errs = append(errs, err)
			}
			*pin = cuda.HostBuffer{}
		}
	}
	b.rows = 0
	return errors.Join(errs...)
}

// DeviceTPTokensNCCL runs a whole batch step of n independent sequences through the TP layer
// stack. It differs from n calls to DeviceTPTokenNCCL in where the collectives sit: each layer
// computes every sequence's local attention partial into one [n,hidden] buffer, all-reduces that
// buffer once, applies the residuals, then runs every sequence's local FFN into the same buffer
// and all-reduces once. The batch therefore pays two collectives per layer instead of two per
// sequence, while the single-collective payload grows from hidden to n*hidden floats.
//
// seqs and poses are the device KV slot and current position of each sequence; x is n*hidden
// row-major host data; cos and sin are [sequence][layer][]float32 rope rows. Only the final rank
// returns logits, one row per sequence; other ranks return nil.
func (g *GPU) DeviceTPTokensNCCL(seqs, poses []int, x []float32, cos, sin [][][]float32) ([][]float32, error) {
	var out [][]float32
	err := g.dispatch(func(st *gpuState) error {
		if st.attn == nil || st.nccl == nil {
			return fmt.Errorf("qmat: device TP batch/NCCL is not initialized")
		}
		cfg := st.attn.cfg
		fast := st.fast
		n := len(seqs)
		if n == 0 || len(poses) != n || len(cos) != n || len(sin) != n {
			return fmt.Errorf("qmat: TP batch has %d sequences, %d positions, %d/%d rope rows",
				n, len(poses), len(cos), len(sin))
		}
		if n > cfg.MaxSeqs {
			return fmt.Errorf("qmat: TP batch of %d exceeds %d device slots", n, cfg.MaxSeqs)
		}
		if len(x) < n*cfg.Hidden {
			return fmt.Errorf("qmat: TP batch input has %d values, need %d", len(x), n*cfg.Hidden)
		}
		half := cfg.RopeDim / 2
		for i := range n {
			if seqs[i] < 0 || seqs[i] >= cfg.MaxSeqs {
				return fmt.Errorf("qmat: TP batch sequence %d outside [0,%d)", seqs[i], cfg.MaxSeqs)
			}
			if poses[i] < 0 || poses[i] >= cfg.MaxPos {
				return fmt.Errorf("qmat: TP batch position %d outside [0,%d)", poses[i], cfg.MaxPos)
			}
			if len(cos[i]) != cfg.Layers || len(sin[i]) != cfg.Layers {
				return fmt.Errorf("qmat: TP batch row %d has %d/%d rope layers, want %d",
					i, len(cos[i]), len(sin[i]), cfg.Layers)
			}
			for l := range cfg.Layers {
				if len(cos[i][l]) < half || len(sin[i][l]) < half {
					return fmt.Errorf("qmat: TP batch row %d layer %d rope has %d/%d values, need %d",
						i, l, len(cos[i][l]), len(sin[i][l]), half)
				}
			}
		}
		b := st.attn.tpBatch
		if b == nil {
			b = &tpBatchBuffers{}
			st.attn.tpBatch = b
		}
		if err := b.ensure(st.ctx, cfg, n); err != nil {
			return err
		}
		copy(b.xPin.Float32s()[:n*cfg.Hidden], x[:n*cfg.Hidden])
		if err := st.ctx.CopyToAsync(fast.stream, b.x, b.xPin, n*cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: upload TP batch hidden: %w", err)
		}
		perSeq := 2 * cfg.Layers * half
		rope := b.ropePin.Float32s()
		for i := range n {
			base := i * perSeq
			for l := range cfg.Layers {
				copy(rope[base+l*half:base+(l+1)*half], cos[i][l][:half])
				copy(rope[base+(cfg.Layers+l)*half:base+(cfg.Layers+l+1)*half], sin[i][l][:half])
			}
		}
		if err := st.ctx.CopyToAsync(fast.stream, b.rope, b.ropePin, n*perSeq*4); err != nil {
			return fmt.Errorf("qmat: upload TP batch rope: %w", err)
		}
		hiddenBytes := cfg.Hidden * 4
		row := func(i int) cuda.DevicePtr { return devOff(b.x.Ptr(), i*hiddenBytes) }
		partial := func(i int) cuda.DevicePtr { return devOff(b.partial.Ptr(), i*hiddenBytes) }
		ropeAt := func(i, l int) (cuda.DevicePtr, cuda.DevicePtr) {
			base := i * perSeq * 4
			return devOff(b.rope.Ptr(), base+l*half*4),
				devOff(b.rope.Ptr(), base+(cfg.Layers+l)*half*4)
		}
		reduce := func() error {
			if err := st.nccl.AllReduce(uintptr(b.partial.Ptr()), n*cfg.Hidden, fast.stream.Handle()); err != nil {
				return err
			}
			return st.ctx.MakeCurrent()
		}
		for l := range cfg.Layers {
			for i := range n {
				c, s := ropeAt(i, l)
				if err := st.tpAttentionRow(seqs[i], l, poses[i], row(i), st.attn.xnDev.Ptr(),
					partial(i), c, s); err != nil {
					return err
				}
			}
			if err := reduce(); err != nil {
				return err
			}
			for i := range n {
				if err := residualRows(st, fast, row(i), partial(i), cfg.Hidden); err != nil {
					return err
				}
			}
			for i := range n {
				if err := st.tpFFNRow(l, row(i), st.attn.xnDev.Ptr(), partial(i)); err != nil {
					return err
				}
			}
			if err := reduce(); err != nil {
				return err
			}
			for i := range n {
				if err := residualRows(st, fast, row(i), partial(i), cfg.Hidden); err != nil {
					return err
				}
			}
		}
		launches := 13 * n * cfg.Layers
		outRows := 2 * n * cfg.Layers
		if cfg.Final {
			// One norm launch for every row, then one GEMM for every row: n row-wise GEMVs
			// would read the lm_head weights -- the largest matrix on this rank -- n times,
			// and the download would synchronize n times.
			in, wt, on := b.x.Ptr(), st.attn.outputNorm.Ptr(), b.partial.Ptr()
			hiddenArg := int32(cfg.Hidden)
			epsArg := cfg.Epsilon
			if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: uint32(n), Y: 1, Z: 1},
				cuda.Dim3{X: 256, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&wt), unsafe.Pointer(&on),
					unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
				return err
			}
			lmBuf, ok := fast.mats[cfg.LMHead]
			if !ok {
				return fmt.Errorf("qmat: TP lm_head disappeared")
			}
			if err := gemmRows(fast.handle, lmBuf.Ptr(), b.partial.Ptr(), b.logits.Ptr(),
				n, cfg.VocabSize, cfg.Hidden); err != nil {
				return err
			}
			if err := st.ctx.CopyFromAsync(fast.stream, b.logitsPin, b.logits,
				n*cfg.VocabSize*4); err != nil {
				return fmt.Errorf("qmat: download TP batch logits: %w", err)
			}
			if err := fast.stream.Sync(); err != nil {
				return fmt.Errorf("qmat: sync TP batch logits: %w", err)
			}
			host := b.logitsPin.Float32s()
			out = make([][]float32, n)
			for i := range n {
				out[i] = append([]float32(nil), host[i*cfg.VocabSize:(i+1)*cfg.VocabSize]...)
			}
			launches += 2
			outRows += n
		} else if err := fast.stream.Sync(); err != nil {
			// The next batch step overwrites the pinned upload buffers; this sync makes the
			// copies' use of them complete rather than a timing assumption.
			return fmt.Errorf("qmat: sync TP batch: %w", err)
		}
		g.calls.Add(1)
		g.launches.Add(uint64(launches))
		g.rows.Add(uint64(cfg.Hidden * outRows))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// tpFinishDevice runs the final norm and lm_head over the resident hidden and downloads logits.
func (st *gpuState) tpFinishDevice() ([]float32, error) {
	return st.tpFinishRow(st.attn.xDev.Ptr())
}

// tpFinishRow runs the final norm and lm_head over the given hidden row and downloads its logits.
func (st *gpuState) tpFinishRow(x cuda.DevicePtr) ([]float32, error) {
	if st.attn == nil || !st.attn.cfg.Final {
		return nil, fmt.Errorf("qmat: device TP finish is not initialized on a final rank")
	}
	cfg := st.attn.cfg
	lmBuf, ok := st.fast.mats[cfg.LMHead]
	if !ok {
		return nil, fmt.Errorf("qmat: TP lm_head disappeared")
	}
	hiddenArg := int32(cfg.Hidden)
	epsArg := cfg.Epsilon
	in, wt, on := x, st.attn.outputNorm.Ptr(), st.attn.xnDev.Ptr()
	if err := st.attn.rmsK.LaunchOn(st.fast.stream, cuda.Dim3{X: 1, Y: 1, Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&wt), unsafe.Pointer(&on),
			unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
		return nil, err
	}
	if err := st.fast.handle.SgemvRowMajor(uintptr(lmBuf.Ptr()), uintptr(on),
		uintptr(st.attn.logitsDev.Ptr()), cfg.VocabSize, cfg.Hidden); err != nil {
		return nil, err
	}
	if err := st.ctx.CopyFromAsync(st.fast.stream, st.attn.logitsPin, st.attn.logitsDev, cfg.VocabSize*4); err != nil {
		return nil, fmt.Errorf("qmat: download TP logits: %w", err)
	}
	if err := st.fast.stream.Sync(); err != nil {
		return nil, fmt.Errorf("qmat: sync TP finish: %w", err)
	}
	return append([]float32(nil), st.attn.logitsPin.Float32s()[:cfg.VocabSize]...), nil
}

// DeviceTPFinishDevice runs the final norm and lm_head over the resident xDev and downloads logits.
func (g *GPU) DeviceTPFinishDevice() ([]float32, error) {
	var out []float32
	err := g.dispatch(func(st *gpuState) error {
		var err error
		out, err = st.tpFinishDevice()
		if err != nil {
			return err
		}
		g.calls.Add(1)
		g.launches.Add(2)
		g.rows.Add(uint64(st.attn.cfg.Hidden))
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
