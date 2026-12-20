package qmat

import (
	"fmt"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
)

// DeviceAttentionPrefillLayer runs the attention half of one layer for a prompt on the device.
// It is the expert-parallel GPUFull building block: rank 0 keeps the replicated attention
// projections and KV slot, while the caller runs the MoE exchange between this layer and the
// next one. The input and output are [rows,hidden] rows; the KV rows for [start,start+rows) are
// written into the layer's device cache for seq.
func (g *GPU) DeviceAttentionPrefillLayer(seq, start, layer, rows int, x []float32, cos, sin []float32) ([]float32, error) {
	var out []float32
	err := g.dispatch(func(st *gpuState) error {
		if st.attn == nil {
			return fmt.Errorf("qmat: device attention is not initialized")
		}
		cfg := st.attn.cfg
		if !cfg.SkipFFN {
			return fmt.Errorf("qmat: layer prefill needs a SkipFFN attention state")
		}
		if seq < 0 || seq >= cfg.MaxSeqs {
			return fmt.Errorf("qmat: device attention sequence %d outside [0,%d)", seq, cfg.MaxSeqs)
		}
		if layer < 0 || layer >= len(st.attn.layers) {
			return fmt.Errorf("qmat: device attention layer %d outside [0,%d)", layer, len(st.attn.layers))
		}
		if rows <= 0 || start < 0 || start+rows > cfg.MaxPos {
			return fmt.Errorf("qmat: device attention prefill [%d,%d) outside the context %d", start, start+rows, cfg.MaxPos)
		}
		if len(x) < rows*cfg.Hidden {
			return fmt.Errorf("qmat: device attention prefill has %d input values, need %d", len(x), rows*cfg.Hidden)
		}
		if cfg.HeadDim > 128 || cfg.HeadDim%4 != 0 {
			return fmt.Errorf("qmat: device prefill attention supports head dim <= 128 and divisible by 4, got %d", cfg.HeadDim)
		}
		half := cfg.RopeDim / 2
		if len(cos) < rows*half || len(sin) < rows*half {
			return fmt.Errorf("qmat: device attention prefill rope has %d/%d values, need %d", len(cos), len(sin), rows*half)
		}
		fast := st.fast
		if fast == nil {
			return fmt.Errorf("qmat: device attention prefill needs the fast weights")
		}
		pf, err := st.ensurePrefill(st.ctx, cfg, rows)
		if err != nil {
			return err
		}
		ls := &st.attn.layers[layer]
		groupBuf, ok := fast.groups[ls.qkv]
		if !ok {
			return fmt.Errorf("qmat: device attention layer %d qkv group disappeared", layer)
		}
		oBuf, ok := fast.mats[ls.o]
		if !ok {
			return fmt.Errorf("qmat: device attention layer %d output matrix disappeared", layer)
		}
		qHeads := ls.qHeads
		if qHeads <= 0 {
			qHeads = cfg.Heads
		}
		qdim := qHeads * cfg.HeadDim
		kvdim := cfg.KVHeads * cfg.HeadDim
		qkvStride := qdim + 2*kvdim
		copy(pf.xPin.Float32s()[:rows*cfg.Hidden], x[:rows*cfg.Hidden])
		if err := st.ctx.CopyToAsync(fast.stream, pf.x, pf.xPin, rows*cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: upload device attention prefill rows: %w", err)
		}
		ropeFloats := 2 * rows * half
		base := layer * ropeFloats
		rope := pf.ropePin.Float32s()
		copy(rope[base:base+rows*half], cos[:rows*half])
		copy(rope[base+rows*half:base+2*rows*half], sin[:rows*half])
		if err := st.ctx.CopyToAsync(fast.stream,
			pf.rope.Slice(base*4, ropeFloats*4), pf.ropePin.Slice(base*4), ropeFloats*4); err != nil {
			return fmt.Errorf("qmat: upload device attention prefill rope: %w", err)
		}
		rowsArg, qdimArg, kvdimArg := int32(rows), int32(qdim), int32(kvdim)
		if err := st.batchRMSNorm(pf.x.Ptr(), ls.attnNorm.Ptr(), pf.xn.Ptr(), rows, cfg.Hidden); err != nil {
			return err
		}
		if err := gemmRows(fast.handle, groupBuf.Ptr(), pf.xn.Ptr(), pf.qkv.Ptr(), rows, qkvStride, cfg.Hidden); err != nil {
			return err
		}
		qkvPtr := pf.qkv.Ptr()
		qb, kb, vb := ls.qb.Ptr(), ls.kb.Ptr(), ls.vb.Ptr()
		if err := pf.qkvBiasRows.LaunchOn(fast.stream,
			cuda.Dim3{X: uint32((rows*qkvStride + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&qb), unsafe.Pointer(&kb), unsafe.Pointer(&vb),
				unsafe.Pointer(&rowsArg), unsafe.Pointer(&qdimArg), unsafe.Pointer(&kvdimArg)}); err != nil {
			return err
		}
		if err := st.launchQKNorm(ls, qkvPtr, rows, qHeads, cfg.KVHeads, cfg.HeadDim, qkvStride); err != nil {
			return err
		}
		cosPtr := pf.rope.Slice(base*4, rows*half*4).Ptr()
		sinPtr := pf.rope.Slice((base+rows*half)*4, rows*half*4).Ptr()
		headsArg, kvHeadsArg := int32(qHeads), int32(cfg.KVHeads)
		headDimArg, ropeDimArg, strideArg := int32(cfg.HeadDim), int32(cfg.RopeDim), int32(qkvStride)
		neoxArg := int32(0)
		if cfg.NeoX {
			neoxArg = 1
		}
		if err := pf.ropeRows.LaunchOn(fast.stream,
			cuda.Dim3{X: uint32((rows*(qHeads+cfg.KVHeads)*half + 127) / 128), Y: 1, Z: 1},
			cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&cosPtr), unsafe.Pointer(&sinPtr),
				unsafe.Pointer(&rowsArg), unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg),
				unsafe.Pointer(&headDimArg), unsafe.Pointer(&ropeDimArg), unsafe.Pointer(&neoxArg),
				unsafe.Pointer(&strideArg)}); err != nil {
			return err
		}
		seqOff := seq * cfg.KVHeads * cfg.MaxPos * cfg.HeadDim * 4
		kCache := devOff(ls.kKV.Ptr(), seqOff)
		vCache := devOff(ls.vKV.Ptr(), seqOff)
		maxPosArg, startArg := int32(cfg.MaxPos), int32(start)
		if err := pf.kvAppendRows.LaunchOn(fast.stream,
			cuda.Dim3{X: uint32((rows*cfg.KVHeads*cfg.HeadDim + 127) / 128), Y: 1, Z: 1},
			cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&kCache), unsafe.Pointer(&vCache),
				unsafe.Pointer(&rowsArg), unsafe.Pointer(&kvHeadsArg), unsafe.Pointer(&headDimArg),
				unsafe.Pointer(&maxPosArg), unsafe.Pointer(&startArg), unsafe.Pointer(&strideArg),
				unsafe.Pointer(&qdimArg)}); err != nil {
			return err
		}
		attnOut := pf.attn.Ptr()
		scaleArg := cfg.Scale
		softcapArg := cfg.Softcap
		windowArg := int32(ls.window)
		groupArg := int32(cfg.Heads / cfg.KVHeads)
		qStartArg := int32(ls.qStart)
		if err := pf.attnPrefill.LaunchOn(fast.stream,
			cuda.Dim3{X: uint32((rows + 15) / 16), Y: uint32(qHeads), Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&kCache), unsafe.Pointer(&vCache),
				unsafe.Pointer(&attnOut), unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg),
				unsafe.Pointer(&headDimArg), unsafe.Pointer(&maxPosArg), unsafe.Pointer(&rowsArg),
				unsafe.Pointer(&startArg), unsafe.Pointer(&groupArg), unsafe.Pointer(&scaleArg),
				unsafe.Pointer(&strideArg), unsafe.Pointer(&qStartArg),
				unsafe.Pointer(&softcapArg), unsafe.Pointer(&windowArg)}); err != nil {
			return err
		}
		if err := gemmRows(fast.handle, oBuf.Ptr(), pf.attn.Ptr(), pf.o.Ptr(), rows, cfg.Hidden, qdim); err != nil {
			return err
		}
		if err := st.postNormRows(pf.o.Ptr(), &ls.attnPostNorm, rows); err != nil {
			return err
		}
		if err := residualRows(st, fast, pf.x.Ptr(), pf.o.Ptr(), rows*cfg.Hidden); err != nil {
			return err
		}
		if err := st.ctx.CopyFromAsync(fast.stream, pf.xPin, pf.x, rows*cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: download device attention prefill rows: %w", err)
		}
		if err := fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync device attention prefill rows: %w", err)
		}
		out = append([]float32(nil), pf.xPin.Float32s()[:rows*cfg.Hidden]...)
		g.calls.Add(1)
		g.launches.Add(8)
		g.rows.Add(uint64(cfg.Hidden * rows))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// DeviceAttentionForwardLayer runs the attention half of one decode layer on the device. It
// leaves the residual stream in the device hidden buffer but returns the updated row so the
// caller can run an expert FFN between layers.
func (g *GPU) DeviceAttentionForwardLayer(seq, pos, layer int, x, cos, sin []float32) ([]float32, error) {
	var out []float32
	err := g.dispatch(func(st *gpuState) error {
		if st.attn == nil {
			return fmt.Errorf("qmat: device attention is not initialized")
		}
		cfg := st.attn.cfg
		if !cfg.SkipFFN {
			return fmt.Errorf("qmat: layer forward needs a SkipFFN attention state")
		}
		if seq < 0 || seq >= cfg.MaxSeqs {
			return fmt.Errorf("qmat: device attention sequence %d outside [0,%d)", seq, cfg.MaxSeqs)
		}
		if layer < 0 || layer >= len(st.attn.layers) {
			return fmt.Errorf("qmat: device attention layer %d outside [0,%d)", layer, len(st.attn.layers))
		}
		if pos < 0 || pos >= cfg.MaxPos || len(x) < cfg.Hidden {
			return fmt.Errorf("qmat: device attention position/input outside its buffer")
		}
		half := cfg.RopeDim / 2
		if len(cos) < half || len(sin) < half {
			return fmt.Errorf("qmat: device attention rope has %d/%d values, need %d", len(cos), len(sin), half)
		}
		fast := st.fast
		if fast == nil {
			return fmt.Errorf("qmat: device attention forward needs the fast weights")
		}
		if err := fast.ensureX(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		if err := fast.ensureOut(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		ls := &st.attn.layers[layer]
		groupBuf, ok := fast.groups[ls.qkv]
		if !ok {
			return fmt.Errorf("qmat: device attention layer %d qkv group disappeared", layer)
		}
		oBuf, ok := fast.mats[ls.o]
		if !ok {
			return fmt.Errorf("qmat: device attention layer %d output matrix disappeared", layer)
		}
		qHeads := ls.qHeads
		if qHeads <= 0 {
			qHeads = cfg.Heads
		}
		qdim := qHeads * cfg.HeadDim
		kvdim := cfg.KVHeads * cfg.HeadDim
		copy(fast.xPin.Float32s()[:cfg.Hidden], x[:cfg.Hidden])
		if err := st.ctx.CopyToAsync(fast.stream, st.attn.xDev, fast.xPin, cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: upload device attention row: %w", err)
		}
		rope := st.attn.ropePin.Float32s()
		base := layer * half
		copy(rope[base:base+half], cos[:half])
		copy(rope[cfg.Layers*half+base:cfg.Layers*half+base+half], sin[:half])
		if err := st.ctx.CopyToAsync(fast.stream,
			st.attn.ropeDev.Slice(base*4, half*4), st.attn.ropePin.Slice(base*4), half*4); err != nil {
			return fmt.Errorf("qmat: upload device attention cos: %w", err)
		}
		if err := st.ctx.CopyToAsync(fast.stream,
			st.attn.ropeDev.Slice((cfg.Layers*half+base)*4, half*4),
			st.attn.ropePin.Slice((cfg.Layers*half+base)*4), half*4); err != nil {
			return fmt.Errorf("qmat: upload device attention sin: %w", err)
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
		if err := st.launchQKNorm(ls, qkvPtr, 1, qHeads, cfg.KVHeads, cfg.HeadDim, qdim+2*kvdim); err != nil {
			return err
		}
		cosPtr := st.attn.ropeDev.Ptr() + cuda.DevicePtr(base*4)
		sinPtr := st.attn.ropeDev.Ptr() + cuda.DevicePtr((cfg.Layers*half+base)*4)
		if err := st.rowRoPE(qkvPtr, cosPtr, sinPtr, qdim, qHeads, cfg.KVHeads,
			cfg.HeadDim, cfg.RopeDim, cfg.NeoX); err != nil {
			return err
		}
		kvOff := seq * cfg.KVHeads * cfg.MaxPos * cfg.HeadDim * 4
		kCache, vCache := devOff(ls.kKV.Ptr(), kvOff), devOff(ls.vKV.Ptr(), kvOff)
		if err := st.rowKVAppend(qkvPtr, kCache, vCache, qdim, kvdim,
			cfg.KVHeads, cfg.HeadDim, cfg.MaxPos, pos); err != nil {
			return err
		}
		if err := st.rowAttention(qkvPtr, kCache, vCache,
			st.attn.scoresBuf.Ptr(), st.attn.attnBuf.Ptr(),
			qHeads, cfg.KVHeads, cfg.HeadDim, cfg.MaxPos, pos,
			cfg.Heads/cfg.KVHeads, ls.qStart, ls.window); err != nil {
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
		if err := st.ctx.CopyFromAsync(fast.stream, fast.outPin, st.attn.xDev, cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: download device attention row: %w", err)
		}
		if err := fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync device attention row: %w", err)
		}
		out = append([]float32(nil), fast.outPin.Float32s()[:cfg.Hidden]...)
		g.calls.Add(1)
		g.launches.Add(8)
		g.rows.Add(uint64(cfg.Hidden))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// DeviceAttentionForwardBatchLayer runs the attention half of one decode layer for n sequences.
// cos and sin are [sequence][layer-half] rows for this layer; the returned slice has one row per
// sequence in input order.
func (g *GPU) DeviceAttentionForwardBatchLayer(seqs, poses []int, layer int, x []float32, cos, sin [][]float32) ([][]float32, error) {
	var out [][]float32
	err := g.dispatch(func(st *gpuState) error {
		if st.attn == nil {
			return fmt.Errorf("qmat: device attention is not initialized")
		}
		cfg := st.attn.cfg
		if !cfg.SkipFFN {
			return fmt.Errorf("qmat: layer batch forward needs a SkipFFN attention state")
		}
		n := len(seqs)
		if n == 0 || len(poses) != n || len(cos) != n || len(sin) != n {
			return fmt.Errorf("qmat: device attention batch has %d sequences, %d positions, %d/%d rope rows",
				n, len(poses), len(cos), len(sin))
		}
		if n > cfg.MaxSeqs {
			return fmt.Errorf("qmat: device attention batch of %d exceeds %d device slots", n, cfg.MaxSeqs)
		}
		if layer < 0 || layer >= len(st.attn.layers) {
			return fmt.Errorf("qmat: device attention layer %d outside [0,%d)", layer, len(st.attn.layers))
		}
		if len(x) < n*cfg.Hidden {
			return fmt.Errorf("qmat: device attention batch input has %d values, need %d", len(x), n*cfg.Hidden)
		}
		half := cfg.RopeDim / 2
		for i := range n {
			if seqs[i] < 0 || seqs[i] >= cfg.MaxSeqs {
				return fmt.Errorf("qmat: device attention batch sequence %d outside [0,%d)", seqs[i], cfg.MaxSeqs)
			}
			if poses[i] < 0 || poses[i] >= cfg.MaxPos {
				return fmt.Errorf("qmat: device attention batch position %d outside [0,%d)", poses[i], cfg.MaxPos)
			}
			if len(cos[i]) < half || len(sin[i]) < half {
				return fmt.Errorf("qmat: device attention batch row %d rope has %d/%d values, need %d",
					i, len(cos[i]), len(sin[i]), half)
			}
		}
		fast := st.fast
		if fast == nil {
			return fmt.Errorf("qmat: device attention batch forward needs the fast weights")
		}
		ls := &st.attn.layers[layer]
		groupBuf, ok := fast.groups[ls.qkv]
		if !ok {
			return fmt.Errorf("qmat: device attention layer %d qkv group disappeared", layer)
		}
		oBuf, ok := fast.mats[ls.o]
		if !ok {
			return fmt.Errorf("qmat: device attention layer %d output matrix disappeared", layer)
		}
		qHeads := ls.qHeads
		if qHeads <= 0 {
			qHeads = cfg.Heads
		}
		qdim := qHeads * cfg.HeadDim
		kvdim := cfg.KVHeads * cfg.HeadDim
		qkvStride := qdim + 2*kvdim
		// The attention-only state (SkipFFN) has no dense FFN, so it needs none of the
		// gate/up scratch the batch buffers would otherwise allocate.
		b := st.attn.decodeBatch
		if b == nil {
			b = &decodeBatchBuffers{}
			st.attn.decodeBatch = b
		}
		if err := b.ensure(st.ctx, cfg, n, qkvStride, qdim, 0); err != nil {
			return err
		}
		copy(b.xPin.Float32s()[:n*cfg.Hidden], x[:n*cfg.Hidden])
		if err := st.ctx.CopyToAsync(fast.stream, b.x, b.xPin, n*cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: upload device attention batch: %w", err)
		}
		ropeFloats := 2 * n * half
		base := layer * ropeFloats
		rope := b.ropePin.Float32s()
		for i := range n {
			copy(rope[base+i*half:base+(i+1)*half], cos[i][:half])
			copy(rope[base+n*half+i*half:base+n*half+(i+1)*half], sin[i][:half])
		}
		if err := st.ctx.CopyToAsync(fast.stream,
			b.rope.Slice(base*4, ropeFloats*4), b.ropePin.Slice(base*4), ropeFloats*4); err != nil {
			return fmt.Errorf("qmat: upload device attention batch rope: %w", err)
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
			return fmt.Errorf("qmat: upload device attention batch seq metadata: %w", err)
		}
		if err := st.ctx.CopyToAsync(fast.stream, b.posMeta, meta.Slice(n*4), n*4); err != nil {
			return fmt.Errorf("qmat: upload device attention batch pos metadata: %w", err)
		}
		if err := st.ctx.CopyToAsync(fast.stream, b.nposMeta, meta.Slice(2*n*4), n*4); err != nil {
			return fmt.Errorf("qmat: upload device attention batch npos metadata: %w", err)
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
		if err := st.launchQKNorm(ls, qkvPtr, n, qHeads, cfg.KVHeads, cfg.HeadDim, qkvStride); err != nil {
			return err
		}
		cosPtr := b.rope.Slice(base*4, n*half*4).Ptr()
		sinPtr := b.rope.Slice((base+n*half)*4, n*half*4).Ptr()
		if err := st.batchRoPE(qkvPtr, cosPtr, sinPtr, n, qHeads, cfg.KVHeads,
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
			seqsPtr, nposPtr, n, qkvStride, qHeads, cfg.KVHeads, cfg.HeadDim, cfg.MaxPos,
			cfg.Heads/cfg.KVHeads, ls.qStart, ls.window); err != nil {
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
		if err := fast.ensureOut(st.ctx, n*cfg.Hidden); err != nil {
			return err
		}
		if err := st.ctx.CopyFromAsync(fast.stream, fast.outPin, b.x, n*cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: download device attention batch: %w", err)
		}
		if err := fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync device attention batch: %w", err)
		}
		host := fast.outPin.Float32s()
		out = make([][]float32, n)
		for i := range n {
			out[i] = append([]float32(nil), host[i*cfg.Hidden:(i+1)*cfg.Hidden]...)
		}
		g.calls.Add(1)
		g.launches.Add(8)
		g.rows.Add(uint64(cfg.Hidden * n))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}
