package qmat

import (
	"errors"
	"fmt"
	"os"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/nccl"
)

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
// and residual, for every layer. The final rank runs the norm/lm_head and downloads logits; with
// VocabShard every rank runs the norm and its slice and they all-gather, so only the final rank
// downloads;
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
		if cfg.Final || cfg.VocabShard {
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

// decodeBatchBuffers are the multi-row buffers a batched decode step needs: one hidden row and
// one partial per sequence, plus that step's whole rope table. They are allocated on first
// use and grown to the largest batch seen; the single-token path never allocates them. TP and
// single-GPU GPUFull batches share this layout.
type decodeBatchBuffers struct {
	rows         int
	ffn          int
	x            cuda.Buffer
	xn           cuda.Buffer
	partial      cuda.Buffer
	gateUp       cuda.Buffer
	gate         cuda.Buffer
	qkv          cuda.Buffer
	attn         cuda.Buffer
	scores       cuda.Buffer
	seqMeta      cuda.Buffer
	posMeta      cuda.Buffer
	nposMeta     cuda.Buffer
	metaHost     cuda.HostBuffer
	rope         cuda.Buffer
	logits       cuda.Buffer
	localLogits  cuda.Buffer
	logitsGather cuda.Buffer
	xPin         cuda.HostBuffer
	ropePin      cuda.HostBuffer
	logitsPin    cuda.HostBuffer
}

// ensure grows the buffers to rows sequences. A failed allocation leaves the state empty rather
// than half-sized, so the next call retries from scratch.
func (b *decodeBatchBuffers) ensure(ctx *cuda.Context, cfg DeviceAttentionConfig, rows, maxQKV, maxQ, maxFFN int) error {
	if b.rows >= rows && b.ffn >= maxFFN && b.qkv.Size() >= rows*maxQKV*4 &&
		b.attn.Size() >= rows*maxQ*4 && b.scores.Size() >= rows*cfg.Heads*cfg.MaxPos*4 &&
		b.metaHost.Size() >= 3*rows*4 {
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
		{&b.xn, rows * cfg.Hidden},
		{&b.partial, rows * cfg.Hidden},
		{&b.gateUp, rows * 2 * maxFFN},
		{&b.gate, rows * maxFFN},
		{&b.qkv, rows * maxQKV},
		{&b.attn, rows * maxQ},
		{&b.scores, rows * cfg.Heads * cfg.MaxPos},
		{&b.seqMeta, rows},
		{&b.posMeta, rows},
		{&b.nposMeta, rows},
		{&b.rope, rows * 2 * cfg.Layers * half},
	} {
		buf, err := ctx.Alloc(a.n * 4)
		if err != nil {
			_ = b.free(ctx)
			return fmt.Errorf("qmat: alloc decode batch buffer %d floats: %w", a.n, err)
		}
		*a.dst = buf
	}
	// The meta buffers hold int32 values, not float32; Alloc above multiplies by 4 already,
	// which matches both element sizes.
	pin, err := ctx.AllocHost(rows * cfg.Hidden * 4)
	if err != nil {
		_ = b.free(ctx)
		return fmt.Errorf("qmat: alloc pinned decode batch hidden: %w", err)
	}
	b.xPin = pin
	if pin, err = ctx.AllocHost(rows * 2 * cfg.Layers * half * 4); err != nil {
		_ = b.free(ctx)
		return fmt.Errorf("qmat: alloc pinned decode batch rope: %w", err)
	}
	b.ropePin = pin
	if b.metaHost, err = ctx.AllocHost(3 * rows * 4); err != nil {
		_ = b.free(ctx)
		return fmt.Errorf("qmat: alloc pinned decode batch metadata: %w", err)
	}
	if cfg.Final {
		if b.logits, err = ctx.Alloc(rows * cfg.VocabSize * 4); err != nil {
			_ = b.free(ctx)
			return fmt.Errorf("qmat: alloc decode batch logits: %w", err)
		}
		if b.logitsPin, err = ctx.AllocHost(rows * cfg.VocabSize * 4); err != nil {
			_ = b.free(ctx)
			return fmt.Errorf("qmat: alloc pinned decode batch logits: %w", err)
		}
	}
	if cfg.VocabShard {
		if b.localLogits, err = ctx.Alloc(rows * cfg.VocabCount * 4); err != nil {
			_ = b.free(ctx)
			return fmt.Errorf("qmat: alloc decode batch local logits: %w", err)
		}
		if !cfg.Final {
			if b.logitsGather, err = ctx.Alloc(rows * cfg.VocabSize * 4); err != nil {
				_ = b.free(ctx)
				return fmt.Errorf("qmat: alloc decode batch gathered logits: %w", err)
			}
		}
	}
	b.rows = rows
	b.ffn = maxFFN
	return nil
}

// free releases the batch buffers; the zero value is reusable.
func (b *decodeBatchBuffers) free(ctx *cuda.Context) error {
	var errs []error
	for _, buf := range []*cuda.Buffer{&b.x, &b.xn, &b.partial, &b.gateUp, &b.gate, &b.qkv, &b.attn, &b.scores, &b.seqMeta, &b.posMeta, &b.nposMeta, &b.rope, &b.logits, &b.localLogits, &b.logitsGather} {
		if buf.Size() > 0 {
			if err := ctx.Free(*buf); err != nil {
				errs = append(errs, err)
			}
			*buf = cuda.Buffer{}
		}
	}
	for _, pin := range []*cuda.HostBuffer{&b.xPin, &b.ropePin, &b.logitsPin, &b.metaHost} {
		if pin.Size() > 0 {
			if err := ctx.FreeHost(*pin); err != nil {
				errs = append(errs, err)
			}
			*pin = cuda.HostBuffer{}
		}
	}
	b.rows = 0
	b.ffn = 0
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
// returns logits, one row per sequence; other ranks return nil. When VocabShard is set every rank
// projects its slice and the ranks all-gather one row at a time.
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
		b := st.attn.decodeBatch
		if b == nil {
			b = &decodeBatchBuffers{}
			st.attn.decodeBatch = b
		}
		var maxQKV, maxQ, maxFFN int
		for l := range cfg.Layers {
			ls := &st.attn.layers[l]
			qdim := ls.qHeads * cfg.HeadDim
			qkvStride := qdim + 2*cfg.KVHeads*cfg.HeadDim
			if qkvStride > maxQKV {
				maxQKV = qkvStride
			}
			if qdim > maxQ {
				maxQ = qdim
			}
			if ls.ffn > maxFFN {
				maxFFN = ls.ffn
			}
		}
		if err := b.ensure(st.ctx, cfg, n, maxQKV, maxQ, maxFFN); err != nil {
			return err
		}
		copy(b.xPin.Float32s()[:n*cfg.Hidden], x[:n*cfg.Hidden])
		if err := st.ctx.CopyToAsync(fast.stream, b.x, b.xPin, n*cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: upload TP batch hidden: %w", err)
		}
		// Rope tables are per layer: cos[l] and sin[l] are each [n, half] contiguous so the
		// batched rope_qk_rows kernel can read one row per sequence.
		perLayer := 2 * n * half
		rope := b.ropePin.Float32s()
		for l := range cfg.Layers {
			for i := range n {
				copy(rope[l*perLayer+i*half:l*perLayer+(i+1)*half], cos[i][l][:half])
				copy(rope[l*perLayer+n*half+i*half:l*perLayer+n*half+(i+1)*half], sin[i][l][:half])
			}
		}
		if err := st.ctx.CopyToAsync(fast.stream, b.rope, b.ropePin, cfg.Layers*perLayer*4); err != nil {
			return fmt.Errorf("qmat: upload TP batch rope: %w", err)
		}
		// seqs/poses/npos travel as device int32 arrays so one launch per layer can index every
		// sequence's KV slot and position; the host layout is [seqs | poses | npos].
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
			return fmt.Errorf("qmat: upload TP batch sequence metadata: %w", err)
		}
		if err := st.ctx.CopyToAsync(fast.stream, b.posMeta, meta.Slice(n*4), n*4); err != nil {
			return fmt.Errorf("qmat: upload TP batch position metadata: %w", err)
		}
		if err := st.ctx.CopyToAsync(fast.stream, b.nposMeta, meta.Slice(2*n*4), n*4); err != nil {
			return fmt.Errorf("qmat: upload TP batch npos metadata: %w", err)
		}
		reduce := func() error {
			if err := st.nccl.AllReduce(uintptr(b.partial.Ptr()), n*cfg.Hidden, fast.stream.Handle()); err != nil {
				return err
			}
			return st.ctx.MakeCurrent()
		}
		var events []*cuda.Event
		if st.attn.tpProfile {
			events = st.attn.tpEvents
		}
		record := func(i int) error {
			if events == nil {
				return nil
			}
			if err := events[i].Record(fast.stream); err != nil {
				return fmt.Errorf("qmat: TP profile event %d: %w", i, err)
			}
			return nil
		}
		if err := record(0); err != nil {
			return err
		}
		for l := range cfg.Layers {
			ls := &st.attn.layers[l]
			qdim := ls.qHeads * cfg.HeadDim
			kvdim := cfg.KVHeads * cfg.HeadDim
			qkvStride := qdim + 2*kvdim
			ffn := ls.ffn
			groupBuf, ok := fast.groups[ls.qkv]
			if !ok {
				return fmt.Errorf("qmat: TP layer %d qkv group disappeared", l)
			}
			oBuf, ok := fast.mats[ls.o]
			if !ok {
				return fmt.Errorf("qmat: TP layer %d o shard disappeared", l)
			}
			gateUpBuf, ok := fast.groups[ls.gateUp]
			if !ok {
				return fmt.Errorf("qmat: TP layer %d gate/up shard disappeared", l)
			}
			downBuf, ok := fast.mats[ls.down]
			if !ok {
				return fmt.Errorf("qmat: TP layer %d down shard disappeared", l)
			}
			xPtr, wt, xnPtr := b.x.Ptr(), ls.attnNorm.Ptr(), b.xn.Ptr()
			hiddenArg := int32(cfg.Hidden)
			epsArg := cfg.Epsilon
			if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: uint32(n), Y: 1, Z: 1},
				cuda.Dim3{X: 256, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&wt), unsafe.Pointer(&xnPtr),
					unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
				return err
			}
			if err := gemmRows(fast.handle, groupBuf.Ptr(), b.xn.Ptr(), b.qkv.Ptr(),
				n, qkvStride, cfg.Hidden); err != nil {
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
			qHeadsArg, kvHeadsArg := int32(ls.qHeads), int32(cfg.KVHeads)
			headDimArg, ropeDimArg := int32(cfg.HeadDim), int32(cfg.RopeDim)
			strideArg := int32(qkvStride)
			neoxArg := int32(0)
			if cfg.NeoX {
				neoxArg = 1
			}
			if err := st.attn.ropeRowsK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((n*(ls.qHeads+cfg.KVHeads)*half + 127) / 128), Y: 1, Z: 1},
				cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&cosPtr), unsafe.Pointer(&sinPtr),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&qHeadsArg), unsafe.Pointer(&kvHeadsArg),
					unsafe.Pointer(&headDimArg), unsafe.Pointer(&ropeDimArg), unsafe.Pointer(&neoxArg),
					unsafe.Pointer(&strideArg)}); err != nil {
				return err
			}
			kCacheBase, vCacheBase := ls.kKV.Ptr(), ls.vKV.Ptr()
			kvHeadsArg2, headDimArg2 := int32(cfg.KVHeads), int32(cfg.HeadDim)
			maxPosArg := int32(cfg.MaxPos)
			seqsPtr, posesPtr, nposPtr := b.seqMeta.Ptr(), b.posMeta.Ptr(), b.nposMeta.Ptr()
			if err := st.attn.appendBatchK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((n*kvdim + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&kCacheBase), unsafe.Pointer(&vCacheBase),
					unsafe.Pointer(&seqsPtr), unsafe.Pointer(&posesPtr),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&strideArg), unsafe.Pointer(&qdimArg),
					unsafe.Pointer(&kvHeadsArg2), unsafe.Pointer(&headDimArg2), unsafe.Pointer(&maxPosArg)}); err != nil {
				return err
			}
			scoresPtr, attnOutPtr := b.scores.Ptr(), b.attn.Ptr()
			headsArg3, kvHeadsArg3, headDimArg3 := int32(ls.qHeads), int32(cfg.KVHeads), int32(cfg.HeadDim)
			groupArg := int32(cfg.Heads / cfg.KVHeads)
			scaleArg := cfg.Scale
			qStartArg := int32(ls.qStart)
			if err := st.attn.attnBatchK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32(ls.qHeads), Y: uint32(n), Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&kCacheBase), unsafe.Pointer(&vCacheBase),
					unsafe.Pointer(&scoresPtr), unsafe.Pointer(&attnOutPtr),
					unsafe.Pointer(&seqsPtr), unsafe.Pointer(&nposPtr),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&strideArg),
					unsafe.Pointer(&headsArg3), unsafe.Pointer(&kvHeadsArg3), unsafe.Pointer(&headDimArg3),
					unsafe.Pointer(&maxPosArg), unsafe.Pointer(&groupArg),
					unsafe.Pointer(&scaleArg), unsafe.Pointer(&qStartArg)}); err != nil {
				return err
			}
			if err := gemmRows(fast.handle, oBuf.Ptr(), b.attn.Ptr(), b.partial.Ptr(),
				n, cfg.Hidden, qdim); err != nil {
				return err
			}
			if err := record(2 + 4*l); err != nil {
				return err
			}
			if err := reduce(); err != nil {
				return err
			}
			if err := record(3 + 4*l); err != nil {
				return err
			}
			// One kernel over every row instead of n launches: the rows are contiguous and the
			// residual element index is independent of the sequence.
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
			if err := gemmRows(fast.handle, gateUpBuf.Ptr(), b.xn.Ptr(), b.gateUp.Ptr(),
				n, 2*ffn, cfg.Hidden); err != nil {
				return err
			}
			gateUpPtr, gatePtr := b.gateUp.Ptr(), b.gate.Ptr()
			ffnArg := int32(ffn)
			if err := st.attn.siluRowsK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((n*ffn + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&gateUpPtr), unsafe.Pointer(&gatePtr),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&ffnArg)}); err != nil {
				return err
			}
			if err := gemmRows(fast.handle, downBuf.Ptr(), b.gate.Ptr(), b.partial.Ptr(),
				n, cfg.Hidden, ffn); err != nil {
				return err
			}
			if err := record(4 + 4*l); err != nil {
				return err
			}
			if err := reduce(); err != nil {
				return err
			}
			if err := record(5 + 4*l); err != nil {
				return err
			}
			if err := residualRows(st, fast, b.x.Ptr(), b.partial.Ptr(), n*cfg.Hidden); err != nil {
				return err
			}
		}
		if err := record(1); err != nil {
			return err
		}
		// Per layer: 11 kernels plus the two batched KV-append/attention launches.
		launches := 13 * cfg.Layers
		outRows := 2 * n * cfg.Layers
		if cfg.Final || cfg.VocabShard {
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
			rowsOut := cfg.VocabSize
			dst := b.logits
			if cfg.VocabShard {
				rowsOut, dst = cfg.VocabCount, b.localLogits
			}
			if err := gemmRows(fast.handle, lmBuf.Ptr(), b.partial.Ptr(), dst.Ptr(),
				n, rowsOut, cfg.Hidden); err != nil {
				return err
			}
			if cfg.VocabShard {
				if st.nccl == nil {
					return fmt.Errorf("qmat: sharded lm_head needs NCCL")
				}
				full := b.logitsGather
				if cfg.Final {
					full = b.logits
				}
				for i := range n {
					send := devOff(dst.Ptr(), i*cfg.VocabCount*4)
					recv := devOff(full.Ptr(), i*cfg.VocabSize*4)
					if err := st.nccl.AllGather(uintptr(send), uintptr(recv),
						cfg.VocabCount, fast.stream.Handle()); err != nil {
						return err
					}
				}
				if err := st.ctx.MakeCurrent(); err != nil {
					return err
				}
				dst = full
			}
			if cfg.Final {
				if err := st.ctx.CopyFromAsync(fast.stream, b.logitsPin, dst,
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
			} else if err := fast.stream.Sync(); err != nil {
				return fmt.Errorf("qmat: sync sharded TP batch: %w", err)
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
		if events != nil {
			if err := fast.stream.Sync(); err != nil {
				return fmt.Errorf("qmat: sync TP profile: %w", err)
			}
			total, err := events[0].Elapsed(events[1])
			if err != nil {
				return err
			}
			var reduceMs float64
			for l := range cfg.Layers {
				for _, base := range []int{2 + 4*l, 4 + 4*l} {
					ms, err := events[base].Elapsed(events[base+1])
					if err != nil {
						return err
					}
					reduceMs += float64(ms)
				}
			}
			fmt.Fprintf(os.Stderr, "TP profile device=%d batch=%d total=%.3fms allreduce=%.3fms (%.1f%%)\n",
				g.device, n, float64(total), reduceMs, 100*reduceMs/float64(total))
		}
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

// tpFinishRow runs the final norm and lm_head over the given hidden row and downloads its
// logits. With VocabShard every rank computes its slice and all-gathers; only Final downloads.
func (st *gpuState) tpFinishRow(x cuda.DevicePtr) ([]float32, error) {
	if st.attn == nil || (!st.attn.cfg.Final && !st.attn.cfg.VocabShard) {
		return nil, fmt.Errorf("qmat: device TP finish is not initialized on a final or sharded rank")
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
	rows := cfg.VocabSize
	dst := st.attn.logitsDev
	if cfg.VocabShard {
		rows, dst = cfg.VocabCount, st.attn.localLogits
	}
	if err := st.fast.handle.SgemvRowMajor(uintptr(lmBuf.Ptr()), uintptr(on),
		uintptr(dst.Ptr()), rows, cfg.Hidden); err != nil {
		return nil, err
	}
	if cfg.VocabShard {
		if st.nccl == nil {
			return nil, fmt.Errorf("qmat: sharded lm_head needs NCCL")
		}
		full := st.attn.logitsGather
		if cfg.Final {
			full = st.attn.logitsDev
		}
		if err := st.nccl.AllGather(uintptr(dst.Ptr()), uintptr(full.Ptr()), cfg.VocabCount, st.fast.stream.Handle()); err != nil {
			return nil, err
		}
		if err := st.ctx.MakeCurrent(); err != nil {
			return nil, err
		}
		if !cfg.Final {
			if err := st.fast.stream.Sync(); err != nil {
				return nil, fmt.Errorf("qmat: sync sharded TP finish: %w", err)
			}
			return nil, nil
		}
		dst = full
	}
	if err := st.ctx.CopyFromAsync(st.fast.stream, st.attn.logitsPin, dst, cfg.VocabSize*4); err != nil {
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

// DeviceDCPTokensNCCL runs a whole batch step of n sequences through the DCP layer stack in
// one dispatch per rank. Every layer batches the local q-head attention into one
// [n,hidden] all-reduce, applies the replicated FFN to every row and only rank 0 (cfg.Final)
// runs the final norm and lm_head. seqs/poses are the device KV slots and positions; x is
// n*hidden row-major; cos and sin are [sequence][layer][]float32 rope rows. Ranks without
// cfg.Final return nil.
func (g *GPU) DeviceDCPTokensNCCL(seqs, poses []int, x []float32, cos, sin [][][]float32) ([][]float32, error) {
	var out [][]float32
	err := g.dispatch(func(st *gpuState) error {
		if st.attn == nil || st.nccl == nil {
			return fmt.Errorf("qmat: device DCP batch/NCCL is not initialized")
		}
		cfg := st.attn.cfg
		fast := st.fast
		n := len(seqs)
		if n == 0 || len(poses) != n || len(cos) != n || len(sin) != n {
			return fmt.Errorf("qmat: DCP batch has %d sequences, %d positions, %d/%d rope rows",
				n, len(poses), len(cos), len(sin))
		}
		if n > cfg.MaxSeqs {
			return fmt.Errorf("qmat: DCP batch of %d exceeds %d device slots", n, cfg.MaxSeqs)
		}
		if len(x) < n*cfg.Hidden {
			return fmt.Errorf("qmat: DCP batch input has %d values, need %d", len(x), n*cfg.Hidden)
		}
		half := cfg.RopeDim / 2
		for i := range n {
			if seqs[i] < 0 || seqs[i] >= cfg.MaxSeqs {
				return fmt.Errorf("qmat: DCP batch sequence %d outside [0,%d)", seqs[i], cfg.MaxSeqs)
			}
			if poses[i] < 0 || poses[i] >= cfg.MaxPos {
				return fmt.Errorf("qmat: DCP batch position %d outside [0,%d)", poses[i], cfg.MaxPos)
			}
			if len(cos[i]) != cfg.Layers || len(sin[i]) != cfg.Layers {
				return fmt.Errorf("qmat: DCP batch row %d has %d/%d rope layers, want %d",
					i, len(cos[i]), len(sin[i]), cfg.Layers)
			}
			for l := range cfg.Layers {
				if len(cos[i][l]) < half || len(sin[i][l]) < half {
					return fmt.Errorf("qmat: DCP batch row %d layer %d rope has %d/%d values, need %d",
						i, l, len(cos[i][l]), len(sin[i][l]), half)
				}
			}
		}
		b := st.attn.decodeBatch
		if b == nil {
			b = &decodeBatchBuffers{}
			st.attn.decodeBatch = b
		}
		var maxQKV, maxQ, maxFFN int
		for l := range cfg.Layers {
			ls := &st.attn.layers[l]
			qdim := ls.qHeads * cfg.HeadDim
			qkvStride := qdim + 2*cfg.KVHeads*cfg.HeadDim
			maxQKV = max(maxQKV, qkvStride)
			maxQ = max(maxQ, qdim)
			maxFFN = max(maxFFN, ls.ffn)
		}
		if err := b.ensure(st.ctx, cfg, n, maxQKV, maxQ, maxFFN); err != nil {
			return err
		}
		copy(b.xPin.Float32s()[:n*cfg.Hidden], x[:n*cfg.Hidden])
		if err := st.ctx.CopyToAsync(fast.stream, b.x, b.xPin, n*cfg.Hidden*4); err != nil {
			return fmt.Errorf("qmat: upload DCP batch hidden: %w", err)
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
			return fmt.Errorf("qmat: upload DCP batch rope: %w", err)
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
			return fmt.Errorf("qmat: upload DCP batch sequence metadata: %w", err)
		}
		if err := st.ctx.CopyToAsync(fast.stream, b.posMeta, meta.Slice(n*4), n*4); err != nil {
			return fmt.Errorf("qmat: upload DCP batch position metadata: %w", err)
		}
		if err := st.ctx.CopyToAsync(fast.stream, b.nposMeta, meta.Slice(2*n*4), n*4); err != nil {
			return fmt.Errorf("qmat: upload DCP batch npos metadata: %w", err)
		}
		hiddenArg := int32(cfg.Hidden)
		epsArg := cfg.Epsilon
		for l := range cfg.Layers {
			ls := &st.attn.layers[l]
			qdim := ls.qHeads * cfg.HeadDim
			kvdim := cfg.KVHeads * cfg.HeadDim
			qkvStride := qdim + 2*kvdim
			ffn := ls.ffn
			groupBuf, ok := fast.groups[ls.qkv]
			if !ok {
				return fmt.Errorf("qmat: DCP layer %d qkv group disappeared", l)
			}
			oBuf, ok := fast.mats[ls.o]
			if !ok {
				return fmt.Errorf("qmat: DCP layer %d o shard disappeared", l)
			}
			gateUpBuf, ok := fast.groups[ls.gateUp]
			if !ok {
				return fmt.Errorf("qmat: DCP layer %d gate/up group disappeared", l)
			}
			downBuf, ok := fast.mats[ls.down]
			if !ok {
				return fmt.Errorf("qmat: DCP layer %d down matrix disappeared", l)
			}
			xPtr, wt, xnPtr := b.x.Ptr(), ls.attnNorm.Ptr(), b.xn.Ptr()
			if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: uint32(n), Y: 1, Z: 1},
				cuda.Dim3{X: 256, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&wt), unsafe.Pointer(&xnPtr),
					unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
				return err
			}
			if err := gemmRows(fast.handle, groupBuf.Ptr(), b.xn.Ptr(), b.qkv.Ptr(),
				n, qkvStride, cfg.Hidden); err != nil {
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
			qHeadsArg, kvHeadsArg := int32(ls.qHeads), int32(cfg.KVHeads)
			headDimArg, ropeDimArg := int32(cfg.HeadDim), int32(cfg.RopeDim)
			strideArg := int32(qkvStride)
			neoxArg := int32(0)
			if cfg.NeoX {
				neoxArg = 1
			}
			if err := st.attn.ropeRowsK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((n*(ls.qHeads+cfg.KVHeads)*half + 127) / 128), Y: 1, Z: 1},
				cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&cosPtr), unsafe.Pointer(&sinPtr),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&qHeadsArg), unsafe.Pointer(&kvHeadsArg),
					unsafe.Pointer(&headDimArg), unsafe.Pointer(&ropeDimArg), unsafe.Pointer(&neoxArg),
					unsafe.Pointer(&strideArg)}); err != nil {
				return err
			}
			kCacheBase, vCacheBase := ls.kKV.Ptr(), ls.vKV.Ptr()
			kvHeadsArg2, headDimArg2 := int32(cfg.KVHeads), int32(cfg.HeadDim)
			maxPosArg := int32(cfg.MaxPos)
			seqsPtr, posesPtr, nposPtr := b.seqMeta.Ptr(), b.posMeta.Ptr(), b.nposMeta.Ptr()
			if err := st.attn.appendBatchK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((n*kvdim + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&kCacheBase), unsafe.Pointer(&vCacheBase),
					unsafe.Pointer(&seqsPtr), unsafe.Pointer(&posesPtr),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&strideArg), unsafe.Pointer(&qdimArg),
					unsafe.Pointer(&kvHeadsArg2), unsafe.Pointer(&headDimArg2), unsafe.Pointer(&maxPosArg)}); err != nil {
				return err
			}
			scoresPtr, attnOutPtr := b.scores.Ptr(), b.attn.Ptr()
			headsArg3, kvHeadsArg3, headDimArg3 := int32(ls.qHeads), int32(cfg.KVHeads), int32(cfg.HeadDim)
			groupArg := int32(cfg.Heads / cfg.KVHeads)
			scaleArg := cfg.Scale
			qStartArg := int32(ls.qStart)
			if err := st.attn.attnBatchK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32(ls.qHeads), Y: uint32(n), Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&kCacheBase), unsafe.Pointer(&vCacheBase),
					unsafe.Pointer(&scoresPtr), unsafe.Pointer(&attnOutPtr),
					unsafe.Pointer(&seqsPtr), unsafe.Pointer(&nposPtr),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&strideArg),
					unsafe.Pointer(&headsArg3), unsafe.Pointer(&kvHeadsArg3), unsafe.Pointer(&headDimArg3),
					unsafe.Pointer(&maxPosArg), unsafe.Pointer(&groupArg),
					unsafe.Pointer(&scaleArg), unsafe.Pointer(&qStartArg)}); err != nil {
				return err
			}
			if err := gemmRows(fast.handle, oBuf.Ptr(), b.attn.Ptr(), b.partial.Ptr(),
				n, cfg.Hidden, qdim); err != nil {
				return err
			}
			if err := st.nccl.AllReduce(uintptr(b.partial.Ptr()), n*cfg.Hidden, fast.stream.Handle()); err != nil {
				return err
			}
			if err := st.ctx.MakeCurrent(); err != nil {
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
			if err := gemmRows(fast.handle, gateUpBuf.Ptr(), b.xn.Ptr(), b.gateUp.Ptr(),
				n, 2*ffn, cfg.Hidden); err != nil {
				return err
			}
			gateUpPtr, gatePtr := b.gateUp.Ptr(), b.gate.Ptr()
			ffnArg := int32(ffn)
			if err := st.attn.siluRowsK.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((n*ffn + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&gateUpPtr), unsafe.Pointer(&gatePtr),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&ffnArg)}); err != nil {
				return err
			}
			if err := gemmRows(fast.handle, downBuf.Ptr(), b.gate.Ptr(), b.partial.Ptr(),
				n, cfg.Hidden, ffn); err != nil {
				return err
			}
			if err := residualRows(st, fast, b.x.Ptr(), b.partial.Ptr(), n*cfg.Hidden); err != nil {
				return err
			}
		}
		if !cfg.Final {
			if err := fast.stream.Sync(); err != nil {
				return fmt.Errorf("qmat: sync DCP batch: %w", err)
			}
			g.calls.Add(1)
			g.launches.Add(uint64(13 * cfg.Layers))
			g.rows.Add(uint64(cfg.Hidden * n))
			return nil
		}
		in, wt, on := b.x.Ptr(), st.attn.outputNorm.Ptr(), b.xn.Ptr()
		if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: uint32(n), Y: 1, Z: 1},
			cuda.Dim3{X: 256, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&wt), unsafe.Pointer(&on),
				unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
			return err
		}
		lmBuf, ok := fast.mats[cfg.LMHead]
		if !ok {
			return fmt.Errorf("qmat: DCP lm_head disappeared")
		}
		if err := gemmRows(fast.handle, lmBuf.Ptr(), b.xn.Ptr(), b.logits.Ptr(), n, cfg.VocabSize, cfg.Hidden); err != nil {
			return err
		}
		if err := st.ctx.CopyFromAsync(fast.stream, b.logitsPin, b.logits, n*cfg.VocabSize*4); err != nil {
			return fmt.Errorf("qmat: download DCP batch logits: %w", err)
		}
		if err := fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync DCP batch logits: %w", err)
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
