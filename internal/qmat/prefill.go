package qmat

import (
	"fmt"
	"unsafe"

	"github.com/pplmx/orbix/internal/cublas"
	"github.com/pplmx/orbix/internal/cuda"
)

type prefillState struct {
	qkvBiasRows  *cuda.Kernel
	ropeRows     *cuda.Kernel
	kvAppendRows *cuda.Kernel
	attnPrefill  *cuda.Kernel
	siluRows     *cuda.Kernel

	rows                                      int
	x, xn, qkv, attn, o, gateUp, gate, logits cuda.Buffer
	rope                                      cuda.Buffer
	xPin, logitsPin, ropePin                  cuda.HostBuffer
}

// DevicePrefill runs a single-sequence prompt through the whole device layer stack. Embeddings
// arrive row-major [rows,hidden]; every layer's activation and KV stay on the device, and only
// the final token's logits are downloaded. cos/sin are per layer, each flattened [rows,half].
func (g *GPU) DevicePrefill(seq, start int, x []float32, cos, sin [][]float32) ([]float32, error) {
	var out []float32
	err := g.dispatch(func(st *gpuState) error {
		if st.attn == nil {
			return fmt.Errorf("qmat: device prefill is not initialized")
		}
		cfg := st.attn.cfg
		if !cfg.Final {
			return fmt.Errorf("qmat: device prefill needs the final rank")
		}
		if seq < 0 || seq >= cfg.MaxSeqs {
			return fmt.Errorf("qmat: prefill sequence %d outside [0,%d)", seq, cfg.MaxSeqs)
		}
		if len(x) == 0 || len(x)%cfg.Hidden != 0 {
			return fmt.Errorf("qmat: prefill input has %d values, not a multiple of hidden %d", len(x), cfg.Hidden)
		}
		rows := len(x) / cfg.Hidden
		if rows <= 0 || start < 0 || start+rows > cfg.MaxPos {
			return fmt.Errorf("qmat: prefill [%d,%d) outside the context %d", start, start+rows, cfg.MaxPos)
		}
		if cfg.HeadDim > 64 {
			return fmt.Errorf("qmat: device prefill attention supports head dim <= 64, got %d", cfg.HeadDim)
		}
		if len(cos) != cfg.Layers || len(sin) != cfg.Layers {
			return fmt.Errorf("qmat: prefill has %d/%d rope layers, want %d", len(cos), len(sin), cfg.Layers)
		}
		half := cfg.RopeDim / 2
		for l := range cfg.Layers {
			if len(cos[l]) < rows*half || len(sin[l]) < rows*half {
				return fmt.Errorf("qmat: prefill layer %d rope has %d/%d values, need %d",
					l, len(cos[l]), len(sin[l]), rows*half)
			}
		}
		fast := st.fast
		if fast == nil {
			return fmt.Errorf("qmat: device prefill needs the fast weights")
		}
		pf, err := st.ensurePrefill(st.ctx, cfg, rows)
		if err != nil {
			return err
		}
		copy(pf.xPin.Float32s()[:rows*cfg.Hidden], x)
		if err := st.ctx.CopyToAsync(fast.stream, pf.x, pf.xPin, rows*cfg.Hidden*4); err != nil {
			return err
		}
		hiddenArg, epsArg := int32(cfg.Hidden), cfg.Epsilon
		qdim, kvdim := cfg.Heads*cfg.HeadDim, cfg.KVHeads*cfg.HeadDim
		qkvStride := qdim + 2*kvdim
		group := cfg.Heads / cfg.KVHeads
		for l := range cfg.Layers {
			ls := &st.attn.layers[l]
			// attention norm and qkv projection
			in, wt, on := pf.x.Ptr(), ls.attnNorm.Ptr(), pf.xn.Ptr()
			if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: uint32(rows), Y: 1, Z: 1},
				cuda.Dim3{X: 256, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&wt), unsafe.Pointer(&on),
					unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
				return err
			}
			qkvW, ok := fast.groups[ls.qkv]
			if !ok {
				return fmt.Errorf("qmat: prefill layer %d qkv group disappeared", l)
			}
			if err := gemmRows(fast.handle, qkvW.Ptr(), pf.xn.Ptr(), pf.qkv.Ptr(), rows, qkvStride, cfg.Hidden); err != nil {
				return err
			}
			qkvPtr := pf.qkv.Ptr()
			qb, kb, vb := ls.qb.Ptr(), ls.kb.Ptr(), ls.vb.Ptr()
			qdimArg, kvdimArg, rowsArg := int32(qdim), int32(kvdim), int32(rows)
			if err := pf.qkvBiasRows.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((rows*qkvStride + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&qb), unsafe.Pointer(&kb), unsafe.Pointer(&vb),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&qdimArg), unsafe.Pointer(&kvdimArg)}); err != nil {
				return err
			}
			copy(pf.ropePin.Float32s()[:rows*half], cos[l][:rows*half])
			copy(pf.ropePin.Float32s()[rows*half:2*rows*half], sin[l][:rows*half])
			if err := st.ctx.CopyToAsync(fast.stream, pf.rope, pf.ropePin, 2*rows*half*4); err != nil {
				return err
			}
			cosPtr := pf.rope.Ptr()
			sinPtr := devOff(cosPtr, rows*half*4)
			headsArg, kvHeadsArg := int32(cfg.Heads), int32(cfg.KVHeads)
			headDimArg, ropeDimArg, strideArg := int32(cfg.HeadDim), int32(cfg.RopeDim), int32(qkvStride)
			neoxArg := int32(0)
			if cfg.NeoX {
				neoxArg = 1
			}
			if err := pf.ropeRows.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((rows*(cfg.Heads+cfg.KVHeads)*half + 127) / 128), Y: 1, Z: 1},
				cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&cosPtr), unsafe.Pointer(&sinPtr),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg),
					unsafe.Pointer(&headDimArg), unsafe.Pointer(&ropeDimArg), unsafe.Pointer(&neoxArg), unsafe.Pointer(&strideArg)}); err != nil {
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
					unsafe.Pointer(&maxPosArg), unsafe.Pointer(&startArg), unsafe.Pointer(&strideArg), unsafe.Pointer(&qdimArg)}); err != nil {
				return err
			}
			attnOut := pf.attn.Ptr()
			scaleArg := cfg.Scale
			groupArg := int32(group)
			nArg := int32(rows)
			if err := pf.attnPrefill.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32(rows), Y: uint32(cfg.Heads), Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&kCache), unsafe.Pointer(&vCache),
					unsafe.Pointer(&attnOut), unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg),
					unsafe.Pointer(&headDimArg), unsafe.Pointer(&maxPosArg), unsafe.Pointer(&nArg),
					unsafe.Pointer(&startArg), unsafe.Pointer(&groupArg), unsafe.Pointer(&scaleArg), unsafe.Pointer(&strideArg)}); err != nil {
				return err
			}
			oW, ok := fast.mats[ls.o]
			if !ok {
				return fmt.Errorf("qmat: prefill layer %d o matrix disappeared", l)
			}
			if err := gemmRows(fast.handle, oW.Ptr(), pf.attn.Ptr(), pf.o.Ptr(), rows, cfg.Hidden, qdim); err != nil {
				return err
			}
			if err := residualRows(st, fast, pf.x.Ptr(), pf.o.Ptr(), rows*cfg.Hidden); err != nil {
				return err
			}
			// FFN
			in, wt, on = pf.x.Ptr(), ls.ffnNorm.Ptr(), pf.xn.Ptr()
			if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: uint32(rows), Y: 1, Z: 1},
				cuda.Dim3{X: 256, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&in), unsafe.Pointer(&wt), unsafe.Pointer(&on),
					unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
				return err
			}
			gateW, ok := fast.groups[ls.gateUp]
			if !ok {
				return fmt.Errorf("qmat: prefill layer %d gate/up group disappeared", l)
			}
			if err := gemmRows(fast.handle, gateW.Ptr(), pf.xn.Ptr(), pf.gateUp.Ptr(), rows, 2*cfg.FFN, cfg.Hidden); err != nil {
				return err
			}
			gateUpPtr, gatePtr := pf.gateUp.Ptr(), pf.gate.Ptr()
			ffnArg := int32(cfg.FFN)
			if err := pf.siluRows.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((rows*cfg.FFN + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&gateUpPtr), unsafe.Pointer(&gatePtr),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&ffnArg)}); err != nil {
				return err
			}
			downW, ok := fast.mats[ls.down]
			if !ok {
				return fmt.Errorf("qmat: prefill layer %d down matrix disappeared", l)
			}
			if err := gemmRows(fast.handle, downW.Ptr(), pf.gate.Ptr(), pf.o.Ptr(), rows, cfg.Hidden, cfg.FFN); err != nil {
				return err
			}
			if err := residualRows(st, fast, pf.x.Ptr(), pf.o.Ptr(), rows*cfg.Hidden); err != nil {
				return err
			}
		}
		// final norm on the last row, then lm_head
		last := devOff(pf.x.Ptr(), (rows-1)*cfg.Hidden*4)
		on := pf.xn.Ptr()
		outNorm := st.attn.outputNorm.Ptr()
		if err := st.attn.rmsK.LaunchOn(fast.stream, cuda.Dim3{X: 1, Y: 1, Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&last), unsafe.Pointer(&outNorm), unsafe.Pointer(&on),
				unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
			return err
		}
		lmBuf, ok := fast.mats[cfg.LMHead]
		if !ok {
			return fmt.Errorf("qmat: prefill lm_head disappeared")
		}
		if err := fast.handle.SgemvRowMajor(uintptr(lmBuf.Ptr()), uintptr(pf.xn.Ptr()),
			uintptr(pf.logits.Ptr()), cfg.VocabSize, cfg.Hidden); err != nil {
			return err
		}
		if err := st.ctx.CopyFromAsync(fast.stream, pf.logitsPin, pf.logits, cfg.VocabSize*4); err != nil {
			return err
		}
		if err := fast.stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync prefill: %w", err)
		}
		out = append([]float32(nil), pf.logitsPin.Float32s()[:cfg.VocabSize]...)
		g.calls.Add(1)
		g.launches.Add(uint64(cfg.Layers*11 + 4))
		g.rows.Add(uint64(rows * cfg.Layers))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

func gemmRows(h *cublas.Handle, w, x, y cuda.DevicePtr, rows, out, in int) error {
	// Row-major weights W[out,in], activations X[rows,in], output Y[rows,out]:
	// column-major C[out,rows] = op(A)=W * B=X^T.
	return h.GemmEx(cublas.OpT, cublas.OpN, out, rows, in,
		1, uintptr(w), cublas.DataF32, in,
		uintptr(x), cublas.DataF32, in,
		0, uintptr(y), cublas.DataF32, out, cublas.ComputeF32)
}

func residualRows(st *gpuState, fast *fastState, x, add cuda.DevicePtr, total int) error {
	totalArg := int32(total)
	xPtr, addPtr := x, add
	return st.attn.residualK.LaunchOn(fast.stream,
		cuda.Dim3{X: uint32((total + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&addPtr), unsafe.Pointer(&totalArg)})
}

func (st *gpuState) ensurePrefill(ctx *cuda.Context, cfg DeviceAttentionConfig, rows int) (*prefillState, error) {
	pf := st.prefill
	if pf == nil {
		var err error
		pf = &prefillState{}
		for name, dst := range map[string]**cuda.Kernel{
			"qkv_bias_rows":     &pf.qkvBiasRows,
			"rope_qk_rows":      &pf.ropeRows,
			"kv_append_rows":    &pf.kvAppendRows,
			"attention_prefill": &pf.attnPrefill,
			"silu_mul_rows":     &pf.siluRows,
		} {
			k, err := st.attn.module.Kernel(name)
			if err != nil {
				return nil, fmt.Errorf("qmat: prefill kernel %s: %w", name, err)
			}
			*dst = k
		}
		if pf.logits, err = ctx.Alloc(cfg.VocabSize * 4); err != nil {
			return nil, err
		}
		if pf.logitsPin, err = ctx.AllocHost(cfg.VocabSize * 4); err != nil {
			return nil, err
		}
		st.prefill = pf
	}
	if pf.rows >= rows {
		return pf, nil
	}
	pf.free(ctx)
	half := cfg.RopeDim / 2
	qdim, kvdim := cfg.Heads*cfg.HeadDim, cfg.KVHeads*cfg.HeadDim
	allocs := []struct {
		dst *cuda.Buffer
		n   int
	}{
		{&pf.x, rows * cfg.Hidden}, {&pf.xn, rows * cfg.Hidden},
		{&pf.qkv, rows * (qdim + 2*kvdim)}, {&pf.attn, rows * qdim},
		{&pf.o, rows * cfg.Hidden}, {&pf.gateUp, rows * 2 * cfg.FFN},
		{&pf.gate, rows * cfg.FFN}, {&pf.rope, 2 * rows * half},
	}
	for _, a := range allocs {
		buf, err := ctx.Alloc(a.n * 4)
		if err != nil {
			pf.free(ctx)
			return nil, fmt.Errorf("qmat: prefill buffer %d floats: %w", a.n, err)
		}
		*a.dst = buf
	}
	var err error
	if pf.xPin, err = ctx.AllocHost(rows * cfg.Hidden * 4); err != nil {
		pf.free(ctx)
		return nil, fmt.Errorf("qmat: prefill input pin: %w", err)
	}
	if pf.ropePin, err = ctx.AllocHost(2 * rows * half * 4); err != nil {
		pf.free(ctx)
		return nil, fmt.Errorf("qmat: prefill rope pin: %w", err)
	}
	if pf.logits.Size() == 0 {
		if pf.logits, err = ctx.Alloc(cfg.VocabSize * 4); err != nil {
			pf.free(ctx)
			return nil, err
		}
	}
	if pf.logitsPin.Size() == 0 {
		if pf.logitsPin, err = ctx.AllocHost(cfg.VocabSize * 4); err != nil {
			pf.free(ctx)
			return nil, err
		}
	}
	pf.rows = rows
	return pf, nil
}

func (p *prefillState) free(ctx *cuda.Context) {
	for _, b := range []*cuda.Buffer{&p.x, &p.xn, &p.qkv, &p.attn, &p.o, &p.gateUp, &p.gate, &p.logits, &p.rope} {
		if b.Size() > 0 {
			_ = ctx.Free(*b)
			*b = cuda.Buffer{}
		}
	}
	for _, h := range []*cuda.HostBuffer{&p.xPin, &p.logitsPin, &p.ropePin} {
		if h.Size() > 0 {
			_ = ctx.FreeHost(*h)
			*h = cuda.HostBuffer{}
		}
	}
	p.rows = 0
}
