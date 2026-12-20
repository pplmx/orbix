package qmat

import (
	"fmt"
	"os"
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
	localLogits, logitsGather                 cuda.Buffer
	rope                                      cuda.Buffer
	xPin, logitsPin, ropePin                  cuda.HostBuffer
}

// prefillShards selects the per-rank shard widths and the partial sums a device prefill must
// reduce. A single-GPU rank runs whole layers and needs neither collective; DCP shards q/KV heads
// and all-reduces o; TP shards q heads and the FFN and all-reduces both partials.
type prefillShards struct {
	allreduceO   bool
	allreduceFFN bool
}

// DevicePrefill runs a single-sequence prompt through the whole device layer stack. Embeddings
// arrive row-major [rows,hidden]; every layer's activation and KV stay on the device, and only
// the final token's logits are downloaded. cos/sin are per layer, each flattened [rows,half].
// The Residual variants stop before the final norm and lm_head and download every position's
// hidden row, which is what Embed pools.
func (g *GPU) DevicePrefill(seq, start int, x []float32, cos, sin [][]float32) ([]float32, error) {
	return g.devicePrefill(seq, start, x, cos, sin, true, prefillShards{}, false)
}

// DevicePrefillDCP is the DCP2 rank prefill: local q/KV heads, an NCCL all-reduce of each
// layer's o partial, replicated FFN. Only the final rank returns logits; other ranks return nil.
func (g *GPU) DevicePrefillDCP(seq, start int, x []float32, cos, sin [][]float32) ([]float32, error) {
	return g.devicePrefill(seq, start, x, cos, sin, g.StateFinal(), prefillShards{allreduceO: true}, false)
}

// DevicePrefillTP is the tensor-parallel rank prefill: a contiguous local q-head slice, the full
// replicated KV, and the local FFN row/column shard. Each layer all-reduces its o and FFN partials
// over NCCL before both residual adds. Only the final rank returns logits.
func (g *GPU) DevicePrefillTP(seq, start int, x []float32, cos, sin [][]float32) ([]float32, error) {
	return g.devicePrefill(seq, start, x, cos, sin, g.StateFinal() || g.StateVocabShard(),
		prefillShards{allreduceO: true, allreduceFFN: true}, false)
}

// StateVocabShard reports whether this rank owns a vocabulary slice and must join the final
// lm_head gather.
func (g *GPU) StateVocabShard() bool {
	shard := false
	_ = g.dispatch(func(st *gpuState) error {
		shard = st.attn != nil && st.attn.cfg.VocabShard
		return nil
	})
	return shard
}

// DevicePrefillHidden is the non-final PP stage: it runs only this stage's local layers and
// returns the full hidden rows to the host for the next stage. The local KV stays in this rank's
// cache; the final stage uses DevicePrefill for logits.
func (g *GPU) DevicePrefillHidden(seq, start int, x []float32, cos, sin [][]float32) ([]float32, error) {
	return g.devicePrefill(seq, start, x, cos, sin, false, prefillShards{}, true)
}

// DevicePrefillResidual runs the whole device layer stack and returns every position's final
// residual rows instead of the logits. Embedding pools those rows, so a caller that only needs
// the residual does not have to run the final norm and lm_head.
func (g *GPU) DevicePrefillResidual(seq, start int, x []float32, cos, sin [][]float32) ([]float32, error) {
	return g.devicePrefill(seq, start, x, cos, sin, false, prefillShards{}, true)
}

// DevicePrefillDCPResidual is DevicePrefillResidual for a DCP rank: local q/KV heads and an
// all-reduce of each layer's o partial, with replicated FFN.
func (g *GPU) DevicePrefillDCPResidual(seq, start int, x []float32, cos, sin [][]float32) ([]float32, error) {
	return g.devicePrefill(seq, start, x, cos, sin, false, prefillShards{allreduceO: true}, true)
}

// DevicePrefillTPResidual is DevicePrefillResidual for a tensor-parallel rank: the local q-head
// slice and FFN shard, all-reducing both partials per layer. Every rank computes the same
// residual rows.
func (g *GPU) DevicePrefillTPResidual(seq, start int, x []float32, cos, sin [][]float32) ([]float32, error) {
	return g.devicePrefill(seq, start, x, cos, sin, false,
		prefillShards{allreduceO: true, allreduceFFN: true}, true)
}

// StateFinal reports whether this rank owns the final norm/lm_head. It is used by the DCP
// prefill entry point to decide whether a rank produces logits.
func (g *GPU) StateFinal() bool {
	final := false
	_ = g.dispatch(func(st *gpuState) error {
		final = st.attn != nil && st.attn.cfg.Final
		return nil
	})
	return final
}

func (g *GPU) devicePrefill(seq, start int, x []float32, cos, sin [][]float32, final bool, shards prefillShards, downloadHidden bool) ([]float32, error) {
	var out []float32
	err := g.dispatch(func(st *gpuState) error {
		if st.attn == nil {
			return fmt.Errorf("qmat: device prefill is not initialized")
		}
		if st.fast != nil && st.fast.stream != nil {
			defer func() { _ = st.fast.stream.Sync() }()
		}
		cfg := st.attn.cfg
		if final && !cfg.Final && !cfg.VocabShard {
			return fmt.Errorf("qmat: device prefill needs the final or a sharded rank")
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
		if cfg.HeadDim > 128 || cfg.HeadDim%4 != 0 {
			return fmt.Errorf("qmat: device prefill attention supports head dim <= 128 and divisible by 4, got %d", cfg.HeadDim)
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
		profile := os.Getenv("ORBIX_PREFILL_PROFILE") != ""
		const stages = 13
		var events []*cuda.Event
		if profile {
			events = make([]*cuda.Event, (cfg.Layers*stages+1)*2)
			for i := range events {
				ev, err := st.ctx.NewEvent()
				if err != nil {
					return err
				}
				events[i] = ev
			}
			defer func() {
				for _, ev := range events {
					_ = ev.Close()
				}
			}()
		}
		mark := func(layer, stage, phase int) {
			if !profile {
				return
			}
			idx := ((layer*stages)+stage)*2 + phase
			_ = events[idx].Record(fast.stream)
		}
		markFinal := func(phase int) {
			if !profile {
				return
			}
			_ = events[cfg.Layers*stages*2+phase].Record(fast.stream)
		}
		copy(pf.xPin.Float32s()[:rows*cfg.Hidden], x)
		if err := st.ctx.CopyToAsync(fast.stream, pf.x, pf.xPin, rows*cfg.Hidden*4); err != nil {
			return err
		}
		// Stage every layer's rope table in one pinned buffer and upload it once. Reusing one
		// per-layer pinned slice lets the next layer's CPU copy race the previous async H2D copy.
		ropeFloats := 2 * rows * half
		ropePin := pf.ropePin.Float32s()
		for l := range cfg.Layers {
			base := l * ropeFloats
			copy(ropePin[base:base+rows*half], cos[l][:rows*half])
			copy(ropePin[base+rows*half:base+2*rows*half], sin[l][:rows*half])
		}
		if err := st.ctx.CopyToAsync(fast.stream, pf.rope, pf.ropePin, cfg.Layers*ropeFloats*4); err != nil {
			return err
		}
		kvdim := cfg.KVHeads * cfg.HeadDim
		group := cfg.Heads / cfg.KVHeads
		for l := range cfg.Layers {
			ls := &st.attn.layers[l]
			// A TP rank holds a contiguous q-head slice and the whole replicated KV; DCP holds a
			// whole local q/KV-head set. Both read the split resolved at init.
			qHeads := ls.qHeads
			if qHeads <= 0 {
				qHeads = cfg.Heads
			}
			qdim := qHeads * cfg.HeadDim
			qkvStride := qdim + 2*kvdim
			ffn := ls.ffn
			if ffn <= 0 {
				ffn = cfg.FFN
			}
			// attention norm and qkv projection
			mark(l, 0, 0)
			if err := st.batchRMSNorm(pf.x.Ptr(), ls.attnNorm.Ptr(), pf.xn.Ptr(), rows, cfg.Hidden); err != nil {
				return err
			}
			mark(l, 0, 1)
			mark(l, 1, 0)
			qkvW, ok := fast.groups[ls.qkv]
			if !ok {
				return fmt.Errorf("qmat: prefill layer %d qkv group disappeared", l)
			}
			if err := gemmRows(fast.handle, qkvW.Ptr(), pf.xn.Ptr(), pf.qkv.Ptr(), rows, qkvStride, cfg.Hidden); err != nil {
				return err
			}
			mark(l, 1, 1)
			mark(l, 2, 0)
			qkvPtr := pf.qkv.Ptr()
			qb, kb, vb := ls.qb.Ptr(), ls.kb.Ptr(), ls.vb.Ptr()
			qdimArg, kvdimArg, rowsArg := int32(qdim), int32(kvdim), int32(rows)
			if err := pf.qkvBiasRows.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((rows*qkvStride + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&qb), unsafe.Pointer(&kb), unsafe.Pointer(&vb),
					unsafe.Pointer(&rowsArg), unsafe.Pointer(&qdimArg), unsafe.Pointer(&kvdimArg)}); err != nil {
				return err
			}
			if err := st.launchQKNorm(ls, qkvPtr, rows, qHeads, cfg.KVHeads, cfg.HeadDim, qkvStride); err != nil {
				return err
			}
			cosPtr := devOff(pf.rope.Ptr(), l*ropeFloats*4)
			sinPtr := devOff(cosPtr, rows*half*4)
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
					unsafe.Pointer(&headDimArg), unsafe.Pointer(&ropeDimArg), unsafe.Pointer(&neoxArg), unsafe.Pointer(&strideArg)}); err != nil {
				return err
			}
			mark(l, 2, 1)
			mark(l, 3, 0)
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
			mark(l, 3, 1)
			mark(l, 4, 0)
			attnOut := pf.attn.Ptr()
			scaleArg := cfg.Scale
			softcapArg := cfg.Softcap
			windowArg := int32(ls.window)
			groupArg := int32(group)
			qStartArg := int32(ls.qStart)
			nArg := int32(rows)
			if err := pf.attnPrefill.LaunchOn(fast.stream,
				cuda.Dim3{X: uint32((rows + 15) / 16), Y: uint32(qHeads), Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
				[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&kCache), unsafe.Pointer(&vCache),
					unsafe.Pointer(&attnOut), unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg),
					unsafe.Pointer(&headDimArg), unsafe.Pointer(&maxPosArg), unsafe.Pointer(&nArg),
					unsafe.Pointer(&startArg), unsafe.Pointer(&groupArg), unsafe.Pointer(&scaleArg),
					unsafe.Pointer(&strideArg), unsafe.Pointer(&qStartArg),
					unsafe.Pointer(&softcapArg), unsafe.Pointer(&windowArg)}); err != nil {
				return err
			}
			mark(l, 4, 1)
			mark(l, 5, 0)
			oW, ok := fast.mats[ls.o]
			if !ok {
				return fmt.Errorf("qmat: prefill layer %d o matrix disappeared", l)
			}
			if err := gemmRows(fast.handle, oW.Ptr(), pf.attn.Ptr(), pf.o.Ptr(), rows, cfg.Hidden, qdim); err != nil {
				return err
			}
			mark(l, 5, 1)
			if shards.allreduceO {
				if st.nccl == nil {
					return fmt.Errorf("qmat: device prefill o all-reduce needs NCCL")
				}
				if err := st.nccl.AllReduce(uintptr(pf.o.Ptr()), rows*cfg.Hidden, fast.stream.Handle()); err != nil {
					return err
				}
				if err := st.ctx.MakeCurrent(); err != nil {
					return err
				}
			}
			mark(l, 6, 0)
			if err := st.postNormRows(pf.o.Ptr(), &ls.attnPostNorm, rows); err != nil {
				return err
			}
			if err := residualRows(st, fast, pf.x.Ptr(), pf.o.Ptr(), rows*cfg.Hidden); err != nil {
				return err
			}
			mark(l, 6, 1)
			if !cfg.SkipFFN {
				// FFN
				mark(l, 7, 0)
				if err := st.batchRMSNorm(pf.x.Ptr(), ls.ffnNorm.Ptr(), pf.xn.Ptr(), rows, cfg.Hidden); err != nil {
					return err
				}
				mark(l, 7, 1)
				mark(l, 8, 0)
				gateW, ok := fast.groups[ls.gateUp]
				if !ok {
					return fmt.Errorf("qmat: prefill layer %d gate/up group disappeared", l)
				}
				if err := gemmRows(fast.handle, gateW.Ptr(), pf.xn.Ptr(), pf.gateUp.Ptr(), rows, 2*ffn, cfg.Hidden); err != nil {
					return err
				}
				mark(l, 8, 1)
				mark(l, 9, 0)
				gateUpPtr, gatePtr := pf.gateUp.Ptr(), pf.gate.Ptr()
				ffnArg := int32(ffn)
				_, gateRowsK := st.gateActivation()
				if err := gateRowsK.LaunchOn(fast.stream,
					cuda.Dim3{X: uint32((rows*ffn + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
					[]unsafe.Pointer{unsafe.Pointer(&gateUpPtr), unsafe.Pointer(&gatePtr),
						unsafe.Pointer(&rowsArg), unsafe.Pointer(&ffnArg)}); err != nil {
					return err
				}
				mark(l, 9, 1)
				mark(l, 10, 0)
				downW, ok := fast.mats[ls.down]
				if !ok {
					return fmt.Errorf("qmat: prefill layer %d down matrix disappeared", l)
				}
				if err := gemmRows(fast.handle, downW.Ptr(), pf.gate.Ptr(), pf.o.Ptr(), rows, cfg.Hidden, ffn); err != nil {
					return err
				}
				mark(l, 10, 1)
				if shards.allreduceFFN {
					if st.nccl == nil {
						return fmt.Errorf("qmat: device prefill FFN all-reduce needs NCCL")
					}
					if err := st.nccl.AllReduce(uintptr(pf.o.Ptr()), rows*cfg.Hidden, fast.stream.Handle()); err != nil {
						return err
					}
					if err := st.ctx.MakeCurrent(); err != nil {
						return err
					}
				}
				mark(l, 11, 0)
				if err := st.postNormRows(pf.o.Ptr(), &ls.ffnPostNorm, rows); err != nil {
					return err
				}
				if err := residualRows(st, fast, pf.x.Ptr(), pf.o.Ptr(), rows*cfg.Hidden); err != nil {
					return err
				}
				mark(l, 11, 1)
			}
		}
		if final && cfg.VocabShard {
			markFinal(0)
			last := devOff(pf.x.Ptr(), (rows-1)*cfg.Hidden*4)
			if err := st.rowRMSNorm(last, st.attn.outputNorm.Ptr(), pf.xn.Ptr()); err != nil {
				return err
			}
			lmBuf, ok := fast.mats[cfg.LMHead]
			if !ok {
				return fmt.Errorf("qmat: prefill lm_head shard disappeared")
			}
			if err := fast.handle.SgemvRowMajor(uintptr(lmBuf.Ptr()), uintptr(pf.xn.Ptr()),
				uintptr(pf.localLogits.Ptr()), cfg.VocabCount, cfg.Hidden); err != nil {
				return fmt.Errorf("qmat: prefill shard gemv rows=%d hidden=%d vocab=%d localBytes=%d: %w",
					cfg.VocabCount, cfg.Hidden, cfg.VocabSize, pf.localLogits.Size(), err)
			}
			if st.nccl == nil {
				return fmt.Errorf("qmat: sharded prefill needs NCCL")
			}
			full := pf.logitsGather
			if cfg.Final {
				full = pf.logits
			}
			if err := st.nccl.AllGather(uintptr(pf.localLogits.Ptr()), uintptr(full.Ptr()),
				cfg.VocabCount, fast.stream.Handle()); err != nil {
				return err
			}
			if err := st.ctx.MakeCurrent(); err != nil {
				return err
			}
			if err := fast.stream.Sync(); err != nil {
				return fmt.Errorf("qmat: sync sharded prefill: %w", err)
			}
			markFinal(1)
			if cfg.Final {
				if err := st.ctx.CopyFromAsync(fast.stream, pf.logitsPin, full, cfg.VocabSize*4); err != nil {
					return err
				}
				if err := fast.stream.Sync(); err != nil {
					return err
				}
				out = append([]float32(nil), pf.logitsPin.Float32s()[:cfg.VocabSize]...)
			}
		}
		if final && !cfg.VocabShard {
			markFinal(0)
			// final norm on the last row, then lm_head
			last := devOff(pf.x.Ptr(), (rows-1)*cfg.Hidden*4)
			if err := st.rowRMSNorm(last, st.attn.outputNorm.Ptr(), pf.xn.Ptr()); err != nil {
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
			markFinal(1)
			out = append([]float32(nil), pf.logitsPin.Float32s()[:cfg.VocabSize]...)
		} else if downloadHidden {
			if err := st.ctx.CopyFromAsync(fast.stream, pf.xPin, pf.x, rows*cfg.Hidden*4); err != nil {
				return fmt.Errorf("qmat: download stage hidden: %w", err)
			}
			if err := fast.stream.Sync(); err != nil {
				return fmt.Errorf("qmat: sync stage prefill: %w", err)
			}
			out = append([]float32(nil), pf.xPin.Float32s()[:rows*cfg.Hidden]...)
		}
		if profile {
			// The event elapsed path needs one final synchronization after the hidden download.
			if err := fast.stream.Sync(); err != nil {
				return err
			}
			sums := make([]float64, stages)
			for l := range cfg.Layers {
				for stage := range stages {
					idx := ((l * stages) + stage) * 2
					ms, err := events[idx].Elapsed(events[idx+1])
					if err == nil {
						sums[stage] += float64(ms)
					}
				}
			}
			if final {
				idx := cfg.Layers * stages * 2
				ms, _ := events[idx].Elapsed(events[idx+1])
				sums[12] += float64(ms)
			}
			names := []string{"attn_norm", "qkv_gemm", "bias_rope", "kv_append", "attention",
				"o_gemm", "attn_residual", "ffn_norm", "gateup_gemm", "silu", "down_gemm",
				"ffn_residual", "final"}
			var total float64
			for _, v := range sums {
				total += v
			}
			fmt.Fprintf(os.Stderr, "qmat prefill profile rows=%d total=%.1fms\n", rows, total)
			for i, v := range sums {
				pct := 0.0
				if total > 0 {
					pct = 100 * v / total
				}
				fmt.Fprintf(os.Stderr, "  %-14s %8.2fms %5.1f%%\n", names[i], v, pct)
			}
		}
		g.calls.Add(1)
		launches := cfg.Layers * 13
		if final {
			launches += 2
		}
		g.launches.Add(uint64(launches))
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

// residualOneRow applies x += add for one hidden row. It is the single-row arm of residualRows
// and keeps the same launch geometry as the prefill and TP paths.
func residualOneRow(st *gpuState, fast *fastState, x, add cuda.DevicePtr, hidden int) error {
	return residualRows(st, fast, x, add, hidden)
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
		if cfg.Final {
			if pf.logits, err = ctx.Alloc(cfg.VocabSize * 4); err != nil {
				return nil, err
			}
			if pf.logitsPin, err = ctx.AllocHost(cfg.VocabSize * 4); err != nil {
				return nil, err
			}
		}
		st.prefill = pf
	}
	if pf.rows >= rows {
		return pf, nil
	}
	pf.free(ctx)
	half := cfg.RopeDim / 2
	kvdim := cfg.KVHeads * cfg.HeadDim
	qdim, ffn := 0, 0
	for i := range st.attn.layers {
		ls := &st.attn.layers[i]
		if d := ls.qHeads * cfg.HeadDim; d > qdim {
			qdim = d
		}
		if !cfg.SkipFFN && ls.ffn > ffn {
			ffn = ls.ffn
		}
	}
	allocs := []struct {
		dst *cuda.Buffer
		n   int
	}{
		{&pf.x, rows * cfg.Hidden}, {&pf.xn, rows * cfg.Hidden},
		{&pf.qkv, rows * (qdim + 2*kvdim)}, {&pf.attn, rows * qdim},
		{&pf.o, rows * cfg.Hidden}, {&pf.rope, cfg.Layers * 2 * rows * half},
	}
	if !cfg.SkipFFN {
		allocs = append(allocs,
			struct {
				dst *cuda.Buffer
				n   int
			}{&pf.gateUp, rows * 2 * ffn},
			struct {
				dst *cuda.Buffer
				n   int
			}{&pf.gate, rows * ffn})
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
	if pf.ropePin, err = ctx.AllocHost(cfg.Layers * 2 * rows * half * 4); err != nil {
		pf.free(ctx)
		return nil, fmt.Errorf("qmat: prefill rope pin: %w", err)
	}
	if cfg.Final {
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
	}
	if cfg.VocabShard {
		if pf.localLogits.Size() == 0 {
			if pf.localLogits, err = ctx.Alloc(cfg.VocabCount * 4); err != nil {
				pf.free(ctx)
				return nil, err
			}
		}
		if !cfg.Final && pf.logitsGather.Size() == 0 {
			if pf.logitsGather, err = ctx.Alloc(cfg.VocabSize * 4); err != nil {
				pf.free(ctx)
				return nil, err
			}
		}
	}
	pf.rows = rows
	return pf, nil
}

func (p *prefillState) free(ctx *cuda.Context) {
	for _, b := range []*cuda.Buffer{&p.x, &p.xn, &p.qkv, &p.attn, &p.o, &p.gateUp, &p.gate, &p.logits,
		&p.localLogits, &p.logitsGather, &p.rope} {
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
