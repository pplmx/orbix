package llama

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/pplmx/orbix/internal/nccl"
	"github.com/pplmx/orbix/internal/parallel"
	"github.com/pplmx/orbix/internal/qmat"
)

// expertCount returns how many experts a layer's expert tensor provides under either
// representation: widened slices or one encoded matrix per expert.
func expertCount(f [][]float32, q []*qmat.Matrix) int {
	return max(len(f), len(q))
}

// expertMatrix returns expert e's matrix for EP upload, preferring the encoded tensor the loader
// kept over a widened copy. A widened slice becomes an F32 matrix; an encoded matrix is returned
// directly so the GPU upload dequantizes it once without a second host copy.
func expertMatrix(f [][]float32, q []*qmat.Matrix, e, rows, cols int, name string) (*qmat.Matrix, error) {
	if e >= 0 && e < len(q) && q[e] != nil {
		m := q[e]
		if m.Rows() != rows || m.Cols() != cols {
			return nil, fmt.Errorf("%s expert %d has shape %dx%d, want %dx%d",
				name, e, m.Rows(), m.Cols(), rows, cols)
		}
		return m, nil
	}
	if e < 0 || e >= len(f) || f[e] == nil {
		return nil, fmt.Errorf("%s expert %d is missing", name, e)
	}
	m, err := qmat.NewFloat32(rows, cols, f[e])
	if err != nil {
		return nil, fmt.Errorf("%s expert %d: %w", name, e, err)
	}
	return m, nil
}

// enableEP opens one GPU per expert-parallel rank. Each rank holds only its contiguous expert
// slice (gate/up/down, widened to F32); the replicated dense weights are uploaded to rank 0, so
// encoded q/k/v/o and lm_head run on its GPU, while the router, the residual and sampling stay on
// the CPU. Without full, attention and its KV also stay on the CPU. With full, rank 0 owns the
// device attention kernels and the device KV cache (up to deviceMaxSeqs slots), while the MoE FFN
// still runs on the expert ranks. Routing is per token, so the decode path sends each selected
// expert's input to its owner rank and sums the returned hidden rows on the host. With NCCL the
// row exchange between rank 0 and the expert owners uses grouped Send/Recv on each rank's primary
// context; without it the host dispatches the owner GPUs directly.
func (m *Model) enableEP(devices []int, full bool) error {
	cfg := m.W.Config
	if cfg.Experts <= 0 {
		return fmt.Errorf("llama: EP requires a mixture-of-experts model, got Experts=%d", cfg.Experts)
	}
	if len(devices) < 2 || len(devices) > cfg.Experts {
		return fmt.Errorf("llama: EP needs 2..%d devices, got %d", cfg.Experts, len(devices))
	}
	seen := make(map[int]bool, len(devices))
	for _, d := range devices {
		if d < 0 || seen[d] {
			return fmt.Errorf("llama: EP device %d is invalid or repeated", d)
		}
		seen[d] = true
	}
	shards, err := parallel.PlanExperts(cfg.Experts, len(devices))
	if err != nil {
		return fmt.Errorf("llama: EP experts: %w", err)
	}
	widths := make([]int, len(devices))
	starts := make([]int, len(devices))
	for i, shard := range shards {
		starts[i], widths[i] = shard.Start, shard.End-shard.Start
	}
	owner := make([]int, cfg.Experts)
	local := make([]int, cfg.Experts)
	for r := range devices {
		for e := starts[r]; e < starts[r]+widths[r]; e++ {
			owner[e] = r
			local[e] = e - starts[r]
		}
	}
	ranks := make([]*qmat.GPU, 0, len(devices))
	dense := make([]*qmat.Matrix, 0, cfg.Layers*4+1)
	useNCCL := nccl.Available()
	fail := func(err error) error {
		for _, g := range ranks {
			_ = g.Close()
		}
		return err
	}
	for r, dev := range devices {
		open := qmat.OpenGPU
		if useNCCL {
			// NCCL creates its communicator on the primary context; an explicit context would put
			// the communicator in a different address space from the uploaded weights.
			open = qmat.OpenGPUPrimary
		}
		g, err := open(dev)
		if err != nil {
			return fail(fmt.Errorf("llama: EP rank %d: %w", r, err))
		}
		ranks = append(ranks, g)
		epLayers := make([]qmat.EPLayer, 0, cfg.Layers)
		for l := range cfg.Layers {
			layer := &m.W.Layers[l]
			if expertCount(layer.expertGate, layer.qExpertGate) < cfg.Experts ||
				expertCount(layer.expertUp, layer.qExpertUp) < cfg.Experts ||
				expertCount(layer.expertDown, layer.qExpertDown) < cfg.Experts {
				return fail(fmt.Errorf("llama: EP layer %d has %d/%d/%d experts, want %d",
					l, expertCount(layer.expertGate, layer.qExpertGate),
					expertCount(layer.expertUp, layer.qExpertUp),
					expertCount(layer.expertDown, layer.qExpertDown), cfg.Experts))
			}
			el := qmat.EPLayer{
				Gate:   make([]*qmat.Matrix, 0, widths[r]),
				Up:     make([]*qmat.Matrix, 0, widths[r]),
				Down:   make([]*qmat.Matrix, 0, widths[r]),
				GateUp: make([]*qmat.FastGroup, 0, widths[r]),
			}
			for e := starts[r]; e < starts[r]+widths[r]; e++ {
				// The GGUF expert slices are already row-major [FFN,Hidden] for gate/up and
				// [Hidden,FFN] for down; the storage dimension that varies fastest is the
				// hidden width, not the expert index. An encoded stack is reused as-is so EP
				// keeps the block weights instead of widening a second copy.
				gate, err := expertMatrix(layer.expertGate, layer.qExpertGate, e, cfg.FFN, cfg.Hidden, "gate")
				if err != nil {
					return fail(fmt.Errorf("llama: EP rank %d layer %d expert %d: %w", r, l, e, err))
				}
				up, err := expertMatrix(layer.expertUp, layer.qExpertUp, e, cfg.FFN, cfg.Hidden, "up")
				if err != nil {
					return fail(fmt.Errorf("llama: EP rank %d layer %d expert %d: %w", r, l, e, err))
				}
				down, err := expertMatrix(layer.expertDown, layer.qExpertDown, e, cfg.Hidden, cfg.FFN, "down")
				if err != nil {
					return fail(fmt.Errorf("llama: EP rank %d layer %d expert %d: %w", r, l, e, err))
				}
				if err := g.UploadFast([]*qmat.Matrix{down}); err != nil {
					return fail(fmt.Errorf("llama: EP rank %d layer %d expert %d upload: %w", r, l, e, err))
				}
				grp, err := g.UploadFastGroup([]*qmat.Matrix{gate, up})
				if err != nil {
					return fail(fmt.Errorf("llama: EP rank %d layer %d expert %d gate/up group: %w", r, l, e, err))
				}
				el.Gate = append(el.Gate, gate)
				el.Up = append(el.Up, up)
				el.Down = append(el.Down, down)
				el.GateUp = append(el.GateUp, grp)
			}
			epLayers = append(epLayers, el)
		}
		if err := g.InitEP(qmat.EPConfig{Hidden: cfg.Hidden, FFN: cfg.FFN, Experts: widths[r]}, epLayers); err != nil {
			return fail(fmt.Errorf("llama: EP rank %d init: %w", r, err))
		}
	}
	if useNCCL {
		id, err := nccl.GetUniqueID()
		if err != nil {
			return fail(fmt.Errorf("llama: EP NCCL id: %w", err))
		}
		errs := make(chan error, len(ranks))
		var wg sync.WaitGroup
		for i, g := range ranks {
			wg.Go(func() {
				if err := g.InitNCCL(i, len(ranks), id); err != nil {
					errs <- fmt.Errorf("llama: EP NCCL rank %d: %w", i, err)
				}
			})
		}
		wg.Wait()
		close(errs)
		if err := <-errs; err != nil {
			return fail(err)
		}
	}
	// q/k/v share the attention input, so the three projections are uploaded as one group and
	// one batched GEMM per layer replaces three upload/GEMM/download dispatches. A layer with
	// any widened projection keeps the per-matrix path for whichever tensors stayed encoded.
	for l := range cfg.Layers {
		layer := &m.W.Layers[l]
		if layer.qwq != nil && layer.qwk != nil && layer.qwv != nil {
			grp, err := ranks[0].UploadFastGroup([]*qmat.Matrix{layer.qwq, layer.qwk, layer.qwv})
			if err != nil {
				return fail(fmt.Errorf("llama: EP dense qkv group layer %d: %w", l, err))
			}
			if m.epQKVGroup == nil {
				m.epQKVGroup = make(map[int]*qmat.FastGroup)
			}
			m.epQKVGroup[l] = grp
		} else {
			for _, q := range []*qmat.Matrix{layer.qwq, layer.qwk, layer.qwv} {
				if q != nil {
					dense = append(dense, q)
				}
			}
		}
		if layer.qwo != nil {
			dense = append(dense, layer.qwo)
		}
	}
	if out := m.outputQuant(); out != nil {
		dense = append(dense, out)
	}
	if len(dense) > 0 {
		if err := ranks[0].UploadFast(dense); err != nil {
			return fail(fmt.Errorf("llama: EP dense upload: %w", err))
		}
	}
	m.ep = ranks
	m.epStarts = starts
	m.epWidths = widths
	m.epOwner = owner
	m.epLocal = local
	m.epShards = shards
	m.epNCCL = useNCCL
	m.epDenseFast = make(map[*qmat.Matrix]struct{}, len(dense))
	for _, q := range dense {
		m.epDenseFast[q] = struct{}{}
	}
	if full {
		if err := m.initEPAttention(ranks); err != nil {
			return fail(err)
		}
	}
	return nil
}

// epFastMatMul runs dst = a @ qᵀ on the first EP rank when q is one of the replicated dense
// weights uploaded there. FastMatMul chooses SGEMMV for one row and a batched GEMM otherwise.
func (m *Model) epFastMatMul(dst, w []float32, q *qmat.Matrix, a []float32, rows, n, k int) (bool, error) {
	if q == nil || len(m.ep) == 0 || m.epDenseFast == nil {
		return false, nil
	}
	if _, ok := m.epDenseFast[q]; !ok {
		return false, nil
	}
	return m.ep[0].FastMatMul(q, dst, a, rows, n, k)
}

// epFastMatVec runs dst = q @ v on the first EP rank for the replicated dense weights uploaded
// there. It gives single-row EP steps the same GPU matvec the single-device fast path uses.
func (m *Model) epFastMatVec(q *qmat.Matrix, dst, v []float32, n, k int) (bool, error) {
	if q == nil || len(m.ep) == 0 || m.epDenseFast == nil {
		return false, nil
	}
	if _, ok := m.epDenseFast[q]; !ok {
		return false, nil
	}
	return m.ep[0].FastMatVec(q, dst, v, n, k)
}

// epFastMatMulQKV runs one layer's three projections on the first EP rank's uploaded q/k/v
// group: one grouped GEMV for a single row, one grouped GEMM for a batch. It reports
// handled=false when the layer has no group, in which case callers keep the per-matrix path.
func (m *Model) epFastMatMulQKV(l int, dstQ, dstK, dstV, a []float32, rows int) (bool, error) {
	if len(m.ep) == 0 || m.epQKVGroup == nil {
		return false, nil
	}
	grp := m.epQKVGroup[l]
	if grp == nil {
		return false, nil
	}
	if rows == 1 {
		return m.ep[0].FastGroupMatVec(grp, [][]float32{dstQ, dstK, dstV}, a)
	}
	return m.ep[0].FastGroupMatMul(grp, [][]float32{dstQ, dstK, dstV}, a, rows)
}

// projectQKV runs a batch q/k/v projection for one layer: the grouped EP fast GEMM when it
// applies, otherwise the three per-matrix paths.
func (m *Model) projectQKV(l int, dstQ, dstK, dstV, a []float32, rows, qdim, kvdim, hidden int) error {
	if handled, err := m.epFastMatMulQKV(l, dstQ, dstK, dstV, a, rows); handled || err != nil {
		return err
	}
	layer := &m.W.Layers[l]
	if err := m.matMulTransposed(dstQ, layer.wq, layer.qwq, a, rows, qdim, hidden); err != nil {
		return err
	}
	if err := m.matMulTransposed(dstK, layer.wk, layer.qwk, a, rows, kvdim, hidden); err != nil {
		return err
	}
	return m.matMulTransposed(dstV, layer.wv, layer.qwv, a, rows, kvdim, hidden)
}

// epGroupWork is one expert's gathered rows for a single MoE layer.
type epGroupWork struct {
	expert int
	x      []float32
	n      int
}

// routeEPGroups maps each work entry to its owner rank through parallel.Route. The work list
// carries the distinct expert ids of one layer, so Route's duplicate check is a useful assertion:
// a repeated id would otherwise mean an extra expert pass over the same rows.
func routeEPGroups(shards []parallel.ExpertShard, work []epGroupWork) ([][]int, error) {
	byRank := make([][]int, len(shards))
	if len(work) == 0 {
		return byRank, nil
	}
	ids := make([]int, len(work))
	index := make(map[int]int, len(work))
	for i, w := range work {
		ids[i] = w.expert
		index[w.expert] = i
	}
	routed, err := parallel.Route(shards, ids)
	if err != nil {
		return nil, err
	}
	for r, experts := range routed {
		for _, expert := range experts {
			byRank[r] = append(byRank[r], index[expert])
		}
	}
	return byRank, nil
}

// epExchangePlan returns a copy of byRank with each rank's work indices in ascending expert
// order. The NCCL exchange sends rows per local expert in that order, so packing and unpacking
// both use this plan rather than the caller's work order.
func epExchangePlan(work []epGroupWork, byRank [][]int) [][]int {
	out := make([][]int, len(byRank))
	for r, idxs := range byRank {
		if len(idxs) == 0 {
			continue
		}
		cp := append([]int(nil), idxs...)
		slices.SortFunc(cp, func(a, b int) int { return cmp.Compare(work[a].expert, work[b].expert) })
		out[r] = cp
	}
	return out
}

// epExchangeInputs packs one layer's work for rank 0's ExpertFFNExchangeNCCL call: rank-major
// local-expert entries and a flat activation clipped to each entry's rows. plan is epExchangePlan
// over the same work, and local maps global expert ids to the owner's local index.
func epExchangeInputs(work []epGroupWork, plan [][]int, local []int, hidden int) ([][]qmat.EPExpertWork, []float32) {
	xwork := make([][]qmat.EPExpertWork, len(plan))
	total := 0
	for _, idxs := range plan {
		for _, i := range idxs {
			total += work[i].n
		}
	}
	flat := make([]float32, total*hidden)
	off := 0
	for r, idxs := range plan {
		for _, i := range idxs {
			w := work[i]
			copy(flat[off*hidden:(off+w.n)*hidden], w.x[:w.n*hidden])
			xwork[r] = append(xwork[r], qmat.EPExpertWork{Expert: local[w.expert], Rows: w.n})
			off += w.n
		}
	}
	return xwork, flat
}

// splitEPExchange unpacks rank 0's rank-major exchange result back into each work entry's rows.
func splitEPExchange(flatOut []float32, work []epGroupWork, plan [][]int, hidden int) ([][][]float32, error) {
	total := 0
	for _, idxs := range plan {
		for _, i := range idxs {
			total += work[i].n
		}
	}
	if len(flatOut) != total*hidden {
		return nil, fmt.Errorf("llama: EP exchange returned %d values for %d rows, want %d",
			len(flatOut), total, total*hidden)
	}
	res := make([][][]float32, len(work))
	off := 0
	for _, idxs := range plan {
		for _, i := range idxs {
			n := work[i].n
			rows := make([][]float32, n)
			for k := range n {
				rows[k] = append([]float32(nil), flatOut[(off+k)*hidden:(off+k+1)*hidden]...)
			}
			res[i] = rows
			off += n
		}
	}
	return res, nil
}

// runEPGroups dispatches each expert group to its owner rank's GPU. Work is grouped per owner
// rank, and each rank's local experts are concatenated into one activation buffer so a single
// ExpertFFNBatchMany dispatch serves every local expert: one upload, one download, one stream
// sync. Results keep the input work order, so the caller accumulates in the same deterministic
// order the serial CPU loop used. With NCCL, rank 0 sends each owner its rows and receives the
// results in one grouped exchange per phase; the host path below remains the no-NCCL fallback.
func (m *Model) runEPGroups(l int, work []epGroupWork) ([][][]float32, error) {
	if len(work) == 0 {
		return nil, nil
	}
	res := make([][][]float32, len(work))
	byRank, err := routeEPGroups(m.epShards, work)
	if err != nil {
		return nil, err
	}
	if m.epNCCL {
		hidden := m.W.Config.Hidden
		plan := epExchangePlan(work, byRank)
		xwork, flat := epExchangeInputs(work, plan, m.epLocal, hidden)
		var flatOut []float32
		err := m.tpRanksOn(m.ep, func(r int, g *qmat.GPU) error {
			if r == 0 {
				out, err := g.ExpertFFNExchangeNCCL(l, m.epWidths, xwork, flat)
				flatOut = out
				return err
			}
			_, err := g.ExpertFFNExchangeNCCL(l, m.epWidths, nil, nil)
			return err
		})
		if err != nil {
			return nil, err
		}
		return splitEPExchange(flatOut, work, plan, hidden)
	}
	var wg sync.WaitGroup
	errs := make(chan error, len(m.ep))
	for r, idxs := range byRank {
		if len(idxs) == 0 {
			continue
		}
		wg.Go(func() {
			hidden := m.W.Config.Hidden
			total := 0
			for _, i := range idxs {
				total += work[i].n
			}
			flat := make([]float32, total*hidden)
			entries := make([]qmat.EPExpertWork, 0, len(idxs))
			off := 0
			for _, i := range idxs {
				w := work[i]
				copy(flat[off*hidden:(off+w.n)*hidden], w.x[:w.n*hidden])
				entries = append(entries, qmat.EPExpertWork{Expert: m.epLocal[w.expert], Rows: w.n})
				off += w.n
			}
			flatOut, err := m.ep[r].ExpertFFNBatchMany(l, entries, flat)
			if err != nil {
				errs <- err
				return
			}
			off = 0
			for _, i := range idxs {
				n := work[i].n
				rows := make([][]float32, n)
				for k := range n {
					rows[k] = append([]float32(nil), flatOut[(off+k)*hidden:(off+k+1)*hidden]...)
				}
				res[i] = rows
				off += n
			}
		})
	}
	wg.Wait()
	close(errs)
	if err := <-errs; err != nil {
		return nil, err
	}
	return res, nil
}

// EPNCCL reports whether the expert-parallel path exchanges rows with NCCL rather than the host
// dispatch fallback.
func (m *Model) EPNCCL() bool { return m.epNCCL }

// EPGPUStats returns one counter snapshot per EP rank.
func (m *Model) EPGPUStats() []qmat.GPUStats {
	if len(m.ep) == 0 {
		return nil
	}
	out := make([]qmat.GPUStats, len(m.ep))
	for i, g := range m.ep {
		out[i] = g.Stats()
	}
	return out
}

// EPExperts returns each rank's global expert ids.
func (m *Model) EPExperts() [][]int {
	if len(m.ep) == 0 {
		return nil
	}
	out := make([][]int, len(m.ep))
	for r := range m.ep {
		for e := m.epStarts[r]; e < m.epStarts[r]+m.epWidths[r]; e++ {
			out[r] = append(out[r], e)
		}
	}
	return out
}

// initEPAttention builds rank 0's device-attention state on top of the replicated dense uploads.
// The attention kernels and the KV cache stay on rank 0; every layer's MoE FFN is still dispatched
// to the owner ranks after the attention half returns, so the attention state is initialized with
// SkipFFN and its layers carry no dense gate/up or down matrices.
func (m *Model) initEPAttention(ranks []*qmat.GPU) error {
	cfg := m.W.Config
	if err := validateDeviceAttentionLayers(cfg, "expert parallel"); err != nil {
		return err
	}
	if cfg.HeadDim > 128 || cfg.HeadDim%4 != 0 {
		return fmt.Errorf("llama: EP device attention prefill needs head dim <= 128 and divisible by 4, got %d", cfg.HeadDim)
	}
	layers := make([]qmat.DeviceAttentionLayer, cfg.Layers)
	for l := range cfg.Layers {
		layer := &m.W.Layers[l]
		grp := m.epQKVGroup[l]
		if grp == nil {
			return fmt.Errorf("llama: EP GPUFull layer %d needs encoded q/k/v projections", l)
		}
		if layer.qwo == nil {
			return fmt.Errorf("llama: EP GPUFull layer %d has no encoded output projection", l)
		}
		if _, ok := m.epDenseFast[layer.qwo]; !ok {
			return fmt.Errorf("llama: EP GPUFull layer %d output projection was not uploaded", l)
		}
		layers[l] = qmat.DeviceAttentionLayer{
			QKV:          grp,
			O:            layer.qwo,
			Window:       windowFor(cfg, l),
			AttnNorm:     layer.attnNorm,
			AttnPostNorm: layer.attnPostNorm,
			QNorm:        layer.qNorm,
			KNorm:        layer.kNorm,
			QBias:        layer.qBias,
			KBias:        layer.kBias,
			VBias:        layer.vBias,
		}
	}
	if err := ranks[0].InitDeviceAttention(qmat.DeviceAttentionConfig{
		Layers:    cfg.Layers,
		Hidden:    cfg.Hidden,
		VocabSize: cfg.VocabSize,
		Heads:     cfg.Heads,
		KVHeads:   cfg.KVHeads,
		HeadDim:   cfg.HeadDim,
		RopeDim:   cfg.RopeDim,
		FFN:       cfg.FFN,
		MaxPos:    cfg.ContextLen,
		MaxSeqs:   deviceMaxSeqs,
		Scale:     float32(1 / math.Sqrt(float64(cfg.HeadDim))),
		Softcap:   cfg.AttnSoftcap,
		PostNorms: cfg.PostNorms,
		QKNorm:    cfg.QKNorm,
		Epsilon:   cfg.RMSNormEps,
		NeoX:      m.rope.layout == RopeNeox,
		SkipFFN:   true,
	}, layers); err != nil {
		return fmt.Errorf("llama: EP device attention: %w", err)
	}
	m.deviceAttention = true
	m.deviceSlots = make(map[Cache]int, deviceMaxSeqs)
	m.deviceSlotFree = make([]bool, deviceMaxSeqs)
	return nil
}

// uploadEPKV copies a CPU-prefilled cache into rank 0's device KV slot. The parallel EP path
// keeps KV on rank 0 only, so every layer and KV head is uploaded there.
func (m *Model) uploadEPKV(cache Cache) error {
	cfg := m.W.Config
	n := cache.Len()
	if n == 0 || len(m.ep) == 0 {
		return nil
	}
	seq, err := m.deviceSlotFor(cache)
	if err != nil {
		return err
	}
	for l := range cfg.Layers {
		for kv := range cfg.KVHeads {
			kHost, vHost, err := gatherHeadKV(cache, l, kv, n, cfg.HeadDim)
			if err != nil {
				return err
			}
			if err := m.ep[0].UploadDeviceKV(seq, l, kv, kHost, vHost, n); err != nil {
				return err
			}
		}
	}
	return nil
}

// prefillEPDevice runs each layer's attention half on rank 0's device KV cache and its
// mixture-of-experts FFN through the EP ranks. The residual rows cross through host memory only
// to run the CPU router and distribute selected experts; attention, RoPE, KV append and the
// output projection stay on rank 0. The CPU cache is deliberately not appended: the device KV
// slot is the authoritative copy while GPUFull is on; prefill's caller uploads adopted prefix
// blocks before this pass and writeBackDeviceKV copies the new positions into the host blocks.
func (m *Model) prefillEPDevice(b *batch, cache Cache, startPos, n int, residual bool) ([]float32, error) {
	cfg := m.W.Config
	seq, err := m.deviceSlotFor(cache)
	if err != nil {
		return nil, err
	}
	cos, sin, err := m.prefillRope(startPos, n, 0, cfg.Layers)
	if err != nil {
		return nil, err
	}
	hidden := b.x[:n*cfg.Hidden]
	for l := range cfg.Layers {
		out, err := m.ep[0].DeviceAttentionPrefillLayer(seq, startPos, l, n, hidden, cos[l], sin[l])
		if err != nil {
			return nil, fmt.Errorf("llama: EP prefill layer %d: %w", l, err)
		}
		copy(hidden, out)
		if err := m.feedForwardRows(rowsFromBatch(b, cfg), l, &m.W.Layers[l], cfg); err != nil {
			return nil, err
		}
	}
	// Embedding pools the hidden rows, so the final norm and lm_head are not needed; skip
	// them for a residual pass and leave b.x for the caller. The caller advances the cache
	// only after writeBackDeviceKV succeeds, matching the other prefill branches.
	if residual {
		return nil, nil
	}
	if err := m.finishBatch(b); err != nil {
		return nil, err
	}
	return b.logits, nil
}

// decodeEPDevice advances each sequence through rank 0's device attention layer and the EP
// expert exchange. The CPU still owns embedding, routing, the weighted expert sum, final norm
// and the vocabulary head dispatch, which shares rank 0's uploaded output projection.
func (m *Model) decodeEPDevice(b *decodeBatch, caches []Cache, tokens []int32) ([]float32, error) {
	cfg := m.W.Config
	n := len(tokens)
	seqs := make([]int, n)
	poses := make([]int, n)
	fullCos := make([][][]float32, n)
	fullSin := make([][][]float32, n)
	for i := range tokens {
		seq, err := m.deviceSlotFor(caches[i])
		if err != nil {
			return nil, err
		}
		seqs[i], poses[i] = seq, caches[i].Len()
		fullCos[i] = make([][]float32, cfg.Layers)
		fullSin[i] = make([][]float32, cfg.Layers)
		for l := range cfg.Layers {
			rot := m.ropeFor(l)
			if poses[i] >= len(rot.cos) {
				return nil, fmt.Errorf("llama: EP device position %d outside the rope table (%d)", poses[i], len(rot.cos))
			}
			fullCos[i][l], fullSin[i][l] = rot.cos[poses[i]], rot.sin[poses[i]]
		}
	}
	for l := range cfg.Layers {
		if n == 1 {
			out, err := m.ep[0].DeviceAttentionForwardLayer(seqs[0], poses[0], l,
				b.x[:cfg.Hidden], fullCos[0][l], fullSin[0][l])
			if err != nil {
				return nil, fmt.Errorf("llama: EP device layer %d: %w", l, err)
			}
			copy(b.x, out)
		} else {
			cos := make([][]float32, n)
			sin := make([][]float32, n)
			for i := range n {
				cos[i], sin[i] = fullCos[i][l], fullSin[i][l]
			}
			out, err := m.ep[0].DeviceAttentionForwardBatchLayer(seqs, poses, l, b.x, cos, sin)
			if err != nil {
				return nil, fmt.Errorf("llama: EP device layer %d batch: %w", l, err)
			}
			for i := range n {
				copy(b.x[i*cfg.Hidden:(i+1)*cfg.Hidden], out[i])
			}
		}
		if err := m.feedForwardRows(rowsFromDecode(b, cfg), l, &m.W.Layers[l], cfg); err != nil {
			return nil, err
		}
	}
	if err := b.finish(m); err != nil {
		return nil, err
	}
	for _, c := range caches {
		c.setLen(c.Len() + 1)
	}
	return b.logits[:n*cfg.VocabSize], nil
}
