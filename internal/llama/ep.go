package llama

import (
	"cmp"
	"fmt"
	"slices"
	"sync"

	"github.com/pplmx/orbix/internal/nccl"
	"github.com/pplmx/orbix/internal/parallel"
	"github.com/pplmx/orbix/internal/qmat"
)

// enableEP opens one GPU per expert-parallel rank. Attention and its KV stay on the CPU; each
// rank holds only its contiguous expert slice (gate/up/down, widened to F32). The replicated
// dense weights are uploaded to rank 0, so encoded q/k/v/o, router scores and lm_head run on its
// GPU, while the router's top-k selection, the residual and sampling stay on the CPU. Routing is
// per token, so the decode path sends each selected expert's input to its owner rank and sums
// the returned hidden rows on the host. With NCCL the row exchange between rank 0 and the expert
// owners uses grouped Send/Recv on each rank's primary context; without it the host dispatches
// the owner GPUs directly.
func (m *Model) enableEP(devices []int) error {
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
			if len(layer.expertGate) < cfg.Experts || len(layer.expertUp) < cfg.Experts || len(layer.expertDown) < cfg.Experts {
				return fail(fmt.Errorf("llama: EP layer %d has %d/%d/%d experts, want %d",
					l, len(layer.expertGate), len(layer.expertUp), len(layer.expertDown), cfg.Experts))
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
				// hidden width, not the expert index.
				gate, err := qmat.NewFloat32(cfg.FFN, cfg.Hidden, layer.expertGate[e])
				if err != nil {
					return fail(fmt.Errorf("llama: EP rank %d layer %d expert %d gate: %w", r, l, e, err))
				}
				up, err := qmat.NewFloat32(cfg.FFN, cfg.Hidden, layer.expertUp[e])
				if err != nil {
					return fail(fmt.Errorf("llama: EP rank %d layer %d expert %d up: %w", r, l, e, err))
				}
				down, err := qmat.NewFloat32(cfg.Hidden, cfg.FFN, layer.expertDown[e])
				if err != nil {
					return fail(fmt.Errorf("llama: EP rank %d layer %d expert %d down: %w", r, l, e, err))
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
		if layer.qRouter != nil {
			// The router is a tiny [experts, hidden] projection shared by every rank. Upload
			// its FP32 copy with the other replicated dense weights so a batch scores every
			// row in one GEMM instead of one GEMV per row on the CPU.
			dense = append(dense, layer.qRouter)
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
