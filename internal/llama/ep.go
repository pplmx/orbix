package llama

import (
	"fmt"

	"github.com/pplmx/orbix/internal/kernel"
	"github.com/pplmx/orbix/internal/qmat"
)

// enableEP opens one GPU per expert-parallel rank. Attention, the router and the residual stay
// on the CPU; each rank holds only its contiguous expert slice (gate/up/down, widened to F32).
// Routing is per token, so the decode path sends each selected expert's input to its owner rank
// and sums the returned hidden rows on the host.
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
	widths := make([]int, len(devices))
	starts := make([]int, len(devices))
	base, rem := cfg.Experts/len(devices), cfg.Experts%len(devices)
	start := 0
	for i := range devices {
		w := base
		if i < rem {
			w++
		}
		starts[i], widths[i] = start, w
		start += w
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
	experts := make([][]int, len(devices))
	dense := make([]*qmat.Matrix, 0, cfg.Layers*4+1)
	fail := func(err error) error {
		for _, g := range ranks {
			_ = g.Close()
		}
		return err
	}
	for r, dev := range devices {
		g, err := qmat.OpenGPU(dev)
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
				if err := g.UploadFast([]*qmat.Matrix{gate, up, down}); err != nil {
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
			experts[r] = append(experts[r], starts[r])
		}
		if err := g.InitEP(qmat.EPConfig{Hidden: cfg.Hidden, FFN: cfg.FFN, Experts: widths[r]}, epLayers); err != nil {
			return fail(fmt.Errorf("llama: EP rank %d init: %w", r, err))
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

// feedForwardEP runs one MoE layer with the expert FFNs on their owner GPUs. The CPU performs
// the norm, router and weighted sum; only the expert inputs/outputs cross to the devices.
func (m *Model) feedForwardEP(b *decodeBatch, l int) error {
	cfg := m.W.Config
	layer := &m.W.Layers[l]
	if err := m.normRowWise(rowsFromDecode(b, cfg), layer.ffnNorm); err != nil {
		return err
	}
	if b.n > 1 {
		var assigned []expertAssignment
		for row := range b.n {
			in := b.xn[row*cfg.Hidden : (row+1)*cfg.Hidden]
			if err := m.matVec(m.routerLogits, layer.router, layer.qRouter, in, cfg.Experts, cfg.Hidden); err != nil {
				return err
			}
			selected, weights := selectExperts(m.routerLogits, cfg.ExpertUsed)
			for i, e := range selected {
				if weights[i] != 0 {
					assigned = append(assigned, expertAssignment{expert: e, row: row, weight: weights[i]})
				}
			}
		}
		clear(b.attnOut[:b.n*cfg.Hidden])
		for _, e := range distinctExperts(assigned) {
			var rows []int
			var weights []float32
			for _, a := range assigned {
				if a.expert == e {
					rows = append(rows, a.row)
					weights = append(weights, a.weight)
				}
			}
			if len(rows) == 0 {
				continue
			}
			gathered := make([]float32, len(rows)*cfg.Hidden)
			for i, row := range rows {
				copy(gathered[i*cfg.Hidden:(i+1)*cfg.Hidden], b.xn[row*cfg.Hidden:(row+1)*cfg.Hidden])
			}
			outs, err := m.ep[m.epOwner[e]].ExpertFFNBatch(l, m.epLocal[e], gathered, len(rows))
			if err != nil {
				return err
			}
			for i, out := range outs {
				row := rows[i]
				w := weights[i]
				for j := range out {
					b.attnOut[row*cfg.Hidden+j] += w * out[j]
				}
			}
		}
		if err := kernel.AddInPlace(b.x[:b.n*cfg.Hidden], b.attnOut[:b.n*cfg.Hidden]); err != nil {
			return err
		}
		return nil
	}
	for row := range b.n {
		in := b.xn[row*cfg.Hidden : (row+1)*cfg.Hidden]
		if err := m.matVec(m.routerLogits, layer.router, layer.qRouter, in, cfg.Experts, cfg.Hidden); err != nil {
			return err
		}
		selected, weights := selectExperts(m.routerLogits, cfg.ExpertUsed)
		clear(m.expertOut)
		for i, e := range selected {
			if weights[i] == 0 {
				continue
			}
			out, err := m.ep[m.epOwner[e]].ExpertFFN(l, m.epLocal[e], in)
			if err != nil {
				return err
			}
			for j := range m.expertOut {
				m.expertOut[j] += weights[i] * out[j]
			}
		}
		if err := kernel.AddInPlace(b.x[row*cfg.Hidden:(row+1)*cfg.Hidden], m.expertOut); err != nil {
			return err
		}
	}
	return nil
}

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
