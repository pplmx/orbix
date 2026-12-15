package llama

import (
	"fmt"
	"math"
	"sync"

	"github.com/pplmx/orbix/internal/nccl"
	"github.com/pplmx/orbix/internal/qmat"
)

// enableTP opens one device per tensor-parallel rank. Every rank keeps the full KV and a local
// q-head slice; the FFN is split by output rows for gate/up and by input columns for down. NCCL
// all-reduces each layer's o and FFN partials, with a host all-reduce when it is unavailable.
// When NCCL is present and the vocabulary divides by the rank count, lm_head is split into
// contiguous vocabulary slices and the final logits are all-gathered; otherwise rank 0 keeps the
// whole matrix.
func (m *Model) enableTP(devices []int) error {
	cfg := m.W.Config
	if len(devices) < 2 || len(devices) > cfg.FFN {
		return fmt.Errorf("llama: tensor parallel needs 2..%d ranks, got %d", cfg.FFN, len(devices))
	}
	seen := make(map[int]bool, len(devices))
	for _, d := range devices {
		if d < 0 || seen[d] {
			return fmt.Errorf("llama: tensor-parallel device %d is invalid or repeated", d)
		}
		seen[d] = true
	}
	widths := make([]int, len(devices))
	starts := make([]int, len(devices))
	base, rem := cfg.FFN/len(devices), cfg.FFN%len(devices)
	start := 0
	for i := range devices {
		w := base
		if i < rem {
			w++
		}
		starts[i], widths[i] = start, w
		start += w
	}
	if start != cfg.FFN {
		return fmt.Errorf("llama: TP FFN split covers %d of %d rows", start, cfg.FFN)
	}
	headWidths := make([]int, len(devices))
	headStarts := make([]int, len(devices))
	hbase, hrem := cfg.Heads/len(devices), cfg.Heads%len(devices)
	head := 0
	for i := range devices {
		w := hbase
		if i < hrem {
			w++
		}
		headStarts[i], headWidths[i] = head, w
		head += w
	}
	if head != cfg.Heads {
		return fmt.Errorf("llama: TP q-head split covers %d of %d heads", head, cfg.Heads)
	}
	// The final norm/lm_head can be sharded over the ranks when NCCL is available and the
	// vocabulary divides evenly. Otherwise rank 0 keeps the whole lm_head as before.
	shardFinal := nccl.Available() && cfg.VocabSize > 0 && cfg.VocabSize%len(devices) == 0
	vocabPer := 0
	var lmFull []float32
	if shardFinal {
		vocabPer = cfg.VocabSize / len(devices)
		lm := m.outputQuant()
		if lm == nil {
			return fmt.Errorf("llama: TP has no encoded output projection to shard")
		}
		lmFull = make([]float32, lm.Rows()*lm.Cols())
		if err := lm.Dequantize(lmFull); err != nil {
			return fmt.Errorf("llama: TP dequantize lm_head: %w", err)
		}
	}
	ranks := make([]*qmat.GPU, 0, len(devices))
	fail := func(err error) error {
		for _, g := range ranks {
			_ = g.Close()
		}
		return err
	}
	for r, dev := range devices {
		g, err := qmat.OpenGPUPrimary(dev)
		if err != nil {
			return fail(fmt.Errorf("llama: TP rank %d: %w", r, err))
		}
		ranks = append(ranks, g)
		local := widths[r]
		ffnStart := starts[r]
		qStart := headStarts[r]
		qHeads := headWidths[r]
		layers := make([]qmat.DeviceAttentionLayer, 0, cfg.Layers)
		for l := range cfg.Layers {
			layer := &m.W.Layers[l]
			if layer.qwq == nil || layer.qwk == nil || layer.qwv == nil || layer.qwo == nil ||
				layer.qGate == nil || layer.qUp == nil || layer.qDown == nil {
				return fail(fmt.Errorf("llama: TP layer %d is missing an encoded projection", l))
			}
			qLocal, err := shardQ(layer, qStart, qHeads, cfg.Hidden, cfg.HeadDim)
			if err != nil {
				return fail(fmt.Errorf("llama: TP rank %d layer %d q shard: %w", r, l, err))
			}
			qkv, err := g.UploadFastGroup([]*qmat.Matrix{qLocal, layer.qwk, layer.qwv})
			if err != nil {
				return fail(fmt.Errorf("llama: TP rank %d layer %d qkv: %w", r, l, err))
			}
			oLocal, err := shardO(layer, qStart, qHeads, cfg.HeadDim)
			if err != nil {
				return fail(fmt.Errorf("llama: TP rank %d layer %d o shard: %w", r, l, err))
			}
			gateUp, err := shardGateUp(g, layer, ffnStart, local, cfg.Hidden)
			if err != nil {
				return fail(fmt.Errorf("llama: TP rank %d layer %d gate/up: %w", r, l, err))
			}
			down, err := shardDown(g, layer, ffnStart, local, cfg.Hidden)
			if err != nil {
				return fail(fmt.Errorf("llama: TP rank %d layer %d down: %w", r, l, err))
			}
			if err := g.UploadFast([]*qmat.Matrix{oLocal, down}); err != nil {
				return fail(fmt.Errorf("llama: TP rank %d layer %d o/down: %w", r, l, err))
			}
			qb := layer.qBias
			if len(qb) >= (qStart+qHeads)*cfg.HeadDim {
				qb = qb[qStart*cfg.HeadDim : (qStart+qHeads)*cfg.HeadDim]
			}
			layers = append(layers, qmat.DeviceAttentionLayer{
				QKV:      qkv,
				O:        oLocal,
				GateUp:   gateUp,
				Down:     down,
				FFN:      local,
				QHeads:   qHeads,
				QStart:   qStart,
				AttnNorm: layer.attnNorm,
				FFNNorm:  layer.ffnNorm,
				QBias:    qb,
				KBias:    layer.kBias,
				VBias:    layer.vBias,
			})
		}
		final := r == 0
		stageCfg := qmat.DeviceAttentionConfig{
			Layers:  cfg.Layers,
			Hidden:  cfg.Hidden,
			Heads:   cfg.Heads,
			KVHeads: cfg.KVHeads,
			HeadDim: cfg.HeadDim,
			RopeDim: cfg.RopeDim,
			FFN:     cfg.FFN,
			MaxPos:  cfg.ContextLen,
			MaxSeqs: deviceMaxSeqs,
			Final:   final,
			Scale:   float32(1 / math.Sqrt(float64(cfg.HeadDim))),
			Epsilon: cfg.RMSNormEps,
			NeoX:    m.rope.layout == RopeNeox,
		}
		switch {
		case shardFinal:
			start := r * vocabPer
			shard, err := qmat.NewFloat32(vocabPer, cfg.Hidden,
				lmFull[start*cfg.Hidden:(start+vocabPer)*cfg.Hidden])
			if err != nil {
				return fail(fmt.Errorf("llama: TP rank %d lm_head shard: %w", r, err))
			}
			if err := g.UploadFast([]*qmat.Matrix{shard}); err != nil {
				return fail(fmt.Errorf("llama: TP rank %d lm_head shard upload: %w", r, err))
			}
			stageCfg.VocabSize = cfg.VocabSize
			stageCfg.VocabStart = start
			stageCfg.VocabCount = vocabPer
			stageCfg.VocabShard = true
			stageCfg.OutputNorm = m.W.OutputNorm
			stageCfg.LMHead = shard
		case final:
			lmHead := m.outputQuant()
			if lmHead == nil {
				return fail(fmt.Errorf("llama: TP final rank has no encoded output projection"))
			}
			if err := g.UploadFast([]*qmat.Matrix{lmHead}); err != nil {
				return fail(fmt.Errorf("llama: TP lm_head: %w", err))
			}
			stageCfg.VocabSize = cfg.VocabSize
			stageCfg.OutputNorm = m.W.OutputNorm
			stageCfg.LMHead = lmHead
		}
		if err := g.InitDeviceAttention(stageCfg, layers); err != nil {
			return fail(fmt.Errorf("llama: TP rank %d init: %w", r, err))
		}
	}
	m.tp = ranks
	m.tpWidths = widths
	m.tpHeads = headWidths
	if nccl.Available() {
		id, err := nccl.GetUniqueID()
		if err != nil {
			return fail(fmt.Errorf("llama: TP NCCL id: %w", err))
		}
		errs := make(chan error, len(ranks))
		var wg sync.WaitGroup
		for i, g := range ranks {
			wg.Go(func() {
				if err := g.InitNCCL(i, len(ranks), id); err != nil {
					errs <- fmt.Errorf("llama: TP NCCL rank %d: %w", i, err)
				}
			})
		}
		wg.Wait()
		close(errs)
		if err := <-errs; err != nil {
			return fail(err)
		}
		m.tpNCCL = true
	}
	m.deviceAttention = true
	m.deviceSlots = make(map[Cache]int, deviceMaxSeqs)
	m.deviceSlotFree = make([]bool, deviceMaxSeqs)
	return nil
}

// shardQ builds one rank's q-projection row slice: qStart*headDim rows of the full q matrix.
func shardQ(layer *layer, qStart, qHeads, hidden, headDim int) (*qmat.Matrix, error) {
	full := make([]float32, layer.qwq.Rows()*hidden)
	if err := layer.qwq.Dequantize(full); err != nil {
		return nil, err
	}
	localRows := qHeads * headDim
	startRow := qStart * headDim
	shard := make([]float32, localRows*hidden)
	for r := range localRows {
		copy(shard[r*hidden:(r+1)*hidden], full[(startRow+r)*hidden:(startRow+r+1)*hidden])
	}
	return qmat.NewFloat32(localRows, hidden, shard)
}

// shardO builds one rank's output-projection column slice: the columns belonging to its local q
// heads, giving a hidden x (qHeads*headDim) matrix.
func shardO(layer *layer, qStart, qHeads, headDim int) (*qmat.Matrix, error) {
	rows := layer.qwo.Rows()
	full := make([]float32, rows*layer.qwo.Cols())
	if err := layer.qwo.Dequantize(full); err != nil {
		return nil, err
	}
	localCols := qHeads * headDim
	startCol := qStart * headDim
	shard := make([]float32, rows*localCols)
	for r := range rows {
		copy(shard[r*localCols:(r+1)*localCols], full[r*layer.qwo.Cols()+startCol:r*layer.qwo.Cols()+startCol+localCols])
	}
	return qmat.NewFloat32(rows, localCols, shard)
}

// shardGateUp builds this rank's [gate | up] row shard as one F32 matrix and uploads it as a
// group of one. Gate and up rows are taken from ffnStart for local rows in each matrix.
func shardGateUp(g *qmat.GPU, layer *layer, ffnStart, local, hidden int) (*qmat.FastGroup, error) {
	gate := make([]float32, layer.qGate.Rows()*hidden)
	up := make([]float32, layer.qUp.Rows()*hidden)
	if err := layer.qGate.Dequantize(gate); err != nil {
		return nil, err
	}
	if err := layer.qUp.Dequantize(up); err != nil {
		return nil, err
	}
	shard := make([]float32, 2*local*hidden)
	for r := range local {
		copy(shard[r*hidden:(r+1)*hidden], gate[(ffnStart+r)*hidden:(ffnStart+r+1)*hidden])
		copy(shard[(local+r)*hidden:(local+r+1)*hidden], up[(ffnStart+r)*hidden:(ffnStart+r+1)*hidden])
	}
	m, err := qmat.NewFloat32(2*local, hidden, shard)
	if err != nil {
		return nil, err
	}
	return g.UploadFastGroup([]*qmat.Matrix{m})
}

// shardDown builds this rank's down column shard: every output row keeps columns
// [ffnStart, ffnStart+local). It is a hidden x local F32 matrix.
func shardDown(g *qmat.GPU, layer *layer, ffnStart, local, hidden int) (*qmat.Matrix, error) {
	full := make([]float32, hidden*layer.qDown.Cols())
	if err := layer.qDown.Dequantize(full); err != nil {
		return nil, err
	}
	shard := make([]float32, hidden*local)
	for r := range hidden {
		copy(shard[r*local:(r+1)*local], full[r*layer.qDown.Cols()+ffnStart:r*layer.qDown.Cols()+ffnStart+local])
	}
	return qmat.NewFloat32(hidden, local, shard)
}

// uploadTPKV copies the prefilled CPU cache into every rank's replicated attention KV.
func (m *Model) uploadTPKV(cache Cache) error {
	cfg := m.W.Config
	n := cache.Len()
	if n == 0 {
		return nil
	}
	seq, err := m.deviceSlotFor(cache)
	if err != nil {
		return err
	}
	for _, g := range m.tp {
		for l := range cfg.Layers {
			for kv := range cfg.KVHeads {
				kHost, vHost, err := gatherHeadKV(cache, l, kv, n, cfg.HeadDim)
				if err != nil {
					return err
				}
				if err := g.UploadDeviceKV(seq, l, kv, kHost, vHost, n); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

// TPGPUStats returns one counter snapshot per TP rank.
func (m *Model) TPGPUStats() []qmat.GPUStats {
	if len(m.tp) == 0 {
		return nil
	}
	out := make([]qmat.GPUStats, len(m.tp))
	for i, g := range m.tp {
		out[i] = g.Stats()
	}
	return out
}

// TPWidths returns the FFN row width assigned to each rank.
func (m *Model) TPWidths() []int { return m.tpWidths }

// TPHeads returns the local q-head count per rank.
func (m *Model) TPHeads() []int { return m.tpHeads }

// TPAllReduce returns how many host reductions and bytes the TP decode path performed.
func (m *Model) TPAllReduce() (calls, bytes uint64) { return m.tpAllReduceCalls, m.tpAllReduceBytes }

// tpRanks runs fn on every rank concurrently and waits. It is used for NCCL collectives, which
// block until every rank has entered them.
func (m *Model) tpRanks(fn func(rank int, g *qmat.GPU) error) error {
	errs := make(chan error, len(m.tp))
	var wg sync.WaitGroup
	for r, g := range m.tp {
		wg.Go(func() {
			if err := fn(r, g); err != nil {
				errs <- fmt.Errorf("llama: TP rank %d: %w", r, err)
			}
		})
	}
	wg.Wait()
	close(errs)
	return <-errs
}

// TPNCCL reports whether the TP path is using NCCL rather than the host all-reduce.
func (m *Model) TPNCCL() bool { return m.tpNCCL }

// tpRanksOn is tpRanks for an explicitly supplied rank set (TP or DCP).
func (m *Model) tpRanksOn(gpus []*qmat.GPU, fn func(rank int, g *qmat.GPU) error) error {
	errs := make(chan error, len(gpus))
	var wg sync.WaitGroup
	for r, g := range gpus {
		wg.Go(func() {
			if err := fn(r, g); err != nil {
				errs <- fmt.Errorf("llama: rank %d: %w", r, err)
			}
		})
	}
	wg.Wait()
	close(errs)
	return <-errs
}
