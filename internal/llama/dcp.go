package llama

import (
	"fmt"
	"math"
	"sync"

	"github.com/pplmx/orbix/internal/nccl"
	"github.com/pplmx/orbix/internal/parallel"
	"github.com/pplmx/orbix/internal/qmat"
)

// enableDCP opens decode-context-parallel ranks. Each rank owns an equal slice of the KV heads
// and the q heads that GQA maps to them; q/k/v and o are sharded, the o partial is
// NCCL-all-reduced, and the RMSNorm/FFN/residual are replicated. Prefill runs the same device
// path with the o all-reduce; a CPU fallback uploads its KV split by KV head. The rank count
// must divide both Heads and KVHeads; two ranks per model is the common case (DCP2), four is
// supported when the model has enough heads.
func (m *Model) enableDCP(devices []int) error {
	cfg := m.W.Config
	if err := validateDeviceAttentionModel(cfg, "decode context parallel"); err != nil {
		return err
	}
	if len(devices) < 2 {
		return fmt.Errorf("llama: DCP needs at least two devices, got %d", len(devices))
	}
	if cfg.KVHeads%len(devices) != 0 || cfg.Heads%len(devices) != 0 {
		return fmt.Errorf("llama: DCP needs an even q/KV head split across %d ranks, got Heads=%d KVHeads=%d",
			len(devices), cfg.Heads, cfg.KVHeads)
	}
	if !nccl.Available() {
		return fmt.Errorf("llama: DCP requires libnccl.so.2 for the o all-reduce")
	}
	seen := map[int]bool{}
	for _, d := range devices {
		if d < 0 || seen[d] {
			return fmt.Errorf("llama: DCP device %d is invalid or repeated", d)
		}
		seen[d] = true
	}
	headShards, err := parallel.PlanKVHeads(cfg.Heads, len(devices))
	if err != nil {
		return fmt.Errorf("llama: DCP q heads: %w", err)
	}
	kvShards, err := parallel.PlanKVHeads(cfg.KVHeads, len(devices))
	if err != nil {
		return fmt.Errorf("llama: DCP kv heads: %w", err)
	}
	qPer := headShards[0].End - headShards[0].Start
	kvPer := kvShards[0].End - kvShards[0].Start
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
			return fail(fmt.Errorf("llama: DCP rank %d: %w", r, err))
		}
		ranks = append(ranks, g)
		qStart := headShards[r].Start
		kvStart := kvShards[r].Start
		layers := make([]qmat.DeviceAttentionLayer, 0, cfg.Layers)
		for l := range cfg.Layers {
			layer := &m.W.Layers[l]
			if layer.qwq == nil || layer.qwk == nil || layer.qwv == nil || layer.qwo == nil ||
				layer.qGate == nil || layer.qUp == nil || layer.qDown == nil {
				return fail(fmt.Errorf("llama: DCP layer %d is missing an encoded projection", l))
			}
			qShard, err := shardQ(layer, qStart, qPer, cfg.Hidden, cfg.HeadDim)
			if err != nil {
				return fail(fmt.Errorf("llama: DCP rank %d layer %d q: %w", r, l, err))
			}
			kShard, err := shardKV(layer.qwk, kvStart, kvPer, cfg.Hidden, cfg.HeadDim)
			if err != nil {
				return fail(fmt.Errorf("llama: DCP rank %d layer %d k: %w", r, l, err))
			}
			vShard, err := shardKV(layer.qwv, kvStart, kvPer, cfg.Hidden, cfg.HeadDim)
			if err != nil {
				return fail(fmt.Errorf("llama: DCP rank %d layer %d v: %w", r, l, err))
			}
			qkv, err := g.UploadFastGroup([]*qmat.Matrix{qShard, kShard, vShard})
			if err != nil {
				return fail(fmt.Errorf("llama: DCP rank %d layer %d qkv: %w", r, l, err))
			}
			oShard, err := shardO(layer, qStart, qPer, cfg.HeadDim)
			if err != nil {
				return fail(fmt.Errorf("llama: DCP rank %d layer %d o: %w", r, l, err))
			}
			gateUp, err := g.UploadFastGroup([]*qmat.Matrix{layer.qGate, layer.qUp})
			if err != nil {
				return fail(fmt.Errorf("llama: DCP rank %d layer %d gate/up: %w", r, l, err))
			}
			if err := g.UploadFast([]*qmat.Matrix{oShard, layer.qDown}); err != nil {
				return fail(fmt.Errorf("llama: DCP rank %d layer %d o/down: %w", r, l, err))
			}
			qb := layer.qBias
			if len(qb) >= (qStart+qPer)*cfg.HeadDim {
				qb = qb[qStart*cfg.HeadDim : (qStart+qPer)*cfg.HeadDim]
			}
			kb := layer.kBias
			if len(kb) >= (kvStart+kvPer)*cfg.HeadDim {
				kb = kb[kvStart*cfg.HeadDim : (kvStart+kvPer)*cfg.HeadDim]
			}
			vb := layer.vBias
			if len(vb) >= (kvStart+kvPer)*cfg.HeadDim {
				vb = vb[kvStart*cfg.HeadDim : (kvStart+kvPer)*cfg.HeadDim]
			}
			layers = append(layers, qmat.DeviceAttentionLayer{
				QKV: qkv, O: oShard, GateUp: gateUp, Down: layer.qDown,
				FFN: cfg.FFN, QHeads: qPer, QStart: 0, Window: windowFor(cfg, l),
				AttnNorm: layer.attnNorm, FFNNorm: layer.ffnNorm,
				AttnPostNorm: layer.attnPostNorm, FFNPostNorm: layer.ffnPostNorm,
				QNorm: layer.qNorm, KNorm: layer.kNorm,
				QBias: qb, KBias: kb, VBias: vb,
			})
		}
		final := r == 0
		stageCfg := qmat.DeviceAttentionConfig{
			Layers: cfg.Layers, Hidden: cfg.Hidden,
			Heads: qPer, KVHeads: kvPer, HeadDim: cfg.HeadDim, RopeDim: cfg.RopeDim,
			FFN: cfg.FFN, MaxPos: cfg.ContextLen, MaxSeqs: deviceMaxSeqs,
			Final: final, Scale: float32(1 / math.Sqrt(float64(cfg.HeadDim))),
			Softcap:   cfg.AttnSoftcap,
			PostNorms: cfg.PostNorms,
			GELU:      cfg.FFNAct == ffnGELU,
			QKNorm:    cfg.QKNorm,
			Epsilon:   cfg.RMSNormEps, NeoX: m.rope.layout == RopeNeox,
		}
		if final {
			lmHead := m.outputQuant()
			if lmHead == nil {
				return fail(fmt.Errorf("llama: DCP final rank has no encoded output projection"))
			}
			if err := g.UploadFast([]*qmat.Matrix{lmHead}); err != nil {
				return fail(fmt.Errorf("llama: DCP lm_head: %w", err))
			}
			stageCfg.VocabSize = cfg.VocabSize
			stageCfg.OutputNorm = m.W.OutputNorm
			stageCfg.LMHead = lmHead
		}
		if err := g.InitDeviceAttention(stageCfg, layers); err != nil {
			return fail(fmt.Errorf("llama: DCP rank %d init: %w", r, err))
		}
	}
	id, err := nccl.GetUniqueID()
	if err != nil {
		return fail(fmt.Errorf("llama: DCP NCCL id: %w", err))
	}
	errs := make(chan error, len(ranks))
	var wg sync.WaitGroup
	for i, g := range ranks {
		wg.Go(func() {
			if err := g.InitNCCL(i, len(ranks), id); err != nil {
				errs <- fmt.Errorf("llama: DCP NCCL rank %d: %w", i, err)
			}
		})
	}
	wg.Wait()
	close(errs)
	if err := <-errs; err != nil {
		return fail(err)
	}
	m.dcp = ranks
	m.dcpQHeads = qPer
	m.dcpKVHeads = kvPer
	m.deviceAttention = true
	m.deviceSlots = make(map[Cache]int, deviceMaxSeqs)
	m.deviceSlotFree = make([]bool, deviceMaxSeqs)
	return nil
}

// shardKV takes a full k/v projection's local KV-head row slice.
func shardKV(m *qmat.Matrix, kvStart, kvHeads, hidden, headDim int) (*qmat.Matrix, error) {
	full := make([]float32, m.Rows()*hidden)
	if err := m.Dequantize(full); err != nil {
		return nil, err
	}
	localRows := kvHeads * headDim
	startRow := kvStart * headDim
	shard := make([]float32, localRows*hidden)
	for r := range localRows {
		copy(shard[r*hidden:(r+1)*hidden], full[(startRow+r)*hidden:(startRow+r+1)*hidden])
	}
	return qmat.NewFloat32(localRows, hidden, shard)
}

// uploadDCPKV splits a CPU-prefilled cache's KV by KV head and uploads each rank's local heads.
func (m *Model) uploadDCPKV(cache Cache) error {
	cfg := m.W.Config
	n := cache.Len()
	if n == 0 {
		return nil
	}
	seq, err := m.deviceSlotFor(cache)
	if err != nil {
		return err
	}
	kvPer := cfg.KVHeads / len(m.dcp)
	for r, g := range m.dcp {
		for l := range cfg.Layers {
			for local := range m.dcpKVHeads {
				global := r*kvPer + local
				kHost, vHost, err := gatherHeadKV(cache, l, global, n, cfg.HeadDim)
				if err != nil {
					return err
				}
				if err := g.UploadDeviceKV(seq, l, local, kHost, vHost, n); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

// DCPGPUStats returns one counter snapshot per DCP rank.
func (m *Model) DCPGPUStats() []qmat.GPUStats {
	if len(m.dcp) == 0 {
		return nil
	}
	out := make([]qmat.GPUStats, len(m.dcp))
	for i, g := range m.dcp {
		out[i] = g.Stats()
	}
	return out
}

// DCPHeads returns the local q and KV head counts.
func (m *Model) DCPHeads() (q, kv int) { return m.dcpQHeads, m.dcpKVHeads }
