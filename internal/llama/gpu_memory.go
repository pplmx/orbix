package llama

import (
	"fmt"
	"math"

	"github.com/pplmx/orbix/internal/qmat"
)

// deviceMemoryProbeHook is qmat.ProbeDeviceMemory, indirected so a test can force the capacity
// refusal without a device that is actually short of memory.
var deviceMemoryProbeHook = qmat.ProbeDeviceMemory

// gpuMemoryNeed is one rank's load preflight entry: the label a refusal names, the device it
// would open and the estimated device memory it needs.
type gpuMemoryNeed struct {
	label  string
	device int
	use    qmat.DeviceMemoryUse
}

// checkGPUPreflight refuses every rank whose estimated load footprint cannot fit. A probe that
// cannot report memory is ignored: refusing a valid load because the driver query failed would
// be worse than letting the allocator report the real error.
func checkGPUPreflight(needs []gpuMemoryNeed) error {
	for _, need := range needs {
		free, total, err := deviceMemoryProbeHook(need.device)
		if err != nil {
			continue
		}
		short := need.use.Shortfall(free, total)
		if short == nil {
			continue
		}
		return fmt.Errorf("llama: %s on device %d %w; reduce the model or context, or use a larger device",
			need.label, need.device, short)
	}
	return nil
}

// deviceAttentionConfig builds the model-wide part of a device-attention config for one rank.
// Mode-specific fields (layers, heads, KV heads, Final, vocabulary split and SkipFFN) are passed
// in or set by the caller. The load preflight uses the same builder so its estimate cannot drift
// from what InitDeviceAttention allocates.
func (m *Model) deviceAttentionConfig(layers, heads, kvHeads int, final bool) qmat.DeviceAttentionConfig {
	cfg := m.W.Config
	return qmat.DeviceAttentionConfig{
		Layers:    layers,
		Hidden:    cfg.Hidden,
		Heads:     heads,
		KVHeads:   kvHeads,
		HeadDim:   cfg.HeadDim,
		RopeDim:   cfg.RopeDim,
		FFN:       cfg.FFN,
		MaxPos:    cfg.ContextLen,
		MaxSeqs:   deviceMaxSeqs,
		Final:     final,
		Scale:     float32(1 / math.Sqrt(float64(cfg.HeadDim))),
		Softcap:   cfg.AttnSoftcap,
		PostNorms: cfg.PostNorms,
		GELU:      cfg.FFNAct == ffnGELU,
		QKNorm:    cfg.QKNorm,
		Epsilon:   cfg.RMSNormEps,
		NeoX:      m.rope.layout == RopeNeox,
	}
}

// attentionUse estimates a device-attention state's K/V caches and scratch. qHeads is the
// per-layer local query-head count; zero means cfg.Heads, matching DeviceAttentionLayer.
func attentionUse(cfg qmat.DeviceAttentionConfig, qHeads int) qmat.DeviceMemoryUse {
	layers := make([]qmat.DeviceAttentionLayer, cfg.Layers)
	for i := range layers {
		layers[i].QHeads = qHeads
	}
	return qmat.DeviceAttentionUse(cfg, layers)
}

// fp32Elems is the device size of elems FP32 values.
func fp32Elems(elems int) uint64 { return uint64(elems) * 4 }

// matrixFP32Bytes is the device size of one encoded matrix's FP32 copy, zero for nil.
func matrixFP32Bytes(q *qmat.Matrix) uint64 {
	if q == nil {
		return 0
	}
	return uint64(q.Elems()) * 4
}

// uniqueMatrixBytes sums f over the distinct non-nil matrices, matching the backend's pointer-
// keyed upload deduplication.
func uniqueMatrixBytes(mats []*qmat.Matrix, f func(*qmat.Matrix) uint64) uint64 {
	seen := make(map[*qmat.Matrix]struct{}, len(mats))
	var total uint64
	for _, q := range mats {
		if q == nil {
			continue
		}
		if _, ok := seen[q]; ok {
			continue
		}
		seen[q] = struct{}{}
		total += f(q)
	}
	return total
}

func encodedMatrixBytes(q *qmat.Matrix) uint64 { return uint64(q.Bytes()) }

// singleGPUUse is the single-device load estimate: the encoded matrices enableGPU uploads, the
// FP32 copies GPUFast adds when requested, and the device-attention state GPUFull adds.
func (m *Model) singleGPUUse(all, fast, full bool) qmat.DeviceMemoryUse {
	cfg := m.W.Config
	mats := m.W.gpuMatrices()
	if all {
		mats = m.W.quantizedMatrices()
	}
	var use qmat.DeviceMemoryUse
	use.Weights = uniqueMatrixBytes(mats, encodedMatrixBytes)
	if fast {
		use.Weights += uniqueMatrixBytes(m.W.quantizedMatrices(), matrixFP32Bytes)
	}
	if full {
		stageCfg := m.deviceAttentionConfig(cfg.Layers, cfg.Heads, cfg.KVHeads, true)
		stageCfg.VocabSize = cfg.VocabSize
		use = use.Add(attentionUse(stageCfg, 0))
	}
	return use
}

// tpRankUse is one TP rank's load estimate: its q/k/v, o, gate/up and down shards, its lm_head
// slice (or rank 0's full matrix when the vocabulary is not sharded), and its attention state.
func (m *Model) tpRankUse(qHeads, local, kvCount int, kvShard, shardFinal, final bool, vocabPer int) qmat.DeviceMemoryUse {
	cfg := m.W.Config
	kHeads := cfg.KVHeads
	if kvShard {
		kHeads = kvCount
	}
	var weights uint64
	for range cfg.Layers {
		weights += fp32Elems((qHeads + 2*kHeads) * cfg.HeadDim * cfg.Hidden)
		weights += fp32Elems(cfg.Hidden * qHeads * cfg.HeadDim)
		weights += fp32Elems(2 * local * cfg.Hidden)
		weights += fp32Elems(cfg.Hidden * local)
	}
	switch {
	case shardFinal:
		weights += fp32Elems(vocabPer * cfg.Hidden)
	case final:
		weights += matrixFP32Bytes(m.outputQuant())
	}
	stageHeads, stageKVHeads := cfg.Heads, cfg.KVHeads
	if kvShard {
		stageHeads, stageKVHeads = qHeads, kvCount
	}
	stageCfg := m.deviceAttentionConfig(cfg.Layers, stageHeads, stageKVHeads, final)
	if shardFinal {
		stageCfg.VocabSize = cfg.VocabSize
		stageCfg.VocabCount = vocabPer
		stageCfg.VocabShard = true
	} else if final {
		stageCfg.VocabSize = cfg.VocabSize
	}
	use := attentionUse(stageCfg, qHeads)
	use.Weights = weights
	return use
}

// dcpRankUse is one DCP rank's load estimate: its q/k/v and o head shards, the replicated FFN,
// rank 0's lm_head and its attention state.
func (m *Model) dcpRankUse(qPer, kvPer int, final bool) qmat.DeviceMemoryUse {
	cfg := m.W.Config
	var weights uint64
	for range cfg.Layers {
		weights += fp32Elems((qPer + 2*kvPer) * cfg.HeadDim * cfg.Hidden)
		weights += fp32Elems(cfg.Hidden * qPer * cfg.HeadDim)
		weights += fp32Elems(2 * cfg.FFN * cfg.Hidden)
		weights += fp32Elems(cfg.Hidden * cfg.FFN)
	}
	if final {
		weights += matrixFP32Bytes(m.outputQuant())
	}
	stageCfg := m.deviceAttentionConfig(cfg.Layers, qPer, kvPer, final)
	if final {
		stageCfg.VocabSize = cfg.VocabSize
	}
	use := attentionUse(stageCfg, qPer)
	use.Weights = weights
	return use
}

// ppStageUse is one PP stage's load estimate: its layer range's dense projections, the final
// stage's lm_head and its attention state.
func (m *Model) ppStageUse(count int, final bool) qmat.DeviceMemoryUse {
	cfg := m.W.Config
	perLayer := fp32Elems((cfg.Heads+2*cfg.KVHeads)*cfg.HeadDim*cfg.Hidden) +
		fp32Elems(cfg.Hidden*cfg.Heads*cfg.HeadDim) +
		fp32Elems(2*cfg.FFN*cfg.Hidden) +
		fp32Elems(cfg.Hidden*cfg.FFN)
	weights := uint64(count) * perLayer
	if final {
		weights += matrixFP32Bytes(m.outputQuant())
	}
	stageCfg := m.deviceAttentionConfig(count, cfg.Heads, cfg.KVHeads, final)
	if final {
		stageCfg.VocabSize = cfg.VocabSize
	}
	use := attentionUse(stageCfg, 0)
	use.Weights = weights
	return use
}

// epDenseBytes is rank 0's replicated dense upload: each layer's q/k/v group (or the encoded
// projections that stayed individual), qwo and the output projection.
func (m *Model) epDenseBytes() uint64 {
	var total uint64
	for l := range m.W.Layers {
		layer := &m.W.Layers[l]
		if layer.qwq != nil && layer.qwk != nil && layer.qwv != nil {
			total += matrixFP32Bytes(layer.qwq) + matrixFP32Bytes(layer.qwk) + matrixFP32Bytes(layer.qwv)
		} else {
			for _, q := range []*qmat.Matrix{layer.qwq, layer.qwk, layer.qwv} {
				total += matrixFP32Bytes(q)
			}
		}
		total += matrixFP32Bytes(layer.qwo)
	}
	total += matrixFP32Bytes(m.outputQuant())
	return total
}

// epRankUse is one EP rank's load estimate: its contiguous expert slice, rank 0's replicated
// dense weights, and, for GPUFull, rank 0's attention-only device state.
func (m *Model) epRankUse(r int, widths []int, full bool) qmat.DeviceMemoryUse {
	cfg := m.W.Config
	perExpert := fp32Elems(3 * cfg.FFN * cfg.Hidden) // gate, up and down
	var use qmat.DeviceMemoryUse
	use.Weights = uint64(cfg.Layers) * uint64(widths[r]) * perExpert
	if r == 0 {
		use.Weights += m.epDenseBytes()
	}
	if full && r == 0 {
		stageCfg := m.deviceAttentionConfig(cfg.Layers, cfg.Heads, cfg.KVHeads, false)
		stageCfg.VocabSize = cfg.VocabSize
		stageCfg.SkipFFN = true
		use = use.Add(attentionUse(stageCfg, 0))
	}
	return use
}
