package llama

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/cublas"
	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/nccl"
	"github.com/pplmx/orbix/internal/qmat"
)

// The preflight arithmetic tests below pin each mode's estimate against the fixture's
// dimensions and formats. q4Bytes/q8Bytes are independent restatements of the block sizes so a
// swapped weight class or a missing projection changes the expected count.
const (
	pmHidden  = 96
	pmLayers  = 2
	pmHeads   = 6
	pmKVHeads = 2
	pmFFN     = 128
	pmCtx     = 128
	pmVocab   = 64
	pmHeadDim = pmHidden / pmHeads
	pmSeqs    = 8

	pmQElems    = pmHeads * pmHeadDim * pmHidden
	pmKElems    = pmKVHeads * pmHeadDim * pmHidden
	pmVElems    = pmKElems
	pmOElems    = pmHidden * pmHeads * pmHeadDim
	pmGateElems = pmFFN * pmHidden
	pmUpElems   = pmGateElems
	pmDownElems = pmHidden * pmFFN
	pmTokElems  = pmVocab * pmHidden
	pmOutElems  = pmTokElems
)

func q4Bytes(elems int) uint64 { return uint64(elems/32) * 18 }
func q8Bytes(elems int) uint64 { return uint64(elems/32) * 34 }

func pmDenseConfig() tinyConfig {
	return tinyConfig{hidden: pmHidden, layers: pmLayers, heads: pmHeads, kvHeads: pmKVHeads,
		ffn: pmFFN, ctx: pmCtx, vocab: pmVocab}
}

func pmExpertsConfig() tinyConfig {
	c := pmDenseConfig()
	c.experts, c.used = 4, 2
	return c
}

// pmAttentionUse builds the expected attention estimate from explicit fields, independent of
// llama.deviceAttentionConfig, so a wrong stage head count, Final or VocabShard flag changes the
// assertion.
func pmAttentionUse(layers, heads, kvHeads int, final, vocabShard bool, vocabCount, qHeads int, skipFFN bool) qmat.DeviceMemoryUse {
	cfg := qmat.DeviceAttentionConfig{
		Layers: layers, Hidden: pmHidden, Heads: heads, KVHeads: kvHeads,
		HeadDim: pmHeadDim, RopeDim: pmHeadDim, FFN: pmFFN, MaxPos: pmCtx,
		MaxSeqs: pmSeqs, Final: final, VocabSize: pmVocab,
		VocabShard: vocabShard, VocabCount: vocabCount, SkipFFN: skipFFN,
	}
	ls := make([]qmat.DeviceAttentionLayer, layers)
	for i := range ls {
		ls[i].QHeads = qHeads
	}
	return qmat.DeviceAttentionUse(cfg, ls)
}

func pmRawAll() uint64 {
	perLayer := q4Bytes(pmQElems) + q8Bytes(pmKElems) + q4Bytes(pmVElems) + q8Bytes(pmOElems) +
		q4Bytes(pmGateElems) + q8Bytes(pmUpElems) + q4Bytes(pmDownElems)
	return q4Bytes(pmTokElems) + q8Bytes(pmOutElems) + uint64(pmLayers)*perLayer
}

func pmFP32All() uint64 {
	perLayer := pmQElems + pmKElems + pmVElems + pmOElems + pmGateElems + pmUpElems + pmDownElems
	return 4 * (uint64(pmTokElems) + uint64(pmOutElems) + uint64(pmLayers)*uint64(perLayer))
}

func checkUse(t *testing.T, what string, got, want qmat.DeviceMemoryUse) {
	t.Helper()
	if got != want {
		t.Fatalf("%s use = %+v, want %+v", what, got, want)
	}
}

func TestGPUPreflightSingleDeviceUse(t *testing.T) {
	path := writeQuantizedTiny(t, pmDenseConfig(), denseProjections(pmLayers))
	m, err := NewWithOptions(path, Options{Workers: 1, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })

	raw := pmRawAll()
	fast := pmFP32All()
	checkUse(t, "encoded only", m.singleGPUUse(true, false, false), qmat.DeviceMemoryUse{Weights: raw})
	checkUse(t, "encoded plus fast", m.singleGPUUse(true, true, false),
		qmat.DeviceMemoryUse{Weights: raw + fast})
	wantFull := qmat.DeviceMemoryUse{Weights: raw + fast}.Add(pmAttentionUse(pmLayers, pmHeads, pmKVHeads, true, false, 0, 0, false))
	checkUse(t, "encoded plus fast plus full", m.singleGPUUse(true, true, true), wantFull)
}

func TestGPUPreflightTensorParallelUse(t *testing.T) {
	path := writeQuantizedTiny(t, pmDenseConfig(), denseProjections(pmLayers))
	m, err := NewWithOptions(path, Options{Workers: 1, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })

	const qHeads, local = 3, 64
	tpWeights := func(qHeads, local, kHeads int) uint64 {
		perLayer := 4 * uint64(qHeads*pmHeadDim*pmHidden+2*kHeads*pmHeadDim*pmHidden+
			pmHidden*qHeads*pmHeadDim+2*local*pmHidden+pmHidden*local)
		return uint64(pmLayers) * perLayer
	}
	attnNonFinal := pmAttentionUse(pmLayers, pmHeads, pmKVHeads, false, false, 0, qHeads, false)
	attnFinal := pmAttentionUse(pmLayers, pmHeads, pmKVHeads, true, false, 0, qHeads, false)

	nonFinal := m.tpRankUse(qHeads, local, pmKVHeads, false, false, false, 0)
	checkUse(t, "TP non-final", nonFinal,
		qmat.DeviceMemoryUse{Weights: tpWeights(qHeads, local, pmKVHeads)}.Add(attnNonFinal))

	final := m.tpRankUse(qHeads, local, pmKVHeads, false, false, true, 0)
	checkUse(t, "TP final", final,
		qmat.DeviceMemoryUse{Weights: tpWeights(qHeads, local, pmKVHeads) + 4*pmOutElems}.Add(attnFinal))

	const vocabPer = pmVocab / 2
	shardNonFinal := m.tpRankUse(qHeads, local, pmKVHeads, false, true, false, vocabPer)
	checkUse(t, "TP sharded lm_head non-final", shardNonFinal,
		qmat.DeviceMemoryUse{Weights: tpWeights(qHeads, local, pmKVHeads) + 4*vocabPer*pmHidden}.Add(
			pmAttentionUse(pmLayers, pmHeads, pmKVHeads, false, true, vocabPer, qHeads, false)))
	shardFinal := m.tpRankUse(qHeads, local, pmKVHeads, false, true, true, vocabPer)
	checkUse(t, "TP sharded lm_head final", shardFinal,
		qmat.DeviceMemoryUse{Weights: tpWeights(qHeads, local, pmKVHeads) + 4*vocabPer*pmHidden}.Add(
			pmAttentionUse(pmLayers, pmHeads, pmKVHeads, true, true, vocabPer, qHeads, false)))

	kvShard := m.tpRankUse(qHeads, local, 1, true, false, false, 0)
	checkUse(t, "TP kv-sharded", kvShard,
		qmat.DeviceMemoryUse{Weights: tpWeights(qHeads, local, 1)}.Add(
			pmAttentionUse(pmLayers, qHeads, 1, false, false, 0, qHeads, false)))
}

func TestGPUPreflightDecodeContextParallelUse(t *testing.T) {
	path := writeQuantizedTiny(t, pmDenseConfig(), denseProjections(pmLayers))
	m, err := NewWithOptions(path, Options{Workers: 1, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })

	const qPer, kvPer = 3, 1
	perLayer := 4 * uint64((qPer+2*kvPer)*pmHeadDim*pmHidden+pmHidden*qPer*pmHeadDim+
		2*pmFFN*pmHidden+pmHidden*pmFFN)
	weights := uint64(pmLayers) * perLayer
	nonFinal := m.dcpRankUse(qPer, kvPer, false)
	checkUse(t, "DCP non-final", nonFinal,
		qmat.DeviceMemoryUse{Weights: weights}.Add(
			pmAttentionUse(pmLayers, qPer, kvPer, false, false, 0, qPer, false)))
	final := m.dcpRankUse(qPer, kvPer, true)
	checkUse(t, "DCP final", final,
		qmat.DeviceMemoryUse{Weights: weights + 4*pmOutElems}.Add(
			pmAttentionUse(pmLayers, qPer, kvPer, true, false, 0, qPer, false)))
}

func TestGPUPreflightPipelineParallelUse(t *testing.T) {
	path := writeQuantizedTiny(t, pmDenseConfig(), denseProjections(pmLayers))
	m, err := NewWithOptions(path, Options{Workers: 1, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })

	perLayer := 4 * uint64((pmHeads+2*pmKVHeads)*pmHeadDim*pmHidden+pmHidden*pmHeads*pmHeadDim+
		2*pmFFN*pmHidden+pmHidden*pmFFN)
	nonFinal := m.ppStageUse(1, false)
	checkUse(t, "PP non-final", nonFinal,
		qmat.DeviceMemoryUse{Weights: perLayer}.Add(
			pmAttentionUse(1, pmHeads, pmKVHeads, false, false, 0, 0, false)))
	final := m.ppStageUse(1, true)
	checkUse(t, "PP final", final,
		qmat.DeviceMemoryUse{Weights: perLayer + 4*pmOutElems}.Add(
			pmAttentionUse(1, pmHeads, pmKVHeads, true, false, 0, 0, false)))
}

func TestGPUPreflightExpertParallelUse(t *testing.T) {
	path := writeQuantizedTiny(t, pmExpertsConfig(), denseProjections(pmLayers))
	m, err := NewWithOptions(path, Options{Workers: 1, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })

	const perExpertElems = 3 * pmFFN * pmHidden
	dense := 4*uint64(pmLayers)*(pmQElems+pmKElems+pmVElems+pmOElems) + 4*uint64(pmOutElems)
	widths := []int{2, 2}
	attn := pmAttentionUse(pmLayers, pmHeads, pmKVHeads, false, false, 0, 0, true)

	rank0 := m.epRankUse(0, widths, false)
	checkUse(t, "EP rank 0 without full", rank0,
		qmat.DeviceMemoryUse{Weights: uint64(pmLayers)*uint64(widths[0])*4*perExpertElems + dense})
	checkUse(t, "EP rank 1 without full", m.epRankUse(1, widths, false),
		qmat.DeviceMemoryUse{Weights: uint64(pmLayers) * uint64(widths[1]) * 4 * perExpertElems})

	rank0Full := m.epRankUse(0, widths, true)
	checkUse(t, "EP rank 0 with full", rank0Full,
		qmat.DeviceMemoryUse{Weights: uint64(pmLayers)*uint64(widths[0])*4*perExpertElems + dense}.Add(attn))
	checkUse(t, "EP rank 1 with full", m.epRankUse(1, widths, true),
		qmat.DeviceMemoryUse{Weights: uint64(pmLayers) * uint64(widths[1]) * 4 * perExpertElems})

	uneven := m.epRankUse(0, []int{3, 1}, false)
	if want := uint64(pmLayers)*3*4*perExpertElems + dense; uneven.Weights != want {
		t.Fatalf("uneven EP rank 0 weights = %d, want %d", uneven.Weights, want)
	}
}

func TestGPUPreflightRefusesBeforeOpeningDevice(t *testing.T) {
	densePath := writeQuantizedTiny(t, pmDenseConfig(), denseProjections(pmLayers))
	expertsPath := writeQuantizedTiny(t, pmExpertsConfig(), denseProjections(pmLayers))
	const lowDevice = 999999
	const highFree, lowFree, total = 1 << 40, 17 << 20, 80000 << 20
	devices := []int{999998, lowDevice}
	singleDevice := devices[0]
	tests := []struct {
		name      string
		path      string
		opts      Options
		lowDevice int
		label     string
		wantCalls int
	}{
		{"single", densePath, Options{Workers: 1, GPUDevice: &singleDevice, GPUFast: true, GPUFull: true, gpuAll: true},
			singleDevice, "single GPU", 1},
		{"tp", densePath, Options{Workers: 1, GPUFast: true, GPUFull: true, GPUDevices: devices, Parallel: "tp"},
			lowDevice, "TP rank 1", 2},
		{"dcp", densePath, Options{Workers: 1, GPUFast: true, GPUFull: true, GPUDevices: devices, Parallel: "dcp"},
			lowDevice, "DCP rank 1", 2},
		{"pp", densePath, Options{Workers: 1, GPUFast: true, GPUFull: true, GPUDevices: devices, Parallel: "pp"},
			lowDevice, "PP stage 1", 2},
		{"ep", expertsPath, Options{Workers: 1, GPUFast: true, GPUFull: true, GPUDevices: devices, Parallel: "ep"},
			lowDevice, "EP rank 1", 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.name == "dcp" && !nccl.Available() {
				t.Skip("DCP requires libnccl.so.2")
			}
			old := deviceMemoryProbeHook
			t.Cleanup(func() { deviceMemoryProbeHook = old })
			calls := 0
			deviceMemoryProbeHook = func(device int) (uint64, uint64, error) {
				calls++
				if device == tt.lowDevice {
					return lowFree, total, nil
				}
				return highFree, total, nil
			}
			m, err := NewWithOptions(tt.path, tt.opts)
			if err == nil {
				_ = m.Close()
				t.Fatal("NewWithOptions accepted a rank whose device lacks the required memory")
			}
			want := fmt.Sprintf("llama: %s on device %d needs ", tt.label, tt.lowDevice)
			if !strings.Contains(err.Error(), want) {
				t.Fatalf("error = %q, want prefix %q", err, want)
			}
			if free := fmt.Sprintf("only %d MiB of %d MiB is free", lowFree>>20, total>>20); !strings.Contains(err.Error(), free) {
				t.Fatalf("error = %q, want free/total %q", err, free)
			}
			if calls != tt.wantCalls {
				t.Fatalf("memory probe calls = %d, want %d (each rank checked before any upload)", calls, tt.wantCalls)
			}
		})
	}
}

func TestGPUPreflightSkipsUnavailableProbe(t *testing.T) {
	old := deviceMemoryProbeHook
	t.Cleanup(func() { deviceMemoryProbeHook = old })

	deviceMemoryProbeHook = func(int) (uint64, uint64, error) {
		return 0, 0, errors.New("probe unavailable")
	}
	need := []gpuMemoryNeed{{label: "TP rank 0", device: 7,
		use: qmat.DeviceMemoryUse{Weights: 1 << 40}}}
	if err := checkGPUPreflight(need); err != nil {
		t.Fatalf("checkGPUPreflight with an unavailable probe = %v, want nil", err)
	}

	deviceMemoryProbeHook = func(int) (uint64, uint64, error) {
		return 1 << 50, 1 << 50, nil
	}
	if err := checkGPUPreflight(need); err != nil {
		t.Fatalf("checkGPUPreflight with enough memory = %v, want nil", err)
	}
}

// TestGPUPreflightEstimatesMatchUploadedBytes loads each mode on real devices and checks the
// estimate's weight part against the backend's own counters. The attention part is not in those
// counters; its arithmetic lives in internal/qmat's budget tests.
func TestGPUPreflightEstimatesMatchUploadedBytes(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPU fast paths require libcublas.so.12")
	}
	densePath := writeQuantizedTiny(t, pmDenseConfig(), denseProjections(pmLayers))
	devices := gpuParallelDevices(t, 2)[:2]

	checkRank := func(name string, got int64, want uint64) {
		t.Helper()
		if uint64(got) != want {
			t.Fatalf("%s uploaded fast weights = %d bytes, estimate = %d", name, got, want)
		}
	}

	t.Run("single", func(t *testing.T) {
		dev := devices[1]
		m, err := NewWithOptions(densePath, Options{Workers: 1, GPUDevice: &dev,
			GPUFast: true, GPUFull: true, gpuAll: true})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		t.Cleanup(func() { _ = m.Close() })
		st, ok := m.GPUStats()
		if !ok {
			t.Fatal("GPUStats reports no backend")
		}
		got := uint64(st.WeightBytes) + uint64(st.FastWeightBytes)
		if want := m.singleGPUUse(true, true, true).Weights; got != want {
			t.Fatalf("single uploaded bytes = %d, estimate = %d", got, want)
		}
	})

	t.Run("tp", func(t *testing.T) {
		m, err := NewWithOptions(densePath, Options{Workers: 1, GPUFast: true, GPUFull: true,
			GPUDevices: devices, Parallel: "tp"})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		t.Cleanup(func() { _ = m.Close() })
		stats := m.TPGPUStats()
		widths, heads := m.TPWidths(), m.TPHeads()
		kvShard := m.TPKVSharded()
		shardFinal := nccl.Available() && pmVocab%len(devices) == 0
		vocabPer := 0
		if shardFinal {
			vocabPer = pmVocab / len(devices)
		}
		for r := range devices {
			kvCount := 0
			if kvShard {
				kvCount = 1
			}
			want := m.tpRankUse(heads[r], widths[r], kvCount, kvShard, shardFinal, r == 0, vocabPer).Weights
			checkRank(fmt.Sprintf("TP rank %d", r), stats[r].FastWeightBytes, want)
		}
	})

	t.Run("dcp", func(t *testing.T) {
		if !nccl.Available() {
			t.Skip("DCP requires libnccl.so.2")
		}
		m, err := NewWithOptions(densePath, Options{Workers: 1, GPUFast: true, GPUFull: true,
			GPUDevices: devices, Parallel: "dcp"})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		t.Cleanup(func() { _ = m.Close() })
		qPer, kvPer := m.DCPHeads()
		for r, st := range m.DCPGPUStats() {
			want := m.dcpRankUse(qPer, kvPer, r == 0).Weights
			checkRank(fmt.Sprintf("DCP rank %d", r), st.FastWeightBytes, want)
		}
	})

	t.Run("pp", func(t *testing.T) {
		m, err := NewWithOptions(densePath, Options{Workers: 1, GPUFast: true, GPUFull: true,
			GPUDevices: devices, Parallel: "pp"})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		t.Cleanup(func() { _ = m.Close() })
		stats, ranges := m.PPGPUStats(), m.PPRanges()
		for s := range devices {
			count := ranges[s][1] - ranges[s][0]
			want := m.ppStageUse(count, s == len(devices)-1).Weights
			checkRank(fmt.Sprintf("PP stage %d", s), stats[s].FastWeightBytes, want)
		}
	})

	t.Run("ep", func(t *testing.T) {
		expertsPath := writeQuantizedTiny(t, pmExpertsConfig(), denseProjections(pmLayers))
		m, err := NewWithOptions(expertsPath, Options{Workers: 1, GPUFast: true, GPUFull: true,
			GPUDevices: devices, Parallel: "ep"})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		t.Cleanup(func() { _ = m.Close() })
		widths := make([]int, len(devices))
		for r, experts := range m.EPExperts() {
			widths[r] = len(experts)
		}
		for r, st := range m.EPGPUStats() {
			want := m.epRankUse(r, widths, true).Weights
			checkRank(fmt.Sprintf("EP rank %d", r), st.FastWeightBytes, want)
		}
	})
}
