package main

import (
	"fmt"

	"github.com/pplmx/orbix/internal/llama"
	"github.com/pplmx/orbix/internal/qmat"
)

// gpuBannerInfo is a snapshot of the model's GPU topology and counters, copied out of llama so
// the startup banner formatting is shared by serve and bench without either command knowing
// which parallel strategy produced it.
type gpuBannerInfo struct {
	dcp       []qmat.GPUStats
	dcpQ      int
	dcpKV     int
	ep        []qmat.GPUStats
	epExperts [][]int
	epNCCL    bool
	tp        []qmat.GPUStats
	tpWidths  []int
	tpHeads   []int
	tpNCCL    bool
	pp        []qmat.GPUStats
	ppRanges  [][2]int
	single    qmat.GPUStats
	singleOK  bool
}

// gpuBannerInfoFor reads the model's device topology in the same priority order the GPU paths
// use: DCP, TP, EP, PP, then the single-device backend. The priority makes one mode's banner
// exclusive; a model cannot print two contradictory device descriptions.
func gpuBannerInfoFor(m *llama.Model) gpuBannerInfo {
	info := gpuBannerInfo{}
	if dcp := m.DCPGPUStats(); len(dcp) > 0 {
		info.dcp = dcp
		info.dcpQ, info.dcpKV = m.DCPHeads()
		return info
	}
	if ep := m.EPGPUStats(); len(ep) > 0 {
		info.ep = ep
		info.epExperts = m.EPExperts()
		info.epNCCL = m.EPNCCL()
		return info
	}
	if tp := m.TPGPUStats(); len(tp) > 0 {
		info.tp = tp
		info.tpWidths = m.TPWidths()
		info.tpHeads = m.TPHeads()
		info.tpNCCL = m.TPNCCL()
		return info
	}
	if pp := m.PPGPUStats(); len(pp) > 0 {
		info.pp = pp
		info.ppRanges = m.PPRanges()
		return info
	}
	info.single, info.singleOK = m.GPUStats()
	return info
}

// gpuBannerLines returns the device lines the serve and bench banners print. Both commands share
// this implementation so a strategy added or worded here cannot drift between them; gpuFull
// controls the single-device whole-layer note because TP/PP lines already describe their own
// mode regardless of the flag.
func gpuBannerLines(info gpuBannerInfo, gpuFull bool) []string {
	var lines []string
	add := func(format string, args ...any) {
		lines = append(lines, fmt.Sprintf(format, args...))
	}
	switch {
	case len(info.dcp) > 0:
		for i, st := range info.dcp {
			add("gpu-dcp:    rank %d device %d local q heads %d kv heads %d, %s fast weights",
				i, st.Device, info.dcpQ, info.dcpKV, humanBytes(st.FastWeightBytes))
		}
		add("gpu-full:   decode-context-parallel attention, %d ranks (non-bit-exact)", len(info.dcp))
	case len(info.ep) > 0:
		backend := "host dispatch"
		if info.epNCCL {
			backend = "NCCL Send/Recv"
		}
		for i, st := range info.ep {
			add("gpu-ep:     rank %d device %d experts %v, %s fast weights",
				i, st.Device, info.epExperts[i], humanBytes(st.FastWeightBytes))
		}
		if gpuFull {
			add("gpu-full:   expert-parallel FFN, rank 0 device attention/KV, %d ranks (%s; non-bit-exact)", len(info.ep), backend)
		} else {
			add("gpu-full:   expert-parallel FFN, CPU attention/KV, %d ranks (%s; non-bit-exact)", len(info.ep), backend)
		}
	case len(info.tp) > 0:
		backend := "host all-reduce"
		if info.tpNCCL {
			backend = "NCCL"
		}
		for i, st := range info.tp {
			add("gpu-tp:     rank %d device %d q heads %d FFN width %d, %s fast weights (%s)",
				i, st.Device, info.tpHeads[i], info.tpWidths[i], humanBytes(st.FastWeightBytes), backend)
		}
		add("gpu-full:   whole-layer device forward, %d TP ranks (non-bit-exact; device prefill, sampling on the host)", len(info.tp))
	case len(info.pp) > 0:
		for i, st := range info.pp {
			add("gpu-pp:     stage %d device %d layers [%d,%d), %s fast weights",
				i, st.Device, info.ppRanges[i][0], info.ppRanges[i][1], humanBytes(st.FastWeightBytes))
		}
		add("gpu-full:   whole-layer device forward, %d PP stages (non-bit-exact; device prefill, sampling on the host)", len(info.pp))
	case info.singleOK:
		if gpuFull {
			add("gpu:        device %d, %s, %s encoded on the device (single-row Q4_0/Q8_0 projections; prefill and batches run on the device under --gpu-full)",
				info.single.Device, matrixCount(info.single.Matrices), humanBytes(info.single.WeightBytes))
		} else {
			add("gpu:        device %d, %s, %s encoded on the device (single-row Q4_0/Q8_0 projections; prefill and batches stay on the CPU)",
				info.single.Device, matrixCount(info.single.Matrices), humanBytes(info.single.WeightBytes))
		}
		if info.single.FastMatrices > 0 {
			if gpuFull {
				add("gpu fast:   %s, %s dequantized to FP32 for cuBLAS (non-bit-exact)",
					matrixCount(info.single.FastMatrices), humanBytes(info.single.FastWeightBytes))
			} else {
				add("gpu fast:   %s, %s dequantized to FP32 for cuBLAS (non-bit-exact; attention, prefill and batches stay on the CPU)",
					matrixCount(info.single.FastMatrices), humanBytes(info.single.FastWeightBytes))
			}
		}
		if gpuFull {
			add("gpu-full:   whole-layer device forward (RMSNorm/residual + KV/attention + FFN + final norm/lm_head; up to 8 live sequences; non-bit-exact; device prefill, sampling on the host)")
		}
	}
	return lines
}
