package main

import (
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/qmat"
)

func TestGPUBannerLinesSingleAndFast(t *testing.T) {
	info := gpuBannerInfo{
		single:   qmat.GPUStats{Device: 2, Matrices: 3, WeightBytes: 2 << 20, FastMatrices: 5, FastWeightBytes: 3 << 30},
		singleOK: true,
	}
	lines := strings.Join(gpuBannerLines(info, false), "\n")
	for _, want := range []string{"device 2", "3 matrices", "2.0 MiB", "5 matrices", "3.0 GiB", "attention, prefill and batches stay on the CPU"} {
		if !strings.Contains(lines, want) {
			t.Errorf("single-device banner missing %q:\n%s", want, lines)
		}
	}
	if strings.Contains(lines, "gpu-full:") {
		t.Errorf("projection-only banner printed a whole-layer line:\n%s", lines)
	}
	full := strings.Join(gpuBannerLines(info, true), "\n")
	if !strings.Contains(full, "gpu-full:") || strings.Contains(full, "prefill and batches stay on the CPU") {
		t.Errorf("--gpu-full banner wrong:\n%s", full)
	}
}

func TestGPUBannerLinesParallelModes(t *testing.T) {
	tests := []struct {
		name string
		info gpuBannerInfo
		want []string
	}{
		{
			"dcp",
			gpuBannerInfo{dcp: []qmat.GPUStats{{Device: 4, FastWeightBytes: 1 << 30}, {Device: 5, FastWeightBytes: 1 << 30}}, dcpQ: 7, dcpKV: 1},
			[]string{"gpu-dcp:    rank 0 device 4 local q heads 7 kv heads 1", "rank 1 device 5", "decode-context-parallel attention, 2 ranks"},
		},
		{
			"ep",
			gpuBannerInfo{ep: []qmat.GPUStats{{Device: 4}, {Device: 5}}, epExperts: [][]int{{0, 1}, {2, 3}}, epNCCL: true},
			[]string{"gpu-ep:     rank 0 device 4 experts [0 1]", "rank 1 device 5 experts [2 3]", "expert-parallel FFN, rank 0 device attention/KV, 2 ranks (NCCL Send/Recv; non-bit-exact)"},
		},
		{
			"tp",
			gpuBannerInfo{tp: []qmat.GPUStats{{Device: 4}, {Device: 5}}, tpWidths: []int{64, 64}, tpHeads: []int{7, 7}, tpNCCL: true},
			[]string{"gpu-tp:     rank 0 device 4 q heads 7 FFN width 64", "(NCCL)", "2 TP ranks"},
		},
		{
			"pp",
			gpuBannerInfo{pp: []qmat.GPUStats{{Device: 4}, {Device: 5}}, ppRanges: [][2]int{{0, 12}, {12, 24}}},
			[]string{"gpu-pp:     stage 0 device 4 layers [0,12)", "stage 1 device 5 layers [12,24)", "2 PP stages"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := strings.Join(gpuBannerLines(tt.info, true), "\n")
			for _, want := range tt.want {
				if !strings.Contains(got, want) {
					t.Errorf("banner missing %q:\n%s", want, got)
				}
			}
			if strings.Contains(got, "single-row Q4_0/Q8_0 projections") {
				t.Errorf("parallel banner printed single-device line:\n%s", got)
			}
		})
	}
}

func TestGPUBannerLinesEmptyOnCPU(t *testing.T) {
	if lines := gpuBannerLines(gpuBannerInfo{}, false); len(lines) != 0 {
		t.Fatalf("CPU banner printed GPU lines: %v", lines)
	}
}

// TestGPUBannerLinesEPWithoutGPUFull keeps the two EP modes distinguishable: without --gpu-full
// attention stays on the CPU, and with it rank 0 owns the device KV/attention.
func TestGPUBannerLinesEPWithoutGPUFull(t *testing.T) {
	info := gpuBannerInfo{ep: []qmat.GPUStats{{Device: 4}, {Device: 5}}, epExperts: [][]int{{0, 1}, {2, 3}}}
	got := strings.Join(gpuBannerLines(info, false), "\n")
	if !strings.Contains(got, "expert-parallel FFN, CPU attention/KV, 2 ranks (host dispatch; non-bit-exact)") {
		t.Fatalf("EP without GPUFull banner = %q", got)
	}
}
