package qmat_test

import (
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/qmat"
)

// TestExpertFFNBatchManyLaunchCounters pins the launch formula for both gate/up layouts: a
// grouped entry runs one gate/up GEMM, one silu_mul_rows and one down GEMM, while an ungrouped
// entry runs two per-row GEMMs per input row plus the same SiLU and down kernels.
func TestExpertFFNBatchManyLaunchCounters(t *testing.T) {
	const hidden, ffn = 64, 128
	tests := []struct {
		name     string
		grouped  bool
		work     []qmat.EPExpertWork
		total    int
		launches uint64
	}{
		{
			name: "grouped", grouped: true,
			work:  []qmat.EPExpertWork{{Expert: 0, Rows: 2}, {Expert: 0, Rows: 1}},
			total: 3, launches: 6,
		},
		{
			name: "separate", grouped: false,
			work:  []qmat.EPExpertWork{{Expert: 0, Rows: 3}},
			total: 3, launches: 8,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gpu := openTestGPU(t)
			gate := newMatrix(t, ffn, hidden, gguf.Q8_0, q8_0Raw(ffn, hidden, 41))
			up := newMatrix(t, ffn, hidden, gguf.Q8_0, q8_0Raw(ffn, hidden, 42))
			down := newMatrix(t, hidden, ffn, gguf.Q8_0, q8_0Raw(hidden, ffn, 43))
			if err := gpu.UploadFast([]*qmat.Matrix{down}); err != nil {
				t.Fatalf("upload down: %v", err)
			}
			if err := gpu.UploadFast([]*qmat.Matrix{gate, up}); err != nil {
				t.Fatalf("upload gate/up: %v", err)
			}
			layer := qmat.EPLayer{
				Gate: []*qmat.Matrix{gate}, Up: []*qmat.Matrix{up}, Down: []*qmat.Matrix{down},
			}
			if tt.grouped {
				grp, err := gpu.UploadFastGroup([]*qmat.Matrix{gate, up})
				if err != nil {
					t.Fatalf("upload gate/up group: %v", err)
				}
				layer.GateUp = []*qmat.FastGroup{grp}
			}
			if err := gpu.InitEP(qmat.EPConfig{Hidden: hidden, FFN: ffn, Experts: 1},
				[]qmat.EPLayer{layer}); err != nil {
				t.Fatalf("InitEP: %v", err)
			}
			before := gpu.Stats()
			x := make([]float32, tt.total*hidden)
			if _, err := gpu.ExpertFFNBatchMany(0, tt.work, x); err != nil {
				t.Fatalf("ExpertFFNBatchMany: %v", err)
			}
			after := gpu.Stats()
			if got := after.Calls - before.Calls; got != 1 {
				t.Errorf("calls delta = %d, want 1", got)
			}
			if got := after.Launches - before.Launches; got != tt.launches {
				t.Errorf("launches delta = %d, want %d", got, tt.launches)
			}
			if got := after.Rows - before.Rows; got != uint64(hidden*tt.total) {
				t.Errorf("rows delta = %d, want %d", got, hidden*tt.total)
			}
		})
	}
}
