package qmat_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/kernel"
	"github.com/pplmx/orbix/internal/qmat"
)

// closeEnough checks the FP32 fast path's output against the CPU reference with the same
// tolerance the llama fast path uses: FP32 accumulation order differs, a wrong transpose or
// scale moves values by order one.
func closeEnough(t *testing.T, what string, want, got []float32) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	for i := range want {
		diff := math.Abs(float64(got[i] - want[i]))
		denom := math.Abs(float64(want[i]))
		if denom < 1 {
			denom = 1
		}
		if diff/denom > 1e-3 {
			t.Fatalf("%s: value %d = %v, want %v", what, i, got[i], want[i])
		}
	}
}

// TestGPUFastMatMulMatchesCPU covers the batched fast matmul: dst = a @ mᵀ for rows > 1 in one
// cuBLAS GEMM, with the same matrix uploaded as FP32. The row count varies over one row (the
// dedicated GEMV arm), an odd batch and a full batch of eight.
func TestGPUFastMatMulMatchesCPU(t *testing.T) {
	gpu := openTestGPU(t)
	const rows, cols = 64, 256
	m := newMatrix(t, rows, cols, gguf.Q8_0, q8_0Raw(rows, cols, 11))
	if err := gpu.UploadFast([]*qmat.Matrix{m}); err != nil {
		t.Fatalf("upload fast: %v", err)
	}
	wide := make([]float32, rows*cols)
	if err := m.Dequantize(wide); err != nil {
		t.Fatalf("dequantize: %v", err)
	}
	for _, activations := range []int{1, 3, 8} {
		t.Run(fmt.Sprintf("rows=%d", activations), func(t *testing.T) {
			a := make([]float32, activations*cols)
			for i := range a {
				a[i] = float32(math.Sin(float64(i)*0.37)) * 0.25
			}
			a[0] = 1
			want := make([]float32, activations*rows)
			if err := kernel.MatMulTransposed(want, a, wide, activations, rows, cols); err != nil {
				t.Fatalf("CPU MatMulTransposed: %v", err)
			}
			got := make([]float32, activations*rows)
			handled, err := gpu.FastMatMul(m, got, a, activations, rows, cols)
			if err != nil {
				t.Fatalf("FastMatMul: %v", err)
			}
			if !handled {
				t.Fatal("FastMatMul reported fallback for an uploaded matrix")
			}
			closeEnough(t, fmt.Sprintf("FastMatMul rows=%d", activations), want, got)
		})
	}
}

// TestGPUFastGroupMatMulMatchesCPU covers the grouped batched GEMM: one concatenated matrix
// for q/k/v or gate/up, with every part's rows unpacked back into its own buffer.
func TestGPUFastGroupMatMulMatchesCPU(t *testing.T) {
	gpu := openTestGPU(t)
	cols := 256
	mats := []*qmat.Matrix{
		newMatrix(t, 32, cols, gguf.Q8_0, q8_0Raw(32, cols, 1)),
		newMatrix(t, 16, cols, gguf.Q8_0, q8_0Raw(16, cols, 2)),
		newMatrix(t, 8, cols, gguf.Q8_0, q8_0Raw(8, cols, 3)),
	}
	grp, err := gpu.UploadFastGroup(mats)
	if err != nil {
		t.Fatalf("upload group: %v", err)
	}
	for _, activations := range []int{1, 2, 8} {
		t.Run(fmt.Sprintf("rows=%d", activations), func(t *testing.T) {
			a := make([]float32, activations*cols)
			for i := range a {
				a[i] = float32(math.Cos(float64(i)*0.41)) * 0.2
			}
			a[0] = 0.5
			want := make([][]float32, len(mats))
			got := make([][]float32, len(mats))
			for i, m := range mats {
				want[i] = make([]float32, activations*m.Rows())
				got[i] = make([]float32, activations*m.Rows())
				if err := m.MatMulTransposed(kernel.NewRunner(4), want[i], a, activations, m.Rows(), cols); err != nil {
					t.Fatalf("CPU MatMulTransposed %d: %v", i, err)
				}
			}
			handled, err := gpu.FastGroupMatMul(grp, got, a, activations)
			if err != nil {
				t.Fatalf("FastGroupMatMul: %v", err)
			}
			if !handled {
				t.Fatal("FastGroupMatMul reported fallback for an uploaded group")
			}
			for i := range mats {
				closeEnough(t, fmt.Sprintf("FastGroupMatMul rows=%d part=%d", activations, i), want[i], got[i])
			}
		})
	}
}
