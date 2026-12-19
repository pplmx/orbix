package qmat_test

import (
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/kernel"
	"github.com/pplmx/orbix/internal/qmat"
)

// openTestGPU skips when no driver or device is present, and otherwise opens the device named by
// ORBIX_CUDA_DEVICE (default 0). It mirrors the variable internal/cuda's own tests use, so one
// command selects the card for every GPU test in the repository.
func openTestGPU(tb testing.TB) *qmat.GPU {
	tb.Helper()
	if !cuda.Available() {
		tb.Skip("no CUDA driver or device available")
	}
	gpu, err := qmat.OpenGPU(testGPUDevice(tb))
	if err != nil {
		tb.Fatalf("qmat.OpenGPU: %v", err)
	}
	tb.Cleanup(func() {
		if err := gpu.Close(); err != nil {
			tb.Errorf("gpu.Close: %v", err)
		}
	})
	return gpu
}

func testGPUDevice(tb testing.TB) int {
	tb.Helper()
	raw := os.Getenv("ORBIX_CUDA_DEVICE")
	if raw == "" {
		return 0
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 0 {
		tb.Fatalf("ORBIX_CUDA_DEVICE=%q: want a non-negative integer", raw)
	}
	return n
}

func testVector(cols int) []float32 {
	v := make([]float32, cols)
	for i := range v {
		v[i] = float32(i%13-6) * 0.1
	}
	return v
}

// TestGPUMatVecMatchesCPU is the device path's contract: the kernel must return the bits the CPU
// row-dot path returns, for both formats and for shapes that do and do not fill a final block of
// threads (37 rows is two partial blocks of 256).
func TestGPUMatVecMatchesCPU(t *testing.T) {
	gpu := openTestGPU(t)
	run := kernel.NewRunner(4)
	for _, typ := range []gguf.QuantType{gguf.Q4_0, gguf.Q8_0} {
		for _, shape := range []struct{ rows, cols int }{{1, 256}, {37, 256}, {64, 896}, {1000, 896}} {
			t.Run(fmt.Sprintf("%s/%dx%d", typ, shape.rows, shape.cols), func(t *testing.T) {
				raw := rawFor(typ, shape.rows, shape.cols)
				m := newMatrix(t, shape.rows, shape.cols, typ, raw)
				if err := gpu.Upload([]*qmat.Matrix{m}); err != nil {
					t.Fatalf("upload: %v", err)
				}
				v := testVector(shape.cols)
				want := make([]float32, shape.rows)
				if err := m.MatVec(run, want, v, shape.rows, shape.cols); err != nil {
					t.Fatalf("CPU MatVec: %v", err)
				}
				got := make([]float32, shape.rows)
				handled, err := gpu.MatVec(m, got, v, shape.rows, shape.cols)
				if err != nil {
					t.Fatalf("GPU MatVec: %v", err)
				}
				if !handled {
					t.Fatal("GPU MatVec reported fallback for an uploaded matrix")
				}
				bitsEqual(t, "MatVec", want, got)
			})
		}
	}
}

// TestGPUMatVecManyMatchesCPU covers the fused q/k/v shape: one activation upload, one sync, and
// a product per target. The targets differ in rows and in format, which is the mixed case a
// checkpoint can actually produce.
func TestGPUMatVecManyMatchesCPU(t *testing.T) {
	gpu := openTestGPU(t)
	cols := 896
	mats := []*qmat.Matrix{
		newMatrix(t, 896, cols, gguf.Q4_0, q4_0Raw(896, cols, 1)),
		newMatrix(t, 128, cols, gguf.Q8_0, q8_0Raw(128, cols, 2)),
		newMatrix(t, 128, cols, gguf.Q4_0, q4_0Raw(128, cols, 3)),
	}
	if err := gpu.Upload(mats); err != nil {
		t.Fatalf("upload: %v", err)
	}
	v := testVector(cols)
	want := [][]float32{make([]float32, 896), make([]float32, 128), make([]float32, 128)}
	wantTargets := []qmat.MatVecTarget{
		{Dst: want[0], Matrix: mats[0]},
		{Dst: want[1], Matrix: mats[1]},
		{Dst: want[2], Matrix: mats[2]},
	}
	if err := qmat.MatVecMany(kernel.NewRunner(4), v, wantTargets); err != nil {
		t.Fatalf("CPU MatVecMany: %v", err)
	}
	got := [][]float32{make([]float32, 896), make([]float32, 128), make([]float32, 128)}
	gotTargets := []qmat.MatVecTarget{
		{Dst: got[0], Matrix: mats[0]},
		{Dst: got[1], Matrix: mats[1]},
		{Dst: got[2], Matrix: mats[2]},
	}
	handled, err := gpu.MatVecMany(v, gotTargets)
	if err != nil {
		t.Fatalf("GPU MatVecMany: %v", err)
	}
	if !handled {
		t.Fatal("GPU MatVecMany reported fallback for uploaded matrices")
	}
	for i := range want {
		bitsEqual(t, fmt.Sprintf("MatVecMany target %d", i), want[i], got[i])
	}
}

// TestGPUMatMulTransposedOneRow checks the shape the single-sequence decode uses for the output
// and attention-output projections, and that the two-row shape stays on the CPU: the batch path
// is deliberately outside this backend.
func TestGPUMatMulTransposedOneRow(t *testing.T) {
	gpu := openTestGPU(t)
	const rows, cols = 64, 896
	m := newMatrix(t, rows, cols, gguf.Q4_0, q4_0Raw(rows, cols, 7))
	if err := gpu.Upload([]*qmat.Matrix{m}); err != nil {
		t.Fatalf("upload: %v", err)
	}
	a := testVector(cols)
	want := make([]float32, rows)
	if err := m.MatMulTransposed(kernel.NewRunner(4), want, a, 1, rows, cols); err != nil {
		t.Fatalf("CPU MatMulTransposed: %v", err)
	}
	got := make([]float32, rows)
	handled, err := gpu.MatMulTransposed(m, got, a, 1, rows, cols)
	if err != nil {
		t.Fatalf("GPU MatMulTransposed: %v", err)
	}
	if !handled {
		t.Fatal("GPU MatMulTransposed reported fallback for rows=1")
	}
	bitsEqual(t, "MatMulTransposed rows=1", want, got)

	handled, err = gpu.MatMulTransposed(m, got, a, 2, rows, cols)
	if err != nil {
		t.Fatalf("GPU MatMulTransposed rows=2: %v", err)
	}
	if handled {
		t.Fatal("GPU MatMulTransposed claimed the rows=2 shape, which belongs to the CPU batch path")
	}
}

// TestGPULeavesUnsupportedMatricesOnCPU checks the fallback that keeps a mixed model working: a
// widened F32 matrix has no row-dot kernel, so it must not be uploaded and the call must report
// it did nothing.
func TestGPULeavesUnsupportedMatricesOnCPU(t *testing.T) {
	gpu := openTestGPU(t)
	const rows, cols = 8, 64
	raw := f32Raw(rows, cols, 11)
	m, err := qmat.New(rows, cols, gguf.F32, raw)
	if err != nil {
		t.Fatal(err)
	}
	if err := gpu.Upload([]*qmat.Matrix{m}); err != nil {
		t.Fatalf("upload: %v", err)
	}
	if got := gpu.Stats().Matrices; got != 0 {
		t.Fatalf("uploaded %d matrices, want 0 for an F32 matrix", got)
	}
	dst := make([]float32, rows)
	handled, err := gpu.MatVec(m, dst, testVector(cols), rows, cols)
	if err != nil {
		t.Fatalf("MatVec: %v", err)
	}
	if handled {
		t.Fatal("MatVec claimed an F32 matrix, which has no row-dot kernel")
	}
}

func TestGPUStatsAndLifecycle(t *testing.T) {
	gpu := openTestGPU(t)
	const rows, cols = 4864, 896
	m := newMatrix(t, rows, cols, gguf.Q4_0, q4_0Raw(rows, cols, 13))
	if err := gpu.Upload([]*qmat.Matrix{m}); err != nil {
		t.Fatalf("upload: %v", err)
	}
	before := gpu.Stats()
	if before.Matrices != 1 {
		t.Fatalf("Matrices = %d, want 1", before.Matrices)
	}
	if before.WeightBytes != int64(m.Bytes()) {
		t.Fatalf("WeightBytes = %d, want %d", before.WeightBytes, m.Bytes())
	}
	if before.Calls != 0 || before.Launches != 0 || before.Rows != 0 {
		t.Fatalf("fresh stats are not zero: %+v", before)
	}
	dst := make([]float32, rows)
	if _, err := gpu.MatVec(m, dst, testVector(cols), rows, cols); err != nil {
		t.Fatalf("MatVec: %v", err)
	}
	after := gpu.Stats()
	if after.Calls != 1 || after.Launches != 1 || after.Rows != rows {
		t.Fatalf("stats after one MatVec = %+v, want 1 call, 1 launch, %d rows", after, rows)
	}
	if !gpu.Active() {
		t.Fatal("Active is false with one matrix resident")
	}

	if err := gpu.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := gpu.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := gpu.MatVec(m, dst, testVector(cols), rows, cols); !errors.Is(err, qmat.ErrGPUClosed) {
		t.Fatalf("MatVec after Close = %v, want ErrGPUClosed", err)
	}
}

// TestGPUConcurrentCallers checks the worker model with several goroutines: the device is
// serialised by the worker, and every caller still gets the right bits.
func TestGPUConcurrentCallers(t *testing.T) {
	gpu := openTestGPU(t)
	const rows, cols = 96, 256
	m := newMatrix(t, rows, cols, gguf.Q8_0, q8_0Raw(rows, cols, 17))
	if err := gpu.Upload([]*qmat.Matrix{m}); err != nil {
		t.Fatalf("upload: %v", err)
	}
	v := testVector(cols)
	want := make([]float32, rows)
	if err := m.MatVec(kernel.NewRunner(1), want, v, rows, cols); err != nil {
		t.Fatalf("CPU MatVec: %v", err)
	}
	const callers = 8
	var wg sync.WaitGroup
	errs := make(chan error, callers)
	results := make([][]float32, callers)
	for i := range callers {
		results[i] = make([]float32, rows)
		wg.Go(func() {
			handled, err := gpu.MatVec(m, results[i], v, rows, cols)
			if err != nil {
				errs <- err
				return
			}
			if !handled {
				errs <- fmt.Errorf("caller %d: fallback for an uploaded matrix", i)
			}
		})
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
	for i := range results {
		bitsEqual(t, fmt.Sprintf("concurrent caller %d", i), want, results[i])
	}
}

func TestOpenGPUNegativeDevice(t *testing.T) {
	if _, err := qmat.OpenGPU(-1); err == nil {
		t.Fatal("OpenGPU(-1) succeeded")
	}
}

// rawFor builds the synthetic bytes for one supported format.
func rawFor(typ gguf.QuantType, rows, cols int) []byte {
	switch typ {
	case gguf.Q4_0:
		return q4_0Raw(rows, cols, 0x9E3779B9)
	case gguf.Q8_0:
		return q8_0Raw(rows, cols, 0x9E3779B9)
	default:
		panic("rawFor: unsupported type " + typ.String())
	}
}

func newMatrix(tb testing.TB, rows, cols int, typ gguf.QuantType, raw []byte) *qmat.Matrix {
	tb.Helper()
	m, err := qmat.New(rows, cols, typ, raw)
	if err != nil {
		tb.Fatalf("qmat.New(%dx%d %s): %v", rows, cols, typ, err)
	}
	return m
}

func bitsEqual(t *testing.T, what string, want, got []float32) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	for i := range want {
		if a, b := math.Float32bits(want[i]), math.Float32bits(got[i]); a != b {
			t.Fatalf("%s: value %d = %v (bits %#x), want %v (bits %#x)",
				what, i, got[i], b, want[i], a)
		}
	}
}

// BenchmarkGPUMatVec measures one dispatch per shape, with the matrix resident and the
// activation uploaded per call. It is the device half of the row-dot comparison: the CPU half is
// BenchmarkMatVecQ4_0 in this package, and the decode-level comparison is
// BenchmarkDecodeStepQuantized in internal/llama.
func BenchmarkGPUMatVec(b *testing.B) {
	gpu := openTestGPU(b)
	shapes := []struct {
		name       string
		rows, cols int
	}{
		{"qkv896x896", 896, 896},
		{"wo896x896", 896, 896},
		{"ffn4864x896", 4864, 896},
		{"down896x4864", 896, 4864},
		{"vocab151936x896", 151936, 896},
	}
	for _, s := range shapes {
		m := newMatrix(b, s.rows, s.cols, gguf.Q4_0, q4_0Raw(s.rows, s.cols, 0x9E3779B9))
		if err := gpu.Upload([]*qmat.Matrix{m}); err != nil {
			b.Fatalf("upload: %v", err)
		}
		v := testVector(s.cols)
		dst := make([]float32, s.rows)
		b.Run(s.name, func(b *testing.B) {
			b.SetBytes(int64(m.Bytes()))
			b.ResetTimer()
			for b.Loop() {
				handled, err := gpu.MatVec(m, dst, v, s.rows, s.cols)
				if err != nil || !handled {
					b.Fatalf("MatVec: handled=%v err=%v", handled, err)
				}
			}
		})
	}
}

// TestGPUMatVecManyRejectsNilFirstTarget covers the guard before accessing targets[0].Matrix.cols.
// The CPU fused path already validated it; the GPU and fast wrappers dereferenced first.
func TestGPUMatVecManyRejectsNilFirstTarget(t *testing.T) {
	gpu := openTestGPU(t)
	targets := []qmat.MatVecTarget{{Dst: make([]float32, 4), Matrix: nil}}
	if _, err := gpu.MatVecMany(make([]float32, 8), targets); err == nil || !strings.Contains(err.Error(), "target 0") {
		t.Fatalf("GPU MatVecMany error = %v, want target 0", err)
	}
	if _, err := gpu.FastMatVecMany(make([]float32, 8), targets); err == nil || !strings.Contains(err.Error(), "target 0") {
		t.Fatalf("FastMatVecMany error = %v, want target 0", err)
	}
}
