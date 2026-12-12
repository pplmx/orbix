package cublas_test

import (
	"math"
	"os"
	"strconv"
	"testing"

	"github.com/pplmx/orbix/internal/cublas"
	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/f16"
)

func openTestContext(tb testing.TB) *cuda.Context {
	tb.Helper()
	if !cuda.Available() {
		tb.Skip("no CUDA driver or device available")
	}
	raw := os.Getenv("ORBIX_CUDA_DEVICE")
	device := 0
	if raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n < 0 {
			tb.Fatalf("ORBIX_CUDA_DEVICE=%q: want a non-negative integer", raw)
		}
		device = n
	}
	ctx, err := cuda.Open(device)
	if err != nil {
		tb.Fatalf("cuda.Open(%d): %v", device, err)
	}
	tb.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			tb.Errorf("ctx.Close: %v", err)
		}
	})
	return ctx
}

func openTestHandle(tb testing.TB, ctx *cuda.Context) *cublas.Handle {
	tb.Helper()
	if !cublas.Available() {
		tb.Skip("libcublas.so.12 is not available")
	}
	h, err := cublas.Open()
	if err != nil {
		tb.Fatalf("cublas.Open: %v", err)
	}
	tb.Cleanup(func() {
		if err := h.Close(); err != nil {
			tb.Errorf("handle.Close: %v", err)
		}
	})
	return h
}

// testMatrix builds a deterministic row-major matrix and the vector that multiplies it. The
// values are small and varied in sign, so an operation/order mistake moves the result rather
// than staying inside a tolerance.
func testMatrix(rows, cols int) ([]float32, []float32) {
	w := make([]float32, rows*cols)
	for i := range w {
		w[i] = float32((i*17)%101-50) / 97
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32((i*13)%47-23) / 31
	}
	return w, x
}

func cpuDot(w []float32, x []float32, rows, cols int) []float32 {
	out := make([]float32, rows)
	for r := range rows {
		var sum float32
		for c := range cols {
			sum += w[r*cols+c] * x[c]
		}
		out[r] = sum
	}
	return out
}

func toHalf(v []float32) []uint16 {
	h := make([]uint16, len(v))
	for i, f := range v {
		h[i] = f16.FromFloat32(f)
	}
	return h
}

func float32Bytes(v []float32) []byte {
	b := make([]byte, len(v)*4)
	for i, f := range v {
		u := math.Float32bits(f)
		b[i*4] = byte(u)
		b[i*4+1] = byte(u >> 8)
		b[i*4+2] = byte(u >> 16)
		b[i*4+3] = byte(u >> 24)
	}
	return b
}

func halfBytes(h []uint16) []byte {
	b := make([]byte, len(h)*2)
	for i, v := range h {
		b[i*2] = byte(v)
		b[i*2+1] = byte(v >> 8)
	}
	return b
}

func bytesFloat32(b []byte) []float32 {
	v := make([]float32, len(b)/4)
	for i := range v {
		u := uint32(b[i*4]) | uint32(b[i*4+1])<<8 | uint32(b[i*4+2])<<16 | uint32(b[i*4+3])<<24
		v[i] = math.Float32frombits(u)
	}
	return v
}

// TestGemvRowMajorF16 is the cuBLAS binding's arithmetic check: a row-major W times x through
// the column-major transpose trick, compared with a straightforward CPU sum. A wrong lda or a
// missing transpose produces a different matrix, not a small difference.
func TestGemvRowMajorF16(t *testing.T) {
	ctx := openTestContext(t)
	h := openTestHandle(t, ctx)
	const rows, cols = 37, 64
	w, x := testMatrix(rows, cols)
	wHalf := toHalf(w)
	xHalf := toHalf(x)
	wBuf, err := ctx.Upload(halfBytes(wHalf))
	if err != nil {
		t.Fatalf("upload W: %v", err)
	}
	t.Cleanup(func() { free(t, ctx, wBuf) })
	xBuf, err := ctx.Upload(halfBytes(xHalf))
	if err != nil {
		t.Fatalf("upload x: %v", err)
	}
	t.Cleanup(func() { free(t, ctx, xBuf) })
	yBuf, err := ctx.Alloc(rows * 4)
	if err != nil {
		t.Fatalf("alloc y: %v", err)
	}
	t.Cleanup(func() { free(t, ctx, yBuf) })

	if err := h.GemvRowMajor(uintptr(wBuf.Ptr()), uintptr(xBuf.Ptr()), uintptr(yBuf.Ptr()),
		rows, cols, cublas.DataF16); err != nil {
		t.Fatalf("GemvRowMajor: %v", err)
	}
	if err := ctx.Sync(); err != nil {
		t.Fatalf("sync: %v", err)
	}
	rawY := make([]byte, rows*4)
	if err := ctx.CopyFrom(yBuf, rawY); err != nil {
		t.Fatalf("download: %v", err)
	}
	got := bytesFloat32(rawY)
	// Compare against the FP16-rounded inputs so the only difference is cuBLAS's accumulation
	// order, not the conversion.
	wFromHalf := make([]float32, len(wHalf))
	for i, v := range wHalf {
		wFromHalf[i] = f16.ToFloat32(v)
	}
	xFromHalf := make([]float32, len(xHalf))
	for i, v := range xHalf {
		xFromHalf[i] = f16.ToFloat32(v)
	}
	want := cpuDot(wFromHalf, xFromHalf, rows, cols)
	checkTolerance(t, "FP16 GEMV", want, got, 2e-3)
}

// TestGemvRowMajorF32 checks the FP32 operand path. cuBLAS defaults to TF32 on Ampere for FP32
// inputs, so the comparison is a tolerance rather than exact bits.
func TestGemvRowMajorF32(t *testing.T) {
	ctx := openTestContext(t)
	h := openTestHandle(t, ctx)
	const rows, cols = 37, 64
	w, x := testMatrix(rows, cols)
	wBuf, err := ctx.Upload(float32Bytes(w))
	if err != nil {
		t.Fatalf("upload W: %v", err)
	}
	t.Cleanup(func() { free(t, ctx, wBuf) })
	xBuf, err := ctx.Upload(float32Bytes(x))
	if err != nil {
		t.Fatalf("upload x: %v", err)
	}
	t.Cleanup(func() { free(t, ctx, xBuf) })
	yBuf, err := ctx.Alloc(rows * 4)
	if err != nil {
		t.Fatalf("alloc y: %v", err)
	}
	t.Cleanup(func() { free(t, ctx, yBuf) })

	if err := h.GemvRowMajor(uintptr(wBuf.Ptr()), uintptr(xBuf.Ptr()), uintptr(yBuf.Ptr()),
		rows, cols, cublas.DataF32); err != nil {
		t.Fatalf("GemvRowMajor: %v", err)
	}
	if err := ctx.Sync(); err != nil {
		t.Fatalf("sync: %v", err)
	}
	rawY := make([]byte, rows*4)
	if err := ctx.CopyFrom(yBuf, rawY); err != nil {
		t.Fatalf("download: %v", err)
	}
	got := bytesFloat32(rawY)
	want := cpuDot(w, x, rows, cols)
	checkTolerance(t, "FP32 GEMV", want, got, 5e-3)
}

func checkTolerance(t *testing.T, what string, want, got []float32, rel float64) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	for i := range want {
		scale := math.Abs(float64(want[i]))
		if scale < 1 {
			scale = 1
		}
		if diff := math.Abs(float64(got[i] - want[i])); diff > rel*scale {
			t.Fatalf("%s: value %d = %v, want %v (diff %g > %g)", what, i, got[i], want[i], diff, rel*scale)
		}
	}
}

func free(t *testing.T, ctx *cuda.Context, b cuda.Buffer) {
	t.Helper()
	if err := ctx.Free(b); err != nil {
		t.Errorf("free: %v", err)
	}
}

// TestSgemvRowMajor checks the dedicated SGEMMV binding against the same CPU sum. It is used by
// the fast path when its per-call cost beats the generic GemmEx path.
func TestSgemvRowMajor(t *testing.T) {
	ctx := openTestContext(t)
	h := openTestHandle(t, ctx)
	const rows, cols = 37, 64
	w, x := testMatrix(rows, cols)
	wBuf, err := ctx.Upload(float32Bytes(w))
	if err != nil {
		t.Fatalf("upload W: %v", err)
	}
	t.Cleanup(func() { free(t, ctx, wBuf) })
	xBuf, err := ctx.Upload(float32Bytes(x))
	if err != nil {
		t.Fatalf("upload x: %v", err)
	}
	t.Cleanup(func() { free(t, ctx, xBuf) })
	yBuf, err := ctx.Alloc(rows * 4)
	if err != nil {
		t.Fatalf("alloc y: %v", err)
	}
	t.Cleanup(func() { free(t, ctx, yBuf) })
	if err := h.SgemvRowMajor(uintptr(wBuf.Ptr()), uintptr(xBuf.Ptr()), uintptr(yBuf.Ptr()),
		rows, cols); err != nil {
		t.Fatalf("SgemvRowMajor: %v", err)
	}
	if err := ctx.Sync(); err != nil {
		t.Fatalf("sync: %v", err)
	}
	rawY := make([]byte, rows*4)
	if err := ctx.CopyFrom(yBuf, rawY); err != nil {
		t.Fatalf("download: %v", err)
	}
	checkTolerance(t, "SGEMMV", cpuDot(w, x, rows, cols), bytesFloat32(rawY), 5e-3)
}
