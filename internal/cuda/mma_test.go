package cuda_test

import (
	_ "embed"
	"encoding/binary"
	"math"
	"testing"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
)

//go:embed kernels/mma.ptx
var int4MMAPTX []byte

// TestInt4MMATile checks the single-warp int4 tensor-core kernel against a CPU float32 reference:
// 16-row tiles (grid), a K loop with one mma per 64-wide tile, packed 4-bit A and a per-row
// per-tile FP32 scale. The reference dequantizes the same q*scale values, so the tolerance covers
// only the different FP32 sum order; a wrong fragment, nibble order or scale index fails.
func TestInt4MMATile(t *testing.T) {
	ctx := openTestContext(t)
	module, err := ctx.LoadPTX(int4MMAPTX)
	if err != nil {
		t.Fatalf("LoadPTX(mma.ptx): %v", err)
	}
	t.Cleanup(func() { _ = module.Close() })
	kernel, err := module.Kernel("orbix_int4_mma_tile")
	if err != nil {
		t.Fatalf("Kernel(orbix_int4_mma_tile): %v", err)
	}

	const rows, cols, n = 64, 128, 8
	tiles := cols / 64
	q := make([]int8, rows*cols)
	for i := range q {
		q[i] = int8((i*37)%16 - 8)
	}
	aPacked := make([]byte, rows*(cols/2))
	for r := range rows {
		for c := range cols {
			nib := byte(q[r*cols+c]) & 0x0f
			room := r*(cols/2) + c/2
			if c&1 == 0 {
				aPacked[room] |= nib
			} else {
				aPacked[room] |= nib << 4
			}
		}
	}
	scales := make([]float32, rows*tiles)
	for r := range rows {
		for tile := range tiles {
			scales[r*tiles+tile] = 0.25 + 0.01*float32((r+tile)%7)
		}
	}
	b := make([]int8, cols*n)
	for i := range b {
		b[i] = int8((i*53)%16 - 8)
	}
	want := make([]float32, rows*n)
	for r := range rows {
		for c := range n {
			var sum float32
			for k := range cols {
				sum += float32(q[r*cols+k]) * scales[r*tiles+k/64] * float32(b[k*n+c])
			}
			want[r*n+c] = sum
		}
	}

	aBuf, err := ctx.Upload(aPacked)
	if err != nil {
		t.Fatalf("upload A: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, aBuf) })
	bBuf, err := ctx.Upload(signedBytes(b))
	if err != nil {
		t.Fatalf("upload B: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, bBuf) })
	scaleBuf, err := ctx.Upload(f32Bytes(scales))
	if err != nil {
		t.Fatalf("upload scales: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, scaleBuf) })
	dBuf, err := ctx.Alloc(rows * n * 4)
	if err != nil {
		t.Fatalf("alloc D: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, dBuf) })

	aPtr, bPtr, sPtr, dPtr := aBuf.Ptr(), bBuf.Ptr(), scaleBuf.Ptr(), dBuf.Ptr()
	kcols, nrows := int32(cols), int32(rows)
	if err := kernel.Launch(cuda.Dim3{X: uint32(rows / 16), Y: 1, Z: 1}, cuda.Dim3{X: 32, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&aPtr), unsafe.Pointer(&bPtr), unsafe.Pointer(&sPtr),
			unsafe.Pointer(&dPtr), unsafe.Pointer(&kcols), unsafe.Pointer(&nrows)}); err != nil {
		t.Fatalf("launch: %v", err)
	}
	if err := ctx.Sync(); err != nil {
		t.Fatalf("sync: %v", err)
	}
	raw := make([]byte, rows*n*4)
	if err := ctx.CopyFrom(dBuf, raw); err != nil {
		t.Fatalf("copy D: %v", err)
	}
	for i, w := range want {
		got := math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		tol := 1e-4 * max(1, float32(math.Abs(float64(w))))
		if diff := float32(math.Abs(float64(got - w))); diff > tol {
			t.Fatalf("D[%d,%d] = %v, want %v (diff %v > %v)", i/n, i%n, got, w, diff, tol)
		}
	}
}

func signedBytes(v []int8) []byte {
	out := make([]byte, len(v))
	for i, x := range v {
		out[i] = byte(x)
	}
	return out
}

func f32Bytes(v []float32) []byte {
	out := make([]byte, len(v)*4)
	for i, x := range v {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(x))
	}
	return out
}
