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
	aPacked := packInt4(q, rows, cols)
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

func packInt4(q []int8, rows, cols int) []byte {
	out := make([]byte, rows*(cols/2))
	for r := range rows {
		for c := range cols {
			nib := byte(q[r*cols+c]) & 0x0f
			room := r*(cols/2) + c/2
			if c&1 == 0 {
				out[room] |= nib
			} else {
				out[room] |= nib << 4
			}
		}
	}
	return out
}

// TestInt4MMATileSplitK checks the split-K variant: two blocks each own half the K tiles and the
// partials are accumulated with FP32 atomics into a zeroed D. The tolerance covers exactly that
// order difference.
func TestInt4MMATileSplitK(t *testing.T) {
	ctx := openTestContext(t)
	module, err := ctx.LoadPTX(int4MMAPTX)
	if err != nil {
		t.Fatalf("LoadPTX(mma.ptx): %v", err)
	}
	t.Cleanup(func() { _ = module.Close() })
	kernel, err := module.Kernel("orbix_int4_mma_tile_splitk")
	if err != nil {
		t.Fatalf("Kernel(orbix_int4_mma_tile_splitk): %v", err)
	}

	const rows, cols, n, ksplit = 32, 128, 8, 2
	tiles := cols / 64
	q := make([]int8, rows*cols)
	for i := range q {
		q[i] = int8((i*37)%16 - 8)
	}
	aPacked := packInt4(q, rows, cols)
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
	sBuf, err := ctx.Upload(f32Bytes(scales))
	if err != nil {
		t.Fatalf("upload scales: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, sBuf) })
	dBuf, err := ctx.Alloc(rows * n * 4)
	if err != nil {
		t.Fatalf("alloc D: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, dBuf) })
	if err := ctx.CopyTo(dBuf, make([]byte, rows*n*4)); err != nil {
		t.Fatalf("zero D: %v", err)
	}
	aPtr, bPtr, sPtr, dPtr := aBuf.Ptr(), bBuf.Ptr(), sBuf.Ptr(), dBuf.Ptr()
	kcols, nrows, ksplitArg := int32(cols), int32(rows), int32(ksplit)
	if err := kernel.Launch(cuda.Dim3{X: uint32(rows / 16), Y: uint32(ksplit), Z: 1}, cuda.Dim3{X: 32, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&aPtr), unsafe.Pointer(&bPtr), unsafe.Pointer(&sPtr),
			unsafe.Pointer(&dPtr), unsafe.Pointer(&kcols), unsafe.Pointer(&nrows),
			unsafe.Pointer(&ksplitArg)}); err != nil {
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

// BenchmarkInt4MMATileShapes prices the current probe on the Qwen projections: one warp per
// 16-row tile, one mma per 64-wide K tile, a per-tile FP32 scale, and a synchronization per call.
// It is a baseline for tuning, not a comparison with cuBLAS; the tile has no warp/K split yet.
func BenchmarkInt4MMATileShapes(b *testing.B) {
	for _, shape := range []struct {
		name       string
		rows, cols int
		ksplit     int
	}{
		{"lm_head", 151936, 896, 1},
		{"ffn", 4864, 896, 1},
		{"down", 896, 4864, 1},
		{"hidden", 896, 896, 1},
		{"down/split2", 896, 4864, 2},
		{"down/split4", 896, 4864, 4},
	} {
		b.Run(shape.name, func(b *testing.B) {
			ctx := openTestContext(b)
			module, err := ctx.LoadPTX(int4MMAPTX)
			if err != nil {
				b.Fatalf("LoadPTX(mma.ptx): %v", err)
			}
			b.Cleanup(func() { _ = module.Close() })
			name := "orbix_int4_mma_tile"
			if shape.ksplit > 1 {
				name = "orbix_int4_mma_tile_splitk"
			}
			kernel, err := module.Kernel(name)
			if err != nil {
				b.Fatalf("Kernel(%s): %v", name, err)
			}
			const n = 8
			q := make([]int8, shape.rows*shape.cols)
			for i := range q {
				q[i] = int8((i*37)%16 - 8)
			}
			packed := packInt4(q, shape.rows, shape.cols)
			scales := make([]float32, shape.rows*(shape.cols/64))
			for i := range scales {
				scales[i] = 0.25 + 0.01*float32(i%7)
			}
			act := make([]int8, shape.cols*n)
			for i := range act {
				act[i] = int8((i*53)%16 - 8)
			}
			aBuf, err := ctx.Upload(packed)
			if err != nil {
				b.Fatalf("upload A: %v", err)
			}
			b.Cleanup(func() { freeBuffer(b, ctx, aBuf) })
			sBuf, err := ctx.Upload(f32Bytes(scales))
			if err != nil {
				b.Fatalf("upload scales: %v", err)
			}
			b.Cleanup(func() { freeBuffer(b, ctx, sBuf) })
			bBuf, err := ctx.Upload(signedBytes(act))
			if err != nil {
				b.Fatalf("upload B: %v", err)
			}
			b.Cleanup(func() { freeBuffer(b, ctx, bBuf) })
			dBuf, err := ctx.Alloc(shape.rows * n * 4)
			if err != nil {
				b.Fatalf("alloc D: %v", err)
			}
			b.Cleanup(func() { freeBuffer(b, ctx, dBuf) })
			aPtr, bPtr, sPtr, dPtr := aBuf.Ptr(), bBuf.Ptr(), sBuf.Ptr(), dBuf.Ptr()
			kcols, nrows, ksplit := int32(shape.cols), int32(shape.rows), int32(shape.ksplit)
			zeros := make([]byte, shape.rows*n*4)
			b.SetBytes(int64(len(packed)))
			b.ResetTimer()
			for b.Loop() {
				if shape.ksplit > 1 {
					if err := ctx.CopyTo(dBuf, zeros); err != nil {
						b.Fatalf("zero D: %v", err)
					}
				}
				if err := kernel.Launch(cuda.Dim3{X: uint32(shape.rows / 16), Y: uint32(shape.ksplit), Z: 1},
					cuda.Dim3{X: 32, Y: 1, Z: 1},
					[]unsafe.Pointer{unsafe.Pointer(&aPtr), unsafe.Pointer(&bPtr), unsafe.Pointer(&sPtr),
						unsafe.Pointer(&dPtr), unsafe.Pointer(&kcols), unsafe.Pointer(&nrows),
						unsafe.Pointer(&ksplit)}); err != nil {
					b.Fatalf("launch: %v", err)
				}
				if err := ctx.Sync(); err != nil {
					b.Fatalf("sync: %v", err)
				}
			}
		})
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

// TestInt4MMATileN checks the 64-column N-tile kernel: one A fragment load drives eight 8-column
// mma tiles, which is the prefill-side shape.
func TestInt4MMATileN(t *testing.T) {
	ctx := openTestContext(t)
	module, err := ctx.LoadPTX(int4MMAPTX)
	if err != nil {
		t.Fatalf("LoadPTX(mma.ptx): %v", err)
	}
	t.Cleanup(func() { _ = module.Close() })
	kernel, err := module.Kernel("orbix_int4_mma_tile_n")
	if err != nil {
		t.Fatalf("Kernel(orbix_int4_mma_tile_n): %v", err)
	}

	const rows, cols, n = 16, 128, 64
	tiles := cols / 64
	q := make([]int8, rows*cols)
	for i := range q {
		q[i] = int8((i*37)%16 - 8)
	}
	aPacked := packInt4(q, rows, cols)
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
	sBuf, err := ctx.Upload(f32Bytes(scales))
	if err != nil {
		t.Fatalf("upload scales: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, sBuf) })
	dBuf, err := ctx.Alloc(rows * n * 4)
	if err != nil {
		t.Fatalf("alloc D: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, dBuf) })
	aPtr, bPtr, sPtr, dPtr := aBuf.Ptr(), bBuf.Ptr(), sBuf.Ptr(), dBuf.Ptr()
	kcols, ncols, nrows := int32(cols), int32(n), int32(rows)
	if err := kernel.Launch(cuda.Dim3{X: uint32((rows + 15) / 16), Y: 1, Z: 1}, cuda.Dim3{X: 32, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&aPtr), unsafe.Pointer(&bPtr), unsafe.Pointer(&sPtr),
			unsafe.Pointer(&dPtr), unsafe.Pointer(&kcols), unsafe.Pointer(&ncols),
			unsafe.Pointer(&nrows)}); err != nil {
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

// BenchmarkInt4MMATileN prices the 64-column N-tile kernel on the prefill-side shapes.
func BenchmarkInt4MMATileN(b *testing.B) {
	for _, shape := range []struct {
		name       string
		rows, cols int
	}{
		{"ffn", 4864, 896},
		{"down", 896, 4864},
	} {
		b.Run(shape.name, func(b *testing.B) {
			ctx := openTestContext(b)
			module, err := ctx.LoadPTX(int4MMAPTX)
			if err != nil {
				b.Fatalf("LoadPTX(mma.ptx): %v", err)
			}
			b.Cleanup(func() { _ = module.Close() })
			kernel, err := module.Kernel("orbix_int4_mma_tile_n")
			if err != nil {
				b.Fatalf("Kernel(orbix_int4_mma_tile_n): %v", err)
			}
			const n = 64
			q := make([]int8, shape.rows*shape.cols)
			for i := range q {
				q[i] = int8((i*37)%16 - 8)
			}
			packed := packInt4(q, shape.rows, shape.cols)
			scales := make([]float32, shape.rows*(shape.cols/64))
			for i := range scales {
				scales[i] = 0.25 + 0.01*float32(i%7)
			}
			act := make([]int8, shape.cols*n)
			for i := range act {
				act[i] = int8((i*53)%16 - 8)
			}
			aBuf, err := ctx.Upload(packed)
			if err != nil {
				b.Fatalf("upload A: %v", err)
			}
			b.Cleanup(func() { freeBuffer(b, ctx, aBuf) })
			sBuf, err := ctx.Upload(f32Bytes(scales))
			if err != nil {
				b.Fatalf("upload scales: %v", err)
			}
			b.Cleanup(func() { freeBuffer(b, ctx, sBuf) })
			bBuf, err := ctx.Upload(signedBytes(act))
			if err != nil {
				b.Fatalf("upload B: %v", err)
			}
			b.Cleanup(func() { freeBuffer(b, ctx, bBuf) })
			dBuf, err := ctx.Alloc(shape.rows * n * 4)
			if err != nil {
				b.Fatalf("alloc D: %v", err)
			}
			b.Cleanup(func() { freeBuffer(b, ctx, dBuf) })
			aPtr, bPtr, sPtr, dPtr := aBuf.Ptr(), bBuf.Ptr(), sBuf.Ptr(), dBuf.Ptr()
			kcols, ncols, nrows := int32(shape.cols), int32(n), int32(shape.rows)
			b.SetBytes(int64(len(packed)))
			b.ResetTimer()
			for b.Loop() {
				if err := kernel.Launch(cuda.Dim3{X: uint32((shape.rows + 15) / 16), Y: 1, Z: 1},
					cuda.Dim3{X: 32, Y: 1, Z: 1},
					[]unsafe.Pointer{unsafe.Pointer(&aPtr), unsafe.Pointer(&bPtr), unsafe.Pointer(&sPtr),
						unsafe.Pointer(&dPtr), unsafe.Pointer(&kcols), unsafe.Pointer(&ncols),
						unsafe.Pointer(&nrows)}); err != nil {
					b.Fatalf("launch: %v", err)
				}
				if err := ctx.Sync(); err != nil {
					b.Fatalf("sync: %v", err)
				}
			}
		})
	}
}
