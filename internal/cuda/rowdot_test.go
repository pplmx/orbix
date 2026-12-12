package cuda_test

import (
	"fmt"
	"math"
	"testing"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/quant"
)

// TestRowDotMatchesCPU is the whole contract of the embedded kernels: the GPU result must be
// bit-identical to quant.BlockCodec.DotRow, not close.
//
// The shapes cover both ends of what a model uses. One row catches a thread that reads the
// wrong stride; two rows catch a row block offset that only aligns at even counts; 64 rows
// exercise more than one 64-thread group in the launch grid. The two column counts separate a
// kernel that rounded the block count from one that uses it: 256 is 8 blocks, 896 is 28, and
// 896 is also not a power of two.
//
// The CPU side is the reference implementation, not a duplicate: quant.DotRow is what the
// fused loader in internal/qmat already computes, so an error here is an error against the
// numbers the engine ships today.
func TestRowDotMatchesCPU(t *testing.T) {
	for _, typ := range []gguf.QuantType{gguf.Q4_0, gguf.Q8_0} {
		t.Run(typ.String(), func(t *testing.T) {
			// The context is opened inside the subtest on purpose: t.Run runs the function on
			// a new goroutine, and a Context only works on the goroutine that opened it. A
			// context opened in the parent test failed every cuMemAlloc here with
			// CUDA_ERROR_INVALID_CONTEXT until this moved.
			ctx := openTestContext(t)
			kernel := rowDotKernels(t, ctx)[typ]
			codec, ok := quant.BlockCodecFor(typ)
			if !ok || codec.DotRow == nil {
				t.Fatalf("quant.BlockCodecFor(%s) has no DotRow", typ)
			}
			for _, shape := range []struct {
				rows, cols int
			}{{1, 256}, {2, 256}, {64, 256}, {1, 896}, {2, 896}, {64, 896}} {
				name := shapeName(shape.rows, shape.cols)
				t.Logf("%s: %d rows x %d columns", name, shape.rows, shape.cols)
				raw := encodeRows(typ, shape.rows, shape.cols)
				v := testVector(shape.cols)
				rowBytes := rowBytesFor(typ, shape.cols)

				want := make([]float32, shape.rows)
				for r := range want {
					want[r] = codec.DotRow(raw[r*rowBytes:(r+1)*rowBytes], v)
				}

				got := launchRowDot(t, ctx, kernel, raw, v, shape.rows, shape.cols)
				for r := range want {
					if gotBits, wantBits := math.Float32bits(got[r]), math.Float32bits(want[r]); gotBits != wantBits {
						t.Fatalf("%s row %d: GPU %v (bits %#08x) != CPU %v (bits %#08x)",
							name, r, got[r], gotBits, want[r], wantBits)
					}
				}
			}
		})
	}
}

// launchRowDot allocates device buffers, runs one row-dot kernel over the whole matrix and
// returns the downloaded output. It is the setup the benchmark reuses; tests call it once per
// shape, so it is not optimised for repeated calls.
func launchRowDot(t *testing.T, ctx *cuda.Context, kernel *cuda.Kernel, raw []byte, v []float32, rows, cols int) []float32 {
	t.Helper()
	rowsBuf, err := ctx.Upload(raw)
	if err != nil {
		t.Fatalf("upload rows: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, rowsBuf) })

	vBytes := float32sToBytes(v)
	vBuf, err := ctx.Upload(vBytes)
	if err != nil {
		t.Fatalf("upload vector: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, vBuf) })

	out, err := ctx.Alloc(rows * 4)
	if err != nil {
		t.Fatalf("alloc output: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, out) })

	nrows, ncols := int32(rows), int32(cols)
	rowsPtr, vPtr, outPtr := rowsBuf.Ptr(), vBuf.Ptr(), out.Ptr()
	args := []unsafe.Pointer{
		unsafe.Pointer(&rowsPtr),
		unsafe.Pointer(&vPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&nrows),
		unsafe.Pointer(&ncols),
	}
	grid := cuda.Dim3{X: uint32((rows + 255) / 256), Y: 1, Z: 1}
	block := cuda.Dim3{X: 256, Y: 1, Z: 1}
	if err := kernel.Launch(grid, block, args); err != nil {
		t.Fatalf("launch: %v", err)
	}
	if err := ctx.Sync(); err != nil {
		t.Fatalf("sync: %v", err)
	}
	dst := make([]float32, rows)
	if err := ctx.CopyFrom(out, float32sToBytes(dst)); err != nil {
		t.Fatalf("download output: %v", err)
	}
	return dst
}

func freeBuffer(tb testing.TB, ctx *cuda.Context, buf cuda.Buffer) {
	tb.Helper()
	if err := ctx.Free(buf); err != nil {
		tb.Errorf("free: %v", err)
	}
}

func float32sToBytes(v []float32) []byte {
	if len(v) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4)
}

func shapeName(rows, cols int) string {
	return fmt.Sprintf("%dx%d", rows, cols)
}
