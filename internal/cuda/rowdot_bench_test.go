package cuda_test

import (
	"math"
	"testing"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/quant"
)

// qwenShapes are the three Q4_0 projections of Qwen2.5-7B: the vocabulary projection, the
// gated feed-forward's two up projections and its down projection. They differ in which
// dimension is large, and a row-dot kernel's break-even depends on that: the lm_head produces
// many rows from a short row, while the down projection produces few rows from a long one.
var qwenShapes = []struct {
	name       string
	rows, cols int
}{
	{"lm_head/151936x896", 151936, 896},
	{"gate_up/4864x896", 4864, 896},
	{"down/896x4864", 896, 4864},
}

// benchSink keeps a benchmark's result observable, so the calls are not eliminated.
var benchSink float32

// BenchmarkRowDotQ4_0 compares the embedded kernel with quant.BlockCodec.DotRow on the shapes a
// Qwen2.5-7B Q4_0 checkpoint uses.
//
// There are two GPU variants because they answer different questions:
//
//   - GPU: the encoded matrix is already in device memory, so one iteration is launch, sync and
//     the output copy back. This is what a forward pass would pay per matrix if weights were
//     uploaded once at load time.
//   - GPU+Upload: the encoded matrix is copied from host memory on every iteration. That is the
//     cost of a path that keeps weights on the host, and it isolates the copy from the kernel.
//
// Reading only the resident number would flatter the GPU; reading only the upload number would
// charge the kernel for a design nobody would build. The CPU side is measured once per shape
// because it has no variant.
//
// Run as:
//
//	ORBIX_CUDA_DEVICE=1 go test -run '^$' -bench '^BenchmarkRowDotQ4_0$' \
//	    -benchtime=2s -count=3 ./internal/cuda/
func BenchmarkRowDotQ4_0(b *testing.B) {
	codec, ok := quant.BlockCodecFor(gguf.Q4_0)
	if !ok || codec.DotRow == nil {
		b.Fatal("quant.BlockCodecFor(Q4_0) has no DotRow")
	}
	for _, shape := range qwenShapes {
		raw := encodeRows(gguf.Q4_0, shape.rows, shape.cols)
		v := testVector(shape.cols)
		rowBytes := rowBytesFor(gguf.Q4_0, shape.cols)
		cpuOut := make([]float32, shape.rows)

		b.Run(shape.name+"/CPU", func(b *testing.B) {
			b.SetBytes(int64(len(raw)))
			for b.Loop() {
				for r := range shape.rows {
					cpuOut[r] = codec.DotRow(raw[r*rowBytes:(r+1)*rowBytes], v)
				}
			}
			benchSink += cpuOut[0]
		})
		for _, variant := range []struct {
			name   string
			upload bool
		}{
			{"GPU", false},
			{"GPU+Upload", true},
		} {
			b.Run(shape.name+"/"+variant.name, func(b *testing.B) {
				benchRowDotGPU(b, codec, shape.rows, shape.cols, raw, v, variant.upload)
			})
		}
	}
}

// benchRowDotGPU runs the resident or the upload variant. Setup, including the one-time upload
// and a correctness spot check against the CPU, is excluded from the timer.
func benchRowDotGPU(b *testing.B, codec quant.BlockCodec, rows, cols int, raw []byte, v []float32, uploadEachCall bool) {
	b.Helper()
	ctx := openTestContext(b)
	kernel := rowDotKernels(b, ctx)[gguf.Q4_0]

	rowsBuf, err := ctx.Upload(raw)
	if err != nil {
		b.Fatalf("upload rows: %v", err)
	}
	b.Cleanup(func() { freeBuffer(b, ctx, rowsBuf) })
	vBuf, err := ctx.Upload(float32sToBytes(v))
	if err != nil {
		b.Fatalf("upload vector: %v", err)
	}
	b.Cleanup(func() { freeBuffer(b, ctx, vBuf) })
	out, err := ctx.Alloc(rows * 4)
	if err != nil {
		b.Fatalf("alloc output: %v", err)
	}
	b.Cleanup(func() { freeBuffer(b, ctx, out) })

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
	dst := make([]float32, rows)

	run := func() {
		if uploadEachCall {
			if err := ctx.CopyTo(rowsBuf, raw); err != nil {
				b.Fatalf("upload rows: %v", err)
			}
		}
		if err := kernel.Launch(grid, block, args); err != nil {
			b.Fatalf("launch: %v", err)
		}
		if err := ctx.Sync(); err != nil {
			b.Fatalf("sync: %v", err)
		}
		if err := ctx.CopyFrom(out, float32sToBytes(dst)); err != nil {
			b.Fatalf("download output: %v", err)
		}
	}

	// One untimed run proves the buffers, strides and arguments in this harness are the same
	// ones the test compares bit for bit; the first rows are enough, since a wrong stride or a
	// swapped dimension moves every row.
	run()
	rowBytes := rowBytesFor(gguf.Q4_0, cols)
	for r := range min(8, rows) {
		want := codec.DotRow(raw[r*rowBytes:(r+1)*rowBytes], v)
		gotBits, wantBits := math.Float32bits(dst[r]), math.Float32bits(want)
		if gotBits != wantBits {
			b.Fatalf("row %d: GPU %v (bits %#08x) != CPU %v (bits %#08x); the benchmark harness is wrong, not the kernel",
				r, dst[r], gotBits, want, wantBits)
		}
	}
	benchSink += dst[0]

	b.SetBytes(int64(len(raw)))
	b.ResetTimer()
	for b.Loop() {
		run()
	}
}
