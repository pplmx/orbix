package cuda_test

import (
	"math"
	"testing"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/quant"
)

// graphChain is the number of kernels captured in the prototype. It is small enough that a
// failure names one replay, and large enough that a capture that silently kept only the first
// launch cannot produce the right answer for every output.
const graphChain = 4

// TestGraphReplaysRowDotChain is the CUDA graph prototype's correctness check: capture a chain
// of row-dot kernels on a non-default stream, instantiate the graph, launch it, and require the
// same bits the CPU row dot produces. It also launches the instantiated graph a second time,
// which is the property a per-token replay depends on.
func TestGraphReplaysRowDotChain(t *testing.T) {
	ctx := openTestContext(t)
	kernel := rowDotKernels(t, ctx)[gguf.Q4_0]

	const rows, cols = 64, 256
	raw := encodeRows(gguf.Q4_0, rows, cols)
	v := testVector(cols)
	rowsBuf, err := ctx.Upload(raw)
	if err != nil {
		t.Fatalf("upload rows: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, rowsBuf) })
	vBuf, err := ctx.Upload(float32sToBytes(v))
	if err != nil {
		t.Fatalf("upload vector: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, vBuf) })

	outs := make([]cuda.Buffer, graphChain)
	for i := range outs {
		outs[i], err = ctx.Alloc(rows * 4)
		if err != nil {
			t.Fatalf("alloc output %d: %v", i, err)
		}
		t.Cleanup(func() { freeBuffer(t, ctx, outs[i]) })
	}

	stream, err := ctx.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Errorf("stream.Close: %v", err)
		}
	})

	nrows, ncols := int32(rows), int32(cols)
	argsFor := func(out cuda.Buffer) []unsafe.Pointer {
		rowsPtr, vPtr, outPtr := rowsBuf.Ptr(), vBuf.Ptr(), out.Ptr()
		return []unsafe.Pointer{
			unsafe.Pointer(&rowsPtr),
			unsafe.Pointer(&vPtr),
			unsafe.Pointer(&outPtr),
			unsafe.Pointer(&nrows),
			unsafe.Pointer(&ncols),
		}
	}
	grid := cuda.Dim3{X: uint32((rows + 255) / 256), Y: 1, Z: 1}
	block := cuda.Dim3{X: 256, Y: 1, Z: 1}

	if err := stream.BeginCapture(); err != nil {
		t.Fatalf("BeginCapture: %v", err)
	}
	for _, out := range outs {
		if err := kernel.LaunchOn(stream, grid, block, argsFor(out)); err != nil {
			t.Fatalf("launch during capture: %v", err)
		}
	}
	graph, err := stream.EndCapture()
	if err != nil {
		t.Fatalf("EndCapture: %v", err)
	}
	t.Cleanup(func() {
		if err := graph.Close(); err != nil {
			t.Errorf("graph.Close: %v", err)
		}
	})
	exec, err := graph.Instantiate()
	if err != nil {
		t.Fatalf("Instantiate: %v", err)
	}
	t.Cleanup(func() {
		if err := exec.Close(); err != nil {
			t.Errorf("exec.Close: %v", err)
		}
	})

	codec, ok := quant.BlockCodecFor(gguf.Q4_0)
	if !ok || codec.DotRow == nil {
		t.Fatal("quant.BlockCodecFor(Q4_0) has no DotRow")
	}
	rowBytes := rowBytesFor(gguf.Q4_0, cols)
	want := make([]float32, rows)
	for r := range want {
		want[r] = codec.DotRow(raw[r*rowBytes:(r+1)*rowBytes], v)
	}

	for replay := range 2 {
		if err := exec.Launch(stream); err != nil {
			t.Fatalf("replay %d Launch: %v", replay, err)
		}
		if err := stream.Sync(); err != nil {
			t.Fatalf("replay %d Sync: %v", replay, err)
		}
		for i, out := range outs {
			got := make([]float32, rows)
			if err := ctx.CopyFrom(out, float32sToBytes(got)); err != nil {
				t.Fatalf("replay %d output %d: %v", replay, i, err)
			}
			for r := range want {
				if gb, wb := math.Float32bits(got[r]), math.Float32bits(want[r]); gb != wb {
					t.Fatalf("replay %d output %d row %d: graph %v (bits %#08x) != CPU %v (bits %#08x)",
						replay, i, r, got[r], gb, want[r], wb)
				}
			}
		}
	}
}

// TestGraphCloseIsIdempotent covers the lifecycle a caller that builds several graphs in a test
// or a benchmark relies on: graph and exec closes are safe to repeat, and use after close is a
// Go error rather than a driver crash.
func TestGraphCloseIsIdempotent(t *testing.T) {
	ctx := openTestContext(t)
	stream, err := ctx.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	if err := stream.BeginCapture(); err != nil {
		t.Fatalf("BeginCapture: %v", err)
	}
	graph, err := stream.EndCapture()
	if err != nil {
		t.Fatalf("EndCapture: %v", err)
	}
	exec, err := graph.Instantiate()
	if err != nil {
		t.Fatalf("Instantiate: %v", err)
	}
	for i := range 2 {
		if err := exec.Close(); err != nil {
			t.Fatalf("exec.Close %d: %v", i+1, err)
		}
		if err := graph.Close(); err != nil {
			t.Fatalf("graph.Close %d: %v", i+1, err)
		}
		if err := stream.Close(); err != nil {
			t.Fatalf("stream.Close %d: %v", i+1, err)
		}
	}
	if err := exec.Launch(nil); err == nil {
		t.Fatal("Launch after Close succeeded")
	}
	if err := stream.Sync(); err == nil {
		t.Fatal("Sync after Close succeeded")
	}
}
