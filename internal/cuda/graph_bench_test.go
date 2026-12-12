package cuda_test

import (
	"testing"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/gguf"
)

// benchmarkLaunches is the number of projections a full-offload decode would launch per token
// on a 24-layer 0.5B model. The earlier full-upload design fused q/k/v and gate/up into 97
// dispatches per token, and that is the count this question is about.
const benchmarkLaunches = 97

// launchBench is the state one benchmark arm needs. Each sub-benchmark gets its own: t.Run/b.Run
// runs the body on a new goroutine, and a cuda.Context belongs to the goroutine that opened it.
type launchBench struct {
	ctx    *cuda.Context
	kernel *cuda.Kernel
	stream *cuda.Stream
	args   []unsafe.Pointer
	grid   cuda.Dim3
	block  cuda.Dim3
	out    cuda.Buffer
	act    []float32
	actBuf cuda.Buffer
	logits []float32
	logBuf cuda.Buffer
}

func newLaunchBench(b *testing.B) *launchBench {
	b.Helper()
	ctx := openTestContext(b)
	kernel := rowDotKernels(b, ctx)[gguf.Q4_0]
	const rows, cols = 64, 256
	raw := encodeRows(gguf.Q4_0, rows, cols)
	v := testVector(cols)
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
	stream, err := ctx.NewStream()
	if err != nil {
		b.Fatalf("NewStream: %v", err)
	}
	b.Cleanup(func() {
		if err := stream.Close(); err != nil {
			b.Errorf("stream.Close: %v", err)
		}
	})
	act := make([]float32, 896)
	actBuf, err := ctx.Upload(float32sToBytes(act))
	if err != nil {
		b.Fatalf("upload activation: %v", err)
	}
	b.Cleanup(func() { freeBuffer(b, ctx, actBuf) })
	logits := make([]float32, 151936)
	logBuf, err := ctx.Alloc(len(logits) * 4)
	if err != nil {
		b.Fatalf("alloc logits: %v", err)
	}
	b.Cleanup(func() { freeBuffer(b, ctx, logBuf) })

	nrows, ncols := int32(rows), int32(cols)
	rowsPtr, vPtr, outPtr := rowsBuf.Ptr(), vBuf.Ptr(), out.Ptr()
	args := []unsafe.Pointer{
		unsafe.Pointer(&rowsPtr),
		unsafe.Pointer(&vPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&nrows),
		unsafe.Pointer(&ncols),
	}
	return &launchBench{
		ctx:    ctx,
		kernel: kernel,
		stream: stream,
		args:   args,
		grid:   cuda.Dim3{X: uint32((rows + 255) / 256), Y: 1, Z: 1},
		block:  cuda.Dim3{X: 256, Y: 1, Z: 1},
		out:    out,
		act:    act,
		actBuf: actBuf,
		logits: logits,
		logBuf: logBuf,
	}
}

// captureGraph records launches copies of the same tiny kernel and returns the instantiated
// graph. Capture runs outside the timed section; that is the premise of replaying a fixed
// per-token sequence.
func (st *launchBench) captureGraph(b *testing.B, launches int) *cuda.GraphExec {
	b.Helper()
	if err := st.stream.BeginCapture(); err != nil {
		b.Fatalf("BeginCapture: %v", err)
	}
	for range launches {
		if err := st.kernel.LaunchOn(st.stream, st.grid, st.block, st.args); err != nil {
			b.Fatalf("launch during capture: %v", err)
		}
	}
	graph, err := st.stream.EndCapture()
	if err != nil {
		b.Fatalf("EndCapture: %v", err)
	}
	b.Cleanup(func() {
		if err := graph.Close(); err != nil {
			b.Errorf("graph.Close: %v", err)
		}
	})
	exec, err := graph.Instantiate()
	if err != nil {
		b.Fatalf("Instantiate: %v", err)
	}
	b.Cleanup(func() {
		if err := exec.Close(); err != nil {
			b.Errorf("exec.Close: %v", err)
		}
	})
	return exec
}

// BenchmarkLaunchSyncOverhead measures what a graph can and cannot remove: the driver calls and
// synchronizations between dependent projections.
//
// The kernel is the real Q4_0 row-dot on a deliberately small matrix (64 rows, 256 columns), so
// the device work is a few microseconds and host/driver overhead dominates. That is the right
// shape for this question -- a full-offload decode's per-projection cost is mostly the launch,
// the synchronization and the copies, not the arithmetic of a 64-row matrix. All "token"
// sub-benchmarks do the same 97 projections.
func BenchmarkLaunchSyncOverhead(b *testing.B) {
	b.Run("single launch+sync", func(b *testing.B) {
		st := newLaunchBench(b)
		for b.Loop() {
			if err := st.kernel.Launch(st.grid, st.block, st.args); err != nil {
				b.Fatal(err)
			}
			if err := st.ctx.Sync(); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("token/97 launches+97 syncs", func(b *testing.B) {
		st := newLaunchBench(b)
		for b.Loop() {
			for range benchmarkLaunches {
				if err := st.kernel.Launch(st.grid, st.block, st.args); err != nil {
					b.Fatal(err)
				}
				if err := st.ctx.Sync(); err != nil {
					b.Fatal(err)
				}
			}
		}
		b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*benchmarkLaunches), "ns/dispatch")
	})

	b.Run("token/97 launches+1 sync", func(b *testing.B) {
		st := newLaunchBench(b)
		for b.Loop() {
			for range benchmarkLaunches {
				if err := st.kernel.LaunchOn(st.stream, st.grid, st.block, st.args); err != nil {
					b.Fatal(err)
				}
			}
			if err := st.stream.Sync(); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*benchmarkLaunches), "ns/dispatch")
	})

	b.Run("token/graph 97 kernels+1 launch+1 sync", func(b *testing.B) {
		st := newLaunchBench(b)
		exec := st.captureGraph(b, benchmarkLaunches)
		for b.Loop() {
			if err := exec.Launch(st.stream); err != nil {
				b.Fatal(err)
			}
			if err := st.stream.Sync(); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*benchmarkLaunches), "ns/dispatch")
	})

	// One graph launch is the floor for a per-token replay even after the projections are in the
	// graph; measure it so the difference from 97 kernels is visible.
	b.Run("token/one-kernel graph+1 sync", func(b *testing.B) {
		st := newLaunchBench(b)
		exec := st.captureGraph(b, 1)
		for b.Loop() {
			if err := exec.Launch(st.stream); err != nil {
				b.Fatal(err)
			}
			if err := st.stream.Sync(); err != nil {
				b.Fatal(err)
			}
		}
	})

	// The copies a full-offload token still needs at its boundary: one activation upload and one
	// output download, either side of the graph. They are not removed by a graph.
	b.Run("copy/activation 3.5KiB", func(b *testing.B) {
		st := newLaunchBench(b)
		for b.Loop() {
			if err := st.ctx.CopyTo(st.actBuf, float32sToBytes(st.act)); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("copy/logits 594KiB", func(b *testing.B) {
		st := newLaunchBench(b)
		for b.Loop() {
			if err := st.ctx.CopyFrom(st.logBuf, float32sToBytes(st.logits)); err != nil {
				b.Fatal(err)
			}
		}
	})

	// Capture and instantiate are one-time costs, but they decide whether a graph is worth
	// building per layer at startup; measure them once here rather than leaving the number
	// unstated.
	b.Run("capture+instantiate 97 kernels", func(b *testing.B) {
		st := newLaunchBench(b)
		for b.Loop() {
			if err := st.stream.BeginCapture(); err != nil {
				b.Fatal(err)
			}
			for range benchmarkLaunches {
				if err := st.kernel.LaunchOn(st.stream, st.grid, st.block, st.args); err != nil {
					b.Fatal(err)
				}
			}
			graph, err := st.stream.EndCapture()
			if err != nil {
				b.Fatal(err)
			}
			exec, err := graph.Instantiate()
			if err != nil {
				b.Fatal(err)
			}
			if err := exec.Close(); err != nil {
				b.Fatal(err)
			}
			if err := graph.Close(); err != nil {
				b.Fatal(err)
			}
		}
	})
}
