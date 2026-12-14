package cublas_test

import (
	"fmt"
	"testing"

	"github.com/pplmx/orbix/internal/cublas"
	"github.com/pplmx/orbix/internal/cuda"
)

// gemvShape is one projection shape from Qwen2.5-0.5B. rows is the output width (the row count
// of the row-major weight matrix), cols the input width; the GEMV computes y[rows] = W[rows,cols]
// * x[cols].
type gemvShape struct {
	name       string
	rows, cols int
}

var qwenShapes = []gemvShape{
	{"lm_head", 151936, 896},
	{"ffn", 4864, 896},
	{"down", 896, 4864},
	{"hidden", 896, 896},
	{"kv", 128, 896},
}

func fillMatrix(n int, seed int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32((i*seed)%101-50) / 97
	}
	return v
}

// BenchmarkGemvQwenShapes is Phase A's per-shape measurement: one row-major GEMV through the
// column-major transpose trick, FP16 and FP32 weights, with a synchronization per call. The
// weight upload and setup happen before the timer; the number includes the launch and the sync,
// which is what the fast path pays per projection.
//
// The CPU comparisons are in internal/qmat's BenchmarkMatVecQ4_0 (single machine core and the
// worker pool) and the row-dot numbers in internal/cuda; this benchmark exists to price the
// vendor library on the same shapes.
func BenchmarkGemvQwenShapes(b *testing.B) {
	for _, shape := range qwenShapes {
		for _, dtype := range []struct {
			name string
			dt   int32
		}{
			{"fp16", cublas.DataF16},
			{"fp32", cublas.DataF32},
		} {
			b.Run(shape.name+"/"+dtype.name, func(b *testing.B) {
				ctx := openTestContext(b)
				h := openTestHandle(b, ctx)
				w := fillMatrix(shape.rows*shape.cols, 17)
				x := fillMatrix(shape.cols, 13)
				var wBytes, xBytes []byte
				switch dtype.dt {
				case cublas.DataF16:
					wBytes = halfBytes(toHalf(w))
					xBytes = halfBytes(toHalf(x))
				case cublas.DataF32:
					wBytes = float32Bytes(w)
					xBytes = float32Bytes(x)
				default:
					b.Fatalf("unknown dtype %d", dtype.dt)
				}
				wBuf, err := ctx.Upload(wBytes)
				if err != nil {
					b.Fatalf("upload W: %v", err)
				}
				b.Cleanup(func() { freeBuffer(b, ctx, wBuf) })
				xBuf, err := ctx.Upload(xBytes)
				if err != nil {
					b.Fatalf("upload x: %v", err)
				}
				b.Cleanup(func() { freeBuffer(b, ctx, xBuf) })
				yBuf, err := ctx.Alloc(shape.rows * 4)
				if err != nil {
					b.Fatalf("alloc y: %v", err)
				}
				b.Cleanup(func() { freeBuffer(b, ctx, yBuf) })
				b.SetBytes(int64(len(wBytes)))
				b.ResetTimer()
				for b.Loop() {
					if err := h.GemvRowMajor(uintptr(wBuf.Ptr()), uintptr(xBuf.Ptr()), uintptr(yBuf.Ptr()),
						shape.rows, shape.cols, dtype.dt); err != nil {
						b.Fatal(err)
					}
					if err := ctx.Sync(); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// BenchmarkTokenDeviceTime models one decode token's projections under two synchronization
// policies. The weights are one representative matrix per fused group rather than 24 distinct
// layers; the point is the device time and the driver-call cost, which do not depend on the
// matrix contents.
//
//   - one sync: enqueue 97 GEMVs and synchronize once. This is the ceiling for a full-GPU layer
//     with stream batching or a graph, and excludes the copies attention would need.
//   - sync per call: the current qmat pattern, one synchronization after each GEMV.
func BenchmarkTokenDeviceTime(b *testing.B) {
	for _, mode := range []struct {
		name     string
		syncEach bool
	}{
		{"one-sync", false},
		{"sync-each", true},
	} {
		for _, dtype := range []struct {
			name string
			dt   int32
		}{{"fp16", cublas.DataF16}, {"fp32", cublas.DataF32}} {
			b.Run(mode.name+"/"+dtype.name, func(b *testing.B) {
				ctx := openTestContext(b)
				h := openTestHandle(b, ctx)

				// Four fused groups per layer plus the vocabulary projection, matching the
				// 97-dispatch accounting: q/k/v (1152 rows), o (896), gate/up (9728), down (896).
				groups := []gemvShape{
					{"qkv", 1152, 896},
					{"o", 896, 896},
					{"gateup", 9728, 896},
					{"down", 896, 4864},
				}
				groupBufs := make([]cuda.Buffer, len(groups))
				yBufs := make([]cuda.Buffer, len(groups))
				for i, g := range groups {
					w := fillMatrix(g.rows*g.cols, 19+i)
					var bytes []byte
					if dtype.dt == cublas.DataF16 {
						bytes = halfBytes(toHalf(w))
					} else {
						bytes = float32Bytes(w)
					}
					buf, err := ctx.Upload(bytes)
					if err != nil {
						b.Fatalf("upload %s: %v", g.name, err)
					}
					b.Cleanup(func() { freeBuffer(b, ctx, buf) })
					groupBufs[i] = buf
					out, err := ctx.Alloc(g.rows * 4)
					if err != nil {
						b.Fatalf("alloc %s y: %v", g.name, err)
					}
					b.Cleanup(func() { freeBuffer(b, ctx, out) })
					yBufs[i] = out
				}
				// One activation buffer per distinct column count; the values are irrelevant
				// for a timing run.
				acts := make([]cuda.Buffer, len(groups))
				for i, g := range groups {
					x := fillMatrix(g.cols, 23)
					var bytes []byte
					if dtype.dt == cublas.DataF16 {
						bytes = halfBytes(toHalf(x))
					} else {
						bytes = float32Bytes(x)
					}
					buf, err := ctx.Upload(bytes)
					if err != nil {
						b.Fatalf("upload %s x: %v", g.name, err)
					}
					b.Cleanup(func() { freeBuffer(b, ctx, buf) })
					acts[i] = buf
				}
				// The vocabulary projection runs once per token, after the layers: the 97th
				// dispatch in the full-upload accounting.
				lmHead := gemvShape{"lm_head", 151936, 896}
				lmHeadW := fillMatrix(lmHead.rows*lmHead.cols, 41)
				var lmHeadBytes []byte
				if dtype.dt == cublas.DataF16 {
					lmHeadBytes = halfBytes(toHalf(lmHeadW))
				} else {
					lmHeadBytes = float32Bytes(lmHeadW)
				}
				lmHeadBuf, err := ctx.Upload(lmHeadBytes)
				if err != nil {
					b.Fatalf("upload lm_head: %v", err)
				}
				b.Cleanup(func() { freeBuffer(b, ctx, lmHeadBuf) })
				lmHeadY, err := ctx.Alloc(lmHead.rows * 4)
				if err != nil {
					b.Fatalf("alloc lm_head y: %v", err)
				}
				b.Cleanup(func() { freeBuffer(b, ctx, lmHeadY) })
				lmHeadX := fillMatrix(lmHead.cols, 43)
				var lmHeadXBytes []byte
				if dtype.dt == cublas.DataF16 {
					lmHeadXBytes = halfBytes(toHalf(lmHeadX))
				} else {
					lmHeadXBytes = float32Bytes(lmHeadX)
				}
				lmHeadXBuf, err := ctx.Upload(lmHeadXBytes)
				if err != nil {
					b.Fatalf("upload lm_head x: %v", err)
				}
				b.Cleanup(func() { freeBuffer(b, ctx, lmHeadXBuf) })

				b.ResetTimer()
				for b.Loop() {
					for range 24 {
						for i, g := range groups {
							if err := h.GemvRowMajor(uintptr(groupBufs[i].Ptr()), uintptr(acts[i].Ptr()),
								uintptr(yBufs[i].Ptr()), g.rows, g.cols, dtype.dt); err != nil {
								b.Fatal(err)
							}
							if mode.syncEach {
								if err := ctx.Sync(); err != nil {
									b.Fatal(err)
								}
							}
						}
					}
					if err := h.GemvRowMajor(uintptr(lmHeadBuf.Ptr()), uintptr(lmHeadXBuf.Ptr()),
						uintptr(lmHeadY.Ptr()), lmHead.rows, lmHead.cols, dtype.dt); err != nil {
						b.Fatal(err)
					}
					if mode.syncEach {
						if err := ctx.Sync(); err != nil {
							b.Fatal(err)
						}
					}
					if !mode.syncEach {
						if err := ctx.Sync(); err != nil {
							b.Fatal(err)
						}
					}
				}
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N), "ns/token")
			})
		}
	}
}

// BenchmarkGemmBatch measures the same shapes for a batched decode, where activation rows are
// multiplied against one weight read. The buffers are column-major because that is cuBLAS's
// layout; the real fast path would transpose the row-major activation before this call.
func BenchmarkGemmBatch(b *testing.B) {
	batch := []int{8, 32, 64}
	for _, n := range batch {
		for _, shape := range []gemvShape{
			{"lm_head", 151936, 896},
			{"ffn", 4864, 896},
			{"down", 896, 4864},
		} {
			b.Run(fmt.Sprintf("%s/batch=%d", shape.name, n), func(b *testing.B) {
				ctx := openTestContext(b)
				h := openTestHandle(b, ctx)
				w := fillMatrix(shape.rows*shape.cols, 29)
				wHalf := halfBytes(toHalf(w))
				wBuf, err := ctx.Upload(wHalf)
				if err != nil {
					b.Fatalf("upload W: %v", err)
				}
				b.Cleanup(func() { freeBuffer(b, ctx, wBuf) })
				// Column-major activations: cols x n, ldb = cols.
				x := fillMatrix(shape.cols*n, 31)
				xBuf, err := ctx.Upload(halfBytes(toHalf(x)))
				if err != nil {
					b.Fatalf("upload x: %v", err)
				}
				b.Cleanup(func() { freeBuffer(b, ctx, xBuf) })
				yBuf, err := ctx.Alloc(shape.rows * n * 4)
				if err != nil {
					b.Fatalf("alloc y: %v", err)
				}
				b.Cleanup(func() { freeBuffer(b, ctx, yBuf) })
				b.SetBytes(int64(len(wHalf)))
				b.ResetTimer()
				for b.Loop() {
					// A is the column-major view of row-major W: cols x rows, lda = cols.
					// B is cols x n, C is rows x n.
					if err := h.GemmEx(cublas.OpT, cublas.OpN,
						shape.rows, n, shape.cols,
						1, uintptr(wBuf.Ptr()), cublas.DataF16, shape.cols,
						uintptr(xBuf.Ptr()), cublas.DataF16, shape.cols,
						0, uintptr(yBuf.Ptr()), cublas.DataF32, shape.rows,
						cublas.ComputeF32); err != nil {
						b.Fatal(err)
					}
					if err := ctx.Sync(); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func freeBuffer(tb testing.TB, ctx *cuda.Context, buf cuda.Buffer) {
	tb.Helper()
	if err := ctx.Free(buf); err != nil {
		tb.Errorf("free: %v", err)
	}
}

// BenchmarkSgemvVsGemm compares the dedicated SGEMMV binding with GemmEx n=1 on the FP32 shapes
// that dominate a token. Both include a synchronization per call. Each arm has its own context
// because b.Run executes on a fresh goroutine and a Context belongs to the goroutine that opened
// it.
func BenchmarkSgemvVsGemm(b *testing.B) {
	for _, shape := range []gemvShape{
		{"ffn", 4864, 896},
		{"down", 896, 4864},
		{"lm_head", 151936, 896},
	} {
		for _, arm := range []string{"gemmex", "sgemv"} {
			b.Run(shape.name+"/"+arm, func(b *testing.B) {
				ctx := openTestContext(b)
				h := openTestHandle(b, ctx)
				w := fillMatrix(shape.rows*shape.cols, 47)
				x := fillMatrix(shape.cols, 53)
				wBuf, err := ctx.Upload(float32Bytes(w))
				if err != nil {
					b.Fatalf("upload W: %v", err)
				}
				b.Cleanup(func() { freeBuffer(b, ctx, wBuf) })
				xBuf, err := ctx.Upload(float32Bytes(x))
				if err != nil {
					b.Fatalf("upload x: %v", err)
				}
				b.Cleanup(func() { freeBuffer(b, ctx, xBuf) })
				yBuf, err := ctx.Alloc(shape.rows * 4)
				if err != nil {
					b.Fatalf("alloc y: %v", err)
				}
				b.Cleanup(func() { freeBuffer(b, ctx, yBuf) })
				for b.Loop() {
					if arm == "sgemv" {
						err = h.SgemvRowMajor(uintptr(wBuf.Ptr()), uintptr(xBuf.Ptr()), uintptr(yBuf.Ptr()),
							shape.rows, shape.cols)
					} else {
						err = h.GemvRowMajor(uintptr(wBuf.Ptr()), uintptr(xBuf.Ptr()), uintptr(yBuf.Ptr()),
							shape.rows, shape.cols, cublas.DataF32)
					}
					if err != nil {
						b.Fatal(err)
					}
					if err := ctx.Sync(); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
