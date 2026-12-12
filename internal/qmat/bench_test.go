package qmat_test

import (
	"fmt"
	"runtime"
	"strconv"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/kernel"
	"github.com/pplmx/orbix/internal/qmat"
	"github.com/pplmx/orbix/internal/quant"
)

// benchShapes are the projection sizes that dominate a transformer decode step: a 0.5B model's
// hidden x ffn matrices and its 152k output projection.
var benchShapes = []struct {
	name       string
	rows, cols int
}{
	{"ffn4864x896", 4864, 896},
	{"hidden896x896", 896, 896},
	{"vocab151936x896", 151936, 896},
}

// BenchmarkMatVecQ4_0 measures the fused multiply on the shape that dominates a token: one
// activation row against every weight. Run it next to BenchmarkMatVecFloat32 for the same shape;
// the two read the same weights in different representations.
func BenchmarkMatVecQ4_0(b *testing.B) {
	for _, s := range benchShapes {
		raw := q4_0Raw(s.rows, s.cols, 0x9E3779B9)
		m, err := qmat.New(s.rows, s.cols, gguf.Q4_0, raw)
		if err != nil {
			b.Fatal(err)
		}
		v := make([]float32, s.cols)
		for i := range v {
			v[i] = float32((i%17)-8) / 64
		}
		for _, workers := range []int{1, 8, 128} {
			dst := make([]float32, s.rows)
			run := kernel.NewRunner(workers)
			b.Run(s.name+"/workers="+strconv.Itoa(workers), func(b *testing.B) {
				b.SetBytes(int64(m.Bytes()))
				b.ResetTimer()
				for range b.N {
					if err := m.MatVec(run, dst, v, s.rows, s.cols); err != nil {
						b.Fatal(err)
					}
				}
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(s.rows*s.cols*b.N), "ns/MAC")
			})
		}
	}
}

// BenchmarkMatVecFloat32 is the reference arm: the same shape decoded once and multiplied by the
// kernel, which is what the widened model does per token.
func BenchmarkMatVecFloat32(b *testing.B) {
	for _, s := range benchShapes {
		raw := q4_0Raw(s.rows, s.cols, 0x9E3779B9)
		wide := make([]float32, s.rows*s.cols)
		if err := quant.Decode(gguf.Q4_0, raw, wide); err != nil {
			b.Fatal(err)
		}
		v := make([]float32, s.cols)
		for i := range v {
			v[i] = float32((i%17)-8) / 64
		}
		for _, workers := range []int{1, 8, 128} {
			dst := make([]float32, s.rows)
			run := kernel.NewRunner(workers)
			b.Run(s.name+"/workers="+strconv.Itoa(workers), func(b *testing.B) {
				b.SetBytes(int64(len(wide)) * 4)
				b.ResetTimer()
				for range b.N {
					if err := run.MatVec(dst, wide, v, s.rows, s.cols); err != nil {
						b.Fatal(err)
					}
				}
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(s.rows*s.cols*b.N), "ns/MAC")
			})
		}
	}
}

// BenchmarkMatMulTransposed compares the batched decode shape: one or a few activation rows
// against a weight matrix, which is what DecodeStep calls. The one-row arm takes the row dot
// product and is the single-sequence decode case.
//
// Weights/s is the number that makes the two representations comparable: the fused path trades
// bytes read for decoding work, so bytes/s flatters it and multiply-adds/s does not.
func BenchmarkMatMulTransposed(b *testing.B) {
	for _, s := range benchShapes {
		raw := q4_0Raw(s.rows, s.cols, 0x5EED)
		m, err := qmat.New(s.rows, s.cols, gguf.Q4_0, raw)
		if err != nil {
			b.Fatal(err)
		}
		wide := make([]float32, s.rows*s.cols)
		if err := quant.Decode(gguf.Q4_0, raw, wide); err != nil {
			b.Fatal(err)
		}
		for _, activations := range []int{1, 2, 3, 8} {
			a := make([]float32, activations*s.cols)
			for i := range a {
				a[i] = float32((i%17)-8) / 64
			}
			for _, workers := range []int{1, 128} {
				if workers > runtime.GOMAXPROCS(0) {
					continue
				}
				run := kernel.NewRunner(workers)
				name := fmt.Sprintf("%s/rows=%d/workers=%d", s.name, activations, workers)
				b.Run("quantized/"+name, func(b *testing.B) {
					dst := make([]float32, activations*s.rows)
					b.ResetTimer()
					for range b.N {
						if err := m.MatMulTransposed(run, dst, a, activations, s.rows, s.cols); err != nil {
							b.Fatal(err)
						}
					}
					b.ReportMetric(float64(s.rows*s.cols*activations)/float64(b.Elapsed().Nanoseconds())*1e9, "weights/s")
				})
				b.Run("float32/"+name, func(b *testing.B) {
					dst := make([]float32, activations*s.rows)
					b.ResetTimer()
					for range b.N {
						if err := run.MatMulTransposed(dst, a, wide, activations, s.rows, s.cols); err != nil {
							b.Fatal(err)
						}
					}
					b.ReportMetric(float64(s.rows*s.cols*activations)/float64(b.Elapsed().Nanoseconds())*1e9, "weights/s")
				})
			}
		}
	}
}
