package qmat

// Benchmarks for the batched-decode inner loop. They compare loop orders against each other on
// the same decoded rows and activation rows, which is the only way to tell an interleaving win
// from machine noise: the production benchmark carries a whole model and two arms.
//
// Run as
//
//	go test -run '^$' -bench '^BenchmarkMulVariants' -benchtime=300ms -count=2 ./internal/qmat/

import (
	"math"
	"strconv"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/quant"
)

// mulMatrix builds a Q4_0 matrix of the given shape with a deterministic pattern.
func mulMatrix(t testing.TB, rows, cols int) *Matrix {
	t.Helper()
	codec, _ := quant.BlockCodecFor(gguf.Q4_0)
	raw := make([]byte, rows*cols/codec.Block*codec.Bytes)
	state := uint32(0x9E3779B9)
	for b := range rows * cols / codec.Block {
		off := b * codec.Bytes
		raw[off], raw[off+1] = 0xCD, 0x34 // fp16 0.07501...
		for j := 2; j < codec.Bytes; j++ {
			state ^= state << 13
			state ^= state >> 17
			state ^= state << 5
			raw[off+j] = byte(state)
		}
	}
	m, err := New(rows, cols, gguf.Q4_0, raw)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return m
}

func mulActivations(rows, cols int) []float32 {
	a := make([]float32, rows*cols)
	for i := range a {
		a[i] = float32(math.Sin(float64(i)*0.9)) * 0.5
	}
	return a
}

// decodeRow decodes weight row j into buf.
func (m *Matrix) benchDecodeRow(buf []float32, j int) {
	block, blockBytes := m.codec.Block, m.codec.Bytes
	src := m.raw[j*m.rowBytes():]
	for b := range m.cols / block {
		m.codec.Decode(buf[b*block:b*block+block], src[b*blockBytes:])
	}
}

// mulPerRow is the loop order the package shipped with: one dot product per activation row.
func (m *Matrix) mulPerRow(dst, a []float32, rows, n int, buf []float32) {
	for j := 0; j < n; j++ {
		m.benchDecodeRow(buf, j)
		for i := range rows {
			aRow := a[i*m.cols : (i+1)*m.cols]
			var sum float32
			for p := range m.cols {
				sum += aRow[p] * buf[p]
			}
			dst[i*n+j] = sum
		}
	}
}

// mulPOuter walks the decoded row once and adds each weight to every row's accumulator.
func (m *Matrix) mulPOuter(dst, a []float32, rows, n int, buf, sums []float32) {
	cols := m.cols
	for j := 0; j < n; j++ {
		m.benchDecodeRow(buf, j)
		clear(sums)
		for p := range cols {
			w := buf[p]
			idx := p
			for i := range rows {
				sums[i] += a[idx] * w
				idx += cols
			}
		}
		for i := range rows {
			dst[i*n+j] = sums[i]
		}
	}
}

// mulUnroll4 keeps four activation rows' accumulators in registers and walks p once for the
// group. Remainder rows use the per-row loop. Every output still sums p ascending.
func (m *Matrix) mulUnroll4(dst, a []float32, rows, n int, buf []float32) {
	cols := m.cols
	for j := 0; j < n; j++ {
		m.benchDecodeRow(buf, j)
		i := 0
		for ; i+4 <= rows; i += 4 {
			a0 := a[i*cols : (i+1)*cols]
			a1 := a[(i+1)*cols : (i+2)*cols]
			a2 := a[(i+2)*cols : (i+3)*cols]
			a3 := a[(i+3)*cols : (i+4)*cols]
			var s0, s1, s2, s3 float32
			for p := range cols {
				w := buf[p]
				s0 += a0[p] * w
				s1 += a1[p] * w
				s2 += a2[p] * w
				s3 += a3[p] * w
			}
			dst[i*n+j] = s0
			dst[(i+1)*n+j] = s1
			dst[(i+2)*n+j] = s2
			dst[(i+3)*n+j] = s3
		}
		for ; i < rows; i++ {
			aRow := a[i*cols : (i+1)*cols]
			var sum float32
			for p := range cols {
				sum += aRow[p] * buf[p]
			}
			dst[i*n+j] = sum
		}
	}
}

// BenchmarkMulVariants compares the three loop orders on the projections that dominate a decode
// step. Both the small-activation (batch 8) and prefill-sized (72) shapes are measured, because
// the best order for eight accumulators need not be the best for seventy-two.
func BenchmarkMulVariants(b *testing.B) {
	shapes := []struct {
		name       string
		rows, cols int
	}{
		{"ffn4864x896", 4864, 896},
		{"vocab151936x896", 151936, 896},
	}
	for _, s := range shapes {
		m := mulMatrix(b, s.rows, s.cols)
		for _, batch := range []int{2, 8, 72} {
			a := mulActivations(batch, s.cols)
			dst := make([]float32, batch*s.rows)
			buf := make([]float32, s.cols)
			sums := make([]float32, batch)
			for _, variant := range []struct {
				name string
				run  func()
			}{
				{"per-row", func() { m.mulPerRow(dst, a, batch, s.rows, buf) }},
				{"p-outer", func() { m.mulPOuter(dst, a, batch, s.rows, buf, sums) }},
				{"unroll4", func() { m.mulUnroll4(dst, a, batch, s.rows, buf) }},
			} {
				name := s.name + "/batch=" + strconv.Itoa(batch) + "/" + variant.name
				b.Run(name, func(b *testing.B) {
					b.ResetTimer()
					for range b.N {
						variant.run()
					}
				})
			}
		}
	}
}
