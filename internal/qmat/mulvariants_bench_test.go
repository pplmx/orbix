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

// mulUnroll2 and mulUnroll3 are the register-interleaved arms for two and three activation
// rows. They keep one accumulator per row in a local variable and walk the decoded weight row
// once; every output element still sums p ascending.
func (m *Matrix) mulUnroll2(dst, a []float32, rows, n int, buf []float32) {
	cols := m.cols
	for j := 0; j < n; j++ {
		m.benchDecodeRow(buf, j)
		a0 := a[:cols]
		a1 := a[cols : 2*cols]
		var s0, s1 float32
		for p := range cols {
			w := buf[p]
			s0 += a0[p] * w
			s1 += a1[p] * w
		}
		dst[j] = s0
		dst[n+j] = s1
	}
}

func (m *Matrix) mulUnroll3(dst, a []float32, rows, n int, buf []float32) {
	cols := m.cols
	for j := 0; j < n; j++ {
		m.benchDecodeRow(buf, j)
		a0 := a[:cols]
		a1 := a[cols : 2*cols]
		a2 := a[2*cols : 3*cols]
		var s0, s1, s2 float32
		for p := range cols {
			w := buf[p]
			s0 += a0[p] * w
			s1 += a1[p] * w
			s2 += a2[p] * w
		}
		dst[j] = s0
		dst[n+j] = s1
		dst[2*n+j] = s2
	}
}

// mulBlockFused2 and mulBlockFused3 decode one block at a time into a small stack scratch and
// accumulate immediately, instead of decoding a whole row into buf and reading it back. They are
// the decode-fused form of the two- and three-row arms.
func (m *Matrix) mulBlockFused2(dst, a []float32, rows, n int) {
	cols := m.cols
	block, blockBytes := m.codec.Block, m.codec.Bytes
	var scratch [128]float32
	a0 := a[:cols]
	a1 := a[cols : 2*cols]
	for j := 0; j < n; j++ {
		src := m.raw[j*m.rowBytes():]
		var s0, s1 float32
		for b := range cols / block {
			buf := scratch[:block]
			m.codec.Decode(buf, src[b*blockBytes:])
			base := b * block
			for p := range block {
				w := buf[p]
				s0 += a0[base+p] * w
				s1 += a1[base+p] * w
			}
		}
		dst[j] = s0
		dst[n+j] = s1
	}
}

func (m *Matrix) mulBlockFused3(dst, a []float32, rows, n int) {
	cols := m.cols
	block, blockBytes := m.codec.Block, m.codec.Bytes
	var scratch [128]float32
	a0 := a[:cols]
	a1 := a[cols : 2*cols]
	a2 := a[2*cols : 3*cols]
	for j := 0; j < n; j++ {
		src := m.raw[j*m.rowBytes():]
		var s0, s1, s2 float32
		for b := range cols / block {
			buf := scratch[:block]
			m.codec.Decode(buf, src[b*blockBytes:])
			base := b * block
			for p := range block {
				w := buf[p]
				s0 += a0[base+p] * w
				s1 += a1[base+p] * w
				s2 += a2[base+p] * w
			}
		}
		dst[j] = s0
		dst[n+j] = s1
		dst[2*n+j] = s2
	}
}

// mulPair2 is the two-activation-row arm with two weight rows decoded together: four
// accumulators (two rows by two activations) in flight instead of two.
func (m *Matrix) mulPair2(dst, a []float32, n int, work []float32) {
	cols := m.cols
	block, blockBytes, rowBytes := m.codec.Block, m.codec.Bytes, m.rowBytes()
	b0 := work[:cols]
	b1 := work[cols : 2*cols]
	j := 0
	for ; j+1 < n; j += 2 {
		src0 := m.raw[j*rowBytes:]
		src1 := m.raw[(j+1)*rowBytes:]
		for b := range cols / block {
			m.codec.Decode(b0[b*block:b*block+block], src0[b*blockBytes:])
			m.codec.Decode(b1[b*block:b*block+block], src1[b*blockBytes:])
		}
		var s00, s10, s01, s11 float32
		for p := range cols {
			w0, w1 := b0[p], b1[p]
			a0, a1 := a[p], a[cols+p]
			s00 += a0 * w0
			s10 += a1 * w0
			s01 += a0 * w1
			s11 += a1 * w1
		}
		dst[j], dst[n+j] = s00, s10
		dst[j+1], dst[n+j+1] = s01, s11
	}
	for ; j < n; j++ {
		src := m.raw[j*rowBytes:]
		for b := range cols / block {
			m.codec.Decode(b0[b*block:b*block+block], src[b*blockBytes:])
		}
		var s0, s1 float32
		for p := range cols {
			w := b0[p]
			s0 += a[p] * w
			s1 += a[cols+p] * w
		}
		dst[j], dst[n+j] = s0, s1
	}
}

// mulComboSizes is the measurement harness for remainder strategies: after decoding one weight
// row, it walks the activation rows in the given group sizes, each group with its own register
// accumulators. Every output still sums p ascending; only the partition of rows changes.
func (m *Matrix) mulComboSizes(dst, a []float32, rows, n int, buf []float32, sizes []int) {
	cols := m.cols
	for j := 0; j < n; j++ {
		m.benchDecodeRow(buf, j)
		i := 0
		for _, size := range sizes {
			switch size {
			case 1:
				a0 := a[i*cols : (i+1)*cols]
				var s0 float32
				for p := range cols {
					s0 += a0[p] * buf[p]
				}
				dst[i*n+j] = s0
			case 2:
				a0 := a[i*cols : (i+1)*cols]
				a1 := a[(i+1)*cols : (i+2)*cols]
				var s0, s1 float32
				for p := range cols {
					w := buf[p]
					s0 += a0[p] * w
					s1 += a1[p] * w
				}
				dst[i*n+j], dst[(i+1)*n+j] = s0, s1
			case 3:
				a0 := a[i*cols : (i+1)*cols]
				a1 := a[(i+1)*cols : (i+2)*cols]
				a2 := a[(i+2)*cols : (i+3)*cols]
				var s0, s1, s2 float32
				for p := range cols {
					w := buf[p]
					s0 += a0[p] * w
					s1 += a1[p] * w
					s2 += a2[p] * w
				}
				dst[i*n+j], dst[(i+1)*n+j], dst[(i+2)*n+j] = s0, s1, s2
			case 4:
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
				dst[i*n+j], dst[(i+1)*n+j] = s0, s1
				dst[(i+2)*n+j], dst[(i+3)*n+j] = s2, s3
			case 5:
				a0 := a[i*cols : (i+1)*cols]
				a1 := a[(i+1)*cols : (i+2)*cols]
				a2 := a[(i+2)*cols : (i+3)*cols]
				a3 := a[(i+3)*cols : (i+4)*cols]
				a4 := a[(i+4)*cols : (i+5)*cols]
				var s0, s1, s2, s3, s4 float32
				for p := range cols {
					w := buf[p]
					s0 += a0[p] * w
					s1 += a1[p] * w
					s2 += a2[p] * w
					s3 += a3[p] * w
					s4 += a4[p] * w
				}
				dst[i*n+j], dst[(i+1)*n+j] = s0, s1
				dst[(i+2)*n+j], dst[(i+3)*n+j] = s2, s3
				dst[(i+4)*n+j] = s4
			}
			i += size
		}
		if i != rows {
			panic("mulComboSizes: sizes do not cover rows")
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
		for _, batch := range []int{2, 3, 5, 6, 7, 8, 12, 16, 72} {
			a := mulActivations(batch, s.cols)
			dst := make([]float32, batch*s.rows)
			buf := make([]float32, s.cols)
			sums := make([]float32, batch)
			variants := []struct {
				name string
				run  func()
			}{
				{"per-row", func() { m.mulPerRow(dst, a, batch, s.rows, buf) }},
				{"p-outer", func() { m.mulPOuter(dst, a, batch, s.rows, buf, sums) }},
				{"unroll4", func() { m.mulUnroll4(dst, a, batch, s.rows, buf) }},
			}
			if batch == 2 {
				pairBuf := make([]float32, 2*s.cols)
				variants = append(variants,
					struct {
						name string
						run  func()
					}{"unroll2", func() { m.mulUnroll2(dst, a, batch, s.rows, buf) }},
					struct {
						name string
						run  func()
					}{"blockfused2", func() { m.mulBlockFused2(dst, a, batch, s.rows) }},
					struct {
						name string
						run  func()
					}{"pair2", func() { m.mulPair2(dst, a, s.rows, pairBuf) }},
				)
			}
			if batch == 3 {
				variants = append(variants,
					struct {
						name string
						run  func()
					}{"unroll3", func() { m.mulUnroll3(dst, a, batch, s.rows, buf) }},
					struct {
						name string
						run  func()
					}{"blockfused3", func() { m.mulBlockFused3(dst, a, batch, s.rows) }},
				)
			}
			remaining := map[int][][]int{
				5:  {{4, 1}, {3, 2}, {5}},
				6:  {{4, 2}, {3, 3}, {5, 1}},
				7:  {{4, 3}, {5, 2}, {3, 4}},
				12: {{4, 4, 4}, {3, 3, 3, 3}, {5, 5, 2}},
				16: {{4, 4, 4, 4}, {5, 5, 3, 3}},
			}[batch]
			for _, sizes := range remaining {
				sizes := sizes
				name := "combo"
				for _, g := range sizes {
					name += strconv.Itoa(g)
				}
				variants = append(variants, struct {
					name string
					run  func()
				}{name, func() { m.mulComboSizes(dst, a, batch, s.rows, buf, sizes) }})
			}
			for _, variant := range variants {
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
