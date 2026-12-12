package qmat

// The output projection is large enough that a decode step reads it from DRAM rather than cache,
// and the interleaved four-row path touches four weight rows at once. This benchmark compares it
// with a one-row-per-worker loop over several copies of the same-shape matrix, rotating copies so
// each call finds its weights cold; the hot benchmark in bench_test.go cannot see that difference.

import (
	"math"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/kernel"
	"github.com/pplmx/orbix/internal/quant"
)

// rowsOneParallel is the one-row alternative to dotRowGroups for a single matrix: workers split
// the output rows and each dot is the single-accumulator row routine.
func (m *Matrix) rowsOneParallel(run *kernel.Runner, dst, v []float32, n int) {
	parts := min(run.Parts(n*m.cols), n)
	chunk := (n + parts - 1) / parts
	rowBytes := m.rowBytes()
	run.Parallel(parts, func(c, slot int) {
		lo := c * chunk
		hi := min(lo+chunk, n)
		for j := lo; j < hi; j++ {
			dst[j] = m.codec.DotRow(m.raw[j*rowBytes:], v)
		}
	})
}

// BenchmarkDotRowsColdVocab compares the grouped and one-row paths on cold copies of a
// vocabulary-sized matrix, for both formats the fused loader keeps. The copies are enough that
// the rotating set exceeds the last level cache; a smaller set would benchmark L3 bandwidth.
func BenchmarkDotRowsColdVocab(b *testing.B) {
	const rows, cols = 151936, 896
	for _, format := range []gguf.QuantType{gguf.Q4_0, gguf.Q8_0} {
		codec, _ := quant.BlockCodecFor(format)
		copies := 8
		if format == gguf.Q8_0 {
			// The Q8_0 row is 34 bytes per 32 weights; four copies already exceed the cache.
			copies = 4
		}
		mats := make([]*Matrix, copies)
		for i := range mats {
			raw := make([]byte, rows*cols/codec.Block*codec.Bytes)
			state := uint32(i*7919 + 1)
			for b := range rows * cols / codec.Block {
				off := b * codec.Bytes
				raw[off], raw[off+1] = 0xCD, 0x34
				for j := 2; j < codec.Bytes; j++ {
					state ^= state << 13
					state ^= state >> 17
					state ^= state << 5
					raw[off+j] = byte(state)
				}
			}
			m, err := New(rows, cols, format, raw)
			if err != nil {
				b.Fatal(err)
			}
			mats[i] = m
		}
		v := make([]float32, cols)
		for i := range v {
			v[i] = float32(math.Sin(float64(i)*1.3)) * 0.7
		}
		dst := make([]float32, rows)
		run := kernel.NewRunner(128)
		for _, variant := range []struct {
			name string
			run  func(m *Matrix)
		}{
			{"grouped4", func(m *Matrix) { _ = m.MatMulTransposed(run, dst, v, 1, rows, cols) }},
			{"one-row", func(m *Matrix) { m.rowsOneParallel(run, dst, v, rows) }},
		} {
			b.Run(format.String()+"/"+variant.name, func(b *testing.B) {
				for i := range b.N {
					variant.run(mats[i%copies])
				}
				b.ReportMetric(float64(rows)*float64(b.N)/b.Elapsed().Seconds()/1e6, "Mrows/s")
			})
		}
	}
}
