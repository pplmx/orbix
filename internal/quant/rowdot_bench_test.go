package quant

// Benchmarks for the row dot routines. They live in the package so they can call the unexported
// per-format functions directly; the qmat-level benchmark measures the same work through the
// exported codec, with the dispatch and scratch handling that a caller pays.
//
// Run as
//
//	go test -run '^$' -bench '^BenchmarkRowDot' -benchtime=500ms -count=3 ./internal/quant/

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/pplmx/orbix/internal/f16"
	"github.com/pplmx/orbix/internal/gguf"
)

// benchRows builds n encoded rows of t blocks blocks each. The scale is a normal fp16 value and
// the codes are pseudo-random, so the decode does the same arithmetic a real tensor does.
func benchRows(t testing.TB, typ gguf.QuantType, n, blocks int) [][]byte {
	t.Helper()
	codec, ok := BlockCodecFor(typ)
	if !ok {
		t.Fatalf("%s is not decodable", typ)
	}
	state := uint32(0x9E3779B9)
	rows := make([][]byte, n)
	for r := range rows {
		row := make([]byte, blocks*codec.Bytes)
		for b := range blocks {
			off := b * codec.Bytes
			binary.LittleEndian.PutUint16(row[off:], 0x34CD) // fp16 0.07501..., not dyadic
			for j := 2; j < codec.Bytes; j++ {
				state ^= state << 13
				state ^= state >> 17
				state ^= state << 5
				row[off+j] = byte(state)
			}
		}
		rows[r] = row
	}
	return rows
}

func benchVector(cols int) []float32 {
	v := make([]float32, cols)
	for i := range v {
		v[i] = float32(math.Sin(float64(i)*1.3)) * 0.7
	}
	return v
}

// sink keeps a benchmark's sums observable, so the calls are not eliminated.
var sink float32

// BenchmarkRowDot compares one row at a time against four rows interleaved, for both formats the
// fused loader keeps. ns/row is the comparable number: a four-row call does four rows' work.
func BenchmarkRowDot(b *testing.B) {
	const cols = 896
	const blocks = cols / 32
	for _, typ := range []gguf.QuantType{gguf.Q4_0, gguf.Q8_0} {
		name := typ.String()
		rows := benchRows(b, typ, 4, blocks)
		v := benchVector(cols)
		codec, _ := BlockCodecFor(typ)

		b.Run(name+"/one-row", func(b *testing.B) {
			b.SetBytes(int64(len(rows[0]) * 4))
			for range b.N {
				s := codec.DotRow(rows[0], v)
				s += codec.DotRow(rows[1], v)
				s += codec.DotRow(rows[2], v)
				s += codec.DotRow(rows[3], v)
				sink += s
			}
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(4*b.N), "ns/row")
		})
		b.Run(name+"/four-rows", func(b *testing.B) {
			b.SetBytes(int64(len(rows[0]) * 4))
			for range b.N {
				s0, s1, s2, s3 := codec.DotRow4(rows[0], rows[1], rows[2], rows[3], v)
				sink += s0 + s1 + s2 + s3
			}
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(4*b.N), "ns/row")
		})
	}
}

// dotRows2Q4_0 and dotRows8Q4_0 are measurement candidates for the number of interleaved
// accumulators. They return their sums through a caller slice, written in row order.
func dotRows2Q4_0(rows [][]byte, v []float32, out []float32) {
	var s0, s1 float32
	for b := range len(v) / q4_0BlockSize {
		base := b * q4_0BlockSize
		off := b * 18
		b0, b1 := rows[0][off:], rows[1][off:]
		d0 := f16.ToFloat32(binary.LittleEndian.Uint16(b0[0:]))
		d1 := f16.ToFloat32(binary.LittleEndian.Uint16(b1[0:]))
		for j := range 16 {
			vp := v[base+j]
			s0 += float32(int(b0[2+j]&0x0f)-8) * d0 * vp
			s1 += float32(int(b1[2+j]&0x0f)-8) * d1 * vp
		}
		for j := range 16 {
			vp := v[base+j+16]
			s0 += float32(int(b0[2+j]>>4)-8) * d0 * vp
			s1 += float32(int(b1[2+j]>>4)-8) * d1 * vp
		}
	}
	out[0], out[1] = s0, s1
}

func dotRows8Q4_0(rows [][]byte, v []float32, out []float32) {
	var s [8]float32
	for b := range len(v) / q4_0BlockSize {
		base := b * q4_0BlockSize
		off := b * 18
		var d [8]float32
		var blk [8][]byte
		for k := range 8 {
			blk[k] = rows[k][off:]
			d[k] = f16.ToFloat32(binary.LittleEndian.Uint16(blk[k][0:]))
		}
		for j := range 16 {
			vp := v[base+j]
			for k := range 8 {
				s[k] += float32(int(blk[k][2+j]&0x0f)-8) * d[k] * vp
			}
		}
		for j := range 16 {
			vp := v[base+j+16]
			for k := range 8 {
				s[k] += float32(int(blk[k][2+j]>>4)-8) * d[k] * vp
			}
		}
	}
	copy(out, s[:])
}

// BenchmarkRowDotRows compares 1, 2, 4 and 8 interleaved accumulators in Q4_0, which is the
// format whose rows dominate a checkpoint. The question is where the return on more
// accumulators stops: the decode arithmetic is the same work in every variant.
func BenchmarkRowDotRows(b *testing.B) {
	const cols = 896
	const blocks = cols / 32
	rows := benchRows(b, gguf.Q4_0, 8, blocks)
	v := benchVector(cols)
	codec, _ := BlockCodecFor(gguf.Q4_0)
	out := make([]float32, 8)
	for _, variant := range []struct {
		name string
		run  func()
	}{
		{"one", func() {
			var s float32
			for k := range 8 {
				s += codec.DotRow(rows[k], v)
			}
			sink += s
		}},
		{"two", func() {
			for k := 0; k < 8; k += 2 {
				dotRows2Q4_0(rows[k:k+2], v, out)
				sink += out[0] + out[1]
			}
		}},
		{"four", func() {
			for k := 0; k < 8; k += 4 {
				s0, s1, s2, s3 := codec.DotRow4(rows[k], rows[k+1], rows[k+2], rows[k+3], v)
				sink += s0 + s1 + s2 + s3
			}
		}},
		{"eight", func() {
			dotRows8Q4_0(rows, v, out)
			for _, s := range out {
				sink += s
			}
		}},
	} {
		b.Run(variant.name, func(b *testing.B) {
			b.SetBytes(int64(8 * len(rows[0])))
			for range b.N {
				variant.run()
			}
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(8*b.N), "ns/row")
		})
	}
}
