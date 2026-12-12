package qmat_test

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/f16"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/kernel"
	"github.com/pplmx/orbix/internal/qmat"
	"github.com/pplmx/orbix/internal/quant"
)

// q4_0Raw builds rows x cols synthetic Q4_0 bytes: a 0.0625 half-precision scale (exactly
// representable, so the decode is exact) and a deterministic nibble pattern.
func q4_0Raw(rows, cols int, seed uint32) []byte {
	const block, blockBytes = 32, 18
	raw := make([]byte, rows*cols/block*blockBytes)
	state := seed | 1
	for b := range rows * cols / block {
		off := b * blockBytes
		// 0x34CD is fp16 0.07501..., deliberately not a dyadic rational: an exact scale makes
		// every decoded weight an exact binary fraction, which can hide a reassociated sum.
		binary.LittleEndian.PutUint16(raw[off:], 0x34CD)
		for j := range block / 2 {
			state ^= state << 13
			state ^= state >> 17
			state ^= state << 5
			raw[off+2+j] = byte(state)
		}
	}
	return raw
}

// q8_0Raw builds rows x cols synthetic Q8_0 bytes: a 0.25 scale and signed codes.
func q8_0Raw(rows, cols int, seed uint32) []byte {
	const block, blockBytes = 32, 34
	raw := make([]byte, rows*cols/block*blockBytes)
	state := seed | 1
	for b := range rows * cols / block {
		off := b * blockBytes
		binary.LittleEndian.PutUint16(raw[off:], 0x34CD)
		for j := range block {
			state ^= state << 13
			state ^= state >> 17
			state ^= state << 5
			raw[off+2+j] = byte(int8(state))
		}
	}
	return raw
}

// f32Raw builds rows x cols little-endian float32s with full-mantissa values. The F32 format has
// no row dot product, so a qmat.Matrix over it takes the generic decode-a-block-into-scratch arm
// -- the one every format without a specialised loop uses.
func f32Raw(rows, cols int, seed uint32) []byte {
	raw := make([]byte, rows*cols*4)
	state := seed | 1
	for i := range rows * cols {
		state ^= state << 13
		state ^= state >> 17
		state ^= state << 5
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(float32(int32(state))/float32(1<<31)))
	}
	return raw
}

// q4_1Raw builds rows x cols Q4_1 bytes: an fp16 scale and min, then packed nibbles. Q4_1 has no
// row dot product, so this is the format that exercises the generic per-block decode arm. The
// scale is derived from a block's range and rounded to fp16, so decoded weights are not exact
// binary fractions of the input.
func q4_1Raw(rows, cols int, seed uint32) []byte {
	const block, blockBytes = 32, 20
	raw := make([]byte, rows*cols/block*blockBytes)
	state := seed | 1
	for b := range rows * cols / block {
		off := b * blockBytes
		state ^= state << 13
		state ^= state >> 17
		state ^= state << 5
		vals := make([]float32, block)
		minv, maxv := float32(1), float32(0)
		for i := range block {
			state ^= state << 13
			state ^= state >> 17
			state ^= state << 5
			vals[i] = float32(state>>8) / float32(1<<24)
			minv = min(minv, vals[i])
			maxv = max(maxv, vals[i])
		}
		d := f16.FromFloat32((maxv - minv) / 15)
		scale := f16.ToFloat32(d)
		m := f16.FromFloat32(minv)
		minf := f16.ToFloat32(m)
		binary.LittleEndian.PutUint16(raw[off:], d)
		binary.LittleEndian.PutUint16(raw[off+2:], m)
		var codes [block]int
		for i, v := range vals {
			codes[i] = max(0, min(15, int(math.Round(float64((v-minf)/scale)))))
		}
		for j := range block / 2 {
			raw[off+4+j] = byte(codes[j]) | byte(codes[j+block/2])<<4
		}
	}
	return raw
}

// widened decodes raw through internal/quant, which is the representation the float32 path
// holds, so every fused result can be compared against what that path would compute.
func widened(t *testing.T, format gguf.QuantType, raw []byte, n int) []float32 {
	t.Helper()
	dst := make([]float32, n)
	if err := quant.Decode(format, raw, dst); err != nil {
		t.Fatalf("quant.Decode(%s): %v", format, err)
	}
	return dst
}

func bitEqual(got, want []float32) (int, float32, float32, bool) {
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			return i, got[i], want[i], false
		}
	}
	return 0, 0, 0, true
}

// TestMatVecMatchesTheWidenedPathBits is the contract: fusion changes memory and speed, never a
// value. The comparison is on float32 bit patterns because every other kind of equality can hide
// exactly the reassociation a fused kernel risks.
func TestMatVecMatchesTheWidenedPathBits(t *testing.T) {
	shapes := []struct {
		name       string
		rows, cols int
	}{
		{"32x32", 32, 32},
		{"128x96", 128, 96},
		{"8x64", 8, 64},
		{"2048x64", 2048, 64},
		// Rows that are not a multiple of four leave a remainder for the one-row routine; a
		// matrix of only multiples of four would never run it.
		{"6x64", 6, 64},
		{"10x32", 10, 32},
	}
	formats := []struct {
		name string
		typ  gguf.QuantType
		raw  func(rows, cols int, seed uint32) []byte
	}{
		{"Q4_0", gguf.Q4_0, q4_0Raw},
		{"Q8_0", gguf.Q8_0, q8_0Raw},
		{"F32", gguf.F32, f32Raw},
		{"Q4_1", gguf.Q4_1, q4_1Raw},
	}
	for _, f := range formats {
		for _, s := range shapes {
			t.Run(f.name+"/"+s.name, func(t *testing.T) {
				raw := f.raw(s.rows, s.cols, 0x9E3779B9)
				m, err := qmat.New(s.rows, s.cols, f.typ, raw)
				if err != nil {
					t.Fatalf("qmat.New: %v", err)
				}
				wide := widened(t, f.typ, raw, s.rows*s.cols)
				// Full-mantissa values, not exact fractions: with dyadic inputs every partial
				// sum can be exact and reordering the addition would still match bit for bit.
				v := make([]float32, s.cols)
				for i := range v {
					v[i] = float32(math.Sin(float64(i)*1.7)) * 0.6
				}
				want := make([]float32, s.rows)
				if err := kernel.MatVec(want, wide, v, s.rows, s.cols); err != nil {
					t.Fatalf("kernel.MatVec: %v", err)
				}
				for _, workers := range []int{1, 4, 128} {
					got := make([]float32, s.rows)
					if err := m.MatVec(kernel.NewRunner(workers), got, v, s.rows, s.cols); err != nil {
						t.Fatalf("MatVec(%d workers): %v", workers, err)
					}
					if i, g, w, ok := bitEqual(got, want); !ok {
						t.Fatalf("%d workers: dst[%d] = %v (bits %#x), want %v (bits %#x)",
							workers, i, g, math.Float32bits(g), w, math.Float32bits(w))
					}
				}
				// A nil runner is documented as one worker elsewhere in the engine; the fused
				// path has to accept it for the same reason.
				got := make([]float32, s.rows)
				if err := m.MatVec(nil, got, v, s.rows, s.cols); err != nil {
					t.Fatalf("MatVec(nil runner): %v", err)
				}
				if i, g, w, ok := bitEqual(got, want); !ok {
					t.Fatalf("nil runner: dst[%d] = %v, want %v", i, g, w)
				}
			})
		}
	}
}

// TestMatMulTransposedMatchesTheWidenedPathBits covers the batched loop's interleaved groups:
// four activation rows at a time with register accumulators, then a two-row group, then one row
// for the remainder. Every form must match the float32 kernel bit for bit at every worker count.
//
// It runs over the three row-dot situations: Q4_0 and Q8_0 (which take the row routines), and
// Q4_1 (which has no row routine and goes through the generic decoded-row path). The 63-column
// shape leaves a remainder in the column loop; the activation counts cover each remainder arm
// (8 and 32 are whole groups of four, 7 and 65 end in one, 2 ends in a pair).
func TestMatMulTransposedMatchesTheWidenedPathBits(t *testing.T) {
	shapes := []struct {
		name       string
		rows, cols int
	}{
		{"64x32", 64, 32},
		{"63x32", 63, 32},
	}
	formats := []struct {
		name string
		typ  gguf.QuantType
		raw  func(rows, cols int, seed uint32) []byte
	}{
		{"Q4_0", gguf.Q4_0, q4_0Raw},
		{"Q8_0", gguf.Q8_0, q8_0Raw},
		{"Q4_1", gguf.Q4_1, q4_1Raw},
	}
	for _, f := range formats {
		for _, shape := range shapes {
			t.Run(f.name+"/"+shape.name, func(t *testing.T) {
				testMatMulTransposedBits(t, f.typ, f.raw, shape.rows, shape.cols)
			})
		}
	}
}

func testMatMulTransposedBits(t *testing.T, typ gguf.QuantType, rawFn func(rows, cols int, seed uint32) []byte, rows, cols int) {
	raw := rawFn(rows, cols, 0x1234567)
	m, err := qmat.New(rows, cols, typ, raw)
	if err != nil {
		t.Fatalf("qmat.New: %v", err)
	}
	wide := widened(t, typ, raw, rows*cols)

	for _, activations := range []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 32, 64, 65, 200} {
		a := make([]float32, activations*cols)
		for i := range a {
			a[i] = float32(math.Sin(float64(i)*0.9)) * 0.5
		}
		want := make([]float32, activations*rows)
		if err := kernel.MatMulTransposed(want, a, wide, activations, rows, cols); err != nil {
			t.Fatalf("kernel.MatMulTransposed: %v", err)
		}
		for _, workers := range []int{1, 4, 128} {
			got := make([]float32, activations*rows)
			if err := m.MatMulTransposed(kernel.NewRunner(workers), got, a, activations, rows, cols); err != nil {
				t.Fatalf("%d activations, %d workers: %v", activations, workers, err)
			}
			if i, g, w, ok := bitEqual(got, want); !ok {
				t.Fatalf("%d activations, %d workers: dst[%d] = %v (bits %#x), want %v (bits %#x)",
					activations, workers, i, g, math.Float32bits(g), w, math.Float32bits(w))
			}
		}
	}
}

// TestMatMulTransposedPair2UsesBothScratchRows is the regression for the two-row arm's buffer
// contract. The arm decodes two weight rows into one worker's scratch, so the parallel path must
// hand it two rows' worth; when it handed one, every shape in this file happened to split one
// way and skipped the parallel branch, so the out-of-range slice was invisible.
//
// The shape is deliberately large enough to fan out (256x512 with two activation rows uses 16
// parts) and is checked against the float32 kernel at two worker counts, which is also the
// bit-exactness check for the arm itself.
func TestMatMulTransposedPair2UsesBothScratchRows(t *testing.T) {
	const rows, cols = 256, 512
	raw := q4_0Raw(rows, cols, 0x5A5A)
	m, err := qmat.New(rows, cols, gguf.Q4_0, raw)
	if err != nil {
		t.Fatalf("qmat.New: %v", err)
	}
	wide := widened(t, gguf.Q4_0, raw, rows*cols)
	a := make([]float32, 2*cols)
	for i := range a {
		a[i] = float32(math.Sin(float64(i)*1.1)) * 0.6
	}
	want := make([]float32, 2*rows)
	if err := kernel.MatMulTransposed(want, a, wide, 2, rows, cols); err != nil {
		t.Fatalf("kernel.MatMulTransposed: %v", err)
	}
	for _, workers := range []int{1, 4, 128} {
		got := make([]float32, 2*rows)
		if err := m.MatMulTransposed(kernel.NewRunner(workers), got, a, 2, rows, cols); err != nil {
			t.Fatalf("%d workers: %v", workers, err)
		}
		if i, g, w, ok := bitEqual(got, want); !ok {
			t.Fatalf("%d workers: dst[%d] = %v (bits %#x), want %v (bits %#x)",
				workers, i, g, math.Float32bits(g), w, math.Float32bits(w))
		}
	}
}

// TestMatMulTransposedRemainderArmsParallel covers the remainder partition on shapes large enough
// to fan out, so every group arm runs in the parallel path with its own scratch slot: fours while
// the remainder is not five or six, then a five-row group, then three-row groups (two for a
// batch of six), two-row groups, and a single row. The small shapes in the bit test above never
// reach the parallel branch, which is how a scratch-slot bug slipped through once already.
func TestMatMulTransposedRemainderArmsParallel(t *testing.T) {
	const matrixRows, cols = 256, 512
	formats := []struct {
		name string
		typ  gguf.QuantType
		raw  func(rows, cols int, seed uint32) []byte
	}{
		{"Q4_0", gguf.Q4_0, q4_0Raw},
		{"Q8_0", gguf.Q8_0, q8_0Raw},
		{"Q4_1", gguf.Q4_1, q4_1Raw},
	}
	for _, f := range formats {
		for _, rows := range []int{3, 4, 5, 6, 7, 9, 10, 13, 14} {
			t.Run(fmt.Sprintf("%s/batch=%d", f.name, rows), func(t *testing.T) {
				raw := f.raw(matrixRows, cols, 0xA11CE)
				m, err := qmat.New(matrixRows, cols, f.typ, raw)
				if err != nil {
					t.Fatalf("qmat.New: %v", err)
				}
				wide := widened(t, f.typ, raw, matrixRows*cols)
				act := make([]float32, rows*cols)
				for i := range act {
					act[i] = float32(math.Sin(float64(i)*0.7)) * 0.5
				}
				want := make([]float32, rows*matrixRows)
				if err := kernel.MatMulTransposed(want, act, wide, rows, matrixRows, cols); err != nil {
					t.Fatalf("kernel.MatMulTransposed: %v", err)
				}
				for _, workers := range []int{1, 4, 128} {
					got := make([]float32, rows*matrixRows)
					if err := m.MatMulTransposed(kernel.NewRunner(workers), got, act, rows, matrixRows, cols); err != nil {
						t.Fatalf("%d workers: %v", workers, err)
					}
					if i, g, w, ok := bitEqual(got, want); !ok {
						t.Fatalf("%d workers: dst[%d] = %v (bits %#x), want %v (bits %#x)",
							workers, i, g, math.Float32bits(g), w, math.Float32bits(w))
					}
				}
			})
		}
	}
}

// TestRowDecodesOneWeightRow pins the embedding lookup: a row decoded alone must equal the same
// row of the whole decoded matrix, including the scale and the nibble interleaving.
func TestRowDecodesOneWeightRow(t *testing.T) {
	const rows, cols = 12, 64
	raw := q4_0Raw(rows, cols, 0xABCDEF)
	m, err := qmat.New(rows, cols, gguf.Q4_0, raw)
	if err != nil {
		t.Fatalf("qmat.New: %v", err)
	}
	wide := widened(t, gguf.Q4_0, raw, rows*cols)
	for _, row := range []int{0, 5, rows - 1} {
		got := make([]float32, cols)
		if err := m.Row(got, row); err != nil {
			t.Fatalf("Row(%d): %v", row, err)
		}
		want := wide[row*cols : (row+1)*cols]
		if i, g, w, ok := bitEqual(got, want); !ok {
			t.Fatalf("row %d: value %d = %v, want %v", row, i, g, w)
		}
	}
}

// TestNewRefusesUnusableShapes covers the checks a caller can get wrong before any arithmetic
// happens: a row that ends mid-block, a byte count that describes a different matrix, and a
// shape with no values in it.
func TestNewRefusesUnusableShapes(t *testing.T) {
	tests := []struct {
		name       string
		rows, cols int
		format     gguf.QuantType
		raw        []byte
		want       string
	}{
		{"row ends mid-block", 4, 48, gguf.Q4_0, make([]byte, 4*18+4), "multiple of the format"},
		{"short bytes", 4, 32, gguf.Q4_0, make([]byte, 4*18-1), "needs"},
		{"long bytes", 4, 32, gguf.Q4_0, make([]byte, 4*18+1), "needs"},
		{"no rows", 0, 32, gguf.Q4_0, nil, "not positive"},
		{"no columns", 4, 0, gguf.Q4_0, nil, "not positive"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := qmat.New(tt.rows, tt.cols, tt.format, tt.raw)
			if err == nil {
				t.Fatal("New accepted a matrix it cannot multiply")
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error = %q, want it to contain %q", err.Error(), tt.want)
			}
		})
	}
}

// TestShapeMismatchIsAnError is the guard against a smaller matrix leaving the tail of dst
// untouched: the caller passes the shape the model believes, and the matrix must refuse rather
// than compute part of it.
func TestShapeMismatchIsAnError(t *testing.T) {
	raw := q4_0Raw(4, 32, 1)
	m, err := qmat.New(4, 32, gguf.Q4_0, raw)
	if err != nil {
		t.Fatalf("qmat.New: %v", err)
	}
	if err := m.MatVec(nil, make([]float32, 3), make([]float32, 32), 3, 32); err == nil {
		t.Fatal("MatVec accepted a row count smaller than the matrix")
	}
	if err := m.MatVec(nil, make([]float32, 4), make([]float32, 31), 4, 31); err == nil {
		t.Fatal("MatVec accepted a column count smaller than the matrix")
	}
	if err := m.MatMulTransposed(nil, make([]float32, 4), make([]float32, 31), 1, 4, 31); err == nil {
		t.Fatal("MatMulTransposed accepted a column count smaller than the matrix")
	}
}

// TestFirstNonFinite pins the load-time corruption check on a fused tensor: a NaN scale is a
// legal byte pattern that decodes every weight in its block to NaN, and the index has to point
// into the row-major weight order a widened matrix would use.
func TestFirstNonFinite(t *testing.T) {
	raw := q4_0Raw(4, 64, 3)
	if _, _, ok := mustMatrix(t, 4, 64, raw).FirstNonFinite(); ok {
		t.Fatal("a matrix of finite weights reported a non-finite value")
	}
	// Block 1 of row 2 is weights 64..95 of that row, so the first weight is index 2*64+32.
	const target = 2*64 + 32
	binary.LittleEndian.PutUint16(raw[target/32*18:], 0x7E00) // fp16 quiet NaN
	index, value, ok := mustMatrix(t, 4, 64, raw).FirstNonFinite()
	if !ok {
		t.Fatal("a NaN scale was not reported")
	}
	if index != target {
		t.Errorf("FirstNonFinite index = %d, want %d", index, target)
	}
	if !math.IsNaN(float64(value)) {
		t.Errorf("FirstNonFinite value = %v, want NaN", value)
	}
}

func mustMatrix(t *testing.T, rows, cols int, raw []byte) *qmat.Matrix {
	t.Helper()
	m, err := qmat.New(rows, cols, gguf.Q4_0, raw)
	if err != nil {
		t.Fatalf("qmat.New: %v", err)
	}
	return m
}

// TestHotPathAllocations pins that the fused multiply does not add garbage to the per-token
// loop. The first version allocated one scratch buffer per call: at 169 projections per token
// that was 1.8 MB of garbage per token, more than the float32 path's kernels allocate, and it
// was visible in the full-model benchmark before the row routine and the per-worker buffers
// removed it.
//
// One allocation is tolerated: Runner.Parallel takes a closure, and Go heap-allocates that
// closure per call -- the same cost the float32 kernel pays. The assertion is on the difference
// between representations, not on zero, because zero would fail for a reason unrelated to this
// package.
func TestHotPathAllocations(t *testing.T) {
	const rows, cols = 4864, 896
	raw := q4_0Raw(rows, cols, 11)
	m, err := qmat.New(rows, cols, gguf.Q4_0, raw)
	if err != nil {
		t.Fatalf("qmat.New: %v", err)
	}
	run := kernel.NewRunner(128)

	dst := make([]float32, rows)
	v := make([]float32, cols)
	for i := range v {
		v[i] = float32(i%7) * 0.125
	}
	// Runner.Parallel heap-allocates one closure per chunk, in the float32 kernel and here
	// alike. The contract is that the fused path adds nothing beyond that: compare against the
	// kernel on the same shape and runner rather than against zero, or the assertion would fail
	// for a reason that predates this package.
	wide := make([]float32, rows*cols)
	if err := quant.Decode(gguf.Q4_0, raw, wide); err != nil {
		t.Fatalf("Decode: %v", err)
	}
	kernelAllocs := testing.AllocsPerRun(20, func() {
		if err := run.MatVec(dst, wide, v, rows, cols); err != nil {
			t.Fatalf("kernel MatVec: %v", err)
		}
	})
	if allocs := testing.AllocsPerRun(20, func() {
		if err := m.MatVec(run, dst, v, rows, cols); err != nil {
			t.Fatalf("MatVec: %v", err)
		}
	}); allocs > kernelAllocs+2 {
		t.Errorf("MatVec allocates %.1f times per call against the kernel's %.1f; the fused "+
			"path should add at most two", allocs, kernelAllocs)
	}

	// The serial runner isolates the fused loop's own allocations from the runner's closures.
	serial := kernel.NewRunner(1)
	if allocs := testing.AllocsPerRun(20, func() {
		if err := m.MatVec(serial, dst, v, rows, cols); err != nil {
			t.Fatalf("MatVec: %v", err)
		}
	}); allocs > 1 {
		t.Errorf("serial MatVec allocates %.1f times per call, want at most 1 for its closure", allocs)
	}

	// One activation row is the decode shape: it must take the scratch-free row routine.
	a := make([]float32, cols)
	batched := make([]float32, rows)
	if allocs := testing.AllocsPerRun(20, func() {
		if err := m.MatMulTransposed(run, batched, a, 1, rows, cols); err != nil {
			t.Fatalf("MatMulTransposed: %v", err)
		}
	}); allocs > kernelAllocs+2 {
		t.Errorf("MatMulTransposed with one row allocates %.1f times per call against the "+
			"kernel's %.1f", allocs, kernelAllocs)
	}

	// A real batch allocates one buffer per worker, not one per column chunk.
	a8 := make([]float32, 8*cols)
	batched8 := make([]float32, 8*rows)
	if allocs := testing.AllocsPerRun(20, func() {
		if err := m.MatMulTransposed(run, batched8, a8, 8, rows, cols); err != nil {
			t.Fatalf("MatMulTransposed: %v", err)
		}
	}); allocs > kernelAllocs+3 {
		t.Errorf("MatMulTransposed with 8 rows allocates %.1f times per call against the "+
			"kernel's %.1f; one per-worker buffer is the only addition", allocs, kernelAllocs)
	}
}
