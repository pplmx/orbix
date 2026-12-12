package qmat_test

import (
	"math"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/kernel"
	"github.com/pplmx/orbix/internal/qmat"
)

// TestMatVecManyMatchesSingleMatrices is the fused dispatch's whole contract: every destination
// must equal what MatVec would have written for that matrix alone, bit for bit.
//
// The matrices deliberately have different row counts, including ones that are not a multiple of
// the four-row group, so the group mapping must hand each target's rows to the right
// destination. Formats are mixed as well, because the fused path selects each matrix's own row
// routine.
func TestMatVecManyMatchesSingleMatrices(t *testing.T) {
	const cols = 64
	specs := []struct {
		name string
		typ  gguf.QuantType
		raw  func(rows, cols int, seed uint32) []byte
		rows int
	}{
		{"q4-10", gguf.Q4_0, q4_0Raw, 10},
		{"q8-6", gguf.Q8_0, q8_0Raw, 6},
		{"q4-4", gguf.Q4_0, q4_0Raw, 4},
		{"q8-1", gguf.Q8_0, q8_0Raw, 1},
	}
	mats := make([]*qmat.Matrix, len(specs))
	targets := make([]qmat.MatVecTarget, len(specs))
	for i, s := range specs {
		raw := s.raw(s.rows, cols, uint32(0x1000+i))
		m, err := qmat.New(s.rows, cols, s.typ, raw)
		if err != nil {
			t.Fatalf("%s: qmat.New: %v", s.name, err)
		}
		mats[i] = m
		targets[i] = qmat.MatVecTarget{Dst: make([]float32, s.rows), Matrix: m}
	}
	v := make([]float32, cols)
	for i := range v {
		// Full-mantissa values, so a wrong accumulation order would be visible in the bits.
		v[i] = float32(math.Sin(float64(i)*1.7)) * 0.6
	}

	want := make([][]float32, len(specs))
	for i, m := range mats {
		want[i] = make([]float32, specs[i].rows)
		if err := m.MatVec(nil, want[i], v, specs[i].rows, cols); err != nil {
			t.Fatalf("%s: MatVec: %v", specs[i].name, err)
		}
	}

	for _, workers := range []int{1, 4, 128} {
		for i := range targets {
			clear(targets[i].Dst)
		}
		if err := qmat.MatVecMany(kernel.NewRunner(workers), v, targets); err != nil {
			t.Fatalf("%d workers: MatVecMany: %v", workers, err)
		}
		for i := range specs {
			if j, g, w, ok := bitEqual(targets[i].Dst, want[i]); !ok {
				t.Fatalf("%d workers, %s: dst[%d] = %v (bits %#x), want %v (bits %#x)",
					workers, specs[i].name, j, g, math.Float32bits(g), w, math.Float32bits(w))
			}
		}
	}

	// A nil runner is documented as one worker elsewhere in the package.
	for i := range targets {
		clear(targets[i].Dst)
	}
	if err := qmat.MatVecMany(nil, v, targets); err != nil {
		t.Fatalf("MatVecMany(nil runner): %v", err)
	}
	for i := range specs {
		if j, g, w, ok := bitEqual(targets[i].Dst, want[i]); !ok {
			t.Fatalf("nil runner, %s: dst[%d] = %v, want %v", specs[i].name, j, g, w)
		}
	}
}

// TestMatVecManyRefusesWhatItCannotFuse covers the constraints the fused dispatch reports rather
// than silently computing something else. Each case is a different way for a caller to be wrong:
// a missing matrix, a format without a row routine, a different column count, a short
// destination.
func TestMatVecManyRefusesWhatItCannotFuse(t *testing.T) {
	const cols = 32
	good, err := qmat.New(8, cols, gguf.Q4_0, q4_0Raw(8, cols, 1))
	if err != nil {
		t.Fatalf("qmat.New: %v", err)
	}
	other, err := qmat.New(8, 64, gguf.Q4_0, q4_0Raw(8, 64, 2))
	if err != nil {
		t.Fatalf("qmat.New: %v", err)
	}
	generic, err := qmat.New(8, cols, gguf.Q4_1, q4_1Raw(8, cols, 3))
	if err != nil {
		t.Fatalf("qmat.New: %v", err)
	}
	v := make([]float32, cols)
	dst := func(rows int) []float32 { return make([]float32, rows) }

	tests := []struct {
		name    string
		targets []qmat.MatVecTarget
		v       []float32
		want    []string
	}{
		{
			"nil matrix",
			[]qmat.MatVecTarget{{Dst: dst(8), Matrix: nil}},
			v, []string{"target 0", "no matrix"},
		},
		{
			"no row routine",
			[]qmat.MatVecTarget{{Dst: dst(8), Matrix: good}, {Dst: dst(8), Matrix: generic}},
			v, []string{"target 1", "Q4_1", "no row dot product"},
		},
		{
			"column mismatch",
			[]qmat.MatVecTarget{{Dst: dst(8), Matrix: good}, {Dst: dst(8), Matrix: other}},
			v, []string{"target 1", "64 columns", "32"},
		},
		{
			"short destination",
			[]qmat.MatVecTarget{{Dst: dst(7), Matrix: good}},
			v, []string{"target 0", "7 values", "need 8"},
		},
		{
			"short activation",
			[]qmat.MatVecTarget{{Dst: dst(8), Matrix: good}},
			make([]float32, cols-1), []string{"v has 31 values", "need 32"},
		},
		{
			"no activation",
			[]qmat.MatVecTarget{{Dst: dst(8), Matrix: good}},
			nil, []string{"no activation"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := qmat.MatVecMany(nil, tt.v, tt.targets)
			if err == nil {
				t.Fatal("MatVecMany accepted a set it cannot fuse")
			}
			for _, want := range tt.want {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error = %q, want it to contain %q", err.Error(), want)
				}
			}
		})
	}
	if err := qmat.MatVecMany(nil, v, nil); err != nil {
		t.Errorf("MatVecMany(nil targets) = %v, want nil", err)
	}
}
