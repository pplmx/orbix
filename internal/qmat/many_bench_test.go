package qmat_test

// Benchmarks for the fused multi-matrix dispatch. The question is whether one dispatch over the
// combined row set beats one dispatch per matrix, and by how much, on the shapes a decode step
// makes: q/k/v together (they share the normalized activation) and gate/up together.

import (
	"fmt"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/kernel"
	"github.com/pplmx/orbix/internal/qmat"
)

// BenchmarkMatVecMany compares the fused dispatch with the same matrices multiplied one at a
// time. Both arms do the same arithmetic; the difference is the number of barriers and how the
// rows are distributed across workers.
func BenchmarkMatVecMany(b *testing.B) {
	const hidden = 896
	shapes := []struct {
		name  string
		rows  []int
		width int
	}{
		{"qkv", []int{896, 128, 128}, hidden},
		{"gateup", []int{4864, 4864}, hidden},
	}
	for _, s := range shapes {
		mats := make([]*qmat.Matrix, len(s.rows))
		dsts := make([][]float32, len(s.rows))
		targets := make([]qmat.MatVecTarget, len(s.rows))
		for i, rows := range s.rows {
			raw := q4_0Raw(rows, s.width, uint32(7*i+1))
			m, err := qmat.New(rows, s.width, gguf.Q4_0, raw)
			if err != nil {
				b.Fatal(err)
			}
			mats[i] = m
			dsts[i] = make([]float32, rows)
			targets[i] = qmat.MatVecTarget{Dst: dsts[i], Matrix: m}
		}
		v := make([]float32, s.width)
		for i := range v {
			v[i] = float32(i%17) * 0.125
		}
		// The decode-step sweep that settled the fan-out: every cap below the runner's maximum
		// measured slower (see the package comment), and 128 was flat with 96 on hot data but
		// ahead end to end.
		for _, workers := range []int{16, 32, 48, 64, 96, 128} {
			run := kernel.NewRunner(workers)
			b.Run(fmt.Sprintf("%s/separate/w%d", s.name, workers), func(b *testing.B) {
				for range b.N {
					for i, m := range mats {
						if err := m.MatVec(run, dsts[i], v, s.rows[i], s.width); err != nil {
							b.Fatal(err)
						}
					}
				}
			})
			b.Run(fmt.Sprintf("%s/fused/w%d", s.name, workers), func(b *testing.B) {
				for range b.N {
					if err := qmat.MatVecMany(run, v, targets); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
