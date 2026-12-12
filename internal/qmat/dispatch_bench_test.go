package qmat

// This benchmark prices the dispatch a decode step pays before any arithmetic: the same sequence
// of Runner.Parallel calls the projections make, with an empty job body. It is the upper bound on
// what fusing shared-input projections can save, measured on the shapes Qwen2.5-0.5B Q4_0 uses.
//
//	go test -run '^$' -bench '^BenchmarkProjectionDispatch' -benchtime=2s -count=3 ./internal/qmat/

import (
	"testing"

	"github.com/pplmx/orbix/internal/kernel"
)

// projectionChain is one decode step's projection shapes for Qwen2.5-0.5B: 24 layers of
// q, k, v, o, gate, up, down plus the output projection. The fused column fuses q/k/v and
// gate/up, which are the projections that share an input vector.
func projectionChains(layers, hidden, qdim, kvdim, ffn, vocab int) (unfused, fused [][2]int) {
	for range layers {
		unfused = append(unfused,
			[2]int{qdim, hidden},
			[2]int{kvdim, hidden},
			[2]int{kvdim, hidden},
			[2]int{hidden, qdim},
			[2]int{ffn, hidden},
			[2]int{ffn, hidden},
			[2]int{hidden, ffn},
		)
		// The fused shapes are not used as per-matrix shapes; they stand for one dispatch over
		// the combined row set, which is what the parts calculation below feeds.
		fused = append(fused,
			[2]int{qdim + 2*kvdim, hidden}, // q/k/v in one dispatch
			[2]int{hidden, qdim},           // o
			[2]int{2 * ffn, hidden},        // gate/up in one dispatch
			[2]int{hidden, ffn},            // down
		)
	}
	unfused = append(unfused, [2]int{vocab, hidden})
	fused = append(fused, [2]int{vocab, hidden})
	return unfused, fused
}

// emptyParts returns the fan-out a projection of rows x cols uses in this package's row path:
// row groups divided over the runner's parts, exactly as MatVec and MatVecMany compute it.
func emptyParts(run *kernel.Runner, rows, cols int) int {
	groups := (rows + dotGroup - 1) / dotGroup
	return min(run.Parts(rows*cols), groups)
}

// BenchmarkProjectionDispatch measures one decode step of empty dispatches, unfused and fused.
// The difference is the dispatch floor the fusion can remove; arithmetic is excluded on purpose,
// so this is a ceiling on the saving, not the saving itself.
func BenchmarkProjectionDispatch(b *testing.B) {
	const layers, hidden, qdim, kvdim, ffn, vocab = 24, 896, 896, 128, 4864, 151936
	unfused, fused := projectionChains(layers, hidden, qdim, kvdim, ffn, vocab)
	run := kernel.NewRunner(128)
	empty := func(int, int) {}

	totalParts := func(chain [][2]int) int {
		n := 0
		for _, s := range chain {
			n += emptyParts(run, s[0], s[1])
		}
		return n
	}

	for _, variant := range []struct {
		name  string
		chain [][2]int
	}{
		{"unfused", unfused},
		{"fused", fused},
	} {
		b.Run(variant.name, func(b *testing.B) {
			for range b.N {
				for _, s := range variant.chain {
					run.Parallel(emptyParts(run, s[0], s[1]), empty)
				}
			}
			b.ReportMetric(float64(len(variant.chain)), "dispatches/token")
			b.ReportMetric(float64(totalParts(variant.chain)), "parts/token")
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/1e6, "ms/token")
		})
	}
}
