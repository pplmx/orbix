package qmat_test

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/nccl"
	"github.com/pplmx/orbix/internal/qmat"
)

// testParallelDevices returns n distinct CUDA devices for a multi-rank test. ORBIX_PP_DEVICES
// selects them the same way the llama parallel tests do (default "4,5,6,7"); the test skips
// when the configured list has fewer than n entries.
func testParallelDevices(tb testing.TB, n int) []int {
	tb.Helper()
	if !cuda.Available() {
		tb.Skip("no CUDA driver or device available")
	}
	spec := os.Getenv("ORBIX_PP_DEVICES")
	if spec == "" {
		spec = "4,5,6,7"
	}
	var all []int
	for _, f := range strings.Split(spec, ",") {
		v, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || v < 0 {
			tb.Fatalf("ORBIX_PP_DEVICES %q: bad device %q", spec, f)
		}
		all = append(all, v)
	}
	if len(all) < n {
		tb.Skipf("need %d CUDA devices, have %v", n, all)
	}
	return all[:n]
}

// openEPNCCLRanks opens one primary-context GPU per rank with its own local experts and
// initializes one NCCL communicator across them.
func openEPNCCLRanks(t *testing.T, devices []int, widths []int, hidden, ffn int) []*qmat.GPU {
	t.Helper()
	if !nccl.Available() {
		t.Skip("libnccl.so.2 is not available on this host")
	}
	gpus := make([]*qmat.GPU, len(devices))
	for r, dev := range devices {
		g, err := qmat.OpenGPUPrimary(dev)
		if err != nil {
			t.Fatalf("rank %d OpenGPUPrimary(%d): %v", r, dev, err)
		}
		t.Cleanup(func() {
			if err := g.Close(); err != nil {
				t.Errorf("rank %d Close: %v", r, err)
			}
		})
		local := widths[r]
		layer := qmat.EPLayer{
			Gate:   make([]*qmat.Matrix, local),
			Up:     make([]*qmat.Matrix, local),
			Down:   make([]*qmat.Matrix, local),
			GateUp: make([]*qmat.FastGroup, local),
		}
		for e := range local {
			seed := uint32(1000*(r+1) + 100*e)
			gate := newMatrix(t, ffn, hidden, gguf.Q8_0, q8_0Raw(ffn, hidden, seed+1))
			up := newMatrix(t, ffn, hidden, gguf.Q8_0, q8_0Raw(ffn, hidden, seed+2))
			down := newMatrix(t, hidden, ffn, gguf.Q8_0, q8_0Raw(hidden, ffn, seed+3))
			if err := g.UploadFast([]*qmat.Matrix{down}); err != nil {
				t.Fatalf("rank %d expert %d upload down: %v", r, e, err)
			}
			grp, err := g.UploadFastGroup([]*qmat.Matrix{gate, up})
			if err != nil {
				t.Fatalf("rank %d expert %d upload gate/up: %v", r, e, err)
			}
			layer.Gate[e], layer.Up[e], layer.Down[e], layer.GateUp[e] = gate, up, down, grp
		}
		if err := g.InitEP(qmat.EPConfig{Hidden: hidden, FFN: ffn, Experts: local},
			[]qmat.EPLayer{layer}); err != nil {
			t.Fatalf("rank %d InitEP: %v", r, err)
		}
		gpus[r] = g
	}
	id, err := nccl.GetUniqueID()
	if err != nil {
		t.Fatalf("GetUniqueID: %v", err)
	}
	errs := make(chan error, len(gpus))
	var wg sync.WaitGroup
	for r, g := range gpus {
		wg.Go(func() {
			if err := g.InitNCCL(r, len(gpus), id); err != nil {
				errs <- fmt.Errorf("rank %d InitNCCL: %w", r, err)
			}
		})
	}
	wg.Wait()
	close(errs)
	if err := <-errs; err != nil {
		t.Fatal(err)
	}
	return gpus
}

// exchangeRows fills row-major activations whose values differ by row and column, so a shifted
// row offset or a peer swap changes the result.
func exchangeRows(hidden, startRow, rows int) []float32 {
	out := make([]float32, rows*hidden)
	for k := range rows {
		row := startRow + k
		for j := range hidden {
			out[k*hidden+j] = float32(math.Sin(float64(row*13+j)*0.07))*0.4 +
				float32(row%11)*0.01
		}
	}
	return out
}

// TestExpertFFNExchangeNCCLMatchesLocalBatches runs the two-rank and four-rank EP NCCL exchange
// against the same rank's local ExpertFFNBatchMany result. The row counts are deliberately
// uneven, and the cases include an empty peer and an empty rank 0, so both the metadata phase
// and the skipped payload phases are exercised.
func TestExpertFFNExchangeNCCLMatchesLocalBatches(t *testing.T) {
	const hidden, ffn = 64, 64
	tests := []struct {
		name   string
		widths []int
		rows   [][]int // per rank, per local expert
	}{
		{"two-ranks-uneven", []int{2, 1}, [][]int{{1, 3}, {2}}},
		{"two-ranks-empty-peer", []int{2, 2}, [][]int{{2, 1}, {0, 0}}},
		{"two-ranks-empty-rank0", []int{2, 2}, [][]int{{0, 0}, {1, 2}}},
		{"four-ranks", []int{1, 1, 1, 1}, [][]int{{2}, {0}, {1}, {3}}},
		{"four-ranks-rank0-empty", []int{1, 1, 1, 1}, [][]int{{0}, {1}, {0}, {2}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			devices := testParallelDevices(t, len(tt.widths))
			gpus := openEPNCCLRanks(t, devices, tt.widths, hidden, ffn)
			nranks := len(gpus)
			localWork := make([][]qmat.EPExpertWork, nranks)
			localX := make([][]float32, nranks)
			rankTotal := make([]int, nranks)
			row := 0
			for r := range nranks {
				if len(tt.rows[r]) != tt.widths[r] {
					t.Fatalf("case has %d row counts for rank %d with %d experts",
						len(tt.rows[r]), r, tt.widths[r])
				}
				for e, n := range tt.rows[r] {
					if n == 0 {
						continue
					}
					localWork[r] = append(localWork[r], qmat.EPExpertWork{Expert: e, Rows: n})
					localX[r] = append(localX[r], exchangeRows(hidden, row, n)...)
					row += n
					rankTotal[r] += n
				}
			}
			totalRows := row
			if totalRows == 0 {
				t.Fatal("case has no rows to exchange")
			}
			// Each rank's expected rows come from the same local expert stack, so a wrong peer,
			// offset, count or crossed return path below must differ.
			var want []float32
			for r := range nranks {
				if rankTotal[r] == 0 {
					continue
				}
				out, err := gpus[r].ExpertFFNBatchMany(0, localWork[r], localX[r])
				if err != nil {
					t.Fatalf("rank %d local ExpertFFNBatchMany: %v", r, err)
				}
				if len(out) != rankTotal[r]*hidden {
					t.Fatalf("rank %d local output has %d values, want %d", r, len(out), rankTotal[r]*hidden)
				}
				want = append(want, out...)
			}
			if len(want) != totalRows*hidden {
				t.Fatalf("expected %d values for %d rows, got %d", totalRows*hidden, totalRows, len(want))
			}
			// Rank 0's exchange input is rank-major; its own work list is localWork[0].
			flat := make([]float32, 0, totalRows*hidden)
			exchangeWork := make([][]qmat.EPExpertWork, nranks)
			for r := range nranks {
				exchangeWork[r] = localWork[r]
				flat = append(flat, localX[r]...)
			}
			outs := make([][]float32, nranks)
			errs := make(chan error, nranks)
			var wg sync.WaitGroup
			for r, g := range gpus {
				wg.Go(func() {
					var work [][]qmat.EPExpertWork
					var x []float32
					if r == 0 {
						work, x = exchangeWork, flat
					}
					out, err := g.ExpertFFNExchangeNCCL(0, tt.widths, work, x)
					if err != nil {
						errs <- fmt.Errorf("rank %d exchange: %w", r, err)
						return
					}
					outs[r] = out
				})
			}
			wg.Wait()
			close(errs)
			if err := <-errs; err != nil {
				t.Fatal(err)
			}
			for r := 1; r < nranks; r++ {
				if len(outs[r]) != 0 {
					t.Fatalf("rank %d exchange returned %d values, want none", r, len(outs[r]))
				}
			}
			closeEnough(t, "rank 0 exchange output", want, outs[0])
		})
	}
}
