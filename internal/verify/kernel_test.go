package verify

import (
	"math"
	"testing"

	"github.com/pplmx/orbix/internal/kernel"
)

// invariantValues fills dst with deterministic values whose multiply-adds round in more
// than one direction. The formula mixes signs, zero and non-power-of-two magnitudes so an
// implementation that reassociates a reduction cannot land on the same bits by luck.
func invariantValues(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		switch i % 7 {
		case 0:
			out[i] = 0
		case 1:
			out[i] = -1
		case 2:
			out[i] = 0.1
		case 3:
			out[i] = 3.3333333
		case 4:
			out[i] = -7.25
		case 5:
			out[i] = 1e-7
		default:
			out[i] = float32(i) / 3
		}
	}
	return out
}

func sameFloat32Bits(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length %d, want %d", label, len(got), len(want))
	}
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("%s[%d]: %v (%#08x), want %v (%#08x)",
				label, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
}

// TestParallelKernelsAreBitIdenticalToSerial is the finite-domain half of invariant K1.
//
// Domain: every (shape, worker count) pair in the grids below. It is complete for those
// grids, not for all matrices. The general argument is a partition proof: both runners
// hand each output element to exactly one goroutine, and that goroutine runs the same
// loop in the same order as the serial kernel, so no float32 addition is reassociated.
// The grids are the machine check that the partition and the loop orders in fact agree.
func TestParallelKernelsAreBitIdenticalToSerial(t *testing.T) {
	workers := []int{-1, 0, 1, 2, 3, 4, 8, 64}
	ns := []int{0, 1, 2, 3, 7, 16}
	ks := []int{0, 1, 2, 3, 8, 17}
	ms := []int{0, 1, 2, 3, 5}

	t.Run("MatVec", func(t *testing.T) {
		for _, n := range ns {
			for _, k := range ks {
				a := invariantValues(n * k)
				v := invariantValues(k)
				want := make([]float32, n)
				if err := kernel.MatVec(want, a, v, n, k); err != nil {
					t.Fatalf("serial MatVec(%d,%d): %v", n, k, err)
				}
				for _, w := range workers {
					r := kernel.NewRunner(w)
					got := make([]float32, n)
					if err := r.MatVec(got, a, v, n, k); err != nil {
						t.Fatalf("Runner(%d).MatVec(%d,%d): %v", w, n, k, err)
					}
					sameFloat32Bits(t, "MatVec", got, want)
				}
			}
		}
	})

	t.Run("MatMulTransposed", func(t *testing.T) {
		for _, m := range ms {
			for _, n := range ns {
				for _, k := range ks {
					a := invariantValues(m * k)
					b := invariantValues(n * k)
					want := make([]float32, m*n)
					if err := kernel.MatMulTransposed(want, a, b, m, n, k); err != nil {
						t.Fatalf("serial MatMulTransposed(%d,%d,%d): %v", m, n, k, err)
					}
					for _, w := range workers {
						r := kernel.NewRunner(w)
						got := make([]float32, m*n)
						if err := r.MatMulTransposed(got, a, b, m, n, k); err != nil {
							t.Fatalf("Runner(%d).MatMulTransposed(%d,%d,%d): %v", w, m, n, k, err)
						}
						sameFloat32Bits(t, "MatMulTransposed", got, want)
					}
				}
			}
		}
	})
}

// TestParallelVisitsEveryIndexOnce checks the index partition directly.
//
// The kernels above could agree on every value and still skip an output element if the
// serial reference and the parallel split disagreed. Progressing every i exactly once is
// what rules that out, and the slot assertion is the part a caller using per-worker scratch
// relies on: an index's slot is the worker that ran it, and the chunks on one slot are
// contiguous and disjoint.
func TestParallelVisitsEveryIndexOnce(t *testing.T) {
	workers := []int{-1, 0, 1, 2, 3, 8}
	for count := 0; count <= 17; count++ {
		for _, w := range workers {
			visits := make([]int, count)
			slotOf := make([]int, count)
			kernel.NewRunner(w).Parallel(count, func(i, slot int) {
				visits[i]++
				slotOf[i] = slot
			})
			for i, n := range visits {
				if n != 1 {
					t.Fatalf("workers %d count %d: index %d visited %d times", w, count, i, n)
				}
				if slotOf[i] < 0 {
					t.Fatalf("workers %d count %d: index %d got slot %d", w, count, i, slotOf[i])
				}
			}
			for i := 1; i < count; i++ {
				if slotOf[i] < slotOf[i-1] {
					t.Fatalf("workers %d count %d: slot sequence is not monotone at %d", w, count, i)
				}
			}
		}
	}
}

// TestKernelsRefuseShortBuffers is invariant K2: every multi-slice kernel checks sizes and
// returns an error instead of panicking. Domain: one valid call per kernel, then each
// operand shortened by one. A short buffer is the shape bug the layer above can make.
func TestKernelsRefuseShortBuffers(t *testing.T) {
	check := func(name string, call func() error) {
		t.Helper()
		defer func() {
			if r := recover(); r != nil {
				t.Errorf("%s panicked: %v", name, r)
			}
		}()
		if err := call(); err == nil {
			t.Errorf("%s returned nil error", name)
		}
	}

	const m, n, k = 2, 3, 4
	short := func(s []float32) []float32 {
		if len(s) == 0 {
			return nil
		}
		return s[:len(s)-1]
	}

	a := invariantValues(m * k)
	b := invariantValues(k * n)
	bt := invariantValues(n * k)
	v := invariantValues(k)
	dst := make([]float32, m*n)
	vecDst := make([]float32, m)

	check("MatVec dst", func() error { return kernel.MatVec(short(vecDst), a, v, m, k) })
	check("MatVec a", func() error { return kernel.MatVec(vecDst, short(a), v, m, k) })
	check("MatVec v", func() error { return kernel.MatVec(vecDst, a, short(v), m, k) })
	check("MatMul dst", func() error { return kernel.MatMul(short(dst), a, b, m, n, k) })
	check("MatMul a", func() error { return kernel.MatMul(dst, short(a), b, m, n, k) })
	check("MatMul b", func() error { return kernel.MatMul(dst, a, short(b), m, n, k) })
	check("MatMulTransposed dst", func() error {
		return kernel.MatMulTransposed(short(dst), a, bt, m, n, k)
	})
	check("MatMulTransposed a", func() error {
		return kernel.MatMulTransposed(dst, short(a), bt, m, n, k)
	})
	check("MatMulTransposed b", func() error {
		return kernel.MatMulTransposed(dst, a, short(bt), m, n, k)
	})

	rows, width := 2, 3
	bias := invariantValues(width)
	biasDst := make([]float32, rows*width)
	check("AddBias dst", func() error {
		return kernel.AddBias(short(biasDst), bias, rows, width)
	})
	check("AddBias bias", func() error {
		return kernel.AddBias(biasDst, short(bias), rows, width)
	})

	norm := invariantValues(5)
	normDst := make([]float32, len(norm))
	check("RMSNorm dst", func() error {
		return kernel.RMSNorm(short(normDst), norm, norm, 1e-5)
	})
	check("RMSNorm weight", func() error {
		return kernel.RMSNorm(normDst, norm, short(norm), 1e-5)
	})

	inPlace := invariantValues(6)
	check("AddInPlace", func() error { return kernel.AddInPlace(inPlace, short(inPlace)) })
	check("MulInPlace", func() error { return kernel.MulInPlace(inPlace, short(inPlace)) })
	if _, err := kernel.Dot(inPlace, short(inPlace)); err == nil {
		t.Error("Dot accepted buffers of different lengths")
	}

	// Overflow-shaped dimensions: the products do not fit an int, and the kernels must
	// report that rather than compute a length that wrapped.
	check("MatVec overflow", func() error {
		return kernel.MatVec(nil, nil, nil, 2, math.MaxInt/2+1)
	})
	check("MatMul overflow", func() error {
		return kernel.MatMul(nil, nil, nil, math.MaxInt/2+1, 2, 2)
	})
	check("MatVec negative", func() error {
		return kernel.MatVec(nil, nil, nil, -1, 2)
	})
	check("MatMul negative", func() error {
		return kernel.MatMul(nil, nil, nil, 2, -1, 2)
	})
	check("MatMulTransposed negative", func() error {
		return kernel.MatMulTransposed(nil, nil, nil, 2, 2, -1)
	})
}
