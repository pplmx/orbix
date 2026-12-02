package kernel

import (
	"math"
	"testing"
)

// FuzzMatVecShapes checks that no shape combination reaches a write outside the buffers, for
// all three shape-checked kernels: MatVec, MatMul and MatMulTransposed.
//
// Every kernel takes caller-sized slices plus the dimensions describing them, so a check that
// misses one relation turns a bug in the caller into a panic or a silent write past the end. The
// dimensions come from a checkpoint's metadata, which is to say from a file the user downloaded.
//
// The shapes are fuzzed rather than the data: a wrong shape is what the checks exist for, and
// random floats exercise nothing the fixed-value tests do not already cover.
func FuzzMatVecShapes(f *testing.F) {
	f.Add(int64(4), int64(2), int64(4), int64(2), int64(4))
	f.Add(int64(0), int64(0), int64(0), int64(0), int64(0))
	f.Add(int64(-1), int64(2), int64(4), int64(2), int64(4))
	// Shapes whose product overflows int. The guards have to reject these rather than compute a
	// negative requirement and accept a buffer that is too small.
	f.Add(int64(math.MaxInt64), int64(2), int64(4), int64(2), int64(4))
	f.Add(int64(math.MaxInt64/2+1), int64(2), int64(4), int64(2), int64(4))

	f.Fuzz(func(t *testing.T, nIn, kIn, aLen, vLen, dstLen int64) {
		// Only the buffer lengths are clamped: allocating gigabytes would measure the machine,
		// not the checks. n and k are dimensions and keep their full range, because clamping
		// them is what stops this target from ever reaching an overflowing product -- with both
		// capped at 64, n*k is at most 4096 and no seed or mutation can overflow it. The verdict
		// below is unchanged either way: a large n or k must be refused, since no buffer of that
		// size could exist.
		const maxLen = 64
		n, k := narrowInt(nIn), narrowInt(kIn)
		a := make([]float32, clampInt(aLen, maxLen))
		v := make([]float32, clampInt(vLen, maxLen))
		dst := make([]float32, clampInt(dstLen, maxLen))

		// The property is that the call either returns an error or writes only within dst, a and
		// v. Filling them with a sentinel makes a write past the end a slice-bounds panic, which
		// the test reports rather than the process dying later.
		for i := range a {
			a[i] = 1
		}
		for i := range v {
			v[i] = 1
		}
		err := MatVec(dst, a, v, n, k)
		if err == nil && (len(dst) < n || len(a) < n*k || len(v) < k) {
			t.Fatalf("MatVec accepted n=%d k=%d with a=%d v=%d dst=%d",
				n, k, len(a), len(v), len(dst))
		}

		// The two kernels that take a matrix. Their dimensions are named separately because the
		// relations differ from MatVec's, and because a guard covering MatVec says nothing about
		// checkMatMul: that one forms three products where MatVec forms one, and a shape can
		// satisfy the first and wrap in the second.
		//
		// The relations are checked with exceeds() rather than by comparing against a product,
		// for the same reason the guards avoid multiplying: a wrapped product makes
		// `len(a) < m*k` false, so the assertion would pass against a buffer of any size --
		// which is the failure this target exists to catch.
		m, nn, kk := n, k, n
		err = MatMul(dst, a, v, m, nn, kk)
		if err == nil && (exceeds(len(dst), m, nn) || exceeds(len(a), m, kk) || exceeds(len(v), kk, nn)) {
			t.Fatalf("MatMul accepted m=%d n=%d k=%d with a=%d b=%d dst=%d",
				m, nn, kk, len(a), len(v), len(dst))
		}
		err = MatMulTransposed(dst, a, v, m, nn, kk)
		if err == nil && (exceeds(len(dst), m, nn) || exceeds(len(a), m, kk) || exceeds(len(v), nn, kk)) {
			t.Fatalf("MatMulTransposed accepted m=%d n=%d k=%d with a=%d b=%d dst=%d",
				m, nn, kk, len(a), len(v), len(dst))
		}
	})
}

// exceeds reports whether have is short of the want[0]*want[1] elements a buffer needs, without
// forming that product. Two large factors multiply past what an int holds, and their product
// would then compare as satisfied against any length; dividing keeps the answer true.
func exceeds(have, a, b int) bool {
	if a == 0 || b == 0 {
		return false
	}
	return have < a || have/b < a
}

// narrowInt converts a fuzzer-supplied int64 to an int without changing its magnitude, keeping
// the values that make products overflow. Values that do not fit an int are reported as MaxInt,
// which is still far past any buffer the checks can be satisfied by.
func narrowInt(v int64) int {
	if v > int64(math.MaxInt) {
		return math.MaxInt
	}
	if v < 0 {
		return 0
	}
	return int(v)
}

// clampInt narrows a fuzzer-supplied int64 into a length this test can allocate.
//
// A negative value becomes zero, which is a shape the checks must still handle; a large one is
// capped, because a buffer of that size would make the test measure the machine.
func clampInt(v int64, max int64) int {
	if v < 0 {
		return 0
	}
	if v > max {
		return int(max)
	}
	return int(v)
}
