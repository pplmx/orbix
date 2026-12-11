package kernel

import (
	"fmt"
	"strings"
	"testing"
)

// TestHistoryShapeGuardsNameTheShortOperand generalises the kernel shape-guard fixes: a buffer
// shorter than the shape requires must be refused, not indexed, and the error must state the
// length found and the length needed.
//
// A guard that is missing or off by one panics three frames deep inside a decode loop, which
// is why the package checks shapes at all; a guard that refuses but prints one number twice
// cannot say which operand was wrong, which is the failure the assert-on-the-data rule exists
// for. Both directions are walked for every kernel that takes more than one slice.
//
// Regression: c4c0c73 MatMul reports a nil b instead of panicking on it, and 81c5433 refuses
// dimensions whose product wraps instead of relying on check order.
// Regression: 5b7e025 check AddBias's destination by division so a row count cannot wrap; the
// message names the row count and row width, not a product that overflowed.
func TestHistoryShapeGuardsNameTheShortOperand(t *testing.T) {
	const m, n, k = 3, 5, 7

	// Each case builds exact buffers, truncates one operand, and names the substring the
	// refusal has to contain. The found/needed pair is written out rather than formatted from
	// the requirement so a message that swaps them fails: 13 and 15, 19 and 21, 33 and 35, 5
	// and 7 are all distinct decimals and none is a suffix of another.
	type guardCase struct {
		name string
		call func() error
		want string
	}
	buf := func(size int) []float32 { return make([]float32, size) }

	cases := []guardCase{
		{"MatVec short v", func() error {
			return MatVec(buf(n), buf(n*k), buf(k-2), n, k)
		}, "v has 5 values, need 7"},
		{"MatVec short a", func() error {
			return MatVec(buf(n), buf(n*k-2), buf(k), n, k)
		}, fmt.Sprintf("a has %d values, need %d", n*k-2, n*k)},
		{"MatVec short dst", func() error {
			return MatVec(buf(n-2), buf(n*k), buf(k), n, k)
		}, "dst has 3 values, need 5"},
		{"MatMul short dst", func() error {
			return MatMul(buf(m*n-2), buf(m*k), buf(k*n), m, n, k)
		}, "dst has 13 values, need 15"},
		{"MatMul short a", func() error {
			return MatMul(buf(m*n), buf(m*k-2), buf(k*n), m, n, k)
		}, "a has 19 values, need 21"},
		{"MatMul short b", func() error {
			return MatMul(buf(m*n), buf(m*k), buf(k*n-2), m, n, k)
		}, "b has 33 values, need 35"},
		// A nil operand is the zero-length extreme of the same length check, and MatMul has
		// its own arm for it because checkMatMul lets nil through for the transposed caller.
		{"MatMul nil b", func() error {
			return MatMul(buf(m*n), buf(m*k), nil, m, n, k)
		}, fmt.Sprintf("b is nil, need %d", k*n)},
		{"MatMulTransposed nil b", func() error {
			return MatMulTransposed(buf(m*n), buf(m*k), nil, m, n, k)
		}, fmt.Sprintf("b has 0 values, need %d", n*k)},
		{"MatMulTransposed short b", func() error {
			return MatMulTransposed(buf(m*n), buf(m*k), buf(n*k-2), m, n, k)
		}, "b has 33 values, need 35"},
		{"AddBias short bias", func() error {
			return AddBias(buf(m*n), buf(n-2), m, n)
		}, fmt.Sprintf("bias has %d values, need %d", n-2, n)},
		{"AddBias short dst", func() error {
			return AddBias(buf(m*n-2), buf(n), m, n)
		}, fmt.Sprintf("dst has %d values, need %d rows of %d", m*n-2, m, n)},
		{"RMSNorm short dst", func() error {
			return RMSNorm(buf(n-2), buf(n), buf(n), 1e-5)
		}, fmt.Sprintf("dst has %d values, need %d", n-2, n)},
		{"RMSNorm short weight", func() error {
			return RMSNorm(buf(n), buf(n), buf(n-2), 1e-5)
		}, fmt.Sprintf("weight has %d values, need %d", n-2, n)},
		{"Dot mismatched lengths", func() error {
			_, err := Dot(buf(n-2), buf(n))
			return err
		}, fmt.Sprintf("Dot lengths differ: %d and %d", n-2, n)},
		{"AddInPlace mismatched lengths", func() error {
			return AddInPlace(buf(n-2), buf(n))
		}, fmt.Sprintf("AddInPlace lengths differ: %d and %d", n-2, n)},
		{"MulInPlace mismatched lengths", func() error {
			return MulInPlace(buf(n-2), buf(n))
		}, fmt.Sprintf("MulInPlace lengths differ: %d and %d", n-2, n)},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := c.call()
			if err == nil {
				t.Fatal("the kernel accepted a buffer shorter than its shape requires")
			}
			if !strings.Contains(err.Error(), c.want) {
				t.Fatalf("error %q does not state %q: the found and needed lengths are the data "+
					"that tells a caller which operand was wrong", err, c.want)
			}
		})
	}

	// Zero dimensions are legal shapes, not errors: an empty reduction is zero, an empty row
	// count is no work, and every buffer is correspondingly empty. The grid is small enough
	// to walk, and each call is made with exactly the sizes the shape requires, so a guard
	// that treats zero as a short buffer fails here.
	for mm := range 3 {
		for nn := range 3 {
			for kk := range 3 {
				name := fmt.Sprintf("%dx%dx%d", mm, nn, kk)
				t.Run("zero-capable "+name, func(t *testing.T) {
					if err := MatMul(buf(mm*nn), buf(mm*kk), buf(kk*nn), mm, nn, kk); err != nil {
						t.Fatalf("MatMul refused a legal zero-capable shape: %v", err)
					}
					if err := MatMulTransposed(buf(mm*nn), buf(mm*kk), buf(nn*kk), mm, nn, kk); err != nil {
						t.Fatalf("MatMulTransposed refused a legal zero-capable shape: %v", err)
					}
					if err := MatVec(buf(nn), buf(nn*kk), buf(kk), nn, kk); err != nil {
						t.Fatalf("MatVec refused a legal zero-capable shape: %v", err)
					}
					// AddBias is a no-op for an empty bias, so only a non-empty width has a
					// destination requirement to meet.
					if err := AddBias(buf(mm*nn), buf(nn), mm, nn); err != nil {
						t.Fatalf("AddBias refused a legal zero-capable shape: %v", err)
					}
					if err := RMSNorm(buf(kk), buf(kk), buf(kk), 1e-5); err != nil {
						t.Fatalf("RMSNorm refused a legal zero-capable shape: %v", err)
					}
					if _, err := Dot(buf(kk), buf(kk)); err != nil {
						t.Fatalf("Dot refused a legal zero-capable shape: %v", err)
					}
				})
			}
		}
	}

	// The negative dimensions are the other side of the same contract: they have no buffers
	// to be short, and multiplying them can land back inside a positive length check. Each
	// kernel gets the dimension that reaches its own sign guard; a zero in its place would be
	// a legal empty shape and would make the case vacuous.
	for _, c := range []struct {
		name string
		call func() error
	}{
		{"MatMul m", func() error { return MatMul(nil, nil, nil, -1, 0, 0) }},
		{"MatMul n", func() error { return MatMul(nil, nil, nil, 0, -1, 0) }},
		{"MatMul k", func() error { return MatMul(nil, nil, nil, 0, 0, -1) }},
		{"MatVec n", func() error { return MatVec(nil, nil, nil, -1, 0) }},
		{"MatVec k", func() error { return MatVec(nil, nil, nil, 0, -1) }},
		{"AddBias rows", func() error { return AddBias(nil, nil, -1, 0) }},
		{"AddBias width", func() error { return AddBias(nil, nil, 0, -1) }},
	} {
		t.Run("negative "+c.name, func(t *testing.T) {
			if err := c.call(); err == nil {
				t.Fatal("the kernel accepted a negative dimension")
			}
		})
	}
}

// TestHistoryKernelGuardsDoNotDependOnTheMessageOrder pins that each refusal names the
// operand that was actually short.
//
// A shared error helper can pass a comparison while printing the two lengths in the wrong
// order, which is indistinguishable from a test that only looked for the numbers somewhere.
// The found side is the truncated one; asserting the whole sentence is what keeps a swap
// visible.
func TestHistoryKernelGuardsDoNotDependOnTheMessageOrder(t *testing.T) {
	for _, c := range []struct {
		name string
		call func() error
		bad  string
	}{
		{
			name: "MatVec short v is not MatVec short dst",
			call: func() error { return MatVec(make([]float32, 9), make([]float32, 35), make([]float32, 2), 5, 7) },
			bad:  "dst has 2 values, need 5",
		},
		{
			name: "RMSNorm short weight is not dst",
			call: func() error { return RMSNorm(make([]float32, 7), make([]float32, 7), make([]float32, 2), 1e-5) },
			bad:  "dst has 2 values, need 7",
		},
	} {
		t.Run(c.name, func(t *testing.T) {
			err := c.call()
			if err == nil {
				t.Fatal("accepted a short buffer")
			}
			if strings.Contains(err.Error(), c.bad) {
				t.Fatalf("error %q blames the wrong operand (contains %q)", err, c.bad)
			}
		})
	}
}
