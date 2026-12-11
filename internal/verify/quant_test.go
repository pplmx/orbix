package verify

import (
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/quant"
)

// namedQuantTypes enumerates every QuantType this build can name, by probing the exported
// String method over 0..255. The range is the completeness boundary: every ggml type id
// this repository defines is at most 41, so 256 is wide enough with room to spare, and a
// named id above 127 would fail the test rather than be silently missed.
func namedQuantTypes(t *testing.T) []gguf.QuantType {
	t.Helper()
	var out []gguf.QuantType
	for i := 0; i <= 255; i++ {
		q := gguf.QuantType(i)
		name := q.String()
		if name == "QuantType("+strconv.Itoa(i)+")" {
			continue
		}
		if i >= 128 {
			t.Errorf("type id %d is named %q above the scanned range's documented bound", i, name)
		}
		out = append(out, q)
	}
	if len(out) == 0 {
		t.Fatal("no named quantization types found; the probe would pass without checking anything")
	}
	return out
}

// TestQuantDecodeBlockAccounting is invariant Q1.
//
// Domain: every named QuantType in this build, block counts 0..4, and each of the three
// wrong byte lengths around the required one. For every point the check is complete: a
// decode whose dst is not a whole number of blocks, or whose src is one byte short or
// long, must be an error, and the error must be returned before dst is written. The
// successful decode must fill exactly len(dst) values and consume exactly the byte count
// gguf's size table predicts, which is what ties the codec table to the file reader.
func TestQuantDecodeBlockAccounting(t *testing.T) {
	types := namedQuantTypes(t)
	supported := 0
	for _, q := range types {
		t.Run(q.String(), func(t *testing.T) {
			block, ok := q.BlockSize()
			if !ok {
				t.Fatalf("named type has no block size")
			}
			if block <= 0 {
				t.Fatalf("block size %d", block)
			}
			perBlock, ok := q.Size(int64(block))
			if !ok {
				t.Fatalf("block size %d cannot be sized", block)
			}
			if !quant.Supported(q) {
				// Named but not decodable is a legitimate state (Q8_1, the I-quants,
				// and the integer types are named so a file can report them). The one
				// property that must hold is that the refusal names the type.
				err := quant.Decode(q, make([]byte, perBlock), make([]float32, block))
				if err == nil {
					t.Fatalf("unsupported type decoded without an error")
				}
				if !strings.Contains(err.Error(), q.String()) {
					t.Fatalf("refusal %q does not name type %s", err, q)
				}
				return
			}
			supported++
			for k := 0; k <= 4; k++ {
				n := k * block
				want, ok := q.Size(int64(n))
				if !ok {
					t.Fatalf("d %d: Size refused a whole number of blocks", n)
				}
				if want != int64(k)*perBlock {
					t.Fatalf("%d elements: Size = %d, want %d x %d", n, want, k, perBlock)
				}
				dst := make([]float32, n)
				for i := range dst {
					dst[i] = float32(math.NaN())
				}
				if err := quant.Decode(q, make([]byte, want), dst); err != nil {
					t.Fatalf("d %d: Decode: %v", n, err)
				}
				for i, v := range dst {
					// A zeroed source cannot legitimately decode to a NaN, so a NaN
					// left in place is an element the codec never wrote.
					if math.IsNaN(float64(v)) {
						t.Fatalf("d %d: element %d was never written", n, i)
					}
				}
				if k == 0 {
					continue
				}

				sentinel := make([]float32, n)
				for i := range sentinel {
					sentinel[i] = 12345
				}
				before := slices.Clone(sentinel)
				if err := quant.Decode(q, make([]byte, want-1), sentinel); err == nil {
					t.Fatalf("d %d: short src accepted", n)
				}
				if !slices.Equal(sentinel, before) {
					t.Fatalf("d %d: dst written on a short-src error", n)
				}

				for i := range sentinel {
					sentinel[i] = 12345
				}
				if err := quant.Decode(q, make([]byte, want+1), sentinel); err == nil {
					t.Fatalf("d %d: long src accepted", n)
				}
				if !slices.Equal(sentinel, before) {
					t.Fatalf("d %d: dst written on a long-src error", n)
				}

				// One element past a block boundary. For a block of one element the
				// count is still whole and this is an ordinary decode; for every larger
				// block the byte count for a partial block does not exist, so the only
				// correct answer is the multiple-of-block error.
				odd := make([]float32, n+1)
				err := quant.Decode(q, make([]byte, want+perBlock), odd)
				if block == 1 {
					if err != nil {
						t.Fatalf("d %d+1: single-element block refused: %v", n, err)
					}
				} else if err == nil {
					t.Fatalf("d %d+1: partial block accepted", n)
				}
			}
			// The byte count must not wrap for a huge element count.
			if _, ok := q.Size(math.MaxInt64); ok && block != 1 {
				t.Errorf("Size accepted MaxInt64 elements, whose byte count cannot be addressed")
			}
		})
	}
	if supported == 0 {
		t.Fatal("no decodable types found")
	}
	t.Logf("checked %d named types, %d decodable", len(types), supported)
}

// TestQuantDecodeRejectsUnknownType checks the documented behaviour of a type outside the
// probe range: the error names the type rather than guessing a layout.
func TestQuantDecodeRejectsUnknownType(t *testing.T) {
	err := quant.Decode(gguf.QuantType(9999), nil, nil)
	if err == nil {
		t.Fatal("unknown type decoded without an error")
	}
	if got := err.Error(); !strings.Contains(got, "9999") || !strings.Contains(got, "cannot decode") {
		t.Errorf("error %q does not name the type", got)
	}
}
