package quant

import (
	"bytes"
	"encoding/binary"
	"math"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
)

// q8_0Tensor returns a two-block Q8_0 tensor's bytes and the values it decodes to. The scale is
// 0.25, so the decoded values are whole multiples of a quarter and can be asserted exactly.
func q8_0Tensor() (raw []byte, values []float32) {
	raw = make([]byte, 2*34)
	values = make([]float32, 64)
	for b := range 2 {
		binary.LittleEndian.PutUint16(raw[b*34:], 0x3400) // fp16 0.25
		for j := range 32 {
			code := int8((b*32 + j) % 9)
			raw[b*34+2+j] = byte(code)
			values[b*32+j] = float32(code) * 0.25
		}
	}
	return raw, values
}

// TestTensorRawHandsBackTheEncodedBytes pins the new read path: it must return exactly what the
// file stores, with the directory entry, and decoding those bytes must give what Tensor does.
//
// The two are separate entry points for the same tensor, so a one-byte difference in the read
// window would be invisible to Tensor (which re-derives its own) and fatal to a fused kernel.
func TestTensorRawHandsBackTheEncodedBytes(t *testing.T) {
	raw, _ := q8_0Tensor()
	f32 := []float32{1.5, -2, 0.25}
	var data []byte
	data = append(data, raw...)
	for _, v := range f32 {
		var tmp [4]byte
		binary.LittleEndian.PutUint32(tmp[:], math.Float32bits(v))
		data = append(data, tmp[:]...)
	}
	path := writeModel(t, []gguf.TensorInfo{
		{Name: "w", Dims: []uint64{32, 2}, Type: gguf.Q8_0, Offset: 0},
		{Name: "b", Dims: []uint64{3}, Type: gguf.F32, Offset: uint64(len(raw))},
	}, data)

	l, err := OpenLoader(path)
	if err != nil {
		t.Fatalf("OpenLoader: %v", err)
	}
	defer func() { _ = l.Close() }()

	got, err := l.TensorRaw("w")
	if err != nil {
		t.Fatalf("TensorRaw: %v", err)
	}
	if got.Info.Type != gguf.Q8_0 {
		t.Errorf("Info.Type = %s, want Q8_0", got.Info.Type)
	}
	if len(got.Info.Dims) != 2 || got.Info.Dims[0] != 32 || got.Info.Dims[1] != 2 {
		t.Errorf("Info.Dims = %v, want [32 2]", got.Info.Dims)
	}
	if !bytes.Equal(got.Bytes, raw) {
		t.Fatalf("TensorRaw returned %d bytes that differ from the file's %d", len(got.Bytes), len(raw))
	}
	// The same bytes through the ordinary entry point must decode to the values the block
	// layout says; that ties the raw read to the decoder the fused path calls.
	values, err := l.Tensor("w")
	if err != nil {
		t.Fatalf("Tensor: %v", err)
	}
	if len(values) != 64 {
		t.Fatalf("Tensor returned %d values, want 64", len(values))
	}
	want := make([]float32, 64)
	if err := Decode(gguf.Q8_0, got.Bytes, want); err != nil {
		t.Fatalf("Decode: %v", err)
	}
	for i := range want {
		if values[i] != want[i] {
			t.Fatalf("Tensor value %d = %v, Decode of the raw bytes = %v", i, values[i], want[i])
		}
	}
}

// TestTensorRawRefusesBadEntries covers the two refusals TensorRaw shares with Tensor: an unknown
// name and a zero-element tensor. Both are reported with the name, because a file with one bad
// entry usually has more.
func TestTensorRawRefusesBadEntries(t *testing.T) {
	path := writeModel(t, []gguf.TensorInfo{
		{Name: "empty", Dims: []uint64{0, 4}, Type: gguf.F32, Offset: 0},
	}, nil)
	l, err := OpenLoader(path)
	if err != nil {
		t.Fatalf("OpenLoader: %v", err)
	}
	defer func() { _ = l.Close() }()

	if _, err := l.TensorRaw("missing"); err == nil {
		t.Error("TensorRaw accepted an unknown name")
	} else if !strings.Contains(err.Error(), "missing") {
		t.Errorf("error %q does not name the tensor", err)
	}
	if _, err := l.TensorRaw("empty"); err == nil {
		t.Error("TensorRaw accepted a zero-element tensor")
	} else if !strings.Contains(err.Error(), "empty") {
		t.Errorf("error %q does not name the tensor", err)
	}
}

// TestPreloadEachConvertsInsideTheWorker pins the property the quantized loader relies on: the
// conversion runs while the tensor is in flight, not after every name has been read. A caller
// that only got the map afterwards could not decide to keep one tensor and widen the next without
// holding both representations of the whole file.
func TestPreloadEachConvertsInsideTheWorker(t *testing.T) {
	raw, _ := q8_0Tensor()
	path := writeModel(t, []gguf.TensorInfo{
		{Name: "a", Dims: []uint64{32, 2}, Type: gguf.Q8_0, Offset: 0},
	}, raw)
	l, err := OpenLoader(path)
	if err != nil {
		t.Fatalf("OpenLoader: %v", err)
	}
	defer func() { _ = l.Close() }()

	type converted struct {
		name string
		typ  gguf.QuantType
		n    int
	}
	got, err := PreloadEach(l, []string{"a"}, 2, func(name string, raw RawTensor) (converted, error) {
		return converted{name: name, typ: raw.Info.Type, n: len(raw.Bytes)}, nil
	})
	if err != nil {
		t.Fatalf("PreloadEach: %v", err)
	}
	c, ok := got["a"]
	if !ok {
		t.Fatalf("PreloadEach returned %d entries, no key %q", len(got), "a")
	}
	if c.name != "a" || c.typ != gguf.Q8_0 || c.n != 68 {
		t.Errorf("converted = %+v, want name a, type Q8_0, 68 bytes", c)
	}
	// A failed read must surface, not leave a partial map the caller might use.
	if _, err := PreloadEach(l, []string{"a", "missing"}, 2, func(_ string, _ RawTensor) (int, error) {
		return 0, nil
	}); err == nil {
		t.Error("PreloadEach accepted a name the file does not carry")
	}
}

// TestDotRowMatchesDecodeThenDot is the new row routine's whole contract: it must be a
// bit-identical rewrite of decoding the row and running the scalar dot loop, not a faster
// approximation.
//
// The check is float32 bit equality because the routine exists to save a call and a scratch
// write, and every way of doing that -- interleaving the nibble halves, multiplying by the block
// scale after the sum -- moves the last bits. A tolerance here would accept exactly the change
// the fused path may not make.
func TestDotRowMatchesDecodeThenDot(t *testing.T) {
	cases := []struct {
		name string
		typ  gguf.QuantType
		raw  []byte
		cols int
	}{
		{"Q4_0", gguf.Q4_0, q4_0BlockForTest(7), 256},
		{"Q8_0", gguf.Q8_0, q8_0BlockForTest(9), 256},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			codec, ok := BlockCodecFor(tc.typ)
			if !ok || codec.DotRow == nil {
				t.Fatalf("%s has no row dot product", tc.name)
			}
			want := make([]float32, tc.cols)
			if err := Decode(tc.typ, tc.raw, want); err != nil {
				t.Fatalf("Decode: %v", err)
			}
			// Full-mantissa values on purpose: values that are exact dyadic fractions make
			// every partial sum exactly representable, and then no reordering can change a
			// bit -- a test built from them would pass against a wrong accumulation order.
			// Several vectors, because a single one can happen to sum to the same bits under a
			// reordering.
			for trial := range 4 {
				v := make([]float32, tc.cols)
				for i := range v {
					v[i] = float32(math.Sin(float64(i)*(1.3+0.17*float64(trial)))) * 0.7
				}
				var reference float32
				for i := range want {
					reference += want[i] * v[i]
				}
				got := codec.DotRow(tc.raw, v)
				if want, gotBits := math.Float32bits(reference), math.Float32bits(got); want != gotBits {
					t.Fatalf("trial %d: DotRow = %v (bits %#x), decode-then-dot = %v (bits %#x)",
						trial, got, gotBits, reference, want)
				}
			}
		})
	}
}

// TestDotRows4MatchesDotRow is the four-row routine's contract: four accumulators in one loop
// must produce exactly the four bits that four separate row products produce.
//
// The comparison is per row, because the point of the routine is instruction-level parallelism:
// it may interleave the four rows' additions but it may not change any one row's order. A test
// that only checked a combined value would accept an implementation that mixed the rows.
func TestDotRows4MatchesDotRow(t *testing.T) {
	cases := []struct {
		name string
		typ  gguf.QuantType
		raw  func(seed uint32) []byte
		cols int
	}{
		{"Q4_0", gguf.Q4_0, q4_0BlockForTest, 256},
		{"Q8_0", gguf.Q8_0, q8_0BlockForTest, 256},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			codec, ok := BlockCodecFor(tc.typ)
			if !ok || codec.DotRow == nil || codec.DotRow4 == nil {
				t.Fatalf("%s has no four-row dot product", tc.name)
			}
			rows := [4][]byte{tc.raw(11), tc.raw(23), tc.raw(37), tc.raw(41)}
			for trial := range 4 {
				v := make([]float32, tc.cols)
				for i := range v {
					v[i] = float32(math.Sin(float64(i)*(1.7+0.21*float64(trial)))) * 0.6
				}
				s0, s1, s2, s3 := codec.DotRow4(rows[0], rows[1], rows[2], rows[3], v)
				got := [4]float32{s0, s1, s2, s3}
				for r := range 4 {
					want := codec.DotRow(rows[r], v)
					if math.Float32bits(got[r]) != math.Float32bits(want) {
						t.Fatalf("trial %d row %d: DotRow4 = %v (bits %#x), DotRow = %v (bits %#x)",
							trial, r, got[r], math.Float32bits(got[r]), want, math.Float32bits(want))
					}
				}
			}
		})
	}
}

// q4_0BlockForTest returns eight Q4_0 blocks whose scale is maxAbs/7 rounded to fp16 -- not a
// power of two -- and whose nibbles vary per byte. The non-exact scale is deliberate: a scale of
// 0.0625 would make every decoded weight an exact binary fraction and hide a wrong accumulation
// order.
func q4_0BlockForTest(seed uint32) []byte {
	const blockBytes = 18
	const blocks = 8
	raw := make([]byte, blocks*blockBytes)
	state := seed | 1
	// 0x34CD is fp16 0.0750122..., not a dyadic rational.
	for b := range blocks {
		off := b * blockBytes
		binary.LittleEndian.PutUint16(raw[off:], 0x34CD)
		for j := range 16 {
			state ^= state << 13
			state ^= state >> 17
			state ^= state << 5
			raw[off+2+j] = byte(state)
		}
	}
	return raw
}

// q8_0BlockForTest returns eight Q8_0 blocks with the same non-dyadic scale and signed codes.
func q8_0BlockForTest(seed uint32) []byte {
	const blockBytes = 34
	const blocks = 8
	raw := make([]byte, blocks*blockBytes)
	state := seed | 1
	for b := range blocks {
		off := b * blockBytes
		binary.LittleEndian.PutUint16(raw[off:], 0x34CD)
		for j := range 32 {
			state ^= state << 13
			state ^= state >> 17
			state ^= state << 5
			raw[off+2+j] = byte(int8(state))
		}
	}
	return raw
}
