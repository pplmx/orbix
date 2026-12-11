package gguf

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"unicode/utf8"
)

// This file generalises historical fixes in this package into properties over a domain
// instead of the single input each fix pinned. Every test names the commit whose rule it
// holds.

// TestHistoryQuantSizeBlockRule checks the two rules QuantType.Size has to obey for every
// registered format at once: only a whole number of blocks has an encoded length, and that
// length is the block count multiplied by the block's byte size, reported as unavailable
// rather than wrapped when the product no longer fits.
//
// Regression: 75f4c86 Size used integer division, so a 33-element Q4_0 tensor reported 18
// bytes and a 1-element one reported 0; a792d82 a saturated element count could still
// multiply to a negative byte length, which a bounds check trusts.
func TestHistoryQuantSizeBlockRule(t *testing.T) {
	for typ, info := range quantSizes {
		block, size := int64(info.block), int64(info.size)
		counts := []int64{0, 1, block - 1, block, block + 1, 2 * block, 3*block + 1,
			math.MaxInt64, math.MaxInt64 - 1, math.MaxInt64 / 2}
		for _, n := range counts {
			got, ok := typ.Size(n)
			wantOK := n%block == 0 && n/block <= math.MaxInt64/size
			if ok != wantOK {
				t.Errorf("%s.Size(%d) ok = %v, want %v (block %d, %d bytes per block)",
					typ, n, ok, wantOK, block, size)
				continue
			}
			if ok && got != n/block*size {
				t.Errorf("%s.Size(%d) = %d bytes, want %d blocks of %d bytes",
					typ, n, got, n/block, size)
			}
		}
	}
}

// TestHistoryTensorBounds checks the range test in TensorData for every offset around the
// end of the tensor data: the tensor is served exactly when its bytes are inside the file,
// a representable offset past the end is refused as "past end", and an offset that would
// become negative as int64 is refused as "too large" instead of being read from the wrong
// place.
//
// Regression: aaf0431 an offset of 2^64-1 became -1, which satisfied the old
// `start < 0 || start+n > size` check and read bytes from before the data section.
func TestHistoryTensorBounds(t *testing.T) {
	data := make([]byte, 64)
	for i := range data {
		data[i] = byte(i)
	}
	const elemBytes = 16 // four F32 values
	dir := t.TempDir()
	path := filepath.Join(dir, "bounds.gguf")

	offsets := []uint64{
		0, 1, elemBytes, 31, 32, uint64(len(data)) - elemBytes - 1, uint64(len(data)) - elemBytes,
		uint64(len(data)) - elemBytes + 1, 63, uint64(len(data)), 1 << 40, 1 << 62,
		math.MaxInt64, 1 << 63, math.MaxUint64,
	}
	for _, off := range offsets {
		file := buildFile(nil, []TensorInfo{{Name: "w", Dims: []uint64{4}, Type: F32, Offset: off}},
			32, data)
		if err := os.WriteFile(path, file, 0o644); err != nil {
			t.Fatal(err)
		}
		f, err := Read(bytes.NewReader(file))
		if err != nil {
			t.Fatalf("offset %d: Read: %v", off, err)
		}
		rc, err := f.TensorData(path, "w")
		if off > math.MaxInt64 {
			if err == nil {
				t.Errorf("offset %d was accepted; it casts negative as int64 and must be refused "+
					"as too large", off)
			} else if !strings.Contains(err.Error(), "too large") {
				t.Errorf("offset %d: error %q does not say the offset is too large", off, err)
			}
			continue
		}
		if off+elemBytes > uint64(len(data)) {
			if err == nil {
				t.Errorf("offset %d with %d bytes of payload was accepted", off, len(data))
			} else if !strings.Contains(err.Error(), "past end") {
				t.Errorf("offset %d: error %q does not say the tensor is past the end", off, err)
			}
			continue
		}
		if err != nil {
			t.Errorf("offset %d is inside the payload but was refused: %v", off, err)
			continue
		}
		got := make([]byte, elemBytes)
		if _, err := rc.Read(got); err != nil {
			t.Errorf("offset %d: read: %v", off, err)
		}
		if err := rc.Close(); err != nil {
			t.Errorf("offset %d: close: %v", off, err)
		}
		if !bytes.Equal(got, data[off:off+elemBytes]) {
			t.Errorf("offset %d returned %v, want %v", off, got, data[off:off+elemBytes])
		}
	}
}

// TestHistoryAlignmentRule checks the alignment rule over both sides: every whole alignment
// in the supported range lays the data section out at the next multiple of itself, and a
// fractional, non-positive, or too-large value is refused with the value in the message.
//
// Regression: 94a3515 general.alignment was read through float64 and converted with int64(),
// so 1.9 truncated to 1 (align(n, 1) is the identity) and uint32 max set the data section
// past the end of the file.
func TestHistoryAlignmentRule(t *testing.T) {
	data := make([]byte, 16)
	tensors := []TensorInfo{{Name: "w", Dims: []uint64{4}, Type: F32, Offset: 0}}
	alignments := []int64{1, 2, 3, 4, 7, 8, 16, 31, 32, 63, 64, 255, 256, 1024,
		maxAlignment / 2, maxAlignment}
	for _, a := range alignments {
		kvs := []kv{{"general.alignment", u32Val(uint32(a))}}
		// The same metadata and directory with no padding gives the end of the directory:
		// buildFile writes the data immediately after it when alignment is zero.
		unaligned := buildFile(kvs, tensors, 0, data)
		dirEnd := int64(len(unaligned) - len(data))
		file := buildFile(kvs, tensors, uint64(a), data)
		f, err := Read(bytes.NewReader(file))
		if err != nil {
			t.Errorf("alignment %d was refused: %v", a, err)
			continue
		}
		if f.Alignment != a {
			t.Errorf("alignment %d loaded as %d", a, f.Alignment)
		}
		want := dirEnd
		if rem := dirEnd % a; rem != 0 {
			want = dirEnd - rem + a
		}
		if f.TensorDataLoc != want {
			t.Errorf("alignment %d put the data at %d, want the next multiple of %d at or after "+
				"the directory end %d", a, f.TensorDataLoc, a, dirEnd)
		}
	}

	base := []kv{{"general.architecture", strVal("llama")}}
	invalid := []struct {
		name string
		v    Value
	}{
		{"a fraction", Value{Type: TypeFloat32, Float: float64(float32(1.9))}},
		{"zero", u32Val(0)},
		{"a negative whole number", Value{Type: TypeFloat32, Float: -32}},
		{"one past the limit", u32Val(maxAlignment + 1)},
		{"uint32 max", u32Val(math.MaxUint32)},
		{"NaN", Value{Type: TypeFloat32, Float: math.NaN()}},
		{"infinity", Value{Type: TypeFloat32, Float: math.Inf(1)}},
	}
	for _, c := range invalid {
		kvs := append(append([]kv{}, base...), kv{"general.alignment", c.v})
		_, err := Read(bytes.NewReader(buildFile(kvs, nil, 0, nil)))
		if err == nil {
			t.Errorf("%s: alignment was accepted", c.name)
			continue
		}
		if !strings.Contains(err.Error(), "general.alignment") {
			t.Errorf("%s: error %q does not name the key", c.name, err)
		}
		// The message has to carry the number, because the file that produced it has many
		// metadata values and the caller cannot tell which one was refused otherwise.
		raw := c.v.Float
		if c.v.Type.isInteger() {
			raw = float64(c.v.Uint)
		}
		if !strings.Contains(err.Error(), fmt.Sprint(raw)) {
			t.Errorf("%s: error %q does not name the value %v", c.name, err, raw)
		}
	}
}

// TestHistoryDuplicateMetadataKeys checks that a file declaring one key twice is refused and
// that the same key appearing once loads, for keys of different shapes and every duplicate
// position.
//
// Regression: 5f74172 a later value silently replaced an earlier one, so a generator could
// change what a reader believed without anything saying the file had disagreed with itself.
func TestHistoryDuplicateMetadataKeys(t *testing.T) {
	keys := []string{"general.architecture", "llama.context_length", "", "x.y", "ключ"}
	unique := func(key string) []kv {
		return []kv{
			{key, strVal("first")},
			{"general.name", strVal("n")},
			{"llama.block_count", u32Val(1)},
		}
	}
	for _, key := range keys {
		kvs := unique(key)
		f, err := Read(bytes.NewReader(buildFile(kvs, nil, 0, nil)))
		if err != nil {
			t.Errorf("key %q: distinct keys were refused: %v", key, err)
		} else if f.MetadataCount() != len(kvs) {
			t.Errorf("key %q: MetadataCount = %d, want %d", key, f.MetadataCount(), len(kvs))
		} else if v, ok := f.Get[string](key); !ok || v != "first" {
			t.Errorf("key %q: value = %q, %v; want %q", key, v, ok, "first")
		}

		for at := 1; at <= 3; at++ {
			dup := append(append([]kv{}, kvs[:at]...), kv{key, strVal("second")})
			dup = append(dup, kvs[at:]...)
			_, err := Read(bytes.NewReader(buildFile(dup, nil, 0, nil)))
			if err == nil {
				t.Errorf("key %q duplicated at entry %d was accepted", key, at)
				continue
			}
			for _, want := range []string{"duplicate", strconv.Quote(key), "entry " + strconv.Itoa(at)} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("key %q at entry %d: error %q does not name %q", key, at, err, want)
				}
			}
		}
	}
}

// readMetadata builds a file with one metadata entry named "v" and parses it through Read,
// so the conversions are exercised on the Value the parser produces rather than a hand-built
// one.
func readMetadata(t *testing.T, v Value) *File {
	t.Helper()
	f, err := Read(bytes.NewReader(buildFile([]kv{{"v", v}}, nil, 0, nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	return f
}

// TestHistoryIntegerConversions checks the three integer-conversion rules that were fixed
// together: a value read into int or float must be the value the file holds, a uint64 above
// MaxInt64 must survive a read at its own type, and a float outside int64's range must be
// refused rather than converted through Go's implementation-defined overflow.
//
// Regression: 811fb33 intAs asserted the int64 value directly to T, so Get[int] failed on
// every integer key; 9953637 every unsigned source was routed through int64, so Get[uint64]
// rejected the top half of its range; b5564a2 int64(1e300) is MinInt64 on amd64, which
// intAs then accepted.
func TestHistoryIntegerConversions(t *testing.T) {
	// 811fb33: the destinations that were not reached by the old table.
	bySource := []struct {
		name string
		v    Value
		val  int64
	}{
		{"int32", i32Val(288), 288},
		{"int64", Value{Type: TypeInt64, Int: math.MinInt64, Num: float64(math.MinInt64)}, math.MinInt64},
		{"uint32", u32Val(288), 288},
		{"uint8", Value{Type: TypeUint8, Uint: 200, Num: 200}, 200},
	}
	for _, c := range bySource {
		f := readMetadata(t, c.v)
		if got, ok := f.Get[int]("v"); !ok || int64(got) != c.val {
			t.Errorf("Get[int] of a %s value = (%d, %v), want (%d, true)", c.name, got, ok, c.val)
		}
		if got, ok := f.Get[float64]("v"); !ok || got != float64(c.val) {
			t.Errorf("Get[float64] of a %s value = (%g, %v), want (%g, true)",
				c.name, got, ok, float64(c.val))
		}
		if got, ok := f.Get[float32]("v"); !ok || got != float32(c.val) {
			t.Errorf("Get[float32] of a %s value = (%g, %v), want (%g, true)",
				c.name, got, ok, float32(c.val))
		}
	}

	// 9953637: the top half of uint64 is representable at its own type and nowhere signed.
	unsigned := []uint64{math.MaxUint32, 1 << 63, math.MaxInt64, math.MaxUint64}
	for _, u := range unsigned {
		f := readMetadata(t, Value{Type: TypeUint64, Uint: u, Num: float64(u)})
		if got, ok := f.Get[uint64]("v"); !ok || got != u {
			t.Errorf("Get[uint64] of stored %d = (%d, %v), want (%d, true)", u, got, ok, u)
		}
		wantSigned := u <= math.MaxInt64
		if got, ok := f.Get[int64]("v"); ok != wantSigned {
			t.Errorf("Get[int64] of stored %d ok = %v, want %v", u, ok, wantSigned)
		} else if ok && int64(u) != got {
			t.Errorf("Get[int64] of stored %d = %d", u, got)
		}
		want32 := u <= math.MaxUint32
		if got, ok := f.Get[uint32]("v"); ok != want32 {
			t.Errorf("Get[uint32] of stored %d ok = %v, want %v", u, ok, want32)
		} else if ok && uint32(u) != got {
			t.Errorf("Get[uint32] of stored %d = %d", u, got)
		}
	}

	// b5564a2: a float source is an integer destination only when integral and in range.
	const twoTo63 = 9223372036854775808.0
	floats := []struct {
		f      float64
		wantOK bool
	}{
		{0, true}, {3, true}, {-7, true}, {3.5, false}, {math.NaN(), false},
		{math.Inf(1), false}, {math.Inf(-1), false}, {1e300, false}, {-1e300, false},
		{math.MaxFloat64, false}, {twoTo63, false}, {-twoTo63, true}, {twoTo63 - 1024, true},
	}
	for _, c := range floats {
		f := readMetadata(t, Value{Type: TypeFloat64, Float: c.f})
		got, ok := f.Get[int64]("v")
		if ok != c.wantOK {
			t.Errorf("Get[int64] of float %g ok = %v, want %v", c.f, ok, c.wantOK)
			continue
		}
		if ok && got != int64(c.f) {
			t.Errorf("Get[int64] of float %g = %d", c.f, got)
		}
	}
}

// The tests below are the second pass over the first round's "covered" rows: each fix had
// one hand-written regression case, and these state the rule over a generated domain.

// TestHistoryMissingTensorWrapsErrNoTensor checks that a missing tensor is reported through
// the exported sentinel for any name a caller can supply, while a tensor the file does have
// is still served.
//
// Regression: a47f84a the sentinel was declared and never returned -- the missing-tensor
// path formatted a fresh error -- so a caller could not tell "this file has no such tensor"
// from "this file is corrupt". The input family is the name, including the empty string and
// names that need quoting in the message.
func TestHistoryMissingTensorWrapsErrNoTensor(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path, sampleModel(), 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}

	missing := []string{"", "w", "absent", "üñï", `q"uote`, "a\nb", strings.Repeat("x", 300)}
	for _, name := range missing {
		if _, ok := f.Tensor(name); ok {
			t.Errorf("Tensor(%q) reported the name present", name)
		}
		_, err := f.TensorData(path, name)
		if err == nil {
			t.Errorf("TensorData(%q) succeeded", name)
			continue
		}
		if !errors.Is(err, ErrNoTensor) {
			t.Errorf("TensorData(%q) error %q does not wrap ErrNoTensor", name, err)
		}
		if !strings.Contains(err.Error(), "no tensor named") {
			t.Errorf("TensorData(%q) error %q does not say the name is missing", name, err)
		}
		if !strings.Contains(err.Error(), strconv.Quote(name)) {
			t.Errorf("TensorData(%q) error %q does not quote the name asked for", name, err)
		}
	}

	for _, name := range []string{"token_embd.weight", "blk.0.attn_q.weight"} {
		ti, ok := f.Tensor(name)
		if !ok {
			t.Errorf("Tensor(%q) reported the sample's own tensor missing", name)
			continue
		}
		rc, err := f.TensorData(path, name)
		if err != nil {
			t.Errorf("TensorData(%q): %v", name, err)
			continue
		}
		n, ok := ti.Bytes()
		if !ok {
			t.Errorf("Bytes(%q) reported no size", name)
		}
		got, err := io.ReadAll(rc)
		_ = rc.Close()
		if err != nil || int64(len(got)) != n {
			t.Errorf("TensorData(%q) read %d bytes, %v; want %d", name, len(got), err, n)
		}
	}
}

// TestHistoryUTF8ValidityDecidesMetadataString checks the rule GGUF states and the parser
// now enforces: a metadata string is accepted exactly when its bytes are valid UTF-8, and a
// valid value is handed back byte-for-byte (NUL included).
//
// Regression: a4a9e6a nothing checked, so a file carrying {0xff,0xfe,0x41} parsed cleanly
// and inspect --json reported "\ufffd\ufffdA". The input family is every byte string up to
// three bytes over an alphabet that reaches a lone continuation byte, truncated sequences,
// overlong forms, a surrogate encoding and a valid four-byte lead.
func TestHistoryUTF8ValidityDecidesMetadataString(t *testing.T) {
	check := func(b []byte) {
		t.Helper()
		file := buildFile([]kv{{"s", Value{Type: TypeString, Str: string(b)}}}, nil, 0, nil)
		f, err := Read(bytes.NewReader(file))
		if utf8.Valid(b) {
			if err != nil {
				t.Errorf("valid UTF-8 % x was refused: %v", b, err)
				return
			}
			if got, ok := f.Get[string]("s"); !ok || got != string(b) {
				t.Errorf("Get[string] of % x = %q, %v; want the bytes back", b, got, ok)
			}
			return
		}
		if err == nil {
			t.Errorf("invalid UTF-8 % x was accepted", b)
			return
		}
		if !strings.Contains(err.Error(), "UTF-8") {
			t.Errorf("error for % x = %q, want it to name UTF-8", b, err)
		}
	}

	alphabet := []byte{0x00, 'A', 0x7F, 0x80, 0xBF, 0xC2, 0xA9, 0xE4, 0x9F, 0xF0, 0x98, 0x80, 0xFF}
	var walk func(prefix []byte, left int)
	walk = func(prefix []byte, left int) {
		if left == 0 {
			check(prefix)
			return
		}
		for _, c := range alphabet {
			walk(append(prefix, c), left-1)
		}
	}
	for n := 0; n <= 3; n++ {
		walk(nil, n)
	}
	for _, b := range [][]byte{
		[]byte("é"), []byte("中"), []byte("😀"), []byte("a\x00b"),
		{0xC0, 0x80}, {0xED, 0xA0, 0x80}, {0xF0, 0x9F, 0x98},
	} {
		check(b)
	}
}

// TestHistoryArrayElementTypeIsNeverAnArray checks the format's one-level rule over every
// metadata value type: an array element may be any type except array.
//
// Regression: 2f2a638 an array whose element type was itself an array was read into a shape
// the rest of the package has no meaning for, and GetArray then reported the key as absent.
// Enumerating every ValueType is the whole input domain of the guard.
func TestHistoryArrayElementTypeIsNeverAnArray(t *testing.T) {
	elem := func(vt ValueType) Value {
		switch vt {
		case TypeUint8, TypeUint16, TypeUint32, TypeUint64:
			return Value{Type: vt, Uint: 7, Num: 7}
		case TypeInt8, TypeInt16, TypeInt32, TypeInt64:
			return Value{Type: vt, Int: -7, Num: -7}
		case TypeFloat32, TypeFloat64:
			return Value{Type: vt, Float: 1.5, Num: 1.5}
		case TypeBool:
			return Value{Type: vt, Bool: true}
		case TypeString:
			return Value{Type: vt, Str: "x"}
		case TypeArray:
			return Value{Type: TypeArray, ElemType: TypeUint8,
				Array: []Value{{Type: TypeUint8, Uint: 1, Num: 1}}}
		default:
			t.Fatalf("no sample value for %v", vt)
			return Value{}
		}
	}
	for vt := TypeUint8; vt <= TypeFloat64; vt++ {
		file := buildFile([]kv{{"a", Value{Type: TypeArray, ElemType: vt,
			Array: []Value{elem(vt)}}}}, nil, 0, nil)
		f, err := Read(bytes.NewReader(file))
		if vt == TypeArray {
			if err == nil {
				t.Errorf("Read accepted an array whose element type is %v", vt)
			} else if !strings.Contains(err.Error(), "array of arrays") {
				t.Errorf("error %q does not name the nesting as the problem", err)
			}
			continue
		}
		if err != nil {
			t.Errorf("Read refused a flat array of %v: %v", vt, err)
			continue
		}
		v, ok := f.Metadata["a"]
		if !ok || v.ElemType != vt || len(v.Array) != 1 {
			t.Errorf("array of %v read back as ElemType=%v, %d elements (ok=%v)",
				vt, v.ElemType, len(v.Array), ok)
		}
	}
}
