package quant

import (
	"math"
	"strconv"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
)

// This file turns historical fixes in this package into properties over the whole codec
// table rather than over the one format each fix happened to use.

// TestHistoryDecodeLengthRule checks Decode's two length rules for every codec: elements
// must come in whole blocks, and the source must hold exactly the bytes those blocks encode.
//
// Regression: 3a12036 an element count that is not a block multiple was reported as an
// unsupported type; 75f4c86 Size silently floored it. The block rule is now stated where the
// length is computed, and Decode's
// own byte-count check is its complement. The numbers in the messages matter because they are
// what tells a caller whether the shape or the buffer is wrong.
func TestHistoryDecodeLengthRule(t *testing.T) {
	for typ, c := range codecs {
		// A valid call first: a check satisfied by refusing everything would be no check.
		dst := make([]float32, 2*c.block)
		src := make([]byte, 2*c.size)
		for i := range src {
			src[i] = byte(i*13 + 5)
		}
		if err := Decode(typ, src, dst); err != nil {
			t.Errorf("%s: Decode of %d blocks failed: %v", typ, 2, err)
			continue
		}

		// A destination that is not a whole number of blocks.
		if c.block > 1 {
			bad := make([]float32, 2*c.block+1)
			err := Decode(typ, nil, bad)
			if err == nil {
				t.Errorf("%s: Decode accepted %d elements, not a multiple of %d", typ, len(bad), c.block)
			} else {
				for _, want := range []string{typ.String(), strconv.Itoa(len(bad)),
					strconv.Itoa(c.block)} {
					if !strings.Contains(err.Error(), want) {
						t.Errorf("%s: partial-block error %q does not name %q", typ, err, want)
					}
				}
			}
		}

		// Source lengths one byte either side of the exact size.
		want := len(dst) / c.block * c.size
		for _, n := range []int{want - 1, want + 1} {
			err := Decode(typ, make([]byte, n), dst)
			if err == nil {
				t.Errorf("%s: Decode accepted %d source bytes, want exactly %d", typ, n, want)
				continue
			}
			for _, token := range []string{typ.String(), strconv.Itoa(want), strconv.Itoa(n)} {
				if !strings.Contains(err.Error(), token) {
					t.Errorf("%s: source-length error %q does not name %q", typ, err, token)
				}
			}
		}
	}
}

// TestHistoryDecodeNamesWhatItSupports checks the unsupported-type message on both paths that
// can produce it: a caller that skipped Supported, and a loader that reads a tensor whose
// type this build cannot decode.
//
// Regression: 19f23ce Decode's message named neither the tensor it was given nor the formats
// the build does support, so a caller had nowhere to switch to; fcfa532 the loader sized,
// allocated, and read the whole tensor before finding out it could not decode it.
func TestHistoryDecodeNamesWhatItSupports(t *testing.T) {
	supported := supportedList()
	for q := range 256 {
		typ := gguf.QuantType(q)
		if Supported(typ) {
			continue
		}
		block, sized := typ.BlockSize()
		if !sized {
			continue // not a format gguf knows either; Size refuses it before a decoder is asked
		}
		err := Decode(typ, nil, nil)
		if err == nil {
			t.Errorf("Decode(%s) succeeded for an unsupported type", typ)
			continue
		}
		for _, want := range []string{typ.String(), supported} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("Decode(%s) error %q does not name %q", typ, err, want)
			}
		}

		// The loader path: a directory entry for this type inside an otherwise empty file
		// must fail on the type before the read, so the message says what the build supports
		// rather than reporting a short read.
		path := writeModel(t, []gguf.TensorInfo{{Name: "w", Dims: []uint64{uint64(block)}, Type: typ}}, nil)
		l, err := OpenLoader(path)
		if err != nil {
			t.Fatalf("OpenLoader: %v", err)
		}
		_, err = l.Tensor("w")
		closeLoader(t, l)
		if err == nil {
			t.Errorf("Tensor(%s) accepted a type this build cannot decode", typ)
			continue
		}
		for _, want := range []string{"w", typ.String(), "it decodes", supported} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("Tensor(%s) error %q does not name %q", typ, err, want)
			}
		}
	}
}

// TestHistoryTensorIntoAgreesWithTensor checks that the allocation-free accessor is the same
// accessor: every tensor Tensor decodes, TensorInto fills with bit-identical values, and every
// tensor Tensor refuses for being malformed, TensorInto refuses for the same reason.
//
// Regression: d958053 TensorInto compared len(dst) against N without checking N first, so a
// zero-dimension tensor (N == 0) was accepted by an empty destination while Tensor refused it;
// 3a12036 the malformed shape had to be named as such rather than as a buffer of the wrong
// size.
func TestHistoryTensorIntoAgreesWithTensor(t *testing.T) {
	var tensors []gguf.TensorInfo
	var data []byte
	offset := 0
	for typ, c := range codecs {
		n := uint64(2 * c.block)
		tensors = append(tensors, gguf.TensorInfo{
			Name: typ.String(), Dims: []uint64{n}, Type: typ, Offset: uint64(offset),
		})
		for range 2 * c.size {
			data = append(data, byte(len(data)*17+3))
		}
		offset += 2 * c.size
	}
	path := writeModel(t, tensors, data)
	l, err := OpenLoader(path)
	if err != nil {
		t.Fatalf("OpenLoader: %v", err)
	}
	defer closeLoader(t, l)

	for typ, c := range codecs {
		name := typ.String()
		got, err := l.Tensor(name)
		if err != nil {
			t.Errorf("Tensor(%s): %v", name, err)
			continue
		}
		dst := make([]float32, len(got))
		if err := l.TensorInto(name, dst); err != nil {
			t.Errorf("TensorInto(%s): %v", name, err)
			continue
		}
		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(dst[i]) {
				t.Errorf("%s element %d: Tensor = %v, TensorInto = %v", name, i, got[i], dst[i])
				break
			}
		}
		if err := l.TensorInto(name, dst[:len(dst)-1]); err == nil {
			t.Errorf("TensorInto(%s) accepted a destination one element short", name)
		} else if !strings.Contains(err.Error(), strconv.Itoa(c.block*2)) &&
			!strings.Contains(err.Error(), strconv.Itoa(len(dst)-1)) {
			t.Errorf("TensorInto(%s) short-buffer error %q does not state the counts", name, err)
		}
	}

	// A zero-dimension tensor has N == 0, which an empty destination satisfies.
	emptyPath := writeModel(t, []gguf.TensorInfo{
		{Name: "empty", Dims: []uint64{0, 4}, Type: gguf.F32},
	}, nil)
	empty, err := OpenLoader(emptyPath)
	if err != nil {
		t.Fatalf("OpenLoader: %v", err)
	}
	defer closeLoader(t, empty)
	_, tensorErr := empty.Tensor("empty")
	intoErr := empty.TensorInto("empty", nil)
	if tensorErr == nil {
		t.Fatal("Tensor accepted a zero-element tensor, so this comparison proves nothing")
	}
	if intoErr == nil {
		t.Fatal("TensorInto accepted a tensor Tensor refuses")
	}
	for _, want := range []string{"invalid element count", "0"} {
		if !strings.Contains(intoErr.Error(), want) {
			t.Errorf("TensorInto's error %q does not name %q; it has to say the shape is malformed "+
				"rather than that the buffer is", intoErr, want)
		}
	}

	// A quantized tensor that is not a whole number of blocks is a shape error, not a type one.
	oddPath := writeModel(t, []gguf.TensorInfo{
		{Name: "odd", Dims: []uint64{33}, Type: gguf.Q4_0},
	}, nil)
	odd, err := OpenLoader(oddPath)
	if err != nil {
		t.Fatalf("OpenLoader: %v", err)
	}
	defer closeLoader(t, odd)
	_, tensorErr = odd.Tensor("odd")
	intoErr = odd.TensorInto("odd", make([]float32, 33))
	if tensorErr == nil || intoErr == nil {
		t.Fatalf("a 33-element Q4_0 tensor was accepted: Tensor=%v TensorInto=%v", tensorErr, intoErr)
	}
	for _, want := range []string{"33", "32", "not a multiple"} {
		if !strings.Contains(intoErr.Error(), want) {
			t.Errorf("TensorInto's shape error %q does not name %q", intoErr, want)
		}
	}
}

// TestHistoryDataStartRule checks the loader's offset arithmetic over the values that used to
// defeat it: any offset a uint64 can hold is either too large for an int64, or lands the
// tensor past the end of the file, or is accepted with the exact start the file layout gives.
//
// Regression: 9110eb2 the same `start := loc + int64(offset); if start < 0 || start+n > size`
// check stood at all three entry points. An offset of 2^64-1 became -1, the sum stayed inside
// the file, and the read came from the wrong place.
func TestHistoryDataStartRule(t *testing.T) {
	l := &Loader{file: &gguf.File{TensorDataLoc: 100}, size: 1000}
	offsets := []uint64{0, 1, 899, 900, 901, 1 << 40, 1 << 62, math.MaxInt64 - 100,
		math.MaxInt64, 1 << 63, math.MaxUint64}
	sizes := []int64{0, 1, 16, 899, 900, 901}
	for _, off := range offsets {
		for _, nbytes := range sizes {
			start, err := l.dataStart(gguf.TensorInfo{Offset: off}, nbytes)
			wantTooLarge := off > math.MaxInt64
			wantPastEnd := false
			wantStart := int64(0)
			if !wantTooLarge {
				wantStart = l.file.TensorDataLoc + int64(off)
				wantPastEnd = wantStart < 0 || wantStart > l.size || nbytes > l.size-wantStart
			}
			switch {
			case wantTooLarge:
				if err == nil || !strings.Contains(err.Error(), "too large") {
					t.Errorf("offset %d, %d bytes: error %v, want a too-large refusal", off, nbytes, err)
				}
			case wantPastEnd:
				if err == nil || !strings.Contains(err.Error(), "past end") {
					t.Errorf("offset %d, %d bytes: error %v, want a past-end refusal", off, nbytes, err)
				}
			default:
				if err != nil {
					t.Errorf("offset %d, %d bytes is inside the file but was refused: %v", off, nbytes, err)
				} else if start != wantStart {
					t.Errorf("offset %d, %d bytes: start = %d, want %d", off, nbytes, start, wantStart)
				}
			}
		}
	}
}
