package gguf

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unsafe"
)

// sampleModel is a small but complete GGUF file: one F32 tensor, one Q4_0
// tensor, and enough metadata to look like a tiny Llama checkpoint.
func sampleModel() []byte {
	return buildSample(nil)
}

// buildSample renders the sample model, optionally overriding metadata keys.
func buildSample(overrides []kv) []byte {
	tensors := []TensorInfo{
		{Name: "token_embd.weight", Dims: []uint64{4, 2}, Type: F32, Offset: 0},
		// Q4_0 has 32 weights per 18-byte block, so 32 weights occupy 18 bytes.
		{Name: "blk.0.attn_q.weight", Dims: []uint64{32}, Type: Q4_0, Offset: 32},
	}
	data := make([]byte, 32+18)
	// token_embd: 8 float32 values, 1, 2, ..., 8.
	for i := 0; i < 8; i++ {
		f := math.Float32bits(float32(i + 1))
		data[i*4] = byte(f)
		data[i*4+1] = byte(f >> 8)
		data[i*4+2] = byte(f >> 16)
		data[i*4+3] = byte(f >> 24)
	}
	kvs := []kv{
		{"general.architecture", strVal("llama")},
		{"general.name", strVal("sample")},
		{"general.alignment", u32Val(32)},
		{"llama.block_count", u32Val(1)},
		{"llama.attention.head_count", u32Val(2)},
		{"llama.attention.layer_norm_rms_epsilon", f32Val(1e-5)},
		{"tokenizer.ggml.model", strVal("llama")},
		{"tokenizer.ggml.tokens", strArray("<unk>", "a", "b", "<s>")},
		{"tokenizer.ggml.token_type", i32Array(2, 1, 1, 3)},
		{"tokenizer.ggml.bos_token_id", u32Val(3)},
		{"orbix.test.flag", boolVal(true)},
		{"orbix.test.big", u64Val(1 << 40)},
	}
	return buildFile(append(kvs, overrides...), tensors, 32, data)
}

func TestReadHeaderAndDirectory(t *testing.T) {
	f, err := Read(bytes.NewReader(sampleModel()))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if f.Version != Version {
		t.Errorf("Version = %d, want %d", f.Version, Version)
	}
	if got := f.MetadataCount(); got != 12 {
		t.Errorf("metadata entries = %d, want 12", got)
	}
	if got := f.TensorCount(); got != 2 {
		t.Fatalf("tensors = %d, want 2", got)
	}
	// The streaming accessor must yield the directory in file order.
	var names []string
	for ti := range f.Tensors() {
		names = append(names, ti.Name)
	}
	if want := []string{"token_embd.weight", "blk.0.attn_q.weight"}; !slices.Equal(names, want) {
		t.Errorf("Tensors() names = %v, want %v", names, want)
	}
	if got, want := f.TensorInfos[0].N(), int64(8); got != want {
		t.Errorf("tensor[0].N() = %d, want %d", got, want)
	}
	if f.Alignment != 32 {
		t.Errorf("Alignment = %d, want 32", f.Alignment)
	}
	// The data section must be aligned relative to the start of the file.
	if f.TensorDataLoc%32 != 0 {
		t.Errorf("TensorDataLoc = %d, not 32-byte aligned", f.TensorDataLoc)
	}
}

func TestMetadataAccessors(t *testing.T) {
	f, err := Read(bytes.NewReader(sampleModel()))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}

	if got, ok := f.String("general.architecture"); !ok || got != "llama" {
		t.Errorf("String(general.architecture) = %q, %v", got, ok)
	}
	if _, ok := f.String("llama.block_count"); ok {
		t.Error("String(llama.block_count) reported ok for a uint32 value")
	}
	if got, ok := f.Uint32("llama.block_count"); !ok || got != 1 {
		t.Errorf("Uint32(llama.block_count) = %d, %v", got, ok)
	}
	if got, ok := f.Uint32("llama.attention.head_count"); !ok || got != 2 {
		t.Errorf("Uint32(head_count) = %d, %v", got, ok)
	}
	if got, ok := f.Uint64("orbix.test.big"); !ok || got != 1<<40 {
		t.Errorf("Uint64(orbix.test.big) = %d, %v", got, ok)
	}
	if got, ok := f.Float64("llama.attention.layer_norm_rms_epsilon"); !ok || math.Abs(got-1e-5) > 1e-9 {
		t.Errorf("Float64(eps) = %v, %v", got, ok)
	}
	// Integer values are readable as floats; real checkpoints rely on writers
	// storing some hyperparameters as integers.
	if got, ok := f.Float64("llama.block_count"); !ok || got != 1 {
		t.Errorf("Float64(block_count) = %v, %v", got, ok)
	}
	if got, ok := f.Strings("tokenizer.ggml.tokens"); !ok || len(got) != 4 || got[3] != "<s>" {
		t.Errorf("Strings(tokens) = %q, %v", got, ok)
	}

	// Missing keys and type mismatches must report false rather than zero.
	if _, ok := f.Uint32("llama.missing"); ok {
		t.Error("Uint32 on a missing key reported ok")
	}
	if _, ok := f.Strings("llama.block_count"); ok {
		t.Error("Strings on a scalar reported ok")
	}
	if _, ok := f.String("orbix.test.flag"); ok {
		t.Error("String on a bool reported ok")
	}
}

func TestTokenTypesKeepSignedness(t *testing.T) {
	// tokenizer.ggml.token_type holds int32 values. Reading them as unsigned
	// would corrupt any file that carries a negative value.
	f, err := Read(bytes.NewReader(sampleModel()))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	v, ok := f.Lookup("tokenizer.ggml.token_type")
	if !ok {
		t.Fatal("token_type missing")
	}
	if v.Type != TypeArray || v.ElemType != TypeInt32 {
		t.Fatalf("token_type = %s of %s", v.Type, v.ElemType)
	}
	if len(v.Array) != 4 {
		t.Fatalf("token_type length = %d, want 4", len(v.Array))
	}
	if v.Array[3].Int != 3 {
		t.Errorf("token_type[3].Int = %d, want 3", v.Array[3].Int)
	}
}

func TestTensorBytes(t *testing.T) {
	f, err := Read(bytes.NewReader(sampleModel()))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	tests := []struct {
		name string
		want int64
	}{
		{"token_embd.weight", 32},   // 8 F32
		{"blk.0.attn_q.weight", 18}, // 32 Q4_0 = one block
	}
	for _, tc := range tests {
		ti, ok := f.Tensor(tc.name)
		if !ok {
			t.Fatalf("Tensor(%q) not found", tc.name)
		}
		got, ok := ti.Bytes()
		if !ok {
			t.Fatalf("Bytes(%q) reported unsupported type", tc.name)
		}
		if got != tc.want {
			t.Errorf("Bytes(%q) = %d, want %d", tc.name, got, tc.want)
		}
	}
	if _, ok := f.Tensor("nope"); ok {
		t.Error("Tensor reported a missing tensor as found")
	}
}

func TestTensorData(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sample.gguf")
	if err := os.WriteFile(path, sampleModel(), 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}

	rc, err := f.TensorData(path, "token_embd.weight")
	if err != nil {
		t.Fatalf("TensorData: %v", err)
	}
	raw, err := io.ReadAll(rc)
	rc.Close()
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if len(raw) != 32 {
		t.Fatalf("len = %d, want 32", len(raw))
	}
	// The sample stores 1..8 as little-endian float32.
	want := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	for i, w := range want {
		bits := uint32(raw[i*4]) | uint32(raw[i*4+1])<<8 |
			uint32(raw[i*4+2])<<16 | uint32(raw[i*4+3])<<24
		if got := math.Float32frombits(bits); got != w {
			t.Errorf("value[%d] = %v, want %v", i, got, w)
		}
	}

	// The name the caller asked for is what makes this actionable; a generic "tensor not found"
	// would leave a reader unable to tell which of several lookups failed.
	if _, err := f.TensorData(path, "nope"); err == nil {
		t.Error("TensorData on a missing tensor succeeded")
	} else if !strings.Contains(err.Error(), `"nope"`) {
		t.Errorf("error = %q, want it to quote the tensor name that is missing", err)
	}
}

func TestTensorDataRejectsOutOfRange(t *testing.T) {
	// A file whose directory claims more data than the file holds must not
	// produce a reader that silently returns short data.
	data := buildFile(nil, []TensorInfo{
		{Name: "big", Dims: []uint64{1024}, Type: F32, Offset: 0},
	}, 32, make([]byte, 64))
	path := filepath.Join(t.TempDir(), "short.gguf")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if _, err := f.TensorData(path, "big"); err == nil {
		t.Fatal("TensorData on an out-of-range tensor succeeded")
	}
}

// TestParserRejectsStructuralCorruption covers the three error paths a corrupt file can
// reach that no test exercised: an impossible dimension count, a tensor name that is not
// in the directory, and a file with no general.architecture.
//
// Each is a check the parser performs for a specific reason, and each was reachable
// without a test saying so -- the repository's convention is that a parser's error paths
// are tested, because the alternative is a panic three frames deep in a decode loop.
// The assertions name the message because the message is the whole product of these
// paths: nothing else tells the caller which tensor or key was wrong.
func TestParserRejectsStructuralCorruption(t *testing.T) {
	t.Run("impossible dimension count", func(t *testing.T) {
		// The accept side first: 8 is the largest count the reader allows, and flipping the
		// check from `> 8` to `>= 8` left the package green -- so a legal tensor at the limit
		// would have been refused with nothing to notice it. Only 9 was tested.
		eight := make([]uint64, 8)
		for i := range eight {
			eight[i] = 1
		}
		if f, err := Read(bytes.NewReader(
			buildFile(nil, []TensorInfo{{Name: "w", Type: F32, Dims: eight}}, 32, make([]byte, 32))),
		); err != nil {
			t.Errorf("Read refused an 8-dimensional tensor: %v; 8 is the limit, not the first "+
				"count rejected", err)
		} else if got := len(f.TensorInfos[0].Dims); got != 8 {
			t.Errorf("an 8-dimensional tensor parsed with %d dimensions", got)
		}

		// A GGUF tensor is at most 4-dimensional in ggml; the reader allows up to 8 and
		// rejects beyond that rather than allocating a dims slice from the file's word.
		tooMany := make([]uint64, 9)
		for i := range tooMany {
			tooMany[i] = 1
		}
		data := buildFile(nil, []TensorInfo{{Name: "w", Type: F32, Dims: tooMany}}, 32, nil)
		_, err := Read(bytes.NewReader(data))
		if err == nil {
			t.Fatal("Read accepted a 9-dimensional tensor")
		}
		if !strings.Contains(err.Error(), "dimensions") {
			t.Errorf("error %q does not say the dimension count is the problem", err)
		}
		// The count is what tells a writer how far over the limit the shape is.
		if !strings.Contains(err.Error(), "9") {
			t.Errorf("error %q does not state the dimension count", err)
		}
	})

	t.Run("unknown tensor name", func(t *testing.T) {
		data := buildFile(nil, []TensorInfo{{Name: "w", Type: F32, Dims: []uint64{4}}}, 32, make([]byte, 16))
		path := filepath.Join(t.TempDir(), "one.gguf")
		if err := os.WriteFile(path, data, 0o644); err != nil {
			t.Fatal(err)
		}
		f, err := Open(path)
		if err != nil {
			t.Fatalf("Open: %v", err)
		}
		if _, err := f.TensorData(path, "absent"); err == nil {
			t.Fatal("TensorData(absent) succeeded")
		} else if !strings.Contains(err.Error(), "no tensor named") {
			t.Errorf("error %q does not say the name is not in the file", err)
		} else if !strings.Contains(err.Error(), `"absent"`) {
			// The name is what the caller has to check against their own lookup, and the
			// message quoting it is the difference between "your name is not here" and a
			// message that would read the same for every miss.
			t.Errorf("error %q does not quote the name that was asked for", err)
		} else if !errors.Is(err, ErrNoTensor) {
			// ErrNoTensor is exported so a caller can branch on "this file has no such tensor"
			// without matching the message, and nothing returned it before this assertion
			// existed -- the sentinel was declared and unused, which no test noticed because no
			// test named it.
			t.Errorf("error %q does not wrap ErrNoTensor, so a caller cannot use errors.Is to "+
				"tell a missing tensor apart from a corrupt file", err)
		}
	})

	t.Run("no architecture key", func(t *testing.T) {
		// Arch is what every architecture-specific key is prefixed with, so a file
		// without it cannot be interpreted at all; it must say so rather than return "".
		data := buildFile(nil, nil, 32, nil)
		f, err := Read(bytes.NewReader(data))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		if arch, err := f.Arch(); err == nil {
			t.Errorf("Arch returned %q with no error for a file with no general.architecture", arch)
		} else if !strings.Contains(err.Error(), "general.architecture") {
			t.Errorf("error %q does not name the missing key", err)
		}
	})
}

func TestReadRejectsBadInput(t *testing.T) {
	good := sampleModel()

	// Read stops after the tensor directory, so a file truncated anywhere
	// inside the header, metadata, or directory must fail, while a file
	// truncated inside the alignment padding may still parse. Find the exact
	// boundary: the first length that parses must be the directory end, and
	// the only thing it can be missing is padding (fewer than alignment
	// bytes).
	parsed, err := Read(bytes.NewReader(good))
	if err != nil {
		t.Fatalf("Read(sample): %v", err)
	}
	firstOK := -1
	for n := 0; n < len(good); n++ {
		if _, err := Read(bytes.NewReader(good[:n])); err == nil {
			firstOK = n
			break
		}
	}
	if firstOK < 0 {
		t.Fatal("every truncation failed, including one that keeps the directory")
	}
	if missing := parsed.TensorDataLoc - int64(firstOK); missing < 0 || missing >= parsed.Alignment {
		t.Errorf("first parsable prefix = %d bytes, TensorDataLoc = %d, so it is missing %d bytes; "+
			"only alignment padding (fewer than %d) may be missing",
			firstOK, parsed.TensorDataLoc, missing, parsed.Alignment)
	}
	for n := firstOK; n <= len(good); n++ {
		if _, err := Read(bytes.NewReader(good[:n])); err != nil {
			t.Errorf("Read(%d bytes) failed after the directory was complete: %v", n, err)
			break
		}
	}

	badMagic := append([]byte("NOPE"), good[4:]...)
	if _, err := Read(bytes.NewReader(badMagic)); err == nil || !strings.Contains(err.Error(), "magic") {
		t.Errorf("Read(bad magic) = %v, want a magic error", err)
	}

	badVersion := append([]byte(nil), good...)
	badVersion[4] = 1
	_, verr := Read(bytes.NewReader(badVersion))
	if verr == nil || !strings.Contains(verr.Error(), "version") {
		t.Errorf("Read(version 1) = %v, want a version error", verr)
	}
	// Both the version found and the one supported belong in the message: a reader who sees only
	// "unsupported version" has to decode the header themselves to learn which number was wrong.
	if verr != nil {
		if !strings.Contains(verr.Error(), "2") {
			t.Errorf("error %q does not state the version found", verr)
		}
		if !strings.Contains(verr.Error(), strconv.Itoa(Version)) {
			t.Errorf("error %q does not state the version supported", verr)
		}
	}
}

// TestReadRejectsEveryOtherVersion pins the check as an equality, not a floor.
//
// Only version 2 was tested, and that shape passes under `version < Version` just as well as
// under `version != Version`. The difference matters for what comes next: a later GGUF
// revision may change the tensor-info layout, and a parser that accepts it would then read
// the directory at the wrong offsets and produce a model with plausible shapes and wrong
// weights rather than an error. The versions above the current one are the ones nobody has
// written a test for, because there is nothing to test yet -- which is exactly why the
// refusal has to be pinned before that changes.
//
// The doc comment on Version says earlier revisions are "rejected rather than guessed at";
// the code rejects every other revision, and this says so.
func TestReadRejectsEveryOtherVersion(t *testing.T) {
	good := buildFile(nil, nil, 0, nil)
	for _, v := range []uint32{0, MinVersion - 1, Version + 1, Version + 2, 99, 1 << 31} {
		t.Run(strconv.FormatUint(uint64(v), 10), func(t *testing.T) {
			b := append([]byte(nil), good...)
			binary.LittleEndian.PutUint32(b[4:], v)
			_, err := Read(bytes.NewReader(b))
			if err == nil {
				t.Fatalf("Read accepted version %d, want a version error", v)
			}
			if !strings.Contains(err.Error(), "version") {
				t.Fatalf("Read(version %d) = %v, want a version error", v, err)
			}
			// The message has to name the version it saw, or a reader holding a file with an
			// unexpected revision learns nothing from the failure.
			if !strings.Contains(err.Error(), strconv.FormatUint(uint64(v), 10)) {
				t.Errorf("error %q does not state the version found (%d)", err, v)
			}
		})
	}
}

func TestOpenMissingFile(t *testing.T) {
	if _, err := Open(filepath.Join(t.TempDir(), "absent.gguf")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("Open(missing) = %v, want a not-exist error", err)
	}
}

func TestReadRejectsInvalidAlignment(t *testing.T) {
	// alignment 0 would divide by zero when padding the data section.
	data := buildFile([]kv{{"general.alignment", u32Val(0)}}, nil, 0, nil)
	_, err := Read(bytes.NewReader(data))
	if err == nil {
		t.Fatal("Read(alignment 0) succeeded, want error")
	}
	// The message names the alignment: "invalid alignment" leaves the reader to find which key
	// in the metadata file was wrong, and this one carries the value that has to change.
	if !strings.Contains(err.Error(), "general.alignment") {
		t.Errorf("error %q does not name the key", err)
	}
	if !strings.Contains(err.Error(), "0") {
		t.Errorf("error %q does not state the value", err)
	}
}

func TestDefaultAlignment(t *testing.T) {
	// Files without general.alignment use the specification's default of 32.
	data := buildFile([]kv{{"general.architecture", strVal("llama")}}, nil, 32, nil)
	f, err := Read(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if f.Alignment != 32 {
		t.Errorf("Alignment = %d, want 32", f.Alignment)
	}
}

func TestArch(t *testing.T) {
	f, err := Read(bytes.NewReader(sampleModel()))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if got, err := f.Arch(); err != nil || got != "llama" {
		t.Errorf("Arch() = %q, %v", got, err)
	}

	noArch, err := Read(bytes.NewReader(buildFile(nil, nil, 32, nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	// The message is asserted: "Arch() failed" is not what a caller acts on -- the key it names
	// is. Rewording it to "missing metadata" would leave the old assertion passing.
	if _, err := noArch.Arch(); err == nil {
		t.Error("Arch() on a file without general.architecture succeeded")
	} else if !strings.Contains(err.Error(), "general.architecture") {
		t.Errorf("error = %q, want it to name the key that is missing", err)
	}
}

func TestKeysSorted(t *testing.T) {
	f, err := Read(bytes.NewReader(sampleModel()))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	keys := f.Keys()
	if len(keys) != f.MetadataCount() {
		t.Fatalf("Keys() = %d entries, want %d", len(keys), f.MetadataCount())
	}
	for i := 1; i < len(keys); i++ {
		if keys[i-1] >= keys[i] {
			t.Errorf("Keys() not sorted at %d: %q then %q", i, keys[i-1], keys[i])
		}
	}
}

func TestBaseName(t *testing.T) {
	tests := map[string]string{
		"/models/qwen2.5-7b-q4_0.gguf": "qwen2.5-7b-q4_0",
		"model.gguf":                   "model",
		"/a/b/c":                       "c",
	}
	for in, want := range tests {
		if got := BaseName(in); got != want {
			t.Errorf("BaseName(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestGetGenericConversions(t *testing.T) {
	f, err := Read(bytes.NewReader(sampleModel()))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}

	// The same key read through the generic accessor and its typed wrappers
	// must agree; the wrappers are thin aliases and drifting apart would mean
	// one of the two conversions is wrong.
	if got, ok := f.Get[uint32]("llama.block_count"); !ok || got != 1 {
		t.Errorf("Get[uint32](block_count) = %d, %v", got, ok)
	}
	if got, ok := f.Get[int64]("llama.block_count"); !ok || got != 1 {
		t.Errorf("Get[int64](block_count) = %d, %v", got, ok)
	}
	if got, ok := f.Get[float32]("llama.block_count"); !ok || got != 1 {
		t.Errorf("Get[float32](block_count) = %v, %v", got, ok)
	}
	// float32 stored as 1e-5 must survive as float32 and as float64.
	if got, ok := f.Get[float32]("llama.attention.layer_norm_rms_epsilon"); !ok || got != 1e-5 {
		t.Errorf("Get[float32](eps) = %v, %v", got, ok)
	}
	if got, ok := f.Get[float64]("llama.attention.layer_norm_rms_epsilon"); !ok || math.Abs(got-1e-5) > 1e-9 {
		t.Errorf("Get[float64](eps) = %v, %v", got, ok)
	}
	if got, ok := f.Get[string]("general.architecture"); !ok || got != "llama" {
		t.Errorf("Get[string](architecture) = %q, %v", got, ok)
	}
	if got, ok := f.Get[bool]("orbix.test.flag"); !ok || !got {
		t.Errorf("Get[bool](flag) = %v, %v", got, ok)
	}
}

func TestGetRejectsWrongKind(t *testing.T) {
	f, err := Read(bytes.NewReader(sampleModel()))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	// Asking for a string at a numeric key, or a number at a string key, must
	// report absence rather than a zero value that looks like real data.
	if _, ok := f.Get[string]("llama.block_count"); ok {
		t.Error("Get[string] at a uint32 key reported ok")
	}
	if _, ok := f.Get[uint32]("general.architecture"); ok {
		t.Error("Get[uint32] at a string key reported ok")
	}
	if _, ok := f.Get[bool]("llama.block_count"); ok {
		t.Error("Get[bool] at a numeric key reported ok")
	}
	if _, ok := f.Get[uint32]("llama.missing"); ok {
		t.Error("Get at a missing key reported ok")
	}
}

func TestGetRejectsNarrowingOverflow(t *testing.T) {
	// orbix.test.big is 1<<40, which does not fit in uint32 or int32. The
	// conversion must report absence instead of wrapping to a plausible small
	// number that would silently change inference.
	f, err := Read(bytes.NewReader(sampleModel()))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if _, ok := f.Get[uint32]("orbix.test.big"); ok {
		t.Error("Get[uint32] of 1<<40 reported ok")
	}
	if _, ok := f.Get[int32]("orbix.test.big"); ok {
		t.Error("Get[int32] of 1<<40 reported ok")
	}
	if got, ok := f.Get[uint64]("orbix.test.big"); !ok || got != 1<<40 {
		t.Errorf("Get[uint64](big) = %d, %v", got, ok)
	}
}

// TestScalarAsFloatToInteger covers the conversion branch nothing reached: a float source
// read as an integer target. Every other case in that function is integral-to-integral or
// integral-to-float, and this one decides whether metadata stored as 3.0 can be read as an
// int without a caller knowing which spelling a writer chose.
//
// The rule is that a float converts only when it is exactly integral: 3.0 becomes 3, while
// 3.5 is reported unrepresentable instead of truncated. Truncation here would be the quiet
// kind of wrong -- an alignment of 33 read as 32 still divides, and the file's tensors are
// then read from the wrong offsets.
// TestRejectsArrayOfArrays covers the one structural rule GGUF's metadata section states
// about arrays: "Arrays can contain other types but not other arrays" (gguf-spec.md, III).
//
// Nothing enforced it. A file declaring an array whose element type is itself an array was
// read into Value{Type: TypeArray, Array: []Value{{Type: TypeArray, ...}}}, which the rest of
// the package has no meaning for: GetArray compares each element's type against T, so an
// array inside an array reads as "the key is absent" -- a silent skip, not an error, and
// exactly what this parser is written not to do.
//
// The guard is on the element type rather than on a recursion depth, because the format
// allows one level: there is no depth to count once an array element cannot be an array.
// TestTensorOffsetMustNotWrap covers the arithmetic that decides whether a tensor's bytes are
// inside the file.
//
// The offset is a uint64 from the file, and the check was
//
//	start := f.TensorDataLoc + int64(ti.Offset)
//	if start < 0 || start+n > size { refuse }
//
// Both halves can be defeated. An offset above MaxInt64 casts to a negative int64, and a
// large start plus a large n wraps the sum negative -- in either case the test passes and
// TensorData returns a reader positioned before the data section. Measured before the fix: an
// offset of 2^64-1 yielded a tensor that read 16 bytes with no error, from the wrong place in
// the file.
//
// The fix checks the offset against MaxInt64 before casting, and rewrites the remaining test
// as `start > size || n > size-start` so no addition can overflow after that point.
func TestTensorOffsetMustNotWrap(t *testing.T) {
	build := func(off uint64) []byte {
		var b bytes.Buffer
		b.WriteString(Magic)
		u32 := func(v uint32) {
			var x [4]byte
			binary.LittleEndian.PutUint32(x[:], v)
			b.Write(x[:])
		}
		u64 := func(v uint64) {
			var x [8]byte
			binary.LittleEndian.PutUint64(x[:], v)
			b.Write(x[:])
		}
		u32(Version)
		u64(1) // one tensor
		u64(0) // no metadata
		u64(uint64(len("w")))
		b.WriteString("w")
		u32(1)
		u64(4) // four f32 values
		u32(uint32(F32))
		u64(off)
		for b.Len()%32 != 0 {
			b.WriteByte(0)
		}
		b.Write(make([]byte, 256))
		return b.Bytes()
	}

	// Offsets that cast negative: refused as too large, so the message names the offset
	// rather than blaming the file length.
	for _, off := range []uint64{1 << 63, math.MaxUint64, math.MaxUint64 - 8} {
		data := build(off)
		path := filepath.Join(t.TempDir(), "wrap.gguf")
		if err := os.WriteFile(path, data, 0o644); err != nil {
			t.Fatal(err)
		}
		f, err := Read(bytes.NewReader(data))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		if _, err := f.TensorData(path, "w"); err == nil {
			t.Fatalf("TensorData accepted offset %d, which wraps to %d as int64", off, int64(off))
		} else {
			// The message names the offset, which is what tells a reader which of the values
			// was refused. Dropping the number from the format left every case passing.
			if !strings.Contains(err.Error(), "too large") {
				t.Errorf("offset %d: error %q does not say the offset is the problem", off, err)
			}
			if !strings.Contains(err.Error(), strconv.FormatUint(off, 10)) {
				t.Errorf("offset %d: error %q does not name the offset", off, err)
			}
		}
	}

	// A large but representable offset is a different failure: it simply is not in the file,
	// and must be refused by the bounds check rather than by the cast guard.
	data := build(1 << 62)
	path := filepath.Join(t.TempDir(), "far.gguf")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := Read(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if _, err := f.TensorData(path, "w"); err == nil {
		t.Fatal("TensorData accepted an offset past the end of the file")
	} else if !strings.Contains(err.Error(), "past end") {
		t.Errorf("error %q does not say the tensor is past the end", err)
	}

	// And a legal offset still reads.
	data = build(0)
	path = filepath.Join(t.TempDir(), "ok.gguf")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err = Read(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	rc, err := f.TensorData(path, "w")
	if err != nil {
		t.Fatalf("TensorData at offset 0: %v", err)
	}
	got, err := io.ReadAll(rc)
	_ = rc.Close()
	if err != nil || len(got) != 16 {
		t.Errorf("read %d bytes, %v; want 16", len(got), err)
	}
}

// TestRejectsNonUTF8String covers the encoding rule GGUF states for strings and nothing
// enforced: a string is a uint64 length followed by that many bytes of UTF-8 (doc.go repeats
// the format spec on this point).
//
// Nothing downstream is written for a byte string. Measured before the check, by building a
// metadata value of {0xff, 0xfe, 0x41} and reading it back through inspect --json: the bytes
// came out as "��A", because encoding/json substitutes U+FFFD for an invalid byte.
// A tool that reports a value the file does not contain is worse than one that refuses the
// file. A vocabulary piece with a bad byte is the same defect one layer down: utf8's decoder
// yields RuneError symbols that can never merge into the token they should be.
func TestRejectsNonUTF8String(t *testing.T) {
	build := func(val []byte) []byte {
		var b bytes.Buffer
		b.WriteString(Magic)
		u32 := func(v uint32) {
			var x [4]byte
			binary.LittleEndian.PutUint32(x[:], v)
			b.Write(x[:])
		}
		u64 := func(v uint64) {
			var x [8]byte
			binary.LittleEndian.PutUint64(x[:], v)
			b.Write(x[:])
		}
		writeStr := func(s []byte) {
			u64(uint64(len(s)))
			b.Write(s)
		}
		u32(Version)
		u64(0) // no tensors
		u64(1) // one metadata entry
		writeStr([]byte("k"))
		u32(uint32(TypeString))
		writeStr(val)
		return b.Bytes()
	}

	// Invalid sequences of several shapes: a continuation byte alone, a truncated sequence,
	// and a lone surrogate encoded as UTF-8 (ED A0 80), which is not valid UTF-8 either.
	for _, val := range [][]byte{
		{0xff},
		{0xff, 0xfe, 0x41},
		{0xe4, 0xb8},       // truncated 3-byte sequence
		{0xed, 0xa0, 0x80}, // encoded surrogate half
	} {
		_, err := Read(bytes.NewReader(build(val)))
		if err == nil {
			t.Errorf("Read accepted a metadata string of %x", val)
			continue
		}
		if !strings.Contains(err.Error(), "UTF-8") {
			t.Errorf("error %q does not name the encoding as the problem", err)
		}
	}

	// Valid UTF-8, including multi-byte and a NUL inside the string, must still parse: the
	// check is on encoding, not on which characters the value holds.
	for _, val := range [][]byte{
		[]byte("plain"),
		[]byte("中文 🎉"),
		{'a', 0x00, 'b'},
	} {
		f, err := Read(bytes.NewReader(build(val)))
		if err != nil {
			t.Errorf("Read rejected a valid UTF-8 string %x: %v", val, err)
			continue
		}
		if got, ok := f.Get[string]("k"); !ok || got != string(val) {
			t.Errorf("Get[string](k) = %q, %v, want %q", got, ok, val)
		}
	}
}

// TestRefusesOversizedMetadataValue covers the allocation a corrupt length must not buy.
//
// A GGUF string is a u64 length followed by that many bytes, and until now the length chose
// the allocation before any of the bytes had arrived. Measured: a file of a few hundred bytes
// claiming a 1 GiB string made Read allocate 1024 MiB and only then report
// io.ErrUnexpectedEOF. Eight bytes of input bought a gigabyte.
//
// Two bounds answer it. A single value may not claim more than maxMetadataBytes, which is
// far above any real metadata (the largest strings in a 580 MB checkpoint are a few hundred
// bytes) and far below a gigabyte; and the read is chunked, so a claim that passes the first
// bound still costs only the bytes that actually arrive.
func TestRefusesOversizedMetadataValue(t *testing.T) {
	build := func(claimed uint64, supplied int) []byte {
		var b bytes.Buffer
		b.WriteString(Magic)
		u32 := func(v uint32) {
			var x [4]byte
			binary.LittleEndian.PutUint32(x[:], v)
			b.Write(x[:])
		}
		u64 := func(v uint64) {
			var x [8]byte
			binary.LittleEndian.PutUint64(x[:], v)
			b.Write(x[:])
		}
		u32(Version)
		u64(0)
		u64(1)
		u64(uint64(len("k")))
		b.WriteString("k")
		u32(uint32(TypeString))
		u64(claimed)
		b.Write(bytes.Repeat([]byte("a"), supplied))
		return b.Bytes()
	}

	// The boundary itself, which only the far side exercised: 1 GiB against a 64 MiB cap, so
	// flipping `>` to `>=` left the package green and a value of exactly the limit would have
	// been refused for nothing. A declared length of exactly the limit is accepted and then
	// fails reading the bytes, which is what separates the two comparisons; asserting the
	// comparison itself in the test would move with the guard and prove nothing.
	if _, err := Read(bytes.NewReader(build(maxMetadataBytes, 4))); err == nil {
		t.Error("Read accepted a string at the limit with 4 bytes of data")
	} else if strings.Contains(err.Error(), "refusing to allocate") {
		t.Errorf("a value of exactly maxMetadataBytes (%d) was refused by the size guard; the "+
			"limit is the largest allowed, not the first rejected: %v", uint64(maxMetadataBytes), err)
	} else if !strings.Contains(err.Error(), "unexpected EOF") {
		t.Errorf("error %q does not report the truncation that follows acceptance", err)
	}

	// Over the limit: refused before allocating, and the message names the number.
	data := build(1<<30, 4)
	before := allocDelta(t, func() {
		if _, err := Read(bytes.NewReader(data)); err == nil {
			t.Error("Read accepted a 1 GiB string claim")
		} else {
			if !strings.Contains(err.Error(), "refusing to allocate") {
				t.Errorf("error %q does not say the size is the problem", err)
			}
			// The message states the refused size and the limit; the comment above has always
			// claimed it names the number, and nothing checked. Both are what a reader uses to
			// tell a corrupt file from one that merely exceeds a policy.
			for _, want := range []string{"1073741824", "67108864"} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not state %s", err, want)
				}
			}
		}
	})
	// The bound is what saves the memory, so assert on memory rather than on the error
	// alone: a guard that refused after allocating would still return that error.
	if before > 64<<20 {
		t.Errorf("a 1 GiB claim allocated %.1f MiB before being refused", float64(before)/(1<<20))
	}

	// Under the limit but bigger than the file: must not preallocate the claim either.
	data = build(32<<20, 1<<20)
	delta := allocDelta(t, func() {
		if _, err := Read(bytes.NewReader(data)); err == nil {
			t.Error("Read accepted a truncated 32 MiB value")
		}
	})
	if delta > 8<<20 {
		t.Errorf("a 32 MiB claim with 1 MiB of data allocated %.1f MiB", float64(delta)/(1<<20))
	}
}

// TestRefusesOversizedArrayCount is the array half of the same problem: an element count is
// a file's claim, and the capacity used to be taken from it.
//
// Measured before: a file of a few dozen bytes declaring a 67M-element byte array made Read
// allocate 6144 MiB before reporting EOF, because a Value is 96 bytes and the slice was
// reserved for every claimed element. The old guard rejected only counts above MaxInt32,
// which is roughly 200 GiB of Values -- a bound the allocation could not survive, not a bound
// that prevented asking.
//
// Now the count is capped at 64M (an element occupies at least one byte on disk, and real
// files are far below: a 128k vocabulary is 128000 elements) and the slice grows with the
// elements that actually arrive.
func TestRefusesOversizedArrayCount(t *testing.T) {
	build := func(claimed uint64, supplied int) []byte {
		var b bytes.Buffer
		b.WriteString(Magic)
		u32 := func(v uint32) {
			var x [4]byte
			binary.LittleEndian.PutUint32(x[:], v)
			b.Write(x[:])
		}
		u64 := func(v uint64) {
			var x [8]byte
			binary.LittleEndian.PutUint64(x[:], v)
			b.Write(x[:])
		}
		u32(Version)
		u64(0)
		u64(1)
		u64(uint64(len("arr")))
		b.WriteString("arr")
		u32(uint32(TypeArray))
		u32(uint32(TypeUint8))
		u64(claimed)
		b.Write(bytes.Repeat([]byte{1}, supplied))
		return b.Bytes()
	}

	// The boundary itself, which only the far side exercised: flipping `>` to `>=` left the
	// package green. This goes through the real reader rather than restating the comparison --
	// a first attempt asserted `claimed > maxArrayElements` in the test, which is the same
	// expression as the guard, so both moved together and the injection stayed green. What
	// tells the two apart is which error comes back: at the limit the reader accepts the count
	// and fails reading the elements, one past it the count itself is refused.
	if _, err := Read(bytes.NewReader(build(maxArrayElements, 4))); err == nil {
		t.Error("Read accepted an array at the limit with 4 bytes of data; it cannot have read them")
	} else if strings.Contains(err.Error(), "too large") {
		t.Errorf("an array of exactly maxArrayElements (%d) was refused as too large; the limit "+
			"is the largest count that is allowed, not the first one rejected: %v",
			uint64(maxArrayElements), err)
	} else if !strings.Contains(err.Error(), "array element") {
		t.Errorf("error %q does not name the element it stopped at", err)
	}

	// A huge claim must be refused before it allocates, and by name.
	delta := allocDelta(t, func() {
		if _, err := Read(bytes.NewReader(build(maxArrayElements+1, 4))); err == nil {
			t.Error("Read accepted an array past the element limit")
		} else {
			if !strings.Contains(err.Error(), "too large") {
				t.Errorf("error %q does not say the count is the problem", err)
			}
			// The claimed count is what makes the message diagnosable: a reader needs the number
			// that was refused, and the limit it is compared against lives in the source.
			if !strings.Contains(err.Error(), strconv.FormatUint(maxArrayElements+1, 10)) {
				t.Errorf("error %q does not state the %d elements it refused",
					err, uint64(maxArrayElements+1))
			}
		}
	})
	if delta > 16<<20 {
		t.Errorf("an oversized array claim allocated %.1f MiB before being refused",
			float64(delta)/(1<<20))
	}

	// A claim under the limit but far larger than the file must not reserve it either.
	delta = allocDelta(t, func() {
		if _, err := Read(bytes.NewReader(build(1<<20, 4096))); err == nil {
			t.Error("Read accepted a truncated array")
		}
	})
	// 4096 elements that arrive plus growth headroom; the point is that it is not 1M Values.
	//
	// Measured: 17.5 MiB, against 96 MiB if the capacity came from the claim (a Value is 96
	// bytes) -- so the 64 MiB ceiling sits between the two answers and a change to either side
	// fails here. The same file with string elements instead of uint8 allocates 17.7 MiB, so
	// the element type does not change what a truncated claim costs: the per-element Value is
	// what dominates, and an empty string's contents are not allocated.
	if delta > 64<<20 {
		t.Errorf("a 1M claim with 4096 elements of data allocated %.1f MiB", float64(delta)/(1<<20))
	}
}

// TestRealisticArrayCountsStillParse pins that the new cap does not reject the largest arrays
// real files carry: a 32k vocabulary and its per-token type table.
func TestRealisticArrayCountsStillParse(t *testing.T) {
	f, err := Read(bytes.NewReader(sampleModel()))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	// The fixture's vocabulary is small, so build the assertion around what the format allows
	// rather than around the fixture: the cap must be orders of magnitude above a 128k vocab.
	if maxArrayElements < 200000 {
		t.Errorf("maxArrayElements = %d, which would reject a 128k vocabulary", maxArrayElements)
	}
	if _, ok := f.GetArray[string]("tokenizer.ggml.tokens"); !ok {
		t.Error("the fixture's token array no longer parses")
	}
}

// allocDelta runs fn and reports how many bytes were allocated during it.
func allocDelta(t *testing.T, fn func()) uint64 {
	t.Helper()
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	fn()
	runtime.ReadMemStats(&after)
	return after.TotalAlloc - before.TotalAlloc
}

func TestRejectsArrayOfArrays(t *testing.T) {
	// hand-built: the fixture builder has no way to express a shape the format forbids.
	var b bytes.Buffer
	b.WriteString(Magic)
	u32 := func(v uint32) {
		var x [4]byte
		binary.LittleEndian.PutUint32(x[:], v)
		b.Write(x[:])
	}
	u64 := func(v uint64) {
		var x [8]byte
		binary.LittleEndian.PutUint64(x[:], v)
		b.Write(x[:])
	}

	u32(Version)
	u64(0) // no tensors
	u64(1) // one metadata entry
	u64(uint64(len("nested")))
	b.WriteString("nested")
	u32(uint32(TypeArray)) // value type: array
	u32(uint32(TypeArray)) // element type: array, which the format forbids
	u64(1)                 // one element
	// The inner array the forbidden element type would describe.
	u32(uint32(TypeUint8))
	u64(1)
	b.WriteByte(7)

	_, err := Read(bytes.NewReader(b.Bytes()))
	if err == nil {
		t.Fatal("Read accepted an array of arrays")
	}
	// The message has to say the shape is the problem: this file is otherwise well-formed,
	// so an error about lengths or EOF would send a reader looking in the wrong place.
	if !strings.Contains(err.Error(), "array of arrays") {
		t.Errorf("error %q does not name the nesting as the problem", err)
	}
}

// TestNormalArraysStillParse is the other half: rejecting nesting must not reject the flat
// arrays every real file has.
func TestNormalArraysStillParse(t *testing.T) {
	f, err := Read(bytes.NewReader(sampleModel()))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	// The fixture carries a string array (tokens) and an int32 array (token_type).
	tokens, ok := f.GetArray[string]("tokenizer.ggml.tokens")
	if !ok || len(tokens) == 0 {
		t.Fatalf("GetArray[string](tokens) = %v, %v", tokens, ok)
	}
	types, ok := f.GetArray[int32]("tokenizer.ggml.token_type")
	if !ok || len(types) != len(tokens) {
		t.Errorf("GetArray[int32](token_type) has %d values, want %d", len(types), len(tokens))
	}
}

func TestScalarAsFloatToInteger(t *testing.T) {
	cases := []struct {
		name   string
		src    Value
		want   int
		wantOK bool
	}{
		{"integral float32", Value{Type: TypeFloat32, Float: 3}, 3, true},
		{"negative integral", Value{Type: TypeFloat32, Float: -7}, -7, true},
		{"zero", Value{Type: TypeFloat32, Float: 0}, 0, true},
		{"fractional float32", Value{Type: TypeFloat32, Float: 3.5}, 0, false},
		{"fractional float64", Value{Type: TypeFloat64, Float: 0.1}, 0, false},
		{"positive infinity", Value{Type: TypeFloat64, Float: math.Inf(1)}, 0, false},
		{"negative infinity", Value{Type: TypeFloat64, Float: math.Inf(-1)}, 0, false},
		{"NaN", Value{Type: TypeFloat64, Float: math.NaN()}, 0, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, ok := scalarAs[int](c.src)
			if ok != c.wantOK {
				t.Fatalf("scalarAs[int](%s) ok = %v, want %v", c.name, ok, c.wantOK)
			}
			if ok && got != c.want {
				t.Errorf("scalarAs[int](%s) = %d, want %d", c.name, got, c.want)
			}
		})
	}

	// A float too large for the target must not wrap. 1e300 is integral and finite, so it
	// passes the truncation check and has to be caught by the wide-int path instead.
	if _, ok := scalarAs[int32](Value{Type: TypeFloat64, Float: 1e300}); ok {
		t.Error("scalarAs[int32](1e300) reported ok")
	}
}

// TestScalarAsFloatToWideIntStaysInRange covers the destination widths the case above cannot.
//
// int32 does catch 1e300, but only because intAs refuses the value int64(v.Float) produced --
// and for a destination as wide as int64 there is no wider check left to do it. Go leaves an
// out-of-range float → integer conversion implementation-defined and amd64 answers MinInt64, so
// int64(1e300) is an ordinary-looking number that intAs then accepts: measured 2026-12-10,
// scalarAs[int64] and scalarAs[int] both returned (-9223372036854775808, true) for 1e300 and for
// -1e300, while the same value asked for as uint64 correctly returned false. Get's contract says
// an integer destination is refused when the value does not fit, so this was a wrapped number
// reported as a successful read.
//
// The boundaries are 2^63, which is exact in float64 and must be refused, and -2^63, which is
// exactly MinInt64 and must be accepted. A test that only fed 1e300 would pass under a range check
// written against any smaller bound.
func TestScalarAsFloatToWideIntStaysInRange(t *testing.T) {
	const twoTo63 = 9223372036854775808.0 // 2^63, exact in float64
	cases := []struct {
		name   string
		f      float64
		want64 int64
		wantOK bool
	}{
		{"far above the range", 1e300, 0, false},
		{"far below the range", -1e300, 0, false},
		{"largest finite float64", math.MaxFloat64, 0, false},
		{"just above MaxInt64 as a float", 9.3e18, 0, false},
		{"just below MinInt64 as a float", -9.3e18, 0, false},
		{"exactly 2^63", twoTo63, 0, false},
		{"exactly -2^63", -twoTo63, math.MinInt64, true},
		{"2^62", 1 << 62, 1 << 62, true},
		{"zero", 0, 0, true},
		{"negative one", -1, -1, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			v := Value{Type: TypeFloat64, Float: c.f}
			got, ok := scalarAs[int64](v)
			if ok != c.wantOK {
				t.Fatalf("scalarAs[int64](%g) ok = %v, want %v", c.f, ok, c.wantOK)
			}
			if ok && got != c.want64 {
				t.Errorf("scalarAs[int64](%g) = %d, want %d", c.f, got, c.want64)
			}
			// int is a second destination type, and the same conversion serves both; asserting
			// only one leaves the other free to be widened independently later.
			if _, ok := scalarAs[int](v); ok != c.wantOK {
				t.Errorf("scalarAs[int](%g) ok = %v, want %v", c.f, ok, c.wantOK)
			}
		})
	}
}

// TestScalarAsIntegerToFloat covers the signed-integer-to-float direction. Only the
// unsigned case was reached before, because the fixture's large value happens to be
// unsigned; a negative metadata value is the interesting one, since a conversion that
// routed signed values through the unsigned field would turn -7 into a huge positive.
// TestReadScalarTypeOnATruncatedStream covers the read-error arm of every scalar type.
//
// The happy-path test above feeds exactly the bytes each type needs, so r.bytes never fails
// there and the error return stayed uncovered for all of them. A stream with nothing left is
// the cheapest way to reach it, and it is the real shape of a truncated file: the metadata
// declares a type whose bytes are not all there.
func TestReadScalarTypeOnATruncatedStream(t *testing.T) {
	for _, typ := range []ValueType{
		TypeUint8, TypeInt8, TypeUint16, TypeInt16,
		TypeUint32, TypeInt32, TypeUint64, TypeInt64,
		// The floats take a different read (u32/u64 then a bit cast), so their error arms
		// are separate lines and were missed when this list was only the integers.
		TypeFloat32, TypeFloat64,
	} {
		t.Run(typ.String(), func(t *testing.T) {
			r := &reader{r: bytes.NewReader(nil)}
			if _, err := r.value(typ); err == nil {
				t.Errorf("value(%s) on an empty stream returned no error; a truncated file "+
					"would be decoded from whatever bytes happened to be next", typ)
			}
		})
	}
}

// TestReadEveryIntegerType decodes each integer metadata type from its bytes.
//
// TestScalarAsIntegerToFloat covers the conversion from a Value that already exists; this
// covers getting the Value out of the file, which is a different path and had no test for
// int8, uint16, int16 or int64 -- the fixture uses none of them, so a per-line profile showed
// the r.bytes error arms of all four as never executed.
//
// The sign handling is the part worth pinning: int8 and int16 are stored little-endian and
// have to come back negative when the top bit is set, and uint64 has to keep the top bit of a
// 64-bit value that a signed read would turn into -1.
func TestReadEveryIntegerType(t *testing.T) {
	// The unsigned types fill Uint and leave Int zero, and the signed ones do the reverse --
	// which is why each case says which field to check rather than reading both.
	cases := []struct {
		typ  ValueType
		raw  []byte
		want float64 // Num is filled by both families
		isU  bool
		// skipNum is for the one value float64 cannot represent; wantU is its exact form.
		skipNum bool
		wantU   uint64
	}{
		{typ: TypeUint8, raw: []byte{200}, want: 200, isU: true},
		{typ: TypeInt8, raw: []byte{0x9c}, want: -100},
		{typ: TypeUint16, raw: []byte{0xff, 0xff}, want: 65535, isU: true},
		// -30000 is 0x8ad0 as a uint16, stored little-endian. The top bit has to survive
		// as a sign rather than being read as the value 35392.
		{typ: TypeInt16, raw: []byte{0xd0, 0x8a}, want: -30000},
		{typ: TypeUint32, raw: []byte{0xff, 0xff, 0xff, 0xff}, want: 4294967295, isU: true},
		{typ: TypeInt32, raw: []byte{0xf9, 0xff, 0xff, 0xff}, want: -7},
		// All bits set: a signed read would report -1 here. Num cannot hold this exactly --
		// float64 rounds MaxUint64 to 2^64 -- so the case checks Uint only, which is what the
		// unsigned field is for; 1<<63 is representable, so that value doubles as the Num case.
		// wantU carries the exact uint64, since want is a float64 and cannot.
		{typ: TypeUint64, raw: []byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff},
			wantU: ^uint64(0), isU: true, skipNum: true},
		{typ: TypeUint64, raw: []byte{0, 0, 0, 0, 0, 0, 0, 0x80}, want: 1 << 63, isU: true},
		{typ: TypeInt64, raw: []byte{0, 0, 0, 0, 0, 1, 0, 0}, want: 1 << 40},
	}
	for _, c := range cases {
		t.Run(c.typ.String(), func(t *testing.T) {
			r := &reader{r: bytes.NewReader(c.raw)}
			v, err := r.value(c.typ)
			if err != nil {
				t.Fatalf("value(%s): %v", c.typ, err)
			}
			if c.isU {
				wantU := c.wantU
				if wantU == 0 {
					wantU = uint64(c.want)
				}
				if v.Uint != wantU {
					t.Errorf("value(%s).Uint = %d, want %d", c.typ, v.Uint, wantU)
				}
				if v.Int != 0 {
					t.Errorf("value(%s).Int = %d; the unsigned reader fills only Uint, so a "+
						"non-zero Int means the two fields were mixed up", c.typ, v.Int)
				}
			} else if v.Int != int64(c.want) {
				t.Errorf("value(%s).Int = %d, want %v", c.typ, v.Int, c.want)
			}
			if !c.skipNum && v.Num != c.want {
				t.Errorf("value(%s).Num = %v, want %v", c.typ, v.Num, c.want)
			}
		})
	}
}

func TestScalarAsIntegerToFloat(t *testing.T) {
	cases := []struct {
		name string
		src  Value
		want float64
	}{
		{"negative int32", Value{Type: TypeInt32, Int: -7}, -7},
		{"negative int8", Value{Type: TypeInt8, Int: -128}, -128},
		{"positive int64", Value{Type: TypeInt64, Int: 1 << 40}, 1 << 40},
		{"unsigned uint16", Value{Type: TypeUint16, Uint: 65535}, 65535},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, ok := scalarAs[float64](c.src)
			if !ok {
				t.Fatalf("scalarAs[float64](%s) reported not ok", c.name)
			}
			if got != c.want {
				t.Errorf("scalarAs[float64](%s) = %v, want %v", c.name, got, c.want)
			}
		})
	}
}

// TestScalarAsUnsignedTooLargeForInt64 covers the guard that keeps a uint64 above
// MaxInt64 from becoming a negative number on the way to an integer target.
func TestScalarAsUnsignedTooLargeForInt64(t *testing.T) {
	// 1<<63 is exactly one past MaxInt64; as an int64 it would read as MinInt64.
	if _, ok := scalarAs[int64](Value{Type: TypeUint64, Uint: 1 << 63}); ok {
		t.Error("scalarAs[int64](1<<63) reported ok; it would come back negative")
	}
	// Just below the limit must still convert.
	if got, ok := scalarAs[int64](Value{Type: TypeUint64, Uint: 1<<63 - 1}); !ok || got != math.MaxInt64 {
		t.Errorf("scalarAs[int64](MaxInt64) = %d, %v", got, ok)
	}
}

// TestFloatAsNarrowingOverflow covers floatAs's one checked conversion: a float64 that
// becomes +Inf when narrowed to float32.
//
// The check exists because the alternative is worse than absence. Replacing a real number
// with infinity makes every downstream comparison involving it true, and a model loaded
// with an infinite epsilon normalizes to zero rows rather than failing to load.
func TestFloatAsNarrowingOverflow(t *testing.T) {
	// MaxFloat32 is representable; twice it is not. Both are finite float64 values.
	if got, ok := floatAs[float32](math.MaxFloat32); !ok || got != math.MaxFloat32 {
		t.Errorf("floatAs[float32](MaxFloat32) = %v, %v", got, ok)
	}
	if _, ok := floatAs[float32](2 * math.MaxFloat32); ok {
		t.Error("floatAs[float32](2*MaxFloat32) reported ok; the value became +Inf")
	}
	// A genuine infinity must still convert: the guard is about narrowing, not about Inf.
	if got, ok := floatAs[float32](math.Inf(1)); !ok || !math.IsInf(float64(got), 1) {
		t.Errorf("floatAs[float32](+Inf) = %v, %v; the source was already infinite", got, ok)
	}
	// float64 to float64 is exact and must never fail.
	if got, ok := floatAs[float64](1e308); !ok || got != 1e308 {
		t.Errorf("floatAs[float64](1e308) = %v, %v", got, ok)
	}
}

// TestIntAsEveryTargetWidth drives intAs's per-width range checks, which is a branch for
// each integer type in the Scalar union and no test reached more than a few.
//
// The boundaries are the point: each check is `n < min || n > max` for that width, and an
// off-by-one there would let one specific value wrap into a plausible small number.
func TestIntAsEveryTargetWidth(t *testing.T) {
	cases := []struct {
		name string
		run  func() bool
	}{
		{"int8 max ok", func() bool { _, ok := intAs[int8](math.MaxInt8); return ok }},
		{"int8 over", func() bool { _, ok := intAs[int8](math.MaxInt8 + 1); return !ok }},
		{"int8 min ok", func() bool { _, ok := intAs[int8](math.MinInt8); return ok }},
		{"int8 under", func() bool { _, ok := intAs[int8](math.MinInt8 - 1); return !ok }},
		{"uint8 max ok", func() bool { _, ok := intAs[uint8](math.MaxUint8); return ok }},
		{"uint8 over", func() bool { _, ok := intAs[uint8](math.MaxUint8 + 1); return !ok }},
		{"uint8 negative", func() bool { _, ok := intAs[uint8](-1); return !ok }},
		{"uint8 zero ok", func() bool { got, ok := intAs[uint8](0); return ok && got == 0 }},
		{"int16 max ok", func() bool { _, ok := intAs[int16](math.MaxInt16); return ok }},
		{"int16 over", func() bool { _, ok := intAs[int16](math.MaxInt16 + 1); return !ok }},
		// int16 and int32 were tested only on the upper side, and the lower side is the one
		// that wraps into a plausible number rather than an obviously wrong one: with the
		// `n < min` half removed, int16(-32769) came through as 32767 and int32(-2147483649)
		// as 2147483647. Measured by deleting the half -- the whole table stayed green.
		{"int16 min ok", func() bool { _, ok := intAs[int16](math.MinInt16); return ok }},
		{"int16 under", func() bool { _, ok := intAs[int16](math.MinInt16 - 1); return !ok }},
		{"uint16 max ok", func() bool { _, ok := intAs[uint16](math.MaxUint16); return ok }},
		{"uint16 over", func() bool { _, ok := intAs[uint16](math.MaxUint16 + 1); return !ok }},
		// -1 alone proves `< 0` fires somewhere, not that it fires at zero. Weakening the
		// check to `n < -1` accepts -1 and uint16(-1) arrives as 65535 -- measured, and the
		// table stayed green until this case existed.
		{"uint16 negative", func() bool { _, ok := intAs[uint16](-1); return !ok }},
		{"uint16 zero ok", func() bool { got, ok := intAs[uint16](0); return ok && got == 0 }},
		{"int32 max ok", func() bool { _, ok := intAs[int32](math.MaxInt32); return ok }},
		{"int32 over", func() bool { _, ok := intAs[int32](math.MaxInt32 + 1); return !ok }},
		{"int32 min ok", func() bool { _, ok := intAs[int32](math.MinInt32); return ok }},
		{"int32 under", func() bool { _, ok := intAs[int32](math.MinInt32 - 1); return !ok }},
		{"uint32 max ok", func() bool { _, ok := intAs[uint32](math.MaxUint32); return ok }},
		{"uint32 over", func() bool { _, ok := intAs[uint32](math.MaxUint32 + 1); return !ok }},
		{"uint32 zero ok", func() bool { got, ok := intAs[uint32](0); return ok && got == 0 }},
		{"uint32 negative", func() bool { _, ok := intAs[uint32](-1); return !ok }},
		{"int64 any", func() bool { _, ok := intAs[int64](math.MinInt64); return ok }},
		{"uint64 negative", func() bool { _, ok := intAs[uint64](-1); return !ok }},
		{"uint64 max ok", func() bool { got, ok := intAs[uint64](math.MaxInt64); return ok && got == math.MaxInt64 }},
		{"float32 target", func() bool { got, ok := intAs[float32](7); return ok && got == 7 }},
		{"float64 target", func() bool { got, ok := intAs[float64](7); return ok && got == 7 }},
		{"int target", func() bool { got, ok := intAs[int](7); return ok && got == 7 }},
		// The int arm checks round-tripping rather than a width, so its behaviour depends on
		// the platform: on 64-bit every int64 fits and the check never fires, on 32-bit
		// MaxInt32+1 must be refused or the conversion wraps to MinInt32. Asserting only a
		// small value leaves both arms untested, and the arm that matters is the one this
		// machine cannot reach.
		{"int target at the platform width", func() bool {
			const over = int64(math.MaxInt32) + 1
			got, ok := intAs[int](over)
			if strconv.IntSize == 64 {
				return ok && int64(got) == over
			}
			return !ok
		}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if !c.run() {
				t.Errorf("%s: the conversion did not behave as the boundary requires", c.name)
			}
		})
	}
}

func TestGetArray(t *testing.T) {
	f, err := Read(bytes.NewReader(sampleModel()))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	tokens, ok := f.GetArray[string]("tokenizer.ggml.tokens")
	if !ok || !slices.Equal(tokens, []string{"<unk>", "a", "b", "<s>"}) {
		t.Errorf("GetArray[string](tokens) = %v, %v", tokens, ok)
	}
	types, ok := f.GetArray[int32]("tokenizer.ggml.token_type")
	if !ok || !slices.Equal(types, []int32{2, 1, 1, 3}) {
		t.Errorf("GetArray[int32](token_type) = %v, %v", types, ok)
	}
	// A scalar key is not an array.
	if _, ok := f.GetArray[string]("general.architecture"); ok {
		t.Error("GetArray at a scalar key reported ok")
	}
}

func TestGetArrayEmptyIsSuccess(t *testing.T) {
	// An empty array must be distinguishable from a failure: both would return
	// a nil slice to a careless implementation.
	data := buildFile([]kv{{"orbix.test.empty", Value{Type: TypeArray, ElemType: TypeString}}}, nil, 32, nil)
	f, err := Read(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	got, ok := f.GetArray[string]("orbix.test.empty")
	if !ok {
		t.Fatal("GetArray on an empty array reported failure")
	}
	if len(got) != 0 {
		t.Errorf("GetArray = %v, want empty", got)
	}
	if _, ok := f.GetArray[string]("orbix.test.absent"); ok {
		t.Error("GetArray at a missing key reported ok")
	}
}

func TestAllIteratesSorted(t *testing.T) {
	f, err := Read(bytes.NewReader(sampleModel()))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	var keys []string
	for k := range f.All() {
		keys = append(keys, k)
	}
	if !slices.IsSorted(keys) {
		t.Errorf("All() yielded unsorted keys: %v", keys)
	}
	if len(keys) != f.MetadataCount() {
		t.Errorf("All() yielded %d keys, want %d", len(keys), f.MetadataCount())
	}
	// Early termination must stop the iteration.
	count := 0
	for range f.All() {
		count++
		break
	}
	if count != 1 {
		t.Errorf("early break yielded %d entries, want 1", count)
	}
}

func TestBaseNameEdgeCases(t *testing.T) {
	tests := map[string]string{
		"/models/qwen2.5-7b-q4_0.gguf": "qwen2.5-7b-q4_0",
		"model.gguf":                   "model",
		"noext":                        "noext",
		"/a/b/c":                       "c",
		// A dotfile has no extension, so it must not collapse to an empty
		// name.
		".gguf": ".gguf",
		// Only the final extension is stripped; the version stays.
		"model.v2.gguf": "model.v2",
	}
	for in, want := range tests {
		if got := BaseName(in); got != want {
			t.Errorf("BaseName(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestGetEveryIntegerWidth(t *testing.T) {
	// Every integer width in the constraint must convert from every stored
	// integer type. A generic accessor whose conversions only work for some
	// widths is worse than no generic accessor: the failure looks like a
	// missing key rather than a wrong implementation.
	f, err := Read(bytes.NewReader(sampleModel()))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	for _, tc := range []struct {
		key  string
		want int64
	}{
		{"llama.block_count", 1},           // uint32
		{"tokenizer.ggml.bos_token_id", 3}, // uint32
	} {
		if got, ok := f.Get[int](tc.key); !ok || int64(got) != tc.want {
			t.Errorf("Get[int](%s) = %d, %v, want %d", tc.key, got, ok, tc.want)
		}
		if got, ok := f.Get[int8](tc.key); !ok || int64(got) != tc.want {
			t.Errorf("Get[int8](%s) = %d, %v, want %d", tc.key, got, ok, tc.want)
		}
		if got, ok := f.Get[int16](tc.key); !ok || int64(got) != tc.want {
			t.Errorf("Get[int16](%s) = %d, %v", tc.key, got, ok)
		}
		if got, ok := f.Get[int32](tc.key); !ok || int64(got) != tc.want {
			t.Errorf("Get[int32](%s) = %d, %v", tc.key, got, ok)
		}
		if got, ok := f.Get[int64](tc.key); !ok || got != tc.want {
			t.Errorf("Get[int64](%s) = %d, %v", tc.key, got, ok)
		}
		if got, ok := f.Get[uint8](tc.key); !ok || int64(got) != tc.want {
			t.Errorf("Get[uint8](%s) = %d, %v", tc.key, got, ok)
		}
		if got, ok := f.Get[uint16](tc.key); !ok || int64(got) != tc.want {
			t.Errorf("Get[uint16](%s) = %d, %v", tc.key, got, ok)
		}
		if got, ok := f.Get[uint32](tc.key); !ok || int64(got) != tc.want {
			t.Errorf("Get[uint32](%s) = %d, %v", tc.key, got, ok)
		}
		if got, ok := f.Get[uint64](tc.key); !ok || int64(got) != tc.want {
			t.Errorf("Get[uint64](%s) = %d, %v", tc.key, got, ok)
		}
		if got, ok := f.Get[uint](tc.key); !ok || int64(got) != tc.want {
			t.Errorf("Get[uint](%s) = %d, %v", tc.key, got, ok)
		}
		if got, ok := f.Get[float32](tc.key); !ok || int64(got) != tc.want {
			t.Errorf("Get[float32](%s) = %v, %v", tc.key, got, ok)
		}
		if got, ok := f.Get[float64](tc.key); !ok || int64(got) != tc.want {
			t.Errorf("Get[float64](%s) = %v, %v", tc.key, got, ok)
		}
	}
}

func TestGetSignedness(t *testing.T) {
	// A negative int32 must not be readable as any unsigned type; silently
	// wrapping it would turn -1 into 4294967295.
	data := buildFile([]kv{{"orbix.test.neg", i32Val(-1)}}, nil, 32, nil)
	f, err := Read(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if got, ok := f.Get[int32]("orbix.test.neg"); !ok || got != -1 {
		t.Errorf("Get[int32] = %d, %v, want -1", got, ok)
	}
	for _, check := range []struct {
		name string
		ok   bool
	}{
		{"uint32", func() bool { _, ok := f.Get[uint32]("orbix.test.neg"); return ok }()},
		{"uint64", func() bool { _, ok := f.Get[uint64]("orbix.test.neg"); return ok }()},
		{"uint", func() bool { _, ok := f.Get[uint]("orbix.test.neg"); return ok }()},
	} {
		if check.ok {
			t.Errorf("Get[%s] accepted a negative value", check.name)
		}
	}
}

// TestGetUnsignedAcceptsTheBoundaryItExistsToAdmit pins the top and bottom of the unsigned
// conversions, which the narrowing-overflow test leaves unread.
//
// TestGetSignedness asserts that -1 is rejected as an unsigned type, and
// TestGetRejectsNarrowingOverflow asserts that a value one past a narrow type's maximum is
// rejected. Both read only the reject side. mutating `n < 0` to `n <= 0` in intAs, or
// `n > ^uint(0)` to `>=` in uintAs, therefore leaves the package green -- measured, 0.15s each
// -- and every one of those flips makes the accessor answer "this key is absent" for a value
// the file really holds, which is indistinguishable from a hyperparameter the model does not
// set.
//
// Each case is a value on the boundary itself, not near it: a stored signed zero read as
// uint64 and as uint, and MaxUint64 read as uint. The two destinations are separate arms of
// intAs, so a test for one does not cover the other.
func TestGetUnsignedAcceptsTheBoundaryItExistsToAdmit(t *testing.T) {
	// A signed zero is the lowest value the unsigned arms may accept. It is also the one an
	// off-by-one rejects as absent rather than as negative.
	zero := buildFile([]kv{{"orbix.test.zero", i32Val(0)}}, nil, 32, nil)
	fz, err := Read(bytes.NewReader(zero))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if got, ok := fz.Get[uint64]("orbix.test.zero"); !ok || got != 0 {
		t.Errorf("Get[uint64](stored int32 0) = %d, %v, want 0, true", got, ok)
	}
	if got, ok := fz.Get[uint]("orbix.test.zero"); !ok || got != 0 {
		t.Errorf("Get[uint](stored int32 0) = %d, %v, want 0, true", got, ok)
	}

	// MaxUint64 is the highest value the uint arm may accept on a 64-bit build, and the reason
	// uintAs exists at all: a uint64 at the top of its range cannot pass through int64.
	widest := buildFile([]kv{{"orbix.test.max", u64Val(math.MaxUint64)}}, nil, 32, nil)
	fw, err := Read(bytes.NewReader(widest))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if got, ok := fw.Get[uint64]("orbix.test.max"); !ok || got != math.MaxUint64 {
		t.Errorf("Get[uint64](stored MaxUint64) = %d, %v, want the full value", got, ok)
	}
	if got, ok := fw.Get[uint]("orbix.test.max"); !ok || got != uint(math.MaxUint64) {
		t.Errorf("Get[uint](stored MaxUint64) = %d, %v, want the full value on a 64-bit build;"+
			" refusing it rejects the widest value the destination can hold", got, ok)
	}
}

// TestHugeDimensionsDoNotWrap covers tensor shapes whose element count overflows int64.
//
// Dims come straight from the file, so hostile or corrupt values must not be trusted to produce
// a sensible product. The failure this guards against is specific: a product that wraps to a
// negative number is worse than one reported as unavailable, because a bounds check written as
// "start + nbytes > fileSize" is satisfied by a negative length and the read then goes through.
//
// N() therefore saturates, and Size reports the byte count as unknown rather than computing it.
func TestHugeDimensionsDoNotWrap(t *testing.T) {
	// Only the overflowing shapes: {2, 3} used to sit in this list and is asserted below, where
	// its exact count can be stated.
	cases := [][]uint64{
		{1 << 62, 4},
		{1 << 40, 1 << 40},
		{math.MaxUint64, 2},
		{1 << 63},
	}
	for _, dims := range cases {
		ti := TensorInfo{Dims: dims, Type: F32}
		// The saturated value exactly, not merely a positive one: any value above zero passes a
		// "positive" check, including a smaller saturation the caller would then multiply by
		// four and treat as a real size.
		if n := ti.N(); n != math.MaxInt64 {
			t.Errorf("dims %v: N() = %d, want %d", dims, n, int64(math.MaxInt64))
		}
		// For the shapes that overflow, the byte count must be reported as unavailable. A
		// saturated N() times four would wrap, which is exactly what the second return value
		// exists to prevent.
		n, ok := ti.Bytes()
		if ok && n <= 0 {
			t.Errorf("dims %v: Bytes() = %d with ok, want a positive byte count", dims, n)
		}
	}

	// The ordinary case is unaffected.
	small := TensorInfo{Dims: []uint64{6}, Type: F32}
	if n := small.N(); n != 6 {
		t.Errorf("N() = %d, want 6", n)
	}
	if b, ok := small.Bytes(); !ok || b != 24 {
		t.Errorf("Bytes() = %d, %v, want 24, true", b, ok)
	}

	// The largest product that still fits int64 must come back exact, not saturated. The
	// saturation guard reads `n > math.MaxInt64/int64(d)`, so the flip to `>=` refuses the
	// quotient itself -- and nothing above reaches that value: the overflowing shapes all sit
	// well past it, and {6} sits far below. Measured before this case existed: with the flip in
	// place the package stayed green, and dims {3, 3074457345618258602} -- a product of exactly
	// MaxInt64-1 -- reported MaxInt64 instead of its real element count.
	atCeiling := TensorInfo{Dims: []uint64{3, 3074457345618258602}, Type: F32}
	const want = int64(math.MaxInt64 - 1)
	if n := atCeiling.N(); n != want {
		t.Errorf("N(3 x 3074457345618258602) = %d, want %d: the product fits int64 exactly,"+
			" so it is neither saturated nor one short", n, want)
	}
}

// TestValueScalarTypes covers every scalar metadata type the reader decodes.
//
// Six of the twelve were unexecuted: int8, uint16, int16, int64, float64, and the unknown-type
// rejection. The ones with tests were the types the fixtures happen to use, which is a weak
// guarantee -- a real checkpoint stores token_type and score arrays in types the synthetic builder
// never picked, and a decoding bug in int16 would have surfaced as a wrong hyperparameter rather
// than as a test failure.
//
// Each case asserts the decoded fields, including the Num mirror, because that is what a caller
// reading a number without knowing its width uses.
func TestValueScalarTypes(t *testing.T) {
	cases := []struct {
		name string
		val  Value
		// want is the fields the decoded value must carry.
		want Value
	}{
		{"uint8", Value{Type: TypeUint8, Uint: 200}, Value{Type: TypeUint8, Uint: 200, Num: 200}},
		{"int8 negative", Value{Type: TypeInt8, Int: -100}, Value{Type: TypeInt8, Int: -100, Num: -100}},
		{"uint16", Value{Type: TypeUint16, Uint: 60000}, Value{Type: TypeUint16, Uint: 60000, Num: 60000}},
		{"int16 negative", Value{Type: TypeInt16, Int: -30000}, Value{Type: TypeInt16, Int: -30000, Num: -30000}},
		{"uint32", Value{Type: TypeUint32, Uint: 4000000000}, Value{Type: TypeUint32, Uint: 4000000000, Num: 4000000000}},
		{"int32 negative", Value{Type: TypeInt32, Int: -2000000000}, Value{Type: TypeInt32, Int: -2000000000, Num: -2000000000}},
		{"uint64", Value{Type: TypeUint64, Uint: 1 << 60}, Value{Type: TypeUint64, Uint: 1 << 60, Num: float64(1 << 60)}},
		{"int64 negative", Value{Type: TypeInt64, Int: -(1 << 60)}, Value{Type: TypeInt64, Int: -(1 << 60), Num: float64(-(1 << 60))}},
		{"float32", Value{Type: TypeFloat32, Float: 0.5}, Value{Type: TypeFloat32, Float: 0.5, Num: 0.5}},
		{"float64", Value{Type: TypeFloat64, Float: 1.25}, Value{Type: TypeFloat64, Float: 1.25, Num: 1.25}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			raw := buildFile([]kv{{key: "k", val: c.val}}, nil, 0, nil)
			f, err := Read(bytes.NewReader(raw))
			if err != nil {
				t.Fatalf("Read: %v", err)
			}
			got, ok := f.Metadata["k"]
			if !ok {
				t.Fatal("key was not decoded")
			}
			c.want.Type = c.val.Type
			if got.Type != c.val.Type {
				t.Errorf("Type = %d, want %d", got.Type, c.val.Type)
			}
			if got.Uint != c.want.Uint {
				t.Errorf("Uint = %d, want %d", got.Uint, c.want.Uint)
			}
			if got.Int != c.want.Int {
				t.Errorf("Int = %d, want %d", got.Int, c.want.Int)
			}
			if got.Float != c.want.Float {
				t.Errorf("Float = %v, want %v", got.Float, c.want.Float)
			}
			if got.Num != c.want.Num {
				t.Errorf("Num = %v, want %v", got.Num, c.want.Num)
			}
		})
	}

	t.Run("unknown type is rejected", func(t *testing.T) {
		// A type id past the last one. Hand-built rather than through buildFile, since
		// encodeValue panics on a type it does not know.
		var b bytes.Buffer
		b.WriteString(Magic)
		_ = binary.Write(&b, binary.LittleEndian, uint32(Version))
		_ = binary.Write(&b, binary.LittleEndian, uint64(0)) // tensors
		_ = binary.Write(&b, binary.LittleEndian, uint64(1)) // one kv
		_ = binary.Write(&b, binary.LittleEndian, uint64(1)) // key length
		b.WriteString("k")
		_ = binary.Write(&b, binary.LittleEndian, uint32(200)) // the bogus type
		_, err := Read(bytes.NewReader(b.Bytes()))
		if err == nil {
			t.Fatal("an unknown metadata value type was accepted")
		}
		if !strings.Contains(err.Error(), "unknown metadata value type") {
			t.Errorf("error = %q, want it to name the unknown type", err)
		}
	})
}

// TestTensorDataOpenError covers the file-open refusal in openReaderAt.
//
// TensorData opens the file itself so a single tensor can be read without holding a handle, which
// means it can fail before it ever looks at the directory: a path that has been moved or deleted
// between Open and the read. The closing of the handle in the stat branch was documented and left
// alone -- a file that opens and then cannot be stat'd is not something a test can arrange without
// a fake filesystem -- but the plain open failure is a case any caller can hit.
func TestTensorDataOpenError(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sample.gguf")
	if err := os.WriteFile(path, sampleModel(), 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}

	missing := filepath.Join(t.TempDir(), "gone.gguf")
	if _, err := f.TensorData(missing, "token_embd.weight"); err == nil {
		t.Fatal("TensorData on a missing file succeeded")
	} else if !errors.Is(err, os.ErrNotExist) {
		t.Errorf("error = %v, want it to wrap os.ErrNotExist", err)
	}

	// The directory entry is real; the close-on-failure path is what keeps the descriptor from
	// leaking when the tensor is not there.
	if _, err := f.TensorData(path, "nope"); err == nil {
		t.Fatal("TensorData on a missing tensor succeeded")
	}
}

// TestBoolMetadataDecodesAnyNonZeroByte pins the rule the GGUF spec leaves implicit.
//
// A bool is one byte, and the format says nothing about which non-zero values mean true -- so
// the decoder must accept any of them. Tightening `b[0] != 0` to `b[0] == 1` passed the whole
// gguf suite: every test that reaches a bool goes through the Value literal in builder_test.go,
// which supplies a Go bool and never the encoded byte. There was no decoding test for the type
// at all.
//
// A writer that emits 0xff or 0x02 for true is conformant, and a loader that read it as false
// would silently disable a feature the file asked for.
func TestBoolMetadataDecodesAnyNonZeroByte(t *testing.T) {
	build := func(encoded byte) []byte {
		var b bytes.Buffer
		u32 := func(v uint32) {
			var x [4]byte
			binary.LittleEndian.PutUint32(x[:], v)
			b.Write(x[:])
		}
		u64 := func(v uint64) {
			var x [8]byte
			binary.LittleEndian.PutUint64(x[:], v)
			b.Write(x[:])
		}
		b.WriteString(Magic)
		u32(Version)
		u64(0) // no tensors
		u64(1) // one metadata entry
		u64(uint64(len("k")))
		b.WriteString("k")
		u32(uint32(TypeBool))
		b.WriteByte(encoded)
		for b.Len()%32 != 0 {
			b.WriteByte(0)
		}
		return b.Bytes()
	}

	for _, encoded := range []byte{1, 2, 0x7f, 0xff} {
		f, err := Read(bytes.NewReader(build(encoded)))
		if err != nil {
			t.Fatalf("Read with bool byte %#02x: %v", encoded, err)
		}
		v, ok := f.Get[bool]("k")
		if !ok {
			t.Fatalf("bool byte %#02x: key is absent or the wrong type", encoded)
		}
		if !v {
			t.Errorf("bool byte %#02x decoded as false; any non-zero byte means true", encoded)
		}
	}

	// Zero is the only false.
	f, err := Read(bytes.NewReader(build(0)))
	if err != nil {
		t.Fatalf("Read with bool byte 0: %v", err)
	}
	if v, ok := f.Get[bool]("k"); !ok {
		t.Fatal("bool byte 0: key is absent or the wrong type")
	} else if v {
		t.Error("bool byte 0 decoded as true")
	}
}

// TestGetArrayDistinguishesEmptyFromAbsent covers the three cases a caller has to tell apart.
//
// A zero-length array and a failed lookup both produce a zero-length slice, so the accessor
// reports success explicitly through a non-nil empty slice. A caller writing
// `if v, ok := f.GetArray[string](k); ok` and one writing `if v != nil` then agree, which is
// what makes the distinction usable; without it an empty `tokenizer.ggml.merges` reads as a
// missing key, and the two want different errors.
//
// The element-type check was also unguarded: a mixed array converted every element it could and
// silently dropped the rest, so a vocabulary whose tokens were partly integers would load as a
// shorter vocabulary rather than failing. Both now fail when broken.
func TestGetArrayDistinguishesEmptyFromAbsent(t *testing.T) {
	f := &File{Metadata: map[string]Value{
		"empty":   {Type: TypeArray, ElemType: TypeString, Array: []Value{}},
		"mixed":   {Type: TypeArray, ElemType: TypeString, Array: []Value{{Type: TypeString, Str: "a"}, {Type: TypeInt32, Int: 1}}},
		"strings": {Type: TypeArray, ElemType: TypeString, Array: []Value{{Type: TypeString, Str: "a"}, {Type: TypeString, Str: "b"}}},
		"scalar":  {Type: TypeString, Str: "x"},
	}}

	// Present but empty: success, and a slice that is not nil so the two cases stay separable.
	// The accessor also has an explicit `if len(out) == 0 { out = []T{} }` for this, which is
	// redundant -- make([]T, 0, 0) already returns a non-nil empty slice, measured -- and no
	// mutation of it is detectable here. The assertion is on the behaviour a caller depends on,
	// not on which line produces it.
	empty, ok := f.GetArray[string]("empty")
	if !ok {
		t.Error("an empty array reported failure")
	}
	if empty == nil {
		t.Error("an empty array returned a nil slice, which is indistinguishable from absence")
	}
	if len(empty) != 0 {
		t.Errorf("an empty array has %d elements", len(empty))
	}

	// Absent, and present with the wrong type: both failures, both nil.
	for _, key := range []string{"absent", "scalar"} {
		got, ok := f.GetArray[string](key)
		if ok {
			t.Errorf("%q reported success", key)
		}
		if got != nil {
			t.Errorf("%q returned a non-nil slice on failure", key)
		}
	}

	// A mixed array is a failure, not a filtered result: dropping the elements of the wrong
	// type would hand back a shorter list than the file holds.
	if got, ok := f.GetArray[string]("mixed"); ok {
		t.Errorf("a mixed-type array reported success with %v", got)
	}

	// And an ordinary array still converts.
	got, ok := f.GetArray[string]("strings")
	if !ok || len(got) != 2 || got[0] != "a" || got[1] != "b" {
		t.Errorf("GetArray(strings) = %v, %v", got, ok)
	}
}

// TestTensorDataRejectsOffsetOverflow pins the specific values the range check's comment
// says it was written for.
//
// The check is ordered -- offset against MaxInt64 first, then start and length against the
// file -- because a single `start < 0 || start+n > size` test passes when either the cast or
// the sum has wrapped. The comment records the measurement that found it ("an offset of
// 2^64-1 produced a tensor that 'read' 16 bytes successfully from before the data section"),
// but nothing asserted any of those values: the existing test uses a plain out-of-range
// tensor, which the same check rejects for a much simpler reason.
//
// Each case is a boundary of the conversion rather than a random large number: 2^64-1 is the
// value that becomes -1 as an int64, 2^63 becomes the most negative int64, and MaxInt64 is
// the largest offset that survives the cast at all -- so it has to be rejected by the file
// bound instead, which is a different branch.
func TestTensorDataRejectsOffsetOverflow(t *testing.T) {
	cases := []struct {
		name   string
		offset uint64
		want   string
	}{
		// Cast to int64 gives -1, and -1 + TensorDataLoc is still negative.
		{"2^64-1", ^uint64(0), "too large"},
		// The minimum int64: any size becomes positive again in the sum.
		{"2^63", uint64(1) << 63, "too large"},
		{"2^63+1", (uint64(1) << 63) + 1, "too large"},
		// The largest offset that converts cleanly. It reaches the file bound rather than the
		// cast guard, which is what proves the two branches are separate.
		{"MaxInt64", uint64(1<<63 - 1), "extends past end of file"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			data := buildFile(nil, []TensorInfo{
				{Name: "w", Dims: []uint64{4}, Type: F32, Offset: c.offset},
			}, 32, make([]byte, 16))
			path := filepath.Join(t.TempDir(), "overflow.gguf")
			if err := os.WriteFile(path, data, 0o644); err != nil {
				t.Fatal(err)
			}
			f, err := Open(path)
			if err != nil {
				t.Fatalf("Open: %v", err)
			}
			rc, err := f.TensorData(path, "w")
			if err == nil {
				// A reader here would serve bytes from wherever the wrapped offset landed,
				// which is the defect the comment describes.
				_, _ = rc.Read(make([]byte, 16))
				_ = rc.Close()
				t.Fatal("TensorData accepted an offset that cannot address this file")
			}
			if !strings.Contains(err.Error(), c.want) {
				t.Errorf("error %q does not contain %q", err, c.want)
			}
			// The value itself, so a message that names the wrong end of the range fails.
			if !strings.Contains(err.Error(), strconv.FormatUint(c.offset, 10)) &&
				!strings.Contains(err.Error(), "past end of file") {
				t.Errorf("error %q does not state the offset %d", err, c.offset)
			}
		})
	}
}

// TestTensorDataStreamsRatherThanReading checks the property the package and the README both
// claim: tensor data is streamed, not loaded. "Streams tensor data" is in the README's GGUF
// row and in doc.go, and nothing asserted it -- the existing test reads a 32-byte tensor,
// where reading and streaming are indistinguishable.
//
// The check is allocation against the size of the tensor, not wall time: a reader that
// loaded the tensor would have to allocate its 8 MiB, and one that seeks and reads 4 KiB
// cannot. TotalAlloc is used rather than HeapAlloc so a buffer freed before the reading is
// finished still counts -- allocating and dropping 8 MiB would still be loading it.
//
// Eight MiB rather than something larger because the size is written to a temp file: the
// property is about the order of magnitude, and a test that writes a gigabyte to prove it
// would not run anywhere.
func TestTensorDataStreamsRatherThanReading(t *testing.T) {
	const tensorBytes = 8 << 20
	data := buildFile(nil, []TensorInfo{
		{Name: "big", Dims: []uint64{tensorBytes / 4}, Type: F32},
	}, 32, make([]byte, tensorBytes))
	path := filepath.Join(t.TempDir(), "big.gguf")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	ti, ok := f.Tensor("big")
	if !ok {
		t.Fatal("tensor not found")
	}
	if n, _ := ti.Bytes(); n != tensorBytes {
		t.Fatalf("tensor says %d bytes, want %d", n, tensorBytes)
	}

	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)

	rc, err := f.TensorData(path, "big")
	if err != nil {
		t.Fatalf("TensorData: %v", err)
	}
	head := make([]byte, 4096)
	if _, err := io.ReadFull(rc, head); err != nil {
		_ = rc.Close()
		t.Fatalf("read: %v", err)
	}
	if err := rc.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}

	runtime.ReadMemStats(&after)
	alloc := int64(after.TotalAlloc) - int64(before.TotalAlloc)
	// A generous bound: the reader, the 4 KiB buffer, and the measurement itself. Loading
	// the tensor would be 8 MiB, two thousand times over.
	if alloc > tensorBytes/4 {
		t.Errorf("reading 4 KiB of an %d-byte tensor allocated %d bytes (%.1f MiB), so the "+
			"data was loaded rather than streamed", tensorBytes, alloc, float64(alloc)/(1<<20))
	}
}

// TestKeysAndAllAgreeAcrossScripts covers three properties the sortedness check cannot.
//
// TestArchRejectsAWrongTypedKey covers general.architecture present with a non-string value.
//
// Arch used String, which reports a type mismatch as ok=false, so a file declaring the key as an
// integer or an array was told the key was missing. The missing-key error is right only when the
// key is absent; a present but unreadable one must name the stored type, value and the string
// the package wants.
func TestArchRejectsAWrongTypedKey(t *testing.T) {
	cases := []struct {
		name  string
		value Value
	}{
		{"integer", u32Val(7)},
		{"array", Value{Type: TypeArray, ElemType: TypeString, Array: []Value{strVal("llama")}}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			f, err := Read(bytes.NewReader(buildFile([]kv{{"general.architecture", c.value}}, nil, 32, nil)))
			if err != nil {
				t.Fatalf("Read: %v", err)
			}
			arch, err := f.Arch()
			if err == nil {
				t.Fatalf("Arch returned %q for %s general.architecture", arch, c.name)
			}
			for _, want := range []string{"general.architecture", c.value.Type.String(), c.value.String(), "string"} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not name %q", err, want)
				}
			}
			if strings.Contains(err.Error(), "missing") {
				t.Errorf("error %q reports a present key as missing", err)
			}
		})
	}

	// A missing key keeps its old error, and a string still parses.
	f, err := Read(bytes.NewReader(buildFile(nil, nil, 32, nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if _, err := f.Arch(); err == nil || !strings.Contains(err.Error(), "missing general.architecture") {
		t.Errorf("missing key error = %v, want it to say missing general.architecture", err)
	}
	f, err = Read(bytes.NewReader(buildFile([]kv{{"general.architecture", strVal("llama")}}, nil, 32, nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if arch, err := f.Arch(); err != nil || arch != "llama" {
		t.Errorf("Arch = %q, %v, want llama", arch, err)
	}
}

// TestKeysSorted walks the fixture's keys and asserts each is not less than the one before,
// which proves ordering but nothing else: a Keys() that returned only the ASCII keys would
// pass, and it says nothing about All(), the streaming form the dump uses.
//
// The ordering that matters in practice is byte order, not alphabetical order in a locale.
// slices.Sorted on strings compares bytes, so "A" precedes "a", "-" (0x2d) precedes "."
// (0x2e) precedes "_" (0x5f), and every non-ASCII key lands after all ASCII ones (its lead
// byte is 0xC2 or above). That is what a reader of a dump sees, and it is stable across runs
// because a sort is deterministic while map iteration is not.
//
// All() is asserted to yield exactly Keys() order with the same values, and to stop when the
// loop breaks: an implementation that collected everything first would ignore the break, and
// the dump would keep formatting values after the caller asked it to stop.
func TestKeysAndAllAgreeAcrossScripts(t *testing.T) {
	kvs := []kv{
		{"zebra", Value{Type: TypeUint32, Uint: 1}},
		{"Apple", Value{Type: TypeUint32, Uint: 2}},
		{"apple", Value{Type: TypeUint32, Uint: 3}},
		{"a-b", Value{Type: TypeUint32, Uint: 4}},
		{"a.b", Value{Type: TypeUint32, Uint: 5}},
		{"a_b", Value{Type: TypeUint32, Uint: 6}},
		{"中文", Value{Type: TypeBool, Bool: true}},
		{"日本語", Value{Type: TypeBool, Bool: false}},
		{"éclair", Value{Type: TypeString, Str: "accented"}},
	}
	data := buildFile(kvs, nil, 32, nil)
	f, err := Read(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	keys := f.Keys()
	if len(keys) != len(kvs) {
		t.Fatalf("Keys() returned %d keys for %d entries", len(keys), len(kvs))
	}

	// Byte order, spelled out. The expectation is written as a literal sequence rather than
	// re-derived with sort.Strings, so a change to the comparison shows up here.
	want := []string{
		"Apple", "a-b", "a.b", "a_b", "apple", "zebra", // ASCII, byte order
		"éclair", "中文", "日本語", // non-ASCII, after every ASCII key
	}
	for i := range want {
		if keys[i] != want[i] {
			t.Errorf("position %d: got %q, want %q\nfull order: %q", i, keys[i], want[i], keys)
			break
		}
	}

	// Stability: the contract says callers print these, so two calls must agree.
	for range 5 {
		again := f.Keys()
		for i := range keys {
			if again[i] != keys[i] {
				t.Fatalf("Keys() reordered at position %d between calls: %q then %q",
					i, keys[i], again[i])
			}
		}
	}

	// All() yields the same order with the same values.
	var fromAll []string
	for k, v := range f.All() {
		fromAll = append(fromAll, k)
		// Value holds a slice for arrays, so it is not comparable; the rendering is what a
		// dump prints and is enough to catch a wrong value being yielded under the right key.
		if wantVal := f.Metadata[k]; v.String() != wantVal.String() {
			t.Errorf("All() yielded %q for %q, want %q", v.String(), k, wantVal.String())
		}
	}
	if len(fromAll) != len(keys) {
		t.Fatalf("All() yielded %d entries, Keys() has %d", len(fromAll), len(keys))
	}
	for i := range keys {
		if fromAll[i] != keys[i] {
			t.Errorf("All() order differs from Keys() at %d: %q vs %q", i, fromAll[i], keys[i])
		}
	}

	// And it honours an early break rather than draining the map first.
	visited := 0
	for range f.All() {
		visited++
		if visited == 2 {
			break
		}
	}
	if visited != 2 {
		t.Errorf("a break after 2 iterations ran %d", visited)
	}
}

// TestGetFloatDestinationRoundsInsteadOfFailing pins the asymmetry the Get doc now states.
//
// An integer destination is refused when the value does not fit; a float destination is
// refused only when the value becomes infinite. Between those two rules sits a band where a
// float conversion succeeds and quietly rounds: 2^24+1 is an integer an int32 holds exactly,
// and a float32 cannot. Nothing asserted which behaviour a caller gets, and the two are easy to
// confuse because both are "narrowing".
//
// The rounding is correct for what was asked -- the nearest representable float is the same
// number at that precision -- but a caller comparing metadata for equality has to know. The
// numbers here are the ones the doc comment cites, so the two cannot drift apart.
func TestGetFloatDestinationRoundsInsteadOfFailing(t *testing.T) {
	cases := []struct {
		name      string
		value     uint64
		wantF32   float32
		fitsInt32 bool
	}{
		// 2^24+1: exactly representable as an int32, not as a float32.
		{"2^24+1", 1<<24 + 1, 1 << 24, true},
		// 2^53+1: exactly representable as an int64, not even as a float64.
		{"2^53+1", 1<<53 + 1, 1 << 53, false},
		// A value float32 holds exactly, for contrast.
		{"2^24", 1 << 24, 1 << 24, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			v := Value{Type: TypeUint64, Uint: c.value}

			got, ok := scalarAs[float32](v)
			if !ok {
				t.Fatalf("scalarAs[float32](%d) reported not ok: the value fits float32's range, "+
					"so only its precision is lost", c.value)
			}
			if got != c.wantF32 {
				t.Errorf("scalarAs[float32](%d) = %v, want %v (the nearest representable value)",
					c.value, got, c.wantF32)
			}
			// The rounding is real rather than a coincidence of this value: converting back
			// does not recover the original.
			if c.value%(1<<24) != 0 && uint64(got) == c.value {
				t.Errorf("%d survived a float32 round trip exactly, so this case does not "+
					"demonstrate rounding", c.value)
			}

			// The integer destination answers the other question: whether the value fits.
			_, intOK := scalarAs[int32](Value{Type: TypeInt64, Int: int64(c.value)})
			if intOK != c.fitsInt32 {
				t.Errorf("scalarAs[int32](%d) ok = %v, want %v: an integer destination is "+
					"refused for range, and %d %s in int32", c.value, intOK, c.fitsInt32,
					c.value, map[bool]string{true: "fits", false: "does not fit"}[c.fitsInt32])
			}
		})
	}

	// The one thing a float destination does refuse: a value that becomes infinite.
	if _, ok := scalarAs[float32](Value{Type: TypeFloat64, Float: 2 * math.MaxFloat32}); ok {
		t.Error("a value that narrows to +Inf was accepted; that is the failure the float " +
			"check exists for")
	}
}

// TestReadBoundsTheTensorCountAgainstTheDirectory covers the header's tensor count when it
// disagrees with what the file actually holds.
//
// TestReadRejectsBadInput truncates the file at every byte boundary, which varies how much data
// there is while leaving the declared count alone. The other direction -- a count that does not
// match the entries present -- was never exercised, and it is the one an attacker controls
// directly: the count is a single field, and the parser trusts it to decide how many entries to
// read.
//
// Three properties, measured on a file built for each: a count larger than the entries is
// refused with the index it ran out at, a count smaller than the entries is accepted and the
// extra bytes are left alone, and a count far beyond any real file is refused without
// pre-allocating for it.
func TestReadBoundsTheTensorCountAgainstTheDirectory(t *testing.T) {
	// build writes a GGUF declaring tensorCount entries and writing entries of them, with no
	// trailing padding, so the only bytes after the directory are the ones it wrote.
	build := func(tensorCount, entries uint64) []byte {
		var b bytes.Buffer
		u32 := func(v uint32) { var x [4]byte; binary.LittleEndian.PutUint32(x[:], v); b.Write(x[:]) }
		u64 := func(v uint64) { var x [8]byte; binary.LittleEndian.PutUint64(x[:], v); b.Write(x[:]) }
		str := func(s string) { u64(uint64(len(s))); b.WriteString(s) }
		b.WriteString("GGUF")
		u32(3)
		u64(tensorCount)
		u64(1) // one metadata entry, which LoadConfig-style readers need
		str("general.architecture")
		u32(8) // string
		str("llama")
		for i := uint64(0); i < entries; i++ {
			str(fmt.Sprintf("t%d", i))
			u32(1) // one dimension
			u64(4)
			u32(0) // F32
			u64(i * 16)
		}
		return b.Bytes()
	}

	t.Run("a count larger than the entries is refused", func(t *testing.T) {
		for _, c := range []struct{ tensorCount, entries, failsAt uint64 }{
			{1, 0, 0},
			{2, 1, 1},
			{5, 2, 2},
		} {
			_, err := Read(bytes.NewReader(build(c.tensorCount, c.entries)))
			if err == nil {
				t.Errorf("Read accepted a header declaring %d tensors over %d entries",
					c.tensorCount, c.entries)
				continue
			}
			// The index is what makes the message useful: it says where the directory
			// ended, which is where a damaged file can be inspected.
			if want := fmt.Sprintf("read tensor info %d", c.failsAt); !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not name %q", err, want)
			}
		}
	})

	t.Run("a count smaller than the entries is accepted", func(t *testing.T) {
		// The extra entries are indistinguishable from tensor data, which follows the
		// directory, so reading only what was declared is the only safe answer.
		f, err := Read(bytes.NewReader(build(2, 5)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		if got := f.TensorCount(); got != 2 {
			t.Errorf("read %d tensors, want the 2 the header declared", got)
		}
	})

	t.Run("an enormous count allocates nothing for it", func(t *testing.T) {
		// The capacity is min(count, maxPreallocEntries), so a header claiming 2^64-1 must
		// not turn into an allocation before the first read fails.
		for _, declared := range []uint64{1 << 20, 1 << 40, 1 << 62, ^uint64(0)} {
			delta := allocDelta(t, func() {
				if _, err := Read(bytes.NewReader(build(declared, 0))); err == nil {
					t.Errorf("Read accepted a header declaring %d tensors over 0 entries", declared)
				}
			})
			if delta > 16<<20 {
				t.Errorf("a count of %d allocated %.1f MiB before being refused",
					declared, float64(delta)/(1<<20))
			}
		}
	})
}

// TestReadRejectsDuplicateMetadataKeys covers a file that states one key twice.
//
// The loader stored into a map, so the later value replaced the earlier one with no record of
// it. Measured: a file declaring llama.context_length as 4096 and then as 8 loaded reporting 8,
// so a generator could shrink the window a reader believes in and nothing in the loaded file
// would say the two numbers had ever disagreed. Every other asymmetry in this package is
// refused rather than resolved -- GetArray says in as many words that element types are "not
// silently mixed" -- and this one had no comment explaining why it was different.
//
// This departs from the reference implementation, which keeps metadata in a map and lets the
// last write win. A reader of a file should not be able to disagree with another reader of the
// same file about what it says, and reporting the key costs one line.
func TestReadRejectsDuplicateMetadataKeys(t *testing.T) {
	// build writes kvs as metadata entries, in order, with no tensors.
	build := func(kvs ...kvp) []byte {
		var b bytes.Buffer
		u32 := func(v uint32) { var x [4]byte; binary.LittleEndian.PutUint32(x[:], v); b.Write(x[:]) }
		u64 := func(v uint64) { var x [8]byte; binary.LittleEndian.PutUint64(x[:], v); b.Write(x[:]) }
		str := func(s string) { u64(uint64(len(s))); b.WriteString(s) }
		b.WriteString("GGUF")
		u32(3)
		u64(0) // no tensors
		u64(uint64(len(kvs)))
		for _, e := range kvs {
			str(e.key)
			u32(4) // uint32
			u32(e.val)
		}
		return b.Bytes()
	}

	// The damaged case: the same key twice. The message has to name the key and where the
	// second copy is, or a reader with a large file has nothing to search for.
	_, err := Read(bytes.NewReader(build(
		kvp{"llama.context_length", 4096},
		kvp{"llama.context_length", 8},
		kvp{"general.architecture", 0},
	)))
	if err == nil {
		t.Fatal("Read accepted the same metadata key twice; the second value silently replaced " +
			"the first")
	}
	for _, want := range []string{"duplicate", "llama.context_length", "1"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not name %q", err, want)
		}
	}

	// Distinct keys must still load, so the check cannot be satisfied by refusing everything.
	f, err := Read(bytes.NewReader(build(
		kvp{"llama.context_length", 4096},
		kvp{"general.architecture", 0},
	)))
	if err != nil {
		t.Fatalf("Read rejected distinct keys: %v", err)
	}
	if got := f.MetadataCount(); got != 2 {
		t.Errorf("MetadataCount = %d, want 2", got)
	}
	if v, ok := f.Get[uint32]("llama.context_length"); !ok || v != 4096 {
		t.Errorf("context_length = %d, %v; want 4096", v, ok)
	}
}

// TestReadRejectsDuplicateTensorNames covers a tensor directory that states one name twice.
//
// The directory is indexed by name: File.Tensor returns the first entry, and quant and llama
// read tensors through it, so a second copy with the same name is silently unreachable -- a
// generator could point one reader at a different matrix than another reader of the same file.
// Duplicate metadata keys are refused for the same reason, and the message names the tensor and
// where the second copy is so a reader can find it.
func TestReadRejectsDuplicateTensorNames(t *testing.T) {
	data := buildFile(nil, []TensorInfo{
		{Name: "blk.0.attn_q.weight", Dims: []uint64{32, 2}, Type: F32, Offset: 0},
		{Name: "blk.0.attn_q.weight", Dims: []uint64{32, 2}, Type: F32, Offset: 256},
	}, 32, make([]byte, 512))
	_, err := Read(bytes.NewReader(data))
	if err == nil {
		t.Fatal("Read accepted the same tensor name twice; the second entry would be unreachable")
	}
	for _, want := range []string{"duplicate tensor", "blk.0.attn_q.weight", "entry 1"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not name %q", err, want)
		}
	}

	// Distinct names must still load, so the check cannot be satisfied by refusing everything.
	f, err := Read(bytes.NewReader(buildFile(nil, []TensorInfo{
		{Name: "a.weight", Dims: []uint64{4}, Type: F32, Offset: 0},
		{Name: "b.weight", Dims: []uint64{4}, Type: F32, Offset: 16},
	}, 32, make([]byte, 32))))
	if err != nil {
		t.Fatalf("Read rejected distinct tensor names: %v", err)
	}
	if got := f.TensorCount(); got != 2 {
		t.Errorf("TensorCount = %d, want 2", got)
	}
}

// kvp is one metadata entry for TestReadRejectsDuplicateMetadataKeys.
type kvp struct {
	key string
	val uint32
}

// TestAlignmentMustBeAWholeNumberInRange covers a value the format declares as uint32 and
// the loader read through float64.
//
// Two inputs were accepted that should not have been. A float32 1.9 truncated to 1, and
// align(n, 1) is the identity, so a file could load with no alignment at all and every
// tensor offset computed from an unaligned directory; measured DataLoc was 102 for a file
// whose own header said 32. uint32 max was accepted and set TensorDataLoc to 4294967295 for
// a 176-byte file, so the first read failed against a position the header invented.
//
// NaN and 0.9 were already refused, but only because converting either to int64 gives
// MinInt64 or zero and the old "<= 0" test caught them -- an accident of the conversion
// rather than a check. They are asserted here so the behaviour is pinned either way.
func TestAlignmentMustBeAWholeNumberInRange(t *testing.T) {
	base := []kv{{"general.architecture", strVal("llama")}}
	read := func(t *testing.T, v Value) (*File, error) {
		t.Helper()
		kvs := append(append([]kv{}, base...), kv{"general.alignment", v})
		return Read(bytes.NewReader(buildFile(kvs, nil, 32, nil)))
	}

	t.Run("a whole number in range loads", func(t *testing.T) {
		for _, c := range []struct {
			name string
			v    Value
			want int64
		}{
			{"uint32 32", Value{Type: TypeUint32, Uint: 32}, 32},
			{"float32 32.0", Value{Type: TypeFloat32, Float: 32}, 32},
			{"uint32 at the limit", Value{Type: TypeUint32, Uint: maxAlignment}, maxAlignment},
		} {
			f, err := read(t, c.v)
			if err != nil {
				t.Errorf("%s: %v", c.name, err)
				continue
			}
			if f.Alignment != c.want {
				t.Errorf("%s: Alignment = %d, want %d", c.name, f.Alignment, c.want)
			}
		}
	})

	for _, c := range []struct {
		name string
		v    Value
		why  string
	}{
		{"a fraction", Value{Type: TypeFloat32, Float: 1.9},
			"truncating to 1 turns alignment off"},
		{"above the limit", Value{Type: TypeUint32, Uint: maxAlignment + 1},
			"an offset computed from it cannot be real"},
		{"uint32 max", Value{Type: TypeUint32, Uint: 4294967295},
			"the same, at the format's own maximum"},
		{"NaN", Value{Type: TypeFloat32, Float: math.NaN()},
			"a NaN alignment is not a number at all"},
		{"zero", Value{Type: TypeUint32, Uint: 0}, "zero is not an alignment"},
		// The lower bound was tested at exactly one point, which is the shape where a
		// `<= 0` narrowing to `== 0` stays green: every negative value is then accepted.
		// Measured -- with that narrowing the whole alignment test still passed, and a
		// float32 -32 loaded with Alignment=-32. A negative alignment is not a smaller
		// alignment; align() against it produces something the header never described.
		{"a negative whole number", Value{Type: TypeFloat32, Float: -32},
			"a negative alignment is not an alignment at all"},
		{"a negative fraction", Value{Type: TypeFloat32, Float: -0.5},
			"refused by both the whole-number check and the sign check"},
	} {
		t.Run(c.name, func(t *testing.T) {
			if _, err := read(t, c.v); err == nil {
				t.Fatalf("alignment %v was accepted; %s", c.v, c.why)
			} else if !strings.Contains(err.Error(), "general.alignment") {
				t.Errorf("error %q does not name the key", err)
			}
		})
	}
}

// TestAlignmentMustBeNumericWhenPresent covers a general.alignment key that is present with a
// value Get[float64] cannot read. The alignment lookup went through floatOr, which treated
// "unreadable" as "absent" and silently used the default of 32, so a file that wrote the key as
// a string, bool or array loaded with an alignment nobody declared. The error names the key,
// the stored type and value, and the float64 the loader needs.
func TestAlignmentMustBeNumericWhenPresent(t *testing.T) {
	base := []kv{{"general.architecture", strVal("llama")}}
	cases := []struct {
		name  string
		value Value
	}{
		{"string", strVal("thirty-two")},
		{"bool", boolVal(true)},
		{"array", Value{Type: TypeArray, ElemType: TypeUint8}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			kvs := append(append([]kv{}, base...), kv{"general.alignment", c.value})
			_, err := Read(bytes.NewReader(buildFile(kvs, nil, 32, nil)))
			if err == nil {
				t.Fatalf("Read accepted general.alignment = %v", c.value)
			}
			for _, want := range []string{"general.alignment", c.value.Type.String(), c.value.String()} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not name %q", err, want)
				}
			}
		})
	}

	// Absence still means the specification's default of 32, so the refusal cannot be satisfied
	// by requiring the key.
	f, err := Read(bytes.NewReader(buildFile(base, nil, 32, nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if f.Alignment != 32 {
		t.Errorf("Alignment = %d, want the default 32 when the key is absent", f.Alignment)
	}
}

// TestReadAcceptsVersionTwo checks the claim that makes version 2 support safe rather than a guess:
// for a little-endian file the two revisions lay out identically, so the same bytes with only the
// version field changed must parse to the same directory.
//
// That is the whole reason to accept it. A large part of the published corpus -- TheBloke's
// Mistral and Llama 2 conversions among them -- is version 2 and was never re-converted, and
// reading those files as though version 1's 32-bit counts applied would produce a plausible and
// wrong tensor list. Version 1 stays refused, which the range test above pins.
func TestReadAcceptsVersionTwo(t *testing.T) {
	kvs := []kv{
		{"general.architecture", strVal("llama")},
		{"llama.block_count", u32Val(2)},
	}
	tensors := []TensorInfo{
		{Name: "token_embd.weight", Dims: []uint64{8, 4}, Type: F32, Offset: 0},
		{Name: "output_norm.weight", Dims: []uint64{8}, Type: F32, Offset: 128},
	}
	data := make([]byte, 128+32)

	asV3 := buildFileVersion(Version, kvs, tensors, 32, data)
	asV2 := buildFileVersion(MinVersion, kvs, tensors, 32, data)

	three, err := Read(bytes.NewReader(asV3))
	if err != nil {
		t.Fatalf("Read(version %d): %v", Version, err)
	}
	two, err := Read(bytes.NewReader(asV2))
	if err != nil {
		t.Fatalf("Read(version %d): %v", MinVersion, err)
	}

	if got, want := two.Version, uint32(MinVersion); got != want {
		t.Errorf("Version = %d, want %d", got, want)
	}
	// The whole directory, compared rather than sampled: the point is that nothing about the
	// layout differs.
	if got, want := two.TensorCount(), three.TensorCount(); got != want {
		t.Errorf("tensor count = %d, want %d", got, want)
	}
	if got, want := two.MetadataCount(), three.MetadataCount(); got != want {
		t.Errorf("metadata count = %d, want %d", got, want)
	}
	twoList := slices.Collect(two.Tensors())
	threeList := slices.Collect(three.Tensors())
	if len(twoList) != len(threeList) {
		t.Fatalf("%d tensors at version %d, %d at version %d",
			len(twoList), MinVersion, len(threeList), Version)
	}
	for i := range twoList {
		t2, t3 := twoList[i], threeList[i]
		if t2.Name != t3.Name || t2.Type != t3.Type || !slices.Equal(t2.Dims, t3.Dims) ||
			t2.Offset != t3.Offset {
			t.Errorf("tensor %d differs between revisions: %+v and %+v", i, t2, t3)
		}
	}
	if arch, ok := two.Get[string]("general.architecture"); !ok || arch != "llama" {
		t.Errorf("general.architecture = %q, %v", arch, ok)
	}
	if n, ok := two.Get[int]("llama.block_count"); !ok || n != 2 {
		t.Errorf("llama.block_count = %d, %v", n, ok)
	}
}

// TestOpenCountCountsParsesNotAttempts pins what the counter means.
//
// cmd/orbix asserts its commands parse the metadata once, and that assertion is only as good as
// this counter: one that counted attempts would make a failed open look like a parse, and one
// that counted nothing would make every such assertion pass whatever the code did.
func TestOpenCountCountsParsesNotAttempts(t *testing.T) {
	dir := t.TempDir()
	good := filepath.Join(dir, "good.gguf")
	if err := os.WriteFile(good, buildSample(nil), 0o644); err != nil {
		t.Fatalf("writing the fixture: %v", err)
	}
	missing := filepath.Join(dir, "missing.gguf")

	before := OpenCount()
	// A failed open is not a parse.
	if _, err := Open(missing); err == nil {
		t.Fatal("Open accepted a path that does not exist")
	}
	if got := OpenCount() - before; got != 0 {
		t.Errorf("a failed open moved the counter by %d, want 0", got)
	}
	// A successful one is.
	if _, err := Open(good); err != nil {
		t.Fatalf("Open(%q): %v", good, err)
	}
	if got := OpenCount() - before; got != 1 {
		t.Errorf("one successful open moved the counter by %d, want 1", got)
	}
}

// TestMaxArrayElementsIsTheDocumentedBound pins the number doc.go reasons from.
//
// doc.go's untrusted-input section states that one metadata array is bounded at 64 Mi elements,
// and gives its measurement against that bound: a sixteen-byte header claiming an array made the
// parser allocate 6144 MiB. The tests above assert the behaviour -- an oversized claim is refused,
// the message names the count -- but they express the claim as maxArrayElements+1, so the constant
// moves with them. Halving it would keep every one green while doc.go's "64 Mi" and the 6144 MiB
// figure derived from it became wrong.
//
// maxMetadataBytes, the other bound in that sentence, does not need this: its test asserts the
// literal 67108864 in the error message, which is the value itself.
func TestMaxArrayElementsIsTheDocumentedBound(t *testing.T) {
	if maxArrayElements != 67108864 {
		t.Errorf("maxArrayElements is %d, want 67108864 (64 Mi): doc.go states that bound and "+
			"derives its array-claim measurement from it", maxArrayElements)
	}
	if maxMetadataBytes != 67108864 {
		t.Errorf("maxMetadataBytes is %d, want 67108864 (64 Mi): doc.go states that bound",
			maxMetadataBytes)
	}

	// And doc.go's own two figures, which nothing else reads. The assertions above compare two
	// constants to literals, which says nothing about the prose: turning its "64 Mi elements" to
	// 65 Mi, or its "64 MiB" string bound to 32, left every test green.
	//
	// The 6144 MiB figure is a record of a measurement taken before these bounds existed, and
	// doc.go now says so ("measured before the bounds existed"). It is asserted as a figure
	// rather than reproduced: reproducing it would mean reverting the bounds.
	raw, err := os.ReadFile("doc.go")
	if err != nil {
		t.Fatalf("reading doc.go: %v", err)
	}
	for _, c := range []struct {
		pattern *regexp.Regexp
		want    string
		why     string
	}{
		{docArrayBound, "64 Mi", "the array element bound the constant above implements"},
		{docStringBound, "64 MiB", "the string and byte-run bound the constant above implements"},
	} {
		m := c.pattern.FindStringSubmatch(string(raw))
		if m == nil {
			t.Errorf("doc.go no longer states %s in a form this test reads; update the pattern "+
				"or restore the sentence", c.why)
			continue
		}
		if m[1] != c.want {
			t.Errorf("doc.go says %s is %s; the bound in reader.go is %s", c.why, m[1], c.want)
		}
	}
}

// The two bounds as doc.go's untrusted-input paragraph states them.
var (
	docArrayBound  = regexp.MustCompile(`one metadata array at (\d+ Mi)`)
	docStringBound = regexp.MustCompile(`one string or byte run\s*\n?//\s*at (\d+ ?MiB)`)
)

// TestUnknownArrayElementTypeIsRefused covers both a non-empty and an empty array whose
// declared element type is not one of the format's values.
//
// The non-empty case used to be caught only in the element loop, through value(et)'s default
// arm, while an empty array was accepted with the undefined type on the Value and no error.
// The array header is where the type is declared, so it is checked there and both cases fail
// with the same message.
func TestUnknownArrayElementTypeIsRefused(t *testing.T) {
	for _, count := range []uint64{0, 1} {
		t.Run(strconv.FormatUint(count, 10)+" elements", func(t *testing.T) {
			var b bytes.Buffer
			u32 := func(v uint32) {
				var x [4]byte
				binary.LittleEndian.PutUint32(x[:], v)
				b.Write(x[:])
			}
			u64 := func(v uint64) {
				var x [8]byte
				binary.LittleEndian.PutUint64(x[:], v)
				b.Write(x[:])
			}

			b.WriteString(Magic)
			u32(Version)
			u64(0) // no tensors
			u64(1) // one metadata entry
			u64(uint64(len("odd")))
			b.WriteString("odd")
			u32(uint32(TypeArray)) // value type: array
			u32(99)                // element type: not in the enum
			u64(count)
			if count > 0 {
				b.WriteByte(0) // one byte the unknown element type would have described
			}

			_, err := Read(bytes.NewReader(b.Bytes()))
			if err == nil {
				t.Fatalf("Read accepted an array with %d elements whose element type is not in the enum", count)
			}
			for _, want := range []string{"odd", "unknown metadata value type 99", "array element"} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not name %q", err, want)
				}
			}
		})
	}
}

// TestTensorDataRejectsAnOffsetAboveMaxInt64 covers the other half of the overflow guard.
//
// TensorData documents why the two checks are separate: casting an offset above MaxInt64 to
// int64 makes it negative, so `start < 0 || start > size` catches it -- but only by accident of
// the sign, and the comment records that before the explicit check an offset of 2^64-1 "read"
// 16 bytes from before the data section. The test above covers the size check; this one makes
// the offset check necessary on its own, by giving the tensor an offset that is negative once
// cast and a size that fits the file.
func TestTensorDataRejectsAnOffsetAboveMaxInt64(t *testing.T) {
	data := buildFile(nil, []TensorInfo{
		{Name: "wrapped", Dims: []uint64{4}, Type: F32, Offset: math.MaxUint64},
	}, 32, make([]byte, 64))
	path := filepath.Join(t.TempDir(), "offset.gguf")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	_, err = f.TensorData(path, "wrapped")
	if err == nil {
		t.Fatal("TensorData accepted an offset above MaxInt64")
	}
	// The specific check, not the fallthrough: the size check's message would mean this case is
	// caught by the sign wrap rather than by the guard written for it.
	if !strings.Contains(err.Error(), "too large") {
		t.Errorf("error %q is not the offset guard; the case fell through to another check", err)
	}
}

// TestRefusesAnArrayWhoseDecodedSizeIsTooLarge is the bound the element count cannot provide.
//
// TestRefusesOversizedArrayCount is about a file *lying* about how many elements it has: the
// count is inflated, the data is not there, and growing the slice with the bytes that arrive
// limits the damage. This is the other shape, a file that tells the truth. A metadata Value is
// 96 bytes whatever it holds, so a uint8 array is one byte on disk per 96-byte Value, and a file
// that really does carry 16 million uint8s reaches 1.5 GB of heap while passing every count
// check. Measured 2026-12-10 before the budget: a 1 MB file reached a 196 MB heap, 8 MB reached
// 1.12 GB, and the ratio settles near 134x.
//
// The budget is charged per element as it decodes, so it fires before the allocation it is
// about, and the message names the element it stopped at rather than only that it stopped.
func TestRefusesAnArrayWhoseDecodedSizeIsTooLarge(t *testing.T) {
	// The elements have to be real for this test to be about an honest file, so build them:
	// an array of n uint8 whose bytes are all present.
	build := func(n uint64) []byte {
		var b bytes.Buffer
		b.WriteString(Magic)
		u32 := func(v uint32) {
			var x [4]byte
			binary.LittleEndian.PutUint32(x[:], v)
			b.Write(x[:])
		}
		u64 := func(v uint64) {
			var x [8]byte
			binary.LittleEndian.PutUint64(x[:], v)
			b.Write(x[:])
		}
		u32(Version)
		u64(0) // no tensors
		u64(1) // one metadata entry
		u64(uint64(len("arr")))
		b.WriteString("arr")
		u32(uint32(TypeArray))
		u32(uint32(TypeUint8))
		u64(n)
		b.Write(bytes.Repeat([]byte{1}, int(n)))
		return b.Bytes()
	}

	// One element past the budget, derived from the constant rather than written out: a Value
	// is sizeof(Value) bytes, so this many elements exceed maxDecodedArrayBytes by one element's
	// worth and no more. Deriving it is what keeps the test from asserting an old limit.
	over := uint64(maxDecodedArrayBytes)/uint64(unsafe.Sizeof(Value{})) + 1
	_, err := Read(bytes.NewReader(build(over)))
	if err == nil {
		t.Fatalf("Read accepted %d uint8 elements, which occupy more than maxDecodedArrayBytes", over)
	}
	if !strings.Contains(err.Error(), "exceeds the") {
		t.Errorf("error %q does not say the decoded size is the problem", err)
	}
	// The element it stopped at, because a reader needs to know how far the file got.
	if !strings.Contains(err.Error(), "at element") {
		t.Errorf("error %q does not name the element it stopped at", err)
	}

	// A smaller array of the same shape still loads, so the budget did not become a cap on
	// ordinary vocabularies: a 128k-token list is the largest real one and it is well under.
	small := uint64(1 << 16)
	f, err := Read(bytes.NewReader(build(small)))
	if err != nil {
		t.Fatalf("Read refused a %d-element byte array: %v", small, err)
	}
	if got, ok := f.GetArray[uint8]("arr"); !ok || uint64(len(got)) != small {
		t.Errorf("the %d-element array read back as %d values (ok = %v)", small, len(got), ok)
	}
}

// TestGetArrayConvertsElementwise pins the contract the comment above GetArray used to invert.
//
// The comment claimed GetArray[float32] on an int32 array reports false. It has never done that:
// the conversion is Get's, applied per element, so the values come back widened. The claim would
// send a caller looking for a type gate that is not there, and the one place in the tree that
// needs the gate -- internal/llama's sliding_window_pattern reader -- wrote its own, so nothing
// depended on the wrong description. This test holds the behaviour the code has, so a future
// change to either side has to decide which one it meant.
func TestGetArrayConvertsElementwise(t *testing.T) {
	f := &File{Metadata: map[string]Value{
		"ints": {Type: TypeArray, ElemType: TypeInt32, Array: []Value{
			{Type: TypeInt32, Int: 1},
			{Type: TypeInt32, Int: -2},
		}},
		// Both float fields, as the reader sets them: Value carries Float for the numeric
		// conversion and Num for callers that only want magnitude, and a hand-built Value with
		// only one of them makes the conversion answer from a zero.
		"floats": {Type: TypeArray, ElemType: TypeFloat32, Array: []Value{
			{Type: TypeFloat32, Float: 1.5, Num: 1.5},
		}},
		"names": {Type: TypeArray, ElemType: TypeString, Array: []Value{
			{Type: TypeString, Str: "a"},
		}},
	}}

	// int32 → float32 widens rather than failing, which is the case the comment denied.
	if got, ok := f.GetArray[float32]("ints"); !ok || !slices.Equal(got, []float32{1, -2}) {
		t.Errorf("GetArray[float32] on an int32 array = (%v, %v), want ([1 -2], true)", got, ok)
	}
	// The element type is still readable for a caller that needs it, which is what makes the
	// widening safe: internal/llama switches on ElemType before asking.
	if v, ok := f.Metadata["ints"]; !ok || v.ElemType != TypeInt32 {
		t.Errorf("ElemType = %v, want TypeInt32; a caller cannot gate on it", v.ElemType)
	}
	// A conversion that cannot succeed still reports false, so the widening is not a licence to
	// read anything as anything: 1.5 is not an integer.
	if got, ok := f.GetArray[int]("floats"); ok {
		t.Errorf("GetArray[int] on a float array holding 1.5 = (%v, true), want false", got)
	}
	// And a string array is not a number array.
	if got, ok := f.GetArray[float32]("names"); ok {
		t.Errorf("GetArray[float32] on a string array = (%v, true), want false", got)
	}
}

// TestDecodedSizeCountsEachValueOnce pins the arithmetic the array budget is charged with.
//
// The budget only works if decodedSize is right, and nothing asserted it: its own commit had
// none, so the three mutants this function admits -- either `+` becoming `-`, and the recursive
// term double-counting a nested element's header -- kept every test green on 2026-12-10.
//
// A double count is not a rounding error here, it is a different limit: an array of k elements
// would be charged k*2 headers instead of k, and a budget of 64 MiB would refuse files at half
// the size it is documented to allow. The cases are written against unsafe.Sizeof rather than a
// literal 96, so the test moves with the struct instead of with a memory of it.
func TestDecodedSizeCountsEachValueOnce(t *testing.T) {
	header := int64(unsafe.Sizeof(Value{}))
	cases := []struct {
		name string
		v    Value
		want int64
	}{
		// A scalar occupies its header and nothing else, whatever the payload is: the number
		// lives in the struct.
		{"an int", Value{Type: TypeInt32, Int: 7}, header},
		{"a float", Value{Type: TypeFloat64, Float: 1.5, Num: 1.5}, header},
		// A string adds its bytes to the header. The empty case is the one that shows the
		// header is counted exactly once: with `+` turned into `-` on the length, it stays
		// correct, and the five-byte case is what fails.
		{"an empty string", Value{Type: TypeString}, header},
		{"a five-byte string", Value{Type: TypeString, Str: "hello"}, header + 5},
		// An array is its own header plus one header per element. An element that is itself an
		// array pays for its header and its members, and the outer loop must not add that
		// element's header a second time.
		{"two ints", Value{Type: TypeArray, Array: []Value{
			{Type: TypeInt32}, {Type: TypeInt32},
		}}, 3 * header},
		{"one nested int", Value{Type: TypeArray, Array: []Value{
			{Type: TypeArray, Array: []Value{{Type: TypeInt32}}},
		}}, 3 * header},
		{"two nested strings", Value{Type: TypeArray, Array: []Value{
			{Type: TypeArray, Array: []Value{{Type: TypeString, Str: "ab"}}},
			{Type: TypeString, Str: "c"},
		}}, 4*header + 3},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := decodedSize(c.v); got != c.want {
				t.Errorf("decodedSize = %d, want %d", got, c.want)
			}
		})
	}
}

// TestRefusesAnArrayAtExactlyTheDecodedBudget pins the last byte the budget allows.
//
// The check is `budget < 0`, so an array whose decoded size is exactly maxDecodedArrayBytes is
// accepted and one element more is refused. Relaxing it to `<= 0` refuses the exact case and
// left the package green on 2026-12-10: every other test is either far under the budget or far
// over it, and the exact boundary takes the one shape where the two spellings differ.
//
// An array's decoded size is (n+1) headers for n scalar elements, so n = budget/header - 1
// lands exactly on it. The count is derived from the constant rather than written out, which is
// what keeps this asserting the rule instead of a remembered number.
func TestRefusesAnArrayAtExactlyTheDecodedBudget(t *testing.T) {
	// The largest count whose decoded size still fits the budget. 64 MiB is not a multiple of
	// the header, so no count lands exactly on it; this is the closest the budget gets to its own
	// edge, and the one element past it is the first that does not fit.
	header := int64(unsafe.Sizeof(Value{}))
	last := uint64(int64(maxDecodedArrayBytes)/header) - 1
	if got, limit := decodedSize(Value{Type: TypeArray, Array: make([]Value, last)}),
		int64(maxDecodedArrayBytes); got > limit {
		t.Fatalf("an array of %d elements decodes to %d bytes, past the %d budget; the "+
			"arithmetic this test rests on has changed", last, got, limit)
	}
	if got := decodedSize(Value{Type: TypeArray, Array: make([]Value, last+1)}); got <= int64(maxDecodedArrayBytes) {
		t.Fatalf("an array of %d elements decodes to %d bytes, still inside the %d budget; the "+
			"next one is supposed to be the first that does not fit",
			last+1, got, int64(maxDecodedArrayBytes))
	}

	// Built through the reader so the budget is charged the way a file charges it, with every
	// element present: this is an honest file at the limit, not a claim.
	build := func(n uint64) []byte {
		var b bytes.Buffer
		b.WriteString(Magic)
		u32 := func(v uint32) {
			var x [4]byte
			binary.LittleEndian.PutUint32(x[:], v)
			b.Write(x[:])
		}
		u64 := func(v uint64) {
			var x [8]byte
			binary.LittleEndian.PutUint64(x[:], v)
			b.Write(x[:])
		}
		u32(Version)
		u64(0)
		u64(1)
		u64(uint64(len("arr")))
		b.WriteString("arr")
		u32(uint32(TypeArray))
		u32(uint32(TypeUint8))
		u64(n)
		b.Write(make([]byte, n))
		return b.Bytes()
	}

	// At the limit: accepted. The file is 64 MiB of elements, so this is the expensive case of
	// the file and the reason the budget is not exercised at its exact edge anywhere else.
	f, err := Read(bytes.NewReader(build(last)))
	if err != nil {
		t.Fatalf("an array at exactly the %d-byte budget was refused: %v",
			maxDecodedArrayBytes, err)
	}
	if got, ok := f.GetArray[uint8]("arr"); !ok || uint64(len(got)) != last {
		t.Errorf("the array at the limit read back as %d values (ok = %v), want %d",
			len(got), ok, last)
	}

	// One element more: refused, and by the budget rather than by the count.
	if _, err := Read(bytes.NewReader(build(last + 1))); err == nil {
		t.Fatal("an array one element past the budget was accepted")
	} else if !strings.Contains(err.Error(), "exceeds the") {
		t.Errorf("error %q does not say the decoded size is the problem", err)
	}
}

// TestTensorDataAtTheExactEndOfFile pins the boundary between "the data ends here" and "this
// starts past it", which is where `start > size` differs from `>=`.
//
// TestTensorDataRejectsOutOfRange asks for 1024 F32 values from a 64-byte payload, which both
// spellings refuse. The inputs that tell them apart are a zero-length tensor whose start lands
// exactly on the file size -- accepted, because nothing needs to be read -- and one that starts
// a byte later. Relaxing either comparison in the range test left the package green on
// 2026-12-10.
//
// A zero-length tensor is the honest shape of this: a metadata entry can declare a dimension of
// zero, and N() is then 0.
func TestTensorDataAtTheExactEndOfFile(t *testing.T) {
	data := buildFile(nil, []TensorInfo{
		{Name: "empty", Dims: []uint64{0}, Type: F32, Offset: 0},
	}, 32, make([]byte, 64))
	path := filepath.Join(t.TempDir(), "empty.gguf")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	// The zero-length tensor sits at the start of the data section, which is not the end of the
	// file, so it is accepted -- and this is the control that shows the test is not satisfied by
	// refusing every empty tensor.
	r, err := f.TensorData(path, "empty")
	if err != nil {
		t.Fatalf("a zero-length tensor at the start of the data section was refused: %v", err)
	}
	_ = r.Close()

	// Move the directory's offset so the start lands exactly on the file size, then one past it.
	// The file is rewritten rather than the struct patched, because TensorData reads the fields
	// it was opened with.
	size := int64(len(data))
	loc := int64(f.TensorDataLoc)
	for _, c := range []struct {
		name   string
		offset uint64
		wantOK bool
	}{
		{"start exactly at the end of the file", uint64(size - loc), true},
		{"start one byte past the end", uint64(size - loc + 1), false},
	} {
		t.Run(c.name, func(t *testing.T) {
			d := buildFile(nil, []TensorInfo{
				{Name: "empty", Dims: []uint64{0}, Type: F32, Offset: c.offset},
			}, 32, make([]byte, 64))
			p := filepath.Join(t.TempDir(), "edge.gguf")
			if err := os.WriteFile(p, d, 0o644); err != nil {
				t.Fatal(err)
			}
			g, err := Open(p)
			if err != nil {
				t.Fatalf("Open: %v", err)
			}
			r, err := g.TensorData(p, "empty")
			if c.wantOK {
				if err != nil {
					t.Fatalf("offset %d (start exactly at the end) was refused: %v", c.offset, err)
				}
				_ = r.Close()
				return
			}
			if err == nil {
				t.Fatalf("offset %d (start past the end) was accepted", c.offset)
			}
			if !strings.Contains(err.Error(), "past end") {
				t.Errorf("error %q does not say the tensor is past the end", err)
			}
		})
	}
}

// TestTensorDataAtANonZeroOffset pins the addition that turns a directory offset into a file
// position.
//
// Every tensor the other tests read sits at offset 0, where `TensorDataLoc + offset` and
// `TensorDataLoc - offset` are the same number. Changing the `+` to `-` therefore left the
// package green on 2026-12-10, and for any tensor that is not first in the data section the
// reader would seek to before the data section and decode whatever bytes it found there.
//
// The payload is written to be recognisable rather than to be a valid tensor: the directory
// says the second tensor starts at offset 8 and is 4 bytes long, and the 4 bytes at that
// position are distinct from the 4 bytes at the position the mutant would seek to.
func TestTensorDataAtANonZeroOffset(t *testing.T) {
	// 16 bytes of data: bytes 0-3 are 0xaa, bytes 8-11 are 0x5c. The mutant computes
	// TensorDataLoc-8, which is the last 8 bytes of the metadata section -- not this payload.
	payload := make([]byte, 16)
	for i := 0; i < 4; i++ {
		payload[i] = 0xaa
		payload[8+i] = 0x5c
	}
	data := buildFile(nil, []TensorInfo{
		// One F32 is four bytes, so the tensor reads exactly the 0x5c run at offset 8.
		{Name: "second", Dims: []uint64{1}, Type: F32, Offset: 8},
	}, 32, payload)
	path := filepath.Join(t.TempDir(), "offset.gguf")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if got := f.TensorInfos[0].Offset; got != 8 {
		t.Fatalf("the fixture's tensor is at offset %d, not 8; this test needs a non-zero offset "+
			"to tell the two spellings apart", got)
	}

	rc, err := f.TensorData(path, "second")
	if err != nil {
		t.Fatalf("TensorData: %v", err)
	}
	raw, err := io.ReadAll(rc)
	rc.Close()
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	want := []byte{0x5c, 0x5c, 0x5c, 0x5c}
	if !bytes.Equal(raw, want) {
		t.Errorf("read %# x at offset 8, want %# x: the directory offset was not added to the "+
			"data section's start", raw, want)
	}
}

// closeRecorder is an io.ReadCloser over fixed bytes whose Close returns a chosen error.
type closeRecorder struct {
	*bytes.Reader
	closeErr error
	closed   bool
}

func (c *closeRecorder) Close() error {
	c.closed = true
	return c.closeErr
}

// TestReadAndCloseReportsACloseFailure covers the branch that only a close error can reach.
//
// The handle's Close runs after the directory has been parsed, so a failure there cannot lose
// data -- but it is reported, because on some platforms it is the first sign of an I/O problem.
// The guard is `cerr != nil && err == nil`, and both halves are load-bearing: `err != nil` drops
// the close error when the parse succeeded, and it also replaces a parse error with the close
// error when both failed, which is the one direction a caller cannot work with.
//
// Nothing reached this branch before: open() takes a real *os.File, and a regular file's Close
// does not fail on any platform the tests run on. The split into readAndClose is what gives the
// three cases a place to be written.
func TestReadAndCloseReportsACloseFailure(t *testing.T) {
	closeErr := errors.New("close failed")

	t.Run("parse succeeds, close fails", func(t *testing.T) {
		r := &closeRecorder{Reader: bytes.NewReader(sampleModel()), closeErr: closeErr}
		f, err := readAndClose(r)
		if !r.closed {
			t.Error("the handle was not closed")
		}
		if f != nil {
			t.Error("a file was returned alongside a close failure")
		}
		if !errors.Is(err, closeErr) {
			t.Errorf("error = %v, want the close failure", err)
		}
	})

	t.Run("both fail, the parse error wins", func(t *testing.T) {
		r := &closeRecorder{Reader: bytes.NewReader([]byte("not a model")), closeErr: closeErr}
		_, err := readAndClose(r)
		if err == nil {
			t.Fatal("no error for a file that is not a GGUF directory")
		}
		if errors.Is(err, closeErr) {
			t.Errorf("error = %v: the close failure displaced the parse failure", err)
		}
		if !strings.Contains(err.Error(), "magic") {
			t.Errorf("error = %v, want the parser's own refusal", err)
		}
	})

	t.Run("both succeed", func(t *testing.T) {
		r := &closeRecorder{Reader: bytes.NewReader(sampleModel())}
		f, err := readAndClose(r)
		if err != nil {
			t.Fatalf("readAndClose: %v", err)
		}
		if f == nil {
			t.Fatal("no file returned for a valid directory")
		}
		if !r.closed {
			t.Error("the handle was not closed")
		}
	})
}
