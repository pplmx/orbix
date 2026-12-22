package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
)

// TestInspectReportsPreTokenizer checks the line a reader needs before judging a model's
// output quality: whether this build reproduces the file's pre-tokenizer.
//
// The failure it guards against is silence. An unimplemented family splits text as one
// chunk, which produces tokens the model was never trained on; the model still answers, so
// nothing looks broken. Printing the state is the only place a user can find that out.
func TestInspectReportsPreTokenizer(t *testing.T) {
	cases := []struct {
		pre  string
		want string
	}{
		{"qwen2", "implemented"},
		{"default", "implemented"},
		{"deepseek-v3", "implemented"},
		{"tekken", "implemented"},
		// Every name llama.cpp maps to a family is implemented now, so the warning path is
		// covered in the tokenize package against the branch itself rather than through a
		// real name here. What is left to distinguish is a name that is not a family.
		{"kimi-k2", "implemented"},
		{"qwen-2", "NOT a name this package knows"},
	}
	for _, c := range cases {
		path := gguftest.Model{
			Vocab:          []string{"<unk>", "<s>", "</s>", "\u2581", "a"},
			Merges:         []string{"a a"},
			TokenizerModel: "gpt2",
			NoBytes:        true,
			Pre:            c.pre,
			ContextLen:     64,
		}.Write(t, t.TempDir())
		f, err := gguf.Open(path)
		if err != nil {
			t.Fatalf("Open: %v", err)
		}
		var buf bytes.Buffer
		if err := inspect(&buf, f, path, inspectOptions{}); err != nil {
			t.Fatalf("inspect: %v", err)
		}
		out := buf.String()
		if !strings.Contains(out, "Pre-tokenizer") {
			t.Fatalf("pre=%q: output has no Pre-tokenizer line:\n%s", c.pre, out)
		}
		if !strings.Contains(out, c.want) {
			t.Errorf("pre=%q: output does not say %q:\n%s", c.pre, c.want, out)
		}
		// "implemented" is a substring of "NOT implemented", so the assertion above cannot
		// tell the two apart: emitting the warning for every family passed this test. The
		// warning text is checked for directly instead.
		if c.want == "implemented" && strings.Contains(out, "NOT implemented") {
			t.Errorf("pre=%q: reported as implemented but the output warns it is not:\n%s", c.pre, out)
		}
		// The Tokenizer line repeats the family by name, and the name is what a reader compares
		// against the checkpoint's own metadata. `if name == ""` inverted made every file with a
		// pre-tokenizer claim it had none -- the "Pre-tokenizer implemented" row above still
		// appeared, so the assertions above could not see it. Measured 2026-12-10.
		if !strings.Contains(out, "pre-tokenizer "+c.pre+",") &&
			!strings.Contains(out, "pre-tokenizer "+c.pre+"\n") {
			t.Errorf("pre=%q: the Tokenizer line does not name the family:\n%s", c.pre, out)
		}
		if strings.Contains(out, "(absent; llama.cpp applies none") {
			t.Errorf("pre=%q: a file that declares a pre-tokenizer was described as absent:\n%s",
				c.pre, out)
		}
	}
}

// TestJSONValueKeepsTheDeclaredWidth covers the type projection behind `model inspect --json`.
//
// The switch is on the GGUF type rather than on the field that happens to be populated,
// because the type is what the file records: a uint64 holding 5 is still an unsigned integer,
// and a script comparing against a Go int should see the width the file declares. Three of the
// eight type cases were unexercised -- uint64, int64 and float64 -- and dropping any of them
// passed the cmd suite, because every fixture and checkpoint the tests use carries only
// uint32/int32/float32 metadata.
//
// Dropping one does not fail loudly: the value falls to the default, which renders the summary
// form as a STRING. A JSON consumer then gets "1099511627776" instead of the number, and a
// comparison against a bound either misparses or silently types differently.
func TestJSONValueKeepsTheDeclaredWidth(t *testing.T) {
	cases := []struct {
		name string
		in   gguf.Value
		want any
	}{
		{"uint8", gguf.Value{Type: gguf.TypeUint8, Uint: 200}, uint64(200)},
		{"uint16", gguf.Value{Type: gguf.TypeUint16, Uint: 65535}, uint64(65535)},
		{"uint32", gguf.Value{Type: gguf.TypeUint32, Uint: 1 << 31}, uint64(1 << 31)},
		// Above int64's range, so a narrower handling would show up as a wrong number rather
		// than merely a different width.
		{"uint64", gguf.Value{Type: gguf.TypeUint64, Uint: 1 << 63}, uint64(1 << 63)},
		{"int8", gguf.Value{Type: gguf.TypeInt8, Int: -128}, int64(-128)},
		{"int16", gguf.Value{Type: gguf.TypeInt16, Int: -32768}, int64(-32768)},
		{"int32", gguf.Value{Type: gguf.TypeInt32, Int: -1 << 31}, int64(-1 << 31)},
		{"int64", gguf.Value{Type: gguf.TypeInt64, Int: -1 << 62}, int64(-1 << 62)},
		// The value a float32 actually holds: the reader widens the stored bits and keeps
		// the full float64 expansion, so a projection that widened it unchanged would emit
		// 9.999999747378752e-06 for a file that says 1e-5. FormatFloat narrows to 32 bits
		// before formatting, which is why the expected value is the round number.
		{"float32", gguf.Value{Type: gguf.TypeFloat32, Float: float64(float32(1e-5))}, 1e-5},
		{"float64", gguf.Value{Type: gguf.TypeFloat64, Float: 1e-300}, 1e-300},
		{"bool", gguf.Value{Type: gguf.TypeBool, Bool: true}, true},
		{"string", gguf.Value{Type: gguf.TypeString, Str: "hi"}, "hi"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := jsonValue(c.in)
			// The dynamic type matters as much as the value: that is what the width of the
			// JSON number follows from.
			if got != c.want {
				t.Errorf("jsonValue(%v) = %#v, want %#v", c.in.Type, got, c.want)
			}
			if wantT, gotT := reflect.TypeOf(c.want), reflect.TypeOf(got); wantT != gotT {
				t.Errorf("jsonValue(%v) returned %v, want %v", c.in.Type, gotT, wantT)
			}
		})
	}

	// A non-finite float has to survive to the encoder, and this is where it does so. A GGUF
	// float is any bit pattern and the reader accepts whatever the bits say, so a checkpoint
	// carrying a NaN is legal input; encoding/json refuses NaN and both infinities because
	// JSON's number grammar has no token for them, and a value returned here unchanged makes
	// the whole document fail rather than one field. Measured before the fix: a file with
	// test.nan made `model inspect --json` print "orbix: json: unsupported value: NaN" and
	// nothing else, so no metadata could be read at all.
	//
	// The string spelling is asserted rather than merely "not a float", because "NaN", "+Inf"
	// and "-Inf" are what strconv produces and what a reader can recognise. A null would
	// decode as absent and a zero as a real number; both lose the fact the file records.
	nonFinite := []struct {
		name string
		in   gguf.Value
		want string
	}{
		{"NaN", gguf.Value{Type: gguf.TypeFloat64, Float: math.NaN()}, "NaN"},
		{"+Inf", gguf.Value{Type: gguf.TypeFloat64, Float: math.Inf(1)}, "+Inf"},
		{"-Inf", gguf.Value{Type: gguf.TypeFloat64, Float: math.Inf(-1)}, "-Inf"},
		{"float32 NaN", gguf.Value{Type: gguf.TypeFloat32, Float: math.NaN()}, "NaN"},
	}
	for _, c := range nonFinite {
		t.Run(c.name, func(t *testing.T) {
			if got := jsonValue(c.in); got != c.want {
				t.Errorf("jsonValue(%v) = %#v, want the string %q", c.in.Type, got, c.want)
			}
		})
	}

	// The default keeps an array as its summary text, so a script can still see that a key
	// holds an array rather than getting a silently empty value.
	got := jsonValue(gguf.Value{Type: gguf.TypeArray, ElemType: gguf.TypeInt32})
	if _, ok := got.(string); !ok {
		t.Errorf("an array projected to %T, want the summary string", got)
	}

	// And the shape of that summary, which docs/cli.md spells out with examples a reader takes
	// as real. "[151936 string]" is the form: a bracketed count, a space, the element type. The
	// check above only proved it was *a* string, so a rewrite to "151936 ints" passed it.
	//
	// This is asserted against the formatter rather than against a checkpoint, because the doc's
	// examples are only reachable with a vocabulary-sized array and building one per element type
	// is what this table does.
	for _, c := range []struct {
		elem gguf.ValueType
		want string
	}{
		{gguf.TypeString, "[151936 string]"},
		{gguf.TypeInt32, "[151936 int32]"},
		{gguf.TypeFloat32, "[262144 float32]"},
	} {
		n := 151936
		if c.elem == gguf.TypeFloat32 {
			n = 262144 // the SentencePiece scores array docs/cli.md names
		}
		v := gguf.Value{Type: gguf.TypeArray, ElemType: c.elem, Array: make([]gguf.Value, n)}
		if got := jsonValue(v); got != c.want {
			t.Errorf("a %d-element %v array projected to %#v, want %q -- docs/cli.md shows this "+
				"form and a reader copies it", n, c.elem, got, c.want)
		}
	}
}

// TestErrWriterRemembersTheFirstFailure covers the "check once instead of at every call site"
// contract that errWriter's comment describes.
//
// Two behaviours matter and neither was tested. After a write fails, every later write must
// return that same error rather than trying the underlying writer again -- a sequence of prints
// that kept calling a broken writer would report the failure N times, or (worse, if the writer
// recovered) not at all. And a successful write must clear nothing: the first error is the one
// reported, because it is the one that explains the truncated output.
func TestErrWriterRemembersTheFirstFailure(t *testing.T) {
	first := errors.New("first failure")
	second := errors.New("second failure")

	t.Run("a failure is remembered and not retried", func(t *testing.T) {
		inner := &countingWriter{err: first}
		ew := &errWriter{w: inner}

		if _, err := ew.Write([]byte("a")); !errors.Is(err, first) {
			t.Fatalf("first write returned %v, want the underlying error", err)
		}
		calls := inner.calls
		for i := range 3 {
			_, err := ew.Write([]byte("b"))
			if !errors.Is(err, first) {
				t.Fatalf("write %d after a failure returned %v, want the remembered error", i+2, err)
			}
		}
		// The stored error is what a caller checks once at the end, and the inner writer was
		// not asked again: retrying a broken writer is what the memo exists to prevent.
		if ew.err != first {
			t.Errorf("errWriter.err = %v, want the first error", ew.err)
		}
		if inner.calls != calls {
			t.Errorf("the underlying writer was called %d more times after it failed", inner.calls-calls)
		}
	})

	t.Run("the first error wins", func(t *testing.T) {
		// A writer that fails differently each time: only the first may be reported.
		inner := &countingWriter{err: first}
		ew := &errWriter{w: inner}
		if _, err := ew.Write(nil); !errors.Is(err, first) {
			t.Fatalf("first write returned %v", err)
		}
		inner.err = second
		if _, err := ew.Write(nil); !errors.Is(err, first) {
			t.Errorf("after a later failure errWriter reported %v, want the first one", err)
		}
	})

	t.Run("success passes through", func(t *testing.T) {
		var buf bytes.Buffer
		ew := &errWriter{w: &buf}
		for _, s := range []string{"a", "b", "c"} {
			if _, err := ew.Write([]byte(s)); err != nil {
				t.Fatalf("Write(%q) = %v", s, err)
			}
		}
		if got := buf.String(); got != "abc" {
			t.Errorf("wrote %q, want abc", got)
		}
		if ew.err != nil {
			t.Errorf("a successful run left err = %v", ew.err)
		}
	})
}

// countingWriter fails with err and counts how many times it was asked to write.
type countingWriter struct {
	err   error
	calls int
}

func (w *countingWriter) Write(p []byte) (int, error) {
	w.calls++
	return 0, w.err
}

// TestModelSubcommandDispatch covers the three ways `orbix model` can be called and the three
// spellings of its help.
//
// Every alias has to work: an operator who types `orbix model help` after a failed first
// attempt must not be told the subcommand is unknown. Narrowing the case to just `-h` passed the
// cmd suite, because nothing called cmdModel at all -- the inspect tests go straight to the
// function below it.
func TestModelSubcommandDispatch(t *testing.T) {
	t.Run("no subcommand names what to type", func(t *testing.T) {
		err := cmdModel(nil)
		if err == nil {
			t.Fatal("cmdModel accepted an empty argument list")
		}
		if !strings.Contains(err.Error(), "inspect") {
			t.Errorf("error %q does not name the subcommand to use", err)
		}
	})

	t.Run("an unknown subcommand is named", func(t *testing.T) {
		err := cmdModel([]string{"inspekt"})
		if err == nil {
			t.Fatal("cmdModel accepted an unknown subcommand")
		}
		if !strings.Contains(err.Error(), "inspekt") {
			t.Errorf("error %q does not quote what was typed", err)
		}
		if !strings.Contains(err.Error(), "inspect") {
			t.Errorf("error %q does not name the subcommand to use", err)
		}
	})

	t.Run("every help spelling prints the usage", func(t *testing.T) {
		for _, spelling := range []string{"help", "--help", "-h"} {
			// cmdModel prints to os.Stdout, so this capture does not see it; what is asserted
			// is that the call succeeds rather than returning "unknown subcommand".
			if err := cmdModel([]string{spelling}); err != nil {
				t.Errorf("model %s: %v", spelling, err)
			}
		}
	})

	t.Run("a flag after the path is reported as ordering", func(t *testing.T) {
		// Go's flag package stops at the first non-flag, so `inspect path --json` parses no
		// flags and counts --json as a second path. "got 2" would not say that.
		err := cmdModelInspect([]string{"unused.gguf", "--json"})
		if err == nil {
			t.Fatal("model inspect accepted a flag after the path")
		}
		if !strings.Contains(err.Error(), "flags must come before") {
			t.Errorf("error %q does not explain the ordering", err)
		}
	})

	// The other four commands fall back to ORBIX_MODEL, this one does not, and a caller who
	// exports it runs `model inspect` bare expecting the same thing. Saying the variable is
	// not used answers the question the message would otherwise leave open.
	t.Run("a set ORBIX_MODEL is called out as not used", func(t *testing.T) {
		t.Setenv("ORBIX_MODEL", "/some/checkpoint.gguf")
		err := cmdModelInspect(nil)
		if err == nil {
			t.Fatal("model inspect accepted no path")
		}
		if !strings.Contains(err.Error(), "ORBIX_MODEL is not used here") {
			t.Errorf("error %q does not say the variable is ignored", err)
		}
		// The variable must not be read as the path either: that would inspect a file the
		// caller did not name, which is the reason it is not consulted.
		if strings.Contains(err.Error(), "/some/checkpoint.gguf") {
			t.Errorf("error %q used ORBIX_MODEL as a path", err)
		}
	})

	// With the variable unset the message stays the plain one: there is no expectation to
	// correct, so naming the variable would only add a line to read.
	t.Run("without the variable the message is unchanged", func(t *testing.T) {
		t.Setenv("ORBIX_MODEL", "")
		err := cmdModelInspect(nil)
		if err == nil {
			t.Fatal("model inspect accepted no path")
		}
		if strings.Contains(err.Error(), "ORBIX_MODEL") {
			t.Errorf("error %q mentions ORBIX_MODEL with none set", err)
		}
	})

	// A path beginning with a dash is reachable through "--", the same escape `run` documents for
	// a dash-leading prompt. What makes it work is that flag.Parse consumes the separator, so
	// fs.Args() holds only the path and the ordering check above never sees a leading dash. That
	// is standard-library behaviour rather than this package's, which is why the assertion is on
	// the FlagSet: it pins the premise the ordering check depends on, and would fail loudly if a
	// future refactor stopped parsing through flag.Parse.
	t.Run("a dash-leading path after -- is a path", func(t *testing.T) {
		fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
		fs.Bool("json", false, "unused")
		if err := fs.Parse([]string{"--", "-weird.gguf"}); err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if fs.NArg() != 1 || fs.Arg(0) != "-weird.gguf" {
			t.Errorf("after --: NArg=%d Arg(0)=%q, want one argument \"-weird.gguf\"",
				fs.NArg(), fs.Arg(0))
		}
	})
}

// TestInspectSurvivesAFileWithNoMetadata covers the two degraded paths of the inspect report.
//
// A GGUF file may carry no metadata at all: the format allows it, and a converter writing a bare
// tensor directory produces one. The report still has to describe what it can rather than stopping,
// because the reader's question -- "what is this file?" -- is answered by the tensor list and the
// version even when the architecture and tokenizer are absent.
//
// Both lines were uncovered: the architecture printed "(unknown)" and the tokenizer printed
// "(unusable: ...)". They matter because the alternative is an error that hides the tensor
// directory, which is the only part of such a file that is informative.
func TestInspectSurvivesAFileWithNoMetadata(t *testing.T) {
	// GGUF v3 with no key/value pairs and no tensors, which is the smallest valid file.
	var b []byte
	b = append(b, []byte("GGUF")...)
	var u32 [4]byte
	binary.LittleEndian.PutUint32(u32[:], 3)
	b = append(b, u32[:]...)
	var u64 [8]byte
	binary.LittleEndian.PutUint64(u64[:], 0) // no tensors
	b = append(b, u64[:]...)
	binary.LittleEndian.PutUint64(u64[:], 0) // no metadata
	b = append(b, u64[:]...)

	path := filepath.Join(t.TempDir(), "bare.gguf")
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatalf("writing the file: %v", err)
	}

	var runErr error
	out := captureStdout(t, func() { runErr = run([]string{"model", "inspect", path}) })
	if runErr != nil {
		t.Fatalf("inspect refused a file with no metadata: %v", runErr)
	}
	// The writer is a tabwriter, so the fields are separated by runs of spaces rather than by
	// tabs; the assertions match the label and value without assuming a separator.
	for _, want := range []string{
		"Architecture",
		"(unknown)",
		"(unusable:",
		"GGUF version",
		"Tensors",
		// The name falls back to the file's base name, which is the only identifier such a
		// file has.
		"bare",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("report does not contain %q:\n%s", want, out)
		}
	}

	// A file that names an unknown architecture still reports it rather than the fallback, so the
	// two cases are distinguishable to a reader.
	named := gguftest.Model{Arch: "gemma", NoEOS: true}.Write(t, t.TempDir())
	out = captureStdout(t, func() { runErr = run([]string{"model", "inspect", named}) })
	if runErr != nil {
		t.Fatalf("inspect refused an unknown architecture: %v", runErr)
	}
	if !strings.Contains(out, "gemma") {
		t.Errorf("an unknown-but-named architecture did not print its name:\n%s", out)
	}
}

// TestInspectMarksAnUnsizeableTypePartial covers the "(partial)" suffix on a row whose byte count
// could not be computed.
//
// The suffix exists so a reader is not told a confident number for a type this build cannot size:
// the count of tensors is still exact, the size is not. Nothing tested it -- removing the suffix and
// forcing the flag false both passed.
//
// The file is hand-built because the fixture writer only emits F32 tensors, and the condition is a
// type the package does not know.
func TestInspectMarksAnUnsizeableTypePartial(t *testing.T) {
	var b []byte
	b = append(b, []byte("GGUF")...)
	var u32 [4]byte
	var u64 [8]byte
	binary.LittleEndian.PutUint32(u32[:], 3)
	b = append(b, u32[:]...)
	binary.LittleEndian.PutUint64(u64[:], 1) // one tensor
	b = append(b, u64[:]...)
	binary.LittleEndian.PutUint64(u64[:], 0) // no metadata
	b = append(b, u64[:]...)
	// The tensor: name, one dimension, an unknown type id, offset.
	var nameLen [8]byte
	binary.LittleEndian.PutUint64(nameLen[:], 1)
	b = append(b, nameLen[:]...)
	b = append(b, 'w')
	binary.LittleEndian.PutUint32(u32[:], 1)
	b = append(b, u32[:]...)
	binary.LittleEndian.PutUint64(u64[:], 4) // one dimension: 4
	b = append(b, u64[:]...)
	binary.LittleEndian.PutUint32(u32[:], 9999) // not a type this build knows
	b = append(b, u32[:]...)
	binary.LittleEndian.PutUint64(u64[:], 0) // offset
	b = append(b, u64[:]...)

	path := filepath.Join(t.TempDir(), "odd.gguf")
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatalf("writing the file: %v", err)
	}

	out := captureStdout(t, func() {
		if err := run([]string{"model", "inspect", path}); err != nil {
			t.Errorf("inspect refused a file with an unknown tensor type: %v", err)
		}
	})
	if !strings.Contains(out, "(partial)") {
		t.Errorf("a row whose size could not be computed is not marked partial:\n%s", out)
	}
	// And the tensor itself still appears, so the reader knows how many there are.
	if !strings.Contains(out, "w") {
		t.Errorf("the tensor is missing from the report:\n%s", out)
	}
}

// TestInspectJSONSurvivesNonFiniteFloats is the end-to-end half of the NaN case.
//
// The unit test above pins what jsonValue returns for one value. This drives the command with
// a real file, because the failure it guards against was not in the projection alone: encoding
// a document that held a NaN made the whole write fail, so the command printed one line and
// exited non-zero, and a reader could get nothing out of a file whose other 17 keys were
// perfectly ordinary.
//
// The assertion is that the output parses as JSON at all, then that the values are where they
// belong. A test that only checked for the absence of an error would pass on an empty document.
func TestInspectJSONSurvivesNonFiniteFloats(t *testing.T) {
	var b []byte
	var u32 [4]byte
	var u64 [8]byte

	putStr := func(v string) []byte {
		binary.LittleEndian.PutUint64(u64[:], uint64(len(v)))
		return append(append([]byte(nil), u64[:]...), v...)
	}
	putKey := func(key string, typ uint32) {
		b = append(b, putStr(key)...)
		binary.LittleEndian.PutUint32(u32[:], typ)
		b = append(b, u32[:]...)
	}
	putF64 := func(key string, bits uint64) {
		putKey(key, 12) // float64
		binary.LittleEndian.PutUint64(u64[:], bits)
		b = append(b, u64[:]...)
	}

	b = append(b, []byte("GGUF")...)
	binary.LittleEndian.PutUint32(u32[:], 3)
	b = append(b, u32[:]...)
	binary.LittleEndian.PutUint64(u64[:], 0) // no tensors
	b = append(b, u64[:]...)

	// Four entries: the architecture, an ordinary float to prove the document is intact, and
	// the three non-finite values JSON cannot spell.
	binary.LittleEndian.PutUint64(u64[:], 5)
	b = append(b, u64[:]...)
	putKey("general.architecture", 8) // string
	b = append(b, putStr("llama")...)
	putF64("test.finite", math.Float64bits(1.5))
	putF64("test.nan", math.Float64bits(math.NaN()))
	putF64("test.inf", math.Float64bits(math.Inf(1)))
	putF64("test.neg_inf", math.Float64bits(math.Inf(-1)))

	path := filepath.Join(t.TempDir(), "nonfinite.gguf")
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatalf("writing the file: %v", err)
	}

	var runErr error
	out := captureStdout(t, func() { runErr = run([]string{"model", "inspect", "--json", path}) })
	if runErr != nil {
		t.Fatalf("inspect --json refused a file with a NaN float: %v", runErr)
	}

	var doc struct {
		Metadata map[string]any `json:"metadata"`
	}
	if err := json.Unmarshal([]byte(out), &doc); err != nil {
		t.Fatalf("output is not valid JSON: %v\n%s", err, out)
	}
	// The finite value has to still be a number: turning every float into a string would fix
	// the crash by giving up on the common case.
	if got := doc.Metadata["test.finite"]; got != 1.5 {
		t.Errorf("test.finite = %#v, want the number 1.5", got)
	}
	for key, want := range map[string]string{
		"test.nan":     "NaN",
		"test.inf":     "+Inf",
		"test.neg_inf": "-Inf",
	} {
		if got := doc.Metadata[key]; got != want {
			t.Errorf("%s = %#v, want the string %q", key, got, want)
		}
	}
	// And the rest of the document survives, which is the point: one unusual value must not
	// cost the reader every other key.
	if got := doc.Metadata["general.architecture"]; got != "llama" {
		t.Errorf("general.architecture = %#v, want llama", got)
	}
}

// TestTruncateForDisplayKeepsUTF8Valid covers the helper the two tables share.
//
// A tensor name or a metadata string is arbitrary UTF-8, so a byte-counted cut can land in the
// middle of a multi-byte character. Both call sites need it, not just metadata values: a
// 300-character tensor name that goes uncut pushes every other column of the tensors table off
// screen, and at a normal terminal width the type and size columns stop being visible at all.
//
// The property is utf8.ValidString on the result, not a particular length: any boundary that
// keeps the output valid is acceptable, and asserting the exact cut would make a cosmetic
// change look like a regression.
func TestTruncateForDisplayKeepsUTF8Valid(t *testing.T) {
	cases := []struct {
		name string
		in   string
		max  int
	}{
		{"short ASCII", "blk.0.attn_q.weight", 60},
		{"exactly at the limit", strings.Repeat("a", 60), 60},
		{"one over", strings.Repeat("a", 61), 60},
		{"long ASCII", strings.Repeat("very_long_name_", 20), 60},
		// A cut landing inside a multi-byte rune: every 3-byte character means the 57-byte
		// boundary is a continuation byte.
		{"CJK at the boundary", strings.Repeat("中", 30), 60},
		{"emoji at the boundary", strings.Repeat("🙂", 30), 60},
		{"mixed", "abc" + strings.Repeat("中", 25), 60},
		{"wide max", strings.Repeat("x", 10), 100},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := truncateForDisplay(c.in, c.max)
			if !utf8.ValidString(got) {
				t.Errorf("truncateForDisplay(%q, %d) = %q, which is not valid UTF-8", c.in, c.max, got)
			}
			if len(got) > c.max {
				t.Errorf("result is %d bytes, over the %d budget: %q", len(got), c.max, got)
			}
			if len(c.in) <= c.max {
				if got != c.in {
					t.Errorf("a string inside the budget was changed: %q -> %q", c.in, got)
				}
				return
			}
			if !strings.HasSuffix(got, "...") {
				t.Errorf("a truncated string %q does not end in an ellipsis", got)
			}
			// The kept prefix has to be a prefix: truncation must not rewrite the text.
			if !strings.HasPrefix(c.in, strings.TrimSuffix(got, "...")) {
				t.Errorf("%q is not a prefix of the input", got)
			}
		})
	}
}

// TestTruncateForDisplayHandlesBudgetsUnderTheEllipsis covers the widths the test above never
// used: every one of its cases passes a budget around 60, which is what the three call sites
// use today.
//
// That made a panic invisible. `keep := max - 3` goes negative when max is under the
// ellipsis's own length, and s[:keep] then fails with "slice bounds out of range [:-1]" --
// measured at max 2, 1 and 0. No caller can reach it now, but the function's contract is
// "shorten s to max bytes", and a helper that panics for part of its stated domain is a trap
// for whoever raises or lowers a column width next.
//
// Two behaviours are pinned rather than one, because they differ and both are deliberate: a
// budget between 1 and 3 returns the ellipsis, which is wider than asked and is the only way
// to say "this was cut"; a budget of 0 returns nothing, because a zero-width column has no
// room for the marker either.
func TestTruncateForDisplayHandlesBudgetsUnderTheEllipsis(t *testing.T) {
	const long = "abcdef"
	for _, c := range []struct {
		max  int
		want string
	}{
		{5, "ab..."},
		{4, "a..."},
		{3, "..."},
		{2, "..."},
		{1, "..."},
		{0, ""},
		{-1, ""},
	} {
		got := truncateForDisplay(long, c.max)
		if got != c.want {
			t.Errorf("truncateForDisplay(%q, %d) = %q, want %q", long, c.max, got, c.want)
		}
	}
	// A multi-byte input at a sub-ellipsis budget must not panic before it reaches the guard.
	if got := truncateForDisplay("中文字符", 1); got != "..." {
		t.Errorf("truncateForDisplay(CJK, 1) = %q, want \"...\"", got)
	}

	// A value that is nothing but continuation bytes. A file supplies tensor names and metadata
	// strings, so the input need not be valid UTF-8 at all: this is 70 bytes of 0x80, which
	// utf8.RuneStart refuses at every position. The retreat loop walks all the way to 0, and the
	// `keep > 0` condition is what stops it there -- as `keep >= 0` it reads s[0], decrements to
	// -1 and slices s[:-1], which panics. Measured 2026-12-10: the correct code answers "...".
	//
	// The visible result is the same ellipsis as the CJK case above; what this pins is that the
	// retreat stops at the start of the string instead of one byte before it.
	if got := truncateForDisplay(strings.Repeat("\x80", 70), maxValueWidth); got != "..." {
		t.Errorf("truncateForDisplay(70 continuation bytes, %d) = %q, want \"...\"",
			maxValueWidth, got)
	}
}

// TestInspectTruncatesLongTensorNamesOnce covers the table the helper was extended for.
//
// The assertion is about the rendered row, not about the helper: the point of the change is
// that the columns after the name stay on screen, and only a test that looks at the printed
// line can tell whether the call was wired in. A tensor named with 300 characters must have
// its type and size visible after it, and --json must still carry the whole name, because a
// script looking the tensor up needs the real one.
func TestInspectTruncatesLongTensorNamesOnce(t *testing.T) {
	long := strings.Repeat("very_long_name_", 20)
	// A minimal file built here rather than through gguftest, which fixes the tensor names it
	// writes: the whole point is a name longer than the display budget.
	var b []byte
	u32 := func(v uint32) { var t [4]byte; binary.LittleEndian.PutUint32(t[:], v); b = append(b, t[:]...) }
	u64 := func(v uint64) { var t [8]byte; binary.LittleEndian.PutUint64(t[:], v); b = append(b, t[:]...) }
	str := func(s string) { u64(uint64(len(s))); b = append(b, s...) }
	b = append(b, []byte("GGUF")...)
	u32(3)
	u64(1) // one tensor
	u64(1) // one metadata entry
	str("general.architecture")
	u32(8) // string
	str("llama")
	str(long)
	u32(1) // one dimension
	u64(4)
	u32(0) // F32
	u64(0) // offset
	for len(b)%32 != 0 {
		b = append(b, 0)
	}
	b = append(b, make([]byte, 16)...)
	data := b
	path := filepath.Join(t.TempDir(), "long.gguf")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}

	var runErr error
	out := captureStdout(t, func() { runErr = run([]string{"model", "inspect", path}) })
	if runErr != nil {
		t.Fatalf("inspect: %v", runErr)
	}

	var row string
	for _, line := range strings.Split(out, "\n") {
		if strings.Contains(line, "very_long_name_") {
			row = line
		}
	}
	if row == "" {
		t.Fatalf("the tensor row is missing from:\n%s", out)
	}
	if strings.Contains(row, long) {
		t.Errorf("the row carries the whole %d-character name, so the table is unreadable:\n%s",
			len(long), row)
	}
	if !strings.Contains(row, "...") {
		t.Errorf("the truncated name has no ellipsis:\n%s", row)
	}
	// The columns that follow have to still be there.
	for _, want := range []string{"F32", "4", "16 B"} {
		if !strings.Contains(row, want) {
			t.Errorf("the row lost %q after the name:\n%s", want, row)
		}
	}

	// And the machine-readable form keeps it whole.
	jsonOut := captureStdout(t, func() { runErr = run([]string{"model", "inspect", "--json", path}) })
	if runErr != nil {
		t.Fatalf("inspect --json: %v", runErr)
	}
	var doc struct {
		Tensors []struct {
			Name string `json:"name"`
		} `json:"tensors"`
	}
	if err := json.Unmarshal([]byte(jsonOut), &doc); err != nil {
		t.Fatalf("decoding: %v", err)
	}
	if len(doc.Tensors) != 1 {
		t.Fatalf("JSON has %d tensors, want 1", len(doc.Tensors))
	}
	if doc.Tensors[0].Name != long {
		t.Errorf("JSON name is %d characters, want the full %d",
			len(doc.Tensors[0].Name), len(long))
	}
}

// TestInspectCannotBeMadeToPrintExtraRows covers what an untrusted model file can do to the
// human-readable table.
//
// Every string in a GGUF is attacker-controlled: general.name, general.architecture, the
// metadata values and the tensor names. tabwriter ends a row at a newline and starts a column
// at a tab, so a name containing both lets the file print statistics about itself that the tool
// never measured. Measured before the sanitizer existed, a fixture whose general.name was
// "Evil\nArchitecture\tfake" produced a line reading "Architecture  fake" above the real
// "Architecture (unknown)" row.
//
// The assertion counts lines rather than pattern-matching, because the failure is structural:
// an injected row is invisible to any check that only looks for the strings the injector
// planted. The two-directory fixture gives a fixed line count to compare against.
func TestInspectCannotBeMadeToPrintExtraRows(t *testing.T) {
	clean := &gguf.File{Metadata: map[string]gguf.Value{
		"general.name":         {Type: gguf.TypeString, Str: "MyModel"},
		"general.architecture": {Type: gguf.TypeString, Str: "llama"},
	}}
	var cleanBuf bytes.Buffer
	if err := writeHuman(&cleanBuf, clean, "/x.gguf", nil, false); err != nil {
		t.Fatalf("writeHuman: %v", err)
	}
	wantLines := bytes.Count(cleanBuf.Bytes(), []byte("\n"))

	for _, c := range []struct {
		name  string
		value string
	}{
		{"a newline in general.name", "Evil\nArchitecture\tfake"},
		{"a carriage return", "Evil\rArchitecture\tfake"},
		{"only whitespace controls", "\n\t\r"},
		{"a lone newline", "\n"},
	} {
		t.Run(c.name, func(t *testing.T) {
			f := &gguf.File{Metadata: map[string]gguf.Value{
				"general.name":         {Type: gguf.TypeString, Str: c.value},
				"general.architecture": {Type: gguf.TypeString, Str: "llama"},
			}}
			var buf bytes.Buffer
			if err := writeHuman(&buf, f, "/x.gguf", nil, false); err != nil {
				t.Fatalf("writeHuman: %v", err)
			}
			if got := bytes.Count(buf.Bytes(), []byte("\n")); got != wantLines {
				t.Errorf("a name of %q produced %d lines, want %d: the file injected "+
					"%d of its own", c.value, got, wantLines, got-wantLines)
			}
			// The planted text must not appear as a label at the start of a line, which is
			// what an injected row would look like.
			for _, line := range strings.Split(buf.String(), "\n") {
				if strings.HasPrefix(strings.TrimSpace(line), "fake") {
					t.Errorf("the file started a line with its own text: %q", line)
				}
			}
		})
	}

	// The value is still shown, with the separators replaced rather than dropped: hiding it
	// would leave a reader unable to tell a sanitized name from a truncated one.
	t.Run("the text survives", func(t *testing.T) {
		f := &gguf.File{Metadata: map[string]gguf.Value{
			"general.name":         {Type: gguf.TypeString, Str: "Evil\nArchitecture\tfake"},
			"general.architecture": {Type: gguf.TypeString, Str: "llama"},
		}}
		var buf bytes.Buffer
		if err := writeHuman(&buf, f, "/x.gguf", nil, false); err != nil {
			t.Fatalf("writeHuman: %v", err)
		}
		if !strings.Contains(buf.String(), "Evil Architecture fake") {
			t.Errorf("the sanitized name is missing from:\n%s", buf.String())
		}
	})
}

// TestInspectJSONShapeIsTheDocumentedContract pins the keys a caller parses.
//
// The other JSON tests read metadata and check its values; none asserts the shape of the object
// around it, so a field could be renamed or dropped without a test noticing. That matters here
// because this output is the machine-readable view of a file -- a script that reads
// tensor_data_offset to seek, or bytes to size a tensor, breaks silently when the key changes.
func TestInspectJSONShapeIsTheDocumentedContract(t *testing.T) {
	path := gguftest.Model{Arch: "llama", NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())

	var runErr error
	out := captureStdout(t, func() { runErr = run([]string{"model", "inspect", "--json", path}) })
	if runErr != nil {
		t.Fatalf("inspect --json: %v", runErr)
	}

	var doc map[string]any
	if err := json.Unmarshal([]byte(out), &doc); err != nil {
		t.Fatalf("output is not valid JSON: %v\n%s", err, out)
	}

	// Every top-level key, with the type a caller would assert on.
	want := map[string]string{
		"version":            "number",
		"alignment":          "number",
		"tensor_data_offset": "number",
		"metadata":           "map",
		"tensors":            "array",
	}
	for key, kind := range want {
		got, ok := doc[key]
		if !ok {
			t.Errorf("the object has no %q; got %v", key, sortedKeys(doc))
			continue
		}
		switch kind {
		case "number":
			if _, ok := got.(float64); !ok {
				t.Errorf("%s is %T, want a number", key, got)
			}
		case "map":
			if _, ok := got.(map[string]any); !ok {
				t.Errorf("%s is %T, want an object", key, got)
			}
		case "array":
			if _, ok := got.([]any); !ok {
				t.Errorf("%s is %T, want an array", key, got)
			}
		}
	}
	// No extra top-level keys: an additions is a contract change and should be a deliberate one
	// rather than something a test tolerates.
	if len(doc) != len(want) {
		t.Errorf("the object has %d keys (%v), want exactly %v", len(doc), sortedKeys(doc), want)
	}

	// And the tensor entries inside, which is what a caller iterates.
	tensors, _ := doc["tensors"].([]any)
	if len(tensors) == 0 {
		t.Fatal("the fixture produced no tensors, so the entry shape cannot be checked")
	}
	first, ok := tensors[0].(map[string]any)
	if !ok {
		t.Fatalf("a tensor entry is %T, want an object", tensors[0])
	}
	for _, key := range []string{"name", "dims", "type", "offset"} {
		if _, ok := first[key]; !ok {
			t.Errorf("a tensor entry has no %q; got %v", key, sortedKeys(first))
		}
	}
	// bytes is optional: a type gguf cannot size leaves it out rather than guessing.
	if _, isArray := first["dims"].([]any); !isArray {
		t.Errorf("dims is %T, want an array", first["dims"])
	}
	if _, isString := first["type"].(string); !isString {
		t.Errorf("type is %T, want a string", first["type"])
	}
}

// sortedKeys lists a map's keys for an error message, so a failure shows what was there.
func sortedKeys(m map[string]any) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// TestInspectPrintsTheSettingsThatChangeTheAnswer covers the hyperparameter rows a reader opens the
// file to check.
//
// The table used to list nine keys, all of them describing shapes, and silently omitted every
// setting that leaves the shapes intact but changes what the model computes: the sliding window,
// the two softcaps, and the explicit head widths. Those are the ones that matter here. Two real
// defects in this repository -- gemma3's window pattern and gemma2's window default -- were found
// by reading llama.cpp, because the command whose job is to describe a checkpoint said "26 layers"
// and nothing about a window. A reader cannot check a claim they cannot see the data for.
//
// The assertion is on the value, not the label. A row that prints the right name beside the wrong
// number passes a label check, and the number is the whole point.
func TestInspectPrintsTheSettingsThatChangeTheAnswer(t *testing.T) {
	// A gemma2-shaped fixture, because that architecture carries every one of these keys at once.
	path := gguftest.Model{
		Arch: "gemma2", Layers: 2, Hidden: 32, Heads: 4, FFN: 64, ContextLen: 64,
		PostNorms: true, WindowLen: 4096, AttnSoftcap: 50, FinalSoftcap: 30,
		// A non-square head width: 32 hidden over 4 heads is 8, so a file that states 16 is one
		// where the ratio would give the wrong answer -- which is the whole reason the key exists.
		HeadDim: 16,
	}.Write(t, t.TempDir())
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	var buf bytes.Buffer
	if err := inspect(&buf, f, path, inspectOptions{}); err != nil {
		t.Fatalf("inspect: %v", err)
	}
	out := buf.String()

	for _, want := range []struct{ label, value string }{
		{"Sliding window", "4096"},
		{"Attn softcap", "50"},
		{"Logit softcap", "30"},
		// The per-head widths: gguftest writes key_length and value_length, and they are what a
		// non-square attention projection has instead of hidden/heads.
		{"Head dim (key)", "16"},
		{"Head dim (value)", "16"},
		// Still there, so widening the table did not replace what it had.
		{"Layers", "2"},
		{"Context length", "64"},
	} {
		line := findHyperparamLine(out, want.label)
		if line == "" {
			t.Errorf("`model inspect` prints no %q row:\n%s", want.label, out)
			continue
		}
		if !strings.Contains(line, want.value) {
			t.Errorf("the %q row is %q, which does not carry the file's %s", want.label, line, want.value)
		}
	}

	// A key the file does not carry must not appear as a row of blanks. The gemma3 file that has
	// no rope.freq_base_swa is the case: printing "RoPE base (SWA)" with nothing beside it reads as
	// a zero the file declared rather than a key it omitted.
	if strings.Contains(out, "RoPE base (SWA)") {
		t.Errorf("the fixture declares no rope.freq_base_swa, but the output has that row:\n%s", out)
	}
}

// findHyperparamLine returns the row whose label is exactly label, or "" when there is none.
//
// Matched on the label as the whole first field rather than by substring: "Head dim (key)" and
// "Head dim (value)" share a prefix, and a substring match would let one row satisfy the other's
// assertion.
func findHyperparamLine(out, label string) string {
	for line := range strings.SplitSeq(out, "\n") {
		trimmed := strings.TrimSpace(line)
		rest, ok := strings.CutPrefix(trimmed, label)
		if !ok {
			continue
		}
		if rest != "" && rest[0] != ' ' {
			continue // a longer label that merely starts the same way
		}
		return trimmed
	}
	return ""
}

// TestInspectQuantizationTableSumsTensorBytes covers the byte total the summary table prints.
//
// The table's Size column is the sum of every tensor's encoded size for that type. It was
// accumulated with `+=`, and flipping that to `-=` left the whole command's tests green on
// 2026-12-10: nothing read the column. A negative total is not a rounding error, it is a table
// telling a reader the file is smaller than nothing.
//
// The reference is the sum of gguf.TensorInfo.Bytes over the same file, computed here rather than
// restated from the code: what is under test is the accumulation and the rendering, not the size
// arithmetic, which gguf's own tests cover.
func TestInspectQuantizationTableSumsTensorBytes(t *testing.T) {
	path := gguftest.Model{Vocab: []string{"<unk>", "<s>", "</s>", "a", "b"}, ContextLen: 64}.
		Write(t, t.TempDir())
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	var buf bytes.Buffer
	if err := writeHuman(&buf, f, path, nil, false); err != nil {
		t.Fatalf("writeHuman: %v", err)
	}

	perType := make(map[gguf.QuantType]int64)
	for ti := range f.Tensors() {
		if n, ok := ti.Bytes(); ok {
			perType[ti.Type] += n
		}
	}
	if len(perType) == 0 {
		t.Fatal("the fixture has no tensors with an encoded size")
	}
	out := buf.String()
	// The table is written through tabwriter, so a row's columns are padded with spaces rather
	// than separated by tabs in the final text. Find rows by their first field instead.
	rows := make(map[string]string)
	inTable := false
	for _, l := range strings.Split(out, "\n") {
		if strings.HasPrefix(strings.TrimSpace(l), "Quantization") {
			inTable = true
			continue
		}
		if !inTable {
			continue
		}
		fields := strings.Fields(l)
		if len(fields) == 0 {
			continue
		}
		if len(fields) >= 3 {
			if _, seen := rows[fields[0]]; !seen {
				rows[fields[0]] = l
			}
		}
	}
	for q, want := range perType {
		line := rows[q.String()]
		if line == "" {
			t.Errorf("the Quantization table has no row for %s:\n%s", q, out)
			continue
		}
		// The size column is indented by two spaces like the rest of the row.
		if !strings.Contains(line, formatBytes(want)) && !strings.Contains(line, "partial") {
			t.Errorf("row for %s = %q, want it to carry %s (the sum of its tensors)",
				q, line, formatBytes(want))
		}
		if strings.Contains(line, "-") {
			t.Errorf("row for %s carries a negative size: %q", q, line)
		}
	}
}

// gpuModeHeaderFile builds a header-only GGUF image in memory for the GPU matrix tests: the
// matrix reads metadata and tensor types only, so a 64M-weight output projection needs no data
// section. The shapes and types are what decide each mode's verdict.
func gpuModeHeaderFile(t *testing.T) *gguf.File {
	t.Helper()
	const hidden, layers, heads, kvHeads, ffn, vocab = 64, 2, 4, 2, 128, 1 << 20
	str := func(s string) gguf.Value { return gguf.Value{Type: gguf.TypeString, Str: s} }
	u32 := func(v uint32) gguf.Value { return gguf.Value{Type: gguf.TypeUint32, Uint: uint64(v)} }
	f32 := func(v float32) gguf.Value { return gguf.Value{Type: gguf.TypeFloat32, Float: float64(v)} }
	f := &gguf.File{
		Version: 3,
		Metadata: map[string]gguf.Value{
			"general.architecture":                   str("llama"),
			"llama.embedding_length":                 u32(hidden),
			"llama.block_count":                      u32(layers),
			"llama.attention.head_count":             u32(heads),
			"llama.attention.head_count_kv":          u32(kvHeads),
			"llama.feed_forward_length":              u32(ffn),
			"llama.context_length":                   u32(64),
			"llama.rope.dimension_count":             u32(hidden / heads),
			"llama.attention.layer_norm_rms_epsilon": f32(1e-5),
			"tokenizer.ggml.model":                   str("llama"),
		},
	}
	add := func(name string, dims []uint64, typ gguf.QuantType) {
		f.TensorInfos = append(f.TensorInfos, gguf.TensorInfo{Name: name, Dims: dims, Type: typ})
	}
	q4 := gguf.Q4_0
	add("token_embd.weight", []uint64{hidden, vocab}, q4)
	add("output.weight", []uint64{hidden, vocab}, q4)
	add("output_norm.weight", []uint64{hidden}, gguf.F32)
	for l := range layers {
		p := "blk." + strconv.Itoa(l) + "."
		add(p+"attn_norm.weight", []uint64{hidden}, gguf.F32)
		add(p+"attn_q.weight", []uint64{hidden, heads * (hidden / heads)}, q4)
		add(p+"attn_k.weight", []uint64{hidden, kvHeads * (hidden / heads)}, q4)
		add(p+"attn_v.weight", []uint64{hidden, kvHeads * (hidden / heads)}, q4)
		add(p+"attn_output.weight", []uint64{heads * (hidden / heads), hidden}, q4)
		add(p+"ffn_norm.weight", []uint64{hidden}, gguf.F32)
		add(p+"ffn_gate.weight", []uint64{hidden, ffn}, q4)
		add(p+"ffn_up.weight", []uint64{hidden, ffn}, q4)
		add(p+"ffn_down.weight", []uint64{ffn, hidden}, q4)
	}
	return f
}

// TestInspectGPUPrintsModeMatrix covers `model inspect --gpu` on a model that passes every dense
// mode and is refused by both EP modes: the human table names every mode, the CLI flags and the
// refusal list; the JSON adds the matrix under documented keys and leaves the default document's
// five top-level keys untouched.
func TestInspectGPUPrintsModeMatrix(t *testing.T) {
	f := gpuModeHeaderFile(t)
	var buf bytes.Buffer
	if err := inspect(&buf, f, "/x.gguf", inspectOptions{GPU: true}); err != nil {
		t.Fatalf("inspect --gpu: %v", err)
	}
	out := buf.String()
	for _, want := range []string{
		"GPU modes",
		"gpu-device",
		"gpu-fast",
		"gpu-full",
		"ep-full",
		"--parallel dcp --gpu-fast --gpu-full",
		"mixture-of-experts model",
		"head dim > 128",
		"head dim not divisible by 4",
		"dense model (requires mixture-of-experts layers)",
		"refused: EP requires a mixture-of-experts model, got Experts=0",
		"Model features accepted by every GPU mode",
		"attention softcap",
		"Model gates only: devices, libcublas/libnccl and free device memory are checked at load.",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("inspect --gpu output does not contain %q:\n%s", want, out)
		}
	}
	rows := map[string]string{}
	for line := range strings.SplitSeq(out, "\n") {
		trimmed := strings.TrimSpace(line)
		mode, _, ok := strings.Cut(trimmed, " ")
		if ok && (mode == "gpu-device" || mode == "gpu-fast" || mode == "gpu-full" || mode == "pp" || mode == "tp" || mode == "dcp") {
			rows[mode] = trimmed
		}
	}
	for _, mode := range []string{"gpu-device", "gpu-fast", "gpu-full", "pp", "tp", "dcp"} {
		if !strings.Contains(rows[mode], "compatible") {
			t.Errorf("%s row = %q, want compatible", mode, rows[mode])
		}
	}
	if !strings.Contains(rows["gpu-full"], "mixture-of-experts model") {
		t.Errorf("gpu-full row does not list its refused features: %q", rows["gpu-full"])
	}

	// Human output stays without the matrix unless --gpu is asked for.
	buf.Reset()
	if err := inspect(&buf, f, "/x.gguf", inspectOptions{}); err != nil {
		t.Fatalf("inspect: %v", err)
	}
	if strings.Contains(buf.String(), "GPU modes") {
		t.Errorf("default inspect output includes the GPU matrix:\n%s", buf.String())
	}

	// The default JSON contract stays exactly five top-level keys.
	buf.Reset()
	if err := inspect(&buf, f, "/x.gguf", inspectOptions{JSON: true}); err != nil {
		t.Fatalf("inspect --json: %v", err)
	}
	var defaultDoc map[string]any
	if err := json.Unmarshal(buf.Bytes(), &defaultDoc); err != nil {
		t.Fatalf("default --json is not valid JSON: %v", err)
	}
	if len(defaultDoc) != 5 {
		t.Errorf("default --json has %d top-level keys, want 5: %v", len(defaultDoc), sortedKeys(defaultDoc))
	}
	if _, ok := defaultDoc["gpu_modes"]; ok {
		t.Error("the default --json output grew a gpu_modes key")
	}

	// With --gpu the same document carries the machine-readable matrix.
	buf.Reset()
	if err := inspect(&buf, f, "/x.gguf", inspectOptions{JSON: true, GPU: true}); err != nil {
		t.Fatalf("inspect --gpu --json: %v", err)
	}
	var gpuDoc map[string]any
	if err := json.Unmarshal(buf.Bytes(), &gpuDoc); err != nil {
		t.Fatalf("--gpu --json is not valid JSON: %v\n%s", err, buf.String())
	}
	rawModes, ok := gpuDoc["gpu_modes"].([]any)
	if !ok {
		t.Fatalf("gpu_modes is %T, want an array; keys %v", gpuDoc["gpu_modes"], sortedKeys(gpuDoc))
	}
	modes := map[string]map[string]any{}
	for _, raw := range rawModes {
		m, ok := raw.(map[string]any)
		if !ok {
			t.Fatalf("gpu_modes entry is %T, want an object", raw)
		}
		mode, _ := m["mode"].(string)
		modes[mode] = m
	}
	for _, mode := range []string{"gpu-device", "gpu-fast", "gpu-full", "pp", "tp", "dcp", "ep", "ep-full"} {
		if _, ok := modes[mode]; !ok {
			t.Errorf("gpu_modes has no %q entry: %v", mode, sortedKeysAny(modes))
		}
	}
	if modes["gpu-full"]["compatible"] != true {
		t.Errorf("gpu-full compatible = %v, want true", modes["gpu-full"]["compatible"])
	}
	if modes["ep"]["compatible"] != false {
		t.Errorf("ep compatible = %v, want false for a dense model", modes["ep"]["compatible"])
	}
	if reason, _ := modes["ep"]["reason"].(string); !strings.Contains(reason, "Experts=0") {
		t.Errorf("ep reason = %q, want the Experts=0 refusal", reason)
	}
	if got, _ := modes["pp"]["refuses"].([]any); len(got) != 5 {
		t.Errorf("pp refuses has %d entries, want 5: %v", len(got), got)
	}
	features, ok := gpuDoc["gpu_model_features"].([]any)
	if !ok || len(features) != 5 {
		t.Errorf("gpu_model_features = %v (%T), want 5 entries", gpuDoc["gpu_model_features"], gpuDoc["gpu_model_features"])
	}

	// The command path wires the flag all the way through.
	path := gguftest.Model{Arch: "llama", Layers: 2, Hidden: 32, Heads: 4, KVHeads: 2, FFN: 64, ContextLen: 64}.
		Write(t, t.TempDir())
	var runErr error
	cliOut := captureStdout(t, func() { runErr = run([]string{"model", "inspect", "--gpu", path}) })
	if runErr != nil {
		t.Fatalf("model inspect --gpu: %v", runErr)
	}
	if !strings.Contains(cliOut, "GPU modes") || !strings.Contains(cliOut, "refused: layer 0 has no encoded attn_q projection") {
		t.Errorf("model inspect --gpu output =\n%s", cliOut)
	}
	jsonOut := captureStdout(t, func() { runErr = run([]string{"model", "inspect", "--gpu", "--json", path}) })
	if runErr != nil {
		t.Fatalf("model inspect --gpu --json: %v", runErr)
	}
	if !strings.Contains(jsonOut, "\"gpu_modes\"") {
		t.Errorf("--gpu --json output has no gpu_modes: %s", jsonOut)
	}
}

func sortedKeysAny(m map[string]map[string]any) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// TestInspectGPUReportsUnsupportedArchitecture checks the failure mode of --gpu on a file the
// llama loader does not accept: the error comes from the loader and names the architecture.
func TestInspectGPUReportsUnsupportedArchitecture(t *testing.T) {
	path := gguftest.Model{Arch: "gemma4", Layers: 2, Hidden: 32, Heads: 4, KVHeads: 2, FFN: 64, ContextLen: 64}.
		Write(t, t.TempDir())
	var runErr error
	captureStdout(t, func() { runErr = run([]string{"model", "inspect", "--gpu", path}) })
	if runErr == nil {
		t.Fatal("inspect --gpu accepted an unsupported architecture")
	}
	for _, want := range []string{"model inspect --gpu", "gemma4", "unsupported architecture"} {
		if !strings.Contains(runErr.Error(), want) {
			t.Errorf("error = %v, want %q", runErr, want)
		}
	}
	// Without --gpu the same file is still inspectable.
	out := captureStdout(t, func() { runErr = run([]string{"model", "inspect", path}) })
	if runErr != nil {
		t.Fatalf("inspect without --gpu refused the file: %v", runErr)
	}
	if !strings.Contains(out, "gemma4") {
		t.Errorf("inspect without --gpu did not print the architecture:\n%s", out)
	}
}

// TestInspectReportsUnreadableNameAndArchitecture covers the two header rows that used
// to pretend a corrupt value was absent. general.name was read with f.String, whose
// ok=false covers both "key missing" and "wrong type", so a uint32 name silently
// displayed the file's base name as if the file had named itself. general.architecture
// went through f.Arch, whose error was reduced to "(unknown)", the same output an
// absent key produces; the reader could see nothing was read but not that the file
// declared something unreadable.
func TestInspectReportsUnreadableNameAndArchitecture(t *testing.T) {
	f := &gguf.File{Metadata: map[string]gguf.Value{
		"general.name":         {Type: gguf.TypeUint32, Uint: 7},
		"general.architecture": {Type: gguf.TypeUint32, Uint: 5},
	}}
	var buf bytes.Buffer
	if err := writeHuman(&buf, f, "/x.gguf", nil, false); err != nil {
		t.Fatalf("writeHuman: %v", err)
	}
	out := buf.String()

	for _, want := range []string{
		"Name\t(unreadable: general.name is uint32 (7), which cannot be read as string)",
		"Architecture\t(unreadable: gguf: general.architecture is uint32 (5), which cannot be read as string)",
	} {
		// tabwriter collapses tabs to aligned spaces; match the label and the
		// unreadable marker without depending on the exact gap width.
		if !strings.Contains(out, want) && !strings.Contains(collapseSpaces(out), collapseSpaces(want)) {
			t.Errorf("output does not contain %q:\n%s", want, out)
		}
	}
	if strings.Contains(out, "\tx.gguf") || strings.Contains(collapseSpaces(out), "Name x.gguf") {
		t.Errorf("a wrong-typed general.name fell back to the file's base name:\n%s", out)
	}

	// An absent general.architecture keeps the old "(unknown)" fallback; only a key
	// that is present but unreadable reports "(unreadable: ...)".
	absent := &gguf.File{Metadata: map[string]gguf.Value{
		"general.name": {Type: gguf.TypeString, Str: "ok"},
	}}
	buf.Reset()
	if err := writeHuman(&buf, absent, "/x.gguf", nil, false); err != nil {
		t.Fatalf("writeHuman: %v", err)
	}
	if !strings.Contains(buf.String(), "Architecture") || !strings.Contains(buf.String(), "(unknown)") {
		t.Errorf("absent architecture did not print (unknown):\n%s", buf.String())
	}
	if strings.Contains(buf.String(), "(unreadable:") {
		t.Errorf("absent architecture was reported as unreadable:\n%s", buf.String())
	}
}

// collapseSpaces folds tabwriter's aligned runs of spaces into single spaces so the
// expected string constructed with tabs can be compared against the rendered output.
func collapseSpaces(s string) string {
	return strings.Join(strings.Fields(s), " ")
}
