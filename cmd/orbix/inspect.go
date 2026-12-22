package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"slices"
	"strconv"
	"strings"
	"text/tabwriter"
	"unicode/utf8"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/llama"
	"github.com/pplmx/orbix/internal/tokenize"
)

// inspectOptions controls what `orbix model inspect` prints.
type inspectOptions struct {
	// JSON switches to machine-readable output.
	JSON bool
	// GPU adds the per-mode GPU capability matrix for this checkpoint.
	GPU bool
}

// inspect writes a summary of a GGUF file to w.
//
// Writing through an io.Writer rather than straight to os.Stdout means a
// short write or a closed pipe is reported as an error instead of being
// silently dropped, and it lets the tests capture output without touching the
// process's real stdout.
func inspect(w io.Writer, f *gguf.File, path string, opts inspectOptions) error {
	var modes []llama.GPUMode
	if opts.GPU {
		var err error
		modes, err = llama.GPUModes(f)
		if err != nil {
			return fmt.Errorf("model inspect --gpu: %w", err)
		}
	}
	if opts.JSON {
		return writeJSON(w, f, modes, opts.GPU)
	}
	return writeHuman(w, f, path, modes, opts.GPU)
}

// writeHuman renders the human-readable summary.
func writeHuman(w io.Writer, f *gguf.File, path string, modes []llama.GPUMode, showGPU bool) error {
	// tabwriter buffers until Flush, so an error can surface on either the
	// Fprintf calls or the Flush. Accumulate into a checked writer and report
	// the first failure once, instead of ignoring each one.
	ew := &errWriter{w: w}
	tw := tabwriter.NewWriter(ew, 0, 0, 2, ' ', 0)

	name, nameErr := inspectName(f, path)
	arch, archErr := f.Arch()

	fmt.Fprintf(tw, "File\t%s\n", sanitizeCell(path))
	if nameErr != nil {
		fmt.Fprintf(tw, "Name\t(unreadable: %s)\n", sanitizeCell(nameErr.Error()))
	} else {
		fmt.Fprintf(tw, "Name\t%s\n", sanitizeCell(name))
	}
	if archErr == nil {
		fmt.Fprintf(tw, "Architecture\t%s\n", sanitizeCell(arch))
	} else if _, present := f.Lookup("general.architecture"); present {
		fmt.Fprintf(tw, "Architecture\t(unreadable: %s)\n", sanitizeCell(archErr.Error()))
	} else {
		fmt.Fprintf(tw, "Architecture\t(unknown)\n")
	}
	fmt.Fprintf(tw, "GGUF version\t%d\n", f.Version)
	fmt.Fprintf(tw, "Alignment\t%d bytes\n", f.Alignment)
	fmt.Fprintf(tw, "Metadata entries\t%d\n", f.MetadataCount())
	fmt.Fprintf(tw, "Tensors\t%d\n", f.TensorCount())
	fmt.Fprintf(tw, "Tensor data offset\t%d\n", f.TensorDataLoc)

	if archErr == nil {
		printHyperparams(tw, f, arch)
	}
	printTokenizerLine(tw, f)
	tw.Flush()
	if err := ew.err; err != nil {
		return err
	}

	if err := printQuantization(tw, ew, f); err != nil {
		return err
	}
	if err := printTensors(tw, ew, f); err != nil {
		return err
	}
	if showGPU {
		printGPUModes(tw, ew, modes)
	}
	return ew.err
}

// inspectName resolves the name row from general.name, falling back to the file's base
// name when the key is absent or empty. A key present with a non-string value is returned
// as an error rather than silently reported as absent: File.String collapses the two, and
// the fallback would otherwise present the filename as if the file had named itself.
func inspectName(f *gguf.File, path string) (string, error) {
	v, ok := f.Lookup("general.name")
	if !ok {
		return gguf.BaseName(path), nil
	}
	name, ok := f.Get[string]("general.name")
	if !ok {
		return "", fmt.Errorf("general.name is %s (%s), which cannot be read as string", v.Type, v)
	}
	if name == "" {
		return gguf.BaseName(path), nil
	}
	return name, nil
}

// printHyperparams prints the architecture-specific keys a reader needs to
// make sense of the tensor shapes.
//
// The list is deliberately wider than the shapes. Half of these keys do not change any tensor's
// dimensions and are still the difference between a model that computes what it was trained to and
// one that produces fluent, slightly wrong text: a sliding window applied to every layer instead of
// every second one, a softcap missing, a head width read from hidden/heads instead of
// attention.key_length. Those are exactly the settings a reader opening a checkpoint is trying to
// check, and leaving them out made `inspect` answer "here are 26 layers" to a question about the
// window. This package learned that the hard way twice -- the gemma3 window pattern and the gemma2
// default both had to be found by reading llama.cpp, because the command that is supposed to
// describe a file did not mention either.
func printHyperparams(tw *tabwriter.Writer, f *gguf.File, arch string) {
	keys := []struct {
		label string
		key   string
	}{
		{"Layers", arch + ".block_count"},
		{"Embedding dim", arch + ".embedding_length"},
		{"Feed-forward dim", arch + ".feed_forward_length"},
		{"Attention heads", arch + ".attention.head_count"},
		{"KV heads", arch + ".attention.head_count_kv"},
		// The per-head widths a file may state explicitly. Gemma 2 2B is the case that makes these
		// worth printing: it has 2304 hidden and 8 heads, so hidden/heads is 288 while the
		// queries are 256 wide, and a reader who assumed the ratio would be looking at the wrong
		// number with no way to notice.
		{"Head dim (key)", arch + ".attention.key_length"},
		{"Head dim (value)", arch + ".attention.value_length"},
		{"Context length", arch + ".context_length"},
		{"Sliding window", arch + ".attention.sliding_window"},
		{"Sliding pattern", arch + ".attention.sliding_window_pattern"},
		{"RoPE dim", arch + ".rope.dimension_count"},
		{"RoPE base", arch + ".rope.freq_base"},
		{"RoPE base (SWA)", arch + ".rope.freq_base_swa"},
		{"RMS norm epsilon", arch + ".attention.layer_norm_rms_epsilon"},
		{"Attn softcap", arch + ".attn_logit_softcapping"},
		{"Logit softcap", arch + ".final_logit_softcapping"},
		{"Expert count", arch + ".expert_count"},
		{"Experts used", arch + ".expert_used_count"},
	}
	printed := false
	for _, k := range keys {
		v, ok := f.Lookup(k.key)
		if !ok {
			continue
		}
		if !printed {
			fmt.Fprintln(tw)
			fmt.Fprintln(tw, "Hyperparameters")
			printed = true
		}
		fmt.Fprintf(tw, "  %s\t%s\n", k.label, sanitizeCell(formatValue(v)))
	}
}

// printTokenizerLine prints the pre-tokenizer the file names and whether this build
// reproduces it.
//
// The second half is the part worth printing. A family that is not implemented tokenizes as
// one chunk, which produces different tokens from the ones the model was trained on and
// shows up as degraded output rather than as an error -- so a reader needs to see it before
// judging the model's quality, not after.
func printTokenizerLine(tw *tabwriter.Writer, f *gguf.File) {
	tok, err := tokenize.New(f)
	if err != nil {
		fmt.Fprintf(tw, "\nTokenizer\t(unusable: %s)\n", sanitizeCell(err.Error()))
		return
	}
	model, _ := f.String("tokenizer.ggml.model")
	// An absent tokenizer.ggml.pre has a meaning of its own rather than being missing
	// information: llama.cpp applies no pre-tokenizer regex to such a file, and this package
	// does the same by not splitting. Printing it as "(none)" put a line that read as "there is
	// no pre-tokenizer" directly above one that read as "implemented", which is the pair a
	// reader would take as a contradiction. Both ggml models tested -- a `gpt2` vocabulary and a
	// SentencePiece one -- displayed exactly that, because neither file declares the key.
	name := tok.PreName()
	if name == "" {
		name = "(absent; llama.cpp applies none for this file, and neither does this package)"
	}
	fmt.Fprintf(tw, "\nTokenizer\t%s, pre-tokenizer %s\n", sanitizeCell(model), sanitizeCell(name))

	switch {
	case tok.PreImplemented():
		fmt.Fprintf(tw, "Pre-tokenizer\timplemented\n")
	case tok.PreKnown():
		fmt.Fprintf(tw, "Pre-tokenizer\tNOT implemented -- text is split as one chunk, "+
			"which differs from what this model was trained on\n")
	default:
		fmt.Fprintf(tw, "Pre-tokenizer\tNOT a name this package knows; check "+
			"tokenizer.ggml.pre (splitting is disabled)\n")
	}
}

// printQuantization summarizes how many tensors use each data type and how
// much space each type takes, which is the quickest answer to "how is this
// model quantized?".
func printQuantization(tw *tabwriter.Writer, ew *errWriter, f *gguf.File) error {
	type stat struct {
		count  int
		bytes  int64
		unsure bool
	}
	stats := map[gguf.QuantType]*stat{}
	var order []gguf.QuantType
	for ti := range f.Tensors() {
		s, ok := stats[ti.Type]
		if !ok {
			s = &stat{}
			stats[ti.Type] = s
			order = append(order, ti.Type)
		}
		s.count++
		if n, ok := ti.Bytes(); ok {
			s.bytes += n
		} else {
			s.unsure = true
		}
	}
	if len(order) == 0 {
		return nil
	}
	// Sort by name so the table is stable across runs; map iteration order
	// would otherwise reshuffle rows.
	slices.SortFunc(order, func(a, b gguf.QuantType) int {
		return strings.Compare(a.String(), b.String())
	})

	fmt.Fprintln(tw)
	fmt.Fprintln(tw, "Quantization")
	fmt.Fprintln(tw, "  Type\tTensors\tSize")
	for _, q := range order {
		s := stats[q]
		size := formatBytes(s.bytes)
		if s.unsure {
			size += " (partial)"
		}
		fmt.Fprintf(tw, "  %s\t%d\t%s\n", q, s.count, size)
	}
	tw.Flush()
	return ew.err
}

// printGPUModes prints the per-mode GPU capability matrix for `model inspect --gpu`.
//
// The matrix answers what a reader otherwise infers from mode prose: which model features each
// mode refuses and whether this checkpoint passes its gates. Hardware availability is not part
// of it, so the answer is the same on a host without a GPU.
func printGPUModes(tw *tabwriter.Writer, ew *errWriter, modes []llama.GPUMode) {
	fmt.Fprintln(tw)
	fmt.Fprintln(tw, "GPU modes")
	fmt.Fprintln(tw, "  Mode\tFlags\tRefuses\tThis checkpoint")
	for _, m := range modes {
		refuses := "(none)"
		if len(m.Refuses) > 0 {
			refuses = strings.Join(m.Refuses, "; ")
		}
		status := "compatible"
		if !m.Compatible {
			status = "refused: " + m.Reason
		}
		fmt.Fprintf(tw, "  %s\t%s\t%s\t%s\n",
			m.Mode, sanitizeCell(m.Flags), sanitizeCell(refuses), sanitizeCell(status))
	}
	fmt.Fprintf(tw, "\nModel features accepted by every GPU mode\t%s\n",
		strings.Join(llama.GPUModelFeatures(), ", "))
	fmt.Fprintln(tw, "Model gates only: devices, libcublas/libnccl and free device memory are checked at load.")
	tw.Flush()
}

// printTensors lists each tensor with its shape, type, and encoded size.
func printTensors(tw *tabwriter.Writer, ew *errWriter, f *gguf.File) error {
	if f.TensorCount() == 0 {
		return nil
	}
	fmt.Fprintln(tw)
	fmt.Fprintf(tw, "Tensors (%d)\n", f.TensorCount())
	fmt.Fprintln(tw, "  Name\tType\tShape\tSize")
	for ti := range f.Tensors() {
		shape := formatShape(ti.Dims)
		size := "?"
		if n, ok := ti.Bytes(); ok {
			size = formatBytes(n)
		}
		// The name is truncated only here: writeJSON emits it whole, because a script reading
		// the machine-readable form wants to look the tensor up by its real name.
		fmt.Fprintf(tw, "  %s\t%s\t%s\t%s\n",
			sanitizeCell(truncateForDisplay(ti.Name, maxValueWidth)), ti.Type, shape, size)
	}
	tw.Flush()
	return ew.err
}

// writeJSON prints the metadata and tensor directory as JSON, for scripts.
//
// Metadata values keep their GGUF type: an integer is a JSON number, a bool is a JSON bool, a
// string is a JSON string. Rendering every value with Value.String made the output a map of
// strings, so a script reading llama.context_length had to parse "128" back out of it -- which
// is the work a machine-readable flag exists to remove. The scalar projection below is the one
// place the mapping is decided.
//
// Arrays stay a summary -- "[32000 string]" -- rather than being expanded. A tokenizer carries
// three arrays of 32000 entries, and inlining them would turn a 200-line document into
// hundreds of thousands with no one reading them; the type and length are what a script needs
// to know the array is there, and a script that needs the contents reads the file with the
// loader.
func writeJSON(w io.Writer, f *gguf.File, modes []llama.GPUMode, showGPU bool) error {
	type tensor struct {
		Name   string   `json:"name"`
		Dims   []uint64 `json:"dims"`
		Type   string   `json:"type"`
		Offset uint64   `json:"offset"`
		Bytes  *int64   `json:"bytes,omitempty"`
	}
	type gpuMode struct {
		Mode       string   `json:"mode"`
		Flags      string   `json:"flags"`
		Compatible bool     `json:"compatible"`
		Reason     string   `json:"reason,omitempty"`
		Refuses    []string `json:"refuses"`
	}
	out := struct {
		Version          uint32         `json:"version"`
		Alignment        int64          `json:"alignment"`
		TensorDataLoc    int64          `json:"tensor_data_offset"`
		Metadata         map[string]any `json:"metadata"`
		Tensors          []tensor       `json:"tensors"`
		GPUModes         []gpuMode      `json:"gpu_modes,omitempty"`
		GPUModelFeatures []string       `json:"gpu_model_features,omitempty"`
	}{
		Version:       f.Version,
		Alignment:     f.Alignment,
		TensorDataLoc: f.TensorDataLoc,
		Metadata:      make(map[string]any, f.MetadataCount()),
		Tensors:       make([]tensor, 0, f.TensorCount()),
	}
	if showGPU {
		out.GPUModes = make([]gpuMode, 0, len(modes))
		for _, m := range modes {
			out.GPUModes = append(out.GPUModes, gpuMode{
				Mode: m.Mode, Flags: m.Flags, Compatible: m.Compatible,
				Reason: m.Reason, Refuses: m.Refuses,
			})
		}
		out.GPUModelFeatures = llama.GPUModelFeatures()
	}
	for k, v := range f.Metadata {
		out.Metadata[k] = jsonValue(v)
	}
	for ti := range f.Tensors() {
		t := tensor{Name: ti.Name, Dims: ti.Dims, Type: ti.Type.String(), Offset: ti.Offset}
		if n, ok := ti.Bytes(); ok {
			t.Bytes = &n
		}
		out.Tensors = append(out.Tensors, t)
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(out)
}

// jsonValue projects one GGUF metadata value onto the JSON type that matches it.
//
// The switch is on the GGUF type rather than on the populated field, because the type is what
// the file records: a uint64 that happens to hold a small number is still an unsigned integer,
// and a caller comparing against a Go int should see the same width the file declares.
func jsonValue(v gguf.Value) any {
	switch v.Type {
	case gguf.TypeString:
		return v.Str
	case gguf.TypeBool:
		return v.Bool
	case gguf.TypeUint8, gguf.TypeUint16, gguf.TypeUint32, gguf.TypeUint64:
		// Emitted as a JSON number, which encoding/json writes in full for a uint64 -- a
		// value above 2^53 keeps every digit here but loses them in a consumer whose parser
		// uses float64, JavaScript being the case that matters. That is a property of the
		// reader rather than of this output, and no field in a real checkpoint comes near the
		// boundary (file sizes, dimensions and counts are all far smaller), so the number is
		// written as the number it is rather than quoted into a string that every consumer
		// would have to special-case.
		return v.Uint
	case gguf.TypeInt8, gguf.TypeInt16, gguf.TypeInt32, gguf.TypeInt64:
		return v.Int
	case gguf.TypeFloat32, gguf.TypeFloat64:
		// A non-finite float has no JSON representation: encoding/json refuses NaN and both
		// infinities, and refusing them is correct -- JSON's number grammar has no token for
		// any of the three. The file is still legal, though: a GGUF float is any 64-bit
		// pattern, and the reader accepts whatever the bits say, so a checkpoint carrying a
		// NaN (a broken conversion, a sentinel for "unset") can exist and this command has to
		// describe it rather than exit with an error that names no key. Measured: a file with
		// test.nan made `model inspect --json` print "orbix: json: unsupported value: NaN" and
		// nothing else.
		//
		// Emitted as the string strconv produces ("NaN", "+Inf", "-Inf"), which is the one
		// spelling that survives a JSON round trip while still reading as the value it is. A
		// null would decode as "absent" and a 0 as a real number, and both lose the fact.
		if math.IsNaN(v.Float) || math.IsInf(v.Float, 0) {
			return strconv.FormatFloat(v.Float, 'g', -1, 64)
		}
		// The float's own precision, as a number rather than the string FormatFloat builds.
		// A float32 cannot represent more than its type's digits, and encoding/json would
		// otherwise print the widened float64 in full -- 9.999999747378752e-06 for 1e-5.
		f, err := strconv.ParseFloat(gguf.FormatFloat(v.Type, v.Float), 64)
		if err != nil {
			return v.Float
		}
		return f
	default:
		// Arrays and anything unknown keep the summary form, which is what the text output
		// shows and what a script needs to know an array is there.
		return v.String()
	}
}

// errWriter remembers the first write error, so a sequence of prints can be
// checked once instead of at every call site.
type errWriter struct {
	w   io.Writer
	err error
}

func (e *errWriter) Write(p []byte) (int, error) {
	if e.err != nil {
		return 0, e.err
	}
	n, err := e.w.Write(p)
	if err != nil {
		e.err = err
	}
	return n, err
}

// formatShape renders dims in the conventional outermost-first order, which
// is how model shapes are usually written even though ggml stores them
// innermost-first.
func formatShape(dims []uint64) string {
	if len(dims) == 0 {
		return "scalar"
	}
	parts := make([]string, len(dims))
	for i, d := range dims {
		parts[len(dims)-1-i] = fmt.Sprint(d)
	}
	return strings.Join(parts, " x ")
}

// formatBytes renders a byte count with binary units.
func formatBytes(n int64) string {
	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}
	div, exp := int64(unit), 0
	for m := n / unit; m >= unit; m /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.2f %ciB", float64(n)/float64(div), "KMGTPE"[exp])
}

// formatValue renders a metadata value compactly, collapsing long arrays to a
// count so one table stays readable.
//
// The cut is measured in bytes but must land on a rune boundary: a metadata string is
// arbitrary UTF-8 -- a checkpoint name in Chinese, a template with an emoji -- and slicing at
// a fixed byte offset splits a multi-byte character, which writes invalid UTF-8 to the
// terminal and makes the --json output fail to parse downstream. Measured before this: a
// 61-byte name whose first character is ASCII produced a 60-byte result that
// utf8.ValidString rejected. The truncation budget includes the ellipsis, so the result
// stays inside the same width the fixed cut had.
func formatValue(v gguf.Value) string {
	if v.Type == gguf.TypeArray {
		return fmt.Sprintf("%d values", len(v.Array))
	}
	return truncateForDisplay(v.String(), maxValueWidth)
}

// maxValueWidth is how wide a metadata value or a tensor name may be before the human-readable
// output truncates it.
//
// The two shared one budget because they share the failure: a table whose first column is 300
// characters wide pushes every other column off the screen, and a reader scrolling sideways to
// find a tensor's type learns nothing from the name that is more useful than its prefix. The
// --json output is not affected, because a script that wants the whole name is the reason that
// flag exists.
const maxValueWidth = 60

// truncateForDisplay shortens s to max bytes, ending in an ellipsis.
//
// The cut is measured in bytes but must land on a rune boundary: a tensor name or metadata
// string is arbitrary UTF-8 -- a checkpoint name in Chinese, a template with an emoji -- and
// slicing at a fixed byte offset splits a multi-byte character, which writes invalid UTF-8 to
// the terminal and makes the --json output fail to parse downstream. Measured before this: a
// 61-byte name whose first character is ASCII produced a 60-byte result that utf8.ValidString
// rejected. The budget includes the ellipsis, so the result stays inside the width callers
// space their columns for.
//
// A budget under the ellipsis's own length returns the ellipsis alone, or nothing for a
// non-positive budget. Both are wider than the budget asks for and both are honest: there is
// no shorter way to say "this was cut", and the alternative is what the first version of this
// did -- `keep := max - 3` went negative and s[:keep] panicked with "slice bounds out of range
// [:-1]". No caller passes a width that small today (all three use maxValueWidth), which is
// exactly why the guard is here rather than left to the call sites that exist now.
func truncateForDisplay(s string, max int) string {
	if len(s) <= max {
		return s
	}
	if max <= 0 {
		return ""
	}
	if max <= len("...") {
		return "..."
	}
	// Keep max-3 bytes plus the ellipsis, retreating to the start of the last rune that would
	// otherwise be split. utf8.RuneStart walks back over continuation bytes, whose top two
	// bits are 10.
	keep := max - len("...")
	for keep > 0 && !utf8.RuneStart(s[keep]) {
		keep--
	}
	return s[:keep] + "..."
}

// sanitizeCell makes a value safe to print as one table cell.
//
// A model file is untrusted input: general.name, general.architecture, the metadata strings and
// the tensor names are all whatever the file says, and tabwriter ends a row at a newline and
// starts a column at a tab. Measured before this existed, a fixture whose general.name was
// "Evil\nArchitecture\tfake" produced a line reading "Architecture  fake" above the real
// "Architecture (unknown)" row -- the file could print statistics about itself that the tool
// never measured.
//
// Control characters are replaced with a visible marker rather than dropped, so a reader can
// tell the value was sanitized instead of wondering why a name looks truncated.
func sanitizeCell(s string) string {
	if !strings.ContainsFunc(s, func(r rune) bool { return r < 0x20 || r == 0x7f }) {
		return s
	}
	return strings.Map(func(r rune) rune {
		if r == '\n' || r == '\r' || r == '\t' {
			return ' '
		}
		if r < 0x20 || r == 0x7f {
			return '\uFFFD'
		}
		return r
	}, s)
}
