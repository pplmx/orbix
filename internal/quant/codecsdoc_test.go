package quant

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
)

// TestModelsDocListsEveryDecodableFormat keeps the quantization table and codecs in step.
//
// docs/models.md tells a reader which quantizations their checkpoint may use. codecs is the same
// list in code: Decode looks the tensor's type up there and refuses anything absent with
// "cannot decode". A format the document omits understates what the project can load; one it names
// that codecs does not have promises a file that will be refused after the whole download.
func TestModelsDocListsEveryDecodableFormat(t *testing.T) {
	doc, err := os.ReadFile(filepath.Join("..", "..", "docs", "models.md"))
	if err != nil {
		t.Fatalf("reading docs/models.md: %v", err)
	}
	documented := documentedFormats(t, string(doc))
	if len(documented) < 10 {
		t.Fatalf("read %d formats from the document, too few to be the real table -- the parser "+
			"probably stopped matching", len(documented))
	}

	// Names as the document spells them, from gguf's own String method so a renamed type would
	// show up here rather than in a hand-maintained map.
	inCode := make(map[string]bool, len(codecs))
	for typ := range codecs {
		inCode[typ.String()] = true
	}

	for name := range inCode {
		if !documented[name] {
			t.Errorf("codecs decodes %s, which docs/models.md does not list", name)
		}
	}
	for name := range documented {
		if !inCode[name] {
			t.Errorf("docs/models.md lists %s, which codecs cannot decode -- a file using it is "+
				"refused at load", name)
		}
	}
}

// TestModelsDocStatesTheUndecodedTypes holds the paragraph that names the formats this build sizes
// but cannot decode.
//
// That paragraph used to say "fifteen of the weight formats above have a block size in the size
// table and no decoder here" and then list them. Measured 2026-12-03: replacing "fifteen" with
// "NINETY" left internal/quant, internal/arch, internal/llama and the whole suite green, because
// TestModelsDocListsEveryDecodableFormat reads the table's data rows and never this prose. The
// sentence is what tells a reader their checkpoint will be refused *before* they download it, so
// it is the one place a count cannot be left to memory.
//
// The comparison is against the code rather than against the other sentence in the document, and
// it is a set comparison in both directions: the paragraph must name every type that is sized but
// not decoded, and nothing that is decoded or unsized. Adding a codec without deleting its name
// here fails, and adding a name here for a type the code decodes fails too. What is deliberately
// not checked is the wording around the list -- the paragraph explains why two of them exist, and
// that judgement stays hand-written.
func TestModelsDocStatesTheUndecodedTypes(t *testing.T) {
	doc, err := os.ReadFile(filepath.Join("..", "..", "docs", "models.md"))
	if err != nil {
		t.Fatalf("reading docs/models.md: %v", err)
	}

	// The list is the backticked run between the sentence that introduces it and the sentence
	// that says the list is computed. Anchoring on both ends is what makes a rewritten paragraph
	// report "no longer states the list" rather than silently reading nothing.
	start := strings.Index(string(doc), "a block size in the size table and no codec")
	if start < 0 {
		t.Fatalf("docs/models.md no longer introduces the undecoded formats the way this test " +
			"reads them; restore the sentence or update this anchor")
	}
	rest := string(doc)[start:]
	end := strings.Index(rest, "**That list is computed, not remembered.**")
	if end < 0 {
		t.Fatalf("docs/models.md no longer follows the list with the sentence saying it is " +
			"computed; this test uses that sentence to find the end of the list")
	}
	var documented []string
	for _, m := range documentedUndecoded.FindAllStringSubmatch(rest[:end], -1) {
		documented = append(documented, m[1])
	}
	if len(documented) < 5 {
		t.Fatalf("read %d undecoded formats from the paragraph, too few to be the real list -- "+
			"the parser probably stopped matching", len(documented))
	}

	// Compared as sets rather than as sequences. The paragraph groups the names by why they are
	// undecoded -- the two conversion-tool types first, then the low-bit families -- while the code
	// enumerates them in ggml's declaration order, and neither order is the fact being checked.
	want := sizedButUndecoded()
	got, sortedWant := slices.Clone(documented), slices.Clone(want)
	slices.Sort(got)
	slices.Sort(sortedWant)
	if !slices.Equal(got, sortedWant) {
		missing := difference(sortedWant, got)
		extra := difference(got, sortedWant)
		t.Errorf("docs/models.md's list of undecoded weight formats does not match the code: it "+
			"is missing %v and names %v, which the code either decodes or does not size. The code "+
			"sizes %d types and decodes %d of them, leaving %v", missing, extra, len(sizedTypes()),
			len(codecs), want)
	}
}

// difference returns the members of a that b does not hold, in a's order.
func difference(a, b []string) []string {
	var out []string
	for _, s := range a {
		if !slices.Contains(b, s) {
			out = append(out, s)
		}
	}
	return out
}

// sizedButUndecoded is every quantization format gguf can size and this package has no codec for,
// in gguf's declaration order.
//
// The numeric and 64-bit types in gguf's size table are excluded: they are not weight formats, and
// a file carrying one is readable through TensorReader rather than refused. The distinction is the
// same one the document draws, so it is drawn once, here.
func sizedButUndecoded() []string {
	var out []string
	for _, typ := range sizedTypes() {
		if Supported(typ) || !isWeightFormat(typ) {
			continue
		}
		out = append(out, typ.String())
	}
	return out
}

// sizedTypes lists every type gguf's size table holds, ascending.
//
// gguf keeps that table unexported, so it is enumerated by asking BlockSize over the value range
// the format numbers occupy. The bound is ggml's own: the highest type it defines is NVFP4 at 39,
// so 64 is a comfortable ceiling and a type added past it would show up as a missing name rather
// than as a silent pass -- the document's list would then be shorter than want and the comparison
// above fails.
func sizedTypes() []gguf.QuantType {
	var out []gguf.QuantType
	for i := range gguf.QuantType(64) {
		typ := gguf.QuantType(i)
		if _, ok := typ.BlockSize(); ok {
			out = append(out, typ)
		}
	}
	return out
}

// isWeightFormat reports whether a sized type is a quantized weight format rather than a scalar
// tensor type.
//
// The split is the block size, not a list of names. Every quantized format covers many weights
// per block, because a block carries one scale for the group it covers; a scalar type holds
// exactly one value per block. Deriving it this way means a type ggml adds later lands on the
// right side without this test being edited, which a list of the eight scalar names would not.
// The name-prefix version of this function was the first attempt and it excluded every IQ/TQ
// format along with I8, I16, I32 and I64 -- the failure the guard itself reported by printing the
// two sets.
func isWeightFormat(typ gguf.QuantType) bool {
	block, ok := typ.BlockSize()
	return ok && block > 1
}

// documentedUndecoded matches one format name in the paragraph's list.
var documentedUndecoded = regexp.MustCompile("`([A-Z][A-Z0-9_]*)`")

// documentedFormats reads the quantization table's first column.
//
// A cell may hold several names separated by commas, and the K-quants row writes a range --
// "`Q2_K`-`Q6_K`" -- because five entries differing only in the middle digit read better that way.
// The range is expanded here rather than in the document: the check is about the set of formats,
// and a document that spelled all five out would be no more correct.
func documentedFormats(t *testing.T, text string) map[string]bool {
	t.Helper()
	out := make(map[string]bool)
	inTable := false
	for line := range strings.SplitSeq(text, "\n") {
		if !strings.HasPrefix(line, "|") {
			if inTable {
				break
			}
			continue
		}
		cells := strings.Split(strings.Trim(line, "|"), "|")
		if len(cells) < 2 {
			continue
		}
		first := strings.TrimSpace(cells[0])
		if first == "Quantization" {
			inTable = true
			continue
		}
		if !inTable || strings.HasPrefix(first, "--") {
			continue
		}
		for _, m := range tableFormat.FindAllStringSubmatch(first, -1) {
			out[m[1]] = true
		}
		// A range: two names whose leading integer differs.
		if m := tableRange.FindStringSubmatch(first); m != nil && m[2] == m[4] {
			// Both ends must share a suffix for the range to mean anything; Q2_K-Q6_K does,
			// and a cell pairing unlike names is a typo the format check below will catch.
			for i := m[1][0]; i <= m[3][0]; i++ {
				out["Q"+string(i)+"_"+m[2]] = true
			}
		}
	}
	return out
}

// tableFormat matches one format name in a table cell.
var tableFormat = regexp.MustCompile("`([A-Z][A-Z0-9_]+)`")

// tableRange matches "`Q2_K`-`Q6_K`", capturing both digits and both suffixes so the caller can
// tell a real range from a cell listing two unrelated names.
var tableRange = regexp.MustCompile("`Q([0-9])_([A-Z0-9]+)`-`Q([0-9])_([A-Z0-9]+)`")
