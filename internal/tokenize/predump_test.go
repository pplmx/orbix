package tokenize

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// TestDumpPreSplit writes the pre-split results for scripts/pre_xcheck.py to compare.
//
// The reference table in pre_reference_cases.go holds expectations transcribed from llama.cpp's
// expressions, one representative per defect class. This is the other instrument: the script
// applies GPT-2's published pattern to the same inputs and compares, so the two sides are written
// from different sources rather than one restating the other.
//
// Skipped unless ORBIX_PREDUMP names an output file, so it costs a normal run nothing.
func TestDumpPreSplit(t *testing.T) {
	out := os.Getenv("ORBIX_PREDUMP")
	if out == "" {
		t.Skip("set ORBIX_PREDUMP to write a comparison corpus")
	}
	families, inputs := preCorpus()
	got := make(map[string]map[string][]string, len(families))
	for name, pre := range families {
		tok := &Tokenizer{pre: pre}
		per := make(map[string][]string, len(inputs))
		for _, in := range inputs {
			per[in] = tok.preSplit(in)
		}
		got[name] = per
	}
	b, err := json.MarshalIndent(got, "", " ")
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if err := os.WriteFile(out, b, 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	fmt.Printf("wrote %d cases to %s\n", len(inputs), out)
}

// preCorpus returns the families and inputs scripts/pre_xcheck.py is compared against.
//
// It is separated from the dump test so the counts it holds can be checked without writing a file:
// the two figures engineering-notes.md quotes about this corpus -- "10 families, 1200 inputs" --
// are the lengths of these two collections, multiplied, and nothing reproduced them until
// TestPreCorpusMatchesTheDocumentedFigures did. The dump test stays skipped in an ordinary run;
// this is the part that does not need ORBIX_PREDUMP.
func preCorpus() (map[string]preType, []string) {
	// One entry per family the script has a published pattern for. Adding a family here means
	// adding its pattern there; the script fails on a name it does not know rather than skipping
	// it, so the two lists cannot drift apart silently.
	families := map[string]preType{
		"gpt2": preGPT2, "llama3": preLlama3, "qwen2": preQwen2, "tekken": preTekken,
		"jais2": preJais2, "bailingmoe": preBailingMoE,
		"superbpe": preSuperBPE, "laguna": preLaguna,
		"tinyaya": preTinyAya, "youtu": preYoutu,
	}
	inputs := []string{
		"hello world", "a.b", "it's 42", "  x  ", "", " ", "\n\n", "a\tb",
		"Hello, World!", "12345", "3.14", "don't", "I'll", "we've",
		"中文测试", "emoji😀here", "mixed中英文text", "a1b2c3",
		"  leading", "trailing  ", "multi   spaces", "\t\ttabs",
		"a\nb", "line1\nline2\n", "!!!", "...", "@#$%",
		"'s", "'re", "x'y", "O'Brien", "café", "naïve",
		// Boundary shapes the rules are written to disagree about: a letter run taking a
		// non-letter prefix, digits meeting letters, combining marks, and CR next to LF.
		"abc123def", "123abc", "(a)", "-x", "'94", "a'b'c",
		"x\u0301", "e\u0308", "   \n   ", "a\r\nb", "\r\n", "\r",
		"x\r\ny", "!?", "?!", "...", "end.", ".start", "a.b.c", "12 34 56",
		// Where the four families disagree with each other. Qwen2 takes one digit per chunk where
		// GPT-2 takes the run and Llama 3 takes up to three, so a plain number separates them; the
		// contraction list is spelled out rather than case-folded there, so mixed case does too.
		"1234567", "abc123456def", "1", "0",
		"It'S", "it'S", "DON'T",
		// Tekken cuts a letter run at a lower-to-upper boundary, so a CamelCase word is several
		// chunks where the other three families treat it as one; its punctuation tail also takes
		// slashes, and an uppercase run followed by lowercase splits at the join.
		"camelCaseWord", "HTTPServer", "x/y", "path/to/file", "a/b\n",
		"A", "aA", "Aa", "ABCdef",
		// jais2's whitespace tiers are tried largest first, so a run is cut into power-of-two
		// pieces and the last space leads what follows. These lengths straddle every tier
		// boundary the expression names, including the two that are adjacent in value.
		"   x", "    x", "        x", "    y", "     y",
		strings.Repeat(" ", 16) + "z", strings.Repeat(" ", 17) + "z",
		strings.Repeat(" ", 100) + "z", strings.Repeat(" ", 513) + "z",
		// BailingMoE is llama3's shape with a bare \p{N}, so a plain number separates them and a
		// mixed-case contraction checks that its spelled-out alternatives fold.
		"DON'T", "I'LL", "we'VE",
		// superBPE groups a digit run from the right, so every length around a multiple of three
		// is worth having, and a digit run inside punctuation shows that only \p{N}+ is grouped.
		"1", "12", "123", "1234", "12345", "123456", "1234567", "a123456", "3.14159", "000123",
		// laguna runs a newline pass first, so whitespace before a newline is its own chunk rather
		// than joining the newline: " x \n y " splits as [" x", " ", "\n", " y", " "].
		" x \n y ", "x \n", "  \n  x", "a\n\nb",
		// tiny_aya runs a decimal pass before a \p{N} one, so the interesting inputs are the
		// characters where those two classes disagree: a superscript digit is \p{N} but not \d,
		// which is why "1\u00b2" cuts after the 1. The rest straddle the three-digit grouping and
		// the word boundary the first pass requires.
		"1234", "1234567", "1\u00b2", "1234567890123", "abc123def", "12 345",
		"HELLOworld", "don't",
		// youtu cuts four script blocks out before its letter rule. Each entry sits on a
		// boundary of one of them, with an ASCII letter either side so a rune wrongly inside
		// changes the split: the first and last of every range, and the rune just outside it.
		"a\uAC00b", "a\uD7A3b", "a\uAC01b", "a\uD7A2b",
		"a\u3131b", "a\u318Eb", "a\u3130b", "a\u318Fb",
		"a\u3000b", "a\u303Fb", "a\u3105b", "a\u312Fb", "a\u3104b", "a\u3130b",
		"a\u4E00b", "a\u9FA5b", "a\u3040b", "a\u309Fb", "a\u30A0b", "a\u30FFb",
		"a\u9FA6b", "a\u303Fb", "a\uFE30b", "a\uFE4Fb",
		// Whole runs, so the "+" on each script alternative is exercised rather than a single rune.
		"\uAC00\uAC01\uAC02", "\u4E00\u4E01", "\u3105\u3106", "\u3042\u3044",
	}
	return families, inputs
}

// TestPreCorpusMatchesTheDocumentedFigures holds the pre-tokenizer's two published figures to the
// corpus this package dumps.
//
// docs/engineering-notes.md's recompute table lists `just xcheck-pre` as "10 families, 1200
// inputs" and marks it as one of the numbers "still a snapshot with no guard". The other two
// rows of that table -- xcheck-rope and xcheck-quant -- have had guards since 2026-11-29, and both
// derive their figures from the Go table that produces them rather than from a recorded run. This
// is the same shape for the same reason: both figures follow from preCorpus, so they can be
// checked without Python, without the regex package, and without running the cross-check at all.
//
// The inputs figure is the product, not len(inputs). The dump is a map keyed by the input text, so
// two entries that spell the same string collapse into one case per family -- and this corpus does
// repeat strings across the families' sections: "DON'T" and "1234" each appear twice, and there
// are eleven more. Measured 2026-12-06: the slice holds 131 literals while the dump holds 120 cases
// per family and 1200 in total. A guard comparing len(inputs)*len(families) against 1200 would
// have failed on a corpus that was entirely correct, which is the wrong reason to be red; counting
// the distinct spelling is what the dump itself does.
func TestPreCorpusMatchesTheDocumentedFigures(t *testing.T) {
	families, inputs := preCorpus()
	if len(families) < 4 || len(inputs) < 20 {
		t.Fatalf("the corpus holds %d families and %d inputs, too few to be the real one; "+
			"preCorpus has stopped returning what the dump writes", len(families), len(inputs))
	}

	distinct := make(map[string]struct{}, len(inputs))
	for _, in := range inputs {
		distinct[in] = struct{}{}
	}
	// The number the dump actually writes per family, which is what the script counts.
	const wantFamilies, wantCases = 10, 1200

	doc, err := os.ReadFile(filepath.Clean(filepath.Join("..", "..", "docs", "engineering-notes.md")))
	if err != nil {
		t.Fatalf("reading docs/engineering-notes.md: %v", err)
	}
	m := preCorpusFigure.FindStringSubmatch(string(doc))
	if m == nil {
		t.Fatalf("docs/engineering-notes.md no longer states the pre-tokenizer corpus as " +
			"\"N families/M inputs\"; restore that phrasing or update preCorpusFigure")
	}
	gotFamilies, gotCases := atoiOrFail(t, m[1]), atoiOrFail(t, m[2])

	if gotFamilies != wantFamilies || len(families) != wantFamilies {
		t.Errorf("the document says %d families and the corpus holds %d; both should be %d",
			gotFamilies, len(families), wantFamilies)
	}
	wantCasesTotal := len(families) * len(distinct)
	if gotCases != wantCases || wantCasesTotal != wantCases {
		t.Errorf("the document says %d inputs and %d families x %d distinct inputs = %d were "+
			"dumped; run `just xcheck-pre` and use the total it prints",
			gotCases, len(families), len(distinct), wantCasesTotal)
	}
	// The slice's own length is reported rather than asserted: it is not the figure the document
	// quotes, and the gap between it and the distinct count is the fact that surprises a reader.
	t.Logf("corpus: %d families, %d literals, %d distinct inputs, %d cases",
		len(families), len(inputs), len(distinct), wantCasesTotal)
}

// preCorpusFigure captures "10 families/1200 inputs" from the recompute list's table row.
//
// Anchored to the `just xcheck-pre` row rather than matched anywhere in the file. The unanchored
// version read a second copy of the same phrase out of this document's own history section, so
// rewriting the table row left the guard green against a sentence that no longer stated the
// figure where a reader looks for it -- the guard was still running and no longer watching the
// thing it was written for. Measured 2026-12-06 by replacing the row's figure with prose.
var preCorpusFigure = regexp.MustCompile(`(?m)^\| ` + "`just xcheck-pre`" + `\s*\|[^|]*?(\d+) families/(\d+) inputs`)

// atoiOrFail parses a number this file read out of a document.
func atoiOrFail(t *testing.T, s string) int {
	t.Helper()
	n, err := strconv.Atoi(s)
	if err != nil {
		t.Fatalf("%q is not a number: %v", s, err)
	}
	return n
}
