package quant

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
)

// TestCrossCheckCoversEveryCodec holds scripts/quant_xcheck.py's decoder table to this package's
// codecs table, and doc.go's claim about the script to both.
//
// doc.go says the script "covers all fourteen formats", and that claim has two failure modes
// nothing was watching. A codec added here without a Python counterpart is silently outside the
// cross-check while the sentence keeps saying "every format this package registers". A decoder
// added to the script for a format this package cannot decode is dead weight that reads as
// coverage.
//
// The sentence also used to sit under a paragraph opening "Neither check compares expanded values
// against another implementation", which had stopped being true the moment the script landed --
// the file contradicted itself thirty lines apart. Both are checked here: the sets must match,
// and the two paragraphs must not go back to denying what the script does.
//
// Formats are compared by name, since the Python side keys its table by ggml's spelling and the
// Go side by gguf.QuantType. Both spellings are the format's own, so mapping one to the other is
// a lower-case comparison rather than a translation table.
func TestCrossCheckCoversEveryCodec(t *testing.T) {
	root := filepath.Clean(filepath.Join("..", ".."))
	script, err := os.ReadFile(filepath.Join(root, "scripts", "quant_xcheck.py"))
	if err != nil {
		t.Fatalf("reading quant_xcheck.py: %v", err)
	}

	python := pythonDecoderNames(string(script))
	if len(python) < 10 {
		t.Fatalf("read %d decoders out of quant_xcheck.py, too few to be the real table: %v",
			len(python), python)
	}

	// The Go side, by the same names.
	goNames := map[string]gguf.QuantType{}
	for typ := range codecs {
		goNames[strings.ToLower(typ.String())] = typ
	}
	if len(goNames) < 10 {
		t.Fatalf("the codecs table holds %d formats, too few to be comparing", len(goNames))
	}

	t.Run("every codec has a Python decoder", func(t *testing.T) {
		for name, typ := range goNames {
			if !python[name] {
				t.Errorf("%s has a codec here but no decoder in quant_xcheck.py, so it is "+
					"outside the cross-check while doc.go says the script covers every format "+
					"this package registers", typ)
			}
		}
	})

	t.Run("every Python decoder has a codec", func(t *testing.T) {
		for name := range python {
			if _, ok := goNames[name]; !ok {
				t.Errorf("quant_xcheck.py decodes %q but this package has no codec for it; "+
					"either the script is testing a format nothing produces, or the codec was "+
					"removed and the script was not", name)
			}
		}
	})

	t.Run("doc.go counts agree with both tables", func(t *testing.T) {
		doc, err := os.ReadFile("doc.go")
		if err != nil {
			t.Fatalf("reading doc.go: %v", err)
		}
		flat := strings.Join(strings.Fields(strings.ReplaceAll(string(doc), "//", " ")), " ")

		// "covers all fourteen formats" -- the word is read rather than the numeral so the
		// guard fails on a reworded sentence instead of silently finding nothing.
		m := docCoverageCount.FindStringSubmatch(flat)
		if m == nil {
			t.Fatalf("doc.go no longer states that the script covers all N formats; restore " +
				"that sentence or update docCoverageCount")
		}
		got, ok := coverageWordToNumber[strings.ToLower(m[1])]
		if !ok {
			t.Fatalf("doc.go writes %q as the format count, which is not a word this test "+
				"knows; update coverageWordToNumber", m[1])
		}
		if want := len(codecs); got != want {
			t.Errorf("doc.go says the script covers all %d formats; this package has %d codecs",
				got, want)
		}

		// The paragraph must not go back to saying no check compares expanded values.
		//
		// The sentence describing the old wording quotes it, and a check that matched the quote
		// would fire on the explanation rather than on a regression. Quoted spans are removed
		// before the test looks, which is what makes "the claim is back" distinguishable from
		// "somebody wrote down what the claim used to be".
		if docDeniesExpandedComparison.MatchString(stripQuotedSpans(flat)) {
			t.Errorf("doc.go says no check compares expanded values against another " +
				"implementation, but scripts/quant_xcheck.py does exactly that for every " +
				"format; the two paragraphs contradict each other")
		}
	})
}

var (
	// docCoverageCount reads "covers all fourteen formats" out of doc.go.
	docCoverageCount = regexp.MustCompile(`covers all ([a-z]+|\d+) formats`)
	// docDeniesExpandedComparison matches the stale claim this test's comment describes.
	docDeniesExpandedComparison = regexp.MustCompile(
		`Neither (of those two|check) compares?\b[^.]*?\banother implementation|
		 Neither (of those two|check) compares?\b[^.]*?\bother implementation`)
	// pyDecoderEntry matches one "NAME": dequant_... entry of quant_xcheck.py's DECODERS.
	pyDecoderEntry = regexp.MustCompile(`(?m)^\s+"([A-Za-z0-9_]+)":\s*dequant_`)
)

// stripQuotedSpans removes double-quoted text, so a document that quotes a retracted claim is
// not read as asserting it.
func stripQuotedSpans(s string) string {
	var b strings.Builder
	inQuote := false
	for _, r := range s {
		if r == '"' {
			inQuote = !inQuote
			continue
		}
		if !inQuote {
			b.WriteRune(r)
		}
	}
	return b.String()
}

// pythonDecoderNames returns the format names quant_xcheck.py's DECODERS table covers.
func pythonDecoderNames(src string) map[string]bool {
	i := strings.Index(src, "DECODERS = {")
	if i < 0 {
		return nil
	}
	j := strings.Index(src[i:], "\n}")
	if j < 0 {
		return nil
	}
	names := map[string]bool{}
	for _, m := range pyDecoderEntry.FindAllStringSubmatch(src[i:i+j], -1) {
		names[strings.ToLower(m[1])] = true
	}
	return names
}

// coverageWordToNumber covers the spellings doc.go may use. Past twenty the sentence should
// switch to a numeral, which the regex already accepts.
var coverageWordToNumber = map[string]int{
	"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
	"eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
	"fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
	"nineteen": 19, "twenty": 20,
}
