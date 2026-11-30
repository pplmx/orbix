package chat

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestUsageDocTemplateSubsetMatchesTheCode holds the three lists in docs/usage.md's "The chat
// endpoint" section to the sets this package implements.
//
// The usage page states the subset twice over: once in doc.go, once in that sentence. Only the
// doc.go copy had guards (TestDocumentedFiltersMatchTheParser, TestDocumentedIsTestsMatchTheParser,
// TestDocumentedSubsetMatchesTheImplementation), which is the shape this repository has been bitten
// by before -- the copy without a guard is the copy that rots. Measured 2026-11-30, all three
// usage.md lists were correct, so this test exists to keep them correct rather than to fix them.
//
// Everything is compared against the code's own tables -- supportedFilters, the parser itself and
// stringMethods -- never against a second copy of the sentence. The paragraph is located by its
// opening words and the three lists by the words between them, so rewording any part this test
// depends on fails with "no longer states ... in the form this test reads" rather than silently
// reading an empty list and reporting every implemented name as missing.
func TestUsageDocTemplateSubsetMatchesTheCode(t *testing.T) {
	para := usageDocSubsetParagraph(t)

	t.Run("filters", func(t *testing.T) {
		listed := backticked(t, usageParagraphSegment(t, para, "and the ", " filters"))
		checkBothWays(t, "filter", listed, supportedFilters)
	})

	t.Run("is tests", func(t *testing.T) {
		// The sentence names the seven positive forms; the four `is not` negations are the
		// parser's business and are guarded in TestDocumentedSubsetMatchesTheImplementation.
		listed := backticked(t, usageParagraphSegment(t, para, "the `is` tests ", ", the string methods"))
		for _, name := range listed {
			src := `{% if x is ` + name + ` %}y{% else %}n{% endif %}`
			if _, err := Parse(src); err != nil {
				t.Errorf("docs/usage.md lists `is %s`; the parser refuses %q: %v", name, src, err)
			}
		}
		checkBothWays(t, "is-test", listed, isTestNames)
	})

	t.Run("string methods", func(t *testing.T) {
		listed := backticked(t, usageParagraphSegment(t, para, ", the string methods ", ", and the `trim`"))
		checkBothWays(t, "string method", listed, stringMethods)
		// items() is a mapping method with its own paragraph, so it belongs to neither list.
		for _, name := range listed {
			if name == "items" {
				t.Errorf("docs/usage.md's string-method list names items(), which is a mapping " +
					"method; the paragraph about it says so")
			}
		}
	})
}

// isTestNames is the seven positive is-tests the parser accepts.
//
// It is written here rather than read out of the code because the parser has no table for them --
// the switch in parseCompare is the list. The doc.go guard keeps this set honest in both
// directions: every name here must be in doc.go's enumeration, and every name there must parse.
var isTestNames = map[string]bool{
	"defined": true, "none": true, "mapping": true,
	"iterable": true, "string": true, "true": true, "false": true,
}

// checkBothWays compares a documented list with the set the code implements, in both directions.
//
// One direction catches a document that promises something the package refuses; the other catches
// a name added to the code that the document never mentions. Only the second is a failure mode
// anyone would notice a year later, which is why both are checked.
func checkBothWays(t *testing.T, what string, listed []string, implemented map[string]bool) {
	t.Helper()
	inDoc := map[string]bool{}
	for _, name := range listed {
		inDoc[name] = true
		if !implemented[name] {
			t.Errorf("docs/usage.md lists the %q %s; the package does not implement it, so the "+
				"usage page promises something a checkpoint using it would be refused for",
				name, what)
		}
	}
	for name := range implemented {
		if !inDoc[name] {
			t.Errorf("the package implements the %q %s but docs/usage.md's list does not name "+
				"it: %v", name, what, listed)
		}
	}
}

// usageDocSubsetParagraph returns the sentence in docs/usage.md that enumerates the subset, from
// "evaluates a subset of it" to the end of the filter list.
//
// Line wrapping is collapsed first: the file wraps at a column and all three lists straddle a
// line break, so matching the raw text would make every pattern here depend on where the wrap
// happened. That mistake was made once already, in TestDocumentedFiltersMatchTheParser.
func usageDocSubsetParagraph(t *testing.T) string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Clean(filepath.Join("..", "..", "docs", "usage.md")))
	if err != nil {
		t.Fatalf("reading docs/usage.md: %v", err)
	}
	flat := strings.Join(strings.Fields(string(raw)), " ")
	const open = "evaluates a subset of it"
	const close = " filters."
	start := strings.Index(flat, open)
	if start < 0 {
		t.Fatalf("docs/usage.md no longer says the package %q; restore that sentence or update "+
			"this test", open)
	}
	end := strings.Index(flat[start:], close)
	if end < 0 {
		t.Fatalf("the sentence after %q in docs/usage.md no longer ends its list with %q; "+
			"restore that shape or update this test", open, close)
	}
	para := flat[start : start+end+len(close)]
	if !strings.Contains(para, "the string methods") {
		t.Fatalf("the sentence after %q holds %d characters and no method list; the paragraph "+
			"was rewritten", open, len(para))
	}
	return para
}

// usageParagraphSegment returns the text between two markers of the subset paragraph.
//
// The markers are the words that separate one list from the next -- "and the " before the filter
// names, ", the string methods" after the is-tests -- so the segment holds exactly one list. A
// missing marker is fatal: reading nothing would make both directions of checkBothWays report
// every name, which reads as a wholesale rewrite of the document rather than of one list.
func usageParagraphSegment(t *testing.T, para, open, close string) string {
	t.Helper()
	start := strings.Index(para, open)
	if start < 0 {
		t.Fatalf("docs/usage.md's subset sentence no longer contains %q; restore that wording "+
			"or update this test. The sentence reads:\n%s", open, para)
	}
	start += len(open)
	end := strings.Index(para[start:], close)
	if end < 0 {
		t.Fatalf("docs/usage.md's subset sentence no longer ends the list after %q with %q; "+
			"restore that wording or update this test. The sentence reads:\n%s", open, close, para)
	}
	return para[start : start+end]
}

// backticked returns the names in a segment written as `a`, `b` and `c`.
func backticked(t *testing.T, segment string) []string {
	t.Helper()
	var names []string
	for _, m := range regexp.MustCompile("`([a-z]+)`").FindAllStringSubmatch(segment, -1) {
		names = append(names, m[1])
	}
	if len(names) < 3 {
		t.Fatalf("%q yielded %d names, too few to be a list; the sentence was rewritten or the "+
			"names stopped being backticked", segment, len(names))
	}
	return names
}
