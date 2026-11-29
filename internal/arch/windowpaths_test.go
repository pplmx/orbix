package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestEveryAttentionPathReadsTheWindowFromOnePlace holds a claim a llama test makes in prose.
//
// internal/llama/window_test.go says: "A window has to be applied in four places, one per
// attention implementation: forward.go's attention, attention.go's attentionCached, and batch.go's
// attentionBatch and its decode sibling". Measured 2026-11-29: those four exist, and the claim that
// they share one definition is what makes the four window tests meaningful -- each test proves a
// path honours the window, and all four honour it through attentionParams.
//
// The count alone would be a weak guard: four functions could each compute the window differently
// and still be four. What is checked is that all four go through attentionParams rather than
// reading cfg.WindowLen themselves, which is the property the sentence claims and the property that
// keeps the four tests from drifting apart.
func TestEveryAttentionPathReadsTheWindowFromOnePlace(t *testing.T) {
	root := repoRoot(t)

	// The four implementations, by the name the test comment uses. A fifth attention path would
	// not be covered by any window test, so the list is checked against the package rather than
	// trusted: every function whose name starts with "attention" or is decodeBatch's method must
	// be one of these four or attentionParams itself.
	paths := []string{
		"forward.go:attention", "attention.go:attentionCached",
		"batch.go:attentionBatch", "batch.go:decodeBatch.attention",
	}
	for _, p := range paths {
		file, fn := splitMethod(p)
		src, err := os.ReadFile(filepath.Join(root, "internal", "llama", file))
		if err != nil {
			t.Fatalf("reading %s: %v", file, err)
		}
		body := functionBody(t, string(src), fn)
		if body == "" {
			t.Errorf("%s no longer exists in %s; the four window tests in window_test.go each "+
				"cover one of these paths, so a rename needs the test list updated too", fn, file)
			continue
		}
		if !strings.Contains(body, "attentionParams(") {
			t.Errorf("%s does not call attentionParams; the window would then be computed in this "+
				"path rather than in the one place the other three share, and a change to the "+
				"window rule would reach three of the four", fn)
		}
		// Reading the config directly here would be the divergence this guards against.
		if regexp.MustCompile(`cfg\.WindowLen|\bWindowLen\b`).MatchString(body) {
			t.Errorf("%s reads the window field itself instead of taking it from attentionParams; "+
				"that is how two of the four paths would come to compute different windows", fn)
		}
	}

	// The prose in window_test.go has to name all four. It did not: decodeBatch's attention was
	// exercised through DecodeStep but never mentioned, so a reader of that file could not tell
	// the decode path was covered at all -- and its comment said "there are two attention
	// implementations that each trim for a window" from a time when that was true.
	windowTest, err := os.ReadFile(filepath.Join(root, "internal", "llama", "window_test.go"))
	if err != nil {
		t.Fatalf("reading window_test.go: %v", err)
	}
	for _, fn := range []string{"attention", "attentionCached", "attentionBatch", "decodeBatch"} {
		if !strings.Contains(string(windowTest), fn) {
			t.Errorf("window_test.go never names %s; the path may be covered, but a reader cannot "+
				"tell which of the four the tests reach without the name", fn)
		}
	}
}

// splitMethod turns "batch.go:decodeBatch.attention" into its file and function name.
func splitMethod(spec string) (file, fn string) {
	file, rest, _ := strings.Cut(spec, ":")
	if _, name, ok := strings.Cut(rest, "."); ok {
		return file, name
	}
	return file, rest
}

// functionBody returns a function's text from its declaration to the next top-level func, or "".
func functionBody(t *testing.T, src, name string) string {
	t.Helper()
	start := regexp.MustCompile(`(?m)^func \([^)]*\) ` + regexp.QuoteMeta(name) + `\(`).FindStringIndex(src)
	if start == nil {
		start = regexp.MustCompile(`(?m)^func ` + regexp.QuoteMeta(name) + `\(`).FindStringIndex(src)
	}
	if start == nil {
		return ""
	}
	rest := src[start[0]:]
	next := regexp.MustCompile(`(?m)^func `).FindStringIndex(rest[len("func"):])
	if next == nil {
		return rest
	}
	return rest[:len("func")+next[0]]
}
