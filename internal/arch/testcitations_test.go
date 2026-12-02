package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestDocTestNameCitationsExist holds every `Test…` name written in the docs to a function that
// exists.
//
// A test name in prose is a pointer, and a pointer to nothing is worse than no pointer: a reader
// who wants to see the assertion behind a claim searches for the name, finds nothing, and has no
// way to tell whether the test was renamed, deleted, or never existed. That happened while writing
// these notes -- `TestQueueFullRefusesBeyondTheLimit` was cited from memory and had never existed;
// the real one is `TestQueueFullIsRefused`. Nothing in the suite noticed.
//
// The check is deliberately about existence only. What the cited test asserts, whether that
// assertion is any good, and whether the prose describes it accurately are all judgements; the
// guards that compare a specific claim to a specific test do that one claim at a time. This is the
// cheap net underneath them.
//
// A name only counts if it is cited in backticks, which is how this repository writes identifiers
// in prose. Unquoted prose is not scanned: `Test` appears in sentences, and matching those would
// report names that were never meant as references.
func TestDocTestNameCitationsExist(t *testing.T) {
	root := repoRoot(t)

	// Every test function declared anywhere in the tree. Subtest names are not functions and are
	// not cited with this pattern, so a top-level declaration is the whole set.
	cited := map[string][]string{}
	for _, glob := range []string{"docs/*.md", "docs/history/*.md"} {
		matches, err := filepath.Glob(filepath.Join(root, glob))
		if err != nil {
			t.Fatalf("globbing %s: %v", glob, err)
		}
		for _, path := range matches {
			collectCitedNames(t, root, path, cited)
		}
	}
	for _, name := range []string{"README.md", "CONTRIBUTING.md", "AGENTS.md"} {
		path := filepath.Join(root, name)
		if _, err := os.Stat(path); err == nil {
			collectCitedNames(t, root, path, cited)
		}
	}
	if len(cited) < 100 {
		t.Fatalf("found only %d test names cited in the docs, too few to be the real set -- the "+
			"pattern or the file list has drifted and this test is no longer checking anything",
			len(cited))
	}

	declared := declaredTestNames(t, root)

	// TestMain is the one Test-prefixed function that is not a test, and it is cited on purpose
	// in prose about the framework. Everything else has to resolve.
	const notATest = "TestMain"

	var bad []string
	for name, docs := range cited {
		if name == notATest {
			continue
		}
		if !declared[name] {
			bad = append(bad, name+" ("+strings.Join(docs, ", ")+")")
		}
	}
	if len(bad) > 0 {
		// Sorted for a stable message: map iteration order would reshuffle between runs and make
		// a failure harder to read than it needs to be.
		sortStrings(bad)
		t.Errorf("%d test name(s) are cited in the docs but declared nowhere:\n  %s\n"+
			"A reader following such a pointer finds nothing and cannot tell whether the test was "+
			"renamed, deleted, or never written.", len(bad), strings.Join(bad, "\n  "))
	}
}

// collectCitedNames adds every backticked Test… name in one file to out, keyed by name and
// recording which files mention it.
func collectCitedNames(t *testing.T, root, path string, out map[string][]string) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("reading %s: %v", path, err)
	}
	rel, _ := filepath.Rel(root, path)
	for _, m := range testNameCitation.FindAllStringSubmatch(string(raw), -1) {
		seen := false
		for _, d := range out[m[1]] {
			if d == rel {
				seen = true
				break
			}
		}
		if !seen {
			out[m[1]] = append(out[m[1]], rel)
		}
	}
}

// declaredTestNames reads every `func Test…(` declaration under internal/ and cmd/.
func declaredTestNames(t *testing.T, root string) map[string]bool {
	t.Helper()
	out := map[string]bool{}
	for _, base := range []string{"internal", "cmd"} {
		err := filepath.Walk(filepath.Join(root, base), func(path string, info os.FileInfo, err error) error {
			if err != nil {
				return err
			}
			if info.IsDir() || !strings.HasSuffix(path, "_test.go") {
				return nil
			}
			raw, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			for _, m := range testFuncDecl.FindAllStringSubmatch(string(raw), -1) {
				out[m[1]] = true
			}
			return nil
		})
		if err != nil {
			t.Fatalf("walking %s: %v", base, err)
		}
	}
	if len(out) < 500 {
		t.Fatalf("found only %d test functions in the tree, far fewer than the suite has -- the "+
			"walk or its pattern is broken, and every citation would fail against it", len(out))
	}
	return out
}

var (
	// A backticked identifier that starts with Test, which is how this repository writes a
	// reference to a function in prose.
	testNameCitation = regexp.MustCompile("`(Test[A-Za-z0-9_]+)`")
	// A top-level test declaration. The name is captured so a table-driven subtest's string
	// literal is not mistaken for a declaration.
	testFuncDecl = regexp.MustCompile(`(?m)^func (Test[A-Za-z0-9_]+)\(`)
)
