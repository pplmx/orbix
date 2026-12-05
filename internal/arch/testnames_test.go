package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestDocsCiteRealTestNames keeps a documented `go test -run` from matching nothing.
//
// docs/models.md and several doc.go files name the test that verifies a claim, because a reader
// checking one of them wants the command rather than the prose. The name is the only link: rename
// the test and the document keeps pointing at it.
//
// The failure mode is worse than a broken link. `go test -run TestDoesNotExist` exits 0 and prints
// "ok" -- no test matched, and the output says success. Measured: docs/models.md said
// TestMoEReachesTheExperts while the test is TestMoEReachesTheExpertsOnARealModel, and the
// documented command reported ok in 0.004s having run nothing.
//
// The documents it reads are docs/*.md and internal/*/doc.go -- see docFiles. A comment in an
// ordinary source file is not covered, and the same failure hides there: renaming a test left
// gguf_test.go's comment naming the old one, and nothing reported it. Widening the sweep to every
// .go file is not free: three comments quote names on purpose (testnames_test.go quotes two as
// the example of this very failure, engine_test.go quotes one while saying no such test exists),
// so the widened version needs an exclusion list that would itself go stale. The narrow version
// plus this paragraph was the cheaper trade; if you find a stale name outside these documents,
// the check to extend is this one.
func TestDocsCiteRealTestNames(t *testing.T) {
	root := repoRoot(t)
	defined := testFuncNames(t, root)

	checked := 0
	for _, path := range docFiles(t, root) {
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("reading %s: %v", path, err)
		}
		rel, _ := filepath.Rel(root, path)
		for _, name := range citedTestNames(string(raw)) {
			checked++
			if !defined[name] {
				t.Errorf("%s cites %s, which no _test.go file defines: the command it appears in "+
					"exits 0 having run nothing", rel, name)
			}
		}
	}
	if checked < 10 {
		t.Fatalf("only %d test names were checked, so this guard is no longer looking at the "+
			"documents it was written for", checked)
	}
}

// citedTestNames returns the Test* identifiers a document mentions.
//
// The pattern is deliberately loose about what surrounds the name -- backticks, a -run flag, or
// plain prose -- because all three forms appear and a name that rots is broken in all of them.
// TestMain and testing are excluded: both appear in prose about the framework rather than as
// references to a specific test.
func citedTestNames(text string) []string {
	seen := map[string]bool{}
	var out []string
	for _, m := range testNamePattern.FindAllString(text, -1) {
		if m == "TestMain" || m == "Testing" || seen[m] {
			continue
		}
		seen[m] = true
		out = append(out, m)
	}
	return out
}

// testNamePattern matches an exported-looking test name.
//
// Two or more characters after Test, so the word "Test" alone does not match and "Tests" as an
// English plural does not become a name. Real Go test names are CamelCase beyond that.
var testNamePattern = regexp.MustCompile(`\bTest[A-Z]\w+`)

// docFiles lists the Markdown and doc.go files this repository cites tests from.
func docFiles(t *testing.T, root string) []string {
	t.Helper()
	var out []string
	matches, err := filepath.Glob(filepath.Join(root, "docs", "*.md"))
	if err != nil {
		t.Fatalf("globbing docs: %v", err)
	}
	out = append(out, matches...)
	internalDocs, err := filepath.Glob(filepath.Join(root, "internal", "*", "doc.go"))
	if err != nil {
		t.Fatalf("globbing internal doc.go: %v", err)
	}
	out = append(out, internalDocs...)
	// AGENTS.md cites tests by name too -- fourteen of them at the time this was added -- and it
	// was not in this list. Every one of those citations happened to be correct, which is why
	// nothing failed; the guard cannot tell a lucky document from a checked one, and the next
	// rename would leave a reference to a test that no longer exists. A reader who pastes such a
	// name into `go test -run` gets exit 0 having run nothing.
	//
	// README.md cites one too, and it was not in this list either: renaming that test left the
	// README pointing at a name no file defines, with this guard green. Measured 2026-12-05 by
	// renaming TestReadmeCompatibilityListNamesRealFields and checking that `grep -rn "func
	// TestReadmeCompatibilityListNamesRealFields"` returns nothing while this test still passed.
	//
	// CONTRIBUTING.md is the one root page still excluded: it names recipes rather than tests, and
	// a test name in it would be prose about the suite rather than a command to run. That is a
	// claim about its content, so TestEveryDocPageCitesOnlyRealTests holds it to it -- if that
	// file ever grows a test name, the exclusion stops being justified and this list must change.
	for _, name := range []string{"AGENTS.md", "README.md"} {
		path := filepath.Join(root, name)
		if _, err := os.Stat(path); err != nil {
			t.Fatalf("%s is not readable: %v", name, err)
		}
		out = append(out, path)
	}
	if len(out) < 10 {
		t.Fatalf("found %d documents, want at least 10", len(out))
	}
	return out
}

// testFuncNames collects every Test* function the repository defines.
func testFuncNames(t *testing.T, root string) map[string]bool {
	t.Helper()
	out := map[string]bool{}
	files, err := filepath.Glob(filepath.Join(root, "internal", "*", "*_test.go"))
	if err != nil {
		t.Fatalf("globbing tests: %v", err)
	}
	cmdTests, err := filepath.Glob(filepath.Join(root, "cmd", "*", "*_test.go"))
	if err != nil {
		t.Fatalf("globbing cmd tests: %v", err)
	}
	for _, path := range append(files, cmdTests...) {
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("reading %s: %v", path, err)
		}
		for _, m := range testFuncPattern.FindAllStringSubmatch(string(raw), -1) {
			out[m[1]] = true
		}
	}
	if len(out) < 400 {
		t.Fatalf("found %d test functions, which is too few to be the whole repository", len(out))
	}
	return out
}

// testFuncPattern matches a test function's declaration.
var testFuncPattern = regexp.MustCompile(`(?m)^func (Test\w+)\(`)

// repoRoot walks up from the test's working directory to the module root.
func repoRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatalf("Getwd: %v", err)
	}
	for range 6 {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		dir = filepath.Dir(dir)
	}
	t.Fatal("no go.mod found above the test's directory")
	return ""
}

// TestEveryDocPageCitesOnlyRealTests closes the "covered page" question from the other side.
//
// The list above decides which pages get checked. A page left off it is unchecked, and the only
// thing that ever justified leaving one off was a claim about its content -- CONTRIBUTING.md names
// recipes rather than tests. A claim about content goes stale the moment someone edits the file,
// and then the page is unchecked *and* the reason for it is false.
//
// So the claim is tested instead of stated: any root Markdown page that cites a test name must be
// in the list above. Adding a test name to CONTRIBUTING.md fails here, which is the moment to move
// that page into docFiles rather than to notice months later that its references rot unread.
func TestEveryDocPageCitesOnlyRealTests(t *testing.T) {
	root := repoRoot(t)
	entries, err := os.ReadDir(root)
	if err != nil {
		t.Fatalf("reading the repository root: %v", err)
	}
	covered := map[string]bool{}
	for _, p := range docFiles(t, root) {
		covered[filepath.Base(p)] = true
	}

	checked := 0
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".md") || covered[e.Name()] {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(root, e.Name()))
		if err != nil {
			t.Fatalf("reading %s: %v", e.Name(), err)
		}
		names := citedTestNames(string(raw))
		if len(names) == 0 {
			continue
		}
		checked++
		t.Errorf("%s cites %v but is not in docFiles, so nothing checks those names. Move it into "+
			"that list, or the exclusion is a claim about its content that just stopped being true",
			e.Name(), names)
	}
	// The loop only proves something while at least one page is genuinely excluded; if every page
	// ends up covered, this test has nothing left to watch and should be removed with the list.
	if checked == 0 {
		t.Logf("no unchecked page cites a test name; every root page is covered")
	}
}
