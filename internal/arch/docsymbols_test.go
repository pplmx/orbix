package arch

import (
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestDocSymbolsExist checks that every `package.Symbol` the docs cite is exported by that package.
//
// A rename reaches the code, the tests and the doc.go that describes it, but not necessarily the
// prose in docs/ -- and rumdl has nothing to say about an identifier. The reference then reads as
// authoritative while pointing at something that no longer compiles, which is the same failure
// testnames_test.go guards for test names and this is the other half of.
//
// Exported set only: a doc citing an unexported name would be pointing a reader at something they
// cannot call, so the absence is worth failing on as well.
func TestDocSymbolsExist(t *testing.T) {
	root := filepath.Join("..", "..")

	pkgs := exportedSymbolsByPackage(t, root)

	files, err := filepath.Glob(filepath.Join(root, "docs", "*.md"))
	if err != nil {
		t.Fatalf("globbing docs: %v", err)
	}
	if len(files) == 0 {
		t.Fatal("no docs found")
	}
	// The two pages at the root cite symbols as well, and a reader arrives at them first.
	// AGENTS.md names f16.FromFloat32 among the "zero production callers" examples, which is
	// exactly the kind of claim a rename turns into a dead pointer.
	files = append(files, filepath.Join(root, "AGENTS.md"), filepath.Join(root, "README.md"))

	names := mapsKeys(pkgs)
	slices.Sort(names)
	ref := regexp.MustCompile("`(" + strings.Join(names, "|") + `)\.([A-Z][A-Za-z0-9_]*)` + "`")
	seen := 0
	for _, f := range files {
		raw, err := os.ReadFile(f)
		if err != nil {
			t.Fatalf("reading %s: %v", f, err)
		}
		for _, m := range ref.FindAllStringSubmatch(string(raw), -1) {
			seen++
			pkg, sym := m[1], m[2]
			if !slices.Contains(pkgs[pkg], sym) {
				t.Errorf("%s cites %s.%s, which internal/%s does not export", filepath.Base(f), pkg, sym, pkg)
			}
		}
	}
	// A floor rather than the real count: the point is to catch a pattern that has stopped
	// matching at all, which is how this guard would fail silently. The number of citations
	// grows with the documents, so today's figure does not belong here -- it would go stale
	// without anything reporting it, which is the failure this whole file is about.
	if seen < 20 {
		t.Fatalf("only %d package-qualified references were found, so the pattern is not matching", seen)
	}
}

func mapsKeys(m map[string][]string) []string { return slices.Collect(maps.Keys(m)) }

// exportedSymbolsByPackage maps each internal package's name to the identifiers go doc reports for
// it. Shared by the two guards below so they cannot disagree about what a package exports.
func exportedSymbolsByPackage(t *testing.T, root string) map[string][]string {
	// Every internal package, so a doc reference to the wrong package is caught too: engine.Foo
	// passes only if engine exports Foo, not if some other package does.
	//
	// The list is discovered rather than written out. It used to be ten names, and f16 -- which
	// exports five symbols and is cited twice in the documents as `f16.FromFloat32` -- was not
	// among them, so that citation was checked by nothing. Discovering the set means a package
	// added later cannot be missed the same way; a package that exports nothing simply records an
	// empty slice and is skipped below.
	entries, err := os.ReadDir(filepath.Join(root, "internal"))
	if err != nil {
		t.Fatalf("read internal/: %v", err)
	}
	var dirs []string
	for _, e := range entries {
		if e.IsDir() {
			dirs = append(dirs, e.Name())
		}
	}
	slices.Sort(dirs)
	if len(dirs) < 10 {
		t.Fatalf("found %d packages under internal/, too few; the layout changed", len(dirs))
	}
	pkgs := map[string][]string{}
	for _, dir := range dirs {
		// From the module root: go doc resolves its argument against the working directory, and
		// this test runs in internal/arch.
		cmd := exec.Command("go", "doc", "-all", "./internal/"+dir)
		cmd.Dir = root
		out, err := cmd.Output()
		if err != nil {
			t.Fatalf("go doc ./internal/%s: %v", dir, err)
		}
		var names []string
		for _, line := range strings.Split(string(out), "\n") {
			// Both a plain declaration and a method: go doc writes a method as
			// `func (e *Engine) Pump()`, and matching only the first form reported every method
			// the docs cite as missing.
			if m := regexp.MustCompile(`^(?:func|type|var|const) (?:[A-Z][A-Za-z0-9_]*|\([^)]*\) [A-Z][A-Za-z0-9_]*)`).FindStringSubmatch(line); m != nil {
				parts := strings.Fields(m[0])
				names = append(names, strings.TrimSuffix(parts[len(parts)-1], "("))
			}
		}
		// A package with no exports (internal/arch is one) records an empty slice and is skipped
		// by the citation check. What this guards is a go doc that failed to describe a package
		// that does export something -- measured across the tree, every package except arch
		// exports at least three names.
		pkgs[dir] = names
	}
	return pkgs
}

// TestUnbacktickedPackageSymbolsExist covers the references the guard above cannot see.
//
// That guard matches package.Symbol only inside backticks, which is a deliberate limit: a loose
// pattern would read standard-library names (context.Context, bytes.Buffer) and struct fields
// (req.Suffix) as citations of this repository's packages. The limit has a cost that was not
// written down: measured this round, ten references in the prose are unbackticked -- engine.Options
// in usage.md, gguf.Open and llama.LoadWeights in the audit page, and seven more -- so renaming any
// of them would leave a dead pointer that nothing reports.
//
// This test reads unbackticked references too, with one filter that makes it safe: only package
// names this repository defines, and only identifiers that start with a capital. context and bytes
// are not package names here, and a capitalised struct field is qualified by a variable rather than
// by a package this module exports.
//
// Known limit, stated rather than hidden: an illustrative reference such as foo.Bar in a sentence
// about naming is not distinguished from a real one. There is none today; if one appears this fails
// and the sentence should be reworded.
func TestUnbacktickedPackageSymbolsExist(t *testing.T) {
	root := filepath.Join("..", "..")
	pkgs := exportedSymbolsByPackage(t, root)

	names := mapsKeys(pkgs)
	slices.Sort(names)

	var files []string
	docs, err := filepath.Glob(filepath.Join(root, "docs", "*.md"))
	if err != nil {
		t.Fatalf("globbing docs: %v", err)
	}
	files = append(files, docs...)
	files = append(files, filepath.Join(root, "AGENTS.md"), filepath.Join(root, "README.md"))

	// The leading group rejects a match whose package name follows a word character or a backtick,
	// which excludes the already-covered form and keeps this test's failures distinct.
	ref := regexp.MustCompile(`(?:^|[^` + "`" + `\w])(` + strings.Join(names, "|") + `)\.([A-Z][A-Za-z0-9_]*)`)

	seen := 0
	for _, f := range files {
		raw, err := os.ReadFile(f)
		if err != nil {
			t.Fatalf("reading %s: %v", f, err)
		}
		for _, m := range ref.FindAllStringSubmatch(string(raw), -1) {
			seen++
			pkg, sym := m[1], m[2]
			if !slices.Contains(pkgs[pkg], sym) {
				t.Errorf("%s cites %s.%s without backticks, and internal/%s does not export it",
					filepath.Base(f), pkg, sym, pkg)
			}
		}
	}
	// A floor, for the same reason the test above keeps one: a pattern that stopped matching
	// would leave this guard green and silent, and the real count moves with the documents.
	if seen < 5 {
		t.Fatalf("only %d unbackticked package-qualified references were found, so the pattern is "+
			"not matching", seen)
	}
}
