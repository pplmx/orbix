package arch

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// TestCoverageClaimsMatchTheUncallableFunctions checks the two documents that break down what
// `just coverage` still reports at 0%.
//
// The recipe prints its list rather than asserting it is empty, because every entry is a function
// no test can reach. AGENTS.md and the comment above the recipe both break that list into groups,
// and they broke down differently: AGENTS.md said "剩的六个是三个 `main`（测试调不到）和
// scripts/count.go 的四个辅助函数", which is seven functions for a list of six, because
// count.go's own `main` fell into both halves. The justfile's comment says "Two of the six
// remaining are `main` in cmd/orbix and scripts/genfixture" and "The other four are
// scripts/count.go's own helpers", which adds up -- so the two sentences cannot both be right,
// and nothing read either of them.
//
// What this compares is the part that follows from the tree without running the suite: `main`
// functions, plus every function in a package that has no `_test.go`. That set is a subset of what
// the recipe prints -- a function in a tested package can still be at 0% if nothing calls it, and
// this guard would not see that. `just coverage` stays the authority for the whole list; what is
// guarded here is that the documents' arithmetic matches the tree that produced the list.
func TestCoverageClaimsMatchTheUncallableFunctions(t *testing.T) {
	root := repoRoot(t)
	facts := uncallableFacts(t, root)

	if facts.total == 0 {
		t.Fatalf("found no functions unreachable from a test under %s; the walk or its rule is "+
			"broken, and a zero here passes every comparison below", root)
	}
	if facts.countGo == 0 {
		t.Fatalf("scripts/count.go contributed no functions; it is the file the AGENTS.md " +
			"sentence is mostly about, so a zero here means the file moved and that sentence " +
			"is unchecked")
	}

	checkAgentDocCoverageClaim(t, root, facts)
	checkJustfileCoverageComment(t, root, facts)
}

// coverageFacts is what the tree says about functions no test can call.
type coverageFacts struct {
	total   int      // every unreachable function
	mains   int      // of which `main`
	countGo int      // of which are declared anywhere in scripts/count.go
	mainIn  []string // the files holding a `main`, for a failure message
}

// uncallableFacts walks the tree and counts the functions no test can call.
//
// Two rules, and both are properties of the tree rather than of a coverage run: `main` is called
// by the runtime and never by a test, and a function in a package with no `_test.go` has no test
// in that package to be called from. Exported versus unexported does not enter into it -- a
// helper in a tested package is called by that package's tests and reads non-zero in the recipe.
func uncallableFacts(t *testing.T, root string) coverageFacts {
	t.Helper()
	byDir := map[string][]string{}
	tested := map[string]bool{}
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			switch d.Name() {
			case ".git", ".cache", "bin", "testdata":
				return fs.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(path, ".go") {
			return nil
		}
		dir := filepath.Dir(path)
		if strings.HasSuffix(path, "_test.go") {
			tested[dir] = true
			return nil
		}
		byDir[dir] = append(byDir[dir], path)
		return nil
	})
	if err != nil {
		t.Fatalf("walking %s: %v", root, err)
	}

	var f coverageFacts
	for dir, paths := range byDir {
		for _, path := range paths {
			rel, rerr := filepath.Rel(root, path)
			if rerr != nil {
				t.Fatalf("relativizing %s: %v", path, rerr)
			}
			rel = filepath.ToSlash(rel)
			for _, name := range declaredFuncs(t, path) {
				if tested[dir] && name != "main" {
					continue
				}
				f.total++
				if name == "main" {
					f.mains++
					f.mainIn = append(f.mainIn, rel)
				}
				if rel == "scripts/count.go" {
					f.countGo++
				}
			}
		}
	}
	return f
}

// declaredFuncs returns the names of the functions and methods declared in one file.
func declaredFuncs(t *testing.T, path string) []string {
	t.Helper()
	f, err := parser.ParseFile(token.NewFileSet(), path, nil, parser.SkipObjectResolution)
	if err != nil {
		t.Fatalf("parsing %s: %v", path, err)
	}
	var names []string
	for _, decl := range f.Decls {
		if fn, ok := decl.(*ast.FuncDecl); ok {
			names = append(names, fn.Name.Name)
		}
	}
	return names
}

// checkAgentDocCoverageClaim reads AGENTS.md's sentence: the total, how many are `main`, and how
// many are count.go's other functions.
func checkAgentDocCoverageClaim(t *testing.T, root string, facts coverageFacts) {
	t.Helper()
	doc, err := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	if err != nil {
		t.Fatalf("read AGENTS.md: %v", err)
	}
	// The sentence wraps across three lines of a recipe listing, and the wrap is not stable:
	// it moves whenever the prose around it is edited. Joining the block first means an edit
	// that only reflows the text does not read as "the sentence disappeared".
	m := agentDocCoverageClaim.FindStringSubmatch(recipeBlock(string(doc), "just coverage "))
	if m == nil {
		t.Fatalf("AGENTS.md no longer states the coverage list as \"剩的N个是M个 `main`（测试调" +
			"不到）和 scripts/count.go 的K个函数\"; restore that shape or update this pattern")
	}
	gotTotal := coverageCount(t, m[1])
	gotMains := coverageCount(t, m[2])
	gotOthers := coverageCount(t, m[3])

	if gotTotal != facts.total {
		t.Errorf("AGENTS.md says %d functions are left at 0%%; %d are unreachable from a test "+
			"(%d `main` plus %d in packages with no test file)", gotTotal, facts.total,
			facts.mains, facts.total-facts.mains)
	}
	if gotMains != facts.mains {
		t.Errorf("AGENTS.md says %d of the remaining functions are `main`; the tree has %d, in %s",
			gotMains, facts.mains, strings.Join(facts.mainIn, ", "))
	}
	// The sentence divides the total between two groups, so the halves have to add up to the
	// whole. This is the arithmetic that failed: count.go's `main` was counted in both groups, so
	// the sentence described seven functions in a list of six.
	if gotMains+gotOthers != gotTotal {
		t.Errorf("AGENTS.md splits %d functions into %d `main` and %d more in count.go; that is "+
			"%d, not the %d it also states", gotTotal, gotMains, gotOthers, gotMains+gotOthers,
			gotTotal)
	}
	// count.go's functions include its `main`, so a sentence that names its helpers separately
	// has to leave that one out of the count.
	if gotOthers != facts.countGo-1 {
		t.Errorf("AGENTS.md says scripts/count.go contributes %d functions besides its `main`; "+
			"the file declares %d in total", gotOthers, facts.countGo)
	}
}

// checkJustfileCoverageComment reads the same figures out of the comment above the coverage
// recipe, which states them the other way round: two named `main` files, then count.go's helpers.
func checkJustfileCoverageComment(t *testing.T, root string, facts coverageFacts) {
	t.Helper()
	body := justfileRecipeComment(t, root, "coverage")
	if body == "" {
		t.Fatal("no comment block above the coverage recipe; this test reads its figures there")
	}
	first := justfileCoverageTotal.FindStringSubmatch(body)
	if first == nil {
		t.Fatalf("the comment above `coverage:` no longer states \"Two of the N remaining are " +
			"`main` in cmd/orbix and scripts/genfixture\"; restore that phrasing or update this " +
			"pattern")
	}
	// Two figures in one sentence: how many `main` this clause accounts for, and how long the
	// whole list is. Reading only one of them is how a sentence that adds up to the wrong total
	// stays green.
	named := coverageCount(t, first[1])
	statedTotal := coverageCount(t, first[2])
	if want := facts.mains - 1; named != want {
		t.Errorf("the justfile says %d of the remaining functions are `main` in cmd/orbix and "+
			"scripts/genfixture; the tree has %d `main` functions in total (%s)",
			named, facts.mains, strings.Join(facts.mainIn, ", "))
	}
	if statedTotal != facts.total {
		t.Errorf("the justfile says %d functions remain at 0%%; %d are unreachable from a test",
			statedTotal, facts.total)
	}

	second := justfileCoverageOthers.FindStringSubmatch(body)
	if second == nil {
		t.Fatalf("the comment above `coverage:` no longer states \"The other N are " +
			"scripts/count.go's own helpers\"; restore that phrasing or update this pattern")
	}
	other := coverageCount(t, second[1])
	if other != facts.countGo {
		t.Errorf("the justfile says %d of the remaining functions are scripts/count.go's; the "+
			"file declares %d", other, facts.countGo)
	}
	// And the two sentences have to describe one list between them: the `main` they name, plus
	// count.go's functions, is everything the first sentence says remains.
	if named+other != statedTotal {
		t.Errorf("the justfile names %d and %d functions; that is %d, not the %d it says remain",
			named, other, named+other, statedTotal)
	}
}

// agentDocCoverageClaim captures the three counts in AGENTS.md's sentence.
//
// The trailing phrase allows "另外" and an optional "scripts/" prefix: both are wording, and the
// numbers are what the guard is about. Requiring the exact wording would make an edit that only
// improved the prose turn into a failure about the pattern, which teaches people to loosen the
// guard rather than to trust it.
var agentDocCoverageClaim = regexp.MustCompile(
	"剩的([0-9一二三四五六七八九十]+)个是([0-9一二三四五六七八九十]+)个 `main`" +
		"（测试调不到）和 (?:scripts/)?count\\.go 的(?:另外)?([0-9一二三四五六七八九十]+)个函数")

// justfileCoverageTotal captures both figures in the comment's first sentence: how many of the
// remaining functions are `main` in the two files it names, and how long the whole list is.
var justfileCoverageTotal = regexp.MustCompile(
	"(?i)([a-z]+|\\d+) of the ([a-z]+|\\d+) remaining are `main` in cmd/orbix and " +
		"scripts/genfixture")

// justfileCoverageOthers captures "The other four are scripts/count.go's own helpers".
var justfileCoverageOthers = regexp.MustCompile(
	`(?i)The other ([a-z]+|\d+) are scripts/count\.go's own helpers`)

// justfileRecipeComment returns the comment block immediately above a recipe's declaration.
//
// It walks upwards from the header rather than scanning the whole file: the justfile mentions
// several recipes by name in other recipes' comments, and a whole-file search would read one of
// those instead.
func justfileRecipeComment(t *testing.T, root, recipe string) string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(root, "justfile"))
	if err != nil {
		t.Fatalf("read justfile: %v", err)
	}
	lines := strings.Split(string(raw), "\n")
	at := -1
	for i, line := range lines {
		if line == recipe+":" || strings.HasPrefix(line, recipe+" ") {
			at = i
			break
		}
	}
	if at < 0 {
		t.Fatalf("the justfile has no %q recipe", recipe)
	}
	var block []string
	for i := at - 1; i >= 0; i-- {
		if !strings.HasPrefix(lines[i], "#") {
			break
		}
		block = append(block, lines[i])
	}
	// Collected upwards, so put it back in reading order before matching a sentence in it.
	for i, j := 0, len(block)-1; i < j; i, j = i+1, j-1 {
		block[i], block[j] = block[j], block[i]
	}
	return strings.Join(block, "\n")
}

// recipeBlock returns the recipe-listing block that starts with the given line, with the comment
// markers and line breaks joined into one line.
//
// AGENTS.md's recipes are documented as an indented block of `#` comments, and the sentences in
// them wrap wherever the writer's editor happened to break. Matching a sentence against the raw
// text would fail on a reflow that changed nothing a reader cares about, which is the same trap
// this file's guards report elsewhere: a guard that reports "the sentence is gone" when it was
// only rewrapped teaches people to skip the failure.
func recipeBlock(doc, startLine string) string {
	lines := strings.Split(doc, "\n")
	at := -1
	for i, line := range lines {
		if strings.HasPrefix(line, startLine) {
			at = i
			break
		}
	}
	if at < 0 {
		return ""
	}
	var parts []string
	for i := at; i < len(lines); i++ {
		line := lines[i]
		trimmed := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(line), "#"))
		if trimmed == "" {
			continue
		}
		// The block ends at the next recipe, which starts at column zero.
		if i > at && !strings.HasPrefix(line, " ") && !strings.HasPrefix(line, "#") {
			break
		}
		parts = append(parts, trimmed)
	}
	return strings.Join(parts, "")
}

// coverageCount parses a count written as digits, as a Chinese numeral, or as an English word.
//
// It fails the test rather than returning zero for a form it does not know: a zero would compare
// equal to an empty group and pass, which is the failure this whole file exists to catch.
func coverageCount(t *testing.T, s string) int {
	t.Helper()
	if n, err := strconv.Atoi(s); err == nil {
		return n
	}
	if n, ok := coverageNumerals[s]; ok {
		return n
	}
	if n, ok := coverageWords[strings.ToLower(s)]; ok {
		return n
	}
	t.Fatalf("%q is neither a number nor a numeral this test knows; add it to whichever table "+
		"fits or write the count in digits", s)
	return 0
}

// coverageNumerals covers the counts these two sentences plausibly write out. It is separate from
// chineseNumerals in longfuncs_test.go, which starts at ten: these counts are small enough to be
// written as single characters, and widening that map would change what the document guards
// elsewhere accept.
var coverageNumerals = map[string]int{
	"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
	"十": 10, "十一": 11, "十二": 12,
}

// coverageWords is the same for the English comment above the recipe.
var coverageWords = map[string]int{
	"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
}
