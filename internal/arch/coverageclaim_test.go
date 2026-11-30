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

// TestCoverageClaimsMatchTheUncallableFunctions checks the figures in the comment above the
// coverage recipe, which breaks down what `just coverage` still reports at 0%.
//
// The recipe prints its list rather than asserting it is empty, because every entry is a function
// no test can reach. That list used to be described in two places -- AGENTS.md and this comment --
// and the two disagreed: AGENTS.md said "剩的六个是三个 `main`（测试调不到）和
// scripts/count.go 的四个辅助函数", which is seven functions for a list of six, because
// count.go's own `main` fell into both halves, while the comment says "Two of the six remaining
// are `main` in cmd/orbix and scripts/genfixture" and "The other four are scripts/count.go's own
// helpers", which adds up. The AGENTS.md half was moved out of that file by c9e9ad4, which took
// the recipe facts with it; only the comment is read here now, and a reader who wants the history
// finds it in docs/engineering-notes.md.
//
// What this compares is the part that follows from the tree without running the suite: `main`
// functions, plus every function in a package that has no `_test.go`. That set is a subset of what
// the recipe prints -- a function in a tested package can still be at 0% if nothing calls it, and
// this guard would not see that. `just coverage` stays the authority for the whole list; what is
// guarded here is that the comment's arithmetic matches the tree that produced the list.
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

	checkJustfileCoverageComment(t, root, facts)
	checkNoSecondCopyInTheAgentsDoc(t, root)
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

// justfileCoverageTotal captures both figures in the comment's first sentence: how many of the
// remaining functions are `main` in the two files it names, and how long the whole list is.
var justfileCoverageTotal = regexp.MustCompile(
	"(?i)([a-z]+|\\d+) of the ([a-z]+|\\d+) remaining are `main` in cmd/orbix and " +
		"scripts/genfixture")

// justfileCoverageOthers captures "The other four are scripts/count.go's own helpers".
var justfileCoverageOthers = regexp.MustCompile(
	`(?i)The other ([a-z]+|\d+) are scripts/count\.go's own helpers`)

// checkNoSecondCopyInTheAgentsDoc fails if AGENTS.md starts describing the 0% list in groups
// again.
//
// This guard reads one document, and the sentence it reads was once written twice: AGENTS.md and
// the comment above the recipe both broke the 0% list into groups, and the two disagreed by one
// function -- count.go's `main` fell into both halves of the AGENTS.md version. c9e9ad4 took the
// recipe facts out of AGENTS.md, so only the comment is left, and only the comment is checked for
// its figures above. What this half protects is the arrangement that made the disagreement
// possible: a second copy of the same breakdown. With one copy there is nothing to contradict;
// with two, whichever one has no guard rots first.
//
// The patterns are the two shapes that sentence took, not the topic. A guard on the word
// "coverage" would fire on AGENTS.md's unrelated advice to run `just coverage` before dropping a
// 0%, which is not a copy of anything.
func checkNoSecondCopyInTheAgentsDoc(t *testing.T, root string) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	if err != nil {
		t.Fatalf("reading AGENTS.md: %v", err)
	}
	// A row that states the breakdown, in either spelling this repository has used: "剩的六个是
	// 三个 `main`" was the original, and "N 个 `main`" is how it reads after a rewrite.
	for _, m := range coverageBreakdownInAgentsDoc.FindAllString(string(raw), -1) {
		t.Errorf("AGENTS.md states the coverage breakdown (%q). That sentence belongs to the "+
			"comment above the `coverage:` recipe, which is what the figures are checked "+
			"against; a second copy here has no guard and will drift out of step, which is how "+
			"the two versions came to disagree by one function", m)
	}
}

// coverageBreakdownInAgentsDoc matches the two spellings the coverage breakdown has taken in
// AGENTS.md: "剩的六个是…" and "三个 `main`".
var coverageBreakdownInAgentsDoc = regexp.MustCompile(
	"剩的[一二两三四五六七八九十百0-9]+个|[一二两三四五六七八九十百0-9]+ ?个 `main`")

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
	// The block above a recipe may be split in two: a detail paragraph, then a blank line, then
	// the one-line summary `just --list` shows. The figures live in the detail half, so the walk
	// steps over the blank line rather than stopping at it -- but only one run of blank lines, so
	// it cannot reach the previous recipe's comment.
	var block []string
	skippedBlank := false
	for i := at - 1; i >= 0; i-- {
		if !strings.HasPrefix(lines[i], "#") {
			if strings.TrimSpace(lines[i]) == "" && !skippedBlank {
				skippedBlank = true
				continue
			}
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
