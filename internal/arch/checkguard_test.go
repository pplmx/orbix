package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
)

// TestCheckGuardRecipeFindsThePackageOfEveryTest holds `just check-guard` to the only fact it
// depends on: that the package named on its command line is the package that defines the guard.
//
// The recipe originally ran `go test ./internal/arch ./internal/quant`. Those were the two
// packages the document guards lived in when it was written, and `go test -run <name nothing
// matches>` exits 0, so a guard anywhere else reported GREEN -- "this guard has no teeth" -- after
// running nothing. Measured: TestModelsDocListsEverySupportedArchitecture lives in internal/llama
// and TestNoSuchGuardNamedPromptly does not exist at all, and both printed `GREEN after breaking
// it`. The recipe now finds the file that declares the name and tests only its package, and exits
// 2 when it finds none.
//
// That leaves one way to break it again that the recipe cannot report itself: a test written with
// a signature the discovery pattern does not match. Then the guard exists and the recipe says no
// file defines it. This compares the recipe's own pattern against the declarations in the tree, so
// the mismatch fails here instead of at the next person who tries to check a document.
func TestCheckGuardRecipeFindsThePackageOfEveryTest(t *testing.T) {
	root := repoRoot(t)
	body := checkGuardRecipe(t, root)

	// The package list has to be derived. A literal path in this recipe is the defect itself:
	// it is correct only for the packages that existed when the line was written.
	for _, pkg := range []string{"./internal", "./cmd"} {
		if strings.Contains(body, pkg) {
			t.Errorf("the check-guard recipe names the path %q; it has to find the package that "+
				"declares the guard, not be told which packages to look in", pkg)
		}
	}
	if !strings.Contains(body, "go test $pkgs") {
		t.Errorf("the check-guard recipe no longer runs `go test $pkgs`; this guard reads the " +
			"recipe body by that shape, so update both")
	}
	// `${guard}` rather than `{{guard}}`: the recipe takes its arguments positionally, because
	// just substitutes `{{...}}` into the script text and a pattern with backticks in it was
	// being executed as a command substitution before bash ever saw it.
	// -x is part of "exact", not a detail: without it `=== RUN   TestFoo` also matches
	// `=== RUN   TestFoo/sub`, so a guard with subtests counts as several runs and satisfies the
	// recipe's ran<wanted check by itself. Measured on TestCommentsDoNotNarrateTheirOwnHistory:
	// 12 lines match without -x, 1 with it, against wanted=1.
	if !strings.Contains(body, `grep -cxF "=== RUN   ${guard}"`) {
		t.Errorf("the check-guard recipe no longer looks for the exact `=== RUN   <guard>` line: " +
			"a package that fails to build then reads as RED, which is a verdict on a test that " +
			"never ran. The exact form matters -- `=== RUN` alone also matches `=== RUNX`, and " +
			"without -x a run line also matches its own subtests.")
	}

	// A `{{...}}` in this recipe means an argument went back to being pasted into the script.
	// That is the defect, not a style preference, so it fails here rather than at the next probe.
	for _, m := range regexp.MustCompile(`\{\{[a-z]+\}\}`).FindAllString(body, -1) {
		t.Errorf("the check-guard recipe interpolates %s into the script text; just substitutes "+
			"it before bash parses the line, so an argument containing a backtick is run as a "+
			"command. Read arguments from $1..$4 with `set positional-arguments` instead", m)
	}
	// ...and the setting that makes `$1` mean the first argument. Without it bash reports
	// `$1: unbound variable` and exits 1, which is loud but says nothing about the cause; with
	// it the recipe works. Checked here so the message names the setting.
	file, err := os.ReadFile(filepath.Join(root, "justfile"))
	if err != nil {
		t.Fatalf("reading justfile: %v", err)
	}
	if !regexp.MustCompile(`(?m)^set positional-arguments$`).Match(file) {
		t.Error("the justfile no longer sets `positional-arguments`, which the check-guard recipe " +
			"needs for `$1`..`$4`; without it bash exits with `$1: unbound variable`")
	}

	pattern := checkGuardDiscoveryPattern(t, body)
	declared := testDeclarationsByFile(t, root)
	if len(declared) < 400 {
		t.Fatalf("parsed %d test declarations, too few to be the whole repository", len(declared))
	}

	var missed []string
	for _, name := range sortedKeys(declared) {
		re := regexp.MustCompile(expandGuardPattern(pattern, name))
		for _, path := range declared[name] {
			src, err := os.ReadFile(path)
			if err != nil {
				t.Fatalf("reading %s: %v", path, err)
			}
			if !re.Match(src) {
				missed = append(missed, name)
				break
			}
		}
	}
	if len(missed) > 0 {
		t.Errorf("the check-guard recipe's discovery pattern misses %d test(s), %s included: "+
			"the recipe would report that no file defines them", len(missed), missed[0])
	}

	// A name that is a prefix of another must not select the longer one's package. Without this,
	// a guard whose real name has a suffix could be "found" in the wrong package and run against
	// a test it does not name -- which is the same false verdict by a different route.
	names := sortedKeys(declared)
	for i := 0; i < len(names)-1; i++ {
		short, long := names[i], names[i+1]
		if !strings.HasPrefix(long, short) {
			continue
		}
		re := regexp.MustCompile(expandGuardPattern(pattern, short))
		if re.MatchString("func " + long + "(t *testing.T) {") {
			t.Errorf("the check-guard recipe's pattern for %s also matches %s; the discovery "+
				"would send the run to the wrong package", short, long)
		}
	}
}

// checkGuardRecipe returns the body of the `check-guard` recipe as written in the justfile.
func checkGuardRecipe(t *testing.T, root string) string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(root, "justfile"))
	if err != nil {
		t.Fatalf("reading justfile: %v", err)
	}
	var body []string
	inRecipe := false
	for _, line := range strings.Split(string(raw), "\n") {
		if strings.HasPrefix(line, "check-guard ") && strings.HasSuffix(line, ":") {
			inRecipe = true
			continue
		}
		if !inRecipe {
			continue
		}
		if !strings.HasPrefix(line, "    ") {
			if strings.TrimSpace(line) != "" {
				break
			}
			continue
		}
		body = append(body, line)
	}
	if len(body) < 10 {
		t.Fatalf("read %d lines for the check-guard recipe; the justfile's shape changed", len(body))
	}
	return strings.Join(body, "\n")
}

// checkGuardDiscoveryPattern pulls the grep expression the recipe searches with, minus just's
// placeholder for the argument.
//
// Read out of the justfile rather than copied here, because a copy would pass after the recipe was
// changed to something else -- the failure this file exists to catch.
func checkGuardDiscoveryPattern(t *testing.T, body string) string {
	t.Helper()
	// Either quoting style. Go's regexp has no backreferences, so the two are tried in turn
	// rather than matched as a balanced pair; the recipe uses single quotes so that the
	// backslashes reach grep unchanged, and a future edit to double quotes must not make this
	// guard report "the recipe found another way".
	var pattern string
	for _, re := range []*regexp.Regexp{
		regexp.MustCompile(`grep -rlE "([^"]+)"`),
		regexp.MustCompile(`grep -rlE '([^']+)'`),
	} {
		if m := re.FindStringSubmatch(body); m != nil {
			pattern = m[1]
			break
		}
	}
	if pattern == "" {
		t.Fatalf("no `grep -rlE \"…\"` in the check-guard recipe; it finds the guard's package some " +
			"other way and this guard has to be rewritten with it")
	}
	// `${guard}` is how the recipe refers to its fourth argument now that nothing is
	// interpolated. Either spelling is accepted by the substitution below, so a recipe that goes
	// back to `{{guard}}` is caught by the interpolation check rather than by this one.
	if !strings.Contains(pattern, "${guard}") && !strings.Contains(pattern, "{{guard}}") {
		t.Fatalf("the recipe's discovery pattern %q has no ${guard} placeholder, so every name "+
			"would match the same lines", pattern)
	}
	return pattern
}

// expandGuardPattern substitutes a test name into the recipe's pattern.
//
// Both spellings of the placeholder are replaced: `${guard}` is what the recipe uses, `{{guard}}`
// is what it used before the arguments became positional, and this helper should not be the
// reason a future edit to one of them fails for the wrong cause.
//
// `(?m)` is added because the two engines disagree about `^`: grep applies it per line, Go's regexp
// applies it at the start of the text unless the flag says otherwise. Without it every declaration
// looks missing -- measured, all 1413 of them -- and the guard would report the recipe broken when
// it was the comparison that was.
func expandGuardPattern(pattern, name string) string {
	pattern = strings.ReplaceAll(pattern, "{{guard}}", name)
	return "(?m)" + strings.ReplaceAll(pattern, "${guard}", name)
}

// testDeclarationsByFile maps each top-level Test* function to the files that declare it.
//
// The signature is part of the match because that is what the recipe searches for: a test taking
// testing.TB is a test to `go test` and invisible to that grep.
func testDeclarationsByFile(t *testing.T, root string) map[string][]string {
	t.Helper()
	out := map[string][]string{}
	decl := regexp.MustCompile(`(?m)^func (Test\w+)\(t \*testing\.T\)`)
	for _, pattern := range []string{
		filepath.Join(root, "internal", "*", "*_test.go"),
		filepath.Join(root, "cmd", "*", "*_test.go"),
	} {
		paths, err := filepath.Glob(pattern)
		if err != nil {
			t.Fatalf("globbing %s: %v", pattern, err)
		}
		for _, path := range paths {
			src, err := os.ReadFile(path)
			if err != nil {
				t.Fatalf("reading %s: %v", path, err)
			}
			for _, m := range decl.FindAllStringSubmatch(string(src), -1) {
				out[m[1]] = append(out[m[1]], path)
			}
		}
	}
	return out
}

func sortedKeys(m map[string][]string) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// TestRewritingRecipesRestoreOnASignal holds the two recipes that edit the tree to their restore
// path, including when the run is interrupted.
//
// `mutate` flips a return in a source file and `check-guard` writes a break into a document; both
// put the original back from a `trap ... EXIT`. EXIT does not run when bash is killed, so a
// timeout or a Ctrl-C leaves the edit in place. Measured by letting each hit a timeout: mutate
// left internal/llama/prefix.go and internal/engine/chat.go modified with a flipped return, and
// check-guard left docs/models.md holding the injected word. Both then compile or lint as if
// nothing happened -- the document case is the quieter one, since a broken document is still valid
// Markdown.
//
// The assertion is textual because the failure is a property of the script's structure: the
// recipe must install handlers for INT and TERM that leave through `exit`, so the EXIT trap that
// restores the backup runs.
func TestRewritingRecipesRestoreOnASignal(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "justfile"))
	if err != nil {
		t.Fatalf("reading justfile: %v", err)
	}
	text := string(raw)

	for _, recipe := range []string{"mutate file pkg:", "check-guard doc pattern with guard:"} {
		start := strings.Index(text, "\n"+recipe)
		if start < 0 {
			t.Fatalf("the justfile no longer defines %q; update this test or restore it", recipe)
		}
		rest := text[start+len(recipe):]
		// The body ends at the next recipe, which is a non-indented line.
		if end := strings.Index(rest, "\n#"); end >= 0 {
			rest = rest[:end]
		}
		for _, want := range []string{"trap 'exit 130' INT", "trap 'exit 143' TERM"} {
			if !strings.Contains(rest, want) {
				t.Errorf("%s does not install %q; an interrupted run leaves its edit in the tree, "+
					"because bash does not run the EXIT trap when it is killed", recipe, want)
			}
		}
		// And the restore itself has to stay on EXIT, which is what the signal handlers route to.
		if !strings.Contains(rest, "EXIT") {
			t.Errorf("%s has no EXIT trap, so there is nothing for the signal handlers to reach",
				recipe)
		}
	}
}
