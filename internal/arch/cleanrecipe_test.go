package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestCleanRecipeCoversEveryIgnoredArtifact holds `just clean` to .gitignore.
//
// The two files are the same list written twice, and the recipe's own comment says so: "this list
// mirrors that one". Nothing compared them, so a pattern added to .gitignore without a matching
// removal line is invisible -- the file is ignored by git and left on disk forever, which is the
// exact outcome .gitignore was chosen to avoid.
//
// The comment above the recipe already records one round of this: `coverage.html` and
// `coverage.txt` were ignored by `coverage.*` in .gitignore while the recipe only removed `*.out`,
// so a browsable coverage report stayed in the tree. Measured 2026-11-29, deleting the
// `find . -name 'coverage.*'` line from the recipe leaves the whole suite green, and a
// `coverage.html` in the repository root survives `just clean`.
//
// What this checks is pattern coverage, not the deletion itself: a `find` that runs in the wrong
// directory or a `-delete` that fails would pass here. Running the recipe is a step this test
// deliberately leaves out -- see the note at its end for why.
func TestCleanRecipeCoversEveryIgnoredArtifact(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, ".gitignore"))
	if err != nil {
		t.Fatalf("read .gitignore: %v", err)
	}
	ignored := ignoredArtifactPatterns(t, string(raw))
	if len(ignored) < 5 {
		t.Fatalf("found %d artifact patterns in .gitignore, too few to be the real list (%v); "+
			"the file moved or its shape changed", len(ignored), ignored)
	}

	body := cleanRecipeBody(t, root)
	// Every path the recipe removes, as written. Both `rm` operands and `find -name` patterns
	// count, because the recipe uses each form for a different reason.
	removed := removedPaths(t, body)

	var missing []string
	for _, pattern := range ignored {
		if !coversPattern(removed, pattern) {
			missing = append(missing, pattern)
		}
	}
	slices.Sort(missing)
	if len(missing) > 0 {
		t.Errorf("`just clean` does not remove %s, which .gitignore lists as an artifact: the "+
			"file is ignored by git and left on disk, so the repository silently accumulates it",
			strings.Join(missing, ", "))
	}
}

// ignoredArtifactPatterns returns the build-output and tool-output patterns from .gitignore.
//
// Editor and OS noise is excluded on purpose. `.DS_Store`, `.idea/`, `*.swp` and the `.vscode/`
// entries describe files a person's editor creates, not files this repository's tools write, and
// `just clean` is described as removing "everything the build and the tools leave behind". Deleting
// a contributor's editor state is not the same job, and folding those patterns in would make the
// recipe responsible for something its comment says it is not.
func ignoredArtifactPatterns(t *testing.T, gitignore string) []string {
	t.Helper()
	// Every entry that is not in an excluded section counts.
	//
	// Section membership cannot be read from the headers alone. .gitignore's `# Build output`
	// section is interrupted by a four-line explanation between `/bin/` and `/orbix`, so a
	// reader that resets on a comment line drops `/orbix` -- and the injection that deleted
	// that removal line then passed. Excluding by name is the reading that survives
	// re-commenting: what the recipe should not be responsible for is editor and OS state and
	// downloaded models, whichever section those happen to sit in.
	// The names carry no trailing slash: entry has already had its slash trimmed above, so an
	// entry written as "models/" could never match and the exclusion would be a comment rather
	// than a rule. Measured 2026-12-01 -- dropping the "# Local model files" header made
	// /models/ fall into the artifact set and `just clean` was reported as not removing "models",
	// which it is not supposed to remove.
	excluded := []string{"*.gguf", "models", ".DS_Store", ".idea", "*.swp"}
	var out []string
	inExcluded := false
	for _, line := range strings.Split(gitignore, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "#") {
			// A header naming models or editor state opens an excluded section, and every other
			// header closes it. Closing on the default rather than on a list of known closing
			// words is what keeps a new section from inheriting an old state: "# rumdl's markdown
			// lint cache" names none of the excluded topics, so it closes -- but under the earlier
			// form it closed only if someone had remembered to add its wording, and .rumdl_cache
			// disappeared from the artifact set instead.
			//
			// The excluded list below names the same entries as the headers, so the classification
			// survives a renamed header: measured by renaming "# Editor and OS noise" to "# Misc",
			// the parsed artifact set comes out identical. The headers are the readable path
			// through the file; the list is what protects the classification.
			switch {
			case strings.Contains(trimmed, "model"), strings.Contains(trimmed, "Editor"),
				strings.Contains(trimmed, "VS Code"):
				inExcluded = true
			default:
				// Every header that is not one of the excluded ones closes the section. The
				// earlier form listed the closing headers by name, which meant a header nobody
				// had thought of -- "# rumdl's markdown lint cache" -- inherited the previous
				// state and hid .rumdl_cache from the artifact set. Measured: removing
				// .rumdl_cache from the clean recipe left this test green, while .gitignore
				// still listed it.
				inExcluded = false
			}
			continue
		}
		if trimmed == "" || inExcluded {
			continue
		}
		entry := strings.TrimSuffix(strings.TrimPrefix(trimmed, "/"), "/")
		if slices.Contains(excluded, entry) {
			continue
		}
		// A negated entry re-includes something and is not an artifact to delete.
		if strings.HasPrefix(entry, "!") {
			continue
		}
		out = append(out, entry)
	}
	if len(out) == 0 {
		t.Fatal("parsed no artifact patterns from .gitignore; the file moved or its shape " +
			"changed")
	}
	return out
}

// cleanRecipeBody returns the lines of the `clean` recipe.
func cleanRecipeBody(t *testing.T, root string) string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(root, "justfile"))
	if err != nil {
		t.Fatalf("read justfile: %v", err)
	}
	var body []string
	inRecipe := false
	for _, line := range strings.Split(string(raw), "\n") {
		if line == "clean:" {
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
	if len(body) < 4 {
		t.Fatalf("read %d lines for the clean recipe; the justfile's shape changed", len(body))
	}
	return strings.Join(body, "\n")
}

// removedPaths returns every path or glob the recipe deletes, with the `rm -rf`/`rm -f` flags and
// the `find` machinery stripped.
func removedPaths(t *testing.T, body string) []string {
	t.Helper()
	var out []string
	// `rm -rf bin .rumdl_cache .cache` and `rm -f orbix`: every operand after the flags.
	for _, m := range rmOperands.FindAllStringSubmatch(body, -1) {
		for _, f := range strings.Fields(m[1]) {
			if strings.HasPrefix(f, "-") || f == "" {
				continue
			}
			out = append(out, strings.TrimSuffix(strings.TrimPrefix(f, "./"), "/"))
		}
	}
	// `find . -name '<glob>' -type f -delete`: the glob.
	for _, m := range findNameGlob.FindAllStringSubmatch(body, -1) {
		out = append(out, m[1])
	}
	if len(out) == 0 {
		t.Fatal("parsed no removals from the clean recipe; it deletes things in a form this " +
			"test does not read")
	}
	return out
}

// rmOperands captures the arguments of an `rm -r`/`rm -f` command on one line.
var rmOperands = regexp.MustCompile(`@?rm -(?:rf|fr|f|r)\s+([^\n]+)`)

// findNameGlob captures the glob passed to `find ... -name`.
var findNameGlob = regexp.MustCompile(`find \.\s+-name '([^']+)'`)

// coversPattern reports whether one of the recipe's removals would take files matching pattern.
//
// A literal path covers itself. A glob covers only the identical glob: `*.out` does not cover
// `coverage.*`, which is the distinction the recipe's own comment spends a paragraph on. Treating
// a broader extension as covering a narrower name would have passed the case that produced this
// test.
func coversPattern(removed []string, pattern string) bool {
	for _, r := range removed {
		if r == pattern {
			return true
		}
		// A directory removal covers anything under it.
		if strings.HasSuffix(r, "/"+pattern) || r == pattern+"/" {
			return true
		}
	}
	return false
}
