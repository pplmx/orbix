package arch

import (
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"testing"
)

// TestJustfileScriptPathsExist keeps a recipe from naming a script that moved.
//
// Eight recipes run a script by path -- `go run ./scripts/count.go`, `uv run scripts/gguf_xcheck.py`
// and so on -- and nothing checked those paths. TestDocsCiteRealPaths covers the same kind of claim
// in the prose, but the justfile is not prose: a renamed script turns a recipe into
// "no such file or directory" at the moment someone needs that gate, which is the worst time to
// discover it. The recipe is also where the failure is least visible, because nothing runs the
// recipes in CI that the gates do not already cover (docker and stress are the two that are not).
func TestJustfileScriptPathsExist(t *testing.T) {
	root := repoRoot(t)
	justfile, err := os.ReadFile(filepath.Join(root, "justfile"))
	if err != nil {
		t.Fatalf("reading justfile: %v", err)
	}

	// Comment lines quote paths too -- "see scripts/count.go for why" -- and a comment naming a
	// removed file is a smaller problem than a command doing so, but both are the same stale
	// pointer, so both are checked.
	seen := 0
	paths := map[string]bool{}
	for _, m := range justScriptPath.FindAllStringSubmatch(string(justfile), -1) {
		paths[m[1]] = true
		seen++
	}
	if seen < 5 {
		t.Fatalf("found %d script paths in the justfile, too few to be the real recipes; update "+
			"this pattern or restore them", seen)
	}

	for path := range paths {
		if _, err := os.Stat(filepath.Join(root, path)); err != nil {
			t.Errorf("the justfile names %s, which is not in the tree; the recipe that runs it "+
				"fails with \"no such file\" whenever someone needs that gate", path)
		}
	}
}

// justScriptPath captures a repository-relative script path a recipe names.
var justScriptPath = regexp.MustCompile(`\b(scripts/[A-Za-z0-9_]+\.(?:py|go|sh))\b`)

// TestJustfileConfigFilesExist covers the other half: the root configuration files the justfile
// names.
//
// These are a weaker case than the scripts and are checked anyway, because the weakening is worth
// stating rather than leaving as a gap. No recipe passes them as arguments -- golangci-lint finds
// .golangci.yml, docker finds the Dockerfile, cz finds .cz.toml -- so a rename would not break a
// command. What breaks is the reason the comment gives: three of the four mentions in the justfile
// are comments explaining *why* a recipe is written the way it is, and a comment pointing at a
// file that is no longer there is a reader sent to nothing.
//
// This is TestDocsCiteRealPaths' rule applied to the one file that RegExp it does not read. It
// would be better to widen that test's file list, but it also only looks at paths containing a
// separator, and these are all at the root; a separate list is the smaller change.
func TestJustfileConfigFilesExist(t *testing.T) {
	root := repoRoot(t)
	justfile, err := os.ReadFile(filepath.Join(root, "justfile"))
	if err != nil {
		t.Fatalf("reading justfile: %v", err)
	}

	// Every distinct name is recorded, not just counted. A count threshold cannot see one mention
	// renamed: the justfile's four mentions sit above three, so renaming .cz.toml dropped the count
	// to three and this check stayed green while the reference it was supposed to guard vanished.
	names := map[string]bool{}
	for _, m := range justRootConfig.FindAllStringSubmatch(string(justfile), -1) {
		names[m[1]] = true
		if _, err := os.Stat(filepath.Join(root, m[1])); err != nil {
			t.Errorf("the justfile names %s, which is not in the tree; whatever the sentence says "+
				"about it now points at nothing", m[1])
		}
	}
	// Measured: three distinct names, four mentions. A drop means this pattern stopped matching
	// rather than that the justfile stopped naming them.
	if len(names) < 3 {
		t.Fatalf("found %d distinct root configuration files named in the justfile (%v), too few "+
			"to be the real text; update this pattern or restore the mentions", len(names),
			slices.Sorted(maps.Keys(names)))
	}
}

// justRootConfig captures a repository-root configuration file the justfile names.
//
// The pattern matches the shape, not a list of names it already knows. An enumerated list cannot
// report a rename: change .cz.toml to .cz-moved.toml and the old list simply stops matching, which
// looks exactly like the justfile having nothing to say -- so the reference becomes invisible
// instead of broken. Matching any dotted name with a configuration extension, plus the two
// extension-less ones, means the renamed reference is still read and then reported missing.
//
// \b is wrong at the front: a leading dot has no word boundary before it, so \b matched only the
// one name without a dot and reported the other three as absent. Go's RE2 has no lookbehind, so the
// leading boundary is a consumed character class plus the match itself.
var justRootConfig = regexp.MustCompile(
	`(?:^|[^\w./-])(Dockerfile|go\.mod|go\.sum|` +
		`\.[A-Za-z][A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]+)*\.(?:yml|yaml|toml|ini|cfg|conf|json|mod|sum))` +
		`(?:[^\w]|$)`)
