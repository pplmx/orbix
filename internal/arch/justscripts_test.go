package arch

import (
	"os"
	"path/filepath"
	"regexp"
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
