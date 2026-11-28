package arch

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"testing"
)

// TestReviewedCommitsExist keeps the audit record's citations resolvable.
//
// docs/architecture-review.md cites the commit behind each finding -- "the fix is in
// `8bc75d1`" -- and those hashes are the only link from a recorded claim to the change that
// proves it. Nothing checked them. A rewritten history, a shallow clone that does not contain
// the commit, or a one-character typo leaves a reader with a hash that resolves to nothing,
// while the page looks exactly as authoritative as before.
//
// Only seven lowercase hex digits inside backticks are treated as commit references, which is
// how both documents write them; nothing else in the tree happens to look like that today.
func TestReviewedCommitsExist(t *testing.T) {
	root := "../.."
	docs := []string{
		filepath.Join("docs", "architecture-review.md"),
		"AGENTS.md",
	}
	cited := map[string]bool{}
	for _, doc := range docs {
		body, err := os.ReadFile(filepath.Join(root, doc))
		if err != nil {
			t.Fatalf("read %s: %v", doc, err)
		}
		for _, m := range commitRef.FindAllStringSubmatch(string(body), -1) {
			cited[m[1]] = true
		}
	}
	if len(cited) < 8 {
		t.Fatalf("found %d commit references, want at least 8; the citation style changed and "+
			"this check no longer reads it", len(cited))
	}

	var missing []string
	for hash := range cited {
		cmd := exec.Command("git", "cat-file", "-e", hash+"^{commit}")
		cmd.Dir = root
		if err := cmd.Run(); err != nil {
			missing = append(missing, hash)
		}
	}
	sort.Strings(missing)
	for _, hash := range missing {
		t.Errorf("a document cites commit %s, which this checkout does not contain; either the "+
			"history was rewritten or the hash is a typo", hash)
	}
}

// commitRef matches a seven-digit lowercase hex hash in backticks.
var commitRef = regexp.MustCompile("`([0-9a-f]{7})`")
