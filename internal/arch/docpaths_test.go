package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
)

// TestDocsCiteRealPaths keeps a documented repository path from outliving the file it names.
//
// The documents point readers at implementation with paths in backticks -- "see
// `internal/llama/prefix.go`" -- and nothing read them. TestDocsCiteRealTestNames guards the same
// kind of link for test names, after one drifted (a `go test -run` that matched nothing and
// reported ok); a path is the other half of how these pages reach the code, and it fails the same
// silent way: a missing file is not a broken link, just a reader who finds nothing.
//
// Only paths with a directory separator are checked. A bare `config.go` is ambiguous by design --
// several packages have one -- so it is not a claim this can verify.
func TestDocsCiteRealPaths(t *testing.T) {
	root := "../.."
	docs := []string{"AGENTS.md", "README.md"}
	entries, err := os.ReadDir(filepath.Join(root, "docs"))
	if err != nil {
		t.Fatalf("read docs/: %v", err)
	}
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".md") {
			docs = append(docs, filepath.Join("docs", e.Name()))
		}
	}

	cited := map[string]bool{}
	for _, doc := range docs {
		body, err := os.ReadFile(filepath.Join(root, doc))
		if err != nil {
			t.Fatalf("read %s: %v", doc, err)
		}
		for _, m := range citedPath.FindAllStringSubmatch(string(body), -1) {
			cited[m[1]] = true
		}
	}
	if len(cited) < 8 {
		t.Fatalf("found %d repository paths in the documents, want at least 8; the citation "+
			"style changed and this check no longer reads it", len(cited))
	}

	var missing []string
	for path := range cited {
		if _, err := os.Stat(filepath.Join(root, path)); err != nil {
			missing = append(missing, path)
		}
	}
	sort.Strings(missing)
	for _, path := range missing {
		t.Errorf("a document cites %q, which does not exist; either the file moved and the "+
			"document kept the old path, or the path was mistyped", path)
	}
}

// citedPath matches a backticked repository path with a directory separator and a known
// extension, which is the form these documents use when they mean "this file".
var citedPath = regexp.MustCompile("`((?:internal|cmd|scripts)/[A-Za-z0-9_/.-]+\\.(?:go|py|md|jinja|yml|toml))`")
