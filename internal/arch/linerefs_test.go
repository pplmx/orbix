package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestDocumentedLineReferencesStillPointAtTheirFile checks a pointer of the form `file.go` 第 N 行.
//
// A line number is the most fragile way to cite a file: it is correct only until somebody adds a
// paragraph above it. Two in engineering-notes.md had already drifted when this ran --
// configuration.md 第 199 行 pointed at text that had moved to 209, and a "第 1217、1676 行" pair
// named lines in a document that was 1138 lines long, so the "逐字一致" recorded beside it was
// checked against nothing.
//
// Only references that name another file AND a line are checked. The many "第 1 行 / 第 2 行" in
// this repository's notes point at items in a numbered list in the same paragraph; those cannot
// drift and are not this test's business.
func TestDocumentedLineReferencesStillPointAtTheirFile(t *testing.T) {
	root := "../.."
	docs, err := filepath.Glob(filepath.Join(root, "docs", "*.md"))
	if err != nil {
		t.Fatalf("glob docs: %v", err)
	}
	if len(docs) < 10 {
		t.Fatalf("found %d documents; the docs layout changed and this check would pass on "+
			"nothing", len(docs))
	}

	// `name.ext` ... 第 N 行  -- the file and the line, in that order, within one sentence.
	ref := regexp.MustCompile("`([A-Za-z0-9_./-]+\\.(?:md|go|py))`[^。\\n]{0,20}第 ?(\\d+) ?行")

	checked := 0
	for _, doc := range docs {
		body, err := os.ReadFile(doc)
		if err != nil {
			t.Fatalf("read %s: %v", doc, err)
		}
		for _, m := range ref.FindAllStringSubmatch(string(body), -1) {
			name, num := m[1], m[2]
			checked++
			// Resolve the named file the way a reader would: beside the doc, from the root, or
			// anywhere under it -- these notes cite package files by their path within the tree,
			// like `llama/prefix.go` for internal/llama/prefix.go.
			var target string
			for _, cand := range []string{
				filepath.Join(root, "docs", name),
				filepath.Join(root, name),
				filepath.Join(root, filepath.Dir(doc), name),
			} {
				if _, err := os.Stat(cand); err == nil {
					target = cand
					break
				}
			}
			if target == "" {
				// Search the tree for a path ending in the cited name before giving up.
				_ = filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
					if err != nil || d.IsDir() || target != "" {
						return nil
					}
					if strings.HasSuffix(filepath.ToSlash(path), "/"+name) {
						target = path
					}
					return nil
				})
			}
			if target == "" {
				t.Errorf("%s cites `%s` 第 %s 行 but no such file is in the repository",
					filepath.Base(doc), name, num)
				continue
			}
			lines, err := os.ReadFile(target)
			if err != nil {
				t.Fatalf("read %s: %v", target, err)
			}
			total := strings.Count(string(lines), "\n") + 1
			n := 0
			for _, c := range num {
				n = n*10 + int(c-'0')
			}
			if n > total {
				t.Errorf("%s cites `%s` 第 %s 行, but that file has %d lines; the pointer cannot "+
					"resolve and the claim beside it is unverified",
					filepath.Base(doc), name, num, total)
			}
		}
	}
	// Zero is a pass, and the reason is the same one xrefdoc_test.go records: this check keeps a
	// reference that IS made from going stale, so a tree that makes none has nothing to go stale.
	// The canary lives in TestDocsCiteRealPaths instead, which fails when the whole citation
	// style stops resolving; that check reads a form the pages cannot stop making, because
	// a pointer to a source file is how they explain the code.
	_ = checked
}
