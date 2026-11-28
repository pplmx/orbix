package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestDocsCiteRealFiles checks that every repository path a document names exists.
//
// The other guards cover symbols, test names, recipes and the layer table -- things written as
// identifiers. A path in prose is the same kind of claim and had no guard: a file moved in a
// refactor leaves the sentence pointing at nothing, and Markdown renders straight through it.
//
// Only paths are checked, not line numbers or anchors, because a path is what a reader follows.
// Scoped to internal/, cmd/ and scripts/: a bare filename appears in prose often enough that
// matching it would produce mostly noise.
func TestDocsCiteRealFiles(t *testing.T) {
	root := filepath.Join("..", "..")

	docs := []string{
		filepath.Join(root, "README.md"),
		filepath.Join(root, "AGENTS.md"),
		filepath.Join(root, "CONTRIBUTING.md"),
	}
	extra, err := filepath.Glob(filepath.Join(root, "docs", "*.md"))
	if err != nil {
		t.Fatalf("glob docs: %v", err)
	}
	docs = append(docs, extra...)
	// The packages' own doc.go files cite paths too -- engine/doc.go points at
	// internal/server/imports_test.go as the thing holding an import edge shut -- and they were
	// not in this list. Measured before adding them: rewriting that path to a file that does not
	// exist left this test green, so the one citation a reader is most likely to follow was the
	// one nothing checked.
	//
	// Only paths with a directory prefix are matched, so the bare filenames these files also
	// mention (rope.go, tools.go) do not become noise here.
	for _, pattern := range []string{
		filepath.Join(root, "internal", "*", "doc.go"),
		// No cmd/*/doc.go here: the main packages keep their package comment in main.go,
		// where `go doc` still finds it, and the cmd/*/*.go pattern below reads them anyway.
		// A pattern that matches nothing is indistinguishable from one written wrong, so the
		// list holds only patterns that match something.
		// And the rest of the source, for the same reason one step further out: comments in
		// ordinary Go files cite paths too. Measured before adding them, ten such citations
		// existed -- internal/llama/config.go, internal/chat/eval.go, cmd/orbix/run.go,
		// scripts/count.go and six more -- and every one of them was correct by luck. A comment
		// naming a file that moved is the same broken pointer whether it sits in doc.go or in a
		// function, and the second kind is far more common.
		filepath.Join(root, "internal", "*", "*.go"),
		filepath.Join(root, "cmd", "*", "*.go"),
		filepath.Join(root, "scripts", "*.go"),
		// And one level down, because a command that becomes its own package moves there.
		// scripts/genfixture is the case: its package comment documented a `go run` of the
		// file itself with a .go suffix, which is not how a package directory is run, and
		// the pattern above matched only scripts/count.go -- so the broken command sat in
		// the tree unread by anything. Measured before adding this: rewriting that comment
		// to name a path that does not exist left this test green.
		filepath.Join(root, "scripts", "*", "*.go"),
	} {
		matches, err := filepath.Glob(pattern)
		if err != nil {
			t.Fatalf("glob %s: %v", pattern, err)
		}
		// A pattern that matches nothing stops checking anything, and it looks exactly like
		// a pattern that is simply narrow. The scripts gap fixed above was this shape: the
		// list read as covering scripts/ because scripts/*.go was in it and matched a file.
		// Failing here means a directory was renamed or a package moved, and the list needs
		// to follow rather than quietly reading less of the tree.
		if len(matches) == 0 {
			t.Fatalf("pattern %s matches no files: either the tree moved or the pattern is wrong",
				pattern)
		}
		docs = append(docs, matches...)
	}

	cited := map[string]bool{}
	for _, doc := range docs {
		body, err := os.ReadFile(doc)
		if err != nil {
			t.Fatalf("read %s: %v", doc, err)
		}
		// Wrapped first, because prose in these files is capped at 88 columns and a path that
		// straddles the break is written as `internal/llama/` + newline + `reference_real_test.go`.
		// repoPath cannot match that: the newline is not in its character class, so the citation
		// was invisible. Measured: rewriting docs/models.md's one wrapped citation to a file that
		// does not exist left this test green, with the unwrapped citation of the same file
		// elsewhere in the corpus still checked -- so the gap survived on a path that happened to
		// be cited twice. A path cited only once in wrapped form had nothing checking it at all.
		for _, m := range repoPath.FindAllString(joinWrappedPaths(string(body)), -1) {
			cited[m] = true
		}
	}
	if len(cited) < 10 {
		t.Fatalf("found %d cited paths, which is too few to be checking anything", len(cited))
	}

	for path := range cited {
		if _, err := os.Stat(filepath.Join(root, path)); err != nil {
			t.Errorf("a document names %s and it does not exist", path)
		}
	}
}

// repoPath matches a path under one of the directories this repository owns. The trailing
// extension is required so a directory reference does not match a file that does not exist yet.
var repoPath = regexp.MustCompile(`\b(?:internal|cmd|scripts|docs)/[a-zA-Z0-9_/.]+\.(?:go|py|sh|md)\b`)

// joinWrappedPaths removes a newline that splits a path, so repoPath can see the whole citation.
//
// The files here are wrapped at 88 columns, and a long path takes the break in the middle:
//
//	`internal/llama/
//	reference_real_test.go`
//
// Joining every newline would be wrong -- it would glue unrelated lines together and could invent
// a path out of a sentence ending in "docs/" and a following word. So only a break directly after
// a slash is removed, which is the only place a path can legally continue across a line.
//
// Deliberately not Unwrap-ing the whole file: a `docs/` that ends a sentence with no continuation
// keeps its newline, and repoPath then reports only the shorter citation, which is the behaviour
// before this function existed.
func joinWrappedPaths(text string) string {
	return strings.ReplaceAll(text, "/\n", "/")
}

// TestDocLinksResolve checks that a relative Markdown link points at a file.
//
// Relative to the document that contains it, not to the repository root: docs/usage.md links to
// models.md meaning docs/models.md, and resolving from the root reports that as missing. Checking
// it the wrong way is how a first attempt at this found a broken link that was not broken.
func TestDocLinksResolve(t *testing.T) {
	root := filepath.Join("..", "..")

	docs := []string{
		filepath.Join(root, "README.md"),
		filepath.Join(root, "AGENTS.md"),
		filepath.Join(root, "CONTRIBUTING.md"),
	}
	extra, err := filepath.Glob(filepath.Join(root, "docs", "*.md"))
	if err != nil {
		t.Fatalf("glob docs: %v", err)
	}
	docs = append(docs, extra...)

	checked := 0
	for _, doc := range docs {
		body, err := os.ReadFile(doc)
		if err != nil {
			t.Fatalf("read %s: %v", doc, err)
		}
		for _, m := range markdownLink.FindAllStringSubmatch(string(body), -1) {
			target := filepath.Join(filepath.Dir(doc), m[1])
			if _, err := os.Stat(target); err != nil {
				t.Errorf("%s links to %s, which does not exist", doc, m[1])
			}
			checked++
		}
	}
	if checked < 5 {
		t.Fatalf("found %d relative links, which is too few to be checking anything", checked)
	}
}

// markdownLink captures the target of a relative .md link. An absolute URL is skipped: this
// checks the repository, not the network.
var markdownLink = regexp.MustCompile(`\]\(([a-zA-Z0-9_./-]+\.md)\)`)
