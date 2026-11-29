package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestDocGoListsEveryErrorCode holds internal/server/doc.go's list to the codes the package
// actually produces.
//
// The paragraph is the only place a client author can learn the set, and it says OpenAI's guidance
// is to branch on "code" -- so a code missing from the list is a branch nobody knows to write. The
// audit already records a round where two router codes had to be appended after the list had been
// read as complete.
//
// Codes are collected from the string literals passed to the constructors, not from a restated
// list, so a new one appears here as soon as it exists.
func TestDocGoListsEveryErrorCode(t *testing.T) {
	root := repoRoot(t)
	doc, err := os.ReadFile(filepath.Join(root, "internal", "server", "doc.go"))
	if err != nil {
		t.Fatalf("reading doc.go: %v", err)
	}

	produced := map[string]bool{}
	for _, f := range serverSourceFiles(t, root) {
		src, err := os.ReadFile(f)
		if err != nil {
			t.Fatalf("reading %s: %v", f, err)
		}
		for _, m := range errorCodeLiteral.FindAllStringSubmatch(string(src), -1) {
			code := m[1]
			if code == "" {
				code = m[2]
			}
			produced[code] = true
		}
	}
	if len(produced) < 8 {
		t.Fatalf("found %d error codes in the package (%v), too few to be the real set; update "+
			"errorCodeLiteral", len(produced), produced)
	}

	for code := range produced {
		if !strings.Contains(string(doc), code) {
			t.Errorf("internal/server produces the code %q and doc.go never names it; that "+
				"paragraph is where a client author learns the set, so the branch for it does not "+
				"get written", code)
		}
	}
}

// serverSourceFiles returns the package's non-test Go files.
func serverSourceFiles(t *testing.T, root string) []string {
	t.Helper()
	files, err := filepath.Glob(filepath.Join(root, "internal", "server", "*.go"))
	if err != nil {
		t.Fatalf("globbing internal/server: %v", err)
	}
	out := make([]string, 0, len(files))
	for _, f := range files {
		if !strings.HasSuffix(f, "_test.go") {
			out = append(out, f)
		}
	}
	return out
}

// errorCodeLiteral captures the code argument of newParamError and of the direct Error.Code
// assignments. Both spellings exist: validation errors go through the constructor, and the router
// writes the field itself.
var errorCodeLiteral = regexp.MustCompile(
	`newParamError\([^,]+,\s*"([a-z_]+)"|Error\.Code\s*=\s*"([a-z_]+)"`)
