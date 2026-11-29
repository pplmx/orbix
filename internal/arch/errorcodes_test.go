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
			if code == "" {
				code = m[3]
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

	// The other direction: a code the prose still lists after the package stopped producing it
	// sends a client author writing a branch that can never fire. That is the same failure the
	// "Two more codes" paragraph was added to fix in one form, and it can happen in the other.
	//
	// Scanned sentence by sentence rather than over the whole file: the surrounding doc mentions
	// fields like max_tokens and top_p, which are shaped exactly like codes. The two lists are
	// the runs of names that end at "for a body", "for a request" and "a 404" -- the words each
	// list itself uses to introduce its members.
	listed := 0
	for _, m := range docCodeList.FindAllStringSubmatch(proseOf(doc), -1) {
		for _, name := range docCodeName.FindAllString(m[1], -1) {
			listed++
			if !produced[name] {
				t.Errorf("doc.go lists the code %q and internal/server no longer produces it; a "+
					"client author would write a branch for a reply this server cannot send", name)
			}
		}
	}
	if listed < 8 {
		t.Fatalf("found %d code names in doc.go's lists, too few to be the real set; update "+
			"docCodeList", listed)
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
// errorCodeLiteral captures a code as the package spells it. Three spellings exist: the
// newParamError constructor, the Error.Code field the router writes, and a local `code` variable
// that the body-decoder's switch assigns and hands to writeRequestError.
var errorCodeLiteral = regexp.MustCompile(
	`newParamError\([^,]+,\s*"([a-z_]+)"|Error\.Code\s*=\s*"([a-z_]+)"|` +
		`\bcode\s*(?::=|=)\s*"([a-z_]+)"`)

// docCodeList captures the two sentences that enumerate codes. Each ends at the words the
// sentence itself uses to introduce its members: "for a body", "for a request", "a 404".
var docCodeList = regexp.MustCompile(
	`carries a "code": ([^.]+)\.| from validation, and carry[^:]*: ([^.]+)\.`)

// docCodeName matches one code name inside such a list.
var docCodeName = regexp.MustCompile(`\b[a-z]+_[a-z_]+\b`)

// proseOf turns a Go comment block into plain text, one line per line, so patterns written for
// prose are not confused by the leading slashes.
func proseOf(src []byte) string {
	var b strings.Builder
	for _, line := range strings.Split(string(src), "\n") {
		if rest, ok := strings.CutPrefix(line, "// "); ok {
			b.WriteString(rest)
		} else if line == "//" {
			b.WriteString("")
		}
		b.WriteByte('\n')
	}
	return b.String()
}
