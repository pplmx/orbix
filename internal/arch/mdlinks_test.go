package arch

import (
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestMarkdownLinksResolve keeps a cross-document reference from outliving its target.
//
// The documents link to each other with relative paths and section anchors -- "see
// docs/configuration.md#the-weights-are-held-as-float32" is one, and it is how a reader gets from
// the page they are on to the measurement behind a claim. rumdl checks neither: a link to a
// renamed file or a deleted heading reads as a broken jump, and nothing in the gate notices.
//
// Paths resolve against the file the link is written in, so docs/cli.md's "models.md" means
// docs/models.md while README.md's "docs/cli.md" means docs/cli.md. Anchors are compared against
// the headings in the target using GitHub's rule (lowercase, spaces to hyphens, punctuation
// dropped), which is what makes a heading rename fail here.
func TestMarkdownLinksResolve(t *testing.T) {
	root := "../.."
	var pages []string
	for _, name := range []string{"AGENTS.md", "README.md", "CONTRIBUTING.md"} {
		if _, err := os.Stat(filepath.Join(root, name)); err == nil {
			pages = append(pages, filepath.Join(root, name))
		}
	}
	// Every page under docs/, including subdirectories. os.ReadDir here was not recursive, so
	// docs/history/ dropped out of the list without anything saying so: a broken link on that page
	// passed. Walking the tree means a new subdirectory is covered the day it appears, rather than
	// the day someone notices this check never looked there.
	err := filepath.WalkDir(filepath.Join(root, "docs"), func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		if strings.HasSuffix(path, ".md") {
			pages = append(pages, path)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walk docs/: %v", err)
	}

	checked := 0
	for _, page := range pages {
		body, err := os.ReadFile(page)
		if err != nil {
			t.Fatalf("read %s: %v", page, err)
		}
		for _, m := range mdLink.FindAllStringSubmatch(string(body), -1) {
			target, anchor := m[1], m[2]
			path := filepath.Join(filepath.Dir(page), target)
			raw, err := os.ReadFile(path)
			if err != nil {
				t.Errorf("%s links to %s, which does not exist", filepath.Base(page), target)
				continue
			}
			checked++
			if anchor == "" {
				continue
			}
			if !hasAnchor(string(raw), anchor) {
				t.Errorf("%s links to %s#%s, but the target has no heading with that anchor",
					filepath.Base(page), target, anchor)
			}
		}
	}
	if checked < 5 {
		t.Fatalf("resolved %d markdown links, too few; the link style changed and this check "+
			"no longer reads it", checked)
	}
}

// hasAnchor reports whether the document has a heading whose GitHub anchor is want.
func hasAnchor(doc, want string) bool {
	for _, line := range strings.Split(doc, "\n") {
		if !strings.HasPrefix(line, "#") {
			continue
		}
		title := strings.TrimSpace(strings.TrimLeft(line, "#"))
		if slugify(title) == want {
			return true
		}
	}
	return false
}

// slugify turns a heading into the anchor GitHub generates for it.
//
// Lowercase, spaces to hyphens, and anything that is not a letter, digit, hyphen or underscore
// dropped. Measured against this repository's two anchors: "Core interfaces" gives
// "core-interfaces" and "The weights are held as float32, which is the memory figure to plan with"
// gives "the-weights-are-held-as-float32-which-is-the-memory-figure-to-plan-with".
func slugify(title string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(title) {
		switch {
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9', r == '-', r == '_':
			b.WriteRune(r)
		case r == ' ' || r == '.' || r == ',':
			if r == ' ' {
				b.WriteRune('-')
			}
		}
	}
	out := b.String()
	for strings.Contains(out, "--") {
		out = strings.ReplaceAll(out, "--", "-")
	}
	return strings.Trim(out, "-")
}

var mdLink = regexp.MustCompile(`\]\(([A-Za-z0-9./_-]+\.md)(?:#([A-Za-z0-9_-]+))?\)`)
