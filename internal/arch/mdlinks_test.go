package arch

import (
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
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
	// CHANGELOG.md belongs here even though it carries no links today: this list is the whole
	// input to the check, so a page missing from it is a page with no coverage, and the guard
	// cannot tell "no links to break" from "never looked". TestMarkdownLinksResolveCoversEveryRootPage
	// keeps the list complete.
	for _, name := range []string{"AGENTS.md", "README.md", "CONTRIBUTING.md", "CHANGELOG.md"} {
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

// TestMarkdownLinksResolveCoversEveryRootPage keeps the guard above from skipping a whole page.
//
// TestMarkdownLinksResolve collects its subjects from two places: a WalkDir over docs/, and a
// hard-coded list of root files. The walk cannot go stale, but the list can, and it did not name
// CHANGELOG.md. That page carries no links today, so nothing is broken -- but a broken link added
// there tomorrow would be checked by nobody, and the guard would still be green.
//
// Measured 2026-12-05: adding PROBE.md at the root with `[missing](nope.md)` left
// TestMarkdownLinksResolve green. The list is the whole input to the check, so a page missing from
// it is a page the check does not have.
//
// This test does not demand that every page be listed -- a page with no links is fine. It demands
// that the list be complete, because a page absent from it is skipped silently and a page present
// with no links costs one file read.
func TestMarkdownLinksResolveCoversEveryRootPage(t *testing.T) {
	root := "../.."
	entries, err := os.ReadDir(root)
	if err != nil {
		t.Fatalf("reading the repository root: %v", err)
	}
	var onDisk []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".md") {
			onDisk = append(onDisk, e.Name())
		}
	}
	if len(onDisk) < 4 {
		t.Fatalf("found %d Markdown files at the root (%v), too few to be the real set", len(onDisk), onDisk)
	}

	covered := markdownLinksSubjects(t)
	for _, name := range onDisk {
		if slices.Contains(covered, name) {
			continue
		}
		if _, exempt := noLinkCheckNeeded[name]; exempt {
			continue
		}
		t.Errorf("README-style page %s is in neither TestMarkdownLinksResolve's list nor "+
			"noLinkCheckNeeded. A page in neither is checked by nobody, and the guard cannot tell "+
			"\"no links to break\" from \"never looked\". Add it to the first list if it can carry "+
			"links, or to the second with the reason it cannot", name)
	}
}

// noLinkCheckNeeded names root pages that deliberately carry no link check, each with the reason
// it cannot.
//
// Empty today: every root page is checked. The map exists so that exempting one is a decision
// written down rather than a page that silently fell out of the list -- which is the failure this
// whole file is about.
var noLinkCheckNeeded = map[string]string{}

// markdownLinksSubjects reads the root-file list out of TestMarkdownLinksResolve's source, so this
// check follows the guard rather than a second copy of its list. A hardcoded copy here would drift
// from the original in exactly the way this test exists to prevent.
func markdownLinksSubjects(t *testing.T) []string {
	t.Helper()
	src, err := os.ReadFile("mdlinks_test.go")
	if err != nil {
		t.Fatalf("reading this file: %v", err)
	}
	m := mdLinksRootList.FindStringSubmatch(string(src))
	if m == nil {
		t.Fatalf("TestMarkdownLinksResolve no longer starts its root list with a quoted " +
			`[]string{"AGENTS.md", ...}; update mdLinksRootList or restructure that guard`)
	}
	var out []string
	for _, part := range strings.Split(m[1], ",") {
		part = strings.TrimSpace(part)
		if name, err := strconv.Unquote(part); err == nil {
			out = append(out, name)
		}
	}
	return out
}

// mdLinksRootList captures the rvalues of the root-document slice literal in that guard.
var mdLinksRootList = regexp.MustCompile(`for _, name := range \[\]string\{([^}]*)\}`)
