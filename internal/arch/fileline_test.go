package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// TestDocFileLineCitationsResolve checks that every `file.go:NNN` a document points at names a
// file in the tree and a line inside it.
//
// Line numbers are the most fragile pointer a document can hold. Nothing else in the suite looks
// at them: a `file.go:872` that has drifted to line 917 still reads as a precise reference, so a
// reader lands in the middle of an unrelated function and has no signal that the document is
// stale. That already happened here -- a round of corrections fixed five of them at once (ops.go
// 112->117, server.go 872->917, engine.go 938->960, chat.go 405->390, and one more), which is what
// this test would have reported the first time each drifted.
//
// The check is range-only, and that limit is the point. It can tell that a citation points nowhere;
// it cannot tell that line 917 holds what the sentence claims, because the claim is in prose. Two
// claims that do have that stronger check already carry their own guards, named in
// recipes_test.go, which compare the cited line's contents rather than its number. This is the net
// underneath them: it catches deletion and out-of-range drift everywhere, cheaply.
//
// Citations inside fenced code blocks are not checked. A block may quote compiler output -- there
// is one in modern-go.md, `./a.go:5:20: generic method requires go1.27`, pointing at a scratch file
// that never existed -- and a block is a transcript rather than a reference.
func TestDocFileLineCitationsResolve(t *testing.T) {
	root := repoRoot(t)

	// Every Go file in the tree, by base name, with its line count. A citation gives the base
	// name only (`server.go:917`), so several files can share one; any of them satisfying the range
	// is enough, because the document does not say which package it means.
	type fileInfo struct {
		path  string
		lines int
	}
	byName := map[string][]fileInfo{}
	err := filepath.Walk(root, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		if info.IsDir() || !strings.HasSuffix(path, ".go") {
			return nil
		}
		raw, readErr := os.ReadFile(path)
		if readErr != nil {
			return readErr
		}
		rel, _ := filepath.Rel(root, path)
		byName[filepath.Base(path)] = append(byName[filepath.Base(path)], fileInfo{
			path:  rel,
			lines: strings.Count(string(raw), "\n"),
		})
		return nil
	})
	if err != nil {
		t.Fatalf("walking the tree: %v", err)
	}
	if len(byName) < 50 {
		t.Fatalf("indexed only %d distinct .go file names; the walk or its filter is broken", len(byName))
	}

	var docs []string
	for _, glob := range []string{"docs/*.md", "docs/history/*.md"} {
		matches, globErr := filepath.Glob(filepath.Join(root, glob))
		if globErr != nil {
			t.Fatalf("globbing %s: %v", glob, globErr)
		}
		docs = append(docs, matches...)
	}
	for _, name := range []string{"README.md", "CONTRIBUTING.md", "AGENTS.md"} {
		path := filepath.Join(root, name)
		if _, statErr := os.Stat(path); statErr == nil {
			docs = append(docs, path)
		}
	}

	checked := 0
	for _, path := range docs {
		raw, readErr := os.ReadFile(path)
		if readErr != nil {
			t.Fatalf("reading %s: %v", path, readErr)
		}
		rel, _ := filepath.Rel(root, path)
		// Blank fenced blocks, keeping the byte offsets so a reported line number is the
		// document's own.
		prose := fencedBlock.ReplaceAllStringFunc(string(raw), func(m string) string {
			return strings.Repeat(" ", len(m))
		})

		for _, m := range fileLineCitation.FindAllStringSubmatchIndex(prose, -1) {
			name := prose[m[2]:m[3]]
			line, convErr := strconv.Atoi(prose[m[4]:m[5]])
			if convErr != nil {
				continue // a number too large to be a line count; the range check would reject it
			}
			checked++
			docLine := strings.Count(prose[:m[0]], "\n") + 1

			candidates, known := byName[name]
			if !known {
				t.Errorf("%s:%d cites %s:%d, and no file of that name exists in the tree",
					rel, docLine, name, line)
				continue
			}
			ok := false
			var longest fileInfo
			for _, fi := range candidates {
				if fi.lines >= line {
					ok = true
					break
				}
				if fi.lines > longest.lines {
					longest = fi
				}
			}
			if !ok {
				t.Errorf("%s:%d cites %s:%d, but the file has only %d lines (%s)",
					rel, docLine, name, line, longest.lines, longest.path)
			}
		}
	}

	if checked < 50 {
		t.Fatalf("checked only %d file:line citations; the pattern or the file list has drifted "+
			"and this test is no longer covering the documents", checked)
	}
}

var (
	fencedBlock      = regexp.MustCompile("(?s)```.*?```")
	fileLineCitation = regexp.MustCompile(`([a-z_][a-z0-9_]*\.go):(\d+)`)
)
