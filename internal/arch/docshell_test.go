package arch

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestDocShellBlocksParse holds every `bash`-tagged block in the repository's Markdown to a shell
// syntax check, and leaves `text` blocks alone.
//
// A block tagged bash is a promise that a reader can paste it. Nothing was checking that: a block
// with an unbalanced quote or a stray `then` reads exactly as convincing as a working one, and a
// reader who pastes it gets a parse error instead of instruction. Measured 2026-12-03 across the
// tree: 42 of 43 bash blocks parsed, and the one that did not was a template -- `git clone . /tmp/ci
// && cd /tmp/ci && <the recipe>` -- which is now tagged text, the tag the repository already uses
// for the 280-odd blocks that are output rather than commands.
//
// The distinction this leans on is the fence tag, not a guess about the contents. A block that
// cannot be pasted should say `text`; if it claims `bash`, it is supposed to run.
//
// Deliberately not checked: whether the commands exist, whether the paths are right, or whether
// anything they do is safe. Those need the environment the block is written for, and a test that
// ran the commands would be running `docker build` and `git push` examples.
func TestDocShellBlocksParse(t *testing.T) {
	root := repoRoot(t)
	shell, err := exec.LookPath("bash")
	if err != nil {
		t.Skipf("bash is not on PATH here, so the blocks cannot be parsed: %v", err)
	}

	// (?s) so a block spanning lines is one match; without it `.` stops at the first newline
	// and every document contributes nothing, which the floor at the end of this test catches.
	fence := regexp.MustCompile("(?s)```(bash|sh)\\n(.*?)```")

	var docs []string
	for _, glob := range []string{"docs/*.md", "docs/history/*.md"} {
		matches, globErr := filepath.Glob(filepath.Join(root, glob))
		if globErr != nil {
			t.Fatalf("globbing %s: %v", glob, globErr)
		}
		docs = append(docs, matches...)
	}
	for _, name := range []string{"README.md", "CONTRIBUTING.md"} {
		docs = append(docs, filepath.Join(root, name))
	}

	checked := 0
	for _, path := range docs {
		raw, readErr := os.ReadFile(path)
		if os.IsNotExist(readErr) {
			continue
		}
		if readErr != nil {
			t.Fatalf("reading %s: %v", path, readErr)
		}
		text := string(raw)
		rel, _ := filepath.Rel(root, path)

		for _, m := range fence.FindAllStringSubmatchIndex(text, -1) {
			body := text[m[4]:m[5]]
			line := strings.Count(text[:m[0]], "\n") + 1
			checked++

			tmp := filepath.Join(t.TempDir(), "block.sh")
			if err := os.WriteFile(tmp, []byte(body), 0o644); err != nil {
				t.Fatalf("writing %s: %v", rel, err)
			}
			cmd := exec.Command(shell, "-n", tmp)
			out, runErr := cmd.CombinedOutput()
			if runErr != nil {
				t.Errorf("%s:%d has a ```%s block that bash cannot parse: %v\n%s\nA block that "+
					"cannot be pasted should be fenced as ```text.", rel, line,
					text[m[2]:m[3]], runErr, strings.TrimSpace(string(out)))
			}
		}
	}

	// If the fence pattern stopped matching, every document would pass by contributing nothing.
	if checked < 20 {
		t.Fatalf("found only %d bash blocks in the docs; the fence pattern or the file list "+
			"has drifted and this test is no longer checking what it claims", checked)
	}
}
