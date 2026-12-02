package arch

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// TestCountRefusesToReportOnAFileItCannotRead holds scripts/count.go to a report that either
// describes the whole tree or fails.
//
// Every figure in docs/architecture-review.md comes from this tool, and until 2026-12-02 it
// answered with a smaller tree than it was given. A file it could not read or parse was skipped
// with `continue`, so a syntax error in internal/kernel made the table count that file's lines and
// none of its functions -- 734 became 737 with the function total unchanged -- and the tool exited
// 0 with nothing on stderr. A figure that looks measured and is not is the failure mode this
// project keeps writing guards against, and the guard has to be on the generator rather than on
// the document, because the document cannot know its own input was short.
//
// The second half is the flag. An unrecognised argument fell through to the default ranking, so
// `-tabel` printed a different report and exited 0; a caller with a typo read "nothing changed".
//
// Both are checked by running the tool in a copy of the repository, so the injected file never
// exists in the tree this test is part of.
func TestCountRefusesToReportOnAFileItCannotRead(t *testing.T) {
	root := repoRoot(t)

	// A copy of just the parts count.go walks: scripts/count.go plus one package holding one
	// good file. Copying the whole repository would make this test minutes long, and the tool's
	// behaviour does not depend on how many packages there are.
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "scripts"), 0o755); err != nil {
		t.Fatalf("mkdir scripts: %v", err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "internal", "probe"), 0o755); err != nil {
		t.Fatalf("mkdir internal/probe: %v", err)
	}
	copyFile(t, filepath.Join(root, "scripts", "count.go"), filepath.Join(dir, "scripts", "count.go"))
	copyFile(t, filepath.Join(root, "go.mod"), filepath.Join(dir, "go.mod"))
	writeFile(t, filepath.Join(dir, "internal", "probe", "ok.go"),
		"package probe\n\nfunc F() {}\n\nfunc (t T) M() {}\n")

	// The baseline: one good file, so a failure below is attributable to what was added.
	if out, code := countIn(t, dir, "-table"); code != 0 {
		t.Fatalf("count.go failed on a tree with one good file (exit %d):\n%s", code, out)
	}

	t.Run("unparsable file", func(t *testing.T) {
		const broken = "internal/probe/broken.go"
		writeFile(t, filepath.Join(dir, broken), "package probe\n\nfunc broken( {\n")
		t.Cleanup(func() { _ = os.Remove(filepath.Join(dir, broken)) })

		out, code := countIn(t, dir, "-table")
		if code == 0 {
			t.Fatalf("count.go reported a tree containing a file it could not parse, and exited "+
				"0. Every figure it printed would describe fewer functions than the tree has:\n%s", out)
		}
		// The message has to name the file, or a reader of a failed gate cannot tell which of
		// hundreds it was.
		if !strings.Contains(out, "broken.go") {
			t.Errorf("the refusal does not name the file at fault:\n%s", out)
		}
	})

	t.Run("unreadable file", func(t *testing.T) {
		bad := filepath.Join(dir, "internal", "probe", "denied.go")
		writeFile(t, bad, "package probe\n\nfunc Denied() {}\n")
		if err := os.Chmod(bad, 0o000); err != nil {
			t.Skipf("cannot make a file unreadable here: %v", err)
		}
		t.Cleanup(func() { _ = os.Chmod(bad, 0o644); _ = os.Remove(bad) })

		// Running as root reads a 0000 file anyway, which is common in a container. Detect that
		// rather than asserting a failure the environment cannot produce.
		if _, err := os.ReadFile(bad); err == nil {
			t.Skip("this user can read a 0000 file, so the unreadable arm cannot be reached here")
		}

		out, code := countIn(t, dir, "-table")
		if code == 0 {
			t.Fatalf("count.go skipped a file it could not read and still reported:\n%s", out)
		}
		if !strings.Contains(out, "denied.go") {
			t.Errorf("the refusal does not name the file at fault:\n%s", out)
		}
	})

	t.Run("unknown flag", func(t *testing.T) {
		out, code := countIn(t, dir, "-tabel")
		if code == 0 {
			t.Fatalf("an unrecognised flag printed the default report and exited 0; a typo then "+
				"reads as 'the table did not change':\n%s", out)
		}
		if !strings.Contains(out, "-tabel") {
			t.Errorf("the refusal does not quote the flag it did not understand:\n%s", out)
		}
		if !strings.Contains(out, "-table") {
			t.Errorf("the refusal does not say which flags exist, which is what makes a typo "+
				"fixable:\n%s", out)
		}
	})
}

// countIn runs count.go inside dir and returns its combined output and exit code.
func countIn(t *testing.T, dir string, args ...string) (string, int) {
	t.Helper()
	cmd := exec.Command("go", append([]string{"run", "./scripts/count.go"}, args...)...)
	cmd.Dir = dir
	// No module downloads: the copy has go.mod but no dependencies, and an inherited proxy
	// setting would only slow a failure down.
	cmd.Env = append(os.Environ(), "GOFLAGS=-mod=mod", "GOPROXY=off")
	out, err := cmd.CombinedOutput()
	if err == nil {
		return string(out), 0
	}
	var exit *exec.ExitError
	if !asExitError(err, &exit) {
		t.Fatalf("count.go failed for a reason other than its exit code: %v\n%s", err, out)
	}
	return string(out), exit.ExitCode()
}

func copyFile(t *testing.T, from, to string) {
	t.Helper()
	raw, err := os.ReadFile(from)
	if err != nil {
		t.Fatalf("read %s: %v", from, err)
	}
	if err := os.WriteFile(to, raw, 0o644); err != nil {
		t.Fatalf("write %s: %v", to, err)
	}
}

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}
