package arch

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// TestRumdlExclusionsAreFilesThatNeedExcluding holds .rumdl.toml's exclude list to two things per
// entry: the file must be one this repository would otherwise lint, and excluding it must still be
// necessary.
//
// The second half is the one that mattered. AGENTS.md was on the list with a measured reason --
// "11 MD013 issues that `rumdl fmt` would leave behind, so running it would half-format the file".
// Remeasured on 2026-12-02, `rumdl fmt` takes it to zero issues: the long lines were a symptom of
// the unaligned tables and vanished with them. So the exclusion had been costing the instruction
// file its only Markdown check in order to avoid an edit that works, and nothing was going to
// report that -- an exclusion is invisible precisely because it makes no output.
//
// The check is per entry and needs no list of known files: for each excluded path that exists, it
// runs rumdl on that file with --no-exclude and requires the count to be non-zero. An entry whose
// file is already clean is an entry doing nothing. CLAUDE.md is absent from the tree by design, so
// the absent case is accepted and says why.
func TestRumdlExclusionsAreFilesThatNeedExcluding(t *testing.T) {
	root := repoRoot(t)
	cfg, err := os.ReadFile(filepath.Join(root, ".rumdl.toml"))
	if err != nil {
		t.Fatalf("reading .rumdl.toml: %v", err)
	}
	entries := rumdlExcludes(string(cfg))
	if len(entries) == 0 {
		t.Fatal("read no exclude entries from .rumdl.toml; if the list was removed entirely that " +
			"is fine, but this test has to be deleted with it rather than left reading nothing")
	}

	for _, name := range entries {
		path := filepath.Join(root, name)
		if _, err := os.Stat(path); err != nil {
			// A path that is not in the tree cannot be linted, which is the point for CLAUDE.md:
			// the entry exists for contributors who symlink their own agent instructions in.
			t.Logf("%s is not in the tree and stays excluded for a contributor who adds it", name)
			continue
		}
		out, code := runRumdl(t, root, "--no-exclude", name)
		if code == 0 && strings.Contains(out, "No issues found") {
			t.Errorf("%s is excluded from `just docs` and is already clean when it is included. "+
				"An exclusion whose file needs no exclusion costs that file its place in the gate "+
				"for nothing; remove the entry", name)
		}
	}
}

// rumdlExcludes reads the paths from the `exclude = [ ... ]` array in .rumdl.toml.
//
// A shallow read rather than a TOML parse: the array holds bare quoted strings under a key whose
// name this test controls, and the failure it looks for is an entry that should not be there.
func rumdlExcludes(cfg string) []string {
	at := strings.Index(cfg, "exclude = [")
	if at < 0 {
		return nil
	}
	body := cfg[at:]
	if end := strings.Index(body, "]"); end >= 0 {
		body = body[:end]
	}
	var out []string
	for _, line := range strings.Split(body, "\n")[1:] {
		line = strings.TrimSpace(line)
		line = strings.TrimSuffix(strings.TrimSuffix(line, ","), ",")
		if strings.HasPrefix(line, `"`) && strings.HasSuffix(line, `"`) {
			out = append(out, strings.Trim(line, `"`))
		}
	}
	return out
}

// runRumdl runs rumdl through uv, the way the `docs` recipe does, and returns its combined output
// and exit code.
//
// Through uv rather than a rumdl on PATH, because that is what the recipe runs: a test that used a
// different binary could agree with itself while the gate disagreed.
func runRumdl(t *testing.T, dir string, args ...string) (string, int) {
	t.Helper()
	cmd := exec.Command("uv", append([]string{"run", "--with", "rumdl", "rumdl", "check"}, args...)...)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	if err == nil {
		return string(out), 0
	}
	var exit *exec.ExitError
	if !asExitError(err, &exit) {
		t.Fatalf("rumdl failed for a reason other than its exit code: %v\n%s", err, out)
	}
	return string(out), exit.ExitCode()
}
