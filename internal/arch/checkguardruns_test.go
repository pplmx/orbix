package arch

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// TestCheckGuardRecipeReportsBothVerdicts runs `just check-guard` instead of reading it.
//
// The other guard in this file holds the recipe's discovery pattern to the declarations in the
// tree, which is a fact about the text. It cannot see whether the recipe's four exit codes still
// mean what the documents say they mean, and until this test nothing ever ran the recipe: every
// claim about its behaviour was checked by hand, once, in a session nobody can re-run.
//
// Three outcomes are exercised here, and they are the three a caller acts on:
//
//   - RED (exit 0) when the guard really does notice the broken claim.
//   - GREEN (exit 1) when the claim the pattern breaks is not the one that guard reads.
//   - refusal (exit 2) when the pattern matches nothing, so the edit would be a no-op and a green
//     result would be a verdict on an unchanged document.
//
// The pair used is engineering-notes.md's xcheck-quant count and
// TestNotesDocQuantCrossCheckCountMatchesTheCorpus.
// It is a good subject because the sentence and the guard are both small and fast: measured
// 2026-11-29 at 0.38 s for a full RED run, so this can live in the ordinary suite rather than
// behind a gate. A guard with a slow subject would have to be skipped, and a skipped guard is the
// failure mode this file is about.
//
// The second case is the interesting one. Breaking a sentence that the named guard does not read
// reports GREEN -- "has no teeth" -- and that is the correct verdict for that question: the guard
// really cannot see the change. It is also the shape of a false alarm, because the sentence broken
// there is one another guard does read. What the recipe can vouch for is only ever "this named
// guard, against this edit"; the test pins that boundary rather than pretending the recipe detects
// which guard is the right one.
func TestCheckGuardRecipeReportsBothVerdicts(t *testing.T) {
	root := repoRoot(t)
	const (
		doc    = "docs/engineering-notes.md"
		intact = "quant 14 formats/14750 values"
		broken = "quant 14 formats/14751 values"
		guard  = "TestNotesDocQuantCrossCheckCountMatchesTheCorpus"
	)
	// The document is checked after each case rather than trusted to the recipe's trap.
	//
	// Two things had to change for that check to be true rather than merely strict. What it
	// asserts is "this run's break is gone", not "the file is byte-identical to the copy read
	// before the case": the stronger form fails when another run's edit is the file's current
	// content, which belongs to that run and is about to be restored by it. And every read of the
	// document goes through readUnderLock, the same lock the recipe edits under, because a plain
	// read can land inside another run's critical section. Measured 2026-12-06: `just test-race`
	// and `just isolate` started together reported the document "left modified" when it was clean
	// a moment later.
	path := filepath.Join(root, doc)
	if _, err := readUnderLock(path); err != nil {
		t.Fatalf("read %s: %v", doc, err)
	}

	run := func(args ...string) (int, string) {
		t.Helper()
		cmd := exec.Command("just", args...)
		cmd.Dir = root
		out, err := cmd.CombinedOutput()
		code := 0
		if err != nil {
			var exit *exec.ExitError
			if !asExitError(err, &exit) {
				t.Fatalf("just %s failed for a reason other than its exit code: %v",
					strings.Join(args, " "), err)
			}
			code = exit.ExitCode()
		}
		// The break must be undone: args[2] is the PATTERN of `check-guard DOC PATTERN WITH GUARD`,
		// so it is present iff the substitution was rolled back. Checking that the pattern is back
		// rather than that the replacement is gone is the narrower claim and the correct one --
		// the document may legitimately quote a replacement (this file's own notes do), while the
		// absence of the pattern means an edit is still applied.
		//
		// Only codes 0 and 1 substituted anything; 2 is a refusal taken before the edit.
		if code == 0 || code == 1 {
			if after, rerr := readUnderLock(path); rerr == nil &&
				!strings.Contains(string(after), args[2]) {
				t.Fatalf("`just check-guard` left its edit applied: %s no longer contains %q. "+
					"Its trap restores the file, so a surviving edit means the next case runs "+
					"against a broken document", doc, args[2])
			}
		}
		return code, string(out)
	}

	t.Run("RED when the guard notices", func(t *testing.T) {
		code, out := run("check-guard", doc, intact, broken, guard)
		if code != 0 {
			t.Fatalf("breaking a claim this guard reads exited %d, want 0 (RED); output:\n%s",
				code, out)
		}
		if !strings.Contains(out, "RED after breaking it") {
			t.Errorf("exit 0 without the RED line reads as a pass to anyone skimming:\n%s", out)
		}
		if !strings.Contains(out, guard) {
			t.Errorf("the verdict does not name the guard that was run:\n%s", out)
		}
	})

	t.Run("GREEN when the guard does not read that claim", func(t *testing.T) {
		// The rope count is in the same document, and the quant guard does not read it. GREEN
		// here is the recipe telling the truth about a mismatch between the edit and the guard
		// named.
		code, out := run("check-guard", doc, "RoPE 的 8 cases", "RoPE 的 9 cases", guard)
		if code != 1 {
			t.Fatalf("a guard that cannot see the edit exited %d, want 1 (GREEN); output:\n%s",
				code, out)
		}
		if !strings.Contains(out, "GREEN after breaking it") {
			t.Errorf("exit 1 without the GREEN line does not say which way it went:\n%s", out)
		}
	})

	t.Run("refuses a pattern the document does not contain", func(t *testing.T) {
		code, out := run("check-guard", doc, "这段文本在两份文档里都不存在ZYQ", "x", guard)
		if code != 2 {
			t.Fatalf("a pattern that matches nothing exited %d, want 2; a no-op edit that "+
				"still reports a verdict is the failure the refusal exists to prevent. "+
				"Output:\n%s", code, out)
		}
		if !strings.Contains(out, "no-op") && !strings.Contains(out, "changed nothing") {
			t.Errorf("the refusal does not explain that the edit changed nothing:\n%s", out)
		}
	})

	t.Run("refuses a guard no file defines", func(t *testing.T) {
		code, out := run("check-guard", doc, intact, broken, "TestNoSuchGuardNamedZYQ")
		if code != 2 {
			t.Fatalf("a name nothing matches exited %d, want 2; `go test -run` exits 0 on no "+
				"match, so any other verdict describes a test that never ran. Output:\n%s",
				code, out)
		}
		if !strings.Contains(out, "defines") {
			t.Errorf("the refusal does not say the name was not found:\n%s", out)
		}
	})

	// The two below are the directions that used to report the opposite of the truth. Both were
	// measured before being fixed rather than reasoned about: the duplicate one printed GREEN for
	// a guard that cannot see the edit, and the baseline one printed RED -- exit 0, "notices" --
	// for an edit that had nothing to do with the failure.
	t.Run("refuses a pattern that matches more than one copy", func(t *testing.T) {
		// The duplicate is written here rather than taken from the document. A sentence that
		// happens to appear more than once is a property of whatever prose is on the page today,
		// so a subtest leaning on one stops testing the refusal the moment an unrelated paragraph
		// moves. A fixture the test owns cannot drift away from it.
		//
		// The copy is appended to the page the recipe edits, with a marker unique to this subtest
		// so the two hits are unambiguous, and removed on the way out however the subtest ends.
		const marker = "ZYQDUPLICATE"
		original, rerr := readUnderLock(path)
		if rerr != nil {
			t.Fatalf("read %s: %v", doc, rerr)
		}
		restore := func() {
			if werr := os.WriteFile(path, original, 0o644); werr != nil {
				t.Fatalf("restore %s: %v", doc, werr)
			}
		}
		t.Cleanup(restore)
		// Two identical lines, so the pattern matches exactly twice and the recipe has to choose.
		pair := marker + " quant 14 formats/14750 values"
		doubled := string(original) + "\n\n" + pair + "\n" + pair + "\n"
		if werr := os.WriteFile(path, []byte(doubled), 0o644); werr != nil {
			t.Fatalf("write %s: %v", doc, werr)
		}

		code, out := run("check-guard", doc, pair, marker+" quant 14 formats/14751 values", guard)
		if code != 2 {
			t.Fatalf("a pattern matching several copies exited %d, want 2; the edit and the "+
				"guard then look at different copies and the verdict describes neither. "+
				"Output:\n%s", code, out)
		}
		if !strings.Contains(out, "2 places") {
			t.Errorf("the refusal does not say how many copies there are:\n%s", out)
		}
		if !strings.Contains(out, ":") {
			t.Errorf("the refusal does not list the line the copies are on:\n%s", out)
		}
	})
}

// readUnderLock reads a file while holding the same lock `just check-guard` edits it under.
//
// The recipe takes an exclusive flock on the document for the whole edit-test-restore cycle, so a
// read through the same lock sees the document either entirely before a run or entirely after it,
// never half way through another one's break. Without it this test's own verification can observe
// a concurrent run's edit and report it as this run's leftover.
//
// The lock is taken by running `flock` rather than by calling flock(2): Go's standard library
// exposes no flock, syscall.Flock is unix-only, and this repository takes no dependencies -- the
// alternatives were a build-tagged file per platform or a dependency, both far more machinery than
// a test helper is worth. Where the command is absent this reads unlocked, which is exactly what
// the assertion did before the lock existed rather than a new failure mode; the darwin CI job is
// the reason that path has to work.
func readUnderLock(path string) ([]byte, error) {
	if _, err := exec.LookPath("flock"); err != nil {
		return os.ReadFile(path)
	}
	return exec.Command("flock", "-s", path, "cat", path).Output()
}
