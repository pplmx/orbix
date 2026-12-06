package quant

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// TestModelsDocStatesTheNoGateSkipCount holds the "none" row of docs/models.md's gate-set table to
// what a real run reports.
//
// That row said 26 from 2026-11-28 until 2026-12-03, and a run then skipped 27. Nothing reported
// it: TestModelsDocSkipTableRowsAreConsistent checks the rows against each other -- no gates skips
// more than six do, all fourteen skips nothing -- and 27 satisfies that just as 99 did, which the
// document itself records as evidence that the figure was free. It was free because a number that
// can only be produced by executing the suite cannot be recomputed inside it without recursing.
//
// This test recurses anyway, deliberately and once. It runs `go test -v ./...` in a child process
// with the fourteen gate variables cleared, counts the top-level SKIP lines, and compares the row.
// Measured 2026-12-03 at 18.6 s on this machine, which is the price of the one figure the document
// gives about a run rather than about the tree.
//
// It is skipped under -short, and that is a real hole rather than a nicety: `just check` runs the
// suite without -short, so the gate sees it, while a `go test -short ./...` -- which is what a
// re-run of a failing package looks like -- does not. The alternative was leaving the row
// unguarded, which is what let it drift by one for five days.
func TestModelsDocStatesTheNoGateSkipCount(t *testing.T) {
	if testing.Short() {
		t.Skip("runs the whole suite in a child process; -short skips it, `just check` does not")
	}
	// The child run this test starts includes this test, so it has to be able to say "I am the
	// child" or the two recurse until the process table gives out. Measured: without this, the
	// first draft hung for thirteen minutes before it was killed rather than failing, because
	// every level started another full suite and none of them finished.
	if os.Getenv(childEnv) != "" {
		t.Skip("this is the recursive child run; the parent is the one that counts")
	}

	skips := runSuiteWithNoGates(t)

	doc, err := os.ReadFile(filepath.Join("..", "..", "docs", "models.md"))
	if err != nil {
		t.Fatalf("reading docs/models.md: %v", err)
	}
	rows := skipTableRows(t, string(doc))
	if len(rows) < 3 {
		t.Fatalf("the gates-set table has %d rows, want at least 3; the parser probably stopped "+
			"matching", len(rows))
	}
	if got := rows[0]; got != skips {
		t.Errorf("docs/models.md's \"none\" row says %d tests skip with no gate set; this run "+
			"skipped %d. The row is a measurement rather than an invariant, so it is the document "+
			"that moves -- run `just skips` and update the table", got, skips)
	}
}

// runSuiteWithNoGates runs the suite in a child process with every checkpoint gate cleared and
// returns the number of top-level skips.
//
// The gates are cleared rather than inherited: a developer with six checkpoints set would otherwise
// compare the row against a run of a different shape and see a failure about the wrong thing. The
// environment is passed explicitly for the same reason -- a gate set in the parent's shell must not
// leak into the measurement.
func runSuiteWithNoGates(t *testing.T) int {
	t.Helper()
	// -skip excludes the one test that edits a document in place: `just check-guard` rewrites
	// docs/engineering-notes.md and restores it through a trap, and running it here while the
	// parent suite is running it too left the file mutated -- measured, the arch suite's
	// check-guard test then failed on a document the child was halfway through editing. That test
	// never skips, so leaving it out does not change the number this measures.
	cmd := exec.Command("go", "test", "./...", "-count=1", "-v",
		"-skip", "^TestCheckGuardRecipeReportsBothVerdicts$")
	cmd.Dir = filepath.Join("..", "..")
	cmd.Env = append(noGateEnv(t, os.Environ()), "GOFLAGS=", childEnv+"=1")
	out, err := cmd.Output()
	if err != nil {
		// The child's failure is reported rather than counted: a suite with a failing test also
		// prints fewer SKIP lines, which would make this guard pass on a broken tree.
		//
		// The failure lines lead. `lastLines` alone showed the tail of the output, which after a
		// failing package is whatever printed last -- usually a fuzz target's PASS -- so the
		// report said the child exited 1 and named nothing. Measured 2026-12-06 on a `-shuffle`
		// run: the message was "exit status 1" followed by forty lines of FuzzPreSplit subtests,
		// and the failing test was nowhere in it.
		t.Fatalf("running the suite with no gates set: %v\n%s", err,
			failureLines(string(out), 40))
	}
	// This test's own child instance skips by design, and counting it would make the row compare
	// against itself plus one. Every other skip is what the row is about -- with one exclusion,
	// below.
	n := 0
	for line := range strings.SplitSeq(string(out), "\n") {
		if !strings.HasPrefix(line, skipPrefix) {
			continue
		}
		// The line is "--- SKIP: TestName (0.00s)", so the name is what precedes the timing.
		// Cutting at the first space rather than trimming the suffix keeps this working for a
		// subtest, whose name contains slashes but still ends at the same separator.
		name, _, _ := strings.Cut(strings.TrimPrefix(line, skipPrefix), " ")
		if strings.Contains(name, "TestModelsDocStatesTheNoGateSkipCount") {
			continue
		}
		if toolDependentSkips[name] {
			continue
		}
		n++
	}
	if n == 0 {
		t.Fatalf("read 0 skip lines from a full run; the pattern stopped matching, or no test " +
			"skipped at all, which would be a bigger change than this guard can interpret")
	}
	return n
}

// toolDependentSkips names the tests that skip when an external tool is missing rather than when a
// checkpoint is.
//
// They have to be left out of the count for the row to mean anything. The row is a fact about the
// tree -- how many tests a missing checkpoint silences -- and these four are facts about the
// machine: TestScriptsParse wants a bare python3, TestDocShellBlocksParse wants bash,
// TestLintConfigExclusionCountIsReproducible wants golangci-lint v2, and none of the three is part
// of what a checkpoint buys.
//
// Measured 2026-12-04, which is what put them here: CI's -race and darwin jobs install no Python,
// so TestScriptsParse skipped there and the suite counted 28 against a row of 27, while a
// developer machine with python3 counted 27 and passed. The two differences are not a drifted
// number; they are the row measuring something it was never supposed to include. Keeping the list
// explicit rather than inferring it from the skip message follows the rule the rest of this file
// already sets -- the gate variables are read from the tests, and a hand-written second copy of a
// fact the tree states immediately is a copy that drifts.
var toolDependentSkips = map[string]bool{
	"TestScriptsParse":                           true,
	"TestDocShellBlocksParse":                    true,
	"TestLintConfigExclusionCountIsReproducible": true,
}

// noGateEnv removes the fourteen checkpoint gates from env.
//
// The list is read from the tests rather than written here: modelGateEnvVars parses the same
// variables out of the tree, and a second hand-written copy would drift the first time a gate is
// added -- silently, because this function's failure mode is measuring a run with one gate still
// set.
func noGateEnv(t *testing.T, env []string) []string {
	t.Helper()
	gates := modelGateEnvVars(t)
	out := make([]string, 0, len(env))
	for _, kv := range env {
		name, _, _ := cutAssign(kv)
		if gates[name] {
			continue
		}
		out = append(out, kv)
	}
	return out
}

// cutAssign splits KEY=VALUE, returning the whole string as the name when there is no equals sign.
func cutAssign(kv string) (name, value string, ok bool) {
	before, after, ok := strings.Cut(kv, "=")
	return before, after, ok
}

// lastLines returns at most the last n lines of s, so a failing child's message stays readable
// without printing a thousand lines of test output.
// failureLines returns the lines that identify what went wrong in a child run, falling back to
// the tail when the output names no failure.
//
// Go's test output puts the useful line at "--- FAIL: TestName" and the reason on the lines under
// it. Everything after the last failing package is other packages reporting PASS, which is why
// the tail alone was uninformative.
func failureLines(s string, n int) string {
	// A failure is its own line followed by indented lines: subtests, the assertion message, and
	// their own output. Everything at column zero after that belongs to another test, so the run
	// of indented lines is where the reason is and where it ends.
	var out []string
	inFailure := false
	for line := range strings.SplitSeq(s, "\n") {
		switch {
		case strings.HasPrefix(line, "--- FAIL"), strings.HasPrefix(line, "panic:"):
			inFailure = true
		case inFailure && line != "" && !strings.HasPrefix(line, " ") && !strings.HasPrefix(line, "\t"):
			inFailure = false
		}
		if !inFailure {
			continue
		}
		out = append(out, line)
		if len(out) >= n {
			return strings.Join(out, "\n")
		}
	}
	if len(out) == 0 {
		return "the child exited non-zero but printed no FAIL line; tail follows:\n" + lastLines(s, n)
	}
	return strings.Join(out, "\n")
}

func lastLines(s string, n int) string {
	lines := strings.Split(strings.TrimRight(s, "\n"), "\n")
	if len(lines) <= n {
		return s
	}
	return "...\n" + strings.Join(lines[len(lines)-n:], "\n")
}

// childEnv marks the recursive run this test starts, so that run skips the guard instead of
// starting another one.
const childEnv = "ORBIX_SKIPCOUNT_CHILD"

// skipPrefix is how `go test -v` reports a top-level test that declined to run. The pass and fail
// lines use the same shape, which is why this is a prefix rather than a substring search.
const skipPrefix = "--- SKIP: "
