package leakcheck

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"testing"
	"time"
)

// TestCheckIsCleanOnAQuietPackage pins the baseline: a test binary with nothing blocked reports
// an empty string, which is what makes a non-empty one mean something.
//
// This test only holds because nothing else in this binary leaks. The leak-detection test below
// runs in a subprocess for exactly that reason: a test that parks a goroutine forever to watch
// the report would leave that goroutine behind, and under `just isolate`'s -count=2 or a shuffled
// order it made this assertion fail with the previous run's leak. The failure was correct and the
// test was wrong.
func TestCheckIsCleanOnAQuietPackage(t *testing.T) {
	runtime.GC()
	var sink bytes.Buffer
	if got := check(&sink); got != "" {
		t.Fatalf("check on a quiet binary = %q, want empty", got)
	}
	if sink.Len() != 0 {
		t.Errorf("check wrote %d bytes on a clean run, want none: %q", sink.Len(), sink.String())
	}
}

// TestCheckReportsALeakWithItsStack is the assertion that the detector works, not just that it
// stays quiet.
//
// It runs the check in a child process that deliberately leaks, so this binary's own baseline
// stays at zero. The child is this test binary re-executed with a -test.run that selects
// leakHelper below, which is the usual way to test something whose whole point is to leave state
// behind.
func TestCheckReportsALeakWithItsStack(t *testing.T) {
	if os.Getenv(leakHelperEnv) != "" {
		t.Skipf("%s is set, so this is the child; the parent's job is the one below", leakHelperEnv)
	}

	out, err := runLeakHelper(t)
	// A non-zero exit is the expected outcome; what this test checks is the text. The exit code
	// itself is TestVerdictTurnsAReportIntoAnExitCode's subject.
	var exit *exec.ExitError
	if err != nil && !errors.As(err, &exit) {
		t.Fatalf("the child that leaks failed to start: %v\noutput:\n%s", err, out)
	}
	if !strings.Contains(out, "leaked goroutines after the suite") {
		t.Fatalf("the child leaked a goroutine but check said nothing about it; output:\n%s", out)
	}
	if !strings.Contains(out, "TestLeakHelper") {
		t.Errorf("the report carries no stack naming the leaking function, so a reader has a "+
			"count and nothing to look at; output:\n%s", out)
	}
}

// leakHelperEnv marks the child process, so leakHelper knows to leak rather than assert.
const leakHelperEnv = "LEAKCHECK_TEST_CHILD"

// runLeakHelper re-executes this test binary with only leakHelper selected and returns what it
// wrote to stdout.
//
// The child's exit status is ignored on purpose: check returning a report is what is under test,
// and the child prints it rather than turning it into a failure, because a non-zero exit would be
// indistinguishable from the child crashing before it reached the assertion.
func runLeakHelper(t *testing.T) (string, error) {
	t.Helper()
	cmd := exec.Command(os.Args[0], "-test.run=^TestLeakHelper$", "-test.v=false")
	cmd.Env = append(os.Environ(), leakHelperEnv+"=1")
	out, err := cmd.CombinedOutput()
	return string(out), err
}

// TestLeakHelper parks a goroutine on a channel nothing can send to and prints what check makes
// of it. It is selected by -test.run from runLeakHelper. A normal run skips it, because the
// goroutine it leaves behind is the point and would become this binary's leak.
//
// It is named Test... rather than leakHelper because -test.run matches test functions only: the
// lowercase version produced "no tests to run" and a PASS in the child, which the parent read as
// "check said nothing about a leak".
func TestLeakHelper(t *testing.T) {
	if os.Getenv(leakHelperEnv) == "" {
		t.Skipf("%s is not set, so this is a normal run; runLeakHelper sets it", leakHelperEnv)
	}

	// The leaked goroutine blocks on a channel created in a closure, so the channel stays
	// unreachable from this frame and the GC can prove the goroutine can never wake up.
	func() {
		abandoned := make(chan int)
		go func() { <-abandoned }()
	}()

	// Reading the profile immediately was an intermittent failure: about one run in six came
	// back empty when the whole module's test binaries competed for cores. The goroutine had been
	// started but not yet parked, so the GC classified it as maybe-runnable rather than leaked.
	// A blocked goroutine cannot send a signal, so this polls: each WriteTo spins a
	// leak-detection GC, and the goroutine starts on its own schedule.
	//
	// The child's exit status is what the parent reads, so the poll has to happen before verdict
	// runs, and verdict then re-reads the profile. That second read is not redundant work to
	// avoid: verdict is the code under test in TestVerdictTurnsAReportIntoAnExitCode, and this
	// helper is its subject. The poll only guarantees the goroutine is parked by the time verdict
	// looks, which is what the fixed delay could not do.
	deadline := time.Now().Add(8 * time.Second)
	for time.Now().Before(deadline) {
		var sink strings.Builder
		if check(&sink) != "" {
			break
		}
		runtime.Gosched()
	}
	os.Exit(verdict(func() int { return 0 }, os.Stdout))
}

// TestMissingProfileMessageIsNotSilence covers the branch that decides whether the check can be
// quietly switched off. A toolchain without the profile must say so; returning "" there would
// make an upgrade that dropped the profile look like a package with no leaks.
//
// The branch needs a toolchain without the profile to execute, so what is asserted is the value
// it returns: non-empty, naming the profile. A rewrite that returned "" fails here even though
// the branch never runs.
func TestMissingProfileMessageIsNotSilence(t *testing.T) {
	if noProfileMessage == "" {
		t.Fatal("the no-profile branch returns an empty string, which reads as \"no leaks\"")
	}
	if !strings.Contains(noProfileMessage, profileName) {
		t.Errorf("the no-profile message does not name %s: %q", profileName, noProfileMessage)
	}
}

// TestVerdictKeepsAFailingSuiteSSExitCode covers the branch that decides not to pile on. A suite
// that already failed is reported for its own reason; a leak report on top pushes the real
// failure up the output, which is the opposite of what a diagnostic should do.
func TestVerdictKeepsAFailingSuiteSSExitCode(t *testing.T) {
	var sink bytes.Buffer
	got := verdict(func() int { return 3 }, &sink)
	if got != 3 {
		t.Errorf("verdict over a suite that exited 3 = %d, want 3", got)
	}
	if sink.Len() != 0 {
		t.Errorf("verdict wrote %d bytes over a failing suite, want none: %q", sink.Len(), sink.String())
	}
}

// TestVerdictTurnsAReportIntoAnExitCode is the other half: a clean suite plus a leak report has
// to make the process fail. The report comes from check against this binary, so producing one
// needs a real leak -- TestLeakHelper has one, and running it in this process would make
// TestCheckIsCleanOnAQuietPackage fail on the next pass. The child runs verdict itself instead,
// which is why TestLeakHelper calls verdict rather than check.
func TestVerdictTurnsAReportIntoAnExitCode(t *testing.T) {
	if os.Getenv(leakHelperEnv) != "" {
		t.Skipf("%s is set, so this is the child; the parent asserts below", leakHelperEnv)
	}

	out, err := runLeakHelper(t)
	var exit *exec.ExitError
	if !errors.As(err, &exit) {
		t.Fatalf("the leaking child exited %v, want a non-zero status from verdict; output:\n%s", err, out)
	}
	if code := exit.ExitCode(); code != 1 {
		t.Errorf("the leaking child exited %d, want 1: a report has to change the exit code, not "+
			"just print\noutput:\n%s", code, out)
	}
	if !strings.Contains(out, "leakcheck: leaked goroutines after the suite") {
		t.Errorf("the child's output does not carry the prefixed report; output:\n%s", out)
	}
}
