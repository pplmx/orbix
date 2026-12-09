// Package leakcheck turns the goroutineleak profile into a per-package assertion.
//
// Go 1.27 promoted `goroutineleak` out of GOEXPERIMENT. The profile reports goroutines
// blocked on a concurrency primitive the GC can prove is unreachable from any runnable
// goroutine -- ones that will never run again -- which is the shape a leaked drain goroutine
// takes: something is waiting on a channel or a select that has no sender left.
//
// A package wires it up from TestMain, because that is the only hook that runs once after
// every test in the binary:
//
//	func TestMain(m *testing.M) { os.Exit(leakcheck.Run(m)) }
//
// Three details decide whether the check is honest, and each of them was found the hard way
// in internal/engine, whose suite reported five leaked goroutines that turned out to come
// from three of its own tests:
//
//   - Read the profile with WriteTo, never with Count. Count returns the count the last GC
//     stored (runtime/proc.go's goroutineleakcount), so it is stale until the next cycle: in
//     one function Count read 0 where the WriteTo on the next line reported total 1. A probe
//     written against Count reports a leaking package as clean.
//
//   - A missing profile is a failure, not a pass. A toolchain that dropped the profile would
//     otherwise switch the assertion off without saying so; the module requires Go 1.27, so
//     the profile is expected to exist and its absence is news.
//
//   - The count is only meaningful when the baseline is zero. A test that returns with a
//     request still in flight leaves a real leak behind, and this check will report it --
//     correctly, but naming the previous test's leftover rather than the one being added.
//     Run the suite once on a clean tree before wiring this in.
//
// Run does not touch a failing run's exit code. A suite that already failed is reported for
// its own reason, and adding a leak report to it would only bury the first failure.
package leakcheck

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"regexp"
	"runtime/pprof"
	"testing"
)

// profileName is the runtime profile promoted in Go 1.27.
const profileName = "goroutineleak"

// noProfileMessage is what check returns when the profile is absent. It is a named value rather
// than a literal inside the branch so a test can hold it to "a message, not an empty string":
// the branch cannot be reached on a toolchain that has the profile, and returning "" there would
// turn a dropped profile into a silent pass.
const noProfileMessage = "no " + profileName + " profile in this toolchain, so leaks in this " +
	"package went unchecked; go.mod requires Go 1.27, which has it\n"

// totalRE reads the count out of the profile header, which is what debug level 1 writes:
//
//	goroutineleak profile: total 3
var totalRE = regexp.MustCompile(`total (\d+)`)

// Run executes the tests and returns the exit code for the process. It is meant to be the
// body of a package's TestMain.
func Run(m *testing.M) int {
	return verdict(m.Run, os.Stderr)
}

// verdict is Run's decision, with the test run and the report's destination passed in so a test
// can drive both branches.
//
// Two properties are the contract, and each is why this is a function rather than three lines
// inside Run: a failing suite keeps its own exit code, because a leak report printed over a real
// failure buries the first thing that went wrong; and a report turns a passing suite into exit
// code 1, because a diagnostic that only prints is one a busy reader scrolls past.
func verdict(runTests func() int, w io.Writer) int {
	if code := runTests(); code != 0 {
		return code
	}
	if report := check(w); report != "" {
		_, _ = fmt.Fprintf(w, "leakcheck: %s", report)
		return 1
	}
	return 0
}

// check writes the leak report to w and returns it, or returns empty when the profile is
// clean. Split from Run so a test can drive it; see leakcheck_test.go.
func check(w io.Writer) string {
	profile := pprof.Lookup(profileName)
	if profile == nil {
		return noProfileMessage
	}
	var header bytes.Buffer
	if err := profile.WriteTo(&header, 1); err != nil {
		return "read " + profileName + " profile: " + err.Error() + "\n"
	}
	match := totalRE.FindStringSubmatch(header.String())
	if match == nil {
		// The header always carries a total. A header without one means the profile's own
		// format changed, and reading "no number" as "no leaks" is the failure this whole
		// package exists to avoid.
		return "the " + profileName + " profile header has no total: " + header.String()
	}
	if match[1] == "0" {
		return ""
	}
	var stacks bytes.Buffer
	_ = profile.WriteTo(&stacks, 2)
	report := "leaked goroutines after the suite (" + match[1] + "); they are blocked on " +
		"primitives nothing can reach, so they will never run again -- finish or cancel the " +
		"request that owns each one:\n" + stacks.String()
	_, _ = io.WriteString(w, report)
	return report
}
