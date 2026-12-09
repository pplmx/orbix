package engine

import (
	"bytes"
	"fmt"
	"os"
	"regexp"
	"runtime/pprof"
	"testing"
)

// TestMain turns the goroutineleak profile into an assertion for this package.
//
// The profile reports goroutines blocked on a concurrency primitive that the GC can prove is
// unreachable from any runnable goroutine -- ones that will never wake up. It is only usable as
// an assertion because the baseline is now zero: three tests used to return with requests still
// in flight, leaving their drain goroutines parked on channels with no producer left, and the
// profile counted those as leaks because they are leaks.
//
// Read the profile with WriteTo, never with Count(). Count returns the value the last GC stored
// (runtime/proc.go's goroutineleakcount), which is stale until the next cycle: in the same
// function Count read 0 where the WriteTo on the next line reported total 1. A probe written
// against Count reports a leaking package as clean.
//
// Debug level 1 is the header line, which is enough for the count. Level 2 adds the stacks and
// is only worth collecting when the check fails.
func TestMain(m *testing.M) {
	code := m.Run()
	if code == 0 {
		if leaks := leakedGoroutines(); leaks != "" {
			fmt.Fprintf(os.Stderr, "engine: %s", leaks)
			code = 1
		}
	}
	os.Exit(code)
}

// leakedGoroutines reports the profile header when the count is non-zero, together with the
// stacks of what leaked, and returns empty when nothing did.
//
// A skip is not a pass: when the profile is missing, this says so rather than returning clean,
// because a Go version that dropped the profile would otherwise turn the assertion off silently.
func leakedGoroutines() string {
	profile := pprof.Lookup("goroutineleak")
	if profile == nil {
		return "no goroutineleak profile in this toolchain, so the package's leaks went unchecked; " +
			"the profile exists in Go 1.27 and later, which go.mod requires\n"
	}
	var header bytes.Buffer
	if err := profile.WriteTo(&header, 1); err != nil {
		return "goroutineleak profile: WriteTo: " + err.Error() + "\n"
	}
	match := regexp.MustCompile(`total (\d+)`).FindStringSubmatch(header.String())
	if match == nil || match[1] == "0" {
		return ""
	}
	var stacks bytes.Buffer
	_ = profile.WriteTo(&stacks, 2)
	return "leaked goroutines after the suite (" + match[1] + "); they are blocked on " +
		"primitives nothing can reach, so they will never run again -- finish or cancel the " +
		"request that owns each one:\n" + stacks.String()
}
