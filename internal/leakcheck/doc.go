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
// Three details decide whether the check is honest, and each was found the hard way in
// internal/engine, whose suite reported five leaked goroutines that came from three of its
// own tests:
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
//   - The count is only meaningful when the baseline is zero. A test that returns with work
//     still in flight leaves a real leak behind, and this check reports it -- correctly, but
//     naming the previous test's leftover rather than the one just added. Run the suite once
//     on a clean tree before wiring this in; every package that uses it was measured at zero
//     first.
//
// Run leaves a failing run's exit code alone. A suite that already failed is reported for its
// own reason, and a leak report on top would bury the first failure.
//
// This is not a test file, so any package's tests can import it. The alternative -- the same
// TestMain copied into each package -- would put the three gotchas above in every copy, and a
// copy that misses one reports a leaking package as clean.
package leakcheck
