package jsongrammar

import (
	"os"
	"testing"

	"github.com/pplmx/orbix/internal/leakcheck"
)

// TestMain makes this package's suite fail on a leaked goroutine.
//
// The profile reports goroutines blocked on a primitive the GC proves unreachable. The
// baseline here is zero -- measured before this was wired in, and again under `just isolate`'s
// -count=2 -- which is what makes a non-zero count this package's own rather than a leftover it
// inherited. See internal/leakcheck for why the count is read with WriteTo.
func TestMain(m *testing.M) {
	os.Exit(leakcheck.Run(m))
}
