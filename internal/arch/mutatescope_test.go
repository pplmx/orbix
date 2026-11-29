package arch

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// TestMutateRecipeScopeReachesTheTestRun holds `just mutate` to the one thing its verdict depends
// on: which tests actually ran against the flip.
//
// The recipe ran `go test ./<pkg>` and called that "no test notices this flip". For a package other
// packages build on that is false, and not as an edge case: internal/gguftest builds the GGUF files
// llama, engine and server test against, and almost nothing in gguftest's own tests reads the
// weights it writes. Measured 2026-11-29 -- flipping `return true` in `isNorm`, which decides
// whether a tensor gets ones or pseudo-random values, left `go test ./internal/gguftest` green
// while `go test ./...` failed in internal/llama and internal/server. Both of that function's sites
// read as survivors under the narrow scope, and a reader would have recorded them as a gap.
//
// So the recipe gained SCOPE. This test pins the three properties that make it real: the value has
// to reach the `go test` line, it has to be interpolated by just rather than read from the
// environment, and an unknown value has to fail instead of silently falling back to the default.
//
// The environment half is not hypothetical. SCOPE was first written as `env("SCOPE", "pkg")` and
// read as `${SCOPE:-pkg}` inside the script. That assignment is a justfile variable, and a recipe's
// script does not inherit it as an exported shell variable, so `just SCOPE=all mutate ...` arrived
// at that line empty and ran the narrow scope while the caller believed otherwise -- the exact
// failure mode this recipe exists to detect, reproduced inside the recipe itself.
func TestMutateRecipeScopeReachesTheTestRun(t *testing.T) {
	root := repoRoot(t)
	body := mutateRecipeBody(t, root)

	// Interpolated, not read from the shell. `{{SCOPE}}` is substituted by just before bash parses
	// the line; `$SCOPE` would be empty.
	if !strings.Contains(body, `scope="{{SCOPE}}"`) {
		t.Errorf("the mutate recipe no longer reads its scope as `scope=\"{{SCOPE}}\"`; a " +
			"`${SCOPE:-pkg}` here is empty at recipe time, because just does not export a " +
			"justfile variable into the script's environment")
	}
	if strings.Contains(body, "${SCOPE") || strings.Contains(body, "$SCOPE") {
		t.Errorf("the mutate recipe reads SCOPE from the environment; just substitutes " +
			"`{{SCOPE}}` into the text before bash sees it, and the env() assignment in the " +
			"justfile is not exported to the script")
	}

	// The variable has to be declared, or just refuses the command-line override outright:
	// "variable `SCOPE` overridden on the command line but not present in justfile".
	raw, err := os.ReadFile(filepath.Join(root, "justfile"))
	if err != nil {
		t.Fatalf("read justfile: %v", err)
	}
	if !strings.Contains(string(raw), `SCOPE := env("SCOPE",`) {
		t.Errorf("the justfile does not declare SCOPE with env(); just rejects `SCOPE=all just " +
			"mutate ...` when the variable is absent from the file")
	}

	// The scope has to select the tests, not just be parsed. Both branches are checked by name so
	// that renaming one without the other fails here rather than at the next probe.
	if !strings.Contains(body, `all) test_args="./..."; build_args="./..."`) {
		t.Errorf("the mutate recipe has no `all` branch pointing both the build and the test run " +
			"at ./...; the whole point of the wider scope is that other packages' tests run")
	}
	if !strings.Contains(body, `pkg) test_args="./$test_pkg"; build_args="./$test_pkg"`) {
		t.Errorf("the mutate recipe has no `pkg` branch; the narrow run is what the default " +
			"scope does, and it has to stay available for a quick pass")
	}
	if !strings.Contains(body, `go test "$test_args"`) {
		t.Errorf("the mutate recipe does not pass $test_args to `go test`; the scope was " +
			"computed and then not used, which reads exactly like the narrower run")
	}
	if !strings.Contains(body, `go build "$build_args"`) {
		t.Errorf("the mutate recipe does not pass $build_args to `go build`; a build that does " +
			"not cover the packages whose tests will run reports 'build failed after the flip' " +
			"for a flip the wider test run would have compiled")
	}

	// An unknown value has to stop the run. Falling through to the default would make a typo look
	// like a successful narrow scan.
	if !strings.Contains(body, `unknown SCOPE`) || !strings.Contains(body, "exit 2") {
		t.Errorf("the mutate recipe accepts any SCOPE value; an unknown one has to exit non-zero " +
			"so a typo cannot pass for the default")
	}
	if !strings.Contains(body, `*) printf`) {
		t.Errorf("the mutate recipe has no catch-all case for an unknown SCOPE; a value that " +
			"matches neither branch leaves the variables unset")
	}
}

// TestMutateRecipeRejectsAnUnknownScope runs the recipe with a bad scope and checks the exit code.
//
// Static text can be present and still not fire -- the case arm could be unreachable, or the
// variable could be set after the check -- so the refusal is measured rather than read. The file
// it is pointed at has boolean returns but never gets as far as flipping one: the scope check runs
// first, and that is the ordering this test is also asserting.
func TestMutateRecipeRejectsAnUnknownScope(t *testing.T) {
	root := repoRoot(t)
	cmd := exec.Command("just", "mutate", "internal/kernel/pool.go", "internal/kernel")
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "SCOPE=not-a-scope")
	out, err := cmd.CombinedOutput()
	if err == nil {
		t.Fatalf("`just mutate` with SCOPE=not-a-scope succeeded; it must refuse an unknown "+
			"scope rather than run the default one. Output:\n%s", out)
	}
	var exit *exec.ExitError
	if ok := asExitError(err, &exit); !ok {
		t.Fatalf("running the recipe failed for a reason other than its exit code: %v", err)
	}
	if code := exit.ExitCode(); code != 2 {
		t.Errorf("an unknown SCOPE exited %d, want 2; the message reads\n%s", code, out)
	}
	if !strings.Contains(string(out), "unknown SCOPE") {
		t.Errorf("the refusal does not say which value it rejected:\n%s", out)
	}
}

// mutateRecipeBody returns the lines of the mutate recipe, indented body only.
func mutateRecipeBody(t *testing.T, root string) string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(root, "justfile"))
	if err != nil {
		t.Fatalf("read justfile: %v", err)
	}
	var body []string
	inRecipe := false
	for _, line := range strings.Split(string(raw), "\n") {
		if strings.HasPrefix(line, "mutate ") && strings.HasSuffix(line, ":") {
			inRecipe = true
			continue
		}
		if !inRecipe {
			continue
		}
		if !strings.HasPrefix(line, "    ") {
			if strings.TrimSpace(line) != "" {
				break
			}
			continue
		}
		body = append(body, line)
	}
	if len(body) < 10 {
		t.Fatalf("read %d lines for the mutate recipe; the justfile's shape changed", len(body))
	}
	return strings.Join(body, "\n")
}

// asExitError is errors.As specialised to *exec.ExitError, kept here so the test above reads as one
// fact rather than an import block.
func asExitError(err error, target **exec.ExitError) bool {
	e, ok := err.(*exec.ExitError)
	if ok {
		*target = e
	}
	return ok
}
