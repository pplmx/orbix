package arch

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// TestScriptsParse holds every Python script in scripts/ to a syntax check.
//
// None of the gates look at Python. `just check` is vet, test, lint and gofmt over Go only;
// `just hooks` covers YAML, TOML, JSON and whitespace. Several of the cross-checks the audit
// records exist to catch silent drift -- xcheck-quant, jinja-diff and the rest -- are Python
// scripts in this directory, and a syntax error in one of them shows up only when someone runs
// that recipe, which is exactly the class of failure this repository keeps a list of.
//
// The check is py_compile, not execution: these scripts need a model file, or a network, or both,
// and running them here would make the gate depend on things it should not. Parsing is the part
// that can be checked without any of that.
func TestScriptsParse(t *testing.T) {
	python := pythonInterpreter()
	if python == "" {
		// The scripts are run through `uv run`, which installs its own interpreter. A checkout
		// without a bare python3 still has a way to run them, so this is not a broken environment
		// -- only one where the cheap check is unavailable. Skipping reports that honestly;
		// failing would tell a contributor their tree is broken when it is not.
		t.Skip("no python3 on PATH; the scripts run under `uv run`, which is not a syntax checker")
	}

	root := repoRoot(t)
	files, err := filepath.Glob(filepath.Join(root, "scripts", "*.py"))
	if err != nil {
		t.Fatalf("globbing scripts: %v", err)
	}
	if len(files) < 5 {
		t.Fatalf("found %d Python scripts in scripts/, too few to be the real set; either the "+
			"directory moved or the cross-checks were deleted", len(files))
	}

	for _, f := range files {
		name := filepath.Base(f)
		// -m py_compile writes a __pycache__ next to the file; PYTHONDONTWRITEBYTECODE does not
		// stop that for the compile module, so the directory is removed below.
		out, err := exec.Command(python, "-m", "py_compile", f).CombinedOutput()
		if err != nil {
			t.Errorf("%s does not parse: %v\n%s", name, err, out)
		}
	}
	// Leaving __pycache__ behind would make the tree dirty after a test run, which is the kind of
	// thing that gets a gate disabled.
	_ = os.RemoveAll(filepath.Join(root, "scripts", "__pycache__"))
}

// pythonInterpreter returns a python3 to run, or "" when none is available.
func pythonInterpreter() string {
	for _, name := range []string{"python3", "python"} {
		if p, err := exec.LookPath(name); err == nil {
			out, err := exec.Command(p, "--version").Output()
			if err == nil && strings.HasPrefix(string(out), "Python 3") {
				return p
			}
		}
	}
	return ""
}
