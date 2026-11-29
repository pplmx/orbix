package quant

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// TestSkipsRecipeScansEveryGateVariable holds `just skips` to the module's own gate list.
//
// The recipe counts checkpoints by testing fourteen named variables for non-emptiness and printing
// `gates set: N of 14`. Both the names and the 14 are written out in the justfile. docs/models.md's
// ladder table reads that printed figure, and TestModelsDocStatesTheSameGateCount only checks that
// models.md's quotation of the sentence agrees with the module -- it never looks at the justfile, so
// the recipe can print a number that nothing recomputes.
//
// Measured 2026-11-29, both halves:
//
//   - Changing the recipe's `of 14` to `of 99` left the whole suite green.
//   - Dropping CODER_MODEL from the recipe's scan list left the suite green, and with
//     CODER_MODEL=/tmp/x.gguf set the recipe printed `gates set: 0 of 14` where the correct answer
//     is `1 of 14`. That is the silent undercount: a machine with a code checkpoint reports one
//     fewer gate than it has, and the skip total beside it then reads as a different machine.
//
// The cost of a miss is not a wrong number in a document. It is that a reader comparing their
// `skipped: M` against the ladder rows in docs/models.md picks the wrong row, which is exactly what
// the ladder exists to prevent.
func TestSkipsRecipeScansEveryGateVariable(t *testing.T) {
	root := filepath.Join("..", "..")
	raw, err := os.ReadFile(filepath.Join(root, "justfile"))
	if err != nil {
		t.Fatalf("read justfile: %v", err)
	}
	body := skipsRecipeBody(t, string(raw))

	// The names the recipe tests. Only the `for v in ...; do` list counts: a pattern over the
	// whole recipe body also picks up words from the printf format and from the grep that counts
	// SKIP lines, and EXIT and SKIP then read as gate variables the module is missing.
	scanned := map[string]bool{}
	list, ok := skipsScanList(body)
	if !ok {
		t.Fatalf("the skips recipe has no `for v in ...; do` list; this test reads the gate " +
			"names from it")
	}
	for _, name := range list {
		scanned[name] = true
	}
	if len(scanned) == 0 {
		t.Fatal("parsed no variable names from the skips recipe's scan loop; the loop moved or " +
			"its shape changed")
	}

	// The names the module's tests actually read. This is the same source the gate-count guards
	// use, so the two cannot drift apart in different directions.
	want := modelGateEnvVars(t)

	var missing, extra []string
	for name := range want {
		if !scanned[name] {
			missing = append(missing, name)
		}
	}
	for name := range scanned {
		if !want[name] {
			extra = append(extra, name)
		}
	}
	slices.Sort(missing)
	slices.Sort(extra)
	if len(missing) > 0 {
		t.Errorf("`just skips` does not count %s; a machine with that checkpoint set reports one "+
			"fewer gate than it has, and the skip total beside it belongs to a different row of "+
			"docs/models.md's ladder", strings.Join(missing, ", "))
	}
	if len(extra) > 0 {
		t.Errorf("`just skips` counts %s, which no test reads; it would report a gate that "+
			"cannot change the skip count", strings.Join(extra, ", "))
	}

	// The denominator in the printed sentence. It is a second hardcoded copy of the count and
	// drifts on its own, which is why the injection above changed only this figure.
	total := skipsGateTotal.FindStringSubmatch(body)
	if total == nil {
		t.Fatal("the skips recipe no longer prints `gates set:` followed by `of <n>`; restore " +
			"that shape or update this pattern")
	}
	got, err := strconv.Atoi(total[1])
	if err != nil {
		t.Fatalf("the recipe's gate total %q is not a number: %v", total[1], err)
	}
	if got != len(want) {
		t.Errorf("the recipe prints \"of %d\" while the module reads %d gate variables; docs/models.md "+
			"quotes that sentence, so the two have to agree", got, len(want))
	}
	// And the list and the denominator have to describe one scan. A recipe that counts three
	// names but claims room for fourteen cannot reach its own ceiling.
	if len(scanned) != len(want) {
		t.Errorf("the recipe scans %d variables and the module reads %d; one list has to go",
			len(scanned), len(want))
	}
}

// skipsRecipeBody returns the lines of the `skips` recipe.
func skipsRecipeBody(t *testing.T, justfile string) string {
	t.Helper()
	var body []string
	inRecipe := false
	for _, line := range strings.Split(justfile, "\n") {
		if line == "skips:" {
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
	if len(body) < 8 {
		t.Fatalf("read %d lines for the skips recipe; the justfile's shape changed", len(body))
	}
	return strings.Join(body, "\n")
}

// skipsScanList returns the words between `for v in` and `; do` in the recipe.
//
// Everything in that span is a variable name by construction, backslash continuations included,
// so no shape has to be guessed. Reading the whole body instead would need a pattern that
// distinguishes gate names from the words in the printf's own sentence.
func skipsScanList(body string) ([]string, bool) {
	start := strings.Index(body, "for v in")
	if start < 0 {
		return nil, false
	}
	rest := body[start+len("for v in"):]
	end := strings.Index(rest, "; do")
	if end < 0 {
		return nil, false
	}
	out := strings.Fields(strings.ReplaceAll(rest[:end], "\\", " "))
	return out, len(out) > 0
}

// skipsGateTotal captures the denominator the recipe prints.
var skipsGateTotal = regexp.MustCompile(`gates set: %d of (\d+)`)
