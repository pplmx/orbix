package arch

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestCIInvokesOnlyRecipesThatExist checks every `just <recipe>` in the workflows against the
// justfile.
//
// The job-count guard in recipes_test.go reads ci.yml too, but it counts top-level job keys -- it
// never looks at what a job runs. So a renamed or misspelled recipe leaves the workflow calling
// something the justfile does not define, and CI fails on the runner with "Justfile does not
// contain recipe". Measured 2026-11-29: changing the two `just skips` calls in ci.yml to
// `just skips-typo` left `go test ./...` green.
//
// This is the same shape as the Go-version guard next door: a fact written in a file that is not
// compiled against the code, where the local suite is the only thing that could notice and was
// not looking.
//
// Arguments are deliberately not checked here. The existing TestDocumentedRecipeArgumentsMatchTheRecipe
// covers the documents' rendering of arguments; what a workflow passes is inspected by no test, and
// pinning it would mean teaching this file just's variable-assignment syntax for little gain --
// `just RANGE="origin/${{ github.base_ref }}..HEAD" commits` contains a GitHub expression that is
// not valid to just until the workflow substitutes it.
func TestCIInvokesOnlyRecipesThatExist(t *testing.T) {
	root := repoRoot(t)
	known := justRecipeNames(t, root)
	if len(known) < 20 {
		t.Fatalf("parsed %d recipes from just --list, too few to be the real file", len(known))
	}

	workflows, err := filepath.Glob(filepath.Join(root, ".github", "workflows", "*.yml"))
	if err != nil {
		t.Fatalf("globbing workflows: %v", err)
	}
	if len(workflows) < 2 {
		t.Fatalf("found %d workflow(s); this test expects at least ci.yml and release.yml",
			len(workflows))
	}

	for _, path := range workflows {
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read %s: %v", filepath.Base(path), err)
		}
		name := filepath.Base(path)
		calls := 0
		// Only `run:` lines are scanned. The prose in these files says things like "just is the
		// entry point" and "not just inspected", and a scan of the whole file read all three as
		// recipe names -- measured while writing this.
		for _, m := range ciJustCall.FindAllStringSubmatch(runLines(string(raw)), -1) {
			recipe := m[1]
			calls++
			if !slices.Contains(known, recipe) {
				t.Errorf("%s calls `just %s`, which the justfile does not define; the job would "+
					"fail on the runner with \"Justfile does not contain recipe\" and nothing "+
					"here notices", name, recipe)
			}
		}
		if calls == 0 {
			t.Errorf("%s invokes no recipe this test can read; if the calls moved to another "+
				"form, add it here rather than letting the file go unchecked", name)
		}
	}
}

// justRecipeNames returns the recipe names `just --list` reports.
//
// The command is run rather than the justfile parsed: recipe names are whatever just says they
// are, including a name whose body uses syntax a hand-written parser would trip on, and this test
// is about what a caller can invoke.
func justRecipeNames(t *testing.T, root string) []string {
	t.Helper()
	cmd := exec.Command("just", "--list")
	cmd.Dir = root
	out, err := cmd.Output()
	if err != nil {
		// A failure rather than a skip, for the reason recipes_test.go records: a skipped guard
		// on a machine without just reports green while checking nothing.
		t.Fatalf("just --list: %v", err)
	}
	var names []string
	for _, line := range strings.Split(string(out), "\n") {
		if !strings.HasPrefix(line, "    ") {
			continue
		}
		fields := strings.Fields(strings.TrimSpace(line))
		if len(fields) == 0 {
			continue
		}
		name := fields[0]
		if strings.HasPrefix(name, "#") || strings.ContainsAny(name, "=") {
			continue
		}
		names = append(names, name)
	}
	if len(names) == 0 {
		t.Fatal("`just --list` printed no recipes this test can read; its output format changed")
	}
	return names
}

// runLines returns the workflow lines that actually execute something.
//
// A `run:` key may be followed by the command on the same line, or by a block scalar whose body
// is indented below it. Both forms are collected, and comments are dropped: the three false
// positives this test was written against were all prose.
func runLines(workflow string) string {
	var out []string
	lines := strings.Split(workflow, "\n")
	inBlock := false
	blockIndent := 0
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "#") {
			continue
		}
		if idx := strings.Index(line, "run:"); idx >= 0 {
			command := strings.TrimSpace(line[idx+len("run:"):])
			// `run: |` and `run: >` open a block; the commands are the lines below.
			if command == "|" || command == ">" || command == "" {
				inBlock = true
				blockIndent = len(line) - len(strings.TrimLeft(line, " "))
				continue
			}
			out = append(out, command)
			inBlock = false
			continue
		}
		if inBlock {
			indent := len(line) - len(strings.TrimLeft(line, " "))
			if trimmed == "" {
				continue
			}
			if indent <= blockIndent {
				inBlock = false
				continue
			}
			out = append(out, trimmed)
		}
	}
	return strings.Join(out, "\n")
}

// ciJustCall matches `just <recipe>` where the recipe is the first bare word after `just`.
//
// `just NAME=value recipe` is just's variable form, and the value may itself contain spaces and
// quotes: `just RANGE="origin/${{ github.base_ref }}..HEAD" commits`. A pattern of `[A-Z_]+=\S+`
// stops at the first space inside those quotes and then reads `github` as the recipe name -- which
// is what this test reported before the quote handling was added. The assignment is therefore
// matched as a complete shell word: a bare or quoted value, with no unquoted space in it.
//
// Flags are excluded by requiring a letter to start the name: Go's regexp has no lookahead, but
// `-` simply cannot match `[a-z]`, so `just --list` yields nothing.
var ciJustCall = regexp.MustCompile(
	`\bjust (?:[A-Z_]+=(?:"[^"]*"|'[^']*'|\S+) )*([a-z][a-z-]*)`)

// TestCIOnlyCallsRecipesThatExist checks that every `just <recipe>` in the workflows names a real
// recipe.
//
// AGENTS.md states the arrangement: CI's Go jobs call just recipes rather than writing their own
// go build commands, with three named exceptions (docs uses the rumdl action, test-darwin runs go
// test directly, docker writes its own build). A typo in a job's `just` line would fail on a
// runner rather than here, which is the failure mode the two-gate split exists to avoid.
//
// Only command positions are read. The workflows use the word "just" in prose too -- "just is the
// entry point for every command" -- and matching every occurrence found that one as a recipe
// named "is". A `just` call in a run block or a step name is what this looks for.
func TestCIOnlyCallsRecipesThatExist(t *testing.T) {
	root := repoRoot(t)
	out, err := exec.Command("just", "--summary").Output()
	if err != nil {
		t.Fatalf("just --summary: %v", err)
	}
	recipes := map[string]bool{}
	for _, r := range strings.Fields(string(out)) {
		recipes[r] = true
	}
	if len(recipes) < 20 {
		t.Fatalf("just --summary reported %d recipes, too few to be the real justfile", len(recipes))
	}

	for _, name := range []string{"ci.yml", "release.yml"} {
		raw, err := os.ReadFile(filepath.Join(root, ".github", "workflows", name))
		if err != nil {
			t.Fatalf("reading %s: %v", name, err)
		}
		seen := 0
		for _, m := range workflowRecipeCall.FindAllStringSubmatch(string(raw), -1) {
			seen++
			if !recipes[m[1]] {
				t.Errorf("%s calls `just %s`, which is not a recipe; the job would fail on a "+
					"runner rather than here", name, m[1])
			}
		}
		if seen < 5 {
			t.Fatalf("%s has %d recipe calls, too few to be the real workflow; the pattern may be "+
				"looking at comment lines only", name, seen)
		}
	}
}

// workflowRecipeCall matches a `just <recipe>` that is being run: at the start of a run line, in a
// `- name:` step label, or after a shell operator. A mention in prose is not followed by a flag or
// by end of line in the same way, so the trailing boundary does the work -- "just is the entry"
// is followed by more words before any punctuation a recipe name allows.
var workflowRecipeCall = regexp.MustCompile(
	`(?m)(?:^\s*(?:-\s*name:\s*(?:just\s+)?|run:\s*|-?\s*run:\s*)?)(?:[A-Z_]+=\S+\s+)*just\s+([a-z][a-z0-9-]*)(?:\s|$)`)
