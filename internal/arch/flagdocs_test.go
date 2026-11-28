package arch

import (
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestConfigurationListsEveryFlag checks docs/configuration.md against the flags the commands
// actually define, in both directions.
//
// The document is the reference a user reads before running anything, so a flag it describes that
// no longer exists is worse than an undocumented one: the reader types it and gets a usage error.
// The reverse matters too -- a flag added for an operational reason and never written down is
// invisible to anyone who did not write it.
//
// `go run` rather than the built binary: a contributor who has not run `just build` should still
// pass this. It costs one compile per command.
func TestConfigurationListsEveryFlag(t *testing.T) {
	root := filepath.Join("..", "..")

	doc, err := os.ReadFile(filepath.Join(root, "docs", "configuration.md"))
	if err != nil {
		t.Fatalf("read configuration.md: %v", err)
	}
	documented := map[string]bool{}
	for _, m := range flagRow.FindAllStringSubmatch(string(doc), -1) {
		documented[strings.TrimPrefix(m[1], "--")] = true
	}
	if len(documented) < 20 {
		t.Fatalf("found %d flags in configuration.md, too few to be checking anything", len(documented))
	}

	// Every command that registers flags. healthcheck was missing from this list, and the count
	// assertion below did not notice, because the four commands it did cover define well over
	// twenty flags between them -- so `healthcheck --quiet` and `--timeout` were documented
	// nowhere and nothing said so. The list is now checked against the CLI's own command list by
	// TestFlagDocCoversEveryCommand below rather than by a threshold.
	var actual []string
	for _, cmd := range guardedFlagCommands {
		// A subcommand is written "model inspect" and split here, so flags one level down are
		// reached -- --json lives on `model inspect`, not on `model`.
		c := exec.Command("go", append([]string{"run", "./cmd/orbix"},
			append(strings.Fields(cmd), "-h")...)...)
		// The test runs in internal/arch; the module path is relative to the repository root.
		c.Dir = root
		help, err := c.CombinedOutput()
		if err != nil {
			// -h exits non-zero on some commands; the usage text is still what we came for.
			if len(help) == 0 {
				t.Fatalf("%s -h produced nothing: %v", cmd, err)
			}
		}
		for _, m := range helpFlag.FindAllStringSubmatch(string(help), -1) {
			actual = append(actual, m[1])
		}
	}
	slices.Sort(actual)
	actual = slices.Compact(actual)
	if len(actual) < 20 {
		t.Fatalf("parsed %d flags from the commands, too few to be checking anything", len(actual))
	}

	for _, f := range actual {
		if !documented[f] {
			t.Errorf("the commands define --%s and docs/configuration.md does not list it", f)
		}
	}
	seen := map[string]bool{}
	for _, f := range actual {
		seen[f] = true
	}
	for f := range documented {
		if !seen[f] {
			t.Errorf("docs/configuration.md lists --%s and no command defines it", f)
		}
	}
}

// flagRow matches a table row whose first cell is a long flag in backticks.
var flagRow = regexp.MustCompile("(?m)^\\|\\s*`(--[a-z-]+)`")

// helpFlag matches a flag name in the standard flag package's usage output, which prints one per
// line as "  -name type".
var helpFlag = regexp.MustCompile(`(?m)^  -([a-z][a-z-]*)[\s\n]`)

// TestCLIDocOnlyCitesFlagsThatExist checks the flag names docs/cli.md mentions against the ones
// the commands register.
//
// TestConfigurationListsEveryFlag covers the other direction for one document: every flag a
// command defines appears in configuration.md, and every flag that document lists is defined. It
// reads no other file. docs/cli.md cites thirteen flags in prose -- "`--blocks`, `--suite`" and so
// on -- and nothing checked those, so renaming a flag would leave the CLI document telling a
// reader to pass an option the command rejects.
//
// Only the names are compared, not the descriptions: what a flag does is prose, and a check that
// graded it would be guessing. What is mechanical is whether the name exists.
//
// This is the same gap TestDocsCiteRealTestNames had for AGENTS.md, found the same way: by asking
// which documents each guard actually reads rather than which claims it sounds like it covers.
func TestCLIDocOnlyCitesFlagsThatExist(t *testing.T) {
	root := filepath.Join("..", "..")

	// The same source of truth the other guard uses: what the commands print.
	// Every command, not just the four that register flags through the flag package. `version`
	// and `model` write their own usage line -- "Usage: orbix version [-json]" -- and the flag
	// package's one-per-line shape does not appear in them, so a list of four missed `--json`
	// entirely. That was found by this test failing on the flag it was written for.
	defined := map[string]bool{}
	for _, cmd := range []string{"run", "chat", "serve", "bench", "version", "model", "healthcheck"} {
		c := exec.Command("go", "run", "./cmd/orbix", cmd, "-h")
		c.Dir = root
		help, err := c.CombinedOutput()
		if err != nil && len(help) == 0 {
			t.Fatalf("%s -h produced nothing: %v", cmd, err)
		}
		for _, m := range helpFlag.FindAllStringSubmatch(string(help), -1) {
			defined[m[1]] = true
		}
		// The bracketed form the hand-written usage lines use. It writes one dash where a table
		// writes two, so the name is normalised the same way both times.
		for _, m := range usageFlag.FindAllStringSubmatch(string(help), -1) {
			defined[strings.TrimLeft(m[1], "-")] = true
		}
	}
	if len(defined) < 20 {
		t.Fatalf("parsed %d flags from the commands, too few to be checking anything", len(defined))
	}

	doc, err := os.ReadFile(filepath.Join(root, "docs", "cli.md"))
	if err != nil {
		t.Fatalf("read cli.md: %v", err)
	}
	// `--name` in backticks is how this document names an option; a bare --name in prose is not
	// matched, so prose about "the --flag convention" cannot fail this.
	cited := map[string]bool{}
	for _, m := range cliDocFlag.FindAllStringSubmatch(string(doc), -1) {
		// The pattern keeps the leading dashes because that is how the document writes it; the
		// set from the help output drops them, which is what the flag package prints.
		cited[strings.TrimPrefix(m[1], "--")] = true
	}
	if len(cited) < 8 {
		t.Fatalf("found %d flags in cli.md, too few to be checking anything -- the citation "+
			"style probably changed", len(cited))
	}

	names := slices.Sorted(maps.Keys(cited))
	for _, f := range names {
		if !defined[f] {
			t.Errorf("docs/cli.md cites --%s, which no command registers", f)
		}
	}
}

// cliDocFlag matches a flag name written in backticks in docs/cli.md.
var cliDocFlag = regexp.MustCompile("`(--[a-z][a-z-]+)`")

// usageFlag matches a flag inside a hand-written usage line, as in "orbix version [-json]".
var usageFlag = regexp.MustCompile(`\[(-{1,2}[a-z][a-z-]*)`)

// TestFlagDocCoversEveryCommand keeps the hardcoded command list above from silently shrinking
// what the flag guard looks at.
//
// The list was {"run", "chat", "serve", "bench"} while the CLI had six commands that take flags,
// so healthcheck's --quiet and --timeout were undocumented and no test could say so: the sum of
// the four covered commands clears the "at least 20 flags" threshold on its own. A threshold
// catches a broken parser; it cannot catch a missing subject.
//
// version and help are exempt -- neither registers a flag. model is checked through its
// subcommand, whose flags the "model inspect" help prints.
func TestFlagDocCoversEveryCommand(t *testing.T) {
	root := filepath.Join("..", "..")
	c := exec.Command("go", "run", "./cmd/orbix", "help")
	c.Dir = root
	out, err := c.CombinedOutput()
	if err != nil {
		t.Fatalf("go run ./cmd/orbix help: %v", err)
	}
	// The banner lists each command as "  <name>   <description>", under a "Commands:" line.
	var commands []string
	inBlock := false
	for _, line := range strings.Split(string(out), "\n") {
		if strings.HasPrefix(line, "Commands:") {
			inBlock = true
			continue
		}
		if !inBlock {
			continue
		}
		f := strings.Fields(line)
		if len(f) == 0 {
			continue
		}
		if f[0] == "orbix" || strings.HasSuffix(f[0], ":") {
			break
		}
		commands = append(commands, f[0])
	}
	if len(commands) < 6 {
		t.Fatalf("found %d commands in `orbix help`, too few to be reading it: %v", len(commands), commands)
	}

	exempt := map[string]bool{"version": true, "help": true, "model": true}
	for _, cmd := range commands {
		if exempt[cmd] {
			continue
		}
		c := exec.Command("go", "run", "./cmd/orbix", cmd, "-h")
		c.Dir = root
		help, _ := c.CombinedOutput()
		if len(helpFlag.FindAllStringSubmatch(string(help), -1)) == 0 {
			continue // no flags: nothing for the flag table to list
		}
		if !slices.Contains(guardedFlagCommands, cmd) {
			t.Errorf("`orbix %s -h` defines flags, but the flag-documentation check's command "+
				"list does not include %q -- its flags are documented nowhere and nothing says so",
				cmd, cmd)
		}
	}
}

// guardedFlagCommands is the list TestConfigurationListsEveryFlag walks; this test exists to keep
// it honest, so it is named once here rather than repeated as a literal in both.
var guardedFlagCommands = []string{"run", "chat", "serve", "bench", "healthcheck", "model inspect"}
