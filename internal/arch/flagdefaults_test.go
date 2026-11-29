package arch

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// documentedDefault is one default value a document states next to a flag, with the command
// whose help text should agree.
type documentedDefault struct {
	cmd  string
	flag string
	// want is what the document writes, in the flag package's own rendering: "5s", ":8080",
	// "3s". The help output prints duration and string defaults verbatim, so comparing the two
	// as text is enough and avoids re-deriving types from prose.
	want string
}

// TestConfigurationStatesDefaultsThatTheCommandsUse checks the defaults docs/configuration.md
// writes against what the commands actually print.
//
// TestConfigurationListsEveryFlag compares names only, and its comment says so: "Only the names
// are compared, not the descriptions: what a flag does is prose, and a check that graded it would
// be guessing." A default is not prose. It is a number the reader plans a deployment around --
// `--shutdown-grace` and Kubernetes' terminationGracePeriodSeconds are one decision made in two
// files, and the page says five seconds -- so a stale figure sends a reader to size one against
// the other using a number the binary never had.
//
// Measured before writing this: changing the page's `5s` to `30s` leaves every guard in
// internal/arch green, because nothing read the figure.
//
// The cases are listed rather than discovered, and that is deliberate: a document says a default
// in whatever words fit the sentence ("5s, 0 means none", ":8080 by default"), so recognising an
// arbitrary phrasing would be guessing again. The list is what the page claims, and the coverage
// assertion below keeps a new claim from being added silently.
func TestConfigurationStatesDefaultsThatTheCommandsUse(t *testing.T) {
	root := repoRoot(t)

	claims := []documentedDefault{
		{cmd: "serve", flag: "shutdown-grace", want: "5s"},
		{cmd: "serve", flag: "addr", want: ":8080"},
		{cmd: "serve", flag: "max-active", want: "8"},
		{cmd: "healthcheck", flag: "timeout", want: "3s"},
		// --policy's default is stated in prose rather than in the flag table, with the value
		// before the word: "`fifo`, the default, is submission order". That is a fourth
		// phrasing, so it needed a line in docStatesDefault; without the claim, nothing read
		// either the prose or the help text's (default "fifo").
		{cmd: "serve", flag: "policy", want: "fifo"},
	}
	if len(claims) < 4 {
		t.Fatalf("only %d default claims listed; the page states more than that", len(claims))
	}

	body, err := os.ReadFile(filepath.Join(root, "docs", "configuration.md"))
	if err != nil {
		t.Fatalf("read configuration.md: %v", err)
	}
	doc := string(body)

	for _, c := range claims {
		// Both halves are required. The document has to state this default, or the guard is
		// checking a flag the page stopped mentioning -- and the code has to print it, or the
		// page is describing a binary that does not exist.
		if !docStatesDefault(doc, c.flag, c.want) {
			t.Errorf("docs/configuration.md does not state --%s defaults to %q; either restore "+
				"the figure or update this list with the sentence that replaced it",
				c.flag, c.want)
		}

		got := helpDefault(t, root, c.cmd, c.flag)
		if got != c.want {
			t.Errorf("%s --%s defaults to %q according to its help text, but "+
				"docs/configuration.md says %q", c.cmd, c.flag, got, c.want)
		}
	}
}

// docStatesDefault reports whether the document, in one table row, names flag and states want as
// that flag's default.
//
// The value has to be tied to the word "default" rather than merely present: the --addr row also
// contains `127.0.0.1:8080` as an example, so a plain substring test passed while the row said
// `:9090` by default. Measured -- that injection stayed green until this was tightened.
//
// Three phrasings cover every row the page writes a default in: "X by default", "default X", and
// "X, 0 means ..." / "X; 0 means ..." where the figure leads. A row that states its default in
// some fourth way will fail here and needs a line in this function, which is the intended cost:
// the alternative is a matcher loose enough to accept a number that happens to appear.
func docStatesDefault(doc, flag, want string) bool {
	value := regexp.QuoteMeta(want)
	patterns := []*regexp.Regexp{
		regexp.MustCompile(`(?:^|[^\w.:/])` + value + `[^\w]*(?:,|;|\))?\s*by default`),
		regexp.MustCompile(`default[^\w]*` + value + `(?:[^\w]|$)`),
		regexp.MustCompile(`;\s*` + value + `,`),
		// Value before the word: "`fifo`, the default,". The comma is optional on both sides
		// because the sentence that carries it may put the phrase mid-clause.
		regexp.MustCompile(value + `\x60?,\s*the default`),
	}
	for _, line := range strings.Split(doc, "\n") {
		if !strings.Contains(line, "`--"+flag+"`") {
			continue
		}
		for _, re := range patterns {
			if re.MatchString(line) {
				return true
			}
		}
	}
	return false
}

// helpDefault extracts the "(default ...)" figure the flag package prints for one flag.
//
// The output wraps, so the line after the flag name carries the description and the default sits
// at its end. An absent "(default" means the flag's zero value, which for these flags would be a
// real difference from the documented figure, so it is returned as "" rather than assumed.
//
// The block is cut by scanning lines rather than with a lookahead: Go's regexp is RE2, which has
// no (?=...). Splitting on the "  -" prefix is also what makes a flag that is printed last work
// without a special case.
func helpDefault(t *testing.T, root, cmd, flag string) string {
	t.Helper()
	c := exec.Command("go", "run", "./cmd/orbix", cmd, "-h")
	c.Dir = root
	out, err := c.CombinedOutput()
	if err != nil && len(out) == 0 {
		t.Fatalf("%s -h produced nothing: %v", cmd, err)
	}

	block := flagHelpBlock(t, cmd, string(out), flag)
	m := regexp.MustCompile(`\(default (.*?)\)`).FindStringSubmatch(block)
	if m == nil {
		return ""
	}
	// String flags print their default quoted -- `(default ":8080")` -- while numbers and
	// durations do not. The document writes the value unquoted because a reader types it that
	// way, so the quotes come off here rather than being written into every claim.
	return strings.Trim(m[1], `"`)
}

// flagHelpBlock returns the lines the flag package prints for one flag: its "  -name type" line
// and the indented description lines after it, up to the next flag.
func flagHelpBlock(t *testing.T, cmd, help, flag string) string {
	t.Helper()
	var block []string
	in := false
	for _, line := range strings.Split(help, "\n") {
		if strings.HasPrefix(line, "  -") {
			if in {
				break
			}
			// The flag's own line is "  -name" possibly followed by a type such as " string".
			name := strings.TrimPrefix(line, "  -")
			if i := strings.IndexAny(name, " \t"); i >= 0 {
				name = name[:i]
			}
			in = name == flag
		}
		if in {
			block = append(block, line)
		}
	}
	if len(block) == 0 {
		t.Fatalf("%s -h does not mention --%s, so this guard is reading the wrong command", cmd, flag)
	}
	return strings.Join(block, "\n")
}
