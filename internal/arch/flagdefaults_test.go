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

// TestConfigurationStatesTheBacklogMultiplier checks the one default that is a rule rather than a
// value.
//
// configuration.md's --max-queued row says "0 means 8x max-active", and the row above it says
// "--max-active ... 8 by default, so --max-queued starts at 64" -- the same multiplication stated
// twice. Neither was read: `just check-guard` turning "8x" into "9x" left the suite green. The
// code's own test does exist (cmd/orbix's TestDefaultQueued) but it asserts `8*active` against a
// literal 8 in the same package, so it and the constant move together; what no test read is the
// figure a reader is told.
func TestConfigurationStatesTheBacklogMultiplier(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "docs", "configuration.md"))
	if err != nil {
		t.Fatalf("read configuration.md: %v", err)
	}
	doc := string(raw)

	// The multiplier, from the source that applies it.
	src, err := os.ReadFile(filepath.Join(root, "cmd", "orbix", "serve.go"))
	if err != nil {
		t.Fatalf("read serve.go: %v", err)
	}
	m := defaultQueuedMultiplier.FindStringSubmatch(string(src))
	if m == nil {
		t.Fatalf("serve.go's defaultQueued no longer multiplies by a literal; this test reads " +
			"that multiplication to compare against the document")
	}

	for _, c := range []struct {
		pattern *regexp.Regexp
		why     string
	}{
		{backlogMultiplierClaim, `the --max-queued row's "0 means Nx max-active"`},
		{backlogDerivedClaim, `the --max-active row's "N by default, so --max-queued starts at M"`},
	} {
		claim := c.pattern.FindStringSubmatch(doc)
		if claim == nil {
			t.Errorf("docs/configuration.md no longer states %s; update this pattern or restore "+
				"the sentence", c.why)
			continue
		}
		if claim[1] != m[1] {
			t.Errorf("docs/configuration.md states %s as %sx; defaultQueued multiplies by %s",
				c.why, claim[1], m[1])
		}
	}

	// And the derived figure: 8 active x the multiplier must be the 64 the page prints, so the two
	// rows cannot drift apart while each matching the code.
	if d := backlogDerivedClaim.FindStringSubmatch(doc); d != nil {
		active := archAtoi(t, d[1])
		backlog := archAtoi(t, d[2])
		mult := archAtoi(t, m[1])
		if want := active * mult; backlog != want {
			t.Errorf("docs/configuration.md says --max-active defaults to %d so --max-queued "+
				"starts at %d, but %d x %d is %d", active, backlog, active, mult, want)
		}
	}
}

// The two spellings of the backlog rule, and the multiplication in defaultQueued.
var (
	backlogMultiplierClaim  = regexp.MustCompile(`0 means (\d+)x max-active`)
	backlogDerivedClaim     = regexp.MustCompile(`(\d+) by default, so \x60--max-queued\x60 starts at (\d+)`)
	defaultQueuedMultiplier = regexp.MustCompile(`return (\d+) \* maxActive`)
)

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

// TestDocsWithMeasuredFiguresDeclareThemSnapshots keeps every page's framing honest.
//
// Several documents quote "measured" figures -- latencies, throughput, resident memory, skip
// counts -- and none of them is a threshold a test can pin. The policy AGENTS.md sets is that such
// figures are snapshots, stated as snapshots, with enough of the conditions to rebuild the run,
// and deliberately not guarded: a guard that reddened when a latency moved would redden on
// unrelated commits and then be skipped out of habit.
//
// The sweep is driven by the documents rather than by a list here, because the list is what goes
// stale. Every Markdown file with five or more "measured" occurrences has to carry the framing
// paragraph, so a new page full of measurements arrives without one only until this test runs.
//
// Five is where the two kinds of page separate, measured across the tree rather than chosen for
// roundness. Above it are the pages built out of figures -- usage, models, configuration,
// performance, the audit notes, cli -- and every one of them carries the paragraph. Below it are
// pages that mention a measurement in passing: troubleshooting quotes three, two of them dated
// notes about a single run; README points at another page for the numbers; architecture-review has
// one dated citation and does carry the paragraph anyway. Requiring it there would be asking a
// page that makes no snapshot claims to disclaim them.
//
// The consequence worth knowing: the skip is silent, so a page whose figures are cut below the
// threshold leaves the sweep without saying so. That direction is the safe one -- the guard stops
// checking a page that no longer has many figures -- but it means this number is part of the
// rule, not a detail of it.
//
// Not checked: whether each individual paragraph carries a full recipe. Judging "enough context"
// by pattern catches locative phrases like "measured below" and would need an exclusion list that
// itself goes stale -- the trade testnames_test.go records for its own sweep.
func TestDocsWithMeasuredFiguresDeclareThemSnapshots(t *testing.T) {
	root := repoRoot(t)
	docs, err := filepath.Glob(filepath.Join(root, "docs", "*.md"))
	if err != nil {
		t.Fatalf("globbing docs: %v", err)
	}
	docs = append(docs, filepath.Join(root, "README.md"))

	checked := 0
	for _, path := range docs {
		raw, err := os.ReadFile(filepath.Clean(path))
		if err != nil {
			t.Fatalf("reading %s: %v", path, err)
		}
		doc := string(raw)
		n := strings.Count(doc, "easured")
		if n < 5 {
			continue
		}
		checked++
		rel, _ := filepath.Rel(root, path)
		// The declaration may be written in either language this repository uses: the audit
		// page is in Chinese and the reader-facing documents are in English. Both have to say
		// the same three things, so both spellings are accepted.
		saysSnapshot := strings.Contains(doc, "are snapshots, not thresholds") ||
			strings.Contains(doc, "都是快照，不是门槛")
		saysWhy := strings.Contains(doc, "would redden on unrelated commits") ||
			strings.Contains(doc, "被习惯性跳过")
		saysHow := strings.Contains(doc, "To reproduce") || strings.Contains(doc, "要复算")
		if !saysSnapshot {
			t.Errorf("%s quotes %d measured figures and never says they are snapshots: a reader "+
				"cannot tell a measured latency from a guarantee", rel, n)
		}
		if !saysWhy {
			t.Errorf("%s states the snapshot rule without saying why the figures are not "+
				"guarded; the reason is that a guard on a latency reddens on unrelated commits "+
				"and gets skipped out of habit", rel)
		}
		if !saysHow {
			t.Errorf("%s no longer tells a reader how to reproduce a snapshot", rel)
		}
	}
	if checked < 3 {
		t.Fatalf("only %d documents were found to quote measured figures; there are at least "+
			"three, so the sweep is looking at the wrong files", checked)
	}
}

// TestConfigurationStatesWhichZeroValuesAreMeaningful checks the flags whose default is 0 and
// whose row explains what 0 does.
//
// configuration.md's sampling table says three things about zero: "--temp ... 0 means greedy,
// which is the default", "--top-k ... 0 disables it", "--top-p ... 0 disables it". The
// defaults guard above covers flags whose default is a figure; these four are all 0, which is
// exactly the case a value comparison cannot distinguish from "unset".
//
// So the claim guarded here is the other half: the document says the flag's zero is the default,
// and it says what zero means. A change that made --temp default to 0.8 would leave the help
// text's "0 means greedy" true and the document's "which is the default" false; the sampling
// code would go on working, and only a reader would be misled.
func TestConfigurationStatesWhichZeroValuesAreMeaningful(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "docs", "configuration.md"))
	if err != nil {
		t.Fatalf("reading configuration.md: %v", err)
	}
	doc := string(raw)

	for _, c := range []struct {
		flag  string
		helps []string // every one of these has to appear in the document's row
	}{
		// The row says the zero *is* the default, which is a claim about the code.
		{flag: "temp", helps: []string{"0 means greedy", "which is the default"}},
		// These two say zero turns the cutoff off; both default to a non-zero value, so the
		// row is describing a chosen value rather than the default.
		{flag: "top-k", helps: []string{"0 disables it"}},
		{flag: "top-p", helps: []string{"0 disables it"}},
		// --workers defaults to 0 and the row explains it as "one per available CPU".
		{flag: "workers", helps: []string{"0 means one per available CPU"}},
	} {
		row := flagTableRow(t, doc, c.flag)
		if row == "" {
			t.Errorf("docs/configuration.md has no row for --%s; this test reads it", c.flag)
			continue
		}
		for _, want := range c.helps {
			if !strings.Contains(row, want) {
				t.Errorf("the --%s row no longer says %q: %s", c.flag, want, strings.TrimSpace(row))
			}
		}
	}

	// The two that claim "0 is the default" have to still be 0 in the code.
	//
	// Read from the source rather than the help text: the flag package prints "(default ...)"
	// only for a non-zero default, so for exactly the flags this test is about, helpDefault
	// returns "" and a comparison against "0" would fail for the wrong reason. That asymmetry is
	// worth stating -- it means the help text cannot answer the question this claim asks.
	for _, flag := range []string{"temp", "workers"} {
		got, ok := registeredDefault(t, root, flag)
		if !ok {
			t.Errorf("no registration for --%s on the command line; this test reads its default "+
				"from source", flag)
			continue
		}
		if got != "0" {
			t.Errorf("docs/configuration.md says --%s's zero is the default, and it is "+
				"registered with a default of %q", flag, got)
		}
	}
}

// registeredDefault reads a flag's default out of cmd/orbix's source.
//
// The registrations are of the shape `fs.Float64Var(&s.temp, "temp", 0, ...)` or
// `fs.Int("workers", 0, ...)`, so the default is the argument after the flag's name. Parsing
// source rather than running the command is deliberate here: see the caller on why the help text
// cannot answer for a zero default.
func registeredDefault(t *testing.T, root, flag string) (string, bool) {
	t.Helper()
	files, err := filepath.Glob(filepath.Join(root, "cmd", "orbix", "*.go"))
	if err != nil {
		t.Fatalf("globbing cmd/orbix: %v", err)
	}
	re := regexp.MustCompile(`(?:Var)?\(\s*(?:&\w+\.\w+,\s*)?"` + regexp.QuoteMeta(flag) + `",\s*([^,]+),`)
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		src, err := os.ReadFile(filepath.Clean(f))
		if err != nil {
			t.Fatalf("reading %s: %v", f, err)
		}
		if m := re.FindStringSubmatch(string(src)); m != nil {
			return strings.TrimSpace(m[1]), true
		}
	}
	return "", false
}

// flagTableRow returns the markdown table row that documents a flag.
//
// The row begins with the flag in backticks. Some tables put two flags in one row
// ("`--blocks`, `--block-size`"), which this finds by looking for the flag anywhere before the
// first pipe after the row's start rather than only immediately after it.
func flagTableRow(t *testing.T, doc, flag string) string {
	t.Helper()
	for line := range strings.SplitSeq(doc, "\n") {
		if !strings.HasPrefix(line, "|") {
			continue
		}
		if strings.Contains(line, "`--"+flag+"`") {
			return line
		}
	}
	return ""
}
