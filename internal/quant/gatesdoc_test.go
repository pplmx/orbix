package quant

import (
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// TestModelsDocGateTableMatchesTheCode keeps the checkpoint-gate table honest.
//
// docs/models.md lists fourteen environment variables a reader must set to run every
// checkpoint-gated test. That table drifted once already: it said 25 skipped with no variables
// when the tree skipped 31, and it described the split as "nine at the call site plus four table
// rows" when ten were at the call site. Nobody notices either kind of error by eye -- the
// document reads fine either way -- so it is checked here instead.
//
// The check runs the other way too. A gate added to the table but never read by a test promises
// a checkpoint that would check nothing, and a variable the tests read but the table omits leaves
// a reader unable to reach the documented zero.
func TestModelsDocGateTableMatchesTheCode(t *testing.T) {
	doc := readDoc(t, "models.md")
	documented, documentedCount := documentedGates(t, doc)

	// The count the prose states, which is a second place to get it wrong.
	if want := "There are fourteen gates"; !strings.Contains(doc, want) {
		t.Errorf("docs/models.md no longer says %q; update this test with the new sentence", want)
	}

	// Every env var the gate tests actually read, from the tree that owns them.
	used := modelGateEnvVars(t)

	for name := range documented {
		if !used[name] {
			t.Errorf("docs/models.md lists %s as a gate, but no test reads it -- a checkpoint for "+
				"it would check nothing", name)
		}
	}
	for name := range used {
		if !documented[name] {
			t.Errorf("tests read %s, which docs/models.md does not list as a gate", name)
		}
	}
	if len(documented) != documentedCount {
		t.Errorf("parsed %d gates from the table but the map holds %d", documentedCount, len(documented))
	}
}

// documentedGates reads the env-var names out of the gate table, and returns how many rows it saw.
//
// The table is located by its own header rather than by "the first table in the file": models.md
// holds several tables, and starting at the first one read zero gate rows. The header row is the
// one whose first column is literally `Variable`, which is specific to this table.
//
// Counting rows separately from the map is what catches a duplicate name, which would otherwise
// silently shrink the set.
func documentedGates(t *testing.T, doc string) (map[string]bool, int) {
	t.Helper()
	out := make(map[string]bool)
	rows := 0
	seenHeader := false
	for line := range strings.SplitSeq(doc, "\n") {
		if !strings.HasPrefix(line, "|") {
			if seenHeader && rows > 0 {
				break // the table ended
			}
			continue
		}
		if !seenHeader {
			if strings.Contains(line, "Variable") {
				seenHeader = true
			}
			continue
		}
		// The separator row carries no name.
		if strings.Contains(line, "---") {
			continue
		}
		cell, _, ok := strings.Cut(strings.TrimPrefix(line, "|"), "|")
		if !ok {
			continue
		}
		name := strings.Trim(strings.TrimSpace(cell), "`")
		if !isEnvVarName(name) {
			continue
		}
		rows++
		out[name] = true
	}
	if rows < 10 {
		t.Fatalf("read %d gate rows from docs/models.md, too few to be the real table -- the "+
			"parser probably stopped matching", rows)
	}
	return out, rows
}

// isEnvVarName reports whether s looks like an environment variable name: upper case, digits and
// underscores, and not all digits. That is what separates a gate row from the header.
func isEnvVarName(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if (r < 'A' || r > 'Z') && (r < '0' || r > '9') && r != '_' {
			return false
		}
	}
	return strings.ContainsAny(s, "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
}

// modelGateEnvVars returns every checkpoint-gate variable the tree's tests read.
//
// It walks the whole module rather than this package, because the gates are spread across
// llama, tokenize, quant and server: a per-package walk would see the four table rows in
// formats_real_test.go and none of the rest, and would report thirteen missing from the document
// that in fact documents them.
//
// ORBIX_* variables are excluded deliberately. ROPEDUMP, PREDUMP, QUANTDUMP and REFERENCE_DIR
// are switches that make cross-implementation scripts dump Go-side output; no checkpoint is
// needed for them, and the document says so where it explains the distinction.
func modelGateEnvVars(t *testing.T) map[string]bool {
	t.Helper()
	root := filepath.Join("..", "..")
	out := make(map[string]bool)
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			// .git holds no Go tests, and walking it on a large checkout is slow.
			if d.Name() == ".git" {
				return fs.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(path, "_test.go") {
			return nil
		}
		b, rerr := os.ReadFile(filepath.Clean(path))
		if rerr != nil {
			return rerr
		}
		// Comments are stripped before matching. formats_real_test.go explains that it has "a
		// variable per format rather than one MODEL_32WEIGHT", and a name in that sentence is
		// not a gate -- matching it made this check demand a row for a variable the file says
		// does not exist.
		src := stripGoComments(string(b))
		for _, m := range getenvCall.FindAllStringSubmatch(src, -1) {
			out[m[1]] = true
		}
		for _, m := range gateLiteral.FindAllStringSubmatch(src, -1) {
			out[m[1]] = true
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walking %s: %v", root, err)
	}
	if len(out) < 10 {
		t.Fatalf("found %d gate variables across the module (%v), too few to be real",
			len(out), slices.Sorted(maps.Keys(out)))
	}
	return out
}

// getenvCall matches os.Getenv("NAME") with a literal name.
var getenvCall = regexp.MustCompile(`Getenv\("([A-Z][A-Z0-9_]*_MODEL|MODEL[A-Z0-9_]*)"\)`)

// gateLiteral matches a gate name written as a bare string literal, which is how the four
// quant-format gates appear: formats_real_test.go holds them in a table of
// {type, envVar, label} rows and reads each through os.Getenv(g.env), so the call site names a
// variable rather than a literal. Matching the literals as well as the calls is what lets this
// check see those four -- the same blindness the document describes when it says a search for
// Getenv( finds ten gates and those four are invisible.
var gateLiteral = regexp.MustCompile(`"(MODEL_[A-Z0-9_]+)"`)

// stripGoComments removes // and /* */ comments, leaving string literals intact.
//
// This is not a Go parser and does not need to be: the input is a test file this repository
// wrote, and the only thing being asked is "does this name appear in code". Comment markers
// inside a string literal would be rare enough to look wrong here rather than to be silently
// mis-handled, so the scan tracks string state and leaves quoted text alone.
func stripGoComments(src string) string {
	var b strings.Builder
	b.Grow(len(src))
	inString := false
	inRaw := false
	inLineComment := false
	inBlockComment := false
	rs := []rune(src)
	for i := 0; i < len(rs); i++ {
		c := rs[i]
		switch {
		case inLineComment:
			if c == '\n' {
				inLineComment = false
				b.WriteRune(c)
			}
		case inBlockComment:
			if c == '*' && i+1 < len(rs) && rs[i+1] == '/' {
				inBlockComment = false
				i++
			}
		case inString:
			b.WriteRune(c)
			if c == '\\' && i+1 < len(rs) {
				// Skip the escaped byte so an escaped quote does not end the string.
				i++
				b.WriteRune(rs[i])
			} else if c == '"' {
				inString = false
			}
		case inRaw:
			b.WriteRune(c)
			if c == '`' {
				inRaw = false
			}
		default:
			switch {
			case c == '/' && i+1 < len(rs) && rs[i+1] == '/':
				inLineComment = true
				i++
			case c == '/' && i+1 < len(rs) && rs[i+1] == '*':
				inBlockComment = true
				i++
			case c == '"':
				inString = true
				b.WriteRune(c)
			case c == '`':
				inRaw = true
				b.WriteRune(c)
			default:
				b.WriteRune(c)
			}
		}
	}
	return b.String()
}

func readDoc(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Clean(filepath.Join("..", "..", "docs", name)))
	if err != nil {
		t.Fatalf("reading docs/%s: %v", name, err)
	}
	return string(b)
}

// TestArchitectureReviewStatesTheSameGateCount keeps the second document honest about a
// number the first one is already checked on.
//
// docs/models.md's gate table has had a go-here since the count last drifted. The same fact
// is restated in docs/architecture-review.md, with no guard, and it drifted again in the
// other direction: that page said "11 个环境变量" and named eleven, four of them missing --
// MODEL_Q4_1, MODEL_Q5_0, MODEL_Q5_1 and MODEL_IQ4_NL, which live in formats_real_test.go's
// table and are read through os.Getenv(g.env), so a grep for Getenv never saw them.
//
// The lesson is in the document itself now, and this is the check that makes it stick: a
// fact written in two places needs a guard on both, or the unguarded copy is the one that
// rots. The review is the unguarded copy here.
func TestArchitectureReviewStatesTheSameGateCount(t *testing.T) {
	review, err := os.ReadFile(filepath.Clean(filepath.Join("..", "..", "docs", "architecture-review.md")))
	if err != nil {
		t.Fatalf("read architecture-review.md: %v", err)
	}
	gateCount := len(modelGateEnvVars(t))

	// The sentence's own wording, so a rewrite is reported as "update this test with the new
	// sentence" rather than as a wrong number.
	claim := regexp.MustCompile(`由 \*\*(\d+)\*\* 个环境变量控制`)
	m := claim.FindStringSubmatch(string(review))
	if m == nil {
		t.Fatalf("architecture-review.md no longer states the gate count as " +
			`"由 **N** 个环境变量控制"; restore that phrasing or update this pattern`)
	}
	if got := m[1]; got != strconv.Itoa(gateCount) {
		t.Errorf("architecture-review.md says %s environment variables gate the skipped tests; "+
			"the module reads %d", got, gateCount)
	}

	// The names as well as the number: a count that matches while a name is missing is how
	// the previous revision failed.
	sentence := regexp.MustCompile(`由 \*\*\d+\*\* 个环境变量控制[^。]*。`).FindString(string(review))
	if sentence == "" {
		t.Fatal("cannot locate the gate sentence to check its names")
	}
	for name := range modelGateEnvVars(t) {
		// ORBIX_* switches are excluded by modelGateEnvVars already; anything else it reports
		// is a checkpoint gate and belongs in the sentence.
		if !strings.Contains(sentence, name) {
			t.Errorf("architecture-review.md's gate sentence omits %s, which the tests read", name)
		}
	}
}

// TestArchitectureReviewStatesTheSkipCounts checks the other two figures in that sentence.
//
// "74 处 t.Skip 分布在 29 个测试文件里" is the same kind of claim as the gate count beside it,
// and it has drifted twice already by the document's own admission ("上一版写 73 和 28, 写下时
// 是 65 和 24"). A number that a person re-measures every release is a number that is wrong
// between releases; the sentence now sits in a test that counts both.
//
// The comparison uses the written skip calls rather than `just skips`' output. That recipe runs
// the whole suite, which is the slowest thing in CI and this check would then be measuring the
// suite rather than the tree. `t.Skip` in a `_test.go` file is the definition the document's own
// number comes from, and the two agreed at 74 and 29 when this was written.
func TestArchitectureReviewStatesTheSkipCounts(t *testing.T) {
	review, err := os.ReadFile(filepath.Clean(filepath.Join("..", "..", "docs", "architecture-review.md")))
	if err != nil {
		t.Fatalf("read architecture-review.md: %v", err)
	}
	claim := regexp.MustCompile(`(\d+) 处 ` + "`t.Skip`" + ` 分布在 (\d+) 个测试文件里`)
	m := claim.FindStringSubmatch(string(review))
	if m == nil {
		t.Fatalf(`architecture-review.md no longer states the skip counts as "N 处 t.Skip 分布在 ` +
			`M 个测试文件里"; restore that phrasing or update this pattern`)
	}

	root := filepath.Join("..", "..")
	sites, files := 0, 0
	err = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if d.Name() == ".git" || d.Name() == ".cache" {
				return fs.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(path, "_test.go") {
			return nil
		}
		src, rerr := os.ReadFile(filepath.Clean(path))
		if rerr != nil {
			return rerr
		}
		// Comments are stripped for the same reason the gate walk strips them: a test that
		// explains "the old code called t.Skip here" is not a skip site.
		n := len(skipCall.FindAllString(stripGoComments(string(src)), -1))
		if n > 0 {
			sites += n
			files++
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walking %s: %v", root, err)
	}
	if sites < 20 {
		t.Fatalf("found %d skip sites in the tree, too few to be real -- the walk probably "+
			"stopped early", sites)
	}

	if want := m[1]; want != strconv.Itoa(sites) {
		t.Errorf("architecture-review.md says %s t.Skip sites; the tree has %d", want, sites)
	}
	if want := m[2]; want != strconv.Itoa(files) {
		t.Errorf("architecture-review.md says the skips are in %s test files; the tree has %d",
			want, files)
	}
}

// skipCall matches the call itself. `t.Skipf` and `t.SkipNow` count, because both are a test
// declining to run and the document's figure is about that decision rather than about one
// spelling of it.
var skipCall = regexp.MustCompile(`\bt\.Skip(f|Now)?\(`)

// TestModelsDocSkipTableRowsAreConsistent checks the skip table's own arithmetic.
//
// The middle row counts the skips left when six specific checkpoints are set, and reproducing it
// in a test would mean downloading six files. What can be checked is that the row exists, that
// the prose beneath it names that many tests, and that the two numbers in the sentence add up --
// which is exactly where the previous revision went wrong: it said nine, then explained it as
// "three dump switches and six others", a sum that matches itself and not the run. Measured with
// the six checkpoints set: ten.
//
// The names are counted rather than compared, because the document is allowed to describe a group
// ("a MoE checkpoint") instead of naming a test. A row whose number disagrees with the sentence
// that explains it is still the failure worth catching.
func TestModelsDocSkipTableRowsAreConsistent(t *testing.T) {
	doc := readDoc(t, "models.md")

	// The table's first row is no gates and its last is all fourteen; every row between them is
	// one measured set of gates. How many gates a row sets is the document's business, not this
	// check's: a three-gate reading was added once a machine had three checkpoints, and the
	// invariant it has to satisfy is the same one the six-gate rows do.
	rows := skipTableRows(t, doc)
	if len(rows) < 3 {
		t.Fatalf("the gates-set table has %d rows, want at least 3 (none / some set of gates / "+
			"all fourteen); the parser probably stopped matching", len(rows))
	}
	none, all := rows[0], rows[len(rows)-1]
	worst := 0
	for _, r := range rows[1 : len(rows)-1] {
		worst = max(worst, r)
	}
	if all != 0 {
		t.Errorf("the table says %d tests skip with every gate set; the documented claim is "+
			"that nothing does", all)
	}
	if none <= worst {
		t.Errorf("the table says %d skip with no gates and %d with some gates; setting gates "+
			"cannot raise the count", none, worst)
	}

	// The sentence that explains the middle row has to name as many tests as the row counts.
	// "three are the ORBIX_* dump switches" plus "and N need a file" has to sum to the row.
	m := skipExplanation.FindStringSubmatch(doc)
	if m == nil {
		t.Fatalf("docs/models.md no longer explains the middle row as \"three are the ORBIX_* " +
			"dump switches ... and N need a file\"; restore that phrasing or update this pattern")
	}
	// The dump-switch count comes from the list in the sentence, not from a literal here: the
	// sentence says "three are the ... dump switches" and then names them, and a fourth dump test
	// would make the number wrong without a check noticing. The names themselves are verified by
	// TestDocsCiteRealTestNames, which fails when a cited test does not exist.
	claimed, listed := dumpSwitchCounts(t, doc)
	if claimed != listed {
		t.Errorf("the sentence says %d dump switches and then lists %d tests; the count and the "+
			"list have to agree, and only the list is checkable against the tree", claimed, listed)
	}
	dumpSwitch, others := listed, countWord(t, m[1])
	// The sentence describes the six-gate set it sits under, which skipped ten; it is not a
	// claim about whichever middle row happens to be largest.
	const sixGateSkips = 10
	if dumpSwitch+others != sixGateSkips {
		t.Errorf("the sentence beneath the table accounts for %d tests (%d dump switches + %d "+
			"needing another file), but the six-gate row it explains says %d skip",
			dumpSwitch+others, dumpSwitch, others, sixGateSkips)
	}
}

// skipTableRows reads the "Skipped" column of the gates-set table, in file order.
//
// Located by its header rather than by position: models.md holds several tables and an earlier
// version of this file read the wrong one. The header row is the one whose first cell is
// "Gates set".
func skipTableRows(t *testing.T, doc string) []int {
	t.Helper()
	var out []int
	seenHeader := false
	for line := range strings.SplitSeq(doc, "\n") {
		if !strings.HasPrefix(line, "|") {
			if seenHeader && len(out) > 0 {
				break
			}
			continue
		}
		if !seenHeader {
			if strings.Contains(line, "Gates set") {
				seenHeader = true
			}
			continue
		}
		if strings.Contains(line, "---") {
			continue
		}
		cells := strings.Split(strings.Trim(line, "|"), "|")
		if len(cells) < 2 {
			continue
		}
		out = append(out, atoi(t, strings.TrimSpace(cells[len(cells)-1])))
	}
	return out
}

// skipExplanation captures the count from "and N need a file that set does not cover".
var skipExplanation = regexp.MustCompile(`and (\d+|[a-z]+)\s+need a file`)

// dumpSwitchSentence captures both halves of "three are the ORBIX_* dump switches (TestA,
// TestB, TestC), which read no checkpoint at all": the count word and the names.
var dumpSwitchSentence = regexp.MustCompile(
	"(\\d+|[a-z]+) are the `ORBIX_\\*` dump switches\\s*\\(([^)]*)\\)")

// dumpSwitchCounts returns the number the sentence claims and the number of tests it names, and
// fails when the sentence has been rewritten out of the shape this can read.
//
// Two numbers rather than one because they can disagree: the sentence says a word and then lists
// the tests, and only the list is checkable against the tree. Comparing them here is what catches
// a fourth dump test being added -- the word would still say three.
func dumpSwitchCounts(t *testing.T, doc string) (claimed, listed int) {
	t.Helper()
	m := dumpSwitchSentence.FindStringSubmatch(doc)
	if m == nil {
		t.Fatalf("docs/models.md no longer says \"N are the ORBIX_* dump switches (TestA, ...), " +
			"which read no checkpoint at all\"; restore that phrasing or update this pattern")
	}
	claimed = countWord(t, m[1])
	for _, name := range strings.Split(m[2], ",") {
		if strings.TrimSpace(name) != "" {
			listed++
		}
	}
	return claimed, listed
}

// countWord reads a small count written as digits or as an English word.
//
// The sentence spells it out ("and seven need a file"), which reads better than "and 7" and is
// how it was written. A pattern taking only digits rejected the correct document -- the failure
// that took three attempts to notice here, because each rewrite of the pattern looked right.
func countWord(t *testing.T, s string) int {
	t.Helper()
	if n, err := strconv.Atoi(s); err == nil {
		return n
	}
	n, ok := englishCounts[s]
	if !ok {
		t.Fatalf("%q is neither a number nor a count word this test knows", s)
	}
	return n
}

// englishCounts covers the values a sentence about this table plausibly spells out.
var englishCounts = map[string]int{
	"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
	"eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}

// atoi parses a table cell that should be a bare number.
func atoi(t *testing.T, s string) int {
	t.Helper()
	n, err := strconv.Atoi(strings.TrimSpace(s))
	if err != nil {
		t.Fatalf("%q is not a number: %v", s, err)
	}
	return n
}

// TestArchitectureReviewStatesTheFuzzTargetCount checks the third figure in the gate table's last
// row.
//
// "10 个 target 无崩溃" is a count of `func Fuzz` declarations, which is a stable fact about the
// tree rather than a measurement: adding a target changes it, and nothing else does. It went stale
// the round a target was added -- the document still said 9 while the tree had 10 -- which is the
// same failure mode the gate and skip counts beside it already have guards for.
func TestArchitectureReviewStatesTheFuzzTargetCount(t *testing.T) {
	review, err := os.ReadFile(filepath.Clean(filepath.Join("..", "..", "docs", "architecture-review.md")))
	if err != nil {
		t.Fatalf("read architecture-review.md: %v", err)
	}
	targets, packages := countFuzzTargets(t)
	if targets == 0 {
		t.Fatal("found no fuzz targets; the walk probably failed rather than the tree having none")
	}

	// The row's wording, so a rewrite is reported as "update this test" rather than as a wrong
	// number.
	claim := regexp.MustCompile(`通过，(\d+) 个 target 无崩溃`)
	m := claim.FindStringSubmatch(string(review))
	if m == nil {
		t.Fatalf("architecture-review.md no longer states the fuzz result as " +
			`"通过，N 个 target 无崩溃"; restore that phrasing or update this pattern`)
	}
	if got := m[1]; got != strconv.Itoa(targets) {
		t.Errorf("architecture-review.md says %s fuzz targets; the tree declares %d in %d packages",
			got, targets, packages)
	}
}

// countFuzzTargets reports how many fuzz targets the tree declares and how many packages hold
// them.
//
// It reads the source rather than running `just fuzz`, for the same reason the skip-count guard
// reads the test files: the recipe runs every target for FUZZTIME, which is minutes, and the
// number the document states is about the tree rather than about a run.
func countFuzzTargets(t *testing.T) (targets, packages int) {
	t.Helper()
	fuzzDecl := regexp.MustCompile(`(?m)^func Fuzz[A-Z]\w*\(f \*testing\.F\)`)
	root := filepath.Join("..", "..")
	err := filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if d.Name() == ".git" || d.Name() == ".cache" || d.Name() == "node_modules" {
				return fs.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(path, "_test.go") {
			return nil
		}
		src, rerr := os.ReadFile(filepath.Clean(path))
		if rerr != nil {
			return rerr
		}
		if n := len(fuzzDecl.FindAllString(string(src), -1)); n > 0 {
			targets += n
			packages++
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walking %s: %v", root, err)
	}
	return targets, packages
}

// TestArchitectureReviewStatesTheFuzzTargetDistribution checks the parenthetical beside the
// fuzz total.
//
// The row says "10 个 target 无崩溃（…3 个在 tokenize，server 两个，其余 chat、gguf、kernel、
// llama、quant 各一）". The total was guarded and the distribution was not: rewriting it to
// "5 个在 tokenize，server 零个" kept the total at 10 and left the suite green. Measured.
//
// The distribution is a stable fact in the same sense the total is -- it follows from which
// packages declare fuzz targets, and nothing but adding or moving one changes it. So it gets the
// same treatment: compare each named package's count against the tree, and compare the set of
// packages named against the set that actually declares targets, so a whole package cannot drop
// out of the sentence unnoticed.
func TestArchitectureReviewStatesTheFuzzTargetDistribution(t *testing.T) {
	review, err := os.ReadFile(filepath.Clean(filepath.Join("..", "..", "docs", "architecture-review.md")))
	if err != nil {
		t.Fatalf("read architecture-review.md: %v", err)
	}
	claim := regexp.MustCompile(`(\d+) 个 target 无崩溃（[^）]*?(\d+) 个在 tokenize，server 两个，` +
		`其余 ([a-z、]+) 各一）`)
	m := claim.FindStringSubmatch(string(review))
	if m == nil {
		t.Fatalf("architecture-review.md no longer states the fuzz distribution as " +
			`"N 个 target 无崩溃（…K 个在 tokenize，server 两个，其余 a、b 各一）"; update this pattern`)
	}

	per := fuzzTargetsPerPackage(t)
	want := map[string]int{"tokenize": 1, "server": 2}
	if n, err := strconv.Atoi(m[2]); err != nil {
		t.Fatalf("parsing the tokenize count %q: %v", m[2], err)
	} else {
		want["tokenize"] = n
	}
	for _, name := range strings.Split(m[3], "、") {
		want[strings.TrimSpace(name)] = 1
	}

	for name, n := range per {
		if want[name] == 0 {
			t.Errorf("%s declares %d fuzz target(s) and the row's parenthetical does not name it; "+
				"a package that declares targets has to appear there", name, n)
		}
	}
	for name, n := range want {
		if per[name] != n {
			t.Errorf("the row says %d fuzz target(s) in %s; the tree declares %d", n, name, per[name])
		}
	}
}

// fuzzTargetsPerPackage counts fuzz declarations per directory under internal/.
func fuzzTargetsPerPackage(t *testing.T) map[string]int {
	t.Helper()
	fuzzDecl := regexp.MustCompile(`(?m)^func Fuzz[A-Z]\w*\(f \*testing\.F\)`)
	root := filepath.Join("..", "..", "internal")
	out := map[string]int{}
	err := filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(path, "_test.go") {
			return err
		}
		src, rerr := os.ReadFile(filepath.Clean(path))
		if rerr != nil {
			return rerr
		}
		if n := len(fuzzDecl.FindAllString(string(src), -1)); n > 0 {
			rel, rerr := filepath.Rel(root, filepath.Dir(path))
			if rerr != nil {
				return rerr
			}
			out[filepath.ToSlash(rel)] += n
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walking %s: %v", root, err)
	}
	if len(out) == 0 {
		t.Fatal("found no fuzz targets; the walk probably failed rather than the tree having none")
	}
	return out
}

// TestArchitectureReviewStatesTheMarkdownFileCount checks the rumdl row's figure.
//
// "12 个文件" is how many Markdown files the docs gate reads, which is a stable fact about the
// tree: adding a document changes it and nothing else does. It went stale in the same round as the
// fuzz count beside it -- the row said 11 while the tree had 12.
//
// The walk matches what `rumdl check .` reads: every .md under the repository root, which is the
// current directory the recipe runs in. Hidden directories are skipped because rumdl skips them,
// and .cache is skipped because a downloaded checkpoint's README is not part of the repository.
func TestArchitectureReviewStatesTheMarkdownFileCount(t *testing.T) {
	review, err := os.ReadFile(filepath.Clean(filepath.Join("..", "..", "docs", "architecture-review.md")))
	if err != nil {
		t.Fatalf("read architecture-review.md: %v", err)
	}
	files := countMarkdownFiles(t)
	if files < 5 {
		t.Fatalf("found %d Markdown files, too few to be real -- the walk probably stopped early",
			files)
	}

	claim := regexp.MustCompile(`通过，(\d+) 个文件（含本文）`)
	m := claim.FindStringSubmatch(string(review))
	if m == nil {
		t.Fatalf("architecture-review.md no longer states the docs result as " +
			`"通过，N 个文件（含本文）"; restore that phrasing or update this pattern`)
	}
	if got := m[1]; got != strconv.Itoa(files) {
		t.Errorf("architecture-review.md says the docs gate reads %s files; the tree has %d",
			got, files)
	}
}

// countMarkdownFiles counts the files `rumdl check .` reads from the repository root.
func countMarkdownFiles(t *testing.T) int {
	t.Helper()
	n := 0
	root := filepath.Join("..", "..")
	err := filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			// rumdl skips hidden directories and the checkpoint cache is not the repository.
			if name := d.Name(); path != root &&
				(strings.HasPrefix(name, ".") || name == "node_modules") {
				return fs.SkipDir
			}
			return nil
		}
		if strings.HasSuffix(strings.ToLower(path), ".md") {
			n++
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walking %s: %v", root, err)
	}
	return n
}

// TestModelsDocStatesTheSameGateCount covers the other copy of the same fact.
//
// The comment above records that docs/models.md's gate table got a go-here when the count
// drifted, and that the review page was the unguarded copy. The sentence `just skips` quotes --
// "gates set: N of 14" -- is a third copy, and it is the one a reader sees first because it is
// what the recipe prints. Breaking it from 14 to 15 left every test green, which is the same
// silent pass this file exists to prevent.
func TestModelsDocStatesTheSameGateCount(t *testing.T) {
	models, err := os.ReadFile(filepath.Clean(filepath.Join("..", "..", "docs", "models.md")))
	if err != nil {
		t.Fatalf("read models.md: %v", err)
	}
	gateCount := len(modelGateEnvVars(t))

	claim := regexp.MustCompile(`gates set: N of (\d+)`)
	m := claim.FindStringSubmatch(string(models))
	if m == nil {
		t.Fatalf("models.md no longer states the gate count as " +
			`"gates set: N of <n>"; restore that phrasing or update this pattern`)
	}
	if got := m[1]; got != strconv.Itoa(gateCount) {
		t.Errorf("models.md quotes `just skips` as printing \"gates set: N of %s\"; the module "+
			"reads %d gate variables", got, gateCount)
	}
}

// TestLoaderTestCommentCountsTheTwoTypeTables recomputes the arithmetic its own comment quotes.
//
// TestSizedButUndecodableTypeIsNamed explains why it says "seventeen others": "gguf names 34 types
// and this package decodes 14, counted from the two tables rather than estimated". Three numbers,
// and nothing recomputed any of them -- a comment that says "counted" is still a comment.
//
// The claim matters because it is the justification for the test's shape: the seventeen are the
// types that size but do not decode, and if either table gains entries the example list above the
// test goes stale while the test keeps passing on IQ1_S.
func TestLoaderTestCommentCountsTheTwoTypeTables(t *testing.T) {
	root := repoRootQuant(t)

	types, err := os.ReadFile(filepath.Join(root, "internal", "gguf", "types.go"))
	if err != nil {
		t.Fatalf("reading types.go: %v", err)
	}
	named := len(quantTypeConst.FindAllSubmatch(types, -1))
	if named < 20 {
		t.Fatalf("found %d QuantType constants, too few to be the real table", named)
	}

	dequant, err := os.ReadFile(filepath.Join(root, "internal", "quant", "dequant.go"))
	if err != nil {
		t.Fatalf("reading dequant.go: %v", err)
	}
	block := codecsBlock.FindSubmatch(dequant)
	if block == nil {
		t.Fatalf("could not find the codecs map in dequant.go; this test reads it")
	}
	decoded := len(codecKey.FindAllSubmatch(block[1], -1))
	if decoded < 5 {
		t.Fatalf("found %d codecs, too few to be the real map", decoded)
	}

	comment, err := os.ReadFile(filepath.Join(root, "internal", "quant", "loader_test.go"))
	if err != nil {
		t.Fatalf("reading loader_test.go: %v", err)
	}
	m := typeTableClaim.FindSubmatch(comment)
	if m == nil {
		t.Fatalf("loader_test.go no longer states the two table sizes; update this pattern or " +
			"remove the claim")
	}
	gotNamed := quantAtoi(t, string(m[1]))
	gotDecoded := quantAtoi(t, string(m[2]))
	if gotNamed != named {
		t.Errorf("the comment says gguf names %d types; types.go declares %d", gotNamed, named)
	}
	if gotDecoded != decoded {
		t.Errorf("the comment says this package decodes %d; the codecs map holds %d",
			gotDecoded, decoded)
	}

	// And the "seventeen others" sentence is the difference, not a third independent figure.
	// "and seventeen others" is the difference, spelled out rather than written as a digit, so it
	// needs the word table: a digit reader here silently skipped the whole check, which is how the
	// first version of this test passed an injected "eighteen".
	if m := undecodedClaim.FindSubmatch(comment); m == nil {
		t.Errorf("loader_test.go no longer states how many types size but do not decode; update " +
			"this pattern or restore the sentence")
	} else if got, ok := quantNumberWord(string(m[1])); !ok {
		t.Errorf("the comment says %q others, which this test cannot read as a number", m[1])
	} else {
		// The sentence names three types explicitly and then counts the rest: "IQ1_S, Q8_K,
		// MXFP4 and seventeen others". So the arithmetic is named - decoded - the three it
		// lists, not named - decoded. Writing it as named - decoded is how this check reported
		// the correct comment as wrong on its first run: 34 - 14 = 20, and 20 is 3 + 17.
		const spelledOut = 3
		if want := named - decoded - spelledOut; got != want {
			t.Errorf("the comment names %d types and says \"%s others\"; %d named minus %d "+
				"decoded minus the %d it lists is %d", spelledOut, m[1], named, decoded,
				spelledOut, want)
		}
	}
}

// repoRootQuant is repoRoot for this package, which lives one directory deeper than internal/arch.
func repoRootQuant(t *testing.T) string {
	t.Helper()
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("resolving the repository root: %v", err)
	}
	return root
}

var (
	quantTypeConst = regexp.MustCompile(`(?m)^\t([A-Z][A-Z0-9_]*)\s+QuantType\s*=`)
	codecsBlock    = regexp.MustCompile(`(?s)codecs\s*=\s*map\[gguf\.QuantType\][^{]*\{(.*?)\n\t?\}`)
	codecKey       = regexp.MustCompile(`(?m)^\t\t?gguf\.([A-Z][A-Z0-9_]*):`)
	typeTableClaim = regexp.MustCompile(`gguf names (\d+) types and this package decodes (\d+)`)
	undecodedClaim = regexp.MustCompile(`(?s)MXFP4 and (\w+)\s*(?://\s*)?others`)
)

// quantAtoi reads a decimal the tests quote, failing rather than returning a zero the comparison
// would then treat as a real figure.
func quantAtoi(t *testing.T, s string) int {
	t.Helper()
	n, err := strconv.Atoi(s)
	if err != nil {
		t.Fatalf("%q is not a number", s)
	}
	return n
}

// quantNumberWord reads the written-out number that comment uses. Seventeen and fourteen are the
// shapes here; the table covers the plausible replacements rather than two literal strings, so a
// wrong count is reported as a number rather than as unreadable text.
func quantNumberWord(s string) (int, bool) {
	n, ok := map[string]int{
		"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
		"eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
		"fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
		"nineteen": 19, "twenty": 20,
	}[s]
	return n, ok
}

// TestCLIDocNamesEveryFinishedReason checks the five reason names docs/cli.md lists against the
// engine's own table, and against the list in Event.FinishReason's comment.
//
// The document states them as a closed set: "the two cannot drift: stop, length, cancel,
// abandoned and error". That sentence is the reader's proof that the metric label and the HTTP
// finish_reason field agree, and it was wrong in one place for a while -- Event.FinishReason's
// comment said "length, stop, or error", three of the five, because cancel and abandoned were
// added afterwards. `docs/cli.md` itself was right.
//
// Two shapes are checked because the repository states this set twice: the document and that
// comment. Checking only the document would leave the comment free to fall behind again.
func TestCLIDocNamesEveryFinishedReason(t *testing.T) {
	root := repoRootQuant(t)

	// The engine's table is the source: FinishReasons() is exported precisely so a consumer can
	// enumerate them, and its doc comment says a hardcoded set elsewhere would keep compiling.
	src, err := os.ReadFile(filepath.Join(root, "internal", "engine", "stats.go"))
	if err != nil {
		t.Fatalf("reading stats.go: %v", err)
	}
	var want []string
	for _, m := range finishReasonCase.FindAllStringSubmatch(string(src), -1) {
		want = append(want, m[1])
	}
	if len(want) < 4 {
		t.Fatalf("found %d finish reasons in stats.go, too few to be the real table: %v", len(want), want)
	}

	doc, err := os.ReadFile(filepath.Join(root, "docs", "cli.md"))
	if err != nil {
		t.Fatalf("reading cli.md: %v", err)
	}
	m := docReasonList.FindStringSubmatch(string(doc))
	if m == nil {
		t.Fatalf("docs/cli.md no longer lists the reason values in a form this test can read")
	}
	got := splitReasonList(m[1])
	if !slices.Equal(got, want) {
		t.Errorf("docs/cli.md lists the reasons as %v; the engine's table is %v", got, want)
	}

	// And the comment on Event.FinishReason, which had three of the five.
	ev, err := os.ReadFile(filepath.Join(root, "internal", "engine", "engine.go"))
	if err != nil {
		t.Fatalf("reading engine.go: %v", err)
	}
	cm := eventReasonDoc.FindStringSubmatch(string(ev))
	if cm == nil {
		t.Errorf("Event.FinishReason's comment no longer lists the reasons; update this pattern or " +
			"restore the sentence")
	} else {
		listed := reasonQuoted.FindAllStringSubmatch(cm[1], -1)
		var names []string
		for _, q := range listed {
			names = append(names, q[1])
		}
		if len(names) != len(want) {
			t.Errorf("Event.FinishReason's comment names %d reasons (%v); the engine has %d (%v)",
				len(names), names, len(want), want)
		}
	}
}

// splitReasonList turns "`stop`, `length` and `error`" into its names.
func splitReasonList(s string) []string {
	var out []string
	for _, m := range reasonQuoted.FindAllStringSubmatch(s, -1) {
		out = append(out, m[1])
	}
	return out
}

var (
	// finishReasonCase captures the string each FinishReason case returns.
	finishReasonCase = regexp.MustCompile(`(?m)^\tcase Finish[A-Z]\w*:\n\t\treturn "([a-z]+)"`)
	// docReasonList captures the backticked run that ends cli.md's sentence about the label.
	docReasonList = regexp.MustCompile(`cannot drift: ([^.]+)\.`)
	// reasonQuoted matches a reason name in either quoting style: cli.md writes them in
	// backticks and the Go comment writes them in double quotes.
	reasonQuoted   = regexp.MustCompile("[`\"]([a-z]+)[`\"]")
	eventReasonDoc = regexp.MustCompile(`(?s)// FinishReason says why generation stopped: (.+?)\n\tFinishReason string`)
)

// TestAgentsDocStatesTheSameGateCount covers the fourth copy of the same number.
//
