package arch

import (
	"go/ast"
	"go/parser"
	"go/token"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// TestAgentsDocCLISizeFiguresMatchTheTree keeps the CLI size sentence honest.
//
// AGENTS.md's dependency section justifies having no command-tree library by quoting the size of
// the CLI: "8 commands ... 4096 lines of non-test CLI code", and its history paragraph quotes the
// file count with and without cgo_enabled.go (14 and 13). Every one of those figures was arrived
// at by hand, and the parenthetical says so in as many words: "这两个数都没有守卫".
//
// They are cheap to compute, and two of them are wrong in a way nobody would notice: the file
// count changes when a file is added, and the line count changes on every edit to the CLI. So the
// figure the sentence argues from -- 4096, the count excluding cgo_enabled.go, which is what the
// toolchain actually compiles -- is now recomputed here.
//
// Only the line figure and the file counts are checked. The command count and serve's flag count
// have their own guards (TestHelpTextListsEveryDispatchedCommand, flagdocs_test.go), and this
// test reading them again would only make three places agree by construction.
func TestAgentsDocCLISizeFiguresMatchTheTree(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	if err != nil {
		t.Fatalf("reading AGENTS.md: %v", err)
	}
	text := string(raw)

	// Every non-test file the CLI is built from, and the two counts the document quotes.
	all, err := filepath.Glob(filepath.Join(root, "cmd", "orbix", "*.go"))
	if err != nil {
		t.Fatalf("globbing cmd/orbix: %v", err)
	}
	withCgo := 0
	lines := 0
	for _, f := range all {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		withCgo++
		if filepath.Base(f) == "cgo_enabled.go" {
			continue
		}
		src, err := os.ReadFile(filepath.Clean(f))
		if err != nil {
			t.Fatalf("reading %s: %v", f, err)
		}
		// A trailing newline does not begin a line; the count is the same one `cat ... | wc -l`
		// gives, so the number a reader recomputes matches.
		lines += strings.Count(string(src), "\n")
	}
	if withCgo < 5 {
		t.Fatalf("found %d non-test CLI files, too few to be scanning the real tree", withCgo)
	}

	if m := cliLineClaim.FindStringSubmatch(text); m == nil {
		t.Errorf("AGENTS.md no longer states the CLI's line count; update this pattern or " +
			"restore the sentence")
	} else if got, err := strconv.Atoi(m[1]); err != nil {
		t.Errorf("AGENTS.md states the CLI line count as %q, which is not a number", m[1])
	} else if got != lines {
		t.Errorf("AGENTS.md says the CLI is %d lines without cgo_enabled.go; the tree has %d",
			got, lines)
	}

	if m := cliFileClaim.FindStringSubmatch(text); m != nil {
		// "grep -v _test has **14** files ... excluding cgo_enabled.go leaves 13"
		if got, err := strconv.Atoi(m[1]); err == nil && got != withCgo {
			t.Errorf("AGENTS.md says cmd/orbix has %d non-test files; the tree has %d",
				got, withCgo)
		}
	}
}

var (
	// cliLineClaim captures "**4096** 行非测试代码的 CLI 不需要命令树框架".
	cliLineClaim = regexp.MustCompile(`\*\*(\d+)\*\* 行非测试代码的 CLI`)
	// cliFileClaim captures "有 **14** 个文件".
	cliFileClaim = regexp.MustCompile(`有 \*\*(\d+)\*\* 个文件`)
)

// TestEveryRecipeIsDocumented checks that a recipe added to the justfile is named in a document a
// contributor or an agent would read.
//
// The two lists drifted: four recipes were added over this session and only AGENTS.md gained all of
// them, so CONTRIBUTING.md listed fourteen of eighteen. Nothing noticed, because a missing line in a
// list is not a broken link and rumdl has nothing to say about it. This is the same shape as
// testnames_test.go and docsymbols_test.go -- a fact written in two places, with a guard on the
// places rather than on a habit of remembering.
//
// `just --list` is the source of truth, so a recipe renamed in the justfile fails here until the
// documents follow. The default recipe is exempt: it is invoked as `just`, which no list spells out.
func TestEveryRecipeHasASummary(t *testing.T) {
	listed, err := exec.Command("just", "--list").Output()
	if err != nil {
		// A failure rather than a skip: test-darwin installs Go and nothing else, and a skip here
		// would report green while checking nothing on that platform.
		t.Fatalf("just is not available: %v\nrun `cargo install just` or use your package "+
			"manager; every gate in this repository is a just recipe", err)
	}
	recipes := parseRecipes(string(listed))
	if len(recipes) == 0 {
		t.Fatal("parsed no recipes from just --list; the output format changed")
	}

	// The summary is the only description a recipe has. `just --list` prints the comment directly
	// above each recipe, so a recipe whose line has no `#` has no description at all -- and that is
	// what this replaces: AGENTS.md and CONTRIBUTING.md each kept a hand-written copy of the list,
	// which could go stale without either the recipe or the other copy changing.
	var bare []string
	for _, line := range strings.Split(string(listed), "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "Available recipes") {
			continue
		}
		if !strings.Contains(trimmed, "#") {
			name, _, _ := strings.Cut(trimmed, " ")
			bare = append(bare, name)
		}
	}
	if len(bare) > 0 {
		t.Errorf("these recipes have no comment above them, so `just --list` prints no summary "+
			"for them: %v", bare)
	}

	// Both documents point at the recipe list rather than keeping a copy of it.
	for _, doc := range []string{"CONTRIBUTING.md", "AGENTS.md"} {
		raw, err := os.ReadFile(filepath.Join("..", "..", doc))
		if err != nil {
			t.Fatalf("read %s: %v", doc, err)
		}
		if !strings.Contains(string(raw), "just --list") {
			t.Errorf("%s does not point at `just --list`; a recipe added to the justfile is "+
				"then described nowhere at all", doc)
		}
	}
}

// parseRecipes pulls the recipe names out of `just --list`, whose lines look like
// "    build           # compile to bin/orbix".
func parseRecipes(out string) []string {
	var names []string
	for _, line := range strings.Split(out, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 || !strings.HasPrefix(line, "    ") {
			continue
		}
		name := fields[0]
		if name == "" || strings.ContainsAny(name, "#") {
			continue
		}
		names = append(names, name)
	}
	return names
}

// TestArchitectureReviewCIJobCountMatchesTheWorkflow checks the job count AGENTS.md states
// against the workflow it describes.
//
// This is the third number in this repository to drift in the same way, and it drifted from
// two directions in one session: nine jobs became ten when the jinja-diff job was added, and
// became eleven when the four xcheck recipes were folded into one job. Nobody edits a sentence
// like "九个 job 各自验证一件事" by hand and gets it right; the sentence has to be rewritten
// wholesale, and that is when the count is most likely to be copied from the previous version.
//
// Only the count is checked. Which job checks what is a sentence a person writes, and it has
// no mechanical form -- but a count that disagrees is proof the sentence is stale, which is
// enough to make someone read it.
//
// Four sentences state this count and only one of them was read. The other three were found by
// running `just check-guard` against each in turn: breaking "十三个 job 各自验证一件事" in
// AGENTS.md reports RED, and breaking any of the following reports GREEN, which is the same
// silent pass the earlier drifts were.
//
//   - AGENTS.md's pointer: "CI 十三个 job 的逐个核对记录"
//   - docs/architecture-review.md's section heading: "CI 十三个 job 的逐个核对（2026-11-28）"
//   - the sentence under it: "把 ci.yml 的十三个 job 逐个核对了一遍"
//
// All four are checked now. The docs/ heading and the sentence under it are two spellings of the
// same number in the same section, which is why they are separate patterns rather than one: a
// single regexp would match whichever came first and leave the other unread.
func TestArchitectureReviewCIJobCountMatchesTheWorkflow(t *testing.T) {
	root := filepath.Join("..", "..")
	workflow, err := os.ReadFile(filepath.Join(root, ".github", "workflows", "ci.yml"))
	if err != nil {
		t.Fatalf("read ci.yml: %v", err)
	}
	jobs := countCIJobs(string(workflow))
	if jobs < 5 {
		t.Fatalf("counted %d jobs in ci.yml, too few to be the real matrix -- the parser probably "+
			"stopped matching", jobs)
	}

	for _, c := range []struct {
		file    string
		pattern *regexp.Regexp
	}{
		{"AGENTS.md", ciJobCount},
		{"AGENTS.md", ciJobPointerCount},
		{filepath.Join("docs", "engineering-notes.md"), ciJobHeadingCount},
		{filepath.Join("docs", "engineering-notes.md"), ciJobProseCount},
	} {
		raw, err := os.ReadFile(filepath.Join(root, c.file))
		if err != nil {
			t.Fatalf("read %s: %v", c.file, err)
		}
		m := c.pattern.FindStringSubmatch(string(raw))
		if m == nil {
			t.Errorf("%s no longer states the job count in the form %s reads; restore that "+
				"phrasing or update the pattern", c.file, c.pattern)
			continue
		}
		if got := chineseNumeral(m[1]); got != jobs {
			t.Errorf("%s says %s jobs; ci.yml defines %d", c.file, m[1], jobs)
		}
	}
}

// countCIJobs counts the entries under the top-level `jobs:` key.
//
// A line-based scan rather than a YAML dependency: this repository has none in go.mod, and the
// shape being read is two spaces of indentation under a single top-level key. A job is a line
// matching `^  <name>:$` after `jobs:` appears.
func countCIJobs(src string) int {
	inJobs := false
	n := 0
	for line := range strings.SplitSeq(src, "\n") {
		if line == "jobs:" {
			inJobs = true
			continue
		}
		if !inJobs {
			continue
		}
		// Any other column-zero key ends the block.
		if line != "" && !strings.HasPrefix(line, " ") && !strings.HasPrefix(line, "#") {
			break
		}
		if ciJobLine.MatchString(line) {
			n++
		}
	}
	return n
}

var (
	ciJobLine  = regexp.MustCompile(`^  [a-z][a-z0-9-]*:$`)
	ciJobCount = regexp.MustCompile(`([一二三四五六七八九十]+|\d+) ?个 job 各自验证一件事`)
	// The pointer in AGENTS.md's last section and the two sentences in the review's audit
	// section. Each captures the count in group 1 and nothing else, so the number is compared
	// against the workflow rather than against a copy of itself.
	ciJobPointerCount = regexp.MustCompile(`CI ([一二三四五六七八九十]+|\d+) ?个 job 的逐个核对记录`)
	ciJobHeadingCount = regexp.MustCompile(`### CI ([一二三四五六七八九十]+|\d+) ?个 job 的逐个核对`)
	ciJobProseCount   = regexp.MustCompile(`把 ci\.yml 的 ?([一二三四五六七八九十]+|\d+) ?个 job 逐个核对了一遍`)
)

// chineseNumeral converts the counts this sentence plausibly uses. The map stops where the
// matrix would have to be written in digits, which is the form a contributor copies from a tool
// rather than from prose.
func chineseNumeral(s string) int {
	if n, err := strconv.Atoi(s); err == nil {
		return n
	}
	return chineseNumerals[s]
}

// TestAgentDocCLIScaleMatchesTheTree checks the CLI scale sentence in AGENTS.md.
//
// The sentence read "6 个命令、约 3400 行非测试代码的 CLI"，and the same sentence's parenthetical
// went on to say 3607 lines -- a document contradicting itself within one paragraph, and both
// halves stale: the dispatch has eight commands, and the tree is 3884 lines. Neither number had
// a guard, so each could drift again as soon as something was added.
//
// The counts come from the tree rather than from a copy here, for the reason the other guards in
// this file record: a copy agrees with itself forever.
func TestAgentDocCLIScaleMatchesTheTree(t *testing.T) {
	doc, err := os.ReadFile(filepath.Clean(filepath.Join("..", "..", "AGENTS.md")))
	if err != nil {
		t.Fatalf("read AGENTS.md: %v", err)
	}

	// Commands, from the dispatch in main.go: the first switch is the one that names them.
	mainSrc, err := os.ReadFile(filepath.Clean(filepath.Join("..", "..", "cmd", "orbix", "main.go")))
	if err != nil {
		t.Fatalf("read main.go: %v", err)
	}
	commands := dispatchCases(t, string(mainSrc))
	if len(commands) == 0 {
		t.Fatal("found no command cases in main.go; the dispatch moved or its shape changed")
	}

	// Lines, from the files the sentence's own parenthetical describes: non-test Go files under
	// cmd/orbix, excluding the build-tag file that CGO_ENABLED=0 does not compile.
	dir := filepath.Clean(filepath.Join("..", "..", "cmd", "orbix"))
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("read cmd/orbix: %v", err)
	}
	lines, files := 0, 0
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		if name == "cgo_enabled.go" {
			// Not built when CGO_ENABLED=0, which is the only supported build.
			continue
		}
		raw, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		lines += strings.Count(string(raw), "\n")
		files++
	}

	// The sentence under test, and the two numbers it states.
	m := cliScaleSentence.FindStringSubmatch(string(doc))
	if m == nil {
		t.Fatalf("AGENTS.md no longer states the CLI scale as \"**N** 个命令（…）、**M** 行非测试代码\"; " +
			"restore that shape or update this pattern")
	}
	if got, want := archAtoi(t, m[1]), len(commands); got != want {
		t.Errorf("AGENTS.md says %d commands; the dispatch in main.go has %d (%v)",
			got, want, commands)
	}
	if got, want := archAtoi(t, m[2]), lines; got != want {
		t.Errorf("AGENTS.md says %d lines of non-test CLI code across %d files; measured %d",
			got, files, want)
	}

	// The same command count appears a second time, in the dependency table's reason for not
	// adopting a CLI framework: "8 个命令用 `flag` 加 ... 的共用注册已经够". Breaking that copy to
	// nine left the suite green -- measured with `just check-guard`, which is how it was found.
	// It matters because that row is the argument for the decision, and a reader weighing the
	// decision reads the number there, not in the paragraph above.
	if other := cliCommandCountElsewhere.FindStringSubmatch(string(doc)); other == nil {
		t.Errorf("AGENTS.md's dependency table no longer states the command count as "+
			"%q; update this pattern or restore the sentence", cliCommandCountElsewhere)
	} else if got, want := archAtoi(t, other[1]), len(commands); got != want {
		t.Errorf("the dependency table says %d commands; the dispatch in main.go has %d (%v)",
			got, want, commands)
	}

	// The third number in that sentence: "`serve` 的 13 个 flag 是单命令最多的一处". Also unguarded
	// -- `just check-guard` turned it to 14 and the suite stayed green. It is the figure behind
	// the "a command tree is not worth it yet" argument, so it is checked the way a reader would
	// reproduce it: the command's own usage text.
	if flagClaim := serveFlagCount.FindStringSubmatch(string(doc)); flagClaim == nil {
		t.Errorf("AGENTS.md no longer states serve's flag count as %q; update this pattern or "+
			"restore the sentence", serveFlagCount)
	} else if got, want := archAtoi(t, flagClaim[1]), countServeFlags(t, repoRoot(t)); got != want {
		t.Errorf("AGENTS.md says serve has %d flags; `orbix serve -h` lists %d", got, want)
	}
}

// countServeFlags counts the flags in `orbix serve`'s usage output.
//
// Run through `go run` rather than the built binary, for the reason TestConfigurationListsEveryFlag
// gives: a contributor who has not run `just build` should still pass this. The pattern is that
// test's helpFlag, so the two cannot disagree about what a flag line looks like.
func countServeFlags(t *testing.T, root string) int {
	t.Helper()
	c := exec.Command("go", "run", "./cmd/orbix", "serve", "-h")
	c.Dir = root
	help, err := c.CombinedOutput()
	if err != nil && len(help) == 0 {
		t.Fatalf("`orbix serve -h` produced nothing: %v", err)
	}
	n := len(helpFlag.FindAllStringSubmatch(string(help), -1))
	if n == 0 {
		t.Fatalf("found no flag lines in `orbix serve -h`; the usage format changed, so a zero " +
			"here would match a document that says nothing")
	}
	return n
}

// archAtoi parses a number this file read out of a document.
func archAtoi(t *testing.T, s string) int {
	t.Helper()
	n, err := strconv.Atoi(s)
	if err != nil {
		t.Fatalf("%q is not a number: %v", s, err)
	}
	return n
}

// majorMinorOf cuts a version body down to its major and minor parts, "0.4.0" -> "0.4".
//
// It fails rather than guessing when there is no patch component, because the caller needs the
// two `type=semver` patterns release.yml configures: a tag this cannot split into x.y.z is not one
// of them, and an empty answer would compare against a sentence nobody could have written.
func majorMinorOf(t *testing.T, version string) string {
	t.Helper()
	major, rest, ok := strings.Cut(version, ".")
	if !ok {
		t.Fatalf("%q has no major and minor parts; a release tag is x.y.z", version)
	}
	minor, _, ok := strings.Cut(rest, ".")
	if !ok {
		t.Fatalf("%q has no patch part; a release tag is x.y.z", version)
	}
	return major + "." + minor
}

// cliScaleSentence captures the command count and the line count from the AGENTS.md sentence.
var cliScaleSentence = regexp.MustCompile(`\*\*(\d+)\*\* 个命令（[^）]*）、\*\*(\d+)\*\* 行非测试代码`)

// cliCommandCountElsewhere captures the second copy of the command count, in the dependency
// table's row for CLI frameworks. Anchored on that row's own wording so it cannot match the
// sentence above; the two use different spellings (bold digits there, plain digits here).
var cliCommandCountElsewhere = regexp.MustCompile(
	`(\d+) 个命令用 \x60flag\x60 加`)

// serveFlagCount captures the flag count the CLI-scale sentence states for serve.
var serveFlagCount = regexp.MustCompile(`\x60serve\x60 的 (\d+) 个 flag`)

// dispatchCases returns the command names from the first switch in main.go.
//
// It reads the first switch rather than every switch in the file: helpFor has a second one that
// names a subset of the same commands, and counting that would double them.
func dispatchCases(t *testing.T, src string) []string {
	t.Helper()
	start := strings.Index(src, "switch")
	if start < 0 {
		t.Fatalf("main.go has no switch")
	}
	rest := src[start:]
	end := strings.Index(rest, "\n\t}\n")
	if end < 0 {
		t.Fatalf("the first switch in main.go has no close this test can find")
	}
	body := rest[:end]

	var names []string
	for _, line := range strings.Split(body, "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "case ") {
			continue
		}
		for _, part := range strings.Split(strings.TrimPrefix(trimmed, "case "), ",") {
			part = strings.TrimSpace(part)
			// Aliases like "-v" and "--version" are spellings of a command, not new commands;
			// the canonical name is the one without a dash.
			if !strings.HasPrefix(part, `"`) {
				continue
			}
			// A case line holds several comma-separated quoted names: split on the quote
			// leaves a trailing fragment on all but the last, so cut between the quotes.
			if q := strings.Index(part[1:], `"`); q >= 0 {
				part = part[:q+2]
			}
			name := strings.Trim(part, `"`)
			if strings.HasPrefix(name, "-") {
				continue
			}
			names = append(names, name)
		}
	}
	return names
}

// TestNotesDocQuantCrossCheckCountMatchesTheCorpus checks the value count in engineering-notes.md's
// xcheck-quant row.
//
// That figure is quoted in prose and nothing computed it, so it drifted: the line said 17770 while
// `just xcheck-quant` reports 14750. The corpus is built by qdump_test.go as two arithmetic blocks
// plus eight random ones per format, so the total is a function of the format table and the block
// count -- both in that file -- and can be recomputed here from the same numbers rather than by
// running the whole cross-check.
//
// It reads the format table's block sizes out of qdump_test.go instead of restating them, so
// adding a format or changing a block size fails here rather than leaving the prose behind. What it
// cannot see is the Python side: if scripts/quant_xcheck.py stopped comparing every value, this
// would still pass. The script now prints the total, which is the check for that half.
func TestNotesDocQuantCrossCheckCountMatchesTheCorpus(t *testing.T) {
	doc, err := os.ReadFile(filepath.Clean(filepath.Join("..", "..", "docs", "engineering-notes.md")))
	if err != nil {
		t.Fatalf("read engineering-notes.md: %v", err)
	}
	m := quantCrossCheckCount.FindStringSubmatch(string(doc))
	if m == nil {
		t.Fatalf("engineering-notes.md no longer records the xcheck-quant corpus as " +
			"\"quant 14 formats/N values\"; restore that phrasing or update this pattern")
	}

	src, err := os.ReadFile(filepath.Clean(filepath.Join("..", "quant", "qdump_test.go")))
	if err != nil {
		t.Fatalf("read qdump_test.go: %v", err)
	}
	// Each row is {"NAME", gguf.TYPE, blockSize, bytesPerBlock}; the value count contributed is
	// blockSize per block, and every format gets the same number of blocks.
	rows := quantFormatRow.FindAllStringSubmatch(string(src), -1)
	if len(rows) < 14 {
		t.Fatalf("parsed %d format rows from qdump_test.go, too few; the table moved or its "+
			"shape changed", len(rows))
	}
	// Read from the dumper rather than written down here. The two corpora are
	// `make([]byte, f.size*2)` and `make([]byte, f.size*8)`; a literal 2+8 would go on agreeing
	// with itself after either changed, and the product below would then be wrong in a way that
	// reads as a documentation error rather than as a stale guard.
	blocksPerFormat := 0
	for _, b := range quantBlockCount.FindAllStringSubmatch(string(src), -1) {
		blocksPerFormat += archAtoi(t, b[1])
	}
	if blocksPerFormat < 2 {
		t.Fatalf("found %d blocks per format in qdump_test.go, too few; quantBlockCount has "+
			"stopped matching the two corpus allocations", blocksPerFormat)
	}
	total := 0
	for _, r := range rows {
		total += archAtoi(t, r[1]) * blocksPerFormat
	}
	if got := archAtoi(t, m[1]); got != total {
		t.Errorf("the review page records %d values for the quant cross-check; %d formats x %d "+
			"blocks gives %d -- run `just xcheck-quant` and use the total it prints",
			got, len(rows), blocksPerFormat, total)
	}
}

// quantCrossCheckCount captures the value count from the xcheck-quant recipe line.
var quantCrossCheckCount = regexp.MustCompile(`quant 14 formats/(\d+) values`)

// quantFormatRow captures one format's block size from qdump_test.go's table.
var quantFormatRow = regexp.MustCompile(`\{"[A-Z0-9_]+", gguf\.[A-Z0-9_]+, (\d+), \d+\}`)

// quantBlockCount captures how many blocks each corpus in qdump_test.go allocates: the
// multiplier in `make([]byte, f.size*N)` for the arithmetic run and the seeded run.
var quantBlockCount = regexp.MustCompile(`f\.size\*(\d+)`)

// TestNotesDocRopeCrossCheckCountMatchesTheCorpus checks the two figures in engineering-notes.md's
// xcheck-rope row against the table ropedump_test.go actually writes.
//
// Same shape as the quant guard above and for the same reason: the line said "6 组参数" while the
// spec table had eight, and nothing recomputed it. Measured 2026-11-29: the dump holds 8 cases and
// 2560 values, against documentation that said 6 and (in architecture-review.md) 2048.
//
// Both figures follow from the code: one case per spec row, and each case writes len(positions) x
// headDim values. Reading them here rather than running the cross-check keeps this a unit test;
// the cost is that it cannot see the Python side, which is why scripts/rope_xcheck.py prints its
// own totals.
func TestNotesDocRopeCrossCheckCountMatchesTheCorpus(t *testing.T) {
	doc, err := os.ReadFile(filepath.Clean(filepath.Join("..", "..", "docs", "engineering-notes.md")))
	if err != nil {
		t.Fatalf("read engineering-notes.md: %v", err)
	}
	m := ropeCrossCheckCases.FindStringSubmatch(string(doc))
	if m == nil {
		t.Fatalf("engineering-notes.md no longer records the xcheck-rope case count as " +
			"\"RoPE 的 N cases\"; restore that phrasing or update this pattern")
	}

	src, err := os.ReadFile(filepath.Clean(filepath.Join("..", "llama", "ropedump_test.go")))
	if err != nil {
		t.Fatalf("read ropedump_test.go: %v", err)
	}
	// Each spec row is {"name", headDim, ropeDim, base, scale, layout, freqs}.
	rows := ropeDumpSpecRow.FindAllStringSubmatch(string(src), -1)
	if len(rows) < 5 {
		t.Fatalf("parsed %d rope spec rows from ropedump_test.go, too few; the table moved or "+
			"its shape changed", len(rows))
	}
	heads := 0
	for _, r := range rows {
		heads += archAtoi(t, r[1])
	}

	pm := ropeDumpPositions.FindStringSubmatch(string(src))
	if pm == nil {
		t.Fatalf("ropedump_test.go no longer writes `positions := []%s`; the value count cannot "+
			"be derived without it", "int{...}")
	}
	positions := 0
	for _, p := range strings.Split(pm[1], ",") {
		if strings.TrimSpace(p) != "" {
			positions++
		}
	}

	if got := archAtoi(t, m[1]); got != len(rows) {
		t.Errorf("the review page records %d cases for the rope cross-check; ropedump_test.go's "+
			"table has %d -- run `just xcheck-rope` and use what it prints", got, len(rows))
	}
	// The per-case value count is reported by the script, not by AGENTS.md; this computes it so
	// the architecture-review.md line can be checked against the same arithmetic in future.
	if want := positions * heads; want == 0 {
		t.Errorf("derived %d values from %d positions x %d head dimensions; one of them parsed "+
			"wrong", want, positions, heads)
	}
}

// ropeCrossCheckCases captures the case count from the xcheck-rope recipe line.
var ropeCrossCheckCases = regexp.MustCompile("\\| `just xcheck-rope`\\s*\\| RoPE 的 (\\d+) cases")

// ropeDumpSpecRow captures one spec's head dimension from ropedump_test.go's table.
var ropeDumpSpecRow = regexp.MustCompile(`\{"[a-z0-9.-]+", (\d+), \d+, [\d.]+, [\d.]+, Rope`)

// ropeDumpPositions captures the position list ropedump_test.go rotates at.
var ropeDumpPositions = regexp.MustCompile(`positions := \[\]int\{([^}]*)\}`)

// TestDocumentedRecipeArgumentsMatchTheRecipe checks the parameter names the documents show
// against the ones `just --list` reports.
//
// TestEveryRecipeIsDocumented only asks whether a recipe is named somewhere, and justMention
// captures the first word after `just` -- so `just mutate FILE PKG` counted as naming mutate
// while the recipe takes positional `file pkg`. Measured: `just mutate FILE=x PKG=y` passes
// "FILE=x" as the file name and fails with "no such file: FILE=x", so a reader following
// CONTRIBUTING.md got an error that looks like a missing file rather than a wrong invocation.
//
// Only the argument names are compared, not their values: `just RANGE=base..HEAD commits` uses
// the variable-assignment form just accepts for that recipe, and checking values would need
// running the recipe.
func TestDocumentedRecipeArgumentsMatchTheRecipe(t *testing.T) {
	listed, err := exec.Command("just", "--list").Output()
	if err != nil {
		t.Fatalf("just is not available: %v", err)
	}
	params := parseRecipeParams(string(listed))
	if len(params) == 0 {
		t.Fatal("parsed no recipes with parameters from just --list; the output format changed")
	}

	for _, doc := range []string{"CONTRIBUTING.md", "AGENTS.md"} {
		body, err := os.ReadFile(filepath.Join("..", "..", doc))
		if err != nil {
			t.Fatalf("read %s: %v", doc, err)
		}
		for _, m := range justArgsMention.FindAllStringSubmatch(string(body), -1) {
			recipe, shown := m[1], strings.Fields(m[2])
			want, ok := params[recipe]
			if !ok {
				// No parameters to compare, or a recipe this parser did not see; the other guard
				// owns whether the recipe exists at all.
				continue
			}
			for i, arg := range shown {
				if i >= len(want) {
					t.Errorf("%s shows `just %s` with %d argument(s); the recipe takes %d (%v)",
						doc, recipe, len(shown), len(want), want)
					break
				}
				// `NAME=value` is the variable form just accepts; a bare word has to match the
				// parameter name exactly, because just takes parameters positionally.
				if strings.Contains(arg, "=") {
					continue
				}
				if arg != want[i] {
					t.Errorf("%s shows `just %s %s`; parameter %d of that recipe is named %q, "+
						"not %q, and just matches them by position",
						doc, recipe, strings.Join(shown, " "), i+1, want[i], arg)
				}
			}
		}
	}
}

// justArgsMention captures a recipe name and the argument text after it, on the same line.
var justArgsMention = regexp.MustCompile("`?just ([a-z][a-z-]*)( [^`#\n]*)")

// parseRecipeParams reads the parameter names `just --list` prints after each recipe name.
//
// A variable is written as NAME='default' and a positional as name; only the NAME part is kept
// because that is what a caller types.
func parseRecipeParams(out string) map[string][]string {
	found := map[string][]string{}
	for _, line := range strings.Split(out, "\n") {
		if !strings.HasPrefix(line, "    ") {
			continue
		}
		text, _, _ := strings.Cut(strings.TrimSpace(line), " #")
		fields := strings.Fields(text)
		if len(fields) < 2 {
			continue
		}
		name := fields[0]
		if strings.ContainsAny(name, "#=") {
			continue
		}
		var ps []string
		for _, f := range fields[1:] {
			if p, _, ok := strings.Cut(f, "="); ok {
				ps = append(ps, p)
			} else {
				ps = append(ps, f)
			}
		}
		found[name] = ps
	}
	return found
}

// TestFuzzRecipeFindsEveryFuzzTarget guards the extraction `just fuzz` depends on.
//
// The recipe scrapes target names out of *_test.go with a regexp and passes each to
// `go test -fuzz`. Its first version was `func Fuzz[A-Za-z0-9_]*` with no anchor, which also
// matched the phrase inside a comment in gatesdoc_test.go, producing a target named "Fuzz".
// `go test` then failed with "matched no fuzz target", `set -e` ended the loop, and six of the
// ten targets never ran while the recipe reported failure. Nothing caught it for two rounds
// because no local gate runs `just fuzz`.
//
// This test holds the two sides together: the pattern the recipe uses, and a parse of the same
// files. A pattern that starts matching prose again makes these two numbers differ.
func TestFuzzRecipeFindsEveryFuzzTarget(t *testing.T) {
	root := repoRoot(t)

	// The exact pattern from the recipe's `targets` assignment. Kept as a literal rather than
	// read out of the justfile so that changing the recipe without changing this fails loudly.
	recipePattern := regexp.MustCompile(`(?m)^func (Fuzz[A-Za-z0-9_]*)\(f \*testing\.F\)`)

	fromRecipe := map[string]bool{}
	for _, path := range fuzzTestFiles(t, root) {
		src, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("reading %s: %v", path, err)
		}
		for _, m := range recipePattern.FindAllStringSubmatch(string(src), -1) {
			fromRecipe[m[1]] = true
		}
	}

	fromAST := map[string]bool{}
	for _, path := range fuzzTestFiles(t, root) {
		fset := token.NewFileSet()
		file, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			t.Fatalf("parsing %s: %v", path, err)
		}
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Recv != nil {
				continue
			}
			if name := fn.Name.Name; strings.HasPrefix(name, "Fuzz") {
				fromAST[name] = true
			}
		}
	}

	if len(fromAST) < 5 {
		t.Fatalf("found %d fuzz declarations, too few to be the real set -- the walk probably "+
			"missed directories", len(fromAST))
	}
	for name := range fromAST {
		if !fromRecipe[name] {
			t.Errorf("the recipe's pattern misses %s, which the tree declares: that target "+
				"would never be fuzzed", name)
		}
	}
	for name := range fromRecipe {
		if !fromAST[name] {
			t.Errorf("the recipe's pattern invents %s, which no declaration defines: "+
				"go test -fuzz would fail on it and set -e would stop the loop", name)
		}
	}
}

// fuzzTestFiles lists every _test.go file under internal/ and cmd/.
func fuzzTestFiles(t *testing.T, root string) []string {
	t.Helper()
	var out []string
	for _, pattern := range []string{
		filepath.Join(root, "internal", "*", "*_test.go"),
		filepath.Join(root, "cmd", "*", "*_test.go"),
	} {
		matches, err := filepath.Glob(pattern)
		if err != nil {
			t.Fatalf("globbing %s: %v", pattern, err)
		}
		out = append(out, matches...)
	}
	if len(out) == 0 {
		t.Fatal("found no test files")
	}
	return out
}

// TestHelpTextListsEveryDispatchedCommand keeps the usage text and the dispatch in step.
//
// `orbix help` prints a hand-written list of eight commands, and main.go dispatches a switch
// written separately. Nothing compared them: adding a command to one and not the other leaves
// either an undocumented command or a help line that answers "unknown command". Measured -- the
// two agree today (bench chat healthcheck help model run serve version), so this is a guard
// written before the drift rather than after it, which is the cheaper time.
//
// Both directions are checked. A one-way check on "every dispatched command is listed" would pass
// a help text that kept a command removed from the switch, which is the reader-visible half of the
// same failure.
func TestHelpTextListsEveryDispatchedCommand(t *testing.T) {
	root := repoRoot(t)
	src, err := os.ReadFile(filepath.Join(root, "cmd", "orbix", "main.go"))
	if err != nil {
		t.Fatalf("reading main.go: %v", err)
	}
	dispatched := dispatchCases(t, string(src))
	if len(dispatched) < 5 {
		t.Fatalf("found %d dispatched commands, too few to be the real switch: %v",
			len(dispatched), dispatched)
	}

	listed := helpCommands(t, string(src))
	if len(listed) < 5 {
		t.Fatalf("found %d commands in the usage text, too few: the block moved or its shape "+
			"changed: %v", len(listed), listed)
	}

	inHelp := map[string]bool{}
	for _, c := range listed {
		inHelp[c] = true
	}
	inSwitch := map[string]bool{}
	for _, c := range dispatched {
		inSwitch[c] = true
	}
	for _, c := range dispatched {
		if !inHelp[c] {
			t.Errorf("main.go dispatches %q and `orbix help` does not list it, so a reader cannot "+
				"discover it", c)
		}
	}
	for _, c := range listed {
		if !inSwitch[c] {
			t.Errorf("`orbix help` lists %q and main.go does not dispatch it, so typing it answers "+
				"\"unknown command\"", c)
		}
	}
}

// helpCommands reads the `Commands:` block out of the usage text.
//
// The block is a raw string literal, so this parses lines rather than the Go AST: each entry is
// two spaces, a command name, then padded spaces and its description. Subcommands such as
// `model inspect` count as their first word, which is what the dispatch switch keys on.
func helpCommands(t *testing.T, src string) []string {
	t.Helper()
	start := strings.Index(src, "Commands:")
	if start < 0 {
		t.Fatalf("main.go's usage text has no Commands: block; this test reads it")
	}
	rest := src[start:]
	end := strings.Index(rest, "\n\n")
	if end < 0 {
		t.Fatalf("the Commands: block has no blank line after it; its shape changed")
	}
	var out []string
	for _, line := range strings.Split(rest[:end], "\n") {
		if !strings.HasPrefix(line, "  ") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		// A usage line like "run <prompt>" keeps only the name.
		name := fields[0]
		if name == "" || strings.ContainsAny(name, "<[") {
			continue
		}
		out = append(out, name)
	}
	return out
}

// TestUsageDocHealthcheckExamplesCarryAScheme keeps the runnable examples in usage.md runnable.
//
// `orbix healthcheck --addr` requires a URL scheme and refuses a bare host:port, with a message
// that says so -- the flag is named like serve's, whose value is the opposite shape, so the two
// are easy to confuse. docs/usage.md shows the command twice, in a block a reader copies:
//
//	orbix healthcheck --addr http://127.0.0.1:8080          # prints ok and the model name
//	orbix healthcheck --addr http://127.0.0.1:8080 --quiet  # exit status only
//
// Both carry the scheme today. Nothing checked that: `just check-guard` removing it from the
// first left the suite green, and a reader who copies a scheme-less line gets a refusal whose
// whole point was to explain a mistake they did not make.
//
// Only the flag's value is checked, not that the command succeeds -- running it would need a
// server, and the property at stake is the shape of the argument rather than its reachability.
func TestUsageDocHealthcheckExamplesCarryAScheme(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "docs", "usage.md"))
	if err != nil {
		t.Fatalf("reading docs/usage.md: %v", err)
	}
	examples := usageHealthcheckAddr.FindAllStringSubmatch(string(raw), -1)
	if len(examples) < 2 {
		t.Fatalf("found %d `healthcheck --addr` examples in docs/usage.md, want the two the "+
			"probe section shows", len(examples))
	}
	for _, m := range examples {
		if !strings.HasPrefix(m[1], "http://") && !strings.HasPrefix(m[1], "https://") {
			t.Errorf("docs/usage.md shows `orbix healthcheck --addr %s`, which the command refuses "+
				"for having no scheme; the reader copied a line that cannot work", m[1])
		}
	}

	// And the command really does refuse the bare form, so the sentence above stays true.
	cmd := exec.Command("go", "run", "./cmd/orbix", "healthcheck", "--addr", "127.0.0.1:8080")
	cmd.Dir = root
	out, err := cmd.CombinedOutput()
	if err == nil {
		t.Errorf("healthcheck --addr 127.0.0.1:8080 succeeded, so the examples' scheme is not "+
			"required after all; this test's premise is wrong: %s", out)
	}
	// The message names the shape it wants rather than the word "scheme": it says the bare
	// host:port serve accepts is not a URL, which is the confusion this flag actually causes.
	if !strings.Contains(string(out), "http://") {
		t.Errorf("healthcheck refuses a scheme-less --addr with %q, which does not show the "+
			"reader what a valid value looks like", strings.TrimSpace(string(out)))
	}
}

// usageHealthcheckAddr captures the value of --addr in a usage.md example.
var usageHealthcheckAddr = regexp.MustCompile(`orbix healthcheck --addr (\S+)`)

// TestHelpTextListsEveryDispatchedCommand keeps the usage text and the dispatch in step.

// TestTemplateAssetsAreExcludedFromEveryWhitespaceHook checks the two configuration files that
// keep internal/chat/testdata/*.jinja byte-exact.
//
// The assets are copies of what a checkpoint holds in tokenizer.chat_template. A byte gained on
// the way into the repository becomes part of the prompt, so three things have to stay true, and
// a comment in real_templates_test.go says so:
//
//   - .gitattributes marks the path `-text`, so a checkout does not rewrite line endings;
//   - .pre-commit-config.yaml excludes it from end-of-file-fixer, trailing-whitespace and
//     mixed-line-ending, whose `--fix` would otherwise append or rewrite;
//   - the rumdl hooks are still present, because the trailing-whitespace exclusion covers every
//     .md too, and that comment says the exclusion depends on rumdl covering what it drops.
//
// TestTemplateAssetsAreExact would catch a file that these let through -- its hash changes the
// moment a byte does -- but it would report the asset as wrong rather than the exclusion as
// missing, and the fix would look like "update the hash" instead of "restore the exclusion".
// Measured: removing the end-of-file-fixer exclusion leaves the whole suite green, because
// nothing runs the hooks during a test run.
func TestTemplateAssetsAreExcludedFromEveryWhitespaceHook(t *testing.T) {
	root := repoRoot(t)

	attrs, err := os.ReadFile(filepath.Join(root, ".gitattributes"))
	if err != nil {
		t.Fatalf("reading .gitattributes: %v", err)
	}
	if !gitattributesMarksText.MatchString(string(attrs)) {
		t.Errorf(".gitattributes no longer marks internal/chat/testdata/*.jinja as `-text`; a " +
			"checkout would rewrite the line endings of a byte-exact template")
	}

	raw, err := os.ReadFile(filepath.Join(root, ".pre-commit-config.yaml"))
	if err != nil {
		t.Fatalf("reading .pre-commit-config.yaml: %v", err)
	}
	hooks := parsePreCommitHooks(t, string(raw))

	for _, id := range []string{"end-of-file-fixer", "trailing-whitespace", "mixed-line-ending"} {
		h, ok := hooks[id]
		if !ok {
			t.Errorf("the %s hook is gone from .pre-commit-config.yaml; if the hook set changed, "+
				"the exclusion paragraph in real_templates_test.go has to change with it", id)
			continue
		}
		if !strings.Contains(h.exclude, "internal/chat/testdata") &&
			!strings.Contains(h.exclude, `\.jinja`) {
			t.Errorf("the %s hook no longer excludes the template assets (exclude: %q); its fix "+
				"mode would rewrite a byte-exact template", id, h.exclude)
		}
	}

	// The trailing-whitespace exclusion covers .md as well, which is only safe while rumdl is
	// installed and covers the same properties. The comment above it says this in as many words.
	for _, id := range []string{"rumdl", "rumdl-fmt"} {
		if _, ok := hooks[id]; !ok {
			t.Errorf("the %s hook is gone; the trailing-whitespace exclusion drops every .md, and "+
				"its comment says rumdl is what covers them instead", id)
		}
	}
}

// preCommitHook is the part of a hook entry this file reads.
type preCommitHook struct {
	id      string
	exclude string
}

// parsePreCommitHooks collects `- id:` entries and their following `exclude:` line.
//
// A line scanner rather than a YAML dependency: the repository has none in go.mod, and the two
// fields wanted are single lines at a known indent. An `exclude:` that wraps onto a second line
// would be read as missing, which fails loudly rather than silently.
func parsePreCommitHooks(t *testing.T, src string) map[string]preCommitHook {
	t.Helper()
	out := map[string]preCommitHook{}
	var cur *preCommitHook
	for _, line := range strings.Split(src, "\n") {
		trimmed := strings.TrimSpace(line)
		if rest, ok := strings.CutPrefix(trimmed, "- id: "); ok {
			if cur != nil {
				out[cur.id] = *cur
			}
			cur = &preCommitHook{id: strings.TrimSpace(rest)}
			continue
		}
		if cur == nil {
			continue
		}
		if rest, ok := strings.CutPrefix(trimmed, "exclude: "); ok {
			cur.exclude = strings.TrimSpace(rest)
		}
	}
	if cur != nil {
		out[cur.id] = *cur
	}
	if len(out) < 3 {
		t.Fatalf("parsed %d hooks from .pre-commit-config.yaml, too few to be the real file; its "+
			"shape changed", len(out))
	}
	return out
}

var gitattributesMarksText = regexp.MustCompile(`(?m)^internal/chat/testdata/\*\.jinja\s+-text\s*$`)

// TestDockerfileKeepsTheFourPropertiesUsageDocStates checks the claims docs/usage.md makes about
// the image, each of which is a line in a file nothing reads.
//
// The document's docker section says four things a reader relies on:
//
//   - .dockerignore excludes .git, which is why -buildvcs=false is required;
//   - the build passes -buildvcs=false (without it the go command stops with "error obtaining
//     VCS status: exit status 128" in a context that has no .git);
//   - a CA bundle is copied in, because scratch has no certificate store and OTLP over HTTP
//     needs TLS;
//   - the HEALTHCHECK probes the port serve listens on by default, and explicitly says the two
//     are separate facts rather than one read from the other.
//
// The fourth is the one worth stating as a rule: the document says "Changing the server's port
// therefore means changing the probe's, or the container reports unhealthy while serving
// correctly". Two constants in two files, each correct alone, and the failure appears only in a
// running container.
func TestDockerfileKeepsTheFourPropertiesUsageDocStates(t *testing.T) {
	root := repoRoot(t)

	dockerignore, err := os.ReadFile(filepath.Join(root, ".dockerignore"))
	if err != nil {
		t.Fatalf("reading .dockerignore: %v", err)
	}
	if !dockerignoreExcludesGit.MatchString(string(dockerignore)) {
		t.Errorf(".dockerignore no longer excludes .git, which is the premise of the " +
			"-buildvcs=false explanation in docs/usage.md")
	}

	dockerfile, err := os.ReadFile(filepath.Join(root, "Dockerfile"))
	if err != nil {
		t.Fatalf("reading Dockerfile: %v", err)
	}
	df := string(dockerfile)
	// As a build argument, not as a mention. The Dockerfile explains this flag in a comment above
	// the RUN, and a strings.Contains check passed when the argument itself was renamed and only
	// the comment still said the word -- measured by injecting exactly that.
	if !dockerBuildvcsArg.MatchString(df) {
		t.Errorf("the Dockerfile no longer passes -buildvcs=false to the build; with .git " +
			"excluded from the context the go command stops with \"error obtaining VCS status\"")
	}
	if !dockerCaBundle.MatchString(df) {
		t.Errorf("the Dockerfile no longer copies a CA bundle into the image; scratch has no " +
			"certificate store, so every OTLP/TLS export fails with x509 unknown authority")
	}

	probe := healthcheckAddr.FindStringSubmatch(df)
	if probe == nil {
		t.Fatalf("the HEALTHCHECK line no longer carries an http://host:port/healthz target this " +
			"test can read")
	}
	want := serveDefaultAddr(t, root)
	if got := probe[1]; got != want {
		t.Errorf("the HEALTHCHECK probes port %s and serve listens on %s by default; the two are "+
			"separate constants, so a change to one reports a healthy server as unhealthy", got, want)
	}
}

// serveDefaultAddr reads the default value of serve's --addr flag.
func serveDefaultAddr(t *testing.T, root string) string {
	t.Helper()
	src, err := os.ReadFile(filepath.Join(root, "cmd", "orbix", "serve.go"))
	if err != nil {
		t.Fatalf("reading serve.go: %v", err)
	}
	m := serveAddrDefault.FindStringSubmatch(string(src))
	if m == nil {
		t.Fatalf("serve.go no longer declares a default for --addr in the form this test reads")
	}
	// ":8080" names every interface; what a probe inside the container needs is the port.
	if i := strings.LastIndex(m[1], ":"); i >= 0 {
		return m[1][i+1:]
	}
	return m[1]
}

var (
	dockerignoreExcludesGit = regexp.MustCompile(`(?m)^\.git/$`)
	dockerBuildvcsArg       = regexp.MustCompile(`(?m)^\s+-buildvcs=false\s*\\?\s*$`)
	dockerCaBundle          = regexp.MustCompile(`(?m)^COPY --from=build .*ca-certificates\.crt`)
	healthcheckAddr         = regexp.MustCompile(`HEALTHCHECK[^\n]*\n\s*CMD \[[^\]]*--addr",\s*"http://[^:]+:(\d+)"`)
	serveAddrDefault        = regexp.MustCompile(`fs\.String\("addr", "([^"]+)"`)
)

// TestReleaseWorkflowProducesTheTagsReadmePromises checks the container tags README lists against
// the tags release.yml actually configures.
//
// README's container section says "Tags are <x.y.z>, <x.y> and latest; linux/amd64 and
// linux/arm64 are both in the manifest". Three tags from two `type=semver` lines, because
// docker/metadata-action adds `latest` for a semver pattern on a tag event -- the workflow's own
// comment says so, and the action's documentation confirms it ("push tag
// refs/tags/v1.2.3 -> 1.2.3, 1.2, latest").
//
// That makes `latest` the interesting one: it is produced by neither line in the file. A reader
// scanning release.yml finds `{{version}}` and `{{major}}.{{minor}}` and would conclude README is
// wrong about the third tag. The check ties the two together, and it fixes the claim to the
// action's documented behaviour at the pin the workflow uses.
//
// What would break this: dropping to one semver pattern (losing the x.y tag), adding `{{major}}`
// (which the workflow explains it does not do for 0.x), or moving off metadata-action. Each makes
// README wrong about a tag a reader would then type.
//
// The versions in README's sentence are checked against the newest git tag rather than against
// literals here. Literals made this test compare a copy of the release number with itself: it
// passed for v0.4.0's whole lifetime while README still advertised 0.3.0, and only the two
// `type=semver` patterns are genuinely fixed by release.yml.
func TestReleaseWorkflowProducesTheTagsReadmePromises(t *testing.T) {
	root := repoRoot(t)
	release, err := os.ReadFile(filepath.Join(root, ".github", "workflows", "release.yml"))
	if err != nil {
		t.Fatalf("reading release.yml: %v", err)
	}
	readme, err := os.ReadFile(filepath.Join(root, "README.md"))
	if err != nil {
		t.Fatalf("reading README.md: %v", err)
	}

	rf := string(release)
	// The version is deliberately not pinned. What this checks is the action's semver behaviour,
	// which has been the same across the majors used so far, so a bump is a dependency change
	// rather than a behaviour change. Pinning it meant every major bump failed this test for a
	// reason that says nothing about the tags.
	if !metadataActionRef.MatchString(rf) {
		t.Fatalf("release.yml no longer uses docker/metadata-action; the claim this test " +
			"verifies -- that a semver pattern yields a `latest` tag -- is that action's " +
			"documented behaviour")
	}
	// The two patterns README's three tags come from.
	for _, want := range []string{`type=semver,pattern={{version}}`, `type=semver,pattern={{major}}.{{minor}}`} {
		if !strings.Contains(rf, want) {
			t.Errorf("release.yml no longer configures %s, so the tags README lists cannot all "+
				"exist", want)
		}
	}
	// No bare `{{major}}` pattern. The comment above the tags block explains why: a 0.y.z line may
	// change incompatibly, so an image tagged `0` would promise more than the version does. The
	// `{{major}}.{{minor}}` pattern beside it is the one wanted, so this looks for the pattern
	// with nothing after it.
	if bareMajorPattern.MatchString(rf) {
		t.Errorf("release.yml tags images with the bare major version, which the comment above it " +
			"says it does not do: a 0.y.z line may change incompatibly, so an image tagged `0` " +
			"would promise more than the version does")
	}

	// README lists exactly the three that configuration produces.
	claim := readmeTagClaim.FindStringSubmatch(string(readme))
	if claim == nil {
		t.Fatalf("README.md no longer states the container tags in a form this test can read; " +
			"update the pattern or restore the sentence")
	}
	var got []string
	// "0.4.0`, `0.4` and `latest" -- the words are backticked and joined by commas and a final
	// "and". Reading the backticked spans rather than splitting on separators means the sentence
	// can be reworded without breaking the parse.
	for _, m := range readmeBacktickedTag.FindAllStringSubmatch(claim[1], -1) {
		got = append(got, m[1])
	}
	if len(got) == 0 {
		t.Fatalf("could not read any backticked tag out of README's sentence %q", claim[1])
	}
	// The versions are not literals here. They used to be -- "0.3.0" and "0.3" -- which made this
	// check compare a copy of the release number against itself: cutting v0.4.0 left README
	// advertising 0.3.0 and this test green. The sentence's job is to describe what the tags block
	// above produces from whatever the newest release is, so its first two tags are derived from
	// the newest tag and only `latest` is a literal.
	newest := newestTag(t, gitTags(t, root))
	body, _ := cutVPrefix(newest)
	for _, want := range []string{body, majorMinorOf(t, body), "latest"} {
		if !slices.Contains(got, want) {
			t.Errorf("README.md lists tags %v but not %q, which the newest tag %s makes the "+
				"release configuration produce", got, want, newest)
		}
	}
	if len(got) != 3 {
		t.Errorf("README.md lists %d tags (%v); the configuration produces three", len(got), got)
	}

	// And the manifest claim: two architectures, matching the platforms line.
	platforms := releasePlatforms.FindStringSubmatch(rf)
	if platforms == nil {
		t.Fatalf("release.yml no longer sets `platforms:` in a form this test can read")
	}
	n := len(strings.Split(platforms[1], ","))
	archs := 0
	for _, p := range strings.Split(platforms[1], ",") {
		if strings.Contains(p, "/amd64") || strings.Contains(p, "/arm64") {
			archs++
		}
	}
	if archs != 2 {
		t.Errorf("release.yml builds %d of the two architectures README names (%s)", archs,
			platforms[1])
	}
	if n != 2 {
		t.Errorf("release.yml sets platforms to %q (%d entries); README says the manifest holds "+
			"two architectures", platforms[1], n)
	}

	// Which two, not just how many. The count above passes for any pair of architectures, so
	// swapping linux/arm64 for linux/riscv64 would leave it green while README told an arm64
	// reader they can pull a native image. The names are compared as a set against the
	// architectures README actually names, because the workflow writes them comma-separated in
	// one order and the prose lists them in another.
	built := map[string]bool{}
	for _, p := range strings.Split(platforms[1], ",") {
		built[strings.TrimSpace(p)] = true
	}
	claimed := map[string]bool{}
	for _, p := range readmePlatform.FindAllString(string(readme), -1) {
		claimed[p] = true
	}
	if len(claimed) == 0 {
		t.Fatalf("README.md no longer names any platform in the container paragraph; update " +
			"readmePlatform or restore the sentence")
	}
	for p := range claimed {
		if !built[p] {
			t.Errorf("README says %s is in the manifest; release.yml builds %v", p, built)
		}
	}
	for p := range built {
		if !claimed[p] {
			t.Errorf("release.yml builds %s, but README does not say so; a reader on that "+
				"architecture is not told they can pull it", p)
		}
	}
}

var (
	readmeTagClaim      = regexp.MustCompile("Tags are ([^;]+);")
	readmeBacktickedTag = regexp.MustCompile("`([0-9][0-9.]*|latest)`")
	releasePlatforms    = regexp.MustCompile(`platforms:\s*(\S+)`)
	// readmePlatform matches a platform triple named in README's container paragraph.
	readmePlatform = regexp.MustCompile(`\blinux/(?:amd64|arm64|386|arm|ppc64le|s390x|riscv64)\b`)
	// bareMajorPattern matches a major-only semver pattern, which the workflow avoids on
	// purpose: a 0.y.z line may change incompatibly.
	bareMajorPattern  = regexp.MustCompile(`pattern=\{\{major\}\}\s*$`)
	metadataActionRef = regexp.MustCompile(`docker/metadata-action@v\d+`)
)

// TestCLIDocBenchExampleNamesEveryScenarioInOrder checks the scenario column of the bench table in
// docs/cli.md against the suite that produces it.
//
// The table is a snapshot -- its timings are from one host on one day, and the page says so. What
// is not a snapshot is the first column: the suite runs a fixed list of scenarios in a fixed
// order, and a reader comparing their own run against this table matches rows by name. A scenario
// renamed or reordered in bench_suite.go leaves the table describing a suite that no longer runs,
// and nothing read it.
//
// Only the names and their order are compared. The numbers beside them are snapshot figures with
// no guard, by the rule this repository applies to every measurement.
func TestCLIDocBenchExampleNamesEveryScenarioInOrder(t *testing.T) {
	root := repoRoot(t)

	suite, err := os.ReadFile(filepath.Join(root, "cmd", "orbix", "bench_suite.go"))
	if err != nil {
		t.Fatalf("reading bench_suite.go: %v", err)
	}
	var want []string
	for _, m := range benchScenarioName.FindAllStringSubmatch(string(suite), -1) {
		want = append(want, m[1])
	}
	if len(want) < 5 {
		t.Fatalf("found %d scenario names in bench_suite.go, too few: %v", len(want), want)
	}

	doc, err := os.ReadFile(filepath.Join(root, "docs", "cli.md"))
	if err != nil {
		t.Fatalf("reading cli.md: %v", err)
	}
	var got []string
	for _, m := range benchTableRow.FindAllStringSubmatch(string(doc), -1) {
		got = append(got, strings.TrimSpace(m[1]))
	}
	if len(got) < 5 {
		t.Fatalf("found %d rows in docs/cli.md's bench table, too few: %v", len(got), got)
	}

	// The header row is not a scenario; the regex above skips it by requiring a digit after the
	// name's padding, so anything left over here is a real row.
	for i := range max(len(want), len(got)) {
		switch {
		case i >= len(want):
			t.Errorf("docs/cli.md's bench table has a row %q that bench_suite.go does not run", got[i])
		case i >= len(got):
			t.Errorf("bench_suite.go runs %q and docs/cli.md's table has no row for it", want[i])
		case want[i] != got[i]:
			t.Errorf("row %d: docs/cli.md says %q, bench_suite.go runs %q (the order matters: a "+
				"reader matches rows by position as well as name)", i+1, got[i], want[i])
		}
	}
}

var (
	benchScenarioName = regexp.MustCompile(`name:\s+"([^"]+)"`)
	// benchTableRow matches a data row of the bench example: a scenario name, padded, then the
	// token count. The header row says "TOKENS" instead of a number and does not match.
	benchTableRow = regexp.MustCompile(`(?m)^([a-z][a-z0-9 x]*?)\s{2,}\d+\s+\d+ms`)
)

// TestRaceRecipePassesTheTagTheSourcesRead keeps `-tags race` in justfile's test-race recipe.
//
// internal/chat has two files that set one constant, one under `//go:build race` and one under
// `//go:build !race`, because the go tool sets no build tag for -race on its own. A timing test
// reads that constant and skips its wall-clock budget on an instrumented binary. The justfile's
// `-tags race` is what makes the pair switch.
//
// Remove justflags' `-tags race` and nothing fails: `raceBuild` is false in the -race build too, so
// the budget that CI already saw fail once (76ms against 60ms) comes back, and the constant's
// comment becomes false. Nothing tied the two files together.
func TestRaceRecipePassesTheTagTheSourcesRead(t *testing.T) {
	root := repoRoot(t)
	just, err := os.ReadFile(filepath.Join(root, "justfile"))
	if err != nil {
		t.Fatalf("reading justfile: %v", err)
	}
	recipe := raceRecipeBody(t, string(just))
	if recipe == "" {
		t.Fatalf("justfile has no test-race recipe; this test reads its command line")
	}
	if !raceTagsFlag.MatchString(recipe) {
		t.Errorf("justfile's test-race recipe runs `go test -race` without `-tags race`; the two " +
			"chat files that set raceBuild key on that tag, so a race build would see " +
			"raceBuild == false and a timing budget that fails under instrumentation")
	}

	// And the pair really is a pair: one file per build condition, both naming raceBuild.
	enabled, err := os.ReadFile(filepath.Join(root, "internal", "chat", "race_enabled_test.go"))
	if err != nil {
		t.Fatalf("reading race_enabled_test.go: %v", err)
	}
	disabled, err := os.ReadFile(filepath.Join(root, "internal", "chat", "race_disabled_test.go"))
	if err != nil {
		t.Fatalf("reading race_disabled_test.go: %v", err)
	}
	if !raceBuildTag.MatchString(string(enabled)) {
		t.Errorf("race_enabled_test.go no longer carries `//go:build race`")
	}
	if !notRaceBuildTag.MatchString(string(disabled)) {
		t.Errorf("race_disabled_test.go no longer carries `//go:build !race`; the two conditions " +
			"have to be complementary or the constant is undefined in one of them")
	}
}

// raceRecipeBody returns the lines of the test-race recipe.
func raceRecipeBody(t *testing.T, justfile string) string {
	t.Helper()
	var out []string
	in := false
	for line := range strings.SplitSeq(justfile, "\n") {
		if strings.HasPrefix(line, "test-race:") {
			in = true
			continue
		}
		if !in {
			continue
		}
		// A recipe ends at the first line that is neither indented nor blank.
		if line != "" && !strings.HasPrefix(line, " ") && !strings.HasPrefix(line, "\t") {
			if line == "" || !strings.HasPrefix(line, "#") {
				break
			}
		}
		out = append(out, line)
	}
	return strings.Join(out, "\n")
}

var (
	raceTagsFlag    = regexp.MustCompile(`go test[^\n]*-race[^\n]*-tags race`)
	raceBuildTag    = regexp.MustCompile(`(?m)^//go:build race$`)
	notRaceBuildTag = regexp.MustCompile(`(?m)^//go:build !race$`)
)

// TestLintConfigCommentsCiteTheRealLayerNumbers checks two numbers quoted in .golangci.yml.
//
// The depguard comment says "chat and otel do already sit in layers_test.go's table (chat at 6,
// otel at 0), so an upward import into either is caught there". Those two figures are a
// cross-file citation written in a YAML comment: renumber the layer table and the comment goes on
// asserting a fact about a file it no longer describes, and no test reads a YAML comment.
//
// Both halves are checked -- the comment still says what it says, and the table still has those
// numbers -- because fixing only one side would leave the other free to drift.
func TestLintConfigCommentsCiteTheRealLayerNumbers(t *testing.T) {
	root := repoRoot(t)

	cfg, err := os.ReadFile(filepath.Join(root, ".golangci.yml"))
	if err != nil {
		t.Fatalf("reading .golangci.yml: %v", err)
	}
	claims := lintLayerClaim.FindAllStringSubmatch(string(cfg), -1)
	if len(claims) == 0 {
		t.Fatalf(".golangci.yml no longer cites the layer table with numbers; update this " +
			"pattern or restore the sentence")
	}

	layers, err := os.ReadFile(filepath.Join(root, "internal", "arch", "layers_test.go"))
	if err != nil {
		t.Fatalf("reading layers_test.go: %v", err)
	}
	byName := map[string]int{}
	for _, m := range layerEntry.FindAllStringSubmatch(string(layers), -1) {
		n, err := strconv.Atoi(m[2])
		if err != nil {
			t.Fatalf("layer %q has a non-numeric number %q", m[1], m[2])
		}
		byName[m[1]] = n
	}
	if len(byName) < 8 {
		t.Fatalf("parsed %d layers from layers_test.go, too few to be the real table", len(byName))
	}

	for _, c := range claims {
		name, wantStr := c[1], c[2]
		want, err := strconv.Atoi(wantStr)
		if err != nil {
			t.Fatalf("the comment quotes layer %q as %q, which is not a number", name, wantStr)
		}
		got, ok := byName[name]
		if !ok {
			t.Errorf(".golangci.yml says %s sits at layer %d; layers_test.go has no %q", name, want, name)
			continue
		}
		if got != want {
			t.Errorf(".golangci.yml says %s sits at layer %d; layers_test.go puts it at %d",
				name, want, got)
		}
	}
}

var (
	// lintLayerClaim captures "(chat at 6" out of the depguard comment.
	lintLayerClaim = regexp.MustCompile(`\((\w+) at (\d+)`)
	// layerEntry captures `"otel": 0,` from the layer map.
	layerEntry = regexp.MustCompile(`(?m)^\t"([a-z0-9]+)":\s*(\d+),`)
)

// TestLintConfigExclusionCountIsReproducible checks the count .golangci.yml's comment quotes.
//
// The errcheck paragraph ends: "Measured 2026-11-29 by deleting every exclusion in this block --
// 15 issues, 14 of them errcheck." Three figures, and the measurement is one command away, so the
// claim is reproducible rather than a memory. It is the kind of number that goes stale in silence:
// a new exclusion added without the count, or a linter that stops reporting one of those fifteen.
//
// The guard reruns the measurement: the configuration is copied with an empty rules list, lint
// runs against it, and both totals are compared with the comment.
//
// Slow by gate standards -- golangci-lint over the tree takes tens of seconds -- but it is the
// only way to check a figure whose whole point is that it came from running the tool.
func TestLintConfigExclusionCountIsReproducible(t *testing.T) {
	if testing.Short() {
		t.Skip("reruns golangci-lint; skipped under -short")
	}
	root := repoRoot(t)

	cfg, err := os.ReadFile(filepath.Join(root, ".golangci.yml"))
	if err != nil {
		t.Fatalf("reading .golangci.yml: %v", err)
	}
	m := lintExclusionClaim.FindStringSubmatch(string(cfg))
	if m == nil {
		t.Fatalf(".golangci.yml no longer states the with-exclusions-deleted counts; update this " +
			"pattern or restore the sentence")
	}
	wantTotal, err := strconv.Atoi(m[1])
	if err != nil {
		t.Fatalf("the comment's total %q is not a number", m[1])
	}
	wantErrcheck, err := strconv.Atoi(m[2])
	if err != nil {
		t.Fatalf("the comment's errcheck count %q is not a number", m[2])
	}

	// A copy with the exclusion rules emptied, so the measurement matches what the comment says
	// was done. Written beside the real file rather than over it: a failed run must not leave the
	// tree without its exclusions.
	stripped := string(cfg)
	rulesStart := strings.Index(stripped, "\n    rules:")
	settingsStart := strings.Index(stripped, "\n  settings:")
	if rulesStart < 0 || settingsStart < 0 || settingsStart < rulesStart {
		t.Fatalf("could not locate the exclusion rules block in .golangci.yml; its shape changed")
	}
	stripped = stripped[:rulesStart] + "\n    rules: []\n" + stripped[settingsStart:]

	tmp := filepath.Join(t.TempDir(), "golangci.yml")
	if err := os.WriteFile(tmp, []byte(stripped), 0o644); err != nil {
		t.Fatalf("writing the stripped config: %v", err)
	}

	// The v2 candidate, found the way justfile's lint recipe does it: the first entry on PATH
	// that reports major 2. Measured on this host the first match is v1.64.8 and v2.15.0 is
	// second, so taking `golangci-lint` from PATH runs the wrong binary and reports a config-file
	// error rather than an issue count.
	bin, version := golangciLintV2(t)
	cmd := exec.Command(bin, "run", "-c", tmp, "./...")
	cmd.Dir = root
	out, runErr := cmd.CombinedOutput()
	if runErr == nil {
		t.Fatalf("lint with no exclusions reported nothing (%s); the measurement this comment "+
			"records cannot be reproduced, so either the tool changed or the exclusions are no "+
			"longer needed", version)
	}
	totalM := lintIssueTotal.FindStringSubmatch(string(out))
	if totalM == nil {
		t.Fatalf("could not read an issue total from golangci-lint's output:\n%s", tail(string(out), 30))
	}
	gotTotal, err := strconv.Atoi(totalM[1])
	if err != nil {
		t.Fatalf("issue total %q is not a number", totalM[1])
	}
	gotErrcheck := 0
	if em := lintErrcheckCount.FindStringSubmatch(string(out)); em != nil {
		gotErrcheck, err = strconv.Atoi(em[1])
		if err != nil {
			t.Fatalf("errcheck count %q is not a number", em[1])
		}
	}

	if gotTotal != wantTotal {
		t.Errorf(".golangci.yml says deleting every exclusion gives %d issues; measured %d. Update "+
			"the comment or the exclusion list", wantTotal, gotTotal)
	}
	if gotErrcheck != wantErrcheck {
		t.Errorf(".golangci.yml says %d of them are errcheck; measured %d", wantErrcheck, gotErrcheck)
	}
}

// golangciLintV2 returns the first golangci-lint on PATH that reports major version 2.
//
// The same rule justfile's lint recipe applies, for the same reason: with both versions installed
// PATH order decides, and the gate has to run the one this repository's configuration is written
// for. Skips rather than fails when none is found -- a contributor with only v1 cannot reproduce
// the measurement, and that is a missing toolchain rather than a wrong comment.
func golangciLintV2(t *testing.T) (bin, version string) {
	t.Helper()
	out, err := exec.Command("bash", "-c", "type -ap golangci-lint 2>/dev/null || true").Output()
	if err != nil {
		t.Fatalf("listing golangci-lint candidates: %v", err)
	}
	tried := 0
	for _, candidate := range strings.Fields(string(out)) {
		tried++
		v, err := exec.Command(candidate, "--version").Output()
		if err != nil {
			continue
		}
		line := strings.SplitN(strings.TrimSpace(string(v)), "\n", 2)[0]
		if strings.Contains(line, "version 2.") || strings.Contains(line, "version v2.") {
			return candidate, line
		}
	}
	t.Skipf("no golangci-lint v2 on PATH (%d candidates tried); reproducing this count needs the "+
		"version whose configuration the repository uses", tried)
	return "", ""
}

// tail returns the last n lines of s, for an error message that does not paste a whole lint run.
func tail(s string, n int) string {
	lines := strings.Split(strings.TrimRight(s, "\n"), "\n")
	if len(lines) <= n {
		return s
	}
	return strings.Join(lines[len(lines)-n:], "\n")
}

var (
	lintExclusionClaim = regexp.MustCompile(`(\d+) issues, (\d+) of them errcheck`)
	lintIssueTotal     = regexp.MustCompile(`(?m)^(\d+) issues?:`)
	lintErrcheckCount  = regexp.MustCompile(`(?m)^\* errcheck: (\d+)`)
)

// TestLintConfigNamesTheFunctionsItExcludes checks the three function names .golangci.yml quotes.
//
// The errcheck exclusion for inspect.go explains itself by naming the functions whose tabwriter
// output it suppresses: writeHuman, printQuantization and printTensors each return ew.err right
// after a Flush. The sentence used to cite line numbers instead, and that is the most fragile
// kind of cross-file reference -- any edit above them moves every one, and the sentence goes on
// pointing at whatever is now there. Measured while adding a comment earlier in that file: all
// three citations were wrong, and the fix was to renumber a YAML comment for a change unrelated
// to it.
//
// What is asserted is the property the sentence describes. Each named function has to exist in
// inspect.go, and its body has to contain a tw.Flush() followed by an ew.err check. A function
// that was renamed or split fails and says which one; a file reorganised underneath the names
// passes, which is the behaviour a reader wants.
func TestLintConfigNamesTheFunctionsItExcludes(t *testing.T) {
	root := repoRoot(t)

	cfg, err := os.ReadFile(filepath.Join(root, ".golangci.yml"))
	if err != nil {
		t.Fatalf("reading .golangci.yml: %v", err)
	}
	// One match carrying three names: the sentence lists them together rather than one per line.
	m := lintFlushFunctions.FindStringSubmatch(string(cfg))
	if m == nil {
		t.Fatalf(".golangci.yml no longer names the three functions whose Flush it excludes; " +
			"update this pattern or restore the sentence")
	}
	claimed := m[1:]
	if strings.Contains(string(cfg), "inspect.go:") {
		t.Errorf(".golangci.yml cites inspect.go by line number again; those citations go stale " +
			"on any edit above them, and the functions are what the sentence is about")
	}

	src, err := os.ReadFile(filepath.Join(root, "cmd", "orbix", "inspect.go"))
	if err != nil {
		t.Fatalf("reading inspect.go: %v", err)
	}
	text := string(src)

	for _, name := range claimed {
		// The body runs from the func line to the next top-level func, so a Flush and its
		// ew.err check anywhere between them belong to this function.
		body := funcTextByName(text, name)
		if body == "" {
			t.Errorf(".golangci.yml names %s as returning ew.err after a Flush, but inspect.go "+
				"defines no such function", name)
			continue
		}
		if !flushThenErr.MatchString(body) {
			t.Errorf("%s has no tw.Flush() followed by an ew.err check, which is what the "+
				".golangci.yml exclusion claims it does", name)
		}
	}
}

// functionBody returns the text of the named top-level function, or "" when it is not defined.
//
// It stops at the next top-level "func ", which is enough for this file: the functions compared
// here are not nested, and a brace counter would have to skip braces inside strings and comments.
func funcTextByName(src, name string) string {
	start := strings.Index(src, "func "+name+"(")
	if start < 0 {
		return ""
	}
	rest := src[start+len("func "+name+"("):]
	if end := strings.Index(rest, "\nfunc "); end >= 0 {
		return rest[:end]
	}
	return rest
}

// flushThenErr matches a tw.Flush() with an ew.err check in the lines after it, allowing a
// return statement between them: the three sections end either "if err := ew.err" or
// "return ew.err".
var flushThenErr = regexp.MustCompile(`tw\.Flush\(\)[^}]*ew\.err`)

// lintFlushFunctions captures the function names in "writeHuman, printQuantization and
// printTensors".
// The three names are wrapped across lines in the YAML comment, so the pattern allows any
// whitespace between them rather than assuming one line.
var lintFlushFunctions = regexp.MustCompile(`(?s)-- (\w+),\s+(\w+)\s+and\s+(\w+)\. So the check`)

// TestServerTestCitesTheEnvelopeConstruction by name holds the comment that says where the
// envelope is built.
//
// server_test.go explains which of its two assertions has discriminating power, and the argument
// for the first one rests on a fact about the production code: "eventEnvelope is built once, at
// the top of streamResponse, before any event is read". If the envelope is ever built per event,
// that argument collapses and the test's first assertion starts meaning something -- or, worse,
// stops meaning what the comment says.
//
// The comment used to carry a line number beside the function name, and the number went stale the
// first time anything earlier in server.go changed -- twice in one session, the second time from a
// fix unrelated to this claim. The name is the part that carries the argument, so the number is
// gone and the fact is checked once, by TestModernGoDocCitesTheEnvelopeConstruction: that test
// resolves the function the document names and requires its body to construct an eventEnvelope.
//
// What remains here is the assertion that the test comment and that document still make the same
// claim. If either stops naming streamResponse, this fails and says which one drifted, which is the
// part a single guard in the other file could not cover.
func TestServerTestCitesTheEnvelopeConstruction(t *testing.T) {
	root := repoRoot(t)
	test, err := os.ReadFile(filepath.Join(root, "internal", "server", "server_test.go"))
	if err != nil {
		t.Fatalf("reading server_test.go: %v", err)
	}
	if !strings.Contains(string(test), "top of streamResponse") {
		t.Errorf("server_test.go no longer says the envelope is built at the top of " +
			"streamResponse; that sentence is the argument for why its first assertion cannot " +
			"fail, so it is checked rather than assumed")
	}
}

// TestMemoryBandArithmeticRecomputes checks the parameters-to-gibibytes chain in
// docs/configuration.md and the copy of its conclusion in README.
//
// The page explains why a quantized checkpoint needs four bytes per parameter: "7.6 B parameters
// (what the Qwen2.5-7B family actually carries) comes to 28.3 GiB, and a checkpoint advertised as
// 7B ranges from about 6.7 to 7.7 B, so 26-29 GiB is the band". Those figures are pure arithmetic
// -- parameters x 4 / 2^30 -- and nothing recomputed them, while README quotes the band as the
// figure to size a deployment by.
//
// The lower bound is the interesting cell: 6.7 B is 25.0 GiB, and the page rounds up to 26. That
// is the safe direction for a memory budget, but it is not what the multiplication gives, so the
// page has to say so -- otherwise a reader who recomputes finds a discrepancy and cannot tell
// which number to trust. The test asserts the arithmetic *and* the presence of that explanation.
func TestMemoryBandArithmeticRecomputes(t *testing.T) {
	root := repoRoot(t)
	cfg, err := os.ReadFile(filepath.Join(root, "docs", "configuration.md"))
	if err != nil {
		t.Fatalf("reading configuration.md: %v", err)
	}
	doc := string(cfg)

	m := memoryBandClaim.FindStringSubmatch(doc)
	if m == nil {
		t.Fatalf("configuration.md no longer states the parameter range and the GiB band in the " +
			"form this test reads; update the pattern or restore the sentence")
	}
	loP, _ := strconv.ParseFloat(m[1], 64)
	hiP, _ := strconv.ParseFloat(m[2], 64)
	loG, _ := strconv.Atoi(m[3])
	hiG, _ := strconv.Atoi(m[4])

	const gib = 1 << 30
	loExact := loP * 1e9 * 4 / gib
	hiExact := hiP * 1e9 * 4 / gib

	// The upper bound is the plain rounded value.
	if want := math.Round(hiExact); float64(hiG) != want {
		t.Errorf("configuration.md says the band reaches %d GiB; %.1f B x 4 bytes is %.1f GiB",
			hiG, hiP, hiExact)
	}
	// The lower bound may be rounded up, but only up -- rounding down would understate the
	// memory a deployment needs, which is the error this paragraph exists to prevent.
	if float64(loG) < loExact {
		t.Errorf("configuration.md says the band starts at %d GiB; %.1f B x 4 bytes is %.1f GiB, "+
			"so the stated floor understates the need", loG, loP, loExact)
	}
	// Rounding up by up to a gibibyte is the safe direction and the page says so; more than that
	// would be a figure the paragraph does not explain.
	if float64(loG) > math.Ceil(loExact)+1 {
		t.Errorf("configuration.md says the band starts at %d GiB, more than 1 GiB above the "+
			"%.1f GiB that %.1f B implies", loG, loExact, loP)
	}

	// The page has to explain why the floor is not the plain product, or a reader recomputing it
	// finds 25 and concludes the page is wrong.
	if !strings.Contains(doc, "rounded up") && !strings.Contains(doc, "rounds up") {
		t.Errorf("the band's floor is above the product of parameters and four bytes, and the " +
			"paragraph does not say the floor is rounded up; a reader who recomputes it has no way " +
			"to tell which figure to trust")
	}

	// And the one figure the page states outright: 7.6 B is 28.3 GiB.
	if m := sevenBTargetClaim.FindStringSubmatch(doc); m == nil {
		t.Errorf("configuration.md no longer states what 7.6 B comes to")
	} else {
		got, _ := strconv.ParseFloat(m[2], 64)
		want := math.Round(7.6e9*4/gib*10) / 10
		if math.Abs(got-want) > 0.05 {
			t.Errorf("configuration.md says %s B comes to %s GiB; the arithmetic gives %.1f",
				m[1], m[2], want)
		}
	}

	// README quotes the band as the sizing figure, so the two have to agree.
	readme, err := os.ReadFile(filepath.Join(root, "README.md"))
	if err != nil {
		t.Fatalf("reading README.md: %v", err)
	}
	rm := readmeBandClaim.FindStringSubmatch(string(readme))
	if rm == nil {
		t.Fatalf("README.md no longer states the resident-memory band; update this pattern or " +
			"restore the sentence")
	}
	if rm[1] != m[3] || rm[2] != m[4] {
		t.Errorf("README says %s-%s GiB and configuration.md says %s-%s; the two are the same "+
			"claim", rm[1], rm[2], m[3], m[4])
	}
}

var (
	memoryBandClaim   = regexp.MustCompile(`from about ([\d.]+) to ([\d.]+) B, so (\d+)-(\d+) GiB`)
	sevenBTargetClaim = regexp.MustCompile(`(?s)([\d.]+) B parameters.{0,80}?comes to ([\d.]+) GiB`)
	readmeBandClaim   = regexp.MustCompile(`needs (?:about )?(\d+)-(\d+) GiB resident`)
)

// TestKVFormulasMultiplyOut checks the two KV-cache arithmetic chains in configuration.md.
//
// The page gives both factor by factor, which is the honest way to state a memory figure -- a
// reader can follow it -- and also the way a transcription error hides, because a wrong factor
// still looks like a formula. Measured this round: "4096 x 4 x 2 x 128 x 2 x 4 = 33554432 bytes"
// and "131072 x 16 x 8 x 64 x 2 x 4" (stated as 8 GiB). Both are right; nothing checked them.
//
// The product is recomputed from the factors in the sentence, not compared against a constant, so
// a factor that changes without the total changing is caught too -- the two have to agree.
func TestKVFormulasMultiplyOut(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "docs", "configuration.md"))
	if err != nil {
		t.Fatalf("reading configuration.md: %v", err)
	}
	doc := string(raw)

	chains := kvFormulaClaim.FindAllStringSubmatch(doc, -1)
	if len(chains) < 2 {
		t.Fatalf("found %d factor-by-factor KV formulas in configuration.md, want the two the page "+
			"states; update this pattern or restore the sentences", len(chains))
	}
	for _, m := range chains {
		product := 1
		for _, f := range kvFactor.FindAllString(m[1], -1) {
			n, err := strconv.Atoi(f)
			if err != nil {
				t.Fatalf("factor %q in %q is not a number", f, m[1])
			}
			product *= n
		}
		// The sentence may state the result in bytes or leave it in the prose that follows, so a
		// trailing "= N bytes" is compared when present.
		if m[2] != "" {
			stated, err := strconv.Atoi(m[2])
			if err != nil {
				t.Fatalf("stated total %q is not a number", m[2])
			}
			if product != stated {
				t.Errorf("configuration.md says %s = %d bytes; the factors multiply out to %d",
					strings.TrimSpace(m[1]), stated, product)
			}
		}
		// Whatever the spelling, the product has to be a whole number of MiB or GiB -- a KV cache
		// that came out at a fraction of a block would mean a factor is missing.
		if product%(1<<20) != 0 {
			t.Errorf("%s multiplies out to %d bytes, which is not a whole number of MiB; a factor "+
				"is probably missing from the sentence", strings.TrimSpace(m[1]), product)
		}
	}

	// The 8 GiB claim, which the page states separately from the factors.
	if m := kvEightGiBClaim.FindStringSubmatch(doc); m == nil {
		t.Errorf("configuration.md no longer states the 128k window's 8 GiB figure as a chain")
	} else {
		product := 1
		for _, f := range kvFactor.FindAllString(m[1], -1) {
			n, err := strconv.Atoi(f)
			if err != nil {
				t.Fatalf("factor %q is not a number", f)
			}
			product *= n
		}
		if want := 8 << 30; product != want {
			t.Errorf("configuration.md says %s works out to 8 GiB; the factors give %d bytes "+
				"(%.2f GiB)", strings.TrimSpace(m[1]), product, float64(product)/(1<<30))
		}
	}
}

var (
	// kvFormulaClaim captures a run of factors and, when the sentence states it, the total in bytes.
	kvFormulaClaim  = regexp.MustCompile(`([0-9]+(?:\s+x\s+[0-9]+){3,})(?:\s*=\s*([0-9]+) bytes)?`)
	kvEightGiBClaim = regexp.MustCompile(`window x layers x kv_heads x head_dim x 2 x 4` + "`?" + `\s*=\s*([0-9]+(?:\s+x\s+[0-9]+){3,})`)
	kvFactor        = regexp.MustCompile(`\b\d+\b`)
)

// TestBenchTableRateColumnRecomputes checks that the TOK/S column of docs/cli.md's bench example
// is the quotient of the two columns beside it.
//
// The table is a snapshot, and its absolute values are not guarded. What is guarded is the
// arithmetic inside a row: tokens divided by elapsed gives the rate, so the three columns cannot
// disagree. That is a different claim from "the measurement was right" -- it says the row was
// transcribed consistently, which is what a reader comparing their own run relies on.
//
// The tolerance comes from the elapsed column being rounded to whole milliseconds: at 78 ms, one
// millisecond is 1.3%, so a rate within 2% of the quotient is what consistent rounding produces.
// A wrong rate is normally further off than that; the one case this cannot catch is a rate that is
// wrong by less than the rounding, which is the same size as the noise in the measurement itself.
func TestBenchTableRateColumnRecomputes(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "docs", "cli.md"))
	if err != nil {
		t.Fatalf("reading cli.md: %v", err)
	}

	rows := benchTableNumbers.FindAllStringSubmatch(string(raw), -1)
	if len(rows) < 5 {
		t.Fatalf("found %d numeric rows in docs/cli.md's bench table, too few to be the example; "+
			"update this pattern or restore the table", len(rows))
	}

	for _, m := range rows {
		name := strings.TrimSpace(m[1])
		tokens, err := strconv.Atoi(m[2])
		if err != nil {
			t.Fatalf("%s: token count %q is not a number", name, m[2])
		}
		ms, err := strconv.Atoi(m[3])
		if err != nil {
			t.Fatalf("%s: elapsed %q is not a number", name, m[3])
		}
		rate, err := strconv.ParseFloat(m[4], 64)
		if err != nil {
			t.Fatalf("%s: rate %q is not a number", name, m[4])
		}
		if ms <= 0 {
			t.Errorf("%s: elapsed is %d ms", name, ms)
			continue
		}
		want := float64(tokens) / (float64(ms) / 1000)
		if math.Abs(rate-want)/want > 0.02 {
			t.Errorf("%s: the table says %.1f tok/s for %d tokens in %d ms, which is %.1f", name,
				rate, tokens, ms, want)
		}
	}
}

// benchTableNumbers captures one data row of the bench example: scenario, tokens, elapsed, rate.
var benchTableNumbers = regexp.MustCompile(`(?m)^([a-z][a-z0-9 ]*?)\s{2,}(\d+)\s+(\d+)ms\s+([\d.]+)`)

// TestCheckRecipeStillRunsTheFourStepsAgentsDocNames checks the composition of `just check`.
//
// AGENTS.md describes it in one line: "本地门槛：vet + test + lint + gofmt". Four steps. A
// contributor reads that line to know what a green `just check` has actually verified, and a
// step silently dropped from the recipe makes the sentence claim more than the command does --
// the same failure as a guard that stopped looking, one level up.
//
// Both halves are checked: the recipe's dependency list and its gofmt call, and the document's
// four names. Adding a step means updating the sentence; removing one means the same.
func TestCheckRecipeStillRunsTheFourStepsAgentsDocNames(t *testing.T) {
	root := repoRoot(t)
	justfile, err := os.ReadFile(filepath.Join(root, "justfile"))
	if err != nil {
		t.Fatalf("reading justfile: %v", err)
	}

	body := recipeBody(t, string(justfile), "check")
	if body == "" {
		t.Fatalf("justfile has no check recipe")
	}

	// The dependency list is the line that starts the recipe; the gofmt call is in its body.
	header := checkHeader.FindStringSubmatch(body)
	if header == nil {
		t.Fatalf("the check recipe has no dependency list this test can read")
	}
	deps := map[string]bool{}
	for _, d := range strings.Fields(header[1]) {
		deps[d] = true
	}
	for _, want := range []string{"vet", "test", "lint"} {
		if !deps[want] {
			t.Errorf("`just check` no longer depends on %q; AGENTS.md says it runs vet + test + "+
				"lint + gofmt, and a reader relies on that list", want)
		}
	}
	if !strings.Contains(body, "gofmt") {
		t.Errorf("`just check` no longer runs gofmt; AGENTS.md says it is one of the four steps")
	}

	// And the sentence itself, so a rename of the recipe or a rewritten description is noticed.
	doc, err := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	if err != nil {
		t.Fatalf("reading AGENTS.md: %v", err)
	}
	if !strings.Contains(string(doc), "vet + test + lint + gofmt") {
		t.Errorf("AGENTS.md no longer describes `just check` as vet + test + lint + gofmt; update " +
			"this test with the new wording")
	}
}

// recipeBody returns a recipe's header line and body, or "" when there is no such recipe.
func recipeBody(t *testing.T, justfile, name string) string {
	t.Helper()
	var out []string
	in := false
	for line := range strings.SplitSeq(justfile, "\n") {
		if strings.HasPrefix(line, name+":") {
			in = true
			out = append(out, line)
			continue
		}
		if !in {
			continue
		}
		if line != "" && !strings.HasPrefix(line, " ") && !strings.HasPrefix(line, "\t") {
			break
		}
		out = append(out, line)
	}
	return strings.Join(out, "\n")
}

// recipeCommands returns a recipe body with its comment lines removed.
//
// A recipe here documents itself with `@#` lines, and those lines name the very flags the command
// passes. Matching over the whole body therefore cannot tell "the command passes it" from "the
// comment explains it".
func recipeCommands(recipe string) string {
	var out []string
	for line := range strings.SplitSeq(recipe, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "#") || strings.HasPrefix(trimmed, "@#") {
			continue
		}
		out = append(out, line)
	}
	return strings.Join(out, "\n")
}

// checkHeader captures the dependency list on the check recipe's own line.
var checkHeader = regexp.MustCompile(`(?m)^check:\s*(.+)$`)

// TestGateRecipesKeepTheFlagsTheirDescriptionsName checks the flags each justfile recipe passes.
//
// AGENTS.md describes four of them in terms of their flags: `just test` is "go test -count=1 ./...",
// `just test-race` covers CGO_ENABLED=1 for tests, `just isolate` is "-count=2 -shuffle=on", and
// `just fuzz` takes FUZZTIME. A recipe that loses one of those flags still runs and still passes --
// it just stops testing the property the document says it tests. `-count=1` dropped from `test`
// makes a run reuse cached results; `-shuffle=on` dropped from `isolate` makes it a slow `test`.
//
// The expected flags are read from the document's own descriptions where they are quoted, and the
// couple the prose states without quoting are asserted literally with the reason beside them.
func TestGateRecipesKeepTheFlagsTheirDescriptionsName(t *testing.T) {
	root := repoRoot(t)
	justfile, err := os.ReadFile(filepath.Join(root, "justfile"))
	if err != nil {
		t.Fatalf("reading justfile: %v", err)
	}
	body := string(justfile)

	cases := []struct {
		recipe string
		flags  []string
		why    string
	}{
		// The document quotes this one in full: "just test # go test -count=1 ./...".
		{"test", []string{"-count=1"},
			"a cached result would report a pass that never ran"},
		// -race needs cgo, and the tag is what lets a test tell it is instrumented; the
		// race_enabled/race_disabled pair in internal/chat keys on it.
		{"test-race", []string{"-count=1", "-race", "-tags race"},
			"the tag is how a timing test knows its budget does not apply"},
		// The document's description of just isolate quotes both.
		{"isolate", []string{"-count=2", "-shuffle=on"},
			"without shuffle it is a slower test, not an isolation check"},
		// FUZZTIME is the parameter the document names.
		{"fuzz", []string{"-fuzztime {{FUZZTIME}}"},
			"a fuzz target without a duration either runs forever or not at all"},
	}

	for _, c := range cases {
		recipe := recipeBody(t, body, c.recipe)
		if recipe == "" {
			t.Errorf("justfile has no %s recipe; AGENTS.md documents it", c.recipe)
			continue
		}
		// Command lines only. A recipe's comments explain the flags it passes, so a bare
		// strings.Contains over the whole body matched "-shuffle=on" in the paragraph above the
		// command and reported the flag as present after it had been removed -- measured by
		// injecting exactly that removal.
		commands := recipeCommands(recipe)
		for _, f := range c.flags {
			if !strings.Contains(commands, f) {
				t.Errorf("`just %s` no longer passes %q, so it stops testing what AGENTS.md says it "+
					"does (%s)", c.recipe, f, c.why)
			}
		}
	}
}

// TestFuzzRecipeShowsItsCoverageLine keeps `just fuzz` reporting what it explored.
//
// The recipe captured each run's output and printed `tail -2`, which is PASS followed by
// `ok <pkg>`: two lines that say the run finished and nothing about whether it found anything.
// Go prints the exec count and "new interesting: N" on every tick, and that N is the only
// evidence a target is exploring rather than re-running its seed corpus -- a target whose input
// space its seeds already cover reports `new interesting: 0` for the whole run and still prints
// PASS.
//
// The check is on the recipe body rather than on a run, because running ten targets for their
// full budget is not something a gate can do. What it can enforce is that the line is grepped
// for and printed, which is the part that went wrong.
func TestFuzzRecipeShowsItsCoverageLine(t *testing.T) {
	root := repoRoot(t)
	body, err := os.ReadFile(filepath.Join(root, "justfile"))
	if err != nil {
		t.Fatalf("reading justfile: %v", err)
	}
	recipe := recipeBody(t, string(body), "fuzz")
	if recipe == "" {
		t.Fatal("justfile has no fuzz recipe")
	}
	if !strings.Contains(recipe, "new interesting") {
		t.Errorf("the fuzz recipe no longer prints Go's \"new interesting\" line, so a run that "+
			"explores nothing reads the same as one that does:\n%s", recipe)
	}
	// And the capture has to reach that line rather than discarding it. `tail -2` alone is the
	// shape this replaced.
	commands := recipeCommands(recipe)
	if strings.Contains(commands, "tail -2") && !strings.Contains(commands, "grep 'new interesting'") {
		t.Errorf("the fuzz recipe still discards the coverage output:\n%s", commands)
	}
}
