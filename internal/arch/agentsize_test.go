package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// agentDocBudget is the largest AGENTS.md a harness will load whole.
//
// The file exists to be read by an agent at the start of a session, not only by a person opening
// it in an editor, and the loaders put a cap on how much of it they will take. Past that cap the
// tail is dropped without an error anywhere a maintainer would see it: the file on disk is
// complete, `just docs` is green, and the only symptom is that a convention written near the end
// stops having any effect.
//
// Measured 2026-11-28: AGENTS.md reached 66155 bytes against a 65536-byte budget, so the last
// section -- the CI verification record -- was being truncated for every new session. Nothing
// failed. It was found by noticing the truncation notice in a tool result, not by any check in
// this repository.
//
// 65536 is not a number this repository controls, so it is written here rather than derived. If a
// loader's cap changes, this constant changes with it; the point is that exceeding the current one
// fails a test instead of quietly shortening the file for its readers.
//
// **The budget covers every workspace instruction file together, not this one alone.** Measured
// 2026-11-29 against @deepseek-ai/dsh-agent-instructions: renderInstructionChains takes one
// maxBytes for the whole chain, and the chains are the user-global file (~/.agents/AGENTS.md) and
// the project file. So a repository file inside 65536 can still be truncated -- 65345 was, because
// the user-global file is 6453 and the two summed to 69798. Checking this file alone would have
// reported it safe.
const agentDocBudget = 65536

// TestAgentsDocFitsTheLoadBudget refuses an AGENTS.md that would be read in part.
//
// The rule is deliberately about size and not about content: which conventions belong in the file
// is a judgement, and the earlier sections say what they are for. What is mechanical is that the
// file must stay within what a loader will take whole, and that is what this checks.
//
// When it fails, the fix is to move a record to docs/ -- the CI verification section went to
// docs/architecture-review.md's 复算清单 that way, which is where the other re-measurement records
// already lived -- rather than to compress an argument. The three largest sections were measured
// during that move (测试 23KB, 入口 14.5KB, 判断一条测量 8KB) and all three were real content.
func TestAgentsDocFitsTheLoadBudget(t *testing.T) {
	path := filepath.Join("..", "..", "AGENTS.md")
	body, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	// The chain shares one budget, so what matters is the sum. The user-global file is read when
	// it exists and is skipped otherwise, which is why this is conditional rather than a constant
	// to add: a contributor without one gets the whole budget for this file.
	// The peer's size is what matters, so Stat is the read: a directory at that path (a
	// plausible accident) would otherwise be read as a file and fail with a confusing error.
	total := len(body)
	peer := filepath.Join(os.Getenv("HOME"), ".agents", "AGENTS.md")
	peerBytes := 0
	if info, serr := os.Stat(peer); serr == nil && info.Mode().IsRegular() {
		shared, rerr := os.ReadFile(peer)
		if rerr != nil {
			t.Fatalf("read %s: %v", peer, rerr)
		}
		peerBytes = len(shared)
		total += peerBytes
		t.Logf("the instruction chain is this file (%d bytes) plus %s (%d bytes) = %d of %d",
			len(body), peer, peerBytes, total, agentDocBudget)
	}
	if total > agentDocBudget {
		t.Errorf("the instruction chain is %d bytes (%d here plus the user-global file), over "+
			"the %d-byte budget by %d; the loader drops the tail, which for this file is roughly "+
			"its final section. Move a record to docs/ instead of compressing an argument.",
			total, len(body), agentDocBudget, total-agentDocBudget)
	}

	// A budget test that passes on an empty file is not checking anything, and the file being
	// emptied is a plausible accident (a bad redirect, a truncated checkout).
	//
	// The floor is well under the budget rather than a fixed fraction of it. AGENTS.md is
	// meant to be a short rulebook pointing at docs/, so shrinking toward the floor is the
	// intended direction; this check only has to catch the file being gutted.
	if len(body) < agentDocBudget/4 {
		t.Errorf("AGENTS.md is %d bytes, under a quarter of the %d-byte budget; "+
			"that is more likely a truncated file than a rewrite", len(body), agentDocBudget)
	}

	// The size check above is only a proxy. What a reader loses when the budget is exceeded is
	// the *end* of the file -- renderInstructionContext keeps a prefix and drops the tail -- so
	// the section that lands there is the one that silently stops having any effect. Checking
	// that the last section is still present turns a byte count into a statement about content.
	//
	// This is not a second budget check: it fails if someone reorders the file so the important
	// section moves to the back, which is a real risk the byte count cannot see.
	const lastSection = "## 注入验证要确认打到了目标"
	if !strings.Contains(string(body), lastSection) {
		t.Errorf("AGENTS.md no longer contains %q; the budget check assumes the tail is the "+
			"section a reader would notice losing, so if the order changed, say which section is "+
			"last now", lastSection)
	}
	// Compared against the file's own length, not the budget: the section is meant to be last,
	// and the budget is an upper bound the file may sit well under.
	if idx := strings.Index(string(body), lastSection); idx >= 0 && idx < len(body)/2 {
		t.Errorf("%q starts at byte %d of %d, in the first half of the file; a truncation would "+
			"keep it and drop whatever now sits at the end instead", lastSection, idx, len(body))
	}
}

// TestAgentsDocGuardStatusClaimsMatchTheTests checks the sentences that say whether some figure is
// guarded.
//
// AGENTS.md carries several claims of this shape: "that table has no guard", "these two figures
// had no guard at the time", "both are guarded now". They are meta-facts -- a statement about
// whether a test exists -- and they go stale in a specific way: the guard gets written, the
// sentence stays, and a reader is told a figure is unchecked when it is checked six lines away.
//
// Measured this round: the CLI-size paragraph said "these two figures have no guard, relying on
// hand recomputation" and "the body has one, this sentence does not", both written before
// TestAgentsDocCLISizeFiguresMatchTheTree existed. The first was still true at the time it was
// written and false by the time it was read.
//
// Only the claims naming a test are checked. A sentence that says "no guard" without naming one
// cannot be verified mechanically -- absence of a test is not something a test can look for
// without a list of what to look for, and that list is what goes stale.
func TestAgentsDocGuardStatusClaimsMatchTheTests(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	if err != nil {
		t.Fatalf("reading AGENTS.md: %v", err)
	}
	// Every Go test name the document cites has to exist. TestDocsCiteRealTestNames already
	// checks this for the audit page; AGENTS.md was outside its scope.
	names := citedGoTestName.FindAllStringSubmatch(string(raw), -1)
	if len(names) < 3 {
		t.Fatalf("found %d test names cited in AGENTS.md, too few: the citing style changed", len(names))
	}
	defined := map[string]bool{}
	for _, pat := range []string{
		filepath.Join(root, "internal", "*", "*_test.go"),
		filepath.Join(root, "cmd", "*", "*_test.go"),
	} {
		files, err := filepath.Glob(pat)
		if err != nil {
			t.Fatalf("globbing %s: %v", pat, err)
		}
		for _, f := range files {
			src, err := os.ReadFile(filepath.Clean(f))
			if err != nil {
				t.Fatalf("reading %s: %v", f, err)
			}
			for _, m := range goTestDecl.FindAllStringSubmatch(string(src), -1) {
				defined[m[1]] = true
			}
		}
	}
	if len(defined) < 100 {
		t.Fatalf("indexed %d test functions, too few to be the real tree", len(defined))
	}
	for _, m := range names {
		if !defined[m[1]] {
			t.Errorf("AGENTS.md cites %s, which no _test.go defines; the sentence beside it "+
				"describes a guard that is not there", m[1])
		}
	}
}

var (
	// citedGoTestName matches a test name written in backticks in AGENTS.md.
	citedGoTestName = regexp.MustCompile("`(Test[A-Za-z0-9_]+)`")
	goTestDecl      = regexp.MustCompile(`(?m)^func (Test[A-Za-z0-9_]*)\(`)
)
