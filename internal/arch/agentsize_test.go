package arch

import (
	"os"
	"path/filepath"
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
	// The floor is the budget's sixteenth rather than a fraction chosen to look safe. AGENTS.md
	// is meant to be a short rulebook pointing at docs/, so shrinking is the intended direction
	// and a floor high enough to object to a good rewrite is worse than none; this check only
	// has to catch the file being gutted. Lowered from an eighth (8192) when the file was
	// deliberately cut to the constraints CI enforces and the pointer index, which is under
	// 7000 bytes and is the shape the rules ask for.
	const floor = agentDocBudget / 16
	if len(body) < floor {
		t.Errorf("AGENTS.md is %d bytes, under a sixteenth of the %d-byte budget; "+
			"that is more likely a truncated file than a rewrite", len(body), agentDocBudget)
	}

	// The size check above is only a proxy. What a reader loses when the budget is exceeded is
	// the *end* of the file -- renderInstructionContext keeps a prefix and drops the tail -- so
	// the section that lands there is the one that silently stops having any effect. Checking
	// that the last section is still last turns a byte count into a statement about content.
	//
	// The section name is read from the file rather than hardcoded: pinning one heading made a
	// rewrite of the file fail for having a different last section, which is a statement about
	// wording rather than about whether the tail matters. What the check needs is that the
	// section now at the end starts in the second half, so a truncation drops that one and not
	// something the reader already saw.
	lastSection := lastHeading(t, body)
	if lastSection == "" {
		t.Fatal("AGENTS.md has no level-two heading; the budget check assumes the file is a " +
			"rulebook with sections, so this is more likely a truncated or emptied file")
	}
	if idx := strings.LastIndex(string(body), lastSection); idx < len(body)/2 {
		t.Errorf("the last section %q starts at byte %d of %d, in the first half of the file; a "+
			"truncation would keep it and drop whatever now sits at the end instead",
			lastSection, idx, len(body))
	}
}

// lastHeading returns the text of the last level-two heading in the document, or "" when there is
// none.
func lastHeading(t *testing.T, body []byte) string {
	t.Helper()
	var last string
	for line := range strings.SplitSeq(string(body), "\n") {
		if strings.HasPrefix(line, "## ") {
			last = strings.TrimSpace(line)
		}
	}
	return last
}
