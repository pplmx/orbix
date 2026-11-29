package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// TestAgentsDocCrossTargetCountMatchesTheJustfile checks the count AGENTS.md gives for `just cross`.
//
// The sentence is: "cross-build（5 个平台的 CGO_ENABLED=0 构建；编译后读回产物里的
// `build\tCGO_ENABLED=0` 标记 ...）". Five is the length of the justfile's CROSS_TARGETS list, and
// nothing compared the two. Adding a platform there without updating the sentence leaves it
// describing a narrower gate than the one that runs; removing one leaves the sentence claiming
// coverage the recipe no longer has, which is the direction that matters, because a reader trusts
// it when deciding whether a platform is supported.
//
// The claim is checked against the list rather than against a restated number, so the two cannot
// drift. The list is also checked for the shape the recipe's loop depends on -- every entry has
// exactly one slash -- because a malformed entry would make the loop build the wrong thing and
// this count would still be right.
func TestAgentsDocCrossTargetCountMatchesTheJustfile(t *testing.T) {
	root := repoRoot(t)
	justfile, err := os.ReadFile(filepath.Join(root, "justfile"))
	if err != nil {
		t.Fatalf("reading justfile: %v", err)
	}
	m := crossTargets.FindStringSubmatch(string(justfile))
	if m == nil {
		t.Fatalf("the justfile no longer declares CROSS_TARGETS as a quoted list; update this " +
			"pattern or restore the line")
	}
	targets := slices.Collect(strings.FieldsSeq(m[1]))
	if len(targets) < 3 {
		t.Fatalf("CROSS_TARGETS holds %d entries (%v), too few to be the real list: the pattern "+
			"or the line is not reading what it thinks", len(targets), targets)
	}
	for _, tgt := range targets {
		if n := strings.Count(tgt, "/"); n != 1 {
			t.Errorf("CROSS_TARGETS holds %q, which has %d slashes; the recipe's loop splits it "+
				"once into GOOS and GOARCH", tgt, n)
		}
	}

	doc, err := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	if err != nil {
		t.Fatalf("reading AGENTS.md: %v", err)
	}
	claim := agentsCrossTargets.FindStringSubmatch(string(doc))
	if claim == nil {
		t.Fatalf("AGENTS.md no longer states the cross-build platform count as \"N 个平台的 " +
			"CGO_ENABLED=0 构建\"; update this pattern or restore the sentence")
	}
	if claim[1] != strconv.Itoa(len(targets)) {
		t.Errorf("AGENTS.md says `just cross` builds %s platforms; the justfile's CROSS_TARGETS "+
			"holds %d (%v)", claim[1], len(targets), targets)
	}
}

var (
	crossTargets       = regexp.MustCompile(`(?m)^CROSS_TARGETS\s*:=\s*"([^"]*)"\s*$`)
	agentsCrossTargets = regexp.MustCompile(`(\d+) 个平台的 CGO_ENABLED=0 构建`)
)
