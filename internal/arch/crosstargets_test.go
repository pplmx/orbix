package arch

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestAgentsDocCrossTargetCountMatchesTheJustfile checks the count the docs give for `just cross`.
//
// The sentence is: "5 个平台的 CGO_ENABLED=0 构建；编译后读回产物里的 `build\tCGO_ENABLED=0`
// 标记". Five is the length of the justfile's CROSS_TARGETS list, and nothing compared the two.
// Adding a platform there without updating the sentence leaves it describing a narrower gate than
// the one that runs; removing one leaves the sentence claiming coverage the recipe no longer has,
// which is the direction that matters, because a reader trusts it when deciding whether a platform
// is supported.
//
// The claim is checked against the list rather than against a restated number, so the two cannot
// drift. The list is also checked for the shape the recipe's loop depends on -- every entry has
// exactly one slash -- because a malformed entry would make the loop build the wrong thing and
// this count would still be right.
//
// The sentence has moved once already: it lived in AGENTS.md, and c9e9ad4 took the recipe facts out
// of that file, so this guard went on passing while reading nothing but the justfile. It reads
// docs/engineering-notes.md now, and a rewrite that removes the row fails here instead of leaving
// the count unread.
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

	// The count in the doc, read back and compared with the list. A pattern that no longer matches
	// is an error rather than a skip: a row that was reworded would otherwise stop being read
	// while this stays green.
	notes, err := os.ReadFile(filepath.Join(root, "docs", "engineering-notes.md"))
	if err != nil {
		t.Fatalf("reading docs/engineering-notes.md: %v", err)
	}
	d := crossDocCount.FindStringSubmatch(string(notes))
	if d == nil {
		t.Fatalf("docs/engineering-notes.md no longer states the cross-build target count as a " +
			"row of the CI job table; restore that phrasing or update crossDocCount")
	}
	var documented int
	if _, err := fmt.Sscanf(d[1], "%d", &documented); err != nil {
		t.Fatalf("the doc gives the cross-build target count as %q, which is not a number: %v",
			d[1], err)
	}
	if documented != len(targets) {
		t.Errorf("docs/engineering-notes.md says %d platforms; the justfile's CROSS_TARGETS "+
			"holds %d (%v)", documented, len(targets), targets)
	}
}

var (
	crossTargets  = regexp.MustCompile(`(?m)^CROSS_TARGETS\s*:=\s*"([^"]*)"\s*$`)
	crossDocCount = regexp.MustCompile("(?m)^\\|\\s*cross-build\\s*\\|\\s*(\\d+)\\s*个平台的 `CGO_ENABLED=0`")
)
