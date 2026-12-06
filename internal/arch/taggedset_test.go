package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestDocsAgreeOnWhichReleasesAreTagged holds the three documents that state the tagged set.
//
// docs/models.md, docs/cli.md and docs/performance.md each say which releases exist, and each
// needs the reader to know which of their version markers are history and which are a plan.
// TestReadmeContainerTagIsTheNewestRelease checks the one tag the README names, and
// TestCzVersionMatchesTheNewestTag checks the field cz reads; neither looks at these lists, so
// tagging v0.4.0 would leave all three claiming three releases.
//
// The count and the names are both checked. A rewritten sentence that keeps three named tags but
// changes the count, or keeps the count and drops a name, is a different error and fails with a
// different message.
func TestDocsAgreeOnWhichReleasesAreTagged(t *testing.T) {
	root := repoRoot(t)
	docs := []string{
		filepath.Join("docs", "models.md"),
		filepath.Join("docs", "cli.md"),
		filepath.Join("docs", "performance.md"),
	}

	tags := gitTags(t, root)
	if len(tags) == 0 {
		t.Skip("no git tags in this checkout, so there is no tagged set to compare against")
	}
	want := slices.Clone(tags)
	slices.Sort(want)

	for _, rel := range docs {
		raw, err := os.ReadFile(filepath.Join(root, rel))
		if err != nil {
			t.Fatalf("reading %s: %v", rel, err)
		}
		// The sentence is wrapped, so the gap between the count and the verb has to allow a
		// newline. Matching a single space there was the first attempt and it found nothing in
		// docs/models.md, where "Three" ends the line.
		m := taggedSentence.FindStringSubmatch(string(raw))
		if m == nil {
			t.Fatalf("%s no longer states which releases are tagged in the form this test reads; "+
				"restore the sentence or update taggedSentence", rel)
		}
		count, window := m[1], m[2]
		names := make([]string, 0, 4)
		for _, tm := range tagInProse.FindAllStringSubmatch(window, -1) {
			names = append(names, tm[1])
		}
		if len(names) < 1 {
			t.Fatalf("%s's sentence names no tags; tagInProse has stopped matching them", rel)
		}
		got := slices.Clone(names)
		slices.Sort(got)

		if !slices.Equal(got, want) {
			t.Errorf("%s says the tagged releases are %v; the repository has %v. Tagging a "+
				"release means updating every document that lists the tagged set -- this sentence "+
				"is how a reader tells history from a plan", rel, got, want)
		}
		if n, ok := taggedCountWord[strings.ToLower(count)]; ok && n != len(want) {
			t.Errorf("%s says %s releases are tagged; the repository has %d", rel, count, len(want))
		}
	}
}

var (
	// taggedSentence captures the count word and the text after "tagged".
	// Both sentences put the count first and the verb after it, but they differ in between:
	// "Three have been tagged" in models.md and cli.md, "Three of them are tagged" in
	// performance.md. One alternative for each shape keeps the count in the same group.
	taggedSentence = regexp.MustCompile(
		`(?s)\b(\w+)\s+(?:have\s+been|of them are)\s+tagged(.{0,160})`)
	// tagInProse matches one backticked v-prefixed tag.
	tagInProse = regexp.MustCompile("`(v[0-9]+\\.[0-9]+\\.[0-9]+)`")
)

// taggedCountWord covers the spellings the sentence uses for its count.
var taggedCountWord = map[string]int{
	"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
}
