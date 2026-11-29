package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"testing"
)

// TestEveryTagHasItsOwnChangelogSection holds CHANGELOG.md's sections to the tag list.
//
// TestChangelogHeaderNamesTheNewestRelease checks that the opening paragraph names the newest
// tag, and TestDocsAgreeOnWhichReleasesAreTagged checks the three documents that list the tagged
// set. Neither says anything about the body of this file: a section could be deleted, or a release
// tagged without one, and every guard would stay green while the changelog stopped being a
// complete history.
//
// The direction that matters most is tag -> section. A trailing section with no tag is what the
// changelog looks like between `cz bump` writing it and the tag being created, so that direction
// is allowed and only the other one is fatal.
func TestEveryTagHasItsOwnChangelogSection(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "CHANGELOG.md"))
	if err != nil {
		t.Fatalf("reading CHANGELOG.md: %v", err)
	}

	var sections []string
	for _, m := range changelogSection.FindAllStringSubmatch(string(raw), -1) {
		sections = append(sections, m[1])
	}
	if len(sections) < 2 {
		t.Fatalf("found %d release sections in CHANGELOG.md, too few to be the real history; "+
			"changelogSection has stopped matching them", len(sections))
	}

	tags := gitTags(t, root)
	if len(tags) == 0 {
		t.Skip("no git tags in this checkout, so there is no release history to compare against")
	}

	for _, tag := range tags {
		if !slices.Contains(sections, tag) {
			t.Errorf("CHANGELOG.md has no section for %s, which is tagged. The file is the "+
				"history a reader consults after the fact, and a release missing from it cannot "+
				"be recovered from the commits later", tag)
		}
	}

	// Sections newer than the newest tag are expected: cz writes the entry before the tag
	// exists. A section older than the oldest tag is not -- every release starts at the first.
	for _, s := range sections {
		if slices.Contains(tags, s) {
			continue
		}
		if compareSemver(s, tags[0]) < 0 {
			t.Errorf("CHANGELOG.md describes %s, which is older than %s, the first tag; the file "+
				"would then claim a release that never shipped", s, tags[0])
		}
	}
}

// changelogSection matches a release heading. The date is required: it is what distinguishes a
// released section from the "Unreleased" heading the file may grow later.
var changelogSection = regexp.MustCompile(`(?m)^## (v[0-9]+\.[0-9]+\.[0-9]+) \(\d{4}-\d{2}-\d{2}\)$`)
