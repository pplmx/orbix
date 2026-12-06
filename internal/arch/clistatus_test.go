package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestCLIDocCommandStatusesNameRealReleases holds docs/cli.md's command table to the tag list.
//
// The table assigns each command the release that introduced it: v0.1 for inspect, run and
// version; v0.2 for bench; v0.3 for chat, serve and healthcheck. Those are stability claims a
// reader plans around -- "this command exists in the version I am installing" -- and nothing
// recomputed them. A row naming a release this repository never tagged would promise a download
// that does not exist, the same failure TestReadmeContainerTagIsTheNewestRelease prevents for the
// container example.
//
// Only the tags named in the table are checked, not which command belongs to which release: that
// is a historical judgement this test cannot recover from the code.
func TestCLIDocCommandStatusesNameRealReleases(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "docs", "cli.md"))
	if err != nil {
		t.Fatalf("reading docs/cli.md: %v", err)
	}

	// Rows are split on pipes rather than matched as one pattern. A single regex over the row kept
	// finding one line out of seven, because the description column is padded to different widths
	// and a pattern tuned to one row rejects the rest -- which reads as "the table has one command"
	// rather than as a broken pattern.
	var rows [][2]string
	for _, line := range strings.Split(string(raw), "\n") {
		cells := strings.Split(line, "|")
		if len(cells) != 5 {
			continue
		}
		command := strings.Trim(strings.TrimSpace(cells[1]), "`")
		status := strings.TrimSpace(cells[3])
		if !strings.HasPrefix(command, "orbix ") || !cliStatus.MatchString(status) {
			continue
		}
		rows = append(rows, [2]string{command, status})
	}
	if len(rows) < 5 {
		t.Fatalf("found %d rows with a status in cli.md, too few to be the command table; the "+
			"table shape changed and this guard is no longer reading it", len(rows))
	}

	tags := gitTags(t, root)
	if len(tags) == 0 {
		// This repository has three tags. Zero means the checkout has none -- a source archive
		// rather than a clone -- and then the claim cannot be tested rather than being false.
		// Skipping is right here and wrong for guards written when there were no releases at all:
		// this one checks a status relative to a tag, so with no tags there is nothing to compare.
		t.Skip("no git tags in this checkout, so there is nothing for the status column to name")
	}

	// The table writes v0.1 for the release tagged v0.1.0, so a status resolves if some tag
	// extends it.
	minor := make([]string, 0, 2*len(tags))
	for _, tag := range tags {
		minor = append(minor, tag)
		if v, ok := strings.CutSuffix(tag, ".0"); ok && !strings.Contains(v[len(v)-1:], ".") {
			minor = append(minor, v)
		}
	}

	for _, row := range rows {
		command, status := row[0], row[1]
		if !slices.Contains(minor, status) {
			t.Errorf("docs/cli.md says %s arrived in %s, and no tag %s exists (tags: %v); a reader "+
				"would install a version that was never released", command, status, status, tags)
		}
	}
}

// cliStatus matches a version cell such as "v0.1".
var cliStatus = regexp.MustCompile(`^v[0-9]+\.[0-9]+$`)
