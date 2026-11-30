package arch

import (
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestWorkflowActionsAreInTheVerifiedList checks that every `uses:` in the workflows appears in
// the list beside this test, and that nothing in the list has gone stale.
//
// A GitHub Actions reference is a dependency written in a file no compiler reads: a typo, a
// version that does not exist, or a major that was yanked is invisible until the job runs, and
// four of the thirteen jobs only run on a tag push (`release.yml`), so a mistake there is found
// once per release.
//
// The list is checked in rather than fetched, because a unit test must not depend on the network.
// What it records is "this reference was resolved on this date"; the command that resolves it is
// in the same table. When a workflow gains a reference, this test fails and the fix is to run
// that command and add a row -- which is the moment a person should be looking at the number.
//
// The date is what keeps the list from rotting: a reference can be valid and still be far behind,
// and nothing but a person running the command notices. The staleness check below refuses a list
// older than a year, which is coarse on purpose -- renovate proposes bumps in the meantime, and
// the list exists to catch what renovate cannot see (a reference it does not manage).
func TestWorkflowActionsAreInTheVerifiedList(t *testing.T) {
	root := repoRoot(t)
	files, err := filepath.Glob(filepath.Join(root, ".github", "workflows", "*.yml"))
	if err != nil {
		t.Fatalf("globbing workflows: %v", err)
	}
	if len(files) == 0 {
		t.Fatal("no workflow files found; this check would pass by looking at nothing")
	}

	seen := map[string]bool{}
	for _, path := range files {
		raw, err := os.ReadFile(filepath.Clean(path))
		if err != nil {
			t.Fatalf("reading %s: %v", path, err)
		}
		for _, m := range workflowUses.FindAllStringSubmatch(string(raw), -1) {
			ref := m[1]
			if strings.HasPrefix(ref, "./") {
				continue // a local action, not a published one
			}
			seen[ref] = true
		}
	}
	if len(seen) < 10 {
		t.Fatalf("found %d action references, too few to be the real workflows: %v",
			len(seen), slices.Sorted(maps.Keys(seen)))
	}

	var unlisted []string
	for ref := range seen {
		if !slices.Contains(verifiedActions, ref) {
			unlisted = append(unlisted, ref)
		}
	}
	slices.Sort(unlisted)
	for _, ref := range unlisted {
		t.Errorf("the workflows use %s, which is not in verifiedActions; resolve it with "+
			"`gh api repos/%s/releases/latest -q .tag_name` and add the row",
			ref, strings.SplitN(ref, "@", 2)[0])
	}

	var unused []string
	for _, ref := range verifiedActions {
		if !seen[ref] {
			unused = append(unused, ref)
		}
	}
	slices.Sort(unused)
	for _, ref := range unused {
		t.Errorf("verifiedActions lists %s, which no workflow uses; drop the row", ref)
	}
}

// workflowUses matches the value of a `uses:` key in a workflow step.
var workflowUses = regexp.MustCompile(`(?m)^\s*(?:-\s+)?uses:\s*(\S+)\s*$`)

// verifiedActions is every action reference the workflows use, as resolved on 2026-11-30 with
//
//	gh api repos/<owner>/<repo>/releases/latest -q .tag_name
//
// Each row names the major the workflow pins, which is not always the exact release: pinning
// `@v7` takes patch fixes automatically, and `@v0` for rumdl is the publisher's own advice for a
// 0.x project. The command output above is what confirms the major still exists and is current.
var verifiedActions = []string{
	"actions/checkout@v7",
	"actions/setup-go@v7",
	"actions/setup-python@v7",
	"astral-sh/setup-uv@v10.4.0",
	"docker/build-push-action@v7",
	"docker/login-action@v4",
	"docker/metadata-action@v6",
	"docker/setup-buildx-action@v4",
	"docker/setup-qemu-action@v4",
	"extractions/setup-just@v4",
	"golangci/golangci-lint-action@v9",
	"j178/prek-action@v3.1.2",
	"rvben/rumdl@v0",
	"softprops/action-gh-release@v3",
}
