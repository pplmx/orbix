package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"testing"
)

// TestCzVersionMatchesTheNewestTag holds .cz.toml's version to the tag list.
//
// `cz bump` reads that field to decide what the next version is: with version = "0.3.0" and a
// feat commit since the last release it prints "bump: version 0.3.0 -> 0.4.0". If the field and
// the newest tag disagree, the preview is computed from the wrong starting point and the release
// that follows repeats or skips a number -- and nothing in the repository noticed, because the
// only test naming this file checks that it exists, not what it says.
//
// TestReadmeContainerTagIsTheNewestRelease already holds the container example to the newest
// tag, and TestChangelogHeaderNamesTheNewestRelease holds CHANGELOG's header to the tag list.
// This is the third place the release number is written down.
func TestCzVersionMatchesTheNewestTag(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, ".cz.toml"))
	if err != nil {
		t.Fatalf("reading .cz.toml: %v", err)
	}

	m := czVersion.FindStringSubmatch(string(raw))
	if m == nil {
		t.Fatalf(".cz.toml no longer states a version in the form this test reads; restore the " +
			"`version = \"x.y.z\"` line or update czVersion")
	}
	declared := m[1]

	tags := gitTags(t, root)
	if len(tags) == 0 {
		// This repository has three tags. Zero means the checkout has none -- a source archive
		// rather than a clone -- and then there is nothing to compare against. Skipping says that
		// more accurately than either answer, and it is right here (the claim is relative to a tag)
		// and wrong for guards whose claim holds without one.
		t.Skip("no git tags in this checkout, so .cz.toml's version has nothing to agree with")
	}

	// Sort by semver rather than by string: v0.10.0 has to outrank v0.9.0.
	sorted := slices.Clone(tags)
	slices.SortFunc(sorted, compareSemver)
	newest := sorted[len(sorted)-1]
	want, ok := cutVPrefix(newest)
	if !ok {
		t.Fatalf("the newest tag is %q, which does not start with v; tag_format is \"v$version\" "+
			"in .cz.toml, so this test cannot read it", newest)
	}
	if declared != want {
		t.Errorf(".cz.toml says version = %q and the newest tag is %s; cz bump computes the next "+
			"release from that field, so the preview and the tag would disagree about where the "+
			"current release ends", declared, newest)
	}

	// major_version_zero makes a feat commit bump the minor version while the major is zero, so
	// 0.3.0 -> 0.4.0 rather than 1.0.0. Turning it off would silently change what `just
	// release-preview` prints for every feat commit, which is the kind of change this file's
	// absence made invisible.
	if !czMajorZero.MatchString(string(raw)) {
		t.Errorf(".cz.toml no longer sets major_version_zero = true; with it off a feat commit " +
			"bumps the major version, so the next release would be v1.0.0 rather than v0.4.0. " +
			"If that is intended, update this test rather than the file")
	}
}

// compareSemver orders two v-prefixed tags by their numeric parts.
func compareSemver(a, b string) int {
	pa, pb := semverParts(a), semverParts(b)
	for i := 0; i < len(pa) && i < len(pb); i++ {
		if pa[i] != pb[i] {
			if pa[i] < pb[i] {
				return -1
			}
			return 1
		}
	}
	return len(pa) - len(pb)
}

// semverParts returns the numeric components of a v-prefixed tag, treating anything after a
// hyphen as pre-release and therefore lower than the release it precedes.
func semverParts(tag string) []int {
	body, _ := cutVPrefix(tag)
	out := make([]int, 0, 4)
	cur := 0
	inNumber := false
	for _, r := range body {
		switch {
		case r >= '0' && r <= '9':
			cur = cur*10 + int(r-'0')
			inNumber = true
		case r == '.':
			if inNumber {
				out = append(out, cur)
			}
			cur, inNumber = 0, false
		default:
			// A pre-release marker: everything after it sorts below the plain release, which the
			// -1 appended here arranges.
			if inNumber {
				out = append(out, cur)
			}
			return append(out, -1)
		}
	}
	if inNumber {
		out = append(out, cur)
	}
	return out
}

// cutVPrefix strips the leading v from a tag.
func cutVPrefix(tag string) (string, bool) {
	if len(tag) > 1 && tag[0] == 'v' {
		return tag[1:], true
	}
	return tag, false
}

var (
	// czVersion captures the version field of .cz.toml.
	czVersion = regexp.MustCompile(`(?m)^version = "([0-9]+\.[0-9]+\.[0-9]+)"`)
	// czMajorZero matches the setting that keeps a feat commit on the minor version while the
	// major is zero.
	czMajorZero = regexp.MustCompile(`(?m)^major_version_zero = true$`)
)
