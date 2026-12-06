package arch

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// TestDocsExplainTheirVersionMarkers keeps the status columns honest about what a marker means.
//
// docs/models.md and docs/cli.md mark every row with a release version. When this was written the
// repository had no tags, so the marker was a plan and the paragraph had to say so -- otherwise a
// reader who saw "v0.3" and went looking for a release would conclude the project was further
// along than it was.
//
// There are tags now (v0.1.0, v0.2.0, v0.3.0), which inverts the requirement rather than removing
// it: a marker at or below the newest tag names a release that exists, and a marker above it is
// still a plan. So the paragraphs have to distinguish the two. This test used to skip as soon as
// any tag existed, with a message saying the markers "could be checked against the tag list" --
// and that skip is why both documents went on saying "no release has been tagged yet" for two
// releases. A guard that disables itself when its premise changes is a guard that stops reporting
// exactly when it starts mattering.
//
// It checks three things per document: that markers exist at all (so the paragraph and this test
// are removed together when they are no longer wanted), that the paragraph names the tagged
// releases, and that every marker either matches a tag or is above the newest one. It still does
// not judge which version a row should carry.
func TestDocsExplainTheirVersionMarkers(t *testing.T) {
	root := repoRoot(t)
	allTags := gitTags(t, root)
	newest := newestTagMinor(t, allTags)

	checked := 0
	for _, name := range []string{"models.md", "cli.md", "performance.md"} {
		path := filepath.Join(root, "docs", name)
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("reading %s: %v", name, err)
		}
		text := string(raw)
		if !versionMarker.MatchString(text) {
			t.Errorf("docs/%s no longer carries version markers; this check and the paragraph "+
				"it guards are both obsolete and should be removed together", name)
			continue
		}
		checked++

		// Every marker has to be a release that exists, or one past the newest. A marker in
		// between would name a version nobody can find.
		for _, m := range versionMarker.FindAllString(text, -1) {
			minor := markerMinor(t, m)
			if minor > newest {
				continue
			}
			if !tagExists(allTags, m) {
				t.Errorf("docs/%s marks a row %s, which is at or below the newest tag (v0.%d) "+
					"but has no tag of its own; either the marker is wrong or the release was "+
					"never made", name, m, newest)
			}
		}

		// The paragraph has to say which releases exist, because a reader needs to know
		// whether a marker is history or a plan.
		lower := strings.ToLower(text)
		if strings.Contains(lower, "no release has been") {
			t.Errorf("docs/%s says no release has been tagged, but %d tags exist "+
				"(v0.1.0 .. v0.%d.0): the markers now name releases that exist and the "+
				"paragraph has to say so", name, newest, newest)
		}
		if !strings.Contains(lower, "tagged") {
			t.Errorf("docs/%s marks rows with release versions without saying anything about "+
				"which of them have been tagged, so a reader cannot tell history from a plan",
				name)
		}

		// The threshold the paragraph states, checked against the tags rather than against
		// the word "tagged". Both documents say a marker "at or below `v0.N`" names a release
		// that exists; that N is a claim about the tag list, and a guard that only asks whether
		// the word appears accepts any N at all. Measured: rewriting models.md's `v0.3` to
		// `v0.1` -- which makes the sentence claim that a v0.2 or v0.3 marker is history --
		// left this test green.
		if m := statedThreshold.FindStringSubmatch(text); m != nil {
			if got := markerMinor(t, m[1]); got != newest {
				t.Errorf("docs/%s says a marker at or below %s names a release that exists, but "+
					"the newest tag is v0.%d.0; lower markers would be promised releases with "+
					"no tag", name, m[1], newest)
			}
		}
	}
	if checked < 2 {
		t.Fatalf("only %d documents were checked, so the list above is out of date", checked)
	}
}

// statedThreshold captures the version a document claims is the newest tagged release.
//
// Both spellings in use: models.md says "a marker at or below `v0.3` names a release that exists",
// and a rewrite that keeps the meaning will keep some phrase of this shape. A document that stops
// stating a threshold at all is not failed here -- markerRows above already requires the word
// "tagged" -- but a document that states one is held to it.
var statedThreshold = regexp.MustCompile("at or below `?(v0\\.\\d+)`?")

// TestReadmeContainerTagIsTheNewestRelease holds README's container example to the newest tag.
//
// README's container example is the first command a reader copies. Nothing read it until
// `just check-guard` turning its tag into 0.3.9 left the whole suite green --
// TestDocsExplainTheirVersionMarkers covers the version markers in docs/models.md, cli.md and
// performance.md, and README is not one of the three.
//
// The first version of this test asked whether the tag exists, which is the weaker half of the
// claim. A tag that exists but is not the newest is a README that tells a reader the project is
// one release behind: the example still runs, so nothing is visibly broken, and every release
// makes it staler by one. That is what happened -- `v0.4.0` was cut without this file being
// touched, and the example went on pulling 0.3.0 while `TestReleaseWorkflowProducesTheTagsReadme
// Promises` compared that same literal against itself.
//
// Both halves are now asserted. A tag that does not exist fails with "manifest unknown", which a
// reader cannot tell from a broken registry; a tag that exists but is old fails silently, which
// is the worse failure of the two because nobody reports it.
func TestReadmeContainerTagIsTheNewestRelease(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "README.md"))
	if err != nil {
		t.Fatalf("reading README.md: %v", err)
	}
	m := readmeImageTag.FindStringSubmatch(string(raw))
	if m == nil {
		t.Fatalf("README.md no longer shows a ghcr.io image tag this test can read; update the " +
			"pattern or restore the example")
	}
	tags := gitTags(t, root)
	if len(tags) == 0 {
		t.Fatalf("no git tags exist; this test's premise is that some do. Restore the " +
			"\"no release has been tagged yet\" check or delete this test with its paragraph")
	}

	tag := "v" + m[1]
	newest := newestTag(t, tags)
	if tag != newest {
		// One message for both failures: a tag that is absent and a tag that is merely old are
		// the same mistake -- the example was not updated when a release was cut -- and naming
		// the newest tag is what the reader needs either way.
		t.Errorf("README.md's container example pulls %s, and the newest tag is %s. An old tag "+
			"still resolves, so a reader gets a working command that is one release behind; "+
			"update the example and the `Tags are` sentence below it when cutting a release. "+
			"Tags present: %v", tag, newest, tags)
	}
}

// TestReadmeContainerFactsMatchTheImageTheyDescribe checks two more figures in README's
// container section: the uid the image runs as, and the shutdown grace a reader is told about.
//
// Both are stated as facts about what the image does, both propagate to commands a reader copies
// (`chown` to that uid, `docker stop -t` above that many seconds), and neither was read:
// `just check-guard` turning 65534 into 65535, or "default five seconds" into six, left the suite
// green.
//
// The uid is read from the Dockerfile, which is what actually builds the image, rather than from
// a literal restated here. The grace is read from cmd/orbix's own constant, which is what `serve
// --shutdown-grace` defaults to.
//
// Not checked: "docker stop waits ten seconds by default". That figure is Docker's, not this
// repository's -- nothing here can recompute it, and a test would only be restating the sentence.
func TestReadmeContainerFactsMatchTheImageTheyDescribe(t *testing.T) {
	root := repoRoot(t)
	readme, err := os.ReadFile(filepath.Join(root, "README.md"))
	if err != nil {
		t.Fatalf("reading README.md: %v", err)
	}

	dockerfile, err := os.ReadFile(filepath.Join(root, "Dockerfile"))
	if err != nil {
		t.Fatalf("reading Dockerfile: %v", err)
	}
	uid := dockerfileUID.FindStringSubmatch(string(dockerfile))
	if uid == nil {
		t.Fatalf("Dockerfile no longer declares ARG UID=<n>; this test reads it to compare " +
			"against README")
	}
	if m := readmeUID.FindStringSubmatch(string(readme)); m == nil {
		t.Errorf("README.md no longer states the process uid; update this pattern or restore " +
			"the sentence")
	} else if m[1] != uid[1] {
		t.Errorf("README.md says the process runs as uid %s; the Dockerfile builds it with "+
			"ARG UID=%s", m[1], uid[1])
	}

	serveSrc, err := os.ReadFile(filepath.Join(root, "cmd", "orbix", "serve.go"))
	if err != nil {
		t.Fatalf("reading serve.go: %v", err)
	}
	grace := shutdownGraceConst.FindStringSubmatch(string(serveSrc))
	if grace == nil {
		t.Fatalf("serve.go no longer declares shutdownGrace as a literal; this test reads it " +
			"to compare against README")
	}
	if m := readmeGrace.FindStringSubmatch(string(readme)); m == nil {
		t.Errorf("README.md no longer states the shutdown grace as \"default N seconds\"; " +
			"update this pattern or restore the sentence")
	} else if got, ok := archNumber(m[1]); !ok {
		t.Errorf("README.md states the grace as %q, which this test cannot read as a number", m[1])
	} else if want := archAtoi(t, grace[1]); got != want {
		t.Errorf("README.md says --shutdown-grace defaults to %s seconds; serve.go declares %d",
			m[1], want)
	}
}

// archNumber reads a small written-out number. README spells the grace out ("five seconds") while
// the constant is a digit, and the map stops where README would stop spelling it out.
func archNumber(s string) (int, bool) {
	if n, err := strconv.Atoi(s); err == nil {
		return n, true
	}
	n, ok := map[string]int{
		"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
		"six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
	}[strings.ToLower(s)]
	return n, ok
}

var (
	dockerfileUID      = regexp.MustCompile(`ARG UID=(\d+)`)
	readmeUID          = regexp.MustCompile(`The process is uid (\d+)`)
	shutdownGraceConst = regexp.MustCompile(`const shutdownGrace = (\d+) \* time\.Second`)
	readmeGrace        = regexp.MustCompile(`default (\w+) seconds`)
)

// readmeImageTag captures the image reference in README's docker run example.
var readmeImageTag = regexp.MustCompile(`ghcr\.io/pplmx/orbix:(\d+\.\d+\.\d+)`)

// newestTag returns the highest release tag, and fails when there is none.
//
// It sorts the v-prefixed tags semver rather than by string, so v0.10.0 outranks v0.9.0, and
// reuses compareSemver -- the same ordering .cz.toml's guard uses. Three tests ask "is this the
// newest release", and a second comparison written here would be a second place for the ordering
// to be wrong.
func newestTag(t *testing.T, tags []string) string {
	t.Helper()
	releases := slices.DeleteFunc(slices.Clone(tags), func(tag string) bool {
		_, ok := cutVPrefix(tag)
		return !ok
	})
	if len(releases) == 0 {
		t.Fatalf("tags %v carry no v-prefixed release this test can read", tags)
	}
	slices.SortFunc(releases, compareSemver)
	return releases[len(releases)-1]
}

// newestTagMinor returns the minor number of the highest v0.N.0 tag, and fails when there is none.
//
// The helper this replaced returned the tag list and the caller skipped on it being non-empty.
// Reading only the newest minor keeps the arithmetic in one place: a marker is history when its
// minor is at or below this number.
func newestTagMinor(t *testing.T, tags []string) int {
	t.Helper()
	if len(tags) == 0 {
		t.Fatalf("no tags exist; this test's premise is that some do. Restore the " +
			"\"no release has been tagged yet\" check or delete this test with its paragraph")
	}
	newest := 0
	for _, tag := range tags {
		if m := regexp.MustCompile(`^v0\.(\d+)\.(\d+)$`).FindStringSubmatch(tag); m != nil {
			newest = max(newest, archAtoi(t, m[1]))
		}
	}
	if newest == 0 {
		t.Fatalf("tags %v carry no v0.N.M version this test can read", tags)
	}
	return newest
}

// markerMinor reads the minor number out of a v0.N marker.
func markerMinor(t *testing.T, marker string) int {
	t.Helper()
	m := regexp.MustCompile(`^v0\.(\d+)$`).FindStringSubmatch(marker)
	if m == nil {
		t.Fatalf("%q is not a v0.N marker; versionMarker and this pattern disagree", marker)
	}
	return archAtoi(t, m[1])
}

// tagExists reports whether a v0.N marker has a matching v0.N.M tag.
//
// It takes the already-listed tags rather than running git again, so the caller's single `git tag`
// is the one this test's conclusions rest on.
func tagExists(tags []string, marker string) bool {
	for _, tag := range tags {
		if strings.HasPrefix(tag, marker+".") {
			return true
		}
	}
	return false
}

// versionMarker matches a v0.N marker.
var versionMarker = regexp.MustCompile(`\bv0\.(\d+)\b`)

// gitTags lists the repository's tags.
func gitTags(t *testing.T, dir string) []string {
	t.Helper()
	out, err := exec.Command("git", "-C", dir, "tag", "--list").Output()
	if err != nil {
		t.Fatalf("git tag: %v", err)
	}
	return strings.Fields(string(out))
}

// TestChangelogHeaderNamesTheNewestRelease closes the gap the test above leaves.
//
// The list of documents it checks is models.md, cli.md and performance.md. CHANGELOG.md is not on
// it and never was, yet it carries the same kind of claim in its opening paragraph -- and it was
// stale: the header said "this is its first tagged release" through v0.2.0 and v0.3.0 while the
// same file listed all three under `##` headings. A reader who stopped at the header would
// conclude one release existed.
//
// The marker check above cannot cover this file: CHANGELOG.md has no `v0.N` row markers, it has
// `## v0.N.M` section headings, and the versionMarker pattern requires the `v0.N` form. So this
// asserts the two things that actually go wrong here -- a header that claims there is no prior
// release, and a header that names a release other than the newest tag.
func TestChangelogHeaderNamesTheNewestRelease(t *testing.T) {
	root := repoRoot(t)
	allTags := gitTags(t, root)
	newest := newestTagMinor(t, allTags)

	raw, err := os.ReadFile(filepath.Join(root, "CHANGELOG.md"))
	if err != nil {
		t.Fatalf("reading CHANGELOG.md: %v", err)
	}
	// Only the opening paragraph, so a historical sentence in a later section cannot trip this.
	header, _, _ := strings.Cut(string(raw), "\n## ")

	lower := strings.ToLower(header)
	for _, phrase := range []string{"first tagged release", "no release has been"} {
		if strings.Contains(lower, phrase) {
			t.Errorf("CHANGELOG.md's header says %q, but %d tags exist (up to v0.%d.0) and the "+
				"file lists them under their own headings: the header contradicts the body",
				phrase, len(allTags), newest)
		}
	}

	newestTag := "v0." + strconv.Itoa(newest) + ".0"
	if !strings.Contains(header, newestTag) {
		t.Errorf("CHANGELOG.md's header does not name %s, the newest tag, so a reader cannot tell "+
			"how far along the project is from the top of the file", newestTag)
	}
}
