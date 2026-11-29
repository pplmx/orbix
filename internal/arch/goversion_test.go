package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestEveryGoVersionDeclarationAgreesWithGoMod holds the toolchain version to go.mod.
//
// The module's language version is written once, in go.mod, and the code depends on it: generic
// methods are a Go 1.27 feature, so `go build` refuses the module outright when that line says
// 1.26. That much is self-guarding -- the compiler is the check.
//
// What is not self-guarding is every other place the version is written down. CI pins a toolchain
// per job (ten in ci.yml, two in release.yml) and the Dockerfile names a base image tag. Those are
// not compiled against the module, so a wrong one does not fail here; it fails in CI, on a runner,
// after a push. Measured 2026-11-29: rewriting all ten `go-version: "1.27"` lines in ci.yml to
// "1.20" left `go test ./...` green, so the repository's own suite would happily ship a workflow
// that cannot build itself.
//
// The direction of the check is "not older than go.mod", not equality. A job pinned to a newer
// toolchain is a legitimate choice -- a pre-release CI image, say -- and failing it would push a
// contributor to weaken the pin rather than to think about it. The Dockerfile tag is compared the
// same way, because `golang:1.27` names a minor version while go.mod names a full one.
func TestEveryGoVersionDeclarationAgreesWithGoMod(t *testing.T) {
	root := repoRoot(t)
	want := goModVersion(t, root)

	for _, path := range []string{
		filepath.Join(root, ".github", "workflows", "ci.yml"),
		filepath.Join(root, ".github", "workflows", "release.yml"),
		filepath.Join(root, "Dockerfile"),
	} {
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read %s: %v", filepath.Base(path), err)
		}
		name := filepath.Base(path)
		// Two spellings, one fact: `go-version: "1.27"` in a workflow and `FROM golang:1.27` in
		// the Dockerfile. Both are collected so a file that gains a new pin form is caught by the
		// count below rather than skipped.
		var found int
		for _, m := range workflowGoVersion.FindAllStringSubmatch(string(raw), -1) {
			found++
			checkVersionAtLeast(t, name, m[1], want)
		}
		// The `FROM golang:` form only in the Dockerfile, and only as a real instruction.
		//
		// Both qualifiers are load-bearing. ci.yml's docker job has a comment that quotes
		// "`FROM golang:1.27` names a tag" while explaining itself, so scanning this file for
		// the image pattern counted a comment as a declaration and reported eleven pins where
		// there are ten. The pinned form in a Dockerfile always starts the line, so requiring
		// that is enough and does not need a comment stripper.
		if name == "Dockerfile" {
			for _, m := range dockerGoImage.FindAllStringSubmatch(string(raw), -1) {
				found++
				checkVersionAtLeast(t, name, m[1], want)
			}
		}
		if found == 0 {
			t.Errorf("%s declares no Go version this test can read; if the pin moved to another "+
				"form, add it here rather than deleting the check", name)
		}
		// The count, not only the values. The numbers "ten in ci.yml, two in release.yml" are
		// quoted above and in docs/architecture-review.md, and a job added without a go-version
		// line leaves every remaining value correct while the quoted count goes stale. Both
		// spellings are counted together, which is what the sentence means by "declarations".
		if want := quotedPinCount(t, name, root); want > 0 && found != want {
			t.Errorf("%s declares %d Go versions; the document says %d. A job added without a "+
				"go-version line, or one added with, is the usual cause", name, found, want)
		}
	}
}

// checkVersionAtLeast fails when a declaration is older than go.mod's language version.
func checkVersionAtLeast(t *testing.T, file, declared, want string) {
	t.Helper()
	if compareMinor(declared, want) < 0 {
		t.Errorf("%s pins Go %s but go.mod declares %s; the runner would use a toolchain that "+
			"cannot build this module (generic methods need 1.27), and nothing in the local "+
			"suite notices because CI's version is never compiled against the code",
			file, declared, want)
	}
}

// compareMinor orders two Go versions by major then minor, ignoring a patch suffix on either.
func compareMinor(a, b string) int {
	amaj, amin := splitMajorMinor(a)
	bmaj, bmin := splitMajorMinor(b)
	if amaj != bmaj {
		return amaj - bmaj
	}
	return amin - bmin
}

// splitMajorMinor splits "1.27" or "1.27.4" into its first two numbers.
func splitMajorMinor(v string) (int, int) {
	parts := strings.SplitN(v, ".", 3)
	maj, min := 0, 0
	if len(parts) > 0 {
		maj = atoiOrZero(parts[0])
	}
	if len(parts) > 1 {
		min = atoiOrZero(parts[1])
	}
	return maj, min
}

// atoiOrZero parses a decimal, reporting zero for anything else.
//
// A declaration this test cannot parse must not read as "older" or as "fine": it is reported as
// zero, which is older than any real go.mod line, so a vendor's `$( {matrix} )` expression in a
// version field fails loudly instead of passing quietly.
func atoiOrZero(s string) int {
	n := 0
	if s == "" {
		return 0
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return 0
		}
		n = n*10 + int(r-'0')
	}
	return n
}

// pinnedPinCount reads the count each workflow is documented to pin in
// docs/architecture-review.md's paragraph about go-version drift.
//
// The source of truth for "how many" is the audit page, because that is where the claim a reader
// can check lives; keeping a copy here would be a third place to go stale. The paragraphs read
// "`ci.yml` 十个 job 各一个 `go-version: "1.27"`" and "`release.yml` 两个".
func quotedPinCount(t *testing.T, name, root string) int {
	t.Helper()
	// The pattern captures the stem (`ci`, `release`) because the sentence writes the file as
	// `ci.yml`; compare stems rather than file names.
	stem := strings.TrimSuffix(name, ".yml")
	if stem != "ci" && stem != "release" {
		return 0 // the Dockerfile's one FROM line has no quoted count
	}
	raw, err := os.ReadFile(filepath.Join(root, "docs", "architecture-review.md"))
	if err != nil {
		t.Fatalf("reading the audit page: %v", err)
	}
	// The sentence names the file, the count and the word job in that order.
	want := 0
	for _, hit := range pinCountClaim.FindAllStringSubmatch(string(raw), -1) {
		if hit[1] != stem {
			continue
		}
		n, ok := chineseNumerals[hit[2]]
		if !ok {
			t.Fatalf("the audit page states the %s pin count as %q, which this test cannot read",
				name, hit[2])
		}
		if want != 0 && want != n {
			t.Fatalf("the audit page gives two different pin counts for %s: %d and %d",
				name, want, n)
		}
		want = n
	}
	if want == 0 {
		t.Fatalf("the audit page states no pin count for %s; the sentence naming it was "+
			"rewritten or removed", name)
	}
	return want
}

// pinCountClaim captures "`ci.yml` 十个 job" and "`release.yml` 两个". Two shapes, because the
// sentence names the second file by ellipsis: "…`ci.yml` 十个 job 各一个…，`release.yml` 两个".
// One pattern with an optional "个 job" would be one pattern whose two arms the test cannot tell
// apart when it fails.
var pinCountClaim = regexp.MustCompile(
	"`(ci|release)\\.yml` ([一二两三四五六七八九十]+)(?: 个 job)?")

// goModVersion returns the language version declared by go.mod.
func goModVersion(t *testing.T, root string) string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil {
		t.Fatalf("read go.mod: %v", err)
	}
	m := goModGoLine.FindStringSubmatch(string(raw))
	if m == nil {
		t.Fatalf("go.mod has no `go <version>` line this test can read")
	}
	return m[1]
}

// goModGoLine matches go.mod's language version directive.
var goModGoLine = regexp.MustCompile(`(?m)^go (\d+\.\d+(?:\.\d+)?)$`)

// workflowGoVersion matches a setup-go toolchain pin.
var workflowGoVersion = regexp.MustCompile(`go-version:\s*"(\d+\.\d+(?:\.\d+)?)"`)

// dockerGoImage matches the `FROM golang:<version>` base image tag.
//
// The version has to end at the tag or at the first variant suffix, so `golang:1.27-alpine` reads
// as 1.27 rather than as a string this test cannot parse.
var dockerGoImage = regexp.MustCompile(`FROM(?:\s+--platform=\S+)?\s+golang:(\d+\.\d+(?:\.\d+)?)`)

// TestGoModStaysDependencyFree holds the premise of AGENTS.md's whole dependency section.
//
// That section's table opens with a "（无）" row and continues "go.mod 目前没有 require 行，这是结论
// 不是前提" -- every library below it was rejected on the grounds that the standard library
// covers the need. If a require line ever appeared, every one of those rejections would have to be
// re-read, and nothing would say so.
//
// Two signals, because either alone is enough to mean a dependency exists: a require line in
// go.mod, and a go.sum file (which the toolchain creates as soon as a module is downloaded).
func TestGoModStaysDependencyFree(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil {
		t.Fatalf("reading go.mod: %v", err)
	}
	if m := requireLine.FindString(string(raw)); m != "" {
		t.Errorf("go.mod has a require line (%q); AGENTS.md's dependency table says there are none, "+
			"and each rejection in it was argued from that -- re-read the table and update it",
			strings.TrimSpace(m))
	}
	// A go.sum with no require lines in go.mod would be a leftover, not a dependency; either way
	// it is a fact the document does not describe.
	if _, err := os.Stat(filepath.Join(root, "go.sum")); err == nil {
		t.Errorf("a go.sum exists; the document says this module has no dependencies, so either " +
			"one was added or a stray sum is being shipped")
	} else if !os.IsNotExist(err) {
		t.Fatalf("stat go.sum: %v", err)
	}
}

// requireLine matches a require directive at the start of a line, single or block form.
var requireLine = regexp.MustCompile(`(?m)^require\b.*$`)
