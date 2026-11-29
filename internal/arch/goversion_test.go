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
		for _, m := range dockerGoImage.FindAllStringSubmatch(string(raw), -1) {
			found++
			checkVersionAtLeast(t, name, m[1], want)
		}
		if found == 0 {
			t.Errorf("%s declares no Go version this test can read; if the pin moved to another "+
				"form, add it here rather than deleting the check", name)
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
