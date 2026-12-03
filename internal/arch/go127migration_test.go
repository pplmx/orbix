package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// TestGo127DocCountsTheUnmarshalTypeErrorSites holds docs/modern-go.md's migration note to the code.
//
// The section on switching to encoding/json v2 ends by saying the change is not an import swap:
// v2 reports type failures as *json.SemanticError, so the errors.As sites have to be rebuilt
// against a different type. That sentence is the whole argument for why the migration is real
// work, and it names both a count and five exact lines -- each of which goes stale the moment
// someone adds a sixth check or moves one of these.
//
// The number is written twice, in two sentences making different arguments from it, so both are
// checked. Guarding only one let an injection into the other stay green, which is what the first
// version of this test did.
func TestGo127DocCountsTheUnmarshalTypeErrorSites(t *testing.T) {
	root := repoRoot(t)
	doc, err := os.ReadFile(filepath.Join(root, "docs", "modern-go.md"))
	if err != nil {
		t.Fatalf("reading docs/modern-go.md: %v", err)
	}
	src, err := os.ReadFile(filepath.Join(root, "internal", "server", "server.go"))
	if err != nil {
		t.Fatalf("reading server.go: %v", err)
	}

	// The declaration lines, not every mention: the type also appears in a doc comment and in two
	// function signatures, and those are not the errors.As sites the document counts.
	declLines := map[int]bool{}
	for _, loc := range typeCheckSite.FindAllStringIndex(string(src), -1) {
		declLines[strings.Count(string(src[:loc[0]]), "\n")+1] = true
	}
	if len(declLines) < 3 {
		t.Fatalf("found %d declaring lines in server.go, too few to be the real set; "+
			"typeCheckSite has stopped matching them", len(declLines))
	}

	counts := go127TypeCheckCount.FindAllStringSubmatch(string(doc), -1)
	if len(counts) != 2 {
		t.Fatalf("docs/modern-go.md states the number of errors.As sites in %d places, want 2; "+
			"restore both sentences or update go127TypeCheckCount", len(counts))
	}
	for _, m := range counts {
		want, ok := smallNumbers[strings.TrimSpace(m[1])]
		if !ok {
			n, err := strconv.Atoi(strings.TrimSpace(m[1]))
			if err != nil {
				t.Fatalf("a count in docs/modern-go.md is %q, neither a word this test knows nor an "+
					"integer; add it to smallNumbers", m[1])
			}
			want = n
		}
		if want != len(declLines) {
			t.Errorf("docs/modern-go.md says %d errors.As sites need to change with v2; server.go "+
				"has %d", want, len(declLines))
		}
	}

	// Each line the document cites has to still be one of them. A moved declaration makes the
	// argument read as "five places, one of which no longer exists".
	named := go127TypeCheckLine.FindAllStringSubmatch(string(doc), -1)
	if len(named) < 3 {
		t.Fatalf("docs/modern-go.md no longer cites the sites by line number (%d found); restore "+
			"them or update go127TypeCheckLine", len(named))
	}
	for _, n := range named {
		raw := n[1]
		if raw == "" {
			raw = n[2]
		}
		line, err := strconv.Atoi(raw)
		if err != nil {
			continue
		}
		if !declLines[line] {
			t.Errorf("docs/modern-go.md cites server.go:%d as a site that needs changing for v2, and "+
				"no *json.UnmarshalTypeError declaration is there any more", line)
		}
	}
}

var (
	// typeCheckSite matches a `var x *json.UnmarshalTypeError` declaration, the shape every
	// errors.As site in this package uses.
	typeCheckSite = regexp.MustCompile(`(?m)^\s*var \w+ \*json\.UnmarshalTypeError$`)
	// go127TypeCheckCount reads "这个仓库有 5 处" and "那 5 处", the two places the count appears.
	go127TypeCheckCount = regexp.MustCompile(`(?:有|那) (\w+) 处 `)
	// go127TypeCheckLine reads the citations. The first is written with the full path and the rest
	// as bare `:525` continuations, so both shapes have to match.
	go127TypeCheckLine = regexp.MustCompile(`internal/server/server\.go:(\d+)|` + "`:(\\d+)`")
)

// smallNumbers covers the spellings a count below twenty may use.
var smallNumbers = map[string]int{
	"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}

// TestModernGoDocCitesTheEnvelopeConstructionLine holds the second line reference in that page.
//
// The section on eventEnvelope argues that `len(created) != 1` is vacuously true because the
// envelope is built once, at the top of streamResponse, and every chunk reuses it. The citation
// "server.go:1934" is what makes that checkable, and nothing compared it to the code: measured by
// moving the number to the next line, which points at `if !ok {` and makes the sentence describe
// a construction that is not there -- the whole suite stayed green.
//
// The generic checker (TestDocFileLineCitationsResolve) cannot catch this: 1935 is still a line in
// server.go, so it passes the range test. That is the limit its own comment records, and this is
// the case it names -- a claim in prose about what a line holds.
func TestModernGoDocCitesTheEnvelopeConstructionLine(t *testing.T) {
	root := repoRoot(t)
	doc, err := os.ReadFile(filepath.Join(root, "docs", "modern-go.md"))
	if err != nil {
		t.Fatalf("reading docs/modern-go.md: %v", err)
	}
	m := modernGoEnvelopeRef.FindStringSubmatch(string(doc))
	if m == nil {
		t.Fatalf("docs/modern-go.md no longer cites the envelope construction by line number; " +
			"restore that or update this pattern")
	}
	n, err := strconv.Atoi(m[1])
	if err != nil {
		t.Fatalf("the cited line %q is not a number", m[1])
	}

	src, err := os.ReadFile(filepath.Join(root, "internal", "server", "server.go"))
	if err != nil {
		t.Fatalf("reading server.go: %v", err)
	}
	lines := strings.Split(strings.TrimRight(string(src), "\n"), "\n")
	if n < 1 || n > len(lines) {
		t.Fatalf("docs/modern-go.md cites server.go:%d, which is not a line in a %d-line file",
			n, len(lines))
	}
	if got := lines[n-1]; !strings.Contains(got, "eventEnvelope{") {
		t.Errorf("docs/modern-go.md says the envelope is constructed at server.go:%d, but that "+
			"line reads %q -- the sentence argues from a construction that is not there",
			n, strings.TrimSpace(got))
	}
}

// modernGoEnvelopeRef captures the line number in "the envelope is constructed at (server.go:1934)".
var modernGoEnvelopeRef = regexp.MustCompile(`在 ` + "`streamResponse`" + ` 开头构造一次（` + "`server\\.go:(\\d+)`" + `）`)
