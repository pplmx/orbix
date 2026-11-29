package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// TestTokenizeDocStatesTheRealFamilyCounts holds four numbers in internal/tokenize/doc.go.
//
// The paragraph says thirty-four families are implemented, that they cover all hundred names
// llama.cpp recognises, that sixteen of the thirty-four have a reference table, and that the table
// holds 126 cases. All four were handwritten. The audit records that the "34" was checked by hand
// once, after a guard for it was found missing; the other three have never been checked.
//
// Each number comes from a different place, which is why they drift independently: families from
// preFamilyOf's case labels, names from knownPreNames, and the table's two counts from
// pre_reference_cases.go. A regex mistake here shows up as a wrong expectation rather than as a
// failure, so every count is floor-checked before it is compared. Two miscounts happened while
// this test was being written, and both are recorded where their patterns are defined.
func TestTokenizeDocStatesTheRealFamilyCounts(t *testing.T) {
	root := repoRoot(t)
	doc, err := os.ReadFile(filepath.Join(root, "internal", "tokenize", "doc.go"))
	if err != nil {
		t.Fatalf("reading doc.go: %v", err)
	}
	pre, err := os.ReadFile(filepath.Join(root, "internal", "tokenize", "pre.go"))
	if err != nil {
		t.Fatalf("reading pre.go: %v", err)
	}
	ref, err := os.ReadFile(filepath.Join(root, "internal", "tokenize", "pre_reference_cases.go"))
	if err != nil {
		t.Fatalf("reading pre_reference_cases.go: %v", err)
	}

	families := len(preFamilyName.FindAllString(caseLabelsOf(bodyOf(string(pre), "preFamilyOf")), -1))
	names := len(knownPreName.FindAllString(string(pre), -1))
	withTable := len(referenceFamily.FindAllString(string(ref), -1))
	cases := len(referenceCase.FindAllString(string(ref), -1))

	if families < 30 || names < 90 || withTable < 10 || cases < 100 {
		t.Fatalf("counted %d families, %d names, %d families with a table and %d cases; at "+
			"least one pattern has stopped matching, and every number below would be wrong",
			families, names, withTable, cases)
	}
	if withTable > families {
		t.Fatalf("%d families have a reference table but only %d families exist", withTable,
			families)
	}

	for _, tc := range []struct {
		pattern *regexp.Regexp
		got     int
		what    string
	}{
		{familyCountClaim, families, "families implemented"},
		{nameCountClaim, names, "names llama.cpp recognises"},
		{tableCountClaim, withTable, "families with a reference table"},
		{caseCountClaim, cases, "reference cases"},
	} {
		m := tc.pattern.FindStringSubmatch(string(doc))
		if m == nil {
			t.Fatalf("doc.go no longer states the number of %s in the form this test reads; "+
				"restore that phrasing or update the pattern", tc.what)
		}
		want, ok := wordNumbers[strings.ToLower(m[1])]
		if !ok {
			if want, err = strconv.Atoi(m[1]); err != nil {
				t.Fatalf("the number of %s in doc.go is %q, which is neither a word this test "+
					"knows nor an integer; add it to wordNumbers", tc.what, m[1])
			}
		}
		if want != tc.got {
			t.Errorf("doc.go says %d %s; the code has %d", want, tc.what, tc.got)
		}
	}
}

// bodyOf returns the text of a top-level function, up to the next one.
func bodyOf(src, name string) string {
	i := regexp.MustCompile(`(?m)^func ` + regexp.QuoteMeta(name) + `\(`).FindStringIndex(src)
	if i == nil {
		return ""
	}
	rest := src[i[0]:]
	if next := regexp.MustCompile(`(?m)^func `).FindStringIndex(rest[len("func"):]); next != nil {
		return rest[:len("func")+next[0]]
	}
	return rest
}

// caseLabelsOf joins the text of every case label in a switch body, leaving out the statements
// under each arm. A family name has to be counted here rather than over the whole function: the
// body also names its parameter type and the preRule values it returns, and counting those gave 79
// families against the real 34.
func caseLabelsOf(body string) string {
	var b strings.Builder
	for _, m := range caseLabel.FindAllStringSubmatch(body, -1) {
		b.WriteString(m[1])
		b.WriteByte('\n')
	}
	return b.String()
}

// wordNumbers covers the spellings the paragraph uses. Three counts are written as words and one
// as a numeral; matching only numerals would report the other three as "the phrasing changed".
var wordNumbers = map[string]int{
	"thirty-four": 34,
	"hundred":     100,
	"sixteen":     16,
}

var (
	// preFamilyName matches one family type inside a case label.
	preFamilyName = regexp.MustCompile(`\bpre[A-Z][A-Za-z0-9]*\b`)
	// caseLabel matches one `case ...:` label within a switch.
	caseLabel = regexp.MustCompile(`(?m)^\s*case ([^:]+):`)
	// knownPreName matches one entry of the knownPreNames list.
	knownPreName = regexp.MustCompile(`(?m)^\t"[a-z0-9._-]+",$`)
	// referenceFamily matches one family in the reference table. The name goes in a struct field,
	// not a map key. The class must allow the underscore: spark2_5 and tiny_aya are real names, and
	// omitting it made an earlier measurement say fourteen when there are sixteen.
	referenceFamily = regexp.MustCompile(`(?m)^\t\tname: "[a-z0-9._-]+",$`)
	// referenceCase matches one entry inside a family's cases map.
	referenceCase = regexp.MustCompile(`(?m)^\t\t\t"`)
	// familyCountClaim reads "Thirty-four families are implemented".
	familyCountClaim = regexp.MustCompile(`(?i)([a-z-]+) families are implemented`)
	// nameCountClaim reads "covering all hundred names".
	nameCountClaim = regexp.MustCompile(`(?i)covering all ([a-z]+) names`)
	// tableCountClaim reads "Sixteen of the thirty-four have a reference table".
	tableCountClaim = regexp.MustCompile(`(?i)([a-z-]+) of the thirty-four have a reference table`)
	// caseCountClaim reads "(pre_reference_cases.go, 126 cases)".
	caseCountClaim = regexp.MustCompile(`pre_reference_cases\.go, (\d+) cases\)`)
)
