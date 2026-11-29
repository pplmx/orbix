package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// TestPreCrossCheckDocstringCountsTheFamiliesItCovers holds scripts/pre_xcheck.py's claim about
// its own coverage to the tables it dispatches on.
//
// The docstring said "Four families are covered" while the script had grown to ten -- six single
// patterns and four two-pass lists. Nothing read either number; only the run's last line reported
// the real one. A reader deciding whether a family is cross-checked would have taken the sentence,
// and the sentence was several additions out of date.
func TestPreCrossCheckDocstringCountsTheFamiliesItCovers(t *testing.T) {
	root := repoRoot(t)
	src, err := os.ReadFile(filepath.Join(root, "scripts", "pre_xcheck.py"))
	if err != nil {
		t.Fatalf("reading pre_xcheck.py: %v", err)
	}

	single := pyTableKeys(string(src), "PATTERNS", "TWO_PASS")
	twoPass := pyTableKeys(string(src), "TWO_PASS", "def split(")
	if len(single) < 4 || len(twoPass) < 2 {
		t.Fatalf("found %d single-pattern and %d two-pass families, too few to be the real "+
			"tables; pyTableKeys has stopped reading them", len(single), len(twoPass))
	}

	m := preCrossCheckCount.FindStringSubmatch(string(src))
	if m == nil {
		t.Fatalf("the docstring no longer states how many families it covers in the form this " +
			"test reads; restore that phrasing or update preCrossCheckCount")
	}
	got, ok := wordToNumber[strings.ToLower(m[1])]
	if !ok {
		n, err := strconv.Atoi(m[1])
		if err != nil {
			t.Fatalf("the docstring's family count is %q, neither a word this test knows nor an "+
				"integer; add it to wordToNumber", m[1])
		}
		got = n
	}
	if want := len(single) + len(twoPass); got != want {
		t.Errorf("the docstring says %d families are covered; the tables hold %d (%d single, "+
			"%d two-pass)", got, want, len(single), len(twoPass))
	}
}

// pyTableKeys returns the quoted keys of the dict literal between the two markers.
func pyTableKeys(src, open, close string) []string {
	i := strings.Index(src, open)
	if i < 0 {
		return nil
	}
	j := strings.Index(src[i:], close)
	if j < 0 {
		return nil
	}
	var keys []string
	for _, m := range pyKeyLine.FindAllStringSubmatch(src[i:i+j], -1) {
		keys = append(keys, m[1])
	}
	return keys
}

var (
	// preCrossCheckCount reads "Ten families are covered" out of the docstring.
	preCrossCheckCount = regexp.MustCompile(`(?m)^([A-Za-z]+|\d+) families are covered:`)
	// pyKeyLine matches one indented "name": entry of a Python dict literal.
	pyKeyLine = regexp.MustCompile(`(?m)^\s+"([a-z0-9-]+)":`)
)

// wordToNumber covers the spellings a docstring count may use. Only the ones up to twenty are
// here: a table that grows past that should switch the sentence to a numeral.
var wordToNumber = map[string]int{
	"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
	"eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
	"fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
	"nineteen": 19, "twenty": 20,
}
