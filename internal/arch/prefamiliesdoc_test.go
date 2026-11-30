package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestTokenizeDocStatesTheCrossCheckFamilies holds internal/tokenize/doc.go's description of
// scripts/pre_xcheck.py to the families that script actually covers.
//
// The paragraph said "Two families have a second instrument ... gpt2 ... and llama3" while the
// script had grown to ten. Worse than the count, the example list pointed the other way: the
// paragraph above it introduced the eighteen families with no llama.cpp reference table as
// "llama3, qwen2 and gpt2 among them", so the reference page named the three families that have
// the strongest check as examples of ones with only indirect evidence.
//
// TestPreCrossCheckDocstringCountsTheFamiliesItCovers already guards the same fact inside
// pre_xcheck.py's own docstring, and it was written after that sentence went from four to ten
// unchecked. The lesson was applied to the script and not to the package's reference page, which
// is the copy a reader actually opens.
//
// Both numbers are read from the script rather than restated: the count from its tables, and the
// family names from the same tables mapped back to preType identifiers. A name added to either
// place without the sentence following fails here.
func TestTokenizeDocStatesTheCrossCheckFamilies(t *testing.T) {
	root := repoRoot(t)
	doc, err := os.ReadFile(filepath.Join(root, "internal", "tokenize", "doc.go"))
	if err != nil {
		t.Fatalf("reading doc.go: %v", err)
	}
	script, err := os.ReadFile(filepath.Join(root, "scripts", "pre_xcheck.py"))
	if err != nil {
		t.Fatalf("reading pre_xcheck.py: %v", err)
	}
	pre, err := os.ReadFile(filepath.Join(root, "internal", "tokenize", "pre.go"))
	if err != nil {
		t.Fatalf("reading pre.go: %v", err)
	}

	// The families the script covers, as preType identifiers.
	xs := pyTableKeys(string(script), "PATTERNS", "TWO_PASS")
	xs = append(xs, pyTableKeys(string(script), "TWO_PASS", "def split(")...)
	if len(xs) < 4 {
		t.Fatalf("read %d cross-check families out of pre_xcheck.py, too few to be the real "+
			"tables: %v", len(xs), xs)
	}
	known := preTypeNames(string(pre))
	if len(known) < 20 {
		t.Fatalf("read %d family identifiers out of pre.go's preFamilyOf, too few", len(known))
	}

	// Map "bailingmoe" back to preBailingMoE by the same lower-casing preFamilyOf's labels use.
	var documented []string
	for name := range known {
		short := strings.ToLower(strings.TrimPrefix(name, "pre"))
		for _, x := range xs {
			if strings.ToLower(x) == short {
				documented = append(documented, name)
				break
			}
		}
	}
	if len(documented) < 4 {
		t.Fatalf("%d of the script's families matched an identifier in pre.go (%v against "+
			"%d known); the naming has diverged and this guard would compare nothing",
			len(documented), xs, len(known))
	}

	flat := strings.Join(strings.Fields(strings.ReplaceAll(string(doc), "//", " ")), " ")

	t.Run("the count", func(t *testing.T) {
		m := docCrossCheckCount.FindStringSubmatch(flat)
		if m == nil {
			t.Fatalf(`doc.go no longer states the cross-check as "N families have a second ` +
				`instrument"; restore that phrasing or update docCrossCheckCount`)
		}
		got, ok := wordToNumber[strings.ToLower(m[1])]
		if !ok {
			if n := archAtoi(t, m[1]); n > 0 {
				got = n
			} else {
				t.Fatalf("doc.go writes %q as the family count, which is neither a word this "+
					"test knows nor a number", m[1])
			}
		}
		if want := len(documented); got != want {
			t.Errorf("doc.go says %d families have a second instrument; pre_xcheck.py covers "+
				"%d: %v", got, want, documented)
		}
	})

	t.Run("the no-reference example list", func(t *testing.T) {
		// This is the direction that was actually wrong, and it is the paragraph *above* the
		// cross-check one: doc.go introduced the eighteen families with no llama.cpp reference
		// table as "llama3, qwen2 and gpt2 among them", naming the three families the stronger
		// instrument does reach. A family named there must have neither instrument, or the
		// reader is told to distrust the best-evidenced rules in the file.
		//
		// The first version of this check looked for uncovered names inside the cross-check
		// sentence instead, and it passed when the original defect was put back -- the names
		// live in the other paragraph. A guard aimed at the sentence next to the error is not
		// aimed at the error.
		m := docNoReferenceExamples.FindStringSubmatch(flat)
		if m == nil {
			t.Fatalf("doc.go no longer introduces the reference-less families with a " +
				"`-- a, b and c among them --` clause; restore that shape or update " +
				"docNoReferenceExamples. That clause is the claim this test exists for")
		}
		for _, short := range docList(m[1]) {
			for _, d := range documented {
				if strings.EqualFold(strings.TrimPrefix(d, "pre"), short) {
					t.Errorf("doc.go gives %q as an example of a family with no external "+
						"reference, but pre_xcheck.py covers it; the reader is told to "+
						"distrust a rule that has the stronger of the two checks. Covered: %v",
						short, documented)
				}
			}
		}
	})
}

var (
	// docCrossCheckCount reads "Ten families have a second instrument" out of doc.go.
	docCrossCheckCount = regexp.MustCompile(`([A-Za-z]+|\d+) families have a second instrument`)
	// docNoReferenceExamples reads the "-- llama3, qwen2 and gpt2 among them --" clause that
	// names families as having no reference table.
	docNoReferenceExamples = regexp.MustCompile(`-- ([a-z0-9, ]+ and [a-z0-9]+) among them --`)
)

// preTypeNames returns the family identifiers preFamilyOf dispatches on.
func preTypeNames(src string) map[string]bool {
	i := strings.Index(src, "func preFamilyOf")
	if i < 0 {
		return nil
	}
	j := strings.Index(src[i:], "\n}\n")
	if j < 0 {
		return nil
	}
	names := map[string]bool{}
	for _, m := range regexp.MustCompile(`case (pre\w+):`).FindAllStringSubmatch(src[i:i+j], -1) {
		names[m[1]] = true
	}
	return names
}

// docList turns "llama3, qwen2 and gpt2" into a slice.
func docList(s string) []string {
	s = strings.ReplaceAll(s, " and ", ", ")
	var out []string
	for _, name := range strings.Split(s, ",") {
		if name = strings.TrimSpace(name); name != "" {
			out = append(out, name)
		}
	}
	return out
}
