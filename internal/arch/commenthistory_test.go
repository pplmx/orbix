package arch

import (
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestCommentsDoNotNarrateTheirOwnHistory refuses a comment whose subject is an earlier version of
// the comment or the code.
//
// AGENTS.md's "注释写什么" says change history belongs in the commit message: `git log` is the
// authoritative record, and a copy of it in the source goes stale the moment the next edit lands.
// What makes the rule mechanical is that these comments announce themselves with stock phrasings,
// so the wording is the signal even without understanding the code.
//
// The distinction that keeps this from being a spell-checker: a comment explaining that a bound
// passed only because the window held is a constraint, and the author's
// instinct was right that the number mattered. The rule asks for the *constraint* instead -- "the
// bound must stay under what the window allows" -- which is what a reader needs and what does not
// expire. The fix is a rewrite, not a deletion, which is why the message quotes the line.
//
// Table tests name inputs and expected outcomes, so an injection is a one-line edit here:
//
//	{"reworded", "// <a history sentence>", true},
//
// Measured both ways: adding such a line to a source file fails this test, and deleting every
// match in the tree passes it. The two guards it deliberately does not catch are "the comment
// above" (a legitimate cross-reference) and "used to be" inside a sentence about behaviour that
// still holds; both appear in this repository, and both are excluded by requiring the phrase to
// be about a comment or a version rather than any use of "used to".
func TestCommentsDoNotNarrateTheirOwnHistory(t *testing.T) {
	cases := []struct {
		name string
		text string
		bad  bool
	}{
		{"this comment used to say", "// This comment used to say the bound was 200.", true},
		{"the comment here used to", "// The comment here used to claim otherwise.", true},
		{"this paragraph used to", "// This paragraph used to describe two cases.", true},
		{"the first draft", "// The first draft wrapped this in fmt.Errorf.", true},
		{"an earlier version", "// An earlier version returned nil here.", true},
		{"the old version", "// The old version kept a hand-written copy.", true},
		{"previous behaviour", "// This restores the previous behaviour.", true},
		{"a constraint, not a history", "// The bound must stay under the window, or the run ends early.",
			false},
		{"used to phrase about behaviour", "// A plain close used to leave generation running.", false},
		{"a cross-reference to the comment above", "// See the comment above about reusing blocks.", false},
		{"ordinary prose", "// Sample picks the next token from this sequence's own logits.", false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := narratesHistory(tc.text); got != tc.bad {
				t.Errorf("narratesHistory(%q) = %v, want %v", tc.text, got, tc.bad)
			}
		})
	}

	// The table above only proves the predicate. This half proves the tree is clean, which is the
	// property the rule is for -- a predicate with no walker passes every case and checks nothing.
	root := repoRoot(t)
	files, err := goFilesUnder(root)
	if err != nil {
		t.Fatalf("walking the tree: %v", err)
	}
	if len(files) < 20 {
		t.Fatalf("found %d Go files, too few to be checking anything", len(files))
	}

	checked, flagged := 0, 0
	for _, path := range files {
		// This file is exempt: it has to name the phrasings it detects in its own table and
		// pattern, so scanning itself would report the detector as a violation. Exempting one
		// named file is honest in a way a per-line marker is not -- the marker would have to be
		// repeated on every line that spells out a phrase, and a reader could not tell a
		// deliberate exemption from a miss.
		if strings.HasSuffix(path, "commenthistory_test.go") {
			continue
		}
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, path, nil, parser.ParseComments)
		if err != nil {
			t.Fatalf("parse %s: %v", path, err)
		}
		for _, c := range f.Comments {
			for _, line := range c.List {
				checked++
				if !narratesHistory(line.Text) {
					continue
				}
				flagged++
				t.Errorf("%s: narrates its own history, which belongs in the commit message; "+
					"state the constraint that still holds instead\n\t%s",
					fset.Position(line.Pos()), line.Text)
			}
		}
	}
	if checked < 1000 {
		t.Fatalf("inspected %d comment lines, too few; the parser is not seeing the tree", checked)
	}
	t.Logf("inspected %d comment lines, flagged %d", checked, flagged)
}

// narratesHistory reports whether a comment line talks about an earlier version of itself or of
// the code, as opposed to the constraint that made the code look the way it does.
func narratesHistory(text string) bool {
	if !strings.HasPrefix(strings.TrimSpace(text), "//") {
		return false
	}
	low := strings.ToLower(text)
	for _, p := range historyPhrases {
		if strings.Contains(low, p) {
			return true
		}
	}
	// "This comment/paragraph/sentence/line" followed by a verb about changing is the
	// self-referential form. Kept separate from the list above because "this comment explains"
	// is legitimate and must not match.
	return selfReferential.MatchString(low)
}

var historyPhrases = []string{
	"the comment here used to",
	"comment used to say",
	"comment used to claim",
	"the first draft",
	"an earlier version",
	"the earlier version",
	"the old version",
	"this used to be",
	"previous behaviour",
	"previous behavior",
}

var selfReferential = regexp.MustCompile(
	`this (comment|paragraph|sentence|line|version) (here )?(used to|previously|once said|said)`)

// goFilesUnder collects every .go file under dir, skipping testdata and generator output.
func goFilesUnder(dir string) ([]string, error) {
	var out []string
	for _, sub := range []string{"internal", "cmd", "scripts"} {
		err := filepath.Walk(filepath.Join(dir, sub), func(path string, info os.FileInfo, err error) error {
			if err != nil {
				return err
			}
			if info.IsDir() && info.Name() == "testdata" {
				return filepath.SkipDir
			}
			if !info.IsDir() && strings.HasSuffix(path, ".go") {
				out = append(out, path)
			}
			return nil
		})
		if err != nil {
			return nil, err
		}
	}
	slices.Sort(out)
	return out, nil
}
