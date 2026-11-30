package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestDocumentSectionReferencesExist checks that every section a page points at is there.
//
// docs/architecture-review.md pointed twice at a 复算清单 section for the running total of the
// jinja-diff corpus, and no such section existed. One of the two was the only place a reader was
// told where to find the current figure, so the number beside it -- 967 cases, three hundred short
// by then -- could not be corrected by following the pointer. A dangling reference reads as "the
// answer is recorded elsewhere" and stops the reader looking, which is worse than having no
// reference at all.
//
// Both kinds a page can use are checked: a numeric section like `见 4.4`, and a quoted title like
// `见「复算清单」`. A numeric reference is only meaningful on a page whose headings carry numbers,
// so it is skipped on a page that has none rather than reported as dangling -- engineering-notes.md
// has 492 headings and numbers none of them, so every numeric reference there would be noise.
//
// Two shapes of text are not references and are removed before looking:
//
//   - a fenced code block, because the pages quote command output in them;
//   - a span in backticks, because a sentence explaining the convention writes `见 4.4` inside
//     backticks as the thing being explained.
//
// Both exclusions are load-bearing. docs/engineering-notes.md records this guard's own injections
// -- "把 见 4.4 改成 见 4.9 → says 见 4.9 but no heading is numbered 4.9" -- and a check that read
// those would report the record of a fixed defect as a live one.
func TestDocumentSectionReferencesExist(t *testing.T) {
	root := "../.."
	pages := []string{"docs/architecture-review.md", "docs/engineering-notes.md"}
	for _, page := range pages {
		t.Run(page, func(t *testing.T) { checkSectionReferences(t, root, page) })
	}
}

// checkSectionReferences verifies one page's 见 … references against its own headings.
func checkSectionReferences(t *testing.T, root, page string) {
	t.Helper()
	body, err := os.ReadFile(filepath.Join(root, page))
	if err != nil {
		t.Fatalf("read %s: %v", page, err)
	}
	text := subjectToReferences(string(body))

	headings := map[string]bool{}
	numbers := map[string]bool{}
	for _, m := range pageHeading.FindAllStringSubmatch(text, -1) {
		h := strings.TrimSpace(m[1])
		headings[h] = true
		if n := headingNumber.FindStringSubmatch(h); n != nil {
			numbers[n[1]] = true
		}
	}
	if len(headings) < 5 {
		t.Fatalf("found %d headings in %s; the shape changed and this check would pass on "+
			"nothing", len(headings), page)
	}

	checked := 0
	// A numeric reference: 见 4.4, 见 3.2.1. Only checked where headings are numbered.
	if len(numbers) > 0 {
		for _, m := range numericRef.FindAllStringSubmatch(text, -1) {
			checked++
			if !numbers[m[1]] {
				t.Errorf("%s says 见 %s but no heading is numbered %s; a reference that points "+
					"nowhere tells a reader the material exists somewhere else", page, m[1], m[1])
			}
		}
	}
	// A quoted title: 见「复算清单」.
	for _, m := range titleRef.FindAllStringSubmatch(text, -1) {
		checked++
		target := strings.TrimSpace(m[1])
		found := headings[target]
		for h := range headings {
			// A heading may carry a numeric or punctuation prefix the reference drops.
			if strings.HasSuffix(h, target) {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("%s says 见「%s」 but no section has that name", page, target)
		}
	}
	if checked == 0 {
		t.Errorf("found no section references in %s; either the wording changed or this check "+
			"has stopped looking", page)
	}
}

// subjectToReferences strips the two shapes of text that quote a reference without making one: a
// fenced code block, and a span in backticks.
func subjectToReferences(doc string) string {
	var kept []string
	fenced := false
	for _, line := range strings.Split(doc, "\n") {
		if strings.HasPrefix(strings.TrimSpace(line), "```") {
			fenced = !fenced
			continue
		}
		if fenced {
			continue
		}
		kept = append(kept, inlineCode.ReplaceAllString(line, ""))
	}
	return strings.Join(kept, "\n")
}

var (
	// pageHeading matches a section heading at the levels the pages use for real sections.
	pageHeading = regexp.MustCompile(`(?m)^#{2,4} +(.+)$`)
	// headingNumber reads the numeric prefix of a heading, the form a numeric reference names.
	headingNumber = regexp.MustCompile(`^(\d+(?:\.\d+)+)`)
	// numericRef matches 见 4.4 and 见 3.2.1.
	numericRef = regexp.MustCompile(`见\s*(\d+\.\d+(?:\.\d+)?)`)
	// titleRef matches 见「复算清单」.
	titleRef = regexp.MustCompile(`见\s*「([^」]{2,20})」`)
	// inlineCode matches a span in backticks on one line.
	inlineCode = regexp.MustCompile("`[^`\n]*`")
)
