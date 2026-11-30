package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestArchitectureReviewSectionReferencesExist checks that every section a page points at is there.
//
// The page pointed twice at a 复算清单 section for the running total of the jinja-diff corpus, and
// no such section existed. One of the two was the only place a reader was told where to find the
// current figure, so the number beside it -- 967 cases, three hundred short by then -- could not
// be corrected by following the pointer. A dangling reference reads as "the answer is recorded
// elsewhere" and stops the reader looking, which is worse than having no reference at all.
//
// Both kinds the page uses are checked: a numeric section like `见 4.4`, and a quoted title like
// `见「复算清单」`.
func TestArchitectureReviewSectionReferencesExist(t *testing.T) {
	root := "../.."
	const page = "docs/architecture-review.md"
	body, err := os.ReadFile(filepath.Join(root, page))
	if err != nil {
		t.Fatalf("read %s: %v", page, err)
	}
	text := string(body)

	headings := map[string]bool{}
	numbers := map[string]bool{}
	for _, m := range regexp.MustCompile(`(?m)^#{2,4} +(.+)$`).FindAllStringSubmatch(text, -1) {
		h := strings.TrimSpace(m[1])
		headings[h] = true
		if n := regexp.MustCompile(`^(\d+(?:\.\d+)+)`).FindStringSubmatch(h); n != nil {
			numbers[n[1]] = true
		}
	}
	if len(headings) < 5 {
		t.Fatalf("found %d headings in %s; the shape changed and this check would pass on "+
			"nothing", len(headings), page)
	}

	checked := 0
	// A numeric reference: 见 4.4, 见 3.2.1.
	for _, m := range regexp.MustCompile(`见\s*(\d+\.\d+(?:\.\d+)?)`).FindAllStringSubmatch(text, -1) {
		checked++
		if !numbers[m[1]] {
			t.Errorf("%s says 见 %s but no heading is numbered %s; a reference that points "+
				"nowhere tells a reader the material exists somewhere else", page, m[1], m[1])
		}
	}
	// A quoted title: 见「复算清单」.
	for _, m := range regexp.MustCompile(`见\s*「([^」]{2,20})」`).FindAllStringSubmatch(text, -1) {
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
