package arch

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestPackageDocBulletsEndInATerminator catches a package doc.go whose list item stops mid-sentence.
//
// This guards a shape rather than a fact, and the shape is how a doc.go loses content: an edit
// inserts a paragraph inside another one, or a rewrite stops halfway, and the result still reads
// as prose. Measured 2026-12-03 in internal/chat/doc.go, five of them at once -- the tojson
// paragraph had been spliced into the middle of the addition-overflow one, which left the first
// sentence saying "because + already has a" and the continuation starting "documented
// non-numeric reading". Nobody noticed because a doc.go has no build error and no test that
// reads it as English.
//
// The check is a terminator on the last line of each bullet, which is what the truncated ones
// lacked. It deliberately says nothing about line length, grammar or style: a bullet that ends
// in a full stop is not thereby correct, and treating this as a proofreading guard would make it
// fail on judgement calls.
//
// Do not exempt a line for containing a brace or bracket, on the theory that such a line ends on
// code rather than prose. That exemption is a hole: the whitespace-control bullet ends "...keep
// output tight." and contains "{%- and -%}", so truncating it to "...keep output" goes
// unreported. All twenty bullets in the tree end in a full stop, code or not, so the exemption
// buys nothing.
//
// Its limit is measured rather than assumed: it catches a bullet whose END was cut, and misses
// one where a whole paragraph was spliced into the middle and the original ending survives.
// Re-injecting the exact 2026-12-03 damage -- the tojson paragraph inserted after "because +
// already has a" with the continuation left in place -- stays green, because the bullet's last
// line still reads "...came out wrong." and only the middle is broken. Catching that shape needs
// a grammar, not a terminator, so this guard does not claim it: the five repairs in that commit
// were found by reading the file, and a reader is still what finds the next one.
func TestPackageDocBulletsEndInATerminator(t *testing.T) {
	root := filepath.Clean(filepath.Join("..", ".."))
	files, err := filepath.Glob(filepath.Join(root, "internal", "*", "doc.go"))
	if err != nil {
		t.Fatalf("globbing doc.go files: %v", err)
	}
	if len(files) < 10 {
		t.Fatalf("found %d doc.go files; the glob has drifted and would check almost nothing", len(files))
	}

	term := func(s string) bool {
		return strings.HasSuffix(s, ".") || strings.HasSuffix(s, ":") ||
			strings.HasSuffix(s, ")") || strings.HasSuffix(s, "}")
	}
	checked := 0
	for _, path := range files {
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("reading %s: %v", path, err)
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			t.Fatalf("relative path for %s: %v", path, err)
		}
		// Each bullet runs from a "//   - " line to the next one or to the end of the comment
		// block. Blank comment lines belong to the bullet: the truncations this was written for
		// spanned paragraphs, so stopping at the first blank line would have missed all five.
		var last string
		var lastLine int
		flush := func() {
			if last == "" {
				return
			}
			checked++
			text := strings.TrimSpace(last)
			if !term(text) {
				t.Errorf("%s:%d: the bullet ends %q, which reads as a sentence that stops "+
					"mid-way; finish it or end the line with a terminator", rel, lastLine, text)
			}
		}
		inBlock := false
		for i, line := range strings.Split(string(raw), "\n") {
			switch {
			case strings.HasPrefix(line, "//   - "):
				flush()
				inBlock = true
				last = strings.TrimPrefix(line, "//   ")
				lastLine = i + 1
			case strings.HasPrefix(line, "//"):
				if !inBlock {
					continue
				}
				body := strings.TrimPrefix(line, "//")
				if strings.TrimSpace(body) == "" {
					continue
				}
				last = body
				lastLine = i + 1
			default:
				flush()
				inBlock = false
				last = ""
			}
		}
		flush()
	}
	// Three packages use the bullet form today (chat, otel, quant) and hold 20 items between
	// them. The floor is well under that: it guards against the scanner silently seeing nothing
	// after a format change, which is the failure this whole test exists to catch, without
	// turning a bullet added to or removed from one doc.go into a failure here.
	if checked < 12 {
		t.Fatalf("checked only %d bullets across %d files; the scanner has stopped seeing "+
			"the list items it exists to read", checked, len(files))
	}
}
