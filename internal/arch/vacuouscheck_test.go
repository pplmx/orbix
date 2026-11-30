package arch

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestCrossCheckScriptsRefuseAnEmptyComparison pins the vacuous-pass hole in the cross-checkers.
//
// Every one of them prints "0 differ" on success, and the notes state the rule that a zero is
// evidence only if the script can report a difference. What none of them checked is the zero
// that comes from comparing nothing: an empty dump, a file with no tensors, or a truncated
// fixture. Measured before this, all three printed agreement and exited 0 --
//
//	pre_xcheck.py with {}          "0 families, 0 inputs, 0 agree, 0 differ", exit 0
//	quant_xcheck.py with {}        "0 formats, 0 agree, 0 differ", exit 0
//	gguf_xcheck.py on a header with no tensors   "0 tensors compared; all agree", exit 0
//
// which is the failure mode gguf_xcheck.py's own comment describes and, until now, did not
// prevent.
//
// The check is on the source rather than on a run: each script's guard is a specific early
// return, and executing all three needs numpy, regex and gguf, three of the four tools this
// repository does not require for `just check`.
func TestCrossCheckScriptsRefuseAnEmptyComparison(t *testing.T) {
	root := "../.."
	for _, c := range []struct {
		script string
		// want is the phrase the guard must print, which is what makes the refusal readable
		// rather than a bare exit 2.
		want string
	}{
		{"pre_xcheck.py", "so nothing was compared"},
		{"quant_xcheck.py", "so nothing was compared"},
		{"gguf_xcheck.py", "so nothing was compared"},
		// These two were missed by the first pass: rope_xcheck takes its cases from a JSON
		// document and fixture_xcheck takes a GGUF path, so neither looked like the other three.
		// Measured, both printed a zero and exited 0.
		{"rope_xcheck.py", "so nothing was compared"},
		{"fixture_xcheck.py", "so nothing was compared"},
		// jinja_diff refuses a different way, because its zero has two causes -- an empty corpus
		// and every case failing to render -- and it names which.
		{"jinja_diff.py", "0 cases could be compared"},
	} {
		src, err := os.ReadFile(filepath.Join(root, "scripts", c.script))
		if err != nil {
			t.Fatalf("read %s: %v", c.script, err)
		}
		text := string(src)
		i := strings.Index(text, c.want)
		if i < 0 {
			t.Errorf("%s does not refuse an empty comparison; it should say %q before reporting "+
				"that everything agrees", c.script, c.want)
			continue
		}
		// And the refusal has to return non-zero, or the message is only advice. Either code is
		// accepted: the four that read a dump use 2 to separate "nothing compared" from
		// "compared and disagreed" (1), while jinja_diff already used 1 for a zero corpus before
		// this check existed, and changing it would break a caller for no gain.
		after := text[i:]
		end := strings.Index(after, "return")
		if end < 0 {
			t.Errorf("%s prints the refusal but never returns after it", c.script)
			continue
		}
		line := after[end:]
		if nl := strings.IndexByte(line, '\n'); nl >= 0 {
			line = line[:nl]
		}
		if strings.Contains(line, "return 0") {
			t.Errorf("%s prints the refusal and then returns 0, so the message is only advice: %s",
				c.script, strings.TrimSpace(line))
		}
	}
}
