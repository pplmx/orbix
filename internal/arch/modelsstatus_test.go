package arch

import (
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestModelsDocStatusColumnNamesAReleaseOrDone holds docs/models.md's Status columns to the
// releases that exist.
//
// The column is a promise a reader acts on: it says which release a family or a format shipped in,
// or `done` for "implemented and cross-checked". Nothing read it. Measured 2026-12-02 by writing
// `v9.9` into the Qwen3 row -- a release that does not exist and never will -- after which
// internal/arch, internal/llama and internal/quant were all green.
//
// A marker is legal when it is `done`, a tag this repository has, the minor line of such a tag
// (`v0.3` for `v0.3.0`), or the single release the document's own opening paragraph names as
// planned. The planned one is read from that paragraph rather than listed here, so Gemma 3's
// `v0.4` and the sentence that calls `v0.4` next cannot disagree -- and when v0.4 ships, the
// sentence changes and this test follows it instead of needing an edit.
func TestModelsDocStatusColumnNamesAReleaseOrDone(t *testing.T) {
	root := repoRoot(t)
	const rel = "docs/models.md"

	tags := gitTags(t, root)
	if len(tags) == 0 {
		t.Skip("no git tags in this checkout, so there is no release for a marker to name")
	}
	known := map[string]bool{"done": true}
	for _, tag := range tags {
		trimmed := strings.TrimPrefix(tag, "v")
		known[trimmed] = true
		// `v0.3.0` also licenses the column's `v0.3`, which names the minor line. Cut at the last
		// dot: "0.3.0" gives "0.3", while cutting at the first would give "0".
		if i := strings.LastIndex(trimmed, "."); i > 0 {
			known[trimmed[:i]] = true
		}
	}

	raw, err := os.ReadFile(filepath.Join(root, rel))
	if err != nil {
		t.Fatalf("reading %s: %v", rel, err)
	}
	body := string(raw)

	// The planned release is the document's own claim, so it is read from the opening paragraph
	// that makes it. A document that stops making it fails here rather than silently licensing
	// nothing.
	planned := regexp.MustCompile("`(v[0-9]+\\.[0-9]+)` is the next one planned")
	m := planned.FindStringSubmatch(body)
	if m == nil {
		t.Fatalf("%s no longer says which release is planned next; this check reads that sentence "+
			"to license a not-yet-tagged marker", rel)
	}
	known[strings.TrimPrefix(m[1], "v")] = true

	// The two tables that carry a release are found by their header rows, and each row is read
	// until the table ends. Scanning for "a row whose last cell is not prose" matched unrelated
	// tables, which is why this walks the tables instead of the file.
	tables := []struct{ header, column string }{
		{"| Family                  | Architectures        | Status        |", "Status"},
		{"| Quantization                       | Status |", "Status"},
	}
	markers := 0
	for _, table := range tables {
		at := strings.Index(body, table.header)
		if at < 0 {
			t.Fatalf("%s no longer has the table headed %q; this check would read nothing",
				rel, strings.TrimSpace(table.header))
		}
		for _, line := range strings.Split(body[at:], "\n") {
			if !strings.HasPrefix(line, "|") {
				break // the table ended
			}
			cells := strings.Split(strings.Trim(line, "|"), "|")
			status := strings.TrimSpace(cells[len(cells)-1])
			if status == table.column || strings.HasPrefix(status, "---") || status == "" {
				continue
			}
			markers++
			marker := strings.TrimPrefix(status, "`")
			marker = strings.TrimSuffix(marker, "`")
			if !known[strings.TrimPrefix(marker, "v")] {
				t.Errorf("%s marks a row %q, which is neither a tag (%s), a planned release (%s), "+
					"nor `done`; either the marker is wrong or the release was never made",
					rel, marker, strings.Join(slices.Sorted(maps.Keys(known)), ", "), m[1])
			}
		}
	}
	if markers < 15 {
		t.Fatalf("read %d Status markers from %s, too few to be the real tables; either the "+
			"layout changed or this check is looking at the wrong rows", markers, rel)
	}
}
