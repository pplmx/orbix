package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestJinjaDiffAssetTablesNameRealAssets holds scripts/jinja_diff.py's two per-asset tables to the
// files under internal/chat/testdata.
//
// The script enumerates that directory itself, so it needs a way to say "this one is different"
// and "this one is meant to be refused". Both tables are keyed by asset file name, and neither had
// any check: a key with a typo, or one left behind after an asset was renamed, silently stops
// applying. The asset it named then falls back to the default treatment -- a rendering failure
// reported as a disagreement -- and the recipe fails on a file the table already describes.
//
// The reverse direction is the one that actually happened: qwen35-0.8b.jinja was added to
// testdata with no table entry, and `just jinja-diff` exited 1 reporting ten cases where the Go
// side refused a template it is designed to refuse. Nothing in `just check` runs that recipe, so
// the failure only surfaced when the recipe was run by hand a round later.
//
// A third claim is checked here because it is the same fact from the other side: every asset the
// repository commits is reachable from the script. An asset in neither table and not refused is
// expected to render, and TestQwen35TemplateIsRefusedAtItsMacro already covers the one that is not.
func TestJinjaDiffAssetTablesNameRealAssets(t *testing.T) {
	root := repoRoot(t)
	src, err := os.ReadFile(filepath.Join(root, "scripts", "jinja_diff.py"))
	if err != nil {
		t.Fatalf("reading jinja_diff.py: %v", err)
	}
	assets, err := filepath.Glob(filepath.Join(root, "internal", "chat", "testdata", "*.jinja"))
	if err != nil {
		t.Fatalf("globbing testdata: %v", err)
	}
	if len(assets) < 5 {
		t.Fatalf("found %d template assets, too few to be the real set", len(assets))
	}
	onDisk := map[string]bool{}
	for _, p := range assets {
		onDisk[filepath.Base(p)] = true
	}

	// Each table is a dict literal at module level; the keys are the asset names. Reading the
	// source rather than importing keeps this a Go test of a Python file, the same way the other
	// guards in this package read the justfile and the workflows.
	for _, table := range []string{"ASSET_DIVERGENT", "ASSET_REFUSED"} {
		keys := pyDictKeys(string(src), table)
		if len(keys) == 0 {
			t.Errorf("%s has no entries this test can read; if it was renamed or reshaped, update "+
				"this check rather than leaving scripts/jinja_diff.py unguarded", table)
			continue
		}
		for _, key := range keys {
			// The divergent table is keyed by "<asset>/<case>", the refused one by the file.
			name := key
			if i := strings.Index(name, ".jinja/"); i >= 0 {
				name = name[:i+len(".jinja")]
			}
			name = strings.TrimPrefix(name, "asset/")
			if !strings.HasSuffix(name, ".jinja") {
				t.Errorf("%s names %q, which is not an asset file name; this test cannot tell "+
					"whether it matches anything", table, key)
				continue
			}
			if !onDisk[name] {
				t.Errorf("%s names %q, and internal/chat/testdata has no such file; the entry "+
					"applies to nothing, so whatever it was excusing is now treated as a defect",
					table, name)
			}
		}
	}

	// The other side: a refused table that names a superset is harmless, but an asset that is
	// meant to be refused and is in neither table shows up as a recipe failure rather than here.
	// Saying so explicitly is what turns the next addition into a two-line edit instead of a
	// failed run somebody has to diagnose.
	refused := pyDictKeys(string(src), "ASSET_REFUSED")
	refusedFiles := map[string]bool{}
	for _, k := range refused {
		refusedFiles[strings.TrimPrefix(k, "asset/")] = true
	}
	// TestQwen35TemplateIsRefusedAtItsMacro is the Go-side statement of which asset is refused;
	// this asserts the script agrees with it, so the two cannot describe different files.
	expected := regexp.MustCompile(`loadTestTemplate\(t, "([^"]+\.jinja)"\)`)
	raw, err := os.ReadFile(filepath.Join(root, "internal", "chat", "qwen35_test.go"))
	if err != nil {
		t.Fatalf("reading qwen35_test.go: %v", err)
	}
	m := expected.FindStringSubmatch(string(raw))
	if m == nil {
		t.Fatalf("qwen35_test.go no longer loads an asset by name; this test reads it to learn " +
			"which template the package is expected to refuse")
	}
	if !refusedFiles[m[1]] {
		t.Errorf("qwen35_test.go refuses %q, and ASSET_REFUSED does not list it; jinja_diff.py "+
			"would report the refusal as a rendering failure and the recipe would exit 1", m[1])
	}
}

// pyDictKeys returns the string keys of a module-level `NAME = { ... }` literal.
//
// A regex over the literal rather than a Python parser: the tables are flat string-to-string
// dicts, and the failure this guards against is a key that does not match a file, which a
// shallow read sees as well as a deep one.
func pyDictKeys(src, name string) []string {
	at := strings.Index(src, name+" = {")
	if at < 0 {
		return nil
	}
	body := src[at:]
	if end := strings.Index(body, "\n}"); end >= 0 {
		body = body[:end]
	}
	key := regexp.MustCompile(`(?m)^\s*"([^"]+)":`)
	var out []string
	for _, m := range key.FindAllStringSubmatch(body, -1) {
		out = append(out, m[1])
	}
	return out
}
