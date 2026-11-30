package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestGo127DocStatesWhereTheNamedFuncTypeIs keeps docs/modern-go.md honest about a claim it makes
// about this repository rather than about Go.
//
// The section on generic function type inference ends with "本仓库用不上" and gives a reason: no
// named function type exists, so there is nothing for the inference to reach. That was checked
// against production code only, while the sentence said "全仓". One named function type does exist,
// writerFunc in cmd/orbix/bench_suite_test.go, so the sentence was stronger than the fact behind it.
//
// The claim now distinguishes the two, and this test holds the distinction: production code has
// none, and the named type the document names is still the one that exists. If a second one is
// added the sentence's "唯一一处" becomes false, and this fails.
func TestGo127DocStatesWhereTheNamedFuncTypeIs(t *testing.T) {
	root := repoRoot(t)
	doc, err := os.ReadFile(filepath.Join(root, "docs", "modern-go.md"))
	if err != nil {
		t.Fatalf("reading docs/modern-go.md: %v", err)
	}
	text := string(doc)

	// Production code: no named function type at all. This is the fact the section rests on --
	// generic function type inference can only fire where a named function type is the target.
	prod := 0
	for _, dir := range []string{"internal", "cmd"} {
		files, err := filepath.Glob(filepath.Join(root, dir, "*", "*.go"))
		if err != nil {
			t.Fatalf("globbing %s: %v", dir, err)
		}
		if dir == "cmd" {
			files, err = filepath.Glob(filepath.Join(root, dir, "*", "*.go"))
			if err != nil {
				t.Fatalf("globbing %s: %v", dir, err)
			}
		}
		for _, f := range files {
			if strings.HasSuffix(f, "_test.go") {
				continue
			}
			src, err := os.ReadFile(f)
			if err != nil {
				t.Fatalf("reading %s: %v", f, err)
			}
			prod += len(namedFuncType.FindAllStringSubmatch(string(src), -1))
		}
	}
	if prod != 0 {
		t.Errorf("production code declares %d named function types; docs/modern-go.md's section on "+
			"generic function type inference says there are none, and its conclusion that this "+
			"repository cannot use the feature rests on that", prod)
	}

	// Test code: the document names exactly one. Counting them all keeps "唯一一处" honest.
	all := map[string]bool{}
	for _, dir := range []string{"internal", "cmd"} {
		files, err := filepath.Glob(filepath.Join(root, dir, "*", "*_test.go"))
		if err != nil {
			t.Fatalf("globbing %s tests: %v", dir, err)
		}
		for _, f := range files {
			src, err := os.ReadFile(f)
			if err != nil {
				t.Fatalf("reading %s: %v", f, err)
			}
			for _, m := range namedFuncType.FindAllStringSubmatch(string(src), -1) {
				all[m[1]] = true
			}
		}
	}

	// The one the document names has to still be there, and it has to be the only one.
	m := go127WriterFunc.FindStringSubmatch(text)
	if m == nil {
		t.Fatalf("docs/modern-go.md no longer names the named function type that exists in test code; " +
			"restore that sentence or update go127WriterFunc")
	}
	if !all[m[1]] {
		t.Errorf("docs/modern-go.md says the only named function type is %q, and no such declaration "+
			"exists any more", m[1])
	}
	if len(all) != 1 {
		t.Errorf("%d named function types exist in test code (%v) and docs/modern-go.md says there is "+
			"one; either the sentence or the code changed", len(all), slices2(all))
	}
}

// namedFuncType captures the name of a `type X func(...)` declaration.
var namedFuncType = regexp.MustCompile(`(?m)^type (\w+) func\(`)

// go127WriterFunc captures the name the document gives for the test-side named function type.
var go127WriterFunc = regexp.MustCompile("具名函数类型是测试里的 `cmd/orbix/bench_suite_test\\.go` 的 `(\\w+)`")

// slices2 sorts a set for a stable failure message.
func slices2(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sortStrings(out)
	return out
}

func sortStrings(s []string) {
	for i := 1; i < len(s); i++ {
		for j := i; j > 0 && s[j] < s[j-1]; j-- {
			s[j], s[j-1] = s[j-1], s[j]
		}
	}
}
