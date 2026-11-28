package arch

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/quant"
)

// TestModelsDocListsEveryImplementedArchitecture keeps docs/models.md's architecture and
// quantization tables from drifting away from the code they describe.
//
// The table is the page a reader checks before downloading a checkpoint, and it makes a claim
// about code: every row names an archSpecs key. Nothing read it, so deleting an architecture --
// or adding one and forgetting the row -- would leave the page describing a build that no longer
// exists. The quantization table below it is the same claim about a different set, and is checked
// here too for the same reason.
func TestModelsDocListsEveryImplementedArchitecture(t *testing.T) {
	body, err := os.ReadFile("../../docs/models.md")
	if err != nil {
		t.Fatalf("read docs/models.md: %v", err)
	}
	listed := map[string]bool{}
	for _, line := range strings.Split(string(body), "\n") {
		// The Architectures column is the second cell; its content is a backticked name or
		// "`llama` with experts", which names the same key.
		fields := strings.Split(line, "|")
		if len(fields) < 4 || !strings.Contains(fields[1], "**") {
			continue
		}
		for _, m := range backtickedName.FindAllStringSubmatch(fields[2], -1) {
			listed[m[1]] = true
		}
	}
	if len(listed) < 5 {
		t.Fatalf("found %d architectures in docs/models.md, want at least 5; the table was "+
			"rewritten and this check no longer reads it", len(listed))
	}

	implemented := implementedArchs(t)
	for _, arch := range implemented {
		if !listed[arch] {
			t.Errorf("llama.archSpecs implements %q but docs/models.md's architecture table does "+
				"not list it", arch)
		}
	}
	// The reverse direction matters as much: a row naming an architecture that was removed is a
	// promise the build cannot keep.
	impl := map[string]bool{}
	for _, a := range implemented {
		impl[a] = true
	}
	var stale []string
	for arch := range listed {
		if !impl[arch] {
			stale = append(stale, arch)
		}
	}
	sort.Strings(stale)
	for _, arch := range stale {
		t.Errorf("docs/models.md lists %q, which llama.archSpecs does not implement", arch)
	}
}

// implementedArchs reads the keys of llama.archSpecs from source. The map is unexported, so the
// alternative would be exporting it only for a test.
func implementedArchs(t *testing.T) []string {
	t.Helper()
	path := "../../internal/llama/config.go"
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, path, nil, 0)
	if err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	var out []string
	ast.Inspect(file, func(n ast.Node) bool {
		vs, ok := n.(*ast.ValueSpec)
		if !ok {
			return true
		}
		for i, name := range vs.Names {
			if name.Name != "archSpecs" || i >= len(vs.Values) {
				continue
			}
			lit, ok := vs.Values[i].(*ast.CompositeLit)
			if !ok {
				return true
			}
			for _, elt := range lit.Elts {
				kv, ok := elt.(*ast.KeyValueExpr)
				if !ok {
					continue
				}
				bl, ok := kv.Key.(*ast.BasicLit)
				if !ok || bl.Kind != token.STRING {
					continue
				}
				if s, err := strconv.Unquote(bl.Value); err == nil {
					out = append(out, s)
				}
			}
		}
		return true
	})
	if len(out) == 0 {
		t.Fatalf("found no keys in llama.archSpecs; the table moved and this check reads nothing")
	}
	sort.Strings(out)
	return out
}

var backtickedName = regexp.MustCompile("`([a-z][a-z0-9]*)`")

// TestModelsDocListsEveryDecodableQuantization is the quantization table's half.
//
// QuantType has no exported enumeration, so the set is discovered by walking the type space and
// asking String(): an unknown value formats as "QuantType(N)" and is skipped. That makes the code
// the source of truth without exporting anything for the test.
func TestModelsDocListsEveryDecodableQuantization(t *testing.T) {
	body, err := os.ReadFile("../../docs/models.md")
	if err != nil {
		t.Fatalf("read docs/models.md: %v", err)
	}
	var decodable []string
	for i := range uint32(64) {
		qt := gguf.QuantType(i)
		name := qt.String()
		if !quant.Supported(qt) {
			continue
		}
		if strings.HasPrefix(name, "QuantType(") {
			continue
		}
		decodable = append(decodable, name)
	}
	if len(decodable) < 10 {
		t.Fatalf("found %d decodable formats, want at least 10; Supported changed shape", len(decodable))
	}

	doc := string(body)
	// The table collapses Q2_K..Q6_K into one row, so a name counts as listed if it appears
	// between backticks anywhere in the quantization section.
	section := doc[strings.Index(doc, "| Quantization"):]
	if end := strings.Index(section, "\n\n"); end > 0 {
		section = section[:end]
	}
	for _, name := range decodable {
		if !strings.Contains(section, "`"+name+"`") {
			t.Errorf("quant.Supported decodes %s but docs/models.md's quantization table does not "+
				"list it; the table is the page a reader checks before picking a checkpoint", name)
		}
	}
}
