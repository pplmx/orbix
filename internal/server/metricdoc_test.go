package server

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// TestCLIDocListsEveryMetricFamily holds docs/cli.md's table to the families metrics.go registers.
//
// The table restates each family's name and its help text in prose. The names are the part that can
// be checked mechanically, and they are the part that rots silently: rename a family in metrics.go
// and the handler keeps working while the document describes a number a scraper will never see.
// Measured before writing this: the table had drifted on nothing at the time, but the text column
// had drifted on four rows -- "Tokens delivered to callers" against code that counts what the engine
// produced, and two counters described as having one cause each where the code had two and four.
//
// The text is not compared here on purpose: a description is judgement, and a test that pinned its
// wording would fail on every edit that improved it. What it pins is membership, both ways.
func TestCLIDocListsEveryMetricFamily(t *testing.T) {
	registered := registeredMetricNames(t)
	if len(registered) == 0 {
		t.Fatal("found no metric registrations in metrics.go; this guard would pass without checking anything")
	}

	doc, err := os.ReadFile(filepath.Join("..", "..", "docs", "cli.md"))
	if err != nil {
		t.Fatalf("reading docs/cli.md: %v", err)
	}
	documented := documentedMetricNames(string(doc))
	if len(documented) == 0 {
		t.Fatal("found no metric rows in docs/cli.md; the table's shape changed and this guard needs updating")
	}

	for name := range registered {
		if !documented[name] {
			t.Errorf("metrics.go registers %s but docs/cli.md's table does not list it, so a scraper "+
				"can see a family the document never mentions", name)
		}
	}
	for name := range documented {
		if !registered[name] {
			t.Errorf("docs/cli.md lists %s but metrics.go registers no such family, so the document "+
				"describes a number that is never exported", name)
		}
	}
}

// registeredMetricNames returns the fully qualified names of the families the metrics handler
// registers, read out of metrics.go with a parser rather than a regexp so a name that appears in a
// comment or a local string cannot be mistaken for a registration.
func registeredMetricNames(t *testing.T) map[string]bool {
	t.Helper()
	src, err := os.ReadFile("metrics.go")
	if err != nil {
		t.Fatalf("reading metrics.go: %v", err)
	}
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "metrics.go", src, parser.SkipObjectResolution)
	if err != nil {
		t.Fatalf("parsing metrics.go: %v", err)
	}

	writers := map[string]bool{"help": true, "gauge": true, "labeled": true, "labeledSeries": true}
	out := map[string]bool{}
	ast.Inspect(f, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		sel, ok := call.Fun.(*ast.SelectorExpr)
		if !ok || !writers[sel.Sel.Name] || len(call.Args) == 0 {
			return true
		}
		lit, ok := call.Args[0].(*ast.BasicLit)
		if !ok || lit.Kind != token.STRING {
			// A computed name would have to be checked by hand; say so rather than pass silently.
			t.Errorf("%s: %s is called with a name that is not a string literal, so this guard "+
				"cannot follow it", fset.Position(call.Pos()), sel.Sel.Name)
			return true
		}
		name, err := strconv.Unquote(lit.Value)
		if err != nil {
			t.Errorf("%s: unquote %s: %v", fset.Position(lit.Pos()), lit.Value, err)
			return true
		}
		out[metricsNamespace+"_"+name] = true
		return true
	})
	return out
}

// documentedMetricNames returns the fully qualified names in docs/cli.md's metrics table.
//
// It reads only the rows that start with a backticked orbix_ name, which is the table's first column,
// so prose elsewhere in the document cannot be mistaken for a row.
func documentedMetricNames(doc string) map[string]bool {
	out := map[string]bool{}
	for _, line := range strings.Split(doc, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "| `"+metricsNamespace+"_") {
			continue
		}
		rest := strings.TrimPrefix(line, "| `")
		name, _, ok := strings.Cut(rest, "`")
		if !ok {
			continue
		}
		out[name] = true
	}
	return out
}
