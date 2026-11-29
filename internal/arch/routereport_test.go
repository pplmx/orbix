package arch

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// TestDocsListEveryServedRoute keeps the two pages that name the HTTP endpoints from drifting
// away from the routes the server actually registers.
//
// README states the implemented paths as a sentence a reader uses to decide whether the server
// will answer their client, and docs/usage.md states the same list with one more detail. Nothing
// read either, and README was already short: it named `/v1/models` but not `/v1/models/{id}`,
// which is the path models.retrieve calls -- the difference a reader notices only as a 404.
//
// The source of truth is the table in internal/server that New registers from, so this compares
// the documents against the code rather than against each other. Both directions are checked: a
// route the server serves and no page mentions is undocumented, and a path a page promises that
// nothing registers is the 404 this test exists to prevent.
func TestDocsListEveryServedRoute(t *testing.T) {
	root := repoRoot(t)
	served := servedV1Routes(t, filepath.Join(root, "internal", "server", "server.go"))
	if len(served) < 4 {
		t.Fatalf("found %d routes in the server's table, too few to be checking anything: %v",
			len(served), served)
	}

	for _, doc := range []string{"README.md", filepath.Join("docs", "usage.md")} {
		body, err := os.ReadFile(filepath.Join(root, doc))
		if err != nil {
			t.Fatalf("read %s: %v", doc, err)
		}
		named := routePathsNamedIn(t, string(body))
		if len(named) == 0 {
			t.Fatalf("%s names no /v1 path; this test is reading the wrong file or the prose "+
				"changed shape", doc)
		}

		for _, want := range served {
			if !slices.Contains(named, want) {
				t.Errorf("%s does not name %s, which the server registers: a reader cannot tell "+
					"that endpoint is served", doc, want)
			}
		}
		for _, got := range named {
			if !slices.Contains(served, got) {
				t.Errorf("%s names %s, which no route in internal/server registers", doc, got)
			}
		}
	}
}

// servedV1Routes reads the path column of the server's route table.
//
// It parses rather than greps because the table is a slice of struct literals: a regexp over
// the file would also match the fallback pattern "/v1/" and the paths quoted in doc comments,
// and the point of the check is the registered set rather than every string that looks like a
// path.
func servedV1Routes(t *testing.T, path string) []string {
	t.Helper()
	f, err := parser.ParseFile(token.NewFileSet(), path, nil, parser.ParseComments)
	if err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}

	var paths []string
	ast.Inspect(f, func(n ast.Node) bool {
		lit, ok := n.(*ast.CompositeLit)
		if !ok {
			return true
		}
		// One route is a {path, method, handler} literal whose first element is a string
		// constant starting with "/v1/".
		if len(lit.Elts) != 3 {
			return true
		}
		first, ok := lit.Elts[0].(*ast.BasicLit)
		if !ok || first.Kind != token.STRING {
			return true
		}
		s, err := strconv.Unquote(first.Value)
		if err != nil || !strings.HasPrefix(s, "/v1/") {
			return true
		}
		// A document writes a dynamic segment as {id}, as {model}, or not at all -- the
		// parameter name is the handler's business rather than the caller's, and usage.md
		// documents this same route as {id}. Both sides go through the same normalisation so
		// the comparison is about the route's shape.
		paths = append(paths, dynamicSegment.ReplaceAllString(s, "{}"))
		return true
	})
	slices.Sort(paths)
	return paths
}

// dynamicSegment matches a mux wildcard, so {model} and {id} compare equal.
var dynamicSegment = regexp.MustCompile(`\{[^}]*\}`)

// routePathsNamedIn returns the distinct /v1 paths a document mentions, with dynamic segments
// normalised.
func routePathsNamedIn(t *testing.T, body string) []string {
	t.Helper()
	var named []string
	for _, m := range regexp.MustCompile("`(/v1/[A-Za-z0-9/_{}.-]*)`").FindAllStringSubmatch(body, -1) {
		p := dynamicSegment.ReplaceAllString(m[1], "{}")
		if !slices.Contains(named, p) {
			named = append(named, p)
		}
	}
	slices.Sort(named)
	return named
}
