package arch

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// TestArchitectureReviewForwardSizesMatchTheCode holds the three-row table in section three of
// docs/architecture-review.md to the functions it sizes.
//
// That table says how many lines each of the three forward paths is -- "79+30+11 行" for the
// single-token path, and so on for the two batched ones. Measured 2026-12-03: replacing all three
// cells with "999+999+999 行" left internal/arch, internal/quant and internal/llama green. The
// numbers had also already drifted from 77/126/80 to 79/127/83 without anything reporting it, so
// the table was describing code that no longer existed.
//
// Function length is measured from the `func` line to the closing brace of the declaration, which
// is the same span scripts/count.go reports, so the two ways of counting a function agree here.
// Comments inside the body are included, because excluding them needs a second definition of what
// a comment is and the document's other size claims are all measured this way.
//
// The table is located by its header row rather than by line number: section three has been
// rewritten twice, and a line-anchored check would have reported "cannot read the table" on a
// rewrite that kept it perfectly accurate.
func TestArchitectureReviewForwardSizesMatchTheCode(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "docs", "architecture-review.md"))
	if err != nil {
		t.Fatalf("reading docs/architecture-review.md: %v", err)
	}

	rows := forwardSizeRows(t, string(raw))
	if len(rows) != 3 {
		t.Fatalf("read %d rows from the forward-path table, want 3 (single token / batch prefill / "+
			"batch decode); the parser probably stopped matching", len(rows))
	}

	sizes := functionSizes(t, filepath.Join(root, "internal", "llama"))

	for _, row := range rows {
		if len(row.names) != len(row.want) {
			t.Errorf("the %s row sizes %d functions (%v) but states %d figures (%v); the row no "+
				"longer describes what it measures", row.path, len(row.names), row.names,
				len(row.want), row.want)
			continue
		}
		for i, key := range row.names {
			got, ok := sizes[key]
			if !ok {
				t.Errorf("the %s row sizes %q, which internal/llama does not define; either the "+
					"function was renamed or the row is describing code that is gone", row.path, key)
				continue
			}
			if got != row.want[i] {
				t.Errorf("%s is %d lines; the %s row of docs/architecture-review.md says %d",
					key, got, row.path, row.want[i])
			}
		}
	}
}

// forwardSizeRow is one table row: the path it names, the functions its entry cell lists (as
// receiver-qualified keys), and the figures its size cell states.
type forwardSizeRow struct {
	path  string
	names []string
	want  []int
}

// forwardSizeRows reads the forward-path table from the document.
//
// The table is the one whose header's first cell is 路径 and whose third is 规模. Reading stops at
// the first non-table line, which is what keeps the document's other tables out of this one; an
// earlier version of the long-function guard in this package read the wrong table for exactly that
// reason.
func forwardSizeRows(t *testing.T, doc string) []forwardSizeRow {
	t.Helper()
	var rows []forwardSizeRow
	seenHeader := false
	for _, line := range strings.Split(doc, "\n") {
		if !strings.HasPrefix(line, "|") {
			if seenHeader && len(rows) > 0 {
				break
			}
			continue
		}
		cells := strings.Split(strings.Trim(line, "|"), "|")
		for i := range cells {
			cells[i] = strings.TrimSpace(cells[i])
		}
		if !seenHeader {
			if len(cells) >= 3 && cells[0] == "路径" && cells[2] == "规模" {
				seenHeader = true
			}
			continue
		}
		if len(cells) < 3 || strings.HasPrefix(cells[0], "---") {
			continue
		}
		row := forwardSizeRow{path: cells[0], names: forwardFuncNames(t, cells[1])}
		for _, m := range forwardSizeFigures.FindAllStringSubmatch(cells[2], -1) {
			n, err := strconv.Atoi(m[1])
			if err != nil {
				t.Fatalf("the %s row states %q as a size; that is not a number this test can "+
					"read", row.path, m[1])
			}
			row.want = append(row.want, n)
		}
		if len(row.names) == 0 || len(row.want) == 0 {
			t.Fatalf("the %s row names %v and states %v; one of the two cells no longer holds "+
				"what this test reads", row.path, row.names, row.want)
		}
		rows = append(rows, row)
	}
	return rows
}

// forwardFuncNames turns a row's entry cell into receiver-qualified keys.
//
// The cells are written as `Forward` → `attention`/`feedForward`/`finish` and, for the decode row,
// `DecodeStep` → `decodeBatch.attention`/`.feedForward`/`.finish`. Three rules follow from that
// shape, and they exist because three methods called attention, feedForward and finish live on
// different receivers in the same package with different lengths:
//
//   - A name before the arrow is how a caller reaches the path, not a function the row sizes.
//   - A dotted name is qualified by the receiver written with it; a name starting with a dot
//     takes the receiver of the name before it, which is how the decode row writes its second and
//     third entries.
//   - An unqualified name belongs to the receiver of the entry point before the arrow. That is
//     true for all three rows: Forward, Prefill and the methods of Model are declared on *Model,
//     and the decode row spells its own receiver out.
func forwardFuncNames(t *testing.T, cell string) []string {
	t.Helper()
	lead, after, ok := strings.Cut(cell, "→")
	if !ok {
		return nil
	}
	owner := forwardLeadReceivers[firstBackticked(lead)]
	var out []string
	receiver := owner
	for _, m := range forwardFuncName.FindAllStringSubmatch(after, -1) {
		raw := m[1]
		switch {
		case strings.HasPrefix(raw, "."):
			// Same receiver as the previous entry; receiver already holds it.
		case strings.Contains(raw, "."):
			recv, name, _ := strings.Cut(raw, ".")
			receiver = recv
			raw = name
		default:
			receiver = owner
		}
		name := strings.TrimPrefix(raw, ".")
		if name == "" || receiver == "" {
			t.Fatalf("the entry cell %q names %q, which this test cannot resolve to a receiver "+
				"and a function; either the cell was rewritten or forwardLeadReceivers is out of "+
				"date", cell, m[1])
		}
		out = append(out, receiver+"."+name)
	}
	return out
}

// forwardLeadReceivers names the receiver each entry point in the table is declared on.
//
// It is written out rather than derived because the document names the entry points by bare method
// name, and resolving those to receivers would mean parsing the whole package to answer a question
// whose answer is fixed: these are the *Model entry points and nothing else takes these names.
var forwardLeadReceivers = map[string]string{
	"Forward":    "Model",
	"Prefill":    "Model",
	"DecodeStep": "Model",
	"Generate":   "Model",
}

// firstBackticked returns the first backticked word in s, or "" when it has none.
func firstBackticked(s string) string {
	if m := forwardFuncName.FindStringSubmatch(s); m != nil {
		return strings.TrimPrefix(m[1], ".")
	}
	return ""
}

// functionSizes returns the line count of every function and method declared in dir's non-test
// files, keyed by receiver-qualified name.
//
// A receiver is part of the key because the same three method names are declared on several
// receivers in this package, and the table's rows size different ones: attention on *Model is 79
// lines while (b *decodeBatch) attention is 83. A plain name key would have made the guard compare
// against whichever declaration the walk saw first.
func functionSizes(t *testing.T, dir string) map[string]int {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("reading %s: %v", dir, err)
	}
	out := make(map[string]int)
	fset := token.NewFileSet()
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, filepath.Join(dir, name), nil, 0)
		if err != nil {
			t.Fatalf("parsing %s: %v", name, err)
		}
		for _, decl := range f.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			from := fset.Position(fn.Pos()).Line
			to := fset.Position(fn.End()).Line
			out[receiverName(fn)+"."+fn.Name.Name] = to - from + 1
		}
	}
	return out
}

// receiverName returns the receiver type's name, or "" for a plain function.
func receiverName(fn *ast.FuncDecl) string {
	if fn.Recv == nil || len(fn.Recv.List) == 0 {
		return ""
	}
	switch t := fn.Recv.List[0].Type.(type) {
	case *ast.StarExpr:
		if id, ok := t.X.(*ast.Ident); ok {
			return id.Name
		}
	case *ast.Ident:
		return t.Name
	}
	return ""
}

// forwardSizeFigures reads the figures out of a size cell such as "79+30+11 行".
var forwardSizeFigures = regexp.MustCompile(`(\d+)`)

// forwardFuncName matches one backticked name in an entry cell, with an optional receiver prefix.
var forwardFuncName = regexp.MustCompile("`(\\.?[A-Za-z][A-Za-z0-9]*(?:\\.[A-Za-z][A-Za-z0-9]*)?)`")
