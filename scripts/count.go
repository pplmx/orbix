package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

type row struct {
	name      string
	lines     int
	funcs     int // all FuncDecl, methods included
	topfn     int
	testLines int
}

// fn is one function's size, for the -long report.
type fn struct {
	name  string
	lines int
	file  string
}

// fail reports an unreadable or unparsable file and stops.
//
// Every one of these used to `continue`, which made the report quietly smaller than the tree:
// measured 2026-12-02 by dropping a file with a syntax error into internal/kernel, where the
// table counted its lines and not its functions -- 734 became 737 with the function count
// unchanged -- and the tool exited 0 with nothing on stderr. The document's figures come from
// this output, so a silent shortfall here is a figure that looks measured and is not.
//
// Exiting rather than warning because every documented number would be wrong, not just one: a
// file that cannot be parsed is a file whose functions are missing from every total.
func fail(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "count: "+format+"\n", args...)
	os.Exit(1)
}

func main() {
	var rows []row
	var fns []fn
	base, _ := os.Getwd()
	for _, pat := range []string{"internal/*", "cmd/orbix"} {
		paths, _ := filepath.Glob(filepath.Join(base, pat))
		for _, dir := range paths {
			st, err := os.Stat(dir)
			if err != nil || !st.IsDir() {
				continue
			}
			files, _ := filepath.Glob(filepath.Join(dir, "*.go"))
			var lines, nfuncs, top, testLines int
			for _, f := range files {
				if strings.HasSuffix(filepath.Base(f), "_test.go") {
					data, err := os.ReadFile(f)
					if err != nil {
						fail("read %s: %v", f, err)
					}
					testLines += strings.Count(string(data), "\n")
					continue
				}
				data, err := os.ReadFile(f)
				if err != nil {
					fail("read %s: %v", f, err)
				}
				lines += strings.Count(string(data), "\n")
				fs := token.NewFileSet()
				af, err := parser.ParseFile(fs, f, data, 0)
				if err != nil {
					fail("parse %s: %v", f, err)
				}
				for _, d := range af.Decls {
					fd, ok := d.(*ast.FuncDecl)
					if !ok {
						continue
					}
					nfuncs++
					if fd.Recv == nil {
						top++
					}
					// A body-less declaration has no lines to count.
					if fd.Body == nil {
						continue
					}
					fns = append(fns, fn{
						name:  fd.Name.Name,
						lines: fs.Position(fd.Body.Rbrace).Line - fs.Position(fd.Pos()).Line + 1,
						file:  filepath.ToSlash(relTo(base, f)),
					})
				}
			}
			rows = append(rows, row{filepath.Base(dir), lines, nfuncs, top, testLines})
		}
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].funcs > rows[j].funcs })
	// A run from the wrong directory matched nothing and printed a table of zeros with exit 0,
	// which is the failure this file's fail() exists for one level down: every documented figure
	// would be wrong, and the table said so in a way a reader could mistake for "the tree is
	// empty". Measured 2026-12-10: `cd /tmp && go run /workspace/orbix/scripts/count.go -table`
	// printed a total row of zeros and exited 0.
	//
	// The globs are relative to the working directory rather than to this file, and they stay
	// that way: the numbers are meant to describe the tree the reader is standing in, and
	// resolving paths from runtime.Caller would silently count the repository this binary was
	// built from even when run elsewhere. What changes is that an empty answer is an error.
	if len(rows) == 0 {
		fail("no packages under %s: expected internal/* and cmd/orbix; run this from the repository root", base)
	}
	if len(os.Args) > 1 {
		switch os.Args[1] {
		case "-table":
			printTable(rows)
			return
		case "-long":
			printLong(fns)
			return
		}
		// An unrecognised flag used to fall through to the default ranking and exit 0, so a
		// typo like `-tabel` printed the wrong report with no sign anything had gone wrong --
		// and the caller, being a script or a habit, read it as "the table is unchanged".
		fail("unknown flag %q; the flags are -table and -long, and no flag prints the ranking",
			os.Args[1])
	}

	fmt.Println("rank by ALL funcs (methods included):")
	for i, r := range rows {
		fmt.Printf("  %d. %-12s funcs=%4d toplevel=%3d lines=%5d\n", i+1, r.name, r.funcs, r.topfn, r.lines)
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].lines > rows[j].lines })
	fmt.Println("rank by LINES:")
	for i, r := range rows {
		fmt.Printf("  %d. %-12s lines=%5d funcs=%4d\n", i+1, r.name, r.lines, r.funcs)
	}
}

// printTable writes the per-package sizes as a table, rather than the ranked list above.
//
// The ranking is what the analysis was originally run for; the table exists because a reader
// comparing a figure against the code had to translate between two layouts first. No document
// carries a copy of this output: run the command instead.
func printTable(rows []row) {
	var totalLines, totalFuncs, totalTop, totalTestLines int
	sorted := make([]row, len(rows))
	copy(sorted, rows)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].lines > sorted[j].lines })

	fmt.Println("| 包                  | 代码行    | 函数（含方法） | 顶层函数 | 测试行    | 测试/代码 |")
	fmt.Println("| ------------------- | --------- | -------------- | -------- | --------- | --------- |")
	for _, r := range sorted {
		name := r.name
		if name != "orbix" {
			name = "internal/" + name
		} else {
			name = "cmd/orbix"
		}
		ratio := 0.0
		if r.lines > 0 {
			ratio = float64(r.testLines) / float64(r.lines)
		}
		fmt.Printf("| %-19s | %-9d | %-14d | %-8d | %-9d | %-9.2f |\n",
			"`"+name+"`", r.lines, r.funcs, r.topfn, r.testLines, ratio)
		totalLines += r.lines
		totalFuncs += r.funcs
		totalTop += r.topfn
		totalTestLines += r.testLines
	}
	totalRatio := 0.0
	if totalLines > 0 {
		totalRatio = float64(totalTestLines) / float64(totalLines)
	}
	fmt.Printf("| %-19s | %-9s | %-14s | %-8s | %-9s | %-9s |\n", "**合计**",
		fmt.Sprintf("**%d**", totalLines), fmt.Sprintf("**%d**", totalFuncs),
		fmt.Sprintf("**%d**", totalTop), fmt.Sprintf("**%d**", totalTestLines),
		fmt.Sprintf("**%.2f**", totalRatio))
}

// printLong lists every function at or above the threshold, longest first.
//
// This replaces a scratch tool that printed only the first twelve and a total that said
// seventeen; the twelve reached a document and the five it hid went unnoticed for weeks. The
// limit that was useful as a terminal view is the wrong thing to hand a reader who is asking
// "what is still long".
//
// The count line and the list are printed from the same slice, so they cannot disagree.
func printLong(fns []fn) {
	const threshold = 100
	sorted := make([]fn, len(fns))
	copy(sorted, fns)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].lines != sorted[j].lines {
			return sorted[i].lines > sorted[j].lines
		}
		return sorted[i].name < sorted[j].name
	})
	var atOrAbove []fn
	for _, f := range sorted {
		if f.lines >= threshold {
			atOrAbove = append(atOrAbove, f)
		}
	}
	fmt.Printf("%d functions, %d at or above %d lines\n\n", len(fns), len(atOrAbove), threshold)
	for _, f := range atOrAbove {
		fmt.Printf("  %4d  %-32s %s\n", f.lines, f.name, f.file)
	}
}

// relTo returns target relative to base, or target unchanged when it is not under base.
func relTo(base, target string) string {
	rel, err := filepath.Rel(base, target)
	if err != nil {
		return target
	}
	return rel
}
