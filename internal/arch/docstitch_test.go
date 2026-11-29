package arch

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// docStart matches a line that opens by documenting an identifier: the name followed by a verb
// of the kind a function comment uses.
var docStart = regexp.MustCompile(
	`^([A-Z]\w*) (returns|reports|is|runs|starts|answers|holds|serves|builds|reads|writes|checks|` +
		`validates|adds|creates|owns|keeps|sends|accepts|handles|walks|copies|sets|resets|pumps|` +
		`normalises|renders|decodes|encodes|computes|applies)\b`)

// TestDocCommentsDoNotDescribeTheSameThingTwice finds declarations whose doc comment contains
// two descriptions of that declaration.
//
// It has happened twice here, both times when a later edit appended a sentence above an existing
// declaration comment instead of replacing it:
//
//   - Handler, whose comment read "Handler returns the server's HTTP handler, for serving or for
//     tests. Handler returns the server's routes, wrapped ...". The access-log change replaced
//     the body and added a second line rather than rewriting the first.
//   - StartPump, where a new paragraph stating what the function does ran into the existing one.
//
// Neither breaks a build, which is why they survive: the tests pass and only a reader of
// `go doc` sees the stutter. That is exactly why it needs a mechanical check -- nothing else in
// the gate reads prose.
//
// The rule: at most one line in one doc comment may open by documenting the declaration's own
// name. A second is a restatement or a splice; both read as an error to whoever opens the
// package documentation.
//
// Only the declaration's own name counts. An earlier version compared whatever identifier-shaped
// word opened each paragraph and flagged MatVec's "This is the serial reference" paragraph as a
// repeat, because both opened on "This". A pronoun is not a name.
//
// Not covered: a comment detached from its declaration by a blank line. go doc then renders only
// the final group and silently drops the earlier one, which is the same authoring mistake in a
// different shape. Detecting it needs the orphaned group's position compared with the following
// declaration's, and that was tried and abandoned here: go/parser reports the group's End on the
// last comment's own line, and the line-distance rule that looked right did not fire on an
// injection that reproduced the case. A check that does not fire is worse than a documented gap,
// so the shape is written down instead, and the two known instances are fixed in the source.
func TestDocCommentsDoNotDescribeTheSameThingTwice(t *testing.T) {
	root := repoRoot(t)
	var files []string
	for _, dir := range []string{"internal", "cmd", "scripts"} {
		err := filepath.Walk(filepath.Join(root, dir), func(path string, info os.FileInfo, err error) error {
			if err != nil {
				return err
			}
			if info.IsDir() {
				if info.Name() == "testdata" {
					return filepath.SkipDir
				}
				return nil
			}
			if strings.HasSuffix(path, ".go") {
				files = append(files, path)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("walk %s: %v", dir, err)
		}
	}
	if len(files) < 20 {
		t.Fatalf("found %d Go files, too few to be checking anything", len(files))
	}

	checked := 0
	for _, path := range files {
		f, err := parser.ParseFile(token.NewFileSet(), path, nil, parser.ParseComments)
		if err != nil {
			t.Fatalf("parse %s: %v", path, err)
		}
		for _, decl := range f.Decls {
			doc := declDoc(decl)
			if doc == nil || doc.Text() == "" {
				continue
			}
			checked++
			if n, bad := documentedTimes(doc.Text(), declName(decl)); bad {
				rel, _ := filepath.Rel(root, path)
				t.Errorf("%s: the doc comment on %s opens by documenting it %d times, which reads "+
					"as two comments spliced together\n---\n%s\n---",
					rel, declName(decl), n, doc.Text())
			}
		}
	}
	if checked < 50 {
		t.Fatalf("inspected %d doc comments, too few; the parser is not seeing declarations",
			checked)
	}
}

// documentedTimes counts the lines in a doc comment that open by documenting name.
//
// name is the declaration's bare identifier, because declName adds a kind prefix for the error
// message. Every line is examined rather than each paragraph's first: the Handler splice put
// both descriptions in one paragraph, one sentence per line, so counting paragraph openings
// reported one and missed it.
func documentedTimes(text, name string) (int, bool) {
	name = bareDeclName(name)
	n := 0
	for _, line := range strings.Split(text, "\n") {
		if m := docStart.FindStringSubmatch(strings.TrimSpace(line)); m != nil && m[1] == name {
			n++
		}
	}
	return n, n > 1
}

// bareDeclName strips declName's kind prefix.
func bareDeclName(name string) string {
	for _, prefix := range []string{"method ", "func ", "type "} {
		name = strings.TrimPrefix(name, prefix)
	}
	if i := strings.LastIndex(name, " "); i >= 0 {
		name = name[i+1:]
	}
	return name
}

// declDoc returns a declaration's doc comment group, if it has one.
func declDoc(decl ast.Decl) *ast.CommentGroup {
	switch d := decl.(type) {
	case *ast.FuncDecl:
		return d.Doc
	case *ast.GenDecl:
		return d.Doc
	}
	return nil
}

// declName is the declaration's name for an error message.
func declName(decl ast.Decl) string {
	switch d := decl.(type) {
	case *ast.FuncDecl:
		if d.Recv != nil && len(d.Recv.List) > 0 {
			return "method " + d.Name.Name
		}
		return "func " + d.Name.Name
	case *ast.GenDecl:
		if len(d.Specs) == 1 {
			switch s := d.Specs[0].(type) {
			case *ast.TypeSpec:
				return "type " + s.Name.Name
			case *ast.ValueSpec:
				if len(s.Names) == 1 {
					return s.Names[0].Name
				}
			}
		}
	}
	return "a declaration"
}
