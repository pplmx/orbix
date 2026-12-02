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

// TestNoCommentClaimsATypeThePackageDoesNotUse refuses a comment whose stated reason hangs on a
// field being a value or a pointer, when no field carrying that name in the same package is that
// type.
//
// The sentence this was written for: Config.MaxTokens said "A request cannot ask for zero tokens:
// max_tokens is an int rather than a pointer, so an explicit 0 is indistinguishable from the field
// being absent". It was true until `2647eb4` made both request fields `*int` and honoured an
// explicit zero; that commit updated the tests and docs/usage.md and left this paragraph, which
// went on telling every reader of `go doc` that the request could not be made.
//
// The first version of this guard compared the phrase against the type of the field the comment
// was attached to, and could not fire: the comment sits on Config.MaxTokens, which is genuinely an
// int, while the `max_tokens` it describes is a field of chatRequest and completionRequest. A
// comment can name a field that is not its own subject, so the type has to be looked up by name
// across the package.
//
// That is what this does, and the claim is judged by the name the comment itself uses: for every
// field named in a `name is ... not ... pointer` sentence, the package must declare such a field
// with the type the comment says it has not. A package that declares no field of that name at all
// is reported too -- a comment about a field that moved away is the same defect from further out.
func TestNoCommentClaimsATypeThePackageDoesNotUse(t *testing.T) {
	root := repoRoot(t)
	// "x is an int rather than a pointer", "seed is a plain int64 rather than a pointer", and the
	// pointer-first spelling. The captured name is the field the sentence is about.
	claim := regexp.MustCompile(`(?i)\b(\w+) is (?:an? )?(?:plain )?(\w+) rather than an? (\*?\w+)`)
	// A comment writes "a pointer", not "*int", so the second type is normalised to the pointer of
	// the first before anything is compared. Missing that is why the first run of this guard
	// judged zero claims on a tree that contained the sentence it was written for.
	pointerOf := func(named, notType string) (string, bool) {
		switch notType {
		case "pointer":
			return "*" + named, true
		case "value":
			return named, true
		}
		if strings.HasPrefix(notType, "*") && strings.TrimPrefix(notType, "*") == named {
			return notType, true
		}
		return "", false
	}

	claims, pkgFiles := 0, 0
	for _, dir := range []string{"internal", "cmd"} {
		err := filepath.WalkDir(filepath.Join(root, dir), func(path string, d os.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() {
				if d.Name() == "testdata" {
					return filepath.SkipDir
				}
				return nil
			}
			if !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
				return nil
			}
			// One package's fields, gathered from every non-test file in its directory.
			fields := packageFieldTypes(t, filepath.Dir(path))
			pkgFiles++

			fset := token.NewFileSet()
			f, err := parser.ParseFile(fset, path, nil, parser.ParseComments)
			if err != nil {
				return nil
			}
			for _, c := range f.Comments {
				// Joined before matching. The sentences this guards wrap: "the field is a\n//
				// plain int64 rather than a pointer" is one claim to a reader and two lines to a
				// regex, and matching per line found neither of the tree's real sentences -- the
				// guard reported zero claims on a tree that has two.
				text := strings.ReplaceAll(strings.ReplaceAll(c.Text(), "\n", " "), "  ", " ")
				for _, m := range claim.FindAllStringSubmatch(text, -1) {
					name, named, typed := m[1], m[2], m[3]
					notType, ok := pointerOf(named, typed)
					if !ok {
						continue
					}
					claims++
					declared, found := fields[strings.ToLower(name)]
					if !found {
						t.Errorf("%s: the comment reasons about %q being %s rather than %s, but no "+
							"field by that name exists in this package; if it moved, the sentence "+
							"moved with nothing to describe it", relToRoot(root, path), name, named, notType)
						continue
					}
					// The claim is that the field is named and is not the other type. It is false
					// when the field has become that other type, which is what a later change does
					// to it without touching the prose.
					if declared == notType {
						t.Errorf("%s: the comment says %q is %s rather than %s, and the field is "+
							"declared %s. The limitation the sentence explains is gone -- state "+
							"what the code does now", relToRoot(root, path), name, named, notType, declared)
					}
				}
			}
			return nil
		})
		if err != nil {
			t.Fatalf("walk %s: %v", dir, err)
		}
	}
	if pkgFiles < 20 {
		t.Fatalf("read %d non-test files, too few to be checking the tree", pkgFiles)
	}
	// A tree with no claims at all would pass without checking anything, and that is not
	// hypothetical: this guard's first two drafts both reported zero on a tree containing the very
	// sentence they were written for -- once because the field table was keyed by Go name and the
	// comment says `max_tokens`, once because the sentence wraps across two lines. Both times the
	// run was green. So the count is a floor now: one real sentence survives (`Seed`), and losing
	// it means either the sentences are gone or the reading broke.
	if claims == 0 {
		t.Fatal("judged no type-derived claims at all. The repository has at least one " +
			"(Config's Seed doc says the field is a plain int64 rather than a pointer), so this " +
			"means the pattern, the field table or the line joining has stopped reading them -- " +
			"a green run here would report nothing about the code")
	}
	t.Logf("judged %d type-derived claims against the package's declarations", claims)
}

// packageFieldTypes maps every struct field name in a directory's non-test files to its rendered
// type, lowercased by name because Go's own identifiers are case-sensitive but a comment writing
// "max_tokens" is naming the JSON spelling of MaxTokens.
func packageFieldTypes(t *testing.T, dir string) map[string]string {
	t.Helper()
	out := map[string]string{}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return out
	}
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") || strings.HasSuffix(e.Name(), "_test.go") {
			continue
		}
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, filepath.Join(dir, e.Name()), nil, 0)
		if err != nil {
			continue
		}
		ast.Inspect(f, func(n ast.Node) bool {
			st, ok := n.(*ast.StructType)
			if !ok {
				return true
			}
			for _, fld := range st.Fields.List {
				typ := fieldTypeString(fld.Type)
				for _, name := range fld.Names {
					// Three spellings: the Go name, its lowercase form, and the JSON name from
					// the tag. The JSON one is essential rather than convenient -- a comment says
					// "max_tokens is an int", naming the wire field, while the declaration is
					// MaxTokens. Indexing only the Go name made every lookup miss, so the guard
					// reached its "no such field" arm and passed on the sentence it was written
					// for.
					out[name.Name] = typ
					out[strings.ToLower(name.Name)] = typ
					if fld.Tag != nil {
						if wire := jsonName(fld.Tag.Value); wire != "" {
							out[wire] = typ
							out[strings.ToLower(wire)] = typ
						}
					}
				}
			}
			return true
		})
	}
	return out
}

// jsonName extracts the name from a struct tag's json clause, or "" when there is none.
func jsonName(tag string) string {
	clause := regexp.MustCompile(`json:"([^",]+)`).FindStringSubmatch(tag)
	if clause == nil {
		return ""
	}
	return clause[1]
}

// fieldTypeString renders a field's type the way a comment names it: "*int" for a pointer to int,
// "int" for the value.
func fieldTypeString(e ast.Expr) string {
	switch t := e.(type) {
	case *ast.StarExpr:
		return "*" + fieldTypeString(t.X)
	case *ast.Ident:
		return t.Name
	}
	return ""
}

// relToRoot makes a path readable in a failure message.
func relToRoot(root, path string) string {
	if rel, err := filepath.Rel(root, path); err == nil {
		return rel
	}
	return path
}
