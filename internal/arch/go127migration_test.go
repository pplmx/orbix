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

// TestGo127DocCountsTheUnmarshalTypeErrorSites holds docs/modern-go.md's migration note to the code.
//
// The section on switching to encoding/json v2 ends by saying the change is not an import swap:
// v2 reports type failures as *json.SemanticError, so the errors.As sites have to be rebuilt
// against a different type. That sentence is the whole argument for why the migration is real
// work, so it names a count and where the sites live.
//
// The number is written twice, in two sentences making different arguments from it, so both are
// checked. Guarding only one let an injection into the other stay green, which is what the first
// version of this test did.
//
// The sites used to be cited by line number, and that citation went stale twice in one session --
// once when a fix added code above them, once more when its own helper grew a comment. A line
// number is correct only until somebody edits anything earlier in the file, so the sentence now
// names the three functions that hold the sites and how many each holds. That is the shape
// AGENTS.md asks for: cite by name, because a name going stale is a rename you want to notice,
// while a coordinate going stale has nothing to do with the edit.
func TestGo127DocCountsTheUnmarshalTypeErrorSites(t *testing.T) {
	root := repoRoot(t)
	doc, err := os.ReadFile(filepath.Join(root, "docs", "modern-go.md"))
	if err != nil {
		t.Fatalf("reading docs/modern-go.md: %v", err)
	}
	src, err := os.ReadFile(filepath.Join(root, "internal", "server", "server.go"))
	if err != nil {
		t.Fatalf("reading server.go: %v", err)
	}

	// The declaration lines, not every mention: the type also appears in a doc comment and in two
	// function signatures, and those are not the errors.As sites the document counts.
	declLines := map[int]bool{}
	for _, loc := range typeCheckSite.FindAllStringIndex(string(src), -1) {
		declLines[strings.Count(string(src[:loc[0]]), "\n")+1] = true
	}
	if len(declLines) < 3 {
		t.Fatalf("found %d declaring lines in server.go, too few to be the real set; "+
			"typeCheckSite has stopped matching them", len(declLines))
	}

	counts := go127TypeCheckCount.FindAllStringSubmatch(string(doc), -1)
	if len(counts) != 2 {
		t.Fatalf("docs/modern-go.md states the number of errors.As sites in %d places, want 2; "+
			"restore both sentences or update go127TypeCheckCount", len(counts))
	}
	for _, m := range counts {
		want, ok := smallNumbers[strings.TrimSpace(m[1])]
		if !ok {
			n, err := strconv.Atoi(strings.TrimSpace(m[1]))
			if err != nil {
				t.Fatalf("a count in docs/modern-go.md is %q, neither a word this test knows nor an "+
					"integer; add it to smallNumbers", m[1])
			}
			want = n
		}
		if want != len(declLines) {
			t.Errorf("docs/modern-go.md says %d errors.As sites need to change with v2; server.go "+
				"has %d", want, len(declLines))
		}
	}

	// Every function the document names has to exist and hold the number of sites it claims.
	//
	// Counting per function rather than per line is what makes this a check on the argument rather
	// than on a coordinate: adding a sixth check inside chatContent.UnmarshalJSON now fails the
	// "2 处" claim about it, while moving the whole file down a hundred lines changes nothing.
	named := go127TypeCheckFuncs.FindAllStringSubmatch(string(doc), -1)
	if len(named) < 3 {
		t.Fatalf("docs/modern-go.md names %d functions holding the sites, want at least 3; "+
			"restore them or update go127TypeCheckFuncs", len(named))
	}
	perFunc := typeCheckSitesByFunc(t, root)
	for _, m := range named {
		name := m[1]
		want, ok := smallNumbers[strings.TrimSpace(m[2])]
		if !ok {
			n, err := strconv.Atoi(strings.TrimSpace(m[2]))
			if err != nil {
				t.Fatalf("the count the document gives for %s is %q, neither a word this test "+
					"knows nor an integer; add it to smallNumbers", name, m[2])
			}
			want = n
		}
		got, exists := perFunc[name]
		if !exists {
			t.Errorf("docs/modern-go.md says %s holds %d errors.As site(s), and server.go "+
				"defines no such function; the sentence names a place that is not there",
				name, want)
			continue
		}
		if got != want {
			t.Errorf("docs/modern-go.md says %s holds %d errors.As site(s); it holds %d",
				name, want, got)
		}
	}
}

var (
	// typeCheckSite matches a `var x *json.UnmarshalTypeError` declaration, the shape every
	// errors.As site in this package uses.
	typeCheckSite = regexp.MustCompile(`(?m)^\s*var \w+ \*json\.UnmarshalTypeError$`)
	// go127TypeCheckCount reads "这个仓库有 5 处" and "那 5 处", the two places the count appears.
	go127TypeCheckCount = regexp.MustCompile(`(?:有|那) (\w+) 处 `)
	// go127TypeCheckFuncs reads "`chatContent.UnmarshalJSON`（2 处）" and the two beside it.
	go127TypeCheckFuncs = regexp.MustCompile("`([A-Za-z_.]+)`（(\\w+) 处）")
)

// smallNumbers covers the spellings a count below twenty may use.
var smallNumbers = map[string]int{
	"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}

// TestModernGoDocCitesTheEnvelopeConstruction checks the other claim in that page about where a
// piece of code lives.
//
// The section on eventEnvelope argues that `len(created) != 1` is vacuously true because the
// envelope is built once, at the top of streamResponse, and every chunk reuses it. The sentence
// used to cite that position as `server.go:1957`, and nothing compared the number to the code:
// measured by moving it one line down -- which points at a different statement and makes the
// sentence describe a construction that is not there -- the whole suite stayed green, because the
// generic range checker (TestDocFileLineCitationsResolve) only asks whether the line exists.
//
// It now names the function instead of a coordinate, and this test checks the two halves of that
// claim by name: the named function must exist, and its body must construct an eventEnvelope. A
// renamed or removed function fails here; code moving above it does not, which is the point.
//
// The name is read out of the document rather than pinned here, so the sentence and the test
// cannot disagree about which function the argument is about -- pinning it would turn a doc edit
// into a failure that complains about the test instead of about the claim.
func TestModernGoDocCitesTheEnvelopeConstruction(t *testing.T) {
	root := repoRoot(t)
	doc, err := os.ReadFile(filepath.Join(root, "docs", "modern-go.md"))
	if err != nil {
		t.Fatalf("reading docs/modern-go.md: %v", err)
	}
	sentence := envelopeConstructionClaim.FindStringSubmatch(string(doc))
	if sentence == nil {
		t.Fatalf("docs/modern-go.md no longer says the envelope is constructed at the top of " +
			"streamResponse; restore that or update envelopeConstructionClaim")
	}
	body, ok := funcBodyByName(t, root, "internal/server/server.go", sentence[1])
	if !ok {
		t.Errorf("docs/modern-go.md says %s constructs the envelope, and server.go defines no "+
			"such function; the sentence names a place that is not there", sentence[1])
		return
	}
	if !strings.Contains(body, "eventEnvelope{") {
		t.Errorf("docs/modern-go.md says the envelope is constructed in %s, and that function's "+
			"body builds no eventEnvelope -- the sentence argues from a construction that is not "+
			"there", sentence[1])
	}
}

// envelopeConstructionClaim captures the function name in "在 `streamResponse` 开头构造一次".
var envelopeConstructionClaim = regexp.MustCompile(`在 ` + "`(\\w+)`" + ` 开头构造一次`)

// funcBodyByName returns the source text of the named top-level function or method, and whether
// it was found. Methods may be named "Recv.Name" or by bare name.
//
// The source is sliced with the file set rather than reconstructed from the AST, because what the
// callers ask is "does this body contain this literal", and the AST of a composite literal does
// not spell `eventEnvelope{` anywhere.
func funcBodyByName(t *testing.T, root, rel, name string) (string, bool) {
	t.Helper()
	path := filepath.Join(root, filepath.FromSlash(rel))
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("reading %s: %v", rel, err)
	}
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, path, raw, 0)
	if err != nil {
		t.Fatalf("parsing %s: %v", rel, err)
	}
	for _, decl := range f.Decls {
		fd, ok := decl.(*ast.FuncDecl)
		if !ok || fd.Body == nil {
			continue
		}
		full := fd.Name.Name
		if fd.Recv != nil && len(fd.Recv.List) > 0 {
			if recv := recvTypeName(fd.Recv.List[0].Type); recv != "" {
				full = recv + "." + full
			}
		}
		if full == name || fd.Name.Name == name {
			start := fset.Position(fd.Body.Pos()).Offset
			end := fset.Position(fd.Body.End()).Offset
			return string(raw[start:end]), true
		}
	}
	return "", false
}

// typeCheckSitesByFunc maps each function or method in server.go to how many
// `var x *json.UnmarshalTypeError` declarations its body holds.
//
// The AST is the reason this is short: a method's name is `Recv.Name`, a plain function's is just
// `Name`, and both come from the same walk. A text scan would have to recognise the two spellings
// and would miscount a declaration inside a nested literal, which is the shape decodeJSON's site
// actually has.
func typeCheckSitesByFunc(t *testing.T, root string) map[string]int {
	t.Helper()
	path := filepath.Join(root, "internal", "server", "server.go")
	f, err := parser.ParseFile(token.NewFileSet(), path, nil, 0)
	if err != nil {
		t.Fatalf("parsing server.go: %v", err)
	}
	out := map[string]int{}
	for _, decl := range f.Decls {
		fd, ok := decl.(*ast.FuncDecl)
		if !ok || fd.Body == nil {
			continue
		}
		name := fd.Name.Name
		if fd.Recv != nil && len(fd.Recv.List) > 0 {
			if recv := recvTypeName(fd.Recv.List[0].Type); recv != "" {
				name = recv + "." + name
			}
		}
		n := 0
		ast.Inspect(fd.Body, func(node ast.Node) bool {
			if spec, ok := node.(*ast.ValueSpec); ok && len(spec.Names) == 1 {
				if _, isTypeCheck := spec.Type.(*ast.StarExpr); isTypeCheck {
					if sel, ok := spec.Type.(*ast.StarExpr).X.(*ast.SelectorExpr); ok &&
						sel.Sel.Name == "UnmarshalTypeError" {
						n++
					}
				}
			}
			return true
		})
		out[name] = n
	}
	return out
}

// recvTypeName reads the receiver's type name from either `T` or `*T`.
func recvTypeName(expr ast.Expr) string {
	if star, ok := expr.(*ast.StarExpr); ok {
		expr = star.X
	}
	if id, ok := expr.(*ast.Ident); ok {
		return id.Name
	}
	return ""
}
