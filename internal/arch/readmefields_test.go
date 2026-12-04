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

// TestReadmeCompatibilityListNamesRealFields holds README's "what compatible means" list to the
// request structs.
//
// README used to end that paragraph with "any OpenAI client library works against it". That is not
// a claim anything can check -- measured 2026-12-03, deleting the sentence left every guard green,
// and there is no client to run -- while the guarantee it invites a reader to rely on is much
// narrower: a list of members, of which a handful are refused by name. The replacement says what is
// accepted and what is refused, and this test keeps both halves true.
//
// The direction that matters is "the README may understate but not overstate". Every member it
// names has to exist on the struct the endpoint decodes, because a client that sends a member named
// here and not there gets silence. The other direction -- a struct field the README omits -- is
// allowed: the list is written for a reader deciding whether their client will work, and a member
// nobody documents is still accepted.
func TestReadmeCompatibilityListNamesRealFields(t *testing.T) {
	root := repoRoot(t)
	readme, err := os.ReadFile(filepath.Join(root, "README.md"))
	if err != nil {
		t.Fatalf("reading README.md: %v", err)
	}

	lists := compatibilityLists(t, string(readme))
	if len(lists.chat) < 10 || len(lists.completions) < 5 || len(lists.refused) < 3 {
		t.Fatalf("read %d chat members, %d completions members and %d refusals from README; too "+
			"few to be the real paragraph, so the parser probably stopped matching",
			len(lists.chat), len(lists.completions), len(lists.refused))
	}

	fields := jsonFields(t, filepath.Join(root, "internal", "server", "server.go"))
	for _, m := range lists.chat {
		if !fields["chatRequest"][m] && !fields["chatMessage"][m] && !fields["streamOptions"][m] {
			t.Errorf("README says a chat client may send %q, but no chat request struct decodes "+
				"that member; a client following the README gets it ignored or refused", m)
		}
	}
	for _, m := range lists.completions {
		if !fields["completionRequest"][m] && !fields["streamOptions"][m] {
			t.Errorf("README says a completions client may send %q, but completionRequest does "+
				"not decode that member", m)
		}
	}
	// A refused name is checked against the refusal code instead of against a struct field, because
	// the refusals live at three depths: a field (echo), a member inside a field's JSON value
	// (response_format's json_schema, tool_choice's "required", function.strict), and a content
	// part (image_url). All three reach the caller as a quoted name in one of this package's source
	// files, which is what this compares against.
	//
	// The file list is every non-test .go file in internal/server rather than a hand-written pair.
	// A fixed list silently stopped covering the refusals the day the response_format check moved
	// into its own file: the sentence was still in the tree and still guarded by nothing, which is
	// the failure mode this whole test exists to prevent.
	refusals := quotedStrings(t, filepath.Join(root, "internal", "server"), serverSources(t, root)...)
	for _, m := range lists.refused {
		if !mentions(refusals, m) && !fields["chatRequest"][m] && !fields["completionRequest"][m] {
			t.Errorf("README says %q is refused by name, but neither a request struct nor a string "+
				"literal in internal/server mentions it; a client would have the member ignored rather "+
				"than refused", m)
		}
	}
}

// serverSources lists the non-test Go files in internal/server.
//
// The guard has to see every file a refusal can live in, and it must keep seeing new ones: the
// point of checking string literals is that a refusal is a name the caller reads back, and adding
// a file is how this codebase adds refusals.
func serverSources(t *testing.T, root string) []string {
	t.Helper()
	entries, err := os.ReadDir(filepath.Join(root, "internal", "server"))
	if err != nil {
		t.Fatalf("listing internal/server: %v", err)
	}
	var out []string
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		out = append(out, name)
	}
	if len(out) < 3 {
		t.Fatalf("found %d non-test source files in internal/server, too few to be the real package",
			len(out))
	}
	return out
}

// compatibilityMembers holds the three lists the paragraph states.
type compatibilityMembers struct {
	chat, completions, refused []string
}

// compatibilityLists reads the paragraph.
//
// Each bullet is found by the words that open it rather than by position, so a bullet that moves
// still reads and a bullet that is deleted reports which list is missing. Names are read as
// backticked tokens and reduced to the one identifier after the last dot, because the paragraph
// writes nested members the way a caller sends them -- `stream_options.include_usage` -- while the
// struct that decodes them is a separate type.
//
// The parenthesised prose inside a bullet is skipped: it explains a member and mentions others
// ("a count here, where chat's is a boolean"), and counting those as claims is how a check ends up
// demanding the README be shorter than it should be.
func compatibilityLists(t *testing.T, doc string) compatibilityMembers {
	t.Helper()
	var out compatibilityMembers
	out.chat = bulletMembers(t, doc, "- **chat**:")
	out.completions = bulletMembers(t, doc, "- **completions**:")
	out.refused = bulletMembers(t, doc, "- **refused, each by name**:")
	if out.chat == nil {
		t.Fatalf("README no longer has the chat bullet this test reads; restore it or update the " +
			"anchor")
	}
	if out.completions == nil {
		t.Fatalf("README no longer has the completions bullet this test reads")
	}
	if out.refused == nil {
		t.Fatalf("README no longer has the refused bullet this test reads")
	}
	return out
}

// bulletMembers returns the member names one bullet states, or nil when the bullet is absent.
func bulletMembers(t *testing.T, doc, anchor string) []string {
	t.Helper()
	at := strings.Index(doc, anchor)
	if at < 0 {
		return nil
	}
	body := doc[at+len(anchor):]
	// The bullet ends at whichever comes first: the next bullet, or the paragraph break. Checking
	// them in order instead of for the earlier offset let the last bullet run on past its
	// paragraph and into "-- Pure Go, no CGo." far below, which read that sentence as members.
	if nl := earliestCut(body); nl >= 0 {
		body = body[:nl]
	}
	body = stripParenthetical(body)
	var out []string
	for _, m := range backtickedMember.FindAllStringSubmatch(body, -1) {
		name := m[1]
		// A dotted path names the member the caller sends; the deepest segment is what a struct
		// field decodes. `response_format: {"type": "text"}` puts a value in the cell, so the
		// segment before the colon is the member and the rest is what a client may put there.
		if before, _, ok := strings.Cut(name, ":"); ok {
			name = before
		}
		if i := strings.LastIndex(name, "."); i >= 0 {
			name = name[i+1:]
		}
		name = strings.Trim(name, `"`)
		if name == "" || !isJSONMember(name) {
			continue
		}
		out = append(out, name)
	}
	return out
}

// earliestCut returns the offset where a bullet ends, or -1 when it runs to the end of the text.
func earliestCut(s string) int {
	best := -1
	for _, sep := range []string{"\n- ", "\n\n"} {
		if i := strings.Index(s, sep); i >= 0 && (best < 0 || i < best) {
			best = i
		}
	}
	return best
}

// stripParenthetical removes balanced parenthesised spans, which hold prose rather than claims.
func stripParenthetical(s string) string {
	var b strings.Builder
	depth := 0
	for _, r := range s {
		switch r {
		case '(':
			depth++
		case ')':
			if depth > 0 {
				depth--
			}
		default:
			if depth == 0 {
				b.WriteRune(r)
			}
		}
	}
	return b.String()
}

// isJSONMember reports whether a name could be a JSON member rather than a value or a sentence.
func isJSONMember(name string) bool {
	if name == "" {
		return false
	}
	for i, r := range name {
		switch {
		case r >= 'a' && r <= 'z', r == '_':
		case r >= 'A' && r <= 'Z':
		case r >= '0' && r <= '9' && i > 0:
		default:
			return false
		}
	}
	return true
}

// jsonFields maps each struct declared in path to the set of json names its fields decode.
//
// The structs are read from source rather than by reflection because the types are unexported, and
// a reflection-based version would need a test in the server package -- which would then be a second
// copy of this paragraph living next to the code it checks.
func jsonFields(t *testing.T, path string) map[string]map[string]bool {
	t.Helper()
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, path, nil, 0)
	if err != nil {
		t.Fatalf("parsing %s: %v", path, err)
	}
	out := make(map[string]map[string]bool)
	ast.Inspect(f, func(n ast.Node) bool {
		ts, ok := n.(*ast.TypeSpec)
		if !ok {
			return true
		}
		st, ok := ts.Type.(*ast.StructType)
		if !ok {
			return true
		}
		names := make(map[string]bool)
		for _, field := range st.Fields.List {
			if field.Tag == nil {
				continue
			}
			tag, err := strconv.Unquote(field.Tag.Value)
			if err != nil {
				continue
			}
			if name, ok := jsonTagName(tag); ok {
				names[name] = true
			}
		}
		out[ts.Name.Name] = names
		return true
	})
	if len(out) < 5 {
		t.Fatalf("read %d structs from %s, too few to be the real file -- the parse probably "+
			"stopped early", len(out), path)
	}
	return out
}

// mentions reports whether any of the literals contains name.
//
// Substring, not equality, because the refusals are spelled inside longer messages and field paths:
// `function.strict` is a prefix of the `tools[0].function.strict` the error names, and `required` is
// a value inside tool_choice rather than a literal of its own.
func mentions(literals map[string]string, name string) bool {
	for lit := range literals {
		if strings.Contains(lit, name) {
			return true
		}
	}
	return false
}

// quotedStrings returns every string literal in the named files, by value.
//
// Literal rather than identifier, because the refusals are about wire names: `case "json_object"`
// and a `function.strict` in an error message both name something a client sends, while an
// identifier in the code would not.
func quotedStrings(t *testing.T, dir string, files ...string) map[string]string {
	t.Helper()
	out := make(map[string]string)
	fset := token.NewFileSet()
	for _, name := range files {
		f, err := parser.ParseFile(fset, filepath.Join(dir, name), nil, 0)
		if err != nil {
			t.Fatalf("parsing %s: %v", name, err)
		}
		ast.Inspect(f, func(n ast.Node) bool {
			lit, ok := n.(*ast.BasicLit)
			if !ok || lit.Kind != token.STRING {
				return true
			}
			if v, err := strconv.Unquote(lit.Value); err == nil {
				out[v] = v
			}
			return true
		})
	}
	if len(out) < 50 {
		t.Fatalf("read %d string literals from %v, too few to be the real files", len(out), files)
	}
	return out
}

// jsonTagName extracts the name from a struct tag's json clause.
func jsonTagName(tag string) (string, bool) {
	const key = `json:"`
	at := strings.Index(tag, key)
	if at < 0 {
		return "", false
	}
	rest := tag[at+len(key):]
	name, _, ok := strings.Cut(rest, `"`)
	if !ok || name == "" || name == "-" {
		return "", false
	}
	if base, _, ok := strings.Cut(name, ","); ok {
		name = base
	}
	return name, name != ""
}

// backtickedMember matches one backticked token in a bullet.
var backtickedMember = regexp.MustCompile("`([^`]+)`")
