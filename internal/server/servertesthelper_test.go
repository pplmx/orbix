package server

import (
	"go/ast"
	"go/parser"
	"go/token"
	"reflect"
	"sort"
	"testing"
)

// TestNewTestServerConfigMergesEveryField keeps the test helper from silently dropping a knob.
//
// newTestServerConfig merges the caller's Config into its defaults with one `if extra.X != 0`
// per field. That shape is deliberate -- a test that sets one knob should not have to restate
// the model name and context length -- but it fails quietly: a field missing from the list is
// simply never copied, the test gets the zero value, and nothing says so.
//
// It has happened. AGENTS.md records TopP and ContextLen being absent from that list, so tests
// setting them ran against the defaults; the shape of the bug is that the test still passed,
// asserting whatever the default produced. Reading the list by eye does not catch it either --
// the list is correct or it is not, and both look the same.
//
// The check compares the Config type's fields against the selectors the helper reads off `extra`.
// A field present in neither the merge nor a documented exception fails; so does a selector for
// a field that no longer exists (which would not compile, but naming it makes the failure say
// what to do).
//
// The exceptions are the fields that are merged unconditionally rather than guarded by a zero
// check, and they are listed with their reason so the next person does not have to rediscover
// them. Today there are none: every field is conditional, because every field's zero value is a
// meaningful default for some test.
func TestNewTestServerConfigMergesEveryField(t *testing.T) {
	fields := configFieldNames(t)
	if len(fields) < 5 {
		t.Fatalf("reflected %d Config fields, too few to be the real struct", len(fields))
	}

	merged := helperMergedFields(t)
	if len(merged) == 0 {
		t.Fatal("found no `extra.<Field>` reads in newTestServerConfig; the helper was renamed " +
			"or its merge was rewritten, so a zero here would pass every comparison")
	}

	// Fields merged without a zero check, with the reason. Empty today.
	unconditional := map[string]string{}

	for _, f := range fields {
		if merged[f] {
			continue
		}
		if why, ok := unconditional[f]; ok {
			t.Logf("%s is merged unconditionally: %s", f, why)
			continue
		}
		t.Errorf("Config has the field %s and newTestServerConfig never reads extra.%s: a test "+
			"that sets it gets the zero value with nothing reporting it", f, f)
	}
	known := map[string]bool{}
	for _, f := range fields {
		known[f] = true
	}
	var stale []string
	for f := range merged {
		if !known[f] {
			stale = append(stale, f)
		}
	}
	sort.Strings(stale)
	for _, f := range stale {
		t.Errorf("newTestServerConfig reads extra.%s, which Config no longer has", f)
	}
}

// configFieldNames reflects over the Config type this package defines.
func configFieldNames(t *testing.T) []string {
	t.Helper()
	typ := reflect.TypeOf(Config{})
	var out []string
	for i := range typ.NumField() {
		out = append(out, typ.Field(i).Name)
	}
	return out
}

// helperMergedFields parses newTestServerConfig and returns the Config fields it reads from
// `extra`.
//
// Parsed rather than grepped: the helper also mentions fields as `conf.X`, and a text search for
// "extra." would miss a merge written some other way -- but more importantly, a grep cannot tell
// a read from a comment that names the field.
func helperMergedFields(t *testing.T) map[string]bool {
	t.Helper()
	fset := token.NewFileSet()
	fd, err := parser.ParseFile(fset, "server_test.go", nil, 0)
	if err != nil {
		t.Fatalf("parsing server_test.go: %v", err)
	}
	out := map[string]bool{}
	found := false
	for _, d := range fd.Decls {
		fn, ok := d.(*ast.FuncDecl)
		if !ok || fn.Name.Name != "newTestServerConfig" || fn.Body == nil {
			continue
		}
		found = true
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			sel, ok := n.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			if id, ok := sel.X.(*ast.Ident); ok && id.Name == "extra" {
				out[sel.Sel.Name] = true
			}
			return true
		})
		break
	}
	if !found {
		t.Fatal("server_test.go no longer defines newTestServerConfig; this test reads that " +
			"helper's body")
	}
	return out
}
