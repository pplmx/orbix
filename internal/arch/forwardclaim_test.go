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

// TestArchitectureReviewNamesTheTestsThatUseForward holds this one sentence of section three to
// the code:
//
//	"`TestBatchMatchesSequential`、…、`TestDecodeStepContinuesLikeForward` 以 `Forward` 为 `want`；
//	 `TestPagedPrefillMatchesContiguous` 与 `TestMoEDecodeMatchesPrefill` **不调 `Forward`**"
//
// The claim is load-bearing. It is the argument for why the single-token path cannot be deleted:
// those tests assert the batched paths against it, so forward's only production caller being
// `orbix run` is not what keeps it alive. The sentence used to list all seven tests as using
// `Forward` as `want`, and measured 2026-12-03 two of the seven never call it at all -- the paged
// pair compares two prefill layouts with each other, and the MoE pair compares Prefill against
// DecodeStep. Neither is a weaker test; they are evidence of a different shape, and the sentence
// was describing the wrong shape.
//
// The check is about the call, not about the name: a test that calls Forward.SomeMethod or holds a
// variable named Forward does not count, and a call reached through a model value of any name does.
// That is why this parses the test bodies rather than grepping for the identifier.
func TestArchitectureReviewNamesTheTestsThatUseForward(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "docs", "architecture-review.md"))
	if err != nil {
		t.Fatalf("reading docs/architecture-review.md: %v", err)
	}

	uses, avoids := forwardClaim(t, string(raw))
	if len(uses) < 3 {
		t.Fatalf("read %d tests as asserting against Forward (%v), too few for the sentence this "+
			"test reads; either it was rewritten or the pattern stopped matching", len(uses), uses)
	}

	bodies := testBodies(t, filepath.Join(root, "internal", "llama"))

	for _, name := range uses {
		body, ok := bodies[name]
		if !ok {
			t.Errorf("docs/architecture-review.md says %s asserts against Forward, but "+
				"internal/llama declares no such test", name)
			continue
		}
		if !callsForward(body) {
			t.Errorf("%s never calls Forward, but docs/architecture-review.md lists it as one of "+
				"the tests that use it as `want`; the sentence is the argument for why the "+
				"single-token path stays, so it cannot overstate its own evidence", name)
		}
	}
	for _, name := range avoids {
		body, ok := bodies[name]
		if !ok {
			t.Errorf("docs/architecture-review.md says %s does not call Forward, but internal/llama "+
				"declares no such test", name)
			continue
		}
		if callsForward(body) {
			t.Errorf("%s calls Forward, but docs/architecture-review.md lists it among the tests "+
				"that do not; either the test grew a new comparison or the sentence is stale", name)
		}
	}
}

// forwardClaim reads the sentence's two lists of test names.
//
// The sentence reads "A、B、C 以 `Forward` 为 `want`；D 与 E **不调 `Forward`**；…", so the two lists
// sit on either side of the verb: the names before it assert against Forward, the names between it
// and the bolded phrase do not. Both halves of the claim are used as anchors, so a rewritten
// sentence reports "no longer states the claim" instead of passing with empty lists.
func forwardClaim(t *testing.T, doc string) (uses, avoids []string) {
	t.Helper()
	const verb = "以 `Forward` 为 `want`"
	const closes = "**不调 `Forward`**"
	at := strings.Index(doc, verb)
	if at < 0 {
		t.Fatalf("docs/architecture-review.md no longer says which tests use Forward as `want`; " +
			"restore the sentence or update this test")
	}
	// The list is behind the verb and may wrap over several lines, so the bullet is read from its
	// own opening. Cutting at the previous newline instead read only the bullet's last line, which
	// is how a wrapped rewrite reported "read 2 tests" -- the guard measuring its own pattern
	// rather than the sentence. The bullet is the unit because a preceding one names other tests.
	// The list is behind the verb and the bullet wraps, so the read walks back over continuation
	// lines -- those indented by two spaces -- to the bullet's own opening. Cutting at the last
	// newline alone read just the line holding the verb, which made a wrapped rewrite report
	// "2 tests": the guard was measuring its pattern rather than the sentence.
	start := strings.LastIndex(doc[:at], "\n")
	for start > 0 {
		prevNL := strings.LastIndex(doc[:start], "\n")
		if !strings.HasPrefix(doc[prevNL+1:start], "  ") {
			break
		}
		start = prevNL + 1
	}
	uses = testNames(doc[start:at])

	rest := doc[at+len(verb):]
	end := strings.Index(rest, closes)
	if end < 0 {
		t.Fatalf("docs/architecture-review.md no longer follows the Forward claim with the list " +
			"of tests that do NOT call it; this test reads the second list to check the other " +
			"direction, and without it the sentence could overstate its evidence")
	}
	avoids = testNames(rest[:end])
	// Two, not one: the sentence names the paged pair and the MoE pair, and a rewrite that drops
	// one of them still reads as a true statement while quietly narrowing the claim. Measured by
	// deleting `TestMoEDecodeMatchesPrefill` from the sentence, which the one-name version of this
	// check passed.
	if len(avoids) < 2 {
		t.Fatalf("the sentence between %q and %q names %d tests (%v); it states that two do not "+
			"call Forward, so a shorter list has dropped one", verb, closes, len(avoids), avoids)
	}
	return uses, avoids
}

// testNames returns every Go test name mentioned in s, in order.
func testNames(s string) []string {
	var out []string
	for _, m := range docTestName.FindAllStringSubmatch(s, -1) {
		out = append(out, m[1])
	}
	return out
}

// callsForward reports whether a test body calls a method named Forward.
//
// Resolution is by selector name only, which is deliberate: the tests build a model, sometimes
// copy it, and call Forward on whatever they hold, so the receiver's identifier says nothing about
// which method ran. What is not a call -- a field, a comment, a string -- cannot match a
// CallExpr's selector, which is why this is an AST walk rather than a regexp.
func callsForward(body *ast.FuncDecl) bool {
	found := false
	ast.Inspect(body, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok || found {
			return !found
		}
		if sel, ok := call.Fun.(*ast.SelectorExpr); ok && sel.Sel.Name == "Forward" {
			found = true
		}
		return !found
	})
	return found
}

// testBodies returns every test function declared in dir's _test.go files, keyed by name.
func testBodies(t *testing.T, dir string) map[string]*ast.FuncDecl {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("reading %s: %v", dir, err)
	}
	out := make(map[string]*ast.FuncDecl)
	fset := token.NewFileSet()
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, filepath.Join(dir, name), nil, 0)
		if err != nil {
			t.Fatalf("parsing %s: %v", name, err)
		}
		for _, decl := range f.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil || !strings.HasPrefix(fn.Name.Name, "Test") {
				continue
			}
			out[fn.Name.Name] = fn
		}
	}
	if len(out) < 100 {
		t.Fatalf("read %d test functions from %s, too few to be the real suite -- the directory "+
			"walk probably stopped early", len(out), dir)
	}
	return out
}

// docTestName matches one test name written in the document's prose.
var docTestName = regexp.MustCompile("`(Test[A-Za-z0-9_]+)`")
