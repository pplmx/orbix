package arch

import (
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// module is the import prefix every internal package shares.
const module = "github.com/pplmx/orbix/"

// layer assigns each internal package its position in the stack, lowest first.
//
// The order is the one docs/architecture.md draws: the container format at the bottom, then the
// numeric helpers, then the operators, then the pieces that understand a language or a model, then
// the scheduler, then HTTP, with the CLI on top. otel is lowest rather than highest because it
// depends on nothing -- it is a cross-cutting concern, not a layer, and putting it at the top would
// make every edge into it look like a violation.
var layer = map[string]int{
	"otel":        0,
	"gguf":        1,
	"f16":         2,
	"quant":       3,
	"kernel":      4,
	"jsongrammar": 5, // beside tokenize: both turn between text and the units a model emits
	"tokenize":    5,
	"chat":        6,
	"llama":       7,
	"engine":      8,
	"server":      9,
}

// allowed holds the exceptions, each with the reason it is not a layering mistake.
//
// An entry here is a claim that the edge is deliberate, and the message says why so the next
// reader does not have to reconstruct it. Nothing is in this map because it was inconvenient to
// fix.
var allowed = map[[2]string]string{}

// packageImports returns the internal packages a directory's non-test files import.
//
// Test files are excluded deliberately: a package's tests may reach for anything they need to
// build a fixture, and internal/gguftest exists for exactly that. The rule is about what ships.
//
// One package checks its own tests as well -- internal/server/imports_test.go refuses an import of
// internal/llama in any file including tests, because a test that reaches for the model package is
// how a production import creeps back. That is a stricter rule than this one and it applies to one
// package; this check covers the whole tree, production code only.
func packageImports(t *testing.T, dir string) map[string]bool {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("ReadDir(%s): %v", dir, err)
	}
	out := make(map[string]bool)
	any := false
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		any = true
		f, err := parser.ParseFile(token.NewFileSet(), filepath.Join(dir, name), nil, parser.ImportsOnly)
		if err != nil {
			t.Fatalf("ParseFile(%s): %v", name, err)
		}
		for _, spec := range f.Imports {
			p, err := strconv.Unquote(spec.Path.Value)
			if err != nil {
				t.Fatalf("%s: unquoting %s: %v", name, spec.Path.Value, err)
			}
			rest, ok := strings.CutPrefix(p, module)
			if !ok {
				continue // standard library or an external dependency
			}
			if inner, ok := strings.CutPrefix(rest, "internal/"); ok {
				// A package path has no slashes past internal/<name> today. Keeping the first
				// segment means a future subpackage is attributed to its parent rather than
				// silently skipped.
				name, _, _ := strings.Cut(inner, "/")
				out[name] = true
			}
			if rest == "cmd/orbix" {
				// The CLI is above everything and imports freely; a package importing it back
				// would be a cycle the compiler already refuses. Recorded so the check below
				// does not report it as unknown.
				out["cmd/orbix"] = true
			}
		}
	}
	if !any {
		// An empty package would pass this test vacuously, which is how an architecture guard
		// silently stops guarding: a wrong directory looks exactly like a clean result.
		t.Fatalf("%s has no non-test Go files, so this check read nothing", dir)
	}
	return out
}

// violates reports whether an edge from importer to dep breaks the rule: dependencies may only
// point down, so an edge to the same layer counts as a violation alongside a reverse one.
//
// It is a function so the rule can be tested against edges the tree does not contain. The same
// layer is the case that needs that: no such edge exists today, so the loop below can never reach
// it, and a mutation of `>=` to `>` left the whole suite green until this was split out.
func violates(importer, dep string) (why string, bad bool) {
	rank, depRank := layer[importer], layer[dep]
	if depRank < rank {
		return "", false
	}
	if reason, ok := allowed[[2]string{importer, dep}]; ok {
		return reason, false
	}
	return "", true
}

// TestInternalPackagesOnlyImportDownward is the rule AGENTS.md states in prose.
//
// It has been violated once already: internal/server imported internal/llama in four files to name
// a sampler, a bias entry and a log-probability alternative. That edge put a KV-cache package on
// the HTTP layer's import path and was found by reading, not by a gate. This is the gate.
func TestInternalPackagesOnlyImportDownward(t *testing.T) {
	root, err := os.Getwd()
	if err != nil {
		t.Fatalf("Getwd: %v", err)
	}
	internal := filepath.Join(root, "..")
	packages := 0
	for name, rank := range layer {
		dir := filepath.Join(internal, name)
		if _, err := os.Stat(dir); err != nil {
			t.Fatalf("layer names a package with no directory: %s", name)
		}
		packages++
		for dep := range packageImports(t, dir) {
			depRank, known := layer[dep]
			if !known {
				t.Errorf("%s imports %s, which is not in the layer table; add it with its rank "+
					"or the rule does not cover it", name, dep)
				continue
			}
			why, bad := violates(name, dep)
			if !bad {
				if why != "" {
					t.Logf("%s -> %s allowed: %s", name, dep, why)
				}
				continue
			}
			t.Errorf("%s (layer %d) imports %s (layer %d): dependencies may only point down. "+
				"If this edge is deliberate, add it to the allowed map with the reason.",
				name, rank, dep, depRank)
		}
	}
	if packages < 10 {
		t.Fatalf("only %d packages were checked, so this is probably looking at the wrong tree",
			packages)
	}
}

// TestViolatesRejectsTheSameLayer pins the rule against the edges the tree does not contain.
//
// Two of these cases are real edges -- gguf -> f16 is downward and server -> engine is too -- so
// the table would notice if the comparison were reversed. The same-layer rows are the reason it
// exists: `depRank >= rank` is what AGENTS.md promises, and nothing in the tree distinguishes it
// from `>`. Measured 2026-12-02 by mutating the operator: the whole suite stayed green.
func TestViolatesRejectsTheSameLayer(t *testing.T) {
	tests := []struct {
		name     string
		importer string
		dep      string
		want     bool
	}{
		{"downward", "server", "engine", false},
		{"downward across the table", "gguf", "otel", false},
		{"same layer", "kernel", "kernel", true},
		{"reverse", "gguf", "llama", true},
	}
	for _, tc := range tests {
		_, bad := violates(tc.importer, tc.dep)
		if bad != tc.want {
			t.Errorf("%s: violates(%q, %q) = %v, want %v", tc.name, tc.importer, tc.dep, bad, tc.want)
		}
	}
}

// TestTheGuardSeesRealImports checks the guard itself against a package known to import others.
//
// A parser that returned nothing would pass the test above for every package. This asserts one
// package's known edges are seen, so "no violations" means something.
func TestTheGuardSeesRealImports(t *testing.T) {
	root, err := os.Getwd()
	if err != nil {
		t.Fatalf("Getwd: %v", err)
	}
	engine := filepath.Join(root, "..", "engine")
	got := packageImports(t, engine)
	for _, want := range []string{"llama", "chat", "gguf"} {
		if !got[want] {
			t.Errorf("internal/engine imports internal/%s but the guard did not see it; "+
				"the checker is broken, not the code", want)
		}
	}
	// And one it must not have: the server is above the engine.
	if got["server"] {
		t.Error("internal/engine reported an import of internal/server, which it does not have")
	}
}

// TestArchitectureDocAgreesWithTheLayerTable keeps the two copies of the order from drifting.
//
// docs/architecture.md lists the packages in the order a reader should meet them, with the
// comment that the concepts "arrive in the order a request travels through them". That is a
// dependency order, so it has to agree with the table above: a package listed before something it
// imports sends a reader into code they have not met yet.
//
// It disagreed once. The document had engine at 6 and chat at 7, while internal/engine imports
// internal/chat -- so a reader following the list reached the scheduler before the renderer it
// calls. Nothing noticed, because the list was prose.
//
// Only the relative order is checked, not the rank numbers: the document puts f16 and quant on one
// row because a reader meets them together, and a check that demanded a distinct rank per package
// would reject a table that is correct.
func TestArchitectureDocAgreesWithTheLayerTable(t *testing.T) {
	root, err := os.Getwd()
	if err != nil {
		t.Fatalf("Getwd: %v", err)
	}
	doc, err := os.ReadFile(filepath.Join(root, "..", "..", "docs", "architecture.md"))
	if err != nil {
		t.Fatalf("reading architecture.md: %v", err)
	}

	// docPos is each package's row number, the smallest for a package named on two rows.
	docPos := make(map[string]int)
	for line := range strings.SplitSeq(string(doc), "\n") {
		fields := strings.Split(line, "|")
		if len(fields) < 3 {
			continue
		}
		rank, err := strconv.Atoi(strings.TrimSpace(fields[1]))
		if err != nil {
			continue // the header or the divider
		}
		for _, m := range internalLink.FindAllStringSubmatch(fields[2], -1) {
			name := m[1]
			if prev, seen := docPos[name]; seen && prev <= rank {
				continue
			}
			docPos[name] = rank
		}
	}
	if len(docPos) < 9 {
		t.Fatalf("read %d packages from the document's table, too few to be the real one -- "+
			"the parser probably stopped matching", len(docPos))
	}

	// The loop below only visits packages the table names, so a package missing from the table
	// is checked for nothing -- the same one-way gap the size table had. The document covers
	// that case explicitly ("Two layers are off that path ..."), so the rule is: every package in
	// the layer table is either in the table or named in that paragraph. Adding a package to
	// `layer` without saying where it sits in the reading order now fails here.
	offPath := ""
	if i := strings.Index(string(doc), "off that path"); i >= 0 {
		start := strings.LastIndex(string(doc)[:i], "\n\n")
		if start < 0 {
			start = 0
		}
		end := strings.Index(string(doc)[i:], "\n\n")
		if end < 0 {
			end = len(doc) - i
		}
		offPath = string(doc)[start : i+end]
	}
	for pkg := range layer {
		if _, inTable := docPos[pkg]; inTable {
			continue
		}
		if offPath != "" && strings.Contains(offPath, "`internal/"+pkg+"`") {
			continue
		}
		t.Errorf("the layer table has %q, but docs/architecture.md neither lists it in the "+
			"reading order nor explains why it is off that path", pkg)
	}

	// Every pair the document orders must be ordered the same way by the layer table, unless the
	// document puts them on the same row.
	for up, upPos := range docPos {
		for down, downPos := range docPos {
			if upPos >= downPos {
				continue // only the document's own ordering
			}
			upLayer, ok1 := layer[up]
			downLayer, ok2 := layer[down]
			if !ok1 || !ok2 {
				t.Errorf("the document lists internal/%s and internal/%s, and the layer table is "+
					"missing one of them", up, down)
				continue
			}
			if upLayer > downLayer {
				t.Errorf("the document lists internal/%s (#%d) before internal/%s (#%d), but the "+
					"layer table has them the other way round", up, upPos, down, downPos)
			}
			// And the import direction: the later package may import the earlier one, never the
			// reverse, or a reader following the list meets the caller before the callee.
			if imports(t, root, up, down) {
				t.Errorf("the document lists internal/%s (#%d) before internal/%s (#%d), but "+
					"internal/%s imports internal/%s -- a reader meets the caller first",
					up, upPos, down, downPos, up, down)
			}
		}
	}
}

// internalLink matches an internal package link in a Markdown table cell.
var internalLink = regexp.MustCompile(`internal/([a-z0-9]+)/doc\.go`)

// imports reports whether package up imports package down, reading production files only.
func imports(t *testing.T, root, up, down string) bool {
	t.Helper()
	dir := filepath.Join(root, "..", up)
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("ReadDir(%s): %v", dir, err)
	}
	want := module + "internal/" + down
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(token.NewFileSet(), filepath.Join(dir, name), nil, parser.ImportsOnly)
		if err != nil {
			t.Fatalf("ParseFile(%s): %v", name, err)
		}
		for _, spec := range f.Imports {
			p, err := strconv.Unquote(spec.Path.Value)
			if err != nil {
				continue
			}
			if p == want {
				return true
			}
		}
	}
	return false
}

// TestArchitectureDocAbsencesAreStillAbsent checks the two components the diagram says are
// deliberately not there.
//
// docs/architecture.md opens with a diagram and then names what is *not* drawn: no Backend
// abstraction, no KVCacheManager interface and no radix tree. Those are the kind of claim that
// rots silently in the other direction -- adding a `Backend` interface is an ordinary-looking
// refactor, and the document would go on asserting its absence. Nothing read either sentence.
//
// The check is on the absence itself rather than on the prose, because the prose explains why and
// could be reworded; what must stay true is that these types do not exist in the tree.
func TestArchitectureDocAbsencesAreStillAbsent(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "docs", "architecture.md"))
	if err != nil {
		t.Fatalf("reading architecture.md: %v", err)
	}
	doc := string(raw)

	for _, c := range []struct {
		phrase string
		decl   *regexp.Regexp
		what   string
	}{
		{
			phrase: "No `Backend` abstraction",
			decl:   regexp.MustCompile(`(?m)^type\s+Backend\b`),
			what:   "a Backend type",
		},
		{
			phrase: "No `KVCacheManager` interface",
			decl:   regexp.MustCompile(`(?m)^type\s+KVCacheManager\b`),
			what:   "a KVCacheManager type",
		},
	} {
		if !strings.Contains(doc, c.phrase) {
			t.Errorf("docs/architecture.md no longer states %q; if the component was added, "+
				"the paragraph has to go with it", c.phrase)
		}
		if path, found := findTypeDecl(t, root, c.decl); found {
			t.Errorf("docs/architecture.md says %q and %s is declared in %s: the paragraph "+
				"explains why it is absent, so adding it has to update the paragraph",
				c.phrase, c.what, path)
		}
	}

	// And the radix tree, which would be a type whose name says so. Not an exact match: the
	// absence claim is about the structure, and a type named RadixNode would falsify it too.
	if path, found := findTypeDecl(t, root, radixTreeDecl); found {
		t.Errorf("docs/architecture.md says matching is whole-block so a radix tree buys "+
			"nothing, and %s declares one", path)
	}
}

// findTypeDecl reports the file where a declaration matching re appears, scanning the engine's
// packages (not tests: a test type is not part of the API the paragraph is about).
func findTypeDecl(t *testing.T, root string, re *regexp.Regexp) (string, bool) {
	t.Helper()
	var files []string
	for _, pat := range []string{
		filepath.Join(root, "internal", "*", "*.go"),
		filepath.Join(root, "cmd", "*", "*.go"),
	} {
		got, err := filepath.Glob(pat)
		if err != nil {
			t.Fatalf("globbing %s: %v", pat, err)
		}
		files = append(files, got...)
	}
	if len(files) < 20 {
		t.Fatalf("found only %d Go files, too few to be scanning the tree", len(files))
	}
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		raw, err := os.ReadFile(filepath.Clean(f))
		if err != nil {
			t.Fatalf("reading %s: %v", f, err)
		}
		if re.Match(raw) {
			rel, _ := filepath.Rel(root, f)
			return rel, true
		}
	}
	return "", false
}

var radixTreeDecl = regexp.MustCompile(`(?m)^type\s+\w*Radix\w*\b`)

// TestEveryInternalPackageIsInTheLayerTable closes the gap the rule above assumes is already shut.
//
// AGENTS.md says the guard "遍历每个 internal 包" and that a new package outside the table is reported
// as "not in the layer table" rather than silently skipped. Neither was true: the loop in
// TestInternalPackagesOnlyImportDownward ranges over the layer map's own keys, so a directory the
// table does not name is never visited -- and a package that is never visited cannot be reported as
// unlisted. Measured 2026-12-05 by adding internal/tmpprobe with `import _ ".../internal/llama"`,
// an upward edge by any reading: the guard stayed green.
//
// That is the failure AGENTS.md names explicitly, and it matters more than a normal gap because the
// table is also the thing that says a package exists at all. A package with no rank is outside every
// rule in this file, silently.
func TestEveryInternalPackageIsInTheLayerTable(t *testing.T) {
	root := repoRoot(t)
	internal := filepath.Join(root, "internal")

	entries, err := os.ReadDir(internal)
	if err != nil {
		t.Fatalf("reading internal/: %v", err)
	}
	seen := 0
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		name := e.Name()
		// Two kinds of directory are outside the rule, and both have to be named rather than
		// inferred, or the rule quietly stops covering real packages again.
		//
		//   - A directory with no non-test .go file at all: internal/arch is one. It holds the
		//     guards themselves, and "Package arch holds no code" is its own doc.go's first line.
		//   - A package only tests import: internal/gguftest exists to build fixtures, and
		//     nothing outside a _test.go file reaches it. Its own downward edges are still worth
		//     knowing, but giving it a rank would put a test fixture in the production stack and
		//     force docs/architecture.md to draw it there.
		if !hasNonTestGoFile(t, filepath.Join(internal, name)) {
			continue
		}
		if testOnlyPackages[name] {
			// The exemption is a claim that nothing outside a test imports this package. If that
			// stops being true the package is production code and needs a rank, so the claim is
			// checked rather than trusted -- otherwise this list would quietly excuse a package
			// the moment it gained a real importer.
			if importer := productionImporterOf(t, internal, name); importer != "" {
				t.Errorf("internal/%s is exempt as a test-only package, but internal/%s imports "+
					"it outside a test file; give it a rank and remove the exemption", name, importer)
			}
			continue
		}
		seen++
		if _, ok := layer[name]; !ok {
			t.Errorf("internal/%s is a package and is not in the layer table; add it with its "+
				"rank, or the downward-import rule does not cover it at all", name)
		}
	}
	if seen < 10 {
		t.Fatalf("found %d packages under internal/, too few to be the real tree", seen)
	}
}

// testOnlyPackages names the packages that are not part of the production stack, with the reason
// each is exempt. A package belongs here only when nothing outside a _test.go file imports it;
// the check below is what keeps this list honest about the second kind, since a package that gains
// a production importer would still be skipped here.
var testOnlyPackages = map[string]bool{
	"gguftest": true, // builds synthetic checkpoints for tests; no production importer
}

// productionImporterOf returns the name of a package under internal/ that imports target from a
// non-test file, or "" when none does.
func productionImporterOf(t *testing.T, internal, target string) string {
	t.Helper()
	entries, err := os.ReadDir(internal)
	if err != nil {
		t.Fatalf("reading %s: %v", internal, err)
	}
	// packageImports returns bare package names, not full import paths.
	want := target
	for _, e := range entries {
		if !e.IsDir() || e.Name() == target {
			continue
		}
		if packageImports(t, filepath.Join(internal, e.Name()))[want] {
			return e.Name()
		}
	}
	return ""
}

// hasNonTestGoFile reports whether dir holds a .go file that is not a test and that declares
// something.
//
// The declaration check is what separates a package from a directory that only explains itself:
// internal/arch is fourteen lines of doc.go and 60 test files, and "Package arch holds no code" is
// how its own doc.go opens. Counting any non-test file would put it in the rule's scope and demand
// a rank for a package that has nothing to rank.
func hasNonTestGoFile(t *testing.T, dir string) bool {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("reading %s: %v", dir, err)
	}
	decl := regexp.MustCompile(`(?m)^(func|type|var|const) `)
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatalf("reading %s: %v", name, err)
		}
		if decl.Match(raw) {
			return true
		}
	}
	return false
}
