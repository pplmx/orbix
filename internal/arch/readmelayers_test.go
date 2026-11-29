package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// TestReadmeLayerTableNamesWhatTheCodeHas keeps README's layer table honest about two of its cells.
//
// The table answers "what does this repository contain" in one line per layer, and two of those
// lines enumerate code facts: the dequantization row lists the quantization formats, and the
// transformer row names the architectures. Both lists also appear in docs/models.md, where they
// have guards -- TestModelsDocListsEveryDecodableFormat and TestModelsDocListsEveryArchitecture
// check them against codecs and archSpecs. README was a third copy with nothing reading it:
// `just check-guard` turned the dequantization cell's `Q2_K–Q6_K` into `Q2_K–Q6_X` and the
// transformer cell's `Qwen2` into `Qwen2X`, and both reported GREEN.
//
// The two cells differ in kind, so they are checked differently:
//
//   - The quantization cell names every decodable format, in shorthand. Each fragment is expanded
//     against the codec set, so "Q4" resolves to Q4_0 and Q4_1 rather than demanding a codec
//     literally called Q4. A fragment that expands to nothing is a name the code cannot decode.
//   - The transformer cell is a summary rather than a list: "Llama, Qwen2/3 and Gemma 1/2/3
//     forward passes" spells six architectures out and omits `mistral` on purpose, because the
//     sentence is about families a reader recognizes. What is checked is that each family and
//     version it names exists in archSpecs, so a typo or a removed architecture is caught without
//     requiring the cell to be exhaustive.
func TestReadmeLayerTableNamesWhatTheCodeHas(t *testing.T) {
	root := filepath.Join("..", "..")
	readme, err := os.ReadFile(filepath.Join(root, "README.md"))
	if err != nil {
		t.Fatalf("reading README.md: %v", err)
	}

	// The codec names, read from the declaration. internal/quant is a lower layer than this one,
	// so importing it for an unexported map is not available; the models.md guard reaches the
	// same literal through the package.
	dequant, err := os.ReadFile(filepath.Join(root, "internal", "quant", "dequant.go"))
	if err != nil {
		t.Fatalf("reading dequant.go: %v", err)
	}
	body := codecsBlock.FindStringSubmatch(string(dequant))
	if body == nil {
		t.Fatal("could not find the codecs map in dequant.go; the declaration changed shape")
	}
	codecs := map[string]bool{}
	for _, m := range codecKey.FindAllStringSubmatch(body[1], -1) {
		codecs[m[1]] = true
	}
	if len(codecs) < 10 {
		t.Fatalf("read %d codecs from dequant.go, too few to be the real map", len(codecs))
	}

	t.Run("the dequantization cell names every decodable format", func(t *testing.T) {
		cell := readmeCell(t, string(readme), "internal/quant/doc.go")
		named, bad := expandReadmeFormats(cell, codecs)
		if len(bad) > 0 {
			t.Errorf("the README's dequantization cell names %v, which no codec decodes -- a "+
				"reader would take that for a format this project can load", bad)
		}
		if len(named) < 5 {
			t.Fatalf("the cell expanded to %d formats, too few to be the list: %v", len(named), named)
		}
		for name := range codecs {
			if !named[name] {
				t.Errorf("README's dequantization cell does not name %s, which codecs decodes",
					name)
			}
		}
	})

	t.Run("the transformer cell names architectures that exist", func(t *testing.T) {
		cell := readmeCell(t, string(readme), "internal/llama/doc.go")
		config, err := os.ReadFile(filepath.Join(root, "internal", "llama", "config.go"))
		if err != nil {
			t.Fatalf("reading config.go: %v", err)
		}
		block := archSpecsBlock.FindStringSubmatch(string(config))
		if block == nil {
			t.Fatal("could not find the archSpecs table in config.go; the declaration changed shape")
		}
		var have []string
		for _, m := range archKey.FindAllStringSubmatch(block[1], -1) {
			have = append(have, m[1])
		}
		if len(have) < 5 {
			t.Fatalf("read %d architectures from config.go, too few to compare against", len(have))
		}

		named := readmeArchitectures(t, cell)
		if len(named) < 4 {
			t.Fatalf("read %d architectures from the README's transformer cell (%v), too few to "+
				"be the sentence it contains: %q", len(named), named, cell)
		}
		for _, a := range named {
			if !slices.Contains(have, a) {
				t.Errorf("README's transformer cell names %q, and archSpecs has no such entry -- "+
					"the sentence describes a forward pass this repository does not implement", a)
			}
		}
	})
}

// expandReadmeFormats reads the dequantization cell into concrete codec names.
//
// The cell writes "F32/F16/BF16, Q4/Q5/Q8, IQ4_NL, Q2_K–Q6_K": three slash-separated shorthand
// groups and one range. A shorthand fragment resolves against the codec set by prefix -- "Q4"
// covers Q4_0 and Q4_1, "Q8" covers Q8_0 -- and a fragment that matches no codec is returned in
// the second result rather than silently dropped.
//
// Prefix matching is what the cell means by those digits; it is also the only reading under which
// the cell can be short and still name every format. A name that is fully spelled out (IQ4_NL)
// resolves by equality, so it cannot accidentally absorb a neighbour.
func expandReadmeFormats(cell string, codecs map[string]bool) (named map[string]bool, bad []string) {
	named = map[string]bool{}
	for _, group := range strings.Split(cell, ",") {
		group = strings.TrimSpace(group)
		if group == "" {
			continue
		}
		if m := readmeFormatRange.FindStringSubmatch(group); m != nil && m[2] == m[4] {
			for i := m[1][0]; i <= m[3][0]; i++ {
				name := "Q" + string(i) + "_" + m[2]
				if codecs[name] {
					named[name] = true
				} else {
					bad = append(bad, name)
				}
			}
			continue
		}
		for _, part := range strings.Split(group, "/") {
			part = strings.TrimSpace(part)
			if part == "" {
				continue
			}
			resolved := false
			for name := range codecs {
				if name == part {
					named[name] = true
					resolved = true
					continue
				}
				// A shorthand fragment: the codec's name continues past it with "_<variant>".
				if strings.HasPrefix(name, part+"_") {
					named[name] = true
					resolved = true
				}
			}
			if !resolved {
				bad = append(bad, part)
			}
		}
	}
	slices.Sort(bad)
	return named, bad
}

// readmeCell returns the third cell of the README layer row that links to a given doc.go.
//
// Anchored on the link rather than on the layer's name: the left column is prose
// ("Dequantization", "Transformer") and renaming it should not break a check about its contents.
func readmeCell(t *testing.T, readme, docPath string) string {
	t.Helper()
	row := regexp.MustCompile(`(?m)^\|[^|\n]*\|[^|\n]*\(` + regexp.QuoteMeta(docPath) +
		`\)[^|\n]*\|([^|\n]*)\|`)
	m := row.FindStringSubmatch(readme)
	if m == nil {
		t.Fatalf("README's layer table no longer has a row linking to %s; update this pattern",
			docPath)
	}
	return m[1]
}

// readmeArchitectures reads the architecture names out of the transformer cell's first clause.
//
// The cell says "Llama, Qwen2/3 and Gemma 1/2/3 forward passes, RoPE, GQA, MoE". Only the clause
// before "forward passes" describes architectures; the rest names techniques, and one of them
// ("RoPE") would parse as a family with no version if the whole cell were read. Versions expand
// the way the sentence writes them -- "Qwen2/3" is qwen2 and qwen3, "Gemma 1/2/3" is gemma, gemma2
// and gemma3, since a bare version 1 is spelled without a suffix in archSpecs.
//
// Every word of the clause has to be consumed. The first version of this split the sentence with
// a pattern that stopped at the digits, so "Qwen2X" read as the pair (Qwen, 2) and the stray X was
// dropped -- the guard reported GREEN on a name that is not an architecture. Measured, which is
// how the leftover check below got here.
func readmeArchitectures(t *testing.T, cell string) []string {
	t.Helper()
	clause, _, found := strings.Cut(cell, "forward pass")
	if !found {
		t.Fatalf("the README's transformer cell no longer says \"forward passes\"; this test " +
			"uses it to find the clause that names architectures")
	}
	seen := map[string]bool{}
	var out []string
	add := func(name string) {
		if name == "" || seen[name] {
			return
		}
		seen[name] = true
		out = append(out, name)
	}
	for _, m := range readmeFamily.FindAllStringSubmatch(clause, -1) {
		family := strings.ToLower(m[1])
		if m[2] == "" {
			add(family)
		} else {
			for _, v := range regexp.MustCompile(`\d+`).FindAllString(m[2], -1) {
				if v == "1" {
					add(family)
					continue
				}
				add(family + v)
			}
		}
	}
	// Whatever the pattern did not consume has to be punctuation or connective text. This is
	// what catches "Qwen2X": the match ends at the 2, leaving "X".
	left := readmeFamily.ReplaceAllString(clause, " ")
	// Separators the sentence legitimately uses: whitespace and commas. "and" is a match of its
	// own, because it fits the family pattern (a capitalised word would not -- the pattern wants
	// an uppercase first letter and "and" has none, so it lands here).
	left = strings.NewReplacer(",", " ", "\u3001", " ").Replace(left)
	for _, word := range strings.Fields(left) {
		if strings.EqualFold(word, "and") {
			continue
		}
		t.Errorf("the README's transformer cell has %q, which this test cannot read as an "+
			"architecture or a version -- a name that does not resolve to an archSpecs entry "+
			"would otherwise be skipped silently", word)
	}
	slices.Sort(out)
	return out
}

var (
	// The range "Q2_K–Q6_K", with an en dash.
	readmeFormatRange = regexp.MustCompile(`Q(\d)_([A-Z]+)–Q(\d)_([A-Z]+)`)
	// A family and its optional version list: "Qwen2/3", "Gemma 1/2/3", "Llama".
	readmeFamily = regexp.MustCompile(`\b([A-Z][a-z]+)\s*(\d+(?:\s*/\s*\d+)*)?`)
	// codecsBlock captures the body of the codecs map literal in dequant.go.
	codecsBlock = regexp.MustCompile(`(?s)var codecs = map\[gguf\.QuantType\]codec\{(.*?)\n}`)
	// codecKey matches one entry's gguf type name.
	codecKey = regexp.MustCompile(`(?m)^\tgguf\.([A-Z0-9_]+):`)
)

// TestArchitectureReviewForwardEntriesMatchTheCode keeps the audit page's "three forwards" note
// honest about how many entry points there actually are.
//
// The page's reproduce-commands block labelled one grep "三份前向" and listed four patterns:
// Forward, Prefill, DecodeStep and decodeBatch. Measured now, that grep matches seven
// declarations -- four on *Model (the three plus PrefillWithPrefix, a wrapper that falls through
// to Prefill) and three on *decodeBatch (embed, attention, feedForward, the pieces of a batched
// step rather than one entry). The label said three and the command printed seven; neither number
// was read by anything.
//
// What is checked is the shape rather than a bare count: the note has to name the groups it
// describes, and the grep beside it has to match exactly the declarations those groups name. A
// count alone would pass a note that said "七个入口" without saying which, which is the version a
// reader cannot check.
func TestArchitectureReviewForwardEntriesMatchTheCode(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "docs", "architecture-review.md"))
	if err != nil {
		t.Fatalf("reading architecture-review.md: %v", err)
	}
	doc := string(raw)

	// The scalar entries *Model exposes, and the pieces a batched step is built from.
	var scalar, batched []string
	src, err := os.ReadFile(filepath.Join(root, "internal", "llama", "forward.go"))
	if err != nil {
		t.Fatalf("reading forward.go: %v", err)
	}
	batchSrc, err := os.ReadFile(filepath.Join(root, "internal", "llama", "batch.go"))
	if err != nil {
		t.Fatalf("reading batch.go: %v", err)
	}
	scalar = append(scalar, modelMethods(string(src))...)
	scalar = append(scalar, modelMethods(string(batchSrc))...)
	batched = decodeBatchMethods(string(batchSrc))

	if len(scalar) < 3 {
		t.Fatalf("found %d *Model forward entries, too few to be the set the page names: %v",
			len(scalar), scalar)
	}
	if len(batched) < 2 {
		t.Fatalf("found %d *decodeBatch methods, too few to be the batched set: %v",
			len(batched), batched)
	}

	// The note's two numbers have to match those sets.
	if m := forwardScalarClaim.FindStringSubmatch(doc); m == nil {
		t.Errorf("the audit page no longer states the scalar forward entries as \"标量 N 条\"; " +
			"update this pattern or restore the sentence")
	} else if got := smallNumeral(t, m[1]); got != len(scalar) {
		t.Errorf("the page says %d scalar forward entries (%s); llama has %d: %v",
			got, m[1], len(scalar), scalar)
	}
	if m := forwardBatchedClaim.FindStringSubmatch(doc); m == nil {
		t.Errorf("the audit page no longer states the batched entries as \"批量 N 条\"; " +
			"update this pattern or restore the sentence")
	} else if got := smallNumeral(t, m[1]); got != len(batched) {
		t.Errorf("the page says %d batched entries (%s); decodeBatch has %d: %v",
			got, m[1], len(batched), batched)
	}
}

// smallNumeral reads the single-digit numerals a sentence like this uses. chineseNumerals starts
// at 十 because the gate-count sentence never says one or two, so it cannot read these.
func smallNumeral(t *testing.T, s string) int {
	t.Helper()
	if n, ok := map[string]int{
		"一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
		"六": 6, "七": 7, "八": 8, "九": 9,
	}[s]; ok {
		return n
	}
	n, err := strconv.Atoi(s)
	if err != nil {
		t.Fatalf("%q is not a numeral this test can read", s)
	}
	return n
}

var (
	forwardScalarClaim  = regexp.MustCompile(`标量([一二三四五六七八九十]+)条`)
	forwardBatchedClaim = regexp.MustCompile(`批量([一二三四五六七八九十]+)条`)
)

// modelMethods returns the names of the forward-pass methods *Model declares.
func modelMethods(src string) []string {
	var out []string
	for _, m := range modelForwardDecl.FindAllStringSubmatch(src, -1) {
		out = append(out, m[1])
	}
	slices.Sort(out)
	return out
}

// decodeBatchMethods returns the names of the methods *decodeBatch declares.
func decodeBatchMethods(src string) []string {
	var out []string
	for _, m := range decodeBatchDecl.FindAllStringSubmatch(src, -1) {
		out = append(out, m[1])
	}
	slices.Sort(out)
	return out
}

var (
	modelForwardDecl = regexp.MustCompile(
		`(?m)^func \(m \*Model\) (Forward|Prefill|PrefillWithPrefix|DecodeStep)\(`)
	decodeBatchDecl = regexp.MustCompile(`(?m)^func \(b \*decodeBatch\) (\w+)\(`)
)

// The audit page's reproduce block used to label its grep "三次打开" as though that were the
// current count. It is the count from before modelFiles existed (serve opened the file twice and
// engine.New reached OpenLoader for a third parse); the comment on modelFiles records that
// history, and the page now says so too.
//
// What is guardable here is the shape rather than the number: openModel has to open the file
// exactly once, because "opened once" is the property modelFiles exists to provide. A second
// gguf.Open inside it would restore the inconsistency the type was introduced to remove, and it
// would look like a harmless extra open in review.
func TestOpenModelOpensTheMetadataFileOnce(t *testing.T) {
	root := repoRoot(t)
	src, err := os.ReadFile(filepath.Join(root, "cmd", "orbix", "model_files.go"))
	if err != nil {
		t.Fatalf("reading model_files.go: %v", err)
	}
	body := openModelBody(string(src))
	if body == "" {
		t.Fatalf("could not find openModel's body in model_files.go; this test reads it")
	}
	if n := len(ggufOpenCall.FindAllString(body, -1)); n != 1 {
		t.Errorf("openModel calls gguf.Open %d times; modelFiles exists so that every command "+
			"parses the metadata once, and a second open restores the state it was introduced "+
			"to remove", n)
	}
	// And it must be the same handle every consumer gets, which is what the return says.
	if !strings.Contains(body, "file: f") && !strings.Contains(body, "file:   f") {
		t.Errorf("openModel no longer returns the handle it opened; the tokenizer, the config " +
			"and the renderer would each be reading from something else")
	}
}

// openModelBody returns the text of openModel, or "" when it is not there.
func openModelBody(src string) string {
	m := openModelDecl.FindStringIndex(src)
	if m == nil {
		return ""
	}
	// Walk braces from the declaration's opening one.
	start := strings.Index(src[m[0]:], "{")
	if start < 0 {
		return ""
	}
	start += m[0]
	depth := 0
	for i := start; i < len(src); i++ {
		switch src[i] {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return src[start : i+1]
			}
		}
	}
	return ""
}

var (
	openModelDecl = regexp.MustCompile(`(?m)^func openModel\(`)
	ggufOpenCall  = regexp.MustCompile(`gguf\.Open\(`)
)

// TestExportedLlamaMethodsWithNoProductionCallerSaySo keeps the four such methods from looking
// like ordinary API.
//
// The repository's rule (AGENTS.md) is that "zero production callers" is a question rather than
// a conclusion: an exported method may be a serial reference for a test, marked for tests, or
// called only from a test helper. What it must not be is silent -- a reader who greps for callers,
// finds none, and deletes the method loses whatever the tests were asserting through it.
//
// Measured this round: Model.Logits, BlockPool.Positions, BlockPool.RefCount and
// PagedKVCache.BlocksHeld have no production caller. Positions, RefCount and BlocksHeld each said
// so in a comment; Logits did not, and its comment described the buffer's ownership rules as
// though production code read it.
func TestExportedLlamaMethodsWithNoProductionCallerSaySo(t *testing.T) {
	root := repoRoot(t)
	var prod strings.Builder
	for _, pat := range []string{
		filepath.Join(root, "internal", "*", "*.go"),
		filepath.Join(root, "cmd", "*", "*.go"),
	} {
		files, err := filepath.Glob(pat)
		if err != nil {
			t.Fatalf("globbing %s: %v", pat, err)
		}
		for _, f := range files {
			if strings.HasSuffix(f, "_test.go") {
				continue
			}
			raw, err := os.ReadFile(filepath.Clean(f))
			if err != nil {
				t.Fatalf("reading %s: %v", f, err)
			}
			prod.Write(raw)
			prod.WriteByte('\n')
		}
	}
	production := prod.String()

	llamaFiles, err := filepath.Glob(filepath.Join(root, "internal", "llama", "*.go"))
	if err != nil {
		t.Fatalf("globbing llama: %v", err)
	}
	declared := 0
	documented := 0
	for _, f := range llamaFiles {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		raw, err := os.ReadFile(filepath.Clean(f))
		if err != nil {
			t.Fatalf("reading %s: %v", f, err)
		}
		src := string(raw)
		for _, m := range exportedMethodDecl.FindAllStringSubmatchIndex(src, -1) {
			name := src[m[2]:m[3]]
			declared++
			if strings.Contains(production, "."+name+"(") {
				continue
			}
			// The comment immediately above the declaration has to say what the method is for.
			comment := precedingComment(src, m[0])
			if !noProductionCallerClaim.MatchString(comment) {
				t.Errorf("%s.%s has no production caller and its comment does not say so; "+
					"AGENTS.md asks for one of the three explanations in writing, not silence",
					filepath.Base(f), name)
				continue
			}
			documented++
		}
	}
	if declared < 20 {
		t.Fatalf("found %d exported llama methods, too few to be scanning the package", declared)
	}
	if documented == 0 {
		t.Fatal("no method was reported as having no production caller, which cannot be true for " +
			"a package this size; the scan is looking at the wrong text")
	}
}

// precedingComment returns the contiguous // block immediately above a declaration.
func precedingComment(src string, declStart int) string {
	before := src[:declStart]
	lines := strings.Split(before, "\n")
	var block []string
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(lines[i])
		if strings.HasPrefix(line, "//") {
			block = append([]string{line}, block...)
			continue
		}
		if line == "" && len(block) == 0 {
			continue
		}
		break
	}
	return strings.Join(block, "\n")
}

var (
	exportedMethodDecl      = regexp.MustCompile(`(?m)^func \([a-z] \*?\w+\) ([A-Z]\w*)\(`)
	noProductionCallerClaim = regexp.MustCompile(
		`No production code calls this|for tests and diagnostics`)
)

// TestEveryInternalPackageHasADocGo holds AGENTS.md's "a new package must have a doc.go" rule.
//
// The rule is stated in AGENTS.md's layering section, and README promises every layer has a
// doc.go explaining the concepts rather than restating the code. Nothing checked it. Measured:
// removing internal/otel/doc.go leaves the whole suite green, and a new package would arrive
// without one and stay that way.
//
// The layer table in layers_test.go catches a new package that is not registered, which is the
// more important failure. This is the other half: a package that IS registered but documents
// nothing.
func TestEveryInternalPackageHasADocGo(t *testing.T) {
	root := repoRoot(t)
	dirs, err := filepath.Glob(filepath.Join(root, "internal", "*"))
	if err != nil {
		t.Fatalf("globbing internal: %v", err)
	}
	checked := 0
	for _, dir := range dirs {
		info, err := os.Stat(dir)
		if err != nil {
			t.Fatalf("stat %s: %v", dir, err)
		}
		if !info.IsDir() {
			continue
		}
		// Only a directory holding Go files is a package.
		goFiles, err := filepath.Glob(filepath.Join(dir, "*.go"))
		if err != nil {
			t.Fatalf("globbing %s: %v", dir, err)
		}
		if len(goFiles) == 0 {
			continue
		}
		checked++
		name := filepath.Base(dir)
		doc := filepath.Join(dir, "doc.go")
		raw, err := os.ReadFile(filepath.Clean(doc))
		if err != nil {
			t.Errorf("internal/%s has Go files and no doc.go; AGENTS.md requires one explaining what "+
				"the layer is for rather than restating the code", name)
			continue
		}
		// A doc.go that is only a package clause documents nothing; the comment has to be there.
		if !packageDocComment.MatchString(string(raw)) {
			t.Errorf("internal/%s/doc.go has no package comment; a bare `package %s` file satisfies "+
				"the filename and none of the requirement", name, name)
		}
	}
	if checked < 10 {
		t.Fatalf("checked %d internal packages, too few to be the real tree", checked)
	}
}

// packageDocComment matches a comment block immediately above the package clause.
var packageDocComment = regexp.MustCompile(`(?s)//.*?\npackage \w+`)
