package chat

import (
	"os"
	"strings"
	"testing"
)

// docSubsetRow is one construct doc.go promises, with a template that proves the promise.
//
// The probe renders in a small conversation of two messages, so a field that reports a position
// has two values to report and a per-iteration one is visible in the concatenation.
type docSubsetRow struct {
	// name is how the failure names the construct; it is not read out of doc.go.
	name string
	// marker must appear in doc.go, spelled the way the document spells it.
	marker string
	// src is a template using the construct and nothing else outside the subset.
	src string
	// want is what src renders.
	want string
}

// docSubsetRows is the list doc.go's enumeration is checked against, construct by construct.
//
// It exists because doc.go is the package's reference page and it had gone four constructs stale
// without anything noticing: namespace(...), .items() with a two-name for header, a loop-level
// filter in that header, and the four ordering comparisons were all implemented and all missing
// from the enumeration, while docs/usage.md described every one of them. Measured 2026-11-30 by
// probing each construct and searching doc.go for its name.
//
// Two directions are checked. Every row must still render its expected output -- so deleting
// items() from evalStringMethod, or a field from loopValue, fails here. And every marker must
// still appear in doc.go -- so a rewrite of the enumeration that drops a construct fails here
// too, instead of leaving a reference page that promises less than the package does.
//
// The loop fields and the string methods are additionally derived from the code below, so a
// construct added to either cannot be left out of this table in the first place.
func docSubsetRows() []docSubsetRow {
	msgs := "{% for m in messages %}"
	rows := []docSubsetRow{
		// The loop object. Expectations are Jinja2's for a two-message loop: the first
		// iteration reports position 0 of 2, the second position 1.
		{"loop.index0", "loop.index0", msgs + "{{ loop.index0 }}{% endfor %}", "01"},
		{"loop.index", "loop.index", msgs + "{{ loop.index }}{% endfor %}", "12"},
		{"loop.first", "loop.first", msgs + "{{ loop.first }}{% endfor %}", "TrueFalse"},
		{"loop.last", "loop.last", msgs + "{{ loop.last }}{% endfor %}", "FalseTrue"},
		{"loop.length", "loop.length", msgs + "{{ loop.length }}{% endfor %}", "22"},
		{"loop.revindex", "loop.revindex", msgs + "{{ loop.revindex }}{% endfor %}", "21"},
		{"loop.revindex0", "loop.revindex0", msgs + "{{ loop.revindex0 }}{% endfor %}", "10"},

		// The string methods, each with the argument rule that makes it worth having rather
		// than delegating to strings.TrimPrefix.
		{"strip", "strip", `{{ '  x  '.strip() }}`, "x"},
		{"strip-chars", "strip", `{{ 'xyhixy'.strip('xy') }}`, "hi"},
		{"lstrip", "lstrip", `{{ '  x'.lstrip() }}`, "x"},
		{"rstrip", "rstrip", `{{ 'x  '.rstrip() }}`, "x"},
		{"split", "split", `{{ 'a,b'.split(',')|length }}`, "2"},
		{"startswith", "startswith", `{{ 'abc'.startswith('a') }}`, "True"},
		{"endswith", "endswith", `{{ 'abc'.endswith('c') }}`, "True"},

		// One row for the three constructs Mistral's templates needed together, because they
		// are written together: the two-name header, .items() as its iterable, and the filter
		// that runs before the body.
		{
			"items and two-name header",
			`key, val in tool.items() if key != "return"`,
			`{% for key, val in messages[0].items() if key != 'content' %}{{ key }}={{ val }};{% endfor %}`,
			"role=user;",
		},

		// The ordering comparisons, which Qwen3's template needed and which were absent
		// entirely: the parser stopped at the "<".
		{"ordering comparisons", "==, !=, <, >, <=, >=",
			`{% if 1 < 2 and 2 <= 2 and 3 > 2 and 3 >= 3 and 1 != 2 and 1 == 1 %}y{% else %}n{% endif %}`,
			"y"},

		// namespace(), the one piece of mutable state, which only means anything across a
		// loop body -- that is the whole reason it exists.
		{
			"namespace",
			"namespace(",
			`{% set ns = namespace(n=0) %}` +
				`{% for m in messages %}{% set ns.n = ns.n + 1 %}{% endfor %}{{ ns.n }}`,
			"2",
		},
	}
	return rows
}

// unrenderedMethods are Python string methods this package does not implement and must keep
// refusing.
//
// This is the other direction for the method list, which a table alone cannot state: a method
// added to evalStringMethod's switch is reachable for strings even if nobody adds it to
// stringMethods, so "every key of stringMethods is documented" would stay green while the
// package grew a feature its reference page does not mention. Each name here must fail to
// render. When one starts working, move it into docSubsetRows and into doc.go.
var unrenderedMethods = []string{
	"join", "replace", "upper", "lower", "title", "capitalize", "swapcase", "format",
	"find", "index", "count", "rfind", "center", "ljust", "rjust", "zfill",
	"removeprefix", "removesuffix", "partition", "rpartition", "casefold", "isdigit",
}

func TestDocumentedSubsetMatchesTheImplementation(t *testing.T) {
	doc := flattenedDocGo(t)
	msgs := []Message{{Role: "user", Content: "a"}, {Role: "user", Content: "b"}}
	rows := docSubsetRows()

	names := make([]string, len(rows))
	for i, r := range rows {
		names[i] = r.name
	}

	t.Run("every documented construct still works", func(t *testing.T) {
		for _, r := range rows {
			tpl, err := Parse(r.src)
			if err != nil {
				t.Errorf("%s: doc.go promises this and %q does not parse: %v", r.name, r.src, err)
				continue
			}
			got, err := tpl.Render(msgs, Inputs{})
			if err != nil {
				t.Errorf("%s: doc.go promises this and %q does not render: %v", r.name, r.src, err)
				continue
			}
			if got != r.want {
				t.Errorf("%s: %q rendered %q, want %q; the document describes behaviour the "+
					"code no longer has", r.name, r.src, got, r.want)
			}
		}
	})

	t.Run("every documented construct is still named in doc.go", func(t *testing.T) {
		for _, r := range rows {
			if !strings.Contains(doc, r.marker) {
				t.Errorf("doc.go no longer contains %q, which is how it named the %s construct; "+
					"the reference page is missing something the package implements",
					r.marker, r.name)
			}
		}
	})

	t.Run("the code's own lists are covered by the table", func(t *testing.T) {
		for name := range loopValue(0, 2).fields {
			if want := "loop." + name; !contains(names, want) {
				t.Errorf("loopValue sets %q but docSubsetRows has no row for it; a loop field "+
					"nobody documented is a field whose name templates can only learn by reading "+
					"the source", want)
			}
		}
		for name := range stringMethods {
			if !contains(names, name) {
				t.Errorf("stringMethods implements %q but docSubsetRows has no row for it, so "+
					"doc.go need not name it", name)
			}
		}
	})

	t.Run("unimplemented methods are still refused", func(t *testing.T) {
		for _, name := range unrenderedMethods {
			src := `{{ 'ab'.` + name + `() }}`
			tpl, err := Parse(src)
			if err != nil {
				// A parse-time refusal is equally honest; only a rendered value would be a
				// feature this table and doc.go have not caught up with.
				continue
			}
			if got, err := tpl.Render(nil, Inputs{}); err == nil {
				t.Errorf("%s() rendered %q; a method that works has to be listed in "+
					"docSubsetRows and named in doc.go, or the reference page is behind the "+
					"package again", name, got)
			}
		}
	})

	// doc.go said "the two of those [filters] answer none for an empty sequence" while naming
	// eight of them in the sentence before, so the words pointed at trim and tojson -- one of
	// which refuses a sequence outright and neither of which yields none. The sentence used to
	// list five filters, where the first two really were first and last; adding selectattr, list
	// and string to the front of the sentence left the ordinal behind.
	t.Run("first and last are the filters that answer none", func(t *testing.T) {
		// An empty slice of a one-message conversation, not an empty messages list: the latter
		// would make `messages[0:0]` and `messages` the same value and leave it ambiguous which
		// one the filter was given.
		one := []Message{{Role: "user", Content: "a"}}
		for name := range supportedFilters {
			if name == "trim" {
				continue // refuses a sequence by design, so there is no value to ask about
			}
			operand := name
			if name == "selectattr" {
				operand = `selectattr("role")`
			}
			src := `{{ messages[0:0]|` + operand + ` is none }}`
			tpl, err := Parse(src)
			if err != nil {
				t.Errorf("Parse(%q): %v", src, err)
				continue
			}
			got, err := tpl.Render(one, Inputs{})
			if err != nil {
				t.Errorf("Render(%q): %v", src, err)
				continue
			}
			want := "False"
			if name == "first" || name == "last" {
				want = "True"
			}
			if got != want {
				t.Errorf("an empty sequence through %s answers `is none`: got %s, want %s. "+
					"doc.go names first and last as the two filters that answer none for an "+
					"empty sequence; a filter that starts doing it too belongs in that sentence",
					name, got, want)
			}
		}
	})
}

// flattenedDocGo reads doc.go with its comment markers and line wrapping removed.
//
// Every sentence in this file is wrapped at a column, so a marker can straddle a line break and
// a "//" prefix. Matching the raw text made the is-test and filter guards depend on where the
// sentence happened to wrap; collapsing first is what makes these checks about the words.
func flattenedDocGo(t *testing.T) string {
	t.Helper()
	raw, err := os.ReadFile("doc.go")
	if err != nil {
		t.Fatalf("read doc.go: %v", err)
	}
	return strings.Join(strings.Fields(strings.ReplaceAll(string(raw), "//", " ")), " ")
}

// contains reports whether a string slice holds a value.
func contains(haystack []string, needle string) bool {
	for _, s := range haystack {
		if s == needle {
			return true
		}
	}
	return false
}
