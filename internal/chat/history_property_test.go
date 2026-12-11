package chat

import (
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"unicode/utf8"
)

// historyStrings returns every string over alphabet up to maxLen runes, empty included.
func historyStrings(alphabet []string, maxLen int) []string {
	out := []string{""}
	level := []string{""}
	for range maxLen {
		next := make([]string, 0, len(level)*len(alphabet))
		for _, prefix := range level {
			for _, r := range alphabet {
				next = append(next, prefix+r)
			}
		}
		out = append(out, next...)
		level = next
	}
	return out
}

// TestHistoryTojsonRoundTripsEveryValue generalises the tojson fixes into the property a
// template author relies on: whatever value the renderer is given, the text tojson produces
// parses back to that value.
//
// Three defects are covered by the same rule. A caller's number used to arrive as a JSON string
// because only a template literal carried the number mark; JSON null used to render as an empty
// string, which is a valid JSON value of a different type; and non-ASCII text used to be left as
// UTF-8 where Python's json.dumps escapes it, so the prompt no longer matched the template's.
//
// Regression: a9aba8b emit a caller's number from tojson as a JSON number; 1079075 emit JSON
// null from tojson; fc89402 escape non-ASCII in tojson the way Python's json.dumps does.
// Regression: fff691a render whole numbers up to 2^53 as digits rather than exponent spelling.
//
// The string domain is exhaustive over a small alphabet of characters that JSON forces to be
// escaped, and every output is additionally required to be pure ASCII: that is the
// ensure_ascii property, and it is what makes a Chinese or emoji description reach the model
// with the spelling its template was written against.
func TestHistoryTojsonRoundTripsEveryValue(t *testing.T) {
	tpl, err := Parse(`{{ v|tojson }}`)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	renderValue := func(t *testing.T, v any) string {
		t.Helper()
		out, err := tpl.Render(nil, Inputs{Variables: map[string]any{"v": v}})
		if err != nil {
			t.Fatalf("Render(%#v): %v", v, err)
		}
		return out
	}

	alphabet := []string{"a", `"`, `\`, "\n", "\t", "中", "🎉", "'", "\u2028"}
	for _, in := range historyStrings(alphabet, 3) {
		if !utf8.ValidString(in) {
			t.Fatalf("the generator produced invalid UTF-8 %q", in)
		}
		t.Run("string="+fmt.Sprintf("%q", in), func(t *testing.T) {
			out := renderValue(t, in)
			for i := range len(out) {
				if out[i] >= 0x80 {
					t.Fatalf("tojson(%q) = %q contains non-ASCII byte %#x; Python's json.dumps "+
						"escapes it, and a template's prompt must have that spelling", in, out, out[i])
				}
			}
			var got string
			if err := json.Unmarshal([]byte(out), &got); err != nil {
				t.Fatalf("tojson(%q) = %q does not parse as a JSON string: %v", in, out, err)
			}
			if got != in {
				t.Fatalf("tojson(%q) parsed back as %q", in, got)
			}
		})
	}

	// Control characters are the other half of JSON's string rules: every one below 0x20 must
	// be escaped, and a raw one makes the document invalid. The exhaustive loop above cannot
	// reach them all through a small alphabet, so they are walked directly.
	for r := rune(0); r < 0x20; r++ {
		in := string(r)
		out := renderValue(t, in)
		var got string
		if err := json.Unmarshal([]byte(out), &got); err != nil {
			t.Fatalf("tojson(%q) = %q does not parse: %v", in, out, err)
		}
		if got != in {
			t.Fatalf("tojson(control %#x) parsed back as %q", r, got)
		}
	}

	// Non-string values: the filter must preserve the JSON type and the number's value.
	values := []struct {
		name string
		in   any
		want any
	}{
		{"null", nil, nil},
		{"true", true, true},
		{"false", false, false},
		{"zero", float64(0), float64(0)},
		{"negative", float64(-7), float64(-7)},
		{"fraction", 2.5, 2.5},
		{"two to the 53rd", float64(1 << 53), float64(1 << 53)},
		{"two to the 53rd plus two", float64(1<<53) + 2, float64(1<<53) + 2},
		{"largest float", math.MaxFloat64, math.MaxFloat64},
		{"tiny", 1e-300, 1e-300},
		{"Go int", int(42), float64(42)},
		{"Go int64", int64(-9), float64(-9)},
		{"json.Number fraction", json.Number("1.25"), 1.25},
		{"json.Number exponent", json.Number("1e3"), float64(1000)},
		{"list", []any{"a", true, nil, 1.5},
			[]any{"a", true, nil, 1.5}},
		{"object", map[string]any{"b": true, "a": "x", "c": nil, "d": 1.5},
			map[string]any{"b": true, "a": "x", "c": nil, "d": 1.5}},
	}
	for _, c := range values {
		t.Run("value="+c.name, func(t *testing.T) {
			out := renderValue(t, c.in)
			var got any
			if err := json.Unmarshal([]byte(out), &got); err != nil {
				t.Fatalf("tojson(%#v) = %q does not parse: %v", c.in, out, err)
			}
			if !reflect.DeepEqual(got, c.want) {
				t.Fatalf("tojson(%#v) = %q parsed as %#v, want %#v", c.in, out, got, c.want)
			}
		})
	}

	// JSON has no spelling for a non-finite float. The documented answer is the quoted
	// spelling, not a bare NaN token that would break the document: a caller can still see
	// what the value was, and the prompt stays parseable.
	for _, c := range []struct {
		name string
		in   float64
		want string
	}{
		{"NaN", math.NaN(), "NaN"},
		{"+Inf", math.Inf(1), "+Inf"},
		{"-Inf", math.Inf(-1), "-Inf"},
	} {
		t.Run("non-finite "+c.name, func(t *testing.T) {
			out := renderValue(t, c.in)
			var got string
			if err := json.Unmarshal([]byte(out), &got); err != nil {
				t.Fatalf("tojson(%v) = %q does not parse: %v", c.in, out, err)
			}
			if got != c.want {
				t.Fatalf("tojson(%v) = %q, want the quoted %q", c.in, out, c.want)
			}
		})
	}
}

// historyLiteralEscapes renders content as the body of a single-quoted template literal.
func historyLiteralEscapes(s string) string {
	replacer := strings.NewReplacer(
		`\`, `\\`, `'`, `\'`, "\n", `\n`, "\r", `\r`, "\t", `\t`,
	)
	return replacer.Replace(s)
}

// TestHistoryTagDelimitersInsideLiteralsNeverCloseTheTag generalises the lexer fix that made a
// tag's closing delimiter data inside a quoted literal.
//
// A template that embeds a JSON example -- Qwen's does -- has "}}" inside a string literal.
// Stopping at the first "}}" cuts the expression in half and reports an unterminated string;
// treating a comment's prose as string-literal syntax makes an apostrophe open a literal that
// nothing closes.
//
// Regression: f6a2251 find a tag's end without stopping inside a string literal.
// Regression: 4214b63 a comment body is prose and must not be scanned for quotes.
//
// The delimiters are all four tag openers plus their closers, and the surrounding text puts
// them at the beginning, middle and end of the literal so a scan that skips one pair but not
// the other fails a case.
func TestHistoryTagDelimitersInsideLiteralsNeverCloseTheTag(t *testing.T) {
	contents := []string{
		`{{`, `}}`, `{%`, `%}`, `{#`, `#}`,
		`x}}y`, `x{%y`, `a}}b}}c`, `"{{name}}"`,
		`it's`, `"double"`, `it's "both"`, `back\slash`,
		`{{ "name": "x" }}`, `{% if x %}`, `{# note #}`,
	}
	for _, content := range contents {
		t.Run("expression contains "+content, func(t *testing.T) {
			src := "{{ '" + historyLiteralEscapes(content) + "' }}"
			tpl, err := Parse(src)
			if err != nil {
				t.Fatalf("Parse(%q): %v", src, err)
			}
			got, err := tpl.Render(nil, Inputs{})
			if err != nil {
				t.Fatalf("Render(%q): %v", src, err)
			}
			if got != content {
				t.Fatalf("Render(%q) = %q, want the literal's content %q", src, got, content)
			}
		})
	}

	// A comment's body is not an expression: braces, quotes and apostrophes inside it are
	// prose, and none of them may change what renders. The terminator itself is excluded from
	// the content by construction (#} would end the comment).
	commentBodies := []string{
		`don't emit`, `Unsloth's template`, `"quoted"`, `{{ not a tag }}`,
		`{% not a tag %}`, `a \ backslash`, `it's "both" and {{x}}`,
	}
	for _, body := range commentBodies {
		t.Run("comment contains "+body, func(t *testing.T) {
			src := "{# " + body + " #}Z"
			got := render(t, src, nil, Inputs{})
			if got != "Z" {
				t.Fatalf("Render(%q) = %q, want %q", src, got, "Z")
			}
		})
	}
}

// TestHistoryForLoopPreservesConversationOrder generalises the history-order rule: rendering a
// conversation in a for loop must visit every turn exactly once, in the order it was sent, with
// the role and content of that turn.
//
// The failure this guards against is not exotic: a loop variable that leaked between
// iterations, a two-name header that bound only its first name, or a slice that walked the list
// backwards would produce a prompt that still looks like a conversation but attributes an
// answer to the wrong turn. Qwen3 0.6B's released template walks messages backwards on purpose,
// which is why the same test asserts that [::-1] reverses exactly.
//
// Regression: ea70223 keep the model's template working across turns; 3fa5713 reproduce a
// two-name for header in full; 8255ec2 a for body is a scope of its own.
func TestHistoryForLoopPreservesConversationOrder(t *testing.T) {
	forward, err := Parse(`{% for m in messages %}{{ loop.index0 }}:{{ m.role }}={{ m.content }};{% endfor %}`)
	if err != nil {
		t.Fatalf("Parse forward: %v", err)
	}
	reversed, err := Parse(`{% for m in messages[::-1] %}{{ m.content }},{% endfor %}`)
	if err != nil {
		t.Fatalf("Parse reversed: %v", err)
	}

	roles := []string{"system", "user", "assistant", "tool"}
	for count := range 6 {
		msgs := make([]Message, count)
		var want strings.Builder
		for i := range count {
			role := roles[i%len(roles)]
			content := fmt.Sprintf("turn-%d-%s", i, role)
			msgs[i] = Message{Role: role, Content: content}
			fmt.Fprintf(&want, "%d:%s=%s;", i, role, content)
		}
		t.Run(fmt.Sprintf("%d turns", count), func(t *testing.T) {
			got, err := forward.Render(msgs, Inputs{})
			if err != nil {
				t.Fatalf("Render: %v", err)
			}
			if got != want.String() {
				t.Fatalf("forward render = %q, want %q", got, want.String())
			}

			rev, err := reversed.Render(msgs, Inputs{})
			if err != nil {
				t.Fatalf("Render reversed: %v", err)
			}
			var wantRev strings.Builder
			for i := len(msgs) - 1; i >= 0; i-- {
				wantRev.WriteString(msgs[i].Content)
				wantRev.WriteByte(',')
			}
			if rev != wantRev.String() {
				t.Fatalf("reversed render = %q, want %q", rev, wantRev.String())
			}
		})
	}
}

// historyOperand is one value kind the A-class fixes drew their lines between.
type historyOperand struct {
	name string
	kind string
	v    any
}

// historyNumeric reports whether a kind takes part in numeric comparison and equality.
// Python's bool is an int subclass, which is the rule the fixes kept: True equals 1, and
// True < 5 is an ordering rather than a refusal.
func (o historyOperand) numeric() (float64, bool) {
	switch x := o.v.(type) {
	case bool:
		if x {
			return 1, true
		}
		return 0, true
	case int:
		return float64(x), true
	case float64:
		return x, true
	}
	return 0, false
}

// historyEqual is the equality rule the operation-matrix fixes converged on.
//
// Same-kind scalars and containers compare by value; a boolean compares numerically with a
// number; every other cross-kind pair is unequal rather than an error. A number never equals
// its own spelling as a string, which is the rule af726b2 and cac4a32 are about.
func historyEqual(a, b historyOperand) bool {
	if an, ok := a.numeric(); ok {
		if bn, ok := b.numeric(); ok {
			return an == bn
		}
		return false
	}
	if a.kind != b.kind {
		return false
	}
	if a.kind == "none" {
		return true
	}
	return reflect.DeepEqual(a.v, b.v)
}

func historyBoolText(b bool) string {
	if b {
		return "True"
	}
	return "False"
}

// TestHistoryOperandKindsFollowTheRules is the operation matrix the five-defect fix (d8ac8fd)
// was found with, as a generated property: every pair of kinds through equality, the four
// ordering operators, membership, length, trim, string methods and indexing.
//
// The directed fixes each changed one cell of this matrix; a single table generated from the
// kinds keeps the cells consistent, and moving any one line -- number equals its digits as a
// string, bool equals "true", a container has a length, a number can be indexed -- fails the
// pair that crosses it.
//
// Regression: 4fb2f4c NaN ordering comparisons are false rather than true.
// Regression: a794dea ordering refuses a mixed pair; af726b2 a number equals only a number;
// cac4a32 a bool and a string are unequal; 6d5fac0 equality across containers and null, and
// `in` refuses a non-container right side.
// Regression: 8b3a7f6 a number cannot be the left operand of an in-a-string test;
// 23ba41a a number or null cannot be sliced; 26d560a length of a number or bool is refused.
// Regression: e7122dc string methods refuse a number; e36a2c6 they refuse a sequence;
// 1287f47 trim refuses a container.
// Regression: 3587961 length counts characters, not bytes.
func TestHistoryOperandKindsFollowTheRules(t *testing.T) {
	operands := []historyOperand{
		{"none", "none", nil},
		{"true", "bool", true},
		{"false", "bool", false},
		{"zero", "number", 0},
		{"one", "number", 1},
		{"frac", "number", 2.5},
		{"empty", "string", ""},
		{"digits", "string", "1"},
		{"text", "string", "abc"},
		{"中", "string", "中"},
		{"list", "list", []any{1, 2}},
		{"map", "map", map[string]any{"k": 1}},
		{"nan", "number", math.NaN()},
	}

	render := func(src string, vars map[string]any) (string, error) {
		t.Helper()
		tpl, err := Parse(src)
		if err != nil {
			t.Fatalf("Parse(%q): %v", src, err)
		}
		return tpl.Render(nil, Inputs{Variables: vars})
	}

	for _, a := range operands {
		for _, b := range operands {
			name := a.name + "/" + b.name
			vars := map[string]any{"a": a.v, "b": b.v}
			t.Run("equality "+name, func(t *testing.T) {
				want := historyEqual(a, b)
				got, err := render(`{{ a == b }}`, vars)
				if err != nil {
					t.Fatalf("a == b errored: %v", err)
				}
				if got != historyBoolText(want) {
					t.Fatalf("%s == %s rendered %q, want %v", a.name, b.name, got, want)
				}
				// != is the same rule negated, and checking it here keeps a one-armed
				// implementation from passing the equality half only.
				got, err = render(`{{ a != b }}`, vars)
				if err != nil {
					t.Fatalf("a != b errored: %v", err)
				}
				if got != historyBoolText(!want) {
					t.Fatalf("%s != %s rendered %q, want %v", a.name, b.name, got, !want)
				}
			})

			t.Run("ordering "+name, func(t *testing.T) {
				// NaN compares false in all four directions and is not a refusal: Python's
				// ordering on NaN is defined (all comparisons false), which is 4fb2f4c.
				an, aNum := a.numeric()
				bn, bNum := b.numeric()
				aStr := a.kind == "string"
				bStr := b.kind == "string"
				var wantLT, wantLE, wantGT, wantGE string
				var wantErr bool
				switch {
				case aNum && bNum:
					wantLT = historyBoolText(an < bn)
					wantLE = historyBoolText(an <= bn)
					wantGT = historyBoolText(an > bn)
					wantGE = historyBoolText(an >= bn)
				case aStr && bStr:
					as, bs := a.v.(string), b.v.(string)
					wantLT = historyBoolText(as < bs)
					wantLE = historyBoolText(as <= bs)
					wantGT = historyBoolText(as > bs)
					wantGE = historyBoolText(as >= bs)
				default:
					wantErr = true
				}
				for _, c := range []struct{ expr, want string }{
					{`a < b`, wantLT}, {`a <= b`, wantLE}, {`a > b`, wantGT}, {`a >= b`, wantGE},
				} {
					got, err := render("{{ "+c.expr+" }}", vars)
					if wantErr {
						if err == nil {
							t.Fatalf("%s %s rendered %q, want a refusal: the kinds differ and "+
								"only numbers and strings order", a.name, c.expr, got)
						}
						continue
					}
					if err != nil {
						t.Fatalf("%s %s errored: %v", a.name, c.expr, err)
					}
					if got != c.want {
						t.Fatalf("%s %s rendered %q, want %q", a.name, c.expr, got, c.want)
					}
				}
			})

			t.Run("membership "+name, func(t *testing.T) {
				got, err := render(`{{ a in b }}`, vars)
				switch b.kind {
				case "string":
					if a.kind != "string" {
						if err == nil {
							t.Fatalf("%s in string rendered %q, want a refusal", a.name, got)
						}
						return
					}
					want := strings.Contains(b.v.(string), a.v.(string))
					if err != nil || got != historyBoolText(want) {
						t.Fatalf("%s in %s = (%q, %v), want %v", a.name, b.name, got, err, want)
					}
				case "list":
					want := false
					for _, item := range b.v.([]any) {
						if historyEqual(a, historyOperand{kind: "number", v: item}) ||
							historyEqual(a, historyOperand{kind: "string", v: item}) {
							want = true
						}
					}
					if err != nil || got != historyBoolText(want) {
						t.Fatalf("%s in %s = (%q, %v), want %v", a.name, b.name, got, err, want)
					}
				case "map":
					// A container on the left is an unhashable key; a scalar is looked up by
					// its text, and none of the fixture's keys match one.
					if a.kind == "list" || a.kind == "map" {
						if err == nil {
							t.Fatalf("%s in %s rendered %q, want a refusal: a container "+
								"cannot be a key", a.name, b.name, got)
						}
						return
					}
					want := false
					if a.kind == "string" {
						_, want = b.v.(map[string]any)[a.v.(string)]
					}
					if err != nil || got != historyBoolText(want) {
						t.Fatalf("%s in %s = (%q, %v), want %v", a.name, b.name, got, err, want)
					}
				default:
					if err == nil {
						t.Fatalf("%s in %s rendered %q, want a refusal: the right side is not "+
							"a container", a.name, b.name, got)
					}
				}
			})
		}

		vars := map[string]any{"a": a.v}
		t.Run("length "+a.name, func(t *testing.T) {
			got, err := render(`{{ a|length }}`, vars)
			switch a.kind {
			case "string":
				want := strconv.Itoa(utf8.RuneCountInString(a.v.(string)))
				if err != nil || got != want {
					t.Fatalf("length of %q = (%q, %v), want %q", a.v, got, err, want)
				}
			case "list":
				if err != nil || got != strconv.Itoa(len(a.v.([]any))) {
					t.Fatalf("length of list = (%q, %v)", got, err)
				}
			case "map":
				if err != nil || got != strconv.Itoa(len(a.v.(map[string]any))) {
					t.Fatalf("length of map = (%q, %v)", got, err)
				}
			case "number", "bool":
				if err == nil {
					t.Fatalf("length of %s rendered %q, want a refusal", a.name, got)
				}
			}
		})

		t.Run("string method "+a.name, func(t *testing.T) {
			// strip returns a string, which can be printed; split returns a sequence, which
			// this subset refuses to print directly, so the success case asks for its length.
			for _, src := range []string{`{{ a.strip() }}`, `{{ a.split(',')|length }}`} {
				got, err := render(src, vars)
				if a.kind == "string" {
					if err != nil {
						t.Fatalf("%s on a string errored: %v", src, err)
					}
					continue
				}
				if err == nil {
					t.Fatalf("%s on %s rendered %q, want a refusal", src, a.name, got)
				}
			}
		})

		t.Run("trim "+a.name, func(t *testing.T) {
			got, err := render(`{{ a|trim }}`, vars)
			if a.kind == "list" || a.kind == "map" {
				if err == nil {
					t.Fatalf("trim on %s rendered %q, want a refusal", a.name, got)
				}
				return
			}
			if err != nil {
				t.Fatalf("trim on %s errored: %v", a.name, err)
			}
		})

		t.Run("slice "+a.name, func(t *testing.T) {
			got, err := render(`{{ a[0] }}`, vars)
			// Indexing is a list operation in this subset; strings, numbers, booleans and
			// null are all refused, which is the line 23ba41a fixed for the last three.
			if a.kind == "list" {
				if err != nil {
					t.Fatalf("index of a list errored: %v", err)
				}
				return
			}
			if a.kind == "map" {
				return // a map is indexed by key, not by position; not this rule.
			}
			if err == nil {
				t.Fatalf("index of %s rendered %q, want a refusal", a.name, got)
			}
		})
	}
}

// TestHistoryToolListPresenceControlsTheBranch generalises 0af8519: a template tests `tools` both
// as a value and as a defined name, and the two branches only agree when an absent tool list is
// genuinely absent.
//
// Binding an empty list made `tools is defined` true for every conversation, so Llama 3's
// template took its tool-calling path for a request with no tools: the prompt asked the model to
// answer with a function call, and the request had no function to call. The property walks the
// list length, including zero, because zero is the case the bug lived in.
//
// Regression: 0af8519 bind tools only when there are some, and let a condition read an unbound
// name.
func TestHistoryToolListPresenceControlsTheBranch(t *testing.T) {
	tpl, err := Parse(`{% if tools is defined %}defined{% else %}absent{% endif %}|` +
		`{% if tools %}truthy{% else %}falsy{% endif %}`)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	for count := range 4 {
		tools := make([]Tool, count)
		for i := range tools {
			tools[i] = Tool{Name: fmt.Sprintf("tool-%d", i), Description: "d", Parameters: "{}"}
		}
		t.Run(fmt.Sprintf("%d tools", count), func(t *testing.T) {
			got, err := tpl.Render(nil, Inputs{Tools: tools})
			if err != nil {
				t.Fatalf("Render: %v", err)
			}
			want := "absent|falsy"
			if count > 0 {
				want = "defined|truthy"
			}
			if got != want {
				t.Fatalf("render with %d tools = %q, want %q", count, got, want)
			}
		})
	}
}
