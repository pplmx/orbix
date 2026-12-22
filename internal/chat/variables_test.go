package chat

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"
)

// renderVars is the common shape: one template, one message, some variables.
func renderVars(t *testing.T, src string, vars map[string]any) string {
	t.Helper()
	tmpl, err := Parse(src)
	if err != nil {
		t.Fatalf("Parse(%q): %v", src, err)
	}
	out, err := tmpl.Render([]Message{{Role: "user", Content: "hi"}}, Inputs{Variables: vars})
	if err != nil {
		t.Fatalf("Render: %v", err)
	}
	return out
}

// TestTojsonRendersAnEmptyMapAsBraces covers writeJSONDepth's empty-map arm.
//
// A JSON body can carry {} for a chat_template_kwarg -- an object with nothing in it is what
// a caller sends when the field exists but has no settings. Rendering it needs the
// two-character answer rather than the map writer's loop, which would emit "{" and then look
// for keys that are not there. Disabling the arm left the package green: no test rendered an
// empty object.
func TestTojsonRendersAnEmptyMapAsBraces(t *testing.T) {
	got := renderVars(t, `{{ opts | tojson }}`, map[string]any{"opts": map[string]any{}})
	if got != "{}" {
		t.Errorf("tojson of an empty object = %q, want {}", got)
	}

	// With an indent the two paths diverge: the loop writes closeSep, which is a newline and
	// a level for indented output, so an empty object would come out as two lines. This is
	// what makes the arm observable -- without it the compact form happened to match anyway,
	// since "{" + "}" is "{}".
	if got := renderVars(t, `{{ opts | tojson(indent=4) }}`,
		map[string]any{"opts": map[string]any{}}); got != "{}" {
		t.Errorf("tojson(indent=4) of an empty object = %q, want {} on one line", got)
	}

	// The non-empty case still goes through the writer, so the arm is a special case rather
	// than the only path. Only the braces and the key are asserted: how a number inside is
	// rendered is TestVariablesRenderLikeJinja2's subject, and pinning it twice would make
	// this test fail for a reason it is not about.
	//
	// The number inside is bare: this row used to expect {"a": "1"} with the quotes, following
	// the behaviour rather than the rule, and that expectation is what the quoting survived on.
	if got := renderVars(t, `{{ opts | tojson }}`, map[string]any{
		"opts": map[string]any{"a": float64(1)},
	}); got != `{"a": 1}` {
		t.Errorf("tojson of {a: 1} = %q, want the writer's braced form", got)
	}
}

// TestVariablesRenderLikeJinja2 pins the values a request body can carry.
//
// The expectation is jinja2 3.1.6 rendering what json.loads makes of the same bytes, because a
// checkpoint's template was written and tested against that. The two disagree in a way that is
// easy to get wrong: this package receives every JSON number as a float64, while Python keeps 3
// an int and 3.0 a float, so the printed text differs unless the value decides rather than the
// Go type. Measured there: `{{ n }}` gives "3" for int and "3.0" for float.
func TestVariablesRenderLikeJinja2(t *testing.T) {
	cases := []struct {
		name string
		src  string
		vars map[string]any
		want string
	}{
		{"json integer", `{{ n }}`, map[string]any{"n": float64(3)}, "3"},
		{"json fraction", `{{ n }}`, map[string]any{"n": 2.5}, "2.5"},
		{"large integer", `{{ n }}`, map[string]any{"n": float64(1234567)}, "1234567"},
		{"string", `{{ s }}`, map[string]any{"s": "a b"}, "a b"},
		{"true prints capitalised", `{{ b }}`, map[string]any{"b": true}, "True"},
		{"false prints capitalised", `{{ b }}`, map[string]any{"b": false}, "False"},
		// A boolean is not the string "true", so a comparison against one must not match.
		{"bool is not a string", `{% if b == 'true' %}eq{% else %}ne{% endif %}`,
			map[string]any{"b": true}, "ne"},
		{"a list is iterable", `{% for x in xs %}{{ x }}{% endfor %}`,
			map[string]any{"xs": []any{float64(1), float64(2)}}, "12"},
		{"a list has a length", `{{ xs|length }}`,
			map[string]any{"xs": []any{"a", "b"}}, "2"},
		{"a mapping reads by field", `{{ m.k }}`,
			map[string]any{"m": map[string]any{"k": "v"}}, "v"},
		{"a mapping serialises", `{{ m|tojson }}`,
			map[string]any{"m": map[string]any{"k": "v"}}, `{"k": "v"}`},
		// A bound null prints nothing and is false in a condition. The silent output is a
		// divergence, not what jinja2 does: measured with jinja2 3.1.6, a bound None prints
		// "None" there, which is `[None]` for this template. Empty is the answer this package
		// wants -- a checkpoint template that prints an optional field should not put the word
		// None in the prompt, and the real templates branch on `is none` rather than printing
		// it (deepseek-r1.jinja and llama32-instruct.jinja both do). This is a documented
		// divergence from jinja2, not an attempt to match it.
		//
		// tojson is where the distinction has to survive, and it does: {{ z|tojson }} is null.
		{"null prints nothing", `[{{ z }}]`, map[string]any{"z": nil}, "[]"},
		{"null is falsy", `{% if z %}T{% else %}F{% endif %}`, map[string]any{"z": nil}, "F"},
		// Container truthiness, which is Jinja's: an empty one is false and a non-empty one is
		// true. The map arm was unasserted -- a sweep left `len(v.fields) > 0` as `>=` alive,
		// which makes every empty object truthy and sends a template down the wrong branch.
		{"an empty map is falsy", `{% if x %}T{% else %}F{% endif %}`,
			map[string]any{"x": map[string]any{}}, "F"},
		{"a map with one field is truthy", `{% if x %}T{% else %}F{% endif %}`,
			map[string]any{"x": map[string]any{"a": 1}}, "T"},
		{"an empty list is falsy", `{% if x %}T{% else %}F{% endif %}`,
			map[string]any{"x": []any{}}, "F"},
		// The Go shapes below never arrive through JSON -- encoding/json produces float64 for
		// every number -- but variableValue documents them as what "a Go caller reaches for
		// first", and none had a case. Making int64 render "MUTANT" left the whole tree green.
		{"Go int", `{{ n }}`, map[string]any{"n": 3}, "3"},
		{"Go int64", `{{ n }}`, map[string]any{"n": int64(3)}, "3"},
		{"Go int64 past 2^32", `{{ n }}`, map[string]any{"n": int64(1) << 40}, "1099511627776"},
		// The integer branch of renderNumber means "float64 holds this integer exactly", and its
		// bound used to be 1e15 rather than 2^53. Both operands below are reachable from a
		// request -- encoding/json gives every JSON number here a float64 -- and both took the
		// exponent path, rendering "1e+15" and "9.007199254740992e+15" where Jinja2 3.1.6 renders
		// the plain digits asserted here. They sit at the two ends of the range the bound has to
		// cover: lowering it below 2^53 breaks the second, and raising it above 2^53 keeps both
		// right while letting values that are no longer exact take the integer path.
		{"a float at the old 1e15 bound", `{{ n }}`, map[string]any{"n": float64(1e15)},
			"1000000000000000"},
		{"a float at the largest exact integer", `{{ n }}`, map[string]any{"n": float64(1 << 53)},
			"9007199254740992"},
		// One step past the bound takes the float path on purpose, so a bound relaxed past 2^53
		// changes this answer and the guard is not one-sided.
		{"a float past the largest exact integer", `{{ n }}`, map[string]any{"n": float64(1<<53) + 2},
			"9.007199254740994e+15"},
		// json.Number keeps its spelling, which is the reason the case exists: a decoder
		// configured with UseNumber would otherwise lose "3" to "3.0".
		{"json.Number", `{{ n }}`, map[string]any{"n": json.Number("3")}, "3"},
		{"json.Number fraction", `{{ n }}`, map[string]any{"n": json.Number("2.50")}, "2.50"},
		// tojson emits a number bare, as json.dumps does. Every one of these was a quoted
		// string before, so a template that round-tripped a caller's value sent "5" where the
		// body sent 5. Measured against jinja2 3.1.6, which gives the bare form for all of them.
		//
		// This is the coverage that was missing: the cross-check table exercises tojson on a
		// string ('a'|tojson) and on a message object, never on a number, so the quoting was
		// invisible to it.
		{"tojson of an integer", `{{ n|tojson }}`, map[string]any{"n": 5}, "5"},
		{"tojson of a negative", `{{ n|tojson }}`, map[string]any{"n": -7}, "-7"},
		{"tojson of a fraction", `{{ n|tojson }}`, map[string]any{"n": 1.5}, "1.5"},
		{"tojson of an integral float", `{{ n|tojson }}`, map[string]any{"n": float64(7)}, "7"},
		{"tojson of a number in a list", `{{ xs|tojson }}`,
			map[string]any{"xs": []any{1, 2, 3}}, "[1, 2, 3]"},
		{"tojson of a number in a map", `{{ m|tojson }}`,
			map[string]any{"m": map[string]any{"n": 5}}, `{"n": 5}`},
		// A json.Number arrives with whatever text the caller's decoder produced, and the
		// variables field is documented to carry one. "1e" gets past the digit and fraction
		// arms -- 1 is a digit -- and reaches the exponent sign lookahead at the very end of
		// the string. That lookahead reads text[i] under `i < len(text)`, so flipping it to
		// `<=` panics on this input; measured end to end through Template.Render, which
		// reported "index out of range [2] with length 2" instead of the quoted string. The
		// three offsets the comment on jsonNumberLiteral calls unreachable are unreachable from
		// this package's own numbers; they are reachable from a caller's.
		// Every digit, because `text[i] <= '9'` narrowed to `< '9'` makes 9 not a digit and
		// turns a legitimate number into a quoted string: measured 2026-12-10, jsonNumberLiteral("9")
		// returned false and the package stayed green, since every other case here happens to use
		// a number without a 9 in it. A template tojson-ing a caller's counter would send "9"
		// where the schema says number.
		{"tojson of zero", `{{ n|tojson }}`, map[string]any{"n": json.Number("0")}, "0"},
		{"tojson of a fraction below one", `{{ n|tojson }}`,
			map[string]any{"n": json.Number("0.5")}, "0.5"},
		{"tojson of nine", `{{ n|tojson }}`, map[string]any{"n": json.Number("9")}, "9"},
		{"tojson of ninety-nine", `{{ n|tojson }}`, map[string]any{"n": json.Number("99")}, "99"},
		{"tojson of a nine in the fraction", `{{ n|tojson }}`,
			map[string]any{"n": json.Number("1.9")}, "1.9"},
		{"tojson of a nine in the exponent", `{{ n|tojson }}`,
			map[string]any{"n": json.Number("1e9")}, "1e9"},
		{"tojson of a negative nine", `{{ n|tojson }}`,
			map[string]any{"n": json.Number("-9")}, "-9"},
		{"tojson of a json.Number ending in the exponent marker", `{{ n|tojson }}`,
			map[string]any{"n": json.Number("1e")}, `"1e"`},
		{"tojson of a json.Number ending in an exponent sign", `{{ n|tojson }}`,
			map[string]any{"n": json.Number("1e+")}, `"1e+"`},
		// The zero digit in each of the three arms. A sweep found that narrowing any arm's
		// `>= '0'` to `> '0'` left the suite green: every number here happened to have no zero
		// after the first position -- "0.5" starts its fraction with 5, "1e9" ends its exponent
		// in 9 -- so a caller sending 2.0 or 1e10 would have had it quoted as a string.
		{"tojson of a zero at the end of a fraction", `{{ n|tojson }}`,
			map[string]any{"n": json.Number("2.0")}, "2.0"},
		{"tojson of a zero inside a fraction", `{{ n|tojson }}`,
			map[string]any{"n": json.Number("1.05")}, "1.05"},
		{"tojson of a zero in the exponent", `{{ n|tojson }}`,
			map[string]any{"n": json.Number("1e10")}, "1e10"},
		// The two rejections the comment on jsonNumberLiteral calls reachable only from a
		// caller's json.Number: a trailing fraction marker and an empty string. Both are quoted
		// rather than emitted, because "1." and "" are not JSON numbers and a template that
		// emitted them would produce a document json.loads rejects.
		{"tojson of a json.Number ending in the fraction marker", `{{ n|tojson }}`,
			map[string]any{"n": json.Number("1.")}, `"1."`},
		{"tojson of an empty json.Number", `{{ n|tojson }}`,
			map[string]any{"n": json.Number("")}, `""`},
		// A string that looks numeric stays a JSON string. This is the case a rule of "emit
		// anything that parses as a number" would break, and it is what isNumber distinguishes.
		{"tojson of a numeric string", `{{ s|tojson }}`, map[string]any{"s": "5"}, `"5"`},
		{"tojson of a bool", `{{ b|tojson }}`, map[string]any{"b": true}, "true"},
		// A non-finite float keeps its quotes, which is the case jsonNumberLiteral's grammar
		// exists for. JSON has no token for NaN or either infinity, and Go's encoding/json
		// refuses them outright; the quoted form is what this package's --json output does for
		// the same reason. Nothing reached this before -- the three cases were unasserted, so
		// making jsonNumberLiteral return true unconditionally left the suite green.
		{"tojson of NaN", `{{ n|tojson }}`, map[string]any{"n": math.NaN()}, `"NaN"`},
		{"tojson of +Inf", `{{ n|tojson }}`, map[string]any{"n": math.Inf(1)}, `"+Inf"`},
		{"tojson of -Inf", `{{ n|tojson }}`, map[string]any{"n": math.Inf(-1)}, `"-Inf"`},
		// A null is JSON's null, not an empty string. It rendered "" -- a valid JSON string --
		// so a template round-tripping a caller's value turned the request's null into a
		// string. Measured against jinja2 3.1.6, which gives null in every position.
		{"tojson of null", `{{ z|tojson }}`, map[string]any{"z": nil}, "null"},
		{"tojson of a list holding null", `{{ xs|tojson }}`,
			map[string]any{"xs": []any{nil, 1}}, "[null, 1]"},
		{"tojson of a map holding null", `{{ m|tojson }}`,
			map[string]any{"m": map[string]any{"k": nil}}, `{"k": null}`},
		// trim stringifies before stripping, and the string it works on has to be the same one
		// the template would print. It read the JSON spelling, so a boolean trimmed to "true"
		// where jinja2's soft_str gives "True".
		{"trim of a boolean", `{{ b|trim }}`, map[string]any{"b": true}, "True"},
		{"trim of false", `{{ b|trim }}`, map[string]any{"b": false}, "False"},
		{"trim of a null", `{{ z|trim }}`, map[string]any{"z": nil}, "None"},
		{"trim of a number", `{{ n|trim }}`, map[string]any{"n": 5}, "5"},
		{"trim still strips", `{{ s|trim }}`, map[string]any{"s": "  x  "}, "x"},
		// A number equals only a number. Comparing text made 5 == "5" true, where Jinja2 answers
		// False because the operands are an int and a str -- the same strictness the boolean arm
		// of equalValues already had, left out of the numeric one.
		{"a number is not its spelling", `{{ n == "5" }}`, map[string]any{"n": 5}, "False"},
		{"and the other way", `{{ "5" == n }}`, map[string]any{"n": 5}, "False"},
		{"not-equal agrees", `{{ n != "5" }}`, map[string]any{"n": 5}, "True"},
		{"two numbers still equal", `{{ n == 5 }}`, map[string]any{"n": 5}, "True"},
		{"a number equals itself", `{{ n == m }}`, map[string]any{"n": 5, "m": 5}, "True"},
		{"different numbers differ", `{{ n == r }}`, map[string]any{"n": 5, "r": 0.5}, "False"},
		// Python's 5 == 5.0 is True, so two numeric spellings compare by value rather than text.
		{"an integer equals an integral float", `{{ n == m }}`,
			map[string]any{"n": 5, "m": float64(5)}, "True"},
		{"a string still equals a string", `{{ s == "5" }}`, map[string]any{"s": "5"}, "True"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := renderVars(t, c.src, c.vars); got != c.want {
				t.Errorf("rendered %q, want %q", got, c.want)
			}
		})
	}
}

// TestOrderingWithNaNIsAlwaysFalse covers NaN's unordered semantics through the public renderer.
// ParseFloat accepts NaN, so the numeric comparator must reject it explicitly; treating it as
// equal to the other operand would make both <= and >= true. Jinja2 3.1.6 renders False for all
// eight operand/operator combinations below.
func TestOrderingWithNaNIsAlwaysFalse(t *testing.T) {
	vars := map[string]any{"nan": math.NaN()}
	for _, op := range []string{"<", ">", "<=", ">="} {
		for _, src := range []string{"{{ nan " + op + " 1 }}", "{{ 1 " + op + " nan }}"} {
			t.Run(src, func(t *testing.T) {
				if got := renderVars(t, src, vars); got != "False" {
					t.Errorf("rendered %q, want False for an unordered NaN comparison", got)
				}
			})
		}
	}
}

// TestBooleanEqualsANumberByValue locks the bool-against-number arm of equalValues.
//
// That arm exists because Python's bool is an int subclass: `True == 1` is True there, and
// `{{ b in [1, 2, 3] }}` asks it about True whenever a template tests membership against a list
// of indices. The arm converts both operands through orderOperand and compares the results,
// rather than comparing their text -- and the text route is the mistake worth guarding, because
// it is plausible and gives the right answer for every pair except the one this arm is for:
// `true` and `1` are different strings and the same value.
//
// Measured: replacing the two orderOperand calls with `num.text == other.text` leaves the whole
// package green without this test, so nothing else in the suite distinguishes the two readings.
// The cases below separate them in both directions: three pairs that are equal as values and
// unequal as text, plus one that is unequal either way, which is what catches an arm that
// answers True unconditionally. The float spelling is included because "1.0" is a third string
// that must still equal True.
//
// The wording is asserted rather than a bool because these render through the public template
// path, and "True"/"False" is what a template emits; the same test would pass on a helper that
// returned the Go bools, so it would stop checking the rendering if this file's helper changed.
func TestBooleanEqualsANumberByValue(t *testing.T) {
	for _, c := range []struct {
		name string
		vars map[string]any
		want string
	}{
		{"true equals 1", map[string]any{"b": true, "n": 1}, "True"},
		{"true equals 1.0", map[string]any{"b": true, "n": float64(1)}, "True"},
		{"false equals 0", map[string]any{"b": false, "n": 0}, "True"},
		// Converted, True is 1 and 2 is 2, so these differ. Compared as text, "true" and "2"
		// also differ -- this case does not separate the readings, it pins the answer they agree
		// on, so a future arm that makes everything equal fails here.
		{"true does not equal 2", map[string]any{"b": true, "n": 2}, "False"},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := renderVars(t, "{{ b == n }}", c.vars); got != c.want {
				t.Errorf("rendered %q, want %q", got, c.want)
			}
		})
	}
}

// TestVariablesFromJSONBodies covers the path a request actually takes.
//
// A caller handing Go values directly could pass a float64 for an integer and never notice the
// formatting rule; a request cannot, because encoding/json produces a float64 for every number.
// This decodes a body the way the server does and renders it, so the rule is exercised where it
// matters.
func TestVariablesFromJSONBodies(t *testing.T) {
	const body = `{"enable_thinking": false, "budget": 3, "ratio": 0.5, "labels": ["a","b"]}`
	var vars map[string]any
	if err := json.Unmarshal([]byte(body), &vars); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	got := renderVars(t,
		`{% if not enable_thinking %}no-think {% endif %}{{ budget }}/{{ ratio }}/{{ labels|length }}`,
		vars)
	if want := "no-think 3/0.5/2"; got != want {
		t.Errorf("rendered %q, want %q", got, want)
	}
}

// TestVariableRefusedWhenTheRendererBindsIt covers the names a caller may not set.
//
// Each would change something the request already states: messages is the conversation, and
// add_generation_prompt opens the assistant's turn. Refused rather than merged, because a merged
// one produces a well-formed prompt for a request nobody made.
func TestVariableRefusedWhenTheRendererBindsIt(t *testing.T) {
	tmpl, err := Parse(`{{ messages|length }}`)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	for _, name := range []string{"messages", "bos_token", "eos_token", "add_generation_prompt", "tools"} {
		_, err := tmpl.Render([]Message{{Role: "user", Content: "hi"}},
			Inputs{Variables: map[string]any{name: "x"}})
		if err == nil {
			t.Errorf("%q was accepted as a template variable", name)
			continue
		}
		if !strings.Contains(err.Error(), name) {
			t.Errorf("the refusal for %q does not name it: %v", name, err)
		}
	}
}

// TestVariableRefusalIsStableAcrossRequests pins the ordering.
//
// Two bad names have to report the same one every time, or a client that retries after fixing
// the first sees an error it cannot reproduce.
func TestVariableRefusalIsStableAcrossRequests(t *testing.T) {
	tmpl, err := Parse(`{{ x }}`)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	vars := map[string]any{"messages": 1, "bos_token": 2, "add_generation_prompt": 3}
	var first string
	for range 20 {
		_, err := tmpl.Render(nil, Inputs{Variables: vars})
		if err == nil {
			t.Fatal("two reserved names were accepted")
		}
		if first == "" {
			first = err.Error()
			// Stability is not the whole claim: a message that named no variable would be
			// equally stable and would leave the caller to work out which of the three keys
			// they passed is the reserved one. Measured: it names add_generation_prompt.
			if !strings.Contains(first, "add_generation_prompt") {
				t.Errorf("the refusal %q does not name the reserved variable", first)
			}
			continue
		}
		if err.Error() != first {
			t.Fatalf("the refusal changed between identical calls:\n%s\n%s", first, err.Error())
		}
	}
}

// TestVariableValueRejectsUnrenderableTypes covers the arm that exists so a caller learns.
//
// A struct reaching a template means the caller expected the renderer to know about it, and
// printing it with %v is not that. The error names the type, because "cannot be a template
// variable" alone leaves a reader guessing what would be accepted.
// TestNestedUnrenderableTypeReportsItsPosition covers what wrapVariableErr is for, and what a
// mutation sweep found nothing asserting: with the arm that adds a position replaced by a panic,
// the whole chat suite stayed green.
//
// The distinction matters because a variable's shape is the caller's, not the template's. A bad
// type three levels into a list is reported by the arm below with no idea where it came from
// unless this one adds the path, and "a <something> cannot be a template variable" alone leaves
// the caller searching a request body for which element they got wrong.
func TestNestedUnrenderableTypeReportsItsPosition(t *testing.T) {
	tmpl, err := Parse(`{{ x }}`)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	type notRenderable struct{ A int }
	cases := []struct {
		name string
		vars map[string]any
		want string
		why  string
	}{
		{"inside a list", map[string]any{"x": []any{"ok", notRenderable{1}}}, `element 1`,
			"the index of the bad element, not just the variable name"},
		{"inside an object", map[string]any{"x": map[string]any{"k": notRenderable{1}}}, `field "k"`,
			"the key of the bad field"},
		{"two levels down", map[string]any{"x": []any{[]any{notRenderable{1}}}}, `element 0: element 0`,
			"each level adds its own position, outermost first"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := tmpl.Render(nil, Inputs{Variables: c.vars})
			if err == nil {
				t.Fatal("a nested struct was accepted as a template variable")
			}
			if !strings.Contains(err.Error(), c.want) {
				t.Errorf("error %q does not name %s: %s", err, c.want, c.why)
			}
			// The type still has to be named: the position says where, this says what.
			if !strings.Contains(err.Error(), "notRenderable") {
				t.Errorf("error %q does not name the offending type", err)
			}
		})
	}
}

func TestVariableValueRejectsUnrenderableTypes(t *testing.T) {
	tmpl, err := Parse(`{{ x }}`)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	type notRenderable struct{ A int }
	_, err = tmpl.Render(nil, Inputs{Variables: map[string]any{"x": notRenderable{1}}})
	if err == nil {
		t.Fatal("a struct was accepted as a template variable")
	}
	if !strings.Contains(err.Error(), "notRenderable") {
		t.Errorf("the error does not name the type: %v", err)
	}
	if !strings.Contains(err.Error(), "x") {
		t.Errorf("the error does not name the variable: %v", err)
	}
}

// TestReadsCoversEveryBranch is the property internal/server depends on to refuse a variable.
//
// The answer is static: a name read only in a branch this conversation does not take still
// counts, because the question is about the template rather than about one render.
func TestReadsCoversEveryBranch(t *testing.T) {
	tmpl, err := Parse(`{% if tools %}{{ inside_tools }}{% endif %}{% for m in messages %}{{ m.role }}{% endfor %}`)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if !tmpl.Reads("inside_tools") {
		t.Error("a name read in a branch this render does not take was reported as unread")
	}
	if !tmpl.Reads("messages") {
		t.Error("messages is read by the for loop and was reported as unread")
	}
	if !tmpl.Reads("tools") {
		t.Error("tools is tested by the condition and was reported as unread")
	}
	for _, absent := range []string{"enable_thinking", "loop", "m"} {
		// loop and m are bound by constructs rather than supplied, and a name nothing names is
		// not read. Reporting either as read would let a caller think its value arrived.
		if tmpl.Reads(absent) {
			t.Errorf("%q is not supplied by a caller but Reads reported it", absent)
		}
	}
}

// TestReadsSeesSetExpressions covers the case a naive walk would miss.
//
// {% set x = other %} reads other, even though it writes x. A collector that skipped set nodes
// entirely would report other as unread and a caller's value would be refused for no reason.
func TestReadsSeesSetExpressions(t *testing.T) {
	tmpl, err := Parse(`{% set greeting = prefix + '!' %}{{ greeting }}`)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if !tmpl.Reads("prefix") {
		t.Error("a name read on the right of {% set %} was reported as unread")
	}
	if tmpl.Reads("greeting") {
		t.Error("a name the template assigns to itself was reported as a caller variable")
	}
}

// TestReadsIsFalseForANilTemplate keeps the accessor safe to call through a nil renderer.
func TestReadsIsFalseForANilTemplate(t *testing.T) {
	var tmpl *Template
	if tmpl.Reads("anything") {
		t.Error("a nil Template reported reading a name")
	}
}

// TestReadsSeesFilterArguments covers the gap that made a caller refuse a variable the template
// needed.
//
// filterExpr carries its positional arguments twice: arg holds the first, for the filters that take
// one, and args holds all of them. collectReads walked arg only, so a name in the second or third
// position of selectattr was invisible -- `items | selectattr("a", "equalto", target)` rendered with
// target's value and still reported Reads("target") false. A caller using Reads to refuse a
// variable that would do nothing therefore refused a variable that did something, and the prompt
// lost it with nothing in the output saying why.
//
// All three selectattr positions are checked, because the first one happened to work through arg
// and only the later ones were broken: a test written from the working case would have passed.
func TestReadsSeesFilterArguments(t *testing.T) {
	tmpl, err := Parse(`{{ items | selectattr(attrname, "equalto", target) }}`)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	for _, want := range []string{"items", "attrname", "target"} {
		if !tmpl.Reads(want) {
			t.Errorf("Reads(%q) is false; the template reads it: one as the operand, one as "+
				"selectattr's first argument and one as its third", want)
		}
	}

	// The literal arguments are not names, so nothing else should be reported.
	for _, absent := range []string{"equalto", "a"} {
		if tmpl.Reads(absent) {
			t.Errorf("Reads(%q) is true, but that is a string literal in the template, not a "+
				"variable a caller supplies", absent)
		}
	}
}

// TestVariableDepthBoundIsInclusive pins which side of maxValueDepth the conversion refuses.
//
// The guard reads "more than", so a value nested exactly maxValueDepth levels is converted and
// one level more is refused with the sentinel whose text names the number. A sweep left
// `depth > maxValueDepth` as `>=` alive: the cycle tests reach the guard through a cycle and
// assert only that the walk returns, so the boundary itself was never observed -- and a caller's
// JSON, which cannot contain a cycle, is the only way to stand exactly on it.
func TestVariableDepthBoundIsInclusive(t *testing.T) {
	nested := func(depth int) any {
		var v any = "leaf"
		for range depth {
			v = []any{v}
		}
		return v
	}
	// One level per list opened, counting from zero: the leaf of an n-list value is converted at
	// depth n.
	if _, err := variableValue(nested(maxValueDepth)); err != nil {
		t.Fatalf("a value nested exactly %d levels was refused: %v", maxValueDepth, err)
	}
	_, err := variableValue(nested(maxValueDepth + 1))
	if !errors.Is(err, errVariableTooDeep) {
		t.Fatalf("a value nested %d levels: %v, want the depth sentinel",
			maxValueDepth+1, err)
	}
	if want := fmt.Sprintf("more than %d", maxValueDepth); !strings.Contains(err.Error(), want) {
		t.Errorf("error %q does not name the bound (%q)", err, want)
	}
}

// TestCheckVariablesRefusesReservedNamesAndBadValues covers the pre-render check a caller that
// falls back on render errors uses: it must report the same refusals Render does, without
// rendering, and name the variable in each.
func TestCheckVariablesRefusesReservedNamesAndBadValues(t *testing.T) {
	tmpl, err := Parse(`{{ x }}`)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if err := tmpl.CheckVariables(map[string]any{"x": 1}); err != nil {
		t.Errorf("a good variable was refused: %v", err)
	}
	if err := tmpl.CheckVariables(nil); err != nil {
		t.Errorf("no variables were refused: %v", err)
	}
	for _, name := range []string{"messages", "bos_token", "eos_token", "add_generation_prompt", "tools"} {
		err := tmpl.CheckVariables(map[string]any{name: "x"})
		if err == nil {
			t.Errorf("reserved variable %q was accepted", name)
			continue
		}
		if !strings.Contains(err.Error(), name) {
			t.Errorf("the refusal for %q does not name it: %v", name, err)
		}
		if strings.HasPrefix(err.Error(), "chat:") {
			t.Errorf("the refusal for %q keeps the package prefix: %v", name, err)
		}
	}
	if err := tmpl.CheckVariables(map[string]any{"x": make(chan int)}); err == nil {
		t.Error("an unrenderable value was accepted")
	}
}
