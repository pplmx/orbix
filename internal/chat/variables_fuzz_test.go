package chat

import (
	"encoding/json"
	"testing"
)

// FuzzVariablesFromJSON checks that any JSON value a caller can put in chat_template_kwargs is
// safe to hand to a template.
//
// The request field is decoded into map[string]any, so the values reaching the renderer are the
// ones encoding/json produces: float64 numbers, strings, booleans, null, and arbitrarily nested
// lists and objects. The renderer converts them itself, with a depth limit, and then a template
// does whatever it likes with the result -- printing, taking a length, iterating, slicing,
// filtering. A panic anywhere in that path ends a request goroutine, and the caller who could
// reach it is any client that sends the member.
//
// The templates are the shapes the published ones actually use on a caller variable. A value the
// renderer refuses is a fine answer; the failure this looks for is the one that is not an answer
// at all.
func FuzzVariablesFromJSON(f *testing.F) {
	for _, s := range []string{
		`3`, `3.0`, `-0.0`, `1e308`, `true`, `null`, `"text"`, `""`,
		`[1,2,3]`, `[]`, `{"a":1}`, `{}`, `[[[[[[[[[[1]]]]]]]]]]`,
		`{"a":{"b":{"c":{"d":{"e":1}}}}}`,
	} {
		f.Add(s)
	}

	sources := []string{
		`{{ x }}`,
		`{{ x|length }}`,
		`{{ x|string }}`,
		`{{ x|tojson }}`,
		`{% if x %}yes{% else %}no{% endif %}`,
		`{% for i in x %}{{ i }}{% endfor %}`,
		`{{ x[0] }}`,
		`{{ x.nonexistent }}`,
	}

	f.Fuzz(func(t *testing.T, raw string) {
		var v any
		if err := json.Unmarshal([]byte(raw), &v); err != nil {
			return // not a JSON value: the request decoder refuses it before this point
		}
		for _, src := range sources {
			tmpl, err := Parse(src)
			if err != nil {
				t.Fatalf("Parse(%q) = %v: the fuzz corpus's templates have to parse", src, err)
			}
			// The answer is not asserted: whether a template may print a list or index a string
			// is the renderer's decision. Reaching the end of this call is the property.
			_, _ = tmpl.Render(nil, Inputs{Variables: map[string]any{"x": v}})
		}
	})
}
