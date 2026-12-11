package server

import (
	"strings"
	"testing"
)

// FuzzParseToolCallsSpans drives the text scanner with arbitrary bytes and checks the invariants
// a caller of parseToolCallsSpans relies on.
//
// The text is the model's, not the caller's: a checkpoint can emit anything, and this scanner
// cuts spans out of it by index arithmetic. A span that runs past the end, overlaps its
// neighbour, or does not correspond to the prose returned would misalign every logprob the
// response maps back to its text, which is worse than a crash because it looks right.
//
// The invariants are the ones the function's own comment states: the spans are in reply order,
// inside the text, and concatenating them gives the prose. The no-call case has its own comment
// in the code ("a reply with no calls keeps its text exactly"), so it is asserted too.
func FuzzParseToolCallsSpans(f *testing.F) {
	for _, s := range []string{
		``, `hi`, `<tool_call>{"name":"f"}</tool_call>`,
		`a<tool_call>{"name":"f"}</tool_call>b`,
		`<tool_call>bad</tool_call>`, `a<tool_call>{"name":"f"}`,
		`<tool_call></tool_call><tool_call></tool_call>`,
		`pre<tool_call>{"name":"f"}</tool_call>tail`,
		`<tool_call>{"name":"f","arguments":{}}</tool_call><tool_call>{"name":"g"}</tool_call>`,
	} {
		f.Add(s)
	}

	f.Fuzz(func(t *testing.T, text string) {
		prose, calls, spans := parseToolCallsSpans(text)

		if len(calls) == 0 {
			if prose != text {
				t.Fatalf("no calls found, so the text has to come back unchanged: %q became %q",
					text, prose)
			}
			if len(spans) != 1 || spans[0].start != 0 || spans[0].end != len(text) {
				t.Fatalf("no calls found, so the one span has to cover the text: %v for %q",
					spans, text)
			}
			return
		}

		var joined strings.Builder
		prevEnd := 0
		for i, sp := range spans {
			if sp.start < 0 || sp.end < sp.start || sp.end > len(text) {
				t.Fatalf("span %d of %v is outside %q (length %d)", i, spans, text, len(text))
			}
			if sp.start < prevEnd {
				t.Fatalf("span %d of %v starts before the previous one ends: the spans are not "+
					"in reply order", i, spans)
			}
			prevEnd = sp.end
			joined.WriteString(text[sp.start:sp.end])
		}
		if joined.String() != prose {
			t.Fatalf("the spans %v of %q concatenate to %q, but the prose is %q", spans, text,
				joined.String(), prose)
		}
	})
}
