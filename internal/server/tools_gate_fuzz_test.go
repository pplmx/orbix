package server

import (
	"strings"
	"testing"
)

// FuzzToolCallGateChunkInvariance checks the property the tool-call gate's doc comment states in
// so many words: "the same reply pushed whole and pushed a byte at a time must release the same
// bytes in the same order".
//
// That is what makes a streamed tool reply identical to the blocking one. The gate holds a tail
// that could be the opening marker, and everything between matched markers, so a chunking bug
// shows up as a marker split across chunks leaking into the client's content, or a call's bytes
// surviving because the closing marker arrived in a later push. The whole text in one push is the
// reference: it is the shape the blocking path's parser sees.
//
// dropped is asserted too, not just the released text: it is what tells the logprob reader that
// a withheld token is gone rather than merely later, and a chunked run that dropped different
// bytes would describe a different reply.
func FuzzToolCallGateChunkInvariance(f *testing.F) {
	f.Add("plain text with < and > in it", 3)
	f.Add(`x <tool_call>{"name":"f"}</tool_call> y`, 4)
	f.Add(`<tool_call>{"name":"f"}</tool_call>`, 1)
	f.Add(`a<tool_call>bad</tool_call>b`, 2)
	f.Add(`<tool_call>{"name":"f"`, 1)
	f.Add(`<<tool_call>{"name":"f"}</tool_call>`, 7)
	f.Add(``, 1)

	f.Fuzz(func(t *testing.T, text string, chunk int) {
		whole := &toolCallGate{}
		var want strings.Builder
		want.WriteString(whole.push(text))
		want.WriteString(whole.flush())

		step := max(chunk, 1)
		streamed := &toolCallGate{}
		var got strings.Builder
		for i := 0; i < len(text); i += step {
			got.WriteString(streamed.push(text[i:min(i+step, len(text))]))
		}
		got.WriteString(streamed.flush())

		if got.String() != want.String() {
			t.Fatalf("chunks of %d over %q released %q, but one push released %q", step, text,
				got.String(), want.String())
		}
		if streamed.dropped != whole.dropped {
			t.Fatalf("chunks of %d over %q dropped %d bytes, one push dropped %d", step, text,
				streamed.dropped, whole.dropped)
		}
	})
}

// FuzzToolCallGateAgreesWithTheParser checks the two facts that make a streamed tool reply the same
// reply as the blocking one, for arbitrary text.
//
// The first is what the gate releases: everything that is not part of a call, in the order it
// appears. It is compared with parseToolCalls' prose after trimming both ends, because the two
// paths handle the reply's outer whitespace differently today -- the blocking path trims the
// concatenated prose, while the gate releases the bytes as they arrive. That difference is
// whitespace only and reaches a caller as a leading or trailing space in the content; comparing the
// trimmed strings keeps the assertion on the part that must hold, and a fix to either side will not
// have to change this test.
//
// The second is whether a call was found at all: the gate withholds bytes for exactly the marker
// pairs decodeToolCall accepts, so dropped > 0 has to agree with the parser reporting a call.
// A disagreement there would stream prose where the blocking body reports tool_calls, or drop text
// the parser considers prose.
func FuzzToolCallGateAgreesWithTheParser(f *testing.F) {
	f.Add(`hi <tool_call>{"name":"f"}</tool_call> tail`)
	f.Add(`  leading <tool_call>{"name":"f"}</tool_call>`)
	f.Add(`<tool_call>{"name":"f"}</tool_call>`)
	f.Add(`a <tool_call>{not json}</tool_call> b`)
	f.Add(`a <tool_call>{"name":"f"`)
	f.Add(`<<tool_call>{"name":"f"}</tool_call>>`)
	f.Add(`Use <tool_call> like this.`)
	f.Add(``)

	f.Fuzz(func(t *testing.T, text string) {
		prose, calls := parseToolCalls(text)

		g := &toolCallGate{}
		released := g.push(text) + g.flush()

		if len(calls) == 0 {
			// No call found: the parser returns the text untouched, and so must the gate.
			if released != text {
				t.Fatalf("no call in %q, so the gate had to release all of it, but it released %q",
					text, released)
			}
		} else if got := strings.TrimSpace(released); got != prose {
			t.Fatalf("the gate released %q (trimmed %q), but the parser's prose is %q for %q",
				released, got, prose, text)
		}
		if found := g.dropped > 0; found != (len(calls) > 0) {
			t.Fatalf("the gate dropped %d bytes (found a call: %v), but the parser found %d "+
				"calls in %q", g.dropped, found, len(calls), text)
		}
	})
}
