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
