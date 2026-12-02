package main

import (
	"testing"

	"github.com/pplmx/orbix/internal/engine"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
)

func TestChatFormatNote(t *testing.T) {
	// A template this project parses: the model's own format is in use.
	good := gguftest.Model{ChatTemplate: `{% for m in messages %}{{ m.content }}{% endfor %}`}.
		Write(t, t.TempDir())
	// A template that parses but cannot render this probe conversation, so the renderer
	// reports a reason and UsesModelTemplate turns false.
	bad := gguftest.Model{ChatTemplate: `{{ messages[99].content }}`}.Write(t, t.TempDir())
	// No template at all.
	none := gguftest.Model{}.Write(t, t.TempDir())
	// A template that does not parse. This is the third way into the neutral transcript and it
	// was the one the table did not have, even though it is how every published template outside
	// the subset arrives -- Qwen3.5-0.8B's `{% macro render_content %}` is the live example.
	unparsable := gguftest.Model{ChatTemplate: `{% macro m() %}x{% endmacro %}{{ m() }}`}.
		Write(t, t.TempDir())

	open := func(path string) *gguf.File {
		t.Helper()
		f, err := gguf.Open(path)
		if err != nil {
			t.Fatalf("gguf.Open(%s): %v", path, err)
		}
		return f
	}

	for _, c := range []struct{ name, path, want string }{
		{"model template", good, "chat:       model template"},
		{"no template", none, "chat:       neutral transcript (the model declares no tokenizer.chat_template)"},
		{"render failure", bad, "chat:       neutral transcript (render: chat: index 99 outside a sequence of 1)"},
		// Both halves matter. The parser's own message names the construct and its offset, which
		// is what a reader needs to know whether the model can be served at all; the appended
		// sentence says what it costs. A banner carrying only the first reads as a bug report
		// about the parser rather than as "this model is running on a format it was not trained
		// for".
		{"parse failure", unparsable, "chat:       neutral transcript (chat: unsupported template " +
			"statement \"macro\" at offset 0 (this template uses a construct outside the supported " +
			"Jinja subset, so prompts use a neutral transcript instead of the model's own format))"},
	} {
		t.Run(c.name, func(t *testing.T) {
			r, err := engine.NewChatRenderer(open(c.path))
			if err != nil {
				t.Fatalf("NewChatRenderer: %v", err)
			}
			// fallbackReason is only set by a failed render, which is what the startup probe
			// does: render one throwaway conversation. Without this the render-failure case
			// reports the model's template as usable.
			_ = r.Render([]engine.Turn{{Role: "user", Text: "hi"}})
			if got := chatFormatNote(r); got != c.want {
				t.Errorf("banner =\n  %q\nwant\n  %q", got, c.want)
			}
		})
	}
}
