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
