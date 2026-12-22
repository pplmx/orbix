package engine

import (
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
)

// TestRenderWithRefusesAVariableTheTemplateNeverReads covers the second refusal RenderWith makes.
//
// The first -- variables on a model with no template -- is reached through the HTTP layer and
// fails there. This one needs a model that *has* a template and a variable that template does not
// mention, and nothing exercised it: it is 0% both in this package and across the repository.
//
// The refusal is what makes chat_template_kwargs safe to accept from a caller. Without it a
// request setting enable_thinking against a template that never reads it would render the default
// branch and answer normally, with nothing saying the switch was ignored.
func TestRenderWithRefusesAVariableTheTemplateNeverReads(t *testing.T) {
	// A template that reads messages and nothing else.
	path := gguftest.Model{
		NoEOS:      true,
		ContextLen: 128,
		ChatTemplate: `{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}
{% endfor %}`,
	}.Write(t, t.TempDir())

	f, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	turns := []Turn{{Role: "user", Text: "hi"}}

	// A variable the template does read is fine to set.
	if _, err := r.RenderWith(turns, map[string]any{"enable_thinking": false}); err == nil {
		t.Fatal("setting a variable no template reads was accepted")
	} else if !strings.Contains(err.Error(), "enable_thinking") {
		t.Errorf("error %q does not name the variable", err)
	}

	// And with no variables it renders, so the refusal above is about the variable rather than
	// about the template being unusable.
	if out, err := r.RenderWith(turns, nil); err != nil {
		t.Fatalf("RenderWith with no variables: %v", err)
	} else if out == "" {
		t.Error("rendered nothing")
	}
}

// TestRenderWithRefusesAReservedVariable covers the names the template package owns.
//
// RenderConversation treats a template's render error as a fallback to the neutral transcript,
// so a reserved variable (messages, tools, bos_token, ...) was answered 200 with the fallback
// and the log as its only trace -- a setting the caller asked for that never reached the prompt.
// The check must run before the render, as a refusal, and it must name the variable.
func TestRenderWithRefusesAReservedVariable(t *testing.T) {
	// The template reads every reserved name, so the "never reads" guard cannot answer first.
	path := gguftest.Model{
		NoEOS:      true,
		ContextLen: 128,
		ChatTemplate: `{{ messages|length }}{{ bos_token }}{{ eos_token }}` +
			`{{ add_generation_prompt }}{% if tools %}T{% endif %}`,
	}.Write(t, t.TempDir())
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	turns := []Turn{{Role: "user", Text: "hi"}}
	for _, name := range []string{"messages", "bos_token", "eos_token", "add_generation_prompt", "tools"} {
		_, err := r.RenderWith(turns, map[string]any{name: "x"})
		if err == nil {
			t.Errorf("%q was accepted as a template variable", name)
			continue
		}
		if !strings.Contains(err.Error(), name) {
			t.Errorf("the refusal for %q does not name it: %v", name, err)
		}
		if r.FallbackReason() != "" {
			t.Errorf("the reserved variable %q fell back to the neutral transcript instead of "+
				"refusing: %q", name, r.FallbackReason())
		}
	}
}
