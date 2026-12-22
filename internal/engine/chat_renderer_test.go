package engine

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"sync"
	"testing"
	"unicode/utf8"

	"github.com/pplmx/orbix/internal/gguf"
)

// kvPair is one metadata entry for buildFileWithMeta.
type kvPair struct {
	name string
	kind gguf.ValueType
	str  string
	num  int
	strs []string
}

// buildFileWithMeta assembles a GGUF carrying only metadata, which is all a
// ChatRenderer reads.
func buildFileWithMeta(kvs []kvPair) *gguf.File {
	var b bytes.Buffer
	b.WriteString(gguf.Magic)
	putU32 := func(v uint32) {
		var tmp [4]byte
		binary.LittleEndian.PutUint32(tmp[:], v)
		b.Write(tmp[:])
	}
	putU64 := func(v uint64) {
		var tmp [8]byte
		binary.LittleEndian.PutUint64(tmp[:], v)
		b.Write(tmp[:])
	}
	str := func(s string) {
		putU64(uint64(len(s)))
		b.WriteString(s)
	}
	putU32(gguf.Version)
	putU64(0) // tensors
	putU64(uint64(len(kvs)))
	for _, kv := range kvs {
		str(kv.name)
		putU32(uint32(kv.kind))
		switch kv.kind {
		case gguf.TypeString:
			str(kv.str)
		case gguf.TypeInt32, gguf.TypeUint32:
			putU32(uint32(kv.num))
		case gguf.TypeArray:
			putU32(uint32(gguf.TypeString))
			putU64(uint64(len(kv.strs)))
			for _, s := range kv.strs {
				str(s)
			}
		}
	}
	f, err := gguf.Read(bytes.NewReader(b.Bytes()))
	if err != nil {
		panic(err)
	}
	return f
}

// TestChatRendererFallsBackWithoutTemplate checks the common case: a base model has no
// chat format, so the renderer must produce the neutral transcript and say why.
func TestChatRendererFallsBackWithoutTemplate(t *testing.T) {
	f := buildFileWithMeta(nil)
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	if r.UsesModelTemplate() {
		t.Error("UsesModelTemplate = true for a file with no template")
	}
	if r.FallbackReason() == "" {
		t.Error("FallbackReason is empty; a fallback must say why")
	}
	got := r.Render([]Turn{{Role: "user", Text: "hi"}})
	if !strings.Contains(got, "User: hi") {
		t.Errorf("neutral transcript = %q", got)
	}
}

// TestChatRendererFallsBackOnUnsupportedTemplate is the property that keeps an
// unsupported checkpoint usable: an unparseable template does not fail, it degrades to
// the neutral transcript with the reason recorded.
func TestChatRendererFallsBackOnUnsupportedTemplate(t *testing.T) {
	f := buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString, str: "{% macro x() %}{% endmacro %}"},
	})
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	if r.UsesModelTemplate() {
		t.Error("UsesModelTemplate = true for an unparseable template")
	}
	if !strings.Contains(r.FallbackReason(), "macro") {
		t.Errorf("FallbackReason = %q, want it to name the unsupported construct", r.FallbackReason())
	}
	// And it has to say what the fallback costs, not only which construct was at fault. The
	// parser's message is about its own grammar; an operator reading it in the startup banner
	// needs to know the server still answers, in a format the model was not trained on.
	//
	// Measured on Qwen3-0.6B's template, which uses namespace(...): under the neutral
	// transcript the model answered a question correctly and then went on inventing turns.
	if !strings.Contains(r.FallbackReason(), "neutral transcript") {
		t.Errorf("FallbackReason = %q, want it to say what the fallback means for the prompt",
			r.FallbackReason())
	}
}

// TestChatRendererUsesModelTemplate checks the happy path end to end, including that the
// BOS piece is interpolated as text rather than as an id.
func TestChatRendererUsesModelTemplate(t *testing.T) {
	tmpl := `{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}{{ bos_token }}`
	f := buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString, str: tmpl},
		{name: "tokenizer.ggml.bos_token_id", kind: gguf.TypeUint32, num: 1},
		{name: "tokenizer.ggml.tokens", kind: gguf.TypeArray, strs: []string{"<unk>", "<s>"}},
	})
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	if !r.UsesModelTemplate() {
		t.Fatalf("UsesModelTemplate = false: %s", r.FallbackReason())
	}
	got := r.Render([]Turn{{Role: "user", Text: "hi"}})
	if want := "[user:hi]<s>"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

// TestChatRendererRenderFailureFallsBack checks that a template which compiles but fails
// on this conversation still yields a prompt, so a request never stalls on a template
// bug.
func TestChatRendererRenderFailureFallsBack(t *testing.T) {
	// messages[1] does not exist for a one-turn conversation.
	f := buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString, str: `{{ messages[1].content }}`},
	})
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	got := r.Render([]Turn{{Role: "user", Text: "hi"}})
	if !strings.Contains(got, "User: hi") {
		t.Errorf("got %q, want the neutral transcript", got)
	}
}

// TestNilChatRendererUsesNeutral makes the nil case explicit, since the server's Config
// defaults to nil and must keep working.
func TestNilChatRendererUsesNeutral(t *testing.T) {
	var r *ChatRenderer
	got := r.Render([]Turn{{Role: "user", Text: "hi"}})
	if got != RenderChatPrompt([]Turn{{Role: "user", Text: "hi"}}) {
		t.Errorf("nil renderer produced %q", got)
	}
}

// TestChatRendererReportsARenderFailure checks the case between the two the file already
// covers: a template that compiles but cannot render a particular conversation.
//
// Falling back is right -- the session stays usable -- but the renderer used to fall back
// silently, so UsesModelTemplate stayed true and the caller reported the model's own format
// while every prompt was the neutral transcript. Qwen2's template did exactly this: it reads
// message.tool_calls, the field was missing, and a two-turn conversation came out in the
// neutral format with "Human:" in it and nothing to suggest why.
func TestChatRendererReportsARenderFailure(t *testing.T) {
	// Parses, but fails to render: for over a name that is not a sequence. A missing
	// map field is empty rather than an error, so it would not do here.
	const src = `{%- for x in bos_token %}{{ x }}{%- endfor %}`
	f := buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString, str: src},
	})
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	if !r.UsesModelTemplate() {
		t.Fatalf("the template compiled, so it should be in use before rendering: %s",
			r.FallbackReason())
	}

	out := r.Render([]Turn{{Role: "user", Text: "hi"}})
	if !strings.Contains(out, "User: hi") {
		t.Errorf("the fallback did not produce a neutral transcript: %q", out)
	}

	if r.UsesModelTemplate() {
		t.Error("after a render failure the template is still reported as in use")
	}
	if r.FallbackReason() == "" {
		t.Error("no reason was recorded for the render failure")
	}
}

// TestChatRendererClearsARenderFailureWhenTheTemplateRenders pins the state to the most
// recent render.
//
// A template can fail on one conversation and render the next: `{{ messages[1].content }}`
// fails on a one-message conversation and renders a two-message one. The failure used to be
// recorded forever, so after the success UsesModelTemplate still said false and
// FallbackReason still carried the old error -- a caller reading them after a successful
// turn reported a fallback that did not happen. Both now track the latest render.
func TestChatRendererClearsARenderFailureWhenTheTemplateRenders(t *testing.T) {
	f := buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString, str: `{{ messages[1].content }}`},
	})
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	one := []Turn{{Role: "user", Text: "hi"}}
	two := []Turn{{Role: "user", Text: "hi"}, {Role: "assistant", Text: "there"}}

	out, err := r.RenderConversation(one, nil, nil)
	if err != nil {
		t.Fatalf("RenderConversation(one): %v", err)
	}
	if out != RenderChatPrompt(one) {
		t.Errorf("failed render = %q, want the neutral transcript", out)
	}
	if r.UsesModelTemplate() {
		t.Error("UsesModelTemplate = true after a render failure")
	}
	if r.FallbackReason() == "" {
		t.Error("FallbackReason is empty after a render failure")
	}

	out, err = r.RenderConversation(two, nil, nil)
	if err != nil {
		t.Fatalf("RenderConversation(two): %v", err)
	}
	if out != "there" {
		t.Errorf("successful render = %q, want the template's own output %q", out, "there")
	}
	if !r.UsesModelTemplate() {
		t.Errorf("UsesModelTemplate = false after a successful render: %s", r.FallbackReason())
	}
	if reason := r.FallbackReason(); reason != "" {
		t.Errorf("FallbackReason = %q after a successful render, want empty", reason)
	}

	// And a later failure is recorded again.
	if _, err := r.RenderConversation(one, nil, nil); err != nil {
		t.Fatalf("RenderConversation(one) again: %v", err)
	}
	if r.UsesModelTemplate() || r.FallbackReason() == "" {
		t.Errorf("after a second failure UsesModelTemplate=%v FallbackReason=%q",
			r.UsesModelTemplate(), r.FallbackReason())
	}
}

// TestChatRendererHasTemplateSeparatesTheTwoFallbacks pins the pair the REPL needs.
// TestChatRendererHasTemplateSeparatesTheTwoFallbacks pins the pair the REPL needs.
//
// UsesModelTemplate answers "is the template in use", which is false both for a model that
// declared no template and for one whose template failed on this conversation. HasTemplate
// answers "was there a template at all", which distinguishes them. The REPL needs the
// difference to decide whether a fallback is news: a model with no template already said so in
// its banner, so announcing a render-time failure on every turn of such a session describes
// something that never happened.
func TestChatRendererHasTemplateSeparatesTheTwoFallbacks(t *testing.T) {
	t.Run("no template declared", func(t *testing.T) {
		f := buildFileWithMeta(nil)
		r, err := NewChatRenderer(f)
		if err != nil {
			t.Fatalf("NewChatRenderer: %v", err)
		}
		if r.HasTemplate() {
			t.Error("HasTemplate = true for a file that declares no template")
		}
		if r.UsesModelTemplate() {
			t.Error("UsesModelTemplate = true for a file that declares no template")
		}
		// Both false: nothing to report, which is what makes this case quiet.
	})

	t.Run("template fails to render", func(t *testing.T) {
		// Parses, then fails: iterating bos_token, which is not a sequence.
		const src = `{%- for x in bos_token %}{{ x }}{%- endfor %}`
		f := buildFileWithMeta([]kvPair{
			{name: "tokenizer.chat_template", kind: gguf.TypeString, str: src},
		})
		r, err := NewChatRenderer(f)
		if err != nil {
			t.Fatalf("NewChatRenderer: %v", err)
		}
		r.Render([]Turn{{Role: "user", Text: "hi"}})
		if !r.HasTemplate() {
			t.Error("HasTemplate = false, but the file did declare a template that parsed")
		}
		if r.UsesModelTemplate() {
			t.Error("UsesModelTemplate = true after the render failed")
		}
		// HasTemplate true and UsesModelTemplate false: this is the pair the REPL reports.
	})
}

// TestChatRendererDefaultsAnEmptyRoleToUser pins the substitution Render makes before the
// template sees the turn.
//
// Both renderers map "" to "user" -- RenderChatPrompt does it inline and this one does it
// while building the message list -- so the template never sees an empty role. Worth pinning
// because a template that branches on the role would otherwise fall into its else arm and
// render an unattributed turn as something other than the user's, which is a difference no
// percentage of ordinary conversations would show.
func TestChatRendererDefaultsAnEmptyRoleToUser(t *testing.T) {
	// The else arm is what an empty role would hit if the substitution did not happen.
	const src = `{% for m in messages %}{% if m.role == "user" %}U:{% else %}O:{% endif %}{{ m.content }}{% endfor %}`
	f := buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString, str: src},
	})
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	if got, want := r.Render([]Turn{{Role: "", Text: "hi"}}), "U:hi"; got != want {
		t.Errorf("Render with an empty role = %q, want %q: the role must reach the template "+
			"as \"user\"", got, want)
	}
	// The neutral transcript makes the same substitution, so the two agree.
	if got, want := RenderChatPrompt([]Turn{{Role: "", Text: "hi"}}), "User: hi\nAssistant:"; got != want {
		t.Errorf("RenderChatPrompt with an empty role = %q, want %q", got, want)
	}
}

// TestSpecialPieceTextEmptyPaths covers the two guards in specialPieceText.
//
// It looks a token id up in the vocabulary because a template interpolates bos_token as
// text, and a file can name an id that its own vocabulary does not contain -- a truncated
// file, or one converted with a different tokenizer. Returning "" is what keeps that from
// panicking during a render, and "" is also what a template sees when the key is absent
// entirely, so the two paths have to agree.
func TestSpecialPieceTextEmptyPaths(t *testing.T) {
	t.Run("key absent", func(t *testing.T) {
		f := buildFileWithMeta([]kvPair{
			{name: "tokenizer.ggml.tokens", kind: gguf.TypeArray, strs: []string{"<s>", "</s>"}},
		})
		if got, err := specialPieceText(f, "tokenizer.ggml.bos_token_id"); err != nil || got != "" {
			t.Errorf("specialPieceText without the key = %q, %v, want empty and nil", got, err)
		}
	})

	t.Run("id past the vocabulary", func(t *testing.T) {
		f := buildFileWithMeta([]kvPair{
			{name: "tokenizer.ggml.tokens", kind: gguf.TypeArray, strs: []string{"<s>", "</s>"}},
			{name: "tokenizer.ggml.bos_token_id", kind: gguf.TypeUint32, num: 99},
		})
		if got, err := specialPieceText(f, "tokenizer.ggml.bos_token_id"); err != nil || got != "" {
			t.Errorf("specialPieceText for id 99 of 2 = %q, %v, want empty and nil", got, err)
		}
	})

	t.Run("vocabulary absent", func(t *testing.T) {
		f := buildFileWithMeta([]kvPair{
			{name: "tokenizer.ggml.bos_token_id", kind: gguf.TypeUint32, num: 0},
		})
		if got, err := specialPieceText(f, "tokenizer.ggml.bos_token_id"); err != nil || got != "" {
			t.Errorf("specialPieceText without a vocabulary = %q, %v, want empty and nil", got, err)
		}
	})

	t.Run("normal", func(t *testing.T) {
		f := buildFileWithMeta([]kvPair{
			{name: "tokenizer.ggml.tokens", kind: gguf.TypeArray, strs: []string{"<s>", "</s>"}},
			{name: "tokenizer.ggml.bos_token_id", kind: gguf.TypeUint32, num: 0},
		})
		if got, err := specialPieceText(f, "tokenizer.ggml.bos_token_id"); err != nil || got != "<s>" {
			t.Errorf("specialPieceText for id 0 = %q, %v, want %q and nil", got, err, "<s>")
		}
	})
}

// TestSpecialPieceTextRejectsOutOfRangeID covers a present special-token id outside the int32
// range. The loader and the tokenizer both refuse such a value, but the renderer silently
// returned "" for a negative id and for one past MaxInt32, which a template reads as "no
// special token" rather than as a corrupt key.
func TestSpecialPieceTextRejectsOutOfRangeID(t *testing.T) {
	for _, key := range []string{
		"tokenizer.ggml.bos_token_id",
		"tokenizer.ggml.eos_token_id",
	} {
		for _, value := range []int64{-1, math.MaxInt32 + 1} {
			t.Run(fmt.Sprintf("%s=%d", key, value), func(t *testing.T) {
				f := buildFileWithMeta([]kvPair{
					{name: "tokenizer.ggml.tokens", kind: gguf.TypeArray, strs: []string{"<s>", "</s>"}},
				})
				f.Metadata[key] = gguf.Value{Type: gguf.TypeInt64, Int: value}
				_, err := specialPieceText(f, key)
				if err == nil {
					t.Fatalf("specialPieceText accepted %s = %d", key, value)
				}
				for _, want := range []string{key, strconv.FormatInt(value, 10), strconv.Itoa(math.MaxInt32)} {
					if !strings.Contains(err.Error(), want) {
						t.Errorf("error %q does not name %q", err, want)
					}
				}
			})
		}
	}
}

// TestNewChatRendererRejectsWrongTypedMetadata covers the tokenizer keys the renderer reads.
//
// A non-string tokenizer.chat_template used to read as "no template", and a string bos/eos id or
// tokens array as an absent piece: the renderer quietly fell back or rendered blank special
// tokens, hiding a corrupt file. Each bad value now names the key, its stored type and value and
// the type the renderer needs.
func TestNewChatRendererRejectsWrongTypedMetadata(t *testing.T) {
	t.Run("template as an array", func(t *testing.T) {
		_, err := NewChatRenderer(buildFileWithMeta([]kvPair{
			{name: "tokenizer.chat_template", kind: gguf.TypeArray, strs: []string{"{{ x }}"}},
		}))
		if err == nil {
			t.Fatal("NewChatRenderer accepted a non-string tokenizer.chat_template")
		}
		for _, want := range []string{"tokenizer.chat_template", "array", "string"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not name %q", err, want)
			}
		}
	})

	t.Run("bos id as a string", func(t *testing.T) {
		_, err := NewChatRenderer(buildFileWithMeta([]kvPair{
			{name: "tokenizer.ggml.tokens", kind: gguf.TypeArray, strs: []string{"<s>", "</s>"}},
			{name: "tokenizer.ggml.bos_token_id", kind: gguf.TypeString, str: "zero"},
		}))
		if err == nil {
			t.Fatal("NewChatRenderer accepted a string bos_token_id")
		}
		for _, want := range []string{"tokenizer.ggml.bos_token_id", "string", "zero", "int"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not name %q", err, want)
			}
		}
	})

	t.Run("tokens as a string", func(t *testing.T) {
		_, err := NewChatRenderer(buildFileWithMeta([]kvPair{
			{name: "tokenizer.ggml.tokens", kind: gguf.TypeString, str: "not-a-vocabulary"},
			{name: "tokenizer.ggml.bos_token_id", kind: gguf.TypeUint32, num: 0},
		}))
		if err == nil {
			t.Fatal("NewChatRenderer accepted a string tokenizer.ggml.tokens")
		}
		for _, want := range []string{"tokenizer.ggml.tokens", "string", "[]string"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not name %q", err, want)
			}
		}
	})

	// A well-formed file still loads: the refusal is about the stored types, not about reading
	// these keys at all.
	if _, err := NewChatRenderer(buildFileWithMeta([]kvPair{
		{name: "tokenizer.ggml.tokens", kind: gguf.TypeArray, strs: []string{"<s>", "</s>"}},
		{name: "tokenizer.ggml.bos_token_id", kind: gguf.TypeUint32, num: 0},
		{name: "tokenizer.chat_template", kind: gguf.TypeString, str: "{{ messages[0].content }}"},
	})); err != nil {
		t.Fatalf("NewChatRenderer refused a well-formed file: %v", err)
	}
}

// TestNilChatRendererPredicates covers the three predicates on a nil renderer.
//
// The server's Config defaults to a nil ChatRenderer and must keep working, which is why
// Render has a nil test. The predicates matter for the same reason and on a different path:
// the REPL asks HasTemplate and UsesModelTemplate on every turn to decide whether a fallback
// is worth announcing, and a nil dereference there would be a panic on a configuration the
// package documents as supported.
func TestNilChatRendererPredicates(t *testing.T) {
	var r *ChatRenderer
	if got := r.FallbackReason(); got != "" {
		t.Errorf("FallbackReason on a nil renderer = %q, want empty", got)
	}
	if r.HasTemplate() {
		t.Error("HasTemplate on a nil renderer = true, want false")
	}
	if r.UsesModelTemplate() {
		t.Error("UsesModelTemplate on a nil renderer = true, want false")
	}
	// Empty rather than a message: a nil renderer is not in a fallback, it is absent, and
	// the REPL only prints a reason when HasTemplate says a template exists.
}

// TestRenderConversationCarriesToolsAndCalls covers what RenderWith cannot express: a request
// that declares tools, and a conversation whose assistant turn carries a call.
//
// The template is a miniature of Qwen2.5's, whose tool branch prints the signatures and whose
// assistant branch prints the call back, including the `{% set %}` rebind that distinguishes this
// package's scoping from Jinja2's until the previous commit. What matters here is the plumbing:
// Parameters reaches the template verbatim, and a call's Arguments are not trimmed or re-encoded
// on the way in.
func TestRenderConversationCarriesToolsAndCalls(t *testing.T) {
	const tmpl = `{%- if tools %}<tools>{% for t in tools %}{{ t | tojson }}{% endfor %}</tools>{% endif %}` +
		`{%- for m in messages %}[{{ m.role }}{% if m.tool_calls %}` +
		`{%- for tc in m.tool_calls %}{% if tc.function is defined %}{% set tc = tc.function %}{% endif %}` +
		`{name:{{ tc.name }},args:{{ tc.arguments | tojson }}}{% endfor %}{% endif %}]{% endfor %}`
	f := buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString, str: tmpl},
	})
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	const params = `{"type": "object"}`
	got, err := r.RenderConversation(
		[]Turn{
			{Role: "user", Text: "weather?"},
			{Role: "assistant", Text: "  ", ToolCalls: []ToolCall{{
				ID: "call_1", Name: "get_weather", Arguments: `{"city": "Paris"}`,
			}}},
		},
		[]ToolSpec{{Name: "get_weather", Description: "look it up", Parameters: params}},
		nil)
	if err != nil {
		t.Fatalf("RenderConversation: %v", err)
	}
	// The assistant turn's Text is trimmed to empty, which is why the call follows its role
	// directly. The call itself survives with its arguments intact.
	want := `<tools>{"function": {"description": "look it up", "name": "get_weather", "parameters": ` +
		params + `}, "type": "function"}</tools>` +
		`[user]` +
		`[assistant{name:get_weather,args:{"city": "Paris"}}]`
	if got != want {
		t.Errorf("prompt =\n%q\nwant\n%q", got, want)
	}
}

// TestRenderConversationRefusesToolsWithoutATemplate is the refusal that keeps a declared tool
// from being silently dropped: a model whose template this project cannot evaluate has nowhere to
// print the signatures, and answering anyway would be the failure the server refuses everywhere
// else -- a reply that looks like an answer to a request that was never made.
func TestRenderConversationRefusesToolsWithoutATemplate(t *testing.T) {
	f := buildFileWithMeta([]kvPair{
		// A construct outside the supported subset, so the renderer falls back.
		{name: "tokenizer.chat_template", kind: gguf.TypeString, str: `{% macro m() %}x{% endmacro %}`},
	})
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	_, err = r.RenderConversation([]Turn{{Role: "user", Text: "hi"}},
		[]ToolSpec{{Name: "f"}}, nil)
	if err == nil {
		t.Fatal("tools were accepted by a model with no usable template")
	}
	if !strings.Contains(err.Error(), "no chat template") {
		t.Errorf("error %q does not say the model has no usable template", err)
	}
	// Without tools the same renderer still answers, so the refusal is about the tools.
	if _, err := r.RenderConversation([]Turn{{Role: "user", Text: "hi"}}, nil, nil); err != nil {
		t.Errorf("a conversation without tools was refused: %v", err)
	}
}

// TestChatRendererRefusesABOSIdPastTheVocabulary covers the bound on the id lookup.
//
// A GGUF file supplies bos_token_id and the token list, so the two can disagree -- a truncated
// conversion, a hand-edited file, a vocabulary written by a tool that counted differently. The
// lookup is `id >= len(pieces)`, and as `>` an id equal to the length passes the guard and indexes
// one past the end: measured 2026-12-10, a file declaring bos id 5 against five pieces panicked
// NewChatRenderer with "index out of range [5] with length 5".
//
// The renderer is built before the model is served, so the panic is the whole command, not one
// request. The contract is the empty string, which is what the other rejection arms return: a
// template that interpolates bos_token gets nothing rather than a prompt with a made-up marker.
func TestChatRendererRefusesABOSIdPastTheVocabulary(t *testing.T) {
	tmpl := `{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}{{ bos_token }}`
	f := buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString, str: tmpl},
		// Two pieces, and an id two past the last: 0 and 1 exist, 2 and 3 do not.
		{name: "tokenizer.ggml.tokens", kind: gguf.TypeArray, strs: []string{"<unk>", "<s>"}},
		{name: "tokenizer.ggml.bos_token_id", kind: gguf.TypeUint32, num: 2},
	})
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	// The template still renders; only the marker is absent.
	if got, want := r.Render([]Turn{{Role: "user", Text: "hi"}}), "[user:hi]"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}

	// The last real id still resolves, so the bound is not satisfied by refusing everything.
	ok := buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString, str: tmpl},
		{name: "tokenizer.ggml.tokens", kind: gguf.TypeArray, strs: []string{"<unk>", "<s>"}},
		{name: "tokenizer.ggml.bos_token_id", kind: gguf.TypeUint32, num: 1},
	})
	okRenderer, err := NewChatRenderer(ok)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	if got, want := okRenderer.Render([]Turn{{Role: "user", Text: "hi"}}), "[user:hi]<s>"; got != want {
		t.Errorf("the last id in the vocabulary rendered %q, want %q", got, want)
	}
}

// TestChatRendererRendersConcurrently pins the concurrency claim on ChatRenderer's doc comment.
//
// One renderer serves every request goroutine, so Render has to be safe to call from many at once
// -- the doc comment says so, and says the template it holds is read-only after Parse. Nothing
// exercised that: the server's own concurrency tests run requests through the engine, where a
// single render is one step among many, and none of them runs Render itself on several goroutines
// against one template.
//
// The template carries the constructs that would tempt a cache -- a namespace, `set`, and a loop
// whose counter has to stay per-call. A cached scope or a shared buffer would race here (the race
// detector is part of the gate) and would also make the output depend on interleaving, which the
// equality check catches without the detector.
func TestChatRendererRendersConcurrently(t *testing.T) {
	tmpl := `{% set ns = namespace(n=0) %}` +
		`{% for m in messages %}{% set ns.n = ns.n + 1 %}[{{ m.role }}:{{ m.content }}]{% endfor %}` +
		`/{{ ns.n }}`
	f := buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString, str: tmpl},
		{name: "tokenizer.ggml.tokens", kind: gguf.TypeArray, strs: []string{"<unk>", "<s>"}},
	})
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	turns := []Turn{{Role: "system", Text: "s"}, {Role: "user", Text: "u"}}
	want := r.Render(turns)
	// The counter is what proves the template actually ran: a fallback transcript would not
	// carry it, and the equality check below would then compare two identical fallbacks.
	if want != "[system:s][user:u]/2" {
		t.Fatalf("the template rendered %q, not the shape this test expects", want)
	}

	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			for range 50 {
				if got := r.Render(turns); got != want {
					t.Errorf("a concurrent render returned %q, want %q", got, want)
					return
				}
			}
		})
	}
	wg.Wait()
}

// TestRenderConversationWithVariablesUsesTheTemplate pins the variables guard's polarity.
//
// The guard refuses a vars map when there is no usable template. Inverted (`r == nil` as
// `r != nil`), it refuses every request that sets chat_template_kwargs on a model whose template
// this project *can* evaluate -- and the engine package's suite did not reach that path at all:
// the server's chat_template_kwargs tests do, one package over, which is why a sweep of this
// package reported the flip as a survivor.
func TestRenderConversationWithVariablesUsesTheTemplate(t *testing.T) {
	f := buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString, str: `[{{ x }}]`},
	})
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	got, err := r.RenderConversation([]Turn{{Role: "user", Text: "hi"}}, nil,
		map[string]any{"x": "value"})
	if err != nil {
		t.Fatalf("a template that reads the variable was refused: %v", err)
	}
	if !strings.Contains(got, "value") {
		t.Errorf("rendered %q, which does not carry the variable's value", got)
	}

	// The same call against a model with no template is the refusal the guard exists for.
	bare, err := NewChatRenderer(buildFileWithMeta(nil))
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	if _, err := bare.RenderConversation(nil, nil, map[string]any{"x": 1}); err == nil {
		t.Error("variables were accepted by a model with no usable template")
	}
}

// TestNewChatRendererFallsBackForABlankTemplate covers the trimmed emptiness check.
//
// A template declared as whitespace is not a template: it parses, renders nothing but spaces, and
// would replace the neutral transcript with a prompt the model never saw. A sweep left the
// `!ok ||` as `&&` alive -- for a present-but-blank key the first operand is false, so the second
// has to stand on its own, and nothing sent a blank one.
func TestNewChatRendererFallsBackForABlankTemplate(t *testing.T) {
	r, err := NewChatRenderer(buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString, str: " \n\t "},
	}))
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	if r.fallbackReason == "" {
		t.Fatal("a whitespace-only template was accepted; rendering it yields a blank prompt")
	}
	if !strings.Contains(r.fallbackReason, "chat_template") {
		t.Errorf("fallback reason %q does not name the key", r.fallbackReason)
	}
}

// TestRenderChatPromptKeepsTheTranscriptValidUTF8 covers a role whose first bytes are all invalid.
//
// The fallback branch is for a role whose first byte is not a rune, and it rewrites the *whole*
// role. A sweep left `size > 1` as `size >= 1` alive, which sends the one-invalid-byte shape down
// the capitalising branch instead: the first byte is replaced, but role[1:] keeps every later
// invalid byte, so a role like "\xff\xffa" puts raw bytes into the transcript the tokenizer reads.
func TestRenderChatPromptKeepsTheTranscriptValidUTF8(t *testing.T) {
	for _, role := range []string{"\xffa", "\xff\xffa"} {
		out := RenderChatPrompt([]Turn{{Role: role, Text: "x"}})
		if !utf8.ValidString(out) {
			t.Errorf("role %q produced invalid UTF-8: %q", role, out)
		}
		if strings.ContainsRune(out, 0xff) {
			t.Errorf("role %q left a raw 0xff byte in the transcript: %q", role, out)
		}
	}
}

// TestRenderConversationRefusesToolsTheTemplateNeverReads covers the tools guard's polarity.
//
// A template that parses but never names `tools` has nowhere to print the signatures, so a
// request declaring tools would be answered as though the model had never been told they exist --
// the same silent ignore the chat_template_kwargs "never reads" refusal exists to prevent. The
// check is static, like Reads itself: a template that reads tools only inside a branch the
// conversation does not take still accepts the list.
func TestRenderConversationRefusesToolsTheTemplateNeverReads(t *testing.T) {
	f := buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString,
			str: `{% for m in messages %}[{{ m.role }}]{% endfor %}`},
	})
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	_, err = r.RenderConversation([]Turn{{Role: "user", Text: "hi"}},
		[]ToolSpec{{Name: "f"}}, nil)
	if err == nil {
		t.Fatal("tools were accepted by a template that never reads them")
	}
	var refusal *ToolsRefusal
	if !errors.As(err, &refusal) {
		t.Fatalf("error %v is not a *ToolsRefusal", err)
	}
	if strings.Contains(err.Error(), "engine:") {
		t.Errorf("the refusal names an internal package: %q", err)
	}
	for _, want := range []string{"tools", "never reads", "reach no prompt"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %q", err, want)
		}
	}
	// Without tools the same template still renders, so the refusal is about the tools.
	if _, err := r.RenderConversation([]Turn{{Role: "user", Text: "hi"}}, nil, nil); err != nil {
		t.Errorf("a conversation without tools was refused: %v", err)
	}
	// A template that reads tools only inside a condition is still a template that reads tools.
	f2 := buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString,
			str: `{% if tools %}{{ tools | length }}{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}`},
	})
	r2, err := NewChatRenderer(f2)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	if _, err := r2.RenderConversation([]Turn{{Role: "user", Text: "hi"}},
		[]ToolSpec{{Name: "f"}}, nil); err != nil {
		t.Errorf("a template with a tools branch refused the list: %v", err)
	}
}

// TestRenderConversationRefusesARenderFailureWithVariables covers the variables counterpart of
// the tools render-failure rule.
//
// A variable that passes the static checks (the template reads it, the value is renderable) can
// still make the render fail when the template uses it -- x % 0 with x=1 is the minimal case.
// That fell back to the neutral transcript, dropping the variable the caller set and answering
// 200, the exact silent ignore the pre-render variable checks exist to prevent. With vars
// declared the error is now returned, carrying the template's reason without internal prefixes;
// without vars the same template still falls back and records its reason.
func TestRenderConversationRefusesARenderFailureWithVariables(t *testing.T) {
	const src = `{% if x is defined %}{{ x % 0 }}{% endif %}OK:` +
		`{% for m in messages %}{{ m.content }}{% endfor %}`
	f := buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString, str: src},
	})
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	_, err = r.RenderConversation([]Turn{{Role: "user", Text: "hi"}}, nil, map[string]any{"x": 1})
	if err == nil {
		t.Fatal("a render failure with declared variables fell back silently")
	}
	msg := err.Error()
	for _, want := range []string{"failed to render", "modulo by zero", "drop the variables"} {
		if !strings.Contains(msg, want) {
			t.Errorf("error %q does not mention %q", msg, want)
		}
	}
	for _, leak := range []string{"engine:", "render:", "chat:"} {
		if strings.Contains(msg, leak) {
			t.Errorf("error %q leaks the internal prefix %q", msg, leak)
		}
	}
	if reason := r.FallbackReason(); reason != "" {
		t.Errorf("FallbackReason = %q after a refusal; no fallback happened", reason)
	}
	if !r.UsesModelTemplate() {
		t.Error("UsesModelTemplate is false although the template renders requests without variables")
	}
	// Without variables the same template renders through the model's template.
	if out, err := r.RenderConversation([]Turn{{Role: "user", Text: "hi"}}, nil, nil); err != nil {
		t.Errorf("a conversation without variables was refused: %v", err)
	} else if out != "OK:hi" {
		t.Errorf("prompt = %q, want the template's own output %q", out, "OK:hi")
	}
}

// TestRenderConversationRefusesARenderFailureWithTools covers the path where the template reads
// TestRenderConversationRefusesARenderFailureWithTools covers the path where the template reads
// `tools` yet fails while rendering the declaration itself.
//
// The render error used to be recorded and answered from the neutral transcript. That prompt
// carries neither the tool signatures nor a conversation's tool_calls, so the model would be
// asked as though no tools existed -- the same silent drop the never-reads guard prevents, one
// step later. With tools declared the error is a *ToolsRefusal naming the template's own reason;
// the fallback is kept for the same failure without tools, where no signatures are lost.
func TestRenderConversationRefusesARenderFailureWithTools(t *testing.T) {
	f := buildFileWithMeta([]kvPair{
		{name: "tokenizer.chat_template", kind: gguf.TypeString,
			str: `{% if tools %}{{ tools[99].name }}{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}`},
	})
	r, err := NewChatRenderer(f)
	if err != nil {
		t.Fatalf("NewChatRenderer: %v", err)
	}
	_, err = r.RenderConversation([]Turn{{Role: "user", Text: "hi"}},
		[]ToolSpec{{Name: "get_weather"}}, nil)
	if err == nil {
		t.Fatal("a render failure with declared tools fell back silently")
	}
	var refusal *ToolsRefusal
	if !errors.As(err, &refusal) {
		t.Fatalf("error %v is not a *ToolsRefusal", err)
	}
	msg := err.Error()
	for _, want := range []string{"failed to render", "index 99 outside a sequence", "drop the tool signatures"} {
		if !strings.Contains(msg, want) {
			t.Errorf("error %q does not mention %q", msg, want)
		}
	}
	for _, leak := range []string{"engine:", "render:", "chat:"} {
		if strings.Contains(msg, leak) {
			t.Errorf("error %q leaks the internal prefix %q", msg, leak)
		}
	}
	// No fallback was used, so the renderer must not claim one: UsesModelTemplate and the
	// startup banner describe what a template can render, and this template renders the
	// conversation fine without tools.
	if reason := r.FallbackReason(); reason != "" {
		t.Errorf("FallbackReason = %q after a refusal; no fallback happened", reason)
	}
	if !r.UsesModelTemplate() {
		t.Error("UsesModelTemplate is false although the template renders requests without tools")
	}
	// The same conversation without tools still renders through the model's template.
	if out, err := r.RenderConversation([]Turn{{Role: "user", Text: "hi"}}, nil, nil); err != nil {
		t.Errorf("a conversation without tools was refused: %v", err)
	} else if out != "hi" {
		t.Errorf("prompt = %q, want the template's own output %q", out, "hi")
	}
}
