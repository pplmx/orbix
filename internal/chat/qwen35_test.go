package chat

import (
	"strings"
	"testing"
)

// TestQwen35TemplateIsRefusedAtItsMacro pins the documented boundary to a file.
//
// docs/usage.md decides not to support Qwen3.5-0.8B's template, and a decision is only checkable
// if something reads the template it is about. Before this test the paragraph was the only record:
// the asset was not in the repository at all, so nothing could tell whether the template still
// needs what the paragraph says it needs, or whether the count in it is still true.
//
// The count was not. The paragraph said "17 of its lines branch on image and video parts", and
// every reading of the file gives a different number -- six tag lines that name image or video,
// twelve lines mentioning either, or the 22 lines the two branches actually span. Nothing wrote
// down which one was meant, so the number could not be reproduced by anyone. What is asserted here
// is the span, which is the reading the sentence now states, and the constructs, which are what
// decide whether the refusal is the right answer.
func TestQwen35TemplateIsRefusedAtItsMacro(t *testing.T) {
	src := loadTestTemplate(t, "qwen35-0.8b.jinja")

	_, err := Parse(src)
	if err == nil {
		t.Fatal("the Qwen3.5 template parsed. If the subset has grown to cover it, docs/usage.md's " +
			"paragraph about this file is now wrong and the asset should be exercised instead of " +
			"refused -- that is a good change, but it is a change, and this test is where it shows")
	}
	// `macro` is the first construct the parser meets, which is why it is the one the banner names.
	// A refusal that landed somewhere else would mean the language grew a macro form and stopped
	// at the next unsupported thing, and docs/usage.md's sentence would name the wrong construct.
	if !strings.Contains(err.Error(), `"macro"`) {
		t.Errorf("the refusal is %v; docs/usage.md says the banner names macro, so either the "+
			"parser stops at a different construct now or the sentence needs to change", err)
	}

	lines := strings.Split(src, "\n")
	// The two branches are located by their heads rather than by line number, so inserting a line
	// above them does not silently point the count at the wrong place.
	imageAt := indexOfLine(lines, `{%- if 'image' in item or 'image_url' in item or item.type == 'image' %}`)
	videoAt := indexOfLine(lines, `{%- elif 'video' in item or item.type == 'video' %}`)
	if imageAt < 0 || videoAt < 0 {
		t.Fatalf("cannot find the image and video branch heads (image %d, video %d); docs/usage.md "+
			"quotes a line count for the span between them, so this test has to locate them",
			imageAt, videoAt)
	}
	// The video branch ends at the `{%- elif 'text' in item %}` that follows it.
	textAt := indexOfLine(lines[videoAt:], `{%- elif 'text' in item %}`)
	if textAt < 0 {
		t.Fatal("the video branch has no text branch after it, so the span has no end")
	}
	span := videoAt + textAt - imageAt
	const wantSpan = 22
	if span != wantSpan {
		t.Errorf("the image and video branches span %d lines, docs/usage.md says %d. Either the "+
			"template changed or the sentence did; count lines %d..%d", span, wantSpan,
			imageAt+1, videoAt+textAt)
	}
	// The file's height is quoted in the same sentence ("22 of the file's 154 lines"). A template
	// that grows past that without the sentence changing leaves a reader unable to check anything.
	if got := len(lines) - 1; got != 153 {
		t.Errorf("the asset is %d lines, docs/usage.md says the file has 154 (a trailing newline "+
			"counts as the start of a 154th); update the sentence or the asset", got)
	}

	// The three constructs the paragraph names, each checked against the source rather than
	// assumed. A default argument and `~` are what the macro body needs beyond the macro itself;
	// if the template stops using them, the list of reasons in the document shrinks.
	for _, want := range []struct{ name, needle string }{
		{"a macro default argument", "is_system_content=false"},
		{"`~` concatenation", "'Picture ' ~ image_count.value"},
	} {
		if !strings.Contains(src, want.needle) {
			t.Errorf("the template no longer contains %s (%q), but docs/usage.md lists it among "+
				"the reasons this file is refused", want.name, want.needle)
		}
	}
}

// indexOfLine returns the position of the first line equal to want, or -1.
func indexOfLine(lines []string, want string) int {
	for i, l := range lines {
		if strings.TrimSpace(l) == want {
			return i
		}
	}
	return -1
}
