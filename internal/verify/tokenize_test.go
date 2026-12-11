package verify

import (
	"slices"
	"testing"

	"github.com/pplmx/orbix/internal/gguftest"
)

// TestTokenizerRoundTripOverAlphabet is invariant T1.
//
// Domain: every string of at most four runes drawn from an alphabet chosen to cross the
// places the two vocabulary families differ (ASCII, a space, a multi-byte rune, a
// newline). Decode(Encode(s)) must equal s for every one. This is complete for the
// alphabet and length bound; the repository's own roundtrip_test.go extends the sweep to
// every Unicode code point against a byte-level vocabulary, which is a larger domain.
func TestTokenizerRoundTripOverAlphabet(t *testing.T) {
	path := writeModel(t, gguftest.Default())
	tok, _ := loadTokenizer(t, path)

	alphabet := []rune{'a', 'Z', ' ', 'é', '北', '.', '\n', '0'}
	var walk func(prefix string, depth int)
	checked := 0
	walk = func(prefix string, depth int) {
		ids := tok.Encode(prefix, false)
		if got := tok.Decode(ids); got != prefix {
			t.Fatalf("round trip %q = %q (ids %v)", prefix, got, ids)
		}
		checked++
		if depth == 4 {
			return
		}
		for _, r := range alphabet {
			walk(prefix+string(r), depth+1)
		}
	}
	walk("", 0)
	if checked != 4681 {
		t.Fatalf("checked %d strings, want 4681 for the documented alphabet and bound", checked)
	}
}

// TestTokenizerControlPiecesAreMatchedWhole is invariant T2.
//
// Domain: the fixture's three control pieces. A rendered template's marker has to reach
// the model as one control id; ordinary user text naming the same characters must never
// produce that id, because decoding a control token drops it and the text would vanish.
func TestTokenizerControlPiecesAreMatchedWhole(t *testing.T) {
	path := writeModel(t, gguftest.Default())
	tok, _ := loadTokenizer(t, path)

	// The fixture's first three vocabulary entries are the control pieces, in this order.
	control := []string{"<unk>", "<s>", "</s>"}
	for i, piece := range control {
		ids := tok.EncodeWithSpecials(piece, false)
		if !slices.Equal(ids, []int32{int32(i)}) {
			t.Errorf("EncodeWithSpecials(%q) = %v, want one id %d", piece, ids, i)
		}
		if tok.Decode([]int32{int32(i)}) != "" {
			t.Errorf("Decode of control id %d is not empty", i)
		}
		plain := tok.Encode(piece, false)
		if slices.Contains(plain, int32(i)) {
			t.Errorf("Encode(%q) produced control id %d; ordinary text must not produce control ids",
				piece, i)
		}
		if got := tok.Decode(plain); got != piece {
			t.Errorf("Encode/Decode(%q) = %q, want the text back", piece, got)
		}
	}

	// A marker in the middle is still one id, and the text around it survives.
	ids := tok.EncodeWithSpecials("a<s>b", false)
	if len(ids) < 3 || !slices.Contains(ids, int32(1)) {
		t.Errorf("EncodeWithSpecials(a<s>b) = %v, want the control id among the pieces", ids)
	}
}
