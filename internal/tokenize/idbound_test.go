package tokenize

import (
	"testing"

	"github.com/pplmx/orbix/internal/gguftest"
)

// TestIdsAtTheVocabularySizeAreOutOfRange covers the equality in the three guards that all read
// `int(id) >= len(t.tokens)`.
//
// The flip to `>` lets id == len(tokens) through, and each of the three then indexes the parallel
// arrays with it: Decode would read t.tokens[id], PieceBytes the same, and StreamDecoder.Token
// too. Nothing in the suite used an id exactly one past the vocabulary -- the out-of-range cases
// use 1<<20 and -1, which both operators reject -- so all three flips left the package green;
// measured.
//
// These three functions are exactly where a hostile id arrives: the server decodes ids a sampler
// produced, and PieceBytes documents that a bad id must not take a response down. An id of
// len(tokens) is the one a caller gets from an off-by-one boundary rather than from nonsense.
func TestIdsAtTheVocabularySizeAreOutOfRange(t *testing.T) {
	tok := bpeFixture(t, gguftest.Model{
		Vocab:          []string{"<unk>", "<s>", "</s>", "\u0120", "a"},
		TokenizerModel: "gpt2",
		NoBytes:        true,
		Pre:            "llama-bpe",
		BOSID:          1,
	})
	past := int32(len(tok.tokens))
	if past <= 0 {
		t.Fatalf("the fixture loaded %d tokens; the case needs a vocabulary", past)
	}

	if got := tok.Decode([]int32{past}); got != "" {
		t.Errorf("Decode([%d]) = %q, want nothing: %d is one past the last token id", past, got, past)
	}
	if got := tok.PieceBytes(past); got != nil {
		t.Errorf("PieceBytes(%d) = %q, want nil: the id is one past the last token", past, got)
	}
	if got := tok.Seq().Token(past); got != "" {
		t.Errorf("StreamDecoder.Token(%d) = %q, want nothing", past, got)
	}
}
