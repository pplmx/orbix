package gguftest

// Property tests that generalise the two historical fixture fixes in this package.
//
// This package is a test tool, so its defects are quiet by construction: a fixture that is
// internally inconsistent still parses, and one whose vocabulary is spelled wrong still
// round-trips, so every downstream test keeps passing for the wrong reason. These tests
// state the rules the fixture promises over a sweep of shapes instead of one representative
// model:
//
//	Regression: ab0b318 every tensor's width follows the geometry the file states, so a
//	                   model that declares HeadDim can actually be loaded and run
//	Regression: caf29ca a byte-level vocabulary spells its space the way that vocabulary
//	                   looks it up, and its token bytes are inverse to the text
//
// Domains are enumerated, and the generated text comes from a fixed seed, so a failure is
// reproducible and the test costs the same every run.

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/llama"
	"github.com/pplmx/orbix/internal/tokenize"
)

// TestFixtureTensorGeometryFollowsTheFile generalises the query-width fix.
//
// Regression: ab0b318 a fixture that declared HeadDim wrote attention.key_length but kept
// attn_q and attn_output at Hidden x Hidden, so the file contradicted itself and the loader
// refused it ("blk.0.attn_q.weight has shape [64 64], want [64 128]"). The rule: whatever
// (hidden, heads, kv heads, head dim) the fixture declares, every tensor it writes has the
// width that declaration implies, the loader reads the same geometry back, and the model
// runs. Non-square heads and fewer key heads than query heads are the cases where the old
// hidden-shaped matrices were wrong, so both are in the sweep.
func TestFixtureTensorGeometryFollowsTheFile(t *testing.T) {
	cases := []struct {
		name string
		// model is what the caller asks for; the fields below are the resolved geometry the
		// file must state, including the defaults resolve fills in.
		model                                        Model
		layers, hidden, heads, kvHeads, headDim, ffn int
	}{
		{
			name:   "derived head dim",
			model:  Model{Layers: 2, Hidden: 32, Heads: 2, FFN: 64},
			layers: 2, hidden: 32, heads: 2, kvHeads: 2, headDim: 16, ffn: 64,
		},
		{
			// ab0b318's own shape: hidden/heads derives 8, the key states 16.
			name:   "explicit wider head",
			model:  Model{Layers: 1, Hidden: 64, Heads: 8, HeadDim: 16, FFN: 128},
			layers: 1, hidden: 64, heads: 8, kvHeads: 8, headDim: 16, ffn: 128,
		},
		{
			// Query and key widths differ in the other direction too: fewer key heads.
			name:   "fewer kv heads",
			model:  Model{Layers: 3, Hidden: 48, Heads: 6, KVHeads: 3, HeadDim: 8, FFN: 96},
			layers: 3, hidden: 48, heads: 6, kvHeads: 3, headDim: 8, ffn: 96,
		},
		{
			// A head narrower than the hidden/heads ratio, which is the override pointing
			// down rather than up.
			name:   "narrow head",
			model:  Model{Layers: 2, Hidden: 40, Heads: 5, KVHeads: 1, HeadDim: 4, FFN: 80},
			layers: 2, hidden: 40, heads: 5, kvHeads: 1, headDim: 4, ffn: 80,
		},
		{
			// A vocabulary whose width is not the default, so the embedding and output
			// shapes are shown to come from the file rather than from a constant.
			name: "custom vocabulary",
			model: Model{Layers: 2, Hidden: 32, Heads: 2, FFN: 64,
				Vocab: []string{"<unk>", "<s>", "</s>", "a", "b", "c", "d", "e"}},
			layers: 2, hidden: 32, heads: 2, kvHeads: 2, headDim: 16, ffn: 64,
		},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			path := c.model.Write(t, t.TempDir())
			f, err := gguf.Open(path)
			if err != nil {
				t.Fatalf("Open: %v", err)
			}

			// The loader is the reader a checkpoint goes through; the file has to state the
			// same geometry the caller asked for.
			cfg, err := llama.LoadConfig(f)
			if err != nil {
				t.Fatalf("LoadConfig: %v", err)
			}
			for _, field := range []struct {
				name      string
				got, want int
			}{
				{"Hidden", cfg.Hidden, c.hidden},
				{"Layers", cfg.Layers, c.layers},
				{"Heads", cfg.Heads, c.heads},
				{"KVHeads", cfg.KVHeads, c.kvHeads},
				{"HeadDim", cfg.HeadDim, c.headDim},
				{"FFN", cfg.FFN, c.ffn},
			} {
				if field.got != field.want {
					t.Errorf("loaded %s = %d, want %d", field.name, field.got, field.want)
				}
			}

			tokens, ok := f.GetArray[string]("tokenizer.ggml.tokens")
			if !ok {
				t.Fatal("the fixture has no token list")
			}
			if cfg.VocabSize != len(tokens) {
				t.Errorf("VocabSize = %d, but the file lists %d tokens",
					cfg.VocabSize, len(tokens))
			}

			// Every token row and every projection has to agree with the declared geometry.
			// The map is per layer; token_embd and output are the vocabulary-sized pair.
			wantPerLayer := map[string][]uint64{
				"attn_norm.weight":   {uint64(c.hidden)},
				"attn_q.weight":      {uint64(c.hidden), uint64(c.heads * c.headDim)},
				"attn_k.weight":      {uint64(c.hidden), uint64(c.kvHeads * c.headDim)},
				"attn_v.weight":      {uint64(c.hidden), uint64(c.kvHeads * c.headDim)},
				"attn_output.weight": {uint64(c.heads * c.headDim), uint64(c.hidden)},
				"ffn_norm.weight":    {uint64(c.hidden)},
				"ffn_gate.weight":    {uint64(c.hidden), uint64(c.ffn)},
				"ffn_up.weight":      {uint64(c.hidden), uint64(c.ffn)},
				"ffn_down.weight":    {uint64(c.ffn), uint64(c.hidden)},
			}
			check := func(name string, want []uint64) {
				t.Helper()
				ti, ok := f.Tensor(name)
				if !ok {
					t.Errorf("the fixture has no tensor %q", name)
					return
				}
				if !slices.Equal(ti.Dims, want) {
					t.Errorf("%s has shape %v, want %v", name, ti.Dims, want)
				}
			}
			check("token_embd.weight", []uint64{uint64(c.hidden), uint64(len(tokens))})
			check("output.weight", []uint64{uint64(c.hidden), uint64(len(tokens))})
			for layer := range c.layers {
				for suffix, want := range wantPerLayer {
					check(fmt.Sprintf("blk.%d.%s", layer, suffix), want)
				}
			}

			// "The key was written" and "the key was read" are different claims; the second
			// is what failed before ab0b318, when New refused the self-contradicting file.
			m, err := llama.New(path)
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			if got := m.Config().HeadDim; got != c.headDim {
				t.Errorf("model HeadDim = %d, want %d", got, c.headDim)
			}
			cache, err := llama.NewKVCache(cfg, cfg.ContextLen)
			if err != nil {
				t.Fatalf("NewKVCache: %v", err)
			}
			// Token 4 is inside every vocabulary this test builds (the defaults alone carry
			// more), and a forward pass is what proves the shapes the loader accepted can
			// actually be multiplied.
			if _, err := m.Forward(cache, 4, 0); err != nil {
				t.Fatalf("Forward: %v", err)
			}
		})
	}
}

// TestByteLevelVocabularyRoundTripsThroughTokens generalises the escaped-space fix.
//
// Regression: caf29ca the fixture wrote SentencePiece's space marker (U+2581) into every
// vocabulary, including the byte-level ones. GPT-2's byte-level vocabulary looks pieces up
// with the escaped space (U+0120), so no word piece was ever found: every word fell back to
// one token per byte, valid ids that silently defeated every downstream test about
// tokenization. The rules: the vocabulary carries the escaped spelling and no marker; every
// word piece is actually reachable (a piece encodes to that one token); and the token bytes
// and the text are inverse for arbitrary valid UTF-8.
func TestByteLevelVocabularyRoundTripsThroughTokens(t *testing.T) {
	path := Model{TokenizerModel: "gpt2"}.Write(t, t.TempDir())
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tokens, ok := f.GetArray[string]("tokenizer.ggml.tokens")
	if !ok {
		t.Fatal("the fixture has no token list")
	}
	tok, err := tokenize.New(f)
	if err != nil {
		t.Fatalf("tokenize.New: %v", err)
	}

	// The spelling rule. DefaultVocab is the source of the word pieces: every piece that
	// starts with the SentencePiece marker would be unfindable, and a piece with the
	// escaped space is what makes it findable.
	sawMarker, sawEscaped := false, false
	for _, piece := range tokens {
		if strings.Contains(piece, spaceMarker) {
			sawMarker = true
			t.Errorf("byte-level vocabulary contains the SentencePiece marker in %q", piece)
		}
		if strings.Contains(piece, byteLevelSpace) {
			sawEscaped = true
		}
		// A byte-level vocabulary writes a byte as its escaped rune, never as "<0xNN>";
		// the latter is found only by the SentencePiece byte fallback, so it would keep
		// passing while every multi-byte character decoded as mojibake.
		if len(piece) == 6 && strings.HasPrefix(piece, "<0x") && strings.HasSuffix(piece, ">") {
			t.Errorf("byte-level vocabulary contains a SentencePiece byte piece %q", piece)
		}
	}
	if sawMarker {
		t.Error("a byte-level vocabulary still contains the SentencePiece space marker")
	}
	if !sawEscaped {
		t.Error("a byte-level vocabulary has no escaped space, so no word piece can match")
	}

	// Every byte has its escaped-rune piece: the 256 byte fallbacks are what makes the
	// vocabulary able to spell arbitrary text. This checks coverage of the fixture's own
	// table rather than the table's correctness; the round trip below is what an entry
	// swapped against the tokenizer's table would fail.
	present := make(map[byte]bool, 256)
	for _, piece := range tokens {
		if len(piece) == 0 {
			continue
		}
		r, size := utf8.DecodeRuneInString(piece)
		if size != len(piece) {
			continue
		}
		for b, esc := range gpt2ByteRunes {
			if esc == r {
				present[byte(b)] = true
			}
		}
	}
	for b := range 256 {
		if !present[byte(b)] {
			t.Errorf("the byte-level vocabulary has no escaped-rune piece for byte 0x%02X", b)
		}
	}

	// Every word piece the default vocabulary had with a marker must now be present with
	// the escaped space. This is the rewrite itself, over the whole source vocabulary
	// rather than one word: a single missed piece is a word that silently degrades to
	// byte tokens downstream. The expected spelling is computed here with a plain string
	// replacement rather than by calling the fixture's helper, so a helper that stopped
	// rewriting could not agree with itself and pass.
	written := make(map[string]bool, len(tokens))
	for _, piece := range tokens {
		written[piece] = true
	}
	for _, piece := range DefaultVocab {
		if !strings.Contains(piece, spaceMarker) {
			continue
		}
		want := strings.Replace(piece, spaceMarker, byteLevelSpace, 1)
		if !written[want] {
			t.Errorf("the fixture's vocabulary has no escaped spelling %q for source piece %q",
				want, piece)
		}
	}

	// Reachability, which is the part the marker bug silenced. For a pre-tokenizer that
	// hands the encoder whole chunks and takes a chunk already spelled as one piece as that
	// piece (llama3 sets ignore_merges), every multi-rune piece starting with the escaped
	// space must encode back to that one token. The old vocabulary contained the same words
	// with a marker, so the chunk was not found and split into a run of byte pieces
	// instead -- valid ids, wrong tokens.
	reachPath := Model{TokenizerModel: "gpt2", Pre: "llama3"}.Write(t, t.TempDir())
	reachFile, err := gguf.Open(reachPath)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	reachTokens, ok := reachFile.GetArray[string]("tokenizer.ggml.tokens")
	if !ok {
		t.Fatal("the reachability fixture has no token list")
	}
	reachTok, err := tokenize.New(reachFile)
	if err != nil {
		t.Fatalf("tokenize.New: %v", err)
	}
	reached := 0
	for _, piece := range reachTokens {
		if !strings.HasPrefix(piece, byteLevelSpace) || utf8.RuneCountInString(piece) < 2 {
			continue
		}
		text, ok := propUnescapeByteLevel(piece)
		if !ok || !utf8.ValidString(text) {
			continue
		}
		ids := reachTok.Encode(text, false)
		if len(ids) != 1 {
			t.Errorf("piece %q (text %q) encodes to %d tokens %v; the word piece is not "+
				"findable in the vocabulary", piece, text, len(ids), ids)
			continue
		}
		if got := reachTok.Decode(ids); got != text {
			t.Errorf("piece %q encodes to token %v, which decodes to %q, want %q",
				piece, ids, got, text)
			continue
		}
		reached++
	}
	if reached == 0 {
		t.Error("no multi-rune escaped-space piece was exercised; the fixture vocabulary " +
			"no longer contains word pieces")
	}

	// Token bytes and text are inverse for arbitrary valid UTF-8, including the characters
	// whose bytes are not valid on their own and the escape's own runes.
	alphabet := []rune("abcXYZ019 .,!?\n\t" + "éß中😀…—▁Ġ")
	rng := rand.New(rand.NewPCG(0x9E3779B9, 0x7F4A7C15))
	inputs := []string{"", "a", " ", " the", "once upon a time", "中文 and back", "😀😀"}
	for range 80 {
		n := rng.IntN(17)
		var b strings.Builder
		for range n {
			b.WriteRune(alphabet[rng.IntN(len(alphabet))])
		}
		inputs = append(inputs, b.String())
	}
	for _, text := range inputs {
		if !utf8.ValidString(text) {
			t.Fatalf("the test built invalid UTF-8 %q", text)
		}
		ids := tok.Encode(text, false)
		got := tok.Decode(ids)
		if got != text {
			t.Errorf("round trip of %q = %q (ids %v)", text, got, ids)
		}
		if text != "" && len(ids) == 0 {
			t.Errorf("Encode(%q) returned no ids", text)
		}
	}

	// The SentencePiece fixture is the other half of the spelling rule: it must keep the
	// marker and must not pretend to be byte-level.
	spm := Model{}.Write(t, t.TempDir())
	sf, err := gguf.Open(spm)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	spmTokens, _ := sf.GetArray[string]("tokenizer.ggml.tokens")
	spmMarker := false
	for _, piece := range spmTokens {
		if strings.Contains(piece, byteLevelSpace) {
			t.Errorf("SentencePiece vocabulary contains the byte-level escape in %q", piece)
		}
		if strings.Contains(piece, spaceMarker) {
			spmMarker = true
		}
	}
	if !spmMarker {
		t.Error("SentencePiece vocabulary has no space marker")
	}
}

// propUnescapeByteLevel turns an escaped piece back into the text it spells: every rune is
// mapped through GPT-2's byte table, and the result must be valid UTF-8.
func propUnescapeByteLevel(piece string) (string, bool) {
	var out []byte
	for _, r := range piece {
		b, ok := propByteForRune(r)
		if !ok {
			return "", false
		}
		out = append(out, b)
	}
	if !utf8.Valid(out) {
		return "", false
	}
	return string(out), true
}

// propByteForRune is the inverse of gpt2ByteRunes.
func propByteForRune(r rune) (byte, bool) {
	for b, escaped := range gpt2ByteRunes {
		if escaped == r {
			return byte(b), true
		}
	}
	return 0, false
}
