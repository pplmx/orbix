package jsongrammar

import (
	"math/rand"
	"testing"
)

// benchAlphabet is the byte set a vocabulary for constrained JSON decoding is made of: the
// structural characters, the digits and number punctuation, the letters of the three literals,
// the escape byte, and enough letters for member names.
const benchAlphabet = "{}[]\",:0123456789.-+eEtrunfals\\/abcXYZ \t\n"

// benchVocabSize is the vocabulary the mask is measured against. A real 7B-class byte-level or
// BPE vocabulary is 150-160k entries, and the mask is O(vocabulary) per sampling step, so the
// size is the thing the cost is made of.
const benchVocabSize = 152000

// benchVocab builds a deterministic 1-4 byte vocabulary over benchAlphabet. The pieces are short
// so that a token can straddle the boundaries the grammar has states for: half a rune, a number
// that has not ended, an escape in progress.
//
// It is not derived from a real tokenizer on purpose -- a checkpoint vocabulary would put the
// model's spelling into the benchmark's numbers, while what is measured here is the mask's work
// per vocabulary entry.
func benchVocab() [][]byte {
	rng := rand.New(rand.NewSource(0x5EED))
	vocab := make([][]byte, benchVocabSize)
	for id := range vocab {
		n := 1 + rng.Intn(4)
		bs := make([]byte, n)
		for i := range bs {
			bs[i] = benchAlphabet[rng.Intn(len(benchAlphabet))]
		}
		vocab[id] = bs
	}
	return vocab
}

// benchMaskAt returns a mask whose parser stands after prefix, with a logits row to mask.
//
// The parser is advanced through a byte-token mask and the resulting position is installed in the
// measured mask: the measured vocabulary's entries are not single bytes, so there is no token to
// Accept for each prefix byte.
//
// The logits row is a value at every entry rather than zeros, so a mask that left an allowed
// entry alone and one that rewrote it are not the same memory access pattern.
func benchMaskAt(tb testing.TB, prefix string) (*Mask, []float32) {
	tb.Helper()
	m := NewMask(benchVocab())
	m.state = benchStateAt(tb, prefix)
	logits := make([]float32, benchVocabSize)
	for i := range logits {
		logits[i] = 0.5
	}
	return m, logits
}

// benchStateAt advances a parser over prefix one byte at a time.
func benchStateAt(tb testing.TB, prefix string) State {
	tb.Helper()
	setup := NewMask(vocabFrom())
	for i := range prefix {
		if !setup.Accept(int32(prefix[i])) {
			tb.Fatalf("setup byte %q refused", prefix[i])
		}
	}
	return setup.state
}

// BenchmarkMaskApplyRoot measures the mask at the start of a document.
//
// Root is the cheapest state for the grammar and the most expensive for the old implementation,
// because every token that is not a legal first byte still pays for a state copy and a finish
// measurement before it is refused.
func BenchmarkMaskApplyRoot(b *testing.B) {
	m, logits := benchMaskAt(b, "")
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if n := m.Apply(logits, 64); n == 0 {
			b.Fatal("Apply allowed no token at the start of a document")
		}
	}
}

// BenchmarkMaskApplyDepth measures the mask after `{"a": [1, 2, `, where two containers are open
// and the parser is waiting for the next array element. This is the shape a reply spends most of
// its steps in, and it is where the old implementation's per-token state copy has a stack to copy
// as well.
func BenchmarkMaskApplyDepth(b *testing.B) {
	m, logits := benchMaskAt(b, `{"a": [1, 2, `)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if n := m.Apply(logits, 64); n == 0 {
			b.Fatal("Apply allowed no token inside an open array")
		}
	}
}

// BenchmarkNewMask measures building the mask from the vocabulary, which is the other half of the
// cost: the server builds one per constrained request, so a precomputed index shows up here rather
// than on the per-step path.
func BenchmarkNewMask(b *testing.B) {
	vocab := benchVocab()
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		NewMask(vocab)
	}
}
