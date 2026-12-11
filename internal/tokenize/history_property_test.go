package tokenize

import (
	"bytes"
	"fmt"
	"math"
	"math/rand/v2"
	"strconv"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
)

// This file turns historical behaviour fixes in this package into properties over input
// families rather than the single examples their commits pinned. Each test names the commit
// it holds and the rule that commit established; the rule, not the example, is what the
// test asserts.

// historyCorpus returns valid UTF-8 strings drawn from a fixed seed.
//
// The alphabet is chosen for the characters that made the port's silent bugs visible:
// multi-byte digits, Unicode whitespace that is not ASCII, combining marks, joiners, CJK,
// Hangul, the SentencePiece marker, and the ASCII punctuation the contraction and digit
// rules key on. A splitter can be right on English and wrong on every one of them.
func historyCorpus() []string {
	rng := rand.New(rand.NewPCG(0x0b17c0de, 0x5eed))
	alphabet := []rune{
		'a', 'b', 'Z', '0', '3', '9', ' ', '\t', '\n', '\r', '\'',
		'.', ',', '!', '?', '/', '_', 'é', '\u0301', '\u00a0', '\u2003',
		'\u200c', '\u200d', '\u00b2', '\u2163', '\u0661', '\u0800',
		'\u4e00', '\u9fa5', '\u3042', '\uac00', '\u2581', '中', '文',
		'\u010a', '\u0120', '😀',
	}
	inputs := []string{
		"", "a", "abc", "123", "1234", "1234567", " 1234", "x1234y",
		"99\u00b2", "\u2163\u0661\u2163", "\u0301\u00a0\u2003!",
		"don't", "DON'T", "'sa", "a\u2581b", "中文测试", "👍🏽",
	}
	for range 160 {
		n := rng.IntN(13)
		var b strings.Builder
		for range n {
			b.WriteRune(alphabet[rng.IntN(len(alphabet))])
		}
		inputs = append(inputs, b.String())
	}
	return inputs
}

// TestHistoryPreSplitIsAPartition checks the structural property every pre-tokenizer owes
// its caller: the chunks are a partition of the input, and each one is valid UTF-8.
//
// Regression: a9b8cbe five expression rules mis-split non-ASCII input (one cut a digit run
// by count instead of by byte offset, slicing a character in half); 4540099 gap text was
// emitted one byte at a time, so a lone U+200C became two invalid pieces; b88e6f4 and
// 5f53381 a splitter dropped the characters it stopped at. None of those failures changes
// the token count in a way a single example reliably reveals, and all of them are violations
// of this property.
func TestHistoryPreSplitIsAPartition(t *testing.T) {
	families := allPreFamilies()
	if len(families) < 30 {
		t.Fatalf("only %d families resolved; the enum probably grew without this list", len(families))
	}
	inputs := historyCorpus()
	for _, fam := range families {
		tok := &Tokenizer{pre: fam}
		for _, in := range inputs {
			var joined strings.Builder
			for _, chunk := range tok.preSplit(in) {
				// preSplit("") is the one empty chunk by definition; that shape is pinned
				// elsewhere and says nothing about loss.
				if chunk == "" && in != "" {
					t.Errorf("pre=%v preSplit(%q) produced an empty chunk", fam, in)
				}
				if !utf8.ValidString(chunk) {
					t.Errorf("pre=%v preSplit(%q) produced invalid UTF-8 %q", fam, in, chunk)
				}
				joined.WriteString(chunk)
			}
			if joined.String() != in {
				t.Errorf("pre=%v preSplit(%q) chunks join to %q, not the input", fam, in, joined.String())
			}
		}
	}
}

// TestHistoryFalconDigitRuns checks the rule falcon's third expression has: only a run of at
// least three ASCII digits matches, so a shorter run is gap text and stays attached to what
// precedes it.
//
// Regression: 17b2cb4 the splitter grouped every digit run regardless of length, so " 5"
// came out as [" ", "5"] and "it's 5." split the number from its space. The discriminating
// input is a one- or two-digit run next to whitespace; a three-digit run still groups and a
// longer one still splits from the left.
func TestHistoryFalconDigitRuns(t *testing.T) {
	tok := &Tokenizer{pre: preFalcon}
	groups := func(n int) []string {
		var out []string
		for k := 0; k < n; k += 3 {
			out = append(out, strings.Repeat("7", min(3, n-k)))
		}
		return out
	}
	for n := 1; n <= 10; n++ {
		digits := strings.Repeat("7", n)
		if n < 3 {
			if got, want := tok.preSplit(" "+digits), []string{" " + digits}; !sameStrings(got, want) {
				t.Errorf("%d-digit run next to a space split as %q, want %q: a short run is gap "+
					"text and the gap joins it", n, got, want)
			}
			if got, want := tok.preSplit(digits), []string{digits}; !sameStrings(got, want) {
				t.Errorf("%d-digit run split as %q, want %q", n, got, want)
			}
			continue
		}
		if got, want := tok.preSplit(" "+digits), append([]string{" "}, groups(n)...); !sameStrings(got, want) {
			t.Errorf("%d-digit run next to a space split as %q, want %q", n, got, want)
		}
		if got, want := tok.preSplit("x"+digits), append([]string{"x"}, groups(n)...); !sameStrings(got, want) {
			t.Errorf("%d-digit run after a letter split as %q, want %q", n, got, want)
		}
	}
}

// TestHistoryCliticCaseFolding checks the per-family folding rule: llama3's expression
// carries (?i), qwen2 and bailingmoe spell every letter both ways, and gpt2's and
// starcoder's list lower-case clitics only.
//
// Regression: f0ea510 every family with a contraction alternative was matched
// case-insensitively, so "DON'T" gave gpt2 the same split as llama3. The rule is not "fold"
// or "do not fold" globally; it differs by family, which is why the test names the families
// rather than one input.
func TestHistoryCliticCaseFolding(t *testing.T) {
	folded := []preType{preQwen2, preLlama3, preBailingMoE}
	unfolded := []preType{preGPT2, preStarCoder}

	for _, fam := range folded {
		tok := &Tokenizer{pre: fam}
		for _, c := range qwen2Contractions {
			upper := "'" + strings.ToUpper(c[1:])
			if got, want := tok.preSplit("DON"+upper), []string{"DON", upper}; !sameStrings(got, want) {
				t.Errorf("pre=%v preSplit(%q) = %q, want %q: this family's expression folds "+
					"the clitic's case", fam, "DON"+upper, got, want)
			}
			if got, want := tok.preSplit("DON"+c), []string{"DON", c}; !sameStrings(got, want) {
				t.Errorf("pre=%v preSplit(%q) = %q, want %q", fam, "DON"+c, got, want)
			}
		}
	}

	for _, fam := range unfolded {
		tok := &Tokenizer{pre: fam}
		for _, c := range qwen2Contractions {
			upper := "'" + strings.ToUpper(c[1:])
			if got, want := tok.preSplit("DON"+upper), []string{"DON", "'", upper[1:]}; !sameStrings(got, want) {
				t.Errorf("pre=%v preSplit(%q) = %q, want %q: this family's expression lists "+
					"lower-case clitics only", fam, "DON"+upper, got, want)
			}
			if got, want := tok.preSplit("DON"+c), []string{"DON", c}; !sameStrings(got, want) {
				t.Errorf("pre=%v preSplit(%q) = %q, want %q", fam, "DON"+c, got, want)
			}
		}
	}
}

// TestHistoryCoderCJKRanges checks deepseek-coder's CJK class, which is not the class the
// other families use: its middle range starts at U+0800, so characters such as an em space
// are CJK runs rather than gap text that a punctuation prefix can absorb.
//
// Regression: a9b8cbe the family reused the narrow three-range class
// ([U+4E00-U+9FA5], hiragana, katakana), so U+2003 stayed glued to the comma after it. The
// contrast with a plain space in the same position is what shows the class is doing the work.
func TestHistoryCoderCJKRanges(t *testing.T) {
	tok := &Tokenizer{pre: preDeepseekCoder}
	inside := []rune{0x0800, 0x0801, 0x2003, 0x2FFF, 0x3000, 0x4DFF, 0x4E00, 0x9FA5, 0xAC00, 0xD7FF}
	for _, r := range inside {
		if !isCoderCJKAt(string(r)) {
			t.Errorf("U+%04X is inside deepseek-coder's CJK class but is not reported as CJK", r)
		}
		in := "a" + string(r) + ","
		if got, want := tok.preSplit(in), []string{"a", string(r), ","}; !sameStrings(got, want) {
			t.Errorf("preSplit(%q) = %q, want %q: the CJK character must not stay glued to the "+
				"punctuation after it", in, got, want)
		}
	}
	for _, r := range []rune{0x07FF, 0x9FA6, 0xD800, 0xE000} {
		if isCoderCJKAt(string(r)) {
			t.Errorf("U+%04X is outside deepseek-coder's CJK class but is reported as CJK", r)
		}
	}
	// A plain space is not in the class, so the punctuation prefix in front of "," takes it.
	// Without this half, a class widened to everything would pass the loop above.
	if got, want := tok.preSplit("a ,"), []string{"a", " ,"}; !sameStrings(got, want) {
		t.Errorf("preSplit(%q) = %q, want %q: a character outside the class must not be cut out "+
			"of the punctuation prefix", "a ,", got, want)
	}
}

// TestHistorySpecialIDsFitInt32 checks that a special-token id is accepted exactly when an
// int32 can hold it.
//
// Regression: cbbcd11 ids are read as uint32 and stored as int32, and every "does this model
// have one" check tests >= 0, so a BOS at 2^31 became -1 and Encode with addSpecial silently
// emitted nothing. The bound is the int32 range rather than the vocabulary size, because an
// id outside the vocabulary is legitimate (NoEOSSentinel relies on it).
func TestHistorySpecialIDsFitInt32(t *testing.T) {
	build := func(t *testing.T, key string, id int64) error {
		t.Helper()
		// Set the other id explicitly so the fixture's zero-value default (which fills in
		// 1 and 2) cannot overwrite a deliberate zero.
		m := gguftestModelWithIDs()
		switch key {
		case "tokenizer.ggml.bos_token_id":
			m.BOSID = int(id)
		case "tokenizer.ggml.eos_token_id":
			m.EOSID = int(id)
		default:
			t.Fatalf("no fixture field for %s", key)
		}
		f, err := ggufOpenModel(t, m)
		if err != nil {
			return err
		}
		_, err = New(f)
		return err
	}

	accepted := []int64{0, 1, 3, 1 << 20, math.MaxInt32 - 1, math.MaxInt32}
	refused := []int64{1 << 31, 1<<31 + 1, 3 << 30, math.MaxUint32}
	for _, key := range []string{
		"tokenizer.ggml.bos_token_id",
		"tokenizer.ggml.eos_token_id",
	} {
		for _, id := range accepted {
			if err := build(t, key, id); err != nil {
				t.Errorf("%s = %d was refused, but it fits the int32 an index uses: %v", key, id, err)
			}
		}
		for _, id := range refused {
			err := build(t, key, id)
			if err == nil {
				t.Errorf("%s = %d was accepted; it truncates to a negative int32", key, id)
				continue
			}
			for _, want := range []string{key, strconv.FormatInt(id, 10), "int32"} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("%s = %d: error %q does not name %q", key, id, err, want)
				}
			}
		}
	}
}

// TestHistoryEncodeWithSpecialsAddsOnePrefix checks that cutting text at control markers does
// not change the text around them: decoding the marked sequence has to give the same text as
// decoding the markers' removal.
//
// Regression: cf6302d the SentencePiece dummy space was added per gap rather than once per
// sequence, so "the<|marker|> garden" became "the  garden". The rule is about any number of
// markers in any positions, which is why the test crosses fragments rather than repeating
// the one string.
func TestHistoryEncodeWithSpecialsAddsOnePrefix(t *testing.T) {
	tok := newTestTokenizer(t)
	// Ids 1 and 2 are Control in the fixture vocabulary, so Decode drops them and the property
	// is about the ordinary text on either side of the marker.
	tok.specials = []specialToken{{text: "<|m|>", id: 1}, {text: "<|e|>", id: 2}}
	markers := []string{"<|m|>", "<|e|>"}
	fragments := []string{"", "the", " the", "garden", " garden", "two  spaces", "中文", "a b"}
	strip := strings.NewReplacer(markers[0], "", markers[1], "").Replace

	decode := func(ids []int32) string { return tok.Decode(ids) }
	for _, marker := range markers {
		for _, a := range fragments {
			for _, b := range fragments {
				marked := a + marker + b
				got := decode(tok.EncodeWithSpecials(marked, false))
				want := decode(tok.Encode(strip(marked), false))
				if got != want {
					t.Errorf("EncodeWithSpecials(%q) decodes to %q, but the same text without the "+
						"marker decodes to %q", marked, got, want)
				}
			}
		}
	}
	for _, marked := range []string{"<s>", "<s><s>", "a<s><s>b", "<s> a", "a <s>", "<s>  b", "a  <s>"} {
		got := decode(tok.EncodeWithSpecials(marked, false))
		want := decode(tok.Encode(strip(marked), false))
		if got != want {
			t.Errorf("EncodeWithSpecials(%q) decodes to %q, want %q", marked, got, want)
		}
	}
}

// TestHistoryMergeOrderIsDecidedByRank checks that the merge table's order is the rule: for
// a table applied by an independent lowest-rank-first simulation, the encoder produces the
// same segmentation on every text.
//
// Regression: 401a1a1 makes the merge list's rank order the definition of a byte-level BPE
// tokenization rather than a scoring heuristic. The reference below does not use this
// package's heap, so a comparator, tie-break, or stale-entry mistake shows up as a different
// token sequence.
func TestHistoryMergeOrderIsDecidedByRank(t *testing.T) {
	// Every string over {a,b,c} up to length three is a piece, so any merge the table
	// permits produces another piece and the final symbols are always tokens.
	var pieces []string
	for n := 1; n <= 3; n++ {
		var grow func(prefix string)
		grow = func(prefix string) {
			if len(prefix) == n {
				pieces = append(pieces, prefix)
				return
			}
			for _, r := range "abc" {
				grow(prefix + string(r))
			}
		}
		grow("")
	}
	pieceSet := make(map[string]bool, len(pieces))
	for _, p := range pieces {
		pieceSet[p] = true
	}
	// Every pair whose concatenation is still a piece is a legal merge rule; the list assigns
	// each a distinct rank in a shuffled order.
	var pairs []string
	for _, l := range pieces {
		for _, r := range pieces {
			if pieceSet[l+r] {
				pairs = append(pairs, l+"\x00"+r)
			}
		}
	}
	rng := rand.New(rand.NewPCG(7, 11))
	rng.Shuffle(len(pairs), func(i, j int) { pairs[i], pairs[j] = pairs[j], pairs[i] })
	merges := make(map[string]int, len(pairs))
	for rank, pair := range pairs {
		merges[pair] = rank
	}
	index := make(map[string]int32, len(pieces))
	for i, p := range pieces {
		index[p] = int32(i)
	}
	tok := &Tokenizer{
		tokens:    pieces,
		scores:    make([]float32, len(pieces)),
		types:     make([]TokenType, len(pieces)),
		index:     index,
		merges:    merges,
		byteID:    fillNeg1(),
		unknownID: -1,
		bosID:     -1,
		eosID:     -1,
	}

	reference := func(text string) []string {
		syms := make([]string, 0, len(text))
		for _, r := range text {
			syms = append(syms, string(r))
		}
		for {
			best, bestRank := -1, math.MaxInt
			for i := 0; i+1 < len(syms); i++ {
				rank, ok := merges[syms[i]+"\x00"+syms[i+1]]
				if !ok || !pieceSet[syms[i]+syms[i+1]] {
					continue
				}
				if rank < bestRank {
					best, bestRank = i, rank
				}
			}
			if best < 0 {
				return syms
			}
			syms[best] += syms[best+1]
			syms = append(syms[:best+1], syms[best+2:]...)
		}
	}

	texts := []string{"a", "ab", "abc", "abab", "aabbcc", "cabca", "bbbb", "acb", "ccabba"}
	for range 40 {
		n := 1 + rng.IntN(8)
		var b strings.Builder
		for range n {
			b.WriteRune(rune("abc"[rng.IntN(3)]))
		}
		texts = append(texts, b.String())
	}
	for _, text := range texts {
		got := tok.encodeChunk(text)
		want := make([]int32, 0, len(text))
		for _, sym := range reference(text) {
			id, ok := index[sym]
			if !ok {
				t.Fatalf("reference produced %q, which is not a piece; the fixture is wrong", sym)
			}
			want = append(want, id)
		}
		if len(got) != len(want) {
			t.Errorf("encodeChunk(%q) = %v, want the rank simulation's %v", text, got, want)
			continue
		}
		for i := range want {
			if got[i] != want[i] {
				t.Errorf("encodeChunk(%q) = %v, want the rank simulation's %v", text, got, want)
				break
			}
		}
	}
}

// gguftestModelWithIDs is the fixture used by the special-id property: a vocabulary whose
// first entries exist so a BOS or EOS inside int32 is a real id as well as a legal one.
func gguftestModelWithIDs() gguftest.Model {
	return gguftest.Model{Vocab: []string{"<unk>", "<s>", "</s>", "a", "b"}, BOSID: 1, EOSID: 2}
}

// ggufOpenModel writes m and parses it, so the test exercises the same load path a caller
// does. Kept here rather than inferred from another file: the special-id rule lives in New,
// which only reads a *gguf.File.
func ggufOpenModel(t *testing.T, m gguftest.Model) (*gguf.File, error) {
	t.Helper()
	f, err := gguf.Open(m.Write(t, t.TempDir()))
	if err != nil {
		return nil, fmt.Errorf("Open: %w", err)
	}
	return f, nil
}

// The tests below are the second pass over the first round's "covered" rows: those fixes
// had a hand-written regression case, and each test here states the rule that case is an
// instance of over a generated domain.

// TestHistoryByteLevelInferenceFromMarkers checks the rule used when tokenizer.ggml.model
// is absent: a vocabulary is byte-level exactly when it carries GPT-2's escaped space and
// newline pieces and no SentencePiece marker. An explicit model key overrides the inference.
//
// Regression: 0231f0a an absent key was read as SentencePiece, so a byte-level vocabulary
// decoded to "Ġ" and "Ċ" instead of spaces and newlines. The fix identifies the family from
// the vocabulary; the input family is every combination of the three marker pieces.
func TestHistoryByteLevelInferenceFromMarkers(t *testing.T) {
	base := []string{"<unk>", "<s>", "</s>", "a", "b"}
	markers := []string{"\u0120", "\u010a", "\u2581"} // escaped space, escaped newline, SentencePiece space
	for mask := range 8 {
		vocab := append([]string(nil), base...)
		for i, m := range markers {
			if mask&(1<<i) != 0 {
				vocab = append(vocab, m)
			}
		}
		m := gguftest.Model{Vocab: vocab, NoBytes: true, OmitTokenizerModel: true, ContextLen: 64}
		f, err := gguf.Open(m.Write(t, t.TempDir()))
		if err != nil {
			t.Fatalf("markers %03b: Open: %v", mask, err)
		}
		tok, err := New(f)
		if err != nil {
			t.Fatalf("markers %03b: New: %v", mask, err)
		}
		// Both byte-level markers and no SentencePiece marker.
		want := mask&1 != 0 && mask&2 != 0 && mask&4 == 0
		if tok.byteLevel != want {
			t.Errorf("markers space=%v newline=%v sentencepiece=%v: byteLevel = %v, want %v",
				mask&1 != 0, mask&2 != 0, mask&4 != 0, tok.byteLevel, want)
		}
	}

	// The key, when present, is the answer: markers are not consulted.
	for _, c := range []struct {
		model string
		want  bool
	}{{"gpt2", true}, {"llama", false}} {
		m := gguftest.Model{Vocab: append(append([]string(nil), base...), markers...),
			TokenizerModel: c.model, NoBytes: true, ContextLen: 64}
		f, err := gguf.Open(m.Write(t, t.TempDir()))
		if err != nil {
			t.Fatalf("model %q: Open: %v", c.model, err)
		}
		tok, err := New(f)
		if err != nil {
			t.Fatalf("model %q: New: %v", c.model, err)
		}
		if tok.byteLevel != c.want {
			t.Errorf("explicit model %q: byteLevel = %v, want %v", c.model, tok.byteLevel, c.want)
		}
	}
}

// TestHistoryByteRunsDecodeAsValidUTF8 checks that a run of byte pieces, whatever its bytes,
// renders through the same UTF-8 validity rule as any other byte string: valid sequences
// stay, invalid ones become U+FFFD once per run.
//
// Regression: a5d8f9f byte-level pieces were rendered one at a time, so the two halves of a
// character emitted invalid UTF-8 instead of waiting for each other. The domain is every
// one- and two-byte run, which is exactly where a per-piece renderer and a buffering one
// differ.
func TestHistoryByteRunsDecodeAsValidUTF8(t *testing.T) {
	tok := bpeFixture(t, gguftest.Model{TokenizerModel: "gpt2"})
	idFor := func(b byte) int32 {
		t.Helper()
		id, ok := tok.index[string(bpeRunes[b])]
		if !ok {
			t.Fatalf("the fixture has no piece for byte 0x%02X", b)
		}
		return id
	}
	render := func(bs ...byte) string { return strings.ToValidUTF8(string(bs), "\uFFFD") }

	for b := 0; b < 256; b++ {
		got := tok.Decode([]int32{idFor(byte(b))})
		if want := render(byte(b)); got != want {
			t.Errorf("Decode of byte 0x%02X = %q, want %q", b, got, want)
		}
	}
	for a := 0; a < 256; a++ {
		for b := 0; b < 256; b++ {
			got := tok.Decode([]int32{idFor(byte(a)), idFor(byte(b))})
			if want := render(byte(a), byte(b)); got != want {
				t.Errorf("Decode of bytes 0x%02X 0x%02X = %q, want %q", a, b, got, want)
			}
		}
	}
	// A complete multi-byte character assembled from its pieces must not be replaced.
	for _, r := range []rune{'é', '€', '中', '😀'} {
		var ids []int32
		for _, b := range []byte(string(r)) {
			ids = append(ids, idFor(b))
		}
		if got := tok.Decode(ids); got != string(r) {
			t.Errorf("Decode of U+%04X from % x = %q, want %q", r, []byte(string(r)), got, string(r))
		}
	}
}

// TestHistoryLeadingSpaceRoundTrip checks that Decode is the inverse of Encode for any
// number of leading spaces in both vocabulary families, and that DecodeCompletion removes
// exactly one of them.
//
// Regression: 64afc62 Decode trimmed one leading space unconditionally, which is right for
// SentencePiece (the encoder added it) and wrong for byte-level BPE (the caller wrote it);
// the fix split the rendering decision out into DecodeCompletion.
func TestHistoryLeadingSpaceRoundTrip(t *testing.T) {
	fixtures := map[string]*Tokenizer{
		"sentencepiece": newTestTokenizer(t),
		"byte-level":    bpeFixture(t, gguftest.Model{TokenizerModel: "gpt2"}),
	}
	for name, tok := range fixtures {
		for n := 0; n <= 5; n++ {
			for _, body := range []string{"", "a", "a b", "a  b", "the cat"} {
				text := strings.Repeat(" ", n) + body
				ids := tok.Encode(text, false)
				if got := tok.Decode(ids); got != text {
					t.Errorf("%s: Decode(Encode(%q)) = %q, want the input back", name, text, got)
				}
				if got, want := tok.DecodeCompletion(ids), strings.TrimPrefix(text, " "); got != want {
					t.Errorf("%s: DecodeCompletion(Encode(%q)) = %q, want %q (exactly one space)",
						name, text, got, want)
				}
			}
		}
	}
}

// TestHistoryStreamDropsOneLeadingSpace checks the streaming form of the same rule for any
// number of leading spaces: the first emitted text drops one space and no later piece does.
//
// Regression: 04bcd2e the stream decoder dropped a leading space on a marker path every
// time it saw one, and a byte-token path bypassed the rule entirely, so a prompt with three
// leading spaces lost all three while Decode lost one. The domain is the leading-space count
// and both routes a space can take (word marker vs byte token).
func TestHistoryStreamDropsOneLeadingSpace(t *testing.T) {
	spm := newTestTokenizer(t)
	byteLevel := bpeFixture(t, gguftest.Model{TokenizerModel: "gpt2"})
	// The whole-sequence counterpart depends on the family, and the asymmetry is the rule
	// the two methods state: Decode is the inverse of Encode (so a SentencePiece dictionary's
	// dummy prefix is already gone by the time a whole sequence is decoded), while a
	// byte-level vocabulary's caller-written space is real and only DecodeCompletion takes it
	// off. The stream drops exactly one space in both cases, so it matches Decode for
	// SentencePiece and DecodeCompletion for byte-level BPE.
	fixtures := []struct {
		name string
		tok  *Tokenizer
		want func([]int32) string
	}{
		{"sentencepiece", spm, spm.Decode},
		{"byte-level", byteLevel, byteLevel.DecodeCompletion},
	}
	texts := []string{
		"a", " a", "  a", "   a", " a  b", "  ", "  中", "中", " 中 a",
	}
	for _, f := range fixtures {
		for _, text := range texts {
			ids := f.tok.Encode(text, false)
			want := f.want(ids)
			dec := f.tok.Seq()
			var got strings.Builder
			for _, id := range ids {
				piece := dec.Token(id)
				if !utf8.ValidString(piece) {
					t.Errorf("%s %q: token %d streamed invalid UTF-8 %q", f.name, text, id, piece)
				}
				got.WriteString(piece)
			}
			got.WriteString(dec.Flush())
			if got.String() != want {
				t.Errorf("%s: streamed %q = %q, whole-sequence decoding gives %q",
					f.name, text, got.String(), want)
			}
		}
	}
}

// TestHistorySpaceEncodingPerFamily checks the convention each vocabulary family uses for a
// space: SentencePiece folds every space into U+2581 (plus the one the encoder prepends),
// byte-level BPE leaves it as the escaped rune U+0120 and adds nothing.
//
// Regression: 2273fd1 encoding folded every space into U+2581 regardless of family, so a
// GPT-2 vocabulary -- which has no such piece -- dropped every space: "The capital of
// France is" encoded as "ThecapitalofFranceis". The assertion counts the marker the family
// is supposed to use, so an encoder and decoder that are wrong together cannot pass.
func TestHistorySpaceEncodingPerFamily(t *testing.T) {
	type fixture struct {
		name   string
		tok    *Tokenizer
		marker string
		prefix int
		absent string
	}
	fixtures := []fixture{
		{name: "sentencepiece", tok: newTestTokenizer(t), marker: "\u2581", prefix: 1, absent: "\u0120"},
		{name: "byte-level", tok: bpeFixture(t, gguftest.Model{TokenizerModel: "gpt2"}),
			marker: "\u0120", prefix: 0, absent: "\u2581"},
	}
	for _, f := range fixtures {
		for spaces := 0; spaces <= 4; spaces++ {
			text := "a" + strings.Repeat(" ", spaces) + "b"
			ids := f.tok.Encode(text, false)
			if got := f.tok.Decode(ids); got != text {
				t.Errorf("%s: round trip of %q = %q", f.name, text, got)
			}
			count := 0
			for _, id := range ids {
				surface := f.tok.tokens[id]
				count += strings.Count(surface, f.marker)
				if strings.Contains(surface, f.absent) {
					t.Errorf("%s: piece %q uses %q, which belongs to the other family",
						f.name, surface, f.absent)
				}
			}
			if want := f.prefix + spaces; count != want {
				t.Errorf("%s: %q encoded with %d %q markers, want %d (one prefix + each space)",
					f.name, text, count, f.marker, want)
			}
		}
	}
}

// TestHistoryPieceBytesInvertsEveryEscapedRune checks that every one of the 256 escaped
// pieces stands for exactly the byte its rune encodes, and that decoding it renders that
// byte through the UTF-8 rule.
//
// Regression: c8de205 decoding assumed SentencePiece, so a GPT-2 vocabulary's "Ġ" and "Ċ"
// came out literally; the inverse table has to cover the whole byte range, not the printable
// part that early tests happened to use.
func TestHistoryPieceBytesInvertsEveryEscapedRune(t *testing.T) {
	tok := bpeFixture(t, gguftest.Model{TokenizerModel: "gpt2"})
	if !tok.byteLevel {
		t.Fatal("the fixture is not byte-level, so this test would check the SentencePiece path")
	}
	for b := 0; b < 256; b++ {
		id, ok := tok.index[string(bpeRunes[byte(b)])]
		if !ok {
			t.Fatalf("the fixture has no piece for byte 0x%02X", b)
		}
		if got := tok.PieceBytes(id); !bytes.Equal(got, []byte{byte(b)}) {
			t.Errorf("PieceBytes of byte 0x%02X = % x, want % x", b, got, []byte{byte(b)})
		}
		want := strings.ToValidUTF8(string([]byte{byte(b)}), "\uFFFD")
		if got := tok.Decode([]int32{id}); got != want {
			t.Errorf("Decode of byte 0x%02X = %q, want %q", b, got, want)
		}
	}
}

// TestHistoryStreamPrefixesMatchDecodeCompletion checks the streaming contract over every
// prefix of characters whose UTF-8 encoding spans one to four tokens: the concatenation of
// Token and Flush equals DecodeCompletion for the same ids, and every piece is valid UTF-8.
//
// Regression: f45766a a byte-level piece was rendered in isolation by StreamDecoder.Token,
// so the first character of a Chinese reply arrived as U+FFFD while the non-streaming body
// had the real one; a partial tail also had to be flushed at the end rather than dropped.
func TestHistoryStreamPrefixesMatchDecodeCompletion(t *testing.T) {
	tok := bpeFixture(t, gguftest.Model{TokenizerModel: "gpt2"})
	idFor := func(b byte) int32 {
		t.Helper()
		id, ok := tok.index[string(bpeRunes[b])]
		if !ok {
			t.Fatalf("the fixture has no piece for byte 0x%02X", b)
		}
		return id
	}
	for _, r := range []rune{'a', '\u007f', 'é', '€', '中', '😀', '\u0301'} {
		bs := []byte(string(r))
		ids := make([]int32, len(bs))
		for i, b := range bs {
			ids[i] = idFor(b)
		}
		for n := 0; n <= len(ids); n++ {
			want := tok.DecodeCompletion(ids[:n])
			dec := tok.Seq()
			var got strings.Builder
			for _, id := range ids[:n] {
				piece := dec.Token(id)
				if !utf8.ValidString(piece) {
					t.Errorf("U+%04X prefix %d: streamed invalid UTF-8 %q", r, n, piece)
				}
				got.WriteString(piece)
			}
			got.WriteString(dec.Flush())
			if got.String() != want {
				t.Errorf("U+%04X prefix %d (% x): streamed %q, DecodeCompletion gives %q",
					r, n, bs[:n], got.String(), want)
			}
		}
	}
}
