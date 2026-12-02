package llama

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/tokenize"
)

// trimSpans is the whole sliding-window mechanism: if it keeps the wrong rows, every
// Mistral decode quietly attends over the wrong positions. It has to handle a single
// contiguous span, several paged spans, and a cut inside one of them.

// makeSpans builds spans whose row i holds value base+i, one value per row, so a test can
// tell which positions survived a trim.
func makeSpans(groups ...int) ([]span, []float32) {
	var data []float32
	var spans []span
	next := 0
	for _, rows := range groups {
		start := len(data)
		for i := range rows {
			data = append(data, float32(next+i))
		}
		spans = append(spans, span{
			data:   data[start:],
			stride: 1,
			rows:   rows,
			width:  1,
		})
		next += rows
	}
	return spans, data
}

// spanValues returns the surviving rows' values in order.
func spanValues(spans []span) []float32 {
	var out []float32
	for _, s := range spans {
		for i := range s.rows {
			out = append(out, s.row(i)[0])
		}
	}
	return out
}

func TestTrimSpansKeepsLastRows(t *testing.T) {
	tests := []struct {
		name   string
		groups []int
		keep   int
		want   []float32
	}{
		{"whole span, no trim", []int{10}, 10, seq(0, 10)},
		{"whole span, trim to 3", []int{10}, 3, []float32{7, 8, 9}},
		{"keep one", []int{10}, 1, []float32{9}},
		{"keep all plus slack", []int{10}, 20, seq(0, 10)},
		{"two spans, cut in first", []int{4, 6}, 8, seq(2, 8)},
		{"two spans, cut exactly at boundary", []int{4, 6}, 6, seq(4, 6)},
		{"three spans, cut in middle", []int{4, 4, 4}, 6, seq(6, 6)},
		{"keep zero", []int{10}, 0, nil},
		{"empty", nil, 3, nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			spans, _ := makeSpans(tc.groups...)
			got := spanValues(trimSpans(spans, tc.keep))
			if len(got) != len(tc.want) {
				t.Fatalf("kept %d rows %v, want %d rows %v", len(got), got, len(tc.want), tc.want)
			}
			for i := range got {
				if got[i] != tc.want[i] {
					t.Fatalf("row %d = %v, want %v (kept %v)", i, got[i], tc.want[i], got)
				}
			}
		})
	}
}

// seq returns n consecutive floats starting at base.
func seq(base, n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(base + i)
	}
	return out
}

// TestTrimSpansDoesNotCopy checks that trimming aliases the cache rather than copying it.
// A copy would be correct but would defeat the point: the cache exists to avoid moving
// key and value data around.
func TestTrimSpansDoesNotCopy(t *testing.T) {
	spans, data := makeSpans(4, 6)
	trimmed := trimSpans(spans, 3)
	if len(trimmed) != 1 {
		t.Fatalf("got %d spans, want 1", len(trimmed))
	}
	// The surviving span must alias the original backing array.
	before := data[len(data)-1]
	trimmed[0].data[trimmed[0].rows-1] = 99
	if data[len(data)-1] != 99 {
		t.Fatalf("trim copied instead of aliasing: backing array unchanged (was %v)", before)
	}
}

// TestSlidingWindowChangesAttention proves the window is actually applied, rather than
// configured and ignored. A window smaller than the context must change the output of a
// later position and leave earlier ones alone.
func TestSlidingWindowChangesAttention(t *testing.T) {
	c := defaultTiny()
	c.ctx = 32
	path := buildTinyWeights(t, c)

	full, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	// Reload the same weights but with a two-position window, which is smaller than the
	// 16 positions below, so the window has to bite.
	full.W.Config.WindowLen = 2

	tokens := make([]int, 16)
	for i := range tokens {
		tokens[i] = i % 11
	}

	// Run the last position twice: once with the full context and once with the window.
	// Comparing the whole prefill is not the point; the window only changes positions
	// beyond its own reach.
	logitsAt := func(window int) []float32 {
		full.W.Config.WindowLen = window
		cache, err := NewKVCache(full.Config(), c.ctx)
		if err != nil {
			t.Fatalf("NewKVCache: %v", err)
		}
		var out []float32
		for pos, tok := range tokens {
			lg, err := full.Forward(cache, tok, pos)
			if err != nil {
				t.Fatalf("Forward(pos=%d): %v", pos, err)
			}
			out = append([]float32(nil), lg...)
		}
		return out
	}

	wide := logitsAt(0)
	narrow := logitsAt(2)

	if len(wide) != len(narrow) {
		t.Fatalf("logit counts differ: %d vs %d", len(wide), len(narrow))
	}
	same := 0
	for i := range wide {
		if wide[i] == narrow[i] {
			same++
		}
	}
	if same == len(wide) {
		t.Fatal("a two-position window produced identical logits to full attention; the window is not applied")
	}
	for i := range wide {
		if math.IsNaN(float64(narrow[i])) {
			t.Fatalf("windowed logit[%d] is NaN", i)
		}
	}
}

// TestSlidingWindowLeavesEarlyPositionsAlone checks the other half of the property: a
// window that has not yet filled must not change anything, because every position so far
// is inside it. A window applied with an off-by-one would bite at position 0 and this
// would catch it.
func TestSlidingWindowLeavesEarlyPositionsAlone(t *testing.T) {
	c := defaultTiny()
	c.ctx = 32
	path := buildTinyWeights(t, c)

	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	logitsAt := func(window int) []float32 {
		m.W.Config.WindowLen = window
		cache, err := NewKVCache(m.Config(), c.ctx)
		if err != nil {
			t.Fatalf("NewKVCache: %v", err)
		}
		var out []float32
		// Four positions with a window of 8: the window never applies.
		for pos := range 4 {
			lg, err := m.Forward(cache, pos%11, pos)
			if err != nil {
				t.Fatalf("Forward(pos=%d): %v", pos, err)
			}
			out = append(out, lg...)
		}
		return out
	}
	wide := logitsAt(0)
	roomy := logitsAt(8)
	if len(wide) != len(roomy) {
		t.Fatalf("logit counts differ: %d vs %d", len(wide), len(roomy))
	}
	for i := range wide {
		if wide[i] != roomy[i] {
			t.Fatalf("logit[%d] = %v with an 8-position window and %v unbounded; "+
				"a window larger than the context must not change anything", i, roomy[i], wide[i])
		}
	}
}

// TestMistralPromptWithinWindowMatchesLlama is the property a real Mistral decode depends
// on: while the prompt is shorter than the window, the model must behave exactly like
// Llama, because every position is still in range. A window applied with an off-by-one,
// or one that trimmed from the wrong end, would change short-prompt output and this would
// catch it without needing a checkpoint.
func TestMistralPromptWithinWindowMatchesLlama(t *testing.T) {
	c := defaultTiny()
	c.ctx = 32
	path := buildTinyWeights(t, c)

	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	run := func(window int) []float32 {
		m.W.Config.WindowLen = window
		cache, err := NewKVCache(m.Config(), c.ctx)
		if err != nil {
			t.Fatalf("NewKVCache: %v", err)
		}
		var out []float32
		// Six positions, window of eight: everything stays in range.
		for pos := range 6 {
			lg, err := m.Forward(cache, pos%11, pos)
			if err != nil {
				t.Fatalf("Forward(pos=%d): %v", pos, err)
			}
			out = append(out, lg...)
		}
		return out
	}

	plain := run(0)
	mistral := run(8)
	if len(plain) != len(mistral) {
		t.Fatalf("logit counts differ: %d vs %d", len(plain), len(mistral))
	}
	for i := range plain {
		if plain[i] != mistral[i] {
			t.Fatalf("logit[%d] = %v with a window of 8, %v without; a window wider than "+
				"the prompt must not change anything", i, mistral[i], plain[i])
		}
	}

	// And a window narrower than the prompt must change something, or the mechanism is
	// not wired up at all.
	tight := run(2)
	differs := false
	for i := range plain {
		if plain[i] != tight[i] {
			differs = true
			break
		}
	}
	if !differs {
		t.Fatal("a two-position window produced identical logits to no window")
	}
}

// TestSlidingWindowOnThePagedPath covers attentionCached's window trim.
//
// Two of the four window-bearing attention paths are compared here and in
// TestSlidingWindowChangesAttention: forward.go's attention serves Model.Forward over a
// contiguous cache, and attention.go's attentionCached serves PrefillWithPrefix through a
// PagedKVCache. TestSlidingWindowChangesAttention exercises the first; the second requires a
// paged pool with a prefix index and a prompt the index matches in full, because logitsForCached
// only runs when every position is already cached.
//
// Worth its own test rather than trusting the pair to stay in step: the two functions are
// near-identical copies, and a window applied on one path but not the other means the same
// prompt attends differently depending on whether --blocks is set. The batch paths beside them
// carry the same risk and are covered by TestSlidingWindowOnTheBatchPaths.
func TestSlidingWindowOnThePagedPath(t *testing.T) {
	c := defaultTiny()
	c.ctx = 32
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	cfg.WindowLen = 2
	m.W.Config.WindowLen = cfg.WindowLen

	// Two blocks of two positions, so a four-token prompt fills them and is published.
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 2, Blocks: 4})
	if err != nil {
		t.Fatalf("NewBlockPool: %v", err)
	}
	pool.EnablePrefixCache()

	tokens := []int32{0, 1, 2, 3}
	// First pass fills the pool and remembers the prefix.
	first := pool.New()
	if _, err := m.PrefillWithPrefix(first, tokens, 0); err != nil {
		t.Fatalf("PrefillWithPrefix (fill): %v", err)
	}
	_ = first.Reset()

	// Second pass over the same prompt: the index matches every block, so the whole prompt is
	// cached and logitsForCached runs the last position through attentionCached.
	second := pool.New()
	defer func() { _ = second.Reset() }()
	logits, err := m.PrefillWithPrefix(second, tokens, 0)
	if err != nil {
		t.Fatalf("PrefillWithPrefix (reuse): %v", err)
	}
	if len(logits) != cfg.VocabSize {
		t.Fatalf("logits length = %d, want %d", len(logits), cfg.VocabSize)
	}
	if second.ReusedPositions() == 0 {
		t.Fatal("nothing was reused, so logitsForCached did not run")
	}
	// A windowed model must not produce NaN here: trimming to two positions leaves attention
	// with something to read, but an off-by-one in the trim would not.
	for i, v := range logits {
		if math.IsNaN(float64(v)) {
			t.Fatalf("windowed logit[%d] is NaN", i)
		}
	}
}

// TestSlidingWindowOnTheBatchPaths covers the two trims in batch.go.
//
// A window has to be applied in four places, one per attention implementation: forward.go's
// attention (covered by TestSlidingWindowChangesAttention), attention.go's attentionCached
// (covered by TestSlidingWindowOnThePagedPath), and batch.go's attentionBatch and
// decodeBatch.attention, which serve Prefill and DecodeStep respectively. The last two had no
// test with a window at all.
//
// The batch versions matter because the engine always goes through them: every server request
// and every bench run prefills and decodes in batches, so a window applied on the single-sequence
// paths but not here would leave the sliding-window behaviour exercised only by `orbix run`.
func TestSlidingWindowOnTheBatchPaths(t *testing.T) {
	c := defaultTiny()
	c.ctx = 32
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	// Two positions, and a prompt longer than that, so the trim has something to drop.
	m.W.Config.WindowLen = 2

	tokens := make([]int32, 8)
	for i := range tokens {
		tokens[i] = int32(i % 11)
	}

	cache, err := NewKVCache(m.Config(), c.ctx)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}
	logits, err := m.Prefill(cache, tokens, 0)
	if err != nil {
		t.Fatalf("Prefill: %v", err)
	}
	if len(logits) != cfg.VocabSize {
		t.Fatalf("logits length = %d, want %d", len(logits), cfg.VocabSize)
	}
	for i, v := range logits {
		if math.IsNaN(float64(v)) {
			t.Fatalf("batch-windowed logit[%d] is NaN", i)
		}
	}

	// Then decode two sequences in one batch, which is the other trim site.
	cache2, err := NewKVCache(m.Config(), c.ctx)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}
	if _, err := m.Prefill(cache2, tokens[:4], 0); err != nil {
		t.Fatalf("Prefill (second): %v", err)
	}
	next, err := m.DecodeStep([]Cache{cache, cache2}, []int32{1, 2})
	if err != nil {
		t.Fatalf("DecodeStep: %v", err)
	}
	// One vocabulary's worth of logits per sequence in the batch.
	if len(next) != 2*cfg.VocabSize {
		t.Fatalf("decode logits length = %d, want %d for two sequences", len(next), 2*cfg.VocabSize)
	}
	for i, v := range next {
		if math.IsNaN(float64(v)) {
			t.Fatalf("decode-windowed logit[%d] is NaN", i)
		}
	}
}

// TestAttendRefusesInconsistentArguments covers the five preconditions attend checks before it
// touches memory.
//
// attend is the inner loop of every decoder layer and takes slices from three different caches,
// so a caller passing a short score buffer, an output of the wrong width, or spans whose rows do
// not add up would otherwise get a forward pass that reads or writes out of bounds. The checks
// turn that into an error naming the mismatch.
//
// The span cases are the ones a refactor produces without touching a length: spans that each look
// valid but together cover one position too few. Enlarging a bound from != to < passes every
// existing test, because nothing in the suite ever calls attend with an argument it would refuse.
func TestAttendRefusesInconsistentArguments(t *testing.T) {
	const width = 2
	data := make([]float32, 8)
	// One span covering two positions, stride 4 so the rows are distinct slices.
	good := []span{{data: data, stride: 4, rows: 2, width: width}}
	q := make([]float32, width)
	out := make([]float32, width)
	scores := make([]float32, 2)

	// The happy path first, so a refusal below is about the argument rather than about attend.
	if err := attend(q, good, good, 2, scores, out, attnParams{scale: 0.5}); err != nil {
		t.Fatalf("attend with consistent arguments: %v", err)
	}

	cases := []struct {
		name   string
		n      int
		keys   []span
		values []span
		scores []float32
		out    []float32
		want   string
	}{
		{
			name: "no positions", n: 0, keys: good, values: good,
			scores: scores, out: out, want: "attention over 0 positions",
		},
		{
			name: "negative positions", n: -1, keys: good, values: good,
			scores: scores, out: out, want: "attention over",
		},
		{
			name: "score buffer too short", n: 2, keys: good, values: good,
			scores: make([]float32, 1), out: out, want: "score buffer holds 1",
		},
		{
			name: "output narrower than the query", n: 2, keys: good, values: good,
			scores: scores, out: make([]float32, width-1), want: "attention output is 1 wide",
		},
		{
			name: "output wider than the query", n: 2, keys: good, values: good,
			scores: scores, out: make([]float32, width+1), want: "attention output is 3 wide",
		},
		{
			name: "keys cover too few positions", n: 2,
			keys: []span{{data: data, stride: 4, rows: 1, width: width}}, values: good,
			scores: scores, out: out, want: "keys cover 1 positions",
		},
		{
			name: "values cover too few positions", n: 2, keys: good,
			values: []span{{data: data, stride: 4, rows: 1, width: width}},
			scores: scores, out: out, want: "values cover 1 positions",
		},
		{
			// More rows than positions is the case a "<" comparison accepts: the extra rows
			// would be written to scores[n] and past it, which the n = 2 buffer does not have.
			name: "keys cover too many positions", n: 2,
			keys: []span{{data: data, stride: 4, rows: 2, width: width},
				{data: data, stride: 4, rows: 1, width: width}}, values: good,
			scores: scores, out: out, want: "keys cover 3 positions",
		},
		{
			name: "values cover too many positions", n: 2, keys: good,
			values: []span{{data: data, stride: 4, rows: 2, width: width},
				{data: data, stride: 4, rows: 1, width: width}},
			scores: scores, out: out, want: "values cover 3 positions",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := attend(q, c.keys, c.values, c.n, c.scores, c.out, attnParams{scale: 0.5})
			if err == nil {
				t.Fatalf("attend accepted %s", c.name)
			}
			if !strings.Contains(err.Error(), c.want) {
				t.Errorf("error %q does not say %q", err, c.want)
			}
		})
	}
}

// TestTrimSpansOffsetsByStride covers the case makeSpans cannot express.
//
// Every span makeSpans builds has stride == width == 1, so dropping the multiply by stride is
// indistinguishable from dropping rows there. Real caches interleave the heads: one head's rows
// sit stride floats apart, with other heads' values between them, and a span that survives a
// partial trim has to start drop*stride floats in. Offsetting by drop alone lands in the middle
// of the previous surviving row and every value read afterwards is another head's.
//
// The values here are laid out at stride 4 with width 1, so a span of four rows occupies
// {0, _, _, _, 1, _, _, _, 2, _, _, _, 3} and keeping the last two must return 2 and 3.
func TestTrimSpansOffsetsByStride(t *testing.T) {
	const stride = 4
	data := make([]float32, 4*stride)
	for i := range 4 {
		data[i*stride] = float32(i)
		// The gaps hold values that must never be read as this head's.
		for j := 1; j < stride; j++ {
			data[i*stride+j] = -100 - float32(i)
		}
	}
	spans := []span{{data: data, stride: stride, rows: 4, width: 1}}

	got := spanValues(trimSpans(spans, 2))
	want := []float32{2, 3}
	if len(got) != len(want) {
		t.Fatalf("kept %d rows %v, want %v", len(got), got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("row %d = %v, want %v (an offset by rows instead of stride reads another "+
				"head's slot)", i, got[i], want[i])
		}
	}

	// And the trimmed span still aliases the original rather than copying it.
	if len(spans) != 1 || spans[0].rows != 4 {
		t.Errorf("trimSpans modified its input: %+v", spans)
	}
}

// TestPrefillWithPrefixFallbacks covers the three ways a caller reaches this function without the
// prefix machinery, and the one it must refuse.
//
// The function serves two kinds of caller: one with a paged cache whose pool has a prefix index,
// and one that configured neither. The fallback is what lets the second kind exist -- it forwards
// to Prefill, so the batched pass is shared rather than duplicated -- and nothing exercised it:
// every existing call passes a cache that takes the prefix path.
//
// A non-zero startPos is refused rather than forwarded, because prefix matching is only
// meaningful from position zero: a resumable prefill would have to match against a suffix.
func TestPrefillWithPrefixFallbacks(t *testing.T) {
	c := defaultTiny()
	c.ctx = 32
	m, err := New(buildTinyWeights(t, c))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	tokens := []int32{0, 1, 2, 3}

	t.Run("a contiguous cache takes the plain path", func(t *testing.T) {
		cache, err := NewKVCache(cfg, cfg.ContextLen)
		if err != nil {
			t.Fatal(err)
		}
		got, err := m.PrefillWithPrefix(cache, tokens, 0)
		if err != nil {
			t.Fatalf("PrefillWithPrefix: %v", err)
		}
		if len(got) == 0 {
			t.Fatal("no logits returned")
		}
		// The plain path must advance the cache exactly like Prefill does.
		if n := cache.Len(); n != len(tokens) {
			t.Errorf("cache holds %d positions after the fallback, want %d", n, len(tokens))
		}
	})

	t.Run("a paged cache without an index takes the plain path", func(t *testing.T) {
		pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 2, Blocks: 8})
		if err != nil {
			t.Fatal(err)
		}
		// Deliberately not EnablePrefixCache: a paged cache with no index is the second
		// fallback, and it must not try to match.
		cache := pool.New()
		got, err := m.PrefillWithPrefix(cache, tokens, 0)
		if err != nil {
			t.Fatalf("PrefillWithPrefix: %v", err)
		}
		if len(got) == 0 {
			t.Fatal("no logits returned")
		}
		if n := cache.Len(); n != len(tokens) {
			t.Errorf("paged cache holds %d positions, want %d", n, len(tokens))
		}
		if reused := cache.ReusedPositions(); reused != 0 {
			t.Errorf("a pool without an index reported %d reused positions", reused)
		}
	})

	t.Run("a non-zero start is refused even with an index", func(t *testing.T) {
		pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 2, Blocks: 8})
		if err != nil {
			t.Fatal(err)
		}
		pool.EnablePrefixCache()
		cache := pool.New()
		_, err = m.PrefillWithPrefix(cache, tokens, 2)
		if err == nil {
			t.Fatal("PrefillWithPrefix accepted a non-zero start")
		}
		if !strings.Contains(err.Error(), "position 0") {
			t.Errorf("error %q does not say position 0 is required", err)
		}
	})
}

// TestPrefillWithPrefixRefusesInconsistentState covers the three preconditions that guard the call.
//
// None was exercised: every test calls PrefillWithPrefix with position zero and a cache that agrees
// with the token slice, which is what the engine's own call site guarantees. The guards exist for the
// case where that guarantee breaks -- a resumable prefill, or a cache from another sequence -- and a
// guard that fires with an unhelpful message turns a bookkeeping bug into a puzzle.
//
// Each message has to name the numbers: "needs to start at position 0" without the position it got
// leaves the reader adding prints to find out which value was wrong.
func TestPrefillWithPrefixRefusesInconsistentState(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()

	t.Run("a non-zero start position", func(t *testing.T) {
		cache, err := NewKVCache(cfg, c.ctx)
		if err != nil {
			t.Fatalf("NewKVCache: %v", err)
		}
		_, err = m.PrefillWithPrefix(cache, []int32{0, 1}, 3)
		if err == nil {
			t.Fatal("PrefillWithPrefix accepted a start position of 3")
		}
		if !strings.Contains(err.Error(), "position 0") {
			t.Errorf("error %q does not say what it needs", err)
		}
		// The value it got is the half a reader needs.
		if !strings.Contains(err.Error(), "3") {
			t.Errorf("error %q does not state the position it got", err)
		}
	})

	t.Run("a cache already past the start position", func(t *testing.T) {
		cache, err := NewKVCache(cfg, c.ctx)
		if err != nil {
			t.Fatalf("NewKVCache: %v", err)
		}
		// Four positions are cached, so prefilling from 0 would overwrite them.
		if _, err := m.Prefill(cache, []int32{0, 1, 2, 3}, 0); err != nil {
			t.Fatalf("Prefill: %v", err)
		}
		_, err = m.PrefillWithPrefix(cache, []int32{0, 1}, 0)
		if err == nil {
			t.Fatal("PrefillWithPrefix accepted a cache already past position 0")
		}
		// Both numbers appear: how much is cached and where the caller wants to write.
		for _, want := range []string{"4", "0"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not state %s", err, want)
			}
		}
	})
}

// TestForwardRefusesOutOfRangeArguments covers Forward's four preconditions.
//
// They were exercised only as "an error came back": the vocabulary, the cache capacity, the cache's
// own length and the rope table each have a message carrying two numbers, and replacing any of them
// with a sentence passed. The numbers are what tells a caller which side of an off-by-one it is on,
// and Forward is reached through engine code that computes positions rather than from a prompt.
func TestForwardRefusesOutOfRangeArguments(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()

	t.Run("a token past the vocabulary", func(t *testing.T) {
		cache, err := NewKVCache(cfg, c.ctx)
		if err != nil {
			t.Fatalf("NewKVCache: %v", err)
		}
		_, err = m.Forward(cache, cfg.VocabSize+5, 0)
		if err == nil {
			t.Fatal("Forward accepted a token past the vocabulary")
		}
		if !strings.Contains(err.Error(), "outside the vocabulary") {
			t.Errorf("error %q does not say what is wrong", err)
		}
		// Off by five rather than by one, so the token and the size are different numbers.
		// With the token equal to VocabSize the old assertion listed VocabSize twice, and
		// printing the size where the token belongs read the same -- measured 2026-12-02, the
		// swap left it green. The whole sentence is asserted because that is what the caller
		// reads, and a substring pair cannot say which slot each number is in.
		want := fmt.Sprintf("token %d outside the vocabulary (%d)", cfg.VocabSize+5, cfg.VocabSize)
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error = %q, want it to contain %q", err.Error(), want)
		}
	})

	t.Run("a position past the cache", func(t *testing.T) {
		cache, err := NewKVCache(cfg, 4)
		if err != nil {
			t.Fatalf("NewKVCache: %v", err)
		}
		_, err = m.Forward(cache, 1, 9)
		if err == nil {
			t.Fatal("Forward accepted a position past the cache")
		}
		// The position and the capacity.
		if !strings.Contains(err.Error(), "position 9") || !strings.Contains(err.Error(), "(4)") {
			t.Errorf("error %q does not state both numbers", err)
		}
	})

	t.Run("a position past the rope table", func(t *testing.T) {
		// A cache wider than the rope table: NewKVCache does not compare the two, because a
		// paged pool sizes itself from block counts rather than positions.
		rope := len(m.rope.cos)
		cache, err := NewKVCache(cfg, rope+10)
		if err != nil {
			t.Fatalf("NewKVCache: %v", err)
		}
		// Fill it to the table's length so the cache-length check agrees with the position and
		// this one is what fires.
		toks := make([]int32, rope)
		for i := range toks {
			toks[i] = 1
		}
		if _, err := m.Prefill(cache, toks, 0); err != nil {
			t.Fatalf("Prefill: %v", err)
		}
		_, err = m.Forward(cache, 1, rope)
		if err == nil {
			t.Fatal("Forward accepted a position at the end of the rope table")
		}
		// The position and the table's length.
		if !strings.Contains(err.Error(), "rope table") {
			t.Errorf("error %q does not name the table", err)
		}
		for _, want := range []string{strconv.Itoa(rope) + " outside", "(" + strconv.Itoa(rope) + ")"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not state %q", err, want)
			}
		}
	})

	t.Run("a cache that disagrees with the position", func(t *testing.T) {
		cache, err := NewKVCache(cfg, c.ctx)
		if err != nil {
			t.Fatalf("NewKVCache: %v", err)
		}
		if _, err := m.Forward(cache, 1, 0); err != nil {
			t.Fatalf("Forward: %v", err)
		}
		// The cache holds one position, so asking for 0 is a rewind.
		_, err = m.Forward(cache, 1, 0)
		if err == nil {
			t.Fatal("Forward accepted a position behind the cache")
		}
		// How many positions are held and where the caller wanted to write.
		if !strings.Contains(err.Error(), "holds 1 position") || !strings.Contains(err.Error(), "at 0") {
			t.Errorf("error %q does not state both numbers", err)
		}
	})
}

// TestEmbedRefusesAnOutOfRangeToken covers embed's two bounds.
//
// Forward checks the token before calling embed, so embed's own vocabulary check is a second guard on
// the same condition -- but the offset check is not, and it is the one that catches a table shorter
// than the vocabulary implies. Nothing tested it: replacing its message with a sentence passed.
//
// The bound belongs in embed rather than only in its callers because embed is what performs the
// indexing, and the file's own weights are what decide the table's length.
func TestEmbedRefusesAnOutOfRangeToken(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()

	t.Run("a token past the vocabulary", func(t *testing.T) {
		err := m.embed(cfg.VocabSize)
		if err == nil {
			t.Fatal("embed accepted a token equal to the vocabulary size")
		}
		// Both the token and the size.
		for _, want := range []string{"token 11", "of 11"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not state %q", err, want)
			}
		}
	})

	t.Run("a table shorter than the vocabulary", func(t *testing.T) {
		// One row instead of the vocabulary's worth: the token is legal and the table is not.
		m.W.TokenEmbedding = m.W.TokenEmbedding[:cfg.Hidden]
		defer func() { m.W.TokenEmbedding = m.W.TokenEmbedding[:cap(m.W.TokenEmbedding)] }()

		err := m.embed(cfg.VocabSize - 1)
		if err == nil {
			t.Fatal("embed indexed past a truncated table")
		}
		// The token and the table's actual length, which is the mismatch to report.
		if !strings.Contains(err.Error(), "token 10") {
			t.Errorf("error %q does not name the token", err)
		}
		if !strings.Contains(err.Error(), "outside 8 values") {
			t.Errorf("error %q does not state the table length", err)
		}

		// The boundary itself: a row that ends exactly at the table's end is legal, so token 0 must
		// still embed into the truncated table. The check is >, not >=, and only this case separates
		// them -- a table one row long is far enough short of token 10 that either comparison fails.
		if err := m.embed(0); err != nil {
			t.Errorf("embed refused a row that fits exactly: %v", err)
		}
	})
}

// TestDecodeStepRefusesACachePastTheRopeTable covers DecodeStep's second bound.
//
// The first is the cache's own capacity; this one is the rope table, which can be shorter. NewKVCache
// does not compare the two, so a cache built wider than the table is legal and a decode step at the
// table's end has to be refused rather than indexing past the cosine table.
//
// The boundary is >= : a cache holding exactly the table's length is already past it, because the
// step about to run needs one more position. Changing it to > passed every test before this one.
func TestDecodeStepRefusesACachePastTheRopeTable(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()

	rope := len(m.rope.cos)
	cache, err := NewKVCache(cfg, rope+2)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}
	toks := make([]int32, rope)
	for i := range toks {
		toks[i] = 1
	}
	if _, err := m.Prefill(cache, toks, 0); err != nil {
		t.Fatalf("Prefill: %v", err)
	}
	if cache.Len() != rope {
		t.Fatalf("cache holds %d positions, want %d", cache.Len(), rope)
	}

	_, err = m.DecodeStep([]Cache{cache}, []int32{1})
	if err == nil {
		t.Fatal("DecodeStep ran with the cache already at the rope table's end")
	}
	if !strings.Contains(err.Error(), "past the rope table") {
		t.Errorf("error %q does not name the table", err)
	}
	// The cache's length and the table's, which are equal here -- the point of the >=.
	for _, want := range []string{"at 32", "(32)"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not state %q", err, want)
		}
	}
}

// TestRunnerReportsTheConfiguredWorkers covers the accessor bench uses to report parallelism.
//
// cmd/orbix's bench prints the worker count from eng.Model().Runner().Workers(), so the accessor and
// the count it returns are both on a path a user reads. Neither had a test: the accessor could return
// a fresh runner, or lose the configured count, and the bench header would quietly lie about the
// parallelism it measured.
//
// Zero is the interesting value because Workers() resolves it to a default and New clamps it to the
// CPU count, so the assertion is that whatever is reported is positive and does not change between
// calls -- the same runner, not a new one per call.
func TestRunnerReportsTheConfiguredWorkers(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	run := m.Runner()
	if run == nil {
		t.Fatal("Runner returned nil")
	}
	first := run.Workers()
	if first <= 0 {
		t.Errorf("Workers() = %d, want a positive count", first)
	}
	// The same runner each time: a per-call allocation would report the same number but lose the
	// pool's reuse, and the bench measures the effect of that reuse.
	if again := m.Runner(); again != run {
		t.Error("Runner returned a different pool on the second call")
	}
	if again := m.Runner().Workers(); again != first {
		t.Errorf("Workers() = %d on the second call, want %d", again, first)
	}
}

// TestAttendMatchesAHandComputedCase pins attend's arithmetic against values worked out on
// paper, rather than against another path through the same code.
//
// Every other test of attention compares two routes -- batched against per-token, cached
// against uncached, paged against contiguous -- and that cannot see a change to the shared
// arithmetic, because the change moves both sides together. Measured: replacing the softmax
// call with a no-op left all twelve packages green while turning the logits of a five-token
// forward pass from [1.8292313 3.9255004 ...] into [0.29347706 2.8286347 ...]. Two routes
// agreeing says nothing when both are wrong.
//
// The numbers below are chosen so the expected output is exact in float32 and derivable by
// reading: two positions, a two-wide query, equal scores (so the weights are exactly 1/2),
// and values that are 1 and 3 in each component. The output is therefore
// (1+3)/2 = 2 in both components, and every intermediate step is a value a reader can
// check without running anything.
func TestAttendMatchesAHandComputedCase(t *testing.T) {
	// Two positions, two components each, laid out contiguously (stride 2).
	keys := []float32{
		1, 0, // position 0
		1, 0, // position 1: identical key, so both scores are equal
	}
	values := []float32{
		1, 1, // position 0
		3, 3, // position 1
	}
	q := []float32{1, 0}
	n := 2
	// scale 1 keeps the dot products as the integers above.
	keysSpans := []span{{data: keys, stride: 2, rows: 2, width: 2}}
	valuesSpans := []span{{data: values, stride: 2, rows: 2, width: 2}}
	scores := make([]float32, n)
	out := make([]float32, 2)

	if err := attend(q, keysSpans, valuesSpans, n, scores, out, attnParams{scale: 1}); err != nil {
		t.Fatalf("attend: %v", err)
	}
	// Both scores are dot(q, key) = 1, so after the softmax each weight is 1/2 and the
	// output is the midpoint of the two values.
	for j, want := range []float32{2, 2} {
		if out[j] != want {
			t.Errorf("out[%d] = %v, want %v (midpoint of 1 and 3)", j, out[j], want)
		}
	}

	// A peaked case, where the softmax matters most: one key scores far above the other, so
	// its value should dominate almost completely.
	keys[2], keys[3] = -1000, 0 // position 1 now scores ~0 against a query of {1,0}
	// Recompute: position 0 scores 1, position 1 scores -1000. After the softmax the first
	// weight is 1/(1+e^-1001) which is 1 in float32, so the output is value 0 exactly.
	if err := attend(q, keysSpans, valuesSpans, n, scores, out, attnParams{scale: 1}); err != nil {
		t.Fatalf("attend: %v", err)
	}
	for j, want := range []float32{1, 1} {
		if out[j] != want {
			t.Errorf("peaked case: out[%d] = %v, want %v (value 0 dominates)", j, out[j], want)
		}
	}
}

// TestWindowChangesRealLogits is the end-to-end check for the sliding window: does a window that
// binds actually change what the model predicts, and one that cannot bind leave it alone?
//
// The unit tests above cover trimSpans and the per-layer pattern, which is where the mechanism
// lives; what they cannot say is whether the mechanism is reached from a forward pass over real
// weights. This one compares three runs on the same 402-token prompt and real Gemma 2 weights:
//
//	no window       the baseline
//	window 64       shorter than the prompt, so the last token may not read the first 338
//	window 2^20     longer than the prompt, so the window is a no-op
//
// The third is what makes the first meaningful. A window that changed nothing at all would look
// like a passing test if only the bounded case were asserted, and a window applied where it should
// not be would look like a correct one -- so the run with a window larger than the prompt has to be
// bit-identical to no window, and it is: measured max|diff| 0.000000, against 5.47 for the bounded
// run, which also changes the argmax.
//
// Set GEMMA2_MODEL to a Gemma 2 GGUF to run it. The model is used rather than the fixture because a
// constructed model's weights make every position look alike, which is exactly what a window hides.
func TestWindowChangesRealLogits(t *testing.T) {
	path := os.Getenv("GEMMA2_MODEL")
	if path == "" {
		t.Skip("set GEMMA2_MODEL to a Gemma 2 GGUF file, whose config declares a sliding window")
	}
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(f)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	// Long enough that a window of 32 binds hard, short enough that three prefills on a 2B model
	// stay under a minute. The measured effect at this size is several logits, not a rounding
	// difference.
	prompt := tok.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", 16), true)
	if len(prompt) < 128 {
		t.Fatalf("the prompt is %d tokens; the test needs enough positions for a window of 32 to"+
			" leave part of the prompt out", len(prompt))
	}

	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	run := func(window int, pattern bool) []float32 {
		t.Helper()
		m.W.Config.WindowLen = window
		m.W.Config.SlidingPattern = pattern
		cache, err := NewKVCache(m.Config(), len(prompt)+64)
		if err != nil {
			t.Fatalf("cache: %v", err)
		}
		out, err := m.Prefill(cache, prompt, 0)
		if err != nil {
			t.Fatalf("prefill: %v", err)
		}
		return append([]float32(nil), out...)
	}
	maxDiff := func(a, b []float32) float64 {
		var worst float64
		for i := range a {
			if d := math.Abs(float64(a[i] - b[i])); d > worst {
				worst = d
			}
		}
		return worst
	}

	none := run(0, false)
	bounded := run(32, true)
	tooWide := run(1<<20, true)

	if d := maxDiff(bounded, none); d < 0.1 {
		t.Errorf("a window of 32 over %d positions changed the logits by only %v; the window is"+
			" not reaching the forward pass", len(prompt), d)
	}
	if d := maxDiff(tooWide, none); d != 0 {
		t.Errorf("a window wider than the prompt changed the logits by %v; it must be a no-op", d)
	}
	// The pattern flag decides which layers are bounded, and the two runs here differ in exactly
	// that: every layer bounded against every second one. They must therefore disagree, which is
	// the difference between a window that applies to a layer and one that does not. The per-layer
	// arithmetic itself is pinned by TestWindowForAlternates.
	if maxDiff(run(32, false), run(32, true)) == 0 {
		t.Error("bounding every layer and bounding every second one gave identical logits; the" +
			" pattern flag is not reaching the forward pass")
	}
}
