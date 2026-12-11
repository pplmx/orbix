package llama

import (
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguftest"
	"github.com/pplmx/orbix/internal/kernel"
)

// The tests below run on a constructed fixture, like the rest of the package: what they check
// is wiring -- that the pooled vector comes from every position, that it is normalised after
// the mean rather than before, and that it does not alias the model's scratch -- and none of
// that depends on the weights being trained ones.

// embedFixture builds a model small enough that embedding a handful of sequences costs
// milliseconds.
func embedFixture(t *testing.T) *Model {
	t.Helper()
	path := gguftest.Model{ContextLen: 64}.Write(t, t.TempDir())
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return m
}

// embedCache returns an empty cache with room for the model's whole context.
func embedCache(t *testing.T, m *Model) Cache {
	t.Helper()
	cfg := m.Config()
	c, err := NewKVCache(cfg, cfg.ContextLen)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}
	return c
}

// l2Norm returns the Euclidean length, summed in float64 because the assertion is about the
// value and a float32 sum over a 32-wide row would leave room to argue about.
func l2Norm(v []float32) float64 {
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	return math.Sqrt(sum)
}

// maxAbsDiff returns the largest per-component difference between two equal-length vectors.
func maxAbsDiff(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	var worst float64
	for i := range a {
		worst = math.Max(worst, math.Abs(float64(a[i]-b[i])))
	}
	return worst
}

// residualRows prefills seq into its own cache and copies the residual rows Prefill leaves in
// m.buf, one per position.
//
// The copy is the point: the rows are read straight out of the scratch the implementation also
// reads, so the expectations below are derived from the residual stream itself rather than
// from a second implementation of the pooling.
func residualRows(t *testing.T, m *Model, seq []int32) [][]float32 {
	t.Helper()
	cfg := m.Config()
	cache := embedCache(t, m)
	if _, err := m.Prefill(cache, seq, 0); err != nil {
		t.Fatalf("Prefill: %v", err)
	}
	rows := make([][]float32, len(seq))
	for i := range rows {
		rows[i] = append([]float32(nil), m.buf.x[i*cfg.Hidden:(i+1)*cfg.Hidden]...)
	}
	return rows
}

// meanOfRows averages rows componentwise.
func meanOfRows(rows [][]float32) []float32 {
	acc := make([]float64, len(rows[0]))
	for _, row := range rows {
		for j, v := range row {
			acc[j] += float64(v)
		}
	}
	out := make([]float32, len(acc))
	for j, v := range acc {
		out[j] = float32(v / float64(len(rows)))
	}
	return out
}

// finishPooling applies the pool's two normalisations to a vector, in the pool's order, using
// its own arithmetic: RMSNorm through the kernel, then a division by the Euclidean length
// rather than a multiply by its reciprocal, so a component that agrees with the implementation
// agrees to within one float32 ulp of the two roundings rather than by construction.
func finishPooling(t *testing.T, m *Model, v []float32) []float32 {
	t.Helper()
	cfg := m.Config()
	out := append([]float32(nil), v...)
	if err := kernel.RMSNorm(out, out, m.W.OutputNorm, cfg.RMSNormEps); err != nil {
		t.Fatalf("RMSNorm: %v", err)
	}
	n := l2Norm(out)
	for i := range out {
		out[i] = float32(float64(out[i]) / n)
	}
	return out
}

// distractor returns a short sequence of ids inside the vocabulary that shares no prefix with
// fixtureTokens, so a test that embeds it alongside another sequence cannot pass by confusing
// the two.
//
// The ids come from the vocabulary size rather than from EOSID: a fixture built with NoEOS
// writes EOSID as the sentinel 1<<30, which is outside the vocabulary and would make this
// helper produce a sequence Prefill refuses.
func distractor(cfg Config, n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(cfg.VocabSize - 1 - (i*7)%cfg.VocabSize)
	}
	return out
}

// TestEmbedMatchesASoloCall pins the batch contract: a sequence's vector does not depend on
// what else is in the call.
//
// Bit equality rather than a tolerance, because each sequence is prefilled on its own cache by
// its own Prefill call: nothing about a neighbouring sequence enters the arithmetic, so any
// difference means the loop leaked state from one iteration into the next. The cache and the
// scratch are both reused across iterations, which is exactly the leak this would catch.
func TestEmbedMatchesASoloCall(t *testing.T) {
	m := embedFixture(t)
	cfg := m.Config()
	want := fixtureTokens(cfg, 6)
	other := distractor(cfg, 3)

	solo, err := m.Embed([]Cache{embedCache(t, m)}, [][]int32{want})
	if err != nil {
		t.Fatalf("Embed: %v", err)
	}
	if len(solo) != 1 {
		t.Fatalf("one sequence produced %d vectors", len(solo))
	}

	// The sequence of interest sits second, so an implementation that pooled the wrong row or
	// wrote each vector into the same slot would not land on it by accident.
	batch, err := m.Embed([]Cache{embedCache(t, m), embedCache(t, m)}, [][]int32{other, want})
	if err != nil {
		t.Fatalf("Embed: %v", err)
	}
	if len(batch) != 2 {
		t.Fatalf("two sequences produced %d vectors", len(batch))
	}
	if diff := maxAbsDiff(batch[0], batch[1]); diff == 0 {
		t.Fatalf("two different sequences produced the same vector (difference %v), so this "+
			"test cannot tell them apart", diff)
	}
	if !slices.Equal(solo[0], batch[1]) {
		t.Errorf("embedding the same sequence alone and in a batch differs by %v",
			maxAbsDiff(solo[0], batch[1]))
	}
}

// TestEmbedReturnsUnitVectors pins the L2 normalisation, and that it happens at all: the
// residual mean is a sum of Hidden components, so its length grows with the model and with the
// sequence. A vector left unnormalised would compare reasonably within one model and
// meaninglessly across two.
func TestEmbedReturnsUnitVectors(t *testing.T) {
	m := embedFixture(t)
	cfg := m.Config()
	seqs := [][]int32{
		{int32(cfg.BOSID)},
		fixtureTokens(cfg, 3),
		distractor(cfg, 9),
	}
	caches := make([]Cache, len(seqs))
	for i := range caches {
		caches[i] = embedCache(t, m)
	}

	out, err := m.Embed(caches, seqs)
	if err != nil {
		t.Fatalf("Embed: %v", err)
	}
	if len(out) != len(seqs) {
		t.Fatalf("%d sequences produced %d vectors", len(seqs), len(out))
	}
	for i, vec := range out {
		if len(vec) != cfg.Hidden {
			t.Errorf("sequence %d: vector has %d components, want hidden = %d",
				i, len(vec), cfg.Hidden)
			continue
		}
		norm := l2Norm(vec)
		if math.Abs(norm-1) > 1e-6 {
			t.Errorf("sequence %d: L2 norm = %.9f, want 1", i, norm)
		}
		if norm == 0 {
			t.Errorf("sequence %d: normalised vector is all zeroes", i)
		}
		t.Logf("sequence %d: L2 norm = %.9f", i, norm)
	}
}

// TestEmbedPoolsEveryPosition pins what "pooled" means here: every position's last-layer
// residual contributes, not the last one alone.
//
// The expectation is derived from the rows Prefill leaves behind, so it distinguishes the two
// candidate implementations instead of checking that the code agrees with itself. The
// assertions each rule out a different mistake:
//
//   - the pooled vector equals the mean of every row (within a float32 ulp or so of two
//     roundings), which rules out pooling some other quantity -- a subset of the positions, or
//     the residual taken before the last layer;
//   - it differs from the last row alone, which rules out taking only the final position;
//   - each vector has unit length, which rules out normalising before the mean: rows of this
//     and every other fixture point in different directions, so averaging rows that were
//     normalised one at a time shrinks the result below 1 and the two orders disagree;
//   - and the two orders are compared against each other explicitly, so a fixture on which the
//     order made no difference would fail rather than quietly leave embed.go's comment untested.
func TestEmbedPoolsEveryPosition(t *testing.T) {
	m := embedFixture(t)
	cfg := m.Config()
	base := fixtureTokens(cfg, 4)
	// The same sequence with one token in front. A decoder attends causally, so the extra
	// prefix changes every position's residual, and the two vectors must differ.
	longer := append([]int32{int32(cfg.VocabSize - 1)}, base...)

	out, err := m.Embed(
		[]Cache{embedCache(t, m), embedCache(t, m)},
		[][]int32{base, longer},
	)
	if err != nil {
		t.Fatalf("Embed: %v", err)
	}

	// One token more is one position more in the mean, and a different residual at every
	// position it shifts. Neither vector may come out of this equal.
	if diff := maxAbsDiff(out[0], out[1]); diff < 1e-3 {
		t.Errorf("prepending a token changed the pooled vector by only %v; a mean over the "+
			"positions must move", diff)
	}
	for i, vec := range out {
		if norm := l2Norm(vec); math.Abs(norm-1) > 1e-6 {
			t.Errorf("sequence %d: L2 norm = %.9f, want 1", i, norm)
		}
	}

	rows := residualRows(t, m, longer)
	mean := finishPooling(t, m, meanOfRows(rows))
	last := finishPooling(t, m, rows[len(rows)-1])

	if diff := maxAbsDiff(out[1], mean); diff > 1e-6 {
		t.Errorf("the pooled vector differs from the mean of the %d residual rows by %v",
			len(rows), diff)
	}
	lastDiff := maxAbsDiff(out[1], last)
	if lastDiff < 1e-3 {
		t.Errorf("the pooled vector is within %v of the last position's residual, so it is not "+
			"pooling over positions at all", lastDiff)
	}
	t.Logf("pooled vs mean: %v; pooled vs last row: %v", maxAbsDiff(out[1], mean), lastDiff)

	// The order the comment in embed.go claims matters: a mean of rows normalised one at a
	// time loses the magnitudes that distinguish them and points somewhere else.
	perRow := make([][]float32, len(rows))
	for i, row := range rows {
		perRow[i] = finishPooling(t, m, row)
	}
	normalisedFirst := finishPooling(t, m, meanOfRows(perRow))
	if diff := maxAbsDiff(out[1], normalisedFirst); diff < 1e-3 {
		t.Errorf("normalising each row before averaging changed the result by only %v, so this "+
			"fixture cannot show why the order matters and the comment in embed.go is untested",
			diff)
	} else {
		t.Logf("mean-then-normalise vs normalise-then-average: %v", diff)
	}
}

// TestEmbedResultOutlivesTheScratch pins the ownership contract: the returned vectors are the
// caller's, and they stay valid across later calls.
//
// m.buf is rewritten by the next Prefill, so a vector that aliased it would silently become the
// next sequence's numbers -- which reads as data rather than as a bug. The test is built so it
// cannot pass vacuously: it checks that the scratch really was overwritten by the second call
// before asserting the first result survived, and then writes into the first result to check
// that the write does not reach the model.
//
// The second sequence is the *same length* as the first on purpose. m.buf is allocated for the
// largest batch seen, and Prefill only replaces it when a later batch is bigger, so a longer
// second sequence lands in a fresh allocation and an aliased vector would keep pointing at the
// buffer that was just orphaned -- measured: with a seven-token second call, an implementation
// returning a view into the scratch passed this test. Reusing the same length keeps the batch
// buffer in place, which is the case an alias cannot hide from.
func TestEmbedResultOutlivesTheScratch(t *testing.T) {
	m := embedFixture(t)
	cfg := m.Config()
	first := fixtureTokens(cfg, 3)

	got, err := m.Embed([]Cache{embedCache(t, m)}, [][]int32{first})
	if err != nil {
		t.Fatalf("Embed: %v", err)
	}
	kept := append([]float32(nil), got[0]...)
	rowsBefore := append([]float32(nil), m.buf.x[:len(first)*cfg.Hidden]...)

	// Same length, different tokens: the rows the first call pooled are overwritten in place.
	second := distractor(cfg, len(first))
	next, err := m.Embed([]Cache{embedCache(t, m)}, [][]int32{second})
	if err != nil {
		t.Fatalf("Embed: %v", err)
	}
	if slices.Equal(m.buf.x[:len(first)*cfg.Hidden], rowsBefore) {
		t.Fatal("the second call did not overwrite the scratch rows the first one pooled; " +
			"this test cannot show whether the result aliases them")
	}
	if !slices.Equal(got[0], kept) {
		t.Errorf("the first vector changed after a second call, differing by %v: it aliases "+
			"the model's scratch", maxAbsDiff(got[0], kept))
	}
	if diff := maxAbsDiff(next[0], kept); diff == 0 {
		t.Fatalf("a different sequence returned the same vector, so nothing was rewritten")
	}

	// A longer third call, which grows the scratch into a new allocation, must leave the earlier
	// result alone too.
	if _, err := m.Embed([]Cache{embedCache(t, m)}, [][]int32{distractor(cfg, 11)}); err != nil {
		t.Fatalf("Embed: %v", err)
	}
	if !slices.Equal(got[0], kept) {
		t.Errorf("the first vector changed after a call that grew the scratch, differing by %v",
			maxAbsDiff(got[0], kept))
	}

	// Writing into a returned vector must not reach the model's scratch. This runs last: the
	// write makes got[0] differ from kept, so any comparison against kept below it would fail
	// for this line's sake rather than for the reason it is checking.
	scratch := m.buf.x[0]
	got[0][0] += 12345
	if m.buf.x[0] != scratch {
		t.Errorf("writing to the returned vector changed m.buf.x[0] from %v to %v: the vector "+
			"shares the model's memory", scratch, m.buf.x[0])
	}
}

// TestEmbedIgnoresAnEarlierLongerBatch pins the truncation to the sequence at hand.
//
// m.buf grows to the largest batch ever run and never shrinks, so len(m.buf.x) describes the
// biggest call so far rather than this one. Pooling the whole slice would average a three-token
// sequence's residuals with the leftovers of an eleven-token call, dividing by the wrong count.
// Nothing else can tell: the result is still a unit vector pointing somewhere, and only
// comparing it against the same sequence embedded alone shows the change.
func TestEmbedIgnoresAnEarlierLongerBatch(t *testing.T) {
	m := embedFixture(t)
	cfg := m.Config()
	short := distractor(cfg, 3)

	// Alone first, while the scratch is still sized to nothing larger.
	solo, err := m.Embed([]Cache{embedCache(t, m)}, [][]int32{short})
	if err != nil {
		t.Fatalf("Embed: %v", err)
	}

	// A long call, which grows the batch buffer, then the same short sequence again.
	if _, err := m.Embed([]Cache{embedCache(t, m)}, [][]int32{distractor(cfg, 11)}); err != nil {
		t.Fatalf("Embed: %v", err)
	}
	if n := len(m.buf.x); n <= len(short)*cfg.Hidden {
		t.Fatalf("the scratch holds %d values, no more than this sequence's %d: the long call "+
			"did not grow it, so pooling the whole slice would go unnoticed here",
			n, len(short)*cfg.Hidden)
	}

	after, err := m.Embed([]Cache{embedCache(t, m)}, [][]int32{short})
	if err != nil {
		t.Fatalf("Embed: %v", err)
	}
	if !slices.Equal(solo[0], after[0]) {
		t.Errorf("the same sequence pooled differently once the scratch was larger, differing "+
			"by %v: the pool is reading rows past the end of the batch", maxAbsDiff(solo[0], after[0]))
	}
}

// TestEmbedRejectsBadInput covers each refusal and the numbers in its message.
//
// Every message names a count that identifies the argument at fault, and the pairs below are
// chosen so the two numbers in a message differ: a message printed with the same value in both
// slots would pass an assertion for either, which is the failure mode where a test keeps
// looking green while the check it was written for is gone.
func TestEmbedRejectsBadInput(t *testing.T) {
	m := embedFixture(t)
	cfg := m.Config()
	ids := fixtureTokens(cfg, 3)

	check := func(name string, err error, want string) {
		t.Helper()
		if err == nil {
			t.Errorf("%s: Embed returned no error", name)
			return
		}
		if !strings.Contains(err.Error(), want) {
			t.Errorf("%s: error %q does not contain %q", name, err, want)
		}
	}

	// No sequences at all: the endpoint is asked for vectors per input, so an empty request is
	// a caller's mistake rather than a request for zero vectors.
	if _, err := m.Embed(nil, nil); err == nil {
		t.Error("Embed accepted an empty sequence list")
	} else if !strings.Contains(err.Error(), "no sequences") {
		t.Errorf("empty list: error %q does not say there were no sequences", err)
	}

	// A cache count that does not match: 3 sequences against 2 caches, so the two figures in
	// the message are different and each sits in its own slot.
	if _, err := m.Embed(
		[]Cache{embedCache(t, m), embedCache(t, m)},
		[][]int32{ids, ids, ids},
	); err == nil {
		t.Error("Embed accepted more sequences than caches")
	} else {
		check("more sequences than caches", err, "3 sequences but 2 caches")
	}

	// The other direction reads caches[i] past the end of the slice, which is why the count
	// check is not written as a one-sided comparison.
	if _, err := m.Embed([]Cache{embedCache(t, m)}, [][]int32{ids, ids}); err == nil {
		t.Error("Embed accepted more sequences than caches, the shorter direction")
	}

	// An empty sequence has no positions to pool. At index 1, so the index and the count are
	// different numbers and the message has to carry both.
	if _, err := m.Embed(
		[]Cache{embedCache(t, m), embedCache(t, m)},
		[][]int32{ids, nil},
	); err == nil {
		t.Error("Embed accepted an empty sequence")
	} else {
		check("empty sequence", err, "embed sequence 1: 0 tokens")
	}

	// A sequence longer than the cache it was handed: 5 tokens into a 4-position cache. Both
	// figures differ, so an implementation that printed the capacity twice would fail here.
	small, err := NewKVCache(cfg, 4)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}
	if _, err := m.Embed([]Cache{small}, [][]int32{fixtureTokens(cfg, 5)}); err == nil {
		t.Error("Embed accepted a sequence longer than the cache")
	} else {
		check("sequence longer than the cache", err, "5 tokens, the cache holds 4 positions")
	}

	// A cache that already holds positions. Embed refuses it through Prefill's own check rather
	// than restating the comparison, and the message that comes back is the evidence: it names
	// the positions the cache holds and the position the pass would start at, 3 and 0.
	cache := embedCache(t, m)
	if _, err := m.Prefill(cache, ids, 0); err != nil {
		t.Fatalf("Prefill: %v", err)
	}
	if got, want := cache.Len(), len(ids); got != want {
		t.Fatalf("the cache holds %d positions after a %d-token prefill", got, want)
	}
	if _, err := m.Embed([]Cache{cache}, [][]int32{ids}); err == nil {
		t.Error("Embed appended to a cache that already held positions")
	} else {
		check("non-empty cache", err, "embed sequence 0: llama: cache holds 3 positions, prefilling at 0")
	}

	// A nil cache would panic on the Len and Cap calls that follow, so it is refused with a
	// message instead.
	if _, err := m.Embed([]Cache{nil}, [][]int32{ids}); err == nil {
		t.Error("Embed accepted a nil cache")
	} else {
		check("nil cache", err, "cache is nil")
	}
}

// TestNormalizeL2 pins the helper's two behaviours: a non-zero vector comes out with unit
// length, and the all-zero vector stays zero rather than becoming NaN.
//
// The zero case is the reason the floor exists. It is not reachable through Embed -- a mean of
// this package's residuals is not exactly zero -- but it is reachable by calling the helper, and
// 0/0 would put NaN into every comparison that reads the result, which reports as a failed
// match rather than as the degenerate input it is.
func TestNormalizeL2(t *testing.T) {
	v := []float32{3, 4, 0, 0}
	normalizeL2(v)
	if got, want := v[0], float32(0.6); math.Abs(float64(got-want)) > 1e-6 {
		t.Errorf("normalizeL2({3,4}): first component = %v, want %v", got, want)
	}
	if got, want := v[1], float32(0.8); math.Abs(float64(got-want)) > 1e-6 {
		t.Errorf("normalizeL2({3,4}): second component = %v, want %v", got, want)
	}
	if norm := l2Norm(v); math.Abs(norm-1) > 1e-6 {
		t.Errorf("normalizeL2({3,4}): L2 norm = %v, want 1", norm)
	}

	zero := make([]float32, 4)
	normalizeL2(zero)
	for i, x := range zero {
		if math.IsNaN(float64(x)) {
			t.Fatalf("normalizeL2 of a zero vector produced NaN at %d", i)
		}
		if x != 0 {
			t.Errorf("normalizeL2 of a zero vector produced %v at %d, want 0", x, i)
		}
	}
}

// TestEmbedAcceptsASequenceThatFillsTheCache pins the cache bound at its boundary.
//
// "fit its cache's Cap" is inclusive: exactly Cap positions is what a full cache holds, and
// Prefill accepts startPos+n == Cap. A sweep left `n > cache.Cap()` as `>=` alive, which refuses
// that legal request, and no test embedded a sequence that reached the bound. The next length up
// is refused with both numbers in the message, distinct so a swapped pair cannot pass.
func TestEmbedAcceptsASequenceThatFillsTheCache(t *testing.T) {
	m := embedFixture(t)
	cfg := m.Config()

	out, err := m.Embed([]Cache{embedCache(t, m)}, [][]int32{fixtureTokens(cfg, cfg.ContextLen)})
	if err != nil {
		t.Fatalf("a sequence of exactly %d tokens was refused: %v", cfg.ContextLen, err)
	}
	if len(out) != 1 {
		t.Fatalf("%d vectors for one sequence", len(out))
	}
	if len(out[0]) != cfg.Hidden {
		t.Fatalf("vector has %d components, want %d", len(out[0]), cfg.Hidden)
	}

	tooLong := cfg.ContextLen + 1
	_, err = m.Embed([]Cache{embedCache(t, m)}, [][]int32{fixtureTokens(cfg, tooLong)})
	if err == nil {
		t.Fatalf("a sequence of %d tokens was accepted by a cache of %d", tooLong, cfg.ContextLen)
	}
	for _, want := range []string{strconv.Itoa(tooLong), strconv.Itoa(cfg.ContextLen)} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not carry %q", err, want)
		}
	}
}
