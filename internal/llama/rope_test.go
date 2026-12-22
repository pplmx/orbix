package llama

import (
	"math"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
)

// These tests use a synthetic config rather than a model file: the RoPE and
// cache code is pure math and shape bookkeeping, and checking it needs no
// weights.

func testConfig() Config {
	return Config{
		Arch:       "llama",
		Hidden:     8,
		Layers:     2,
		Heads:      2,
		KVHeads:    2,
		HeadDim:    4,
		FFN:        16,
		ContextLen: 16,
		RopeDim:    4,
		RopeBase:   10000,
		RopeScale:  1,
		RMSNormEps: 1e-5,
	}
}

func TestRopePreservesNorm(t *testing.T) {
	// A rotation is norm-preserving. If the implementation paired the wrong
	// dimensions, the vector would still be finite but its norm would change,
	// which is exactly the kind of error that produces plausible garbage.
	r, err := newRope(testConfig(), 4)
	if err != nil {
		t.Fatal(err)
	}
	for pos := 0; pos < 4; pos++ {
		x := []float32{1, -2, 3, -4}
		before := norm(x)
		if err := r.apply(x, pos); err != nil {
			t.Fatal(err)
		}
		if got := norm(x); math.Abs(float64(got-before)) > 1e-5 {
			t.Errorf("pos %d: norm %v -> %v, rotation must preserve it", pos, before, got)
		}
	}
}

func TestRopeAtZeroIsIdentity(t *testing.T) {
	// cos(0) = 1 and sin(0) = 0, so the rotation at position 0 must change
	// nothing. A non-identity here means the frequency table is off.
	r, err := newRope(testConfig(), 4)
	if err != nil {
		t.Fatal(err)
	}
	x := []float32{0.5, -1.5, 2.5, -3.5}
	want := append([]float32(nil), x...)
	if err := r.apply(x, 0); err != nil {
		t.Fatal(err)
	}
	for i := range x {
		if math.Abs(float64(x[i]-want[i])) > 1e-6 {
			t.Errorf("x[%d] = %v, want %v (position 0 must be identity)", i, x[i], want[i])
		}
	}
}

func TestRopePairsAdjacentDimensions(t *testing.T) {
	// Llama pairs dimension 2i with 2i+1. The alternative (i with i+n_dims/2,
	// which ggml calls NEOX and Qwen models use) produces a different rotation,
	// so this test distinguishes them with an input that only one can make.
	cfg := testConfig()
	cfg.RopeDim = 4
	cfg.HeadDim = 4
	r, err := newRope(cfg, 4)
	if err != nil {
		t.Fatal(err)
	}

	// A unit vector in dimension 1: adjacent pairing rotates it against
	// dimension 0, so the result puts cos into index 1 and sin into index 0's
	// partner. Halves pairing would rotate it against dimension 3 instead.
	y := []float32{0, 1, 0, 0}
	if err := r.apply(y, 1); err != nil {
		t.Fatal(err)
	}
	const theta0 = 1.0 // base^0 * pos 1
	if want := float32(math.Cos(theta0)); math.Abs(float64(y[1]-want)) > 1e-6 {
		t.Errorf("y[1] = %v, want cos(1) = %v (adjacent pairing)", y[1], want)
	}
	if want := float32(math.Sin(theta0)); math.Abs(float64(y[0]-(-want))) > 1e-6 {
		t.Errorf("y[0] = %v, want -sin(1) = %v", y[0], -want)
	}
	// Dimensions 2 and 3 form the second pair and are untouched by this input.
	if math.Abs(float64(y[2])) > 1e-6 || math.Abs(float64(y[3])) > 1e-6 {
		t.Errorf("y[2]=%v y[3]=%v, want 0", y[2], y[3])
	}
}

func TestRopeLeavesTailUntouched(t *testing.T) {
	// When rope.dimension_count is smaller than the head width, the remaining
	// dimensions pass through unchanged. Models with partial rotation rely on
	// this.
	cfg := testConfig()
	cfg.HeadDim = 8
	cfg.RopeDim = 4
	r, err := newRope(cfg, 4)
	if err != nil {
		t.Fatal(err)
	}
	x := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	tail := append([]float32(nil), x[4:]...)
	if err := r.apply(x, 2); err != nil {
		t.Fatal(err)
	}
	for i := range tail {
		if x[4+i] != tail[i] {
			t.Errorf("x[%d] = %v, want %v (tail must be untouched)", 4+i, x[4+i], tail[i])
		}
	}
}

func TestRopeRejectsBadPosition(t *testing.T) {
	r, err := newRope(testConfig(), 2)
	if err != nil {
		t.Fatal(err)
	}
	x := make([]float32, 4)
	if err := r.apply(x, 2); err == nil {
		t.Error("apply at pos 2 succeeded with a 2-position table")
	}
	if err := r.apply(x, -1); err == nil {
		t.Error("apply at pos -1 succeeded")
	}
	if err := r.apply(make([]float32, 2), 0); err == nil {
		t.Error("apply with a short vector succeeded")
	}
}

func TestNewRopeRejectsOddDims(t *testing.T) {
	cfg := testConfig()
	cfg.RopeDim = 3
	if _, err := newRope(cfg, 4); err == nil {
		t.Error("newRope accepted an odd rope dim")
	}
}

func TestKVCacheOffsets(t *testing.T) {
	// Each position's key and value must land at its own offset; an off-by-one
	// here makes every token attend to its neighbour's state.
	cfg := testConfig()
	c, err := NewKVCache(cfg, 4)
	if err != nil {
		t.Fatal(err)
	}
	if got := c.Cap(); got != 4 {
		t.Errorf("Cap = %d, want 4", got)
	}
	dim := cfg.kvDim()
	for pos := range 4 {
		k := make([]float32, dim)
		v := make([]float32, dim)
		for i := range k {
			k[i] = float32(pos*100 + i)
			v[i] = float32(pos*100 + i + 50)
		}
		allK, allV, err := c.appendKV(0, k, v, pos)
		if err != nil {
			t.Fatal(err)
		}
		if len(allK) != (pos+1)*dim {
			t.Errorf("pos %d: key view = %d, want %d", pos, len(allK), (pos+1)*dim)
		}
		// The value just written must be readable at the expected offset.
		if got := allK[pos*dim]; got != float32(pos*100) {
			t.Errorf("pos %d: k[%d] = %v, want %v", pos, pos*dim, got, float32(pos*100))
		}
		if got := allV[pos*dim]; got != float32(pos*100+50) {
			t.Errorf("pos %d: v[%d] = %v, want %v", pos, pos*dim, got, float32(pos*100+50))
		}
	}
}

func TestKVCacheRejectsBadArguments(t *testing.T) {
	cfg := testConfig()
	c, err := NewKVCache(cfg, 2)
	if err != nil {
		t.Fatal(err)
	}
	dim := cfg.kvDim()
	// The paged cache's version of this test asserts the message too, and the reason is the
	// same here: three of the four words below are interchangeable in a paraphrase, so
	// "it failed" cannot say which argument was wrong.
	cases := []struct {
		what string
		want string
		call func() error
	}{
		{"an out-of-range layer", "layer", func() error {
			_, _, err := c.appendKV(cfg.Layers, make([]float32, dim), make([]float32, dim), 0)
			return err
		}},
		{"a position at capacity", "position", func() error {
			_, _, err := c.appendKV(0, make([]float32, dim), make([]float32, dim), 2)
			return err
		}},
		{"a wrong-width vector", "kv width", func() error {
			_, _, err := c.appendKV(0, make([]float32, 1), make([]float32, 1), 0)
			return err
		}},
		// One side short and the other correct, in both directions. The case above has both
		// wrong, which the `&&` spelling of the guard refuses as readily as `||` -- and under
		// `&&` these two are accepted silently, after which the copy below reads one element past
		// the caller's slice. Measured 2026-12-10: the whole package stayed green with the
		// conjunction relaxed.
		{"a short k and a correct v", "kv width", func() error {
			_, _, err := c.appendKV(0, make([]float32, 1), make([]float32, dim), 0)
			return err
		}},
		{"a correct k and a short v", "kv width", func() error {
			_, _, err := c.appendKV(0, make([]float32, dim), make([]float32, 1), 0)
			return err
		}},
		{"a zero size", "cache size", func() error {
			_, err := NewKVCache(cfg, 0)
			return err
		}},
	}
	for _, c := range cases {
		err := c.call()
		if err == nil {
			t.Errorf("accepted %s", c.what)
			continue
		}
		if !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %q does not mention %q", c.what, err, c.want)
		}
	}
}

func TestKVCacheReset(t *testing.T) {
	cfg := testConfig()
	c, err := NewKVCache(cfg, 4)
	if err != nil {
		t.Fatal(err)
	}
	c.len = 3
	if got := c.Len(); got != 3 {
		t.Errorf("Len = %d, want 3", got)
	}
	if err := c.Reset(); err != nil {
		t.Fatal(err)
	}
	if got := c.Len(); got != 0 {
		t.Errorf("after Reset Len = %d, want 0", got)
	}
	// The capacity survives a reset: resetting is for reusing the arena, not
	// for freeing it.
	if got := c.Cap(); got != 4 {
		t.Errorf("after Reset Cap = %d, want 4", got)
	}
}

func TestKVCacheBytes(t *testing.T) {
	cfg := testConfig()
	c, err := NewKVCache(cfg, 8)
	if err != nil {
		t.Fatal(err)
	}
	// Two tensors (k and v) per layer, each 8 positions of kvDim floats.
	want := int64(2 * cfg.Layers * 8 * cfg.kvDim() * 4)
	if got := c.Bytes(); got != want {
		t.Errorf("Bytes = %d, want %d", got, want)
	}
}

func norm(x []float32) float32 {
	var sum float32
	for _, v := range x {
		sum += v * v
	}
	return float32(math.Sqrt(float64(sum)))
}

func TestRopeMatchesReferenceLogprobs(t *testing.T) {
	// The decisive check for the rotation: run the real model over a fixed prefix and
	// compare the resulting log-probabilities with llama.cpp's for the same tokens.
	//
	// The deviations measured here are 0.0014, 0.0728 and 0.1192 nats, so the tolerance
	// below is about twice the largest of them. The halves pairing this test was written
	// to catch was off by more than two nats on the same input while still producing
	// fluent text, which is why a comparison against real numbers exists rather than a
	// shape-only test.
	//
	// The tolerance is what protects the test, and it has to cover the largest deviation
	// measured above rather than describe the agreement in prose: a claim of "a few hundredths
	// of a nat" would understate two of the three tokens by an order of magnitude.
	//
	// Expected values come from llama-server's /completion endpoint
	// (n_probs=5, temperature 0, -fa off) on stories15M-q4_0 with the prompt
	// "Once" -> tokens [1, 9038].
	path := os.Getenv("MODEL")
	if path == "" {
		t.Skip("set MODEL to a stories15M GGUF to run this check")
	}
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	// The expected values below are stories15M's, so another checkpoint produces different
	// logprobs for reasons that have nothing to do with the rotation. Checked rather than left
	// to the caller: passing Llama 3.2 by mistake reported the three tokens off by up to 12
	// nats, which reads as a broken RoPE implementation rather than as the wrong input.
	if cfg.VocabSize != 32000 || cfg.Layers != 6 {
		t.Skipf("the expected values are stories15M's (vocab 32000, 6 layers); this file has vocab %d and %d layers",
			cfg.VocabSize, cfg.Layers)
	}
	cache, err := NewKVCache(cfg, cfg.ContextLen)
	if err != nil {
		t.Fatal(err)
	}
	var logits []float32
	for pos, id := range []int{1, 9038} {
		logits, err = m.Forward(cache, id, pos)
		if err != nil {
			t.Fatalf("Forward: %v", err)
		}
	}

	want := map[int]float64{
		2501:  -0.0810, // " upon"
		727:   -2.8706, // " there"
		29892: -3.9226, // ","
	}
	// Twice the largest measured deviation (0.1192), so a real regression shows up rather
	// than hiding under a slack bound.
	const tol = 0.25
	for id, wantLP := range want {
		got := logSoftmaxOf(logits, id)
		if math.Abs(got-wantLP) > tol {
			t.Errorf("logprob[%d] = %.4f, want %.4f (+/- %.2f)", id, got, wantLP, tol)
		}
	}
}

// logSoftmaxOf returns log(softmax(logits)[i]).
func logSoftmaxOf(logits []float32, i int) float64 {
	max := float64(logits[0])
	for _, v := range logits[1:] {
		max = math.Max(max, float64(v))
	}
	var sum float64
	for _, v := range logits {
		sum += math.Exp(float64(v) - max)
	}
	return (float64(logits[i]) - max) - math.Log(sum)
}

// TestRopeFrequencyFactors checks the tensor that extends a model's context without
// changing freq_base. Each dimension pair's rate is divided by its entry, so a model can
// keep the low dimensions at the frequency it was trained on and slow only the high ones.
//
// Ignoring the tensor leaves the low dimensions correct, which is why it produces fluent
// text and looks like it works: the error is confined to the dimensions that carry the
// long-range position signal.
func TestRopeFrequencyFactors(t *testing.T) {
	cfg := testConfig()
	cfg.RopeDim = 8
	cfg.RopeBase = 10000
	cfg.RopeFreqs = []float32{1, 1, 4, 16}

	const pos = 500
	with, err := newRope(cfg, 1024)
	if err != nil {
		t.Fatalf("newRope: %v", err)
	}
	bare := cfg
	bare.RopeFreqs = nil
	without, err := newRope(bare, 1024)
	if err != nil {
		t.Fatalf("newRope: %v", err)
	}

	// A dimension whose factor is 1 is unchanged, which is what makes the error hard to
	// notice: most dimensions agree.
	if with.cos[pos][0] != without.cos[pos][0] {
		t.Errorf("dimension 0 has factor 1 but changed: %v vs %v",
			with.cos[pos][0], without.cos[pos][0])
	}
	// A scaled dimension must differ, and by more the larger its factor.
	for _, k := range []int{2, 3} {
		if with.cos[pos][k] == without.cos[pos][k] {
			t.Errorf("dimension %d has factor %v but did not change",
				k, cfg.RopeFreqs[k])
		}
	}
	d2 := math.Abs(float64(with.cos[pos][2] - without.cos[pos][2]))
	d3 := math.Abs(float64(with.cos[pos][3] - without.cos[pos][3]))
	if d3 <= d2 {
		t.Errorf("a factor of 16 moved dimension 3 by %v and a factor of 4 moved "+
			"dimension 2 by %v; the larger factor should move it more", d3, d2)
	}
}

// TestRopeScaleChangesTheTable pins that RopeScale multiplies the rotation angle.
//
// Nothing in the repository covered it before this: the only test that set a scale other
// than 1 is TestDumpRope, which skips unless ORBIX_ROPEDUMP names an output file and whose
// job is to write a corpus for scripts/rope_xcheck.py rather than to assert. Deleting
// `float64(cfg.RopeScale) *` from the frequency loop therefore left the package green.
//
// The assertion is a difference against the same config with scale 1 rather than a literal
// cosine: a literal would pin this toolchain's float rounding, and what the field promises
// is that a scale of 0.5 means a different angle, bigger or smaller in proportion.
func TestRopeScaleChangesTheTable(t *testing.T) {
	cfg := testConfig()
	cfg.RopeDim = 8
	cfg.RopeBase = 10000
	cfg.RopeFreqs = nil

	const pos = 200
	half := cfg
	half.RopeScale = 0.5
	scaled, err := newRope(half, 256)
	if err != nil {
		t.Fatalf("newRope: %v", err)
	}
	plain, err := newRope(cfg, 256)
	if err != nil {
		t.Fatalf("newRope: %v", err)
	}

	// Position 0 is the control: every dimension's angle is scale*0, so scaling cannot
	// change it. A difference here would mean the scale reached something other than the
	// angle.
	if got, want := scaled.cos[0][0], plain.cos[0][0]; got != want {
		t.Errorf("position 0 changed under a scale: %v vs %v", got, want)
	}

	// Every dimension past the first must move. dimTheta grows down the pairs, so a scale
	// that was applied once to the whole table instead of per dimension would leave the
	// later ones agreeing.
	moved := 0
	for k := range len(plain.cos[pos]) {
		if scaled.cos[pos][k] != plain.cos[pos][k] {
			moved++
		}
	}
	if moved == 0 {
		t.Fatalf("a scale of 0.5 left every dimension of position %d unchanged; the field "+
			"is not reaching the angle", pos)
	}
	if moved != len(plain.cos[pos]) {
		t.Errorf("%d of %d dimensions moved under a scale; the scale has to apply to each "+
			"pair's angle", moved, len(plain.cos[pos]))
	}

	// Direction, not just change: dividing instead of multiplying moves every dimension too.
	//
	// The angle is scale * pos * thetaScale**k, so a scale of 0.5 at position p is the same
	// angle as a scale of 1 at position p/2. That identity is what pins the sign, and it is
	// exact in float64 because both sides multiply the same dimTheta by 0.5 before the
	// cosine. A tolerance is still allowed for the float32 store.
	atHalfPosition, err := newRope(cfg, 256)
	if err != nil {
		t.Fatalf("newRope: %v", err)
	}
	for k := range len(plain.cos[pos]) {
		want := atHalfPosition.cos[pos/2][k]
		if diff := math.Abs(float64(scaled.cos[pos][k] - want)); diff > 1e-6 {
			t.Errorf("dimension %d: scale 0.5 at position %d should equal scale 1 at "+
				"position %d, got %v vs %v (diff %v)", k, pos, pos/2,
				scaled.cos[pos][k], want, diff)
		}
	}
}

// TestRopeFactorsAreNotCarriedForward checks that a dimension's factor applies to that
// dimension only. Dividing a running product would compound every later dimension by the
// earlier factor, which slows the whole head instead of part of it.
func TestRopeFactorsAreNotCarriedForward(t *testing.T) {
	cfg := testConfig()
	cfg.RopeDim = 8
	cfg.RopeBase = 10000
	// Only dimension 1 is scaled.
	cfg.RopeFreqs = []float32{1, 8, 1, 1}

	onlySecond, err := newRope(cfg, 256)
	if err != nil {
		t.Fatalf("newRope: %v", err)
	}
	// The same model with dimension 1 at factor 1: dimensions past it must match, which
	// they would not if the factor had been carried forward.
	cfg.RopeFreqs = []float32{1, 1, 1, 1}
	none, err := newRope(cfg, 256)
	if err != nil {
		t.Fatalf("newRope: %v", err)
	}
	const pos = 100
	for _, k := range []int{2, 3} {
		if onlySecond.cos[pos][k] != none.cos[pos][k] {
			t.Errorf("dimension %d changed although only dimension 1 has a factor; "+
				"the factor is being carried forward", k)
		}
	}
}

// TestKVCacheRejectsUnaddressableSize covers the overflow in the per-layer allocation.
//
// The context length and the per-position width both come from the file, and their product is
// what sizes each layer's block. On a 64-bit build that product can still exceed what make() will
// accept for a slice, and a wrapped negative length panics rather than returning an error -- which
// is the difference between "this file is corrupt" and "orbix crashed".
//
// The values here are absurd on purpose: a model with a two-billion-position window is not a model
// anyone has, and the point is that it is refused rather than attempted.
func TestKVCacheRejectsUnaddressableSize(t *testing.T) {
	cfg := testConfig()
	cfg.ContextLen = math.MaxInt32

	// kvDim is small, so MaxInt32 positions are addressable and this exercises the guard's
	// boundary rather than tripping it. Push the width up instead, which is the other factor.
	cfg.KVHeads = math.MaxInt32 / 4
	cfg.HeadDim = 4

	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("NewKVCache panicked instead of returning an error: %v", r)
		}
	}()
	_, err := NewKVCache(cfg, cfg.ContextLen)
	if err == nil {
		t.Fatal("NewKVCache accepted a size that cannot be allocated")
	}
	if !strings.Contains(err.Error(), "too large") {
		t.Errorf("error %q does not say the size is too large", err)
	}
	// The message must not contain a negative number: the byte count is the value that overflowed,
	// and formatting it directly renders -42949672944.
	for _, field := range strings.Fields(err.Error()) {
		if strings.HasPrefix(field, "-") {
			t.Errorf("error %q contains a negative number", err)
		}
	}
}

// TestKVCacheChecksAvailableMemory covers a context length the machine cannot hold.
//
// A header can declare 2^30 positions for a small model, which is hundreds of gigabytes of cache.
// The allocation then either swaps the machine to death or is killed partway, and the second reads
// as an out-of-memory crash rather than as a bad file. Checking before allocating turns it into a
// message naming the request and the budget.
//
// The budget is injected rather than measured, because the point is the arithmetic: 2^24 positions
// of this config is 2 GiB, and a 1 GiB budget must refuse it. Comparing against the real
// MemAvailable would make the test pass or fail depending on what else the machine is doing.
func TestKVCacheChecksAvailableMemory(t *testing.T) {
	old := availableMemoryHook
	t.Cleanup(func() { availableMemoryHook = old })

	// One position is kvDim * 4 bytes * 2 tensors * layers = 8*4*2*2 = 128 bytes here.
	cfg := testConfig()
	const budget = 1 << 30
	availableMemoryHook = func() int64 { return budget }

	// A size that fits stays accepted: the check must not refuse ordinary models.
	fits := cfg
	fits.ContextLen = 1 << 16 // 8 MiB
	if _, err := NewKVCache(fits, fits.ContextLen); err != nil {
		t.Fatalf("a cache well under the budget was refused: %v", err)
	}

	// 2^24 positions is 2 GiB, over the budget.
	over := cfg
	over.ContextLen = 1 << 24
	_, err := NewKVCache(over, over.ContextLen)
	if err == nil {
		t.Fatal("a 2 GiB cache was accepted against a 1 GiB budget")
	}
	for _, want := range []string{"2.0 GiB", "1.0 GiB", "context length"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %q", err, want)
		}
	}

	// An unknown budget disables the check rather than guessing, so a platform without a memory
	// source still runs.
	availableMemoryHook = func() int64 { return 0 }
	if _, err := NewKVCache(over, over.ContextLen); err != nil {
		t.Fatalf("with an unknown budget the cache was still refused: %v", err)
	}
}

// TestRopeFreqsLoadsFromTheTensor covers LoadWeights' rope_freqs branch.
//
// Llama 3.2 carries the per-dimension frequency factors as a tensor rather than metadata, so
// LoadConfig cannot see them and LoadWeights reads the tensor itself. A model without one keeps
// the field nil, which the rope treats as no scaling -- that path had coverage. The three
// branches behind the tensor's presence did not: reading it, rejecting a wrong-length tensor, and
// rejecting one that carries a NaN.
//
// The length check is the one that matters most. rope_freqs is indexed by RopeDim/2 in the rope,
// so a short tensor is an out-of-range read on every position rather than a wrong number, and a
// NaN factor poisons the rotation for every position -- the same silent-garbage failure the batch
// finite check guards against, and this tensor is loaded outside that batch.
func TestRopeFreqsLoadsFromTheTensor(t *testing.T) {
	base := defaultTiny()
	want := base.headDim() / 2

	t.Run("loads a well-formed tensor", func(t *testing.T) {
		c := base
		c.ropeFreqs = make([]float32, want)
		for i := range c.ropeFreqs {
			c.ropeFreqs[i] = 1
		}
		// A distinctive factor, so the assertion below cannot pass on a default of ones
		// written by something else.
		c.ropeFreqs[0] = 4

		m, err := New(buildTinyWeights(t, c))
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		got := m.Config().RopeFreqs
		if len(got) != want {
			t.Fatalf("RopeFreqs has %d values, want %d", len(got), want)
		}
		if got[0] != 4 {
			t.Errorf("RopeFreqs[0] = %v, want the tensor's 4", got[0])
		}
	})

	t.Run("rejects a short tensor", func(t *testing.T) {
		c := base
		c.ropeFreqs = make([]float32, want-1)
		for i := range c.ropeFreqs {
			c.ropeFreqs[i] = 1
		}
		_, err := New(buildTinyWeights(t, c))
		if err == nil {
			t.Fatal("a short rope_freqs tensor was accepted")
		}
		// All three numbers: what it found, what it needs, and the rope dim that decides it. The
		// existing check looked for "rope_freqs has", which is the template -- dropping both counts
		// from the message passed.
		for _, want := range []string{
			"has " + strconv.Itoa(want-1) + " values",
			"want " + strconv.Itoa(want),
			"rope dim " + strconv.Itoa(base.headDim()),
		} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error = %q, want it to state %q", err, want)
			}
		}
	})

	t.Run("rejects a NaN factor", func(t *testing.T) {
		c := base
		c.ropeFreqs = make([]float32, want)
		for i := range c.ropeFreqs {
			c.ropeFreqs[i] = 1
		}
		c.ropeFreqs[0] = float32(math.NaN())
		_, err := New(buildTinyWeights(t, c))
		if err == nil {
			t.Fatal("a NaN rope_freqs factor was accepted")
		}
		if !strings.Contains(err.Error(), "rope_freqs") {
			t.Errorf("error = %q, want it to name the tensor", err)
		}
	})

	// A zero factor at index 0 is the boundary of the search that finds it. The case below puts
	// its zero at the last index, which `i >= 0` and `i > 0` both catch; moving the zero to the
	// front is the value that separates them, and nothing else in the suite places a zero there.
	// Flipping the guard to `i > 0` left the package green before this case existed.
	t.Run("rejects a zero factor at index zero", func(t *testing.T) {
		c := base
		c.ropeFreqs = make([]float32, want)
		for i := range c.ropeFreqs {
			c.ropeFreqs[i] = 1
		}
		c.ropeFreqs[0] = 0
		_, err := New(buildTinyWeights(t, c))
		if err == nil {
			t.Fatal("a zero rope_freqs factor at index 0 was accepted; the rope divides that " +
				"dimension's angle by zero from the first position on, so every cos and sin is NaN")
		}
		// Index 0 stated exactly: a message that named only the tensor would leave the reader
		// scanning for which of the factors is the zero.
		if !strings.Contains(err.Error(), "zero at index 0") {
			t.Errorf("error = %q, want it to state %q", err, "zero at index 0")
		}
	})

	// A zero factor is the case checkFinite cannot catch: zero is finite, and the rope divides
	// that dimension's theta by it, so theta/0 is +Inf, math.Cos(+Inf) is NaN, and every
	// position's cos and sin for that dimension pair are NaN from the first token on. Measured
	// with freqs {1, 0}: cos[pos=1][1] is NaN. The tensor's other values are valid, so the load
	// has to fail on the zero alone.
	t.Run("rejects a zero factor", func(t *testing.T) {
		c := base
		c.ropeFreqs = make([]float32, want)
		for i := range c.ropeFreqs {
			c.ropeFreqs[i] = 1
		}
		c.ropeFreqs[len(c.ropeFreqs)-1] = 0
		_, err := New(buildTinyWeights(t, c))
		if err == nil {
			t.Fatal("a zero rope_freqs factor was accepted; it makes every position's cos and " +
				"sin NaN for that dimension pair")
		}
		// The index and the length, because the whole point is which entry is zero -- a message
		// saying only "has a zero" leaves the reader scanning the tensor.
		for _, want := range []string{
			"zero at index " + strconv.Itoa(len(c.ropeFreqs)-1),
			"of " + strconv.Itoa(len(c.ropeFreqs)),
		} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error = %q, want it to state %q", err, want)
			}
		}
	})

	// Without the tensor the field stays nil, which is the no-scaling case. Asserted here so a
	// change that invented a default slice would fail rather than silently switch every model
	// to a scaling this package made up.
	t.Run("absent leaves nil", func(t *testing.T) {
		m, err := New(buildTinyWeights(t, base))
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		if got := m.Config().RopeFreqs; got != nil {
			t.Errorf("RopeFreqs = %v without a tensor, want nil", got)
		}
	})
}

// TestNewRopeRejectsANonPositiveContext covers the second of newRope's two guards.
//
// The odd-dimension guard is tested; this one was not, so relaxing it to < 0 passed. It matters because
// the caller passes Config.ContextLen straight through: a file that states zero would build a rope
// table with no entries, and the first position lookup would index past it.
func TestNewRopeRejectsANonPositiveContext(t *testing.T) {
	cfg := Config{RopeDim: 8, RopeBase: 10000, RopeScale: 1}
	for _, n := range []int{0, -1} {
		r, err := newRope(cfg, n)
		if err == nil {
			t.Errorf("newRope accepted nCtx=%d", n)
			continue
		}
		if r != nil {
			t.Errorf("nCtx=%d returned a table alongside the error", n)
		}
		if !strings.Contains(err.Error(), "positive context length") {
			t.Errorf("nCtx=%d: error %q does not say the length is the problem", n, err)
		}
		// The value it got, so a reader knows which number came from the file.
		if !strings.Contains(err.Error(), strconv.Itoa(n)) {
			t.Errorf("nCtx=%d: error %q does not state the length", n, err)
		}
	}

	// One position is enough, so the boundary is > 0 rather than > 1.
	if _, err := newRope(cfg, 1); err != nil {
		t.Errorf("newRope refused a one-position context: %v", err)
	}
}

// TestNewRopeTrustsTheConfigForDimensionBounds records where the bound on rope.dimension_count
// is enforced, and what happens on the side that does not enforce it.
//
// newRope checks that the dimension count is even and that the context is positive, but not
// that the count fits inside a head. That is deliberate rather than an oversight -- LoadConfig
// already refuses a dimension count outside (0, head_dim], and forward.go is the only caller,
// passing a Config that came from there. The division matters because the two checks would
// otherwise look like a gap: a reader finding that newRope accepts rope_dim 32 for a 16-wide
// head might add a third check, which would then have to be kept in step with the one in
// LoadConfig.
//
// The test asserts both halves so the assumption is visible. The accepted case goes on to
// panic in apply -- a slice index past the head -- and that is recorded rather than fixed: an
// error return would be a contract change for a path no production caller can reach, and the
// panic is the honest outcome for a Config that violates its own invariant.
func TestNewRopeTrustsTheConfigForDimensionBounds(t *testing.T) {
	cfg := testConfig()
	headDim := 16
	cfg.HeadDim = headDim
	cfg.RopeDim = headDim * 2

	// The layer below does not reject it...
	r, err := newRope(cfg, 4)
	if err != nil {
		t.Fatalf("newRope rejected rope dim %d for head dim %d: the bound is meant to live in "+
			"LoadConfig, so this layer's behaviour has changed", cfg.RopeDim, headDim)
	}
	// ...and applying it indexes past the vector rather than returning an error.
	func() {
		defer func() {
			if recover() == nil {
				t.Errorf("apply with rope dim %d on a %d-wide head did not panic; if it now "+
					"returns an error instead, this test should be updated to assert that",
					cfg.RopeDim, headDim)
			}
		}()
		_ = r.apply(make([]float32, headDim), 0)
	}()

	// The bound itself lives in LoadConfig and is already covered there by the case named
	// "rope dim larger than head dim", which asserts both the offending value and the head
	// dimension it exceeds. Repeating it here would be a second place to keep in step; what
	// this test adds is the other half of the division.
}

// TestNewRopeRejectsAnOverflowingTable covers the allocation that used to panic with
// "runtime: out of memory" when context_length came from a corrupt header. context_length=2^40
// was accepted by LoadConfig, and newRopeAt allocated the position slices before checking
// anything, which killed the process instead of returning a load error. The checks now reject
// an overflowing position count and a table larger than the available memory, naming nCtx and
// RopeDim.
func TestNewRopeRejectsAnOverflowingTable(t *testing.T) {
	cfg := Config{RopeDim: 8, RopeBase: 10000, RopeScale: 1, HeadDim: 8}

	t.Run("unaddressable element count", func(t *testing.T) {
		_, err := newRope(cfg, math.MaxInt)
		if err == nil {
			t.Fatal("newRope accepted MaxInt positions")
		}
		for _, want := range []string{"too large to address", strconv.Itoa(math.MaxInt)} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not name %q", err, want)
			}
		}
	})

	t.Run("larger than available memory", func(t *testing.T) {
		old := availableMemoryHook
		t.Cleanup(func() { availableMemoryHook = old })
		// RopeDim 8 means 4 pairs, so one position costs 4*4*2 = 32 bytes.
		const budget = 64
		availableMemoryHook = func() int64 { return budget }

		// 2 positions are exactly 64 bytes: accepted.
		if _, err := newRope(cfg, 2); err != nil {
			t.Fatalf("a rope table under the budget was refused: %v", err)
		}
		// 3 positions are 96 bytes, over the budget.
		_, err := newRope(cfg, 3)
		if err == nil {
			t.Fatal("a rope table over the budget was accepted")
		}
		for _, want := range []string{"3 positions", "8 dims", "GiB is available"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not name %q", err, want)
			}
		}
	})

	t.Run("unknown budget disables the check", func(t *testing.T) {
		old := availableMemoryHook
		t.Cleanup(func() { availableMemoryHook = old })
		availableMemoryHook = func() int64 { return 0 }
		if _, err := newRope(cfg, 64); err != nil {
			t.Fatalf("newRope refused a small table with an unknown budget: %v", err)
		}
	})
}

// TestKVCacheSpansAddressEveryLayerAndHead covers the read path the existing offsets test
// does not touch.
//
// TestKVCacheOffsets writes to layer 0 only and reads back the view appendKV returns, which is
// a prefix of one layer's arena. Attention does not use that view: it calls spans, whose end
// offset is computed as off + (n-1)*dim + head -- a different expression, covering a strided
// range rather than a prefix, and addressing a layer and a kv head chosen by the caller. An
// error in the layer indexing, in the head offset, or in the stride shows up there and nowhere
// else.
//
// Every element is written with a value derived from its own (layer, position, index), so a
// wrong offset reads a neighbouring value rather than a plausible zero. All 24 combinations on
// this config are checked: 2 layers x 2 kv heads x 6 positions, for both keys and values.
func TestKVCacheSpansAddressEveryLayerAndHead(t *testing.T) {
	cfg := testConfig()
	const positions = 6
	c, err := NewKVCache(cfg, positions)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}
	dim := cfg.kvDim()

	// value is the number expected at (layer, position, index). It is asymmetric in every
	// argument so swapping any two of them changes the answer.
	value := func(layer, pos, i int) float32 {
		return float32(layer*1000 + pos*100 + i)
	}

	for layer := range cfg.Layers {
		for pos := range positions {
			k := make([]float32, dim)
			v := make([]float32, dim)
			for i := range dim {
				k[i] = value(layer, pos, i)
				v[i] = -value(layer, pos, i)
			}
			if _, _, err := c.appendKV(layer, k, v, pos); err != nil {
				t.Fatalf("appendKV(layer=%d, pos=%d): %v", layer, pos, err)
			}
		}
	}

	for layer := range cfg.Layers {
		for kv := range cfg.KVHeads {
			for n := 1; n <= positions; n++ {
				keys, values, err := c.spans(layer, kv, n)
				if err != nil {
					t.Fatalf("spans(layer=%d, kv=%d, n=%d): %v", layer, kv, n, err)
				}
				if len(keys) != 1 || len(values) != 1 {
					t.Fatalf("spans returned %d key and %d value spans, want 1 each",
						len(keys), len(values))
				}
				sp := keys[0]
				if sp.rows != n {
					t.Errorf("layer %d kv %d: rows = %d, want %d", layer, kv, sp.rows, n)
				}
				if sp.width != cfg.HeadDim {
					t.Errorf("layer %d kv %d: width = %d, want %d", layer, kv, sp.width, cfg.HeadDim)
				}
				// The span must cover positions 0..n-1 for this head, and not one element more.
				if got, want := len(sp.data), (n-1)*dim+cfg.HeadDim; got != want {
					t.Errorf("layer %d kv %d n %d: data length %d, want %d",
						layer, kv, n, got, want)
				}
				// Every row, not just the first: the stride is what a wrong end offset or a
				// missing head offset would corrupt.
				for pos := range n {
					for i := range cfg.HeadDim {
						got := sp.data[pos*sp.stride+i]
						want := value(layer, pos, kv*cfg.HeadDim+i)
						if got != want {
							t.Errorf("layer %d kv %d n %d: key[%d][%d] = %v, want %v",
								layer, kv, n, pos, i, got, want)
							return
						}
						if gv := values[0].data[pos*values[0].stride+i]; gv != -want {
							t.Errorf("layer %d kv %d n %d: value[%d][%d] = %v, want %v",
								layer, kv, n, pos, i, gv, -want)
							return
						}
					}
				}
			}
		}
	}

	// Two layers must not share storage: writing one must leave the other alone.
	k0 := make([]float32, dim)
	k1 := make([]float32, dim)
	for i := range dim {
		k0[i] = 11
		k1[i] = 22
	}
	if _, _, err := c.appendKV(0, k0, k0, 0); err != nil {
		t.Fatalf("appendKV layer 0: %v", err)
	}
	if _, _, err := c.appendKV(1, k1, k1, 0); err != nil {
		t.Fatalf("appendKV layer 1: %v", err)
	}
	l0, _, err := c.spans(0, 0, 1)
	if err != nil {
		t.Fatalf("spans layer 0: %v", err)
	}
	l1, _, err := c.spans(1, 0, 1)
	if err != nil {
		t.Fatalf("spans layer 1: %v", err)
	}
	if l0[0].data[0] != 11 || l1[0].data[0] != 22 {
		t.Errorf("layers share storage: layer 0 reads %v, layer 1 reads %v, want 11 and 22",
			l0[0].data[0], l1[0].data[0])
	}
}

// TestLlamaV2MatchesReferenceLogprobs checks a GGUF version 2 file against llama.cpp.
//
// Version 2 is what a large part of the published corpus still is -- TheBloke's Mistral and Llama 2
// conversions were written before version 3 existed -- and the package refused every one of them
// until this round. Accepting the revision is safe because little-endian version 2 and version 3
// lay out identically, but "safe in principle" is the kind of claim that needs a real file.
//
// Set MISTRAL_MODEL to mistral-7b-instruct-v0.1.Q2_K.gguf (TheBloke) to run it. Expected values
// from llama.cpp 0.3.37, prompt "The capital of France is", top-8 at the first generated position.
// The prompt encodes to the same six ids on both sides, and the deviations measured over the eight
// shared tokens are 0.017, 0.057, 0.044, 0.000, 0.042, 0.117, 0.038 and 0.057 nats -- the tightest
// agreement of any checkpoint in this package, and an order of magnitude below what a wrong
// rotation or a missing bias would produce.
func TestLlamaV2MatchesReferenceLogprobs(t *testing.T) {
	path := os.Getenv("MISTRAL_MODEL")
	if path == "" {
		t.Skip("set MISTRAL_MODEL to a version 2 GGUF file")
	}
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	// The expected values are Mistral 7B's. Another file gives different numbers for reasons that
	// have nothing to do with the format revision.
	if cfg.VocabSize != 32000 || cfg.Layers != 32 || cfg.Hidden != 4096 {
		t.Skipf("the expected values are Mistral 7B's (vocab 32000, 32 layers, 4096 hidden);"+
			" this file has vocab %d, %d layers, %d hidden",
			cfg.VocabSize, cfg.Layers, cfg.Hidden)
	}
	// The revision this test exists for, read from the header rather than from the model: the
	// config carries no version, and the point of the test is the format, not the architecture.
	if f, err := gguf.Open(path); err != nil {
		t.Fatalf("Open: %v", err)
	} else if f.Version != 2 {
		t.Skipf("this file is GGUF version %d; the test covers version 2", f.Version)
	}
	if cfg.KVHeads != 8 || cfg.Heads != 32 {
		t.Errorf("heads = %d/%d kv, want 32/8", cfg.Heads, cfg.KVHeads)
	}

	cache, err := NewKVCache(cfg, 256)
	if err != nil {
		t.Fatal(err)
	}
	var logits []float32
	for pos, id := range []int{1, 415, 5565, 302, 4843, 349} {
		logits, err = m.Forward(cache, id, pos)
		if err != nil {
			t.Fatalf("Forward: %v", err)
		}
	}

	want := []struct {
		id   int32
		text string
		lp   float64
	}{
		{5465, " Paris", -0.513865},
		{264, " a", -2.584949},
		{272, " the", -3.165631},
		{2651, " known", -3.196797},
		{459, " not", -3.413416},
		{624, " one", -3.660639},
		{396, " an", -3.754688},
		{1611, " home", -4.351425},
	}
	const tolerance = 0.25
	for _, w := range want {
		got := logSoftmax(logits, w.id)
		if d := math.Abs(got - w.lp); d > tolerance {
			t.Errorf("logprob of %q (id %d) = %.4f, llama.cpp says %.4f, off by %.4f",
				w.text, w.id, got, w.lp, d)
		}
	}
	argmax := int32(0)
	for i, v := range logits {
		if v > logits[argmax] {
			argmax = int32(i)
		}
	}
	if argmax != 5465 {
		t.Errorf("greedy token is %d, want 5465 (\" Paris\")", argmax)
	}
}
