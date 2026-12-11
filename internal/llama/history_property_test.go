package llama

import (
	"bytes"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
)

// historyPermutations returns every ordering of 0..n-1 as float32 rows. The values are
// distinct on purpose: a top-k or nucleus boundary is then a single position rather than a run
// of ties, so the support calculation below is exact and a sampler that kept the wrong side of
// the boundary has nowhere to hide.
func historyPermutations(n int) [][]float32 {
	var out [][]float32
	cur := make([]int, n)
	for i := range cur {
		cur[i] = i
	}
	var walk func(k int)
	walk = func(k int) {
		if k == n {
			row := make([]float32, n)
			for i, v := range cur {
				row[i] = float32(v)
			}
			out = append(out, row)
			return
		}
		for i := k; i < n; i++ {
			cur[k], cur[i] = cur[i], cur[k]
			walk(k + 1)
			cur[k], cur[i] = cur[i], cur[k]
		}
	}
	walk(0)
	return out
}

// historySamplingSupport computes the set of tokens Temperature.Next may return for one row
// and one parameter set, independently of Next's arithmetic.
//
// The rule is the intersection of the two filters: top-k keeps the k largest logits, and
// nucleus keeps the shortest descending prefix whose probability mass reaches top-p. Both are
// off at their documented no-op values. Computing the sets here, from the definition rather
// than by copying the implementation, is what makes this a differential test: a boundary that
// moved by one token fails even though both sides use the same input.
func historySamplingSupport(logits []float32, temp float32, topK int, topP float32) map[int32]bool {
	if !(temp > 0) || math.IsInf(float64(temp), 1) {
		// Next falls back to greedy, which is one token; the caller checks that separately.
		return nil
	}
	candidates := make([]int, len(logits))
	for i := range candidates {
		candidates[i] = i
	}
	slices.SortStableFunc(candidates, func(a, b int) int {
		switch {
		case logits[a] > logits[b]:
			return -1
		case logits[a] < logits[b]:
			return 1
		}
		return a - b
	})
	if topK > 0 && topK < len(candidates) {
		candidates = candidates[:topK]
	}
	if topP > 0 && topP < 1 && len(candidates) > 0 {
		maxLogit := logits[candidates[0]]
		exps := make([]float64, len(candidates))
		var sum float64
		for i, idx := range candidates {
			e := math.Exp(float64((logits[idx] - maxLogit) / temp))
			exps[i] = e
			sum += e
		}
		keep := len(candidates)
		var acc float64
		for i := range candidates {
			acc += exps[i] / sum
			if acc >= float64(topP) {
				keep = i + 1
				break
			}
		}
		candidates = candidates[:keep]
	}
	out := make(map[int32]bool, len(candidates))
	for _, idx := range candidates {
		out[int32(idx)] = true
	}
	return out
}

// historyGreedyToken is the argmax with the lowest index on a tie, computed independently of
// Greedy.Next.
func historyGreedyToken(logits []float32) int32 {
	best := 0
	for i, v := range logits {
		if v > logits[best] {
			best = i
		}
	}
	return int32(best)
}

// TestHistoryTemperatureStaysInsideItsFilters generalises the sampler fixes to the promise a
// request makes when it sets temperature, top_k and top_p: the token that comes back is one of
// the tokens those filters left standing.
//
// A sampler whose boundary is off by one still returns a valid token id, so nothing downstream
// notices: the reply is merely drawn from a distribution the caller did not ask for. That is
// the failure c5027c7 fixed at the unusable-temperature end (NaN fell through the softmax and
// returned the least likely token; +Inf flattened the row into a uniform draw); the same rule
// covers the ordinary filters, and this walks the whole small domain rather than one example.
//
// Regression: c5027c7 treat a non-finite temperature as greedy instead of sampling garbage.
//
// Every row is a permutation of 0..3, every parameter combination includes the no-op ends
// (top_k 0 and past the row, top_p 0 and 1), and the draw is varied so the chosen element is
// not fixed by a single cumulative step.
func TestHistoryTemperatureStaysInsideItsFilters(t *testing.T) {
	rows := historyPermutations(4)
	temps := []float32{0.5, 1, 2}
	topKs := []int{0, 1, 2, 3, 4, 9}
	topPs := []float32{0, 0.25, 0.5, 0.75, 1, 1.5}
	draws := []float64{0, 0.2, 0.5, 0.9, 0.999999}

	for _, logits := range rows {
		for _, temp := range temps {
			for _, topK := range topKs {
				for _, topP := range topPs {
					support := historySamplingSupport(logits, temp, topK, topP)
					for _, draw := range draws {
						name := fmt.Sprintf("row=%v/temp=%v/topK=%d/topP=%v/draw=%v",
							logits, temp, topK, topP, draw)
						t.Run(name, func(t *testing.T) {
							s := Temperature{
								Temp:      temp,
								TopK:      topK,
								TopP:      topP,
								NextFloat: func() float64 { return draw },
							}
							got := s.Next(logits)
							if !support[got] {
								t.Fatalf("Next = %d with logit %v, outside the allowed set %v",
									got, logits[got], support)
							}
						})
					}
				}
			}
		}
	}

	// A temperature no distribution can be built from is greedy, and that is one token: the
	// argmax. NaN is the value the old `Temp <= 0` test let through; +Inf is the value that
	// flattened the row rather than being refused.
	for _, temp := range []float32{0, -1, float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
		for _, logits := range rows {
			t.Run(fmt.Sprintf("unusable temp=%v/row=%v", temp, logits), func(t *testing.T) {
				got := Temperature{Temp: temp, NextFloat: func() float64 { return 0.999 }}.Next(logits)
				if want := historyGreedyToken(logits); got != want {
					t.Fatalf("Next = %d for temp %v, want the greedy choice %d", got, temp, want)
				}
			})
		}
	}
}

// TestHistoryBiasedSamplerHonoursBanAndExclusion generalises the logit_bias contract from the
// shapes the directed tests use to every small bias set.
//
// The field is not a preference: -100 is documented as a ban and +100 as an exclusive
// selection, so the sampled token must respect both. A wrong sign or an id that misses the
// row produces a valid token with the wrong text, which is the closed-mouth failure the
// field is honoured for instead of ignored.
//
// Regression: 203a751 honour logit_bias, which is a ban rather than a preference; the
// extremes are the contract, so every subset of a four-token row is exercised.
func TestHistoryBiasedSamplerHonoursBanAndExclusion(t *testing.T) {
	rows := historyPermutations(4)
	ids := []int32{0, 1, 2, 3}

	// Every proper subset of the row, banned at -100, on every row: the chosen token has to
	// be one of the unbanned tokens with the highest logit among them.
	for mask := 0; mask < (1<<len(ids))-1; mask++ {
		var biases []TokenBias
		banned := make(map[int32]bool, len(ids))
		for i, id := range ids {
			if mask&(1<<i) != 0 {
				biases = append(biases, TokenBias{ID: id, Bias: -100})
				banned[id] = true
			}
		}
		for _, row := range rows {
			t.Run(fmt.Sprintf("banned=%v/row=%v", banned, row), func(t *testing.T) {
				logits := append([]float32(nil), row...)
				got := Biased{Bias: biases, Inner: Greedy{}}.Next(logits)
				if banned[got] {
					t.Fatalf("Next = %d, which is banned by %v", got, biases)
				}
				bestUnbanned := -1
				for i, v := range row {
					if banned[int32(i)] {
						continue
					}
					if bestUnbanned < 0 || v > row[bestUnbanned] {
						bestUnbanned = i
					}
				}
				if int(got) != bestUnbanned {
					t.Fatalf("Next = %d with logit %v, want the best unbanned token %d with "+
						"logit %v", got, row[got], bestUnbanned, row[bestUnbanned])
				}
			})
		}
	}

	// +100 is the other extreme: it selects the token exclusively, whatever the row held,
	// because no finite logit gap can survive a +100 shift.
	for _, id := range ids {
		for _, row := range rows {
			t.Run(fmt.Sprintf("exclusive=%d/row=%v", id, row), func(t *testing.T) {
				logits := append([]float32(nil), row...)
				got := Biased{Bias: []TokenBias{{ID: id, Bias: 100}}, Inner: Greedy{}}.Next(logits)
				if got != id {
					t.Fatalf("Next = %d with token %d biased by +100, want %d", got, id, id)
				}
			})
		}
	}

	// An id outside the row is ignored rather than clamped onto a neighbour, which would ban
	// or select a token nobody asked about.
	for _, bias := range []TokenBias{{ID: -1, Bias: -100}, {ID: 4, Bias: -100}, {ID: 99, Bias: 100}} {
		for _, row := range rows {
			logits := append([]float32(nil), row...)
			got := Biased{Bias: []TokenBias{bias}, Inner: Greedy{}}.Next(logits)
			if want := historyGreedyToken(row); got != want {
				t.Fatalf("bias %+v changed the choice on %v: got %d, want %d", bias, row, got, want)
			}
		}
	}
}

// historyKVOrReplace sets key to val, replacing it if it is already in the file's metadata.
func historyKVOrReplace(kvs []kv, key string, val gguf.Value) []kv {
	for i := range kvs {
		if kvs[i].key == key {
			kvs[i].val = val
			return kvs
		}
	}
	return append(kvs, kv{key, val})
}

// TestHistoryNonFiniteValuesAreRefusedAcrossTheLoadPath generalises the finite-value fixes over
// every key and value that can carry one.
//
// The checks live in three places -- LoadConfig's float keys, the rope_freqs tensor's factors,
// and the finite-weight scan -- and each was added after a non-finite value reached the forward
// pass. A NaN or an infinity there does not fail: it propagates into every logit and the server
// answers with text derived from garbage. The single-value tests pin one witness per check;
// this walks the three non-finite values at every position that can hold one.
//
// Regression: a88f915 refuse a non-finite rope base and norm epsilon; 8ecb46b refuse a
// non-finite rope.scale_linear; efe5a0a apply the finite-weight check to rope_freqs as well;
// dda3783 reject a zero rope frequency, which is finite and still fatal.
// Regression: 6b18692 refuse to load weights that are not finite.
func TestHistoryNonFiniteValuesAreRefusedAcrossTheLoadPath(t *testing.T) {
	base := defaultTiny()
	nonFinite := []float32{
		float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1)),
	}
	keys := []string{
		"llama.rope.freq_base",
		"llama.rope.scale_linear",
		"llama.attention.layer_norm_rms_epsilon",
	}
	for _, key := range keys {
		for _, val := range nonFinite {
			t.Run(fmt.Sprintf("%s=%v", key, val), func(t *testing.T) {
				kvs := historyKVOrReplace(base.kvs(), key, f32Val(val))
				f, err := gguf.Read(bytes.NewReader(buildFile(kvs, base.tensors(), nil)))
				if err != nil {
					t.Fatalf("Read: %v", err)
				}
				_, err = LoadConfig(f)
				if err == nil {
					t.Fatalf("LoadConfig accepted %s = %v", key, val)
				}
				short := key[strings.LastIndex(key, ".")+1:]
				if !strings.Contains(err.Error(), short) || !strings.Contains(err.Error(), fmt.Sprint(val)) {
					t.Fatalf("error %q does not name %q and %v", err, short, val)
				}
			})
		}
	}

	// The same three values in every position of the rope_freqs tensor, plus zero: a zero factor
	// is finite and still makes the rotation infinite.
	want := base.headDim() / 2
	for pos := range want {
		for _, val := range append(append([]float32{}, nonFinite...), 0) {
			t.Run(fmt.Sprintf("rope_freqs[%d]=%v", pos, val), func(t *testing.T) {
				c := base
				c.ropeFreqs = make([]float32, want)
				for i := range c.ropeFreqs {
					c.ropeFreqs[i] = 1
				}
				c.ropeFreqs[pos] = val
				if _, err := New(buildTinyWeights(t, c)); err == nil {
					t.Fatalf("New accepted rope_freqs[%d] = %v", pos, val)
				} else if !strings.Contains(err.Error(), "rope_freqs") {
					t.Fatalf("error %q does not name rope_freqs", err)
				}
			})
		}
	}

	// And a non-finite weight in the dense path, which is the third check.
	m := gguftest.Model{NoEOS: true, ContextLen: 64, NaNScaleTensor: "blk.0.attn_norm.weight"}
	path := m.Write(t, t.TempDir())
	if _, err := New(path); err == nil {
		t.Fatal("New accepted a model whose blk.0.attn_norm.weight is NaN")
	} else if !strings.Contains(err.Error(), "blk.0.attn_norm.weight") ||
		!strings.Contains(err.Error(), "non-finite") {
		t.Fatalf("error %q does not name the tensor and the reason", err)
	}
}

// TestHistoryNegativeTokenIDsAreRejectedAtEveryEntryPoint generalises 8be7548 and 533436f: a
// negative token id is not a small id, and every path that embeds one has to refuse it rather
// than index from the end or underflow an offset check.
//
// Three guards were fixed in sequence because each path has its own entry: Forward and Prefill
// for a session, DecodeStep for a batch, and the shared embed row they all reach. A property
// over the entry points catches the one that is missed, which is exactly how the third fix
// came about -- the previous fix had covered the other two.
//
// Regression: 8be7548 reject a negative token id, which the offset check could not see;
// 533436f the third negative-token guard, which the previous fix missed.
func TestHistoryNegativeTokenIDsAreRejectedAtEveryEntryPoint(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()

	ids := []int32{-1, -2, -7, -8, -100, int32(cfg.VocabSize)}
	newCache := func(t *testing.T) Cache {
		t.Helper()
		c, err := NewKVCache(cfg, cfg.ContextLen)
		if err != nil {
			t.Fatalf("NewKVCache: %v", err)
		}
		return c
	}
	check := func(t *testing.T, name string, id int32, err error) {
		t.Helper()
		if err == nil {
			t.Fatalf("%s accepted token %d", name, id)
		}
		// The message names both the rejected id and the vocabulary it was compared with, so
		// a caller can tell a tokenizer mismatch from an off-by-one.
		for _, want := range []string{fmt.Sprint(id), fmt.Sprint(cfg.VocabSize)} {
			if !strings.Contains(err.Error(), want) {
				t.Fatalf("%s error %q does not state %q", name, err, want)
			}
		}
	}
	for _, id := range ids {
		t.Run(fmt.Sprintf("id=%d", id), func(t *testing.T) {
			_, err := m.Forward(newCache(t), int(id), 0)
			check(t, "Forward", id, err)
			_, err = m.Prefill(newCache(t), []int32{id}, 0)
			check(t, "Prefill", id, err)
			_, err = m.DecodeStep([]Cache{newCache(t)}, []int32{id})
			check(t, "DecodeStep", id, err)
			check(t, "embed", id, m.embed(int(id)))
		})
	}
	// The control: the last representable id is not the first unrepresentable one.
	if _, err := m.Forward(newCache(t), cfg.VocabSize-1, 0); err != nil {
		t.Fatalf("Forward(vocab-1) = %v, want the last legal id accepted", err)
	}
}
