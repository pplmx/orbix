package llama

import (
	"math"
	"testing"

	"github.com/pplmx/orbix/internal/gguftest"
)

func fixtureModelPath(t *testing.T, contextLen int) string {
	t.Helper()
	return gguftest.Model{NoEOS: true, ContextLen: contextLen}.Write(t, t.TempDir())
}

// TestParallelAttentionMatchesSerial pins the bit-for-bit contract across the two decode head
// loops. Both models load the same fixture, run the same prefill and the same tokens; only the
// order in which the independent heads run differs. Any shared buffer or changed reduction would
// show up as a different logit.
func TestParallelAttentionMatchesSerial(t *testing.T) {
	path := fixtureModelPath(t, 64)
	parallel, err := NewWithOptions(path, Options{Workers: 8})
	if err != nil {
		t.Fatalf("parallel load: %v", err)
	}
	t.Cleanup(func() { _ = parallel.Close() })
	serial, err := NewWithOptions(path, Options{Workers: 8, serialAttention: true})
	if err != nil {
		t.Fatalf("serial load: %v", err)
	}
	t.Cleanup(func() { _ = serial.Close() })
	cfg := parallel.Config()
	if cfg.Heads < 2 {
		t.Fatalf("fixture has %d heads; the comparison needs at least 2", cfg.Heads)
	}

	pc, err := NewKVCache(cfg, 32)
	if err != nil {
		t.Fatal(err)
	}
	sc, err := NewKVCache(cfg, 32)
	if err != nil {
		t.Fatal(err)
	}
	prompt := []int32{1, 2, 3, 4}
	if _, err := parallel.Prefill(pc, prompt, 0); err != nil {
		t.Fatalf("parallel prefill: %v", err)
	}
	if _, err := serial.Prefill(sc, prompt, 0); err != nil {
		t.Fatalf("serial prefill: %v", err)
	}
	token := int32(5)
	for step := range 8 {
		p, err := parallel.DecodeStep([]Cache{pc}, []int32{token})
		if err != nil {
			t.Fatalf("parallel step %d: %v", step, err)
		}
		s, err := serial.DecodeStep([]Cache{sc}, []int32{token})
		if err != nil {
			t.Fatalf("serial step %d: %v", step, err)
		}
		if len(p) != len(s) {
			t.Fatalf("step %d: %d logits, serial %d", step, len(p), len(s))
		}
		for i := range p {
			if pb, sb := math.Float32bits(p[i]), math.Float32bits(s[i]); pb != sb {
				t.Fatalf("step %d logit %d: parallel %v (%#08x) != serial %v (%#08x)",
					step, i, p[i], pb, s[i], sb)
			}
		}
	}
}

// TestDecodeBatchReuseAllocatesHeadScores covers the lifetime case newDecodeBatch cannot: the
// cached decode batch is first built for two sequences, then reused for one. Without the
// ensureHeadScores call the parallel branch would index an empty headScores slice.
func TestDecodeBatchReuseAllocatesHeadScores(t *testing.T) {
	path := fixtureModelPath(t, 64)
	m, err := NewWithOptions(path, Options{Workers: 8})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	cfg := m.Config()
	prompt := []int32{1, 2}
	reused, err := NewKVCache(cfg, 32)
	if err != nil {
		t.Fatal(err)
	}
	fresh, err := NewKVCache(cfg, 32)
	if err != nil {
		t.Fatal(err)
	}
	batchA, err := NewKVCache(cfg, 32)
	if err != nil {
		t.Fatal(err)
	}
	batchB, err := NewKVCache(cfg, 32)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []Cache{reused, fresh, batchA, batchB} {
		if _, err := m.Prefill(c, prompt, 0); err != nil {
			t.Fatalf("prefill: %v", err)
		}
	}

	// Build the cached decode batch with n=2 first. The next call has one sequence and reuses
	// that larger batch, which is the path that has no head score buffers yet.
	if _, err := m.DecodeStep([]Cache{batchA, batchB}, []int32{3, 4}); err != nil {
		t.Fatalf("batch step: %v", err)
	}
	got, err := m.DecodeStep([]Cache{reused}, []int32{3})
	if err != nil {
		t.Fatalf("reused single step: %v", err)
	}
	want, err := m.DecodeStep([]Cache{fresh}, []int32{3})
	if err != nil {
		t.Fatalf("fresh single step: %v", err)
	}
	if len(got) != len(want) {
		t.Fatalf("%d logits, want %d", len(got), len(want))
	}
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("logit %d: reused batch %v != fresh %v", i, got[i], want[i])
		}
	}
}

// TestParallelBatchAttentionMatchesSerial pins the batched decode attention contract: a batch
// step spreads (sequence, head) pairs across workers, so the comparison against the serial
// loop catches a shared score slot or a mis-indexed head. The caches hold different positions
// so a swapped sequence or head changes the logits.
func TestParallelBatchAttentionMatchesSerial(t *testing.T) {
	path := fixtureModelPath(t, 64)
	parallel, err := NewWithOptions(path, Options{Workers: 8})
	if err != nil {
		t.Fatalf("parallel load: %v", err)
	}
	t.Cleanup(func() { _ = parallel.Close() })
	serial, err := NewWithOptions(path, Options{Workers: 8, serialAttention: true})
	if err != nil {
		t.Fatalf("serial load: %v", err)
	}
	t.Cleanup(func() { _ = serial.Close() })
	cfg := parallel.Config()
	if cfg.Heads < 2 {
		t.Fatalf("fixture has %d heads; the comparison needs at least 2", cfg.Heads)
	}
	const batch = 4
	build := func(m *Model) []Cache {
		caches := make([]Cache, batch)
		for j := range batch {
			c, err := NewKVCache(cfg, 32)
			if err != nil {
				t.Fatal(err)
			}
			prompt := make([]int32, 4+j*3)
			for i := range prompt {
				prompt[i] = int32((i*7 + j*11 + 1) % cfg.VocabSize)
			}
			if _, err := m.Prefill(c, prompt, 0); err != nil {
				t.Fatalf("prefill %d: %v", j, err)
			}
			caches[j] = c
		}
		return caches
	}
	pc, sc := build(parallel), build(serial)
	tokens := make([]int32, batch)
	for j := range batch {
		tokens[j] = int32((j*5 + 3) % cfg.VocabSize)
	}
	for step := range 4 {
		p, err := parallel.DecodeStep(pc, tokens)
		if err != nil {
			t.Fatalf("parallel step %d: %v", step, err)
		}
		s, err := serial.DecodeStep(sc, tokens)
		if err != nil {
			t.Fatalf("serial step %d: %v", step, err)
		}
		if len(p) != len(s) {
			t.Fatalf("step %d: %d logits, serial %d", step, len(p), len(s))
		}
		for i := range p {
			if pb, sb := math.Float32bits(p[i]), math.Float32bits(s[i]); pb != sb {
				t.Fatalf("step %d logit %d: parallel %v (%#08x) != serial %v (%#08x)",
					step, i, p[i], pb, s[i], sb)
			}
		}
		for j := range tokens {
			tokens[j] = int32((j*5 + step + 4) % cfg.VocabSize)
		}
	}
}
