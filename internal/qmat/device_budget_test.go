package qmat

import "testing"

// TestDeviceAttentionKVBytes pins the preflight arithmetic to a hand calculation. The K/V cache
// is the dominant allocation on a long-context model; an error here either refuses a valid load
// or lets the process allocate until the driver returns CUDA_ERROR_OUT_OF_MEMORY.
func TestDeviceAttentionKVBytes(t *testing.T) {
	cfg := DeviceAttentionConfig{MaxSeqs: 8, KVHeads: 2, MaxPos: 32768, HeadDim: 64}
	layers := make([]DeviceAttentionLayer, 24)
	// 8 seqs x 2 heads x 32768 positions x 64 dims x 4 bytes x 2 (K and V) x 24 layers.
	const want = 8 * 2 * 32768 * 64 * 4 * 2 * 24
	if got := deviceAttentionKVBytes(cfg, layers); got != want {
		t.Fatalf("KV bytes = %d, want %d", got, want)
	}
	if got := deviceAttentionBytes(cfg, layers); got <= want {
		t.Fatalf("total bytes = %d, want the K/V cache %d plus scratch", got, want)
	}
}

// TestDeviceAttentionBytesSkipFFN pins the attention-only estimate: a SkipFFN state allocates
// no dense gate/up or down scratch, so the preflight must not charge the FFN width for it.
func TestDeviceAttentionBytesSkipFFN(t *testing.T) {
	cfg := DeviceAttentionConfig{MaxSeqs: 4, Hidden: 128, Heads: 4, KVHeads: 2, HeadDim: 32,
		RopeDim: 32, FFN: 4096, MaxPos: 256}
	layers := make([]DeviceAttentionLayer, 2)
	full := deviceAttentionBytes(cfg, layers)
	cfg.SkipFFN = true
	skip := deviceAttentionBytes(cfg, layers)
	// gate/up (2*FFN) and the down output (Hidden) are the only difference.
	const wantDelta = 2*4096*4 + 128*4
	if delta := full - skip; delta != wantDelta {
		t.Fatalf("SkipFFN estimate delta = %d bytes, want %d", delta, wantDelta)
	}
}

// TestDeviceAttentionUseSplitsKVAndScratch pins the split a load preflight reports: the K/V
// cache is the per-layer per-sequence allocation and the rest is scratch, so the two parts add
// back to the total estimate.
func TestDeviceAttentionUseSplitsKVAndScratch(t *testing.T) {
	cfg := DeviceAttentionConfig{MaxSeqs: 3, Hidden: 96, Heads: 2, KVHeads: 1, HeadDim: 48,
		RopeDim: 48, FFN: 128, MaxPos: 256, Final: true, VocabSize: 64}
	layers := make([]DeviceAttentionLayer, 2)
	const wantKV = 3 * 1 * 256 * 48 * 4 * 2 * 2
	use := DeviceAttentionUse(cfg, layers)
	if use.KV != wantKV {
		t.Fatalf("KV part = %d, want %d", use.KV, wantKV)
	}
	if got := use.Total(); got != deviceAttentionBytes(cfg, layers) {
		t.Fatalf("split total = %d, want %d", got, deviceAttentionBytes(cfg, layers))
	}
	if use.Scratch == 0 {
		t.Fatal("scratch part is zero; the split dropped the scratch estimate")
	}
}

// TestDeviceAttentionUseCountsOptionalBuffers checks the flags that change what InitDeviceAttention
// allocates: post-norms, q/k norms, a sharded vocabulary and a non-final sharded rank. Each delta
// is computed independently from the shape arithmetic so a missing term changes the total.
func TestDeviceAttentionUseCountsOptionalBuffers(t *testing.T) {
	const (
		hidden    = 96
		layers    = 2
		headDim   = 16
		vocabSize = 320
		vocabPart = 80
	)
	base := DeviceAttentionConfig{MaxSeqs: 2, Hidden: hidden, Heads: 4, KVHeads: 2, HeadDim: headDim,
		RopeDim: headDim, FFN: 128, MaxPos: 64, Final: true, VocabSize: vocabSize}
	ls := make([]DeviceAttentionLayer, layers)
	total := func(cfg DeviceAttentionConfig) uint64 { return DeviceAttentionUse(cfg, ls).Total() }

	post := base
	post.PostNorms = true
	const wantPost = layers * (hidden + hidden) * 4
	if delta := total(post) - total(base); delta != wantPost {
		t.Fatalf("PostNorms delta = %d, want %d", delta, wantPost)
	}
	qk := base
	qk.QKNorm = true
	const wantQK = layers * 2 * headDim * 4
	if delta := total(qk) - total(base); delta != wantQK {
		t.Fatalf("QKNorm delta = %d, want %d", delta, wantQK)
	}
	shardFinal := base
	shardFinal.VocabShard = true
	shardFinal.VocabCount = vocabPart
	const wantShardFinal = vocabPart * 4 // local logits; the final rank already counts logits and output norm
	if delta := total(shardFinal) - total(base); delta != wantShardFinal {
		t.Fatalf("final VocabShard delta = %d, want %d", delta, wantShardFinal)
	}
	nonFinalBase := base
	nonFinalBase.Final = false
	shardNonFinal := nonFinalBase
	shardNonFinal.VocabShard = true
	shardNonFinal.VocabCount = vocabPart
	const wantNonFinal uint64 = vocabPart*4 + vocabSize*4 + hidden*4 // local + gathered logits + output norm
	if delta := total(shardNonFinal) - total(nonFinalBase); delta != wantNonFinal {
		t.Fatalf("non-final VocabShard delta = %d, want %d", delta, wantNonFinal)
	}
}

// TestDeviceMemoryUseShortfall pins the refusal text to hand-picked numbers that are all
// different, so a swapped component or a missing headroom term cannot pass.
func TestDeviceMemoryUseShortfall(t *testing.T) {
	use := DeviceMemoryUse{Weights: 300 << 20, KV: 200 << 20, Scratch: 100 << 20}
	const total = 81920 << 20
	if err := use.Shortfall(664<<20, total); err != nil {
		t.Fatalf("Shortfall at the exact requirement = %v, want nil", err)
	}
	err := use.Shortfall(663<<20, total)
	if err == nil {
		t.Fatal("Shortfall accepted one MiB below the requirement")
	}
	const want = "needs 664 MiB (weights 300 MiB, attention KV 200 MiB, attention scratch 100 MiB, 64 MiB headroom) " +
		"but only 663 MiB of 81920 MiB is free"
	if err.Error() != want {
		t.Fatalf("Shortfall error = %q, want %q", err, want)
	}
}
