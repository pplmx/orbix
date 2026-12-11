package verify

import (
	"errors"
	"testing"

	"github.com/pplmx/orbix/internal/gguftest"
	"github.com/pplmx/orbix/internal/llama"
)

// promptIDs returns a valid token sequence of length n from a fixture whose vocabulary
// contains the single-character pieces the gguftest builder writes.
func promptIDs(n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(4 + i%8)
	}
	return out
}

// TestPagedCacheBlockAccounting is invariant L1.
//
// Domain: block sizes 1, 2, 4, 16 and every prompt length from 1 to the smaller of 33 and
// the fixture's context. For each point the cache must hold exactly ceil(n/block) blocks,
// the pool must hold the rest, and Reset must return every one. The domain is complete
// for these block sizes and lengths; lengths above 33 are the same arithmetic scaled.
func TestPagedCacheBlockAccounting(t *testing.T) {
	path := writeModel(t, gguftest.Default())
	model, err := llama.New(path)
	if err != nil {
		t.Fatalf("llama.New: %v", err)
	}
	cfg := model.Config()
	maxN := min(33, cfg.ContextLen-1)
	if maxN < 1 {
		t.Fatalf("context is %d, too small to page", cfg.ContextLen)
	}

	for _, block := range []int{1, 2, 4, 16} {
		blocks := (maxN+block-1)/block + 2
		pool, err := llama.NewBlockPool(cfg, llama.BlockPoolOptions{BlockSize: block, Blocks: blocks})
		if err != nil {
			t.Fatalf("block %d: NewBlockPool: %v", block, err)
		}
		for n := 1; n <= maxN; n++ {
			cache := pool.New()
			if _, err := model.Prefill(cache, promptIDs(n), 0); err != nil {
				t.Fatalf("block %d n %d: Prefill: %v", block, n, err)
			}
			wantHeld := (n + block - 1) / block
			if got := cache.BlocksHeld(); got != wantHeld {
				t.Fatalf("block %d n %d: BlocksHeld = %d, want %d", block, n, got, wantHeld)
			}
			if got := cache.Len(); got != n {
				t.Fatalf("block %d n %d: Len = %d", block, n, got)
			}
			if got, want := pool.Free(), blocks-wantHeld; got != want {
				t.Fatalf("block %d n %d: Free = %d, want %d", block, n, got, want)
			}
			if err := cache.Reset(); err != nil {
				t.Fatalf("block %d n %d: Reset: %v", block, n, err)
			}
			if got := cache.BlocksHeld(); got != 0 {
				t.Fatalf("block %d n %d: BlocksHeld after Reset = %d", block, n, got)
			}
			if got := pool.Free(); got != blocks {
				t.Fatalf("block %d n %d: Free after Reset = %d, want %d", block, n, got, blocks)
			}
		}
	}
}

// TestPrefixMatchIsTheLongestWholeBlockPrefix is invariant L2, structural half.
//
// Domain: every pair of prompts drawn from all binary sequences of length <= 2*block (31
// sequences, 961 pairs). A second prefill must report exactly the whole-block part of the
// pair's common prefix as reused, and must hold exactly enough blocks for its own length.
// The numerical half -- that the reused blocks are the same numbers a fresh prefill would
// compute -- is asserted by internal/llama's own
// TestLogitsForCachedMatchesAFreshPrefill and TestPagedPrefillMatchesContiguous.
func TestPrefixMatchIsTheLongestWholeBlockPrefix(t *testing.T) {
	path := writeModel(t, gguftest.Default())
	model, err := llama.New(path)
	if err != nil {
		t.Fatalf("llama.New: %v", err)
	}
	cfg := model.Config()
	const block = 2

	var prompts [][]int32
	for n := 0; n <= 2*block; n++ {
		for mask := range 1 << n {
			p := make([]int32, n)
			for i := range p {
				p[i] = int32(4 + (mask>>i)&1)
			}
			prompts = append(prompts, p)
		}
	}

	for _, p1 := range prompts {
		for _, p2 := range prompts {
			if len(p1) == 0 || len(p2) == 0 {
				// Prefill refuses an empty prompt, and PrefillWithPrefix routes it to
				// logitsForCached, which refuses a cached prefix of zero. Neither is a
				// block-accounting property.
				continue
			}
			blocks := (len(p1)+len(p2))/block + 4
			pool, err := llama.NewBlockPool(cfg, llama.BlockPoolOptions{BlockSize: block, Blocks: blocks})
			if err != nil {
				t.Fatalf("NewBlockPool: %v", err)
			}
			pool.EnablePrefixCache()

			first := pool.New()
			if _, err := model.PrefillWithPrefix(first, p1, 0); err != nil {
				t.Fatalf("first PrefillWithPrefix(%v): %v", p1, err)
			}
			if err := first.Reset(); err != nil {
				t.Fatalf("Reset: %v", err)
			}

			second := pool.New()
			if _, err := model.PrefillWithPrefix(second, p2, 0); err != nil {
				t.Fatalf("PrefillWithPrefix(%v) after %v: %v", p2, p1, err)
			}
			lcp := longestCommonPrefix(p1, p2)
			want := lcp / block * block
			if got := second.ReusedPositions(); got != want {
				t.Fatalf("prompts %v then %v: reused %d, want %d", p1, p2, got, want)
			}
			if got := second.Len(); got != len(p2) {
				t.Fatalf("prompts %v then %v: Len = %d, want %d", p1, p2, got, len(p2))
			}
			wantHeld := (len(p2) + block - 1) / block
			if got := second.BlocksHeld(); got != wantHeld {
				t.Fatalf("prompts %v then %v: BlocksHeld = %d, want %d", p1, p2, got, wantHeld)
			}
		}
	}
}

func longestCommonPrefix(a, b []int32) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

// TestPoolExhaustionIsReportedAndLeavesNothingHeld is invariant L3.
//
// A sequence that cannot get a block must say so with ErrPoolExhausted, and Reset must
// return the blocks it did get: exhaustion is a capacity answer, not a leak.
func TestPoolExhaustionIsReportedAndLeavesNothingHeld(t *testing.T) {
	path := writeModel(t, gguftest.Default())
	model, err := llama.New(path)
	if err != nil {
		t.Fatalf("llama.New: %v", err)
	}
	const block, blocks = 2, 2
	pool, err := llama.NewBlockPool(model.Config(), llama.BlockPoolOptions{BlockSize: block, Blocks: blocks})
	if err != nil {
		t.Fatalf("NewBlockPool: %v", err)
	}
	cache := pool.New()
	if _, err := model.Prefill(cache, promptIDs(blocks*block+1), 0); !errors.Is(err, llama.ErrPoolExhausted) {
		t.Fatalf("Prefill past the pool: err = %v, want ErrPoolExhausted", err)
	}
	if got := cache.BlocksHeld(); got > blocks {
		t.Fatalf("cache holds %d blocks from a %d-block pool", got, blocks)
	}
	if err := cache.Reset(); err != nil {
		t.Fatalf("Reset: %v", err)
	}
	if got := pool.Free(); got != blocks {
		t.Fatalf("Free after Reset = %d, want %d", got, blocks)
	}
}
