package llama

import (
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/pplmx/orbix/internal/gguftest"
)

// A paged cache must be a storage change, not a numerical one: the same tokens
// through the same model must produce the same logits whether the keys and values
// live in one arena per sequence or in blocks from a shared pool. These tests
// compare against the contiguous cache with exact equality.

// pagedPool builds a pool big enough for one full-context sequence, so a
// comparison is never limited by block count.
func pagedPool(t *testing.T, cfg Config, blockSize int) *BlockPool {
	t.Helper()
	blocks := (cfg.ContextLen + blockSize - 1) / blockSize
	p, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: blockSize, Blocks: blocks})
	if err != nil {
		t.Fatalf("NewBlockPool: %v", err)
	}
	return p
}

func TestPagedCacheMatchesContiguousTiny(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	tokens := []int32{0, 1, 2, 3, 4}

	for _, blockSize := range []int{1, 2, 4} {
		contiguous, err := NewKVCache(cfg, c.ctx)
		if err != nil {
			t.Fatal(err)
		}
		paged := pagedPool(t, cfg, blockSize).New()

		for pos, tok := range tokens {
			want, err := m.Forward(contiguous, int(tok), pos)
			if err != nil {
				t.Fatalf("blockSize=%d: Forward: %v", blockSize, err)
			}
			got, err := m.Forward(paged, int(tok), pos)
			if err != nil {
				t.Fatalf("blockSize=%d: paged Forward: %v", blockSize, err)
			}
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("blockSize=%d pos=%d: logit[%d] = %v, want %v", blockSize, pos, i, got[i], want[i])
				}
			}
		}
	}
}

func TestPagedCacheMatchesContiguousRealModel(t *testing.T) {
	path := gguftest.Path(t)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	tokens := fixtureTokens(cfg, 7)

	for _, blockSize := range []int{3, 7, 16} {
		contiguous, _ := NewKVCache(cfg, cfg.ContextLen)
		paged := pagedPool(t, cfg, blockSize).New()
		for pos, tok := range tokens {
			want, err := m.Forward(contiguous, int(tok), pos)
			if err != nil {
				t.Fatalf("Forward: %v", err)
			}
			got, err := m.Forward(paged, int(tok), pos)
			if err != nil {
				t.Fatalf("blockSize=%d: paged Forward: %v", blockSize, err)
			}
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("blockSize=%d pos=%d: logit[%d] = %v, want %v", blockSize, pos, i, got[i], want[i])
				}
			}
		}
	}
}

func TestPagedPrefillMatchesContiguous(t *testing.T) {
	path := gguftest.Path(t)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	prompt := fixtureTokens(cfg, 6)

	contiguous, _ := NewKVCache(cfg, cfg.ContextLen)
	want, err := m.Prefill(contiguous, prompt, 0)
	if err != nil {
		t.Fatalf("Prefill: %v", err)
	}
	wantCopy := append([]float32(nil), want...)

	// A block size that does not divide the prompt length, so the last block is
	// partially filled.
	paged := pagedPool(t, cfg, 4).New()
	got, err := m.Prefill(paged, prompt, 0)
	if err != nil {
		t.Fatalf("paged Prefill: %v", err)
	}
	for i := range wantCopy {
		if got[i] != wantCopy[i] {
			t.Fatalf("logit[%d] = %v, want %v", i, got[i], wantCopy[i])
		}
	}
	if got, want := paged.Len(), len(prompt); got != want {
		t.Errorf("paged cache len = %d, want %d", got, want)
	}
}

func TestPagedCacheFreesOnReset(t *testing.T) {
	cfg := testConfig()
	pool := pagedPool(t, cfg, 4)
	c := pool.New()

	free := pool.Free()
	if _, err := m0(cfg, c, 5); err != nil {
		t.Fatalf("append: %v", err)
	}
	// 5 positions with block size 4 need 2 blocks, and a block id covers every
	// layer at once, so the pool drops by exactly 2.
	if got := pool.Free(); got != free-2 {
		t.Errorf("free after 5 positions = %d, want %d", got, free-2)
	}
	// Two, the same number the free list just lost. Asserting only "not zero" would pass for a
	// cache that held one block or three, and the count is what the prefix index publishes
	// from -- a cache holding the wrong number of blocks remembers the wrong span.
	if got := c.BlocksHeld(); got != 2 {
		t.Errorf("cache holds %d blocks after 5 positions with block size 4, want 2", got)
	}
	if err := c.Reset(); err != nil {
		t.Fatalf("Reset: %v", err)
	}
	if got := pool.Free(); got != free {
		t.Errorf("after Reset free = %d, want %d", got, free)
	}
	if got := c.Len(); got != 0 {
		t.Errorf("after Reset Len = %d, want 0", got)
	}
}

// m0 appends n throwaway positions through a paged cache, filling every layer as
// a forward pass does.
func m0(cfg Config, c *PagedKVCache, n int) (int, error) {
	dim := cfg.kvDim()
	k := make([]float32, dim)
	v := make([]float32, dim)
	for pos := range n {
		for l := range cfg.Layers {
			if _, _, err := c.appendKV(l, k, v, pos); err != nil {
				return 0, err
			}
		}
		c.setLen(pos + 1)
	}
	return n, nil
}

func TestBlockPoolExhaustion(t *testing.T) {
	// A pool with no blocks left must refuse the allocation instead of overwriting the
	// positions another sequence holds.
	//
	// A block holds every layer's slice for a range of positions, so one sequence fills the
	// pool one *block* at a time: BlockSize 2 and Blocks 2 means a sequence owns the whole pool
	// on its third position. This test used to advance two of them and then report, through
	// t.Log, that the next sequence had been admitted -- because a block was in fact still
	// free. Measured 2026-12-02: the same run passed a build whose acquire returned `nil, nil`
	// at exhaustion, which is what a test looking for a refusal has to fail on.
	cfg := testConfig()
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 2, Blocks: 2})
	if err != nil {
		t.Fatal(err)
	}
	dim := cfg.kvDim()
	k := make([]float32, dim)
	v := make([]float32, dim)

	first := pool.New()
	// Three positions into a two-block pool of size 2: the third needs a second block, and the
	// two together are everything the pool has.
	for pos := range 3 {
		if _, _, err := first.appendKV(0, k, v, pos); err != nil {
			t.Fatalf("first sequence pos %d: %v", pos, err)
		}
	}

	second := pool.New()
	_, _, err = second.appendKV(0, k, v, 0)
	if err == nil {
		t.Fatal("a second sequence was admitted into a pool with no blocks left; the first " +
			"sequence's positions are now exposed to being overwritten")
	}
	// The caller tells an exhausted pool from a malformed request by this sentinel, so the test
	// has to name it rather than accept any error.
	if !errors.Is(err, ErrPoolExhausted) {
		t.Errorf("the refusal is %v, want ErrPoolExhausted", err)
	}
}

func TestBlockPoolRejectsBadOptions(t *testing.T) {
	cfg := testConfig()
	cases := []struct {
		what string
		cfg  Config
		opts BlockPoolOptions
		want string
	}{
		// Two different mistakes: one is a pool with no blocks, the other a pool over a
		// config that describes no layers. Both are refused by the same constructor, so the
		// message is the only thing that says which -- and "invalid options" would cover both.
		{"zero blocks", cfg, BlockPoolOptions{Blocks: 0}, "block count"},
		{"an empty config", Config{}, BlockPoolOptions{Blocks: 4}, "valid config"},
	}
	for _, c := range cases {
		_, err := NewBlockPool(c.cfg, c.opts)
		if err == nil {
			t.Errorf("NewBlockPool accepted %s", c.what)
			continue
		}
		if !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %q does not mention %q", c.what, err, c.want)
		}
	}
}

func TestPagedCacheRejectsBadArguments(t *testing.T) {
	cfg := testConfig()
	pool := pagedPool(t, cfg, 4)
	c := pool.New()
	dim := cfg.kvDim()
	// Four different arguments, four different messages, and three of them contain the
	// words "outside the cache" -- so "it errored" cannot tell which check fired. Each case
	// names the word that identifies its own check.
	cases := []struct {
		what string
		want string
		call func() error
	}{
		{"an out-of-range layer", "layer", func() error {
			_, _, err := c.appendKV(cfg.Layers, make([]float32, dim), make([]float32, dim), 0)
			return err
		}},
		{"a wrong-width vector", "kv width", func() error {
			_, _, err := c.appendKV(0, make([]float32, 1), make([]float32, 1), 0)
			return err
		}},
		// One side wrong at a time. The pair above has both wrong, so it passes whether the check
		// joins its two comparisons with || or && -- and with &&, a single short vector falls
		// through to copy(), which copies the shorter one and leaves the rest of the row stale
		// instead of refusing.
		{"a short key", "kv width", func() error {
			_, _, err := c.appendKV(0, make([]float32, dim-1), make([]float32, dim), 0)
			return err
		}},
		{"a short value", "kv width", func() error {
			_, _, err := c.appendKV(0, make([]float32, dim), make([]float32, dim-1), 0)
			return err
		}},
		{"a position past the context", "position", func() error {
			_, _, err := c.appendKV(0, make([]float32, dim), make([]float32, dim), cfg.ContextLen)
			return err
		}},
		{"an out-of-range kv head", "kv head", func() error {
			_, _, err := c.spans(0, cfg.KVHeads, 1)
			return err
		}},
	}
	for _, tc := range cases {
		err := tc.call()
		if err == nil {
			t.Errorf("accepted %s", tc.what)
			continue
		}
		if !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: error %q does not mention %q", tc.what, err, tc.want)
		}
	}
}

func TestBlockPoolSizes(t *testing.T) {
	cfg := testConfig()
	const block, blocks = 8, 4
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: block, Blocks: blocks})
	if err != nil {
		t.Fatal(err)
	}
	if got := pool.BlockSize(); got != block {
		t.Errorf("BlockSize = %d, want %d", got, block)
	}
	if got := pool.Blocks(); got != blocks {
		t.Errorf("Blocks = %d, want %d", got, blocks)
	}
	if got := pool.Positions(); got != block*blocks {
		t.Errorf("Positions = %d, want %d", got, block*blocks)
	}
	want := int64(2 * cfg.Layers * block * blocks * cfg.kvDim() * 4)
	if got := pool.Bytes(); got != want {
		t.Errorf("Bytes = %d, want %d", got, want)
	}
	// The default block size applies when a caller does not pick one.
	def, err := NewBlockPool(cfg, BlockPoolOptions{Blocks: 2})
	if err != nil {
		t.Fatal(err)
	}
	if got := def.BlockSize(); got != defaultBlockSize {
		t.Errorf("default BlockSize = %d, want %d", got, defaultBlockSize)
	}

	// DefaultBlockSize is the exported form of that number, and the two have to stay equal: a
	// caller sizing a pool from it and the pool deciding how big a block is must start from one
	// value. The assertion above compares the pool against the unexported constant, which cannot
	// see the exported function drifting away from it -- and it did: the function had no caller in
	// this package at all, so `go test -cover ./internal/llama` reported it at 0% while only
	// cmd/orbix exercised it, which is the cross-package coverage illusion AGENTS.md names.
	//
	// Written as a literal rather than as `DefaultBlockSize() == defaultBlockSize`, because that
	// form is the same trap one level down: changing the constant would move both sides.
	if got := DefaultBlockSize(); got != 16 {
		t.Errorf("DefaultBlockSize() = %d, want 16; a caller that sizes a pool from this value "+
			"and the pool that fills in its own default would disagree", got)
	}
	if got := def.BlockSize(); got != DefaultBlockSize() {
		t.Errorf("a pool built with no block size uses %d, but DefaultBlockSize() says %d",
			got, DefaultBlockSize())
	}
}

// The prefix index holds blocks speculatively -- some future request might match them --
// while a running sequence holds the blocks it adopted. The pool distinguishes the two by
// reference count, and the property that matters is that eviction, which is free to drop
// the speculative claim, can never drop the one a cache still holds. Getting this wrong
// would not fail a request: it would hand a block to a new sequence while an old one was
// still reading it, which is silent corruption rather than an error.

// TestEvictionKeepsAdoptedBlocks checks a block survives the index giving it up.
func TestEvictionKeepsAdoptedBlocks(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	pool, err := NewBlockPool(cfg, BlockPoolOptions{Blocks: 6, BlockSize: 4})
	if err != nil {
		t.Fatalf("NewBlockPool: %v", err)
	}
	pool.EnablePrefixCache()

	prompt := append([]int32{1}, fixtureTokens(cfg, 8)...)
	c := pool.New()
	if _, err := m.PrefillWithPrefix(c, prompt, 0); err != nil {
		t.Fatalf("PrefillWithPrefix: %v", err)
	}
	// Reset keeps the blocks alive: the index still names them.
	if err := c.Reset(); err != nil {
		t.Fatalf("Reset: %v", err)
	}

	a := pool.New()
	n, adopted := pool.index.Match(prompt)
	if n == 0 || len(adopted) == 0 {
		t.Fatal("the remembered prefix did not match")
	}
	if err := a.adopt(adopted); err != nil {
		t.Fatalf("adopt: %v", err)
	}

	// Give up every speculative claim.
	for pool.index.evictOne() {
	}
	for _, id := range adopted {
		if pool.RefCount(id) < 1 {
			t.Errorf("block %d has no reference although a cache still holds it", id)
		}
	}
	if err := a.Reset(); err != nil {
		t.Fatalf("Reset: %v", err)
	}
	if got := pool.Free(); got != pool.Blocks() {
		t.Errorf("free = %d of %d after everything was released", got, pool.Blocks())
	}
}

// TestPoolAccountingStaysBalanced runs the index and the pool together past their capacity
// and checks the counts still add up, which catches a missed retain or release that a
// single request would not.
func TestPoolAccountingStaysBalanced(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	pool, err := NewBlockPool(cfg, BlockPoolOptions{Blocks: 12, BlockSize: 4})
	if err != nil {
		t.Fatalf("NewBlockPool: %v", err)
	}
	pool.EnablePrefixCache()

	held := func() int {
		n := 0
		for id := range pool.Blocks() {
			if pool.RefCount(int32(id)) > 0 {
				n++
			}
		}
		return n
	}
	for i := range 20 {
		cache := pool.New()
		prompt := append([]int32{1}, fixtureTokens(cfg, 8+i)...)
		if _, err := m.PrefillWithPrefix(cache, prompt, 0); err != nil {
			t.Fatalf("cycle %d: %v", i, err)
		}
		if got, want := pool.Free()+held(), pool.Blocks(); got != want {
			t.Fatalf("cycle %d: %d free + %d held != %d blocks", i, pool.Free(), held(), pool.Blocks())
		}
		if err := cache.Reset(); err != nil {
			t.Fatalf("cycle %d Reset: %v", i, err)
		}
		if got, want := pool.Free()+held(), pool.Blocks(); got != want {
			t.Fatalf("cycle %d after Reset: %d free + %d held != %d blocks",
				i, pool.Free(), held(), pool.Blocks())
		}
	}
}

// TestNewBlockPoolRejectsUntenableSizes covers the sizes a pool cannot be built for.
//
// The block count comes from --blocks, the block size and the per-position width from the caller
// and the file, and every allocation is a product of them. Two failures this rules out, both of
// which kill the process rather than returning an error:
//
//   - The product wraps int64. Measured with 2^40 blocks of 2^20 positions: the old code died with
//     "fatal error: runtime: out of memory" before any error could be returned.
//   - The product is addressable but larger than the machine. The allocation is granted as virtual
//     memory the caller then cannot touch, which on a smaller host means swapping until it is
//     killed.
//
// The budget is injected so the arithmetic is what is tested, not the size of the machine running
// the suite.
func TestNewBlockPoolRejectsUntenableSizes(t *testing.T) {
	old := availableMemoryHook
	t.Cleanup(func() { availableMemoryHook = old })
	availableMemoryHook = func() int64 { return 1 << 30 } // 1 GiB
	cfg := testConfig()

	// Overflow: the answer has to be an error, not a crash.
	overflow := func() (err error) {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("NewBlockPool panicked instead of returning an error: %v", r)
			}
		}()
		_, err = NewBlockPool(cfg, BlockPoolOptions{Blocks: 1 << 40, BlockSize: 1 << 20})
		return err
	}
	if err := overflow(); err == nil {
		t.Fatal("an unaddressable pool was accepted")
	} else {
		// The whole sentence: blocks, positions and values-per-position are three different
		// numbers here, so printing one in another's slot changes the text. Measured
		// 2026-12-02, substituting `block` for kvDim left this test green while it asserted
		// only the phrase "too large to address".
		want := fmt.Sprintf("a pool of %d blocks of %d positions at %d values per position",
			1<<40, 1<<20, cfg.kvDim())
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error = %q, want it to contain %q", err.Error(), want)
		}
	}

	// Over budget: this config needs 8 bytes of KV per block and 16 of bookkeeping, so 2^26
	// blocks is 1.5 GiB against a 1 GiB budget.
	small := cfg
	small.Layers, small.KVHeads, small.HeadDim = 1, 1, 1
	_, err := NewBlockPool(small, BlockPoolOptions{Blocks: 1 << 26, BlockSize: 1})
	if err == nil {
		t.Fatal("a pool larger than the budget was accepted")
	}
	for _, want := range []string{"1.5 GiB", "1.0 GiB"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %q", err, want)
		}
	}

	// A pool that fits is still built.
	availableMemoryHook = availableMemory
	if _, err := NewBlockPool(cfg, BlockPoolOptions{Blocks: 8, BlockSize: 4}); err != nil {
		t.Fatalf("an ordinary pool was refused: %v", err)
	}

	// A budget of zero means the kernel did not say, and the check is skipped rather than
	// treating "unknown" as "nothing available". The case above does not reach that branch:
	// availableMemory returns a real figure on any machine with a working kernel, so
	// budget > 0 holds and the guard runs. Injecting 0 is the only way to see the skip, and
	// it is asserted with a pool that the 1 GiB budget above would have refused -- otherwise
	// a guard that had become a no-op would still pass.
	availableMemoryHook = func() int64 { return 0 }
	if _, err := NewBlockPool(small, BlockPoolOptions{Blocks: 1 << 26, BlockSize: 1}); err != nil {
		t.Errorf("an unknown budget rejected a pool it should not have judged: %v", err)
	}
}

// TestNewBlockPoolChargesBookkeeping covers the cheap block whose arrays outweigh the KV data.
//
// A pool's free list and reference counts are one int32 each per block, which is nothing when a
// block holds a thousand positions and everything when it holds one. Charging only the KV data let
// a 2^34-block pool through and it spent 34 seconds filling the two arrays -- the same failure one
// allocation later, and the reason the budget counts them.
func TestNewBlockPoolChargesBookkeeping(t *testing.T) {
	old := availableMemoryHook
	t.Cleanup(func() { availableMemoryHook = old })
	availableMemoryHook = func() int64 { return 1 << 30 }

	cfg := testConfig()
	cfg.Layers, cfg.KVHeads, cfg.HeadDim = 1, 1, 1 // 8 bytes of KV per block-position

	// 16 bytes of bookkeeping per block against 8 of KV: at 2^26 blocks the arrays are twice the
	// data, and the pair is over budget while the KV alone would fit.
	_, err := NewBlockPool(cfg, BlockPoolOptions{Blocks: 1 << 26, BlockSize: 1})
	if err == nil {
		t.Fatal("a pool whose bookkeeping exceeds the budget was accepted")
	}
	if !strings.Contains(err.Error(), "1.5 GiB") {
		t.Errorf("error %q does not charge the bookkeeping (512 MiB KV + 1 GiB arrays)", err)
	}
}

// TestContiguousSpansRejectsOutOfRange covers the argument checks on the cache's span accessor.
//
// Every forward pass reaches this method once per layer per head, and none of the arguments is
// validated by the caller. Three of the four checks had no test at all: only the kv head bound was
// covered, by a paged test that happens to hit it. A panic here would surface as a crash inside the
// forward pass with no indication of which argument was wrong.
//
// The zero-row case was worse than untested -- it was broken. n=0 passed the "negative or too
// large" check and then computed an end offset from n-1, which is -1, and panicked on a slice bound.
// No caller in the package asks for zero rows, so the forward pass never hit it, but the method is
// reachable from anywhere the package is used.
func TestContiguousSpansRejectsOutOfRange(t *testing.T) {
	cfg := testConfig()
	c, err := NewKVCache(cfg, 16)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}

	// wantMsg rather than a bool: six of these eight rows expect an error, and a bool cannot
	// say which of the three checks produced it. Every rejection below names the argument that
	// was wrong, so a row that started failing on the wrong guard would read as a pass --
	// measured 2026-12-02, a table of `wantErr bool` let the layer bound be softened while the
	// only thing that went red was a panic in a later check.
	cases := []struct {
		name         string
		layer, kv, n int
		wantMsg      string
	}{
		{"negative layer", -1, 0, 1, "layer -1 outside the cache (2)"},
		{"layer past the end", cfg.Layers, 0, 1, "layer 2 outside the cache (2)"},
		{"negative kv head", 0, -1, 1, "kv head -1 outside the cache (2)"},
		{"kv head past the end", 0, cfg.KVHeads, 1, "kv head 2 outside the cache (2)"},
		{"negative positions", 0, 0, -1, "-1 positions requested, cache holds 16"},
		{"more positions than the cache holds", 0, 0, 17, "17 positions requested, cache holds 16"},
		// Zero rows is a valid request: there is nothing to read.
		{"zero positions", 0, 0, 0, ""},
		{"the largest valid request", 0, 0, 16, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if r := recover(); r != nil {
					t.Fatalf("spans(%d, %d, %d) panicked: %v", tc.layer, tc.kv, tc.n, r)
				}
			}()
			keys, values, err := c.spans(tc.layer, tc.kv, tc.n)
			if tc.wantMsg == "" {
				if err != nil {
					t.Fatalf("spans(%d, %d, %d) = %v, want no error", tc.layer, tc.kv, tc.n, err)
				}
			} else {
				if err == nil {
					t.Fatalf("spans(%d, %d, %d) was accepted, want %q",
						tc.layer, tc.kv, tc.n, tc.wantMsg)
				}
				if !strings.Contains(err.Error(), tc.wantMsg) {
					t.Fatalf("spans(%d, %d, %d) = %q, want it to contain %q: a row that fails on "+
						"the wrong guard would otherwise read as a pass",
						tc.layer, tc.kv, tc.n, err.Error(), tc.wantMsg)
				}
				return
			}
			// A successful call describes n rows, however many spans carry them.
			var rows int
			for _, s := range keys {
				rows += s.rows
			}
			if rows != tc.n {
				t.Errorf("%d rows across %d spans, want %d", rows, len(keys), tc.n)
			}
			var vrows int
			for _, s := range values {
				vrows += s.rows
			}
			if vrows != tc.n {
				t.Errorf("%d value rows, want %d", vrows, tc.n)
			}
		})
	}
}

// TestPoolFreeIsSafeConcurrently covers the pairing the race detector found on a running
// server: the pump goroutine takes and returns blocks while /metrics reads Free() from an HTTP
// handler. BlockPool has no internal synchronisation of its own, so that read raced with
// acquire's slice truncation.
//
// Exercise the same pair directly. Under -race this fails without the mutex on Free and on the
// acquire/release path; under a plain build it is a smoke test that the counts still add up.
func TestPoolFreeIsSafeConcurrently(t *testing.T) {
	cfg := Config{Layers: 1, KVHeads: 1, HeadDim: 4, ContextLen: 8}
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 2, Blocks: 8})
	if err != nil {
		t.Fatalf("NewBlockPool: %v", err)
	}
	const total = 8

	// One goroutine mimics the pump: take a block, give it back, repeatedly.
	var wg sync.WaitGroup
	wg.Go(func() {
		for range 500 {
			id, err := pool.acquire()
			if err != nil {
				return
			}
			_ = pool.release(id)
		}
	})

	// The other mimics /metrics: read the free count while the first is mutating it.
	seen := make([]int, 0, 500)
	wg.Go(func() {
		for range 500 {
			seen = append(seen, pool.Free())
		}
	})
	wg.Wait()

	// Every observation has to be a value the pool could actually be in: never negative, never
	// more than it owns. A torn or stale read would show up here as well as in the race report.
	for i, n := range seen {
		if n < 0 || n > total {
			t.Fatalf("Free() observation %d = %d, want 0..%d", i, n, total)
		}
	}
	// The pump gave every block back, so the pool must end full.
	if got := pool.Free(); got != total {
		t.Errorf("Free() = %d after the load, want %d", got, total)
	}
}

// TestAdoptRollsBackOnFailure covers adopt's undo loop.
//
// adopt retains each block in turn, and a retain can fail part way through -- the block list comes
// from the prefix index, so a stale id (a block released between the match and the adopt) reaches
// it, and retain reports an unreferenced block. Without the undo, the cache would hold references
// for the blocks it did retain while recording no positions for them: those blocks stay
// permanently unavailable, and a long-running server loses its pool one failed adopt at a time.
//
// The list is built with a valid block first and an impossible one second, which is the shape that
// makes the first retain succeed and the second fail.
func TestAdoptRollsBackOnFailure(t *testing.T) {
	cfg := testConfig()
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 2, Blocks: 4})
	if err != nil {
		t.Fatal(err)
	}
	c := pool.New()
	// Give the cache two blocks so its own blocks are real, then take a block the pool knows
	// about from a second cache.
	for pos := range 4 {
		if err := c.ensureBlocks(pos); err != nil {
			t.Fatalf("ensureBlocks: %v", err)
		}
	}
	valid := c.blocks[0]
	if got := pool.RefCount(valid); got == 0 {
		t.Fatalf("block %d is unreferenced before the test", valid)
	}

	before := pool.RefCount(valid)
	target := pool.New()
	// -1 is outside the pool, so retain rejects it after the first block was retained.
	err = target.adopt([]int32{valid, -1})
	if err == nil {
		t.Fatal("adopt accepted a block outside the pool")
	}
	if got := pool.RefCount(valid); got != before {
		t.Errorf("RefCount(%d) = %d after a failed adopt, want the original %d: "+
			"the undo loop did not release it", valid, got, before)
	}
	if got := target.BlocksHeld(); got != 0 {
		t.Errorf("the failed adopt left %d blocks in the cache, want 0", got)
	}
	if got := target.Len(); got != 0 {
		t.Errorf("the failed adopt left %d positions, want 0", got)
	}

	// And a reject on the very first block must not touch anything either.
	before = pool.RefCount(valid)
	if err := pool.New().adopt([]int32{-1}); err == nil {
		t.Error("adopt accepted an out-of-pool block as the first entry")
	}
	if got := pool.RefCount(valid); got != before {
		t.Errorf("RefCount(%d) changed on a first-block rejection: %d, want %d", valid, got, before)
	}
}

// TestAdoptRefusesARepeatedBlock covers the alias guard.
//
// Two entries naming one block make two of the sequence's positions the same storage, and
// an append into the second rewrites the first in place -- inside a block other holders are
// reading. PrefixIndex.Match is what normally prevents such a list from being produced, but
// adopt is where the read-only-shared-block invariant is enforced, so it refuses rather than
// trusting its caller.
//
// The refcount assertion is the half a merely-refusing check would miss: the repeat is
// detected before retain runs, so a reject must leave the count exactly as it was.
func TestAdoptRefusesARepeatedBlock(t *testing.T) {
	cfg := testConfig()
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 2, Blocks: 4})
	if err != nil {
		t.Fatal(err)
	}
	donor := pool.New()
	for pos := range 2 {
		if err := donor.ensureBlocks(pos); err != nil {
			t.Fatalf("ensureBlocks: %v", err)
		}
	}
	block := donor.blocks[0]
	before := pool.RefCount(block)

	target := pool.New()
	if err := target.adopt([]int32{block, block}); err == nil {
		t.Fatal("adopt accepted the same block twice")
	} else if !strings.Contains(err.Error(), "twice") {
		t.Errorf("error %q does not say the block was repeated", err)
	}
	if got := pool.RefCount(block); got != before {
		t.Errorf("RefCount(%d) = %d after the rejection, want %d: the repeat was caught before retain",
			block, got, before)
	}
	if got := target.BlocksHeld(); got != 0 {
		t.Errorf("the rejected adopt left %d blocks in the cache, want 0", got)
	}
	if got := target.Len(); got != 0 {
		t.Errorf("the rejected adopt left %d positions, want 0", got)
	}
}

// TestPagedSpansRejectsPositionsBeyondTheAllocatedBlocks covers the ceiling-division guard.
//
// spans computes need = ceil(n/block) and refuses when that exceeds the blocks the cache
// holds, so a query cannot read rows that were never allocated. The check is written with
// ceiling division precisely because the last block of a query is usually partial; replace it
// with n/block and every whole-block count still behaves, which is why the existing
// "more positions than the cache holds" case in the table test above does not catch it --
// that test uses a CONTIGUOUS cache, whose spans has no block arithmetic at all.
//
// Verified by substituting n/block in the guard: the whole llama and engine suites passed.
// The case that exposes it is a query one position past the last allocated block: with a
// 4-position block and 2 blocks held, n=9 needs ceil(9/4)=3 but integer division gives 2,
// which reads as "fits" and then indexes c.blocks[2], which does not exist.
func TestPagedSpansRejectsPositionsBeyondTheAllocatedBlocks(t *testing.T) {
	cfg := testConfig()
	const blockSize = 4
	pool := pagedPool(t, cfg, blockSize)
	c := pool.New()

	dim := cfg.kvDim()
	k := make([]float32, dim)
	v := make([]float32, dim)
	// Allocate exactly two blocks by writing eight positions.
	for pos := range 2 * blockSize {
		for l := range cfg.Layers {
			if _, _, err := c.appendKV(l, k, v, pos); err != nil {
				t.Fatalf("appendKV(%d): %v", pos, err)
			}
		}
		c.setLen(pos + 1)
	}
	if got := c.BlocksHeld(); got != 2 {
		t.Fatalf("cache holds %d blocks, want 2", got)
	}

	// Exactly the allocated positions is fine.
	if _, _, err := c.spans(0, 0, 2*blockSize); err != nil {
		t.Errorf("spans over the allocated positions failed: %v", err)
	}
	// One position more needs a third block and must be refused rather than index past
	// the end. 9/4 is 2, so the guard only rejects this if it divides with a ceiling.
	if _, _, err := c.spans(0, 0, 2*blockSize+1); err == nil {
		t.Error("spans accepted one position past the allocated blocks")
	}
	// And a whole extra block's worth, which both spellings reject, so the test would
	// still fail above even if only the partial case regressed.
	if _, _, err := c.spans(0, 0, 3*blockSize); err == nil {
		t.Error("spans accepted a third block's worth of positions")
	}
}

// TestAdoptedBlocksStayReadOnly checks the invariant adopt's own comment states: a shared
// block is a run of positions whose keys and values no holder may modify, and a sequence
// that adopts one may only append past it.
//
// It is checked directly rather than through a whole-model run, because a token comparison
// cannot see the failure. An earlier attempt mutated the engine's prefill to adopt fewer
// blocks than it matched and the output stayed correct -- the engine simply recomputed the
// positions, which is the right answer obtained a slower way. The corruption that matters
// is a write landing inside a block somebody else is still reading, and that has to be
// observed on the block's contents.
//
// Verified by making appendKV ignore which block a position belongs to and write into the
// first one: the test reports every position of the adopted prefix changing from its own
// values to the appended ones. Reading only a single position is not enough -- with
// four-position blocks, an append at position 8 lands at slot 0, so a check on position 5
// alone misses it.
func TestAdoptedBlocksStayReadOnly(t *testing.T) {
	cfg := testConfig()
	const blockSize = 4
	pool := pagedPool(t, cfg, blockSize)
	dim := cfg.kvDim()

	// A producer fills two whole blocks, each position's keys tagged with its index so a
	// later overwrite is unmistakable.
	producer := pool.New()
	const positions = 2 * blockSize
	for pos := range positions {
		for l := range cfg.Layers {
			k := make([]float32, dim)
			v := make([]float32, dim)
			for i := range k {
				k[i] = float32(pos*100 + i)
				v[i] = float32(pos*100 + i)
			}
			if _, _, err := producer.appendKV(l, k, v, pos); err != nil {
				t.Fatalf("appendKV(%d): %v", pos, err)
			}
		}
		producer.setLen(pos + 1)
	}
	if got := len(producer.blocks); got != 2 {
		t.Fatalf("the producer holds %d blocks, want 2", got)
	}

	// readRow returns the first head's keys at pos, copied out: spans hands back a view.
	readRow := func(c *PagedKVCache, pos int) []float32 {
		t.Helper()
		spans, _, err := c.spans(0, 0, pos+1)
		if err != nil {
			t.Fatalf("spans(%d): %v", pos, err)
		}
		seen := 0
		for _, sp := range spans {
			for r := range sp.rows {
				if seen == pos {
					return slices.Clone(sp.row(r))
				}
				seen++
			}
		}
		t.Fatalf("position %d is not covered by the cache's spans", pos)
		return nil
	}

	before := make([][]float32, positions)
	for pos := range positions {
		before[pos] = readRow(producer, pos)
	}

	adopter := pool.New()
	if err := adopter.adopt(producer.blocks); err != nil {
		t.Fatalf("adopt: %v", err)
	}
	// Append past the adopted prefix. This has to allocate a third block; a cache that
	// wrote into one of the adopted ones would corrupt the producer.
	for pos := positions; pos < positions+blockSize; pos++ {
		for l := range cfg.Layers {
			k := make([]float32, dim)
			v := make([]float32, dim)
			for i := range k {
				k[i] = -7
				v[i] = -7
			}
			if _, _, err := adopter.appendKV(l, k, v, pos); err != nil {
				t.Fatalf("adopter appendKV(%d): %v", pos, err)
			}
		}
		adopter.setLen(pos + 1)
	}
	if got := len(adopter.blocks); got != 3 {
		t.Errorf("the adopter holds %d blocks after appending past %d positions, want 3",
			got, positions)
	}

	for pos := range positions {
		if after := readRow(producer, pos); !slices.Equal(before[pos], after) {
			t.Errorf("appending past the adopted prefix rewrote position %d: %v -> %v",
				pos, before[pos], after)
		}
	}
}

// TestBlockPoolRefCountErrors covers the four guards on retain, release and RefCount.
//
// They are refcount invariants, and the operations are exported enough to break them from a test
// without fabricating internal state: releasing a block nobody retained, retaining a free one, and
// naming an id outside the pool are all mistakes a caller can make. Each returns an error rather than
// corrupting the free list, which is the property being pinned.
func TestBlockPoolRefCountErrors(t *testing.T) {
	c := defaultTiny()
	// A real model for its Config: NewBlockPool sizes itself from the KV geometry, and defaultTiny
	// alone does not carry a validated one.
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	pool, err := NewBlockPool(m.Config(), BlockPoolOptions{BlockSize: 2, Blocks: 4})
	if err != nil {
		t.Fatalf("NewBlockPool: %v", err)
	}

	t.Run("releasing a block nobody retained", func(t *testing.T) {
		err := pool.release(0)
		if err == nil {
			t.Fatal("release accepted a block with no holders")
		}
		if !strings.Contains(err.Error(), "release of unreferenced block 0") {
			t.Errorf("error %q does not name the block", err)
		}
	})

	t.Run("retaining a free block", func(t *testing.T) {
		if err := pool.retain(0); err == nil {
			t.Fatal("retain accepted a block with no holders")
		} else if !strings.Contains(err.Error(), "retain of unreferenced block 0") {
			t.Errorf("error %q does not name the block", err)
		}
	})

	t.Run("an id outside the pool", func(t *testing.T) {
		// Both refcount paths check the bound, and both print the id and the pool size.
		for _, c := range []struct {
			name string
			err  error
		}{
			{"release", pool.release(99)},
			{"retain", pool.retain(99)},
		} {
			if c.err == nil {
				t.Errorf("%s accepted block 99 of a 4-block pool", c.name)
				continue
			}
			if !strings.Contains(c.err.Error(), "outside the pool") {
				t.Errorf("%s error %q does not say the block is out of range", c.name, c.err)
			}
			for _, want := range []string{"99", "4"} {
				if !strings.Contains(c.err.Error(), want) {
					t.Errorf("%s error %q does not state %s", c.name, c.err, want)
				}
			}
		}
	})

	t.Run("an id outside the pool reports zero holders", func(t *testing.T) {
		// RefCount is a diagnostic rather than a checked path, so it answers 0 instead of erroring.
		if got := pool.RefCount(99); got != 0 {
			t.Errorf("RefCount(99) = %d, want 0", got)
		}
		if got := pool.RefCount(-1); got != 0 {
			t.Errorf("RefCount(-1) = %d, want 0", got)
		}
	})
}

// TestSpansRefusesOutOfRangeArguments covers the three range checks around the span walk.
//
// spans is unexported and only reached through attention today, so nothing exercised its bounds: a
// caller passing a layer the cache does not have, a kv head it does not have, or a position count
// beyond the context was never tested, and removing any of the three checks failed nothing.
//
// The messages carry the offending value and the limit, which is what a reader needs to see which side
// of the off-by-one they are on.
func TestSpansRefusesOutOfRangeArguments(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 2, Blocks: 4})
	if err != nil {
		t.Fatalf("NewBlockPool: %v", err)
	}
	cache := pool.New()
	defer func() { _ = cache.Reset() }()

	cases := []struct {
		name       string
		layer, kv  int
		n          int
		wantPhrase string
		wantValues []string
	}{
		{"a layer past the cache", cfg.Layers, 0, 0, "outside the cache",
			[]string{strconv.Itoa(cfg.Layers), "(" + strconv.Itoa(cfg.Layers) + ")"}},
		{"a negative layer", -1, 0, 0, "outside the cache", []string{"-1"}},
		{"a kv head past the cache", 0, cfg.KVHeads, 0, "outside the cache",
			[]string{strconv.Itoa(cfg.KVHeads)}},
		{"more positions than the context", 0, 0, cfg.ContextLen + 1, "positions requested",
			[]string{strconv.Itoa(cfg.ContextLen + 1), strconv.Itoa(cfg.ContextLen)}},
		{"a negative position count", 0, 0, -1, "positions requested", []string{"-1"}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, _, err := cache.spans(c.layer, c.kv, c.n)
			if err == nil {
				t.Fatalf("spans(%d, %d, %d) succeeded", c.layer, c.kv, c.n)
			}
			if !strings.Contains(err.Error(), c.wantPhrase) {
				t.Errorf("error %q does not say what is wrong", err)
			}
			for _, want := range c.wantValues {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not state %q", err, want)
				}
			}
		})
	}
}

// TestPoolAccountingSurvivesALongRun extends the balance check from twenty cycles to two
// thousand, which is the scale a server actually runs at.
//
// TestPoolAccountingStaysBalanced proves the invariant holds over a handful of prefills, and
// TestPrefixIndexEvictsAtCapacity proves the index stops at its cap. Neither runs long enough
// for the two to interact: eviction chooses a tail through the chain structure, and a chain
// that loses its head while a sequence still holds the middle would be a leak that twenty
// cycles cannot reach.
//
// The prompts vary across a range of lengths so the index keeps inserting distinct keys and
// has to evict repeatedly, rather than hitting the same entry each cycle. The assertion is
// the invariant itself rather than a final count: free plus held must equal the pool's size
// after every prefill and every reset, so a leak fails at the cycle that causes it instead of
// at a threshold someone picked.
func TestPoolAccountingSurvivesALongRun(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	pool, err := NewBlockPool(cfg, BlockPoolOptions{Blocks: 12, BlockSize: 4})
	if err != nil {
		t.Fatalf("NewBlockPool: %v", err)
	}
	idx := pool.EnablePrefixCache()

	held := func() int {
		n := 0
		for id := range pool.Blocks() {
			if pool.RefCount(int32(id)) > 0 {
				n++
			}
		}
		return n
	}
	for i := range 2000 {
		cache := pool.New()
		// Varying lengths keep producing distinct prefix keys, so the index evicts rather
		// than replacing one entry.
		prompt := append([]int32{1}, fixtureTokens(cfg, 8+(i%40))...)
		if _, err := m.PrefillWithPrefix(cache, prompt, 0); err != nil {
			t.Fatalf("cycle %d: %v", i, err)
		}
		if got, want := pool.Free()+held(), pool.Blocks(); got != want {
			t.Fatalf("cycle %d: %d free + %d held != %d blocks", i, pool.Free(), held(), pool.Blocks())
		}
		if err := cache.Reset(); err != nil {
			t.Fatalf("cycle %d Reset: %v", i, err)
		}
		if got, want := pool.Free()+held(), pool.Blocks(); got != want {
			t.Fatalf("cycle %d after Reset: %d free + %d held != %d blocks",
				i, pool.Free(), held(), pool.Blocks())
		}
		// The index may never exceed its cap, whatever the pool did.
		if got := idx.Len(); got > maxPrefixEntries {
			t.Fatalf("cycle %d: the index holds %d entries, past its cap of %d",
				i, got, maxPrefixEntries)
		}
	}
}

// TestAcquireEvictsARememberedPrefixBeforeRefusing covers the eviction that keeps a
// prefix-cache deployment from deadlocking itself.
//
// The index retains a reference on every block it remembers, so without giving those up a
// pool fills with remembered prefixes and then reports exhaustion for a request it could
// have served. acquire therefore evicts remembered entries while the free list is empty,
// and only reports ErrPoolExhausted once there is nothing speculative left.
//
// docs/configuration.md described the opposite -- eviction "when the index reaches its own
// bound of 1024 entries -- not when the pool runs short" -- and the measured floor of one
// free block on a 48-block pool is what that rule would produce only by deadlock. The
// behaviour asserted here is the one the code has.
func TestAcquireEvictsARememberedPrefixBeforeRefusing(t *testing.T) {
	cfg := testConfig()
	// Enough blocks for one sequence's positions and nothing spare, so the second
	// allocation must come from an evicted entry or not at all.
	const block, blocks = 2, 2
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: block, Blocks: blocks})
	if err != nil {
		t.Fatal(err)
	}
	idx := pool.EnablePrefixCache()
	dim := cfg.kvDim()
	k := make([]float32, dim)
	v := make([]float32, dim)

	donor := pool.New()
	tokens := []int32{1, 2}
	for pos := range len(tokens) {
		for l := range cfg.Layers {
			if _, _, err := donor.appendKV(l, k, v, pos); err != nil {
				t.Fatalf("appendKV(%d): %v", pos, err)
			}
		}
		donor.setLen(pos + 1)
		if err := donor.rememberFullBlock(tokens, pos); err != nil {
			t.Fatalf("rememberFullBlock(%d): %v", pos, err)
		}
	}
	if idx.Len() == 0 {
		t.Fatal("the index remembered nothing, so this test cannot observe eviction")
	}
	// Release the sequence's own holds, so the index is the only thing keeping the blocks
	// alive. A block with a live holder cannot be reclaimed by eviction -- release drops the
	// count to 1 and it stays out of the free list -- which is the point of the reference
	// count and not something this test is about.
	if err := donor.Reset(); err != nil {
		t.Fatalf("Reset: %v", err)
	}
	// Drain whatever is still free: the index retains a reference on blocks the sequence
	// already holds, so remembering does not consume a block on its own.
	for pool.Free() > 0 {
		if _, err := pool.acquire(); err != nil {
			t.Fatalf("draining the pool: %v", err)
		}
	}
	if free := pool.Free(); free != 0 {
		t.Fatalf("Free() = %d, want 0: the pool has to be empty for acquire to evict", free)
	}
	remembered := idx.Len()

	// One more allocation than the pool can hold: it must succeed by giving up a
	// remembered prefix rather than returning ErrPoolExhausted.
	if _, err := pool.acquire(); err != nil {
		t.Fatalf("acquire reported %v with %d remembered prefixes to give up", err, remembered)
	}
	if got := idx.Len(); got >= remembered {
		t.Errorf("the index still holds %d entries, want fewer than %d: acquire did not evict",
			got, remembered)
	}

	// And with nothing remembered left, exhaustion is still reported rather than the pool
	// handing out a block it does not have.
	for idx.Len() > 0 {
		idx.evictOne()
	}
	if _, err := pool.acquire(); !errors.Is(err, ErrPoolExhausted) {
		t.Errorf("acquire on an empty pool with an empty index = %v, want ErrPoolExhausted", err)
	}
}

// TestNegativeBlockSizeFallsBackLikeZero pins the lower half of the block-size default.
//
// The guard is `block <= 0`, and only the zero side was exercised: narrowing it to `== 0` would
// leave the suite green while a negative size reached the allocation arithmetic, where
// positions = Blocks * block is negative and the int64 overflow guard above it does not fire.
//
// Same shape as workers() in forward.go and the engine's MaxActive, both of which have this test.
func TestNegativeBlockSizeFallsBackLikeZero(t *testing.T) {
	cfg := testConfig()

	zero, err := NewBlockPool(cfg, BlockPoolOptions{Blocks: 2})
	if err != nil {
		t.Fatalf("NewBlockPool with no block size: %v", err)
	}
	neg, err := NewBlockPool(cfg, BlockPoolOptions{Blocks: 2, BlockSize: -4})
	if err != nil {
		t.Fatalf("NewBlockPool with BlockSize -4: %v", err)
	}
	if got, want := neg.BlockSize(), zero.BlockSize(); got != want {
		t.Errorf("BlockSize -4 gives %d and an omitted one gives %d; the two have to agree",
			got, want)
	}
}

// TestBlockPoolGuardsSitOnTheirBoundaries puts every id and length check in paged.go exactly on the
// value it exists to separate.
//
// A bound only gets tested when a case puts the value *on* it. The refcount guard here was
// exercised with id 99 against a four-block pool, which is out of range under every spelling of
// the comparison -- `<` and `<=` and `>=` and `>` all reject 99 -- so the case said nothing about
// which one the code uses.
//
// So each case below uses the two values a `<=`-versus-`<` mistake actually separates:
//
//   - id == total, the first id past the end. Turning `int(id) >= p.total` into `>` admits it and
//     indexes p.refs out of range.
//   - id == -1, which only the `< 0` half rejects.
//   - n == 0 for a length, where refusing the empty range would be the bug.
func TestBlockPoolGuardsSitOnTheirBoundaries(t *testing.T) {
	pool := pagedPool(t, testConfig(), 2)
	total := pool.total
	if total < 2 {
		t.Fatalf("pool holds %d blocks, too few to have a boundary distinct from -1", total)
	}

	t.Run("an id one past the last block", func(t *testing.T) {
		// Both refcount paths, because each carries its own copy of the bound.
		if err := pool.release(int32(total)); err == nil {
			t.Errorf("release(%d) accepted the first id past a %d-block pool; it indexes "+
				"p.refs out of range", total, total)
		} else if !strings.Contains(err.Error(), strconv.Itoa(total)) {
			t.Errorf("release(%d) error %q does not name the id", total, err)
		}
		if err := pool.retain(int32(total)); err == nil {
			t.Errorf("retain(%d) accepted the first id past a %d-block pool", total, total)
		}
		if got := pool.RefCount(int32(total)); got != 0 {
			t.Errorf("RefCount(%d) = %d, want 0", total, got)
		}
		// The last legal id has to answer without panicking: the bound above must reject only
		// total and beyond, not total-1. An idle pool reports zero holders for it, which is the
		// expected reading rather than a failure.
		if got := pool.RefCount(int32(total - 1)); got != 0 {
			t.Errorf("RefCount(%d) = %d on an idle pool, want 0", total-1, got)
		}
	})

	t.Run("an id of -1", func(t *testing.T) {
		// -1 is in range for a signed comparison against total alone, so the `< 0` half is what
		// rejects it; a guard written as `id <= 0` would also reject block 0, which is legal.
		if err := pool.release(-1); err == nil {
			t.Error("release(-1) accepted a negative id")
		}
		if err := pool.retain(-1); err == nil {
			t.Error("retain(-1) accepted a negative id")
		}
		if got := pool.RefCount(-1); got != 0 {
			t.Errorf("RefCount(-1) = %d, want 0", got)
		}
	})

	t.Run("block zero is legal", func(t *testing.T) {
		// The other half of the same boundary: a `< 0` guard flipped to `<= 0` rejects block 0,
		// and no other test takes that id directly.
		id, err := pool.acquire()
		if err != nil {
			t.Fatalf("acquire: %v", err)
		}
		defer func() { _ = pool.release(id) }()
		if got := pool.RefCount(id); got == 0 {
			t.Errorf("block %d has no holders after acquire, so it is either unreachable or the "+
				"refcount guard rejects it", id)
		}
		// Block 0 specifically: acquire hands out the free list in order on a fresh pool, so
		// this is the id a `id <= 0` mistake would reject.
		if id != 0 {
			t.Logf("acquire returned block %d rather than 0, so this case does not cover the "+
				"first block", id)
		}
	})
}

// TestPagedSpansRefusesOnlyOutsideItsRange covers spans' two length bounds at zero.
//
// `n < 0 || n > c.cfg.ContextLen` decides whether a position count is addressable. The surviving
// flips were `n < 0` -> `n <= 0` (which refuses an empty range that a zero-token pass legitimately
// asks for) and `n > ContextLen` -> `n >= ContextLen` (which refuses a full-context one). Neither
// is reachable from a test that only passes ordinary lengths, so both are asserted here at 0, -1
// and ContextLen -- and the arithmetic that makes ContextLen legal is stated rather than assumed.
func TestPagedSpansRefusesOnlyOutsideItsRange(t *testing.T) {
	cfg := testConfig()
	// A pool with exactly the blocks ContextLen positions need, so the block-count check cannot
	// fire before the length check this test is about.
	blockSize := 2
	blocks := (cfg.ContextLen + blockSize - 1) / blockSize
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: blockSize, Blocks: blocks})
	if err != nil {
		t.Fatalf("NewBlockPool: %v", err)
	}
	c := pool.New()
	// Hand the cache every block the pool holds, so spans reaches its own length guards instead
	// of failing on the block-count check that comes after them.
	for pos := range cfg.ContextLen {
		if err := c.ensureBlocks(pos); err != nil {
			t.Fatalf("ensureBlocks(%d): %v", pos, err)
		}
	}
	if got := c.BlocksHeld(); got != blocks {
		t.Fatalf("the cache holds %d blocks, want the pool's %d", got, blocks)
	}

	if _, _, err := c.spans(0, 0, 0); err != nil {
		t.Errorf("spans(0, 0, 0) refused an empty range: %v\nan empty pass is legal -- a "+
			"caller with no positions still asks", err)
	}
	if _, _, err := c.spans(0, 0, -1); err == nil {
		t.Error("spans accepted -1 positions")
	}
	if _, _, err := c.spans(0, 0, cfg.ContextLen); err != nil {
		t.Errorf("spans(0, 0, %d) refused a full-context range: %v\nthe length bound is "+
			"inclusive; a request for the whole window is the case the paged cache exists for",
			cfg.ContextLen, err)
	}
	if _, _, err := c.spans(0, 0, cfg.ContextLen+1); err == nil {
		t.Errorf("spans accepted %d positions in a %d-position context",
			cfg.ContextLen+1, cfg.ContextLen)
	}
}

// TestNewBlockPoolRefusesEachBadConfigFieldOnItsOwnBoundary covers the three-way Config check and
// the two derived bounds in NewBlockPool.
//
// The existing "an empty config" case passes a zero Config, which trips every field at once and
// leaves `Layers <= 0`, `KVHeads <= 0` and `HeadDim <= 0` indistinguishable: a flip in any one of
// them still sees another still true, so the refusal looks caught when nothing tested it. The same
// goes for the derived `kvDim <= 0` and the `>` half of the budget comparison.
//
// Each case here therefore zeroes exactly one field of an otherwise valid config. `-1` is not
// needed for these: the fields are counts read from a file, and zero is the boundary that a
// `<= 0` and a `< 0` disagree about.
func TestNewBlockPoolRefusesEachBadConfigFieldOnItsOwnBoundary(t *testing.T) {
	valid := testConfig()
	if _, err := NewBlockPool(valid, BlockPoolOptions{BlockSize: 2, Blocks: 2}); err != nil {
		t.Fatalf("the base config was refused, so every case below would describe it: %v", err)
	}

	cases := []struct {
		field string
		cfg   Config
	}{
		{"Layers", func() Config { c := valid; c.Layers = 0; return c }()},
		{"KVHeads", func() Config { c := valid; c.KVHeads = 0; return c }()},
		{"HeadDim", func() Config { c := valid; c.HeadDim = 0; return c }()},
	}
	for _, c := range cases {
		t.Run(c.field+" of zero", func(t *testing.T) {
			_, err := NewBlockPool(c.cfg, BlockPoolOptions{BlockSize: 2, Blocks: 2})
			if err == nil {
				t.Fatalf("NewBlockPool accepted a config with %s = 0; the pool would size an "+
					"allocation from it", c.field)
			}
			if !strings.Contains(err.Error(), "valid config") {
				t.Errorf("%s = 0 was refused by a message that does not say the config is the "+
					"problem: %v", c.field, err)
			}
		})
	}
}

// TestNewBlockPoolChecksItsBudgetAgainstTheWholeFigure covers the memory guard.
//
// NewKVCache has had this test since the budget hook was indirected; NewBlockPool had none, so
// replacing `total > budget` with `total >= budget` -- which refuses a pool that fits exactly --
// was invisible. The figure charged is deliberately the whole cache: every layer, both k and v,
// four bytes, plus the free list and the refcounts. A guard over one layer's share would let a
// multi-layer pool through, so the assertion below is on the arithmetic as much as on the refusal.
func TestNewBlockPoolChecksItsBudgetAgainstTheWholeFigure(t *testing.T) {
	t.Run("a pool larger than the reported budget", func(t *testing.T) {
		old := availableMemoryHook
		t.Cleanup(func() { availableMemoryHook = old })
		availableMemoryHook = func() int64 { return 1 << 20 } // 1 MiB

		// 64 blocks x 16 positions x (2 kv heads x 4 values) x 4 bytes x 2 x 2 layers is
		// 64*16*8*4*4 = 131072 bytes plus a little bookkeeping, well past 1 MiB when the block
		// count grows; the small pool below is chosen to cross it.
		cfg := testConfig()
		if _, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 16, Blocks: 2048}); err == nil {
			t.Fatal("NewBlockPool allocated past the reported available memory")
		} else if !strings.Contains(err.Error(), "GiB is available") {
			t.Errorf("the refusal does not name the budget: %v", err)
		}
	})

	t.Run("a budget of zero skips the check", func(t *testing.T) {
		// Same rule as NewKVCache: refusing a legitimate pool because the kernel could not say
		// how much memory exists would be the worse mistake.
		old := availableMemoryHook
		t.Cleanup(func() { availableMemoryHook = old })
		availableMemoryHook = func() int64 { return 0 }

		cfg := testConfig()
		if _, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 2, Blocks: 4}); err != nil {
			t.Errorf("NewBlockPool refused a small pool when the budget was unknown: %v", err)
		}
	})

	t.Run("a pool that fits the budget exactly is accepted", func(t *testing.T) {
		// The `>` half of the comparison. A budget equal to the total is the last value that must
		// be admitted; `total >= budget` would refuse it.
		cfg := testConfig()
		const blocks, blockSize = 4, 2
		kvDim := int64(cfg.KVHeads) * int64(cfg.HeadDim)
		positions := int64(blocks) * blockSize
		perLayer := positions * kvDim
		total := int64(cfg.Layers)*2*perLayer*4 + 2*8*blocks

		old := availableMemoryHook
		t.Cleanup(func() { availableMemoryHook = old })
		availableMemoryHook = func() int64 { return total }

		if _, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: blockSize, Blocks: blocks}); err != nil {
			t.Errorf("NewBlockPool refused a pool needing exactly %d bytes against a budget of "+
				"the same size: %v", total, err)
		}
		// And one byte less must be refused, so the boundary is pinned from both sides.
		availableMemoryHook = func() int64 { return total - 1 }
		if _, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: blockSize, Blocks: blocks}); err == nil {
			t.Errorf("NewBlockPool accepted a pool needing %d bytes against a budget of %d",
				total, total-1)
		}
	})
}

// TestNewBlockPoolRefusesAConfigWhoseGeometryOverflows covers the `kvDim <= 0` guard.
//
// It looks redundant beside the three-field check above -- kvDim is KVHeads*HeadDim, and both are
// positive by then -- but it is reachable: the product is computed in int64, and two positive ints
// whose product exceeds MaxInt64 wrap to a negative value. A Config with HeadDim = 2^62 and
// KVHeads = 3 gives kvDim = -2^62, which reaches the sizing arithmetic as a negative length and
// makes the allocation panic instead of returning an error.
//
// No other test reaches this comparison: the only one that did passed a zero Config, where the
// three-field check fires first. Neither guard needs the other removed to be right, but a reader is
// entitled to know which one catches what, and that is what this test states.
func TestNewBlockPoolRefusesAConfigWhoseGeometryOverflows(t *testing.T) {
	cfg := testConfig()
	cfg.KVHeads = 3
	cfg.HeadDim = 1 << 62
	if kvDim := int64(cfg.KVHeads) * int64(cfg.HeadDim); kvDim >= 0 {
		t.Fatalf("the premise is wrong: %d*%d = %d, not negative; pick a pair that overflows",
			cfg.KVHeads, cfg.HeadDim, kvDim)
	}
	// Every field is positive, so the three-field check above passes this config and the guard
	// under test is the one that has to refuse it.
	_, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 2, Blocks: 2})
	if err == nil {
		t.Fatal("NewBlockPool accepted a config whose KV geometry overflows int64; the " +
			"negative product reaches the allocation as a length and panics rather than erroring")
	}
	if !strings.Contains(err.Error(), "valid config") {
		t.Errorf("the refusal does not say the config is the problem: %v", err)
	}
}

// TestBlockPoolRowsLength pins the width of the view rows hands out.
//
// rows returns one block's storage for one layer, and its length is what callers may rely on:
// block*kvDim values. The paged-versus-contiguous comparisons do not check it, because they
// re-slice with their own offset and write into the same arena either way -- a too-short length
// still permits a write near the block's start, so the logits agree and nothing fails. Changing
// the multiplication to a division left every test in the package green on 2026-12-10; with the
// fixture's block of 16 and kvDim of 32 that division is 0, and a zero-length view with capacity
// accepts the write at offset 0.
//
// The length is asserted at the first, a middle and the last block, because the capacity of the
// view depends on where the block sits in the arena and only the last one exposes a view that
// cannot grow.
func TestBlockPoolRowsLength(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	pool := pagedPool(t, cfg, 16)
	want := 16 * cfg.kvDim()

	for _, id := range []int32{0, int32(pool.total / 2), int32(pool.total - 1)} {
		k, v := pool.rows(0, id)
		if len(k) != want {
			t.Errorf("rows(0, %d) k has %d values, want %d", id, len(k), want)
		}
		if len(v) != want {
			t.Errorf("rows(0, %d) v has %d values, want %d", id, len(v), want)
		}
	}
}

// TestAdoptRefusesACacheThatHoldsBlocksWithoutPositions covers each half of adopt's precondition.
//
// The guard reads `len(c.blocks) != 0 || c.len != 0`, and both halves are the invariant's point: a
// cache holding retained blocks but no counted positions is the state a pass that failed part way
// leaves behind, and an adopt over it would take a second reference to blocks other holders are
// reading. As `&&` each half can be false while the other is true, so neither shape is refused.
// The state is written directly -- this test is in package llama -- which is the only way to stand
// on the half that a completed pass never leaves.
func TestAdoptRefusesACacheThatHoldsBlocksWithoutPositions(t *testing.T) {
	cfg := testConfig()
	pool := pagedPool(t, cfg, 4)

	// The adopted block has to be one the pool already holds: retain refuses an unreferenced
	// block, so adopting a free one would fail for that reason and mask whether the precondition
	// fired -- which is how this test passed under the `||`-to-`&&` mutation before.
	t.Run("blocks without positions", func(t *testing.T) {
		c := pool.New()
		held, err := pool.acquire()
		if err != nil {
			t.Fatalf("acquire: %v", err)
		}
		c.blocks, c.len = []int32{held}, 0
		if err := c.adopt([]int32{held}); err == nil {
			t.Fatal("adopt accepted a cache that already holds a block")
		}
	})
	t.Run("a position without blocks", func(t *testing.T) {
		c := pool.New()
		held, err := pool.acquire()
		if err != nil {
			t.Fatalf("acquire: %v", err)
		}
		c.blocks, c.len = nil, 1
		if err := c.adopt([]int32{held}); err == nil {
			t.Fatal("adopt accepted a cache that already counts a position")
		}
	})
}
