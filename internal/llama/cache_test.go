package llama

import (
	"fmt"
	"math"
	"strings"
	"testing"
)

// TestNewKVCacheRejectsBadGeometry covers the guard on the config the cache sizes itself from.
//
// Three fields are checked and each is a separate way the allocation arithmetic goes wrong: no
// layers, no key/value heads, or a zero head width. Losing any one of them leaves the product at zero,
// so the cache would allocate nothing and every store would write past it.
//
// The message prints the whole config rather than the failing field, because a caller reading it has
// the struct and can see which is zero.
func TestNewKVCacheRejectsBadGeometry(t *testing.T) {
	good := Config{Layers: 2, KVHeads: 2, HeadDim: 8}

	if _, err := NewKVCache(good, 8); err != nil {
		t.Fatalf("NewKVCache refused a valid config: %v", err)
	}

	cases := []struct {
		name string
		cfg  Config
	}{
		{"no layers", Config{Layers: 0, KVHeads: 2, HeadDim: 8}},
		{"no kv heads", Config{Layers: 2, KVHeads: 0, HeadDim: 8}},
		{"no head width", Config{Layers: 2, KVHeads: 2, HeadDim: 0}},
		{"negative layers", Config{Layers: -1, KVHeads: 2, HeadDim: 8}},
		{"negative kv heads", Config{Layers: 2, KVHeads: -1, HeadDim: 8}},
		{"negative head width", Config{Layers: 2, KVHeads: 2, HeadDim: -8}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			cache, err := NewKVCache(c.cfg, 8)
			if err == nil {
				t.Fatalf("NewKVCache accepted %+v", c.cfg)
			}
			if cache != nil {
				t.Error("a refused config returned a cache")
			}
			if !strings.Contains(err.Error(), "valid config") {
				t.Errorf("error %q does not say the config is the problem", err)
			}
		})
	}
}

// TestNewKVCacheRejectsANonPositiveSize is separate from the geometry cases because it is checked
// first, and its message names the size rather than the config.
func TestNewKVCacheRejectsANonPositiveSize(t *testing.T) {
	cfg := Config{Layers: 2, KVHeads: 2, HeadDim: 8}
	for _, n := range []int{0, -1} {
		cache, err := NewKVCache(cfg, n)
		if err == nil {
			t.Errorf("NewKVCache accepted nCtx=%d", n)
			continue
		}
		if cache != nil {
			t.Errorf("nCtx=%d returned a cache alongside the error", n)
		}
		if !strings.Contains(err.Error(), "cache size must be positive") {
			t.Errorf("nCtx=%d: error %q does not say the size is the problem", n, err)
		}
	}
}

// TestSpansOfZeroRowsIsEmptyNotAPanic pins the guard whose comment says why it exists.
//
// spans computes end as off + (n-1)*dim + head. With n = 0 that is off - dim + head, which
// is negative, and the slice expression c.k[layer][off:end] panics. The comment calls it a
// contract rather than a forward-pass path -- every caller in this package asks for at
// least one row -- but a public method that panics on a legal zero is still a crash, so the
// guard returns no spans instead.
//
// Verified by deleting the guard: the call panics with "slice bounds out of range [:-16]"
// for a 16-wide head. It had no test, so nothing would have caught a "simplification" that
// folded the zero case into the general path.
func TestSpansOfZeroRowsIsEmptyNotAPanic(t *testing.T) {
	// A constructed config rather than a fixture: spans only reads the geometry, and this
	// package's other cache tests build one the same way.
	cfg := Config{Layers: 1, KVHeads: 1, HeadDim: 16}
	cache, err := NewKVCache(cfg, 8)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}

	keys, values, err := cache.spans(0, 0, 0)
	if err != nil {
		t.Fatalf("spans(0 rows): %v", err)
	}
	if len(keys) != 0 || len(values) != 0 {
		t.Errorf("spans(0 rows) returned %d keys and %d values, want none",
			len(keys), len(values))
	}

	// One row is still one span, so the zero case is not simply "always empty".
	keys, values, err = cache.spans(0, 0, 1)
	if err != nil {
		t.Fatalf("spans(1 row): %v", err)
	}
	if len(keys) != 1 || len(values) != 1 {
		t.Errorf("spans(1 row) returned %d keys and %d values, want one each",
			len(keys), len(values))
	}
}

// TestNewKVCacheRejectsAnUnaddressableOrUnavailableSize covers the two size guards.
//
// Both exist so a corrupt file produces a message instead of a crash or a swap storm, and
// neither had a test: the only size test here covered nCtx <= 0, and the pool's equivalent
// guards were tested while the contiguous cache's were not.
//
// The first guard bounds the byte count, not the element count, and its comment explains
// why: make() refuses a length whose size overflows, and a float32 slice of 2^62 elements is
// four times that in bytes, so checking elements alone lets a length through that the runtime
// panics on. The multiplication is done in int64 from the parts for the same reason --
// cfg.kvDim() multiplies two ints and can wrap before the guard sees it.
//
// The second compares against available memory. Its hook is the same one the pool's tests
// use, because the real figure depends on the machine and a test that read it would either
// assert nothing or fail on a different host.
func TestNewKVCacheRejectsAnUnaddressableOrUnavailableSize(t *testing.T) {
	t.Run("a byte count that would overflow", func(t *testing.T) {
		// Narrow enough to be expressible, deep enough that the product overflows: with
		// 2^31-1 values per position per layer, the bound MaxInt64/kvDim/4 is under 2^31,
		// so a 2^31-position request crosses it. Measured, nCtx = 2^31 is refused here and
		// nCtx = 1 is accepted, which is what makes this the byte guard rather than a
		// mis-sized config.
		cfg := Config{Layers: 1, KVHeads: 1, HeadDim: math.MaxInt32}
		_, err := NewKVCache(cfg, 1<<31)
		if err == nil {
			t.Fatal("NewKVCache accepted a size whose byte count cannot be addressed")
		}
		if !strings.Contains(err.Error(), "too large to address") {
			t.Errorf("error %q does not say the size cannot be addressed", err)
		}
		// The message names both factors rather than the byte count, which would be the value
		// that overflowed. Asserting them keeps a future edit from "improving" it into a
		// negative number -- and the two are asserted as one sentence, because 2^31 and
		// MaxInt32 are different numbers and only the order says which slot each is in.
		// Measured 2026-12-02: printing nCtx where kvDim belongs left this test green while the
		// substrings above still matched.
		want := fmt.Sprintf("a %d-position cache at %d values per position", 1<<31, math.MaxInt32)
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error = %q, want it to contain %q", err.Error(), want)
		}
		if strings.Contains(err.Error(), "GiB") {
			t.Errorf("error %q prints a byte count, which is the value that overflows", err)
		}
	})

	t.Run("more than the machine reports available", func(t *testing.T) {
		old := availableMemoryHook
		t.Cleanup(func() { availableMemoryHook = old })
		availableMemoryHook = func() int64 { return 1 << 30 } // 1 GiB

		// Small enough to address, large enough to exceed the reported budget:
		// 8192 positions x 8192 values x 4 bytes x 2 x 1 layer = 512 MiB... doubled by the
		// layers below to cross 1 GiB.
		cfg := Config{Layers: 4, KVHeads: 8, HeadDim: 1024}
		_, err := NewKVCache(cfg, 8192)
		if err == nil {
			t.Fatal("NewKVCache allocated more than the reported available memory")
		}
		if !strings.Contains(err.Error(), "GiB is available") {
			t.Errorf("error %q does not name the budget", err)
		}
		if !strings.Contains(err.Error(), "context length in the file") {
			t.Errorf("error %q does not say the file asked for it", err)
		}
	})

	t.Run("a budget of zero skips the check", func(t *testing.T) {
		// The guard is skipped when the kernel cannot say: refusing a legitimate model because
		// the estimate was unavailable would be the worse mistake.
		old := availableMemoryHook
		t.Cleanup(func() { availableMemoryHook = old })
		availableMemoryHook = func() int64 { return 0 }

		cfg := Config{Layers: 1, KVHeads: 1, HeadDim: 4}
		if _, err := NewKVCache(cfg, 8); err != nil {
			t.Errorf("NewKVCache refused a small cache when the budget was unknown: %v", err)
		}
	})
}

// TestNewKVCacheRejectsZeroWidthsWithoutPanicking pins the two guards that stand between a
// zero-width config and an integer divide by zero.
//
// TestNewKVCacheRejectsBadGeometry already asserts the refusals, but it cannot tell which
// guard produced them: the geometry check refuses a zero KVHeads or HeadDim, and the
// kvDim <= 0 check below it refuses the same configs again because kvDim is their product.
// Either alone is enough. Measured with both removed and only the Layers check left:
// NewKVCache panics with "runtime error: integer divide by zero" rather than returning an
// error, which for a library reached from a model file's own metadata is a crash on bad
// input.
//
// This test does not distinguish the two guards -- neither does the code, since they carry
// the same message -- but it fails if both are removed, which is the state a future
// simplification would reach by deleting "the redundant one" twice.
func TestNewKVCacheRejectsZeroWidthsWithoutPanicking(t *testing.T) {
	for _, c := range []struct {
		name string
		cfg  Config
	}{
		{"zero kv heads", Config{Layers: 2, KVHeads: 0, HeadDim: 16}},
		{"zero head width", Config{Layers: 2, KVHeads: 2, HeadDim: 0}},
		{"both zero", Config{Layers: 2, KVHeads: 0, HeadDim: 0}},
	} {
		t.Run(c.name, func(t *testing.T) {
			defer func() {
				if r := recover(); r != nil {
					t.Fatalf("NewKVCache(%+v) panicked: %v", c.cfg, r)
				}
			}()
			cache, err := NewKVCache(c.cfg, 8)
			if err == nil {
				t.Fatalf("NewKVCache(%+v) returned a cache, want an error", c.cfg)
			}
			if cache != nil {
				t.Error("a refused config returned a cache")
			}
		})
	}
}

// TestNewKVCacheAcceptsAPoolThatFitsTheBudgetExactly pins the `need > budget` boundary.
//
// `just mutate-cmp internal/llama/cache.go internal/llama` reported that comparison surviving, and
// reading it showed the missing case rather than a redundant guard: every existing test gives a
// budget either comfortably large (1 GiB against a 512 MiB need) or of zero. A cache whose need
// equals the budget exactly sits on the value `>` and `>=` disagree about, and it must be accepted
// -- the estimate is the amount that is available, so a request for exactly that much fits.
//
// The same test exists for NewBlockPool, which had the same gap for the same reason.
func TestNewKVCacheAcceptsAPoolThatFitsTheBudgetExactly(t *testing.T) {
	cfg := Config{Layers: 2, KVHeads: 2, HeadDim: 8}
	const nCtx = 8
	kvDim := int64(cfg.KVHeads) * int64(cfg.HeadDim)
	need := int64(nCtx) * kvDim * 4 * 2 * int64(cfg.Layers)

	old := availableMemoryHook
	t.Cleanup(func() { availableMemoryHook = old })

	availableMemoryHook = func() int64 { return need }
	if _, err := NewKVCache(cfg, nCtx); err != nil {
		t.Errorf("NewKVCache refused a %d-byte cache against a budget of exactly %d: %v",
			need, need, err)
	}

	// And one byte less has to be refused, so the boundary is pinned from both sides rather than
	// only from the side a `>=` mistake would break.
	availableMemoryHook = func() int64 { return need - 1 }
	if _, err := NewKVCache(cfg, nCtx); err == nil {
		t.Errorf("NewKVCache accepted a %d-byte cache against a budget of %d", need, need-1)
	} else if !strings.Contains(err.Error(), "GiB is available") {
		t.Errorf("the refusal does not name the budget: %v", err)
	}
}
