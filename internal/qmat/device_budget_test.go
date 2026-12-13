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
