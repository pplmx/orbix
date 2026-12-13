package llama

import (
	"os"
	"strconv"
	"testing"

	"github.com/pplmx/orbix/internal/cuda"
)

// TestGPUFullEmbeddingReleasesSlots exercises the path the HTTP embeddings
// endpoint takes under --gpu-full. Prefill uploads KV into one of the fixed
// device slots; Embed has no sequence finish callback, so the slot must be
// returned on the way out. Before that release, eight embedding requests
// filled the table and every later request failed with "at most 8 live
// sequences".
func TestGPUFullEmbeddingReleasesSlots(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	device := 0
	if raw := os.Getenv("ORBIX_CUDA_DEVICE"); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n < 0 {
			t.Fatalf("ORBIX_CUDA_DEVICE=%q: want a non-negative integer", raw)
		}
		device = n
	}
	m, err := NewWithOptions(realModelPath(t), Options{
		Workers: 4, GPUDevice: &device, GPUFast: true, GPUFull: true,
	})
	if err != nil {
		t.Fatalf("load with GPUFull: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	cfg := m.Config()
	for i := range 12 {
		cache, err := NewKVCache(cfg, 16)
		if err != nil {
			t.Fatalf("cache %d: %v", i, err)
		}
		if _, err := m.Embed([]Cache{cache}, [][]int32{{1, 2, 3, 4}}); err != nil {
			t.Fatalf("embed %d: %v", i, err)
		}
	}
}
