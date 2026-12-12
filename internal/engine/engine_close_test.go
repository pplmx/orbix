package engine

import (
	"testing"

	"github.com/pplmx/orbix/internal/gguftest"
)

// TestEngineCloseCPUPathIsIdempotent pins the lifecycle every caller now relies on: the CLI
// commands defer Close, and on the CPU path close must do nothing at all. The device path is
// covered by llama's real-model test, which cannot run without a checkpoint and a GPU.
func TestEngineCloseCPUPathIsIdempotent(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())
	eng, err := New(path, Options{Workers: 1})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if _, ok := eng.Model().GPUStats(); ok {
		t.Fatal("GPUStats reports a backend on a CPU-path engine")
	}
	for i := range 2 {
		if err := eng.Close(); err != nil {
			t.Fatalf("Close %d: %v", i+1, err)
		}
	}
}
