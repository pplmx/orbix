package engine

import (
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguftest"
	"github.com/pplmx/orbix/internal/llama"
)

// TestDeviceParallelLimits pins the startup checks: device modes have a fixed eight-slot KV
// allocation, so an over-capacity --max-active must fail before the checkpoint is opened, and a
// dense model must not be accepted by the expert-parallel path.
func TestDeviceParallelLimits(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())
	dev := 0
	if _, err := New(path, Options{Workers: 1, GPUDevice: &dev, GPUFast: true, GPUFull: true,
		MaxActive: llama.MaxDeviceSequences + 1}); err == nil ||
		!strings.Contains(err.Error(), "at most") || !strings.Contains(err.Error(), "active") {
		t.Fatalf("GPUFull over-capacity error = %v", err)
	}
	if _, err := New(path, Options{Workers: 1, GPUFast: true, GPUFull: true,
		GPUDevices: []int{4, 5}, Parallel: "pp", MaxActive: llama.MaxDeviceSequences + 1}); err == nil ||
		!strings.Contains(err.Error(), "at most") {
		t.Fatalf("PP over-capacity error = %v", err)
	}
	if _, err := New(path, Options{Workers: 1, GPUFast: true,
		GPUDevices: []int{4, 5}, Parallel: "ep"}); err == nil ||
		!strings.Contains(err.Error(), "mixture-of-experts") {
		t.Fatalf("EP dense-model error = %v", err)
	}
	if _, err := New(path, Options{Workers: 1, GPUFast: true, GPUFull: true,
		GPUDevices: []int{4, 5}, Parallel: "ep", MaxActive: llama.MaxDeviceSequences + 1}); err == nil ||
		!strings.Contains(err.Error(), "at most") {
		t.Fatalf("EP GPUFull over-capacity error = %v", err)
	}
	if _, err := New(path, Options{Workers: 1, GPUFast: true, GPUFull: true,
		GPUDevices: []int{4}, Parallel: "dcp"}); err == nil ||
		!strings.Contains(err.Error(), "two devices") {
		t.Fatalf("DCP one-rank error = %v", err)
	}
	tooMany := make([]int, 25)
	for i := range tooMany {
		tooMany[i] = i
	}
	if _, err := New(path, Options{Workers: 1, GPUFast: true, GPUFull: true,
		GPUDevices: tooMany, Parallel: "pp"}); err == nil ||
		!strings.Contains(err.Error(), "25 stages") {
		t.Fatalf("PP too-many-stages error = %v", err)
	}
}
