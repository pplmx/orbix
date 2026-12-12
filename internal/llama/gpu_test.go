package llama

import (
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguftest"
)

// TestModelCloseCPUPathDoesNothing pins the lifecycle contract that lets every caller defer
// Close unconditionally: a model without a device backend has nothing to release, Close is
// idempotent, and GPUStats reports that there is no backend.
func TestModelCloseCPUPathDoesNothing(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())
	m, err := NewWithOptions(path, Options{Workers: 1})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if _, ok := m.GPUStats(); ok {
		t.Fatal("GPUStats reports a backend on a CPU-path model")
	}
	for i := range 2 {
		if err := m.Close(); err != nil {
			t.Fatalf("Close %d: %v", i+1, err)
		}
	}
}

// TestGPUDeviceRequiresEncodedWeights checks the failure that would otherwise be a silent
// no-op: a device was requested but the checkpoint kept nothing this build can upload. The
// fixture is F32, so the check runs before the driver is touched and this test also works on a
// host with no GPU.
func TestGPUDeviceRequiresEncodedWeights(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())
	device := 0
	m, err := NewWithOptions(path, Options{Workers: 1, GPUDevice: &device})
	if err == nil {
		_ = m.Close()
		t.Fatal("NewWithOptions accepted a device with no encoded matrices")
	}
	if !strings.Contains(err.Error(), "no Q4_0/Q8_0 matrices") || !strings.Contains(err.Error(), "device 0") {
		t.Fatalf("error = %v, want it to name the device and the missing encoded matrices", err)
	}
}
