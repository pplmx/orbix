package main

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/cuda"
)

// TestGPUInfoJSON checks the machine-readable report against the package's own enumeration, so
// a command that prints a stale or fabricated list fails. On a host with no driver it checks
// the other half instead: the command must fail with the package's reason rather than print an
// empty device list, because an empty list reads as "the driver works and has no cards".
func TestGPUInfoJSON(t *testing.T) {
	var err error
	out := captureStdout(t, func() {
		err = run([]string{"gpu-info", "-json"})
	})
	if !cuda.Available() {
		if err == nil {
			t.Fatalf("gpu-info without a device returned nil; output:\n%s", out)
		}
		if !strings.Contains(err.Error(), "cuda") {
			t.Errorf("no-device error = %v, want the cuda reason", err)
		}
		return
	}
	if err != nil {
		t.Fatalf("gpu-info -json: %v", err)
	}
	var got struct {
		DriverVersion string `json:"driver_version"`
		Devices       []struct {
			Index             int    `json:"index"`
			Name              string `json:"name"`
			MemoryBytes       uint64 `json:"memory_bytes"`
			ComputeCapability string `json:"compute_capability"`
		} `json:"devices"`
	}
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("gpu-info -json output is not JSON: %v\n%s", err, out)
	}
	devices, err := cuda.Devices()
	if err != nil {
		t.Fatalf("cuda.Devices: %v", err)
	}
	if len(got.Devices) != len(devices) {
		t.Fatalf("gpu-info listed %d devices, cuda.Devices has %d", len(got.Devices), len(devices))
	}
	if major, minor, ok := strings.Cut(got.DriverVersion, "."); !ok || major == "" || minor == "" {
		t.Errorf("driver_version = %q, want <major>.<minor>", got.DriverVersion)
	}
	for i, d := range got.Devices {
		if d.Index != i {
			t.Errorf("device %d: index = %d", i, d.Index)
		}
		if d.Name == "" || d.Name != devices[i].Name() {
			t.Errorf("device %d: name = %q, cuda.Devices says %q", i, d.Name, devices[i].Name())
		}
		if d.MemoryBytes != devices[i].TotalMem() {
			t.Errorf("device %d: memory_bytes = %d, cuda.Devices says %d", i, d.MemoryBytes, devices[i].TotalMem())
		}
		if !strings.Contains(d.ComputeCapability, ".") {
			t.Errorf("device %d: compute_capability = %q", i, d.ComputeCapability)
		}
	}
}

func TestGPUInfoText(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA device available")
	}
	devices, err := cuda.Devices()
	if err != nil {
		t.Fatalf("cuda.Devices: %v", err)
	}
	var runErr error
	out := captureStdout(t, func() {
		runErr = run([]string{"gpu-info"})
	})
	if runErr != nil {
		t.Fatalf("gpu-info: %v", runErr)
	}
	for _, want := range []string{"CUDA driver ", "devices: ", devices[0].Name(), "MiB", "compute "} {
		if !strings.Contains(out, want) {
			t.Errorf("gpu-info output missing %q:\n%s", want, out)
		}
	}
}

// TestGPUInfoRejectsArguments checks that a stray argument is refused before the driver is
// touched: silently ignoring it would make `gpu-info --json extra` print something a caller did
// not ask for, and the flag package has already stopped at the first non-flag.
func TestGPUInfoRejectsArguments(t *testing.T) {
	err := run([]string{"gpu-info", "extra"})
	if err == nil || !strings.Contains(err.Error(), "unexpected arguments") {
		t.Fatalf("run(gpu-info extra) = %v, want an arguments error", err)
	}
}
