package main

import (
	"errors"
	"flag"
	"strings"
	"testing"
)

// TestGPUDeviceOptionMapsTheSentinel pins the mapping that keeps the two meanings of 0 apart:
// --gpu-device's -1 is the CPU, and 0 is the first device rather than a second spelling of off.
func TestGPUDeviceOptionMapsTheSentinel(t *testing.T) {
	if got := gpuDeviceOption(-1); got != nil {
		t.Fatalf("gpuDeviceOption(-1) = %v, want nil (CPU)", *got)
	}
	for _, device := range []int{0, 1, 7} {
		got := gpuDeviceOption(device)
		if got == nil {
			t.Fatalf("gpuDeviceOption(%d) = nil, want a pointer to %d", device, device)
		}
		if *got != device {
			t.Fatalf("gpuDeviceOption(%d) = %d", device, *got)
		}
	}
}

// TestServeAndBenchRejectImpossibleGPUDevice checks that a value below -1 is refused with the
// flag's name before a checkpoint is loaded. The commands validate flags before openModel, so
// the nonexistent model path is never touched.
func TestServeAndBenchRejectImpossibleGPUDevice(t *testing.T) {
	for _, args := range [][]string{
		{"serve", "--model", "/nonexistent/gpu-device-check.gguf", "--gpu-device", "-2"},
		{"bench", "--model", "/nonexistent/gpu-device-check.gguf", "--gpu-device", "-2"},
	} {
		t.Run(strings.Join(args[:1], ""), func(t *testing.T) {
			err := run(args)
			if err == nil {
				t.Fatal("the command accepted --gpu-device -2")
			}
			if !strings.Contains(err.Error(), "--gpu-device") || !strings.Contains(err.Error(), "-2") {
				t.Fatalf("error = %v, want it to name the flag and the value", err)
			}
			if strings.Contains(err.Error(), "no such file") {
				t.Fatalf("the model was opened before the flag was validated: %v", err)
			}
		})
	}
}

// TestGPUDeviceFlagIsDocumentedInHelp keeps the opt-in discoverable: a flag that changes where
// the projections run, and that implies another flag, has to say so in its own help text.
func TestGPUDeviceFlagIsDocumentedInHelp(t *testing.T) {
	for _, command := range []string{"serve", "bench"} {
		t.Run(command, func(t *testing.T) {
			out := captureStderr(t, func() {
				if err := run([]string{command, "-h"}); err != nil && !errors.Is(err, flag.ErrHelp) {
					t.Fatalf("%s -h: %v", command, err)
				}
			})
			if !strings.Contains(out, "-gpu-device") {
				t.Errorf("%s help does not list --gpu-device:\n%s", command, out)
			}
			if !strings.Contains(out, "quantized-weights") {
				t.Errorf("%s help does not say that --gpu-device implies --quantized-weights:\n%s",
					command, out)
			}
		})
	}
}
