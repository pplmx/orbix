package main

import (
	"errors"
	"flag"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguftest"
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

// TestGPUDeviceFlagIsDocumentedInHelp keeps the opt-ins discoverable: flags that change where
// the projections run, and that imply or require another flag, have to say so in their own help
// text.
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
			if !strings.Contains(out, "-gpu-fast") {
				t.Errorf("%s help does not list --gpu-fast:\n%s", command, out)
			}
			if !strings.Contains(out, "bit-exact") {
				t.Errorf("%s help does not say the fast path is not bit-exact:\n%s", command, out)
			}
			if !strings.Contains(out, "-gpu-full") {
				t.Errorf("%s help does not list --gpu-full:\n%s", command, out)
			}
			if !strings.Contains(out, "device KV") {
				t.Errorf("%s help does not say what --gpu-full keeps on the device:\n%s", command, out)
			}
		})
	}
}

// TestGPUFastRequiresADevice checks the flag combination the loaders cannot recover from: the
// fast path runs on a CUDA device, so --gpu-fast with -1 is refused before a checkpoint is read.
func TestGPUFastRequiresADevice(t *testing.T) {
	for _, command := range []string{"serve", "bench"} {
		t.Run(command, func(t *testing.T) {
			err := run([]string{command, "--model", "/nonexistent/gpu-fast-check.gguf", "--gpu-fast"})
			if err == nil {
				t.Fatal("the command accepted --gpu-fast without --gpu-device")
			}
			if !strings.Contains(err.Error(), "--gpu-fast") || !strings.Contains(err.Error(), "--gpu-device") {
				t.Fatalf("error = %v, want it to name both flags", err)
			}
			if strings.Contains(err.Error(), "no such file") {
				t.Fatalf("the model was opened before the flags were validated: %v", err)
			}
		})
	}
}

// TestGPUFullRequiresFastAndDevice checks both prerequisites before a checkpoint is read. The
// flag is a larger opt-in than --gpu-fast and must not silently run on the CPU or without the
// cuBLAS weights.
func TestGPUFullRequiresFastAndDevice(t *testing.T) {
	for _, command := range []string{"serve", "bench"} {
		t.Run(command+"/no-fast", func(t *testing.T) {
			err := run([]string{command, "--model", "/nonexistent/gpu-full-check.gguf", "--gpu-full"})
			if err == nil {
				t.Fatal("the command accepted --gpu-full without --gpu-fast")
			}
			if !strings.Contains(err.Error(), "--gpu-full") || !strings.Contains(err.Error(), "--gpu-fast") {
				t.Fatalf("error = %v, want it to name --gpu-full and --gpu-fast", err)
			}
			if strings.Contains(err.Error(), "no such file") {
				t.Fatalf("the model was opened before the flags were validated: %v", err)
			}
		})
		t.Run(command+"/no-device", func(t *testing.T) {
			err := run([]string{command, "--model", "/nonexistent/gpu-full-check.gguf",
				"--gpu-full", "--gpu-fast"})
			if err == nil {
				t.Fatal("the command accepted --gpu-full without --gpu-device")
			}
			if !strings.Contains(err.Error(), "--gpu-full") || !strings.Contains(err.Error(), "--gpu-device") {
				t.Fatalf("error = %v, want it to name --gpu-full and --gpu-device", err)
			}
			if strings.Contains(err.Error(), "no such file") {
				t.Fatalf("the model was opened before the flags were validated: %v", err)
			}
		})
	}
}

// TestPipelineFlags checks the pipeline flag pairing and the pre-load validation order. The
// list parser and the command validators both run before a checkpoint is read.
func TestPipelineFlags(t *testing.T) {
	for _, command := range []string{"serve", "bench"} {
		t.Run(command+"/help", func(t *testing.T) {
			out := captureStderr(t, func() {
				if err := run([]string{command, "-h"}); err != nil && !errors.Is(err, flag.ErrHelp) {
					t.Fatalf("%s -h: %v", command, err)
				}
			})
			for _, want := range []string{"-gpu-devices", "-parallel"} {
				if !strings.Contains(out, want) {
					t.Errorf("%s help does not list %s:\n%s", command, want, out)
				}
			}
		})
		t.Run(command+"/no-fast-full", func(t *testing.T) {
			err := run([]string{command, "--model", "/nonexistent/pp-check.gguf",
				"--gpu-devices", "4,5", "--parallel", "pp"})
			if err == nil || !strings.Contains(err.Error(), "--gpu-fast") {
				t.Fatalf("error = %v, want the missing --gpu-fast/--gpu-full requirement", err)
			}
			if strings.Contains(err.Error(), "no such file") {
				t.Fatalf("the model was opened before the flags were validated: %v", err)
			}
		})
		t.Run(command+"/no-parallel", func(t *testing.T) {
			err := run([]string{command, "--model", "/nonexistent/pp-check.gguf",
				"--gpu-devices", "4,5", "--gpu-fast", "--gpu-full"})
			if err == nil || !strings.Contains(err.Error(), "--parallel") {
				t.Fatalf("error = %v, want the missing --parallel pp requirement", err)
			}
		})
	}
	if _, err := parseGPUDevices("4,4"); err == nil {
		t.Fatal("parseGPUDevices accepted a duplicate device")
	}
	if _, err := parseGPUDevices("4"); err == nil {
		t.Fatal("parseGPUDevices accepted a single stage")
	}
	if got, err := parseGPUDevices("4, 5,6"); err != nil || len(got) != 3 || got[1] != 5 {
		t.Fatalf("parseGPUDevices(4, 5,6) = %v, %v", got, err)
	}
}

// TestTensorParallelFlags checks that --parallel tp is accepted with a device list and still
// requires the fast/full backend, before a checkpoint is opened.
func TestTensorParallelFlags(t *testing.T) {
	for _, command := range []string{"serve", "bench"} {
		t.Run(command+"/help", func(t *testing.T) {
			out := captureStderr(t, func() {
				if err := run([]string{command, "-h"}); err != nil && !errors.Is(err, flag.ErrHelp) {
					t.Fatalf("%s -h: %v", command, err)
				}
			})
			if !strings.Contains(out, "tp (q-head/FFN shards)") {
				t.Errorf("%s help does not mention the tp strategy:\n%s", command, out)
			}
		})
		t.Run(command+"/no-fast-full", func(t *testing.T) {
			err := run([]string{command, "--model", "/nonexistent/tp-check.gguf",
				"--gpu-devices", "4,5", "--parallel", "tp"})
			if err == nil || !strings.Contains(err.Error(), "--gpu-fast") {
				t.Fatalf("error = %v, want the missing --gpu-fast/--gpu-full requirement", err)
			}
			if strings.Contains(err.Error(), "no such file") {
				t.Fatalf("the checkpoint was opened before flags were validated: %v", err)
			}
		})
	}
}

// TestExpertParallelFlags checks the ep strategy's requirement: it needs --gpu-fast, and
// --gpu-full is optional (without it attention and its KV stay on the CPU).
func TestExpertParallelFlags(t *testing.T) {
	for _, command := range []string{"serve", "bench"} {
		t.Run(command+"/help", func(t *testing.T) {
			out := captureStderr(t, func() {
				if err := run([]string{command, "-h"}); err != nil && !errors.Is(err, flag.ErrHelp) {
					t.Fatalf("%s -h: %v", command, err)
				}
			})
			if !strings.Contains(out, "ep (expert shards)") {
				t.Errorf("%s help does not mention ep:\n%s", command, out)
			}
		})
		t.Run(command+"/no-fast", func(t *testing.T) {
			err := run([]string{command, "--model", "/nonexistent/ep-check.gguf",
				"--gpu-devices", "4,5", "--parallel", "ep"})
			if err == nil || !strings.Contains(err.Error(), "--gpu-fast") {
				t.Fatalf("error = %v, want the missing --gpu-fast requirement", err)
			}
			if strings.Contains(err.Error(), "no such file") {
				t.Fatalf("the checkpoint was opened before flags were validated: %v", err)
			}
		})
	}
}

// TestDecodeContextParallelFlags checks the dcp strategy's whole-layer requirements and that
// validation happens before the checkpoint is opened.
func TestDecodeContextParallelFlags(t *testing.T) {
	for _, command := range []string{"serve", "bench"} {
		t.Run(command+"/help", func(t *testing.T) {
			out := captureStderr(t, func() {
				if err := run([]string{command, "-h"}); err != nil && !errors.Is(err, flag.ErrHelp) {
					t.Fatalf("%s -h: %v", command, err)
				}
			})
			if !strings.Contains(out, "dcp (decode context parallel KV heads)") {
				t.Errorf("%s help does not mention dcp:\n%s", command, out)
			}
		})
		t.Run(command+"/no-fast-full", func(t *testing.T) {
			err := run([]string{command, "--model", "/nonexistent/dcp-check.gguf",
				"--gpu-devices", "4,5", "--parallel", "dcp"})
			if err == nil || !strings.Contains(err.Error(), "--gpu-fast") {
				t.Fatalf("error = %v, want the missing --gpu-fast/--gpu-full requirement", err)
			}
			if strings.Contains(err.Error(), "no such file") {
				t.Fatalf("the checkpoint was opened before flags were validated: %v", err)
			}
		})
	}
}

// TestGPUFullMaxActiveRejected checks the startup guard for more sequences than the device path
// has KV slots. It must fail before the checkpoint is opened.
func TestGPUFullMaxActiveRejected(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())
	err := run([]string{"serve", "--model", path,
		"--gpu-device", "0", "--gpu-fast", "--gpu-full", "--max-active", "9"})
	if err == nil || !strings.Contains(err.Error(), "at most") {
		t.Fatalf("error = %v, want the device-slot limit", err)
	}
	if strings.Contains(err.Error(), "no such file") {
		t.Fatalf("the checkpoint was opened before the limit was checked: %v", err)
	}
}

// TestExpertParallelAcceptsGPUFull pins the EP/GPUFull combination: the flag reaches the model
// loader (so the error is the missing checkpoint, not a flag refusal) and the help names the
// rank-0 device attention path.
func TestExpertParallelAcceptsGPUFull(t *testing.T) {
	for _, command := range []string{"serve", "bench"} {
		t.Run(command, func(t *testing.T) {
			err := run([]string{command, "--model", "/nonexistent/ep-full-check.gguf",
				"--gpu-devices", "4,5", "--parallel", "ep", "--gpu-fast", "--gpu-full"})
			if err == nil || strings.Contains(err.Error(), "does not support --gpu-full") {
				t.Fatalf("error = %v, want the flag validator to accept EP/GPUFull", err)
			}
			if !strings.Contains(err.Error(), "no such file") {
				t.Fatalf("EP/GPUFull did not reach the checkpoint loader: %v", err)
			}
		})
	}
}

// TestParallelRejectsPCP pins the explicit CLI boundary: PCP is an internal prototype and must
// not be accepted through --parallel, even though the help no longer advertises it.
func TestParallelRejectsPCP(t *testing.T) {
	for _, command := range []string{"serve", "bench"} {
		t.Run(command, func(t *testing.T) {
			err := run([]string{command, "--model", "/nonexistent/pcp-check.gguf",
				"--gpu-devices", "4,5", "--parallel", "pcp"})
			if err == nil || !strings.Contains(err.Error(), "use pp, tp, ep or dcp") {
				t.Fatalf("error = %v, want the supported-mode list", err)
			}
			if strings.Contains(err.Error(), "no such file") {
				t.Fatalf("the checkpoint was opened before flags were validated: %v", err)
			}
		})
	}
}
