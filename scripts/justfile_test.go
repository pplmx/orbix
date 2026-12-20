package main

import (
	"os/exec"
	"strings"
	"testing"
)

// runJust returns the output of a just invocation in the repository root. The tests skip when
// just is not installed: the repository's own gate is a developer tool, and a Go-only host can
// still build and test every package without it.
func runJust(t *testing.T, args ...string) string {
	t.Helper()
	if _, err := exec.LookPath("just"); err != nil {
		t.Skipf("just is not installed: %v", err)
	}
	cmd := exec.Command("just", args...)
	cmd.Dir = ".."
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("just %v: %v\n%s", args, err, out)
	}
	return string(out)
}

// TestJustSkipsHasTheGpuTestTimeout pins the timeout that makes a real-model run usable: with a
// MODEL set, the 4k/8k CPU reference prefills take longer than go test's default 10m, and the
// recipe would report a failed suite before printing a skip count.
func TestJustSkipsHasTheGpuTestTimeout(t *testing.T) {
	out := runJust(t, "--show", "skips")
	if !strings.Contains(out, "go test ./... -count=1 -timeout 25m -v") {
		t.Fatalf("skips recipe does not run the suite with -timeout 25m:\n%s", out)
	}
}

// TestJustSkipsSeparatesPathAndDeviceGates pins the diagnostic split: ORBIX_CUDA_DEVICE=0 and
// ORBIX_PP_DEVICES=0,1,... are device settings, not checkpoint paths, and must not be reported
// as relative paths when a suite fails. Only the checkpoint variables belong to PATH_GATES.
func TestJustSkipsSeparatesPathAndDeviceGates(t *testing.T) {
	pathGates := strings.Fields(runJust(t, "--evaluate", "PATH_GATES"))
	for _, want := range []string{"MODEL", "MODEL_KQUANT", "ORBIX_EP_MODEL", "CODER_MODEL"} {
		found := false
		for _, g := range pathGates {
			if g == want {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("PATH_GATES = %v, missing %s", pathGates, want)
		}
	}
	for _, notPath := range []string{"ORBIX_CUDA_DEVICE", "ORBIX_PP_DEVICES", "ORBIX_QUANTIZED"} {
		for _, g := range pathGates {
			if g == notPath {
				t.Errorf("PATH_GATES includes %s; it is a device/boolean gate, not a path", notPath)
			}
		}
	}
	gates := strings.Fields(runJust(t, "--evaluate", "GATES"))
	if len(gates) != 18 {
		t.Fatalf("GATES has %d entries, want 18: %v", len(gates), gates)
	}
	for _, want := range []string{"ORBIX_CUDA_DEVICE", "ORBIX_PP_DEVICES", "ORBIX_QUANTIZED"} {
		found := false
		for _, g := range gates {
			if g == want {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("GATES = %v, missing %s", gates, want)
		}
	}
}

// TestJustGpuTestHasIdlePreflight pins the idle-GPU preflight in the gpu-test recipe. An earlier
// version of the recipe ran tests on cards another workload was using, so the timing and memory
// numbers were not comparable. The guard must run before the llama tests, cover the configured
// device lists, and stay skippable for hosts with no nvidia-smi.
func TestJustGpuTestHasIdlePreflight(t *testing.T) {
	out := runJust(t, "--show", "gpu-test")
	if !strings.Contains(out, `if [ "{{ GPU_PREFLIGHT }}" != "0" ] && command -v nvidia-smi >/dev/null 2>&1; then`) {
		t.Fatalf("gpu-test has no env-gated nvidia-smi preflight:\n%s", out)
	}
	for _, want := range []string{
		`devices="${ORBIX_PP_DEVICES:-4,5,6,7}"`,
		`single="${ORBIX_CUDA_DEVICE:-0}"`,
		`go run ./scripts/rsi preflight --quiet --require-idle-devices "$devices,$single"`,
	} {
		if !strings.Contains(out, want) {
			t.Errorf("gpu-test preflight missing %q:\n%s", want, out)
		}
	}
	preflight := strings.Index(out, "rsi preflight")
	llama := strings.Index(out, "./internal/llama")
	if preflight < 0 || llama < 0 || preflight > llama {
		t.Fatalf("preflight must run before the llama suite: preflight=%d llama=%d\n%s", preflight, llama, out)
	}
	if got := strings.TrimSpace(runJust(t, "--evaluate", "GPU_PREFLIGHT")); !strings.HasSuffix(got, `"1"`) && !strings.HasSuffix(got, "1") {
		t.Fatalf("GPU_PREFLIGHT default = %q, want 1", got)
	}
}
