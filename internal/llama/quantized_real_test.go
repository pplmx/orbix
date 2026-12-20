package llama

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/nccl"
)

// realModelPath is the checkpoint these tests run on. MODEL is the repository's existing
// convention for a real GGUF file (see reference_real_test.go and perf_audit_test.go), and both
// tests here skip without it so `go test ./...` stays independent of a multi-gigabyte file.
func realModelPath(tb testing.TB) string {
	tb.Helper()
	path := os.Getenv("MODEL")
	if path == "" {
		tb.Skip("set MODEL to a GGUF file")
	}
	return path
}

// TestQuantizedMatchesWidenedOnRealModel is the differential check on trained weights: the
// synthetic fixtures agree on every shape but their values are one deterministic sequence, while
// a checkpoint brings the numerical range the fixtures cannot -- activations several orders of
// magnitude larger, a 150k-wide output projection, and scales taken from training.
//
// It compares prefill and the first decode steps at two worker counts. Every value must match by
// bit, so a wrong scale field, a nibble read in the wrong order, or a split that reassociated an
// addition fails here rather than merely changing the sampled text.
func TestQuantizedMatchesWidenedOnRealModel(t *testing.T) {
	path := realModelPath(t)
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	cfg, err := LoadConfig(f)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	prompt := make([]int32, 72)
	for i := range prompt {
		prompt[i] = int32((i*7 + 1) % cfg.VocabSize)
	}

	for _, workers := range []int{1, 4, 128} {
		t.Run(fmt.Sprintf("workers=%d", workers), func(t *testing.T) {
			wide, err := NewWithOptions(path, Options{Workers: workers})
			if err != nil {
				t.Fatalf("widened load: %v", err)
			}
			fused, err := NewWithOptions(path, Options{Workers: workers, QuantizedWeights: true})
			if err != nil {
				t.Fatalf("quantized load: %v", err)
			}
			if !fused.W.Quantized() {
				t.Fatal("the real checkpoint kept nothing encoded; the comparison would be vacuous")
			}
			if got, want := fused.W.Params(), wide.W.Params(); got != want {
				t.Fatalf("Params() = %d on the quantized load, want %d", got, want)
			}

			wideCache, err := NewKVCache(wide.Config(), len(prompt)+8)
			if err != nil {
				t.Fatal(err)
			}
			fusedCache, err := NewKVCache(fused.Config(), len(prompt)+8)
			if err != nil {
				t.Fatal(err)
			}
			want, err := wide.Prefill(wideCache, prompt, 0)
			if err != nil {
				t.Fatalf("widened Prefill: %v", err)
			}
			got, err := fused.Prefill(fusedCache, prompt, 0)
			if err != nil {
				t.Fatalf("quantized Prefill: %v", err)
			}
			equalBits(t, "prefill logits", want, got)

			for step := range 8 {
				pos := len(prompt) + step
				want, err := wide.Forward(wideCache, int(prompt[0]), pos)
				if err != nil {
					t.Fatalf("widened Forward at %d: %v", pos, err)
				}
				got, err := fused.Forward(fusedCache, int(prompt[0]), pos)
				if err != nil {
					t.Fatalf("quantized Forward at %d: %v", pos, err)
				}
				equalBits(t, fmt.Sprintf("decode logits at %d", pos), want, got)
			}
		})
	}
}

// TestQuantizedLoadIsSmallerOnRealModel is a load-only measurement, in its own process so the
// resident figure is the model's rather than the test binary's. Set ORBIX_QUANTIZED=1 to load the
// fused representation.
//
// Run it twice and compare the `rss` lines:
//
//	MODEL=/tmp/qwen.gguf go test -run TestQuantizedLoadIsSmallerOnRealModel -v ./internal/llama/
//	MODEL=/tmp/qwen.gguf ORBIX_QUANTIZED=1 go test -run TestQuantizedLoadIsSmallerOnRealModel -v ./internal/llama/
func TestQuantizedLoadIsSmallerOnRealModel(t *testing.T) {
	path := realModelPath(t)
	quantized := os.Getenv("ORBIX_QUANTIZED") == "1"

	start := time.Now()
	m, err := NewWithOptions(path, Options{Workers: runtime.GOMAXPROCS(0), QuantizedWeights: quantized})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	loadTime := time.Since(start)

	encoded, widened := residentBytes(m.W)
	t.Logf("quantized=%v quantized_tensors=%v load=%v params=%d resident_matrix_bytes=%d "+
		"widened_equivalent_bytes=%d rss_after_load=%d",
		quantized, m.W.Quantized(), loadTime, m.W.Params(), encoded, widened, readRSS(t))
	if m.W.Quantized() != quantized {
		t.Fatalf("Quantized() = %v with the option set to %v", m.W.Quantized(), quantized)
	}
}

// gpuTestDevice returns the device the GPU tests use: ORBIX_CUDA_DEVICE, defaulting to 0, the
// same variable internal/cuda's tests read. It skips rather than fails when no driver or device
// is present, so the suite stays runnable on a CPU-only host.
func gpuTestDevice(tb testing.TB) int {
	tb.Helper()
	if !cuda.Available() {
		tb.Skip("no CUDA driver or device available")
	}
	raw := os.Getenv("ORBIX_CUDA_DEVICE")
	if raw == "" {
		return 0
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 0 {
		tb.Fatalf("ORBIX_CUDA_DEVICE=%q: want a non-negative integer", raw)
	}
	return n
}

// gpuParallelDevices returns the configured PP/TP/EP/DCP device indices, requiring at least n.
// Callers that need an exact rank count slice the result (EP and DCP reject anything but two).
// ORBIX_PP_DEVICES keeps its historical name so existing invocations still select the cards.
func gpuParallelDevices(tb testing.TB, n int) []int {
	tb.Helper()
	spec := os.Getenv("ORBIX_PP_DEVICES")
	if spec == "" {
		spec = "4,5,6,7"
	}
	var all []int
	for _, f := range strings.Split(spec, ",") {
		v, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || v < 0 {
			tb.Fatalf("ORBIX_PP_DEVICES %q: bad device %q", spec, f)
		}
		all = append(all, v)
	}
	if len(all) < n {
		tb.Fatalf("ORBIX_PP_DEVICES needs %d devices, got %v", n, all)
	}
	return all
}

// TestGPUQuantizedMatchesCPUOnRealModel is the differential check for the opt-in device path on
// trained weights: the same checkpoint, the same prompt, one model with Options.GPUDevice set
// and one without, and every logit compared by bit.
//
// It covers both dispatch shapes. Forward exercises MatVec and MatVecMany (q/k/v and gate/up
// fused pairs); DecodeStep at one sequence exercises MatMulTransposed with rows == 1, which is
// the path the engine's pump actually takes. Prefill stays on the CPU in both models, so the
// comparison is exactly the device's arithmetic against the fused CPU arithmetic -- a wrong
// block order, a missing scale or a lost row offset moves bits here even though both arms
// decode the same bytes.
//
// Run with:
//
//	MODEL=/tmp/qwen2.5-0.5b-instruct-q4_0.gguf ORBIX_CUDA_DEVICE=1 \
//	  go test -run TestGPUQuantizedMatchesCPUOnRealModel -v ./internal/llama/
func TestGPUQuantizedMatchesCPUOnRealModel(t *testing.T) {
	path := realModelPath(t)
	device := gpuTestDevice(t)

	cpu, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("CPU load: %v", err)
	}
	t.Cleanup(func() {
		if err := cpu.Close(); err != nil {
			t.Errorf("CPU model Close: %v", err)
		}
	})
	gpu, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &device})
	if err != nil {
		t.Fatalf("GPU load: %v", err)
	}
	t.Cleanup(func() {
		if err := gpu.Close(); err != nil {
			t.Errorf("GPU model Close: %v", err)
		}
	})
	if !cpu.W.Quantized() || !gpu.W.Quantized() {
		t.Fatal("the checkpoint kept nothing encoded; the comparison would be vacuous")
	}
	stats, ok := gpu.GPUStats()
	if !ok {
		t.Fatal("GPUStats reports no backend after a GPU load")
	}
	if stats.Matrices == 0 || stats.WeightBytes == 0 {
		t.Fatalf("GPU backend holds %d matrices (%d bytes); the upload did not happen",
			stats.Matrices, stats.WeightBytes)
	}
	if stats.Device != device {
		t.Fatalf("GPUStats.Device = %d, want %d", stats.Device, device)
	}
	allMats := len(gpu.W.quantizedMatrices())
	deviceMats := len(gpu.W.gpuMatrices())
	if stats.Matrices != deviceMats {
		t.Fatalf("GPU holds %d matrices, want the %d selected for the device", stats.Matrices, deviceMats)
	}
	selective := deviceMats < allMats
	if deviceMats == 0 {
		t.Fatal("device selection uploaded no matrices")
	}
	if selective && gpu.gpuCoversAll {
		t.Fatal("a selective upload reports every matrix on the device, so DecodeStep would drop the CPU session")
	}
	t.Logf("device upload: %d of %d encoded matrices (selective=%v)", deviceMats, allMats, selective)

	cfg := cpu.Config()
	prompt := make([]int32, 72)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}

	// Forward: one token at a time, which is where MatVec/MatVecMany run.
	cpuCache, err := NewKVCache(cfg, len(prompt)+16)
	if err != nil {
		t.Fatal(err)
	}
	gpuCache, err := NewKVCache(cfg, len(prompt)+16)
	if err != nil {
		t.Fatal(err)
	}
	cpuPrefill, err := cpu.Prefill(cpuCache, prompt, 0)
	if err != nil {
		t.Fatalf("CPU Prefill: %v", err)
	}
	gpuPrefill, err := gpu.Prefill(gpuCache, prompt, 0)
	if err != nil {
		t.Fatalf("GPU Prefill: %v", err)
	}
	equalBits(t, "prefill logits", cpuPrefill, gpuPrefill)
	for step := range 8 {
		pos := len(prompt) + step
		want, err := cpu.Forward(cpuCache, int(prompt[step%len(prompt)]), pos)
		if err != nil {
			t.Fatalf("CPU Forward at %d: %v", pos, err)
		}
		got, err := gpu.Forward(gpuCache, int(prompt[step%len(prompt)]), pos)
		if err != nil {
			t.Fatalf("GPU Forward at %d: %v", pos, err)
		}
		equalBits(t, fmt.Sprintf("Forward logits at %d", pos), want, got)
	}

	// DecodeStep: the engine's shape. One sequence makes it the rows == 1 MatMulTransposed path
	// for the attention-output, down and output projections.
	cpuCache, err = NewKVCache(cfg, len(prompt)+16)
	if err != nil {
		t.Fatal(err)
	}
	gpuCache, err = NewKVCache(cfg, len(prompt)+16)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cpu.Prefill(cpuCache, prompt, 0); err != nil {
		t.Fatalf("CPU decode prefill: %v", err)
	}
	if _, err := gpu.Prefill(gpuCache, prompt, 0); err != nil {
		t.Fatalf("GPU decode prefill: %v", err)
	}
	decodeStart, _ := gpu.GPUStats()
	for step := range 8 {
		tok := []int32{prompt[step%len(prompt)]}
		want, err := cpu.DecodeStep([]Cache{cpuCache}, tok)
		if err != nil {
			t.Fatalf("CPU DecodeStep at %d: %v", step, err)
		}
		got, err := gpu.DecodeStep([]Cache{gpuCache}, tok)
		if err != nil {
			t.Fatalf("GPU DecodeStep at %d: %v", step, err)
		}
		equalBits(t, fmt.Sprintf("DecodeStep logits at step %d", step), want, got)
	}
	// A decode step with the selective upload dispatches the gate/up pair (one fused call), the
	// down projection and the logits projection: three calls per layer pair plus the output, not
	// the q/k/v/o four. The bound is what proves the attention projections stayed on the CPU
	// instead of being quietly uploaded.
	decodeEnd, _ := gpu.GPUStats()
	if cfg.Experts == 0 && selective {
		perToken := decodeEnd.Calls - decodeStart.Calls
		limit := uint64((2*cfg.Layers + 1) * 8)
		if perToken == 0 || perToken > limit {
			t.Fatalf("eight decode steps dispatched %d times; selective offload expects at most %d",
				perToken, limit)
		}
	}
	after, _ := gpu.GPUStats()
	if after.Calls == 0 || after.Rows == 0 {
		t.Fatalf("GPU counters after both phases = %+v, want calls and rows on the device", after)
	}
	t.Logf("device %d: %d matrices, %d bytes, %d calls, %d launches, %d rows",
		after.Device, after.Matrices, after.WeightBytes, after.Calls, after.Launches, after.Rows)
	// Close from the test body rather than only from the cleanup, so the idempotent arm is
	// exercised here and the cleanup's second Close proves it is safe.
	if err := gpu.Close(); err != nil {
		t.Fatalf("GPU model Close: %v", err)
	}
	if err := gpu.Close(); err != nil {
		t.Fatalf("second GPU model Close: %v", err)
	}
	if _, ok := gpu.GPUStats(); ok {
		t.Fatal("GPUStats reports a backend after Close")
	}
}

// TestGPUFastMatchesCPUOnRealModel is the tolerance check for the non-bit-exact cuBLAS path on
// trained weights. The exact path is covered separately by TestGPUQuantizedMatchesCPUOnRealModel;
// this one exists because the fast path deliberately trades bit equality for speed, and a
// silently wrong weight layout would still look plausible at this tolerance, so the test also
// requires the greedy tokens to agree.
//
// Run with:
//
//	MODEL=/tmp/qwen2.5-0.5b-instruct-q4_0.gguf ORBIX_CUDA_DEVICE=1 \
//	  go test -run TestGPUFastMatchesCPUOnRealModel -v ./internal/llama/
func TestGPUFastMatchesCPUOnRealModel(t *testing.T) {
	path := realModelPath(t)
	device := gpuTestDevice(t)

	cpu, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("CPU load: %v", err)
	}
	t.Cleanup(func() {
		if err := cpu.Close(); err != nil {
			t.Errorf("CPU model Close: %v", err)
		}
	})
	fast, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &device, GPUFast: true})
	if err != nil {
		t.Fatalf("fast load: %v", err)
	}
	t.Cleanup(func() {
		if err := fast.Close(); err != nil {
			t.Errorf("fast model Close: %v", err)
		}
	})
	stats, ok := fast.GPUStats()
	if !ok {
		t.Fatal("GPUStats reports no backend after a fast load")
	}
	if stats.FastMatrices != len(fast.W.quantizedMatrices()) {
		t.Fatalf("fast upload has %d matrices, want all %d encoded",
			stats.FastMatrices, len(fast.W.quantizedMatrices()))
	}
	if stats.FastWeightBytes <= 0 {
		t.Fatalf("fast upload reports %d weight bytes", stats.FastWeightBytes)
	}
	t.Logf("fast upload: %d matrices, %.2f GiB FP32 on device",
		stats.FastMatrices, float64(stats.FastWeightBytes)/(1<<30))

	cfg := cpu.Config()
	prompt := make([]int32, 72)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	cpuCache, err := NewKVCache(cfg, len(prompt)+16)
	if err != nil {
		t.Fatal(err)
	}
	fastCache, err := NewKVCache(cfg, len(prompt)+16)
	if err != nil {
		t.Fatal(err)
	}
	cpuPrefill, err := cpu.Prefill(cpuCache, prompt, 0)
	if err != nil {
		t.Fatalf("CPU Prefill: %v", err)
	}
	fastPrefill, err := fast.Prefill(fastCache, prompt, 0)
	if err != nil {
		t.Fatalf("fast Prefill: %v", err)
	}
	maxAbs, maxRel := compareLogits(t, "prefill", cpuPrefill, fastPrefill)
	t.Logf("prefill logits: max abs %.6g, max rel %.6g", maxAbs, maxRel)
	cpuTokens := []int32{argmax(cpuPrefill)}
	fastTokens := []int32{argmax(fastPrefill)}
	for step := range 8 {
		pos := len(prompt) + step
		want, err := cpu.Forward(cpuCache, int(cpuTokens[step]), pos)
		if err != nil {
			t.Fatalf("CPU Forward at %d: %v", pos, err)
		}
		got, err := fast.Forward(fastCache, int(cpuTokens[step]), pos)
		if err != nil {
			t.Fatalf("fast Forward at %d: %v", pos, err)
		}
		maxAbs, _ = compareLogits(t, fmt.Sprintf("Forward at %d", pos), want, got)
		cpuTokens = append(cpuTokens, argmax(want))
		fastTokens = append(fastTokens, argmax(got))
	}
	if len(cpuTokens) != len(fastTokens) {
		t.Fatalf("token lengths differ: %d vs %d", len(cpuTokens), len(fastTokens))
	}
	for i := range cpuTokens {
		if cpuTokens[i] != fastTokens[i] {
			t.Fatalf("greedy token %d differs: CPU %d, fast %d", i, cpuTokens[i], fastTokens[i])
		}
	}
	after, _ := fast.GPUStats()
	if after.Calls == 0 {
		t.Fatal("fast path made no device calls")
	}
	t.Logf("calls %d, rows %d, device %v; max logit difference %.6g",
		after.Calls, after.Rows,
		time.Duration(after.DeviceNanos), maxAbs)
}

// compareLogits reports the largest absolute and relative difference between two logit vectors
// and fails if the relative difference is beyond the fast path's documented tolerance. The
// threshold is far below a wrong matrix, scale or transpose, which moves logits by order one;
// the measured FP32 fast path on Qwen2.5-0.5B stayed below 2e-5.
func compareLogits(t *testing.T, what string, want, got []float32) (maxAbs, maxRel float64) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	for i := range want {
		diff := math.Abs(float64(got[i] - want[i]))
		if diff > maxAbs {
			maxAbs = diff
		}
		denom := math.Abs(float64(want[i]))
		if denom < 1 {
			denom = 1
		}
		if rel := diff / denom; rel > maxRel {
			maxRel = rel
		}
	}
	if maxRel > 1e-3 {
		t.Fatalf("%s: max relative logit difference %.6g exceeds the 1e-3 fast-path tolerance",
			what, maxRel)
	}
	return maxAbs, maxRel
}

func argmax(v []float32) int32 {
	best := int32(0)
	for i := range v {
		if v[i] > v[best] {
			best = int32(i)
		}
	}
	return best
}

// TestGPUDeviceAttentionMatchesFast exercises the device-KV path end to end: GPUFull prefills and
// decodes with qkv/RoPE/KV append/attention/o projection on the device, against the fast path,
// which prefills on the CPU and keeps attention there. The comparison therefore covers the device
// prefill and decode attention kernels, not only the single-row projection implementation.
func TestGPUDeviceAttentionMatchesFast(t *testing.T) {
	path := realModelPath(t)
	device := gpuTestDevice(t)
	fast, err := NewWithOptions(path, Options{Workers: 8, GPUDevice: &device, GPUFast: true})
	if err != nil {
		t.Fatalf("fast load: %v", err)
	}
	t.Cleanup(func() { _ = fast.Close() })
	dev, err := NewWithOptions(path, Options{Workers: 8, GPUDevice: &device, GPUFast: true, GPUFull: true})
	if err != nil {
		t.Fatalf("device-attention load: %v", err)
	}
	t.Cleanup(func() { _ = dev.Close() })
	cfg := fast.Config()
	prompt := make([]int32, 32)
	for i := range prompt {
		prompt[i] = int32((i*11 + 7) % cfg.VocabSize)
	}
	fc, err := NewKVCache(cfg, 64)
	if err != nil {
		t.Fatal(err)
	}
	dc, err := NewKVCache(cfg, 64)
	if err != nil {
		t.Fatal(err)
	}
	fp, err := fast.Prefill(fc, prompt, 0)
	if err != nil {
		t.Fatalf("fast prefill: %v", err)
	}
	dp, err := dev.Prefill(dc, prompt, 0)
	if err != nil {
		t.Fatalf("device prefill: %v", err)
	}
	maxAbs, maxRel := compareLogits(t, "prefill", fp, dp)
	t.Logf("prefill max abs %.6g rel %.6g", maxAbs, maxRel)
	token := argmax(fp)
	for step := range 8 {
		want, err := fast.DecodeStep([]Cache{fc}, []int32{token})
		if err != nil {
			t.Fatalf("fast step %d: %v", step, err)
		}
		got, err := dev.DecodeStep([]Cache{dc}, []int32{token})
		if err != nil {
			t.Fatalf("device step %d: %v", step, err)
		}
		maxAbs, maxRel = compareLogits(t, fmt.Sprintf("device step %d", step), want, got)
		if argmax(want) != argmax(got) {
			t.Fatalf("device step %d greedy token %d, fast %d", step, argmax(got), argmax(want))
		}
		token = argmax(want)
	}
	t.Logf("device attention max abs logit difference %.6g, relative %.6g", maxAbs, maxRel)
	// Forward must agree with DecodeStep under GPUFull: the device KV slot is the authoritative
	// cache, so the single-token public path routes through the device decode rather than
	// reading a CPU cache the device prefill never wrote.
	wantNext, err := fast.Forward(fc, int(token), fc.Len())
	if err != nil {
		t.Fatalf("fast forward: %v", err)
	}
	gotNext, err := dev.Forward(dc, int(token), dc.Len())
	if err != nil {
		t.Fatalf("device forward: %v", err)
	}
	compareLogits(t, "device forward", append([]float32(nil), wantNext...), gotNext)
	if argmax(wantNext) != argmax(gotNext) {
		t.Fatalf("device forward greedy token %d, fast %d", argmax(gotNext), argmax(wantNext))
	}
	stats, _ := dev.GPUStats()
	t.Logf("device attention counters: calls=%d rows=%d device=%v", stats.Calls, stats.Rows, time.Duration(stats.DeviceNanos))
}

// TestGPUFullBatchMatchesFast checks the device batch path for 2, 4 and 8 sequences. Each cache
// gets its own device KV slot; both paths prefill their own cache, and the same batched DecodeStep
// runs once with GPUFull and once with the fast CPU-attention reference.
func TestGPUFullBatchMatchesFast(t *testing.T) {
	path := realModelPath(t)
	device := gpuTestDevice(t)
	fast, err := NewWithOptions(path, Options{Workers: 8, GPUDevice: &device, GPUFast: true})
	if err != nil {
		t.Fatalf("fast load: %v", err)
	}
	t.Cleanup(func() { _ = fast.Close() })
	dev, err := NewWithOptions(path, Options{Workers: 8, GPUDevice: &device, GPUFast: true, GPUFull: true})
	if err != nil {
		t.Fatalf("full load: %v", err)
	}
	t.Cleanup(func() { _ = dev.Close() })
	cfg := fast.Config()
	const promptLen, decodeSteps = 16, 8
	for _, batch := range []int{2, 4, 8} {
		t.Run(fmt.Sprintf("batch=%d", batch), func(t *testing.T) {
			fc := make([]Cache, batch)
			dc := make([]Cache, batch)
			prompts := make([][]int32, batch)
			for j := range batch {
				prompts[j] = make([]int32, promptLen)
				for i := range prompts[j] {
					prompts[j][i] = int32((i*13 + j*17 + 5) % cfg.VocabSize)
				}
				var err error
				fc[j], err = NewKVCache(cfg, promptLen+decodeSteps)
				if err != nil {
					t.Fatal(err)
				}
				dc[j], err = NewKVCache(cfg, promptLen+decodeSteps)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := fast.Prefill(fc[j], prompts[j], 0); err != nil {
					t.Fatalf("fast prefill %d: %v", j, err)
				}
				if _, err := dev.Prefill(dc[j], prompts[j], 0); err != nil {
					t.Fatalf("device prefill %d: %v", j, err)
				}
			}
			defer func() {
				for _, c := range dc {
					dev.ReleaseDeviceKV(c)
				}
			}()
			tokens := make([]int32, batch)
			for j := range batch {
				tokens[j] = int32((j*7 + 3) % cfg.VocabSize)
			}
			for step := range decodeSteps {
				want, err := fast.DecodeStep(fc, tokens)
				if err != nil {
					t.Fatalf("fast step %d: %v", step, err)
				}
				got, err := dev.DecodeStep(dc, tokens)
				if err != nil {
					t.Fatalf("device step %d: %v", step, err)
				}
				for j := range batch {
					wj := want[j*cfg.VocabSize : (j+1)*cfg.VocabSize]
					gj := got[j*cfg.VocabSize : (j+1)*cfg.VocabSize]
					compareLogits(t, fmt.Sprintf("batch %d step %d seq %d", batch, step, j), wj, gj)
					if argmax(wj) != argmax(gj) {
						t.Fatalf("batch %d step %d seq %d greedy differs", batch, step, j)
					}
					tokens[j] = argmax(wj)
				}
			}
		})
	}
}

// TestPipelineParallelMatchesSingle compares PP2 and PP4 with the single-device whole-layer
// reference on real weights. The PP stages keep only their local layers; the hidden row crosses
// stages through host memory, and every stage appends its own local KV. The reference is closed
// before the PP model is opened so the test measures code, not competing residency.
func TestPipelineParallelMatchesSingle(t *testing.T) {
	path := realModelPath(t)
	all := gpuParallelDevices(t, 4)
	cfgDevice := all[3]
	ref, err := NewWithOptions(path, Options{Workers: 32, GPUDevice: &cfgDevice, GPUFast: true, GPUFull: true})
	if err != nil {
		t.Fatalf("single reference load: %v", err)
	}
	cfg := ref.Config()
	prompt := make([]int32, 16)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	refCache, err := NewKVCache(cfg, 32)
	if err != nil {
		t.Fatal(err)
	}
	refLogits := make([][]float32, 8)
	if _, err := ref.Prefill(refCache, prompt, 0); err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	token := int32(5)
	for step := range 8 {
		out, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
		if err != nil {
			t.Fatalf("reference step %d: %v", step, err)
		}
		refLogits[step] = append([]float32(nil), out...)
		token = argmax(out)
	}
	if err := ref.Close(); err != nil {
		t.Fatalf("reference Close: %v", err)
	}

	stageCounts := []int{2, 4}
	if len(all) >= 8 {
		stageCounts = append(stageCounts, 8)
	}
	for _, stages := range stageCounts {
		t.Run(fmt.Sprintf("pp%d", stages), func(t *testing.T) {
			devices := all[:stages]
			pp, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true, GPUFull: true,
				GPUDevices: devices, Parallel: "pp"})
			if err != nil {
				t.Fatalf("PP load: %v", err)
			}
			t.Cleanup(func() { _ = pp.Close() })
			if got := pp.PPRanges(); len(got) != stages {
				t.Fatalf("%d PP ranges for %d stages: %v", len(got), stages, got)
			} else if got[0][0] != 0 || got[len(got)-1][1] != cfg.Layers {
				t.Fatalf("PP ranges do not cover the layers: %v", got)
			}
			stats := pp.PPGPUStats()
			if len(stats) != stages {
				t.Fatalf("%d PP stats for %d stages", len(stats), stages)
			}
			t.Logf("PP%d stages: %v, weights %v", stages, pp.PPRanges(), stats)
			cache, err := NewKVCache(cfg, 32)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := pp.Prefill(cache, prompt, 0); err != nil {
				t.Fatalf("PP prefill: %v", err)
			}
			token := int32(5)
			for step := range 8 {
				out, err := pp.DecodeStep([]Cache{cache}, []int32{token})
				if err != nil {
					t.Fatalf("PP step %d: %v", step, err)
				}
				compareLogits(t, fmt.Sprintf("PP%d step %d", stages, step), refLogits[step], out)
				if argmax(out) != argmax(refLogits[step]) {
					t.Fatalf("PP%d step %d greedy differs", stages, step)
				}
				token = argmax(out)
			}
		})
	}
}

// BenchmarkDecodeQuantized measures the shape a single streaming request runs: a 72-token prompt
// and 128 decode steps, reported as tokens per second of the decode loop. The prefill is outside
// the measurement because the two paths share it in shape and the question is the per-token cost.
//
// Run with the two arms as sub-benchmarks:
//
//	MODEL=/tmp/qwen.gguf go test -run '^$' -bench BenchmarkDecodeQuantized -benchtime=1x -count=3 ./internal/llama/
func BenchmarkDecodeQuantized(b *testing.B) {
	path := os.Getenv("MODEL")
	if path == "" {
		b.Skip("set MODEL to a GGUF file")
	}
	for _, workers := range benchmarkWorkers(b) {
		if workers > runtime.GOMAXPROCS(0) {
			continue
		}
		for _, quantized := range []bool{false, true} {
			name := fmt.Sprintf("float32/workers=%d/batch=%d", workers, decodeBatchSize(b))
			if quantized {
				name = fmt.Sprintf("quantized/workers=%d/batch=%d", workers, decodeBatchSize(b))
			}
			b.Run(name, func(b *testing.B) {
				m, err := NewWithOptions(path, Options{Workers: workers, QuantizedWeights: quantized})
				if err != nil {
					b.Fatalf("load: %v", err)
				}
				if !m.W.Quantized() && quantized {
					b.Fatal("the quantized arm kept nothing encoded")
				}
				cfg := m.Config()
				const promptLen, decodeTokens = 72, 128
				prompt := make([]int32, promptLen)
				for i := range prompt {
					prompt[i] = int32((i*7 + 1) % cfg.VocabSize)
				}
				cache, err := NewKVCache(cfg, promptLen+decodeTokens)
				if err != nil {
					b.Fatal(err)
				}

				b.ReportAllocs()
				b.ResetTimer()
				var decodeNanos int64
				for range b.N {
					if err := cache.Reset(); err != nil {
						b.Fatal(err)
					}
					if _, err := m.Prefill(cache, prompt, 0); err != nil {
						b.Fatal(err)
					}
					start := time.Now()
					for step := range decodeTokens {
						if _, err := m.Forward(cache, int(prompt[step%promptLen]), promptLen+step); err != nil {
							b.Fatal(err)
						}
					}
					decodeNanos += time.Since(start).Nanoseconds()
				}
				b.StopTimer()
				seconds := float64(decodeNanos) / 1e9
				b.ReportMetric(float64(decodeTokens*b.N)/seconds, "tok/s")
				b.ReportMetric(float64(decodeNanos)/float64(decodeTokens*b.N)/1e6, "ms/token")
			})
		}
	}
}

// BenchmarkDecodeStepQuantized is the same measurement through DecodeStep, which is how the
// engine advances a request: a single sequence is a one-row batched decode, a different kernel
// call than Forward's MatVec.
//
//	MODEL=/tmp/qwen.gguf ORBIX_BENCH_WORKERS=128 go test -run '^$' -bench BenchmarkDecodeStepQuantized -benchtime=1x -count=3 -timeout 30m ./internal/llama/
func BenchmarkDecodeStepQuantized(b *testing.B) {
	path := os.Getenv("MODEL")
	if path == "" {
		b.Skip("set MODEL to a GGUF file")
	}
	for _, workers := range benchmarkWorkers(b) {
		if workers > runtime.GOMAXPROCS(0) {
			continue
		}
		for _, quantized := range []bool{false, true} {
			name := fmt.Sprintf("float32/workers=%d/batch=%d", workers, decodeBatchSize(b))
			if quantized {
				name = fmt.Sprintf("quantized/workers=%d/batch=%d", workers, decodeBatchSize(b))
			}
			b.Run(name, func(b *testing.B) {
				m, err := NewWithOptions(path, Options{Workers: workers, QuantizedWeights: quantized})
				if err != nil {
					b.Fatalf("load: %v", err)
				}
				b.Cleanup(func() {
					if err := m.Close(); err != nil {
						b.Errorf("model Close: %v", err)
					}
				})
				cfg := m.Config()
				const decodeTokens = 128
				batch := decodeBatchSize(b)
				promptLen := 72
				if batch > 1 {
					promptLen = 8
				}
				caches := make([]Cache, batch)
				prompts := make([][]int32, batch)
				for j := range batch {
					prompts[j] = make([]int32, promptLen)
					for i := range prompts[j] {
						prompts[j][i] = int32((i*7 + j + 1) % cfg.VocabSize)
					}
				}
				for j := range caches {
					c, err := NewKVCache(cfg, promptLen+decodeTokens)
					if err != nil {
						b.Fatal(err)
					}
					caches[j] = c
				}
				stepTokens := make([]int32, batch)
				b.ReportAllocs()
				b.ResetTimer()
				var decodeNanos int64
				for range b.N {
					for j := range caches {
						if err := caches[j].Reset(); err != nil {
							b.Fatal(err)
						}
						if _, err := m.Prefill(caches[j], prompts[j], 0); err != nil {
							b.Fatal(err)
						}
					}
					start := time.Now()
					for step := range decodeTokens {
						for j := range batch {
							stepTokens[j] = prompts[j][step%promptLen]
						}
						if _, err := m.DecodeStep(caches, stepTokens); err != nil {
							b.Fatal(err)
						}
					}
					decodeNanos += time.Since(start).Nanoseconds()
				}
				b.StopTimer()
				seconds := float64(decodeNanos) / 1e9
				tokens := float64(decodeTokens * batch * b.N)
				b.ReportMetric(tokens/seconds, "tok/s")
				b.ReportMetric(float64(decodeNanos)/tokens/1e6, "ms/token")
			})
		}
		// The device arms. The selective and all-matrix arms exercise the fast projection path;
		// the GPUFull arm adds device attention/FFN when the batch fits the eight slots.
		{
			if device, ok := benchmarkGPUDevice(b); ok {
				for _, arm := range []struct {
					name           string
					all            bool
					fast           bool
					serial         bool
					fastSessionOff bool
					deviceAttn     bool
				}{
					{"quantized-gpu", false, false, false, false, false},
					{"quantized-gpu-all", true, false, false, false, false},
					{"quantized-gpu-fast", false, true, false, false, false},
					{"quantized-gpu-fast-attn", false, true, false, false, true},
					{"quantized-gpu-fast-session-off", false, true, false, true, false},
					{"quantized-gpu-fast-serial", false, true, true, false, false},
					{"quantized-gpu-fast-serial-session-off", false, true, true, true, false},
				} {
					b.Run(fmt.Sprintf("%s/workers=%d/batch=%d", arm.name, workers, decodeBatchSize(b)), func(b *testing.B) {
						benchmarkDecodeStepGPUArm(b, path, workers, device, arm.all, arm.fast, arm.serial, arm.fastSessionOff, arm.deviceAttn)
					})
				}
			}
		}
	}
}

// benchmarkDecodeStepGPUArm is one device configuration of BenchmarkDecodeStepQuantized: all
// false is the shipped selective upload, all true is the every-matrix upload the performance
// page compares against it. The metrics are the per-token rates plus the counters that prove
// which matrices ran on the device.
func benchmarkDecodeStepGPUArm(b *testing.B, path string, workers, device int, all, fast, serial, fastSessionOff, deviceAttn bool) {
	b.Helper()
	m, err := NewWithOptions(path, Options{Workers: workers, GPUDevice: &device, gpuAll: all, GPUFast: fast,
		serialAttention: serial, gpuFastSessionOff: fastSessionOff, GPUFull: deviceAttn})
	if err != nil {
		b.Fatalf("load: %v", err)
	}
	b.Cleanup(func() {
		if err := m.Close(); err != nil {
			b.Errorf("GPU model Close: %v", err)
		}
	})
	cfg := m.Config()
	const decodeTokens = 128
	batch := decodeBatchSize(b)
	promptLen := 72
	if batch > 1 {
		promptLen = 8
	}
	prompts := make([][]int32, batch)
	for j := range prompts {
		prompts[j] = make([]int32, promptLen)
		for i := range prompts[j] {
			prompts[j][i] = int32((i*7 + j + 1) % cfg.VocabSize)
		}
	}
	caches := make([]Cache, batch)
	for j := range caches {
		c, err := NewKVCache(cfg, promptLen+decodeTokens)
		if err != nil {
			b.Fatal(err)
		}
		caches[j] = c
	}
	stepTokens := make([]int32, batch)
	base, _ := m.GPUStats()
	b.ReportAllocs()
	b.ResetTimer()
	var decodeNanos int64
	for range b.N {
		for j := range caches {
			if err := caches[j].Reset(); err != nil {
				b.Fatal(err)
			}
			if _, err := m.Prefill(caches[j], prompts[j], 0); err != nil {
				b.Fatal(err)
			}
		}
		start := time.Now()
		for step := range decodeTokens {
			for j := range batch {
				stepTokens[j] = prompts[j][step%promptLen]
			}
			if _, err := m.DecodeStep(caches, stepTokens); err != nil {
				b.Fatal(err)
			}
		}
		decodeNanos += time.Since(start).Nanoseconds()
	}
	b.StopTimer()
	tokens := float64(decodeTokens * batch * b.N)
	seconds := float64(decodeNanos) / 1e9
	b.ReportMetric(tokens/seconds, "tok/s")
	b.ReportMetric(float64(decodeNanos)/tokens/1e6, "ms/token")
	stats, _ := m.GPUStats()
	b.ReportMetric(float64(stats.Matrices), "gpu-matrices")
	b.ReportMetric(float64(stats.FastMatrices), "fast-matrices")
	b.ReportMetric(float64(stats.WeightBytes+stats.FastWeightBytes)/(1<<20), "gpu-MiB")
	b.ReportMetric(float64(stats.Calls-base.Calls), "gpu-calls")
	b.ReportMetric(float64(stats.Launches-base.Launches), "gpu-kernels")
	b.ReportMetric(float64(stats.Rows-base.Rows), "gpu-rows")
	b.ReportMetric(float64(stats.DeviceNanos-base.DeviceNanos)/tokens/1e6, "gpu-ms/token")
}

// benchmarkWorkers returns the fan-out list the decode benchmarks sweep, defaulting to a small
// sweep and overridable with ORBIX_BENCH_WORKERS so a run can measure only the configuration it
// cares about without waiting for the others.
func benchmarkWorkers(b *testing.B) []int {
	spec := os.Getenv("ORBIX_BENCH_WORKERS")
	if spec == "" {
		return []int{16, 32, 128}
	}
	b.Helper()
	var out []int
	for _, field := range strings.Split(spec, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(field))
		if err != nil {
			b.Fatalf("ORBIX_BENCH_WORKERS: %v", err)
		}
		out = append(out, n)
	}
	return out
}

// benchmarkGPUDevice returns the device the GPU benchmark arm should use, and false when the
// host has no driver or device. ORBIX_CUDA_DEVICE selects the card, defaulting to 0.
func benchmarkGPUDevice(b *testing.B) (int, bool) {
	b.Helper()
	if !cuda.Available() {
		return 0, false
	}
	raw := os.Getenv("ORBIX_CUDA_DEVICE")
	if raw == "" {
		return 0, true
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 0 {
		b.Fatalf("ORBIX_CUDA_DEVICE=%q: want a non-negative integer", raw)
	}
	return n, true
}

// decodeBatchSize returns how many sequences one decode step advances. The default is one
// sequence, the shape this package's benchmark has always measured; ORBIX_BENCH_BATCH raises it
// for the batched case, where the widened kernel amortises one weight read over several rows and
// the fused path does not.
func decodeBatchSize(b *testing.B) int {
	spec := os.Getenv("ORBIX_BENCH_BATCH")
	if spec == "" {
		return 1
	}
	n, err := strconv.Atoi(spec)
	if err != nil || n < 1 {
		b.Fatalf("ORBIX_BENCH_BATCH: bad batch size %q", spec)
	}
	return n
}

// readRSS returns this process's resident set size in bytes, or 0 when the file is unavailable.
//
// /proc is Linux-specific and this file only runs on a Linux host with a real checkpoint; the
// test logs rather than asserts the value, so a platform without it produces a 0 in one log line
// instead of a failure about the measurement tool.
func readRSS(t *testing.T) int64 {
	t.Helper()
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0
	}
	for line := range strings.SplitSeq(string(data), "\n") {
		rest, ok := strings.CutPrefix(line, "VmRSS:")
		if !ok {
			continue
		}
		var kb int64
		if _, err := fmt.Sscanf(strings.TrimSpace(rest), "%d kB", &kb); err != nil {
			return 0
		}
		return kb * 1024
	}
	return 0
}

// BenchmarkPipelineParallel measures PP2/PP4 against the single-device whole-layer reference
// using the same real checkpoint. ORBIX_PP_DEVICES selects the four free devices; the batch
// comes from ORBIX_BENCH_BATCH like the other decode benchmarks.
func BenchmarkPipelineParallel(b *testing.B) {
	path := realModelPath(b)
	all := gpuParallelDevices(b, 4)
	batch := decodeBatchSize(b)
	stageCounts := []int{1, 2, 4}
	if len(all) >= 8 {
		stageCounts = append(stageCounts, 8)
	}
	for _, stages := range stageCounts {
		name := "pp1"
		devices := []int{all[3]}
		optimal := &Options{Workers: 32, GPUDevice: &devices[0], GPUFast: true, GPUFull: true}
		if stages > 1 {
			name = fmt.Sprintf("pp%d", stages)
			devices = all[:stages]
			optimal = &Options{Workers: 32, GPUFast: true, GPUFull: true, GPUDevices: devices, Parallel: "pp"}
		}
		b.Run(fmt.Sprintf("%s/batch=%d", name, batch), func(b *testing.B) {
			m, err := NewWithOptions(path, *optimal)
			if err != nil {
				b.Fatalf("load: %v", err)
			}
			b.Cleanup(func() { _ = m.Close() })
			cfg := m.Config()
			promptLen := 72
			if batch > 1 {
				promptLen = 8
			}
			prompts := make([][]int32, batch)
			for j := range prompts {
				prompts[j] = make([]int32, promptLen)
				for i := range prompts[j] {
					prompts[j][i] = int32((i*7 + j + 1) % cfg.VocabSize)
				}
			}
			caches := make([]Cache, batch)
			for j := range caches {
				c, err := NewKVCache(cfg, promptLen+128)
				if err != nil {
					b.Fatal(err)
				}
				caches[j] = c
			}
			stepTokens := make([]int32, batch)
			base, _ := m.GPUStats()
			b.ResetTimer()
			var decodeNanos int64
			for range b.N {
				for j := range caches {
					if err := caches[j].Reset(); err != nil {
						b.Fatal(err)
					}
					if _, err := m.Prefill(caches[j], prompts[j], 0); err != nil {
						b.Fatal(err)
					}
				}
				start := time.Now()
				for step := range 128 {
					for j := range batch {
						stepTokens[j] = prompts[j][step%promptLen]
					}
					if _, err := m.DecodeStep(caches, stepTokens); err != nil {
						b.Fatal(err)
					}
				}
				decodeNanos += time.Since(start).Nanoseconds()
			}
			b.StopTimer()
			tokens := float64(128 * batch * b.N)
			b.ReportMetric(tokens/(float64(decodeNanos)/1e9), "tok/s")
			b.ReportMetric(float64(decodeNanos)/tokens/1e6, "ms/token")
			stats, _ := m.GPUStats()
			b.ReportMetric(float64(stats.DeviceNanos-base.DeviceNanos)/tokens/1e6, "gpu-ms/token")
			if pp := m.PPGPUStats(); len(pp) > 0 {
				var weights int64
				for _, st := range pp {
					weights += st.FastWeightBytes
				}
				b.ReportMetric(float64(weights)/(1<<20), "weights-MiB")
			}
		})
	}
}

// TestPipelineParallelBatchMatchesSingle checks PP4's batched host-staged path against a
// single-device whole-layer reference for eight sequences. This is slower than single-stream but
// the correctness contract is the same.
func TestPipelineParallelBatchMatchesSingle(t *testing.T) {
	path := realModelPath(t)
	devices := gpuParallelDevices(t, 4)
	const batch, steps = 8, 4
	ref, err := NewWithOptions(path, Options{Workers: 32, GPUDevice: &devices[3], GPUFast: true, GPUFull: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	cfg := ref.Config()
	prompts := make([][]int32, batch)
	for j := range prompts {
		prompts[j] = make([]int32, 8)
		for i := range prompts[j] {
			prompts[j][i] = int32((i*11 + j*7 + 1) % cfg.VocabSize)
		}
	}
	mkCaches := func() []Cache {
		caches := make([]Cache, batch)
		for j := range caches {
			c, err := NewKVCache(cfg, 32)
			if err != nil {
				t.Fatal(err)
			}
			caches[j] = c
		}
		return caches
	}
	fc := mkCaches()
	for j := range fc {
		if _, err := ref.Prefill(fc[j], prompts[j], 0); err != nil {
			t.Fatalf("reference prefill %d: %v", j, err)
		}
	}
	tokens := make([]int32, batch)
	for j := range tokens {
		tokens[j] = int32((j*7 + 3) % cfg.VocabSize)
	}
	var refLogits [][]float32
	for step := range steps {
		out, err := ref.DecodeStep(fc, tokens)
		if err != nil {
			t.Fatalf("reference step %d: %v", step, err)
		}
		if step == 0 {
			refLogits = make([][]float32, steps)
		}
		refLogits[step] = append([]float32(nil), out...)
		for j := range tokens {
			tokens[j] = argmax(out[j*cfg.VocabSize : (j+1)*cfg.VocabSize])
		}
	}
	if err := ref.Close(); err != nil {
		t.Fatalf("reference Close: %v", err)
	}

	pp, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true, GPUFull: true,
		GPUDevices: devices, Parallel: "pp"})
	if err != nil {
		t.Fatalf("PP load: %v", err)
	}
	t.Cleanup(func() { _ = pp.Close() })
	pc := mkCaches()
	for j := range pc {
		if _, err := pp.Prefill(pc[j], prompts[j], 0); err != nil {
			t.Fatalf("PP prefill %d: %v", j, err)
		}
	}
	tokens = tokens[:0]
	for j := range batch {
		tokens = append(tokens, int32((j*7+3)%cfg.VocabSize))
	}
	for step := range steps {
		out, err := pp.DecodeStep(pc, tokens)
		if err != nil {
			t.Fatalf("PP step %d: %v", step, err)
		}
		for j := range batch {
			want := refLogits[step][j*cfg.VocabSize : (j+1)*cfg.VocabSize]
			got := out[j*cfg.VocabSize : (j+1)*cfg.VocabSize]
			compareLogits(t, fmt.Sprintf("PP4 batch8 step %d seq %d", step, j), want, got)
			if argmax(want) != argmax(got) {
				t.Fatalf("PP4 batch8 step %d seq %d greedy differs", step, j)
			}
			tokens[j] = argmax(want)
		}
	}
}

// TestTensorParallelMatchesSingle compares TP2/TP4 (q-head and FFN shards, plus the KV-head and
// lm_head shards when NCCL is present) with the single-device whole-layer reference on real
// weights; the o and FFN partials are reduced.
func TestTensorParallelMatchesSingle(t *testing.T) {
	path := realModelPath(t)
	all := gpuParallelDevices(t, 4)
	refDev := all[3]
	ref, err := NewWithOptions(path, Options{Workers: 32, GPUDevice: &refDev, GPUFast: true, GPUFull: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	cfg := ref.Config()
	prompt := make([]int32, 16)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	rc, err := NewKVCache(cfg, 32)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ref.Prefill(rc, prompt, 0); err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	refLogits := make([][]float32, 8)
	token := int32(5)
	for step := range 8 {
		out, err := ref.DecodeStep([]Cache{rc}, []int32{token})
		if err != nil {
			t.Fatalf("reference step %d: %v", step, err)
		}
		refLogits[step] = append([]float32(nil), out...)
		token = argmax(out)
	}
	if err := ref.Close(); err != nil {
		t.Fatalf("reference Close: %v", err)
	}

	rankCounts := []int{2, 4}
	if len(all) >= 8 {
		rankCounts = append(rankCounts, 8)
	}
	for _, ranks := range rankCounts {
		t.Run(fmt.Sprintf("tp%d", ranks), func(t *testing.T) {
			devices := all[:ranks]
			m, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true, GPUFull: true,
				GPUDevices: devices, Parallel: "tp"})
			if err != nil {
				t.Fatalf("TP load: %v", err)
			}
			t.Cleanup(func() { _ = m.Close() })
			if widths := m.TPWidths(); len(widths) != ranks {
				t.Fatalf("%d TP widths for %d ranks", len(widths), ranks)
			}
			heads := m.TPHeads()
			if len(heads) != ranks {
				t.Fatalf("%d TP head counts for %d ranks", len(heads), ranks)
			}
			wantHeads := []int{7, 7}
			if ranks == 4 {
				wantHeads = []int{4, 4, 3, 3}
				if nccl.Available() {
					wantHeads = []int{4, 3, 4, 3}
				}
			}
			if ranks == 8 {
				wantHeads = []int{2, 2, 2, 2, 2, 2, 1, 1}
				if nccl.Available() {
					wantHeads = []int{2, 2, 2, 1, 2, 2, 2, 1}
				}
			}
			for i := range wantHeads {
				if heads[i] != wantHeads[i] {
					t.Fatalf("TP%d head split %v, want %v", ranks, heads, wantHeads)
				}
			}
			if got := m.TPKVSharded(); got != nccl.Available() {
				t.Fatalf("TP%d KV sharded = %v, want %v (NCCL availability)", ranks, got, nccl.Available())
			}
			cache, err := NewKVCache(cfg, 32)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := m.Prefill(cache, prompt, 0); err != nil {
				t.Fatalf("TP prefill: %v", err)
			}
			token := int32(5)
			for step := range 8 {
				out, err := m.DecodeStep([]Cache{cache}, []int32{token})
				if err != nil {
					t.Fatalf("TP step %d: %v", step, err)
				}
				compareLogits(t, fmt.Sprintf("TP%d step %d", ranks, step), refLogits[step], out)
				if argmax(out) != argmax(refLogits[step]) {
					t.Fatalf("TP%d step %d greedy differs", ranks, step)
				}
				token = argmax(out)
			}
			calls, bytes := m.TPAllReduce()
			t.Logf("TP%d widths %v, all-reduce %d calls / %d bytes", ranks, m.TPWidths(), calls, bytes)
		})
	}
}

// TestTensorParallelPrefillLongPrompt checks the TP prefill path against the single-device
// whole-layer prefill at prompts from one attention tile to the full 4k context. Each TP rank
// shards the q heads and the FFN and all-reduces the o and FFN partials per layer. The device
// counters distinguish this path from the old CPU prefill plus KV upload, which leaves them
// untouched.
func TestTensorParallelPrefillLongPrompt(t *testing.T) {
	path := realModelPath(t)
	all := gpuParallelDevices(t, 4)
	refDev := all[3]
	ref, err := NewWithOptions(path, Options{Workers: 32, GPUDevice: &refDev, GPUFast: true, GPUFull: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	cfg := ref.Config()
	type reference struct {
		prefill []float32
		steps   [][]float32
	}
	want := make(map[int]reference)
	refTime := make(map[int]time.Duration)
	const decodeSteps = 8
	prompts := make(map[int][]int32)
	for _, n := range []int{64, 512, 4096} {
		prompts[n] = make([]int32, n)
		for i := range prompts[n] {
			prompts[n][i] = int32((i*7 + 3) % cfg.VocabSize)
		}
		cache, err := NewKVCache(cfg, n+decodeSteps)
		if err != nil {
			t.Fatal(err)
		}
		start := time.Now()
		out, err := ref.Prefill(cache, prompts[n], 0)
		if err != nil {
			t.Fatalf("reference prefill %d: %v", n, err)
		}
		refTime[n] = time.Since(start)
		r := reference{prefill: append([]float32(nil), out...)}
		token := argmax(out)
		for step := range decodeSteps {
			out, err := ref.DecodeStep([]Cache{cache}, []int32{token})
			if err != nil {
				t.Fatalf("reference %d step %d: %v", n, step, err)
			}
			r.steps = append(r.steps, append([]float32(nil), out...))
			token = argmax(out)
		}
		want[n] = r
		if err := cache.Reset(); err != nil {
			t.Fatal(err)
		}
	}
	if err := ref.Close(); err != nil {
		t.Fatalf("reference Close: %v", err)
	}

	rankCounts := []int{2, 4}
	if len(all) >= 8 {
		rankCounts = append(rankCounts, 8)
	}
	for _, ranks := range rankCounts {
		t.Run(fmt.Sprintf("tp%d", ranks), func(t *testing.T) {
			m, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true, GPUFull: true,
				GPUDevices: all[:ranks], Parallel: "tp"})
			if err != nil {
				t.Fatalf("TP load: %v", err)
			}
			t.Cleanup(func() { _ = m.Close() })
			if got := m.TPHeads(); len(got) != ranks {
				t.Fatalf("%d head counts for %d ranks", len(got), ranks)
			}
			for _, n := range []int{64, 512, 4096} {
				cache, err := NewKVCache(cfg, n+decodeSteps)
				if err != nil {
					t.Fatal(err)
				}
				before := m.TPGPUStats()
				start := time.Now()
				got, err := m.Prefill(cache, prompts[n], 0)
				took := time.Since(start)
				if err != nil {
					t.Fatalf("TP%d prefill %d: %v", ranks, n, err)
				}
				after := m.TPGPUStats()
				for r := range after {
					calls := after[r].Calls - before[r].Calls
					rows := after[r].Rows - before[r].Rows
					if calls == 0 || rows < uint64(n*cfg.Layers) {
						t.Fatalf("TP%d prefill %d: rank %d counters calls+%d rows+%d, want a device prefill of %d rows",
							ranks, n, r, calls, rows, n*cfg.Layers)
					}
				}
				compareLogits(t, fmt.Sprintf("TP%d prefill %d", ranks, n), want[n].prefill, got)
				t.Logf("TP%d prompt %d: prefill %v, single GPU %v", ranks, n, took, refTime[n])
				token := argmax(got)
				for step := range decodeSteps {
					out, err := m.DecodeStep([]Cache{cache}, []int32{token})
					if err != nil {
						t.Fatalf("TP%d prefill %d step %d: %v", ranks, n, step, err)
					}
					compareLogits(t, fmt.Sprintf("TP%d prefill %d step %d", ranks, n, step), want[n].steps[step], out)
					if argmax(out) != argmax(want[n].steps[step]) {
						t.Fatalf("TP%d prefill %d step %d greedy differs", ranks, n, step)
					}
					token = argmax(out)
				}
				if err := cache.Reset(); err != nil {
					t.Fatal(err)
				}
			}
		})
	}
}

// TestDevicePrefixCacheUploadsKV checks the host/device split when prefix reuse is on. The prefix
// index shares host KV blocks, while device prefill writes only the device copy: a cache with an
// index must take the CPU prefill path and upload, both for a partial pass and for the whole-prompt
// hit that only runs the last position. Without that, the first request fails when it publishes a
// block it never allocated, and a reused prompt decodes from an empty device slot.
func TestDevicePrefixCacheUploadsKV(t *testing.T) {
	path := realModelPath(t)
	cpu, err := NewWithOptions(path, Options{Workers: 32})
	if err != nil {
		t.Fatalf("CPU load: %v", err)
	}
	cfg := cpu.Config()
	const promptLen, decodeSteps = 32, 4
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32((i*11 + 3) % cfg.VocabSize)
	}
	refCache, err := NewKVCache(cfg, promptLen+decodeSteps)
	if err != nil {
		t.Fatal(err)
	}
	want, err := cpu.Prefill(refCache, prompt, 0)
	if err != nil {
		t.Fatalf("CPU prefill: %v", err)
	}
	wantSteps := make([][]float32, decodeSteps)
	token := argmax(want)
	for step := range decodeSteps {
		out, err := cpu.DecodeStep([]Cache{refCache}, []int32{token})
		if err != nil {
			t.Fatalf("CPU step %d: %v", step, err)
		}
		wantSteps[step] = append([]float32(nil), out...)
		token = argmax(out)
	}
	if err := cpu.Close(); err != nil {
		t.Fatalf("CPU Close: %v", err)
	}

	all := gpuParallelDevices(t, 4)
	modes := []struct {
		name string
		opts Options
	}{
		{"single", Options{Workers: 32, GPUDevice: &all[0], GPUFast: true, GPUFull: true}},
		{"tp2", Options{Workers: 32, GPUDevices: all[:2], Parallel: "tp", GPUFast: true, GPUFull: true}},
		{"tp4", Options{Workers: 32, GPUDevices: all[:4], Parallel: "tp", GPUFast: true, GPUFull: true}},
	}
	for _, tc := range modes {
		t.Run(tc.name, func(t *testing.T) {
			m, err := NewWithOptions(path, tc.opts)
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			t.Cleanup(func() { _ = m.Close() })
			pool, err := NewBlockPool(cfg, BlockPoolOptions{Blocks: 64, BlockSize: 4})
			if err != nil {
				t.Fatalf("block pool: %v", err)
			}
			pool.EnablePrefixCache()
			run := func(what string, cache *PagedKVCache, reused int) {
				t.Helper()
				got, err := m.PrefillWithPrefix(cache, prompt, 0)
				if err != nil {
					t.Fatalf("%s prefill: %v", what, err)
				}
				if n := cache.ReusedPositions(); n != reused {
					t.Fatalf("%s reused %d positions, want %d", what, n, reused)
				}
				compareLogits(t, what+" prefill", want, got)
				token := argmax(want)
				for step := range decodeSteps {
					out, err := m.DecodeStep([]Cache{cache}, []int32{token})
					if err != nil {
						t.Fatalf("%s step %d: %v", what, step, err)
					}
					compareLogits(t, fmt.Sprintf("%s step %d", what, step), wantSteps[step], out)
					if argmax(out) != argmax(wantSteps[step]) {
						t.Fatalf("%s step %d greedy differs", what, step)
					}
					token = argmax(out)
				}
			}
			run("first", pool.New(), 0)
			run("cached", pool.New(), promptLen)
		})
	}
}

// BenchmarkTensorParallel measures TP1/TP2/TP4 decode throughput. The decode path shards q heads
// and the FFN and reduces both partials; a batch step groups each layer's partial across the
// sequences into one all-reduce, so its amortized call count falls with the batch. With NCCL the
// ranks also split lm_head by vocabulary and KV by head.
func BenchmarkTensorParallel(b *testing.B) {
	path := realModelPath(b)
	all := gpuParallelDevices(b, 4)
	batch := decodeBatchSize(b)
	rankCounts := []int{1, 2, 4}
	if len(all) >= 8 {
		rankCounts = append(rankCounts, 8)
	}
	for _, ranks := range rankCounts {
		name := fmt.Sprintf("tp%d", ranks)
		devices := all[:ranks]
		opts := &Options{Workers: 32, GPUFast: true, GPUFull: true}
		if ranks == 1 {
			opts.GPUDevice = &devices[0]
		} else {
			opts.GPUDevices = devices
			opts.Parallel = "tp"
		}
		b.Run(fmt.Sprintf("%s/batch=%d", name, batch), func(b *testing.B) {
			m, err := NewWithOptions(path, *opts)
			if err != nil {
				b.Fatalf("load: %v", err)
			}
			b.Cleanup(func() { _ = m.Close() })
			cfg := m.Config()
			promptLen := 72
			if batch > 1 {
				promptLen = 8
			}
			prompts := make([][]int32, batch)
			for j := range prompts {
				prompts[j] = make([]int32, promptLen)
				for i := range prompts[j] {
					prompts[j][i] = int32((i*7 + j + 1) % cfg.VocabSize)
				}
			}
			caches := make([]Cache, batch)
			for j := range caches {
				c, err := NewKVCache(cfg, promptLen+128)
				if err != nil {
					b.Fatal(err)
				}
				caches[j] = c
			}
			stepTokens := make([]int32, batch)
			base, _ := m.GPUStats()
			b.ResetTimer()
			var decodeNanos int64
			for range b.N {
				for j := range caches {
					if err := caches[j].Reset(); err != nil {
						b.Fatal(err)
					}
					if _, err := m.Prefill(caches[j], prompts[j], 0); err != nil {
						b.Fatal(err)
					}
				}
				start := time.Now()
				for step := range 128 {
					for j := range batch {
						stepTokens[j] = prompts[j][step%promptLen]
					}
					if _, err := m.DecodeStep(caches, stepTokens); err != nil {
						b.Fatal(err)
					}
				}
				decodeNanos += time.Since(start).Nanoseconds()
			}
			b.StopTimer()
			tokens := float64(128 * batch * b.N)
			b.ReportMetric(tokens/(float64(decodeNanos)/1e9), "tok/s")
			b.ReportMetric(float64(decodeNanos)/tokens/1e6, "ms/token")
			stats, _ := m.GPUStats()
			b.ReportMetric(float64(stats.DeviceNanos-base.DeviceNanos)/tokens/1e6, "gpu-ms/token")
			if tp := m.TPGPUStats(); len(tp) > 0 {
				var weights int64
				for _, st := range tp {
					weights += st.FastWeightBytes
				}
				b.ReportMetric(float64(weights)/(1<<20), "weights-MiB")
				calls, bytes := m.TPAllReduce()
				b.ReportMetric(float64(calls)/tokens, "allreduce-calls/token")
				b.ReportMetric(float64(bytes)/tokens, "allreduce-B/token")
			}
		})
	}
}

// TestTensorParallelBatchMatchesSingle checks the TP4 batched path against a single device for
// eight sequences. Two steps are enough to catch a wrong shard/all-reduce while keeping the
// test's six contexts and nine models manageable.
func TestTensorParallelBatchMatchesSingle(t *testing.T) {
	path := realModelPath(t)
	devices := gpuParallelDevices(t, 4)
	const batch = 8
	ref, err := NewWithOptions(path, Options{Workers: 32, GPUDevice: &devices[3], GPUFast: true, GPUFull: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	cfg := ref.Config()
	prompts := make([][]int32, batch)
	for j := range prompts {
		prompts[j] = make([]int32, 8)
		for i := range prompts[j] {
			prompts[j][i] = int32((i*11 + j*7 + 1) % cfg.VocabSize)
		}
	}
	mk := func() []Cache {
		c := make([]Cache, batch)
		for j := range c {
			x, err := NewKVCache(cfg, 32)
			if err != nil {
				t.Fatal(err)
			}
			c[j] = x
		}
		return c
	}
	fc := mk()
	for j := range fc {
		if _, err := ref.Prefill(fc[j], prompts[j], 0); err != nil {
			t.Fatalf("reference prefill %d: %v", j, err)
		}
	}
	tokens := make([]int32, batch)
	for j := range tokens {
		tokens[j] = int32((j*7 + 3) % cfg.VocabSize)
	}
	var refLogits [][]float32
	for step := range 2 {
		out, err := ref.DecodeStep(fc, tokens)
		if err != nil {
			t.Fatalf("reference step %d: %v", step, err)
		}
		if step == 0 {
			refLogits = make([][]float32, 2)
		}
		refLogits[step] = append([]float32(nil), out...)
		for j := range tokens {
			tokens[j] = argmax(out[j*cfg.VocabSize : (j+1)*cfg.VocabSize])
		}
	}
	if err := ref.Close(); err != nil {
		t.Fatalf("reference Close: %v", err)
	}
	tp, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true, GPUFull: true,
		GPUDevices: devices, Parallel: "tp"})
	if err != nil {
		t.Fatalf("TP load: %v", err)
	}
	t.Cleanup(func() { _ = tp.Close() })
	pc := mk()
	for j := range pc {
		if _, err := tp.Prefill(pc[j], prompts[j], 0); err != nil {
			t.Fatalf("TP prefill %d: %v", j, err)
		}
	}
	tokens = tokens[:0]
	for j := range batch {
		tokens = append(tokens, int32((j*7+3)%cfg.VocabSize))
	}
	for step := range 2 {
		out, err := tp.DecodeStep(pc, tokens)
		if err != nil {
			t.Fatalf("TP step %d: %v", step, err)
		}
		for j := range batch {
			want := refLogits[step][j*cfg.VocabSize : (j+1)*cfg.VocabSize]
			got := out[j*cfg.VocabSize : (j+1)*cfg.VocabSize]
			compareLogits(t, fmt.Sprintf("TP4 batch8 step %d seq %d", step, j), want, got)
			if argmax(want) != argmax(got) {
				t.Fatalf("TP4 batch8 step %d seq %d greedy differs", step, j)
			}
			tokens[j] = argmax(want)
		}
	}
}

// TestPipelineParallelBatch2And4MatchSingle covers the smaller pipeline batches; batch8 has its
// own test because its pipeline is fuller.
func TestPipelineParallelBatch2And4MatchSingle(t *testing.T) {
	path := realModelPath(t)
	devices := gpuParallelDevices(t, 4)
	for _, batch := range []int{2, 4} {
		t.Run(fmt.Sprintf("batch=%d", batch), func(t *testing.T) {
			refDev := devices[3]
			ref, err := NewWithOptions(path, Options{Workers: 32, GPUDevice: &refDev, GPUFast: true, GPUFull: true})
			if err != nil {
				t.Fatalf("reference load: %v", err)
			}
			cfg := ref.Config()
			prompts := make([][]int32, batch)
			for j := range prompts {
				prompts[j] = make([]int32, 8)
				for i := range prompts[j] {
					prompts[j][i] = int32((i*13 + j*5 + 1) % cfg.VocabSize)
				}
			}
			mk := func() []Cache {
				c := make([]Cache, batch)
				for j := range c {
					x, err := NewKVCache(cfg, 32)
					if err != nil {
						t.Fatal(err)
					}
					c[j] = x
				}
				return c
			}
			fc := mk()
			for j := range fc {
				if _, err := ref.Prefill(fc[j], prompts[j], 0); err != nil {
					t.Fatalf("reference prefill %d: %v", j, err)
				}
			}
			tokens := make([]int32, batch)
			for j := range tokens {
				tokens[j] = int32((j*11 + 3) % cfg.VocabSize)
			}
			var want [][]float32
			for step := range 3 {
				out, err := ref.DecodeStep(fc, tokens)
				if err != nil {
					t.Fatalf("reference step %d: %v", step, err)
				}
				if step == 0 {
					want = make([][]float32, 3)
				}
				want[step] = append([]float32(nil), out...)
				for j := range tokens {
					tokens[j] = argmax(out[j*cfg.VocabSize : (j+1)*cfg.VocabSize])
				}
			}
			if err := ref.Close(); err != nil {
				t.Fatal(err)
			}
			pp, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true, GPUFull: true,
				GPUDevices: devices, Parallel: "pp"})
			if err != nil {
				t.Fatalf("PP load: %v", err)
			}
			t.Cleanup(func() { _ = pp.Close() })
			pc := mk()
			for j := range pc {
				if _, err := pp.Prefill(pc[j], prompts[j], 0); err != nil {
					t.Fatalf("PP prefill %d: %v", j, err)
				}
			}
			tokens = tokens[:0]
			for j := range batch {
				tokens = append(tokens, int32((j*11+3)%cfg.VocabSize))
			}
			for step := range 3 {
				out, err := pp.DecodeStep(pc, tokens)
				if err != nil {
					t.Fatalf("PP step %d: %v", step, err)
				}
				for j := range batch {
					w := want[step][j*cfg.VocabSize : (j+1)*cfg.VocabSize]
					g := out[j*cfg.VocabSize : (j+1)*cfg.VocabSize]
					compareLogits(t, fmt.Sprintf("PP4 batch%d step %d seq %d", batch, step, j), w, g)
					if argmax(w) != argmax(g) {
						t.Fatalf("PP4 batch%d step %d seq %d greedy differs", batch, step, j)
					}
					tokens[j] = argmax(w)
				}
			}
		})
	}
}

// TestTensorParallelBatch2MatchesSingle covers the small-batch NCCL path for TP2 and TP4.
func TestTensorParallelBatch2MatchesSingle(t *testing.T) {
	path := realModelPath(t)
	devices := gpuParallelDevices(t, 4)
	const batch = 2
	refDev := devices[3]
	ref, err := NewWithOptions(path, Options{Workers: 32, GPUDevice: &refDev, GPUFast: true, GPUFull: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	cfg := ref.Config()
	prompts := make([][]int32, batch)
	for j := range prompts {
		prompts[j] = make([]int32, 8)
		for i := range prompts[j] {
			prompts[j][i] = int32((i*17 + j*3 + 1) % cfg.VocabSize)
		}
	}
	mk := func() []Cache {
		c := make([]Cache, batch)
		for j := range c {
			x, err := NewKVCache(cfg, 32)
			if err != nil {
				t.Fatal(err)
			}
			c[j] = x
		}
		return c
	}
	fc := mk()
	for j := range fc {
		if _, err := ref.Prefill(fc[j], prompts[j], 0); err != nil {
			t.Fatalf("reference prefill %d: %v", j, err)
		}
	}
	tokens := []int32{3, 5}
	var want [][]float32
	for step := range 3 {
		out, err := ref.DecodeStep(fc, tokens)
		if err != nil {
			t.Fatalf("reference step %d: %v", step, err)
		}
		if step == 0 {
			want = make([][]float32, 3)
		}
		want[step] = append([]float32(nil), out...)
		for j := range tokens {
			tokens[j] = argmax(out[j*cfg.VocabSize : (j+1)*cfg.VocabSize])
		}
	}
	if err := ref.Close(); err != nil {
		t.Fatal(err)
	}
	rankCounts := []int{2, 4}
	if len(devices) >= 8 {
		rankCounts = append(rankCounts, 8)
	}
	for _, ranks := range rankCounts {
		t.Run(fmt.Sprintf("tp%d", ranks), func(t *testing.T) {
			m, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true, GPUFull: true,
				GPUDevices: devices[:ranks], Parallel: "tp"})
			if err != nil {
				t.Fatalf("TP load: %v", err)
			}
			t.Cleanup(func() { _ = m.Close() })
			pc := mk()
			for j := range pc {
				if _, err := m.Prefill(pc[j], prompts[j], 0); err != nil {
					t.Fatalf("TP prefill %d: %v", j, err)
				}
			}
			tokens := []int32{3, 5}
			for step := range 3 {
				out, err := m.DecodeStep(pc, tokens)
				if err != nil {
					t.Fatalf("TP step %d: %v", step, err)
				}
				for j := range batch {
					w := want[step][j*cfg.VocabSize : (j+1)*cfg.VocabSize]
					g := out[j*cfg.VocabSize : (j+1)*cfg.VocabSize]
					compareLogits(t, fmt.Sprintf("TP%d batch2 step %d seq %d", ranks, step, j), w, g)
					if argmax(w) != argmax(g) {
						t.Fatalf("TP%d batch2 step %d seq %d greedy differs", ranks, step, j)
					}
					tokens[j] = argmax(w)
				}
			}
		})
	}
}

// TestExpertParallelMatchesCPU loads the TinyMixtral Q8_0 checkpoint, compares its expert-parallel
// decode against the quantized CPU path, and checks the routing split is two experts per rank.
func TestExpertParallelMatchesCPU(t *testing.T) {
	path := os.Getenv("ORBIX_EP_MODEL")
	if path == "" {
		t.Skip("set ORBIX_EP_MODEL to run the TinyMixtral expert-parallel comparison")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("TinyMixtral checkpoint %s is not present: %v", path, err)
	}
	devices := gpuParallelDevices(t, 2)[:2]
	ref, err := NewWithOptions(path, Options{Workers: 32, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("CPU reference load: %v", err)
	}
	cfg := ref.Config()
	if cfg.Experts != 4 || cfg.ExpertUsed != 2 {
		t.Fatalf("TinyMixtral config Experts=%d ExpertUsed=%d, want 4/2", cfg.Experts, cfg.ExpertUsed)
	}
	prompt := make([]int32, 16)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	rc, err := NewKVCache(cfg, 32)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ref.Prefill(rc, prompt, 0); err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	refLogits := make([][]float32, 8)
	token := int32(5)
	for step := range 8 {
		out, err := ref.DecodeStep([]Cache{rc}, []int32{token})
		if err != nil {
			t.Fatalf("reference step %d: %v", step, err)
		}
		refLogits[step] = append([]float32(nil), out...)
		token = argmax(out)
	}
	if err := ref.Close(); err != nil {
		t.Fatalf("reference Close: %v", err)
	}

	ep, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true,
		GPUDevices: devices, Parallel: "ep"})
	if err != nil {
		t.Fatalf("EP load: %v", err)
	}
	t.Cleanup(func() { _ = ep.Close() })
	if got := ep.EPExperts(); len(got) != 2 || len(got[0]) != 2 || len(got[1]) != 2 {
		t.Fatalf("EP expert split = %v, want two experts per rank", got)
	}
	cache, err := NewKVCache(cfg, 32)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ep.Prefill(cache, prompt, 0); err != nil {
		t.Fatalf("EP prefill: %v", err)
	}
	token = 5
	for step := range 8 {
		out, err := ep.DecodeStep([]Cache{cache}, []int32{token})
		if err != nil {
			t.Fatalf("EP step %d: %v", step, err)
		}
		compareLogits(t, fmt.Sprintf("EP step %d", step), refLogits[step], out)
		if argmax(out) != argmax(refLogits[step]) {
			t.Fatalf("EP step %d greedy differs", step)
		}
		token = argmax(out)
	}
}

// TestExpertParallelBatchMatchesCPU checks the EP expert exchange for eight sequences against the
// quantized CPU reference.
func TestExpertParallelBatchMatchesCPU(t *testing.T) {
	path := os.Getenv("ORBIX_EP_MODEL")
	if path == "" {
		t.Skip("set ORBIX_EP_MODEL to run the TinyMixtral expert-parallel comparison")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("TinyMixtral checkpoint %s is not present: %v", path, err)
	}
	devices := gpuParallelDevices(t, 2)[:2]
	const batch, steps = 8, 3
	ref, err := NewWithOptions(path, Options{Workers: 32, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("CPU reference load: %v", err)
	}
	cfg := ref.Config()
	prompts := make([][]int32, batch)
	for j := range prompts {
		prompts[j] = make([]int32, 8)
		for i := range prompts[j] {
			prompts[j][i] = int32((i*11 + j*7 + 1) % cfg.VocabSize)
		}
	}
	mk := func() []Cache {
		c := make([]Cache, batch)
		for j := range c {
			x, err := NewKVCache(cfg, 32)
			if err != nil {
				t.Fatal(err)
			}
			c[j] = x
		}
		return c
	}
	fc := mk()
	for j := range fc {
		if _, err := ref.Prefill(fc[j], prompts[j], 0); err != nil {
			t.Fatalf("reference prefill %d: %v", j, err)
		}
	}
	tokens := make([]int32, batch)
	for j := range tokens {
		tokens[j] = int32((j*13 + 3) % cfg.VocabSize)
	}
	var want [][]float32
	for step := range steps {
		out, err := ref.DecodeStep(fc, tokens)
		if err != nil {
			t.Fatalf("reference step %d: %v", step, err)
		}
		if step == 0 {
			want = make([][]float32, steps)
		}
		want[step] = append([]float32(nil), out...)
		for j := range tokens {
			tokens[j] = argmax(out[j*cfg.VocabSize : (j+1)*cfg.VocabSize])
		}
	}
	if err := ref.Close(); err != nil {
		t.Fatal(err)
	}
	ep, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true,
		GPUDevices: devices, Parallel: "ep"})
	if err != nil {
		t.Fatalf("EP load: %v", err)
	}
	t.Cleanup(func() { _ = ep.Close() })
	pc := mk()
	for j := range pc {
		if _, err := ep.Prefill(pc[j], prompts[j], 0); err != nil {
			t.Fatalf("EP prefill %d: %v", j, err)
		}
	}
	tokens = tokens[:0]
	for j := range batch {
		tokens = append(tokens, int32((j*13+3)%cfg.VocabSize))
	}
	for step := range steps {
		out, err := ep.DecodeStep(pc, tokens)
		if err != nil {
			t.Fatalf("EP step %d: %v", step, err)
		}
		for j := range batch {
			w := want[step][j*cfg.VocabSize : (j+1)*cfg.VocabSize]
			g := out[j*cfg.VocabSize : (j+1)*cfg.VocabSize]
			compareLogits(t, fmt.Sprintf("EP batch8 step %d seq %d", step, j), w, g)
			if argmax(w) != argmax(g) {
				t.Fatalf("EP batch8 step %d seq %d greedy differs", step, j)
			}
			tokens[j] = argmax(w)
		}
	}
}

// BenchmarkExpertParallel compares the quantized CPU reference with EP2 across the two batch
// shapes the task asks for. The numbers are a measurement record, not a speed claim: attention
// and its KV stay on the CPU, router selection and sampling remain on the CPU, and the expert
// exchange is point-to-point rank 0 links.
func BenchmarkExpertParallel(b *testing.B) {
	path := os.Getenv("ORBIX_EP_MODEL")
	if path == "" {
		b.Skip("set ORBIX_EP_MODEL to run the TinyMixtral expert-parallel benchmark")
	}
	if _, err := os.Stat(path); err != nil {
		b.Skipf("TinyMixtral checkpoint %s is not present: %v", path, err)
	}
	devices := gpuParallelDevices(b, 2)[:2]
	batch := decodeBatchSize(b)
	for _, mode := range []string{"cpu", "ep2"} {
		b.Run(fmt.Sprintf("%s/batch=%d", mode, batch), func(b *testing.B) {
			opts := Options{Workers: 32, QuantizedWeights: true}
			if mode == "ep2" {
				opts.GPUFast = true
				opts.GPUDevices = devices
				opts.Parallel = "ep"
			}
			m, err := NewWithOptions(path, opts)
			if err != nil {
				b.Fatalf("load: %v", err)
			}
			b.Cleanup(func() { _ = m.Close() })
			cfg := m.Config()
			promptLen := 16
			prompts := make([][]int32, batch)
			for j := range prompts {
				prompts[j] = make([]int32, promptLen)
				for i := range prompts[j] {
					prompts[j][i] = int32((i*7 + j + 1) % cfg.VocabSize)
				}
			}
			caches := make([]Cache, batch)
			for j := range caches {
				c, err := NewKVCache(cfg, promptLen+128)
				if err != nil {
					b.Fatal(err)
				}
				caches[j] = c
			}
			stepTokens := make([]int32, batch)
			base, _ := m.GPUStats()
			b.ResetTimer()
			var decodeNanos int64
			for range b.N {
				for j := range caches {
					if err := caches[j].Reset(); err != nil {
						b.Fatal(err)
					}
					if _, err := m.Prefill(caches[j], prompts[j], 0); err != nil {
						b.Fatal(err)
					}
				}
				start := time.Now()
				for step := range 64 {
					for j := range batch {
						stepTokens[j] = prompts[j][step%promptLen]
					}
					if _, err := m.DecodeStep(caches, stepTokens); err != nil {
						b.Fatal(err)
					}
				}
				decodeNanos += time.Since(start).Nanoseconds()
			}
			b.StopTimer()
			tokens := float64(64 * batch * b.N)
			b.ReportMetric(tokens/(float64(decodeNanos)/1e9), "tok/s")
			b.ReportMetric(float64(decodeNanos)/tokens/1e6, "ms/token")
			stats, _ := m.GPUStats()
			b.ReportMetric(float64(stats.DeviceNanos-base.DeviceNanos)/tokens/1e6, "gpu-ms/token")
		})
	}
}

// TestDecodeContextParallelLongPrompt checks DCP2's KV-head split on Qwen2.5-0.5B at long prompt
// lengths. Both prefills run on the device; the decode attention keeps one KV head per rank and
// all-reduces the o partial over NCCL.
func TestDecodeContextParallelLongPrompt(t *testing.T) {
	path := realModelPath(t)
	devices := gpuParallelDevices(t, 2)[:2]
	ref, err := NewWithOptions(path, Options{Workers: 32, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("CPU reference load: %v", err)
	}
	cfg := ref.Config()
	if cfg.KVHeads != 2 || cfg.Heads != 14 {
		t.Fatalf("DCP2 test expects 14 q / 2 KV heads, got %d/%d", cfg.Heads, cfg.KVHeads)
	}
	for _, promptLen := range []int{64, 4096, 8192} {
		t.Run(fmt.Sprintf("prompt=%d", promptLen), func(t *testing.T) {
			refCache, err := NewKVCache(cfg, promptLen+16)
			if err != nil {
				t.Fatal(err)
			}
			prompt := make([]int32, promptLen)
			for i := range prompt {
				prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
			}
			start := time.Now()
			if _, err := ref.Prefill(refCache, prompt, 0); err != nil {
				t.Fatalf("reference prefill: %v", err)
			}
			t.Logf("CPU prefill %d: %v", promptLen, time.Since(start))
			const decodeSteps = 8
			refLogits := make([][]float32, decodeSteps)
			token := int32(5)
			for step := range decodeSteps {
				out, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
				if err != nil {
					t.Fatalf("reference step %d: %v", step, err)
				}
				refLogits[step] = append([]float32(nil), out...)
				token = argmax(out)
			}
			dcp, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true, GPUFull: true,
				GPUDevices: devices, Parallel: "dcp"})
			if err != nil {
				t.Fatalf("DCP load: %v", err)
			}
			t.Cleanup(func() { _ = dcp.Close() })
			q, kv := dcp.DCPHeads()
			if q != 7 || kv != 1 {
				t.Fatalf("DCP heads = %d q / %d kv, want 7/1", q, kv)
			}
			cache, err := NewKVCache(cfg, promptLen+16)
			if err != nil {
				t.Fatal(err)
			}
			start = time.Now()
			if _, err := dcp.Prefill(cache, prompt, 0); err != nil {
				t.Fatalf("DCP prefill: %v", err)
			}
			t.Logf("DCP prefill %d: %v", promptLen, time.Since(start))
			token = 5
			start = time.Now()
			for step := range decodeSteps {
				out, err := dcp.DecodeStep([]Cache{cache}, []int32{token})
				if err != nil {
					t.Fatalf("DCP step %d: %v", step, err)
				}
				compareLogits(t, fmt.Sprintf("DCP prompt %d step %d", promptLen, step), refLogits[step], out)
				if argmax(out) != argmax(refLogits[step]) {
					t.Fatalf("DCP prompt %d step %d greedy differs", promptLen, step)
				}
				token = argmax(out)
			}
			calls, bytes := dcp.TPAllReduce()
			t.Logf("DCP decode 8 steps: %v (%v/step), all-reduce %d calls / %d bytes", time.Since(start), time.Since(start)/decodeSteps, calls, bytes)
			if err := refCache.Reset(); err != nil {
				t.Fatal(err)
			}
			if err := cache.Reset(); err != nil {
				t.Fatal(err)
			}
		})
	}
}

// TestPrefillContextParallel2 checks the sequential PCP prototype on real Qwen prompts. Each rank
// has a replicated CPU model; rank0 computes the first position chunk, its K/V is copied into
// rank1's cache (the host all-gather), and rank1 computes the second chunk and the last logits.
func TestPrefillContextParallel2(t *testing.T) {
	path := realModelPath(t)
	for _, promptLen := range []int{512, 1024, 4096} {
		t.Run(fmt.Sprintf("prompt=%d", promptLen), func(t *testing.T) {
			ref, err := NewWithOptions(path, Options{Workers: 32, QuantizedWeights: true})
			if err != nil {
				t.Fatalf("reference load: %v", err)
			}
			cfg := ref.Config()
			prompt := make([]int32, promptLen)
			for i := range prompt {
				prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
			}
			rc, err := NewKVCache(cfg, promptLen+16)
			if err != nil {
				t.Fatal(err)
			}
			start := time.Now()
			want, err := ref.Prefill(rc, prompt, 0)
			if err != nil {
				t.Fatalf("reference prefill: %v", err)
			}
			refTime := time.Since(start)
			wantCopy := append([]float32(nil), want...)
			if err := ref.Close(); err != nil {
				t.Fatal(err)
			}

			r0, err := NewWithOptions(path, Options{Workers: 32, QuantizedWeights: true})
			if err != nil {
				t.Fatalf("PCP rank0 load: %v", err)
			}
			r1, err := NewWithOptions(path, Options{Workers: 32, QuantizedWeights: true})
			if err != nil {
				_ = r0.Close()
				t.Fatalf("PCP rank1 load: %v", err)
			}
			c0, err := NewKVCache(cfg, promptLen+16)
			if err != nil {
				t.Fatal(err)
			}
			c1, err := NewKVCache(cfg, promptLen+16)
			if err != nil {
				t.Fatal(err)
			}
			start = time.Now()
			got, err := PrefillContextParallel2(r0, r1, c0, c1, prompt)
			pcpTime := time.Since(start)
			if err != nil {
				t.Fatalf("PCP2: %v", err)
			}
			compareLogits(t, fmt.Sprintf("PCP2 prompt %d", promptLen), wantCopy, got)
			if argmax(wantCopy) != argmax(got) {
				t.Fatalf("PCP2 prompt %d greedy differs", promptLen)
			}
			half := promptLen / 2
			gatherBytes := int64(cfg.Layers * cfg.KVHeads * half * cfg.HeadDim * 4 * 2)
			t.Logf("prompt %d: CPU full %v, PCP2 %v (%.2fx), K/V all-gather %d bytes",
				promptLen, refTime, pcpTime, pcpTime.Seconds()/refTime.Seconds(), gatherBytes)
			_ = r0.Close()
			_ = r1.Close()
		})
	}
}

// TestGPUFullPagedCacheMatchesContiguous checks that the device KV upload accepts the paged
// cache's spans as well as the contiguous cache. The two caches hold the same prompt and must
// return the same decode logits.
func TestGPUFullPagedCacheMatchesContiguous(t *testing.T) {
	path := realModelPath(t)
	device := gpuTestDevice(t)
	m, err := NewWithOptions(path, Options{Workers: 32, GPUDevice: &device, GPUFast: true, GPUFull: true})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	cfg := m.Config()
	prompt := make([]int32, 16)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	run := func(cache Cache) []float32 {
		if _, err := m.Prefill(cache, prompt, 0); err != nil {
			t.Fatalf("prefill: %v", err)
		}
		out, err := m.DecodeStep([]Cache{cache}, []int32{5})
		if err != nil {
			t.Fatalf("decode: %v", err)
		}
		return append([]float32(nil), out...)
	}
	contiguous, err := NewKVCache(cfg, 64)
	if err != nil {
		t.Fatal(err)
	}
	want := run(contiguous)
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 16, Blocks: 16})
	if err != nil {
		t.Fatal(err)
	}
	paged := pool.New()
	got := run(paged)
	compareLogits(t, "GPUFull paged cache", want, got)
}

// TestDecodeContextParallelPagedCache checks that the DCP KV upload accepts the paged cache's
// spans as well as the contiguous cache; both must produce the same decode logits.
func TestDecodeContextParallelPagedCache(t *testing.T) {
	path := realModelPath(t)
	devices := gpuParallelDevices(t, 2)[:2]
	m, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true, GPUFull: true,
		GPUDevices: devices, Parallel: "dcp"})
	if err != nil {
		t.Fatalf("DCP load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	cfg := m.Config()
	prompt := make([]int32, 16)
	for i := range prompt {
		prompt[i] = int32((i*5 + 3) % cfg.VocabSize)
	}
	run := func(cache Cache) []float32 {
		if _, err := m.Prefill(cache, prompt, 0); err != nil {
			t.Fatalf("prefill: %v", err)
		}
		out, err := m.DecodeStep([]Cache{cache}, []int32{5})
		if err != nil {
			t.Fatalf("decode: %v", err)
		}
		return append([]float32(nil), out...)
	}
	contiguous, err := NewKVCache(cfg, 64)
	if err != nil {
		t.Fatal(err)
	}
	want := run(contiguous)
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 16, Blocks: 16})
	if err != nil {
		t.Fatal(err)
	}
	got := run(pool.New())
	compareLogits(t, "DCP paged cache", want, got)
}

// TestExpertParallelPagedCache checks that the EP path, whose expert dispatch is independent of
// the cache layout, gives the same logits with the paged and contiguous caches.
func TestExpertParallelPagedCache(t *testing.T) {
	path := os.Getenv("ORBIX_EP_MODEL")
	if path == "" {
		t.Skip("set ORBIX_EP_MODEL to run the TinyMixtral expert-parallel paged-cache comparison")
	}
	devices := gpuParallelDevices(t, 2)[:2]
	m, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true,
		GPUDevices: devices, Parallel: "ep"})
	if err != nil {
		t.Fatalf("EP load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	cfg := m.Config()
	prompt := make([]int32, 16)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	run := func(cache Cache) []float32 {
		if _, err := m.Prefill(cache, prompt, 0); err != nil {
			t.Fatalf("prefill: %v", err)
		}
		out, err := m.DecodeStep([]Cache{cache}, []int32{5})
		if err != nil {
			t.Fatalf("decode: %v", err)
		}
		return append([]float32(nil), out...)
	}
	contiguous, err := NewKVCache(cfg, 64)
	if err != nil {
		t.Fatal(err)
	}
	want := run(contiguous)
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 16, Blocks: 16})
	if err != nil {
		t.Fatal(err)
	}
	got := run(pool.New())
	compareLogits(t, "EP paged cache", want, got)
}

// TestGPUFullPrefillSingleToken isolates the batched-prefill stack at rows=1, where it must
// match the CPU fast path exactly enough for the same tolerance as a normal prefill.
func TestGPUFullPrefillSingleToken(t *testing.T) {
	path := realModelPath(t)
	device := gpuTestDevice(t)
	fast, err := NewWithOptions(path, Options{Workers: 8, GPUDevice: &device, GPUFast: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = fast.Close() })
	dev, err := NewWithOptions(path, Options{Workers: 8, GPUDevice: &device, GPUFast: true, GPUFull: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = dev.Close() })
	cfg := fast.Config()
	prompt := []int32{7}
	fc, _ := NewKVCache(cfg, 16)
	dc, _ := NewKVCache(cfg, 16)
	want, err := fast.Prefill(fc, prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := dev.Prefill(dc, prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	compareLogits(t, "GPU prefill rows=1", want, got)
}

// TestGPUFullPrefillLongPrompt compares GPU batched prefill with the CPU prefill at the three
// real prompt lengths, then checks eight device decode steps against the CPU reference. It also
// records the prefill timings the 4k target is about.
func TestGPUFullPrefillLongPrompt(t *testing.T) {
	path := realModelPath(t)
	device := gpuTestDevice(t)
	cpu, err := NewWithOptions(path, Options{Workers: 32, QuantizedWeights: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cpu.Close() })
	gpu, err := NewWithOptions(path, Options{Workers: 32, GPUDevice: &device, GPUFast: true, GPUFull: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = gpu.Close() })
	cfg := cpu.Config()
	for _, n := range []int{512, 1024, 4096} {
		t.Run(fmt.Sprintf("prompt=%d", n), func(t *testing.T) {
			prompt := make([]int32, n)
			for i := range prompt {
				prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
			}
			cc, _ := NewKVCache(cfg, n+32)
			gc, _ := NewKVCache(cfg, n+32)
			c0 := time.Now()
			want, err := cpu.Prefill(cc, prompt, 0)
			if err != nil {
				t.Fatalf("CPU prefill: %v", err)
			}
			cpuTime := time.Since(c0)
			g0 := time.Now()
			got, err := gpu.Prefill(gc, prompt, 0)
			if err != nil {
				t.Fatalf("GPU prefill: %v", err)
			}
			gpuTime := time.Since(g0)
			compareLogits(t, fmt.Sprintf("GPU prefill %d", n), want, got)
			token := argmax(want)
			for step := range 8 {
				w, err := cpu.DecodeStep([]Cache{cc}, []int32{token})
				if err != nil {
					t.Fatalf("CPU step %d: %v", step, err)
				}
				g, err := gpu.DecodeStep([]Cache{gc}, []int32{token})
				if err != nil {
					t.Fatalf("GPU step %d: %v", step, err)
				}
				compareLogits(t, fmt.Sprintf("GPU decode %d step %d", n, step), w, g)
				if argmax(w) != argmax(g) {
					t.Fatalf("GPU decode %d step %d greedy differs", n, step)
				}
				token = argmax(w)
			}
			t.Logf("prompt %d: CPU prefill %v, GPU prefill %v (%.1fx)", n, cpuTime, gpuTime, cpuTime.Seconds()/gpuTime.Seconds())
			if err := cc.Reset(); err != nil {
				t.Fatal(err)
			}
			if err := gc.Reset(); err != nil {
				t.Fatal(err)
			}
		})
	}
}

// TestPipelineParallelPrefill exercises PP4's single-sequence GPU prefill: each stage runs its
// local layers, hands the hidden rows to the next stage through host memory, and the last stage
// produces logits. It compares prefill and eight decode steps with the CPU reference.
func TestPipelineParallelPrefill(t *testing.T) {
	path := realModelPath(t)
	devices := gpuParallelDevices(t, 4)[:4]
	cpu, err := NewWithOptions(path, Options{Workers: 32, QuantizedWeights: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cpu.Close() })
	pp, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true, GPUFull: true,
		GPUDevices: devices, Parallel: "pp"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = pp.Close() })
	cfg := cpu.Config()
	for _, n := range []int{32, 512, 1024, 4096, 8192} {
		t.Run(fmt.Sprintf("prompt=%d", n), func(t *testing.T) {
			prompt := make([]int32, n)
			for i := range prompt {
				prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
			}
			cc, _ := NewKVCache(cfg, n+32)
			pc, _ := NewKVCache(cfg, n+32)
			c0 := time.Now()
			want, err := cpu.Prefill(cc, prompt, 0)
			if err != nil {
				t.Fatalf("CPU prefill: %v", err)
			}
			cpuTime := time.Since(c0)
			p0 := time.Now()
			got, err := pp.Prefill(pc, prompt, 0)
			if err != nil {
				t.Fatalf("PP prefill: %v", err)
			}
			ppTime := time.Since(p0)
			compareLogits(t, fmt.Sprintf("PP prefill %d", n), want, got)
			token := argmax(want)
			for step := range 8 {
				w, err := cpu.DecodeStep([]Cache{cc}, []int32{token})
				if err != nil {
					t.Fatalf("CPU step %d: %v", step, err)
				}
				g, err := pp.DecodeStep([]Cache{pc}, []int32{token})
				if err != nil {
					t.Fatalf("PP step %d: %v", step, err)
				}
				compareLogits(t, fmt.Sprintf("PP decode %d step %d", n, step), w, g)
				if argmax(w) != argmax(g) {
					t.Fatalf("PP decode %d step %d greedy differs", n, step)
				}
				token = argmax(w)
			}
			t.Logf("prompt %d: CPU prefill %v, PP4 prefill %v (%.2fx)", n, cpuTime, ppTime, cpuTime.Seconds()/ppTime.Seconds())
			_ = cc.Reset()
			_ = pc.Reset()
		})
	}
}

// TestDecodeContextParallelPrefill compares DCP2's GPU prefill with the CPU reference and then
// checks eight device decode steps; the DCP prefill uses local q/KV heads and an NCCL o
// all-reduce per layer.
func TestDecodeContextParallelPrefill(t *testing.T) {
	path := realModelPath(t)
	devices := gpuParallelDevices(t, 2)[:2]
	cpu, err := NewWithOptions(path, Options{Workers: 32, QuantizedWeights: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cpu.Close() })
	dcp, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true, GPUFull: true,
		GPUDevices: devices, Parallel: "dcp"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = dcp.Close() })
	cfg := cpu.Config()
	for _, n := range []int{32, 512, 1024, 4096} {
		t.Run(fmt.Sprintf("prompt=%d", n), func(t *testing.T) {
			prompt := make([]int32, n)
			for i := range prompt {
				prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
			}
			cc, _ := NewKVCache(cfg, n+32)
			dc, _ := NewKVCache(cfg, n+32)
			c0 := time.Now()
			want, err := cpu.Prefill(cc, prompt, 0)
			if err != nil {
				t.Fatalf("CPU prefill: %v", err)
			}
			cpuTime := time.Since(c0)
			d0 := time.Now()
			got, err := dcp.Prefill(dc, prompt, 0)
			if err != nil {
				t.Fatalf("DCP prefill: %v", err)
			}
			dcpTime := time.Since(d0)
			compareLogits(t, fmt.Sprintf("DCP prefill %d", n), want, got)
			token := argmax(want)
			for step := range 8 {
				w, err := cpu.DecodeStep([]Cache{cc}, []int32{token})
				if err != nil {
					t.Fatalf("CPU step %d: %v", step, err)
				}
				g, err := dcp.DecodeStep([]Cache{dc}, []int32{token})
				if err != nil {
					t.Fatalf("DCP step %d: %v", step, err)
				}
				compareLogits(t, fmt.Sprintf("DCP decode %d step %d", n, step), w, g)
				if argmax(w) != argmax(g) {
					t.Fatalf("DCP decode %d step %d greedy differs", n, step)
				}
				token = argmax(w)
			}
			t.Logf("prompt %d: CPU prefill %v, DCP2 prefill %v (%.1fx)", n, cpuTime, dcpTime, cpuTime.Seconds()/dcpTime.Seconds())
			_ = cc.Reset()
			_ = dc.Reset()
		})
	}
}

// TestDecodeContextParallelBatchMatchesCPU checks that a DCP2 batch decode step matches the
// quantized CPU reference at the same positions for every sequence; the single-sequence and
// batched DCP steps share the attention kernel but differ in how the o partial is all-reduced.
func TestDecodeContextParallelBatchMatchesCPU(t *testing.T) {
	path := realModelPath(t)
	devices := gpuParallelDevices(t, 2)[:2]
	ref, err := NewWithOptions(path, Options{Workers: 32, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("CPU reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	dcp, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true, GPUFull: true,
		GPUDevices: devices, Parallel: "dcp"})
	if err != nil {
		t.Fatalf("DCP load: %v", err)
	}
	t.Cleanup(func() { _ = dcp.Close() })
	const batch, promptLen, steps = 2, 16, 2
	prompts := make([][]int32, batch)
	refCaches := make([]Cache, batch)
	dcpCaches := make([]Cache, batch)
	for j := range batch {
		prompts[j] = make([]int32, promptLen)
		for i := range prompts[j] {
			prompts[j][i] = int32((i*7 + j*3 + 1) % cfg.VocabSize)
		}
		rc, err := NewKVCache(cfg, promptLen+steps)
		if err != nil {
			t.Fatal(err)
		}
		dc, err := NewKVCache(cfg, promptLen+steps)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := ref.Prefill(rc, prompts[j], 0); err != nil {
			t.Fatalf("CPU prefill %d: %v", j, err)
		}
		if _, err := dcp.Prefill(dc, prompts[j], 0); err != nil {
			t.Fatalf("DCP prefill %d: %v", j, err)
		}
		refCaches[j], dcpCaches[j] = rc, dc
	}
	tokens := make([]int32, batch)
	for j := range batch {
		tokens[j] = int32((j*5 + 2) % cfg.VocabSize)
	}
	for step := range steps {
		want, err := ref.DecodeStep(refCaches, tokens)
		if err != nil {
			t.Fatalf("CPU step %d: %v", step, err)
		}
		got, err := dcp.DecodeStep(dcpCaches, tokens)
		if err != nil {
			t.Fatalf("DCP step %d: %v", step, err)
		}
		for j := range batch {
			compareLogits(t, fmt.Sprintf("DCP batch step %d seq %d", step, j),
				want[j*cfg.VocabSize:(j+1)*cfg.VocabSize], got[j*cfg.VocabSize:(j+1)*cfg.VocabSize])
			if argmax(want[j*cfg.VocabSize:(j+1)*cfg.VocabSize]) != argmax(got[j*cfg.VocabSize:(j+1)*cfg.VocabSize]) {
				t.Fatalf("DCP batch step %d seq %d greedy differs", step, j)
			}
		}
	}
}

// BenchmarkDecodeContextParallel measures DCP2 single- and batched-decode throughput with the
// batch size from ORBIX_BENCH_BATCH. It exists so the batched o all-reduce is compared on the
// same command as the single-sequence path.
func BenchmarkDecodeContextParallel(b *testing.B) {
	path := realModelPath(b)
	devices := gpuParallelDevices(b, 2)[:2]
	batch := decodeBatchSize(b)
	for _, mode := range []string{"dcp2"} {
		b.Run(fmt.Sprintf("%s/batch=%d", mode, batch), func(b *testing.B) {
			m, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true, GPUFull: true,
				GPUDevices: devices, Parallel: "dcp"})
			if err != nil {
				b.Fatalf("load: %v", err)
			}
			b.Cleanup(func() { _ = m.Close() })
			cfg := m.Config()
			promptLen := 72
			if batch > 1 {
				promptLen = 8
			}
			prompts := make([][]int32, batch)
			for j := range prompts {
				prompts[j] = make([]int32, promptLen)
				for i := range prompts[j] {
					prompts[j][i] = int32((i*7 + j + 1) % cfg.VocabSize)
				}
			}
			caches := make([]Cache, batch)
			for j := range caches {
				c, err := NewKVCache(cfg, promptLen+128)
				if err != nil {
					b.Fatal(err)
				}
				caches[j] = c
			}
			stepTokens := make([]int32, batch)
			base, _ := m.GPUStats()
			b.ResetTimer()
			var decodeNanos int64
			for range b.N {
				for j := range caches {
					if err := caches[j].Reset(); err != nil {
						b.Fatal(err)
					}
					if _, err := m.Prefill(caches[j], prompts[j], 0); err != nil {
						b.Fatal(err)
					}
				}
				start := time.Now()
				for step := range 128 {
					for j := range batch {
						stepTokens[j] = prompts[j][step%promptLen]
					}
					if _, err := m.DecodeStep(caches, stepTokens); err != nil {
						b.Fatal(err)
					}
				}
				decodeNanos += time.Since(start).Nanoseconds()
			}
			b.StopTimer()
			tokens := float64(128 * batch * b.N)
			b.ReportMetric(tokens/(float64(decodeNanos)/1e9), "tok/s")
			b.ReportMetric(float64(decodeNanos)/tokens/1e6, "ms/token")
			stats, _ := m.GPUStats()
			b.ReportMetric(float64(stats.DeviceNanos-base.DeviceNanos)/tokens/1e6, "gpu-ms/token")
		})
	}
}

// BenchmarkExpertParallelPrefill compares CPU prefill with EP2 prefill on the same TinyMixtral
// prompt. Both arms route every row through the same group order; the EP arm runs each expert
// group on its owner GPU.
func BenchmarkExpertParallelPrefill(b *testing.B) {
	path := os.Getenv("ORBIX_EP_MODEL")
	if path == "" {
		b.Skip("set ORBIX_EP_MODEL to run the TinyMixtral expert-parallel prefill benchmark")
	}
	if _, err := os.Stat(path); err != nil {
		b.Skipf("TinyMixtral checkpoint %s is not present: %v", path, err)
	}
	devices := gpuParallelDevices(b, 2)[:2]
	const promptLen = 64
	for _, mode := range []string{"cpu", "ep2"} {
		b.Run(mode, func(b *testing.B) {
			opts := Options{Workers: 32, QuantizedWeights: true}
			if mode == "ep2" {
				opts.GPUFast = true
				opts.GPUDevices = devices
				opts.Parallel = "ep"
			}
			m, err := NewWithOptions(path, opts)
			if err != nil {
				b.Fatalf("load: %v", err)
			}
			b.Cleanup(func() { _ = m.Close() })
			cfg := m.Config()
			prompt := make([]int32, promptLen)
			for i := range prompt {
				prompt[i] = int32((i*7 + 1) % cfg.VocabSize)
			}
			cache, err := NewKVCache(cfg, promptLen+8)
			if err != nil {
				b.Fatal(err)
			}
			b.ResetTimer()
			for range b.N {
				if err := cache.Reset(); err != nil {
					b.Fatal(err)
				}
				if _, err := m.Prefill(cache, prompt, 0); err != nil {
					b.Fatal(err)
				}
			}
			b.StopTimer()
			b.ReportMetric(float64(promptLen*b.N)/(b.Elapsed().Seconds()), "tokens/s")
		})
	}
}

// TestExpertParallelGPUFullMatchesCPU checks the EP device-attention path on the real
// TinyMixtral checkpoint: rank 0 owns device attention/KV while the expert FFN still runs on the
// EP ranks, against the quantized CPU reference. Batch 1 and batch 8 both prefill and decode.
func TestExpertParallelGPUFullMatchesCPU(t *testing.T) {
	path := os.Getenv("ORBIX_EP_MODEL")
	if path == "" {
		t.Skip("set ORBIX_EP_MODEL to run the TinyMixtral expert-parallel GPUFull comparison")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("TinyMixtral checkpoint %s is not present: %v", path, err)
	}
	devices := gpuParallelDevices(t, 2)[:2]
	for _, batch := range []int{1, 8} {
		t.Run(fmt.Sprintf("batch=%d", batch), func(t *testing.T) {
			ref, err := NewWithOptions(path, Options{Workers: 32, QuantizedWeights: true})
			if err != nil {
				t.Fatalf("CPU reference load: %v", err)
			}
			cfg := ref.Config()
			const steps = 4
			prompts := make([][]int32, batch)
			for j := range prompts {
				prompts[j] = make([]int32, 8)
				for i := range prompts[j] {
					prompts[j][i] = int32((i*11 + j*7 + 1) % cfg.VocabSize)
				}
			}
			mk := func() []Cache {
				c := make([]Cache, batch)
				for j := range c {
					x, err := NewKVCache(cfg, 32)
					if err != nil {
						t.Fatal(err)
					}
					c[j] = x
				}
				return c
			}
			fc := mk()
			wantPrefill := make([][]float32, batch)
			want := make([][][]float32, steps)
			for j := range fc {
				out, err := ref.Prefill(fc[j], prompts[j], 0)
				if err != nil {
					t.Fatalf("reference prefill %d: %v", j, err)
				}
				wantPrefill[j] = append([]float32(nil), out...)
			}
			tokens := make([]int32, batch)
			for j := range tokens {
				tokens[j] = int32((j*13 + 3) % cfg.VocabSize)
			}
			for step := range steps {
				out, err := ref.DecodeStep(fc, tokens)
				if err != nil {
					t.Fatalf("reference step %d: %v", step, err)
				}
				want[step] = make([][]float32, batch)
				for j := range batch {
					want[step][j] = append([]float32(nil), out[j*cfg.VocabSize:(j+1)*cfg.VocabSize]...)
					tokens[j] = argmax(want[step][j])
				}
			}
			if err := ref.Close(); err != nil {
				t.Fatal(err)
			}
			ep, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true,
				GPUDevices: devices, Parallel: "ep", GPUFull: true})
			if err != nil {
				t.Fatalf("EP GPUFull load: %v", err)
			}
			t.Cleanup(func() { _ = ep.Close() })
			pc := mk()
			defer func() {
				for _, c := range pc {
					ep.ReleaseDeviceKV(c)
				}
			}()
			beforePrefill := ep.EPGPUStats()
			for j := range pc {
				out, err := ep.Prefill(pc[j], prompts[j], 0)
				if err != nil {
					t.Fatalf("EP prefill %d: %v", j, err)
				}
				// Device prefill attention must return the same distribution as the CPU
				// reference, not only leave a cache that later decode steps happen to match.
				compareLogits(t, fmt.Sprintf("EP GPUFull batch%d prefill seq %d", batch, j), wantPrefill[j], out)
				if argmax(wantPrefill[j]) != argmax(out) {
					t.Fatalf("EP GPUFull batch%d prefill seq %d greedy token %d, want %d",
						batch, j, argmax(out), argmax(wantPrefill[j]))
				}
			}
			afterPrefill := ep.EPGPUStats()
			if afterPrefill[0].Calls <= beforePrefill[0].Calls ||
				afterPrefill[0].Launches < beforePrefill[0].Launches+uint64(batch*cfg.Layers*8) {
				t.Fatalf("EP GPUFull batch%d prefill rank 0 counters did not move: before %+v after %+v",
					batch, beforePrefill[0], afterPrefill[0])
			}
			tokens = tokens[:0]
			for j := range batch {
				tokens = append(tokens, int32((j*13+3)%cfg.VocabSize))
			}
			for step := range steps {
				out, err := ep.DecodeStep(pc, tokens)
				if err != nil {
					t.Fatalf("EP step %d: %v", step, err)
				}
				for j := range batch {
					g := out[j*cfg.VocabSize : (j+1)*cfg.VocabSize]
					compareLogits(t, fmt.Sprintf("EP GPUFull batch%d step %d seq %d", batch, step, j), want[step][j], g)
					if argmax(want[step][j]) != argmax(g) {
						t.Fatalf("EP GPUFull batch%d step %d seq %d greedy differs", batch, step, j)
					}
					tokens[j] = argmax(want[step][j])
				}
			}
		})
	}
}

// TestExpertParallelGPUFullPrefixCache checks the CPU-prefill fallback under EP GPUFull: a
// prefix-indexed pool hands out host KV blocks, so PrefillWithPrefix must prefill on the CPU and
// upload rank 0's device KV slot, then decode through the device attention path. The second
// request reuses the shared prompt and must produce the same next-token logits.
func TestExpertParallelGPUFullPrefixCache(t *testing.T) {
	path := os.Getenv("ORBIX_EP_MODEL")
	if path == "" {
		t.Skip("set ORBIX_EP_MODEL to run the TinyMixtral expert-parallel GPUFull prefix-cache check")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("TinyMixtral checkpoint %s is not present: %v", path, err)
	}
	devices := gpuParallelDevices(t, 2)[:2]
	m, err := NewWithOptions(path, Options{Workers: 32, GPUFast: true,
		GPUDevices: devices, Parallel: "ep", GPUFull: true})
	if err != nil {
		t.Fatalf("EP GPUFull load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	cfg := m.Config()
	prompt := make([]int32, 16)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 8, Blocks: 16})
	if err != nil {
		t.Fatal(err)
	}
	pool.EnablePrefixCache()
	c1, c2 := pool.New(), pool.New()
	defer m.ReleaseDeviceKV(c1)
	defer m.ReleaseDeviceKV(c2)
	if _, err := m.PrefillWithPrefix(c1, prompt, 0); err != nil {
		t.Fatalf("first prefix prefill: %v", err)
	}
	if _, err := m.PrefillWithPrefix(c2, prompt, 0); err != nil {
		t.Fatalf("reused prefix prefill: %v", err)
	}
	if c2.ReusedPositions() != len(prompt) {
		t.Fatalf("second request reused %d positions, want %d", c2.ReusedPositions(), len(prompt))
	}
	first, err := m.DecodeStep([]Cache{c1}, []int32{5})
	if err != nil {
		t.Fatalf("first decode: %v", err)
	}
	second, err := m.DecodeStep([]Cache{c2}, []int32{5})
	if err != nil {
		t.Fatalf("reused decode: %v", err)
	}
	compareLogits(t, "EP GPUFull reused prefix decode", append([]float32(nil), first...), second)
	if argmax(first) != argmax(second) {
		t.Fatalf("reused prefix greedy token %d, want %d", argmax(second), argmax(first))
	}

	// A longer prompt sharing only the first whole blocks forces the partial-reuse path: the
	// remainder runs through the CPU prefill fallback and uploads, rather than a fully cached
	// prompt that only needs logitsForCached.
	long := append(append([]int32(nil), prompt...), 1, 2, 3, 4, 5, 6, 7, 8)
	partial, plain := pool.New(), mustCache(t, cfg, cfg.ContextLen)
	defer m.ReleaseDeviceKV(partial)
	defer m.ReleaseDeviceKV(plain)
	if _, err := m.PrefillWithPrefix(partial, long, 0); err != nil {
		t.Fatalf("partial prefix prefill: %v", err)
	}
	if partial.ReusedPositions() != len(prompt) {
		t.Fatalf("partial request reused %d positions, want %d", partial.ReusedPositions(), len(prompt))
	}
	if _, err := m.Prefill(plain, long, 0); err != nil {
		t.Fatalf("plain prefill: %v", err)
	}
	want, err := m.DecodeStep([]Cache{plain}, []int32{5})
	if err != nil {
		t.Fatalf("plain decode: %v", err)
	}
	got, err := m.DecodeStep([]Cache{partial}, []int32{5})
	if err != nil {
		t.Fatalf("partial-reuse decode: %v", err)
	}
	compareLogits(t, "EP GPUFull partial prefix decode", append([]float32(nil), want...), got)
	if argmax(want) != argmax(got) {
		t.Fatalf("partial-reuse greedy token %d, want %d", argmax(got), argmax(want))
	}
}
