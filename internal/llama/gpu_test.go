package llama

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/cublas"
	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
	"github.com/pplmx/orbix/internal/nccl"
	"github.com/pplmx/orbix/internal/qmat"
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

// TestTensorParallelFixture checks TP2/TP4 against the single-device whole-layer path on a
// synthetic quantized fixture. The real-checkpoint parallel tests need a model under /tmp and a
// mostly idle GPU; this one needs neither, so the parallel paths stay testable on a shared host.
// The shape also gives qHeadStart something to prove: 6 q heads over 2 KV heads is a group of 3,
// and TP4 splits the heads 2/2/1/1, so rank 1's slice covers both KV heads.
// The single-device reference sets gpuAll because the selective upload's 64M-element floor
// selects no matrix in a fixture this small.
func TestTensorParallelFixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	all := gpuParallelDevices(t, 4)
	refDev := all[3]
	ref, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &refDev, GPUFast: true, GPUFull: true,
		gpuAll: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	cfg := ref.Config()
	prompt := make([]int32, 8)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	refCache, err := NewKVCache(cfg, c.ctx)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.Prefill(refCache, prompt, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	const steps = 4
	wantSteps := make([][]float32, steps)
	token := argmax(want)
	for s := range steps {
		out, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
		if err != nil {
			t.Fatalf("reference step %d: %v", s, err)
		}
		wantSteps[s] = append([]float32(nil), out...)
		token = argmax(out)
	}
	if err := ref.Close(); err != nil {
		t.Fatalf("reference Close: %v", err)
	}

	for _, ranks := range []int{2, 4} {
		t.Run(fmt.Sprintf("tp%d", ranks), func(t *testing.T) {
			m, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUFull: true,
				GPUDevices: all[:ranks], Parallel: "tp"})
			if err != nil {
				t.Fatalf("TP load: %v", err)
			}
			t.Cleanup(func() { _ = m.Close() })
			if heads := m.TPHeads(); len(heads) != ranks {
				t.Fatalf("%d TP head counts for %d ranks", len(heads), ranks)
			}
			cache, err := NewKVCache(cfg, c.ctx)
			if err != nil {
				t.Fatal(err)
			}
			before := m.TPGPUStats()
			got, err := m.Prefill(cache, prompt, 0)
			if err != nil {
				t.Fatalf("TP prefill: %v", err)
			}
			after := m.TPGPUStats()
			for r := range after {
				if after[r].Calls-before[r].Calls == 0 {
					t.Fatalf("TP prefill did not run on rank %d; it fell back to the CPU", r)
				}
			}
			compareLogits(t, fmt.Sprintf("TP%d prefill", ranks), want, got)
			token := argmax(want)
			for s := range steps {
				out, err := m.DecodeStep([]Cache{cache}, []int32{token})
				if err != nil {
					t.Fatalf("TP%d step %d: %v", ranks, s, err)
				}
				compareLogits(t, fmt.Sprintf("TP%d step %d", ranks, s), wantSteps[s], out)
				if argmax(out) != argmax(wantSteps[s]) {
					t.Fatalf("TP%d step %d greedy differs", ranks, s)
				}
				token = argmax(out)
			}
		})
	}
}

// TestTensorParallelBatchPositions checks the batch collective path with sequences at different
// positions. The regular batch tests prefill equal-length prompts, so every sequence enters a
// step at the same position; this one prefills a 3-token and a 5-token prompt and then decodes
// both, which makes the per-sequence position and rope row selectors load-bearing.
func TestTensorParallelBatchPositions(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	all := gpuParallelDevices(t, 4)
	refDev := all[3]
	ref, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &refDev, GPUFast: true, GPUFull: true,
		gpuAll: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	prompts := [][]int32{
		{1, 2, 3},
		{4, 5, 6, 7, 8},
	}
	refCaches := make([]Cache, len(prompts))
	tokens := make([]int32, len(prompts))
	for j := range prompts {
		refCaches[j], err = NewKVCache(cfg, c.ctx)
		if err != nil {
			t.Fatal(err)
		}
		out, err := ref.Prefill(refCaches[j], prompts[j], 0)
		if err != nil {
			t.Fatalf("reference prefill %d: %v", j, err)
		}
		tokens[j] = argmax(out)
	}
	const steps = 3
	want := make([][][]float32, steps)
	for s := range steps {
		out, err := ref.DecodeStep(refCaches, tokens)
		if err != nil {
			t.Fatalf("reference step %d: %v", s, err)
		}
		row := make([][]float32, len(prompts))
		for j := range prompts {
			row[j] = append([]float32(nil), out[j*cfg.VocabSize:(j+1)*cfg.VocabSize]...)
			tokens[j] = argmax(row[j])
		}
		want[s] = row
	}
	for _, ranks := range []int{2, 4} {
		t.Run(fmt.Sprintf("tp%d", ranks), func(t *testing.T) {
			m, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUFull: true,
				GPUDevices: all[:ranks], Parallel: "tp"})
			if err != nil {
				t.Fatalf("TP load: %v", err)
			}
			t.Cleanup(func() { _ = m.Close() })
			caches := make([]Cache, len(prompts))
			stepTokens := make([]int32, len(prompts))
			for j := range prompts {
				caches[j], err = NewKVCache(cfg, c.ctx)
				if err != nil {
					t.Fatal(err)
				}
				out, err := m.Prefill(caches[j], prompts[j], 0)
				if err != nil {
					t.Fatalf("TP prefill %d: %v", j, err)
				}
				stepTokens[j] = argmax(out)
			}
			for s := range steps {
				out, err := m.DecodeStep(caches, stepTokens)
				if err != nil {
					t.Fatalf("TP step %d: %v", s, err)
				}
				for j := range prompts {
					compareLogits(t, fmt.Sprintf("TP%d step %d seq %d", ranks, s, j), want[s][j],
						out[j*cfg.VocabSize:(j+1)*cfg.VocabSize])
					stepTokens[j] = argmax(want[s][j])
				}
			}
		})
	}
}

// TestNewWithOptionsRejectsInvalidParallelCombinations pins the pre-load validation matrix. These
// errors must be raised before a checkpoint is opened, so a nonexistent path is enough to prove
// the combination was refused for the right reason.
func TestNewWithOptionsRejectsInvalidParallelCombinations(t *testing.T) {
	const missing = "/nonexistent/orbix-validation.gguf"
	dev := 0
	tests := []struct {
		name string
		opts Options
		want string
	}{
		{"fast without device", Options{GPUFast: true}, "GPUFast requires GPUDevice or GPUDevices"},
		{"full without fast", Options{GPUFull: true, GPUDevice: &dev}, "GPUFull requires GPUFast"},
		{"devices and device", Options{GPUDevice: &dev, GPUDevices: []int{0, 1}, Parallel: "pp", GPUFast: true, GPUFull: true}, "mutually exclusive"},
		{"unsupported parallel", Options{GPUDevices: []int{0, 1}, Parallel: "bogus", GPUFast: true, GPUFull: true}, "pp, tp, ep or dcp"},
		{"devices without fast", Options{GPUDevices: []int{0, 1}, Parallel: "pp"}, "GPUDevices requires GPUFast"},
		{"pp without full", Options{GPUDevices: []int{0, 1}, Parallel: "pp", GPUFast: true}, "PP/TP/DCP requires GPUFull"},
		{"one device", Options{GPUDevices: []int{0}, Parallel: "tp", GPUFast: true, GPUFull: true}, "needs at least two devices"},
		{"parallel without devices", Options{GPUDevice: &dev, GPUFast: true, Parallel: "tp"}, "requires GPUDevices"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := NewWithOptions(missing, tt.opts)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error = %v, want substring %q", err, tt.want)
			}
			if strings.Contains(err.Error(), "no such file") {
				t.Fatalf("validation happened after opening the checkpoint: %v", err)
			}
		})
	}
}

// TestValidateDeviceAttentionModelNamesEveryUnsupportedFeature keeps each refusal distinct so a
// future mode cannot silently inherit a check that no longer names what it rejects.
func TestValidateDeviceAttentionModelNamesEveryUnsupportedFeature(t *testing.T) {
	base := Config{Layers: 2, Hidden: 4, Heads: 2, KVHeads: 1, HeadDim: 16, VocabSize: 8}
	tests := []struct {
		name string
		cfg  Config
		want string
	}{
		{"experts", func() Config { c := base; c.Experts = 4; return c }(), "mixed-expert"},
		{"head dim above the kernel limit", func() Config { c := base; c.HeadDim = 256; return c }(), "head dim 256"},
		{"head dim not divisible by four", func() Config { c := base; c.HeadDim = 6; return c }(), "divisible by 4"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := validateDeviceAttentionModel(tt.cfg, "testmode")
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error = %v, want substring %q", err, tt.want)
			}
		})
	}
	if err := validateDeviceAttentionModel(base, "testmode"); err != nil {
		t.Fatalf("plain config rejected: %v", err)
	}
}

// TestValidateDeviceAttentionLayersForEP pins the shared feature gate: EP supplies its own MoE
// FFN, so the layer validator must accept Experts>0 and the attention features the kernels now
// implement, while the dense whole-layer validator still refuses MoE.
func TestValidateDeviceAttentionLayersForEP(t *testing.T) {
	base := Config{Layers: 2, Hidden: 4, Heads: 2, KVHeads: 1, HeadDim: 16, VocabSize: 8, Experts: 4}
	if err := validateDeviceAttentionLayers(base, "expert parallel"); err != nil {
		t.Fatalf("EP MoE config rejected: %v", err)
	}
	if err := validateDeviceAttentionModel(base, "testmode"); err == nil ||
		!strings.Contains(err.Error(), "mixed-expert") {
		t.Fatalf("dense whole-layer validation = %v, want the mixed-expert refusal", err)
	}
	// Every feature the attention kernels now implement must pass the shared gate; only the
	// dense MoE refusal (checked above) remains on validateDeviceAttentionModel.
	for name, mutate := range map[string]func(*Config){
		"qk norm":        func(c *Config) { c.QKNorm = true },
		"post norms":     func(c *Config) { c.PostNorms = true },
		"sliding window": func(c *Config) { c.WindowLen = 16 },
		"softcap":        func(c *Config) { c.AttnSoftcap = 30 },
	} {
		cfg := base
		mutate(&cfg)
		if err := validateDeviceAttentionLayers(cfg, "expert parallel"); err != nil {
			t.Errorf("%s was rejected for EP device attention: %v", name, err)
		}
	}
}

// TestPipelineParallelFixture checks the PP2/PP4 device path on a synthetic quantized fixture.
// Like the TP fixture it needs no downloaded checkpoint, so a regression in stage dispatch or
// the batched decode return path fails on any CUDA host instead of only on a full model machine.
func TestPipelineParallelFixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	devices := gpuParallelDevices(t, 2)
	refDev := devices[1]
	ref, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &refDev, GPUFast: true, GPUFull: true, gpuAll: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	cfg := ref.Config()
	prompt := make([]int32, 8)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	refCache, err := NewKVCache(cfg, c.ctx)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.Prefill(refCache, prompt, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	const steps = 3
	wantSteps := make([][]float32, steps)
	token := argmax(want)
	for s := range steps {
		out, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
		if err != nil {
			t.Fatalf("reference step %d: %v", s, err)
		}
		wantSteps[s] = append([]float32(nil), out...)
		token = argmax(out)
	}
	if err := ref.Close(); err != nil {
		t.Fatalf("reference Close: %v", err)
	}
	for _, stages := range []int{2} {
		t.Run(fmt.Sprintf("pp%d", stages), func(t *testing.T) {
			m, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUFull: true,
				GPUDevices: devices[:stages], Parallel: "pp"})
			if err != nil {
				t.Fatalf("PP load: %v", err)
			}
			t.Cleanup(func() { _ = m.Close() })
			cache, err := NewKVCache(cfg, c.ctx)
			if err != nil {
				t.Fatal(err)
			}
			got, err := m.Prefill(cache, prompt, 0)
			if err != nil {
				t.Fatalf("PP prefill: %v", err)
			}
			compareLogits(t, fmt.Sprintf("PP%d prefill", stages), want, got)
			token := argmax(want)
			for s := range steps {
				out, err := m.DecodeStep([]Cache{cache}, []int32{token})
				if err != nil {
					t.Fatalf("PP%d step %d: %v", stages, s, err)
				}
				compareLogits(t, fmt.Sprintf("PP%d step %d", stages, s), wantSteps[s], out)
				if argmax(out) != argmax(wantSteps[s]) {
					t.Fatalf("PP%d step %d greedy differs", stages, s)
				}
				token = argmax(out)
			}
		})
	}
}

// TestDecodeContextParallelFixture checks DCP2 on the synthetic quantized fixture. Two ranks
// split q/KV heads and all-reduce o; the fixture stays small enough to run on any two CUDA
// devices without downloading a model.
func TestDecodeContextParallelFixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !nccl.Available() {
		t.Skip("DCP requires libnccl.so.2")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	devices := gpuParallelDevices(t, 2)
	refDev := devices[1]
	ref, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &refDev, GPUFast: true, GPUFull: true, gpuAll: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	prompt := make([]int32, 8)
	for i := range prompt {
		prompt[i] = int32((i*5 + 3) % cfg.VocabSize)
	}
	refCache, err := NewKVCache(cfg, c.ctx)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.Prefill(refCache, prompt, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	dcp, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUFull: true,
		GPUDevices: devices[:2], Parallel: "dcp"})
	if err != nil {
		t.Fatalf("DCP load: %v", err)
	}
	t.Cleanup(func() { _ = dcp.Close() })
	cache, err := NewKVCache(cfg, c.ctx)
	if err != nil {
		t.Fatal(err)
	}
	got, err := dcp.Prefill(cache, prompt, 0)
	if err != nil {
		t.Fatalf("DCP prefill: %v", err)
	}
	compareLogits(t, "DCP2 prefill", want, got)
	token := argmax(want)
	wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	out, err := dcp.DecodeStep([]Cache{cache}, []int32{token})
	if err != nil {
		t.Fatalf("DCP step: %v", err)
	}
	compareLogits(t, "DCP2 step", append([]float32(nil), wantStep...), out)
}

// TestExpertParallelFixture checks EP2 on a synthetic mixture-of-experts fixture with 4 experts
// and top-2 routing. The expert stacks stay F32 and the dense projections and router are
// quantized, as in the real TinyMixtral checkpoint, so this keeps the routing split, the expert
// exchange and the dense EP fast path covered on any two CUDA devices without downloading a
// model. With NCCL available the ranks exchange rows with grouped Send/Recv; without it the host
// dispatch runs and the test does not skip. It runs prefill and batch 1, 2, 4 and 8 decode steps
// against the quantized CPU reference, and checks each EP rank's GPU calls and rows advanced so
// a silent fallback to CPU experts cannot pass.
//
// TestExpertParallelFixtureFourRanks repeats it with one expert per rank on four devices, so the
// four-rank exchange plan and the per-rank routing split are covered without a real MoE file.
func TestExpertParallelFixture(t *testing.T) {
	for _, full := range []bool{false, true} {
		t.Run(fmt.Sprintf("gpu-full=%t", full), func(t *testing.T) { runExpertParallelFixture(t, 2, full) })
	}
}

// TestExpertParallelFixtureFourRanks covers the same exchange and dense paths with 4 ranks and
// one expert per rank, where every rank owns a single expert and the rank-0 exchange plan has
// four peer entries instead of two.
func TestExpertParallelFixtureFourRanks(t *testing.T) {
	for _, full := range []bool{false, true} {
		t.Run(fmt.Sprintf("gpu-full=%t", full), func(t *testing.T) { runExpertParallelFixture(t, 4, full) })
	}
}

func runExpertParallelFixture(t *testing.T, ranks int, full bool) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("EP fast path requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64, experts: 4, used: 2}
	encodings := denseProjections(c.layers)
	for i := range c.layers {
		encodings[fmt.Sprintf("blk.%d.ffn_gate_inp.weight", i)] = gguf.Q4_0
	}
	path := writeQuantizedTiny(t, c, encodings)
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	if !ref.W.Quantized() {
		t.Fatal("the reference kept nothing encoded; the comparison would be vacuous")
	}
	if ref.W.Layers[0].qRouter == nil {
		t.Fatal("the router was not kept encoded")
	}
	cfg := ref.Config()
	if cfg.Experts != 4 || cfg.ExpertUsed != 2 {
		t.Fatalf("fixture loaded Experts=%d ExpertUsed=%d, want 4/2", cfg.Experts, cfg.ExpertUsed)
	}
	devices := gpuParallelDevices(t, 2)
	if len(devices) < ranks {
		t.Skipf("need %d devices for EP%d, ORBIX_PP_DEVICES has %d", ranks, ranks, len(devices))
	}
	devices = devices[:ranks]
	ep, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUDevices: devices, Parallel: "ep", GPUFull: full})
	if err != nil {
		t.Fatalf("EP load: %v", err)
	}
	t.Cleanup(func() { _ = ep.Close() })
	wantSplit := [][]int{{0, 1}, {2, 3}}
	if ranks == 4 {
		wantSplit = [][]int{{0}, {1}, {2}, {3}}
	}
	if got := ep.EPExperts(); len(got) != ranks {
		t.Fatalf("EP expert split = %v, want %v", got, wantSplit)
	} else {
		for r := range wantSplit {
			if !slices.Equal(got[r], wantSplit[r]) {
				t.Fatalf("EP expert split = %v, want %v", got, wantSplit)
			}
		}
	}
	if got, want := ep.EPNCCL(), nccl.Available(); got != want {
		t.Fatalf("EP NCCL exchange = %v, want %v (library availability)", got, want)
	}
	t.Logf("expert exchange backend: NCCL=%v", ep.EPNCCL())
	// Each subtest prefills its prompts on both models and then drives the same greedy token
	// schedule through DecodeStep, comparing every logits row.
	for _, batch := range []int{1, 2, 4, 8} {
		t.Run(fmt.Sprintf("batch=%d", batch), func(t *testing.T) {
			const promptLen, steps = 8, 3
			prompts := make([][]int32, batch)
			for j := range prompts {
				prompts[j] = make([]int32, promptLen)
				for i := range prompts[j] {
					prompts[j][i] = int32((i*11 + j*7 + 1) % cfg.VocabSize)
				}
			}
			mk := func() []Cache {
				out := make([]Cache, batch)
				for j := range out {
					out[j] = mustCache(t, cfg, c.ctx)
				}
				return out
			}
			refCaches, epCaches := mk(), mk()
			defer func() {
				for _, c := range epCaches {
					ep.ReleaseDeviceKV(c)
				}
			}()
			beforePrefill := ep.EPGPUStats()
			wantPrefill := make([][]float32, batch)
			for j := range batch {
				out, err := ref.Prefill(refCaches[j], prompts[j], 0)
				if err != nil {
					t.Fatalf("reference prefill %d: %v", j, err)
				}
				wantPrefill[j] = append([]float32(nil), out...)
				got, err := ep.Prefill(epCaches[j], prompts[j], 0)
				if err != nil {
					t.Fatalf("EP prefill %d: %v", j, err)
				}
				compareLogits(t, fmt.Sprintf("EP%d batch%d prefill %d", len(devices), batch, j), wantPrefill[j], got)
				if argmax(got) != argmax(wantPrefill[j]) {
					t.Fatalf("EP batch%d prefill %d greedy differs", batch, j)
				}
			}
			beforeDecode := ep.EPGPUStats()
			var prefillCalls, prefillRows uint64
			for r := range beforeDecode {
				prefillCalls += beforeDecode[r].Calls - beforePrefill[r].Calls
				prefillRows += beforeDecode[r].Rows - beforePrefill[r].Rows
			}
			// A rank not selected by any prompt token gets no host work (and only metadata with
			// NCCL), so the fixture sums across ranks instead of requiring every rank to move.
			if prefillCalls == 0 || prefillRows == 0 {
				t.Fatalf("EP prefill ran no expert work: calls=%d rows=%d: before %+v after %+v",
					prefillCalls, prefillRows, beforePrefill, beforeDecode)
			}
			rankCalls := beforeDecode[0].Calls - beforePrefill[0].Calls
			rankLaunches := beforeDecode[0].Launches - beforePrefill[0].Launches
			if full {
				// Rank 0 runs one device-attention call per layer per prefill (the qkv/o GEMMs
				// and attention kernels are inside it) plus the lm_head; expert exchange adds
				// calls on top when rank 0 owns a selected expert.
				minCalls := uint64(batch * (cfg.Layers + 1))
				minLaunches := uint64(batch * cfg.Layers * 8)
				if rankCalls < minCalls {
					t.Fatalf("EP rank 0 made %d prefill calls, want at least %d for device attention plus lm_head", rankCalls, minCalls)
				}
				if rankLaunches < minLaunches {
					t.Fatalf("EP rank 0 launched %d prefill kernels, want at least %d for device attention", rankLaunches, minLaunches)
				}
			} else {
				// Without GPUFull the replicated dense projections run on rank 0 once per
				// prefill: one grouped q/k/v call and one o projection per layer, plus one
				// output projection.
				denseCalls := uint64(batch * (2*cfg.Layers + 1))
				if rankCalls < denseCalls {
					t.Fatalf("EP rank 0 made %d prefill calls, want at least %d for the dense projections", rankCalls, denseCalls)
				}
			}
			tokens := make([]int32, batch)
			for j := range tokens {
				tokens[j] = int32((j*13 + 3) % cfg.VocabSize)
			}
			for step := range steps {
				want, err := ref.DecodeStep(refCaches, tokens)
				if err != nil {
					t.Fatalf("reference step %d: %v", step, err)
				}
				got, err := ep.DecodeStep(epCaches, tokens)
				if err != nil {
					t.Fatalf("EP step %d: %v", step, err)
				}
				for j := range batch {
					w := want[j*cfg.VocabSize : (j+1)*cfg.VocabSize]
					g := got[j*cfg.VocabSize : (j+1)*cfg.VocabSize]
					compareLogits(t, fmt.Sprintf("EP%d batch%d step %d seq %d", len(devices), batch, step, j), w, g)
					if argmax(w) != argmax(g) {
						t.Fatalf("EP batch%d step %d seq %d greedy differs", batch, step, j)
					}
					tokens[j] = argmax(w)
				}
			}
			after := ep.EPGPUStats()
			var decodeCalls, expertRows uint64
			for r := range after {
				decodeCalls += after[r].Calls - beforeDecode[r].Calls
				expertRows += after[r].Rows - beforeDecode[r].Rows
			}
			// A rank whose experts were not selected in these steps gets no calls on the host
			// fallback (and only metadata calls with NCCL), so sum across ranks: at least one
			// rank must have run expert rows, or the decode compared two dense paths.
			if decodeCalls == 0 || expertRows == 0 {
				t.Fatalf("EP decode ran no expert work: calls=%d rows=%d: before %+v after %+v",
					decodeCalls, expertRows, beforeDecode, after)
			}
			if full {
				// Rank 0's decode must run one device-attention call per layer per step;
				// without it the attention kernels' launches would collapse and the CPU
				// fallback could hide.
				rankDecodeCalls := after[0].Calls - beforeDecode[0].Calls
				rankDecodeLaunches := after[0].Launches - beforeDecode[0].Launches
				minDecodeCalls := uint64(steps * cfg.Layers)
				minDecodeLaunches := uint64(steps * cfg.Layers * 8)
				if rankDecodeCalls < minDecodeCalls || rankDecodeLaunches < minDecodeLaunches {
					t.Fatalf("EP rank 0 decode calls=%d launches=%d, want at least %d/%d for device attention",
						rankDecodeCalls, rankDecodeLaunches, minDecodeCalls, minDecodeLaunches)
				}
			}
			if batch == 1 && full {
				// Forward must agree with DecodeStep under GPUFull: the device KV slot is the
				// authoritative cache, so both single-token entry points route through it.
				stepCache := mustCache(t, cfg, c.ctx)
				fwdCache := mustCache(t, cfg, c.ctx)
				defer ep.ReleaseDeviceKV(stepCache)
				defer ep.ReleaseDeviceKV(fwdCache)
				for _, cache := range []Cache{stepCache, fwdCache} {
					if _, err := ep.Prefill(cache, prompts[0], 0); err != nil {
						t.Fatalf("EP Forward fixture prefill: %v", err)
					}
				}
				stepOut, err := ep.DecodeStep([]Cache{stepCache}, []int32{tokens[0]})
				if err != nil {
					t.Fatalf("EP DecodeStep for Forward comparison: %v", err)
				}
				fwdOut, err := ep.Forward(fwdCache, int(tokens[0]), fwdCache.Len())
				if err != nil {
					t.Fatalf("EP Forward: %v", err)
				}
				compareLogits(t, "EP GPUFull Forward vs DecodeStep", append([]float32(nil), stepOut...), fwdOut)
			}
		})
	}
}

// TestExpertParallelHostFallback reruns TestExpertParallelFixture in a child process whose
// ORBIX_NCCL_LIB points at a missing file, so nccl.Available reports false from the first load
// and the host dispatch fallback is the one exercised. NCCL is loaded once per process, so the
// child is the only way to cover both transports in one test binary.
func TestExpertParallelHostFallback(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("EP fast path requires libcublas.so.12")
	}
	missing := filepath.Join(t.TempDir(), "missing-libnccl.so.2")
	cmd := exec.Command(os.Args[0], "-test.run=^(TestExpertParallelFixture|TestExpertParallelFixtureFourRanks)$", "-test.v=true")
	cmd.Env = append(os.Environ(), "ORBIX_NCCL_LIB="+missing)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("host-fallback child failed: %v\n%s", err, out)
	}
	if got := strings.Count(string(out), "expert exchange backend: NCCL=false"); got < 2 {
		t.Fatalf("host-fallback child did not report the host dispatch backend for both rank counts (got %d):\n%s", got, out)
	}
}

// TestGPUFullHeadDim128Fixture checks the device prefill and decode stack on a synthetic model
// whose head width is 128. Before the prefill kernel widened its tile, this shape was refused
// at load; the test pins the whole path (prefill + decode) against the CPU reference so the
// kernel geometry stays covered without a real checkpoint.
func TestGPUFullHeadDim128Fixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPUFull requires libcublas.so.12")
	}
	// hidden 256 with 2 heads gives head dim 128; the column counts stay multiples of 32 so the
	// quantized fixture encoder accepts every projection.
	c := tinyConfig{hidden: 256, layers: 2, heads: 2, kvHeads: 1, ffn: 256, ctx: 64, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	if cfg.HeadDim != 128 {
		t.Fatalf("fixture HeadDim = %d, want 128", cfg.HeadDim)
	}
	prompt := make([]int32, 8)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	refCache, err := NewKVCache(cfg, c.ctx)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.Prefill(refCache, prompt, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	dev := gpuTestDevice(t)
	m, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &dev, GPUFast: true, GPUFull: true, gpuAll: true})
	if err != nil {
		t.Fatalf("GPUFull load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	cache, err := NewKVCache(cfg, c.ctx)
	if err != nil {
		t.Fatal(err)
	}
	got, err := m.Prefill(cache, prompt, 0)
	if err != nil {
		t.Fatalf("GPUFull prefill: %v", err)
	}
	compareLogits(t, "GPUFull headDim=128 prefill", want, got)
	token := argmax(want)
	wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	out, err := m.DecodeStep([]Cache{cache}, []int32{token})
	if err != nil {
		t.Fatalf("GPUFull step: %v", err)
	}
	compareLogits(t, "GPUFull headDim=128 step", append([]float32(nil), wantStep...), out)
}

// TestExpertParallelGPUFullHeadDim128Fixture runs the EP GPUFull attention path on the same
// synthetic head-dim 128 model, so the per-layer prefill entry point (not only the dense
// whole-layer one) is covered at the widened head width.
func TestExpertParallelGPUFullHeadDim128Fixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("EP fast path requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 256, layers: 2, heads: 2, kvHeads: 1, ffn: 256, ctx: 64, vocab: 64, experts: 4, used: 2}
	encodings := denseProjections(c.layers)
	for i := range c.layers {
		encodings[fmt.Sprintf("blk.%d.ffn_gate_inp.weight", i)] = gguf.Q4_0
	}
	path := writeQuantizedTiny(t, c, encodings)
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	if cfg.HeadDim != 128 {
		t.Fatalf("fixture HeadDim = %d, want 128", cfg.HeadDim)
	}
	prompt := make([]int32, 8)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	refCache, err := NewKVCache(cfg, c.ctx)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.Prefill(refCache, prompt, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	devices := gpuParallelDevices(t, 2)[:2]
	ep, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUDevices: devices, Parallel: "ep", GPUFull: true})
	if err != nil {
		t.Fatalf("EP GPUFull load: %v", err)
	}
	t.Cleanup(func() { _ = ep.Close() })
	cache, err := NewKVCache(cfg, c.ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer ep.ReleaseDeviceKV(cache)
	got, err := ep.Prefill(cache, prompt, 0)
	if err != nil {
		t.Fatalf("EP GPUFull prefill: %v", err)
	}
	compareLogits(t, "EP GPUFull headDim=128 prefill", want, got)
	token := argmax(want)
	wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	out, err := ep.DecodeStep([]Cache{cache}, []int32{token})
	if err != nil {
		t.Fatalf("EP GPUFull step: %v", err)
	}
	compareLogits(t, "EP GPUFull headDim=128 step", append([]float32(nil), wantStep...), out)
}

// TestDeviceAttentionRejectsHeadDimAbove128 pins the widened kernel's upper bound: the prefill
// tile holds 128 dims, so a 256-wide head must fail at load rather than run a truncated kernel.
func TestDeviceAttentionRejectsHeadDimAbove128(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPUFull requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 512, layers: 1, heads: 2, kvHeads: 1, ffn: 512, ctx: 32, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	dev := gpuTestDevice(t)
	m, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &dev, GPUFast: true, GPUFull: true, gpuAll: true})
	if err == nil {
		_ = m.Close()
		t.Fatal("GPUFull accepted a head dim of 256")
	}
	if !strings.Contains(err.Error(), "head dim 256") {
		t.Fatalf("GPUFull head-dim error = %v, want it to name 256", err)
	}
	epCfg := tinyConfig{hidden: 512, layers: 1, heads: 2, kvHeads: 1, ffn: 512, ctx: 32, vocab: 64, experts: 4, used: 2}
	epPath := writeQuantizedTiny(t, epCfg, denseProjections(epCfg.layers))
	devices := gpuParallelDevices(t, 2)[:2]
	ep, err := NewWithOptions(epPath, Options{Workers: 4, GPUFast: true, GPUDevices: devices, Parallel: "ep", GPUFull: true})
	if err == nil {
		_ = ep.Close()
		t.Fatal("EP GPUFull accepted a head dim of 256")
	}
	if !strings.Contains(err.Error(), "head dim <= 128") {
		t.Fatalf("EP head-dim error = %v, want the <=128 requirement", err)
	}
}

// TestGPUFullAttentionSoftcapFixture runs the whole-layer device path on a synthetic
// llama-architecture model that declares a positive attention softcap. It pins both the kernel
// shape (attention_decode, attention_decode_batch and attention_prefill all take the cap) and
// the load-time gate (the feature is accepted) against the CPU reference.
func TestGPUFullAttentionSoftcapFixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPUFull requires libcublas.so.12")
	}
	// The llama archSpec does not default attn_logit_softcapping, but the config parser reads the
	// key for every architecture, so a llama fixture with the key exercises the cap.
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64, softcap: 30}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	if got := ref.Config().AttnSoftcap; got != 30 {
		t.Fatalf("fixture AttnSoftcap = %v, want 30", got)
	}
	cfg := ref.Config()
	prompt := make([]int32, 8)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	refCache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.Prefill(refCache, prompt, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	dev := gpuTestDevice(t)
	m, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &dev, GPUFast: true, GPUFull: true, gpuAll: true})
	if err != nil {
		t.Fatalf("GPUFull softcap load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	cache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	got, err := m.Prefill(cache, prompt, 0)
	if err != nil {
		t.Fatalf("GPUFull softcap prefill: %v", err)
	}
	compareLogits(t, "GPUFull attention softcap prefill", want, got)
	token := argmax(want)
	wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	out, err := m.DecodeStep([]Cache{cache}, []int32{token})
	if err != nil {
		t.Fatalf("GPUFull softcap step: %v", err)
	}
	compareLogits(t, "GPUFull attention softcap step", append([]float32(nil), wantStep...), out)

	// Two sequences in one DecodeStep exercise attention_decode_batch with the cap, which the
	// single-sequence step never reaches.
	prompts := [][]int32{prompt, make([]int32, 8)}
	for i := range prompts[1] {
		prompts[1][i] = int32((i*5 + 1) % cfg.VocabSize)
	}
	refPair, devPair := make([]Cache, 2), make([]Cache, 2)
	for i := range 2 {
		refPair[i], _ = NewKVCache(cfg, 128)
		devPair[i], _ = NewKVCache(cfg, 128)
		if _, err := ref.Prefill(refPair[i], prompts[i], 0); err != nil {
			t.Fatalf("reference pair prefill %d: %v", i, err)
		}
		if _, err := m.Prefill(devPair[i], prompts[i], 0); err != nil {
			t.Fatalf("GPUFull pair prefill %d: %v", i, err)
		}
	}
	pairTokens := []int32{argmax(want), int32(cfg.VocabSize - 1)}
	wantPair, err := ref.DecodeStep(refPair, append([]int32(nil), pairTokens...))
	if err != nil {
		t.Fatalf("reference batch step: %v", err)
	}
	gotPair, err := m.DecodeStep(devPair, append([]int32(nil), pairTokens...))
	if err != nil {
		t.Fatalf("GPUFull softcap batch step: %v", err)
	}
	compareLogits(t, "GPUFull attention softcap batch step", append([]float32(nil), wantPair...), gotPair)
}

// TestExpertParallelGPUFullSoftcapFixture runs the EP GPUFull attention path on a synthetic
// MoE fixture with an attention softcap, covering the per-layer prefill entry point and the
// rank-0 device attention kernels with the cap enabled.
func TestExpertParallelGPUFullSoftcapFixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("EP fast path requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64,
		experts: 4, used: 2, softcap: 30}
	encodings := denseProjections(c.layers)
	for i := range c.layers {
		encodings[fmt.Sprintf("blk.%d.ffn_gate_inp.weight", i)] = gguf.Q4_0
	}
	path := writeQuantizedTiny(t, c, encodings)
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	if got := ref.Config().AttnSoftcap; got != 30 {
		t.Fatalf("fixture AttnSoftcap = %v, want 30", got)
	}
	cfg := ref.Config()
	prompt := make([]int32, 8)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	refCache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.Prefill(refCache, prompt, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	devices := gpuParallelDevices(t, 2)[:2]
	ep, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUDevices: devices, Parallel: "ep", GPUFull: true})
	if err != nil {
		t.Fatalf("EP GPUFull softcap load: %v", err)
	}
	t.Cleanup(func() { _ = ep.Close() })
	cache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	defer ep.ReleaseDeviceKV(cache)
	got, err := ep.Prefill(cache, prompt, 0)
	if err != nil {
		t.Fatalf("EP GPUFull softcap prefill: %v", err)
	}
	compareLogits(t, "EP GPUFull attention softcap prefill", want, got)
	token := argmax(want)
	wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	out, err := ep.DecodeStep([]Cache{cache}, []int32{token})
	if err != nil {
		t.Fatalf("EP GPUFull softcap step: %v", err)
	}
	compareLogits(t, "EP GPUFull attention softcap step", append([]float32(nil), wantStep...), out)
}

// TestGPUFullPostNormsFixture runs the whole-layer device path on a synthetic gemma2 fixture,
// whose architecture sets PostNorms. The CPU reference and GPUFull must agree on prefill and
// decode, which pins the attention and FFN post-norms the CPU path applies before the residual.
func TestGPUFullPostNormsFixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPUFull requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64, postNorms: true}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	if !ref.Config().PostNorms {
		t.Fatalf("fixture did not load as a post-norm model: %+v", ref.Config())
	}
	cfg := ref.Config()
	prompt := make([]int32, 8)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	refCache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.Prefill(refCache, prompt, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	dev := gpuTestDevice(t)
	m, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &dev, GPUFast: true, GPUFull: true, gpuAll: true})
	if err != nil {
		t.Fatalf("GPUFull post-norm load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	cache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	got, err := m.Prefill(cache, prompt, 0)
	if err != nil {
		t.Fatalf("GPUFull post-norm prefill: %v", err)
	}
	compareLogits(t, "GPUFull post-norm prefill", want, got)
	token := argmax(want)
	wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	out, err := m.DecodeStep([]Cache{cache}, []int32{token})
	if err != nil {
		t.Fatalf("GPUFull post-norm step: %v", err)
	}
	compareLogits(t, "GPUFull post-norm step", append([]float32(nil), wantStep...), out)

	// Two sequences in one DecodeStep exercise the batch path's post-norm residuals.
	prompts := [][]int32{prompt, make([]int32, 8)}
	for i := range prompts[1] {
		prompts[1][i] = int32((i*5 + 1) % cfg.VocabSize)
	}
	refPair, devPair := make([]Cache, 2), make([]Cache, 2)
	for i := range 2 {
		refPair[i], _ = NewKVCache(cfg, 128)
		devPair[i], _ = NewKVCache(cfg, 128)
		if _, err := ref.Prefill(refPair[i], prompts[i], 0); err != nil {
			t.Fatalf("reference pair prefill %d: %v", i, err)
		}
		if _, err := m.Prefill(devPair[i], prompts[i], 0); err != nil {
			t.Fatalf("GPUFull pair prefill %d: %v", i, err)
		}
	}
	pairTokens := []int32{argmax(want), int32(cfg.VocabSize - 1)}
	wantPair, err := ref.DecodeStep(refPair, append([]int32(nil), pairTokens...))
	if err != nil {
		t.Fatalf("reference batch step: %v", err)
	}
	gotPair, err := m.DecodeStep(devPair, append([]int32(nil), pairTokens...))
	if err != nil {
		t.Fatalf("GPUFull post-norm batch step: %v", err)
	}
	compareLogits(t, "GPUFull post-norm batch step", append([]float32(nil), wantPair...), gotPair)
}

// TestExpertParallelGPUFullPostNormsFixture runs the EP GPUFull attention path on the same
// post-norm fixture, covering the per-layer attention post-norm before the CPU MoE FFN.
func TestExpertParallelGPUFullPostNormsFixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("EP fast path requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64,
		experts: 4, used: 2, postNorms: true}
	encodings := denseProjections(c.layers)
	for i := range c.layers {
		encodings[fmt.Sprintf("blk.%d.ffn_gate_inp.weight", i)] = gguf.Q4_0
	}
	path := writeQuantizedTiny(t, c, encodings)
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	if !ref.Config().PostNorms {
		t.Fatalf("fixture did not load as a post-norm model")
	}
	cfg := ref.Config()
	prompt := make([]int32, 8)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	refCache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.Prefill(refCache, prompt, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	devices := gpuParallelDevices(t, 2)[:2]
	ep, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUDevices: devices, Parallel: "ep", GPUFull: true})
	if err != nil {
		t.Fatalf("EP GPUFull post-norm load: %v", err)
	}
	t.Cleanup(func() { _ = ep.Close() })
	cache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	defer ep.ReleaseDeviceKV(cache)
	got, err := ep.Prefill(cache, prompt, 0)
	if err != nil {
		t.Fatalf("EP GPUFull post-norm prefill: %v", err)
	}
	compareLogits(t, "EP GPUFull post-norm prefill", want, got)
	token := argmax(want)
	wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	out, err := ep.DecodeStep([]Cache{cache}, []int32{token})
	if err != nil {
		t.Fatalf("EP GPUFull post-norm step: %v", err)
	}
	compareLogits(t, "EP GPUFull post-norm step", append([]float32(nil), wantStep...), out)
}

// TestParallelPostNormsFixtures runs the tensor-parallel and pipeline-parallel device paths on
// the gemma2 post-norm fixture, so the shared post-norm, sliding-window and GELU wiring is
// exercised beyond single-device GPUFull and EP.
func TestParallelPostNormsFixtures(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPUFull requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64, postNorms: true}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	if !cfg.PostNorms {
		t.Fatal("fixture did not load as a post-norm model")
	}
	prompt := make([]int32, 8)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	devices := gpuParallelDevices(t, 2)[:2]
	for _, mode := range []string{"pp", "tp"} {
		t.Run(mode, func(t *testing.T) {
			// A fresh reference cache per mode: the reference model advances its cache on
			// every DecodeStep, so a shared cache would make the second mode compare steps
			// at different positions.
			refCache, err := NewKVCache(cfg, 128)
			if err != nil {
				t.Fatal(err)
			}
			want, err := ref.Prefill(refCache, prompt, 0)
			if err != nil {
				t.Fatalf("reference prefill: %v", err)
			}
			m, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUFull: true,
				GPUDevices: devices, Parallel: mode})
			if err != nil {
				t.Fatalf("%s post-norm load: %v", mode, err)
			}
			t.Cleanup(func() { _ = m.Close() })
			cache, err := NewKVCache(cfg, 128)
			if err != nil {
				t.Fatal(err)
			}
			got, err := m.Prefill(cache, prompt, 0)
			if err != nil {
				t.Fatalf("%s post-norm prefill: %v", mode, err)
			}
			compareLogits(t, mode+" post-norm prefill", want, got)
			token := argmax(want)
			wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
			if err != nil {
				t.Fatalf("reference step: %v", err)
			}
			out, err := m.DecodeStep([]Cache{cache}, []int32{token})
			if err != nil {
				t.Fatalf("%s post-norm step: %v", mode, err)
			}
			compareLogits(t, mode+" post-norm step", append([]float32(nil), wantStep...), out)
		})
	}
}

// TestGPUFullQKNormFixture runs the whole-layer device path on a synthetic qwen3 fixture, whose
// architecture sets QKNorm. The CPU reference and GPUFull must agree on prefill and decode,
// which pins the per-head q/k RMSNorm that runs before RoPE in the CPU path.
func TestGPUFullQKNormFixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPUFull requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64, qkNorm: true}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	if !ref.Config().QKNorm {
		t.Fatalf("fixture did not load as a QK-norm model: %+v", ref.Config())
	}
	cfg := ref.Config()
	prompt := make([]int32, 8)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	refCache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.Prefill(refCache, prompt, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	dev := gpuTestDevice(t)
	m, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &dev, GPUFast: true, GPUFull: true, gpuAll: true})
	if err != nil {
		t.Fatalf("GPUFull qk-norm load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	cache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	got, err := m.Prefill(cache, prompt, 0)
	if err != nil {
		t.Fatalf("GPUFull qk-norm prefill: %v", err)
	}
	compareLogits(t, "GPUFull qk-norm prefill", want, got)
	token := argmax(want)
	wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	out, err := m.DecodeStep([]Cache{cache}, []int32{token})
	if err != nil {
		t.Fatalf("GPUFull qk-norm step: %v", err)
	}
	compareLogits(t, "GPUFull qk-norm step", append([]float32(nil), wantStep...), out)

	// A two-sequence batch decode exercises the batched q/k norm path.
	prompts := [][]int32{prompt, make([]int32, 8)}
	for i := range prompts[1] {
		prompts[1][i] = int32((i*5 + 1) % cfg.VocabSize)
	}
	refPair, devPair := make([]Cache, 2), make([]Cache, 2)
	for i := range 2 {
		refPair[i], _ = NewKVCache(cfg, 128)
		devPair[i], _ = NewKVCache(cfg, 128)
		if _, err := ref.Prefill(refPair[i], prompts[i], 0); err != nil {
			t.Fatalf("reference pair prefill %d: %v", i, err)
		}
		if _, err := m.Prefill(devPair[i], prompts[i], 0); err != nil {
			t.Fatalf("GPUFull pair prefill %d: %v", i, err)
		}
	}
	pairTokens := []int32{argmax(want), int32(cfg.VocabSize - 1)}
	wantPair, err := ref.DecodeStep(refPair, append([]int32(nil), pairTokens...))
	if err != nil {
		t.Fatalf("reference batch step: %v", err)
	}
	gotPair, err := m.DecodeStep(devPair, append([]int32(nil), pairTokens...))
	if err != nil {
		t.Fatalf("GPUFull qk-norm batch step: %v", err)
	}
	compareLogits(t, "GPUFull qk-norm batch step", append([]float32(nil), wantPair...), gotPair)
}

// TestExpertParallelGPUFullQKNormFixture runs the EP GPUFull attention path on a synthetic qwen3
// fixture, covering the per-layer q/k norm before RoPE on rank 0 with an MoE FFN.
func TestExpertParallelGPUFullQKNormFixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("EP fast path requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64,
		experts: 4, used: 2, qkNorm: true}
	encodings := denseProjections(c.layers)
	for i := range c.layers {
		encodings[fmt.Sprintf("blk.%d.ffn_gate_inp.weight", i)] = gguf.Q4_0
	}
	path := writeQuantizedTiny(t, c, encodings)
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	if !ref.Config().QKNorm {
		t.Fatal("fixture did not load as a QK-norm model")
	}
	cfg := ref.Config()
	prompt := make([]int32, 8)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	refCache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.Prefill(refCache, prompt, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	devices := gpuParallelDevices(t, 2)[:2]
	ep, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUDevices: devices, Parallel: "ep", GPUFull: true})
	if err != nil {
		t.Fatalf("EP GPUFull qk-norm load: %v", err)
	}
	t.Cleanup(func() { _ = ep.Close() })
	cache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	defer ep.ReleaseDeviceKV(cache)
	got, err := ep.Prefill(cache, prompt, 0)
	if err != nil {
		t.Fatalf("EP GPUFull qk-norm prefill: %v", err)
	}
	compareLogits(t, "EP GPUFull qk-norm prefill", want, got)
	token := argmax(want)
	wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	out, err := ep.DecodeStep([]Cache{cache}, []int32{token})
	if err != nil {
		t.Fatalf("EP GPUFull qk-norm step: %v", err)
	}
	compareLogits(t, "EP GPUFull qk-norm step", append([]float32(nil), wantStep...), out)
}

// TestParallelQKNormFixtures runs PP and TP on the qwen3 QK-norm fixture.
func TestParallelQKNormFixtures(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPUFull requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64, qkNorm: true}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	if !ref.Config().QKNorm {
		t.Fatal("fixture did not load as a QK-norm model")
	}
	cfg := ref.Config()
	prompt := make([]int32, 8)
	for i := range prompt {
		prompt[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	devices := gpuParallelDevices(t, 2)[:2]
	for _, mode := range []string{"pp", "tp"} {
		t.Run(mode, func(t *testing.T) {
			refCache, err := NewKVCache(cfg, 128)
			if err != nil {
				t.Fatal(err)
			}
			want, err := ref.Prefill(refCache, prompt, 0)
			if err != nil {
				t.Fatalf("reference prefill: %v", err)
			}
			m, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUFull: true,
				GPUDevices: devices, Parallel: mode})
			if err != nil {
				t.Fatalf("%s qk-norm load: %v", mode, err)
			}
			t.Cleanup(func() { _ = m.Close() })
			cache, err := NewKVCache(cfg, 128)
			if err != nil {
				t.Fatal(err)
			}
			got, err := m.Prefill(cache, prompt, 0)
			if err != nil {
				t.Fatalf("%s qk-norm prefill: %v", mode, err)
			}
			compareLogits(t, mode+" qk-norm prefill", want, got)
			token := argmax(want)
			wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
			if err != nil {
				t.Fatalf("reference step: %v", err)
			}
			out, err := m.DecodeStep([]Cache{cache}, []int32{token})
			if err != nil {
				t.Fatalf("%s qk-norm step: %v", mode, err)
			}
			compareLogits(t, mode+" qk-norm step", append([]float32(nil), wantStep...), out)
		})
	}
}

// TestDecodeContextParallelQKNormFixture runs DCP2 on the qwen3 QK-norm fixture, covering the
// sharded q/k heads' per-head norm before each rank's RoPE.
func TestDecodeContextParallelQKNormFixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !nccl.Available() {
		t.Skip("DCP requires libnccl.so.2")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64, qkNorm: true}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	if !ref.Config().QKNorm {
		t.Fatal("fixture did not load as a QK-norm model")
	}
	cfg := ref.Config()
	prompt := make([]int32, 8)
	for i := range prompt {
		prompt[i] = int32((i*5 + 3) % cfg.VocabSize)
	}
	refCache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.Prefill(refCache, prompt, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	devices := gpuParallelDevices(t, 2)[:2]
	dcp, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUFull: true,
		GPUDevices: devices, Parallel: "dcp"})
	if err != nil {
		t.Fatalf("DCP qk-norm load: %v", err)
	}
	t.Cleanup(func() { _ = dcp.Close() })
	cache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	got, err := dcp.Prefill(cache, prompt, 0)
	if err != nil {
		t.Fatalf("DCP qk-norm prefill: %v", err)
	}
	compareLogits(t, "DCP qk-norm prefill", want, got)
	token := argmax(want)
	wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	out, err := dcp.DecodeStep([]Cache{cache}, []int32{token})
	if err != nil {
		t.Fatalf("DCP qk-norm step: %v", err)
	}
	compareLogits(t, "DCP qk-norm step", append([]float32(nil), wantStep...), out)
}

// TestGPUFullEmbedMatchesCPU pins the embedding contract under GPUFull: Embed pools the residual
// stream left in the batch scratch by Prefill, so a device prefill that returns only logits and
// leaves the token embeddings in b.x would silently produce the wrong vector. The CPU reference
// and GPUFull must agree within the fast-path tolerance.
func TestGPUFullEmbedMatchesCPU(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPUFull requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	dev := gpuTestDevice(t)
	m, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &dev, GPUFast: true, GPUFull: true, gpuAll: true})
	if err != nil {
		t.Fatalf("GPUFull load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	cfg := ref.Config()
	seqs := [][]int32{
		{1, 2, 3, 4},
		{5, 6, 7, 8, 9, 10, 11, 12},
		{13},
	}
	refCaches := make([]Cache, len(seqs))
	devCaches := make([]Cache, len(seqs))
	for i := range seqs {
		refCaches[i], _ = NewKVCache(cfg, 128)
		devCaches[i], _ = NewKVCache(cfg, 128)
	}
	want, err := ref.Embed(refCaches, seqs)
	if err != nil {
		t.Fatalf("reference Embed: %v", err)
	}
	got, err := m.Embed(devCaches, seqs)
	if err != nil {
		t.Fatalf("GPUFull Embed: %v", err)
	}
	for i := range seqs {
		compareLogits(t, fmt.Sprintf("GPUFull embed seq %d", i), want[i], got[i])
	}

	// A shorter sequence after a longer one must still pool its own rows (batch scratch reuse).
	refCaches = []Cache{mustCache(t, cfg, 128)}
	devCaches = []Cache{mustCache(t, cfg, 128)}
	want, err = ref.Embed(refCaches, [][]int32{{1, 2}})
	if err != nil {
		t.Fatalf("reference second Embed: %v", err)
	}
	got, err = m.Embed(devCaches, [][]int32{{1, 2}})
	if err != nil {
		t.Fatalf("GPUFull second Embed: %v", err)
	}
	compareLogits(t, "GPUFull embed after longer batch", want[0], got[0])

	// More sequences than the eight device KV slots must work: Embed releases each slot after
	// pooling it, so a batch of ten cannot exhaust the table.
	many := make([][]int32, 10)
	for i := range many {
		many[i] = []int32{int32(i + 1), int32((i*3 + 2) % cfg.VocabSize)}
	}
	caches := make([]Cache, len(many))
	for i := range caches {
		caches[i], _ = NewKVCache(cfg, 128)
	}
	got, err = m.Embed(caches, many)
	if err != nil {
		t.Fatalf("GPUFull Embed with %d sequences: %v", len(many), err)
	}
	if len(got) != len(many) || len(got[0]) != cfg.Hidden {
		t.Fatalf("many-sequence Embed returned %d vectors of width %d", len(got), len(got[0]))
	}
}

// TestParallelEmbedFixtures checks Embed under every parallel GPUFull mode: the device prefill
// must hand the final residual rows back to the host in each mode, not just the single-GPU one.
func TestParallelEmbedFixtures(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPUFull requires libcublas.so.12")
	}
	if !nccl.Available() {
		t.Skip("parallel GPUFull modes require libnccl.so.2")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	seqs := [][]int32{{1, 2, 3, 4}, {5, 6, 7, 8, 9}}
	refCaches := make([]Cache, len(seqs))
	for i := range seqs {
		refCaches[i], _ = NewKVCache(cfg, 128)
	}
	want, err := ref.Embed(refCaches, seqs)
	if err != nil {
		t.Fatalf("reference Embed: %v", err)
	}
	devices := gpuParallelDevices(t, 2)[:2]
	for _, mode := range []string{"pp", "tp", "dcp"} {
		t.Run(mode, func(t *testing.T) {
			m, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUFull: true,
				GPUDevices: devices, Parallel: mode})
			if err != nil {
				t.Fatalf("%s load: %v", mode, err)
			}
			t.Cleanup(func() { _ = m.Close() })
			caches := make([]Cache, len(seqs))
			for i := range seqs {
				caches[i], _ = NewKVCache(cfg, 128)
			}
			got, err := m.Embed(caches, seqs)
			if err != nil {
				t.Fatalf("%s Embed: %v", mode, err)
			}
			for i := range seqs {
				compareLogits(t, fmt.Sprintf("%s embed seq %d", mode, i), want[i], got[i])
			}
		})
	}
}

// TestExpertParallelEmbedFixture checks Embed under EP GPUFull: attention runs on rank 0 and the
// MoE FFN on the owner ranks, so the residual rows must still come back to the host for pooling.
func TestExpertParallelEmbedFixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("EP fast path requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64,
		experts: 4, used: 2}
	encodings := denseProjections(c.layers)
	for i := range c.layers {
		encodings[fmt.Sprintf("blk.%d.ffn_gate_inp.weight", i)] = gguf.Q4_0
	}
	path := writeQuantizedTiny(t, c, encodings)
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	seqs := [][]int32{{1, 2, 3, 4}, {5, 6, 7, 8, 9}}
	refCaches := make([]Cache, len(seqs))
	for i := range seqs {
		refCaches[i], _ = NewKVCache(cfg, 128)
	}
	want, err := ref.Embed(refCaches, seqs)
	if err != nil {
		t.Fatalf("reference Embed: %v", err)
	}
	devices := gpuParallelDevices(t, 2)[:2]
	ep, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUDevices: devices, Parallel: "ep", GPUFull: true})
	if err != nil {
		t.Fatalf("EP load: %v", err)
	}
	t.Cleanup(func() { _ = ep.Close() })
	caches := make([]Cache, len(seqs))
	for i := range seqs {
		caches[i], _ = NewKVCache(cfg, 128)
	}
	defer ep.ReleaseDeviceKV(caches[0])
	defer ep.ReleaseDeviceKV(caches[1])
	got, err := ep.Embed(caches, seqs)
	if err != nil {
		t.Fatalf("EP Embed: %v", err)
	}
	for i := range seqs {
		compareLogits(t, fmt.Sprintf("EP embed seq %d", i), want[i], got[i])
	}
}

// TestGPUFullEmbedPagedCache checks Embed under GPUFull with a pooled prefix-indexed paged cache:
// prefill runs on the device and writes the new positions into host blocks, the pooled vector must
// match the reference, and a reset cache must produce the same vector again.
func TestGPUFullEmbedPagedCache(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPUFull requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	dev := gpuTestDevice(t)
	m, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &dev, GPUFast: true, GPUFull: true, gpuAll: true})
	if err != nil {
		t.Fatalf("GPUFull load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 4, Blocks: 16})
	if err != nil {
		t.Fatal(err)
	}
	pool.EnablePrefixCache()
	seq := []int32{1, 2, 3, 4, 5, 6}
	refCache, _ := NewKVCache(cfg, 128)
	want, err := ref.Embed([]Cache{refCache}, [][]int32{seq})
	if err != nil {
		t.Fatalf("reference Embed: %v", err)
	}
	paged := pool.New()
	got, err := m.Embed([]Cache{paged}, [][]int32{seq})
	if err != nil {
		t.Fatalf("GPUFull paged Embed: %v", err)
	}
	compareLogits(t, "GPUFull paged embed", want[0], got[0])
	if err := paged.Reset(); err != nil {
		t.Fatalf("reset paged cache: %v", err)
	}
	// A second pass through the same reset cache must match the first, i.e. no stale KV.
	got2, err := m.Embed([]Cache{paged}, [][]int32{seq})
	if err != nil {
		t.Fatalf("GPUFull paged Embed after reset: %v", err)
	}
	compareLogits(t, "GPUFull paged embed after reset", want[0], got2[0])
}

// TestExpertParallelEncodedExpertsFixture runs EP2 with Q4_0/Q8_0 expert stacks: the loader keeps
// each expert encoded, enableEP reuses those matrices without widening a second copy, and the
// GPU expert FFN must match the quantized CPU reference on prefill and decode.
func TestExpertParallelEncodedExpertsFixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("EP fast path requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64, experts: 4, used: 2}
	encodings := denseProjections(c.layers)
	for i := range c.layers {
		p := fmt.Sprintf("blk.%d.", i)
		encodings[p+"ffn_gate_inp.weight"] = gguf.Q4_0
		encodings[p+"ffn_gate_exps.weight"] = gguf.Q4_0
		encodings[p+"ffn_up_exps.weight"] = gguf.Q8_0
		encodings[p+"ffn_down_exps.weight"] = gguf.Q4_0
	}
	path := writeQuantizedTiny(t, c, encodings)
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	layer := &ref.W.Layers[0]
	if len(layer.qExpertGate) != c.experts || len(layer.qExpertUp) != c.experts || len(layer.qExpertDown) != c.experts {
		t.Fatalf("reference encoded expert stacks = %d/%d/%d, want %d each",
			len(layer.qExpertGate), len(layer.qExpertUp), len(layer.qExpertDown), c.experts)
	}
	cfg := ref.Config()
	devices := gpuParallelDevices(t, 2)[:2]
	for _, full := range []bool{false, true} {
		t.Run(fmt.Sprintf("gpu-full=%t", full), func(t *testing.T) {
			ep, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUDevices: devices,
				Parallel: "ep", GPUFull: full})
			if err != nil {
				t.Fatalf("EP load: %v", err)
			}
			t.Cleanup(func() { _ = ep.Close() })
			epLayer := &ep.W.Layers[0]
			if len(epLayer.qExpertGate) != c.experts || len(epLayer.qExpertUp) != c.experts ||
				len(epLayer.qExpertDown) != c.experts {
				t.Fatalf("EP load did not keep the encoded expert stacks")
			}
			prompts := [][]int32{
				{1, 2, 3, 4, 5, 6, 7, 8},
				{9, 10, 11, 12, 13, 14, 15, 16},
			}
			refCaches := make([]Cache, len(prompts))
			epCaches := make([]Cache, len(prompts))
			for i := range prompts {
				refCaches[i], _ = NewKVCache(cfg, 128)
				epCaches[i], _ = NewKVCache(cfg, 128)
				want, err := ref.Prefill(refCaches[i], prompts[i], 0)
				if err != nil {
					t.Fatalf("reference prefill %d: %v", i, err)
				}
				got, err := ep.Prefill(epCaches[i], prompts[i], 0)
				if err != nil {
					t.Fatalf("EP prefill %d: %v", i, err)
				}
				compareLogits(t, fmt.Sprintf("encoded-expert EP prefill %d", i), want, got)
			}
			defer func() {
				for _, c := range epCaches {
					ep.ReleaseDeviceKV(c)
				}
			}()
			tokens := []int32{6, 10}
			want, err := ref.DecodeStep(refCaches, append([]int32(nil), tokens...))
			if err != nil {
				t.Fatalf("reference DecodeStep: %v", err)
			}
			got, err := ep.DecodeStep(epCaches, append([]int32(nil), tokens...))
			if err != nil {
				t.Fatalf("EP DecodeStep: %v", err)
			}
			compareLogits(t, "encoded-expert EP batch decode", append([]float32(nil), want...), got)
		})
	}
}

// TestDecodeContextParallelFourRanksFixture runs DCP4 on a synthetic quantized fixture whose
// 8 q heads and 4 KV heads split evenly across four ranks: each rank owns two q heads and one
// KV head, all-reduces its o partial, and must match the CPU reference on prefill and decode.
func TestDecodeContextParallelFourRanksFixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !nccl.Available() {
		t.Skip("DCP requires libnccl.so.2")
	}
	devices := gpuParallelDevices(t, 4)[:4]
	c := tinyConfig{hidden: 128, layers: 2, heads: 8, kvHeads: 4, ffn: 128, ctx: 128, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	prompt := make([]int32, 8)
	for i := range prompt {
		prompt[i] = int32((i*5 + 3) % cfg.VocabSize)
	}
	refCache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.Prefill(refCache, prompt, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	dcp, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUFull: true,
		GPUDevices: devices, Parallel: "dcp"})
	if err != nil {
		t.Fatalf("DCP4 load: %v", err)
	}
	t.Cleanup(func() { _ = dcp.Close() })
	q, kv := dcp.DCPHeads()
	if q != 2 || kv != 1 {
		t.Fatalf("DCP4 heads = %d q / %d kv, want 2/1", q, kv)
	}
	if got := len(dcp.DCPGPUStats()); got != 4 {
		t.Fatalf("DCP4 has %d rank stats, want 4", got)
	}
	cache, err := NewKVCache(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	got, err := dcp.Prefill(cache, prompt, 0)
	if err != nil {
		t.Fatalf("DCP4 prefill: %v", err)
	}
	compareLogits(t, "DCP4 prefill", want, got)
	token := argmax(want)
	wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{token})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	out, err := dcp.DecodeStep([]Cache{cache}, []int32{token})
	if err != nil {
		t.Fatalf("DCP4 step: %v", err)
	}
	compareLogits(t, "DCP4 step", append([]float32(nil), wantStep...), out)
}

// TestDecodeContextParallelRejectsIndivisibleHeadSplit pins the rank-count check: a model with
// 6 q and 2 KV heads cannot split evenly across 3 DCP ranks, and the error names both counts.
func TestDecodeContextParallelRejectsIndivisibleHeadSplit(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !nccl.Available() {
		t.Skip("DCP requires libnccl.so.2")
	}
	devices := gpuParallelDevices(t, 3)[:3]
	c := tinyConfig{hidden: 96, layers: 1, heads: 6, kvHeads: 2, ffn: 128, ctx: 64, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	_, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUFull: true,
		GPUDevices: devices, Parallel: "dcp"})
	if err == nil {
		t.Fatal("DCP accepted 3 ranks for Heads=6 KVHeads=2")
	}
	for _, want := range []string{"even q/KV head split across 3 ranks", "Heads=6 KVHeads=2"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("error = %v, want substring %q", err, want)
		}
	}
}

func gpuCalls(stats []qmat.GPUStats) uint64 {
	var total uint64
	for _, st := range stats {
		total += st.Calls
	}
	return total
}

// TestGPUFullPrefixPartialReuseFixture checks the device incremental prefill path: a paged prefix
// cache that adopts whole blocks and then prefills a suffix must upload the prefix, run the
// suffix on the device, write the new positions back into fresh host blocks, and match a plain
// prefill both immediately and after a decode step. It runs on the single-device GPUFull path.
func TestGPUFullPrefixPartialReuseFixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPUFull requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	dev := gpuTestDevice(t)
	m, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &dev, GPUFast: true, GPUFull: true, gpuAll: true})
	if err != nil {
		t.Fatalf("GPUFull load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })

	short := make([]int32, 8)
	for i := range short {
		short[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	long := append(append([]int32(nil), short...), 1, 2, 3, 4, 5, 6, 7, 8)

	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 4, Blocks: 32})
	if err != nil {
		t.Fatal(err)
	}
	pool.EnablePrefixCache()
	first := pool.New()
	if _, err := m.PrefillWithPrefix(first, short, 0); err != nil {
		t.Fatalf("first prefix prefill: %v", err)
	}
	plainRefCache := mustCache(t, cfg, 128)
	wantPrefill, err := ref.Prefill(plainRefCache, long, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	wantStep, err := ref.DecodeStep([]Cache{plainRefCache}, []int32{9})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}

	partial := pool.New()
	before := gpuCalls(m.GPURanks())
	got, err := m.PrefillWithPrefix(partial, long, 0)
	if err != nil {
		t.Fatalf("partial prefix prefill: %v", err)
	}
	if after := gpuCalls(m.GPURanks()); after <= before {
		t.Fatalf("partial prefix prefill did not run on the device (GPU calls %d -> %d)", before, after)
	}
	if n := partial.ReusedPositions(); n != len(short) {
		t.Fatalf("partial prefix reused %d positions, want %d", n, len(short))
	}
	compareLogits(t, "GPUFull partial prefix prefill", wantPrefill, got)
	step, err := m.DecodeStep([]Cache{partial}, []int32{9})
	if err != nil {
		t.Fatalf("partial prefix step: %v", err)
	}
	compareLogits(t, "GPUFull partial prefix step", wantStep, step)

	// The first cache's shared blocks must be untouched by the second request's write-back.
	firstStep, err := m.DecodeStep([]Cache{first}, []int32{9})
	if err != nil {
		t.Fatalf("first cache step: %v", err)
	}
	refFirst := mustCache(t, cfg, 128)
	if _, err := ref.Prefill(refFirst, short, 0); err != nil {
		t.Fatalf("reference first prefill: %v", err)
	}
	wantFirst, err := ref.DecodeStep([]Cache{refFirst}, []int32{9})
	if err != nil {
		t.Fatalf("reference first step: %v", err)
	}
	compareLogits(t, "first cache after second request", wantFirst, firstStep)
}

// TestGPUFullParallelPrefixIncrementalFixtures runs the incremental-prefix device prefill path on PP,
// TP and DCP: a shared block prefix is uploaded into the device slot, the suffix runs on the
// device, and the new positions are written back into fresh host blocks. Every mode must match
// the CPU reference on the suffix prefill and one decode step.
func TestGPUFullParallelPrefixIncrementalFixtures(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPUFull requires libcublas.so.12")
	}
	if !nccl.Available() {
		t.Skip("parallel GPUFull modes require libnccl.so.2")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	short := make([]int32, 8)
	for i := range short {
		short[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	long := append(append([]int32(nil), short...), 1, 2, 3, 4, 5, 6, 7, 8)
	refCache := mustCache(t, cfg, 128)
	wantPrefill, err := ref.Prefill(refCache, long, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{9})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	devices := gpuParallelDevices(t, 2)[:2]
	for _, mode := range []string{"pp", "tp", "dcp"} {
		t.Run(mode, func(t *testing.T) {
			m, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUFull: true,
				GPUDevices: devices, Parallel: mode})
			if err != nil {
				t.Fatalf("%s load: %v", mode, err)
			}
			t.Cleanup(func() { _ = m.Close() })
			pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 4, Blocks: 32})
			if err != nil {
				t.Fatal(err)
			}
			pool.EnablePrefixCache()
			first := pool.New()
			if _, err := m.PrefillWithPrefix(first, short, 0); err != nil {
				t.Fatalf("%s first prefix prefill: %v", mode, err)
			}
			partial := pool.New()
			before := gpuCalls(m.GPURanks())
			got, err := m.PrefillWithPrefix(partial, long, 0)
			if err != nil {
				t.Fatalf("%s partial prefix prefill: %v", mode, err)
			}
			if after := gpuCalls(m.GPURanks()); after <= before {
				t.Fatalf("%s partial prefix prefill did not run on the device (GPU calls %d -> %d)",
					mode, before, after)
			}
			if n := partial.ReusedPositions(); n != len(short) {
				t.Fatalf("%s partial prefix reused %d positions, want %d", mode, n, len(short))
			}
			compareLogits(t, mode+" partial prefix prefill", wantPrefill, got)
			step, err := m.DecodeStep([]Cache{partial}, []int32{9})
			if err != nil {
				t.Fatalf("%s partial prefix step: %v", mode, err)
			}
			compareLogits(t, mode+" partial prefix step", wantStep, step)
			m.ReleaseDeviceKV(first)
			m.ReleaseDeviceKV(partial)
		})
	}
}

// TestExpertParallelPrefixIncrementalFixture checks the same incremental-prefix path under EP
// GPUFull, where rank 0 owns the device KV and the expert FFN stays on owner ranks.
func TestExpertParallelPrefixIncrementalFixture(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("EP fast path requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64,
		experts: 4, used: 2}
	encodings := denseProjections(c.layers)
	for i := range c.layers {
		encodings[fmt.Sprintf("blk.%d.ffn_gate_inp.weight", i)] = gguf.Q4_0
	}
	path := writeQuantizedTiny(t, c, encodings)
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	short := make([]int32, 8)
	for i := range short {
		short[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	long := append(append([]int32(nil), short...), 1, 2, 3, 4, 5, 6, 7, 8)
	refCache := mustCache(t, cfg, 128)
	wantPrefill, err := ref.Prefill(refCache, long, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{9})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	devices := gpuParallelDevices(t, 2)[:2]
	ep, err := NewWithOptions(path, Options{Workers: 4, GPUFast: true, GPUDevices: devices,
		Parallel: "ep", GPUFull: true})
	if err != nil {
		t.Fatalf("EP load: %v", err)
	}
	t.Cleanup(func() { _ = ep.Close() })
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 4, Blocks: 32})
	if err != nil {
		t.Fatal(err)
	}
	pool.EnablePrefixCache()
	first := pool.New()
	if _, err := ep.PrefillWithPrefix(first, short, 0); err != nil {
		t.Fatalf("EP first prefix prefill: %v", err)
	}
	partial := pool.New()
	before := gpuCalls(ep.GPURanks())
	got, err := ep.PrefillWithPrefix(partial, long, 0)
	if err != nil {
		t.Fatalf("EP partial prefix prefill: %v", err)
	}
	if after := gpuCalls(ep.GPURanks()); after <= before {
		t.Fatalf("EP partial prefix prefill did not run on the device (GPU calls %d -> %d)", before, after)
	}
	if n := partial.ReusedPositions(); n != len(short) {
		t.Fatalf("EP partial prefix reused %d positions, want %d", n, len(short))
	}
	compareLogits(t, "EP partial prefix prefill", wantPrefill, got)
	step, err := ep.DecodeStep([]Cache{partial}, []int32{9})
	if err != nil {
		t.Fatalf("EP partial prefix step: %v", err)
	}
	compareLogits(t, "EP partial prefix step", wantStep, step)
	ep.ReleaseDeviceKV(first)
	ep.ReleaseDeviceKV(partial)
}

// TestGPUFullPrefixPartialBlockUsesDevice checks a prompt whose tail is a partial block: the
// adopted whole block uploads into the device slot, the suffix (including the partial block) runs
// through device prefill, and the new positions write back into fresh host blocks without
// touching the adopted block. Both requests must match the reference logits and decode step.
func TestGPUFullPrefixPartialBlockUsesDevice(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPUFull requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	dev := gpuTestDevice(t)
	m, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &dev, GPUFast: true, GPUFull: true, gpuAll: true})
	if err != nil {
		t.Fatalf("GPUFull load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })

	// BlockSize 8, short prefix 12: the prompt fills one block and leaves a 4-position partial
	// block. A longer prompt adopts the whole block (8 tokens) and writes the rest, including the
	// partial tail, through device prefill.
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 8, Blocks: 32})
	if err != nil {
		t.Fatal(err)
	}
	pool.EnablePrefixCache()
	short := make([]int32, 12)
	for i := range short {
		short[i] = int32((i*5 + 1) % cfg.VocabSize)
	}
	long := append(append([]int32(nil), short...), 2, 3, 4, 5, 6, 7)
	first := pool.New()
	if _, err := m.PrefillWithPrefix(first, short, 0); err != nil {
		t.Fatalf("first prefix prefill: %v", err)
	}
	plainRef := mustCache(t, cfg, 128)
	wantPrefill, err := ref.Prefill(plainRef, long, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	wantStep, err := ref.DecodeStep([]Cache{plainRef}, []int32{9})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	partial := pool.New()
	before := gpuCalls(m.GPURanks())
	got, err := m.PrefillWithPrefix(partial, long, 0)
	if err != nil {
		t.Fatalf("partial prefix prefill: %v", err)
	}
	if after := gpuCalls(m.GPURanks()); after <= before {
		t.Fatalf("partial-block prefix prefill did not run on the device (GPU calls %d -> %d)", before, after)
	}
	if n := partial.ReusedPositions(); n != 8 {
		t.Fatalf("partial prefix reused %d positions, want 8 (one block)", n)
	}
	compareLogits(t, "GPUFull partial-block prefix prefill", wantPrefill, got)
	step, err := m.DecodeStep([]Cache{partial}, []int32{9})
	if err != nil {
		t.Fatalf("partial prefix step: %v", err)
	}
	compareLogits(t, "GPUFull partial-block prefix step", wantStep, step)

	firstStep, err := m.DecodeStep([]Cache{first}, []int32{9})
	if err != nil {
		t.Fatalf("first cache step: %v", err)
	}
	refFirst := mustCache(t, cfg, 128)
	if _, err := ref.Prefill(refFirst, short, 0); err != nil {
		t.Fatalf("reference first prefill: %v", err)
	}
	wantFirst, err := ref.DecodeStep([]Cache{refFirst}, []int32{9})
	if err != nil {
		t.Fatalf("reference first step: %v", err)
	}
	compareLogits(t, "first cache after partial-block request", wantFirst, firstStep)
}

// TestGPUFullPrefixSecondRequestAfterReset covers two consecutive server-like requests: the
// first request's cache is reset and its device slot released, and the next request adopts the
// published prefix blocks. That cache has reused > 0 and no device slot yet, so it must upload
// the adopted host blocks before running the suffix; both decode steps must match the reference.
func TestGPUFullPrefixSecondRequestAfterReset(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPUFull requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	dev := gpuTestDevice(t)
	m, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &dev, GPUFast: true, GPUFull: true, gpuAll: true})
	if err != nil {
		t.Fatalf("GPUFull load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })

	short := make([]int32, 8)
	for i := range short {
		short[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	long := append(append([]int32(nil), short...), 1, 2, 3, 4, 5, 6, 7, 8)
	refCache := mustCache(t, cfg, 128)
	wantPrefill, err := ref.Prefill(refCache, long, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{9})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 4, Blocks: 32})
	if err != nil {
		t.Fatal(err)
	}
	pool.EnablePrefixCache()
	first := pool.New()
	if _, err := m.PrefillWithPrefix(first, short, 0); err != nil {
		t.Fatalf("first prefix prefill: %v", err)
	}
	if err := first.Reset(); err != nil {
		t.Fatalf("reset first cache: %v", err)
	}
	m.ReleaseDeviceKV(first)

	second := pool.New()
	before := gpuCalls(m.GPURanks())
	got, err := m.PrefillWithPrefix(second, long, 0)
	if err != nil {
		t.Fatalf("second prefix prefill: %v", err)
	}
	if after := gpuCalls(m.GPURanks()); after <= before {
		t.Fatalf("second prefix prefill did not run on the device (GPU calls %d -> %d)", before, after)
	}
	if n := second.ReusedPositions(); n != len(short) {
		t.Fatalf("second request reused %d positions, want %d", n, len(short))
	}
	compareLogits(t, "second-request prefix prefill", wantPrefill, got)
	step, err := m.DecodeStep([]Cache{second}, []int32{9})
	if err != nil {
		t.Fatalf("second-request step: %v", err)
	}
	compareLogits(t, "second-request prefix step", wantStep, step)
	m.ReleaseDeviceKV(second)
}

// TestGPUFullPrefixResumeAfterSlotRelease checks the no-slot branch of prefixUploadNeeded: a
// prefix-indexed cache whose device slot was released still holds host KV blocks, and a resumable
// Prefill from a non-zero start must upload those blocks before device prefill. Both the resumed
// prompt's logits and one decode step must match the CPU reference.
func TestGPUFullPrefixResumeAfterSlotRelease(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	if !cublas.Available() {
		t.Skip("GPUFull requires libcublas.so.12")
	}
	c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 128, vocab: 64}
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	ref, err := NewWithOptions(path, Options{Workers: 4, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	t.Cleanup(func() { _ = ref.Close() })
	cfg := ref.Config()
	dev := gpuTestDevice(t)
	m, err := NewWithOptions(path, Options{Workers: 4, GPUDevice: &dev, GPUFast: true, GPUFull: true, gpuAll: true})
	if err != nil {
		t.Fatalf("GPUFull load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })

	short := make([]int32, 8)
	for i := range short {
		short[i] = int32((i*7 + 3) % cfg.VocabSize)
	}
	long := append(append([]int32(nil), short...), 1, 2, 3, 4, 5, 6, 7, 8)
	refCache := mustCache(t, cfg, 128)
	wantPrefill, err := ref.Prefill(refCache, long, 0)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	wantStep, err := ref.DecodeStep([]Cache{refCache}, []int32{9})
	if err != nil {
		t.Fatalf("reference step: %v", err)
	}
	pool, err := NewBlockPool(cfg, BlockPoolOptions{BlockSize: 4, Blocks: 32})
	if err != nil {
		t.Fatal(err)
	}
	pool.EnablePrefixCache()
	cache := pool.New()
	if _, err := m.PrefillWithPrefix(cache, short, 0); err != nil {
		t.Fatalf("first prefix prefill: %v", err)
	}
	m.ReleaseDeviceKV(cache)
	// Resume the same cache at position 8 with its host blocks intact but no device slot.
	before := gpuCalls(m.GPURanks())
	got, err := m.Prefill(cache, long[8:], 8)
	if err != nil {
		t.Fatalf("resumed prefill: %v", err)
	}
	if after := gpuCalls(m.GPURanks()); after <= before {
		t.Fatalf("resumed prefill did not run on the device (GPU calls %d -> %d)", before, after)
	}
	compareLogits(t, "resumed prefix prefill", wantPrefill, got)
	step, err := m.DecodeStep([]Cache{cache}, []int32{9})
	if err != nil {
		t.Fatalf("resumed step: %v", err)
	}
	compareLogits(t, "resumed prefix step", wantStep, step)
	m.ReleaseDeviceKV(cache)
}

// TestEPRankCountParsesEnv pins the benchmark-only ORBIX_EP_RANKS parser: the default stays 2,
// 2..4 are accepted, and a bad or out-of-range value fails with the accepted range instead of
// silently running one rank count. The names keep ep2/ep2-full for two ranks.
func TestEPRankCountParsesEnv(t *testing.T) {
	got, err := parseEPRanks("")
	if err != nil || got != 2 {
		t.Fatalf("empty ORBIX_EP_RANKS: got %d, %v; want 2, nil", got, err)
	}
	for _, want := range []int{2, 3, 4} {
		got, err := parseEPRanks(fmt.Sprint(want))
		if err != nil || got != want {
			t.Fatalf("ORBIX_EP_RANKS=%d: got %d, %v", want, got, err)
		}
	}
	for _, bad := range []string{"1", "5", "x"} {
		if _, err := parseEPRanks(bad); err == nil || !strings.Contains(err.Error(), "want 2..4") {
			t.Fatalf("ORBIX_EP_RANKS=%q: got %v, want the 2..4 range error", bad, err)
		}
	}
	if epBenchName(2, false) != "ep2" || epBenchName(2, true) != "ep2-full" ||
		epBenchName(4, false) != "ep4" || epBenchName(4, true) != "ep4-full" {
		t.Fatalf("unexpected EP benchmark names: %q %q %q %q",
			epBenchName(2, false), epBenchName(2, true), epBenchName(4, false), epBenchName(4, true))
	}
}
