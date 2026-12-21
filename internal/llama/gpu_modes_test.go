package llama

import (
	"bytes"
	"slices"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
)

// gpuModeFixture builds a header-only GGUF file: GPUModes reads only metadata and the tensor
// directory, so the data section can stay empty even for a tensor that claims 64M weights.
// That keeps the selection-floor tests fast instead of allocating a real 64M-element matrix.
func gpuModeFixture(t *testing.T, c tinyConfig, enc map[string]gguf.QuantType) *gguf.File {
	t.Helper()
	infos := c.tensors()
	for i := range infos {
		if qt, ok := enc[infos[i].Name]; ok {
			infos[i].Type = qt
		}
	}
	f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), infos, nil)))
	if err != nil {
		t.Fatalf("gguf.Read: %v", err)
	}
	return f
}

// largeDenseConfig is a dense model whose output projection clears the single-device selection
// floor (vocab 1<<20 x hidden 64 = 64M weights) while every projection stays block-aligned.
func largeDenseConfig() tinyConfig {
	return tinyConfig{hidden: 64, layers: 2, heads: 4, kvHeads: 2, ffn: 128, ctx: 64, vocab: 1 << 20}
}

func modesByID(t *testing.T, f *gguf.File) map[string]GPUMode {
	t.Helper()
	modes, err := GPUModes(f)
	if err != nil {
		t.Fatalf("GPUModes: %v", err)
	}
	out := make(map[string]GPUMode, len(modes))
	for _, m := range modes {
		out[m.Mode] = m
	}
	return out
}

// TestGPUModesReportsPerModeRefusals pins the matrix a user reads instead of inferring mode
// support from error strings: a dense model is accepted by the dense modes and refused by both
// EP modes, an MoE model is the reverse, and an oversized head is refused wherever device
// attention runs.
func TestGPUModesReportsPerModeRefusals(t *testing.T) {
	c := largeDenseConfig()
	denseModes := modesByID(t, gpuModeFixture(t, c, denseProjections(c.layers)))
	for _, mode := range []string{"gpu-device", "gpu-fast", "gpu-full", "pp", "tp", "dcp"} {
		m := denseModes[mode]
		if !m.Compatible {
			t.Errorf("dense %s refused: %s", mode, m.Reason)
		}
		if m.Flags == "" {
			t.Errorf("dense %s has no CLI flags", mode)
		}
	}
	for _, mode := range []string{"ep", "ep-full"} {
		m := denseModes[mode]
		if m.Compatible {
			t.Errorf("dense %s accepted a dense model", mode)
		}
		if !strings.Contains(m.Reason, "Experts=0") {
			t.Errorf("dense %s reason = %q, want it to name Experts=0", mode, m.Reason)
		}
	}

	moeCfg := largeDenseConfig()
	moeCfg.experts = 4
	moeCfg.used = 2
	moeModes := modesByID(t, gpuModeFixture(t, moeCfg, denseProjections(moeCfg.layers)))
	for _, mode := range []string{"ep", "ep-full"} {
		if !moeModes[mode].Compatible {
			t.Errorf("%s refused a mixture-of-experts model: %s", mode, moeModes[mode].Reason)
		}
	}
	for _, mode := range []string{"gpu-full", "pp", "tp", "dcp"} {
		if moeModes[mode].Compatible {
			t.Errorf("%s accepted a mixture-of-experts model", mode)
		}
		if !strings.Contains(moeModes[mode].Reason, "mixed-expert") {
			t.Errorf("%s reason = %q, want the mixed-expert refusal", mode, moeModes[mode].Reason)
		}
	}
	if len(moeModes["ep"].Refuses) == 0 || !strings.HasPrefix(moeModes["ep"].Refuses[0], "dense model") {
		t.Errorf("EP refuses list = %v, want it to lead with the dense model refusal", moeModes["ep"].Refuses)
	}
}

// TestGPUModesHeadDimRefusal distinguishes the two head-width limits: too wide and not
// divisible by four are separate refusals naming the actual width.
func TestGPUModesHeadDimRefusal(t *testing.T) {
	cases := []struct {
		name           string
		c              tinyConfig
		wantReason     string
		wantCompatible bool
	}{
		{
			name:       "256-wide head",
			c:          tinyConfig{hidden: 256, layers: 2, heads: 1, kvHeads: 1, ffn: 256, ctx: 64, vocab: 1 << 18},
			wantReason: "head dim 256",
		},
		{
			name:       "six-wide head",
			c:          tinyConfig{hidden: 96, layers: 2, heads: 16, kvHeads: 8, ffn: 128, ctx: 64, vocab: 1 << 20},
			wantReason: "head dim 6",
		},
		{
			name:           "sixteen-wide head",
			c:              largeDenseConfig(),
			wantCompatible: true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			modes := modesByID(t, gpuModeFixture(t, tc.c, denseProjections(tc.c.layers)))
			full := modes["gpu-full"]
			if full.Compatible != tc.wantCompatible {
				t.Fatalf("gpu-full Compatible = %v (reason %q), want %v", full.Compatible, full.Reason, tc.wantCompatible)
			}
			if tc.wantReason != "" && !strings.Contains(full.Reason, tc.wantReason) {
				t.Errorf("gpu-full reason = %q, want %q", full.Reason, tc.wantReason)
			}
		})
	}

	// The six-wide model must also be refused by every other device-attention mode; EP without
	// GPUFull does not use device attention and stays out of that gate.
	c := tinyConfig{hidden: 96, layers: 2, heads: 16, kvHeads: 8, ffn: 128, ctx: 64, vocab: 1 << 20}
	modes := modesByID(t, gpuModeFixture(t, c, denseProjections(c.layers)))
	for _, mode := range []string{"gpu-full", "pp", "tp", "dcp"} {
		if modes[mode].Compatible {
			t.Errorf("%s accepted head dim 6", mode)
		}
		if !strings.Contains(modes[mode].Reason, "head dim 6") {
			t.Errorf("%s reason = %q, want head dim 6", mode, modes[mode].Reason)
		}
	}
}

// TestGPUModesEncodedProjectionRequirements pins which checkpoint shapes each mode refuses:
// single-device needs an encoded matrix of at least the selection floor, the dense whole-layer
// modes need every projection and the output encoded, and EP needs dense q/k/v/o encoded only
// when device attention is on.
func TestGPUModesEncodedProjectionRequirements(t *testing.T) {
	t.Run("no encoded matrices", func(t *testing.T) {
		c := largeDenseConfig()
		modes := modesByID(t, gpuModeFixture(t, c, nil))
		for _, m := range modes {
			if m.Compatible {
				t.Errorf("%s accepted a widened checkpoint", m.Mode)
			}
		}
	})

	t.Run("tiny encoded model below the single-device floor", func(t *testing.T) {
		c := tinyConfig{hidden: 96, layers: 2, heads: 6, kvHeads: 2, ffn: 128, ctx: 64, vocab: 64}
		modes := modesByID(t, gpuModeFixture(t, c, denseProjections(c.layers)))
		for _, mode := range []string{"gpu-device", "gpu-fast", "gpu-full"} {
			if modes[mode].Compatible {
				t.Errorf("%s accepted a model below the 64M-element selection floor", mode)
			}
			if !strings.Contains(modes[mode].Reason, "67108864 weights") {
				t.Errorf("%s reason = %q, want the selection floor named as 67108864 weights",
					mode, modes[mode].Reason)
			}
		}
		// PP/TP/DCP do not use the single-device size floor: they only need the projections encoded.
		for _, mode := range []string{"pp", "tp", "dcp"} {
			if !modes[mode].Compatible {
				t.Errorf("%s refused a small model with encoded projections: %s", mode, modes[mode].Reason)
			}
		}
	})

	t.Run("missing output projection", func(t *testing.T) {
		c := largeDenseConfig()
		enc := denseProjections(c.layers)
		delete(enc, "output.weight")
		modes := modesByID(t, gpuModeFixture(t, c, enc))
		for _, mode := range []string{"pp", "tp", "dcp"} {
			if modes[mode].Compatible {
				t.Errorf("%s accepted a model with a widened output projection", mode)
			}
			if !strings.Contains(modes[mode].Reason, "output.weight") {
				t.Errorf("%s reason = %q, want it to name output.weight", mode, modes[mode].Reason)
			}
		}
		// gpu-full checks the single-device selection before the projection list, matching the
		// load order: the widened output is also the only matrix above the selection floor.
		if modes["gpu-full"].Compatible {
			t.Error("gpu-full accepted a model with a widened output projection")
		}
	})

	t.Run("gpu-full requires every layer projection encoded", func(t *testing.T) {
		c := largeDenseConfig()
		enc := denseProjections(c.layers)
		delete(enc, "blk.1.attn_q.weight")
		modes := modesByID(t, gpuModeFixture(t, c, enc))
		for _, mode := range []string{"gpu-full", "pp", "tp", "dcp"} {
			if modes[mode].Compatible {
				t.Errorf("%s accepted layer 1 without an encoded attn_q projection", mode)
			}
			if !strings.Contains(modes[mode].Reason, "layer 1 has no encoded attn_q projection") {
				t.Errorf("%s reason = %q, want layer 1 attn_q named", mode, modes[mode].Reason)
			}
		}
	})

	t.Run("EP full requires encoded dense attention projections", func(t *testing.T) {
		c := largeDenseConfig()
		c.experts, c.used = 4, 2
		enc := denseProjections(c.layers)
		// Keep the expert stacks widened and drop one dense attention projection: EP without
		// GPUFull must still work, EP GPUFull must refuse.
		delete(enc, "blk.0.attn_k.weight")
		modes := modesByID(t, gpuModeFixture(t, c, enc))
		if !modes["ep"].Compatible {
			t.Errorf("EP refused a model with widened projections: %s", modes["ep"].Reason)
		}
		if modes["ep-full"].Compatible {
			t.Error("EP GPUFull accepted a layer without an encoded key projection")
		}
		if !strings.Contains(modes["ep-full"].Reason, "attn_k") {
			t.Errorf("EP GPUFull reason = %q, want it to name attn_k", modes["ep-full"].Reason)
		}
	})
}

// TestGPUModesTiedEmbeddingUsesTheEmbeddingAsOutput makes sure the output-role check follows
// the config's tied flag rather than assuming an output.weight tensor exists.
func TestGPUModesTiedEmbeddingUsesTheEmbeddingAsOutput(t *testing.T) {
	c := largeDenseConfig()
	c.tied = true
	enc := denseProjections(c.layers)
	delete(enc, "output.weight")
	modes := modesByID(t, gpuModeFixture(t, c, enc))
	for _, mode := range []string{"gpu-device", "gpu-fast", "gpu-full", "pp", "tp", "dcp"} {
		if !modes[mode].Compatible {
			t.Errorf("%s refused a tied model whose embedding is encoded: %s", mode, modes[mode].Reason)
		}
	}
	// A tied model whose embedding stays widened has no encoded output role.
	modes = modesByID(t, gpuModeFixture(t, c, nil))
	for _, mode := range []string{"pp", "tp", "dcp"} {
		if modes[mode].Compatible {
			t.Errorf("%s accepted a tied model with a widened embedding", mode)
		}
	}
}

// TestGPUModesReportsDCPHeadDivisibility checks the MQA shape: one KV head has no rank count
// above 1, so DCP is refused while the other dense modes stay compatible.
func TestGPUModesReportsDCPHeadDivisibility(t *testing.T) {
	c := largeDenseConfig()
	c.kvHeads = 1
	modes := modesByID(t, gpuModeFixture(t, c, denseProjections(c.layers)))
	if modes["dcp"].Compatible {
		t.Error("DCP accepted Heads=4 KVHeads=1")
	}
	for _, want := range []string{"Heads=4 KVHeads=1", "common divisor"} {
		if !strings.Contains(modes["dcp"].Reason, want) {
			t.Errorf("DCP reason = %q, want substring %q", modes["dcp"].Reason, want)
		}
	}
	for _, mode := range []string{"gpu-device", "gpu-fast", "gpu-full", "pp", "tp"} {
		if !modes[mode].Compatible {
			t.Errorf("%s refused Heads=4 KVHeads=1: %s", mode, modes[mode].Reason)
		}
	}
}

// TestGPUModesRefusesUnknownArchitecture keeps the error path deterministic: a file the load
// path cannot describe gets the load path's error, not a half-filled matrix.
func TestGPUModesRefusesUnknownArchitecture(t *testing.T) {
	f := &gguf.File{Metadata: map[string]gguf.Value{
		"general.architecture": {Type: gguf.TypeString, Str: "not-a-family"},
	}}
	if _, err := GPUModes(f); err == nil || !strings.Contains(err.Error(), "unsupported architecture") {
		t.Fatalf("GPUModes error = %v, want unsupported architecture", err)
	}
}

// TestGPUModesReportsShortModelShapeChecks covers the remaining feature gates the matrix reports:
// a one-layer model cannot fill two pipeline stages, a one-wide FFN cannot split across two TP
// ranks, and EP needs at least two experts.
func TestGPUModesReportsShortModelShapeChecks(t *testing.T) {
	c := largeDenseConfig()
	c.layers = 1
	modes := modesByID(t, gpuModeFixture(t, c, denseProjections(1)))
	if modes["pp"].Compatible || !strings.Contains(modes["pp"].Reason, "at least 2 layers") {
		t.Errorf("pp = %+v, want the layer-count refusal", modes["pp"])
	}

	c = largeDenseConfig()
	c.ffn = 1
	modes = modesByID(t, gpuModeFixture(t, c, denseProjections(c.layers)))
	if modes["tp"].Compatible || !strings.Contains(modes["tp"].Reason, "FFN width") {
		t.Errorf("tp = %+v, want the FFN-width refusal", modes["tp"])
	}

	c = largeDenseConfig()
	c.experts, c.used = 1, 1
	modes = modesByID(t, gpuModeFixture(t, c, denseProjections(c.layers)))
	for _, mode := range []string{"ep", "ep-full"} {
		if modes[mode].Compatible || !strings.Contains(modes[mode].Reason, "at least 2 experts") {
			t.Errorf("%s = %+v, want the expert-count refusal", mode, modes[mode])
		}
	}
}

// TestGPUModesReportsHeadDivisorThatIsNotTwo covers the DCP rule beyond the even split: 6 q
// heads and 3 KV heads cannot use 2 ranks but can use 3, so the model gate must stay open.
func TestGPUModesReportsHeadDivisorThatIsNotTwo(t *testing.T) {
	c := largeDenseConfig()
	c.hidden, c.heads, c.kvHeads, c.ffn = 96, 6, 3, 128
	modes := modesByID(t, gpuModeFixture(t, c, denseProjections(c.layers)))
	if !modes["dcp"].Compatible {
		t.Errorf("DCP refused Heads=6 KVHeads=3: %s", modes["dcp"].Reason)
	}
	c = largeDenseConfig()
	c.hidden, c.heads, c.kvHeads = 96, 6, 1
	modes = modesByID(t, gpuModeFixture(t, c, denseProjections(c.layers)))
	if modes["dcp"].Compatible || !strings.Contains(modes["dcp"].Reason, "Heads=6 KVHeads=1") {
		t.Errorf("dcp = %+v, want the head-count refusal for 7 and 1", modes["dcp"])
	}
}

// TestGPUModesRefusesListFollowsTheGate keeps the printed refusal list and the verdict from
// drifting apart: every refusal label is generated from the rule that decides Compatible, so a
// model that fails a gate names a rule the list prints.
func TestGPUModesRefusesListFollowsTheGate(t *testing.T) {
	c := largeDenseConfig()
	modes := modesByID(t, gpuModeFixture(t, c, denseProjections(c.layers)))
	for _, m := range modes {
		if len(m.Refuses) == 0 {
			t.Errorf("%s has an empty refuses list; every GPU mode has at least one gate", m.Mode)
		}
	}
	full := modes["gpu-full"]
	for _, want := range []string{
		"mixture-of-experts model", "head dim > 128", "head dim not divisible by 4",
		"no encoded matrix >= 64M weights", "projections without encoded Q4_0/Q8_0 weights",
	} {
		if !slices.Contains(full.Refuses, want) {
			t.Errorf("gpu-full refuses list = %v, want %q", full.Refuses, want)
		}
	}

	// A model with no encoded weights fails exactly the encoded-weight rule the list names.
	noEnc := modesByID(t, gpuModeFixture(t, c, nil))
	if noEnc["gpu-full"].Compatible {
		t.Error("gpu-full accepted an all-widened checkpoint")
	}
	if !slices.Contains(noEnc["gpu-full"].Refuses, "projections without encoded Q4_0/Q8_0 weights") {
		t.Errorf("gpu-full refuses = %v, want the encoded-weight rule", noEnc["gpu-full"].Refuses)
	}
}

// TestValidateDeviceHeadDimRules pins the two head-width checks the matrix and the load path
// share, naming the actual width so a 256 and a 6 cannot satisfy each other's assertion.
func TestValidateDeviceHeadDimRules(t *testing.T) {
	if err := validateDeviceHeadDimLimit(Config{HeadDim: 128}, "test"); err != nil {
		t.Errorf("head dim 128 rejected: %v", err)
	}
	err := validateDeviceHeadDimLimit(Config{HeadDim: 256}, "test")
	if err == nil || !strings.Contains(err.Error(), "head dim 256") || !strings.Contains(err.Error(), "head dim <= 128") {
		t.Errorf("head dim 256 error = %v, want width and limit", err)
	}
	if err := validateDeviceHeadDimDivisible(Config{HeadDim: 128}, "test"); err != nil {
		t.Errorf("head dim 128 rejected: %v", err)
	}
	err = validateDeviceHeadDimDivisible(Config{HeadDim: 6}, "test")
	if err == nil || !strings.Contains(err.Error(), "head dim 6") || !strings.Contains(err.Error(), "divisible by 4") {
		t.Errorf("head dim 6 error = %v, want width and divisibility", err)
	}
}
