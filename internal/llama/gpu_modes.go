package llama

import (
	"fmt"
	"slices"
	"strings"

	"github.com/pplmx/orbix/internal/gguf"
)

// GPUMode describes one GPU execution mode's model admission and CLI selection.
//
// The feature gate and the encoded-weight requirements mirror the checks the load path runs: a
// checkpoint reported compatible here passes the model gates, and one reported refused fails a
// model gate named by Reason. Devices, required libraries (libcublas, libnccl) and free device
// memory remain the load path's checks.
type GPUMode struct {
	// Mode is the stable report identifier: "gpu-device", "gpu-fast", "gpu-full", "pp", "tp",
	// "dcp", "ep" or "ep-full".
	Mode string
	// Flags is the CLI selection that chooses this mode.
	Flags string
	// Refuses lists the checkpoint properties this mode cannot run, in short form: model
	// features, shape limits and encoded-weight requirements. It is built from the same rules
	// that decide Compatible, so the report cannot list a refusal the gate does not enforce.
	Refuses []string
	// Compatible reports whether the inspected checkpoint passes the mode's model gates.
	Compatible bool
	// Reason explains the first failed model gate, empty when Compatible.
	Reason string
}

// gpuModeRule is one model gate: the short label the matrix prints and the check the load path
// and the report share.
type gpuModeRule struct {
	label string
	check func(enc map[string]encodedShape, cfg Config, mode string) error
}

// gpuModeSpec binds a mode id and its CLI flags to the ordered rules the load path runs.
type gpuModeSpec struct {
	mode     string
	flags    string
	modeName string
	rules    []gpuModeRule
}

var (
	ruleSingleSelection = gpuModeRule{
		label: "no encoded matrix >= 64M weights",
		check: func(enc map[string]encodedShape, cfg Config, _ string) error {
			return checkSingleDeviceSelection(enc, cfg)
		},
	}
	ruleHeadDimLimit = gpuModeRule{
		label: "head dim > 128",
		check: func(_ map[string]encodedShape, cfg Config, mode string) error {
			return validateDeviceHeadDimLimit(cfg, mode)
		},
	}
	ruleHeadDimDivisible = gpuModeRule{
		label: "head dim not divisible by 4",
		check: func(_ map[string]encodedShape, cfg Config, mode string) error {
			return validateDeviceHeadDimDivisible(cfg, mode)
		},
	}
	ruleDenseFFN = gpuModeRule{
		label: "mixture-of-experts model",
		check: func(_ map[string]encodedShape, cfg Config, mode string) error {
			return validateDenseFFN(cfg, mode)
		},
	}
	ruleDenseProjections = gpuModeRule{
		label: "projections without encoded Q4_0/Q8_0 weights",
		check: func(enc map[string]encodedShape, cfg Config, _ string) error {
			return checkDenseProjectionsEncoded(enc, cfg)
		},
	}
	ruleEPMoE = gpuModeRule{
		label: "dense model (requires mixture-of-experts layers)",
		check: func(_ map[string]encodedShape, cfg Config, _ string) error {
			return validateEPRequiresMoE(cfg)
		},
	}
	ruleEPExperts = gpuModeRule{
		label: "fewer than 2 experts",
		check: func(_ map[string]encodedShape, cfg Config, _ string) error {
			return validateEPMinExperts(cfg)
		},
	}
	ruleEPProjections = gpuModeRule{
		label: "attention projections without encoded q/k/v/o weights",
		check: func(enc map[string]encodedShape, cfg Config, _ string) error {
			return checkEPAttentionEncoded(enc, cfg)
		},
	}
	rulePPLayers = gpuModeRule{
		label: "fewer layers than PP stages need",
		check: func(_ map[string]encodedShape, cfg Config, _ string) error {
			return validatePPMinLayers(cfg)
		},
	}
	ruleTPFFN = gpuModeRule{
		label: "FFN width below 2 ranks",
		check: func(_ map[string]encodedShape, cfg Config, _ string) error {
			return validateTPMinFFN(cfg)
		},
	}
	ruleDCPHeads = gpuModeRule{
		label: "no common head divisor above 1",
		check: func(_ map[string]encodedShape, cfg Config, _ string) error {
			return validateDCPHeadSplit(cfg)
		},
	}
)

var gpuModeSpecs = []gpuModeSpec{
	{mode: "gpu-device", flags: "--gpu-device N", modeName: "deviceAttention", rules: []gpuModeRule{
		ruleSingleSelection,
	}},
	{mode: "gpu-fast", flags: "--gpu-device N --gpu-fast", modeName: "deviceAttention", rules: []gpuModeRule{
		ruleSingleSelection,
	}},
	{mode: "gpu-full", flags: "--gpu-device N --gpu-fast --gpu-full", modeName: "deviceAttention", rules: []gpuModeRule{
		ruleSingleSelection, ruleHeadDimLimit, ruleHeadDimDivisible, ruleDenseFFN, ruleDenseProjections,
	}},
	{mode: "pp", flags: "--gpu-devices ... --parallel pp --gpu-fast --gpu-full", modeName: "pipeline parallel", rules: []gpuModeRule{
		ruleHeadDimLimit, ruleHeadDimDivisible, ruleDenseFFN, rulePPLayers, ruleDenseProjections,
	}},
	{mode: "tp", flags: "--gpu-devices ... --parallel tp --gpu-fast --gpu-full", modeName: "tensor parallel", rules: []gpuModeRule{
		ruleHeadDimLimit, ruleHeadDimDivisible, ruleDenseFFN, ruleTPFFN, ruleDenseProjections,
	}},
	{mode: "dcp", flags: "--gpu-devices ... --parallel dcp --gpu-fast --gpu-full", modeName: "decode context parallel", rules: []gpuModeRule{
		ruleHeadDimLimit, ruleHeadDimDivisible, ruleDenseFFN, ruleDCPHeads, ruleDenseProjections,
	}},
	{mode: "ep", flags: "--gpu-devices ... --parallel ep --gpu-fast", modeName: "expert parallel", rules: []gpuModeRule{
		ruleEPMoE, ruleEPExperts,
	}},
	{mode: "ep-full", flags: "--gpu-devices ... --parallel ep --gpu-fast --gpu-full", modeName: "expert parallel", rules: []gpuModeRule{
		ruleEPMoE, ruleEPExperts, ruleHeadDimLimit, ruleHeadDimDivisible, ruleEPProjections,
	}},
}

// gpuModelFeatures are the model features every GPU mode accepts: the device-attention kernels
// implement them and the CPU attention path supports the same set.
var gpuModelFeatures = []string{
	"attention softcap", "QK norm", "post-norms", "sliding windows", "GELU",
}

// GPUModelFeatures returns the model features every GPU mode accepts.
func GPUModelFeatures() []string { return slices.Clone(gpuModelFeatures) }

// GPUModes reports each GPU mode's refusal list and whether f passes its model gates.
//
// The gates cover the checkpoint's model features and the projections the mode requires to stay
// encoded. Device presence, required libraries (libcublas, libnccl) and free device memory are
// the load path's checks and are deliberately not part of this report: the same checkpoint gets
// the same matrix on a host without a GPU.
func GPUModes(f *gguf.File) ([]GPUMode, error) {
	cfg, err := LoadConfig(f)
	if err != nil {
		return nil, err
	}
	enc := encodedTensors(f)
	out := make([]GPUMode, 0, len(gpuModeSpecs))
	for _, spec := range gpuModeSpecs {
		report := GPUMode{
			Mode:  spec.mode,
			Flags: spec.flags,
		}
		for _, rule := range spec.rules {
			report.Refuses = append(report.Refuses, rule.label)
		}
		if report.Refuses == nil {
			report.Refuses = []string{}
		}
		report.Compatible = true
		for _, rule := range spec.rules {
			if err := rule.check(enc, cfg, spec.modeName); err != nil {
				report.Compatible = false
				report.Reason = strings.TrimPrefix(err.Error(), "llama: ")
				break
			}
		}
		out = append(out, report)
	}
	return out, nil
}

// validateEPRequiresMoE is the mixture-of-experts gate shared by both EP modes.
func validateEPRequiresMoE(cfg Config) error {
	if cfg.Experts <= 0 {
		return fmt.Errorf("llama: EP requires a mixture-of-experts model, got Experts=%d", cfg.Experts)
	}
	return nil
}

// validateEPMinExperts refuses an expert count that cannot fill the two-rank minimum.
func validateEPMinExperts(cfg Config) error {
	if cfg.Experts < 2 {
		return fmt.Errorf("llama: EP needs at least 2 experts, got %d", cfg.Experts)
	}
	return nil
}

// validatePPMinLayers refuses a model that cannot fill the two-stage minimum. enablePP also
// checks len(devices) <= cfg.Layers; the model gate is the floor below which no device count
// works.
func validatePPMinLayers(cfg Config) error {
	if cfg.Layers < 2 {
		return fmt.Errorf("llama: pipeline parallel needs at least 2 layers, got %d", cfg.Layers)
	}
	return nil
}

// validateTPMinFFN refuses a model whose FFN cannot be split across the two-rank minimum.
func validateTPMinFFN(cfg Config) error {
	if cfg.FFN < 2 {
		return fmt.Errorf("llama: tensor parallel needs an FFN width of at least 2, got %d", cfg.FFN)
	}
	return nil
}

// validateDCPHeadSplit refuses a model with no rank count above 1 that divides both head counts.
func validateDCPHeadSplit(cfg Config) error {
	if !commonDivisorAboveOne(cfg.Heads, cfg.KVHeads) {
		return fmt.Errorf("llama: decode context parallel needs Heads and KVHeads with a common "+
			"divisor above 1, got Heads=%d KVHeads=%d", cfg.Heads, cfg.KVHeads)
	}
	return nil
}

// encodedTensors maps each tensor the quantized loader keeps encoded to its matrix shape.
func encodedTensors(f *gguf.File) map[string]encodedShape {
	out := make(map[string]encodedShape)
	for ti := range f.Tensors() {
		if enc, ok := keptEncodedShape(ti); ok {
			out[ti.Name] = enc
		}
	}
	return out
}

// checkSingleDeviceSelection mirrors the size floor of Weights.gpuMatrices: the single-device
// path only uploads an encoded output or feed-forward matrix of at least gpuMinElems weights.
func checkSingleDeviceSelection(enc map[string]encodedShape, cfg Config) error {
	qualifies := func(name string) bool {
		shape, ok := enc[name]
		return ok && int64(shape.rows)*int64(shape.cols) >= gpuMinElems
	}
	if cfg.TiedEmbeddings {
		if qualifies("token_embd.weight") {
			return nil
		}
	} else if qualifies("output.weight") {
		return nil
	}
	for l := range cfg.Layers {
		p := fmt.Sprintf("blk.%d.", l)
		names := []string{p + "ffn_gate.weight", p + "ffn_up.weight", p + "ffn_down.weight"}
		if cfg.Experts > 0 {
			names = []string{p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight", p + "ffn_down_exps.weight"}
		}
		for _, name := range names {
			if qualifies(name) {
				return nil
			}
		}
	}
	return fmt.Errorf("llama: no encoded Q4_0/Q8_0 output or feed-forward matrix of at least "+
		"%d weights is selected for the single-device path", gpuMinElems)
}

// checkDenseProjectionsEncoded checks the projections every dense whole-layer mode uploads:
// each layer's q/k/v/o and gate/up/down, plus the output projection (the token embedding when
// tied).
func checkDenseProjectionsEncoded(enc map[string]encodedShape, cfg Config) error {
	for l := range cfg.Layers {
		p := fmt.Sprintf("blk.%d.", l)
		for _, suffix := range []string{
			"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
			"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
		} {
			if _, ok := enc[p+suffix]; !ok {
				return fmt.Errorf("llama: layer %d has no encoded %s projection", l, strings.TrimSuffix(suffix, ".weight"))
			}
		}
	}
	output := "output.weight"
	if cfg.TiedEmbeddings {
		output = "token_embd.weight"
	}
	if _, ok := enc[output]; !ok {
		return fmt.Errorf("llama: the output projection (%s) is not encoded", output)
	}
	return nil
}

// checkEPAttentionEncoded checks the dense projections EP device attention uploads on rank 0.
func checkEPAttentionEncoded(enc map[string]encodedShape, cfg Config) error {
	for l := range cfg.Layers {
		p := fmt.Sprintf("blk.%d.", l)
		for _, suffix := range []string{
			"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
		} {
			if _, ok := enc[p+suffix]; !ok {
				return fmt.Errorf("llama: layer %d has no encoded %s projection for EP device attention",
					l, strings.TrimSuffix(suffix, ".weight"))
			}
		}
	}
	return nil
}

// commonDivisorAboveOne reports whether a and b share a divisor above 1, the condition for a
// DCP rank count above 1 that splits both head counts evenly.
func commonDivisorAboveOne(a, b int) bool {
	for b != 0 {
		a, b = b, a%b
	}
	return a > 1
}
