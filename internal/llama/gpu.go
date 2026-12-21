package llama

import (
	"errors"
	"fmt"

	"github.com/pplmx/orbix/internal/qmat"
)

// enableGPU opens the optional device backend and uploads every matrix the loader kept encoded.
//
// It runs once, from NewWithOptions, before any pass. A failure closes whatever was opened and
// is returned: the load fails instead of continuing on the CPU, because a caller that asked for
// a device and silently got the CPU would be measuring something it did not ask for. The zero
// matrices case is an error for the same reason -- it can only happen when the checkpoint kept
// nothing this build can put on the device.
func (m *Model) enableGPU(device int, all, fast, full bool) error {
	if !m.W.Quantized() {
		return fmt.Errorf("llama: GPU device %d requested, but the checkpoint kept no Q4_0/Q8_0 matrices encoded", device)
	}
	mats := m.W.gpuMatrices()
	if all {
		mats = m.W.quantizedMatrices()
	}
	if len(mats) == 0 {
		return fmt.Errorf("llama: GPU device %d requested, but no encoded matrix is selected for the device path", device)
	}
	if err := checkGPUPreflight([]gpuMemoryNeed{{
		label:  "single GPU",
		device: device,
		use:    m.singleGPUUse(all, fast, full),
	}}); err != nil {
		return err
	}
	// Session state on m.run is only wrong when every encoded matrix lives on the device; with
	// the selective upload the q/k/v and attention-output projections still run in the CPU
	// session, which is the shape the measurements in docs/performance.md chose.
	m.gpuCoversAll = len(mats) == len(m.W.quantizedMatrices())
	gpu, err := qmat.OpenGPU(device)
	if err != nil {
		return fmt.Errorf("llama: %w", err)
	}
	if err := gpu.Upload(mats); err != nil {
		if cerr := gpu.Close(); cerr != nil {
			return errors.Join(fmt.Errorf("llama: %w", err), fmt.Errorf("llama: close GPU after failed upload: %w", cerr))
		}
		return fmt.Errorf("llama: %w", err)
	}
	if !gpu.Active() {
		if cerr := gpu.Close(); cerr != nil {
			return fmt.Errorf("llama: GPU device %d uploaded no matrices (close: %w)", device, cerr)
		}
		return fmt.Errorf("llama: GPU device %d requested, but no matrix was uploaded", device)
	}
	m.gpu = gpu
	m.gpuMats = make(map[*qmat.Matrix]struct{}, len(mats))
	for _, q := range mats {
		m.gpuMats[q] = struct{}{}
	}
	return nil
}

// Close releases the GPU backend, if the model has one.
//
// It is idempotent, and a CPU-path model closes by doing nothing, so a caller can defer it
// unconditionally. Like every other Model method it is not safe to call concurrently with a
// forward pass; a caller stops its inference loop before closing, which is what the engine's
// Close documents.
func (m *Model) Close() error {
	if len(m.dcp) > 0 {
		var errs []error
		for _, g := range m.dcp {
			if err := g.Close(); err != nil {
				errs = append(errs, err)
			}
		}
		m.dcp = nil
		m.deviceAttention = false
		return errors.Join(errs...)
	}
	if len(m.ep) > 0 {
		var errs []error
		for _, g := range m.ep {
			if err := g.Close(); err != nil {
				errs = append(errs, err)
			}
		}
		m.ep = nil
		m.epQKVGroup = nil
		m.epDenseFast = nil
		m.deviceAttention = false
		m.deviceSlots = nil
		m.deviceSlotFree = nil
		return errors.Join(errs...)
	}
	if len(m.tp) > 0 {
		var errs []error
		for _, g := range m.tp {
			if err := g.Close(); err != nil {
				errs = append(errs, err)
			}
		}
		m.tp = nil
		m.tpWidths = nil
		m.tpKVShard = false
		m.tpKVStarts = nil
		m.tpKVCounts = nil
		m.deviceAttention = false
		return errors.Join(errs...)
	}
	if len(m.pp) > 0 {
		var errs []error
		for _, g := range m.pp {
			if err := g.Close(); err != nil {
				errs = append(errs, err)
			}
		}
		m.pp = nil
		m.ppRanges = nil
		m.deviceAttention = false
		return errors.Join(errs...)
	}
	if m.gpu == nil {
		return nil
	}
	gpu := m.gpu
	m.gpu = nil
	m.gpuMats = nil
	m.gpuCoversAll = false
	m.gpuFast = false
	m.gpuFastMats = nil
	return gpu.Close()
}

// enableGPUFast uploads every encoded matrix's FP32 copy and turns on the cuBLAS dispatch. It
// runs after enableGPU, whose worker owns the context the cuBLAS handle needs.
func (m *Model) enableGPUFast() error {
	mats := m.W.quantizedMatrices()
	if len(mats) == 0 {
		return fmt.Errorf("llama: GPUFast requested, but the checkpoint kept no matrices encoded")
	}
	grouped := make(map[*qmat.Matrix]struct{})
	fail := func(err error) error {
		if cerr := m.gpu.Close(); cerr != nil {
			return errors.Join(fmt.Errorf("llama: %w", err), fmt.Errorf("llama: close GPU after failed fast upload: %w", cerr))
		}
		m.gpu = nil
		return fmt.Errorf("llama: %w", err)
	}
	for i := range m.W.Layers {
		layer := &m.W.Layers[i]
		if layer.qwq != nil && layer.qwk != nil && layer.qwv != nil {
			grp, err := m.gpu.UploadFastGroup([]*qmat.Matrix{layer.qwq, layer.qwk, layer.qwv})
			if err != nil {
				return fail(err)
			}
			layer.fastQKV = grp
			grouped[layer.qwq], grouped[layer.qwk], grouped[layer.qwv] = struct{}{}, struct{}{}, struct{}{}
		}
		if layer.qGate != nil && layer.qUp != nil {
			grp, err := m.gpu.UploadFastGroup([]*qmat.Matrix{layer.qGate, layer.qUp})
			if err != nil {
				return fail(err)
			}
			layer.fastGateUp = grp
			grouped[layer.qGate], grouped[layer.qUp] = struct{}{}, struct{}{}
		}
	}
	individual := make([]*qmat.Matrix, 0, len(mats))
	for _, q := range mats {
		if _, ok := grouped[q]; !ok {
			individual = append(individual, q)
		}
	}
	if err := m.gpu.UploadFast(individual); err != nil {
		return fail(err)
	}
	m.gpuFast = true
	m.gpuFastMats = make(map[*qmat.Matrix]struct{}, len(mats))
	for _, q := range mats {
		m.gpuFastMats[q] = struct{}{}
	}
	return nil
}

// gpuFastHas reports whether q has an FP32 cuBLAS copy. The dispatch consults this before
// sending a job so a matrix outside the fast set costs a map lookup rather than a round trip.
func (m *Model) gpuFastHas(q *qmat.Matrix) bool {
	if !m.gpuFast || q == nil {
		return false
	}
	_, ok := m.gpuFastMats[q]
	return ok
}

// gpuHas reports whether q was uploaded to the device. It is the dispatch test: a matrix that
// stayed on the CPU returns false and the caller runs its existing CPU arm, without a job.
func (m *Model) gpuHas(q *qmat.Matrix) bool {
	if m.gpu == nil {
		return false
	}
	_, ok := m.gpuMats[q]
	return ok
}

// GPUStats returns the device backend's counters and reports whether the model has one.
//
// It is the reading a banner or a benchmark uses to prove the device path ran: a call count
// alone would not distinguish a loaded backend from one that fell back on every projection.
func (m *Model) GPUStats() (qmat.GPUStats, bool) {
	ranks := m.GPURanks()
	if len(ranks) == 0 {
		return qmat.GPUStats{}, false
	}
	total := ranks[0]
	if len(ranks) == 1 {
		return total, true
	}
	total.Matrices = 0
	total.WeightBytes = 0
	total.FastMatrices = 0
	total.FastWeightBytes = 0
	total.Calls = 0
	total.Launches = 0
	total.Rows = 0
	total.DeviceNanos = 0
	for _, st := range ranks {
		total.Matrices += st.Matrices
		total.WeightBytes += st.WeightBytes
		total.FastMatrices += st.FastMatrices
		total.FastWeightBytes += st.FastWeightBytes
		total.Calls += st.Calls
		total.Launches += st.Launches
		total.Rows += st.Rows
		total.DeviceNanos += st.DeviceNanos
	}
	return total, true
}

// gpuMinElems is the smallest matrix the device path dispatches, in weights. The selection is
// "the output projection and the feed-forward matrices, if they are big enough".
//
// The size floor is the measurement's answer, not a guess. Every encoded matrix on the device
// (170 of them on Qwen2.5-0.5B Q4_0) measured 30-32 tok/s for a single stream against 42-44 for
// the CPU session: 97 dispatches per token each paid an upload, a launch, a synchronization and
// a copy back, and most of those matrices launch only a handful of thread blocks. Restricting
// the upload to the feed-forward and output matrices (73 matrices, 49 dispatches per token)
// measured 36 tok/s -- better, still behind the session. Only a matrix of tens of millions of
// weights has enough rows to make one dispatch pay for its fixed cost, which is what the 64M
// floor selects: on the 0.5B checkpoint only the 151936 x 896 vocabulary projection qualifies,
// at one dispatch per token, and that measured 48-50 tok/s against 42-44 for the session. The
// dispatch test is a map lookup (Model.gpuMats), not a worker round trip: asking the GPU worker
// to reject every CPU matrix measured as parity instead, because those rejections are channel
// round trips too. docs/performance.md records the configurations and the command; the floor is
// a measured trade, and changing it needs a rerun.
const gpuMinElems int64 = 64 << 20

// gpuMatrices lists the matrices the device backend uploads: a role filter for the output
// projection and the feed-forward matrices (including encoded expert stacks), then the size
// floor. The attention projections never qualify by role, and the embedding matrix is excluded
// because an untied model reads it one row at a time rather than projecting through it.
//
// A caller can prove the split from GPUStats().Matrices and a decode step's dispatch count; the
// real-model test does both.
func (w *Weights) gpuMatrices() []*qmat.Matrix {
	var out []*qmat.Matrix
	add := func(q *qmat.Matrix) {
		if q != nil && q.Elems() >= gpuMinElems {
			out = append(out, q)
		}
	}
	// A tied model reuses the embedding matrix as the logits projection, so that matrix is the
	// output role and uploading it is not wasted.
	if w.Config.TiedEmbeddings {
		add(w.quantTokenEmbedding)
	} else {
		add(w.quantOutput)
	}
	for i := range w.Layers {
		l := &w.Layers[i]
		add(l.qGate)
		add(l.qUp)
		add(l.qDown)
		for _, q := range l.qExpertGate {
			add(q)
		}
		for _, q := range l.qExpertUp {
			add(q)
		}
		for _, q := range l.qExpertDown {
			add(q)
		}
	}
	return out
}

// quantizedMatrices lists every matrix the loader kept encoded, once, for the device upload.
//
// The list is built from the same fields countQuantized and ResidentBytes walk, so a matrix
// added to one and not the other is a visible inconsistency rather than a silently-CPU tensor.
// Duplicates are harmless: the backend keys its device buffers by matrix pointer.
func (w *Weights) quantizedMatrices() []*qmat.Matrix {
	var out []*qmat.Matrix
	add := func(q *qmat.Matrix) {
		if q != nil {
			out = append(out, q)
		}
	}
	add(w.quantTokenEmbedding)
	add(w.quantOutput)
	for i := range w.Layers {
		l := &w.Layers[i]
		add(l.qwq)
		add(l.qwk)
		add(l.qwv)
		add(l.qwo)
		add(l.qGate)
		add(l.qUp)
		add(l.qDown)
		add(l.qRouter)
		for _, q := range l.qExpertGate {
			add(q)
		}
		for _, q := range l.qExpertUp {
			add(q)
		}
		for _, q := range l.qExpertDown {
			add(q)
		}
	}
	return out
}

// validateDeviceAttentionModel rejects model features the whole-layer device kernels do not
// implement. Every device mode calls it, not just the single-device one: PP, TP and DCP run the
// same kernels over a layer subset and would silently ignore these features otherwise.
func validateDeviceAttentionModel(cfg Config, mode string) error {
	if err := validateDeviceAttentionLayers(cfg, mode); err != nil {
		return err
	}
	return validateDenseFFN(cfg, mode)
}

// validateDenseFFN refuses the mixture-of-experts feed-forward for the dense whole-layer modes.
func validateDenseFFN(cfg Config, mode string) error {
	if cfg.Experts > 0 {
		return fmt.Errorf("llama: %s does not implement the mixed-expert feed-forward", mode)
	}
	return nil
}

// validateDeviceAttentionLayers is the model-feature gate shared by the dense whole-layer modes
// and the expert-parallel attention path: EP supplies its own MoE FFN, so only the layer features
// the device attention kernels cannot express are refused there.
func validateDeviceAttentionLayers(cfg Config, mode string) error {
	if err := validateDeviceHeadDimLimit(cfg, mode); err != nil {
		return err
	}
	return validateDeviceHeadDimDivisible(cfg, mode)
}

// validateDeviceHeadDimLimit refuses a head wider than the device attention kernel's block.
func validateDeviceHeadDimLimit(cfg Config, mode string) error {
	if cfg.HeadDim > 128 {
		return fmt.Errorf("llama: %s device attention head dim %d exceeds the kernel limit (head dim <= 128)",
			mode, cfg.HeadDim)
	}
	return nil
}

// validateDeviceHeadDimDivisible refuses a head width the device prefill kernels' float4 loads
// cannot cover; every whole-layer mode prefills on the device, so the load path refuses it
// rather than failing on the first prompt.
func validateDeviceHeadDimDivisible(cfg Config, mode string) error {
	if cfg.HeadDim%4 != 0 {
		return fmt.Errorf("llama: %s device attention head dim %d is not divisible by 4", mode, cfg.HeadDim)
	}
	return nil
}

// enableDeviceAttention configures the qkv/attention/o device path. It uses the already
// uploaded fast weights: each layer's qkv group and output matrix must be present. The CPU
// prefill path still writes the cache, which is uploaded once before the first decode step.
func (m *Model) enableDeviceAttention() error {
	cfg := m.W.Config
	if err := validateDeviceAttentionModel(cfg, "deviceAttention"); err != nil {
		return err
	}
	layers := make([]qmat.DeviceAttentionLayer, cfg.Layers)
	for l := range cfg.Layers {
		layer := &m.W.Layers[l]
		if layer.fastQKV == nil {
			return fmt.Errorf("llama: deviceAttention layer %d has no fast qkv group", l)
		}
		if layer.qwo == nil {
			return fmt.Errorf("llama: deviceAttention layer %d has no encoded output projection", l)
		}
		if layer.fastGateUp == nil {
			return fmt.Errorf("llama: deviceAttention layer %d has no fast gate/up group", l)
		}
		if layer.qDown == nil {
			return fmt.Errorf("llama: deviceAttention layer %d has no encoded down projection", l)
		}
		layers[l] = qmat.DeviceAttentionLayer{
			QKV:          layer.fastQKV,
			O:            layer.qwo,
			GateUp:       layer.fastGateUp,
			Down:         layer.qDown,
			Window:       windowFor(cfg, l),
			AttnNorm:     layer.attnNorm,
			FFNNorm:      layer.ffnNorm,
			AttnPostNorm: layer.attnPostNorm,
			FFNPostNorm:  layer.ffnPostNorm,
			QNorm:        layer.qNorm,
			KNorm:        layer.kNorm,
			QBias:        layer.qBias,
			KBias:        layer.kBias,
			VBias:        layer.vBias,
		}
	}
	lmHead := m.outputQuant()
	if lmHead == nil {
		return fmt.Errorf("llama: deviceAttention whole-layer path needs an encoded output projection")
	}
	stageCfg := m.deviceAttentionConfig(cfg.Layers, cfg.Heads, cfg.KVHeads, true)
	stageCfg.VocabSize = cfg.VocabSize
	stageCfg.OutputNorm = m.W.OutputNorm
	stageCfg.LMHead = lmHead
	if err := m.gpu.InitDeviceAttention(stageCfg, layers); err != nil {
		return fmt.Errorf("llama: %w", err)
	}
	m.deviceAttention = true
	m.deviceSlots = make(map[Cache]int, deviceMaxSeqs)
	m.deviceSlotFree = make([]bool, deviceMaxSeqs)
	return nil
}

// deviceMaxSeqs is the fixed number of device KV slots, matching the engine's default maximum
// active sequences. GPUFull refuses a batch larger than this rather than reusing a live slot.
const deviceMaxSeqs = 8

// MaxDeviceSequences is the fixed number of device KV slots the single-device GPUFull path and
// the multi-device PP/TP/DCP/EP-GPUFull paths allocate. The engine checks it before loading a
// checkpoint so an impossible --max-active fails at startup instead of at the first
// over-capacity round.
const MaxDeviceSequences = deviceMaxSeqs

// deviceSlotFor returns the device KV slot for cache, allocating one on first use. The caller
// holds no lock beyond this call; the model's forward pass remains single-goroutine.
func (m *Model) deviceSlotFor(cache Cache) (int, error) {
	m.deviceSlotsMu.Lock()
	defer m.deviceSlotsMu.Unlock()
	if seq, ok := m.deviceSlots[cache]; ok {
		return seq, nil
	}
	for seq, used := range m.deviceSlotFree {
		if !used {
			m.deviceSlotFree[seq] = true
			m.deviceSlots[cache] = seq
			return seq, nil
		}
	}
	return 0, fmt.Errorf("llama: GPUFull supports at most %d live sequences", deviceMaxSeqs)
}

// ReleaseDeviceKV returns a finished sequence's device KV slot. The engine calls it from its
// finish path; a cache that never ran GPUFull is a no-op.
func (m *Model) ReleaseDeviceKV(cache Cache) {
	if m == nil || !m.deviceAttention {
		return
	}
	m.deviceSlotsMu.Lock()
	defer m.deviceSlotsMu.Unlock()
	if seq, ok := m.deviceSlots[cache]; ok {
		delete(m.deviceSlots, cache)
		m.deviceSlotFree[seq] = false
	}
}

// uploadDeviceKV copies a CPU-prefilled cache into the device cache, once per layer and kv head.
// The spans are the same rows the CPU attention reads; the device layout is contiguous by head.
func (m *Model) uploadDeviceKV(cache Cache) error {
	cfg := m.W.Config
	n := cache.Len()
	if n == 0 {
		return nil
	}
	seq, err := m.deviceSlotFor(cache)
	if err != nil {
		return err
	}
	for l := range cfg.Layers {
		for kv := range cfg.KVHeads {
			kHost, vHost, err := gatherHeadKV(cache, l, kv, n, cfg.HeadDim)
			if err != nil {
				return err
			}
			if err := m.gpu.UploadDeviceKV(seq, l, kv, kHost, vHost, n); err != nil {
				return err
			}
		}
	}
	return nil
}

// enablePP opens one qmat GPU per pipeline stage, uploads only that stage's layers, and gives
// each stage its own device-KV slots. The CPU weights stay loaded for the CPU fallback.
func (m *Model) enablePP(devices []int) error {
	cfg := m.W.Config
	if err := validateDeviceAttentionModel(cfg, "pipeline parallel"); err != nil {
		return err
	}
	if err := validatePPMinLayers(cfg); err != nil {
		return err
	}
	if len(devices) < 2 {
		return fmt.Errorf("llama: pipeline parallel needs at least two devices")
	}
	if len(devices) > cfg.Layers {
		return fmt.Errorf("llama: pipeline parallel has %d stages for %d layers", len(devices), cfg.Layers)
	}
	seen := make(map[int]bool, len(devices))
	for _, d := range devices {
		if d < 0 {
			return fmt.Errorf("llama: pipeline device %d must be non-negative", d)
		}
		if seen[d] {
			return fmt.Errorf("llama: pipeline device %d is repeated", d)
		}
		seen[d] = true
	}
	stages := make([]*qmat.GPU, 0, len(devices))
	ranges := make([][2]int, 0, len(devices))
	fail := func(err error) error {
		for _, g := range stages {
			_ = g.Close()
		}
		return err
	}
	base, rem := cfg.Layers/len(devices), cfg.Layers%len(devices)
	start := 0
	needs := make([]gpuMemoryNeed, len(devices))
	for s, dev := range devices {
		count := base
		if s < rem {
			count++
		}
		needs[s] = gpuMemoryNeed{
			label:  fmt.Sprintf("PP stage %d", s),
			device: dev,
			use:    m.ppStageUse(count, s == len(devices)-1),
		}
	}
	if err := checkGPUPreflight(needs); err != nil {
		return err
	}
	for s, dev := range devices {
		count := base
		if s < rem {
			count++
		}
		end := start + count
		g, err := qmat.OpenGPU(dev)
		if err != nil {
			return fail(fmt.Errorf("llama: pipeline stage %d: %w", s, err))
		}
		stages = append(stages, g)
		ranges = append(ranges, [2]int{start, end})
		layers := make([]qmat.DeviceAttentionLayer, 0, count)
		for global := start; global < end; global++ {
			layer := &m.W.Layers[global]
			if layer.qwq == nil || layer.qwk == nil || layer.qwv == nil ||
				layer.qGate == nil || layer.qUp == nil || layer.qDown == nil || layer.qwo == nil {
				return fail(fmt.Errorf("llama: pipeline layer %d is missing an encoded projection", global))
			}
			qkv, err := g.UploadFastGroup([]*qmat.Matrix{layer.qwq, layer.qwk, layer.qwv})
			if err != nil {
				return fail(fmt.Errorf("llama: pipeline stage %d layer %d qkv: %w", s, global, err))
			}
			gateUp, err := g.UploadFastGroup([]*qmat.Matrix{layer.qGate, layer.qUp})
			if err != nil {
				return fail(fmt.Errorf("llama: pipeline stage %d layer %d gate/up: %w", s, global, err))
			}
			if err := g.UploadFast([]*qmat.Matrix{layer.qwo, layer.qDown}); err != nil {
				return fail(fmt.Errorf("llama: pipeline stage %d layer %d o/down: %w", s, global, err))
			}
			layers = append(layers, qmat.DeviceAttentionLayer{
				QKV:          qkv,
				O:            layer.qwo,
				GateUp:       gateUp,
				Down:         layer.qDown,
				Window:       windowFor(cfg, global),
				AttnNorm:     layer.attnNorm,
				FFNNorm:      layer.ffnNorm,
				AttnPostNorm: layer.attnPostNorm,
				FFNPostNorm:  layer.ffnPostNorm,
				QNorm:        layer.qNorm,
				KNorm:        layer.kNorm,
				QBias:        layer.qBias,
				KBias:        layer.kBias,
				VBias:        layer.vBias,
			})
		}
		final := s == len(devices)-1
		stageCfg := m.deviceAttentionConfig(count, cfg.Heads, cfg.KVHeads, final)
		if final {
			lmHead := m.outputQuant()
			if lmHead == nil {
				return fail(fmt.Errorf("llama: pipeline final stage has no encoded output projection"))
			}
			if err := g.UploadFast([]*qmat.Matrix{lmHead}); err != nil {
				return fail(fmt.Errorf("llama: pipeline lm_head: %w", err))
			}
			stageCfg.VocabSize = cfg.VocabSize
			stageCfg.OutputNorm = m.W.OutputNorm
			stageCfg.LMHead = lmHead
		}
		if err := g.InitDeviceAttention(stageCfg, layers); err != nil {
			return fail(fmt.Errorf("llama: pipeline stage %d init: %w", s, err))
		}
		start = end
	}
	m.pp = stages
	m.ppRanges = ranges
	m.deviceAttention = true
	m.deviceSlots = make(map[Cache]int, deviceMaxSeqs)
	m.deviceSlotFree = make([]bool, deviceMaxSeqs)
	return nil
}

// PPGPUStats returns per-stage counters for the banner and benchmarks.
func (m *Model) PPGPUStats() []qmat.GPUStats {
	if m.pp == nil {
		return nil
	}
	out := make([]qmat.GPUStats, len(m.pp))
	for i, g := range m.pp {
		out[i] = g.Stats()
	}
	return out
}

// PPRanges returns the global layer range of each stage.
func (m *Model) PPRanges() [][2]int { return m.ppRanges }

// uploadPPKV copies a prefilled cache into each pipeline stage's own local layers and KV slots.
func (m *Model) uploadPPKV(cache Cache) error {
	cfg := m.W.Config
	n := cache.Len()
	if n == 0 {
		return nil
	}
	seq, err := m.deviceSlotFor(cache)
	if err != nil {
		return err
	}
	for s, g := range m.pp {
		start, end := m.ppRanges[s][0], m.ppRanges[s][1]
		for global := start; global < end; global++ {
			for kv := 0; kv < cfg.KVHeads; kv++ {
				kHost, vHost, err := gatherHeadKV(cache, global, kv, n, cfg.HeadDim)
				if err != nil {
					return err
				}
				if err := g.UploadDeviceKV(seq, global-start, kv, kHost, vHost, n); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

// gatherHeadKV copies one layer/kv-head's rows out of the CPU cache into contiguous host
// buffers for a stage upload.
func gatherHeadKV(cache Cache, layer, kv, n, headDim int) (kHost, vHost []float32, err error) {
	keys, values, err := cache.spans(layer, kv, n)
	if err != nil {
		return nil, nil, fmt.Errorf("llama: device KV layer %d head %d: %w", layer, kv, err)
	}
	kHost = make([]float32, n*headDim)
	vHost = make([]float32, n*headDim)
	off := 0
	for _, sp := range keys {
		for i := range sp.rows {
			copy(kHost[off:off+headDim], sp.row(i))
			off += headDim
		}
	}
	off = 0
	for _, sp := range values {
		for i := range sp.rows {
			copy(vHost[off:off+headDim], sp.row(i))
			off += headDim
		}
	}
	return kHost, vHost, nil
}

// GPURanks returns the GPU backend counters in rank/stage order, one entry per context. It is
// empty for the CPU path. The mode-specific methods stay for callers that want stage geometry;
// this is the observability view.
func (m *Model) GPURanks() []qmat.GPUStats {
	switch {
	case len(m.dcp) > 0:
		return m.DCPGPUStats()
	case len(m.tp) > 0:
		return m.TPGPUStats()
	case len(m.ep) > 0:
		return m.EPGPUStats()
	case len(m.pp) > 0:
		return m.PPGPUStats()
	case m.gpu != nil:
		return []qmat.GPUStats{m.gpu.Stats()}
	default:
		return nil
	}
}
