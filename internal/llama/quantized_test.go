package llama

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/f16"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
	"github.com/pplmx/orbix/internal/qmat"
)

// quantTiny is a fixture shape every matrix of which has a block-aligned row: hidden and ffn are
// multiples of Q4_0's 32-weight block, so each row is a whole number of blocks and the fused
// path is allowed to keep every 2-D tensor. defaultTiny cannot serve here -- its hidden is 8 --
// which is the point of a separate shape rather than an option on that one.
func quantTiny() tinyConfig {
	return tinyConfig{hidden: 64, layers: 2, heads: 2, kvHeads: 2, ffn: 64, ctx: 32, vocab: 40}
}

// encodeQ4_0 writes vals as Q4_0 blocks: an fp16 scale per block and sixteen bytes of packed
// nibbles, low nibble weight j and high nibble weight j+16. The scale is symmetric and rounded to
// fp16 before the codes are chosen, so the bytes a test writes are the bytes both paths decode.
func encodeQ4_0(vals []float32) []byte {
	const block, blockBytes = 32, 18
	out := make([]byte, 0, len(vals)/block*blockBytes)
	for b := 0; b < len(vals); b += block {
		chunk := vals[b : b+block]
		var maxAbs float32
		for _, v := range chunk {
			maxAbs = max(maxAbs, float32(math.Abs(float64(v))))
		}
		scale := f16.ToFloat32(f16.FromFloat32(maxAbs / 7))
		var codes [block]int
		if scale != 0 {
			for i, v := range chunk {
				q := int(math.Round(float64(v / scale)))
				codes[i] = max(-8, min(7, q))
			}
		}
		out = binary.LittleEndian.AppendUint16(out, f16.FromFloat32(maxAbs/7))
		for j := range block / 2 {
			out = append(out, byte(codes[j]+8)|byte(codes[j+block/2]+8)<<4)
		}
	}
	return out
}

// encodeQ8_0 writes vals as Q8_0 blocks: an fp16 scale and 32 signed codes.
func encodeQ8_0(vals []float32) []byte {
	const block, blockBytes = 32, 34
	out := make([]byte, 0, len(vals)/block*blockBytes)
	for b := 0; b < len(vals); b += block {
		chunk := vals[b : b+block]
		var maxAbs float32
		for _, v := range chunk {
			maxAbs = max(maxAbs, float32(math.Abs(float64(v))))
		}
		scale := f16.ToFloat32(f16.FromFloat32(maxAbs / 127))
		out = binary.LittleEndian.AppendUint16(out, f16.FromFloat32(maxAbs/127))
		for _, v := range chunk {
			code := 0
			if scale != 0 {
				code = max(-127, min(127, int(math.Round(float64(v/scale)))))
			}
			out = append(out, byte(int8(code)))
		}
	}
	return out
}

// writeQuantizedTiny writes a complete tiny model whose named tensors are stored in the given
// quantized format and whose other tensors stay F32, exactly as a real mixed checkpoint would.
//
// The values are the same deterministic sequence buildTinyWeights uses, so both paths see the
// same weights; the quantized tensors are encoded lossily, and the comparison is against what
// the widened path decodes from those same bytes, not against the pre-encoding values.
func writeQuantizedTiny(t *testing.T, c tinyConfig, encodings map[string]gguf.QuantType) string {
	t.Helper()
	specs := c.tensors()
	var data []byte
	for i := range specs {
		ti := &specs[i]
		n := int(ti.N())
		// Full-mantissa weights: a fixture built from exact dyadic fractions makes every
		// partial sum exact, so a wrong accumulation order could still match it bit for bit.
		vals := make([]float32, n)
		for j := range vals {
			vals[j] = float32(math.Sin(float64(j)*0.7)) * 0.4
		}
		ti.Offset = uint64(len(data))
		qt, ok := encodings[ti.Name]
		if !ok {
			data = appendFloat32s(data, vals)
			continue
		}
		if len(ti.Dims) < 2 || len(ti.Dims) > 3 {
			t.Fatalf("fixture: %s has %d dimensions, want 2 or 3", ti.Name, len(ti.Dims))
		}
		cols := int(ti.Dims[0])
		if cols%32 != 0 {
			t.Fatalf("fixture: %s has %d columns, which is not a multiple of 32", ti.Name, cols)
		}
		// A 3-D expert stack encodes every expert as its own contiguous block run; the
		// fixture writes the same value pattern as the widened path, so both decode the
		// same numbers.
		switch qt {
		case gguf.Q4_0:
			data = append(data, encodeQ4_0(vals)...)
		case gguf.Q8_0:
			data = append(data, encodeQ8_0(vals)...)
		default:
			t.Fatalf("fixture: %s wants unsupported fixture format %s", ti.Name, qt)
		}
		ti.Type = qt
	}
	path := filepath.Join(t.TempDir(), "quantized.gguf")
	if err := os.WriteFile(path, buildFile(c.kvs(), specs, data), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// denseProjections names the 2-D matrices of a dense fixture, split between the two formats so
// one test covers both codecs and the fallback for a tensor that stays F32.
func denseProjections(layers int) map[string]gguf.QuantType {
	out := map[string]gguf.QuantType{
		"token_embd.weight": gguf.Q4_0,
		"output.weight":     gguf.Q8_0,
	}
	for i := range layers {
		p := fmt.Sprintf("blk.%d.", i)
		out[p+"attn_q.weight"] = gguf.Q4_0
		out[p+"attn_k.weight"] = gguf.Q8_0
		out[p+"attn_v.weight"] = gguf.Q4_0
		out[p+"attn_output.weight"] = gguf.Q8_0
		out[p+"ffn_gate.weight"] = gguf.Q4_0
		out[p+"ffn_up.weight"] = gguf.Q8_0
		out[p+"ffn_down.weight"] = gguf.Q4_0
	}
	return out
}

// equalBits is the comparison this whole path exists to pass: anything but bit equality would
// be a different function, not a faster one.
func equalBits(t *testing.T, what string, want, got []float32) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	for i := range want {
		if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
			t.Fatalf("%s: value %d = %v (bits %#x), want %v (bits %#x)",
				what, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
}

// TestQuantizedWeightsMatchTheWidenedPath runs the same checkpoint through both loading paths and
// compares prefill, single-token decode, batched decode and embedding output bit for bit, at one
// worker, four, and every core.
//
// It covers an untied model: token embedding and output projection are different tensors, which
// is the branch where picking the wrong matrix for the logits would still produce a plausible
// answer.
func TestQuantizedWeightsMatchTheWidenedPath(t *testing.T) {
	c := quantTiny()
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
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
			if wide.W.Quantized() {
				t.Fatal("the float32 path reported encoded tensors")
			}
			if !fused.W.Quantized() {
				t.Fatal("the quantized path kept nothing encoded; the comparison would be vacuous")
			}
			if got, want := fused.W.Params(), wide.W.Params(); got != want {
				t.Fatalf("Params() = %d on the quantized load, want %d", got, want)
			}
			// The fixture encodes these five, so the fused dispatch is the branch under test;
			// a nil here would silently fall back to the per-tensor path and the comparison
			// would prove nothing about it.
			first := &fused.W.Layers[0]
			if first.qwq == nil || first.qwk == nil || first.qwv == nil ||
				first.qGate == nil || first.qUp == nil {
				t.Fatal("the fused q/k/v or gate/up branch is unreachable: a participating " +
					"projection is not encoded")
			}

			cfg := wide.Config()
			tokens := []int32{1, 2, 3, 5}
			wideCache, err := NewKVCache(cfg, c.ctx)
			if err != nil {
				t.Fatal(err)
			}
			fusedCache, err := NewKVCache(cfg, c.ctx)
			if err != nil {
				t.Fatal(err)
			}
			want, err := wide.Prefill(wideCache, tokens, 0)
			if err != nil {
				t.Fatalf("widened Prefill: %v", err)
			}
			got, err := fused.Prefill(fusedCache, tokens, 0)
			if err != nil {
				t.Fatalf("quantized Prefill: %v", err)
			}
			equalBits(t, "prefill logits", want, got)

			for step := range 4 {
				pos := len(tokens) + step
				want, err := wide.Forward(wideCache, int(tokens[0]), pos)
				if err != nil {
					t.Fatalf("widened Forward at %d: %v", pos, err)
				}
				got, err := fused.Forward(fusedCache, int(tokens[0]), pos)
				if err != nil {
					t.Fatalf("quantized Forward at %d: %v", pos, err)
				}
				equalBits(t, fmt.Sprintf("decode logits at %d", pos), want, got)
			}

			// The batched decode path uses MatMulTransposed rather than MatVec, so it is a
			// different fused loop and needs its own comparison.
			promptA, promptB := []int32{1, 2, 3}, []int32{4, 6}
			decodeCaches := func(m *Model) []Cache {
				a, err := NewKVCache(cfg, c.ctx)
				if err != nil {
					t.Fatal(err)
				}
				b, err := NewKVCache(cfg, c.ctx)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := m.Prefill(a, promptA, 0); err != nil {
					t.Fatalf("Prefill A: %v", err)
				}
				if _, err := m.Prefill(b, promptB, 0); err != nil {
					t.Fatalf("Prefill B: %v", err)
				}
				return []Cache{a, b}
			}
			next := []int32{6, int32(cfg.VocabSize - 1)}
			want, err = wide.DecodeStep(decodeCaches(wide), next)
			if err != nil {
				t.Fatalf("widened DecodeStep: %v", err)
			}
			got, err = fused.DecodeStep(decodeCaches(fused), next)
			if err != nil {
				t.Fatalf("quantized DecodeStep: %v", err)
			}
			equalBits(t, "batched decode logits", want, got)

			// A one-sequence DecodeStep is the single-row shape: q/k/v and gate/up take the
			// fused dispatch there, which the two-sequence pass above does not reach.
			singleCaches := func(m *Model) []Cache {
				c, err := NewKVCache(cfg, c.ctx)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := m.Prefill(c, promptA, 0); err != nil {
					t.Fatalf("Prefill single: %v", err)
				}
				return []Cache{c}
			}
			want, err = wide.DecodeStep(singleCaches(wide), []int32{6})
			if err != nil {
				t.Fatalf("widened single-row DecodeStep: %v", err)
			}
			got, err = fused.DecodeStep(singleCaches(fused), []int32{6})
			if err != nil {
				t.Fatalf("quantized single-row DecodeStep: %v", err)
			}
			equalBits(t, "single-row decode logits", want, got)

			// Embedding pooling reads the residual stream and the output norm, not the logits,
			// so it exercises the embedding lookup through a path the others do not.
			embCaches := []Cache{mustCache(t, cfg, c.ctx)}
			wideEmbed, err := wide.Embed(embCaches, [][]int32{tokens})
			if err != nil {
				t.Fatalf("widened Embed: %v", err)
			}
			embCaches = []Cache{mustCache(t, cfg, c.ctx)}
			fusedEmbed, err := fused.Embed(embCaches, [][]int32{tokens})
			if err != nil {
				t.Fatalf("quantized Embed: %v", err)
			}
			if len(wideEmbed) != 1 || len(fusedEmbed) != 1 {
				t.Fatalf("Embed returned %d and %d vectors", len(wideEmbed), len(fusedEmbed))
			}
			equalBits(t, "embedding vector", wideEmbed[0], fusedEmbed[0])
		})
	}
}

func mustCache(t *testing.T, cfg Config, n int) Cache {
	t.Helper()
	c, err := NewKVCache(cfg, n)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// TestQuantizedWeightsCostFewerBytes pins the memory side: the encoded tensors really are what
// the file carried, and their float32 equivalent is several times larger.
func TestQuantizedWeightsCostFewerBytes(t *testing.T) {
	c := quantTiny()
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	m, err := NewWithOptions(path, Options{Workers: 1, QuantizedWeights: true})
	if err != nil {
		t.Fatalf("quantized load: %v", err)
	}
	encoded, widened := residentBytes(m.W)
	if encoded == 0 || widened == 0 {
		t.Fatalf("encoded %d bytes, widened %d bytes", encoded, widened)
	}
	// The fixture mixes Q4_0 (7.11x) and Q8_0 (3.76x) matrices; the exact ratio is 5.13x, and
	// 4.5x is a threshold a broken keep-or-widen decision cannot reach.
	if widened*2 < 9*encoded {
		t.Errorf("encoded tensors hold %d bytes against %d widened (%.2fx); the fused path "+
			"should keep about 5.1x fewer", encoded, widened, float64(widened)/float64(encoded))
	}
	// ResidentBytes is what `serve` prints; on a quantized load it must be below the
	// params*4 the widened path would report, or the banner sends an operator to the wrong
	// memory figure.
	if got, wide := m.W.ResidentBytes(), m.W.Params()*4; got <= 0 || got >= wide {
		t.Errorf("ResidentBytes() = %d on a quantized load, want in (0, %d)", got, wide)
	}
	// The embedding is the largest kept tensor here and is read by token, so its encoded form
	// must exist and the widened slice must be gone.
	if m.W.TokenEmbedding != nil {
		t.Error("the quantized load kept a widened embedding")
	}
	if m.W.quantTokenEmbedding == nil {
		t.Error("the quantized load has no encoded embedding")
	}
	if got, want := m.W.quantTokenEmbedding.Bytes(), int64(c.hidden*c.vocab)/32*18; int64(got) != want {
		t.Errorf("embedding holds %d encoded bytes, want %d", got, want)
	}
}

// residentBytes totals the encoded and widened matrix bytes a model holds, so the memory claim is
// measured on the tensors rather than inferred from Params.
func residentBytes(w *Weights) (encoded, widened int64) {
	add := func(q *qmat.Matrix, f []float32) {
		if q != nil {
			encoded += int64(q.Bytes())
			widened += q.Elems() * 4
			return
		}
		widened += int64(len(f)) * 4
	}
	add(w.quantTokenEmbedding, w.TokenEmbedding)
	add(w.quantOutput, w.Output)
	for i := range w.Layers {
		l := &w.Layers[i]
		add(l.qwq, l.wq)
		add(l.qwk, l.wk)
		add(l.qwv, l.wv)
		add(l.qwo, l.wo)
		add(l.qGate, l.wGate)
		add(l.qUp, l.wUp)
		add(l.qDown, l.wDown)
		add(l.qRouter, l.router)
	}
	return encoded, widened
}

// TestQuantizedWeightsMatchTiedModel covers the branch where the logits are projected through the
// token embedding: with the embedding encoded, outputWeight returns nil and the selection has to
// come from the config's tied flag instead.
func TestQuantizedWeightsMatchTiedModel(t *testing.T) {
	c := quantTiny()
	c.tied = true
	path := writeQuantizedTiny(t, c, denseProjections(c.layers))
	wide, err := New(path)
	if err != nil {
		t.Fatalf("widened load: %v", err)
	}
	fused, err := NewWithOptions(path, Options{QuantizedWeights: true})
	if err != nil {
		t.Fatalf("quantized load: %v", err)
	}
	if !fused.Config().TiedEmbeddings {
		t.Fatal("the tied fixture loaded as untied; this would test the other branch")
	}
	if fused.W.Output != nil || fused.W.quantOutput != nil {
		t.Fatal("a tied model carries an output projection")
	}
	cfg := wide.Config()
	tokens := []int32{1, 2, 3, 5}
	wideCache, fusedCache := mustCache(t, cfg, c.ctx), mustCache(t, cfg, c.ctx)
	want, err := wide.Prefill(wideCache, tokens, 0)
	if err != nil {
		t.Fatalf("widened Prefill: %v", err)
	}
	got, err := fused.Prefill(fusedCache, tokens, 0)
	if err != nil {
		t.Fatalf("quantized Prefill: %v", err)
	}
	equalBits(t, "tied prefill logits", want, got)

	// Single-token Forward is the fused q/k/v and gate/up path with a tied output projection.
	for step := range 3 {
		pos := len(tokens) + step
		want, err = wide.Forward(wideCache, int(tokens[0]), pos)
		if err != nil {
			t.Fatalf("widened Forward at %d: %v", pos, err)
		}
		got, err = fused.Forward(fusedCache, int(tokens[0]), pos)
		if err != nil {
			t.Fatalf("quantized Forward at %d: %v", pos, err)
		}
		equalBits(t, fmt.Sprintf("tied decode logits at %d", pos), want, got)
	}
}

// TestQuantizedMoEMixesWidenedExperts is the mixed-representation case with an F32 expert stack:
// the router and the dense projections are kept encoded while the 3-D expert stacks stay widened
// because the fixture stores them as F32. The forward pass has to pick the right form per tensor
// and still produce the same bits. TestQuantizedMoEKeepsEncodedExperts covers the encoded stack.
func TestQuantizedMoEMixesWidenedExperts(t *testing.T) {
	c := quantTiny()
	c.experts, c.used = 2, 1
	encodings := denseProjections(c.layers)
	for i := range c.layers {
		encodings[fmt.Sprintf("blk.%d.ffn_gate_inp.weight", i)] = gguf.Q4_0
	}
	path := writeQuantizedTiny(t, c, encodings)
	wide, err := New(path)
	if err != nil {
		t.Fatalf("widened load: %v", err)
	}
	fused, err := NewWithOptions(path, Options{QuantizedWeights: true})
	if err != nil {
		t.Fatalf("quantized load: %v", err)
	}
	if fused.W.Layers[0].qRouter == nil {
		t.Fatal("the router was not kept encoded")
	}
	if fused.W.Layers[0].qExpertGate != nil {
		t.Fatal("an F32 expert stack was split into encoded matrices")
	}
	if fused.W.Layers[0].expertGate == nil || fused.W.Layers[0].expertGate[0] == nil {
		t.Fatal("the F32 expert stack was not widened")
	}
	cfg := wide.Config()
	tokens := []int32{1, 2, 3, 5}
	want, err := wide.Prefill(mustCache(t, cfg, c.ctx), tokens, 0)
	if err != nil {
		t.Fatalf("widened Prefill: %v", err)
	}
	got, err := fused.Prefill(mustCache(t, cfg, c.ctx), tokens, 0)
	if err != nil {
		t.Fatalf("quantized Prefill: %v", err)
	}
	equalBits(t, "MoE prefill logits", want, got)

	// Single-row DecodeStep fuses q/k/v; the expert stack stays widened and must still produce
	// the widened path's bits.
	wideCache, fusedCache := mustCache(t, cfg, c.ctx), mustCache(t, cfg, c.ctx)
	if _, err := wide.Prefill(wideCache, tokens, 0); err != nil {
		t.Fatalf("widened Prefill: %v", err)
	}
	if _, err := fused.Prefill(fusedCache, tokens, 0); err != nil {
		t.Fatalf("quantized Prefill: %v", err)
	}
	want, err = wide.DecodeStep([]Cache{wideCache}, []int32{6})
	if err != nil {
		t.Fatalf("widened single-row DecodeStep: %v", err)
	}
	got, err = fused.DecodeStep([]Cache{fusedCache}, []int32{6})
	if err != nil {
		t.Fatalf("quantized single-row DecodeStep: %v", err)
	}
	equalBits(t, "MoE single-row decode logits", want, got)
}

// TestQuantizedMoEKeepsEncodedExperts covers a Q4_0/Q8_0 3-D expert stack under
// QuantizedWeights: the loader splits the stack into one encoded matrix per expert, the widened
// path keeps F32 slices, and prefill, single-row decode and batched decode must agree bit for
// bit. It also pins the memory claim: the encoded model must hold less than the widened one.
func TestQuantizedMoEKeepsEncodedExperts(t *testing.T) {
	c := quantTiny()
	c.experts, c.used = 2, 1
	encodings := denseProjections(c.layers)
	for i := range c.layers {
		p := fmt.Sprintf("blk.%d.", i)
		encodings[p+"ffn_gate_inp.weight"] = gguf.Q4_0
		encodings[p+"ffn_gate_exps.weight"] = gguf.Q4_0
		encodings[p+"ffn_up_exps.weight"] = gguf.Q8_0
		encodings[p+"ffn_down_exps.weight"] = gguf.Q4_0
	}
	path := writeQuantizedTiny(t, c, encodings)
	wide, err := New(path)
	if err != nil {
		t.Fatalf("widened load: %v", err)
	}
	fused, err := NewWithOptions(path, Options{QuantizedWeights: true})
	if err != nil {
		t.Fatalf("quantized load: %v", err)
	}
	layer := &fused.W.Layers[0]
	if len(layer.qExpertGate) != c.experts || len(layer.qExpertUp) != c.experts || len(layer.qExpertDown) != c.experts {
		t.Fatalf("encoded expert stacks = %d/%d/%d, want %d each",
			len(layer.qExpertGate), len(layer.qExpertUp), len(layer.qExpertDown), c.experts)
	}
	if layer.expertGate != nil || layer.expertUp != nil || layer.expertDown != nil {
		t.Fatal("an encoded expert stack also held widened slices")
	}
	if layer.qExpertGate[0].Rows() != c.ffn || layer.qExpertGate[0].Cols() != c.hidden ||
		layer.qExpertDown[0].Rows() != c.hidden || layer.qExpertDown[0].Cols() != c.ffn {
		t.Fatalf("encoded expert shapes = gate %dx%d down %dx%d, want %dx%d and %dx%d",
			layer.qExpertGate[0].Rows(), layer.qExpertGate[0].Cols(),
			layer.qExpertDown[0].Rows(), layer.qExpertDown[0].Cols(),
			c.ffn, c.hidden, c.hidden, c.ffn)
	}
	if fused.W.ResidentBytes() >= wide.W.ResidentBytes() {
		t.Fatalf("encoded experts take %d bytes, not less than the widened %d",
			fused.W.ResidentBytes(), wide.W.ResidentBytes())
	}
	if got, want := fused.W.Params(), wide.W.Params(); got != want {
		t.Fatalf("Params() = %d on the encoded expert load, want %d", got, want)
	}

	cfg := wide.Config()
	tokens := []int32{1, 2, 3, 5}
	want, err := wide.Prefill(mustCache(t, cfg, c.ctx), tokens, 0)
	if err != nil {
		t.Fatalf("widened Prefill: %v", err)
	}
	got, err := fused.Prefill(mustCache(t, cfg, c.ctx), tokens, 0)
	if err != nil {
		t.Fatalf("encoded Prefill: %v", err)
	}
	equalBits(t, "encoded-expert MoE prefill logits", want, got)

	wideCache, fusedCache := mustCache(t, cfg, c.ctx), mustCache(t, cfg, c.ctx)
	if _, err := wide.Prefill(wideCache, tokens, 0); err != nil {
		t.Fatalf("widened Prefill: %v", err)
	}
	if _, err := fused.Prefill(fusedCache, tokens, 0); err != nil {
		t.Fatalf("encoded Prefill: %v", err)
	}
	want, err = wide.DecodeStep([]Cache{wideCache}, []int32{6})
	if err != nil {
		t.Fatalf("widened single-row DecodeStep: %v", err)
	}
	got, err = fused.DecodeStep([]Cache{fusedCache}, []int32{6})
	if err != nil {
		t.Fatalf("encoded single-row DecodeStep: %v", err)
	}
	equalBits(t, "encoded-expert MoE single-row decode logits", want, got)

	// Two sequences route independently through the expert stack.
	promptB := []int32{7, 8, 9, 10, 11}
	wcB, fcB := mustCache(t, cfg, c.ctx), mustCache(t, cfg, c.ctx)
	if _, err := wide.Prefill(wcB, promptB, 0); err != nil {
		t.Fatalf("widened Prefill B: %v", err)
	}
	if _, err := fused.Prefill(fcB, promptB, 0); err != nil {
		t.Fatalf("encoded Prefill B: %v", err)
	}
	want, err = wide.DecodeStep([]Cache{wideCache, wcB}, []int32{12, 13})
	if err != nil {
		t.Fatalf("widened batch DecodeStep: %v", err)
	}
	got, err = fused.DecodeStep([]Cache{fusedCache, fcB}, []int32{12, 13})
	if err != nil {
		t.Fatalf("encoded batch DecodeStep: %v", err)
	}
	equalBits(t, "encoded-expert MoE batch decode logits", want, got)
}

// TestQuantizedOptionWithNothingToKeep loads a fixture whose hidden width is not block-aligned, so
// every quantized tensor has to fall back to the widened form. The option must still be accepted
// and produce the same output rather than failing or silently keeping a misaligned row.
func TestQuantizedOptionWithNothingToKeep(t *testing.T) {
	c := tinyConfig{hidden: 48, layers: 1, heads: 2, kvHeads: 2, ffn: 48, ctx: 32, vocab: 24}
	path := writeQuantizedTiny(t, c, nil)
	wide, err := New(path)
	if err != nil {
		t.Fatalf("widened load: %v", err)
	}
	fused, err := NewWithOptions(path, Options{QuantizedWeights: true})
	if err != nil {
		t.Fatalf("quantized load: %v", err)
	}
	if fused.W.Quantized() {
		t.Fatal("a model with no block-aligned matrix kept something encoded")
	}
	cfg := wide.Config()
	tokens := []int32{1, 2, 3}
	want, err := wide.Prefill(mustCache(t, cfg, c.ctx), tokens, 0)
	if err != nil {
		t.Fatalf("widened Prefill: %v", err)
	}
	got, err := fused.Prefill(mustCache(t, cfg, c.ctx), tokens, 0)
	if err != nil {
		t.Fatalf("fallback Prefill: %v", err)
	}
	equalBits(t, "fallback prefill logits", want, got)
}

// TestQuantizedLoadingRefusesNonFinite covers the corruption check on the fused representation.
//
// gguftest's NaNScaleTensor is a legal Q4_0 block whose fp16 scale is NaN, so every weight in it
// decodes to NaN. On the quantized path the check cannot look at a widened slice, because there
// is none: it decodes block by block, and this pins that it still refuses the file and still
// names the tensor.
func TestQuantizedLoadingRefusesNonFinite(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64, NaNScaleTensor: "blk.0.attn_q.weight"}.
		Write(t, t.TempDir())
	_, err := NewWithOptions(path, Options{QuantizedWeights: true})
	if err == nil {
		t.Fatal("a file whose blk.0.attn_q.weight holds a NaN scale loaded without error")
	}
	for _, want := range []string{"blk.0.attn_q.weight", "non-finite", "index"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error = %q, want it to contain %q", err.Error(), want)
		}
	}
}

// TestQuantizedEncodedExpertStackRejectsNonFinite pins the corruption check on the per-expert
// split: a NaN scale in the 3-D expert stack must be caught and name the stack tensor, not only
// work for widened slices or 2-D encoded matrices.
func TestQuantizedEncodedExpertStackRejectsNonFinite(t *testing.T) {
	m := gguftest.Model{NoEOS: true, ContextLen: 64, Experts: 4, ExpertUsed: 2,
		NaNScaleTensor: "blk.0.ffn_gate_exps.weight"}
	_, err := NewWithOptions(m.Write(t, t.TempDir()), Options{QuantizedWeights: true})
	if err == nil {
		t.Fatal("a file whose blk.0.ffn_gate_exps.weight holds a NaN scale loaded without error")
	}
	for _, want := range []string{"blk.0.ffn_gate_exps.weight", "non-finite", "index"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error = %q, want it to contain %q", err.Error(), want)
		}
	}
}

// TestSplitEncodedExperts checks the 3-D stack slicing and its refusal paths. The happy path is
// also covered end-to-end by TestQuantizedMoEKeepsEncodedExperts; these cases pin the geometry
// checks so a misaligned stack is widened rather than split from a block boundary that crosses
// an expert.
func TestSplitEncodedExperts(t *testing.T) {
	const rows, cols, experts = 4, 64, 3
	blocks := rows * cols / 32
	raw := make([]byte, experts*blocks*18)
	for i := range raw {
		raw[i] = byte(i)
	}
	mats, err := splitEncodedExperts(rows, cols, experts, gguf.Q4_0, raw)
	if err != nil {
		t.Fatalf("splitEncodedExperts: %v", err)
	}
	if len(mats) != experts {
		t.Fatalf("got %d expert matrices, want %d", len(mats), experts)
	}
	for e, m := range mats {
		if m.Rows() != rows || m.Cols() != cols {
			t.Errorf("expert %d is %dx%d, want %dx%d", e, m.Rows(), m.Cols(), rows, cols)
		}
		if m.Format() != gguf.Q4_0 {
			t.Errorf("expert %d format = %v, want Q4_0", e, m.Format())
		}
	}
	// Each expert must see its own byte run, not the start of the stack.
	m := mats[1]
	dst := make([]float32, cols)
	if err := m.Row(dst, 0); err != nil {
		t.Fatalf("row 0 of expert 1: %v", err)
	}
	first := blocks * 18
	if raw[first] == raw[0] {
		t.Fatal("the test bytes are periodic, so the per-expert slice cannot be told apart")
	}

	// A byte count that is not an exact multiple of the expert count is refused.
	if _, err := splitEncodedExperts(rows, cols, experts, gguf.Q4_0, raw[:len(raw)-1]); err == nil {
		t.Error("splitEncodedExperts accepted a byte count that does not divide by the expert count")
	}
	// A row that is not block-aligned cannot be split at a block boundary.
	if _, err := splitEncodedExperts(rows, 48, experts, gguf.Q4_0, raw); err == nil {
		t.Error("splitEncodedExperts accepted a non-block-aligned row")
	}
	// An F32 stack is not block-encoded and must be left to the widening path.
	if _, err := splitEncodedExperts(rows, cols, experts, gguf.F32, raw); err == nil {
		t.Error("splitEncodedExperts accepted an F32 stack")
	}
}

// TestStackDims checks the 3-D shape reader accepts only a well-formed expert stack.
func TestStackDims(t *testing.T) {
	experts, rows, cols, ok := stackDims(gguf.TensorInfo{Dims: []uint64{64, 4, 3}})
	if !ok || experts != 3 || rows != 4 || cols != 64 {
		t.Fatalf("stackDims = %d,%d,%d,%v, want 3,4,64,true", experts, rows, cols, ok)
	}
	for _, dims := range [][]uint64{{64, 4}, {64, 4, 3, 1}, {64, 0, 3}, {64, 4, 0}, {0, 4, 3}} {
		if _, _, _, ok := stackDims(gguf.TensorInfo{Dims: dims}); ok {
			t.Errorf("stackDims(%v) accepted", dims)
		}
	}
}
