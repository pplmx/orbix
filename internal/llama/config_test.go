package llama

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
)

// buildFile assembles a GGUF file in memory. The llama tests need files whose
// metadata and tensor directory disagree in specific ways, which is easier to
// express by construction than by shipping fixtures.
type kv struct {
	key string
	val gguf.Value
}

func buildFile(kvs []kv, tensors []gguf.TensorInfo, data []byte) []byte {
	var b bytes.Buffer
	u32 := func(v uint32) {
		var tmp [4]byte
		binary.LittleEndian.PutUint32(tmp[:], v)
		b.Write(tmp[:])
	}
	u64 := func(v uint64) {
		var tmp [8]byte
		binary.LittleEndian.PutUint64(tmp[:], v)
		b.Write(tmp[:])
	}
	str := func(s string) {
		u64(uint64(len(s)))
		b.WriteString(s)
	}
	b.WriteString(gguf.Magic)
	u32(gguf.Version)
	u64(uint64(len(tensors)))
	u64(uint64(len(kvs)))
	for _, e := range kvs {
		str(e.key)
		u32(uint32(e.val.Type))
		encodeValue(&b, e.val)
	}
	for _, ti := range tensors {
		str(ti.Name)
		u32(uint32(len(ti.Dims)))
		for _, d := range ti.Dims {
			u64(d)
		}
		u32(uint32(ti.Type))
		u64(ti.Offset)
	}
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	b.Write(data)
	return b.Bytes()
}

// encodeValue writes one metadata value.
//
// This is a second copy of internal/gguf's builder_test.go helper, which lives in a _test.go file
// and so cannot be imported. Keeping the two in step is the cost of that, and it has already been
// paid once: this copy handled four types while gguf's handled all twelve, which is why
// localLayers -- whose input needs a bool array -- had no test for as long as it did. The
// enumeration in TestConfigFixtureBuilderEncodesEveryValueType is the guard; if gguf's list grows,
// this one has to as well.
func encodeValue(b *bytes.Buffer, v gguf.Value) {
	u32 := func(x uint32) {
		var tmp [4]byte
		binary.LittleEndian.PutUint32(tmp[:], x)
		b.Write(tmp[:])
	}
	u64 := func(x uint64) {
		var tmp [8]byte
		binary.LittleEndian.PutUint64(tmp[:], x)
		b.Write(tmp[:])
	}
	switch v.Type {
	case gguf.TypeUint32:
		u32(uint32(v.Uint))
	case gguf.TypeUint64:
		// A real file may state a count this way, and the loader reads it through
		// Get[int] -- so a test that needs a value beyond uint32's range has to be able to
		// write one. Without this the builder panics rather than the loader refusing.
		u64(v.Uint)
	case gguf.TypeUint8:
		b.WriteByte(byte(v.Uint))
	case gguf.TypeInt8:
		b.WriteByte(byte(int8(v.Int)))
	case gguf.TypeUint16:
		var tmp [2]byte
		binary.LittleEndian.PutUint16(tmp[:], uint16(v.Uint))
		b.Write(tmp[:])
	case gguf.TypeInt16:
		var tmp [2]byte
		binary.LittleEndian.PutUint16(tmp[:], uint16(int16(v.Int)))
		b.Write(tmp[:])
	case gguf.TypeFloat64:
		u64(math.Float64bits(v.Float))
	case gguf.TypeInt32:
		u32(uint32(int32(v.Int)))
	case gguf.TypeInt64:
		u64(uint64(v.Int))
	case gguf.TypeFloat32:
		u32(math.Float32bits(float32(v.Float)))
	case gguf.TypeString:
		u64(uint64(len(v.Str)))
		b.WriteString(v.Str)
	case gguf.TypeBool:
		if v.Bool {
			b.WriteByte(1)
		} else {
			b.WriteByte(0)
		}
	case gguf.TypeArray:
		// The element type and count, then the elements encoded as they would be on their own.
		// Only bool arrays are needed so far: sliding_window_pattern is the one array this
		// package reads and it had no test at all.
		u32(uint32(v.ElemType))
		u64(uint64(len(v.Array)))
		for _, e := range v.Array {
			encodeValue(b, e)
		}
	default:
		panic(fmt.Sprintf("encodeValue: unsupported value type %s (%d)", v.Type, uint32(v.Type)))
	}
}

func strVal(s string) gguf.Value  { return gguf.Value{Type: gguf.TypeString, Str: s} }
func u32Val(v uint32) gguf.Value  { return gguf.Value{Type: gguf.TypeUint32, Uint: uint64(v)} }
func f32Val(v float32) gguf.Value { return gguf.Value{Type: gguf.TypeFloat32, Float: float64(v)} }

// tinyConfig is a 2-layer, 2-head model with a 4-wide head: small enough that a
// full tensor directory fits in a test, complete enough to exercise every shape
// check.
type tinyConfig struct {
	hidden, layers, heads, kvHeads, ffn, ctx, vocab int
	tied                                            bool
	// experts and usedAbove are non-zero for a mixture-of-experts fixture.
	experts int
	used    int
	// ropeFreqs, when non-nil, is written as a rope_freqs.weight tensor with these values.
	// Its length is whatever the caller gave, so a wrong-size tensor is expressible.
	ropeFreqs []float32
	// softcap, when positive, writes llama.attn_logit_softcapping so a fixture can exercise the
	// device attention score cap on an architecture whose archSpec does not default it.
	softcap float32
	// postNorms makes the fixture a gemma2 model (the architecture whose archSpec sets
	// PostNorms) and writes the two post-norm weights per layer. The llama archSpec never sets
	// PostNorms, so a llama file cannot exercise the device post-norm path.
	postNorms bool
	// arch overrides general.architecture; empty keeps "llama". It lets a device fixture pick
	// an architecture whose archSpec carries a feature (for example gemma2's PostNorms).
	arch string
	// qkNorm writes the per-head attn_q_norm/attn_k_norm weights so a fixture can exercise the
	// Qwen3-style QK normalization path; it pairs with arch "qwen3".
	qkNorm bool
}

func (c tinyConfig) headDim() int { return c.hidden / c.heads }

func (c tinyConfig) kvs() []kv {
	arch := c.arch
	if arch == "" {
		switch {
		case c.qkNorm:
			arch = "qwen3"
		case c.postNorms:
			arch = "gemma2"
		default:
			arch = "llama"
		}
	}
	out := []kv{
		{"general.architecture", strVal(arch)},
		{"general.name", strVal("tiny")},
		{arch + ".embedding_length", u32Val(uint32(c.hidden))},
		{arch + ".block_count", u32Val(uint32(c.layers))},
		{arch + ".attention.head_count", u32Val(uint32(c.heads))},
		{arch + ".attention.head_count_kv", u32Val(uint32(c.kvHeads))},
		{arch + ".feed_forward_length", u32Val(uint32(c.ffn))},
		{arch + ".context_length", u32Val(uint32(c.ctx))},
		{arch + ".rope.dimension_count", u32Val(uint32(c.headDim()))},
		{arch + ".attention.layer_norm_rms_epsilon", f32Val(1e-5)},
	}
	if c.experts > 0 {
		out = append(out,
			kv{arch + ".expert_count", u32Val(uint32(c.experts))},
			kv{arch + ".expert_used_count", u32Val(uint32(c.used))},
		)
	}
	if c.softcap > 0 {
		out = append(out, kv{arch + ".attn_logit_softcapping", f32Val(c.softcap)})
	}
	return out
}

// TestExpertUsedCountMustNotExceedExpertCount covers the check that the file's two expert
// numbers agree.
//
// Nothing compared them, and the failure was silent: selectExperts clamps its k to the
// router's width, so a file declaring expert_count 4 and expert_used_count 8 ran all four
// experts for every token. That is not a crash and not garbage -- it is a mixture-of-experts
// model evaluated in a configuration it was never trained for, producing text that reads
// fine. Measured before the guard: the file loaded with Experts=4 ExpertUsed=8.
//
// used == experts is legal and must stay accepted: routing every expert is a real
// configuration, if an expensive one.
// TestZeroWidthVocabularyIsRefused covers the shape that makes every logits row empty.
//
// Nothing checked VocabSize, and a file whose token_embd.weight is [hidden, 0] loaded with
// VocabSize 0. The consequence is one layer down: a forward pass returns an empty logits
// row, and Temperature.Next panics on it at the fallback that indexes the last candidate --
// the case where float64 accumulation of the probabilities lands a hair below 1. Greedy
// returns 0 there without complaining, so the two samplers disagree about what an empty row
// means, which is a reason to refuse the shape rather than to teach both to tolerate it.
//
// Measured before the check: LoadConfig accepted the file with VocabSize=0.
func TestZeroWidthVocabularyIsRefused(t *testing.T) {
	c := tinyConfig{hidden: 8, layers: 1, heads: 2, kvHeads: 2, ffn: 16, ctx: 32, vocab: 0}
	f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), c.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	_, err = LoadConfig(f)
	if err == nil {
		t.Fatal("LoadConfig accepted a zero-width vocabulary; samplers index that empty row")
	}
	// The message has to name the tensor, since the shape is spread over the metadata and
	// the embedding is what actually carries the vocabulary width.
	for _, want := range []string{"token_embd.weight", "vocabulary"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %q", err, want)
		}
	}

	// A one-token vocabulary is degenerate but legal, and must still load: the rule is about
	// zero width, not about small vocabularies.
	c.vocab = 1
	f, err = gguf.Read(bytes.NewReader(buildFile(c.kvs(), c.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	cfg, err := LoadConfig(f)
	if err != nil {
		t.Fatalf("LoadConfig refused a one-token vocabulary: %v", err)
	}
	if cfg.VocabSize != 1 {
		t.Errorf("VocabSize = %d, want 1", cfg.VocabSize)
	}
}

// TestMissingEmbeddingIsRefusedAtLoad covers the one validation branch a mutation sweep found
// with no test behind it: every other return in LoadConfig's paths redders when made to panic,
// and the missing-embedding one did not.
//
// It matters because the two directions of an embedding/tokenizer mismatch are not equally
// safe. Rows beyond the token count are ordinary padding and unreachable; rows short of it mean
// the tokenizer can return an id with no row, and the failure is a slice index panic deep in the
// forward pass. This branch is the one that refuses a file with no embedding at all.
func TestMissingEmbeddingIsRefusedAtLoad(t *testing.T) {
	c := tinyConfig{hidden: 8, layers: 1, heads: 2, kvHeads: 2, ffn: 16, ctx: 32, vocab: 11}
	all := c.tensors()
	keep := make([]gguf.TensorInfo, 0, len(all))
	for _, ti := range all {
		if ti.Name == "token_embd.weight" {
			continue
		}
		keep = append(keep, ti)
	}
	if len(keep) == len(all) {
		t.Fatalf("the fixture has no token_embd.weight to remove; this test would assert nothing")
	}

	f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), keep, nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	_, err = LoadConfig(f)
	if err == nil {
		t.Fatal("LoadConfig accepted a file with no token_embd.weight; the vocabulary width and " +
			"every embedding row come from that tensor")
	}
	if !strings.Contains(err.Error(), "token_embd.weight") {
		t.Errorf("error %q does not name the missing tensor", err)
	}
}

func TestExpertUsedCountMustNotExceedExpertCount(t *testing.T) {
	cases := []struct {
		name    string
		experts int
		used    int
		wantErr bool
		why     string
	}{
		{"sparse routing", 4, 2, false, "the ordinary case"},
		{"all experts", 4, 4, false, "routing to every expert is legal"},
		{"more used than exist", 4, 8, true, "the router cannot address experts the file does not hold"},
		{"one past the count", 4, 5, true, "the boundary is exclusive"},
		{"experts routing to none", 4, 0, true, "selectExperts returns nothing for k <= 0, so every " +
			"MoE layer contributes nothing while the residual stream still reaches a plausible output"},
		{"dense model, stray used key", 0, 3, false, "a dense FFN ignores expert_used_count entirely"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			cfg := tinyConfig{
				hidden: 8, layers: 1, heads: 2, kvHeads: 2, ffn: 16, ctx: 32, vocab: 11,
				experts: c.experts, used: c.used,
			}
			kvs := cfg.kvs()
			// The dense case's point is a stray expert_used_count key: the fixture writes the
			// expert keys only when expert_count is positive, so without this the case sent
			// neither key and its "no error" assertion held for a file that said nothing. The
			// guard it means to exercise -- `cfg.Experts > 0` before the comparison -- was
			// therefore unchecked, which is how `> 0` as `>= 0` survived a sweep.
			if c.experts == 0 && c.used > 0 {
				kvs = append(kvs, kv{"llama.expert_used_count", u32Val(uint32(c.used))})
			}
			f, err := gguf.Read(bytes.NewReader(buildFile(kvs, cfg.tensors(), nil)))
			if err != nil {
				t.Fatalf("Read: %v", err)
			}
			got, err := LoadConfig(f)
			if c.wantErr {
				if err == nil {
					t.Fatalf("LoadConfig accepted expert_used_count %d against expert_count %d, "+
						"Experts=%d ExpertUsed=%d (%s)", c.used, c.experts, got.Experts, got.ExpertUsed, c.why)
				}
				// Both numbers have to appear *beside the key they belong to*, or the message
				// does not say what to fix. Naming only the two keys was not enough: swapping the
				// arguments left both names in place and the assertion green.
				used, experts := strconv.Itoa(c.used), strconv.Itoa(c.experts)
				if !strings.Contains(err.Error(), "expert_used_count "+used) {
					t.Errorf("error %q does not report %s as the used count", err, used)
				}
				if !strings.Contains(err.Error(), "expert_count "+experts) {
					t.Errorf("error %q does not report %s as the expert count", err, experts)
				}
				return
			}
			if err != nil {
				t.Fatalf("LoadConfig refused a legal configuration: %v (%s)", err, c.why)
			}
		})
	}
}

func hasKey(kvs []kv, key string) bool {
	for _, e := range kvs {
		if e.key == key {
			return true
		}
	}
	return false
}

// TestExpertUsedCountMustNotBeNegative covers a negative used count that used to be read as
// absent. `ok && v > 0` dropped it, so a MoE file reported "expert_used_count 0 against
// expert_count 4" instead of naming the -1 it carried, and a dense file ignored the key
// silently. Zero keeps its meaning (a dense file ignores the stray key; a MoE file still
// refuses to route to none), but a negative number is not a count and is refused by key and
// value.
func TestExpertUsedCountMustNotBeNegative(t *testing.T) {
	for _, tc := range []struct {
		name    string
		experts int
	}{
		{"moE", 4},
		{"dense", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, n := range []int64{-1, -8} {
				c := tinyConfig{hidden: 8, layers: 1, heads: 2, kvHeads: 2, ffn: 16, ctx: 32, vocab: 11,
					experts: tc.experts, used: 2}
				if tc.experts == 0 {
					c.used = 0
				}
				kvs := replaceKey(c.kvs(), "llama.expert_used_count", gguf.Value{Type: gguf.TypeInt32, Int: n})
				if !hasKey(kvs, "llama.expert_used_count") {
					kvs = append(kvs, kv{"llama.expert_used_count", gguf.Value{Type: gguf.TypeInt32, Int: n}})
				}
				f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
				if err != nil {
					t.Fatalf("Read: %v", err)
				}
				_, err = LoadConfig(f)
				if err == nil {
					t.Fatalf("LoadConfig accepted expert_used_count = %d", n)
				}
				for _, want := range []string{"expert_used_count", strconv.FormatInt(n, 10)} {
					if !strings.Contains(err.Error(), want) {
						t.Errorf("error %q does not name %q", err, want)
					}
				}
			}
			// Zero still loads on a dense file, where the stray key has no routing meaning.
			if tc.experts == 0 {
				c := tinyConfig{hidden: 8, layers: 1, heads: 2, kvHeads: 2, ffn: 16, ctx: 32, vocab: 11}
				kvs := append(c.kvs(), kv{"llama.expert_used_count", u32Val(0)})
				f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
				if err != nil {
					t.Fatalf("Read: %v", err)
				}
				if _, err := LoadConfig(f); err != nil {
					t.Errorf("LoadConfig refused expert_used_count 0 on a dense file: %v", err)
				}
			}
		})
	}
}

func (c tinyConfig) tensors() []gguf.TensorInfo {
	h := uint64(c.hidden)
	out := []gguf.TensorInfo{
		{Name: "token_embd.weight", Dims: []uint64{h, uint64(c.vocab)}, Type: gguf.F32},
		{Name: "output_norm.weight", Dims: []uint64{h}, Type: gguf.F32},
	}
	if !c.tied {
		out = append(out, gguf.TensorInfo{Name: "output.weight", Dims: []uint64{h, uint64(c.vocab)}, Type: gguf.F32})
	}
	if c.ropeFreqs != nil {
		out = append(out, gguf.TensorInfo{
			Name: "rope_freqs.weight", Dims: []uint64{uint64(len(c.ropeFreqs))}, Type: gguf.F32,
		})
	}
	for i := range c.layers {
		p := "blk." + string(rune('0'+i)) + "."
		out = append(out,
			gguf.TensorInfo{Name: p + "attn_norm.weight", Dims: []uint64{h}, Type: gguf.F32},
			gguf.TensorInfo{Name: p + "attn_q.weight", Dims: []uint64{h, h}, Type: gguf.F32},
			gguf.TensorInfo{Name: p + "attn_k.weight", Dims: []uint64{h, uint64(c.kvHeads * c.headDim())}, Type: gguf.F32},
			gguf.TensorInfo{Name: p + "attn_v.weight", Dims: []uint64{h, uint64(c.kvHeads * c.headDim())}, Type: gguf.F32},
			gguf.TensorInfo{Name: p + "attn_output.weight", Dims: []uint64{h, h}, Type: gguf.F32},
			gguf.TensorInfo{Name: p + "ffn_norm.weight", Dims: []uint64{h}, Type: gguf.F32},
		)
		if c.qkNorm {
			out = append(out,
				gguf.TensorInfo{Name: p + "attn_q_norm.weight", Dims: []uint64{uint64(c.headDim())}, Type: gguf.F32},
				gguf.TensorInfo{Name: p + "attn_k_norm.weight", Dims: []uint64{uint64(c.headDim())}, Type: gguf.F32},
			)
		}
		// Post-norm tensors belong to both dense and MoE layers; add them before the expert
		// branch so a post-norm MoE fixture does not skip them.
		if c.postNorms {
			out = append(out,
				gguf.TensorInfo{Name: p + "post_attention_norm.weight", Dims: []uint64{h}, Type: gguf.F32},
				gguf.TensorInfo{Name: p + "post_ffw_norm.weight", Dims: []uint64{h}, Type: gguf.F32},
			)
		}
		if c.experts > 0 {
			e := uint64(c.experts)
			out = append(out,
				gguf.TensorInfo{Name: p + "ffn_gate_inp.weight", Dims: []uint64{h, e}, Type: gguf.F32},
				gguf.TensorInfo{Name: p + "ffn_gate_exps.weight", Dims: []uint64{h, uint64(c.ffn), e}, Type: gguf.F32},
				gguf.TensorInfo{Name: p + "ffn_up_exps.weight", Dims: []uint64{h, uint64(c.ffn), e}, Type: gguf.F32},
				gguf.TensorInfo{Name: p + "ffn_down_exps.weight", Dims: []uint64{uint64(c.ffn), h, e}, Type: gguf.F32},
			)
			continue
		}
		out = append(out,
			gguf.TensorInfo{Name: p + "ffn_gate.weight", Dims: []uint64{h, uint64(c.ffn)}, Type: gguf.F32},
			gguf.TensorInfo{Name: p + "ffn_up.weight", Dims: []uint64{h, uint64(c.ffn)}, Type: gguf.F32},
			gguf.TensorInfo{Name: p + "ffn_down.weight", Dims: []uint64{uint64(c.ffn), h}, Type: gguf.F32},
		)
	}
	return out
}

func defaultTiny() tinyConfig {
	return tinyConfig{hidden: 8, layers: 2, heads: 2, kvHeads: 2, ffn: 16, ctx: 32, vocab: 11}
}

func parseTiny(t *testing.T, c tinyConfig) *gguf.File {
	t.Helper()
	f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), c.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	return f
}

func TestLoadConfig(t *testing.T) {
	f := parseTiny(t, defaultTiny())
	cfg, err := LoadConfig(f)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.Layers != 2 || cfg.Hidden != 8 || cfg.Heads != 2 || cfg.KVHeads != 2 {
		t.Errorf("config = %+v", cfg)
	}
	if cfg.HeadDim != 4 {
		t.Errorf("HeadDim = %d, want 4", cfg.HeadDim)
	}
	if cfg.VocabSize != 11 {
		t.Errorf("VocabSize = %d, want 11", cfg.VocabSize)
	}
	if cfg.TiedEmbeddings {
		t.Error("TiedEmbeddings = true for a model with output.weight")
	}
}

func TestLoadConfigTiedEmbeddings(t *testing.T) {
	c := defaultTiny()
	c.tied = true
	f := parseTiny(t, c)
	cfg, err := LoadConfig(f)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if !cfg.TiedEmbeddings {
		t.Error("TiedEmbeddings = false for a model without output.weight")
	}
}

func TestLoadConfigKVHeadsDefault(t *testing.T) {
	// A model that omits head_count_kv is multi-head: KV heads equal query
	// heads. Treating the absence as zero would fail validation instead.
	c := defaultTiny()
	kvs := c.kvs()
	kept := kvs[:0]
	for _, e := range kvs {
		if e.key != "llama.attention.head_count_kv" {
			kept = append(kept, e)
		}
	}
	f, err := gguf.Read(bytes.NewReader(buildFile(kept, c.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	cfg, err := LoadConfig(f)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.KVHeads != cfg.Heads {
		t.Errorf("KVHeads = %d, want %d", cfg.KVHeads, cfg.Heads)
	}
}

func TestLoadConfigRejects(t *testing.T) {
	// Each case removes or corrupts exactly one thing, so the error message
	// has to name it; a generic failure would make a broken model file
	// indistinguishable from a bug in this package.
	tests := []struct {
		name   string
		mutate func(*tinyConfig) []kv
		want   string
		// wantAll are values the message has to carry as well: the numbers a caller needs to
		// know which side of a comparison was wrong. Asserting only the category word leaves a
		// message that says "not divisible" and nothing else passing.
		wantAll []string
	}{
		{
			name: "unsupported architecture",
			mutate: func(c *tinyConfig) []kv {
				kvs := c.kvs()
				// qwen2 and gemma are both supported now, and every name this test could
				// borrow from a real checkpoint risks becoming supported and quietly turning
				// this case into a different one. A name no architecture uses cannot.
				kvs[0] = kv{"general.architecture", strVal("not-an-architecture")}
				return kvs
			},
			want: "unsupported architecture",
			// The message names the architecture it refused and lists the ones it would have
			// accepted. Both are the caller's next step -- without the first they cannot tell
			// which key was wrong, without the second they cannot pick a spelling -- and the
			// assertion here checked only the template before.
			wantAll: []string{"not-an-architecture", "llama", "gemma"},
		},
		{
			name: "missing embedding_length",
			mutate: func(c *tinyConfig) []kv {
				return removeKey(c.kvs(), "llama.embedding_length")
			},
			want: "missing llama.embedding_length",
		},
		{
			name: "zero block count",
			mutate: func(c *tinyConfig) []kv {
				return replaceKey(c.kvs(), "llama.block_count", u32Val(0))
			},
			want: "must be positive",
			// The message names the key it refused and the value it saw; without them a caller
			// with several count keys cannot tell which one this is.
			wantAll: []string{"llama.block_count = 0"},
		},
		{
			// attention.key_length overrides the derived HeadDim, and the guard on that
			// override had no case: removing it left the suite green. Both bounds matter --
			// zero would make every per-head slice empty, and a width larger than the hidden
			// size describes a projection the tensors cannot hold.
			name: "key_length larger than hidden",
			mutate: func(c *tinyConfig) []kv {
				// Added rather than replaced: the fixture has no key_length of its own, and
				// replaceKey only rewrites keys that are already there.
				return append(c.kvs(), kv{"llama.attention.key_length", u32Val(64)})
			},
			want: "attention.key_length",
			// hidden=8 in this fixture, so 64 is the value that was refused and 8 the bound.
			wantAll: []string{"64", "8"},
		},
		{
			name: "key_length zero",
			mutate: func(c *tinyConfig) []kv {
				return append(c.kvs(), kv{"llama.attention.key_length", u32Val(0)})
			},
			want:    "attention.key_length",
			wantAll: []string{"0"},
		},
		{
			// The package assumes q, k and v are the same width, so a file stating a different
			// value_length is refused rather than half-supported. Removing this check left the
			// suite green too.
			name: "value_length differs from key_length",
			mutate: func(c *tinyConfig) []kv {
				kvs := append(c.kvs(), kv{"llama.attention.key_length", u32Val(4)})
				return append(kvs, kv{"llama.attention.value_length", u32Val(8)})
			},
			want:    "equal widths",
			wantAll: []string{"8", "4"},
		},
		{
			// The two softcaps share one guard, and neither key appeared in this table: the
			// three "must be a finite positive number" cases above all target rope.freq_base,
			// which is a different check with the same wording. Reading the grep made the
			// guard look covered.
			name: "non-positive attention softcap",
			mutate: func(c *tinyConfig) []kv {
				return append(c.kvs(), kv{"llama.attn_logit_softcapping", f32Val(0)})
			},
			want:    "must be a finite positive number",
			wantAll: []string{"attn_logit_softcapping = 0"},
		},
		{
			// NaN needs its own case: v <= 0 is false for it, so without the IsNaN clause the
			// value loads and every score becomes NaN at the first cap.
			name: "NaN attention softcap",
			mutate: func(c *tinyConfig) []kv {
				return append(c.kvs(), kv{"llama.attn_logit_softcapping", f32Val(float32(math.NaN()))})
			},
			want:    "must be a finite positive number",
			wantAll: []string{"NaN"},
		},
		{
			name: "infinite final softcap",
			mutate: func(c *tinyConfig) []kv {
				return append(c.kvs(), kv{"llama.final_logit_softcapping", f32Val(float32(math.Inf(1)))})
			},
			want:    "must be a finite positive number",
			wantAll: []string{"+Inf"},
		},
		{
			name: "hidden not divisible by heads",
			mutate: func(c *tinyConfig) []kv {
				return replaceKey(c.kvs(), "llama.attention.head_count", u32Val(3))
			},
			want: "not divisible",
			// hidden=8, heads=3.
			wantAll: []string{"8", "3"},
		},
		{
			// The same hazard one line above: embedding_length % head_count with a zero
			// divisor. It is caught by the shared positivity check in get rather than by a
			// guard written for it, which is why it is worth a case of its own -- the
			// protection is a property of a helper two hundred lines away, and a later edit
			// that reads this key directly would remove it without touching anything here.
			// Measured: with head_count 0, LoadConfig returns
			// "llama.attention.head_count = 0, must be positive" and does not panic.
			name: "zero heads",
			mutate: func(c *tinyConfig) []kv {
				return replaceKey(c.kvs(), "llama.attention.head_count", u32Val(0))
			},
			want: "must be positive",
			// The key and the value, so a reader can tell which of several positivity
			// messages fired.
			wantAll: []string{"head_count", "0"},
		},
		{
			// Zero is not merely invalid, it is the value the divisibility check two lines
			// below would divide by: without this guard, head_count % 0 panics rather than
			// returning an error. A file that writes the key with zero is the shape this
			// catches, and it is not hypothetical -- a converter that defaults the key
			// without reading it produces exactly that.
			name: "zero kv heads",
			mutate: func(c *tinyConfig) []kv {
				return replaceKey(c.kvs(), "llama.attention.head_count_kv", u32Val(0))
			},
			want: "must be positive",
		},
		{
			name: "kv heads not dividing heads",
			mutate: func(c *tinyConfig) []kv {
				return replaceKey(c.kvs(), "llama.attention.head_count_kv", u32Val(3))
			},
			want: "not divisible",
			// heads=2, kv heads=3.
			wantAll: []string{"2", "3"},
		},
		{
			name: "rope dim larger than head dim",
			mutate: func(c *tinyConfig) []kv {
				return replaceKey(c.kvs(), "llama.rope.dimension_count", u32Val(6))
			},
			want: "outside",
			// The value asked for and the head dimension it must not exceed: 6 and 4.
			wantAll: []string{"6", "4"},
		},
		{
			name: "odd rope dim",
			mutate: func(c *tinyConfig) []kv {
				return replaceKey(c.kvs(), "llama.rope.dimension_count", u32Val(3))
			},
			want:    "odd",
			wantAll: []string{"3"},
		},
		{
			name: "non-positive rope base",
			mutate: func(c *tinyConfig) []kv {
				return append(c.kvs(), kv{"llama.rope.freq_base", f32Val(0)})
			},
			want:    "must be a finite positive number",
			wantAll: []string{"rope.freq_base 0"},
		},
		{
			// "v <= 0" is false for NaN, so this used to load and make every cos and sin
			// past position 0 NaN. The exponent's base was the NaN itself.
			name: "NaN rope base",
			mutate: func(c *tinyConfig) []kv {
				return append(c.kvs(), kv{"llama.rope.freq_base", f32Val(float32(math.NaN()))})
			},
			want:    "must be a finite positive number",
			wantAll: []string{"NaN"},
		},
		{
			// The quieter half: +Inf does not produce NaN, it collapses every frequency to
			// 1, so the rotation stops telling positions apart and nothing reports it.
			name: "infinite rope base",
			mutate: func(c *tinyConfig) []kv {
				return append(c.kvs(), kv{"llama.rope.freq_base", f32Val(float32(math.Inf(1)))})
			},
			want:    "must be a finite positive number",
			wantAll: []string{"+Inf"},
		},
		{
			// The old check was "ok && v > 0", so every unusable value silently became
			// the default 1: the model ran at positions the header did not describe.
			name: "NaN rope scale",
			mutate: func(c *tinyConfig) []kv {
				return append(c.kvs(), kv{"llama.rope.scale_linear", f32Val(float32(math.NaN()))})
			},
			want:    "is not a finite number",
			wantAll: []string{"NaN"},
		},
		{
			// +Inf passed the old check and poisoned every position, including 0:
			// the angle is +Inf and math.Cos(+Inf) is NaN.
			name: "infinite rope scale",
			mutate: func(c *tinyConfig) []kv {
				return append(c.kvs(), kv{"llama.rope.scale_linear", f32Val(float32(math.Inf(1)))})
			},
			want:    "is not a finite number",
			wantAll: []string{"+Inf"},
		},
		{
			name: "unsupported rope scaling",
			mutate: func(c *tinyConfig) []kv {
				return append(c.kvs(), kv{"llama.rope.scaling.type", strVal("yarn")})
			},
			want:    "unsupported rope scaling",
			wantAll: []string{`"yarn"`},
		},
		{
			name: "non-positive epsilon",
			mutate: func(c *tinyConfig) []kv {
				return replaceKey(c.kvs(), "llama.attention.layer_norm_rms_epsilon", f32Val(0))
			},
			want:    "must be a finite positive number",
			wantAll: []string{"attention.layer_norm_rms_epsilon 0"},
		},
		{
			// Same gap as the rope base: a NaN epsilon is not "<=" anything, so the norm
			// divided by it and every output became NaN.
			name: "NaN epsilon",
			mutate: func(c *tinyConfig) []kv {
				return replaceKey(c.kvs(), "llama.attention.layer_norm_rms_epsilon",
					f32Val(float32(math.NaN())))
			},
			want:    "must be a finite positive number",
			wantAll: []string{"NaN"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			c := defaultTiny()
			kvs := tc.mutate(&c)
			f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
			if err != nil {
				t.Fatalf("Read: %v", err)
			}
			_, err = LoadConfig(f)
			if err == nil {
				t.Fatal("LoadConfig succeeded, want an error")
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Errorf("error = %v, want it to mention %q", err, tc.want)
			}
			for _, w := range tc.wantAll {
				if !strings.Contains(err.Error(), w) {
					t.Errorf("error = %v, want it to state %q", err, w)
				}
			}
		})
	}
}

func TestLoadConfigRejectsBadTensorShapes(t *testing.T) {
	// A model whose metadata is self-consistent but whose tensors disagree must
	// be rejected at load time, naming the tensor. Catching it in the forward
	// pass would show up as a slice-bounds panic with no context.
	c := defaultTiny()
	tensors := c.tensors()
	for i := range tensors {
		if tensors[i].Name == "blk.0.attn_q.weight" {
			tensors[i].Dims = []uint64{8, 5}
		}
	}
	f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), tensors, nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	_, err = LoadConfig(f)
	if err == nil {
		t.Fatal("LoadConfig succeeded with a wrong attn_q shape")
	}
	if !strings.Contains(err.Error(), "attn_q.weight") {
		t.Errorf("error = %v, want it to name the tensor", err)
	}
}

func TestLoadConfigRejectsMissingTensor(t *testing.T) {
	c := defaultTiny()
	tensors := c.tensors()[:0]
	for _, ti := range c.tensors() {
		if ti.Name != "blk.1.ffn_down.weight" {
			tensors = append(tensors, ti)
		}
	}
	f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), tensors, nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	_, err = LoadConfig(f)
	if err == nil {
		t.Fatal("LoadConfig succeeded with a missing tensor")
	}
	if !strings.Contains(err.Error(), "blk.1.ffn_down.weight") {
		t.Errorf("error = %v, want it to name the missing tensor", err)
	}
}

func removeKey(kvs []kv, key string) []kv {
	out := kvs[:0:0]
	for _, e := range kvs {
		if e.key != key {
			out = append(out, e)
		}
	}
	return out
}

func replaceKey(kvs []kv, key string, val gguf.Value) []kv {
	out := append([]kv(nil), kvs...)
	for i := range out {
		if out[i].key == key {
			out[i].val = val
		}
	}
	return out
}

func TestConfigString(t *testing.T) {
	cfg := testConfig()
	s := cfg.String()
	// The summary is what a user sees first; it must carry the numbers that
	// explain the model's cost.
	for _, want := range []string{"llama", "8 hidden", "2 heads", "16"} {
		if !strings.Contains(s, want) {
			t.Errorf("String() = %q, missing %q", s, want)
		}
	}
}

// buildTinyWeights writes a complete tiny model to disk with deterministic
// weights, so the forward pass can be tested without a downloaded checkpoint.
func buildTinyWeights(t *testing.T, c tinyConfig) string {
	t.Helper()

	var data []byte
	next := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			// Small deterministic values: large enough to exercise the math,
			// small enough that a 2-layer model does not saturate.
			out[i] = float32((i%17)-8) / 64
		}
		data = appendFloat32s(data, out)
		return out
	}

	// Lay out tensors in the same order as the directory below.
	tensors := c.tensors()
	offset := 0
	dir := make([]gguf.TensorInfo, len(tensors))
	for i, ti := range tensors {
		dir[i] = ti
		dir[i].Offset = uint64(offset)
		dir[i].Type = gguf.F32
		n := int64(1)
		for _, d := range ti.Dims {
			n *= int64(d)
		}
		// Values a test chose override the shared sequence, so a NaN or a specific factor
		// reaches the loader unchanged. The sequence would otherwise make every tensor
		// well-formed and every value arbitrary.
		if ti.Name == "rope_freqs.weight" && c.ropeFreqs != nil {
			data = appendFloat32s(data, c.ropeFreqs)
			offset += int(n) * 4
			continue
		}
		next(int(n))
		offset += int(n) * 4
	}

	path := t.TempDir() + "/tiny.gguf"
	if err := os.WriteFile(path, buildFile(c.kvs(), dir, data), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func appendFloat32s(dst []byte, vals []float32) []byte {
	for _, v := range vals {
		var tmp [4]byte
		binary.LittleEndian.PutUint32(tmp[:], math.Float32bits(v))
		dst = append(dst, tmp[:]...)
	}
	return dst
}

func TestForwardTinyModel(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	cache, err := NewKVCache(cfg, c.ctx)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}

	logits, err := m.Forward(cache, 0, 0)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	if len(logits) != cfg.VocabSize {
		t.Fatalf("logits = %d, want %d", len(logits), cfg.VocabSize)
	}
	for i, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("logit[%d] = %v, want a finite number", i, v)
		}
	}
	if got := cache.Len(); got != 1 {
		t.Errorf("cache len = %d, want 1", got)
	}
}

func TestForwardRejectsBadArguments(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	cache, err := NewKVCache(cfg, 4)
	if err != nil {
		t.Fatal(err)
	}

	// Each case asserts its phrase, not just the failure: the three checks are adjacent, so a
	// refactor that merged two of them -- or reordered them so the wrong one fires -- would
	// leave "Forward refused it" true for a different reason than the case is named for.
	for _, c := range []struct {
		name   string
		token  int
		pos    int
		phrase string
	}{
		{"a token past the vocabulary", cfg.VocabSize, 0, "outside the vocabulary"},
		{"a negative token", -1, 0, "outside the vocabulary"},
		{"a position past the cache", 0, 4, "outside the cache"},
		{"a position ahead of the cache length", 0, 2, "cache holds"},
	} {
		_, err := m.Forward(cache, c.token, c.pos)
		if err == nil {
			t.Errorf("Forward accepted %s", c.name)
			continue
		}
		if !strings.Contains(err.Error(), c.phrase) {
			t.Errorf("Forward(%d, %d) said %q, want it to report %q -- %s should be refused "+
				"by that check and not by a neighbour", c.token, c.pos, err, c.phrase, c.name)
		}
	}
}

func TestForwardSequence(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	cache, err := NewKVCache(cfg, 8)
	if err != nil {
		t.Fatal(err)
	}
	tokens := []int{0, 1, 2, 3}
	for pos, tok := range tokens {
		if _, err := m.Forward(cache, tok, pos); err != nil {
			t.Fatalf("Forward(%d, %d): %v", tok, pos, err)
		}
	}
	if got := cache.Len(); got != len(tokens) {
		t.Errorf("cache len = %d, want %d", got, len(tokens))
	}

	// Forward returns a buffer the model owns, so the comparison needs its own
	// copy: the next call overwrites the returned slice.
	withPrefix := append([]float32(nil), m.logits...)

	// The last position's logits must differ from what a context-free pass
	// would give, which proves attention reads the cache.
	solo, err := NewKVCache(cfg, 8)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Forward(solo, tokens[len(tokens)-1], 0); err != nil {
		t.Fatal(err)
	}
	identical := true
	for i := range withPrefix {
		if m.logits[i] != withPrefix[i] {
			identical = false
			break
		}
	}
	if identical {
		t.Error("logits are unchanged by the prefix; attention ignores the cache")
	}
}

func TestForwardIsDeterministic(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()

	run := func() []float32 {
		cache, err := NewKVCache(cfg, 4)
		if err != nil {
			t.Fatal(err)
		}
		var last []float32
		for pos, tok := range []int{0, 1, 2} {
			last, err = m.Forward(cache, tok, pos)
			if err != nil {
				t.Fatal(err)
			}
		}
		return append([]float32(nil), last...)
	}
	a, b := run(), run()
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("logit[%d] = %v then %v; the forward pass is not deterministic", i, a[i], b[i])
		}
	}
}

func TestGreedySampler(t *testing.T) {
	logits := []float32{-1, 5, 3, 5, 0}
	// Ties resolve to the first maximum, which keeps output reproducible.
	if got := (Greedy{}).Next(logits); got != 1 {
		t.Errorf("Greedy.Next = %d, want 1", got)
	}
	// A NaN must not win.
	if got := (Greedy{}).Next([]float32{1, float32(math.NaN()), 2}); got != 2 {
		t.Errorf("Greedy.Next with a NaN = %d, want 2", got)
	}
}

func TestTemperatureZeroIsGreedy(t *testing.T) {
	logits := []float32{1, 9, 2}
	s := Temperature{Temp: 0, NextFloat: func() float64 { return 0.99 }}
	if got := s.Next(logits); got != 1 {
		t.Errorf("Temperature{0}.Next = %d, want the greedy choice 1", got)
	}
}

func TestTemperatureTopKRespected(t *testing.T) {
	// With top-k 1 the sampler has only one candidate, so the result is the
	// argmax regardless of the random draw.
	logits := []float32{1, 9, 2, 3}
	for _, r := range []float64{0, 0.5, 0.999} {
		s := Temperature{Temp: 1, TopK: 1, NextFloat: func() float64 { return r }}
		if got := s.Next(logits); got != 1 {
			t.Errorf("r=%v: Next = %d, want 1", r, got)
		}
	}
}

// TestGenerateWithAZeroBudgetGeneratesNothing covers the value one below the rejected one.
//
// MaxTokens is a budget, so zero means "none" and has to return the prompt with a nil error --
// the server and the CLI both serve an explicit zero that way. The guard is `opts.MaxTokens < 0`,
// and as `<= 0` that request is refused with "negative max tokens (0)": measured 2026-12-10, the
// prompt came back for a zero budget and the call failed after the flip. Both halves are asserted
// together, so the guard cannot be satisfied by accepting every budget.
func TestGenerateWithAZeroBudgetGeneratesNothing(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cache, err := NewKVCache(m.Config(), 32)
	if err != nil {
		t.Fatal(err)
	}

	out, err := m.Generate(cache, []int32{0}, Greedy{}, GenerateOptions{MaxTokens: 0})
	if err != nil {
		t.Fatalf("a zero budget was refused: %v", err)
	}
	if len(out) != 1 || out[0] != 0 {
		t.Errorf("a zero budget returned %v, want just the prompt [0]", out)
	}

	// A negative budget is the mistake the guard is for, and the message names it.
	if _, err := m.Generate(cache, []int32{0}, Greedy{}, GenerateOptions{MaxTokens: -1}); err == nil {
		t.Error("a negative budget was accepted")
	} else if !strings.Contains(err.Error(), "-1") {
		t.Errorf("error %q does not name the budget it refused", err)
	}
}

func TestGenerateStopsAtMaxTokens(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	cache, err := NewKVCache(cfg, 32)
	if err != nil {
		t.Fatal(err)
	}
	out, err := m.Generate(cache, []int32{0}, Greedy{}, GenerateOptions{MaxTokens: 5})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	// The prompt plus at most MaxTokens; EOS may cut it short.
	if len(out) > 6 {
		t.Errorf("Generate produced %d tokens, want at most 6", len(out))
	}
	if len(out) == 0 || out[0] != 0 {
		t.Errorf("Generate output does not start with the prompt: %v", out)
	}
}

func TestGenerateRejectsEmptyPrompt(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cache, err := NewKVCache(m.Config(), 8)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Generate(cache, nil, Greedy{}, GenerateOptions{MaxTokens: 1}); err == nil {
		t.Error("Generate accepted an empty prompt")
	}
}

// TestGenerateWithAHugeBudgetIsBoundedByTheCache covers the preallocation in Generate.
//
// out was sized len(prompt)+MaxTokens before the loop, and the loop stops at cache.Cap(); so a
// budget the cache cannot hold still asked make for it. `orbix run --max-tokens <large>` passes
// the flag straight through, and with the fixture's 64-position cache a budget near MaxInt made
// makeslice panic with "cap out of range" before a single token was decoded. The reservation is
// now clamped to the room the cache has, and the result is the same as any budget past the
// window: it stops at the cache limit.
func TestGenerateWithAHugeBudgetIsBoundedByTheCache(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	cache, err := NewKVCache(cfg, 16)
	if err != nil {
		t.Fatal(err)
	}
	// The budget is the largest int, so len(prompt)+MaxTokens would overflow too if it were
	// still computed; both the overflow and the impossible allocation are what this pins.
	out, err := m.Generate(cache, []int32{0}, Greedy{}, GenerateOptions{MaxTokens: math.MaxInt})
	if err != nil {
		t.Fatalf("Generate with a MaxInt budget: %v", err)
	}
	if len(out) != cache.Cap() {
		t.Errorf("Generate produced %d tokens with a %d-position cache, want %d",
			len(out), cache.Cap(), cache.Cap())
	}
}

func TestGenerateStopsAtContextLimit(t *testing.T) {
	c := defaultTiny()
	path := buildTinyWeights(t, c)
	m, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := m.Config()
	// A cache only large enough for the prompt and three more tokens.
	cache, err := NewKVCache(cfg, 4)
	if err != nil {
		t.Fatal(err)
	}
	out, err := m.Generate(cache, []int32{0}, Greedy{}, GenerateOptions{MaxTokens: 100})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if len(out) > 4 {
		t.Errorf("Generate produced %d tokens with a 4-position cache", len(out))
	}
}

func TestLoadConfigMistral(t *testing.T) {
	// Mistral is Llama's architecture with a sliding window and a different
	// tokenizer: same rotation, no attention biases. Registering it with Qwen2's
	// rotation would produce fluent text with the wrong numbers.
	c := defaultTiny()
	kvs := c.kvs()
	for i := range kvs {
		if kvs[i].key == "general.architecture" {
			kvs[i].val = strVal("mistral")
			continue
		}
		if after, ok := strings.CutPrefix(kvs[i].key, "llama."); ok {
			kvs[i].key = "mistral." + after
		}
	}
	kvs = append(kvs, kv{"mistral.attention.sliding_window", u32Val(4)})

	f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	cfg, err := LoadConfig(f)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.Arch != "mistral" {
		t.Errorf("Arch = %q, want mistral", cfg.Arch)
	}
	if cfg.RopeLayout != RopeNormal {
		t.Errorf("RopeLayout = %v, want RopeNormal", cfg.RopeLayout)
	}
	if cfg.AttnBias {
		t.Error("AttnBias = true; Mistral has no attention biases")
	}
	if cfg.WindowLen != 4 {
		t.Errorf("WindowLen = %d, want 4", cfg.WindowLen)
	}
}

func TestLoadConfigWindowLenDefaultsToUnbounded(t *testing.T) {
	// A model that omits sliding_window attends over its whole context. Reading the
	// absence as zero and then trimming to zero positions would leave attention with
	// nothing to look at.
	f := parseTiny(t, defaultTiny())
	cfg, err := LoadConfig(f)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.WindowLen != 0 {
		t.Errorf("WindowLen = %d, want 0 (unbounded)", cfg.WindowLen)
	}
}

func TestLoadConfigWindowLenIgnoresZero(t *testing.T) {
	// Published Mistral fine-tunes exist with sliding_window set to 0 to mean "no
	// window", which is the same thing as omitting it.
	c := defaultTiny()
	kvs := append(c.kvs(), kv{"llama.attention.sliding_window", u32Val(0)})
	f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	cfg, err := LoadConfig(f)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.WindowLen != 0 {
		t.Errorf("WindowLen = %d, want 0", cfg.WindowLen)
	}
}

// TestLoadConfigRejectsNegativeWindow covers the negative sliding window that used to be read
// as absent. Get[int] converted the int32 -1 without complaint, and `ok && v > 0` then dropped
// it: a llama file loaded unbounded and a gemma2 file silently got its 4096 default, so the
// window the file declared was never applied and nothing named the key. A negative distance is
// not "no window" (0 is) and is refused with the key and the value.
func TestLoadConfigRejectsNegativeWindow(t *testing.T) {
	for _, arch := range []string{"llama", "gemma2"} {
		t.Run(arch, func(t *testing.T) {
			c := defaultTiny()
			kvs := c.kvs()
			if arch == "gemma2" {
				for i := range kvs {
					if kvs[i].key == "general.architecture" {
						kvs[i].val = strVal("gemma2")
						continue
					}
					if rest, ok := strings.CutPrefix(kvs[i].key, "llama."); ok {
						kvs[i].key = "gemma2." + rest
					}
				}
			}
			for _, n := range []int64{-1, -4096} {
				t.Run(strconv.FormatInt(n, 10), func(t *testing.T) {
					kvs := append(append([]kv(nil), kvs...),
						kv{arch + ".attention.sliding_window", gguf.Value{Type: gguf.TypeInt32, Int: n}})
					f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
					if err != nil {
						t.Fatalf("Read: %v", err)
					}
					_, err = LoadConfig(f)
					if err == nil {
						t.Fatalf("LoadConfig accepted %s.attention.sliding_window = %d", arch, n)
					}
					for _, want := range []string{arch + ".attention.sliding_window", strconv.FormatInt(n, 10)} {
						if !strings.Contains(err.Error(), want) {
							t.Errorf("error %q does not name %q", err, want)
						}
					}
				})
			}
		})
	}
}

// TestBlockCountIsBoundedByTensorCount covers a header whose layer count is far larger than the
// file can possibly contain.
//
// Every layer contributes at least one tensor, so a block count above the file's tensor count
// cannot be satisfied -- and finding that out the obvious way is expensive: LoadConfig builds an
// expectation list with a handful of strings per layer, so a header claiming 2^30 layers spends
// minutes and gigabytes before the first missing-tensor error is reachable. Measured before the
// bound was added: the call had not returned after 60 seconds. After it: 10ms, naming both numbers.
//
// A corrupted download produces this, which is why the header is not assumed honest.
func TestBlockCountIsBoundedByTensorCount(t *testing.T) {
	// A file whose block count is far beyond its tensor count. The tensors are the tiny
	// fixture's, so the mismatch is the only thing wrong with it.
	c := tinyConfig{hidden: 8, layers: 1 << 20, heads: 2, kvHeads: 2, ffn: 16, ctx: 64, vocab: 8}
	f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), tinyConfig{hidden: 8, layers: 1, heads: 2, kvHeads: 2, ffn: 16, ctx: 64, vocab: 8}.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if n := f.TensorCount(); n >= c.layers {
		t.Fatalf("fixture has %d tensors, not fewer than %d layers", n, c.layers)
	}
	_, err = LoadConfig(f)
	if err == nil {
		t.Fatal("a block count larger than the tensor count was accepted")
	}
	if !strings.Contains(err.Error(), "block_count") {
		t.Errorf("error %q does not name block_count", err)
	}
	// Both numbers belong in the message: the declared count alone does not tell a user that the
	// file is short, which is the part that says the download is bad.
	if !strings.Contains(err.Error(), "tensors") {
		t.Errorf("error %q does not say how many tensors the file holds", err)
	}
}

// TestConfigRejectsUnreadableIntegerMetadata covers the optional and required integer keys
// whose Get[int] lookup used to treat "present but wrong type" or "too large for int" the same
// as "absent". A string value or a uint64 above MaxInt then silently fell back to a derived
// default or was ignored, so a corrupt file loaded as a different model instead of failing at
// the key that was wrong. The error names the key, the type and the value.
func TestConfigRejectsUnreadableIntegerMetadata(t *testing.T) {
	c := defaultTiny()
	exists := func(key string) bool {
		for _, e := range c.kvs() {
			if e.key == key {
				return true
			}
		}
		return false
	}
	cases := []struct {
		name  string
		key   string
		value gguf.Value
	}{
		{"required dimension as string", "llama.embedding_length", strVal("eight")},
		{"kv heads as string", "llama.attention.head_count_kv", strVal("two")},
		{"key length as string", "llama.attention.key_length", strVal("four")},
		{"value length as string", "llama.attention.value_length", strVal("four")},
		{"rope dim as string", "llama.rope.dimension_count", strVal("four")},
		{"rope dim too large for int", "llama.rope.dimension_count",
			gguf.Value{Type: gguf.TypeUint64, Uint: 1 << 63}},
		{"expert count as string", "llama.expert_count", strVal("four")},
		{"expert used count as string", "llama.expert_used_count", strVal("two")},
		{"sliding window as string", "llama.attention.sliding_window", strVal("large")},
		{"sliding pattern as string", "llama.attention.sliding_window_pattern", strVal("alternating")},
		{"rope base as string", "llama.rope.freq_base", strVal("big")},
		{"rope scale as string", "llama.rope.scale_linear", strVal("half")},
		{"norm epsilon as string", "llama.attention.layer_norm_rms_epsilon", strVal("tiny")},
		{"attention softcap as string", "llama.attn_logit_softcapping", strVal("cap")},
		{"rope scaling type as integer", "llama.rope.scaling.type", u32Val(1)},
		{"eos token id as string", "tokenizer.ggml.eos_token_id", strVal("two")},
		{"bos token id as string", "tokenizer.ggml.bos_token_id", strVal("one")},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			kvs := c.kvs()
			if exists(tc.key) {
				kvs = replaceKey(kvs, tc.key, tc.value)
			} else {
				kvs = append(kvs, kv{tc.key, tc.value})
			}
			f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
			if err != nil {
				t.Fatalf("Read: %v", err)
			}
			_, err = LoadConfig(f)
			if err == nil {
				t.Fatalf("LoadConfig accepted %s = %s", tc.key, tc.value)
			}
			for _, want := range []string{tc.key, tc.value.Type.String(), tc.value.String()} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not name %q", err, want)
				}
			}
		})
	}

	// The unchanged fixture still loads, so the refusals are about the bad values rather than
	// about how the keys are read now.
	f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), c.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if _, err := LoadConfig(f); err != nil {
		t.Fatalf("LoadConfig refused the unchanged fixture: %v", err)
	}

	// A representable value stored as another integer type is still read: Get's numeric
	// conversion is intentional, and this rejects only values that cannot be converted at all.
	kvs := replaceKey(c.kvs(), "llama.attention.head_count_kv",
		gguf.Value{Type: gguf.TypeUint64, Uint: 2})
	f, err = gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if cfg, err := LoadConfig(f); err != nil {
		t.Fatalf("LoadConfig refused a uint64 KV-head count it can convert: %v", err)
	} else if cfg.KVHeads != 2 {
		t.Errorf("KVHeads = %d, want 2", cfg.KVHeads)
	}
}

// TestConfigRejectsWrongTypedName covers general.name present with a non-string value.
//
// LoadConfig read it with Get[string], so a uint32 or array name reported ok=false and the
// config kept its empty Name. The server then fell back to a default model id and nothing said
// the file's name was corrupt; a present key with an unreadable type is an error naming the key,
// its stored type and value and the string the loader wants.
func TestConfigRejectsWrongTypedName(t *testing.T) {
	c := defaultTiny()
	cases := []struct {
		name  string
		value gguf.Value
	}{
		{"uint32", u32Val(7)},
		{"array", gguf.Value{Type: gguf.TypeArray, ElemType: gguf.TypeString,
			Array: []gguf.Value{strVal("tiny")}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			kvs := replaceKey(c.kvs(), "general.name", tc.value)
			f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
			if err != nil {
				t.Fatalf("Read: %v", err)
			}
			_, err = LoadConfig(f)
			if err == nil {
				t.Fatalf("LoadConfig accepted a %s general.name", tc.name)
			}
			for _, want := range []string{"general.name", tc.value.Type.String(), tc.value.String(), "string"} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not name %q", err, want)
				}
			}
		})
	}

	// A missing name keeps its empty default, and a string still loads.
	kvs := removeKey(c.kvs(), "general.name")
	f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if cfg, err := LoadConfig(f); err != nil || cfg.Name != "" {
		t.Errorf("missing general.name = %q, %v; want empty and no error", cfg.Name, err)
	}
	f, err = gguf.Read(bytes.NewReader(buildFile(c.kvs(), c.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if cfg, err := LoadConfig(f); err != nil || cfg.Name != "tiny" {
		t.Errorf("string general.name = %q, %v; want tiny", cfg.Name, err)
	}
}

// TestTokenIDsMustBeValidIndexes covers the eos_token_id and bos_token_id values that
// LoadConfig used to accept unconditionally. The ids are consumed as int32 by Generate and
// the engine, where a negative value means "the file defines no such token"; a present
// uint32 above MaxInt32 truncated to a negative int32 and silently disabled EOS, while a
// literal negative was stored and read the same way. The refusal names the key and the
// value; 0 and IDs outside the vocabulary stay legal, because the package deliberately
// allows a sentinel such as gguftest's NoEOSSentinel.
func TestTokenIDsMustBeValidIndexes(t *testing.T) {
	c := defaultTiny()
	build := func(t *testing.T, key string, v gguf.Value) Config {
		t.Helper()
		kvs := append(c.kvs(), kv{key, v})
		f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		cfg, err := LoadConfig(f)
		if err != nil {
			t.Fatalf("LoadConfig refused %s = %s: %v", key, v, err)
		}
		return cfg
	}

	for _, key := range []string{
		"tokenizer.ggml.eos_token_id",
		"tokenizer.ggml.bos_token_id",
	} {
		t.Run(key, func(t *testing.T) {
			for _, bad := range []gguf.Value{
				{Type: gguf.TypeInt32, Int: -1},
				{Type: gguf.TypeInt32, Int: -8},
				{Type: gguf.TypeUint32, Uint: 1 << 31},
				{Type: gguf.TypeUint32, Uint: 0xFFFFFFFF},
			} {
				kvs := append(c.kvs(), kv{key, bad})
				f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
				if err != nil {
					t.Fatalf("Read: %v", err)
				}
				_, err = LoadConfig(f)
				if err == nil {
					t.Fatalf("LoadConfig accepted %s = %s", key, bad)
				}
				for _, want := range []string{key, bad.String(), strconv.Itoa(math.MaxInt32)} {
					if !strings.Contains(err.Error(), want) {
						t.Errorf("error %q does not name %q", err, want)
					}
				}
			}

			// 0 is a legal token id, and an ID above a small vocabulary is legal too:
			// gguftest's NoEOSSentinel is the searched-for case. MaxInt32 is the inclusive
			// upper bound the int32 conversion allows.
			for _, good := range []gguf.Value{
				{Type: gguf.TypeUint32, Uint: 0},
				{Type: gguf.TypeUint32, Uint: 100},
				{Type: gguf.TypeUint32, Uint: math.MaxInt32},
			} {
				cfg := build(t, key, good)
				want := int(good.Uint)
				got := cfg.EOSID
				if key == "tokenizer.ggml.bos_token_id" {
					got = cfg.BOSID
				}
				if got != want {
					t.Errorf("%s = %d, want %d", key, got, want)
				}
			}

			// An absent key keeps the -1 sentinel.
			kvs := removeKey(c.kvs(), key)
			f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
			if err != nil {
				t.Fatalf("Read: %v", err)
			}
			cfg, err := LoadConfig(f)
			if err != nil {
				t.Fatalf("LoadConfig with %s absent: %v", key, err)
			}
			got := cfg.EOSID
			if key == "tokenizer.ggml.bos_token_id" {
				got = cfg.BOSID
			}
			if got != -1 {
				t.Errorf("absent %s loaded as %d, want -1", key, got)
			}
		})
	}
}

// TestConfigStringVariants covers the two flags Config.String appends.
//
// The summary is the first thing a user reads -- bench and serve both print it -- and it is where
// a model's shape differences are visible. Both variants were unexecuted: TestConfigString checks
// the numbers on one config and asserts nothing about the two trailing fields, so a run whose
// summary said "separate output projection" for a tied model, or omitted the attention bias, would
// have looked correct.
//
// Tied embeddings change what is loaded and how much memory the output projection costs;
// attention bias is the Qwen2 shape and is what separates two models with otherwise identical
// numbers.
func TestConfigStringVariants(t *testing.T) {
	base := testConfig()

	t.Run("separate projection by default", func(t *testing.T) {
		c := base
		c.TiedEmbeddings, c.AttnBias = false, false
		s := c.String()
		if !strings.Contains(s, "separate output projection") {
			t.Errorf("String() = %q, want it to say the projection is separate", s)
		}
		if strings.Contains(s, "tied") {
			t.Errorf("String() = %q, mentions tying for an untied model", s)
		}
		if strings.Contains(s, "attention bias") {
			t.Errorf("String() = %q, mentions bias for a model without one", s)
		}
	})

	t.Run("tied embeddings", func(t *testing.T) {
		c := base
		c.TiedEmbeddings = true
		s := c.String()
		if !strings.Contains(s, "tied embeddings") {
			t.Errorf("String() = %q, want it to say the embeddings are tied", s)
		}
		if strings.Contains(s, "separate output projection") {
			t.Errorf("String() = %q, says both tied and separate", s)
		}
	})

	t.Run("attention bias", func(t *testing.T) {
		c := base
		c.AttnBias = true
		s := c.String()
		if !strings.Contains(s, ", attention bias") {
			t.Errorf("String() = %q, want it to name the attention bias", s)
		}
	})

	// Either softcap alone is enough to describe: the guard is
	// `AttnSoftcap != 0 || FinalSoftcap != 0`, and as `&&` a model that declares only one of
	// them loses the clause entirely -- measured 2026-12-10, an attention softcap of 50 with no
	// final one printed no "softcaps" text at all. The fixture sets neither, so both arms of the
	// conjunction needed their own case.
	t.Run("one softcap is enough to describe", func(t *testing.T) {
		c := base
		c.AttnSoftcap, c.FinalSoftcap = 50, 0
		if s := c.String(); !strings.Contains(s, "softcaps 50/0") {
			t.Errorf("String() = %q, want it to report the attention softcap alone", s)
		}
		c = base
		c.AttnSoftcap, c.FinalSoftcap = 0, 30
		if s := c.String(); !strings.Contains(s, "softcaps 0/30") {
			t.Errorf("String() = %q, want it to report the final softcap alone", s)
		}
	})

	// The window summary counts bounded layers rather than describing a rule, and neither of
	// its two uncommon branches had a case: "no layer bounded" and "N of M layers bounded"
	// both went unexercised, while the fixture's WindowLen of 0 skips the whole block.
	// A model with no window says nothing about one: the block is skipped entirely. `> 0` as
	// `>= 0` enters it, counts zero bounded layers and appends "no layer bounded to 0" -- a
	// configuration mistake that is not there.
	t.Run("no window at all", func(t *testing.T) {
		c := base
		c.WindowLen, c.LocalLayers = 0, nil
		if s := c.String(); strings.Contains(s, "bounded") {
			t.Errorf("String() = %q mentions a window on a model that has none", s)
		}
	})

	t.Run("no layer bounded", func(t *testing.T) {
		// A window declared but every layer marked global: LocalLayers is all false, so
		// windowFor answers 0 for each one. The pair looks like a mistake to a reader, which is
		// why the summary says it out loud.
		c := base
		c.WindowLen = 4096
		c.LocalLayers = []bool{false, false}
		if s := c.String(); !strings.Contains(s, "no layer bounded to 4096") {
			t.Errorf("String() = %q, want it to say no layer is bounded", s)
		}
	})

	t.Run("some layers bounded", func(t *testing.T) {
		// One of two layers local. The count is what a reader checks against the file; a rule
		// like "every second layer" was wrong for exactly this shape.
		c := base
		c.WindowLen = 4096
		c.LocalLayers = []bool{true, false}
		if s := c.String(); !strings.Contains(s, "1 of 2 layers bounded to 4096") {
			t.Errorf("String() = %q, want the 1-of-2 count", s)
		}
	})

	t.Run("every layer bounded", func(t *testing.T) {
		c := base
		c.WindowLen = 4096
		c.LocalLayers = []bool{true, true}
		if s := c.String(); !strings.Contains(s, "every layer bounded to 4096") {
			t.Errorf("String() = %q, want it to say every layer is bounded", s)
		}
	})

	t.Run("both", func(t *testing.T) {
		// The two suffixes are appended in one format string, so the pair has to read correctly
		// too: ", attention bias" after "tied embeddings".
		c := base
		c.TiedEmbeddings, c.AttnBias = true, true
		s := c.String()
		if !strings.Contains(s, "tied embeddings, attention bias") {
			t.Errorf("String() = %q, want the two suffixes adjacent", s)
		}
	})
}

// TestRopeLayoutString covers both names RopeLayout.String can return.
//
// It lands inside Config.String, which bench and serve print, so "normal" printed for a neox
// model would misreport the layout the rope is actually using -- and the two layouts pair
// different dimensions, so the number would explain nothing about the output.
func TestRopeLayoutString(t *testing.T) {
	if got := RopeNormal.String(); got != "normal" {
		t.Errorf("RopeNormal.String() = %q, want normal", got)
	}
	if got := RopeNeox.String(); got != "neox" {
		t.Errorf("RopeNeox.String() = %q, want neox", got)
	}
	// And the value reaches the summary, which is where a reader sees it.
	c := testConfig()
	c.RopeLayout = RopeNeox
	if s := c.String(); !strings.Contains(s, "neox") {
		t.Errorf("String() = %q, want it to name the neox layout", s)
	}
}

// TestLoadConfigRejectsWrongTensorShape covers the two shape checks in Config.validate.
//
// The missing-tensor test next to this one covers the third: a name that is absent entirely.
// A tensor that is present with the wrong shape is the more likely corruption -- a truncated
// conversion, a converter that wrote 7B dimensions into a 1B file -- and neither the dimension
// count nor the dimension values had a test. Downgrading the count check to `<` and the value
// check to `<` both passed the llama and engine suites.
//
// Both failures are worth naming precisely: a loader that accepted a narrow attn_q would run a
// forward pass over a matrix whose width does not match the activation row, which reads the
// wrong memory rather than failing.
func TestLoadConfigRejectsWrongTensorShape(t *testing.T) {
	c := defaultTiny()
	cases := []struct {
		name   string
		mutate func([]gguf.TensorInfo) []gguf.TensorInfo
		want   []string
	}{
		{
			name: "a dimension value is wrong",
			mutate: func(ts []gguf.TensorInfo) []gguf.TensorInfo {
				out := append([]gguf.TensorInfo(nil), ts...)
				for i := range out {
					if out[i].Name == "blk.0.attn_q.weight" {
						// A fresh slice: the helper's dims are shared with the fixture.
						out[i].Dims = []uint64{out[i].Dims[0] + 1, out[i].Dims[1]}
					}
				}
				return out
			},
			want: []string{"blk.0.attn_q.weight", "has shape"},
		},
		{
			name: "the dimension count is wrong",
			mutate: func(ts []gguf.TensorInfo) []gguf.TensorInfo {
				out := append([]gguf.TensorInfo(nil), ts...)
				for i := range out {
					if out[i].Name == "blk.0.attn_q.weight" {
						out[i].Dims = []uint64{out[i].Dims[0], out[i].Dims[1], 1}
					}
				}
				return out
			},
			want: []string{"blk.0.attn_q.weight", "dims"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), tc.mutate(c.tensors()), nil)))
			if err != nil {
				t.Fatalf("Read: %v", err)
			}
			_, err = LoadConfig(f)
			if err == nil {
				t.Fatal("LoadConfig accepted a tensor with the wrong shape")
			}
			for _, w := range tc.want {
				if !strings.Contains(err.Error(), w) {
					t.Errorf("error %q does not mention %q", err, w)
				}
			}
		})
	}
}

// TestBlockCountBoundaryIsTheTensorCount pins the comparison, not just the refusal.
//
// The existing test uses 1<<20 layers against a handful of tensors, which any threshold in that
// neighbourhood catches -- doubling the bound to TensorCount()*2 passed the whole llama and
// engine suites. The boundary only matters where the two differ: a file whose block count is
// just past its tensor count.
//
// At exactly TensorCount() layers the guard must NOT fire, because the count is satisfiable in
// principle and the per-tensor check is what reports the real problem; at one past it the guard
// must fire, and before allocating the expectation list. The allocation is the reason the guard
// exists -- building the list for a header claiming 2^30 layers spends minutes and gigabytes
// before the first missing-tensor error can be produced.
func TestBlockCountBoundaryIsTheTensorCount(t *testing.T) {
	// Five tensors: two global weight tensors plus a couple of unrelated names, so the file
	// declares no block tensors at all and every single-layer expectation is missing.
	tensors := []gguf.TensorInfo{
		{Name: "token_embd.weight", Dims: []uint64{8, 8}, Type: gguf.F32},
		{Name: "output_norm.weight", Dims: []uint64{8}, Type: gguf.F32},
		{Name: "output.weight", Dims: []uint64{8, 8}, Type: gguf.F32},
		{Name: "unrelated_a", Dims: []uint64{8}, Type: gguf.F32},
		{Name: "unrelated_b", Dims: []uint64{8}, Type: gguf.F32},
	}
	const count = 5

	load := func(layers int) error {
		t.Helper()
		c := tinyConfig{hidden: 8, layers: layers, heads: 2, kvHeads: 2, ffn: 16, ctx: 64, vocab: 8}
		f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), tensors, nil)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		if got := f.TensorCount(); got != count {
			t.Fatalf("fixture has %d tensors, want %d", got, count)
		}
		_, err = LoadConfig(f)
		return err
	}

	// Equal to the tensor count: the bound does not fire, so the failure is the per-tensor
	// check naming a block tensor.
	err := load(count)
	if err == nil {
		t.Fatal("a file with no block tensors was accepted")
	}
	if strings.Contains(err.Error(), "block_count") {
		t.Errorf("at exactly %d layers the block_count guard fired: %v", count, err)
	}
	if !strings.Contains(err.Error(), "missing tensor") {
		t.Errorf("error %q is not the missing-tensor report the guard is meant to leave room for", err)
	}

	// One past it: the guard fires, and does so before asking for any block tensor.
	err = load(count + 1)
	if err == nil {
		t.Fatal("a block count larger than the tensor count was accepted")
	}
	if !strings.Contains(err.Error(), "block_count") {
		t.Errorf("error %q does not name block_count", err)
	}
	// Which number is which, not just that both are present. Swapping the two arguments left the
	// assertion above green, because "block_count" survives the swap and both digits stay in the
	// sentence -- a reader would then be told the file has more tensors than layers.
	if !strings.Contains(err.Error(), "block_count "+strconv.Itoa(count+1)) {
		t.Errorf("error %q does not report %d as the block count", err, count+1)
	}
	if !strings.Contains(err.Error(), strconv.Itoa(count)+" tensors") {
		t.Errorf("error %q does not report %d as the tensor count", err, count)
	}
	if strings.Contains(err.Error(), "missing tensor") {
		t.Errorf("the guard did not run first: %v", err)
	}
}

// TestQwen2WithoutBiasTensorsIsRefused covers the shape check the AttnBias flag drives.
//
// The architecture table says qwen2 has attention bias, so LoadConfig requires the three bias
// tensors. A file that names qwen2 and omits them is not a file this engine can serve -- the
// projections would silently run without vectors the checkpoint was trained with, which changes
// every number and fails nothing.
//
// The missing-tensor test above removes ffn_down.weight, which the arch table requires for every
// architecture; this one is specific to the bias list, and neutering that list's shape checks left
// the suite green.
func TestQwen2WithoutBiasTensorsIsRefused(t *testing.T) {
	// AttnBias false writes a qwen2 file with no bias tensors at all.
	path := gguftest.Model{
		Arch:       "qwen2",
		AttnBias:   false,
		NoEOS:      true,
		ContextLen: 128,
	}.Write(t, t.TempDir())

	_, err := New(path)
	if err == nil {
		t.Fatal("a qwen2 file with no attention bias was accepted")
	}
	if !strings.Contains(err.Error(), "attn_q.bias") {
		t.Errorf("error %q does not name the missing bias tensor", err)
	}

	// The same file with the tensors present loads, so the refusal is about the omission rather
	// than about qwen2 being unsupported.
	ok := gguftest.Model{
		Arch:       "qwen2",
		AttnBias:   true,
		NoEOS:      true,
		ContextLen: 128,
	}.Write(t, t.TempDir())
	if _, err := New(ok); err != nil {
		t.Fatalf("a qwen2 file with attention bias did not load: %v", err)
	}
}

// TestGQABiasWidthsAreCheckedPerTensor covers the k and v bias shapes on a model whose key/value
// heads are fewer than its query heads.
//
// The check requires KVHeads*HeadDim for k and v, Heads*HeadDim for q. With Heads equal to KVHeads
// -- which every other fixture in this package has -- the two constraints are the same, so widening
// the k requirement to the query width changed nothing measurable. A 4-head model with 2 kv heads
// makes the two widths different numbers, and a file whose k bias is the query width has to be
// refused.
func TestGQABiasWidthsAreCheckedPerTensor(t *testing.T) {
	c := tinyConfig{hidden: 16, layers: 1, heads: 4, kvHeads: 2, ffn: 32, ctx: 32, vocab: 11}
	headDim := c.headDim() // 16/4 = 4, so q is 16 wide and k/v are 8 wide.

	// qwen2, because that is the architecture the bias table marks as biased.
	kvs := []kv{{"general.architecture", strVal("qwen2")}, {"general.name", strVal("gqa")}}
	for _, k := range c.kvs()[2:] {
		// Rewrite the llama.<key> prefix on the metadata the config reader looks for.
		name, ok := strings.CutPrefix(k.key, "llama.")
		if !ok {
			t.Fatalf("unexpected key %q", k.key)
		}
		kvs = append(kvs, kv{"qwen2." + name, k.val})
	}

	// Correct widths first, so a refusal below is about the shape.
	good := c.tensors()
	for i := range c.layers {
		p := "blk." + string(rune('0'+i)) + "."
		good = append(good,
			gguf.TensorInfo{Name: p + "attn_q.bias", Dims: []uint64{uint64(c.heads * headDim)}, Type: gguf.F32},
			gguf.TensorInfo{Name: p + "attn_k.bias", Dims: []uint64{uint64(c.kvHeads * headDim)}, Type: gguf.F32},
			gguf.TensorInfo{Name: p + "attn_v.bias", Dims: []uint64{uint64(c.kvHeads * headDim)}, Type: gguf.F32},
		)
	}
	if _, err := LoadConfig(mustParse(t, buildFile(kvs, good, nil))); err != nil {
		t.Fatalf("a GQA file with correct bias widths was refused: %v", err)
	}

	// The k bias widened to the query width: same value count as q, different from what k needs.
	// Only the k tensor changes, so the failure has to be attributed to it.
	wide := append([]gguf.TensorInfo(nil), good...)
	for i := range wide {
		if strings.HasSuffix(wide[i].Name, ".attn_k.bias") {
			wide[i].Dims = []uint64{uint64(c.heads * headDim)}
		}
	}
	_, err := LoadConfig(mustParse(t, buildFile(kvs, wide, nil)))
	if err == nil {
		t.Fatal("a GQA file with a query-width k bias was accepted")
	}
	if !strings.Contains(err.Error(), "attn_k.bias") {
		t.Errorf("error %q does not name the k bias tensor", err)
	}
}

// mustParse reads a built file or fails.
func mustParse(t *testing.T, raw []byte) *gguf.File {
	t.Helper()
	f, err := gguf.Read(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	return f
}

// TestWindowLargerThanTheContextIsAccepted pins what an oversized sliding window does.
//
// sliding_window is unsigned in GGUF, so a file can write it as 0xFFFFFFFF. Get[int] converts
// that to 4294967295 -- it is below MaxInt64, so the overflow guard does not apply -- and the
// loader keeps it rather than clamping. That is deliberate: a window wider than every position
// the model can reach is the same as no window, and trimSpans returns its input unchanged once
// keep >= total.
//
// The alternative, rejecting or clamping, would have to pick a context length to clamp against
// at load time, and the assertion here is that not doing so changes nothing observable.
func TestWindowLargerThanTheContextIsAccepted(t *testing.T) {
	c := defaultTiny()
	kvs := append(c.kvs(), kv{"llama.attention.sliding_window", u32Val(0xFFFFFFFF)})
	f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	cfg, err := LoadConfig(f)
	if err != nil {
		t.Fatalf("LoadConfig refused an oversized window: %v", err)
	}
	if want := int(0xFFFFFFFF); cfg.WindowLen != want {
		t.Errorf("WindowLen = %d, want %d", cfg.WindowLen, want)
	}
	// Larger than any context the fixture declares, which is the property that makes it a
	// no-op rather than a bound.
	if cfg.WindowLen <= cfg.ContextLen {
		t.Errorf("the window (%d) is not larger than the context (%d), so this case does not "+
			"exercise what it claims", cfg.WindowLen, cfg.ContextLen)
	}
}

// TestVocabularyWidthMustFitInAnInt covers a token_embd.weight whose vocabulary dimension is
// larger than an int can hold. The uint64-to-int cast wrapped to a negative VocabSize and the
// config loaded, so every later logits allocation and token check would reason about a negative
// vocabulary instead of the file being refused at load time. The message names the tensor, the
// dimension value and the int limit.
func TestVocabularyWidthMustFitInAnInt(t *testing.T) {
	c := defaultTiny()
	tensors := c.tensors()
	const width = uint64(1) << 63 // above MaxInt on every target, and not the zero-width case
	for i := range tensors {
		if tensors[i].Name == "token_embd.weight" || tensors[i].Name == "output.weight" {
			tensors[i].Dims = []uint64{uint64(c.hidden), width}
		}
	}
	f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), tensors, nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	_, err = LoadConfig(f)
	if err == nil {
		t.Fatal("LoadConfig accepted a vocabulary width that overflows int")
	}
	for _, want := range []string{
		"token_embd.weight",
		"9223372036854775808",
		strconv.FormatUint(uint64(math.MaxInt), 10),
	} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not name %q", err, want)
		}
	}
}

// TestLoadConfigRejectsBadEmbeddingShape covers the two checks on token_embd.weight.
//
// The embedding table is the one tensor whose shape the config file itself determines, so a
// disagreement means the metadata and the weights came from different models. Both messages carry
// numbers -- how many dimensions were found, how long a row is, and what was expected -- and neither
// had a test: the existing shape test corrupts attn_q instead.
//
// Catching this at load time keeps the failure here. In the forward pass it surfaces as a
// slice-bounds panic inside a matmul, which names nothing.
func TestLoadConfigRejectsBadEmbeddingShape(t *testing.T) {
	t.Run("wrong number of dimensions", func(t *testing.T) {
		c := defaultTiny()
		tensors := c.tensors()
		for i := range tensors {
			if tensors[i].Name == "token_embd.weight" {
				// A vector instead of a matrix.
				tensors[i].Dims = []uint64{uint64(c.vocab)}
			}
		}
		f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), tensors, nil)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		_, err = LoadConfig(f)
		if err == nil {
			t.Fatal("LoadConfig accepted a one-dimensional token_embd.weight")
		}
		if !strings.Contains(err.Error(), "token_embd.weight") {
			t.Errorf("error = %v, want it to name the tensor", err)
		}
		// Both the count found and the count expected.
		for _, want := range []string{"1", "2"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error = %v, want it to state %q", err, want)
			}
		}
	})

	t.Run("wrong row length", func(t *testing.T) {
		c := defaultTiny()
		tensors := c.tensors()
		for i := range tensors {
			if tensors[i].Name == "token_embd.weight" {
				// Two-dimensional, but the rows are one wider than embedding_length. The shape is
				// [hidden, vocab], which is what the fixture writes at its own definition.
				tensors[i].Dims = []uint64{uint64(c.hidden + 1), uint64(c.vocab)}
			}
		}
		f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), tensors, nil)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		_, err = LoadConfig(f)
		if err == nil {
			t.Fatal("LoadConfig accepted a token_embd.weight with the wrong row length")
		}
		// The row found and the embedding_length it must equal, each where the message says it
		// goes. Checking only that both numbers appear cannot tell the two apart: swapping the
		// arguments left the assertion green, because "1" and "2" are both still present.
		found, want := strconv.Itoa(c.hidden+1), strconv.Itoa(c.hidden)
		if !strings.Contains(err.Error(), "row length "+found) {
			t.Errorf("error = %v, want it to report %s as the row length that was found", err, found)
		}
		if !strings.Contains(err.Error(), "want embedding_length "+want) {
			t.Errorf("error = %v, want it to report %s as the length expected", err, want)
		}
	})
}

// TestLoadConfigRejectsWrongDimensionCount covers the generic shape check's dims message.
//
// The check runs over every tensor whose shape the config expects, and it distinguishes two
// failures: a tensor with the wrong number of dimensions, and one with the right count but the wrong
// extent. The second is covered by the attn_q case; the first had no test, so its message -- which
// prints the dimensions actually found and the count expected -- could lose both without a failure.
//
// The shapes are hard to read at a glance, which is the reason to print them: an error naming only
// the tensor leaves its reader comparing two lists by hand.
func TestLoadConfigRejectsWrongDimensionCount(t *testing.T) {
	c := defaultTiny()
	tensors := c.tensors()
	for i := range tensors {
		if tensors[i].Name == "blk.0.attn_q.weight" {
			// Three dimensions where the weight matrix has two.
			tensors[i].Dims = []uint64{8, 5, 3}
		}
	}
	f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), tensors, nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	_, err = LoadConfig(f)
	if err == nil {
		t.Fatal("LoadConfig accepted a three-dimensional attn_q.weight")
	}
	if !strings.Contains(err.Error(), "blk.0.attn_q.weight") {
		t.Errorf("error = %v, want it to name the tensor", err)
	}
	// The count found, the dims themselves, and the count expected.
	if !strings.Contains(err.Error(), "3 dims") {
		t.Errorf("error = %v, want it to state the 3 dims found", err)
	}
	if !strings.Contains(err.Error(), "want 2") {
		t.Errorf("error = %v, want it to state the 2 expected", err)
	}
	if !strings.Contains(err.Error(), "[8 5 3]") {
		t.Errorf("error = %v, want it to print the dims it found", err)
	}
}

// TestLoadConfigReadsRopeBaseAndScale covers the two rope fields that override a default.
//
// Both were unread: the value from the metadata was assigned to a field no test ever populated from a
// file, so dropping either assignment changed nothing observable. The rope tests set the struct field
// directly, which tests the rotation and not the reading.
//
// The defaults are the other half: 10000 and 1 are what a model without the keys gets, and they are
// assigned before the lookup rather than after, so a merge bug would leave them unset instead.
func TestLoadConfigReadsRopeBaseAndScale(t *testing.T) {
	t.Run("values from the file", func(t *testing.T) {
		c := defaultTiny()
		kvs := append(c.kvs(),
			kv{"llama.rope.freq_base", f32Val(500000)},
			kv{"llama.rope.scale_linear", f32Val(4)},
		)
		f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		cfg, err := LoadConfig(f)
		if err != nil {
			t.Fatalf("LoadConfig: %v", err)
		}
		if cfg.RopeBase != 500000 {
			t.Errorf("RopeBase = %v, want the file's 500000", cfg.RopeBase)
		}
		if cfg.RopeScale != 4 {
			t.Errorf("RopeScale = %v, want the file's 4", cfg.RopeScale)
		}
	})

	t.Run("defaults without the keys", func(t *testing.T) {
		c := defaultTiny()
		f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), c.tensors(), nil)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		cfg, err := LoadConfig(f)
		if err != nil {
			t.Fatalf("LoadConfig: %v", err)
		}
		if cfg.RopeBase != 10000 {
			t.Errorf("RopeBase = %v, want the default 10000", cfg.RopeBase)
		}
		if cfg.RopeScale != 1 {
			t.Errorf("RopeScale = %v, want the default 1", cfg.RopeScale)
		}
	})

	t.Run("a non-positive scale keeps the default", func(t *testing.T) {
		// The guard is `ok && v > 0`: a zero or negative scale is ignored rather than refused, since
		// scaling by zero would collapse every position onto one and the schema has no "off" value.
		c := defaultTiny()
		kvs := append(c.kvs(), kv{"llama.rope.scale_linear", f32Val(0)})
		f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		cfg, err := LoadConfig(f)
		if err != nil {
			t.Fatalf("LoadConfig: %v", err)
		}
		if cfg.RopeScale != 1 {
			t.Errorf("RopeScale = %v, want the default 1 for a zero value", cfg.RopeScale)
		}
	})
}

// TestTemperatureTopPBounds pins the two documented no-op values for the nucleus threshold.
//
// TopP's doc says a value of zero or below disables it, and so does one at or above 1,
// "because keeping every candidate is what happens without the limit". Three branches meet
// there -- the nucleus call, the sort that only the nucleus path needs, and the plain walk --
// and nothing tested either end: TopK=1 and Temp=0 had cases, the threshold did not.
//
// The property that has to hold is that no candidate is pruned. It is asserted through the
// draw rather than by inspecting the candidate list, which the sampler does not expose: with
// every candidate still present, a draw near 1 reaches a low-probability token, and with the
// tail pruned it cannot. The draws also cover the case where the limit is implemented by
// falling through to the nucleus path -- nucleus(p=1) keeps all five candidates here, so that
// implementation is correct too, which is why this test asserts the outcome rather than which
// branch produced it.
func TestTemperatureTopPBounds(t *testing.T) {
	logits := []float32{1, 5, 3, 2, 4}
	const argmax = 1

	// The control, and the threshold is chosen for its discrimination rather than its roundness:
	// measured, nucleus(p=0.5) keeps one candidate on these logits and nucleus(p=0.7) keeps two
	// ([1 4], the argmax and the next). A threshold of 0.5 cannot tell a real nucleus from one
	// that always returns a single candidate, which is exactly the regression worth catching.
	real := Temperature{Temp: 1, TopP: 0.7, NextFloat: func() float64 { return 0.5 }}
	if got := real.Next(logits); got != argmax {
		t.Fatalf("TopP=0.7 with a draw of 0.5 returned %d, want the argmax %d", got, argmax)
	}
	// With two candidates kept and a draw past the argmax's share, the second one has to win.
	// A nucleus that kept only the argmax would return it here too.
	real2 := Temperature{Temp: 1, TopP: 0.7, NextFloat: func() float64 { return 0.99 }}
	if got := real2.Next(logits); got == argmax {
		t.Errorf("TopP=0.7 kept only the argmax: a draw of 0.99 still returned %d, so the second "+
			"candidate was pruned", got)
	}

	for _, topP := range []float32{0, -1, 1, 1.5} {
		// A draw of nearly 1 must land on a token the nucleus would have pruned. With the
		// threshold disabled that is reachable; with it applied it is not.
		s := Temperature{Temp: 1, TopP: topP, NextFloat: func() float64 { return 0.999 }}
		got := s.Next(logits)
		if got < 0 || int(got) >= len(logits) {
			t.Errorf("TopP=%v returned %d, outside the candidate range", topP, got)
		}
		if got == argmax {
			t.Errorf("TopP=%v with a draw of 0.999 returned the argmax %d: the tail was pruned, "+
				"so the threshold did not disable itself", topP, got)
		}
	}

	// The other end of the draw, which is a different fact and easy to get wrong: with the
	// limit off the candidates are NOT sorted, so the walk follows index order and a draw near
	// zero returns candidate 0 -- the smallest logit, not the largest. That is the documented
	// behaviour of a disabled limit (the sort exists only for the nucleus path), so this
	// asserts it rather than the argmax. It is also what distinguishes the two no-op values
	// from a pruning threshold: under TopP=0.5 the sort puts the argmax first and a near-zero
	// draw returns it.
	for _, topP := range []float32{0, 1} {
		s := Temperature{Temp: 1, TopP: topP, NextFloat: func() float64 { return 0.0001 }}
		if got := s.Next(logits); got != 0 {
			t.Errorf("TopP=%v with a draw of 0.0001 returned %d, want candidate 0: with the limit "+
				"disabled nothing is sorted, so the walk follows index order", topP, got)
		}
	}
	// The control: the same draw under a real threshold returns the argmax, because the nucleus
	// path sorts first.
	pruned := Temperature{Temp: 1, TopP: 0.7, NextFloat: func() float64 { return 0.0001 }}
	if got := pruned.Next(logits); got != argmax {
		t.Errorf("TopP=0.7 with a draw of 0.0001 returned %d, want the argmax %d", got, argmax)
	}
}

// TestTemperatureTopKOutOfRange covers the two values outside the useful range, both of which
// must fall back to "no limit" rather than reject the request.
//
// The guard is `s.TopK > 0 && s.TopK < len(logits)`, so a TopK at or above the vocabulary size
// keeps every candidate and a non-positive one does too. A slice taken without the second half
// of that comparison would panic on the first, and the CLI passes the flag straight through:
// `--top-k 999999` on a 32k vocabulary is a value a user can type.
func TestTemperatureTopKOutOfRange(t *testing.T) {
	logits := []float32{1, 5, 3, 2, 4}
	for _, topK := range []int{-1, 0, 5, 6, 999999} {
		s := Temperature{Temp: 1, TopK: topK, NextFloat: func() float64 { return 0.5 }}
		got := s.Next(logits)
		if got < 0 || int(got) >= len(logits) {
			t.Errorf("TopK=%d returned %d, outside the vocabulary", topK, got)
		}
	}
	// TopK=1 is the one value that must constrain the result, so it is checked separately to
	// prove the loop above is not passing by accident.
	for _, r := range []float64{0, 0.9, 0.999} {
		s := Temperature{Temp: 1, TopK: 1, NextFloat: func() float64 { return r }}
		if got := s.Next(logits); got != 1 {
			t.Errorf("TopK=1 r=%v returned %d, want the argmax 1", r, got)
		}
	}
}

// TestHugeHeadCountCannotReachTheArithmetic records why kvDim needs no overflow guard.
//
// kvDim() is KVHeads * HeadDim, and an int overflow there would return a negative width --
// measured, Config{KVHeads: MaxInt/2, HeadDim: 4}.kvDim() is -4. The question that matters
// is whether a file can get such a config past LoadConfig, so this walks the checks that
// stand in the way, one at a time, using uint64 metadata to state values beyond uint32.
//
// Four independent checks have to pass before the multiplication is reached, and each one
// names the value it rejected: embedding_length must be divisible by head_count,
// rope.dimension_count must be even and inside (0, head_dim], the tensors' row lengths must
// agree with embedding_length, and head_count_kv must divide head_count. Reaching the
// overflow means satisfying all four at once with values near 2^63, which no consistent
// tensor directory can describe.
//
// The test asserts the refusals rather than the absence of a crash: a future edit that
// removed one of the checks would surface here as a changed message, which is the point at
// which kvDim would start needing its own guard.
func TestHugeHeadCountCannotReachTheArithmetic(t *testing.T) {
	c := defaultTiny()
	dropKey := func(kvs []kv, key string) []kv {
		out := make([]kv, 0, len(kvs))
		for _, e := range kvs {
			if e.key != key {
				out = append(out, e)
			}
		}
		return out
	}
	read := func(t *testing.T, kvs []kv) Config {
		t.Helper()
		f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		cfg, err := LoadConfig(f)
		if err != nil {
			t.Fatalf("LoadConfig: %v", err)
		}
		return cfg
	}

	const huge = uint64(1) << 50

	t.Run("head_count must divide embedding_length", func(t *testing.T) {
		kvs := replaceKey(c.kvs(), "llama.attention.head_count",
			gguf.Value{Type: gguf.TypeUint64, Uint: huge})
		f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		if _, err := LoadConfig(f); err == nil {
			t.Fatal("a head_count that does not divide embedding_length was accepted")
		} else if !strings.Contains(err.Error(), "not divisible") {
			t.Errorf("error %q does not name the divisibility problem", err)
		}
	})

	t.Run("rope dimension must stay even", func(t *testing.T) {
		kvs := dropKey(c.kvs(), "llama.rope.dimension_count")
		kvs = replaceKey(kvs, "llama.embedding_length",
			gguf.Value{Type: gguf.TypeUint64, Uint: huge})
		kvs = replaceKey(kvs, "llama.attention.head_count",
			gguf.Value{Type: gguf.TypeUint64, Uint: huge})
		f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		if _, err := LoadConfig(f); err == nil {
			t.Fatal("head_dim 1 was accepted; rope.dimension_count must be even")
		} else if !strings.Contains(err.Error(), "odd") && !strings.Contains(err.Error(), "divisible") {
			t.Errorf("error %q names neither the odd rope dim nor the divisibility problem", err)
		}
	})

	t.Run("tensor rows must match embedding_length", func(t *testing.T) {
		heads := huge
		kvs := dropKey(c.kvs(), "llama.rope.dimension_count")
		kvs = replaceKey(kvs, "llama.embedding_length",
			gguf.Value{Type: gguf.TypeUint64, Uint: heads * 2})
		kvs = replaceKey(kvs, "llama.attention.head_count",
			gguf.Value{Type: gguf.TypeUint64, Uint: heads})
		f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		if _, err := LoadConfig(f); err == nil {
			t.Fatal("a tensor whose row length disagrees with embedding_length was accepted")
		} else if !strings.Contains(err.Error(), "row length") {
			t.Errorf("error %q does not name the row length", err)
		}
	})

	t.Run("a consistent small model still loads", func(t *testing.T) {
		cfg := read(t, c.kvs())
		if cfg.kvDim() <= 0 {
			t.Errorf("kvDim() = %d on the baseline fixture", cfg.kvDim())
		}
	})
}

// TestMissingEpsilonTakesTheDefault covers the one metadata key LoadConfig supplies rather than
// requires.
//
// Every fixture writes attention.layer_norm_rms_epsilon, so the branch that falls back to 1e-5
// when the key is absent was never taken: changing the default to 1e-9 left the whole package
// green. A checkpoint without the key is unusual but legal -- llama.cpp treats it as optional too
// -- and the value decides how a division guards against a zero RMS, so a wrong default is a
// silent numerical difference rather than a visible failure.
//
// Written as a literal rather than against a constant: the assertion is that the file's absence
// means 1e-5 specifically, which is what llama.cpp's own default is. Comparing against a constant
// renamed from the same place would move with the code and prove nothing.
func TestMissingEpsilonTakesTheDefault(t *testing.T) {
	c := tinyConfig{hidden: 8, layers: 1, heads: 2, kvHeads: 2, ffn: 16, ctx: 64, vocab: 8}
	// Drop the key rather than rewriting it: the branch under test is the absent case, and a
	// zero would take the range check instead.
	var without []kv
	for _, x := range c.kvs() {
		if x.key != "llama.attention.layer_norm_rms_epsilon" {
			without = append(without, x)
		}
	}
	if len(without) != len(c.kvs())-1 {
		t.Fatalf("expected to remove exactly one key, removed %d", len(c.kvs())-len(without))
	}

	f, err := gguf.Read(bytes.NewReader(buildFile(without, c.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	cfg, err := LoadConfig(f)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if want := float32(1e-5); cfg.RMSNormEps != want {
		t.Errorf("RMSNormEps = %v with the key absent, want %v", cfg.RMSNormEps, want)
	}
}

// TestSlidingWindowPatternReachesLocalLayers covers the three ways a file can describe which
// layers are bounded by a sliding window.
//
// localLayers had no test at all: every branch of it was uncovered by the whole repository's
// suite. It decides, layer by layer, whether attention is limited to WindowLen, and a wrong
// answer changes the numbers without changing the shape of the output -- the comment above it
// says as much about the gemma3 branch.
func TestSlidingWindowPatternReachesLocalLayers(t *testing.T) {
	base := tinyConfig{hidden: 8, layers: 4, heads: 2, kvHeads: 2, ffn: 16, ctx: 64, vocab: 8}

	load := func(t *testing.T, extra []kv) (Config, error) {
		t.Helper()
		c := base
		f, err := gguf.Read(bytes.NewReader(buildFile(append(c.kvs(), extra...), c.tensors(), nil)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		return LoadConfig(f)
	}

	t.Run("an explicit pattern is taken as given", func(t *testing.T) {
		// A bool array, which is the form the converters write for a model whose layers do not
		// follow a simple period.
		pattern := gguf.Value{
			Type:     gguf.TypeArray,
			ElemType: gguf.TypeBool,
			Array: []gguf.Value{
				{Type: gguf.TypeBool, Bool: false},
				{Type: gguf.TypeBool, Bool: true},
				{Type: gguf.TypeBool, Bool: false},
				{Type: gguf.TypeBool, Bool: true},
			},
		}
		cfg, err := load(t, []kv{{"llama.attention.sliding_window_pattern", pattern}})
		if err != nil {
			t.Fatalf("LoadConfig: %v", err)
		}
		want := []bool{false, true, false, true}
		if !slices.Equal(cfg.LocalLayers, want) {
			t.Errorf("LocalLayers = %v, want %v", cfg.LocalLayers, want)
		}
	})

	t.Run("a pattern of the wrong length is refused", func(t *testing.T) {
		pattern := gguf.Value{
			Type: gguf.TypeArray, ElemType: gguf.TypeBool,
			Array: []gguf.Value{{Type: gguf.TypeBool, Bool: true}},
		}
		_, err := load(t, []kv{{"llama.attention.sliding_window_pattern", pattern}})
		if err == nil {
			t.Fatal("LoadConfig accepted a 1-entry pattern for 4 layers")
		}
		// Both counts are what tells a reader how far off the file is.
		for _, want := range []string{"1 ", "4 "} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not state %q", err, want)
			}
		}
	})

	t.Run("an integer array is read the way llama.cpp reads it", func(t *testing.T) {
		// gguf-py writes a BOOL array (add_sliding_window_pattern passes Sequence[bool] to
		// add_array, which infers the element type), but llama.cpp's own reader is
		// get_arr<uint32_t> and throws on anything but uint32/int32. A file written by one and
		// read by the other is an upstream bug, and until this branch existed the integer form
		// fell through to the architecture's default pattern -- silently bounding the wrong
		// layers on exactly the files the other implementation can read.
		pattern := gguf.Value{
			Type: gguf.TypeArray, ElemType: gguf.TypeUint32,
			Array: []gguf.Value{
				{Type: gguf.TypeUint32, Uint: 0},
				{Type: gguf.TypeUint32, Uint: 1},
				{Type: gguf.TypeUint32, Uint: 0},
				{Type: gguf.TypeUint32, Uint: 1},
			},
		}
		cfg, err := load(t, []kv{{"llama.attention.sliding_window_pattern", pattern}})
		if err != nil {
			t.Fatalf("LoadConfig: %v", err)
		}
		want := []bool{false, true, false, true}
		if !slices.Equal(cfg.LocalLayers, want) {
			t.Errorf("LocalLayers = %v, want %v: an integer array is 0/1, not a period",
				cfg.LocalLayers, want)
		}
	})

	t.Run("an integer array with a value other than 0 or 1 is refused", func(t *testing.T) {
		// Coercing 2 to true would bound a layer the file did not mark, and the file is corrupt.
		pattern := gguf.Value{
			Type: gguf.TypeArray, ElemType: gguf.TypeUint32,
			Array: []gguf.Value{
				{Type: gguf.TypeUint32, Uint: 1}, {Type: gguf.TypeUint32, Uint: 2},
				{Type: gguf.TypeUint32, Uint: 1}, {Type: gguf.TypeUint32, Uint: 0},
			},
		}
		_, err := load(t, []kv{{"llama.attention.sliding_window_pattern", pattern}})
		if err == nil {
			t.Fatal("LoadConfig accepted a pattern entry of 2")
		}
		// Both the position and the value, so a reader can find the entry.
		for _, want := range []string{"[1]", "2"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not state %q", err, want)
			}
		}
	})

	t.Run("an array of an unreadable type is refused rather than defaulted", func(t *testing.T) {
		// The failure this replaces was silent: GetArray[bool] said no, the code fell through to
		// the architecture's default pattern, and the model loaded with the wrong layers bounded.
		pattern := gguf.Value{
			Type: gguf.TypeArray, ElemType: gguf.TypeFloat32,
			Array: []gguf.Value{
				{Type: gguf.TypeFloat32, Float: 1}, {Type: gguf.TypeFloat32, Float: 0},
				{Type: gguf.TypeFloat32, Float: 1}, {Type: gguf.TypeFloat32, Float: 0},
			},
		}
		_, err := load(t, []kv{{"llama.attention.sliding_window_pattern", pattern}})
		if err == nil {
			t.Fatal("LoadConfig accepted a float32 array as a layer pattern; it must name the type")
		}
		for _, want := range []string{"sliding_window_pattern", "array", "float32"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not state %q", err, want)
			}
		}
	})

	t.Run("an integer period makes every n-th layer global", func(t *testing.T) {
		cfg, err := load(t, []kv{{"llama.attention.sliding_window_pattern", u32Val(2)}})
		if err != nil {
			t.Fatalf("LoadConfig: %v", err)
		}
		// Period 2 with the first layer local: local, global, local, global.
		want := []bool{true, false, true, false}
		if !slices.Equal(cfg.LocalLayers, want) {
			t.Errorf("LocalLayers = %v, want %v", cfg.LocalLayers, want)
		}
	})

	t.Run("a negative period is refused", func(t *testing.T) {
		neg := gguf.Value{Type: gguf.TypeInt32, Int: -2}
		_, err := load(t, []kv{{"llama.attention.sliding_window_pattern", neg}})
		if err == nil {
			t.Fatal("LoadConfig accepted a negative pattern period")
		}
		if !strings.Contains(err.Error(), "-2") {
			t.Errorf("error %q does not state the period it refused", err)
		}
	})
}

// TestConfigFixtureBuilderEncodesEveryValueType keeps the fixture builder honest.
//
// localLayers went untested for as long as it did because encodeValue panicked on the type its
// input needs: a bool array. That is a test-infrastructure gap rather than a forgotten test, and
// it is invisible -- the panic only appears once someone tries to write the case. This enumerates
// the types so the next one to be added shows up here instead.
func TestConfigFixtureBuilderEncodesEveryValueType(t *testing.T) {
	// The same list gguf's ValueType declares, in the same order.
	all := []struct {
		name string
		typ  gguf.ValueType
		val  gguf.Value
	}{
		{"uint8", gguf.TypeUint8, u32Val(255)},
		{"int8", gguf.TypeInt8, gguf.Value{Type: gguf.TypeInt8, Int: -1}},
		{"uint16", gguf.TypeUint16, u32Val(65535)},
		{"int16", gguf.TypeInt16, gguf.Value{Type: gguf.TypeInt16, Int: -2}},
		{"uint32", gguf.TypeUint32, u32Val(1)},
		{"int32", gguf.TypeInt32, gguf.Value{Type: gguf.TypeInt32, Int: -3}},
		{"float32", gguf.TypeFloat32, f32Val(1.5)},
		{"bool", gguf.TypeBool, gguf.Value{Type: gguf.TypeBool, Bool: true}},
		{"string", gguf.TypeString, strVal("x")},
		{"array", gguf.TypeArray, gguf.Value{
			Type: gguf.TypeArray, ElemType: gguf.TypeBool,
			Array: []gguf.Value{{Type: gguf.TypeBool, Bool: true}},
		}},
		{"uint64", gguf.TypeUint64, gguf.Value{Type: gguf.TypeUint64, Uint: 1}},
		{"int64", gguf.TypeInt64, gguf.Value{Type: gguf.TypeInt64, Int: -4}},
	}
	for _, c := range all {
		t.Run(c.name, func(t *testing.T) {
			v := c.val
			v.Type = c.typ
			var b bytes.Buffer
			// A panic is the failure this test exists for, so it is allowed to propagate: the
			// subtest's name is what says which type the builder cannot write.
			encodeValue(&b, v)
			if b.Len() == 0 {
				t.Errorf("encoding %s wrote nothing", c.name)
			}
		})
	}
}

// TestLoadConfigAcceptsRopeDimAtHeadDim covers the inclusive end of the (0, head_dim] bound.
//
// TestLoadConfigRejects refuses rope.dimension_count 6 against a head_dim of 4, and `>` and `>=`
// both reject 6 -- so it cannot tell the two apart. Exactly head_dim is the only value where they
// differ, and `>=` there refuses a legal file: the rotation would simply use every dimension it
// has. Measured by flipping that comparison: the whole suite stayed green.
func TestLoadConfigAcceptsRopeDimAtHeadDim(t *testing.T) {
	c := defaultTiny()
	kvs := replaceKey(c.kvs(), "llama.rope.dimension_count", u32Val(uint32(c.headDim())))
	f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	cfg, err := LoadConfig(f)
	if err != nil {
		t.Fatalf("rope.dimension_count equal to head_dim (%d) was refused: %v; the bound is "+
			"(0, head_dim], so the endpoint is legal", c.headDim(), err)
	}
	if cfg.RopeDim != c.headDim() {
		t.Errorf("RopeDim = %d, want %d", cfg.RopeDim, c.headDim())
	}
}

// TestLoadConfigAcceptsKeyLengthAtHidden covers the inclusive end of key_length's (0, hidden] bound.
//
// TestLoadConfigRejects refuses 64 and 0 against a hidden size of 8, and both `>` and `>=` reject
// 64 -- so neither case can tell the two comparisons apart. Exactly hidden is the only value where
// they differ, and the error message states the bound as "(0, %d]", so refusing it would contradict
// the sentence the code itself prints. Measured by flipping that comparison to `>=`: the whole suite
// stayed green.
//
// heads is set to 1 so that the derived per-head width equals hidden and the attention tensors this
// fixture builds are the right shape for the override; with two heads the file would be refused
// later, by the tensor-shape check, for a reason that has nothing to do with this bound.
func TestLoadConfigAcceptsKeyLengthAtHidden(t *testing.T) {
	c := defaultTiny()
	c.heads, c.kvHeads = 1, 1
	kvs := append(c.kvs(), kv{"llama.attention.key_length", u32Val(uint32(c.hidden))})
	f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	cfg, err := LoadConfig(f)
	if err != nil {
		t.Fatalf("attention.key_length equal to embedding_length (%d) was refused: %v; the bound "+
			"is (0, embedding_length], so the endpoint is legal", c.hidden, err)
	}
	if cfg.HeadDim != c.hidden {
		t.Errorf("HeadDim = %d, want %d: the override sets the per-head width outright", cfg.HeadDim, c.hidden)
	}
}

// TestLoadConfigRejectsZeroRopeDim covers the lower end of that same (0, head_dim] bound.
//
// The case above refuses 6 against a bound of 4, which `>` and `>=` both reject; this one refuses
// 0, which only `<= 0` catches. Relaxing that to `< 0` accepts a file whose rotation dimension is
// zero, and nothing downstream refuses it: NewRope then builds nPairs = 0, so cos and sin are empty
// for every position and the forward pass rotates nothing at all. The model loads, answers, and is
// silently not a RoPE model.
//
// Measured by flipping `<= 0` to `< 0`: the whole suite stayed green.
func TestLoadConfigRejectsZeroRopeDim(t *testing.T) {
	c := defaultTiny()
	kvs := replaceKey(c.kvs(), "llama.rope.dimension_count", u32Val(0))
	f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	_, err = LoadConfig(f)
	if err == nil {
		t.Fatalf("rope.dimension_count = 0 was accepted; the bound is (0, head_dim], and a zero " +
			"rotation builds no cos/sin pairs at all, so the model would attend without RoPE")
	}
	if !strings.Contains(err.Error(), "rope.dimension_count") {
		t.Errorf("error = %v, want it to name rope.dimension_count", err)
	}
}

// TestLoadConfigGemma2WindowComesFromTheArchitecture covers the `defaultWindow` branch.
//
// Gemma 2 is defined to have a sliding window; the key is optional in a file, and its absence is
// a converter that predates the key rather than a checkpoint trained without a window. So when the
// key is missing -- or when it is present and zero -- the architecture's own 4096 has to apply.
//
// Nothing tested that. Flipping the guard from `v > 0` to `v >= 0` accepts an explicit zero and
// assigns it, which skips the `defaultWindow` branch and leaves a Gemma 2 file attending over its
// whole context with no window at all. Measured: the whole suite stayed green, because every window
// test uses llama or mistral, and neither has a defaultWindow.
func TestLoadConfigGemma2WindowComesFromTheArchitecture(t *testing.T) {
	for _, tc := range []struct {
		name string
		base func() []kv
	}{
		{"key absent", func() []kv { return nil }},
		{"key present and zero", func() []kv {
			return []kv{{"gemma2.attention.sliding_window", u32Val(0)}}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := defaultTiny()
			// Every key carries the architecture as its prefix, so switching to gemma2 means
			// rewriting the prefix, not just the value -- replaceKey would leave llama.* keys
			// in place and the load would fail on a missing gemma2.embedding_length.
			kvs := c.kvs()
			for i := range kvs {
				if kvs[i].key == "general.architecture" {
					kvs[i].val = strVal("gemma2")
					continue
				}
				if after, ok := strings.CutPrefix(kvs[i].key, "llama."); ok {
					kvs[i].key = "gemma2." + after
				}
			}
			if extra := tc.base(); extra != nil {
				kvs = append(kvs, extra...)
			}
			f, err := gguf.Read(bytes.NewReader(buildFile(kvs, c.tensors(), nil)))
			if err != nil {
				t.Fatalf("Read: %v", err)
			}
			cfg, err := LoadConfig(f)
			if err != nil {
				t.Fatalf("LoadConfig: %v", err)
			}
			if cfg.Arch != "gemma2" {
				t.Fatalf("Arch = %q, want gemma2; the fixture rewrite did not take", cfg.Arch)
			}
			if cfg.WindowLen != 4096 {
				t.Errorf("WindowLen = %d, want 4096: Gemma 2's window is part of the architecture, "+
					"so a missing or zero key must not disable it", cfg.WindowLen)
			}
		})
	}
}

// TestSlidingWindowPatternRefusesANonPositivePeriod covers the integer form's lower bound.
//
// A pattern can be written as a bool array or as a period, and the period form refuses anything
// below one -- `n == 0` would divide in `l%n` on the next line. The `n < 0` check is what states
// that, and relaxing it to `<= 0` left the package green on 2026-12-10, because every existing
// case passes a negative value that some later check also refuses or a positive one that works.
//
// The two inputs are the same file with one key changed, so the assertion is about that key and
// not about the fixture.
func TestSlidingWindowPatternRefusesANonPositivePeriod(t *testing.T) {
	base := tinyConfig{hidden: 8, layers: 4, heads: 2, kvHeads: 2, ffn: 16, ctx: 64, vocab: 8}
	load := func(t *testing.T, period int64) error {
		t.Helper()
		v := gguf.Value{Type: gguf.TypeInt32, Int: period, Num: float64(period)}
		f, err := gguf.Read(bytes.NewReader(
			buildFile(append(base.kvs(), kv{"llama.attention.sliding_window_pattern", v}),
				base.tensors(), nil)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		_, err = LoadConfig(f)
		return err
	}

	for _, period := range []int64{-1, -6} {
		err := load(t, period)
		if err == nil {
			t.Fatalf("a period of %d was accepted", period)
		}
		// The value and the key, because the message is the whole product of this branch.
		for _, want := range []string{"sliding_window_pattern", strconv.FormatInt(period, 10)} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not state %q", err, want)
			}
		}
	}

	// Zero is the other end and is *accepted*: the loop short-circuits on `n == 0` before the
	// division, which makes every layer local. Asserted so a future tightening of the bound to
	// `<= 0` -- which is what the sweep found attractive -- fails here rather than silently
	// refusing a file that says "every layer is windowed".
	if err := load(t, 0); err != nil {
		t.Errorf("a period of 0 was refused with %v; it means every layer is local, and the "+
			"loop short-circuits before the division", err)
	}
}

// TestANegativeExpertCountNamesItself covers a refusal that used to arrive as the wrong one.
//
// expert_count is read with `ok && v > 0`, so a negative value was ignored and the model loaded
// as dense. validate then asks for ffn_gate.weight -- the tensors a dense model has -- and a file
// that also carries the MoE tensors is refused for those instead. The reader is told a tensor is
// missing from a file whose real problem is one metadata key.
//
// Zero stays legal, which is the reason this is `v < 0` and not `v <= 0`: a converter that emits
// the key for a model which ended up dense is described in the comment above the read, and the
// tensors settle which shape the file actually is.
func TestANegativeExpertCountNamesItself(t *testing.T) {
	base := tinyConfig{hidden: 8, layers: 4, heads: 2, kvHeads: 2, ffn: 16, ctx: 64, vocab: 8}
	load := func(t *testing.T, n int64) error {
		t.Helper()
		v := gguf.Value{Type: gguf.TypeInt32, Int: n, Num: float64(n)}
		f, err := gguf.Read(bytes.NewReader(
			buildFile(append(base.kvs(), kv{"llama.expert_count", v}), base.tensors(), nil)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		_, err = LoadConfig(f)
		return err
	}

	for _, n := range []int64{-1, -8} {
		err := load(t, n)
		if err == nil {
			t.Fatalf("expert_count = %d was accepted", n)
		}
		// Both the key and the value, because the whole point is that the message names the thing
		// the file got wrong rather than a tensor it never mentioned.
		for _, want := range []string{"expert_count", strconv.FormatInt(n, 10)} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not state %q", err, want)
			}
		}
		if strings.Contains(err.Error(), "ffn_gate") {
			t.Errorf("error %q blames a tensor; the count is what is wrong", err)
		}
	}

	// Zero is the boundary this refuses to take: the file is dense, and the dense fixture loads.
	if err := load(t, 0); err != nil {
		t.Errorf("expert_count = 0 was refused with %v; it means the file is dense", err)
	}
}

// TestRopeScalingFactorIsTheInverseFreqScale covers the newer key that names the same scaling
// as rope.scale_linear. llama.cpp stores rope.scaling.factor and then keeps
// rope_freq_scale_train = 1/factor, while the old key's value is both: reading the new key as
// another multiplier would apply a context-extension scale in the wrong direction. The newer key
// wins when both are present, and a zero means the default of one, matching llama.cpp.
func TestRopeScalingFactorIsTheInverseFreqScale(t *testing.T) {
	base := defaultTiny()
	load := func(t *testing.T, kvs ...kv) (Config, error) {
		t.Helper()
		f, err := gguf.Read(bytes.NewReader(buildFile(append(base.kvs(), kvs...), base.tensors(), nil)))
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		return LoadConfig(f)
	}
	t.Run("factor 4 halves the frequency", func(t *testing.T) {
		cfg, err := load(t, kv{"llama.rope.scaling.factor", f32Val(4)})
		if err != nil {
			t.Fatalf("LoadConfig: %v", err)
		}
		if cfg.RopeScale != 0.25 {
			t.Errorf("RopeScale = %v, want 0.25 for factor 4", cfg.RopeScale)
		}
	})
	t.Run("factor wins over the legacy key", func(t *testing.T) {
		cfg, err := load(t,
			kv{"llama.rope.scaling.factor", f32Val(2)},
			kv{"llama.rope.scale_linear", f32Val(8)},
		)
		if err != nil {
			t.Fatalf("LoadConfig: %v", err)
		}
		if cfg.RopeScale != 0.5 {
			t.Errorf("RopeScale = %v, want 0.5: the new key must win over scale_linear", cfg.RopeScale)
		}
	})
	t.Run("zero factor keeps the default", func(t *testing.T) {
		cfg, err := load(t, kv{"llama.rope.scaling.factor", f32Val(0)})
		if err != nil {
			t.Fatalf("LoadConfig: %v", err)
		}
		if cfg.RopeScale != 1 {
			t.Errorf("RopeScale = %v, want 1 for a zero factor", cfg.RopeScale)
		}
	})
	t.Run("non-finite factor is refused", func(t *testing.T) {
		for _, value := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
			_, err := load(t, kv{"llama.rope.scaling.factor", f32Val(value)})
			if err == nil {
				t.Fatalf("LoadConfig accepted rope.scaling.factor = %v", value)
			}
			for _, want := range []string{"rope.scaling.factor", fmt.Sprint(value)} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not name %q", err, want)
				}
			}
		}
	})
	t.Run("type none ignores any scale", func(t *testing.T) {
		cfg, err := load(t,
			kv{"llama.rope.scaling.type", strVal("none")},
			kv{"llama.rope.scaling.factor", f32Val(4)},
		)
		if err != nil {
			t.Fatalf("LoadConfig: %v", err)
		}
		if cfg.RopeScale != 1 {
			t.Errorf("RopeScale = %v, want 1: scaling type none means never scale", cfg.RopeScale)
		}
	})
	t.Run("type none still refuses a non-finite factor", func(t *testing.T) {
		if _, err := load(t,
			kv{"llama.rope.scaling.type", strVal("none")},
			kv{"llama.rope.scaling.factor", f32Val(float32(math.NaN()))},
		); err == nil {
			t.Fatal("LoadConfig accepted a non-finite factor under scaling type none")
		} else if !strings.Contains(err.Error(), "rope.scaling.factor") {
			t.Errorf("error %q does not name the factor", err)
		}
	})
	t.Run("wrong type names the key", func(t *testing.T) {
		_, err := load(t, kv{"llama.rope.scaling.factor", strVal("four")})
		if err == nil {
			t.Fatal("LoadConfig accepted a string rope.scaling.factor")
		}
		for _, want := range []string{"rope.scaling.factor", "string", "four"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not name %q", err, want)
			}
		}
	})
	t.Run("negative factor is refused", func(t *testing.T) {
		_, err := load(t, kv{"llama.rope.scaling.factor", f32Val(-2)})
		if err == nil {
			t.Fatal("LoadConfig accepted a negative rope.scaling.factor")
		}
		for _, want := range []string{"rope.scaling.factor", "-2", "positive"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not name %q", err, want)
			}
		}
	})
	t.Run("tiny factor cannot overflow the scale", func(t *testing.T) {
		_, err := load(t, kv{"llama.rope.scaling.factor", f32Val(1e-45)})
		if err == nil {
			t.Fatal("LoadConfig accepted a factor whose reciprocal overflows")
		}
		for _, want := range []string{"rope.scaling.factor", "overflows"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not name %q", err, want)
			}
		}
	})
}

// TestRopeScalingTypeSpellings pins which values of rope.scaling.type a file may carry.
//
// An empty string means the key says nothing and is ignored, as "linear" and "none" are: only a
// scaling scheme this build does not implement has to be refused, because applying the plain
// rotation to a model trained with one produces plausible text instead of an error. A sweep of
// the parser left the conjunction as `||` alive -- the empty string then matched "unsupported"
// before the two known spellings were considered, and a loadable file became an error.
func TestRopeScalingTypeSpellings(t *testing.T) {
	cases := []struct {
		typ     string
		wantErr bool
	}{
		{"", false},
		{"linear", false},
		{"none", false},
		{"yarn", true},
	}
	for _, c := range cases {
		t.Run("type "+c.typ, func(t *testing.T) {
			cfg := tinyConfig{hidden: 8, layers: 1, heads: 2, kvHeads: 2, ffn: 16, ctx: 32, vocab: 11}
			kvs := append(cfg.kvs(), kv{"llama.rope.scaling.type", strVal(c.typ)})
			f, err := gguf.Read(bytes.NewReader(buildFile(kvs, cfg.tensors(), nil)))
			if err != nil {
				t.Fatalf("Read: %v", err)
			}
			_, err = LoadConfig(f)
			if c.wantErr {
				if err == nil {
					t.Fatalf("rope scaling type %q was accepted", c.typ)
				}
				if want := "unsupported rope scaling type " + strconv.Quote(c.typ); !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not name %q", err, want)
				}
				return
			}
			if err != nil {
				t.Errorf("rope scaling type %q was refused: %v", c.typ, err)
			}
		})
	}
}

// TestATiedModelStillNeedsItsOtherTensors covers the output-weight exemption's other operand.
//
// A tied model omits output.weight by definition, and the guard exempts exactly that tensor:
// `w.name == "output.weight" && c.TiedEmbeddings`. As `||` -- a sweep left it that way and the
// suite stayed green -- a tied model skips *every* missing tensor, so a file that lost its
// ffn_down loads and fails somewhere in the forward pass instead of at load with the tensor named.
func TestATiedModelStillNeedsItsOtherTensors(t *testing.T) {
	c := tinyConfig{hidden: 8, layers: 1, heads: 2, kvHeads: 2, ffn: 16, ctx: 32, vocab: 11,
		tied: true}
	all := c.tensors()
	for _, ti := range all {
		if ti.Name == "output.weight" {
			t.Fatalf("the tied fixture carries output.weight; the exemption this test is about " +
				"would never be reached")
		}
	}
	// The positive control: the same fixture loads when nothing is missing.
	if _, err := LoadConfig(parseTiny(t, c)); err != nil {
		t.Fatalf("a tied configuration was refused: %v", err)
	}

	keep := make([]gguf.TensorInfo, 0, len(all))
	for _, ti := range all {
		if ti.Name != "blk.0.ffn_down.weight" {
			keep = append(keep, ti)
		}
	}
	if len(keep) == len(all) {
		t.Fatal("the fixture has no blk.0.ffn_down.weight to remove")
	}
	f, err := gguf.Read(bytes.NewReader(buildFile(c.kvs(), keep, nil)))
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if _, err := LoadConfig(f); err == nil {
		t.Fatal("a tied model missing blk.0.ffn_down.weight was accepted")
	} else if !strings.Contains(err.Error(), "blk.0.ffn_down.weight") {
		t.Errorf("error %q does not name the missing tensor", err)
	}
}
