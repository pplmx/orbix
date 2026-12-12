package llama

import (
	"fmt"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
)

// TestDecodeStepSingleRowMatchesWidenedOnRealModel is the real-checkpoint differential for the
// one-sequence DecodeStep shape.
//
// The synthetic quantized fixture already compares this exact path by bit, and a one-sequence
// step is the shape the session-scoped dispatch wraps: each layer's q/k/v and gate/up take the
// fused single-row dispatch, and the projections run back to back. A checkpoint adds the
// numerical range, the 150k-wide output projection, and the tensor mix a fixture cannot, so a
// split that reassociated an addition or a stage that skipped a piece fails here.
func TestDecodeStepSingleRowMatchesWidenedOnRealModel(t *testing.T) {
	path := realModelPath(t)
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	cfg, err := LoadConfig(f)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}

	const promptLen = 24
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32((i*7 + 1) % cfg.VocabSize)
	}

	for _, workers := range []int{4, 128} {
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
			wideCache, err := NewKVCache(wide.Config(), promptLen+8)
			if err != nil {
				t.Fatal(err)
			}
			fusedCache, err := NewKVCache(fused.Config(), promptLen+8)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := wide.Prefill(wideCache, prompt, 0); err != nil {
				t.Fatalf("widened Prefill: %v", err)
			}
			if _, err := fused.Prefill(fusedCache, prompt, 0); err != nil {
				t.Fatalf("quantized Prefill: %v", err)
			}

			tok := int32(7)
			for step := range 4 {
				want, err := wide.DecodeStep([]Cache{wideCache}, []int32{tok})
				if err != nil {
					t.Fatalf("widened DecodeStep at step %d: %v", step, err)
				}
				got, err := fused.DecodeStep([]Cache{fusedCache}, []int32{tok})
				if err != nil {
					t.Fatalf("quantized DecodeStep at step %d: %v", step, err)
				}
				equalBits(t, fmt.Sprintf("single-row decode logits at step %d", step), want, got)
			}
		})
	}
}
