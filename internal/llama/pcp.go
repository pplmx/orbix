package llama

import (
	"fmt"

	"github.com/pplmx/orbix/internal/parallel"
)

// PrefillContextParallel2 is the two-rank PCP prototype. It splits the prompt positions into two
// contiguous chunks, prefills each chunk with its own replicated model/cache, and copies the
// first chunk's K/V into the second rank's cache before the second chunk runs. The copy is the
// host all-gather: the first chunk's K/V is exactly what the second chunk's causal attention
// needs. The prototype is sequential because the existing CPU prefill has no per-layer split;
// it still exercises the position split, the K/V gather and the last-rank logits path.
func PrefillContextParallel2(rank0, rank1 *Model, c0, c1 Cache, tokens []int32) ([]float32, error) {
	if rank0 == nil || rank1 == nil {
		return nil, fmt.Errorf("llama: PCP2 needs two models")
	}
	n := len(tokens)
	if n < 2 {
		return nil, fmt.Errorf("llama: PCP2 needs at least two prompt tokens, got %d", n)
	}
	chunks, err := parallel.PlanContext(n, 2)
	if err != nil {
		return nil, fmt.Errorf("llama: PCP2 position plan: %w", err)
	}
	first, second := chunks[0], chunks[1]
	if _, err := rank0.Prefill(c0, tokens[first.Start:first.End], first.Start); err != nil {
		return nil, fmt.Errorf("llama: PCP2 rank0 prefill: %w", err)
	}
	if err := copyCacheKV(c1, c0, first.End); err != nil {
		return nil, fmt.Errorf("llama: PCP2 K/V all-gather: %w", err)
	}
	out, err := rank1.Prefill(c1, tokens[second.Start:second.End], second.Start)
	if err != nil {
		return nil, fmt.Errorf("llama: PCP2 rank1 prefill: %w", err)
	}
	return out, nil
}

// copyCacheKV copies positions [0,n) of every layer from the contiguous source cache to an empty
// destination. Spans are per KV head; the contiguous cache's arena is the full kvDim row, which
// is what appendKV expects. Paged caches are refused rather than half-supported.
func copyCacheKV(dst, src Cache, n int) error {
	sk, sok := src.(*KVCache)
	dk, dok := dst.(*KVCache)
	if !sok || !dok {
		return fmt.Errorf("llama: PCP2 K/V gather supports the contiguous cache only")
	}
	if n < 0 || n > sk.len {
		return fmt.Errorf("llama: PCP2 K/V gather has %d positions, need %d", sk.len, n)
	}
	if dk.len != 0 {
		return fmt.Errorf("llama: PCP2 K/V gather destination holds %d positions", dk.len)
	}
	dim := sk.cfg.kvDim()
	for l := range sk.k {
		for pos := range n {
			k := append([]float32(nil), sk.k[l][pos*dim:(pos+1)*dim]...)
			v := append([]float32(nil), sk.v[l][pos*dim:(pos+1)*dim]...)
			if _, _, err := dk.appendKV(l, k, v, pos); err != nil {
				return err
			}
		}
	}
	dk.setLen(n)
	return nil
}
