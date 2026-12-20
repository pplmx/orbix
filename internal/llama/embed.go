package llama

import (
	"fmt"
	"math"

	"github.com/pplmx/orbix/internal/kernel"
)

// Embed returns one pooled vector per input sequence.
//
// This is what POST /v1/embeddings serves: the server's handler calls Engine.Embed, which runs
// this on the pump. The vector is a fixed-width float32 sequence per input, comparable to
// another by cosine similarity, and the contract below is what a caller is written against.
//
// Each sequence is prefilled on its own cache, and its vector is pooled from the residual
// stream that pass leaves in the batch scratch:
//
//	mean   = sum(residual[position]) / positions   every position, not only the last
//	normed = RMSNorm(mean, OutputNorm, eps)        the model's final normalisation
//	vector = normed / max(||normed||, 1e-12)       unit length
//
// The mean comes before either normalisation, and that order is the contract rather than an
// optimisation. Normalising each row first and averaging afterwards would remove the
// magnitudes that distinguish rows and let rows pointing in different directions cancel:
// two positions with opposite residuals would average to the zero vector, L2 would leave it
// at zero, and the sequence would report no direction at all. The two normalisations are
// themselves ordered and not interchangeable -- RMSNorm divides by the root mean square and
// L2 by the Euclidean length -- and only the second makes the result a unit vector.
//
// # Contracts
//
// caches and sequences must be the same length, every sequence must be non-empty and fit its
// cache's Cap, and every cache must be empty. A pass appends its positions, so a cache that
// already holds some is either a caller's mistake or a resumed sequence, and either way the
// mean would cover positions this call did not put there. Prefill owns that check -- it
// compares cache.Len() against startPos -- and the error is passed through with the
// sequence's index, rather than restated here where the two copies could disagree.
//
// The returned slices are freshly allocated on every call and share no memory with the
// model's scratch. m.buf is rewritten by the next forward pass, so what the caller keeps
// stays valid: pooling every sequence in one call therefore works, and so does holding a
// vector across later Embeds.
//
// The pass that fills the residual rows does not compute logits: it stops after the last
// layer's residual add, since pooling reads the residual stream rather than the vocabulary
// distribution. The device prefill paths hand the final residual rows back to the host in
// every GPUFull mode (single GPU, PP, TP, DCP and EP) rather than only the last token's
// logits, so pooling sees the same rows the CPU path leaves in the batch scratch.
//
// Like every method on Model, this is not safe for concurrent use.
func (m *Model) Embed(caches []Cache, sequences [][]int32) ([][]float32, error) {
	cfg := m.W.Config
	if len(sequences) == 0 {
		return nil, fmt.Errorf("llama: embed with no sequences")
	}
	// Checked before the loop: caches[i] below would otherwise index past the end of a
	// shorter cache slice.
	if len(caches) != len(sequences) {
		return nil, fmt.Errorf("llama: %d sequences but %d caches", len(sequences), len(caches))
	}

	out := make([][]float32, len(sequences))
	for i, seq := range sequences {
		cache := caches[i]
		// Reaching Cap or Len on a nil interface panics, and the caller's mistake is worth a
		// message rather than a crash. DecodeStep refuses a nil cache for the same reason.
		if cache == nil {
			return nil, fmt.Errorf("llama: embed sequence %d: cache is nil", i)
		}
		n := len(seq)
		if n == 0 {
			return nil, fmt.Errorf("llama: embed sequence %d: %d tokens, want at least 1", i, n)
		}
		// Prefill refuses a sequence longer than the cache too, but its message has no room
		// for the index, and which of several sequences was too long is what a caller has to
		// know to fix the request.
		if n > cache.Cap() {
			return nil, fmt.Errorf("llama: embed sequence %d: %d tokens, the cache holds %d positions",
				i, n, cache.Cap())
		}

		if err := m.prefillResidual(cache, seq, 0); err != nil {
			return nil, fmt.Errorf("llama: embed sequence %d: %w", i, err)
		}
		// GPUFull's Prefill uploads the CPU KV into a device slot. Embedding
		// has no sequence finish path to release it, so release it as soon as
		// this sequence is consumed; a defer here held every slot in the batch
		// until the whole call returned and failed after eight sequences.
		if m.deviceAttention {
			m.ReleaseDeviceKV(cache)
		}

		// Prefill has just run the whole batch, and b.x holds one row of last-layer residual
		// per position: embedBatch writes the token embedding into each row and every layer
		// only ever adds its attention and feed-forward output to it. attnOut is the buffer
		// that gets reused (as the residual-add target and as the down-projection output), so
		// the rows are complete when the pass returns.
		//
		// The extent is this batch, not the buffer. m.buf grows to the largest batch ever run
		// and never shrinks, so len(m.buf.x) can describe an earlier, longer call, and its tail
		// still holds that call's residuals. Cutting to n rows says so at the point of use;
		// the loop bound and the divisor below already come from n.
		//
		// A sweep changes the cut to n/cfg.Hidden, which for a short sequence is zero rows, and
		// no test can see it: the loop below re-slices with explicit offsets, and a slice may
		// extend to its capacity, so the rows it reads are the same bytes. The intent is what
		// the expression states -- the extent is n rows -- not a behaviour the values reveal.
		rows := m.buf.x[:n*cfg.Hidden]
		acc := make([]float64, cfg.Hidden)
		for r := range n {
			row := rows[r*cfg.Hidden : (r+1)*cfg.Hidden]
			for j, v := range row {
				// Summed in float64 for the reason RMSNorm's sum squares are: a float32
				// accumulator over many rows loses the low bits of every addend.
				acc[j] += float64(v)
			}
		}

		// A new slice per sequence, not a view into the scratch: it is what the caller keeps,
		// and the next Prefill overwrites the rows it was computed from.
		vec := make([]float32, cfg.Hidden)
		for j, v := range acc {
			vec[j] = float32(v / float64(n))
		}
		if err := kernel.RMSNorm(vec, vec, m.W.OutputNorm, cfg.RMSNormEps); err != nil {
			return nil, fmt.Errorf("llama: embed sequence %d: %w", i, err)
		}
		normalizeL2(vec)
		out[i] = vec
	}
	return out, nil
}

// normalizeL2 scales v to unit Euclidean length in place.
//
// The floor keeps a vector whose components cancelled at zero rather than turning it into
// NaN: 0/0 would put NaN through everything that reads the result, and a zero vector
// compares equal to nothing, which reads as a failed comparison rather than as the
// degenerate mean it is.
func normalizeL2(v []float32) {
	var sumSquares float64
	for _, x := range v {
		sumSquares += float64(x) * float64(x)
	}
	scale := float32(1 / max(math.Sqrt(sumSquares), 1e-12))
	for i := range v {
		v[i] *= scale
	}
}
