package llama

import (
	"fmt"
	"slices"
	"sync"

	"github.com/pplmx/orbix/internal/kernel"
	"github.com/pplmx/orbix/internal/qmat"
)

// batch holds the multi-row scratch used by Prefill.
//
// Prefill is where batching pays: a prompt of n tokens applies the same weights
// to n different activation rows. A per-token loop turns every projection into a
// matrix-vector product that reads the whole weight matrix; running the rows
// together turns them into one matrix-matrix product that reads it once and
// computes n results per pass over it. That is the difference between sharing
// time and sharing work.
type batch struct {
	n   int // positions in flight
	cfg Config

	x       []float32 // [n, hidden] residual stream
	xn      []float32 // [n, hidden] normalized input to a sublayer
	q       []float32 // [n, heads*headDim]
	k       []float32 // [n, kvHeads*headDim]
	v       []float32 // [n, kvHeads*headDim]
	attn    []float32 // [n, heads*headDim] attention output before wo
	attnOut []float32 // [n, hidden] after wo, also reused for the down projection
	gate    []float32 // [n, ffn]
	up      []float32 // [n, ffn]

	// MoE scratch. A batch routes each row independently, so an expert's operand is a
	// gathered subset of rows: expertProj holds that subset's up-projection and
	// expertFFN its hidden-width output before it is scattered back. Both are sized for
	// the whole batch because the worst case is every row choosing the same expert.
	expertProj []float32 // [n, ffn]
	expertFFN  []float32 // [n, hidden]

	scores []float32 // [ctx] one head's scores
	logits []float32 // [vocab] the last position only
}

// newBatch allocates scratch for up to n positions.
func newBatch(cfg Config, n int) *batch {
	qdim := cfg.Heads * cfg.HeadDim
	kvdim := cfg.kvDim()
	return &batch{
		n:          n,
		cfg:        cfg,
		x:          make([]float32, n*cfg.Hidden),
		xn:         make([]float32, n*cfg.Hidden),
		q:          make([]float32, n*qdim),
		k:          make([]float32, n*kvdim),
		v:          make([]float32, n*kvdim),
		attn:       make([]float32, n*qdim),
		attnOut:    make([]float32, n*cfg.Hidden),
		gate:       make([]float32, n*cfg.FFN),
		up:         make([]float32, n*cfg.FFN),
		expertProj: make([]float32, n*cfg.FFN),
		expertFFN:  make([]float32, n*cfg.Hidden),
		scores:     make([]float32, cfg.ContextLen),
		logits:     make([]float32, cfg.VocabSize),
	}
}

// PrefillWithPrefix runs Prefill, but first attaches whatever part of the prompt a
// shared prefix index already holds.
//
// This is the prefill path a server wants. A conversation's system prompt and its
// earlier turns are re-sent on every turn, and for a given model those positions'
// keys and values depend only on the token prefix: two requests with the same first
// n tokens have identical KV state for those n positions. When the cache is paged
// and the pool has a prefix index, the matching blocks can simply be attached, which
// skips both the projections and the attention for that whole prefix.
//
// Only whole blocks are reused, and only from position zero, so the shared part is a
// prefix by construction rather than a match found in the middle. That keeps the
// invariant attention depends on: a block is appended to by exactly one sequence.
//
// A cache that is not paged, or a pool without an index, takes the plain path, so a
// caller does not have to know which configuration it has.
func (m *Model) PrefillWithPrefix(cache Cache, tokens []int32, startPos int) ([]float32, error) {
	if startPos != 0 {
		return nil, fmt.Errorf("llama: PrefillWithPrefix needs to start at position 0, got %d", startPos)
	}
	paged, ok := cache.(*PagedKVCache)
	if !ok {
		return m.Prefill(cache, tokens, startPos)
	}
	idx := paged.pool.index
	if idx == nil {
		return m.Prefill(cache, tokens, startPos)
	}

	n, blocks := idx.Match(tokens)
	// `n >= 0` behaves identically: Match returns 0 with a nil block list on a miss, and
	// adopt(nil) runs its loops zero times. Kept as `> 0` because it reads as "there is
	// something to adopt", which is what the caller means.
	if n > 0 {
		if err := paged.adopt(blocks); err != nil {
			return nil, err
		}
		paged.reused = n
	}
	// Prefill the rest, continuing from the adopted length. The adopted blocks are
	// shared until the first append reaches them, which is why only whole blocks are
	// reused: the block being appended to is never one somebody else holds.
	if n == len(tokens) {
		// The whole prompt is cached; no forward pass is needed, but the caller still
		// needs the next-token logits. Run the last position through the model with
		// its prefix already in place.
		out, err := m.logitsForCached(paged, tokens, n)
		if err != nil {
			return nil, err
		}
		// The host KV blocks a cached prompt was adopted from are not the device copies decode
		// reads; without this upload the first decode step attends over an empty slot.
		if err := m.uploadDeviceCache(paged); err != nil {
			return nil, err
		}
		return out, nil
	}
	out, err := m.Prefill(paged, tokens[n:], n)
	if err != nil {
		return nil, err
	}
	// Publish the blocks this pass completed, so the next request with this prefix
	// can reuse them.
	if err := m.rememberPrefix(paged, tokens, n); err != nil {
		return nil, err
	}
	return out, nil
}

// prefixUploadNeeded reports whether a device prefill has to copy host KV into the device slot
// before running. Host paged blocks have no device copy when they came from a prefix adoption or
// when the cache's device slot was released and will be reassigned; otherwise an earlier device
// pass wrote the slot and it is still authoritative.
func (m *Model) prefixUploadNeeded(cache Cache) bool {
	paged, ok := cache.(*PagedKVCache)
	if !ok || paged.pool == nil || paged.pool.index == nil || len(paged.blocks) == 0 {
		return false
	}
	if paged.reused > 0 {
		return true
	}
	m.deviceSlotsMu.Lock()
	_, hasSlot := m.deviceSlots[cache]
	m.deviceSlotsMu.Unlock()
	return !hasSlot
}

// uploadDeviceCache copies a CPU-prefilled cache (or a prefix cache's adopted host blocks) into
// the device KV slots of whichever parallel path the model uses. Device prefill writes those
// slots itself; a CPU prefill or a prefix hit needs this one-time copy.
func (m *Model) uploadDeviceCache(cache Cache) error {
	if !m.deviceAttention {
		return nil
	}
	switch {
	case len(m.dcp) > 0:
		return m.uploadDCPKV(cache)
	case len(m.tp) > 0:
		return m.uploadTPKV(cache)
	case len(m.ep) > 0:
		return m.uploadEPKV(cache)
	case len(m.pp) > 0:
		return m.uploadPPKV(cache)
	case m.gpu != nil:
		return m.uploadDeviceKV(cache)
	}
	return nil
}

// writeBackDeviceKV copies the positions a device prefill wrote ([startPos,startPos+n)) from the
// device KV slot back into the host paged cache's fresh blocks, so the prefix index can publish
// them later. Only a prefix-indexed paged cache needs the host rows: a plain paged or contiguous
// cache keeps device KV authoritative. Adopted prefix blocks are never written, because the new
// range starts at the adopted block boundary.
func (m *Model) writeBackDeviceKV(cache Cache, startPos, n int) error {
	paged, ok := cache.(*PagedKVCache)
	if !ok || paged.pool == nil || paged.pool.index == nil || n <= 0 {
		return nil
	}
	cfg := m.W.Config
	seq, err := m.deviceSlotFor(cache)
	if err != nil {
		return err
	}
	hidden := cfg.kvDim()
	kRows := make([][]float32, cfg.KVHeads)
	vRows := make([][]float32, cfg.KVHeads)
	kRow := make([]float32, hidden)
	vRow := make([]float32, hidden)
	for l := range cfg.Layers {
		for kv := range cfg.KVHeads {
			k, v, err := m.downloadDeviceKV(seq, l, kv, startPos, n)
			if err != nil {
				return err
			}
			kRows[kv], vRows[kv] = k, v
		}
		for pos := startPos; pos < startPos+n; pos++ {
			src := (pos - startPos) * cfg.HeadDim
			for kv := range cfg.KVHeads {
				off := kv * cfg.HeadDim
				copy(kRow[off:off+cfg.HeadDim], kRows[kv][src:src+cfg.HeadDim])
				copy(vRow[off:off+cfg.HeadDim], vRows[kv][src:src+cfg.HeadDim])
			}
			if _, _, err := paged.appendKV(l, kRow, vRow, pos); err != nil {
				return err
			}
		}
	}
	return nil
}

// downloadDeviceKV returns one device-KV head's rows for a sequence under whichever parallel
// mode owns the cache. Single-device, TP and DCP keep one copy per rank; EP keeps KV only on
// rank 0; PP splits layers across stages. Only the model's own slot-carrying device cache is
// read, so the layout matches the upload helpers.
func (m *Model) downloadDeviceKV(seq, layer, kv, start, n int) (k, v []float32, err error) {
	switch {
	case len(m.dcp) > 0:
		kvPer := m.W.Config.KVHeads / len(m.dcp)
		r := kv / kvPer
		return m.dcp[r].DownloadDeviceKV(seq, layer, kv-r*kvPer, start, n)
	case len(m.ep) > 0:
		return m.ep[0].DownloadDeviceKV(seq, layer, kv, start, n)
	case len(m.pp) > 0:
		for s, g := range m.pp {
			lo, hi := m.ppRanges[s][0], m.ppRanges[s][1]
			if layer >= lo && layer < hi {
				return g.DownloadDeviceKV(seq, layer-lo, kv, start, n)
			}
		}
		return nil, nil, fmt.Errorf("llama: PP layer %d outside the stage ranges", layer)
	case len(m.tp) > 0:
		if m.tpKVShard {
			for r := range m.tp {
				if kv >= m.tpKVStarts[r] && kv < m.tpKVStarts[r]+m.tpKVCounts[r] {
					return m.tp[r].DownloadDeviceKV(seq, layer, kv-m.tpKVStarts[r], start, n)
				}
			}
			return nil, nil, fmt.Errorf("llama: TP kv head %d outside the shard ranges", kv)
		}
		return m.tp[0].DownloadDeviceKV(seq, layer, kv, start, n)
	case m.gpu != nil:
		return m.gpu.DownloadDeviceKV(seq, layer, kv, start, n)
	}
	return nil, nil, fmt.Errorf("llama: no device cache to download layer %d kv head %d", layer, kv)
}

// rememberPrefix publishes the blocks a prefill just completed.
func (m *Model) rememberPrefix(cache *PagedKVCache, tokens []int32, from int) error {
	if cache.pool.index == nil {
		return nil
	}
	for pos := from; pos < len(tokens); pos++ {
		if err := cache.rememberFullBlock(tokens, pos); err != nil {
			return err
		}
	}
	return nil
}

// logitsForCached returns the logits of the last prompt position when the whole
// prompt was already cached.
//
// The cache holds every position including the last one, so nothing has to be
// appended: the model only needs that position's attention (as a query over the
// cache it is already part of) and its projections. Running Forward here would
// recompute and re-append the position, which would either double-count it or write
// into a block that other sequences share.
//
// This is the case a long shared system prompt hits on every turn, so it is the one
// worth getting right rather than a corner case.
func (m *Model) logitsForCached(cache *PagedKVCache, tokens []int32, n int) ([]float32, error) {
	if n <= 0 || n > len(tokens) {
		return nil, fmt.Errorf("llama: cached prefix of %d positions for %d tokens", n, len(tokens))
	}
	cfg := m.W.Config
	pos := n - 1
	if err := m.embed(int(tokens[pos])); err != nil {
		return nil, err
	}
	for l := range cfg.Layers {
		if err := m.attentionCached(cache, l, pos); err != nil {
			return nil, err
		}
		if err := m.feedForward(l); err != nil {
			return nil, err
		}
	}
	if err := m.finish(); err != nil {
		return nil, err
	}
	return m.logits, nil
}

// prefillRope flattens the rope tables for positions [startPos, startPos+n) into one n*half row
// per layer in [lo,hi). Device prefill takes the rows this way because every rank of a parallel
// prefill rotates with the same table, and the kernels index it by query row rather than by token.
func (m *Model) prefillRope(startPos, n, lo, hi int) (cos, sin [][]float32, err error) {
	half := m.W.Config.RopeDim / 2
	cos = make([][]float32, hi-lo)
	sin = make([][]float32, hi-lo)
	for i := lo; i < hi; i++ {
		rot := m.ropeFor(i)
		cos[i-lo] = make([]float32, n*half)
		sin[i-lo] = make([]float32, n*half)
		for p := range n {
			pos := startPos + p
			if pos >= len(rot.cos) {
				return nil, nil, fmt.Errorf("llama: prefill position %d outside the rope table (%d)", pos, len(rot.cos))
			}
			copy(cos[i-lo][p*half:(p+1)*half], rot.cos[pos])
			copy(sin[i-lo][p*half:(p+1)*half], rot.sin[pos])
		}
	}
	return cos, sin, nil
}

// Prefill appends tokens to cache starting at startPos in one batched pass and
// returns the logits of the last position.
//
// Only the last position's logits are computed. Generation continues from that
// row and nothing consumes the intermediate ones, so projecting all n rows onto
// the vocabulary would be the single most expensive part of a prefill spent on
// values that are then discarded -- on stories15M that projection is about 40%
// of the pass and grows with the vocabulary.
//
// The result is identical to calling Forward once per token: the same arithmetic
// in the same order, only with the projections restructured to process several
// rows together. The returned slice is owned by the model and is overwritten by
// the next forward pass; callers that need it past that point must copy.
//
// A returned error means the cache was not advanced, apart from the positions
// written by the layer that failed; callers treat a batched pass as
// all-or-nothing and must not decode after an error.
func (m *Model) Prefill(cache Cache, tokens []int32, startPos int) ([]float32, error) {
	return m.prefill(cache, tokens, startPos, false)
}

// prefillResidual runs one prompt and leaves every position's final residual row in the batch
// scratch instead of returning logits. Embed pools those rows, so a device prefill must download
// them: the logits-only entry points return nothing the pooling contract can use.
func (m *Model) prefillResidual(cache Cache, tokens []int32, startPos int) error {
	_, err := m.prefill(cache, tokens, startPos, true)
	return err
}

func (m *Model) prefill(cache Cache, tokens []int32, startPos int, residual bool) ([]float32, error) {
	cfg := m.W.Config
	n := len(tokens)
	if n == 0 {
		return nil, fmt.Errorf("llama: empty prefill")
	}
	if startPos < 0 || startPos+n > cache.Cap() {
		return nil, fmt.Errorf("llama: prefill [%d,%d) outside the cache (%d)", startPos, startPos+n, cache.Cap())
	}
	if cache.Len() != startPos {
		return nil, fmt.Errorf("llama: cache holds %d positions, prefilling at %d", cache.Len(), startPos)
	}
	if startPos+n > len(m.rope.cos) {
		return nil, fmt.Errorf("llama: prefill ends at %d, past the rope table (%d)", startPos+n, len(m.rope.cos))
	}
	for i, tok := range tokens {
		if tok < 0 || int(tok) >= cfg.VocabSize {
			return nil, fmt.Errorf("llama: token %d at index %d outside the vocabulary (%d)", tok, i, cfg.VocabSize)
		}
	}

	// `<=` would reallocate when n equals the buffer's size: wasted work rather than a wrong
	// answer, because every consumer slices to [:n*...] and a larger buffer reads correctly. No
	// behaviour distinguishes the two spellings, so no test can either; it is ` < ` because
	// equality needs no new allocation.
	if m.buf == nil || m.buf.n < n {
		m.buf = newBatch(cfg, n)
	}
	b := m.buf
	b.n = n

	if err := m.embedBatch(b, tokens); err != nil {
		return nil, err
	}
	// The single-device whole-layer path can run the prompt itself: one batched GEMM stack and
	// a causal prefill attention kernel keep the hidden rows and KV on the device. The CPU
	// prefill below remains the fallback and the reference for every other mode.
	// A prefix-indexed cache uploads its adopted host blocks into the device slot and writes the
	// new positions back into fresh host blocks; a cache without an index has device KV only.
	if m.deviceAttention && len(m.dcp) > 0 {
		if startPos > 0 && m.prefixUploadNeeded(cache) {
			if err := m.uploadDeviceCache(cache); err != nil {
				return nil, err
			}
		}
		seq, err := m.deviceSlotFor(cache)
		if err != nil {
			return nil, err
		}
		cos, sin, err := m.prefillRope(startPos, n, 0, cfg.Layers)
		if err != nil {
			return nil, err
		}
		var logits, rows []float32
		x := b.x[:n*cfg.Hidden]
		if err := m.tpRanksOn(m.dcp, func(rank int, g *qmat.GPU) error {
			var (
				out []float32
				err error
			)
			if residual {
				out, err = g.DevicePrefillDCPResidual(seq, startPos, x, cos, sin)
			} else {
				out, err = g.DevicePrefillDCP(seq, startPos, x, cos, sin)
			}
			if err != nil {
				return fmt.Errorf("DCP prefill rank %d: %w", rank, err)
			}
			if rank == 0 {
				logits, rows = out, out
			}
			return nil
		}); err != nil {
			return nil, err
		}
		if residual {
			if err := m.copyResidualRows(rows, n); err != nil {
				return nil, err
			}
			if err := m.writeBackDeviceKV(cache, startPos, n); err != nil {
				return nil, err
			}
			cache.setLen(startPos + n)
			return nil, nil
		}
		if len(logits) == 0 {
			return nil, fmt.Errorf("llama: DCP prefill returned no logits")
		}
		if err := m.writeBackDeviceKV(cache, startPos, n); err != nil {
			return nil, err
		}
		cache.setLen(startPos + n)
		m.capLogits(logits)
		return logits, nil
	}
	if m.deviceAttention && len(m.tp) > 0 && m.tpNCCL {
		if startPos > 0 && m.prefixUploadNeeded(cache) {
			if err := m.uploadDeviceCache(cache); err != nil {
				return nil, err
			}
		}
		seq, err := m.deviceSlotFor(cache)
		if err != nil {
			return nil, err
		}
		cos, sin, err := m.prefillRope(startPos, n, 0, cfg.Layers)
		if err != nil {
			return nil, err
		}
		var logits, rows []float32
		x := b.x[:n*cfg.Hidden]
		if err := m.tpRanks(func(rank int, g *qmat.GPU) error {
			var (
				out []float32
				err error
			)
			if residual {
				out, err = g.DevicePrefillTPResidual(seq, startPos, x, cos, sin)
			} else {
				out, err = g.DevicePrefillTP(seq, startPos, x, cos, sin)
			}
			if err != nil {
				return fmt.Errorf("TP prefill rank %d: %w", rank, err)
			}
			if rank == 0 {
				logits, rows = out, out
			}
			return nil
		}); err != nil {
			return nil, err
		}
		if residual {
			if err := m.copyResidualRows(rows, n); err != nil {
				return nil, err
			}
			if err := m.writeBackDeviceKV(cache, startPos, n); err != nil {
				return nil, err
			}
			cache.setLen(startPos + n)
			return nil, nil
		}
		if len(logits) == 0 {
			return nil, fmt.Errorf("llama: TP prefill returned no logits")
		}
		if err := m.writeBackDeviceKV(cache, startPos, n); err != nil {
			return nil, err
		}
		cache.setLen(startPos + n)
		m.capLogits(logits)
		return logits, nil
	}
	if m.deviceAttention && len(m.pp) > 0 {
		if startPos > 0 && m.prefixUploadNeeded(cache) {
			if err := m.uploadDeviceCache(cache); err != nil {
				return nil, err
			}
		}
		seq, err := m.deviceSlotFor(cache)
		if err != nil {
			return nil, err
		}
		hidden := b.x[:n*cfg.Hidden]
		for s, g := range m.pp {
			start, end := m.ppRanges[s][0], m.ppRanges[s][1]
			cos, sin, err := m.prefillRope(startPos, n, start, end)
			if err != nil {
				return nil, err
			}
			if s < len(m.pp)-1 {
				hidden, err = g.DevicePrefillHidden(seq, startPos, hidden, cos, sin)
				if err != nil {
					return nil, fmt.Errorf("llama: PP prefill stage %d (local %d hidden): %w", s, len(hidden), err)
				}
			} else {
				if residual {
					rows, err := g.DevicePrefillResidual(seq, startPos, hidden, cos, sin)
					if err != nil {
						return nil, fmt.Errorf("llama: PP prefill final stage %d (local %d hidden): %w", s, len(hidden), err)
					}
					if err := m.copyResidualRows(rows, n); err != nil {
						return nil, err
					}
					if err := m.writeBackDeviceKV(cache, startPos, n); err != nil {
						return nil, err
					}
					cache.setLen(startPos + n)
					return nil, nil
				}
				logits, err := g.DevicePrefill(seq, startPos, hidden, cos, sin)
				if err != nil {
					return nil, fmt.Errorf("llama: PP prefill final stage %d (local %d hidden): %w", s, len(hidden), err)
				}
				if err := m.writeBackDeviceKV(cache, startPos, n); err != nil {
					return nil, err
				}
				cache.setLen(startPos + n)
				m.capLogits(logits)
				return logits, nil
			}
		}
	}
	if m.deviceAttention && len(m.ep) > 0 {
		if startPos > 0 && m.prefixUploadNeeded(cache) {
			if err := m.uploadDeviceCache(cache); err != nil {
				return nil, err
			}
		}
		out, err := m.prefillEPDevice(b, cache, startPos, n, residual)
		if err != nil {
			return nil, err
		}
		if err := m.writeBackDeviceKV(cache, startPos, n); err != nil {
			return nil, err
		}
		cache.setLen(startPos + n)
		if residual {
			return nil, nil
		}
		return out, nil
	}
	if m.deviceAttention && m.gpu != nil && len(m.pp) == 0 && len(m.tp) == 0 && len(m.dcp) == 0 {
		if startPos > 0 && m.prefixUploadNeeded(cache) {
			if err := m.uploadDeviceCache(cache); err != nil {
				return nil, err
			}
		}
		seq, err := m.deviceSlotFor(cache)
		if err != nil {
			return nil, err
		}
		cos, sin, err := m.prefillRope(startPos, n, 0, cfg.Layers)
		if err != nil {
			return nil, err
		}
		if residual {
			rows, err := m.gpu.DevicePrefillResidual(seq, startPos, b.x[:n*cfg.Hidden], cos, sin)
			if err != nil {
				return nil, err
			}
			if err := m.copyResidualRows(rows, n); err != nil {
				return nil, err
			}
			if err := m.writeBackDeviceKV(cache, startPos, n); err != nil {
				return nil, err
			}
			cache.setLen(startPos + n)
			return nil, nil
		}
		out, err := m.gpu.DevicePrefill(seq, startPos, b.x[:n*cfg.Hidden], cos, sin)
		if err != nil {
			return nil, err
		}
		if err := m.writeBackDeviceKV(cache, startPos, n); err != nil {
			return nil, err
		}
		cache.setLen(startPos + n)
		m.capLogits(out)
		return out, nil
	}
	for l := range cfg.Layers {
		if err := m.attentionBatch(b, cache, l, startPos); err != nil {
			return nil, err
		}
		if err := m.feedForwardBatch(b, cfg, l); err != nil {
			return nil, err
		}
	}
	cache.setLen(startPos + n)
	if m.deviceAttention {
		if err := m.uploadDeviceCache(cache); err != nil {
			return nil, err
		}
	}
	if residual {
		return nil, nil
	}

	if err := m.finishBatch(b); err != nil {
		return nil, err
	}
	return b.logits, nil
}

// copyResidualRows copies the device prefill's final hidden rows into the batch scratch Embed
// pools from. The count is checked rather than trusted: a prefill variant returning logits here
// would otherwise be sliced as residuals and pool a vocabulary distribution.
func (m *Model) copyResidualRows(rows []float32, n int) error {
	cfg := m.W.Config
	if len(rows) != n*cfg.Hidden {
		return fmt.Errorf("llama: device prefill returned %d residual values for %d rows of hidden %d",
			len(rows), n, cfg.Hidden)
	}
	copy(m.buf.x[:n*cfg.Hidden], rows)
	return nil
}

// embedBatch gathers the embedding rows for every token.
func (m *Model) embedBatch(b *batch, tokens []int32) error {
	h := m.W.Config.Hidden
	for i, tok := range tokens {
		if err := m.embedRow(b.x[i*h:(i+1)*h], int(tok)); err != nil {
			return err
		}
	}
	return nil
}

// attentionBatch runs one block's attention for every position in the batch.
func (m *Model) attentionBatch(b *batch, cache Cache, l, startPos int) error {
	cfg := m.W.Config
	layer := &m.W.Layers[l]
	n := b.n
	qdim := cfg.Heads * cfg.HeadDim
	kvdim := cfg.kvDim()

	if err := m.normRowWise(rowsFromBatch(b, cfg), layer.attnNorm); err != nil {
		return err
	}
	if err := m.projectQKV(l, b.q, b.k, b.v, b.xn, n, qdim, kvdim, cfg.Hidden); err != nil {
		return err
	}
	if err := m.addBiasTo(layer, b.q, b.k, b.v, n); err != nil {
		return err
	}

	// Rotate every position with its own table entry, but do not store it yet:
	// a row may only attend to positions up to and including itself. Writing the
	// whole batch into the cache first would let every row see the future, which
	// is exactly the mask a decoder is supposed to enforce.
	// Per head, before the rotation, for every row at once: the batch lays heads out
	// contiguously within each row, so one call covers n rows of Heads heads each.
	if err := m.normQK(layer, b.q[:n*qdim], b.k[:n*kvdim], n*cfg.Heads, n*cfg.KVHeads); err != nil {
		return err
	}
	rot := m.ropeFor(l)
	for i := range n {
		pos := startPos + i
		for h := range cfg.Heads {
			off := i*qdim + h*cfg.HeadDim
			if err := rot.apply(b.q[off:off+cfg.HeadDim], pos); err != nil {
				return err
			}
		}
		for h := range cfg.KVHeads {
			off := i*kvdim + h*cfg.HeadDim
			if err := rot.apply(b.k[off:off+cfg.HeadDim], pos); err != nil {
				return err
			}
		}
	}

	params := attentionParams(cfg)
	group := cfg.Heads / cfg.KVHeads

	// Store the whole batch first, in position order, then attend. Writing first is safe
	// because every row's read is bounded by its own position: spans is asked for m2 rows
	// and each row of the batch is stored at its own offset, so a row cannot see a later
	// one whatever order the writes happened in. The writes still go in position order
	// because a paged cache appends a block per position boundary and refuses to skip
	// one.
	for i := range n {
		pos := startPos + i
		kRow := b.k[i*kvdim : (i+1)*kvdim]
		vRow := b.v[i*kvdim : (i+1)*kvdim]
		if _, _, err := cache.appendKV(l, kRow, vRow, pos); err != nil {
			return err
		}
	}

	// The positions are independent once the keys and values are stored, so they run in
	// parallel. Each worker needs its own score buffer: scores is per head and per
	// position, and sharing one would let two workers interleave writes into the same
	// slice. The buffers are rented per layer rather than allocated per position, which
	// is the difference between a few megabytes and a few gigabytes of garbage.
	// One buffer per worker the round will actually use, not per configured worker.
	// Parallel splits n positions across min(workers, n) goroutines, so asking for more
	// buffers than that allocates ones nothing can ever index: a deliberately large
	// --workers on a long-context model reserved gigabytes of score buffers per layer and
	// made a single request tens of times slower.
	scorers := m.scoreBuffers(n)
	// attErr is written by whichever worker fails first and read after the group joins, so
	// the write needs a lock: several workers can fail at once, and an unsynchronised shared
	// error is a data race the detector reports rather than a value anyone reads wrong. The
	// cost is a mutex taken only on the failure path -- the success path never touches it.
	var (
		attMu  sync.Mutex
		attErr error
	)
	m.run.Parallel(n, func(i, slot int) {
		sc := scorers[slot]
		pos := startPos + i
		m2 := pos + 1
		for h := range cfg.Heads {
			kv := h / group
			keys, values, err := cache.spans(l, kv, m2)
			if err != nil {
				attMu.Lock()
				attErr = err
				attMu.Unlock()
				return
			}
			if w := windowFor(cfg, l); w > 0 {
				keys = trimSpans(keys, w)
				values = trimSpans(values, w)
			}
			nWin := spanRows(keys)
			qOff := i*qdim + h*cfg.HeadDim
			qh := b.q[qOff : qOff+cfg.HeadDim]
			out := b.attn[i*qdim+h*cfg.HeadDim : i*qdim+(h+1)*cfg.HeadDim]
			if err := attend(qh, keys, values, nWin, sc, out, params); err != nil {
				attMu.Lock()
				attErr = err
				attMu.Unlock()
				return
			}
		}
	})
	if attErr != nil {
		return attErr
	}

	if err := m.matMulTransposed(b.attnOut, layer.wo, layer.qwo, b.attn, n, cfg.Hidden, qdim); err != nil {
		return err
	}
	if err := m.postNormRows(b.attnOut, layer.attnPostNorm, n); err != nil {
		return err
	}
	return kernel.AddInPlace(b.x[:n*cfg.Hidden], b.attnOut[:n*cfg.Hidden])
}

// feedForwardBatch runs one block's feed-forward network for every row.
func (m *Model) feedForwardBatch(b *batch, cfg Config, l int) error {
	return m.feedForwardRows(rowsFromBatch(b, cfg), l, &m.W.Layers[l], cfg)
}

// finishBatch normalizes the last position and projects it onto the vocabulary.
//
// The other rows are deliberately dropped: they exist to build the KV cache, and
// their logits have no reader.
func (m *Model) finishBatch(b *batch) error {
	cfg := m.W.Config
	n := b.n
	last := b.x[(n-1)*cfg.Hidden : n*cfg.Hidden]
	// Reuse the first row of xn as scratch; every row's normalized form has been
	// consumed by the layers by this point.
	xn := b.xn[:cfg.Hidden]
	if err := kernel.RMSNorm(xn, last, m.W.OutputNorm, cfg.RMSNormEps); err != nil {
		return err
	}
	if err := m.matVec(b.logits, m.outputWeight(), m.outputQuant(), xn, cfg.VocabSize, cfg.Hidden); err != nil {
		return err
	}
	m.capLogits(b.logits)
	return nil
}

// finishDeviceLogits returns the batch's logit rows after applying the final softcap to each
// row. Device paths write directly into b.logits, which may be larger than this batch because the
// decode buffer only grows; slicing and capping here keeps every device exit on the same contract
// as the CPU path.
func (b *decodeBatch) finishDeviceLogits(n int) []float32 {
	cfg := b.cfg
	logits := b.logits[:n*cfg.VocabSize]
	for r := range n {
		kernel.Softcap(logits[r*cfg.VocabSize:(r+1)*cfg.VocabSize], cfg.FinalSoftcap)
	}
	return logits
}

// DecodeStep advances several sequences by one token each in a single pass.
//
// This is the batched form of Forward. Each request decodes one token at its own
// position, and the tokens, positions, and caches differ per sequence, but the
// projections are the same weights against one row per sequence. Running them as
// one matrix-matrix product reads each weight once for the whole batch instead of
// once per sequence, which is what turns concurrency into throughput rather than
// only into fairness.
//
// Only attention is per sequence: its causal mask, its cache, and its position
// are per request, and its cost is small next to the projections.
//
// The result is one logits row per request, in request order, and is
// bit-identical to calling Forward once per request: every row is computed by the
// same arithmetic in the same order. The returned slice is owned by the model and
// is overwritten by the next pass; callers must copy what they keep.
//
// A returned error leaves the caches in an unspecified but individually
// consistent state: a batch either advances every cache or reports an error, and
// the caller must not keep decoding after one.
func (m *Model) DecodeStep(caches []Cache, tokens []int32) ([]float32, error) {
	cfg := m.W.Config
	n := len(tokens)
	if n == 0 {
		return nil, fmt.Errorf("llama: empty decode batch")
	}
	if len(caches) != n {
		return nil, fmt.Errorf("llama: %d tokens but %d caches", n, len(caches))
	}
	for i, tok := range tokens {
		// The upper half repeats weights.go's embedRow check, so flipping it to `>` still refuses
		// a token at exactly VocabSize -- one layer down, with a different message. That makes it
		// mutation-equivalent by outcome, and TestDecodeStepRejectsBothEndsOfTheVocabulary says
		// so rather than claiming to distinguish the two guards. The lower half is not redundant
		// the same way: a negative token makes embedRow's offset negative while off+Hidden can
		// still land inside the table.
		if tok < 0 || int(tok) >= cfg.VocabSize {
			return nil, fmt.Errorf("llama: token %d at index %d outside the vocabulary (%d)", tok, i, cfg.VocabSize)
		}
		c := caches[i]
		if c == nil {
			return nil, fmt.Errorf("llama: cache %d is nil", i)
		}
		// A decode step appends exactly one position at the cache's current end.
		if c.Len() >= c.Cap() {
			return nil, fmt.Errorf("llama: cache %d is full at %d positions", i, c.Len())
		}
		if c.Len() >= len(m.rope.cos) {
			return nil, fmt.Errorf("llama: cache %d at %d is past the rope table (%d)", i, c.Len(), len(m.rope.cos))
		}
	}

	if m.dbuf == nil || m.dbuf.n < n {
		m.dbuf = newDecodeBatch(cfg, n)
	}
	b := m.dbuf
	b.n = n
	if n == 1 {
		b.ensureHeadScores()
	}
	if m.deviceAttention {
		for i, tok := range tokens {
			if err := b.embed(m, i, int(tok)); err != nil {
				return nil, err
			}
		}
		if len(m.dcp) > 0 {
			cfg := m.W.Config
			seqs := make([]int, len(tokens))
			poses := make([]int, len(tokens))
			cos := make([][][]float32, len(tokens))
			sin := make([][][]float32, len(tokens))
			for i := range tokens {
				seq, err := m.deviceSlotFor(caches[i])
				if err != nil {
					return nil, err
				}
				seqs[i], poses[i] = seq, caches[i].Len()
				cos[i] = make([][]float32, cfg.Layers)
				sin[i] = make([][]float32, cfg.Layers)
				for l := range cfg.Layers {
					rot := m.ropeFor(l)
					if poses[i] >= len(rot.cos) {
						return nil, fmt.Errorf("llama: DCP position %d outside the rope table (%d)", poses[i], len(rot.cos))
					}
					cos[i][l], sin[i][l] = rot.cos[poses[i]], rot.sin[poses[i]]
				}
			}
			var logits [][]float32
			if err := m.tpRanksOn(m.dcp, func(rank int, g *qmat.GPU) error {
				out, err := g.DeviceDCPTokensNCCL(seqs, poses, b.x[:len(tokens)*cfg.Hidden], cos, sin)
				if err != nil {
					return err
				}
				if rank == 0 {
					logits = out
				}
				return nil
			}); err != nil {
				return nil, err
			}
			if len(logits) != len(tokens) {
				return nil, fmt.Errorf("llama: DCP batch decode returned %d logit rows, want %d",
					len(logits), len(tokens))
			}
			for i := range tokens {
				if len(logits[i]) != cfg.VocabSize {
					return nil, fmt.Errorf("llama: DCP batch row %d has %d logits, want %d",
						i, len(logits[i]), cfg.VocabSize)
				}
				copy(b.logits[i*cfg.VocabSize:(i+1)*cfg.VocabSize], logits[i])
			}
			// One o-partial collective per layer and token; each rank contributes Hidden*4 bytes.
			m.tpAllReduceCalls += uint64(cfg.Layers * len(tokens))
			m.tpAllReduceBytes += uint64(cfg.Layers * len(tokens) * cfg.Hidden * 4)
			for _, c := range caches {
				c.setLen(c.Len() + 1)
			}
			return b.finishDeviceLogits(n), nil
		}
		if len(m.tp) > 0 {
			cfg := m.W.Config
			if m.tpNCCL {
				// Every rank enters the same collectives in the same order. DeviceTPTokenNCCL
				// queues the whole token in one dispatch; DeviceTPTokensNCCL groups each layer's
				// all-reduce across the batch, so a step pays two collectives per layer instead
				// of two per sequence. Rank 0 finishes with the logits.
				seqs := make([]int, len(tokens))
				poses := make([]int, len(tokens))
				cos := make([][][]float32, len(tokens))
				sin := make([][][]float32, len(tokens))
				for i := range tokens {
					seq, err := m.deviceSlotFor(caches[i])
					if err != nil {
						return nil, err
					}
					seqs[i], poses[i] = seq, caches[i].Len()
					cos[i] = make([][]float32, cfg.Layers)
					sin[i] = make([][]float32, cfg.Layers)
					for l := range cfg.Layers {
						rot := m.ropeFor(l)
						if poses[i] >= len(rot.cos) {
							return nil, fmt.Errorf("llama: TP position %d outside the rope table (%d)", poses[i], len(rot.cos))
						}
						cos[i][l], sin[i][l] = rot.cos[poses[i]], rot.sin[poses[i]]
					}
				}
				var logits [][]float32
				if len(tokens) == 1 {
					if err := m.tpRanks(func(rank int, g *qmat.GPU) error {
						out, err := g.DeviceTPTokenNCCL(seqs[0], poses[0],
							b.x[:cfg.Hidden], cos[0], sin[0])
						if err != nil {
							return err
						}
						if rank == 0 {
							logits = [][]float32{out}
						}
						return nil
					}); err != nil {
						return nil, err
					}
				} else if err := m.tpRanks(func(rank int, g *qmat.GPU) error {
					out, err := g.DeviceTPTokensNCCL(seqs, poses, b.x[:len(tokens)*cfg.Hidden], cos, sin)
					if err != nil {
						return err
					}
					if rank == 0 {
						logits = out
					}
					return nil
				}); err != nil {
					return nil, err
				}
				if len(logits) != len(tokens) {
					return nil, fmt.Errorf("llama: TP batch decode returned %d logit rows, want %d",
						len(logits), len(tokens))
				}
				for i := range tokens {
					if len(logits[i]) != cfg.VocabSize {
						return nil, fmt.Errorf("llama: TP batch row %d has %d logits, want %d",
							i, len(logits[i]), cfg.VocabSize)
					}
					copy(b.logits[i*cfg.VocabSize:(i+1)*cfg.VocabSize], logits[i])
				}
				m.tpAllReduceCalls += uint64(2 * len(m.tp) * cfg.Layers)
				m.tpAllReduceBytes += uint64(2 * len(m.tp) * cfg.Layers * len(tokens) * cfg.Hidden * 4)
				for _, c := range caches {
					c.setLen(c.Len() + 1)
				}
				return b.finishDeviceLogits(n), nil
			}
			for i := range tokens {
				cache := caches[i]
				seq, err := m.deviceSlotFor(cache)
				if err != nil {
					return nil, err
				}
				pos := cache.Len()
				hidden := b.x[i*cfg.Hidden : (i+1)*cfg.Hidden]
				for l := range cfg.Layers {
					rot := m.ropeFor(l)
					if pos >= len(rot.cos) {
						return nil, fmt.Errorf("llama: TP position %d outside the rope table (%d)", pos, len(rot.cos))
					}
					attnSum := make([]float32, cfg.Hidden)
					for _, g := range m.tp {
						part, err := g.DeviceTPAttention(seq, l, pos, hidden, rot.cos[pos], rot.sin[pos])
						if err != nil {
							return nil, err
						}
						for j := range attnSum {
							attnSum[j] += part[j]
						}
						m.tpAllReduceCalls++
						m.tpAllReduceBytes += uint64(cfg.Hidden * 4)
					}
					mid := make([]float32, cfg.Hidden)
					for j := range mid {
						mid[j] = hidden[j] + attnSum[j]
					}
					ffnSum := make([]float32, cfg.Hidden)
					for _, g := range m.tp {
						part, err := g.DeviceTPFFN(l, mid)
						if err != nil {
							return nil, err
						}
						for j := range ffnSum {
							ffnSum[j] += part[j]
						}
						m.tpAllReduceCalls++
						m.tpAllReduceBytes += uint64(cfg.Hidden * 4)
					}
					for j := range hidden {
						hidden[j] = mid[j] + ffnSum[j]
					}
				}
				logits, err := m.tp[0].DeviceTPFinish(hidden)
				if err != nil {
					return nil, err
				}
				copy(b.logits[i*cfg.VocabSize:(i+1)*cfg.VocabSize], logits)
			}
			for _, c := range caches {
				c.setLen(c.Len() + 1)
			}
			return b.finishDeviceLogits(n), nil
		}
		if m.pp != nil {
			if n > 1 {
				seqs := make([]int, n)
				poses := make([]int, n)
				for i := range tokens {
					seq, err := m.deviceSlotFor(caches[i])
					if err != nil {
						return nil, err
					}
					seqs[i], poses[i] = seq, caches[i].Len()
				}
				hidden := b.x[:n*cfg.Hidden]
				for s, g := range m.pp {
					start, end := m.ppRanges[s][0], m.ppRanges[s][1]
					cos := make([][][]float32, n)
					sin := make([][][]float32, n)
					for i := range n {
						cos[i] = make([][]float32, end-start)
						sin[i] = make([][]float32, end-start)
						for l := start; l < end; l++ {
							rot := m.ropeFor(l)
							if poses[i] >= len(rot.cos) {
								return nil, fmt.Errorf("llama: pipeline position %d outside the rope table (%d)", poses[i], len(rot.cos))
							}
							cos[i][l-start], sin[i][l-start] = rot.cos[poses[i]], rot.sin[poses[i]]
						}
					}
					out, err := g.DeviceForwardBatch(seqs, poses, hidden, cos, sin)
					if err != nil {
						return nil, fmt.Errorf("llama: pipeline stage %d batch: %w", s, err)
					}
					if s == len(m.pp)-1 {
						for i := range n {
							copy(b.logits[i*cfg.VocabSize:(i+1)*cfg.VocabSize], out[i])
						}
						break
					}
					hidden = make([]float32, n*cfg.Hidden)
					for i := range n {
						copy(hidden[i*cfg.Hidden:(i+1)*cfg.Hidden], out[i])
					}
				}
				for _, c := range caches {
					c.setLen(c.Len() + 1)
				}
				return b.finishDeviceLogits(n), nil
			}
			// One goroutine per sequence keeps all stages busy: while stage 0 works on
			// sequence i+1, stage 1 can process sequence i. Each stage's qmat worker still
			// serializes its own calls, but the host no longer waits for a whole sequence
			// before starting the next one.
			run := func(i int) error {
				cache := caches[i]
				seq, err := m.deviceSlotFor(cache)
				if err != nil {
					return err
				}
				pos := cache.Len()
				hidden := b.x[i*cfg.Hidden : (i+1)*cfg.Hidden]
				for s, g := range m.pp {
					start, end := m.ppRanges[s][0], m.ppRanges[s][1]
					cos := make([][]float32, end-start)
					sin := make([][]float32, end-start)
					for l := start; l < end; l++ {
						rot := m.ropeFor(l)
						if pos >= len(rot.cos) {
							return fmt.Errorf("llama: pipeline position %d outside the rope table (%d)", pos, len(rot.cos))
						}
						cos[l-start], sin[l-start] = rot.cos[pos], rot.sin[pos]
					}
					out, err := g.DeviceForward(seq, pos, hidden, cos, sin)
					if err != nil {
						return err
					}
					if s == len(m.pp)-1 {
						copy(b.logits[i*cfg.VocabSize:(i+1)*cfg.VocabSize], out)
					} else {
						hidden = out
					}
				}
				return nil
			}
			if n == 1 {
				if err := run(0); err != nil {
					return nil, err
				}
			} else {
				errs := make(chan error, n)
				var wg sync.WaitGroup
				for i := range tokens {
					wg.Go(func() {
						if err := run(i); err != nil {
							errs <- fmt.Errorf("llama: pipeline sequence %d: %w", i, err)
						}
					})
				}
				wg.Wait()
				close(errs)
				if err := <-errs; err != nil {
					return nil, err
				}
			}
			for _, c := range caches {
				c.setLen(c.Len() + 1)
			}
			return b.finishDeviceLogits(n), nil
		}
		if len(m.ep) > 0 {
			return m.decodeEPDevice(b, caches, tokens)
		}
		if n > 1 {
			seqs := make([]int, n)
			poses := make([]int, n)
			cos := make([][][]float32, n)
			sin := make([][][]float32, n)
			for i := range tokens {
				seq, err := m.deviceSlotFor(caches[i])
				if err != nil {
					return nil, err
				}
				seqs[i], poses[i] = seq, caches[i].Len()
				cos[i] = make([][]float32, cfg.Layers)
				sin[i] = make([][]float32, cfg.Layers)
				for l := range cfg.Layers {
					rot := m.ropeFor(l)
					if poses[i] >= len(rot.cos) {
						return nil, fmt.Errorf("llama: device forward position %d outside the rope table (%d)", poses[i], len(rot.cos))
					}
					cos[i][l], sin[i][l] = rot.cos[poses[i]], rot.sin[poses[i]]
				}
			}
			out, err := m.gpu.DeviceForwardBatch(seqs, poses, b.x[:n*cfg.Hidden], cos, sin)
			if err != nil {
				return nil, err
			}
			for i := range n {
				copy(b.logits[i*cfg.VocabSize:(i+1)*cfg.VocabSize], out[i])
			}
			for _, c := range caches {
				c.setLen(c.Len() + 1)
			}
			return b.finishDeviceLogits(n), nil
		}
		for i := range tokens {
			cache := caches[i]
			seq, err := m.deviceSlotFor(cache)
			if err != nil {
				return nil, err
			}
			pos := cache.Len()
			cos := make([][]float32, cfg.Layers)
			sin := make([][]float32, cfg.Layers)
			for l := range cfg.Layers {
				rot := m.ropeFor(l)
				if pos >= len(rot.cos) {
					return nil, fmt.Errorf("llama: device forward position %d outside the rope table (%d)", pos, len(rot.cos))
				}
				cos[l], sin[l] = rot.cos[pos], rot.sin[pos]
			}
			out, err := m.gpu.DeviceForward(seq, pos, b.x[i*cfg.Hidden:(i+1)*cfg.Hidden], cos, sin)
			if err != nil {
				return nil, err
			}
			copy(b.logits[i*cfg.VocabSize:(i+1)*cfg.VocabSize], out)
		}
		for _, c := range caches {
			c.setLen(c.Len() + 1)
		}
		return b.finishDeviceLogits(n), nil
	}

	// The pass itself, so the single-stream quantized shape can run it inside a kernel session
	// (see the call site below). Every error path is unchanged: the work stops where it did
	// before and a failure still leaves each cache consistent with a shorter sequence.
	step := func() error {
		for i, tok := range tokens {
			if err := b.embed(m, i, int(tok)); err != nil {
				return err
			}
		}
		for l := range cfg.Layers {
			if err := b.attention(m, caches, l); err != nil {
				return err
			}
			if err := b.feedForward(m, l); err != nil {
				return err
			}
		}
		// Advance every cache only after the whole pass succeeded, matching Forward's
		// contract: a failure leaves each cache consistent with a shorter sequence.
		for _, c := range caches {
			c.setLen(c.Len() + 1)
		}
		return b.finish(m)
	}

	// One quantized sequence is the dependency-chain shape a session exists for: every layer's
	// four projections share one activation row, so each dispatch is a pure barrier in front of
	// the next projection, and a spawn per projection pays wake-and-join for work that is
	// already waiting. RunSession keeps a fixed group of workers spinning for the whole pass and
	// turns Parallel/split into stages they are already watching. Measured on a Qwen2.5-0.5B
	// Q4_0: 23.2-23.5 tok/s for the spawn path against 39-42 here, at about twice the CPU time
	// per token.
	//
	// Plain CPU batches stay on the spawn path: a batched pass has its own barrier count and
	// would need its own measurement before it can claim the same gain. EP batches are the
	// exception: their projections and expert FFNs are on the GPU, so the remaining Parallel
	// work is the per-layer attention head dispatch, where the session removes the spawn cost
	// (measured on TinyMixtral EP2 batch 8, 666.9-723.3 -> 767.1-805.5 tok/s across three
	// interleaved rounds). Installing session state on m.run is safe only because a Model is
	// not safe for concurrent use, which its doc comment already requires.
	//
	// A model whose every encoded matrix lives on the device skips the session even for one
	// sequence: the session's benefit is making the CPU row dots' spawn cost disappear, and
	// those are exactly the row dots the device took over, so its participants would spin with
	// no work to wait for. The selective upload keeps q/k/v/o on the CPU, and there the session
	// is the shape that makes those projections fast.
	if (n == 1 || len(m.ep) > 0) && m.W.Quantized() && !m.gpuCoversAll && (!m.gpuFast || m.gpuFastSession) {
		var err error
		m.run.RunSession(func() { err = step() })
		if err != nil {
			return nil, err
		}
	} else if err := step(); err != nil {
		return nil, err
	}
	// Sliced to the batch that ran, not to the buffer. m.dbuf is reused across calls and
	// only grows, so after a four-sequence step a two-sequence step would otherwise hand back
	// a 4*VocabSize slice whose last two rows are the previous call's logits -- measured,
	// 1452 values returned for a batch that wanted 726. The engine slices by its own batch
	// length and is unaffected, but a length-returned contract that silently means "whatever
	// the largest batch so far was" is a trap for the next caller.
	return b.logits[:n*cfg.VocabSize], nil
}

// decodeBatch holds the per-batch scratch for DecodeStep.
//
// It is separate from batch because prefill and decode need different shapes: a
// prefill keeps a score vector sized to the context and projects only its last
// row, while a decode projects every row and touches each sequence's own cache.
type decodeBatch struct {
	n   int // sequences in flight
	cfg Config

	x       []float32 // [n, hidden] residual stream
	xn      []float32 // [n, hidden] normalized input to a sublayer
	q       []float32 // [n, heads*headDim]
	k       []float32 // [n, kvHeads*headDim]
	v       []float32 // [n, kvHeads*headDim]
	attn    []float32 // [n, heads*headDim] attention output before wo
	attnOut []float32 // [n, hidden] after wo, also reused for the down projection
	gate    []float32 // [n, ffn]
	up      []float32 // [n, ffn]

	expertProj []float32   // [n, ffn] MoE scratch, see batch
	expertFFN  []float32   // [n, hidden]
	scores     [][]float32 // per sequence, one head's logits over its own context
	// headScores is allocated only for a single-sequence decode, where it gives every head its
	// own logits buffer so the head loop can run in parallel without two workers writing the
	// same slice. For n > 1 the serial per-sequence loop keeps scores.
	headScores [][]float32
	// workerScores gives every concurrently running attention worker its own score buffer for
	// a batched decode. Slots come from Runner.Parallel and are distinct per active worker; a
	// shared buffer would let two heads corrupt each other's softmax.
	workerScores [][]float32
	logits       []float32 // [n, vocab] one row per sequence
}

// newDecodeBatch allocates scratch for n sequences.
//
// The score vectors are allocated per sequence because each attends over its own
// cache, and those lengths differ. They are sized to the context once and reused,
// which keeps a steady-state decode free of allocation.
func newDecodeBatch(cfg Config, n int) *decodeBatch {
	qdim := cfg.Heads * cfg.HeadDim
	kvdim := cfg.kvDim()
	b := &decodeBatch{
		n:          n,
		cfg:        cfg,
		x:          make([]float32, n*cfg.Hidden),
		xn:         make([]float32, n*cfg.Hidden),
		q:          make([]float32, n*qdim),
		k:          make([]float32, n*kvdim),
		v:          make([]float32, n*kvdim),
		attn:       make([]float32, n*qdim),
		attnOut:    make([]float32, n*cfg.Hidden),
		gate:       make([]float32, n*cfg.FFN),
		up:         make([]float32, n*cfg.FFN),
		expertProj: make([]float32, n*cfg.FFN),
		expertFFN:  make([]float32, n*cfg.Hidden),
		scores:     make([][]float32, n),
		logits:     make([]float32, n*cfg.VocabSize),
	}
	for i := range b.scores {
		b.scores[i] = make([]float32, cfg.ContextLen)
	}
	if n == 1 {
		b.ensureHeadScores()
	}
	return b
}

// ensureHeadScores allocates one attention-logit buffer per head when a reused decode batch
// starts serving a single sequence. The steady-state single-stream path gets them from
// newDecodeBatch; this covers a batch that was first used for n > 1.
func (b *decodeBatch) ensureHeadScores() {
	if b.headScores != nil {
		return
	}
	b.headScores = make([][]float32, b.cfg.Heads)
	for i := range b.headScores {
		b.headScores[i] = make([]float32, b.cfg.ContextLen)
	}
}

// ensureWorkerScores returns one score buffer per concurrent worker, growing the pool to
// slots buffers the first time a larger batch runs.
func (b *decodeBatch) ensureWorkerScores(slots int) [][]float32 {
	if slots < 1 {
		slots = 1
	}
	for len(b.workerScores) < slots {
		b.workerScores = append(b.workerScores, make([]float32, b.cfg.ContextLen))
	}
	return b.workerScores[:slots]
}

// embed copies one sequence's token embedding into its row.
func (b *decodeBatch) embed(m *Model, row, token int) error {
	h := m.W.Config.Hidden
	return m.embedRow(b.x[row*h:(row+1)*h], token)
}

// attention runs one block's attention for every sequence in the batch.
//
// When parallelAttention is on, the (sequence, head) pairs are spread across the workers:
// each pair reads a cache and writes a disjoint output slice, so the batch and the head
// axes are both independent work. Each worker takes a score buffer from the pool indexed
// by its slot, because a shared buffer would let two concurrently softmaxed heads corrupt
// each other. That pool grows when a larger batch runs; the serial fallback below is the
// serialAttention switch's path.
//
// Attention was a small share of a CPU decode step (stories15M, 6 layers, 288 hidden, 6
// heads of 48, 64-token context: about 1.4% of the multiply-adds), but once the EP dense
// projections moved to the GPU it became the dominant CPU cost (a CPU profile showed about
// 70% of samples in attend), which is why the batch now spreads the pairs as well.
//
// The older single-sequence measurement, medians of five interleaved runs over 64 tokens:
// 3.031 s at --workers 1 and 2.513 s at --workers 128, 17% faster.
//
// The 17% is machine-dependent, and any figure here is a reading of one machine rather than a
// property of the code. On the 128-core EPYC 7742 (load average 10-33 during the runs) the same
// command pair gives 64.8 and 260.0 tok/s -- about 4x, not 17%. Same model, same 64 tokens, same
// interleaved median of five, and `--workers 128` there has 128 real cores to spread over rather
// than a share of them. Both numbers are true of their own machine; the shape of the conclusion
// survives (much less than the projections' ~98% share) while the size does not. Recompute with
//
//	orbix bench --model <stories15M-q4_0.gguf> --max-tokens 64 --workers 1
//	orbix bench --model <stories15M-q4_0.gguf> --max-tokens 64 --workers 128
//
// alternating the two at least five times and taking medians, which is what "interleaved"
// in the sentence above means.
func (b *decodeBatch) attention(m *Model, caches []Cache, l int) error {
	cfg := m.W.Config
	layer := &m.W.Layers[l]
	n := b.n
	qdim := cfg.Heads * cfg.HeadDim
	kvdim := cfg.kvDim()

	if err := m.normRowWise(rowsFromDecode(b, cfg), layer.attnNorm); err != nil {
		return err
	}
	// The projections are the batched part: [n, hidden] x [hidden, out]. A single-row batch is
	// the one-sequence decode shape and takes the fused q/k/v dispatch; more rows keep the
	// batched multiply, whose per-row dot products are interleaved.
	if n == 1 {
		if handled, err := m.epFastMatMulQKV(l, b.q, b.k, b.v, b.xn[:cfg.Hidden], 1); handled || err != nil {
			if err != nil {
				return err
			}
		} else if err := m.matVecQKV(b.q, b.k, b.v, b.xn[:cfg.Hidden], layer); err != nil {
			return err
		}
	} else if err := m.projectQKV(l, b.q, b.k, b.v, b.xn, n, qdim, kvdim, cfg.Hidden); err != nil {
		return err
	}
	if err := m.addBiasTo(layer, b.q, b.k, b.v, n); err != nil {
		return err
	}

	// Each sequence rotates at its own position and appends at its own cache end, at the
	// frequency this layer uses -- every sequence in the batch shares the layer, so the table
	// is chosen once.
	rot := m.ropeFor(l)
	params := attentionParams(cfg)
	group := cfg.Heads / cfg.KVHeads

	for r := range n {
		cache := caches[r]
		pos := cache.Len()
		qRow := b.q[r*qdim : (r+1)*qdim]
		kRow := b.k[r*kvdim : (r+1)*kvdim]
		vRow := b.v[r*kvdim : (r+1)*kvdim]

		if err := m.normQK(layer, qRow, kRow, cfg.Heads, cfg.KVHeads); err != nil {
			return err
		}
		for h := range cfg.Heads {
			if err := rot.apply(qRow[h*cfg.HeadDim:(h+1)*cfg.HeadDim], pos); err != nil {
				return err
			}
		}
		for h := range cfg.KVHeads {
			if err := rot.apply(kRow[h*cfg.HeadDim:(h+1)*cfg.HeadDim], pos); err != nil {
				return err
			}
		}
		if _, _, err := cache.appendKV(l, kRow, vRow, pos); err != nil {
			return err
		}
	}

	// A single-sequence decode has one position but several heads, and the heads are the only
	// independent work: each reads the same cache and q row, writes a disjoint out slice, and
	// needs its own logits buffer. A batch spreads (sequence, head) pairs across the workers the
	// same way: each pair writes a disjoint out slice and takes a slot's score buffer.
	if n == 1 && m.parallelAttention {
		b.ensureHeadScores()
		cache := caches[0]
		m2 := cache.Len() + 1
		qRow := b.q[:qdim]
		var (
			attMu  sync.Mutex
			attErr error
		)
		m.run.Parallel(cfg.Heads, func(h, _ int) {
			kv := h / group
			keys, values, err := cache.spans(l, kv, m2)
			if err != nil {
				attMu.Lock()
				attErr = err
				attMu.Unlock()
				return
			}
			if w := windowFor(cfg, l); w > 0 {
				keys = trimSpans(keys, w)
				values = trimSpans(values, w)
			}
			nWin := spanRows(keys)
			qh := qRow[h*cfg.HeadDim : (h+1)*cfg.HeadDim]
			out := b.attn[h*cfg.HeadDim : (h+1)*cfg.HeadDim]
			if err := attend(qh, keys, values, nWin, b.headScores[h], out, params); err != nil {
				attMu.Lock()
				attErr = err
				attMu.Unlock()
			}
		})
		if attErr != nil {
			return attErr
		}
	} else if m.parallelAttention {
		count := n * cfg.Heads
		slots := min(m.run.Workers(), count)
		scorers := b.ensureWorkerScores(slots)
		var (
			attMu  sync.Mutex
			attErr error
		)
		m.run.Parallel(count, func(i, slot int) {
			r := i / cfg.Heads
			h := i % cfg.Heads
			cache := caches[r]
			m2 := cache.Len() + 1
			kv := h / group
			keys, values, err := cache.spans(l, kv, m2)
			if err != nil {
				attMu.Lock()
				attErr = err
				attMu.Unlock()
				return
			}
			if w := windowFor(cfg, l); w > 0 {
				keys = trimSpans(keys, w)
				values = trimSpans(values, w)
			}
			nWin := spanRows(keys)
			qh := b.q[r*qdim+h*cfg.HeadDim : r*qdim+(h+1)*cfg.HeadDim]
			out := b.attn[r*qdim+h*cfg.HeadDim : r*qdim+(h+1)*cfg.HeadDim]
			if err := attend(qh, keys, values, nWin, scorers[slot], out, params); err != nil {
				attMu.Lock()
				attErr = err
				attMu.Unlock()
			}
		})
		if attErr != nil {
			return attErr
		}
	} else {
		for r := range n {
			cache := caches[r]
			m2 := cache.Len() + 1
			qRow := b.q[r*qdim : (r+1)*qdim]
			for h := range cfg.Heads {
				kv := h / group
				keys, values, err := cache.spans(l, kv, m2)
				if err != nil {
					return err
				}
				if w := windowFor(cfg, l); w > 0 {
					keys = trimSpans(keys, w)
					values = trimSpans(values, w)
				}
				nWin := spanRows(keys)
				qh := qRow[h*cfg.HeadDim : (h+1)*cfg.HeadDim]
				out := b.attn[r*qdim+h*cfg.HeadDim : r*qdim+(h+1)*cfg.HeadDim]
				if err := attend(qh, keys, values, nWin, b.scores[r], out, params); err != nil {
					return err
				}
			}
		}
	}

	if err := m.matMulTransposed(b.attnOut, layer.wo, layer.qwo, b.attn, n, cfg.Hidden, qdim); err != nil {
		return err
	}
	if err := m.postNormRows(b.attnOut, layer.attnPostNorm, n); err != nil {
		return err
	}
	return kernel.AddInPlace(b.x[:n*cfg.Hidden], b.attnOut[:n*cfg.Hidden])
}

// feedForward runs one block's feed-forward network for every row.
func (b *decodeBatch) feedForward(m *Model, l int) error {
	cfg := m.W.Config
	layer := &m.W.Layers[l]
	return m.feedForwardRows(rowsFromDecode(b, cfg), l, layer, cfg)
}

// finish normalizes every row and projects the batch onto the vocabulary.
func (b *decodeBatch) finish(m *Model) error {
	cfg := m.W.Config
	n := b.n
	for r := range n {
		row := b.x[r*cfg.Hidden : (r+1)*cfg.Hidden]
		out := b.xn[r*cfg.Hidden : (r+1)*cfg.Hidden]
		if err := kernel.RMSNorm(out, row, m.W.OutputNorm, cfg.RMSNormEps); err != nil {
			return err
		}
	}
	if err := m.matMulTransposed(b.logits, m.outputWeight(), m.outputQuant(), b.xn, n, cfg.VocabSize, cfg.Hidden); err != nil {
		return err
	}
	for r := range n {
		m.capLogits(b.logits[r*cfg.VocabSize : (r+1)*cfg.VocabSize])
	}
	return nil
}

// feedForwardMoERows runs a mixture-of-experts block for every row.
//
// Routing is per token, so the rows split into groups by chosen expert. The natural
// implementation runs each row through its experts one at a time, which for a prefill
// means n times the matmul launches. Grouping by expert instead lets one matmul cover
// every row that chose that expert, with one launch per distinct expert rather than per
// row -- the same arithmetic, far fewer calls.
//
// A token whose weight is zero contributes nothing, so a row joins an expert's group
// only when its weight is non-zero. That also keeps the accumulation order independent
// of how many rows happened to round to zero.
func (m *Model) feedForwardMoERows(r ffnRows, l int, layer *layer, cfg Config) error {
	n, hidden, ffn := r.n, r.hidden, r.ffn

	// Route every row first, so the grouping below is a pure rearrangement. The router
	// is one row per expert, so scoring is cheap next to the experts it selects.
	var assigned []expertAssignment
	for row := range n {
		in := r.xn[row*hidden : (row+1)*hidden]
		if err := m.matVec(m.routerLogits, layer.router, layer.qRouter, in, cfg.Experts, hidden); err != nil {
			return err
		}
		selected, weights := selectExperts(m.routerLogits, cfg.ExpertUsed)
		for i, e := range selected {
			if weights[i] == 0 {
				continue
			}
			assigned = append(assigned, expertAssignment{expert: e, row: row, weight: weights[i]})
		}
	}

	// Accumulate into a separate buffer: a row appears in several experts' outputs, and
	// adding straight into the residual stream would let a later expert see an earlier
	// one's contribution.
	clear(r.scatter[:n*hidden])

	// With expert-parallel ranks, each expert group runs on its owner GPU: the same grouped
	// rows and the same summation order as the CPU loop below, but one batched GEMM stack per
	// expert instead of the widened CPU matmuls.
	if len(m.ep) > 0 {
		var work []epGroupWork
		var rowsList [][]int
		var weightsList [][]float32
		for _, e := range distinctExperts(assigned) {
			var rows []int
			var weights []float32
			for _, a := range assigned {
				if a.expert == e {
					rows = append(rows, a.row)
					weights = append(weights, a.weight)
				}
			}
			if len(rows) == 0 {
				continue
			}
			gathered := make([]float32, len(rows)*hidden)
			for i, row := range rows {
				copy(gathered[i*hidden:(i+1)*hidden], r.xn[row*hidden:(row+1)*hidden])
			}
			work = append(work, epGroupWork{expert: e, x: gathered, n: len(rows)})
			rowsList = append(rowsList, rows)
			weightsList = append(weightsList, weights)
		}
		outs, err := m.runEPGroups(l, work)
		if err != nil {
			return err
		}
		for i, outsForExpert := range outs {
			rows, weights := rowsList[i], weightsList[i]
			for k, out := range outsForExpert {
				row := rows[k]
				w := weights[k]
				dst := r.scatter[row*hidden : (row+1)*hidden]
				for j := range dst {
					dst[j] += w * out[j]
				}
			}
		}
		return kernel.AddInPlace(r.x[:n*hidden], r.scatter[:n*hidden])
	}

	// One pass per distinct expert, ascending, so the accumulation order -- and the
	// float rounding it implies -- does not depend on map iteration.
	for _, e := range distinctExperts(assigned) {
		var rows []int
		var weights []float32
		for _, a := range assigned {
			if a.expert == e {
				rows = append(rows, a.row)
				weights = append(weights, a.weight)
			}
		}
		if len(rows) == 0 {
			continue
		}

		// Gather the selected rows so one matmul can serve them; a scatter would need
		// the matmul to accept an index list.
		for i, row := range rows {
			copy(r.up[i*hidden:(i+1)*hidden], r.xn[row*hidden:(row+1)*hidden])
		}

		if err := m.matMulTransposed(r.gate, expertSlice(layer.expertGate, e), quantExpert(layer.qExpertGate, e), r.up, len(rows), ffn, hidden); err != nil {
			return err
		}
		if err := m.matMulTransposed(r.proj, expertSlice(layer.expertUp, e), quantExpert(layer.qExpertUp, e), r.up, len(rows), ffn, hidden); err != nil {
			return err
		}
		// Through the dispatch rather than SiLU directly: no Gemma mixture exists today, but a
		// hardcoded activation here would silently ignore the architecture flag the day one
		// does, and the four dense sites would already be correct.
		cfg.activateGate(r.gate[:len(rows)*ffn])
		if err := kernel.MulInPlace(r.proj[:len(rows)*ffn], r.gate[:len(rows)*ffn]); err != nil {
			return err
		}
		if err := m.matMulTransposed(r.out, expertSlice(layer.expertDown, e), quantExpert(layer.qExpertDown, e), r.proj, len(rows), hidden, ffn); err != nil {
			return err
		}

		// Scatter the expert's output back to its source rows, scaled by the routing
		// weight.
		for i, row := range rows {
			src := r.out[i*hidden : (i+1)*hidden]
			dst := r.scatter[row*hidden : (row+1)*hidden]
			for j := range dst {
				dst[j] += weights[i] * src[j]
			}
		}
	}
	return kernel.AddInPlace(r.x[:n*hidden], r.scatter[:n*hidden])
}

// ffnRows is the per-row state a feed-forward block needs, which both batch
// layouts provide. Writing the MoE path once against this view is what keeps the
// prefill and decode paths from drifting apart: the arithmetic is identical and only the
// buffers differ.
type ffnRows struct {
	n      int
	hidden int
	ffn    int

	x       []float32 // [n, hidden] residual stream
	xn      []float32 // [n, hidden] normalized input
	gate    []float32 // [n, ffn] scratch
	up      []float32 // [n, ffn] gathered rows, then up-projection
	proj    []float32 // [n, ffn] expert up-projection
	out     []float32 // [n, hidden] expert output, then the accumulated sum
	scatter []float32 // [n, hidden] the residual addition target
}

// feedForwardRows runs one block's feed-forward network over every row.
//
// This is the body the batched prefill and the batched decode used to carry twice, word for
// word: the two scratch structs have the same field names and the same layouts, so the only
// thing that differed was which one held the slices. The single-token path is a third body of
// the same shape, and it stays separate on purpose -- see its own comment.
//
// The two paths are required to agree bit for bit (TestDecodeStepMatchesForward asserts exact
// equality, not a tolerance), and they do because this is now one sequence of calls over the
// same arithmetic in the same order.
func (m *Model) feedForwardRows(r ffnRows, l int, layer *layer, cfg Config) error {
	n, hidden, ffn := r.n, r.hidden, r.ffn

	if err := m.normRowWise(r, layer.ffnNorm); err != nil {
		return err
	}
	if cfg.Experts > 0 {
		return m.feedForwardMoERows(r, l, layer, cfg)
	}
	if n == 1 {
		if err := m.matVecGateUp(r.gate, r.up, r.xn[:hidden], layer); err != nil {
			return err
		}
	} else {
		if err := m.matMulTransposed(r.gate, layer.wGate, layer.qGate, r.xn, n, ffn, hidden); err != nil {
			return err
		}
		if err := m.matMulTransposed(r.up, layer.wUp, layer.qUp, r.xn, n, ffn, hidden); err != nil {
			return err
		}
	}
	cfg.activateGate(r.gate[:n*ffn])
	if err := kernel.MulInPlace(r.up[:n*ffn], r.gate[:n*ffn]); err != nil {
		return err
	}
	if err := m.matMulTransposed(r.scatter, layer.wDown, layer.qDown, r.up, n, hidden, ffn); err != nil {
		return err
	}
	if err := m.postNormRows(r.scatter, layer.ffnPostNorm, n); err != nil {
		return err
	}
	return kernel.AddInPlace(r.x[:n*hidden], r.scatter[:n*hidden])
}

// normRowWise normalizes each row of the residual stream into xn.
//
// It serves both sublayers -- the attention input and the feed-forward input -- because they are
// the same operation over the same layout, and the two batched paths each had their own copy:
// one behind a normRows helper, one written inline. A multi-row norm kernel would be slower than
// this loop (measured, which is why it does not exist), so the loop is the implementation rather
// than a fallback.
//
// The rows are independent, so a caller may spread them across goroutines; none does today,
// because the projections around this dominate and a spawn per norm would cost more than it
// saves.
func (m *Model) normRowWise(r ffnRows, weight []float32) error {
	eps := m.W.Config.RMSNormEps
	for i := range r.n {
		row := r.x[i*r.hidden : (i+1)*r.hidden]
		out := r.xn[i*r.hidden : (i+1)*r.hidden]
		if err := kernel.RMSNorm(out, row, weight, eps); err != nil {
			return err
		}
	}
	return nil
}

// rowsFromBatch adapts a prefill batch.
func rowsFromBatch(b *batch, cfg Config) ffnRows {
	return ffnRows{
		n: b.n, hidden: cfg.Hidden, ffn: cfg.FFN,
		x: b.x, xn: b.xn, gate: b.gate, up: b.up,
		proj: b.expertProj, out: b.expertFFN,
		scatter: b.attnOut,
	}
}

// rowsFromDecode adapts a decode batch.
func rowsFromDecode(b *decodeBatch, cfg Config) ffnRows {
	return ffnRows{
		n: b.n, hidden: cfg.Hidden, ffn: cfg.FFN,
		x: b.x, xn: b.xn, gate: b.gate, up: b.up,
		proj: b.expertProj, out: b.expertFFN,
		scatter: b.attnOut,
	}
}

// expertAssignment is one row's use of one expert.
type expertAssignment struct {
	expert int
	row    int
	weight float32
}

// distinctExperts returns the expert ids referenced by the assignments, ascending and
// without duplicates.
func distinctExperts(assigned []expertAssignment) []int {
	seen := make(map[int]bool, len(assigned))
	out := make([]int, 0, len(assigned))
	for _, a := range assigned {
		if seen[a.expert] {
			continue
		}
		seen[a.expert] = true
		out = append(out, a.expert)
	}
	slices.Sort(out)
	return out
}

// scoreBuffers rents one score buffer per worker this round will actually use.
//
// One buffer per position would be correct but allocate a few megabytes per layer into the
// garbage collector's hands; one per configured worker is wrong the other way. Parallel splits n
// positions across min(workers, n) goroutines, so a buffer count above that allocates ones nothing
// can index -- measured, a deliberately large --workers on a long-context model reserved gigabytes
// of score buffers per layer and made a single request tens of times slower. The bug is invisible
// in the output: the request is correct, just slow, and the cost scales with a flag the operator
// set for a different reason.
//
// Each buffer is ContextLen wide because one position can attend to the whole window, and it is
// per slot rather than per position because two workers sharing one would interleave writes into
// the same slice.
//
// What is left on the table, measured so that nobody has to work it out twice. The call is per
// layer, and attentionBatch is called once per layer inside the forward loop, so a gemma-3-270m
// forward allocates min(workers, n) x ContextLen x 4 bytes eighteen times over. At n=1 that is
// 3.72 MB per token, 0.24% of everything the decode benchmark allocates, with GC taking about
// 1.65% of its CPU. At n=64 it is 12.44% of the batched-prefill benchmark's allocation and GC
// reaches 6.05% of its CPU, which is the largest share this function ever accounts for.
//
// Hoisting the buffers onto the model would divide both by the layer count, 18x. It is not done
// because the two remaining cases are cheap and the change is not: the model already carries
// scratch that only one round may touch at a time, which is why the engine keeps Pump on a single
// goroutine, and widening that set for a couple of percent is the trade this file's history
// records going wrong -- see the spans() note in paged.go, where reusing a slice under the
// parallel path made six tests fail at once with "values cover 5 positions, want 6".
func (m *Model) scoreBuffers(n int) [][]float32 {
	slots := min(m.run.Workers(), n)
	if slots < 1 {
		slots = 1
	}
	scorers := make([][]float32, slots)
	for i := range scorers {
		scorers[i] = make([]float32, m.W.Config.ContextLen)
	}
	return scorers
}
