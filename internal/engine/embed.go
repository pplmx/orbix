package engine

import (
	"context"
	"fmt"

	"github.com/pplmx/orbix/internal/llama"
)

// Embed runs a batch of sequences through the model and returns one pooled vector each.
//
// It does not run the pass itself. The model owns a single set of scratch buffers, so a pass
// started here while the pump was mid-round would write the same slices the round is using and
// produce a vector that is neither. The work is therefore queued and Pump -- the one goroutine
// allowed inside the model -- runs it between rounds, while this call waits. The signature looks
// synchronous and the implementation is not, which is the same trade Submit makes for the
// opposite reason: a caller should not have to know which goroutine may touch the weights.
//
// What the caller must do is keep pumping. A process that calls Embed without a pump running
// waits forever, exactly as Submit does, because nothing else can advance the queue.
//
// Rejection happens before queueing so a refused call costs no memory: a job needs one cache per
// sequence, and each is either a whole-context arena or blocks from the shared pool. A call carries
// at most MaxActive sequences -- the same round's worth of work a generation round advances -- and
// the queue holds at most MaxActive jobs, so the caches an embedding reserves stay bounded. A
// larger batch is split by the caller; the HTTP handler does so in chunks of MaxActive.
func (e *Engine) Embed(ctx context.Context, sequences [][]int32) ([][]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(sequences) == 0 {
		return nil, fmt.Errorf("engine: embed with no sequences")
	}
	cfg := e.model.Config()
	for i, seq := range sequences {
		if len(seq) == 0 {
			return nil, fmt.Errorf("engine: embed sequence %d is empty", i)
		}
		if len(seq) > cfg.ContextLen {
			return nil, fmt.Errorf("engine: embed sequence %d is %d tokens, context is %d",
				i, len(seq), cfg.ContextLen)
		}
	}

	// A batch wider than MaxActive is refused here rather than queued: each sequence holds its
	// own cache, and one call with an unbounded input list would reserve that many whole-context
	// arenas before the pump ever ran -- for a contiguous cache the memory of a request grew with
	// its input count, with no bound at all. Larger batches are the caller's to split; the HTTP
	// handler does so in chunks of MaxActive.
	if len(sequences) > e.maxActive {
		return nil, fmt.Errorf("engine: embed has %d sequences, more than MaxActive %d; "+
			"split the batch or raise --max-active", len(sequences), e.maxActive)
	}

	// One cache per sequence, built before the queue is consulted for the same reason Submit
	// builds its cache first: releasing a block or an arena is what a rejection costs, and
	// admitting unboundedly many callers to save it was measured as real over-admission.
	caches := make([]llama.Cache, len(sequences))
	for i := range sequences {
		if e.pool != nil {
			caches[i] = e.pool.New()
			continue
		}
		arena, err := llama.NewKVCache(cfg, cfg.ContextLen)
		if err != nil {
			releaseAll(caches)
			return nil, err
		}
		caches[i] = arena
	}

	// Buffered, so the pump never blocks on a caller that stopped waiting: the withdrawal
	// below can leave nobody reading.
	result := make(chan embedResult, 1)
	req := embedRequest{sequences: sequences, caches: caches, result: result}

	e.mu.Lock()
	if len(e.embeds) >= e.maxActive {
		e.mu.Unlock()
		releaseAll(caches)
		return nil, ErrQueueFull
	}
	queued := e.embeds
	e.embeds = append(queued, req)
	e.mu.Unlock()

	select {
	case r := <-result:
		return r.vectors, r.err
	case <-ctx.Done():
		// Withdraw the job if it is still waiting. If it is not, the pump already owns the
		// caches and will release them, and its answer is already in the buffered channel.
		if e.withdrawEmbed(req) {
			releaseAll(caches)
			return nil, ctx.Err()
		}
		r := <-result
		return r.vectors, r.err
	}
}

// withdrawEmbed removes a queued job and reports whether it was still there.
//
// Removal is matched on the result channel's identity, which is unique per call and is what the
// queue entry holds; matching on the sequences slice would compare a shared backing pointer.
func (e *Engine) withdrawEmbed(req embedRequest) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	for i, r := range e.embeds {
		if r.result != req.result {
			continue
		}
		e.embeds = append(e.embeds[:i], e.embeds[i+1:]...)
		return true
	}
	return false
}

// queuedEmbeds reports how many embedding jobs are waiting for the pump.
//
// It has no production caller and exists for the tests: whether a cancelled call left its job
// behind is a fact about the queue, and the queue is unexported. The alternative -- inferring it
// from a later forward pass -- cannot distinguish "the job ran" from "some other job ran", and a
// test that cannot tell those apart would pass on the leak it is meant to catch.
//
// Reading it while a Pump is running is safe but the value is already stale; a caller that needs a
// stable answer must not have a pump started.
func (e *Engine) queuedEmbeds() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return len(e.embeds)
}

// runEmbeds executes the queued embedding jobs and empties the queue.
//
// Called from Pump between rounds, which is the only place a forward pass may run. Jobs are
// answered one at a time: the model has one set of scratch buffers, so two in flight would be two
// passes writing the same slices.
func (e *Engine) runEmbeds() {
	e.mu.Lock()
	pending := e.embeds
	e.embeds = nil
	e.mu.Unlock()

	for _, r := range pending {
		vectors, err := e.model.Embed(r.caches, r.sequences)
		releaseAll(r.caches)
		// The pool can run out for an embedding batch exactly as it can for a generated
		// sequence: a cache takes blocks lazily as prefill writes positions. Translating the
		// storage layer's sentinel here is what lets callers answer "is this transient?"
		// without importing internal/llama, the same contract prefill and decode keep; before
		// this, an exhausted pool reached the server as an opaque 500.
		err = poolAwareErr(err)
		// The channel holds one value, so this send cannot block even when the caller has gone.
		r.result <- embedResult{vectors: vectors, err: err}
	}
}

// embedRequest is one queued job with the caches built for it.
type embedRequest struct {
	sequences [][]int32
	caches    []llama.Cache
	result    chan embedResult
}

// embedResult is what the pump hands back: one vector per sequence, or the reason it could not.
type embedResult struct {
	vectors [][]float32
	err     error
}

// releaseAll returns every cache's blocks or arena.
//
// A failure is dropped rather than returned: the pool's release fails only on a double release or
// an unknown id, which is a bug in this file rather than something a caller can act on, and
// failing an embeddings request because cleanup of an earlier one went wrong would report the
// wrong problem. finish drops the same error for the same reason.
func releaseAll(caches []llama.Cache) {
	for _, c := range caches {
		if c != nil {
			_ = c.Reset()
		}
	}
}
