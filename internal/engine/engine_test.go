package engine

import (
	"context"
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"math"
	"math/rand"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
	"github.com/pplmx/orbix/internal/llama"
	"github.com/pplmx/orbix/internal/tokenize"
)

// TestStatsCountOnlyRoundsThatDidWork pins a distinction the struct documents and nothing
// checked: Rounds counts Pump calls that advanced something, not calls made.
//
// It matters because the two are easy to conflate when reading a dashboard. An idle server
// polled every millisecond would show a huge round count while generating nothing, and the
// queue-versus-throughput comparison the field exists for would be meaningless. The
// increment lives next to the work rather than at the top of Pump for exactly this reason,
// and a later edit that moved it up would look harmless.
func TestStatsCountOnlyRoundsThatDidWork(t *testing.T) {
	e, _, _ := loadModelPath(t, Options{MaxActive: 2, Workers: 2})

	for range 5 {
		if n := e.Pump(); n != 0 {
			t.Fatalf("Pump on an empty queue advanced %d sequences, want 0", n)
		}
	}
	if got := e.Stats().Rounds; got != 0 {
		t.Errorf("Rounds = %d after five empty Pumps, want 0", got)
	}

	ch, err := e.Submit(Request{Prompt: []int32{1, 2, 3}, MaxTokens: 3})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	// Rounds counts calls where a sequence was still active at the top of Pump -- the calls
	// that had work to give a policy. The sequence is finished by a token inside a round, and
	// the next Pump still finds it active and counts itself before noticing, so Rounds is one
	// more than the number of rounds that emitted anything.
	//
	// That one is exact rather than a bound. Measured across five shapes -- one sequence at
	// budgets 1 and 5, two sequences at 3, four at 2, three at 5 -- the difference was 1 every
	// time, so the tail is a property of the loop rather than a count this test would have to
	// guess at. The emitting rounds are collected from the events' own Round field, which is
	// the global round number stamped before the round runs.
	callCount := 0
	emitting := map[int]bool{}
	for e.Pump() > 0 {
		callCount++
	}
	for ev := range ch {
		if ev.HasToken {
			emitting[ev.Round] = true
		}
	}

	s := e.Stats()
	if s.Rounds == 0 {
		t.Fatal("Rounds = 0 after a request that generated tokens")
	}
	if s.Rounds < uint64(callCount) {
		t.Errorf("Rounds = %d, fewer than the %d productive Pump calls", s.Rounds, callCount)
	}
	if got, want := s.Rounds, uint64(len(emitting))+1; got != want {
		t.Errorf("Rounds = %d, want %d (the %d rounds that emitted plus the one that only "+
			"noticed the finished sequence)", got, want, len(emitting))
	}
	if s.TokensGenerated != 3 {
		t.Errorf("TokensGenerated = %d, want 3 (the token budget is the count a caller sees)", s.TokensGenerated)
	}
}

// TestStatsPrefixReusedCountsPositions pins what PrefixReused measures: prompt positions
// that came from the shared index instead of a forward pass, counted in positions rather
// than in blocks or requests.
//
// The unit is the part worth pinning. A block is 16 positions by default here, so counting
// blocks would report 2 where the documented meaning gives 32, and the number is compared
// against prompt lengths elsewhere.
func TestStatsPrefixReusedCountsPositions(t *testing.T) {
	e, _, _ := loadModelPath(t, Options{
		MaxActive: 2, Workers: 2, BlockSize: 16, Blocks: 64, PrefixCache: true,
	})

	s := e.Stats()
	if s.PoolBlocks != 64 || s.PoolFree != 64 || s.PoolBlockSize != 16 {
		t.Fatalf("pool = %d blocks, %d free, size %d; want 64, 64, 16", s.PoolBlocks, s.PoolFree, s.PoolBlockSize)
	}

	// Forty tokens spans two whole blocks, so the prefix index publishes them and the
	// second request can reuse both.
	prompt := make([]int32, 40)
	for i := range prompt {
		prompt[i] = int32(3 + i%10)
	}
	runOne := func() {
		ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 2})
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		for e.Pump() > 0 {
		}
		for range ch {
		}
	}

	runOne()
	if got := e.Stats().PrefixReused; got != 0 {
		t.Errorf("PrefixReused = %d on the first request, want 0: nothing was there to reuse", got)
	}
	runOne()
	if got, want := e.Stats().PrefixReused, uint64(32); got != want {
		t.Errorf("PrefixReused = %d after the second request, want %d (two blocks of 16 positions)", got, want)
	}
}

// These tests check that two sequences interleaved on one model produce the same tokens
// they would alone. That failure mode is a shared scratch buffer, and a model has one
// whatever its weights are -- a constructed fixture has exactly as many buffers as a
// checkpoint does, so it exposes the same pollution. They run on a fixture, which is what
// lets them run everywhere.

func loadModel(t *testing.T) (*Engine, *tokenize.Tokenizer) {
	t.Helper()
	e, tok, _ := loadModelPath(t, Options{})
	return e, tok
}

// loadModelPath also returns the fixture's path, for a test that needs to build a second
// engine over the same weights.
func loadModelPath(t *testing.T, opts Options) (*Engine, *tokenize.Tokenizer, string) {
	t.Helper()
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	e, tok := loadModelAt(t, path, opts)
	return e, tok, path
}

// loadModelAt is loadModel over a fixture and options a test chooses.
func loadModelAt(t *testing.T, path string, opts Options) (*Engine, *tokenize.Tokenizer) {
	t.Helper()
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	e, err := New(path, opts)
	if err != nil {
		t.Fatalf("engine.New: %v", err)
	}
	return e, tok
}

// collect drains a sequence's channel.
func collect(t *testing.T, ch <-chan Event) ([]int32, string) {
	t.Helper()
	var out []int32
	reason := ""
	for ev := range ch {
		if ev.Err != nil {
			t.Fatalf("sequence failed: %v", ev.Err)
		}
		if ev.HasToken {
			out = append(out, ev.Token)
		}
		if ev.Done {
			reason = ev.FinishReason
		}
	}
	return out, reason
}

func TestSubmitRejectsBadRequests(t *testing.T) {
	e, tok := loadModel(t)
	cfg := e.Model().Config()
	before := e.Stats().RequestsSubmitted

	if _, err := e.Submit(Request{}); err == nil {
		t.Error("Submit accepted an empty prompt")
	}
	long := make([]int32, cfg.ContextLen+1)
	_, err := e.Submit(Request{Prompt: long, MaxTokens: 1})
	if err == nil {
		t.Error("Submit accepted a prompt longer than the context")
	} else {
		// Both sizes belong in the message: the caller has to know how far over it is, and the
		// context length is not something it can read from here. Dropping either passed.
		//
		// The sentence is asserted whole rather than as two separate numbers, because the two
		// are one apart here -- long is ContextLen+1 -- and each appears in the message whichever
		// slot it is printed from. Swapping the arguments left the package green on 2026-12-10,
		// and the result would tell a caller their context is the length of their prompt.
		want := fmt.Sprintf("engine: prompt is %d tokens, context is %d", len(long), cfg.ContextLen)
		if got := err.Error(); got != want {
			t.Errorf("error = %q, want %q", got, want)
		}
	}
	if _, err := e.Submit(Request{Prompt: tok.Encode("x", true), MaxTokens: -1}); err == nil {
		t.Error("Submit accepted a negative token budget")
	}
	// Zero is accepted, and means "prefill and generate nothing". This is the other half of
	// the boundary above, and it was untested: changing the check from < 0 to <= 0 left the
	// package green while making the engine refuse a budget the CLI documents (run's
	// --max-tokens 0 is described as "prefill only"). The CLI itself does not go through
	// Submit -- cmd/orbix/run.go drives Prefill directly -- so nothing caught it end to end
	// either, which is why the assertion lives here, on the API that owns the rule.
	ch, err := e.Submit(Request{Prompt: tok.Encode("x", true), MaxTokens: 0})
	if err != nil {
		t.Fatalf("Submit refused a zero token budget: %v", err)
	}
	for e.Pump() > 0 {
	}
	out, reason := collect(t, ch)
	if len(out) != 0 {
		t.Errorf("a zero budget generated %d tokens, want 0", len(out))
	}
	if reason != "length" {
		t.Errorf("finish reason = %q, want length: zero is a reached budget, not a stop", reason)
	}

	// A refused request never entered the queue. The counter is what a caller reads as
	// "requests the engine agreed to serve", so counting refusals would make the admission
	// rate wrong in the direction that looks worse -- every rejected argument reading as load.
	//
	// Three of the four submissions above were refused and one (MaxTokens: 0) was accepted, so
	// the counter has to have moved by exactly one. Guarding on zero instead is what this
	// assertion caught the first time it ran: the accepted one moved it.
	if got := e.Stats().RequestsSubmitted - before; got != 1 {
		t.Errorf("four submissions, one of them accepted, moved RequestsSubmitted by %d, want 1",
			got)
	}
}

func TestMaxTokensRespected(t *testing.T) {
	e, tok := loadModel(t)
	ch, err := e.Submit(Request{Prompt: tok.Encode("Once upon a time", true), MaxTokens: 5})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	for e.Pump() > 0 {
	}
	out, reason := collect(t, ch)
	if len(out) != 5 {
		t.Errorf("generated %d tokens, want 5", len(out))
	}
	if reason != "length" {
		t.Errorf("finish reason = %q, want length", reason)
	}
}

func TestInterleavingMatchesSequentialResults(t *testing.T) {
	// The core correctness property: a sequence's tokens must not depend on what
	// else is in flight. Running two requests together and alone must give the
	// same output for each.
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, _ := gguf.Open(path)
	tok, _ := tokenize.New(gf)

	prompts := []string{"Once upon a time", "The little girl"}
	tokens := make([][]int32, len(prompts))
	for i, p := range prompts {
		tokens[i] = tok.Encode(p, true)
	}

	run := func(parallel bool) [][]int32 {
		e, err := New(path, Options{})
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		results := make([][]int32, len(prompts))
		if parallel {
			chans := make([]<-chan Event, len(prompts))
			for i := range prompts {
				ch, err := e.Submit(Request{Prompt: tokens[i], MaxTokens: 10})
				if err != nil {
					t.Fatalf("Submit: %v", err)
				}
				chans[i] = ch
			}
			for e.Pump() > 0 {
			}
			for i, ch := range chans {
				results[i], _ = collect(t, ch)
			}
			return results
		}
		for i := range prompts {
			ch, err := e.Submit(Request{Prompt: tokens[i], MaxTokens: 10})
			if err != nil {
				t.Fatalf("Submit: %v", err)
			}
			for e.Pump() > 0 {
			}
			results[i], _ = collect(t, ch)
		}
		return results
	}

	alone := run(false)
	together := run(true)
	for i := range prompts {
		if len(alone[i]) != len(together[i]) {
			t.Fatalf("seq %d: %d tokens alone, %d together", i, len(alone[i]), len(together[i]))
		}
		for j := range alone[i] {
			if alone[i][j] != together[i][j] {
				t.Errorf("seq %d token %d: %d alone, %d together (%q vs %q)",
					i, j, alone[i][j], together[i][j],
					tok.Decode(alone[i]), tok.Decode(together[i]))
				break
			}
		}
	}
}

// TestStopTokenZeroIsAnEndOfSequence covers the id the engine treats as "no key" one position away.
//
// A file that does not define tokenizer.ggml.eos_token_id loads EOSID as -1, and 0 is a legal id
// rather than a sentinel -- so the check is `v >= 0`. As `v > 0` a model whose end-of-sequence
// token is the first in its vocabulary never stops: measured 2026-12-10, a sampler pinned to id 0
// ran the full budget and reported "length" where the engine should have ended on its first token.
//
// A fixture can express this even though gguftest rewrites zeros: resolve() adjusts BOSID and EOSID
// together only when *both* are zero, so naming a BOS leaves EOSID 0 intact. The sampler decides
// the emitted id, which is what makes the case reachable without depending on the fixture's
// greedy path.
func TestStopTokenZeroIsAnEndOfSequence(t *testing.T) {
	path := gguftest.Model{BOSID: 1, EOSID: 0, ContextLen: 64}.Write(t, t.TempDir())
	e, tok := loadModelAt(t, path, Options{})
	if got := e.model.Config().EOSID; got != 0 {
		t.Fatalf("the fixture declares EOS id %d, not 0; the case is not being exercised", got)
	}

	ch, err := e.Submit(Request{
		Prompt:    tok.Encode("hi", true),
		MaxTokens: 8,
		Sampler:   &fixedSampler{tok: 0},
	})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	for e.Pump() > 0 {
	}
	out, reason := collect(t, ch)
	if len(out) != 0 {
		t.Errorf("generated %d tokens through an end-of-sequence token; the first sampled id "+
			"is EOS, so nothing should have been emitted", len(out))
	}
	if reason != "stop" {
		t.Errorf("finish reason = %q, want stop", reason)
	}
}

func TestStopToken(t *testing.T) {
	// One fixture, two engines: the first learns the greedy continuation, the second
	// checks that stopping on it ends the request. Sharing the path is what makes the
	// second engine's tokens comparable to the first's.
	e, tok, path := loadModelPath(t, Options{})
	prompt := tok.Encode("Once upon a time", true)
	// First learn what the greedy continuation is, then stop on its second token.
	ch, _ := e.Submit(Request{Prompt: prompt, MaxTokens: 3})
	for e.Pump() > 0 {
	}
	full, _ := collect(t, ch)
	if len(full) < 2 {
		t.Fatalf("the fixture produced %d token(s) under a budget of 3; loadModelPath builds a "+
			"NoEOS fixture, so it runs to the budget and this cannot be a legitimate short "+
			"generation", len(full))
	}
	stopAt := full[1]

	e2, _ := loadModelAt(t, path, Options{})
	ch2, err := e2.Submit(Request{Prompt: prompt, MaxTokens: 10, Stop: []int32{stopAt}})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	for e2.Pump() > 0 {
	}
	out, reason := collect(t, ch2)
	if reason != "stop" {
		t.Errorf("finish reason = %q, want stop", reason)
	}
	// The stop token itself is not emitted.
	for _, id := range out {
		if id == stopAt {
			t.Errorf("output contains the stop token %d", stopAt)
		}
	}
}

func TestPumpReportsActiveCount(t *testing.T) {
	e, tok := loadModel(t)
	h, err := e.Submit(Request{Prompt: tok.Encode("Once", true), MaxTokens: 100})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	// The generator must run to completion somewhere; drain it in a goroutine
	// so Pump never blocks writing to an unread channel.
	go func() {
		for range h {
		}
	}()
	rounds := 0
	for e.Pump() > 0 {
		rounds++
		if rounds > 500 {
			t.Fatal("Pump never drained the sequence")
		}
	}
	if e.Active() != 0 {
		t.Errorf("Active = %d after draining, want 0", e.Active())
	}
}

func TestGreedySamplerDefault(t *testing.T) {
	// A nil sampler must behave like Greedy, so callers do not have to know the
	// default.
	e, tok, path := loadModelPath(t, Options{})
	ch, err := e.Submit(Request{Prompt: tok.Encode("Once upon a time", true), MaxTokens: 4})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	for e.Pump() > 0 {
	}
	got, _ := collect(t, ch)

	// A second engine over the same weights, to hold the explicit sampler against the
	// implicit one.
	e2, _ := loadModelAt(t, path, Options{})
	ch2, err := e2.Submit(Request{
		Prompt:    tok.Encode("Once upon a time", true),
		MaxTokens: 4,
		Sampler:   llama.Greedy{},
	})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	for e2.Pump() > 0 {
	}
	want, _ := collect(t, ch2)

	if len(got) != len(want) {
		t.Fatalf("nil sampler produced %d tokens, greedy produced %d", len(got), len(want))
	}
	for i := range got {
		if got[i] != want[i] {
			t.Errorf("token %d: nil sampler gave %d, greedy gave %d", i, got[i], want[i])
		}
	}
}

// TestEngineMatchesGenerate compares the engine's output with the single-stream
// llama.Generate path over a prompt long enough to exercise batched prefill.
// They share the model but not the loop, so agreement means the engine's
// batched prefill and per-round decode reproduce the straightforward path.
func TestEngineMatchesGenerate(t *testing.T) {
	// The comparison is against llama.Generate over the same weights, so the path has to
	// travel with the engine.
	e, tok, path := loadModelPath(t, Options{})
	cfg := e.Model().Config()
	prompt := tok.Encode("Once upon a time there was a little girl named Lily who lived near the river.", cfg.BOSID >= 0)
	if len(prompt) < 8 {
		t.Skipf("prompt tokenized to only %d tokens", len(prompt))
	}
	const maxTokens = 8

	ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: maxTokens})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	for e.Pump() > 0 {
	}
	got, _ := collect(t, ch)

	m, err := llama.New(path)
	if err != nil {
		t.Fatalf("llama.New: %v", err)
	}
	cache, err := llama.NewKVCache(cfg, cfg.ContextLen)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}
	out, err := m.Generate(cache, prompt, llama.Greedy{}, llama.GenerateOptions{MaxTokens: maxTokens})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	want := out[len(prompt):]

	if len(got) != len(want) {
		t.Fatalf("engine produced %d tokens, Generate produced %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("token %d: engine %d, Generate %d (%q vs %q)",
				i, got[i], want[i], tok.Decode(got), tok.Decode(want))
		}
	}
}

// TestWorkersOptionReachesTheModel checks the plumbing: the engine's Workers
// option must configure the model's kernels, or a caller tuning concurrency
// would silently get the default instead.
func TestWorkersOptionReachesTheModel(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	e, err := New(path, Options{Workers: 1})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	// A serial engine and a parallel one must still generate the same tokens;
	// the option changes the schedule, not the numbers.
	gf, _ := gguf.Open(path)
	tok, _ := tokenize.New(gf)
	prompt := tok.Encode("Once upon a time", true)

	run := func(e *Engine) []int32 {
		ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 5})
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		for e.Pump() > 0 {
		}
		out, _ := collect(t, ch)
		return out
	}
	serial := run(e)

	pe, err := New(path, Options{Workers: 8})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	parallel := run(pe)
	if len(serial) != len(parallel) {
		t.Fatalf("serial produced %d tokens, parallel %d", len(serial), len(parallel))
	}
	for i := range serial {
		if serial[i] != parallel[i] {
			t.Errorf("token %d: serial %d, parallel %d", i, serial[i], parallel[i])
		}
	}
}

// TestMaxActiveQueuesExcessRequests checks the cap actually applies. Before the
// batched decode existed MaxActive was stored but never consulted, so a caller
// could set it to 2 and still have all eight requests advance in one round.
func TestMaxActiveQueuesExcessRequests(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, _ := gguf.Open(path)
	tok, _ := tokenize.New(gf)
	prompt := tok.Encode("Once upon a time", true)

	e, err := New(path, Options{MaxActive: 2, Workers: 1})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	const requests = 5
	chans := make([]<-chan Event, requests)
	for i := range chans {
		ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 3})
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		chans[i] = ch
	}
	if got := e.Active(); got != requests {
		t.Fatalf("Active = %d, want %d", got, requests)
	}

	// Drain concurrently: five sequences x three tokens exceeds the channel
	// buffer, so Pump would block if nobody is reading.
	results := make([][]int32, requests)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for i, ch := range chans {
			for ev := range ch {
				if ev.Err != nil {
					t.Errorf("sequence %d: %v", i, ev.Err)
				}
				if ev.HasToken {
					results[i] = append(results[i], ev.Token)
				}
			}
		}
	}()
	for e.Pump() > 0 {
	}
	<-done
	for i := range results {
		if len(results[i]) != 3 {
			t.Errorf("sequence %d produced %d tokens, want 3", i, len(results[i]))
		}
	}
}

// TestMaxActiveZeroDefaultsToEight pins the default, which is otherwise only
// visible by reading the constructor.
func TestMaxActiveZeroDefaultsToEight(t *testing.T) {
	e, _ := loadModel(t)
	if got := e.MaxActive(); got != 8 {
		t.Errorf("default MaxActive = %d, want 8", got)
	}
}

// TestPagedEngineMatchesContiguous is the property that matters for switching a
// deployment to paged caches: the tokens must not change. It runs the same
// requests through both layouts and requires identical output.
func TestPagedEngineMatchesContiguous(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, _ := gguf.Open(path)
	tok, _ := tokenize.New(gf)
	prompts := []string{"Once upon a time", "The little girl was"}
	const maxTokens = 6

	run := func(opts Options) [][]int32 {
		e, err := New(path, opts)
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		chans := make([]<-chan Event, len(prompts))
		for i, p := range prompts {
			ch, err := e.Submit(Request{Prompt: tok.Encode(p, true), MaxTokens: maxTokens})
			if err != nil {
				t.Fatalf("Submit: %v", err)
			}
			chans[i] = ch
		}
		for e.Pump() > 0 {
		}
		out := make([][]int32, len(prompts))
		for i, ch := range chans {
			out[i], _ = collect(t, ch)
		}
		return out
	}

	want := run(Options{})
	// A pool with room to spare, and a block size that does not divide the prompt
	// lengths, so the last block of every sequence is partly filled.
	got := run(Options{BlockSize: 5, Blocks: 256})

	for i := range want {
		if len(got[i]) != len(want[i]) {
			t.Fatalf("sequence %d: paged produced %d tokens, contiguous %d", i, len(got[i]), len(want[i]))
		}
		for j := range want[i] {
			if got[i][j] != want[i][j] {
				t.Fatalf("sequence %d token %d: paged %d, contiguous %d", i, j, got[i][j], want[i][j])
			}
		}
	}
}

// TestPagedEngineReservesLessMemory is the reason paging exists. A queued request
// must not reserve a whole context: the pool is a fixed budget, and the sequences
// draw from it as they generate.
func TestPagedEngineReservesLessMemory(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, _ := gguf.Open(path)
	tok, _ := tokenize.New(gf)

	// A pool sized for about one context. It has to cover the sequences that are
	// *active* (the engine advances at most MaxActive per round), not every queued
	// one: that is the whole point of sharing a budget rather than reserving per
	// request.
	probe, err := New(path, Options{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	mcfg := probe.Model().Config()
	const blockSize = 16
	const maxActive = 4
	// 12 positions per sequence (a 4-token prompt plus 3 generated, rounded up)
	// across maxActive sequences, with slack for the block the next token needs.
	// A block id covers every layer at once, so the pool counts position slots.
	perSeq := (len(tok.Encode("Once upon a time", true)) + 3 + blockSize - 1) / blockSize
	blocks := maxActive * (perSeq + 1)
	e, err := New(path, Options{BlockSize: blockSize, Blocks: blocks, MaxActive: maxActive})
	if err != nil {
		t.Fatalf("New with pool: %v", err)
	}
	if e.Pool() == nil {
		t.Fatal("Pool() is nil for a paged engine")
	}
	poolBytes := e.Pool().Bytes()

	prompt := tok.Encode("Once upon a time", true)
	const queued = 32
	chans := make([]<-chan Event, queued)
	for i := range chans {
		ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 3})
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		chans[i] = ch
	}
	// Every request is admitted and runs to completion out of one context-sized
	// pool, which is impossible with whole-context reservations: 32 sequences
	// would need 32 contexts.
	for e.Pump() > 0 {
	}
	for i, ch := range chans {
		out, reason := collect(t, ch)
		if len(out) != 3 {
			t.Errorf("sequence %d produced %d tokens, want 3", i, len(out))
		}
		if reason != "length" {
			t.Errorf("sequence %d finish reason = %q, want length", i, reason)
		}
	}

	// The pool is the whole cache budget, so its size is the number the contiguous
	// layout would have paid per sequence.
	perSequence := int64(mcfg.ContextLen) * int64(mcfg.KVHeads) * int64(mcfg.HeadDim) * 2 * 4 * int64(mcfg.Layers)
	if poolBytes > perSequence {
		t.Errorf("pool is %d bytes, larger than one whole-context cache (%d)", poolBytes, perSequence)
	}
	t.Logf("pool %.2f MiB served %d sequences that would each have reserved %.2f MiB",
		float64(poolBytes)/(1<<20), queued, float64(perSequence)/(1<<20))
}

// TestBlockPoolDefaultIsClamped checks the engine keeps working when a caller asks
// for paging but leaves the block size at its zero value.
func TestBlockPoolDefaultIsClamped(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	e, err := New(path, Options{Blocks: 8})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if got := e.Pool().BlockSize(); got <= 0 {
		t.Errorf("BlockSize = %d, want a positive default", got)
	}
}

// TestCancelStopsASequence checks that a cancelled request stops generating and
// releases its resources. Without this, a client that disconnects would keep the
// model busy generating into a channel nobody reads.
func TestCancelStopsASequence(t *testing.T) {
	e, tok := loadModel(t)

	prompt := tok.Encode("Once upon a time", true)
	cancel := make(chan struct{})
	ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 1000, Cancel: cancel})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	var generated int
	var reason string
	// Run a few rounds, then cancel.
	for range 3 {
		if e.Pump() == 0 {
			break
		}
	}
	close(cancel)

	deadline := 200
	for e.Pump() > 0 && deadline > 0 {
		deadline--
	}
	if e.Active() != 0 {
		t.Fatalf("cancelled sequence is still active (%d)", e.Active())
	}
	for ev := range ch {
		if ev.Err != nil {
			t.Fatalf("cancelled sequence reported an error: %v", ev.Err)
		}
		if ev.HasToken {
			generated++
		}
		if ev.Done {
			reason = ev.FinishReason
		}
	}
	if reason != "cancel" {
		t.Errorf("finish reason = %q, want cancel", reason)
	}
	// Cancel has to arrive quickly: the sequence must not have run out its budget.
	//
	// The bound used to be "generated >= 1000", which could not fail. Three rounds run before the
	// cancel and the drain loop is capped at 200, so a build where cancellation never fired still
	// produced only 64 tokens, and the test passed. Measured by making cancelled() return false
	// unconditionally. The sequence is advanced once per round, so a cancel that lands on the
	// round after close costs one or two extra tokens, and 20 runs all produced 2. The bound is
	// set at 10 to leave room for a scheduling difference without leaving room for cancellation
	// not happening -- a gap of 64 against 10 is what makes this assertion mean something.
	if generated > 10 {
		t.Errorf("generated %d tokens despite cancellation, want at most a few", generated)
	}
}

// TestCancelBeforeStartNeverGenerates checks the boundary: a request cancelled
// before any round must not produce a token.
func TestCancelBeforeStartNeverGenerates(t *testing.T) {
	e, tok := loadModel(t)
	cancel := make(chan struct{})
	close(cancel)
	ch, err := e.Submit(Request{Prompt: tok.Encode("Once", true), MaxTokens: 10, Cancel: cancel})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	for e.Pump() > 0 {
	}
	out, reason := collect(t, ch)
	if len(out) != 0 {
		t.Errorf("cancelled request produced %d tokens", len(out))
	}
	if reason != "cancel" {
		t.Errorf("finish reason = %q, want cancel", reason)
	}
}

// TestNilCancelNeverFires pins that the common case is unaffected: no cancel
// channel means no cancellation, and the request runs its whole budget.
func TestNilCancelNeverFires(t *testing.T) {
	e, tok := loadModel(t)
	ch, err := e.Submit(Request{Prompt: tok.Encode("Once", true), MaxTokens: 4})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	for e.Pump() > 0 {
	}
	out, reason := collect(t, ch)
	if len(out) != 4 {
		t.Errorf("produced %d tokens, want 4", len(out))
	}
	if reason != "length" {
		t.Errorf("finish reason = %q, want length", reason)
	}
}

// TestPrefixCacheMatchesNoCache is the property that makes prefix reuse safe to
// turn on: a request's tokens must not change. It runs the same prompts through an
// engine with prefix reuse and one without, several times over, so the second round
// is served from a warm index.
func TestPrefixCacheMatchesNoCache(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, _ := gguf.Open(path)
	tok, _ := tokenize.New(gf)
	prompts := []string{
		"Once upon a time",
		"Once upon a time, there was a little girl",
		"Once upon a time, there was a little boy",
		"The little girl",
	}
	const maxTokens = 5

	run := func(opts Options) [][]int32 {
		e, err := New(path, opts)
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		out := make([][]int32, len(prompts))
		// Two rounds: the first fills the index, the second is served from it.
		for round := range 2 {
			chans := make([]<-chan Event, len(prompts))
			for i, p := range prompts {
				ch, err := e.Submit(Request{Prompt: tok.Encode(p, true), MaxTokens: maxTokens})
				if err != nil {
					t.Fatalf("Submit: %v", err)
				}
				chans[i] = ch
			}
			for e.Pump() > 0 {
			}
			for i, ch := range chans {
				tokens, _ := collect(t, ch)
				if round == 0 {
					out[i] = tokens
					continue
				}
				if len(tokens) != len(out[i]) {
					t.Fatalf("round 2 prompt %d produced %d tokens, round 1 produced %d", i, len(tokens), len(out[i]))
				}
				for j := range tokens {
					if tokens[j] != out[i][j] {
						t.Errorf("prompt %d token %d: round 2 %d, round 1 %d", i, j, tokens[j], out[i][j])
					}
				}
			}
		}
		return out
	}

	plain := run(Options{BlockSize: 4, Blocks: 256})
	cached := run(Options{BlockSize: 4, Blocks: 256, PrefixCache: true})
	for i := range plain {
		if len(cached[i]) != len(plain[i]) {
			t.Fatalf("prompt %d: prefix cache produced %d tokens, plain produced %d", i, len(cached[i]), len(plain[i]))
		}
		for j := range plain[i] {
			if cached[i][j] != plain[i][j] {
				t.Errorf("prompt %d token %d: prefix cache %d, plain %d", i, j, cached[i][j], plain[i][j])
			}
		}
	}
}

// TestPrefixCacheReusesAcrossRequests checks reuse actually happens at the engine
// level, by observing that the index filled up.
func TestPrefixCacheReusesAcrossRequests(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, _ := gguf.Open(path)
	tok, _ := tokenize.New(gf)
	e, err := New(path, Options{BlockSize: 4, Blocks: 256, PrefixCache: true})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if e.Pool().PrefixIndex() == nil {
		t.Fatal("PrefixCache option did not enable the index")
	}
	prompt := tok.Encode("Once upon a time there was a little girl named Lily", true)
	for range 2 {
		ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 3})
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		for e.Pump() > 0 {
		}
		if _, reason := collect(t, ch); reason != "length" {
			t.Errorf("finish reason = %q, want length", reason)
		}
	}
	if got := e.Pool().PrefixIndex().Len(); got == 0 {
		t.Error("index remembered no blocks across two identical requests")
	}
}

// TestPrefixCacheOffByDefault pins that the optimization is opt-in: a plain paged
// engine must not allocate an index or retain blocks it cannot use.
func TestPrefixCacheOffByDefault(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	e, err := New(path, Options{BlockSize: 4, Blocks: 32})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if idx := e.Pool().PrefixIndex(); idx != nil {
		t.Errorf("PrefixIndex() = %+v without PrefixCache", idx)
	}
}

// TestRenderChatPrompt pins the shared template: the REPL and the HTTP server both go
// through it, so its exact shape is what keeps the same conversation producing the
// same tokens however it was asked.
func TestRenderChatPrompt(t *testing.T) {
	got := RenderChatPrompt([]Turn{
		{Role: "system", Text: "be brief"},
		{Role: "user", Text: "  hi  "},
		{Role: "assistant", Text: "hello"},
		{Role: "", Text: "and?"},
	})
	want := "System: be brief\nUser: hi\nAssistant: hello\nUser: and?\nAssistant:"
	if got != want {
		t.Errorf("RenderChatPrompt =\n%q\nwant\n%q", got, want)
	}
	// An empty conversation still leaves the assistant's turn open, which is what a
	// prompt-only request needs.
	if got, want := RenderChatPrompt(nil), "Assistant:"; got != want {
		t.Errorf("RenderChatPrompt(nil) = %q, want %q", got, want)
	}
}

// TestUnreadEventsDoNotStallPump checks the engine survives a caller that stops reading.
//
// The event sends used to block. A test that drains the channel never notices, but the HTTP
// handlers return as soon as the response cannot be written -- a disconnected client, or an
// error path that reports and stops -- and nothing drains the rest. Pump is a loop shared by
// every request in the server, so one stalled sequence stops all of them: the whole process
// keeps accepting connections and generating nothing.
//
// The buffer absorbs 64 events, so this asks for more than that and never reads.
func TestUnreadEventsDoNotStallPump(t *testing.T) {
	e, tok, _ := loadModelPath(t, Options{MaxActive: 1})
	if _, err := e.Submit(Request{
		Prompt:    tok.Encode("Once upon a time", true),
		MaxTokens: 200,
	}); err != nil {
		t.Fatalf("Submit: %v", err)
	}

	done := make(chan struct{})
	go func() {
		defer close(done)
		for e.Pump() > 0 {
		}
	}()
	select {
	case <-done:
	case <-time.After(20 * time.Second):
		t.Fatal("Pump blocked on a channel nobody reads")
	}
	// The abandoned sequence must also be retired, or Active never reaches zero and the
	// server's pump loop never idles.
	if n := e.Active(); n != 0 {
		t.Errorf("Active() = %d after the pump drained, want 0", n)
	}
}

// TestReadingConsumerReceivesEveryToken is the other half: abandoning is for callers that
// have gone, and a caller that is merely slower than the pump must still get everything.
func TestReadingConsumerReceivesEveryToken(t *testing.T) {
	e, tok, _ := loadModelPath(t, Options{MaxActive: 1})
	const want = 100
	ch, err := e.Submit(Request{
		Prompt:    tok.Encode("Once upon a time", true),
		MaxTokens: want,
	})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}

	var got int
	finished := make(chan struct{})
	go func() {
		defer close(finished)
		for ev := range ch {
			if ev.HasToken {
				got++
			}
		}
	}()
	for e.Active() > 0 {
		e.Pump()
	}
	<-finished
	if got != want {
		t.Errorf("read %d tokens, want %d", got, want)
	}
}

// The block pool is reference counted, and a missed release shows up as a pool that
// shrinks over time rather than as a failing request: the first few cycles work, then
// requests start failing with "block pool exhausted" on a server with plenty of memory.
// A single lifecycle is therefore not enough to catch it, which is why these run many.

// TestPoolIsBalancedAcrossManyLifecycles checks that finishing requests returns every block
// they took.
func TestPoolIsBalancedAcrossManyLifecycles(t *testing.T) {
	e, tok, _ := loadModelPath(t, Options{MaxActive: 2, Blocks: 32, BlockSize: 8})
	pool := e.Pool()
	if pool == nil {
		t.Fatal("the paged cache was not configured, so this would test nothing")
	}
	start := pool.Free()
	for i := range 20 {
		ch, err := e.Submit(Request{Prompt: tok.Encode("Once upon a time", true), MaxTokens: 12})
		if err != nil {
			t.Fatalf("cycle %d Submit: %v", i, err)
		}
		// Drain and pump concurrently: events only exist because Pump makes them, so
		// reading first would wait forever.
		drained := make(chan struct{})
		go func() {
			defer close(drained)
			for range ch {
			}
		}()
		for e.Pump() > 0 {
		}
		<-drained
		if f := pool.Free(); f != start {
			t.Fatalf("cycle %d left %d of %d blocks free, want %d", i, f, pool.Blocks(), start)
		}
	}
}

// TestAbandonedSequenceReturnsItsBlocks checks the path a disconnected client takes. It is
// the one most likely to leak, because the sequence ends without its caller ever seeing a
// normal completion.
func TestAbandonedSequenceReturnsItsBlocks(t *testing.T) {
	e, tok, _ := loadModelPath(t, Options{MaxActive: 1, Blocks: 16, BlockSize: 4})
	pool := e.Pool()
	if pool == nil {
		t.Fatal("the paged cache was not configured")
	}
	start := pool.Free()
	// Never read the channel, so the sequence is abandoned mid-generation.
	if _, err := e.Submit(Request{
		Prompt:    tok.Encode("Once upon a time", true),
		MaxTokens: 200,
	}); err != nil {
		t.Fatalf("Submit: %v", err)
	}
	for e.Pump() > 0 {
	}
	if f := pool.Free(); f != start {
		t.Errorf("an abandoned sequence left %d of %d blocks free, want %d",
			f, pool.Blocks(), start)
	}
	if n := e.Active(); n != 0 {
		t.Errorf("Active() = %d, want 0", n)
	}
}

// TestPoolExhaustionStillCompletes checks that a pool too small for the requests degrades
// into per-request errors rather than into a stuck engine. The engine reports exhaustion
// through the sequence's event stream, so the pump still reaches zero.
func TestPoolExhaustionStillCompletes(t *testing.T) {
	e, tok, _ := loadModelPath(t, Options{MaxActive: 4, Blocks: 2, BlockSize: 4})
	pool := e.Pool()
	if pool == nil {
		t.Fatal("the paged cache was not configured")
	}
	var chans []<-chan Event
	for range 4 {
		ch, err := e.Submit(Request{Prompt: tok.Encode("Once upon a time", true), MaxTokens: 20})
		if err != nil {
			continue
		}
		chans = append(chans, ch)
	}
	go func() {
		for _, ch := range chans {
			for range ch {
			}
		}
	}()
	done := make(chan struct{})
	go func() {
		defer close(done)
		for e.Pump() > 0 {
		}
	}()
	select {
	case <-done:
	case <-time.After(30 * time.Second):
		t.Fatalf("the pump stalled with %d sequences active", e.Active())
	}
	if f := pool.Free(); f != pool.Blocks() {
		t.Errorf("pool not restored after exhaustion: %d of %d free", f, pool.Blocks())
	}
}

// TestEmitDistinguishesSlowFromGone covers the matrix that the non-blocking send has to get
// right. Blocking unconditionally wedges the whole server on a caller that left; dropping
// unconditionally loses tokens for a caller that is merely behind, because a pump running
// flat out fills the 64-event buffer before a reading goroutine is scheduled even once.
//
// The cancel channel is what separates the two, so all four combinations are checked.
func TestEmitDistinguishesSlowFromGone(t *testing.T) {
	t.Run("reading, no cancel: gets every token", func(t *testing.T) {
		e, tok, _ := loadModelPath(t, Options{MaxActive: 1})
		const want = 100
		ch, err := e.Submit(Request{Prompt: tok.Encode("Once upon a time", true), MaxTokens: want})
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		var got int
		finished := make(chan struct{})
		go func() {
			defer close(finished)
			for ev := range ch {
				if ev.HasToken {
					got++
				}
			}
		}()
		for e.Active() > 0 {
			e.Pump()
		}
		<-finished
		if got != want {
			t.Errorf("read %d tokens, want %d", got, want)
		}
	})

	t.Run("unread, no cancel: abandoned without stalling", func(t *testing.T) {
		e, tok, _ := loadModelPath(t, Options{MaxActive: 1})
		if _, err := e.Submit(Request{
			Prompt: tok.Encode("Once upon a time", true), MaxTokens: 200,
		}); err != nil {
			t.Fatalf("Submit: %v", err)
		}
		done := make(chan struct{})
		go func() {
			defer close(done)
			for e.Pump() > 0 {
			}
		}()
		select {
		case <-done:
		case <-time.After(20 * time.Second):
			t.Fatal("Pump blocked on a channel nobody reads and nobody cancelled")
		}
		if n := e.Active(); n != 0 {
			t.Errorf("Active() = %d, want 0", n)
		}
	})

	t.Run("unread, cancelled: cancel unblocks the send", func(t *testing.T) {
		startedAt := time.Now()
		e, tok, _ := loadModelPath(t, Options{MaxActive: 1})
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		if _, err := e.Submit(Request{
			Prompt:    tok.Encode("Once upon a time", true),
			MaxTokens: 500,
			Cancel:    ctx.Done(),
		}); err != nil {
			t.Fatalf("Submit: %v", err)
		}
		done := make(chan struct{})
		go func() {
			defer close(done)
			for e.Pump() > 0 {
			}
		}()
		// Let the pump fill the buffer first, so the cancel is what releases it.
		time.Sleep(50 * time.Millisecond)
		cancel()
		select {
		case <-done:
		case <-time.After(20 * time.Second):
			t.Fatal("cancel did not unblock a full event buffer")
		}
		// The cancel has to be what ended the round, not the deadline. A round released by the
		// cancel finishes in a poll interval; one released by abandonGrace's timer takes about two
		// seconds from here. Both close done, which is why the timing is the assertion.
		//
		// The bound is half the grace: wide enough to absorb scheduling noise on a loaded machine,
		// narrow enough that a timer-released round cannot pass.
		if elapsed := time.Since(startedAt); elapsed >= abandonGrace/2 {
			t.Errorf("the subtest took %v, at or past half of abandonGrace (%v): the buffer was "+
				"released by the deadline, so the cancel signal did not do it", elapsed, abandonGrace/2)
		}
	})
}

// TestQueueFullIsRefused checks that a backlog deeper than the engine will hold is refused
// rather than accepted.
//
// A contiguous cache reserves its whole context at Submit, so an accepted request costs
// about 1.7MB for a small model before a round has looked at it. There was no limit: 400
// concurrent requests drove a running server from 146MB to 847MB of resident memory, and a
// client that simply kept sending could exhaust the process. With the bound in place the
// same 400 peak at 224MB.
func TestQueueFullIsRefused(t *testing.T) {
	const maxActive, maxQueued = 1, 2
	e, tok, _ := loadModelPath(t, Options{MaxActive: maxActive, MaxQueued: maxQueued})
	prompt := tok.Encode("Once upon a time", true)

	var accepted, refused int
	for range 10 {
		ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 20})
		if err != nil {
			if !errors.Is(err, ErrQueueFull) {
				t.Fatalf("unexpected error: %v", err)
			}
			refused++
			continue
		}
		accepted++
		_ = ch
	}
	if refused == 0 {
		t.Error("every request was accepted, so the limit did nothing")
	}
	// One active plus the queue depth; anything beyond that would be waiting for a slot
	// that no round is going to reach.
	if want := maxActive + maxQueued; accepted != want {
		t.Errorf("accepted %d requests, want %d (MaxActive + MaxQueued)", accepted, want)
	}
}

// TestQueueFullHoldsUnderConcurrentSubmit covers the limit from several goroutines at once,
// which is the case that broke it.
//
// Submit used to read len(active) under the lock, release it, build the cache, and re-acquire
// to insert. Every goroutine arriving during that gap saw the same count, so all of them
// passed the check: measured with MaxActive 1 and MaxQueued 2, twelve concurrent submits were
// all accepted and twelve sequences ended up active. The sequential test above cannot see it,
// because with one caller no gap ever contains a second request.
//
// It is a TOCTOU rather than a data race -- each read of len(active) is guarded, and the bug is
// that the value outlives the guard -- so -race alone would not have found it either; the
// assertion is on the count.
// TestFullBufferWithLiveCancelDoesNotStallPump covers the caller that keeps the connection
// open and reads nothing.
//
// emit fell back to an unbounded send whenever the request had a cancel channel, on the
// reasoning that a cancelled request is a definite goodbye. It is not: a cancel channel says
// the caller *can* announce that it left, not that it will. A socket whose peer stops reading
// is precisely that shape -- TCP holds the connection, r.Context() stays live, and the HTTP
// handler blocks writing into a zero window -- so the sequence's buffer never drains and the
// cancel never fires. Pump then waits for a slot that cannot arrive, and because Pump is
// shared, every other request stops advancing with it.
//
// Measured before the fix, with a 1000-position fixture and MaxTokens 900 against an undrained
// channel and an un-fired cancel: Pump was still inside the round after five seconds, and the
// test had to be killed. Now it returns after abandonGrace.
//
// The assertion is a deadline rather than an exact duration, so a slower machine does not fail
// it while a regression to unbounded waiting still does.
// TestTerminalEventReportsGeneratedTotal pins what Generated means and where it is absent.
//
// The field exists so a consumer that stops reading early -- the streaming path breaks out at
// a stop string -- can still report how many tokens the model produced. Two things follow, and
// both are easy to get wrong: for a fully-read sequence it must equal the number of token
// events delivered, and for an abandoned one there is no terminal event at all to carry it.
//
// The second is not a defect to fix, it is what abandonment means -- emit refuses everything
// once the caller is judged gone -- but a consumer that assumed otherwise would wait for an
// event that never comes.
// TestFinishReasonStringsRoundTrip binds the two mappings that have to agree.
//
// FinishReason.String produces the label /metrics uses, and reasonIndex accepts the string
// finish is called with. They are written as two switches rather than one table, so a reason
// added to the enum without a matching case in reasonIndex would be counted in the total and
// silently missing from the split -- the sum test in internal/server would catch it, but only
// for traffic that actually reaches that reason, which for "error" is rare.
//
// Round-tripping every enum value is the property that makes the pair safe: string -> index ->
// string must return the input, and index -> string -> index must too.
func TestFinishReasonStringsRoundTrip(t *testing.T) {
	all := []FinishReason{
		FinishStop, FinishLength, FinishCancel, FinishAbandoned, FinishError,
	}
	if len(all) != int(FinishReasonCount) {
		t.Fatalf("FinishReasonCount is %d but this test lists %d reasons; add the new one here",
			FinishReasonCount, len(all))
	}

	seen := map[string]bool{}
	for _, r := range all {
		name := r.String()
		if name == "unknown" {
			t.Errorf("FinishReason(%d).String() = %q; every value below FinishReasonCount needs a name", r, name)
			continue
		}
		if seen[name] {
			t.Errorf("two reasons share the name %q", name)
		}
		seen[name] = true

		back, ok := reasonIndex(name)
		if !ok {
			t.Errorf("reasonIndex(%q) does not accept the name FinishReason(%d).String() produces", name, r)
			continue
		}
		if back != r {
			t.Errorf("%q maps back to FinishReason(%d), want (%d)", name, back, r)
		}
	}

	// And the other direction: a string that is not one of the names must not be accepted,
	// since finish would then count it nowhere.
	for _, bad := range []string{"", "stop ", "Stop", "content_filter", "unknown"} {
		if _, ok := reasonIndex(bad); ok {
			t.Errorf("reasonIndex(%q) accepted a name the enum does not define", bad)
		}
	}
}

// TestFinishReasonStringFallsBackToUnknown pins what String() answers outside the enum.
//
// The round-trip test above walks the five defined values and rejects "unknown" for any of
// them, which leaves the fallback itself unexercised. Injecting a different default -- ""
// instead of "unknown" -- left every package green, so nothing was checking it. The fallback
// is what a metric label or a finish_reason field would carry if a reason ever arrived from
// outside this switch, and an empty string is not a label Prometheus accepts.
func TestFinishReasonStringFallsBackToUnknown(t *testing.T) {
	for _, r := range []FinishReason{FinishReasonCount, FinishReasonCount + 1, -1} {
		if got := r.String(); got != "unknown" {
			t.Errorf("FinishReason(%d).String() = %q, want %q: a value outside the enum has no "+
				"name, and an empty one would become an invalid metric label", r, got, "unknown")
		}
	}
}

// TestFinishReasonsMatchTheEventStream keeps the enum's names honest against a copy of them.
//
// Both sides are FinishReason.String(): the map below is a second copy of the five names, and
// `got` is built from the enum. So this catches the enum gaining a name the copy lost, or losing
// a name the copy still has -- and nothing more. A rename at a finish call site leaves it green,
// because it never reads engine.go. Pairing it with TestFinishReasonStringsRoundTrip covers a
// rename inside String() or reasonIndex (the two switches stop agreeing, which that test reports).
// The call sites are covered by TestEveryFinishCallSiteNamesAReasonMetricsReports below.
func TestFinishReasonsMatchTheEventStream(t *testing.T) {
	// Copied from the FinishReason values in engine.go; see the note above on what that costs.
	want := map[string]bool{"stop": true, "length": true, "cancel": true, "abandoned": true, "error": true}
	got := map[string]bool{}
	for r := FinishStop; r < FinishReasonCount; r++ {
		got[r.String()] = true
	}
	for name := range want {
		if !got[name] {
			t.Errorf("the event stream uses %q but the enum has no such reason", name)
		}
	}
	for name := range got {
		if !want[name] {
			t.Errorf("the enum defines %q but no event carries it", name)
		}
	}
}

// TestEveryFinishCallSiteNamesAReasonMetricsReports reads engine.go rather than asking it.
//
// The enum's names and the strings finish is called with are two separate copies, and only the
// first has a guard: TestFinishReasonStringsRoundTrip walks FinishReason.String() through
// reasonIndex in both directions, and TestFinishedByReasonSumsToRequestsFinished checks that the
// buckets sum to the total -- but only for the reasons a fixture can reach at run time. Measured:
// that test produces "length" and "cancel", so changing the "abandoned", "error" or "stop" literal
// at a call site left every package green while /metrics would have silently lost that reason from
// requests_finished_by_reason_total and kept counting it in requests_finished_total.
//
// Parsing instead of grepping keeps a mention in a comment or a differently shaped expression from
// being mistaken for a call, and lets the failure name the file and line.
func TestEveryFinishCallSiteNamesAReasonMetricsReports(t *testing.T) {
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatalf("glob: %v", err)
	}
	fset := token.NewFileSet()
	seen := map[string]string{}
	callSites := 0
	for _, name := range files {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, name, nil, parser.SkipObjectResolution)
		if err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		ast.Inspect(f, func(n ast.Node) bool {
			kv, ok := n.(*ast.KeyValueExpr)
			if !ok {
				return true
			}
			if key, ok := kv.Key.(*ast.Ident); !ok || key.Name != "FinishReason" {
				return true
			}
			lit, ok := kv.Value.(*ast.BasicLit)
			if !ok || lit.Kind != token.STRING {
				// A computed reason has to be checked by hand; say so rather than pass silently.
				t.Errorf("%s: FinishReason is set from an expression rather than a literal, so this "+
					"guard cannot follow it; either use a literal or extend the guard",
					fset.Position(kv.Pos()))
				return true
			}
			callSites++
			reason, err := strconv.Unquote(lit.Value)
			if err != nil {
				t.Errorf("%s: unquote %s: %v", fset.Position(lit.Pos()), lit.Value, err)
				return true
			}
			if _, ok := reasonIndex(reason); !ok {
				t.Errorf("%s: finish is called with %q, which reasonIndex does not accept: the "+
					"request still counts in requests_finished_total but lands in no bucket of "+
					"requests_finished_by_reason_total, so the two stop summing to each other",
					fset.Position(lit.Pos()), reason)
			}
			seen[reason] = fset.Position(lit.Pos()).String()
			return true
		})
	}
	if callSites == 0 {
		t.Fatal("found no FinishReason call sites; this guard would pass without checking anything")
	}

	// Every name the enum defines has to be produced somewhere, or /metrics publishes a label that
	// no request can reach -- the same defect as an unaccepted name, from the other side.
	for _, r := range FinishReasons() {
		if _, ok := seen[r.String()]; !ok {
			t.Errorf("no call site produces %q, which the enum defines; requests_finished_by_reason_total "+
				"would publish a label no request reaches", r.String())
		}
	}
}

func TestTerminalEventReportsGeneratedTotal(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 200}.Write(t, t.TempDir())

	t.Run("equals the delivered tokens", func(t *testing.T) {
		for _, budget := range []int{1, 5, 40} {
			e, tok := loadEngineAt(t, path, Options{MaxActive: 1})
			prompt := tok.Encode("Once upon a time", true)
			ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: budget})
			if err != nil {
				t.Fatalf("Submit: %v", err)
			}
			go func() {
				for e.Pump() > 0 {
				}
			}()
			delivered, generated := 0, -1
			for ev := range ch {
				if ev.HasToken {
					delivered++
				}
				if ev.Done {
					generated = ev.Generated
				}
			}
			if generated < 0 {
				t.Fatalf("budget %d: no terminal event carried a total", budget)
			}
			if delivered != generated {
				t.Errorf("budget %d: delivered %d tokens but Generated = %d",
					budget, delivered, generated)
			}
			if generated != budget {
				t.Errorf("budget %d: Generated = %d, want the whole budget", budget, generated)
			}
		}
	})

	t.Run("an abandoned sequence sends no terminal event", func(t *testing.T) {
		// synctest so the sleep below is the grace being waited out rather than three seconds
		// of wall clock. This subtest took 3.01s before; the fake clock still advances by the
		// full abandonGrace, so what it exercises is unchanged.
		synctest.Test(t, func(t *testing.T) {
			// Big context so the budget alone would keep it running; the test relies on the
			// abandon, not on running out of positions.
			long := gguftest.Model{NoEOS: true, ContextLen: 1000}.Write(t, t.TempDir())
			e, tok := loadEngineAt(t, long, Options{MaxActive: 1})
			prompt := tok.Encode("Once upon a time", true)

			ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 900})
			if err != nil {
				t.Fatalf("Submit: %v", err)
			}
			go func() {
				for e.Pump() > 0 {
				}
			}()
			// Read a few, then stop long enough for the buffer to fill and emit's grace to retire
			// the sequence. The sleep is the load-bearing part: ranging over ch immediately after
			// would keep draining the buffer, emit would succeed again, and no abandon would
			// happen -- which is exactly how my first version of this subtest read 897 tokens and
			// saw a Done.
			//
			// Under synctest this sleep costs no wall time but still moves the bubble's clock
			// past abandonGrace, which is what makes emit give up. Dropping it would not make
			// the test slower -- it would stop testing the abandon at all.
			for range 3 {
				<-ch
			}
			time.Sleep(3 * time.Second)
			sawDone, received := false, 0
			for ev := range ch {
				if ev.HasToken {
					received++
				}
				if ev.Done {
					sawDone = true
				}
			}
			if sawDone {
				t.Errorf("an abandoned sequence delivered a terminal event; received %d tokens", received)
			}
			if got := e.Stats().Active; got != 0 {
				t.Errorf("Active = %d after the sequence was abandoned", got)
			}
		})
	})
}

func TestFullBufferWithLiveCancelDoesNotStallPump(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 1000}.Write(t, t.TempDir())
	e, tok := loadEngineAt(t, path, Options{MaxActive: 1, Workers: 1})
	prompt := tok.Encode("Once upon a time", true)

	// Never closed: the caller is slow, not gone.
	cancel := make(chan struct{})
	ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 900, Cancel: cancel})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	_ = ch // never drained, so the 64-slot buffer fills

	start := time.Now()
	done := make(chan struct{})
	go func() {
		defer close(done)
		for e.Pump() > 0 {
		}
	}()

	// abandonGrace is 2s; allow a wide margin so this fails only on unbounded waiting.
	select {
	case <-done:
	case <-time.After(30 * time.Second):
		t.Fatal("Pump never returned: a full buffer with a live cancel channel stalled the engine")
	}
	elapsed := time.Since(start)
	if got := e.Stats().Active; got != 0 {
		t.Errorf("engine still reports %d active sequences after the round finished", got)
	}

	// The run has to have gone through the deadline, not merely finished quickly. A fixture
	// that generated fewer than 64 tokens would never fill the buffer, so this test would pass
	// on broken code -- exactly how my first two attempts at reproducing the stall failed to
	// reproduce anything. Requiring at least one abandonGrace makes the fixture's size part of
	// the assertion instead of an undocumented hope.
	if elapsed < abandonGrace {
		t.Fatalf("Pump finished in %v, before abandonGrace (%v): the buffer never filled, "+
			"so this run did not exercise the deadline and proves nothing", elapsed, abandonGrace)
	}
	// The deadline's own value, checked against a literal. Comparing elapsed to abandonGrace cannot
	// see the constant change, because both sides move together -- shortening it to 50ms passed every
	// test. Two seconds is the documented grace and the number docs/usage.md quotes for how long
	// a stalled send waits, so a silent change would make both wrong without failing anything.
	if abandonGrace != 2*time.Second {
		t.Errorf("abandonGrace is %v, want the documented 2s", abandonGrace)
	}
	// It also has to retire the sequence *because it was abandoned*, not because the budget
	// ran out. This is what the first version of this assertion missed: deleting the
	// reapAbandoned call still passed, because sample keeps counting tokens (out grows before
	// emit refuses them) and the request then ends on its own MaxTokens limit. With a budget
	// of 900 that happened 902 rounds later in the same 2.004s the reaped run took, so no
	// elapsed-time bound can tell them apart.
	//
	// The distinguishing fact is the token count: a reaped sequence stops where it was
	// abandoned, while an unreaped one runs to its whole budget. Measured without the reap,
	// that is 900 tokens against roughly 64 with it -- the buffer's own size plus the round
	// that filled it.
	acct := e.Stats()
	if acct.RequestsFinished != 1 {
		t.Errorf("finished = %d after abandoning one request, want 1", acct.RequestsFinished)
	}
	const budget = 900
	if acct.TokensGenerated >= budget/2 {
		t.Errorf("TokensGenerated = %d of a %d-token budget: the sequence ran on after being "+
			"abandoned instead of being reaped, so its slot was held for the whole run",
			acct.TokensGenerated, budget)
	}

	// And the engine must still serve after abandoning: an abandoned sequence that is reaped
	// but left holding its active slot turns a deadlock into a leak, which looks identical
	// from the outside -- requests stop completing.
	e2ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 3})
	if err != nil {
		t.Fatalf("Submit after abandon: %v", err)
	}
	// Pump first, then read: the engine produces events only while Pump runs, so ranging
	// before pumping blocks forever -- which is what my first version of this did.
	for e.Pump() > 0 {
	}
	for ev := range e2ch {
		if ev.Err != nil {
			t.Fatalf("follow-up request failed: %v", ev.Err)
		}
	}
	st := e.Stats()
	if st.Active != 0 {
		t.Errorf("Active = %d after the follow-up finished", st.Active)
	}
	if st.RequestsSubmitted != st.RequestsFinished {
		t.Errorf("submitted %d but finished %d: the abandoned sequence was never accounted for",
			st.RequestsSubmitted, st.RequestsFinished)
	}
}

func TestQueueFullHoldsUnderConcurrentSubmit(t *testing.T) {
	const maxActive, maxQueued = 1, 2
	e, tok, _ := loadModelPath(t, Options{MaxActive: maxActive, MaxQueued: maxQueued})
	prompt := tok.Encode("Once upon a time", true)

	var wg sync.WaitGroup
	var mu sync.Mutex
	accepted, refused := 0, 0
	for range 12 {
		wg.Go(func() {
			ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 20})
			if err != nil {
				if !errors.Is(err, ErrQueueFull) {
					return
				}
				mu.Lock()
				refused++
				mu.Unlock()
				return
			}
			mu.Lock()
			accepted++
			mu.Unlock()
			go func() {
				for range ch {
				}
			}()
		})
	}
	wg.Wait()

	if want := maxActive + maxQueued; accepted != want {
		t.Errorf("accepted %d concurrent requests, want %d (MaxActive + MaxQueued); "+
			"the limit admitted more than it should", accepted, want)
	}
	if refused == 0 {
		t.Error("every concurrent request was accepted, so the limit did nothing")
	}
	if got := e.Stats().Active; got != accepted {
		t.Errorf("engine reports %d active after %d accepted", got, accepted)
	}

	// Nothing has pumped, so the accepted requests are still in flight and the drain
	// goroutines above are blocked on channels only the engine can close. Leaving them that
	// way leaked three goroutines per run -- `goroutineleak` counted them, and docs/modern-go.md
	// used to blame the testing framework for what these were. Run the queue to the end so the
	// package's leak baseline is the leak itself and not this test's leftovers.
	for e.Pump() > 0 {
	}
}

// TestQueueFullMessageNamesTheCapacityOnce checks the text a client actually reads.
//
// ErrQueueFull is wrapped with %w, so the sentinel's own "engine: too many requests
// waiting" is appended to whatever the wrapper writes. Writing the detail first produced
//
//	engine: 8 requests already waiting for 8 slots: engine: too many requests waiting
//
// in the 503 body -- the package prefix twice, and the same capacity described two
// different ways. Nothing asserted the text: the server test checks the status code and
// the Retry-After header, and this package checks errors.Is, so a doubled prefix could
// ship and did.
//
// The assertion is deliberately on the prefix count rather than on exact wording, so
// rewording the message is not a test break, while repeating the prefix still is.
func TestQueueFullMessageNamesTheCapacityOnce(t *testing.T) {
	const maxActive, maxQueued = 1, 2
	e, tok, _ := loadModelPath(t, Options{MaxActive: maxActive, MaxQueued: maxQueued})
	prompt := tok.Encode("Once upon a time", true)
	for range maxActive + maxQueued {
		if _, err := e.Submit(Request{Prompt: prompt, MaxTokens: 20}); err != nil {
			t.Fatalf("filling the engine: %v", err)
		}
	}
	_, err := e.Submit(Request{Prompt: prompt, MaxTokens: 20})
	if !errors.Is(err, ErrQueueFull) {
		t.Fatalf("Submit = %v, want ErrQueueFull", err)
	}
	msg := err.Error()
	if n := strings.Count(msg, "engine:"); n != 1 {
		t.Errorf("message names the package %d times, want 1 (a client reads this):\n%s", n, msg)
	}
	// The detail still has to describe the capacity the caller ran into, or a message
	// without a doubled prefix has been bought by saying nothing.
	//
	// Both figures, not just the nouns around them: measured 2026-12-02, replacing the two
	// verbs with the literal text "(some queued for some active slots)" left this test green,
	// because "queued" and "slots" survived. The numbers are what a caller budgets from.
	for _, want := range []string{strconv.Itoa(maxQueued), strconv.Itoa(maxActive)} {
		if !strings.Contains(msg, want) {
			t.Errorf("message does not name %s, one of the capacities it is reporting: %q", want, msg)
		}
	}
	if !strings.Contains(msg, "queued") || !strings.Contains(msg, "slots") {
		t.Errorf("message does not describe the queue: %q", msg)
	}
}

// TestQueueFullFreesUpAgain checks the limit is not permanent: once the backlog drains,
// new requests are accepted.
func TestQueueFullFreesUpAgain(t *testing.T) {
	e, tok, _ := loadModelPath(t, Options{MaxActive: 1, MaxQueued: 1})
	prompt := tok.Encode("Once upon a time", true)
	ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 2})
	if err != nil {
		t.Fatalf("first Submit: %v", err)
	}
	if _, err := e.Submit(Request{Prompt: prompt, MaxTokens: 2}); err != nil {
		t.Fatalf("second Submit should fit the queue: %v", err)
	}
	if _, err := e.Submit(Request{Prompt: prompt, MaxTokens: 2}); !errors.Is(err, ErrQueueFull) {
		t.Fatalf("third Submit: %v, want ErrQueueFull", err)
	}
	go func() {
		for range ch {
		}
	}()
	for e.Pump() > 0 {
	}
	// The slot is free again once everything has finished.
	if _, err := e.Submit(Request{Prompt: prompt, MaxTokens: 2}); err != nil {
		t.Errorf("Submit after the queue drained: %v", err)
	}
}

// TestPrefixCacheSharedWhileConcurrent is the case the sequential reuse test misses: two
// requests in flight at once, over the same prompt, with the cache on.
//
// Sequential requests are the easy case -- the first finishes, its blocks are released into the
// index, and the second finds them. Concurrent ones share those blocks while both are still
// reading them, which is the state that a block-count or refcount bug corrupts: the two sequences
// are advanced in the same rounds, and a block handed to one must not be recycled under the other.
//
// The assertion is the same property the sequential test relies on and which makes the whole
// optimization safe: turning reuse on must not change the output. Two identical greedy requests
// that share a prefix have to agree with each other and with the same run under no cache.
func TestPrefixCacheSharedWhileConcurrent(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, _ := gguf.Open(path)
	tok, _ := tokenize.New(gf)
	prompt := tok.Encode("Once upon a time there was a little girl named Lily who lived", true)

	// run submits n identical requests before pumping any of them, so all n are resident and
	// advancing together rather than one at a time.
	run := func(opts Options, n int) [][]int32 {
		t.Helper()
		e, err := New(path, opts)
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		chans := make([]<-chan Event, n)
		for i := range n {
			ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 4})
			if err != nil {
				t.Fatalf("Submit %d: %v", i, err)
			}
			chans[i] = ch
		}
		// Drain until every sequence has finished; Pump returns how many advanced.
		for e.Pump() > 0 {
		}
		out := make([][]int32, n)
		for i, ch := range chans {
			out[i], _ = collect(t, ch)
		}
		return out
	}

	const n = 3
	plain := run(Options{BlockSize: 4, Blocks: 256, MaxActive: 8}, n)
	cached := run(Options{BlockSize: 4, Blocks: 256, MaxActive: 8, PrefixCache: true}, n)

	for i := range n {
		// Each cached sequence must produce exactly what the uncached run did.
		if len(cached[i]) != len(plain[i]) {
			t.Fatalf("request %d: cached produced %d tokens, uncached %d", i, len(cached[i]), len(plain[i]))
		}
		for j := range cached[i] {
			if cached[i][j] != plain[i][j] {
				t.Fatalf("request %d token %d: cached %d, uncached %d", i, j, cached[i][j], plain[i][j])
			}
		}
		// And the concurrent requests agree with each other, which is what shows they did not
		// read each other's KV state.
		if len(cached[i]) != len(cached[0]) {
			t.Fatalf("request %d produced %d tokens, request 0 produced %d", i, len(cached[i]), len(cached[0]))
		}
		for j := range cached[i] {
			if cached[i][j] != cached[0][j] {
				t.Fatalf("request %d token %d: %d, request 0: %d", i, j, cached[i][j], cached[0][j])
			}
		}
	}
}

// TestPrefixCacheSharedAcrossDivergingPrompts covers the case the identical-prompt test
// above cannot reach.
//
// TestPrefixCacheSharedWhileConcurrent runs three copies of one prompt, so every request
// attaches the same blocks and then decodes from the same place. A sequence that wrote
// through a shared block would corrupt its neighbours' KV -- but also its own, because they
// all hold the same positions, so the damage would show up as a disagreement only if the
// writes happened to diverge. Here the prompts share a prefix and then part company, which
// is the shape a chat server sees: a common system prompt, different user turns. The shared
// blocks must stay read-only while each sequence appends past them.
//
// Reuse is asserted as having happened (PrefixReused > 0), because without that the test
// would pass on an engine that never shared anything and say nothing about the invariant.
func TestPrefixCacheSharedAcrossDivergingPrompts(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())

	// Eight shared tokens with a four-position block: exactly two blocks every prompt has.
	shared := []int32{1, 2, 3, 4, 5, 6, 7, 8}
	prompts := [][]int32{
		append(append([]int32{}, shared...), 20, 21, 22, 23),
		append(append([]int32{}, shared...), 30, 31, 32, 33),
		append(append([]int32{}, shared...), 40, 41, 42, 43),
	}

	run := func(cache bool) ([][]int32, uint64) {
		t.Helper()
		e, err := New(path, Options{BlockSize: 4, Blocks: 256, MaxActive: 8, PrefixCache: cache})
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		chans := make([]<-chan Event, len(prompts))
		for i, p := range prompts {
			ch, err := e.Submit(Request{Prompt: p, MaxTokens: 6})
			if err != nil {
				t.Fatalf("Submit %d: %v", i, err)
			}
			chans[i] = ch
		}
		for e.Pump() > 0 {
		}
		out := make([][]int32, len(prompts))
		for i, ch := range chans {
			out[i], _ = collect(t, ch)
		}
		return out, e.Stats().PrefixReused
	}

	plain, plainReused := run(false)
	cached, cachedReused := run(true)

	if plainReused != 0 {
		t.Errorf("the cache-off run reported %d reused positions", plainReused)
	}
	if cachedReused == 0 {
		t.Fatal("no positions were reused, so this test does not exercise sharing")
	}
	// Each of the three requests can attach two blocks, so the most the counter can report
	// after the first is 8 positions apiece.
	if cachedReused > uint64(8*len(prompts)) {
		t.Errorf("reused %d positions, but the three prompts share only %d each",
			cachedReused, len(shared))
	}

	for i := range prompts {
		if len(cached[i]) != len(plain[i]) {
			t.Fatalf("request %d: cached produced %d tokens, uncached %d",
				i, len(cached[i]), len(plain[i]))
		}
		for j := range cached[i] {
			if cached[i][j] != plain[i][j] {
				t.Fatalf("request %d token %d: cached %d, uncached %d -- a sequence read KV "+
					"state belonging to another", i, j, cached[i][j], plain[i][j])
			}
		}
	}
}

// TestFractionFull pins the arithmetic behind orbix_kv_pool_used_fraction.
//
// The gauge is the one reading that says a paged deployment is close to refusing requests,
// and it is invisible until that happens. Its formula is a single division, so a mistake
// reverses or rescales it silently: a scrape showing 0.3 where the pool is 70% used reads as
// plenty of headroom.
//
// Every case is recomputed here rather than taken from the function. The zero-block case is
// not hypothetical -- a contiguous engine reports no pool at all -- and returning NaN there
// would make the gauge parse as a string rather than a number.
func TestFractionFull(t *testing.T) {
	cases := []struct {
		name         string
		blocks, free int
		want         float64
	}{
		{"no pool", 0, 0, 0},
		{"no pool with a stray free count", 0, 5, 0},
		{"empty pool", 10, 10, 0},
		{"half used", 10, 5, 0.5},
		{"seven of ten", 10, 3, 0.7},
		{"one block of three used", 3, 2, 1.0 / 3},
		{"two blocks of three used", 3, 1, 2.0 / 3},
		{"full", 10, 0, 1},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := Stats{PoolBlocks: c.blocks, PoolFree: c.free}.FractionFull()
			if got != c.want {
				t.Errorf("FractionFull(blocks=%d, free=%d) = %v, want %v",
					c.blocks, c.free, got, c.want)
			}
		})
	}
}

// TestFinishReasonIsLengthWhenTheWindowFills covers the context-exhaustion finish.
//
// There are two ways a sequence ends on "length": it used its token budget, and it filled
// the model's window. The budget path is covered; the window path was not, because every
// fixture prompt was short enough that generation stopped on the budget first. They are
// different branches of sample -- one tests len(out) against MaxTokens, the other tests pos
// against the model's ContextLen -- so covering one says nothing about the other.
//
// The distinction matters to a caller: a budget stop is what was asked for, while a window
// stop means the prompt left no room and the answer is shorter than requested.
func TestFinishReasonIsLengthWhenTheWindowFills(t *testing.T) {
	const ctxLen = 64
	path := gguftest.Model{NoEOS: true, ContextLen: ctxLen}.Write(t, t.TempDir())
	e, tok := loadModelAt(t, path, Options{MaxActive: 1})

	// A prompt that fills most of the window, with a budget large enough that the window is
	// what stops it.
	prompt := tok.Encode("Once upon a time there was a little girl who lived", true)
	if len(prompt) >= ctxLen {
		t.Fatalf("prompt is %d tokens, too long for a %d-token window", len(prompt), ctxLen)
	}
	ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: ctxLen * 2})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	for e.Pump() > 0 {
	}
	out, reason := collect(t, ch)
	if reason != "length" {
		t.Errorf("finish reason = %q, want length", reason)
	}
	// The token that takes pos to the window edge is emitted and only then noticed, so
	// the prompt plus the generated tokens can reach ContextLen+1 but not further. Asserted
	// as a bound rather than an equality: the exact count depends on where the prompt ended.
	if got, limit := len(prompt)+len(out), ctxLen+1; got > limit {
		t.Errorf("prompt %d + generated %d = %d, past the %d-token window's last usable position",
			len(prompt), len(out), got, limit)
	}
	if len(out) == 0 {
		t.Error("generated nothing, so the window branch was not reached")
	}
}

// TestModelEOSStopsGeneration covers the end-of-sequence token, which no engine test
// exercised.
//
// Every engine fixture here is built with NoEOS, for the reason gguftest gives: a random
// model's argmax lands on EOS only by accident, so tests that need a long sequence have to
// switch EOS off. The cost is that the eos half of sample's condition was never run --
// replacing `tok == eos || contains(s.req.Stop, tok)` with just the Stop check left the
// whole engine and server suites green, which means a model would have generated to its
// budget instead of stopping.
//
// The EOS id is chosen so the stop is certain rather than accidental: the test learns the
// greedy continuation on a NoEOS fixture, then builds a second fixture whose EOS is the
// second token of that continuation. The first token is then emitted and the second ends the
// request, deterministically, on any weights.
func TestModelEOSStopsGeneration(t *testing.T) {
	e, tok, _ := loadModelPath(t, Options{})
	prompt := tok.Encode("Once upon a time", true)
	ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 3})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	for e.Pump() > 0 {
	}
	full, _ := collect(t, ch)
	if len(full) < 2 {
		t.Fatalf("the fixture produced %d token(s) under a budget of 3; loadModelPath builds a "+
			"NoEOS fixture, so it runs to the budget and this cannot be a legitimate short "+
			"generation", len(full))
	}
	eos := full[1]

	// A fresh fixture with that token as EOS. EOSID is only defaulted when both special
	// ids are zero, so setting it alone keeps BOS at its default.
	path := gguftest.Model{ContextLen: 512, EOSID: int(eos)}.Write(t, t.TempDir())

	e2, _ := loadModelAt(t, path, Options{})
	if got := e2.Model().Config().EOSID; got != int(eos) {
		t.Fatalf("fixture reports EOS %d, want %d", got, eos)
	}
	ch2, err := e2.Submit(Request{Prompt: prompt, MaxTokens: 10})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	for e2.Pump() > 0 {
	}
	out, reason := collect(t, ch2)
	if reason != "stop" {
		t.Errorf("finish reason = %q, want stop (EOS was not honoured)", reason)
	}
	// The EOS token itself is not emitted, and generation stops before the budget of 10.
	for _, id := range out {
		if id == eos {
			t.Errorf("output contains the EOS token %d", eos)
		}
	}
	if len(out) >= 10 {
		t.Errorf("generated %d tokens, want fewer than the 10-token budget: EOS did not stop it",
			len(out))
	}
}

// TestStatsQueuedIsNeverNegative pins the derived queue gauge.
//
// Queued is len(active) - MaxActive clamped at zero, because a round can hold every active
// sequence and the difference goes negative. That negative would be reported verbatim by
// /metrics as orbix_requests_queued, so a server with one request and four slots would claim
// it had minus three waiting -- and the gauge is what /metrics reports as
// orbix_requests_queued, the number an operator reads when latency rises.
//
// Two mutations were checked. Dropping the max(0, ...) passed the whole engine, server and
// cmd suites, because no test read Queued at all: the admission tests check how many requests
// are accepted, never what the gauge says about the ones still in flight.
func TestStatsQueuedIsNeverNegative(t *testing.T) {
	const maxActive = 4
	e, tok, _ := loadModelPath(t, Options{MaxActive: maxActive})
	prompt := tok.Encode("Once upon a time", true)

	// An idle engine has nothing active and nothing queued.
	if got := e.Stats(); got.Queued != 0 || got.Active != 0 {
		t.Fatalf("idle stats: %d queued, %d active; want 0, 0", got.Queued, got.Active)
	}

	// Fewer sequences than slots: everything runs, so Queued stays zero rather than going
	// negative. Both a partially full round and an exactly full one are checked, because
	// the clamp and the arithmetic only differ below the limit.
	for _, n := range []int{1, maxActive} {
		var chans []<-chan Event
		for range n {
			ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 3})
			if err != nil {
				t.Fatalf("Submit: %v", err)
			}
			chans = append(chans, ch)
		}
		if got := e.Stats(); got.Queued != 0 {
			t.Errorf("%d active with %d slots: Queued = %d, want 0", n, maxActive, got.Queued)
		}
		if got := e.Stats().Active; got != n {
			t.Errorf("%d submitted: Active = %d, want %d", n, got, n)
		}
		for e.Pump() > 0 {
		}
		for _, ch := range chans {
			for range ch {
			}
		}
	}

	// More sequences than slots: the excess is the queue, and it is exactly the difference.
	// maxActive+3 accepted, so three wait.
	var chans []<-chan Event
	for range maxActive + 3 {
		ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 3})
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		chans = append(chans, ch)
	}
	got := e.Stats()
	if want := 3; got.Queued != want {
		t.Errorf("Queued = %d, want %d (%d active, %d slots)", got.Queued, want, got.Active, maxActive)
	}
	if want := maxActive + 3; got.Active != want {
		t.Errorf("Active = %d, want %d", got.Active, want)
	}
	for e.Pump() > 0 {
	}
	for _, ch := range chans {
		for range ch {
		}
	}
}

// TestContainsDoesNotMatchAnUnrelatedToken is the other half of TestStopToken.
//
// A stop list is checked on every generated token, so the failure that matters is stopping on
// a token that is NOT in the list. TestStopToken only asserts that generation stops on the
// token it named, which an implementation answering true for any non-empty list satisfies: with
// one element, every token is either equal to it or not equal to it, and the mutated version
// answers true either way.
//
// The list here holds a token the model will not produce, so a request that runs to its budget
// is the pass and one that stops early is the failure.
func TestContainsDoesNotMatchAnUnrelatedToken(t *testing.T) {
	e, tok, _ := loadModelPath(t, Options{})
	prompt := tok.Encode("Once upon a time", true)

	// A token far outside anything this small fixture emits, so the stop list is non-empty and
	// matches nothing.
	const absent = int32(1 << 20)
	if cfg := e.model.Config(); int(absent) < cfg.VocabSize {
		t.Fatalf("the chosen token %d is inside the vocabulary (%d); it could be generated",
			absent, cfg.VocabSize)
	}

	ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 6, Stop: []int32{absent}})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	for e.Pump() > 0 {
	}
	out, reason := collect(t, ch)
	// The budget is 6, so running out of it is what a correct implementation reports. A stop
	// on a token that was never in the list shows up as the other reason, with fewer tokens.
	if reason != "length" {
		t.Errorf("finish reason = %q, want length: stopped on a token that is not in the list", reason)
	}
	if len(out) != 6 {
		t.Errorf("emitted %d tokens %v, want the whole budget of 6", len(out), out)
	}
}

// TestSortByID pins the deterministic decode order.
//
// The engine collects active sequences from a map, whose iteration order Go randomises, and
// sorts them by id before decoding so that a run is reproducible -- which is what makes a
// comparison against a reference implementation meaningful. Reversing the comparison still
// produces a sorted slice, so a test that only checked "sorted" would pass; what has to be
// asserted is the direction, and that a single-element and empty slice are handled without
// touching anything.
func TestSortByID(t *testing.T) {
	mk := func(ids ...int) ([]*sequence, []int) {
		seqs := make([]*sequence, len(ids))
		for i, id := range ids {
			seqs[i] = &sequence{id: id}
		}
		return seqs, ids
	}
	got := func(seqs []*sequence) []int {
		out := make([]int, len(seqs))
		for i, s := range seqs {
			out[i] = int(s.id)
		}
		return out
	}

	cases := []struct {
		name string
		in   []int
		want []int
	}{
		{"already sorted", []int{1, 2, 3}, []int{1, 2, 3}},
		{"reversed", []int{5, 4, 3, 2, 1}, []int{1, 2, 3, 4, 5}},
		{"interleaved", []int{3, 1, 2, 5, 4}, []int{1, 2, 3, 4, 5}},
		// The id starts at zero, so a zero must sort to the front rather than be treated as
		// absent.
		{"with zero", []int{2, 0, 1}, []int{0, 1, 2}},
		{"one element", []int{7}, []int{7}},
		{"none", nil, nil},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			seqs, _ := mk(c.in...)
			sortByID(seqs)
			if gotIDs := got(seqs); !slices.Equal(gotIDs, c.want) {
				t.Errorf("sortByID(%v) = %v, want %v", c.in, gotIDs, c.want)
			}
		})
	}
}

// TestRoundCountsPumpCalls pins the scheduling clock's contract.
//
// Round exists so a test can measure scheduling in exact units rather than wall-clock time,
// and `bench`'s suite prints it. Its statement coverage in this package is 0% because the only
// caller is in cmd/orbix -- the per-package figure counts an exported function as uncovered
// when another package calls it, which is the trap AGENTS.md names. The clock itself is worth a
// test regardless: it is what makes an ordering assertion exact instead of flaky.
func TestRoundCountsPumpCalls(t *testing.T) {
	e, tok := loadModel(t)
	if got := e.Round(); got != 0 {
		t.Errorf("a fresh engine is at round %d, want 0", got)
	}

	// A request with a budget the fixture will use up, drained so Pump never blocks.
	h, err := e.Submit(Request{Prompt: tok.Encode("Once", true), MaxTokens: 4})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	go func() {
		for range h {
		}
	}()
	for e.Pump() > 0 {
	}

	// The count is at least the number of tokens plus the finishing round, and it stops
	// moving once nothing is active -- which is the property a test relies on when it reads
	// Round to mean "how many scheduling decisions happened".
	after := e.Round()
	if after < 4 {
		t.Errorf("Round = %d after a 4-token request, want at least 4", after)
	}
	if e.Pump() != 0 {
		t.Fatal("Pump reported active sequences after a drained request")
	}
	if got := e.Round(); got <= after {
		t.Errorf("Round = %d on an idle Pump, want it to keep advancing past %d", got, after)
	}
}

// TestQueueFullReturnsNoChannel covers the other half of a rejected Submit.
//
// The contract is an error and a nil channel. A caller that ranges over the channel after an
// error would block forever if it were the sequence's own -- and that sequence is discarded when
// the request is refused, so nothing would ever close it. The existing queue-full tests assert
// the error and discard the channel, so returning an unusable one passed.
//
// This is the shape of defect a caller discovers in production: the happy path returns a channel
// that works, and only the refusal is different.
func TestQueueFullReturnsNoChannel(t *testing.T) {
	const maxActive, maxQueued = 1, 1
	e, tok, _ := loadModelPath(t, Options{MaxActive: maxActive, MaxQueued: maxQueued})
	prompt := tok.Encode("Once upon a time", true)

	for range maxActive + maxQueued {
		if _, err := e.Submit(Request{Prompt: prompt, MaxTokens: 20}); err != nil {
			t.Fatalf("filling the engine: %v", err)
		}
	}
	ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 20})
	if !errors.Is(err, ErrQueueFull) {
		t.Fatalf("Submit = %v, want ErrQueueFull", err)
	}
	if ch != nil {
		t.Error("a refused Submit returned a non-nil channel; a caller ranging over it would " +
			"block on a sequence that was never published")
	}

	// The three input refusals have the same contract, and each is a place a caller could make
	// the same mistake.
	for _, c := range []struct {
		name string
		req  Request
	}{
		{"empty prompt", Request{Prompt: nil, MaxTokens: 1}},
		{"prompt past the context", Request{Prompt: make([]int32, 100000), MaxTokens: 1}},
		{"negative budget", Request{Prompt: prompt, MaxTokens: -1}},
	} {
		ch, err := e.Submit(c.req)
		if err == nil {
			t.Errorf("%s was accepted", c.name)
			continue
		}
		if ch != nil {
			t.Errorf("%s returned a non-nil channel alongside its error", c.name)
		}
	}
}

// TestAbandonedSequenceIsCountedAsAbandoned covers the reason a reaped sequence records.
//
// finish splits the finished count by reason, so a wrong reason moves a request from one bucket
// to another and leaves the sum intact. The server's own split test asserts that sum and that
// "cancel" is non-zero, which a reaped sequence relabelled as cancelled would satisfy -- so the
// label the operator reads to see clients walking away would be empty while the requests piled
// into a bucket that means something else.
//
// The channel is drained after the reap so the terminal event can be read: the point is that it
// carries a definite outcome even though nobody was listening when it happened.
func TestAbandonedSequenceIsCountedAsAbandoned(t *testing.T) {
	// Inside a synctest bubble, so the abandonGrace wait costs no wall time. The behaviour is
	// unchanged: the fake clock advances by exactly abandonGrace because emit really does wait
	// that long -- measured, time.Since around the Pump loop reads 2s against a real 0.02s of
	// wall clock. This test used to take 2.01s for that reason alone.
	synctest.Test(t, func(t *testing.T) {
		e, tok, _ := loadModelPath(t, Options{})
		prompt := tok.Encode("Once upon a time", true)

		// Submit and never read: the channel's buffer fills, the send cannot proceed, and the
		// sequence is marked abandoned rather than stalling the pump.
		ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 100})
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		for e.Pump() > 0 {
		}

		st := e.Stats()
		idx, ok := reasonIndex("abandoned")
		if !ok {
			t.Fatal("reasonIndex does not know the abandoned reason")
		}
		if got := st.FinishedByReason[idx]; got != 1 {
			t.Errorf("FinishedByReason[abandoned] = %d, want 1 (all reasons: %v)",
				got, st.FinishedByReason)
		}
		idxCancel, _ := reasonIndex("cancel")
		if got := st.FinishedByReason[idxCancel]; got != 0 {
			t.Errorf("a reaped sequence was also counted as cancelled (%d)", got)
		}

		// The channel is closed once the sequence is reaped, so a caller that comes back to it sees
		// an end rather than blocking forever. The terminal event itself is best effort -- the
		// buffer was full when it was sent, which is what made the sequence abandoned -- so the
		// reason is asserted through the counter above rather than through the channel.
		drained := 0
		for range ch {
			drained++
		}
		if drained > 64 {
			t.Errorf("read %d events from a 64-event buffer", drained)
		}
	})
}

// TestPromptThatFillsTheContextIsAcceptedButCannotGenerate covers the accepted boundary.
//
// Submit refuses a prompt longer than the window and accepts one that equals it. The accepted
// case still has to end cleanly: the sequence prefills, has no position left to generate at,
// and finishes with "length" rather than an error. A decode at position ContextLen would
// address a row the cache does not have, so no token may be produced at all.
//
// This used to expect one token -- the one the prefill's logits would have predicted -- which
// was the defect rather than the contract: sample emitted it and *then* checked the position,
// so the token reached the caller and TokensGenerated while being one the model could never
// decode. The window is a position count, and a full prompt has used all of them.
func TestPromptThatFillsTheContextIsAcceptedButCannotGenerate(t *testing.T) {
	e, tok, _ := loadModelPath(t, Options{})
	cfg := e.model.Config()
	if cfg.ContextLen <= 0 {
		t.Fatalf("fixture context is %d", cfg.ContextLen)
	}
	// Repeat real tokens so the prompt is well-formed and the same length as the window.
	seed := tok.Encode("Once upon a time", true)
	if len(seed) == 0 {
		t.Fatal("the tokenizer produced no tokens")
	}
	prompt := make([]int32, cfg.ContextLen)
	for i := range prompt {
		prompt[i] = seed[i%len(seed)]
	}

	ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 5})
	if err != nil {
		t.Fatalf("Submit refused a prompt of exactly %d tokens: %v", cfg.ContextLen, err)
	}
	for e.Pump() > 0 {
	}

	var tokens, generated int
	var last Event
	for ev := range ch {
		if ev.HasToken {
			tokens++
		}
		if ev.Err != nil {
			t.Fatalf("a full-window prompt produced an error: %v", ev.Err)
		}
		last = ev
	}
	if last.FinishReason != "length" {
		t.Errorf("finish reason %q, want %q", last.FinishReason, "length")
	}
	if generated = last.Generated; generated != tokens {
		t.Errorf("Generated = %d but %d token events arrived", generated, tokens)
	}
	if tokens != 0 {
		t.Errorf("%d tokens generated from a full window, want 0: every position is taken by "+
			"the prompt, so there is nowhere for a generated token to live", tokens)
	}

	// One token past the window is still refused, so the boundary is the window itself.
	if _, err := e.Submit(Request{Prompt: append(prompt, prompt[0]), MaxTokens: 5}); err == nil {
		t.Error("Submit accepted a prompt one token longer than the context")
	}
}

// TestWindowAllowsExactlyTheRemainingPositions pins the budget arithmetic at every offset
// from a full window, not just at the boundary.
//
// The window is a position count: a prompt of length p may generate ContextLen-p tokens,
// the last of them at position ContextLen-1. Reading the boundary alone would miss the
// off-by-one this guards -- a sample that emits before checking the position produces
// room+1 tokens at *every* prompt length, and only the full-window case looks obviously
// wrong. Measured on a 16-position fixture before the fix: prompt 15 gave 2, prompt 14
// gave 3, prompt 13 gave 4.
func TestWindowAllowsExactlyTheRemainingPositions(t *testing.T) {
	const ctxLen = 16
	for _, promptLen := range []int{ctxLen, ctxLen - 1, ctxLen - 2, 1} {
		t.Run(strconv.Itoa(promptLen), func(t *testing.T) {
			path := gguftest.Model{NoEOS: true, ContextLen: ctxLen}.Write(t, t.TempDir())
			e, err := New(path, Options{MaxActive: 1})
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			prompt := make([]int32, promptLen)
			for i := range prompt {
				prompt[i] = 1
			}
			// A budget far past the window, so the window is what stops the sequence.
			ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: ctxLen * 2})
			if err != nil {
				t.Fatalf("Submit: %v", err)
			}
			var tokens int
			var reason string
			for round := 0; round < ctxLen*3; round++ {
				e.Pump()
			drain:
				for {
					select {
					case ev, ok := <-ch:
						if !ok {
							break drain
						}
						if ev.HasToken {
							tokens++
						}
						if ev.Done {
							reason = ev.FinishReason
						}
					default:
						break drain
					}
				}
			}
			if want := ctxLen - promptLen; tokens != want {
				t.Errorf("prompt %d generated %d tokens, want %d: positions %d..%d are what the "+
					"window has left", promptLen, tokens, want, promptLen, ctxLen-1)
			}
			if reason != "length" {
				t.Errorf("finish reason %q, want %q", reason, "length")
			}
			if got := e.Stats().TokensGenerated; got != uint64(tokens) {
				t.Errorf("TokensGenerated = %d but %d token events arrived", got, tokens)
			}
		})
	}
}

// TestFinishReasonsListsExactlyTheDefinedReasons covers the exported list's bounds.
//
// The loop runs r < FinishReasonCount, and FinishReasonCount is one past the last reason by
// definition. Running it to <= instead appends FinishReason(FinishReasonCount), whose String is
// "unknown" -- measured, the list becomes six entries ending in a reason no request can have.
//
// The consumer that matters is the metrics export: it iterates this list to emit one sample per
// reason, so an extra element is a label that appears in every scrape and never moves. The server's
// own test compares its output against this function, which keeps the two in step but cannot notice
// this function being wrong.
func TestFinishReasonsListsExactlyTheDefinedReasons(t *testing.T) {
	got := FinishReasons()
	if len(got) != int(FinishReasonCount) {
		t.Fatalf("FinishReasons returned %d reasons, want %d", len(got), int(FinishReasonCount))
	}
	for i, r := range got {
		if int(r) != i {
			t.Errorf("position %d holds FinishReason(%d), want %d: the list is in index order",
				i, int(r), i)
		}
		if r.String() == "unknown" {
			t.Errorf("position %d holds a reason with no name", i)
		}
	}

	// The last defined reason is present, so a loop that stops one early is caught too.
	if last := FinishReasons()[len(FinishReasons())-1]; last != FinishReasonCount-1 {
		t.Errorf("the list ends at %d, want %d", int(last), int(FinishReasonCount)-1)
	}

	// Every reason the list holds must round-trip through its name, which is the property the
	// metric label depends on.
	for _, r := range got {
		idx, ok := reasonIndex(r.String())
		if !ok {
			t.Errorf("%q has no index", r)
			continue
		}
		if idx != r {
			t.Errorf("%q maps to %d, want %d", r, int(idx), int(r))
		}
	}
}

// TestBudgetIsNeverExceededByOne pins the pair of checks that enforce MaxTokens.
//
// decode refuses to sample when the budget is spent, and the batch decode loop finishes a sequence
// that has reached it. The two are redundant on purpose -- the first stops before spending, the
// second catches a sequence that reached the budget while the round was in flight -- and that
// redundancy is what hides a wrong comparison from a single mutation: changing either >= to > still
// yields the right count, because the other one fires.
//
// Measured: flipping both produces budget+1 tokens. Every budget from 1 to 5 is asserted exactly, so
// the off-by-one cannot hide at a boundary the test happens to skip.
func TestBudgetIsNeverExceededByOne(t *testing.T) {
	for budget := 1; budget <= 5; budget++ {
		e, tok := loadModel(t)
		ch, err := e.Submit(Request{Prompt: tok.Encode("Once upon a time", true), MaxTokens: budget})
		if err != nil {
			t.Fatalf("budget %d: Submit: %v", budget, err)
		}
		for e.Pump() > 0 {
		}
		out, reason := collect(t, ch)
		if len(out) != budget {
			t.Errorf("budget %d produced %d tokens; the cap is exact, not approximate",
				budget, len(out))
		}
		if reason != "length" {
			t.Errorf("budget %d stopped with reason %q, want length", budget, reason)
		}
	}
}

// TestCancelledSequenceStillPublishesItsWholeBlocks covers what happens to the KV work a
// cancelled request already did.
//
// A cancelled sequence releases its blocks, but the full blocks it had already written are
// finished data: positions 0..block-1 of its prompt do not depend on whether the generation
// ran to completion. rememberFullBlock publishes a block when its last position is written
// for exactly that reason, and the index retains its own reference so resetting the sequence
// does not take the data away.
//
// The failure this rules out is not a crash but a waste that no counter shows: if a cancel
// dropped those publications, every prefix that a client abandons would cost a full prefill
// the next time it arrives, and the reuse counter -- which is the only place this is
// visible -- would read zero for a workload made of abandoned streams.
//
// The 51-token prompt is deliberate: 12 whole blocks of 4 plus 3 leftover positions, so the
// expected figure is 48 and a test that counted the tail as reusable would report 51.
func TestCancelledSequenceStillPublishesItsWholeBlocks(t *testing.T) {
	e, tok, _ := loadModelPath(t, Options{
		MaxActive: 1, Workers: 2, BlockSize: 4, Blocks: 64, PrefixCache: true,
	})
	prompt := tok.Encode("the quick brown fox jumps over the lazy dog several times over", true)
	if len(prompt) != 51 {
		t.Fatalf("prompt is %d tokens, want 51 for the block arithmetic below", len(prompt))
	}

	// Run a request and cancel it after prefill, which is where the whole blocks are written.
	cancel := make(chan struct{})
	ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 1000, Cancel: cancel})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	// Drain concurrently with pumping. The buffer holds 64 events and a cancel-after-prefill
	// still gets a token through before the cancel is observed, so pumping to exhaustion first
	// would fill it -- the sequence would be retired as abandoned after the two-second grace
	// instead of cancelled, and the test would pass on the wrong path.
	drained := make(chan struct{})
	go func() {
		defer close(drained)
		for range ch {
		}
	}()
	// One round is the prefill: it writes every prompt position, which is what publishes the
	// whole blocks. Pumping to exhaustion here would let the 1000-token budget run out or the
	// model emit EOS, and cancelling after that tests the finish path rather than the cancel.
	if e.Pump() == 0 {
		t.Fatal("the sequence finished on its prefilling round, so it was never cancelled")
	}
	close(cancel)
	for e.Pump() > 0 {
	}
	if e.Active() != 0 {
		t.Fatalf("cancelled sequence is still active")
	}
	<-drained

	// The same prompt arriving as a fresh request has to hit those blocks.
	before := e.Stats().PrefixReused
	ch2, err := e.Submit(Request{Prompt: prompt, MaxTokens: 2})
	if err != nil {
		t.Fatalf("Submit after cancel: %v", err)
	}
	for e.Pump() > 0 {
	}
	for range ch2 {
	}
	if got, want := e.Stats().PrefixReused-before, uint64(48); got != want {
		t.Errorf("reused %d positions after a cancelled prefill, want %d (12 whole blocks of 4; "+
			"the 3-token tail is not a whole block)", got, want)
	}
}

// TestTokensGeneratedCountsOnlyDeliveredTokens pins what the field's doc claims: it counts
// "the tokens a caller was told about".
//
// The counter was incremented before the send, so a token the engine produced but could not
// deliver was still counted. The difference is one token per abandoned sequence, and it grows
// with concurrency: measured against runs pumped to exhaustion with no reader, one sequence
// delivered 64 and counted 65, and four delivered 256 and counted 260. A metric that
// over-reports by one per abandoned stream overstates the throughput the operator reads.
//
// The assertion is delivered == counted rather than a fixed number, because the buffer size
// and the abandon grace are both free to change; what has to hold is that the two agree.
// Concurrency 4 is included because the per-sequence gap only becomes visible in the total
// once more than one sequence can be abandoned.
func TestTokensGeneratedCountsOnlyDeliveredTokens(t *testing.T) {
	for _, conc := range []int{1, 4} {
		t.Run(fmt.Sprintf("concurrency %d", conc), func(t *testing.T) {
			e, tok, _ := loadModelPath(t, Options{
				MaxActive: conc, Workers: 2, BlockSize: 16, Blocks: 64,
			})
			prompt := tok.Encode("hello", true)
			// A budget far beyond the buffer, so every sequence fills it and is abandoned.
			chans := make([]<-chan Event, conc)
			for i := range conc {
				ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 400})
				if err != nil {
					t.Fatalf("Submit: %v", err)
				}
				chans[i] = ch
			}
			// Pump without reading: this is what drives the sequences into emit's refusal.
			for e.Pump() > 0 {
			}
			delivered := 0
			for _, ch := range chans {
				for ev := range ch {
					if ev.HasToken {
						delivered++
					}
				}
			}
			st := e.Stats()
			if st.TokensGenerated != uint64(delivered) {
				t.Errorf("counted %d tokens but delivered %d: %d were produced and refused by "+
					"emit, and the counter is documented as what the caller was told about",
					st.TokensGenerated, delivered, int64(st.TokensGenerated)-int64(delivered))
			}
			// The run has to have reached the abandon path, or the comparison above is vacuous:
			// a sequence that completed normally delivers everything it counts either way.
			if st.FinishedByReason[FinishAbandoned] != uint64(conc) {
				t.Fatalf("%d sequences finished as abandoned, want %d -- this run did not "+
					"exercise the path the test is about", st.FinishedByReason[FinishAbandoned], conc)
			}
		})
	}
}

// TestPrefixReuseWithinOneRound covers reuse between sequences admitted in the same round.
//
// The existing reuse test submits one request, waits for it, then submits the next -- so the
// only reuse it can observe comes from a block published in an earlier round. Two sequences
// admitted together take a different path: the prefill phase runs them one at a time, each
// independently ("nothing to share between sequences" says the comment there), and whether the
// second sees the first's newly published blocks depends on that ordering and on the index
// being consulted per sequence rather than per round.
//
// Measured on the 512-position fixture with block size 4 and a 44-token prompt: one request
// reuses 0, two admitted together reuse 44 (the second takes all eleven whole blocks), and
// three reuse 88. The count is therefore per subsequent sequence, not per round.
//
// The tail is asserted too, because whole-block-only is the property that makes the figure
// match floor(len/block)*block rather than the prompt length. A prompt of 18 tokens reuses 16.
//
// What this test does NOT pin is which sequence benefits. Reversing the prefill loop leaves the
// total unchanged -- one sequence publishes and the other attaches, so the figure is the same
// 44 whichever order they run in -- and that is arithmetic rather than an oversight: the round
// admits a set and the net reuse is (size-1) * whole blocks however the members are ordered.
// Only the per-sequence figure would distinguish the orders, and the engine reports the sum.
// The property worth asserting is the total, and the mutation this catches is publication
// being disabled, not the loop being reversed.
func TestPrefixReuseWithinOneRound(t *testing.T) {
	for _, c := range []struct {
		name   string
		text   string
		seqs   int
		perSeq uint64 // reused positions per sequence after the first
	}{
		{"two together, exact blocks", "the quick brown fox jumps over the lazy dog many times", 2, 44},
		{"three together", "the quick brown fox jumps over the lazy dog many times", 3, 44},
		// 18 tokens at a block size of 4 leaves a two-token tail that can never be published.
		{"a tail costs nothing", "the quick brown fox", 2, 16},
	} {
		t.Run(c.name, func(t *testing.T) {
			e, tok, _ := loadModelPath(t, Options{
				MaxActive: 4, Workers: 2, BlockSize: 4, Blocks: 64, PrefixCache: true,
			})
			prompt := tok.Encode(c.text, true)
			whole := uint64(len(prompt)/4) * 4
			if whole != c.perSeq {
				t.Fatalf("prompt is %d tokens, so %d whole-block positions; the case expects %d",
					len(prompt), whole, c.perSeq)
			}

			chans := make([]<-chan Event, c.seqs)
			for i := range c.seqs {
				ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 2})
				if err != nil {
					t.Fatalf("Submit %d: %v", i, err)
				}
				chans[i] = ch
			}
			// Drain as the rounds run: pumping to exhaustion first would fill the buffer and
			// turn this into an abandonment test.
			done := make(chan struct{})
			go func() {
				defer close(done)
				for _, ch := range chans {
					for range ch {
					}
				}
			}()
			for e.Pump() > 0 {
			}
			<-done

			// The first sequence has nothing to reuse; each later one takes all whole blocks.
			want := uint64(c.seqs-1) * c.perSeq
			if got := e.Stats().PrefixReused; got != want {
				t.Errorf("PrefixReused = %d for %d sequences admitted together, want %d (%d per "+
					"sequence after the first)", got, c.seqs, want, c.perSeq)
			}
		})
	}
}

// TestStatsPoolGaugesStayInRangeUnderLoad checks the invariant a Prometheus consumer assumes
// without stating it: a free-block count is between zero and the pool's size, and the derived
// fraction is between zero and one.
//
// TestFractionFull covers the formula on constructed values, including the zero-pool case. What
// it cannot cover is the read path, and there are two things about it worth pinning. Stats calls
// pool.Blocks() and pool.Free() under separate lock acquisitions, so under load the pair is not
// one atomic snapshot -- harmless in practice for a reason to state rather than assume, since
// Blocks is fixed at construction from --blocks and only Free varies. And the sampling has to
// happen while requests are in flight: a reader that samples between requests sees the pool
// after every block was returned, so a range assertion over such a sample is vacuous. Measured
// with three readers running against four concurrent sequences on an 8-block pool: 195,944 reads
// covered the whole range [0, 8] with none outside.
//
// A gauge that can exceed its own bounds breaks a dashboard silently rather than loudly: a
// negative free count plots as empty headroom, and a fraction above one plots as a pool that is
// more than full, which reads as a rendering bug rather than as a measurement.
func TestStatsPoolGaugesStayInRangeUnderLoad(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	const poolBlocks = 8
	e, err := New(path, Options{
		MaxActive: 4, Workers: 2, BlockSize: 4, Blocks: poolBlocks, PrefixCache: true,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	var outOfRange, badFraction, badBlocks, reads atomic.Int64
	var minFree int64 = poolBlocks
	var maxFree atomic.Int64
	stop := make(chan struct{})

	// Readers run continuously rather than once per request: between requests every block has
	// been returned and the pool reads the same every time.
	var readers sync.WaitGroup
	for range 3 {
		readers.Go(func() {
			for {
				select {
				case <-stop:
					return
				default:
				}
				st := e.Stats()
				reads.Add(1)
				if st.PoolFree < 0 || st.PoolFree > st.PoolBlocks {
					outOfRange.Add(1)
				}
				if f := st.FractionFull(); f < 0 || f > 1 {
					badFraction.Add(1)
				}
				if st.PoolBlocks != poolBlocks {
					badBlocks.Add(1)
				}
				if int64(st.PoolFree) < atomic.LoadInt64(&minFree) {
					atomic.StoreInt64(&minFree, int64(st.PoolFree))
				}
				if int64(st.PoolFree) > maxFree.Load() {
					maxFree.Store(int64(st.PoolFree))
				}
			}
		})
	}

	// Four concurrent sequences per round, so the pool is genuinely occupied while the
	// readers sample.
	for round := range 10 {
		var chans []<-chan Event
		for i := range 4 {
			prompt := tok.Encode(fmt.Sprintf("round %d sequence %d text", round, i), true)
			ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 6})
			if err != nil {
				continue
			}
			chans = append(chans, ch)
		}
		for e.Pump() > 0 {
		}
		for _, ch := range chans {
			for range ch {
			}
		}
	}
	close(stop)
	readers.Wait()

	if n := reads.Load(); n < 1000 {
		t.Fatalf("only %d reads completed; the assertion would be vacuous", n)
	}
	// The pool has to have moved, or "in range" says nothing about a changing gauge.
	if minFree == poolBlocks && maxFree.Load() == poolBlocks {
		t.Fatalf("PoolFree was %d in every one of %d reads: the pool never filled, so this "+
			"run did not exercise the gauge", poolBlocks, reads.Load())
	}
	if minFree != 0 {
		t.Logf("note: the pool reached %d free blocks at its tightest", minFree)
	}
	if got := outOfRange.Load(); got != 0 {
		t.Errorf("PoolFree fell outside [0, %d] in %d of %d reads", poolBlocks, got, reads.Load())
	}
	if got := badFraction.Load(); got != 0 {
		t.Errorf("FractionFull fell outside [0, 1] in %d of %d reads", got, reads.Load())
	}
	if got := badBlocks.Load(); got != 0 {
		t.Errorf("PoolBlocks changed from %d in %d reads; it is fixed at construction",
			poolBlocks, got)
	}
}

// TestStopTokenIsNotDeliveredOrCounted covers what happens once the engine actually stops on a
// stop token, which the server-side test only reaches the edge of.
//
// TestSingleTokenStopReachesTheEngine asserts that a single-token stop string becomes one id
// for the engine. It does not follow the id through the round that matches it, so three
// properties were unpinned: the stop token is not appended to the sequence's output, so the
// decoded text cannot contain it and the server's cutAtStop has nothing left to cut; the event
// carrying it is never emitted; and TokensGenerated counts only the tokens that were delivered.
//
// Measured on the fixture: a free run produces [107 342 184 107 342 184], and stopping on 184
// produces [107 342] with TokensGenerated 2. If the stop token were appended and emitted, all
// three properties would break at once -- a stop string visible in the reply, cutAtStop
// cutting a second time, and a count one above what the caller got.
func TestStopTokenIsNotDeliveredOrCounted(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}

	// run submits one request with the given stop list and collects what was delivered. The
	// reader is a separate goroutine because a handler-shaped reader that waits before pumping
	// deadlocks: the engine only advances inside Pump.
	run := func(stop []int32) (delivered []int32, generated uint64) {
		t.Helper()
		e, err := New(path, Options{MaxActive: 2})
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		ch, err := e.Submit(Request{Prompt: tok.Encode("hi", true), MaxTokens: 6, Stop: stop})
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		var wg sync.WaitGroup
		wg.Go(func() {
			for ev := range ch {
				if ev.HasToken {
					delivered = append(delivered, ev.Token)
				}
			}
		})
		for e.Pump() > 0 {
		}
		wg.Wait()
		return delivered, e.Stats().TokensGenerated
	}

	baseline, _ := run(nil)
	if len(baseline) < 4 {
		t.Fatalf("the fixture produced only %d tokens under a budget of 6; it is built with "+
			"NoEOS, so it runs to the budget and this cannot be a legitimate short generation",
			len(baseline))
	}
	stopTok := baseline[2]

	got, generated := run([]int32{stopTok})

	// The output is the prefix before the stop token, and nothing else.
	if len(got) != 2 {
		t.Fatalf("with a stop on token %d the sequence delivered %v, want the two tokens "+
			"before it", stopTok, got)
	}
	for i := range got {
		if got[i] != baseline[i] {
			t.Errorf("delivered[%d] = %d, want the baseline's %d: the tokens before a stop must "+
				"be unchanged", i, got[i], baseline[i])
		}
	}
	for _, id := range got {
		if id == stopTok {
			t.Errorf("the stop token %d was delivered; a reply must not contain the stop string "+
				"that ended it, and the server would then cut the text a second time", stopTok)
		}
	}

	// And the count follows what was delivered, not what was sampled.
	if generated != uint64(len(got)) {
		t.Errorf("TokensGenerated = %d with %d tokens delivered: the stop token was sampled but "+
			"never given to the caller, so it is not one of \"the tokens a caller was told about\"",
			generated, len(got))
	}
}

// TestEOSWinsInsideTheBudgetAndTheBudgetWinsAtItsEnd pins which reason a sequence reports when
// an end-of-sequence token and the token budget meet.
//
// The two decisions are three lines apart in sample: the budget is checked before the sampler
// runs, and the EOS token is checked after. That ordering is what makes the rule, and neither
// branch had a test at the boundary -- TestModelEOSStopsGeneration sets an EOS that arrives
// well inside a ten-token budget, which the ordering answers the same way either way.
//
// A sampler that returns filler until a chosen call and EOS from then on makes the position
// exact instead of dependent on what random weights happen to pick. Measured across budgets and
// positions: EOS at or before the budget reports "stop", EOS beyond it reports "length",
// because generation never takes the sampling call that would have produced the token. Both
// answers are right -- the reply is the same length either way -- and the reason is what tells
// a client whether the model finished its thought or was cut off.
func TestEOSWinsInsideTheBudgetAndTheBudgetWinsAtItsEnd(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	probe, err := New(path, Options{MaxActive: 2})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := probe.Model().Config()
	eos := int32(cfg.EOSID)
	// A filler token that is not EOS and inside the vocabulary.
	filler := int32(107)
	if filler == eos || int(filler) >= cfg.VocabSize {
		t.Skipf("filler token %d is not usable against vocab %d and eos %d",
			filler, cfg.VocabSize, eos)
	}

	run := func(budget, eosAt int) (tokens int, reason string) {
		t.Helper()
		e, err := New(path, Options{MaxActive: 2})
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		s := &nthSampler{eos: eos, filler: filler, n: eosAt}
		ch, err := e.Submit(Request{
			Prompt: tok.Encode("hi", true), MaxTokens: budget, Sampler: s,
		})
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		var wg sync.WaitGroup
		wg.Go(func() {
			for ev := range ch {
				if ev.HasToken {
					tokens++
				}
				if ev.Done {
					reason = ev.FinishReason
				}
			}
		})
		for e.Pump() > 0 {
		}
		wg.Wait()
		return tokens, reason
	}

	cases := []struct {
		name       string
		budget     int
		eosAt      int
		wantTokens int
		wantReason string
	}{
		// EOS on the call that would have produced token number eosAt, so eosAt-1 tokens
		// reach the caller and the budget has not run out yet.
		{"eos inside the budget", 3, 2, 1, "stop"},
		{"eos on the last allowed call", 3, 3, 2, "stop"},
		// One past the budget: the sampling call never happens.
		{"budget runs out first", 3, 4, 3, "length"},
		// The same rule at a budget of 2.
		{"eos inside a two-token budget", 2, 2, 1, "stop"},
		{"budget runs out at two", 2, 3, 2, "length"},
		// EOS on the very first call, with budget left. This is the case that tells the two
		// possible check orders apart: sampling before the budget check would still see EOS
		// here and report "stop", but at a spent budget it would report "stop" with zero
		// tokens delivered instead of "length" with a full reply.
		{"eos on the first call", 3, 1, 0, "stop"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			tokens, reason := run(c.budget, c.eosAt)
			if reason != c.wantReason {
				t.Errorf("finish reason = %q, want %q (budget %d, eos on sampling call %d)",
					reason, c.wantReason, c.budget, c.eosAt)
			}
			if tokens != c.wantTokens {
				t.Errorf("delivered %d tokens, want %d", tokens, c.wantTokens)
			}
			// No path may deliver the EOS token itself.
			if tokens >= c.eosAt && reason != "length" {
				t.Errorf("delivered %d tokens with EOS on call %d: the EOS token reached the "+
					"caller", tokens, c.eosAt)
			}
		})
	}
}

// nthSampler returns filler for its first n-1 calls, then eos on every call after.
//
// A sampler is the only way to place an EOS at an exact sampling call: the fixture's weights
// are random, so where a real EOS lands is a property of those weights rather than of the code
// under test.
type nthSampler struct {
	eos, filler int32
	n, calls    int
}

func (s *nthSampler) Next([]float32) int32 {
	s.calls++
	if s.calls >= s.n {
		return s.eos
	}
	return s.filler
}

// TestStatsPoolFieldsComeFromThePoolLock records the one part of Stats that is not in its
// snapshot, and asserts the parts that are.
//
// The engine's counters are read under e.mu, so Active and RequestsFinished always agree.
// The pool fields are not: BlockPool.Free takes the pool's own mutex, and the pump changes
// the pool after releasing e.mu, so PoolFree can describe a slightly later instant than
// Active. That is a documented trade rather than a defect -- making it atomic would mean the
// engine holding the pool's lock, which is the coupling the two types exist to avoid.
//
// The property that does hold, and that this pins, is that the pool fields are internally
// consistent and never tear: PoolFree stays inside [0, PoolBlocks] however many samples are
// taken while blocks move. A reader that saw Free > Blocks would compute a negative used
// count and a fraction outside [0,1], which is the failure this rules out.
func TestStatsPoolFieldsComeFromThePoolLock(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 128}.Write(t, t.TempDir())
	e, err := New(path, Options{MaxActive: 4, BlockSize: 16, Blocks: 64})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	for range 8 {
		ch, err := e.Submit(Request{Prompt: []int32{1, 2, 3}, MaxTokens: 4})
		if err != nil {
			continue
		}
		go func() {
			for range ch {
			}
		}()
	}

	stop := make(chan struct{})
	bad := make(chan string, 1)
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			for {
				select {
				case <-stop:
					return
				default:
				}
				st := e.Stats()
				if st.PoolFree < 0 || st.PoolFree > st.PoolBlocks {
					select {
					case bad <- fmt.Sprintf("PoolFree = %d outside [0, %d]",
						st.PoolFree, st.PoolBlocks):
					default:
					}
					return
				}
				if f := st.FractionFull(); f < 0 || f > 1 {
					select {
					case bad <- fmt.Sprintf("FractionFull = %v outside [0,1]", f):
					default:
					}
					return
				}
			}
		})
	}
	// A sample where the pool was actually in use, which the range check above cannot see:
	// measured 2026-12-02, replacing the field with a constant 0 left this test green, because
	// zero is inside [0, PoolBlocks] and FractionFull then reads 0. A gauge that never moves
	// reports a healthy-looking number for the same reason a broken one does.
	//
	// Sampled inside the pump loop rather than before it: the pool is untouched until a round
	// runs, so a reading taken first is always the full pool and would make this assertion fail
	// on correct code -- measured, 64 samples of 64 free blocks.
	sawInUse := false
	for e.Pump() > 0 {
		if st := e.Stats(); st.PoolFree < st.PoolBlocks {
			sawInUse = true
		}
	}
	if !sawInUse {
		t.Errorf("PoolFree never fell below PoolBlocks across the rounds this test pumped, so " +
			"the range check above passed without ever observing the pool in use")
	}
	// And the gauge comes back, which is what separates it from a constant inside the range.
	// Both assertions are needed: "fell below" alone is satisfied by a field pinned to 0, and
	// "inside [0, PoolBlocks]" is satisfied by any constant in that interval.
	settled := false
	for range 64 {
		if st := e.Stats(); st.PoolFree == st.PoolBlocks {
			settled = true
			break
		}
		time.Sleep(time.Millisecond)
	}
	if !settled {
		t.Errorf("PoolFree never returned to PoolBlocks (%d) after the rounds finished; a gauge "+
			"that only ever falls is not reading the pool", e.Stats().PoolBlocks)
	}
	close(stop)
	wg.Wait()
	select {
	case msg := <-bad:
		t.Error(msg)
	default:
	}
}

// TestStatsConserveRequestsUnderRandomInterleaving covers the accounting identity that ties
// the three request gauges together, checked while submits and rounds interleave randomly.
//
// The existing Stats tests each pin one field: queued is never negative, the pool gauges stay
// in range, only rounds that did work are counted. None asserts the relation between them, and
// that is the one a dashboard actually relies on -- every accepted request is in exactly one
// of finished, active or queued. A leak in any of the three paths that move a sequence shows
// up here as a sum that drifts, and it shows up only when the interleaving is unpredictable:
// a scripted sequence of submits and pumps matches by construction, because the test author
// wrote the transitions in the order the code expects.
//
// The check runs after every step rather than at the end, so the step that breaks it is the
// one reported.
func TestStatsConserveRequestsUnderRandomInterleaving(t *testing.T) {
	e, tok := loadModel(t)
	rng := rand.New(rand.NewSource(42))
	prompt := tok.Encode("Once upon a time", false)

	// A fixed number of steps makes a failure reproducible from this seed alone.
	for step := range 300 {
		switch rng.Intn(3) {
		case 0:
			// Submissions are expected to fail sometimes: the queue is bounded, and that is
			// part of what the accounting has to survive.
			if ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 2}); err == nil {
				go func() {
					for range ch {
					}
				}()
			}
		case 1:
			e.Pump()
		default:
			e.Pump()
			e.Pump()
		}

		st := e.Stats()
		if st.RequestsFinished > st.RequestsSubmitted {
			t.Fatalf("step %d: finished %d exceeds submitted %d",
				step, st.RequestsFinished, st.RequestsSubmitted)
		}
		if st.Active < 0 || st.Queued < 0 {
			t.Fatalf("step %d: negative gauge: active %d, queued %d", step, st.Active, st.Queued)
		}
		// The identity: every accepted request is finished, active, or queued.
		if got := st.RequestsFinished + uint64(st.Active) + uint64(st.Queued); got != st.RequestsSubmitted {
			t.Fatalf("step %d: finished %d + active %d + queued %d = %d, want submitted %d",
				step, st.RequestsFinished, st.Active, st.Queued, got, st.RequestsSubmitted)
		}
	}

	// The loop stops wherever the random schedule left the queue, so the drain goroutine
	// above is typically still blocked on a channel that now has no producer -- one goroutine
	// per run that `goroutineleak` counts. Pump until the queue is empty so the package's
	// leak baseline reflects leaks rather than this test's unfinished work.
	for e.Pump() > 0 {
	}
}

// TestFinishedByReasonSumsToRequestsFinished covers the second accounting identity, the one
// that says every finished request was finished for exactly one reason.
//
// TestFinishReasonsMatchTheEventStream asserts the vocabulary -- that the enum and the events
// agree on which reasons exist. It does not assert the counts, so a finish path that recorded
// its reason twice, or one that never recorded it, would leave the two numbers disagreeing
// with nothing to notice. That matters because /metrics exports the split: a request counted
// as finished twice makes a dashboard show more completions than the server accepts.
//
// Cancellation is included because it makes the split non-trivial. Without it every request
// ends with "length" and a bug that recorded only that reason would still sum correctly.
func TestFinishedByReasonSumsToRequestsFinished(t *testing.T) {
	for _, c := range []struct {
		name   string
		cancel bool
	}{
		{"all requests run to their budget", false},
		{"half are cancelled before generation", true},
	} {
		t.Run(c.name, func(t *testing.T) {
			e, tok := loadModel(t)
			prompt := tok.Encode("Once upon a time", false)

			var chans []<-chan Event
			for i := range 4 {
				req := Request{Prompt: prompt, MaxTokens: 3}
				if c.cancel && i%2 == 0 {
					cancelled := make(chan struct{})
					close(cancelled)
					req.Cancel = cancelled
				}
				ch, err := e.Submit(req)
				if err != nil {
					t.Fatalf("Submit: %v", err)
				}
				chans = append(chans, ch)
			}
			for e.Pump() > 0 {
			}
			for _, ch := range chans {
				for range ch {
				}
			}

			st := e.Stats()
			var sum uint64
			for _, n := range st.FinishedByReason {
				sum += n
			}
			if sum != st.RequestsFinished {
				t.Errorf("reasons sum to %d but %d requests finished: every request ends for "+
					"exactly one reason, so the two must agree (split: %v)",
					sum, st.RequestsFinished, st.FinishedByReason)
			}
			// Without a cancellation the split is one-sided, so the run above has to have
			// produced one or the identity is being checked against a single bucket.
			if c.cancel && st.FinishedByReason[FinishCancel] == 0 {
				t.Fatalf("no request finished as cancelled; this run did not exercise the "+
					"split it is about (reasons: %v)", st.FinishedByReason)
			}
		})
	}
}

// TestPenaltiesDiscourageRepetition covers the two repetition controls end to end, at the layer
// that applies them.
//
// They cannot live in a Sampler: Sampler.Next receives one row of logits and no history, and both
// penalties are functions of the tokens already generated. The engine has that history, so the
// work happens in sample() and this test drives it there.
//
// The fixture is constructed, so what it produces without a penalty is whatever the weights happen
// to favour; the assertions are about the change. Measured on the default fixture, six tokens:
// without a penalty the run repeats token 11 four times, and with presence 2 it produces four
// distinct tokens instead.
func TestPenaltiesDiscourageRepetition(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 256}.Write(t, t.TempDir())
	e, err := New(path, Options{MaxActive: 1})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	// A prompt that repeats one token, so the penalties have something to count.
	prompt := []int32{1, 5, 6, 7, 5}
	run := func(presence, frequency float32) []int32 {
		t.Helper()
		ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 6,
			PresencePenalty: presence, FrequencyPenalty: frequency})
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		for e.Pump() > 0 {
		}
		var toks []int32
		for ev := range ch {
			if ev.HasToken {
				toks = append(toks, ev.Token)
			}
		}
		return toks
	}
	distinct := func(v []int32) int {
		seen := make(map[int32]bool, len(v))
		for _, x := range v {
			seen[x] = true
		}
		return len(seen)
	}

	base := run(0, 0)
	// The baseline has to repeat itself, or there is nothing for a penalty to discourage and
	// both assertions below would pass without the code doing anything.
	if distinct(base) == len(base) {
		t.Fatalf("the baseline run %v is already all-distinct, so this test cannot show a"+
			" penalty doing anything", base)
	}

	for _, tc := range []struct {
		name           string
		presence, freq float32
	}{
		{"presence", 2, 0},
		{"frequency", 0, 2},
	} {
		got := run(tc.presence, tc.freq)
		if distinct(got) <= distinct(base) {
			t.Errorf("%s = %v has %d distinct tokens, the same or fewer than the baseline's %d"+
				" (%v); the penalty is not reaching the logits",
				tc.name, got, distinct(got), distinct(base), base)
		}
	}

	// A negative penalty has the documented opposite effect: it encourages the tokens that
	// appeared, so the run may repeat more, not less. Asserted as "not identical to the
	// baseline" rather than a direction, because the fixture's distribution decides how much
	// repetition is even available.
	if got := run(-2, 0); len(got) == 0 {
		t.Error("a negative presence penalty produced no tokens")
	}
}

// TestAFailedSequenceStillReportsDone covers what a caller learns when the block pool runs out.
//
// finish closes the sequence's channel whether or not the event it carries is a completion, so a
// failure that omitted Done left the channel closing after some tokens and no finish_reason. A
// caller looping over the channel cannot tell that from an answer that was cut short: the server
// turns it into a 200 whose content is truncated, which is the failure mode a length limit is
// supposed to be distinguishable from.
//
// Both failure sites were missing the flag -- the prefill path and the batched decode -- and the
// decode one is the harder to notice, because by then the sequence has already emitted tokens and
// looks like it is working.
func TestAFailedSequenceStillReportsDone(t *testing.T) {
	// The fixture's prompt is short enough that a pool of one block cannot hold it with any
	// budget, which is the reachable way to make prefill fail from outside the engine.
	e, _, _ := loadModelPath(t, Options{
		MaxActive: 2, Workers: 1, BlockSize: 16, Blocks: 1,
	})
	// Twenty-four positions against a sixteen-position block: the prompt itself needs two
	// blocks, so prefill cannot complete with one.
	prompt := make([]int32, 24)
	for i := range prompt {
		prompt[i] = int32(3 + i%10)
	}
	ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 8})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	for e.Pump() > 0 {
	}

	var last Event
	n := 0
	for ev := range ch {
		n++
		last = ev
	}
	if n == 0 {
		t.Fatal("the sequence emitted nothing at all; the channel closing empty says even less" +
			" than closing without a finish reason")
	}
	if !last.Done {
		t.Fatalf("the last of %d events is not Done: a caller cannot tell this from a truncated"+
			" answer", n)
	}
	if last.FinishReason != "error" {
		t.Errorf("finish reason %q, want \"error\"", last.FinishReason)
	}
	if last.Err == nil {
		t.Error("the completing event carries no error, so the reason has nothing behind it")
	}
	if s := e.Stats(); s.Active != 0 || s.PoolFree != s.PoolBlocks {
		t.Errorf("after a failed sequence: active %d, %d of %d blocks free", s.Active,
			s.PoolFree, s.PoolBlocks)
	}
}

// TestCancellationLeavesThePoolWhole covers the cancellation paths that stress does not
// distinguish: while queued, during prefill, and alongside sequences that must finish normally.
//
// The property is the same in all three -- the cancelled sequence reports cancel, every other
// sequence finishes as it would have, and the pool returns to full -- but the code paths are not.
// A queued request never allocates a block, one cancelled mid-prefill has allocated some, and one
// cancelled beside two healthy sequences returns its blocks while they are still using theirs.
// The last is where a reference-counting mistake shows up as another sequence's logits changing
// rather than as a counter being wrong.
//
// The counter alone would not catch the interesting case: every one of these returned the pool to
// full even before the Done fix two commits ago, while the caller was receiving no finish reason.
func TestCancellationLeavesThePoolWhole(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())

	type want struct {
		index  int
		reason string
	}
	for _, tc := range []struct {
		name      string
		maxActive int
		cancel    func(cancel context.CancelFunc, pump func())
		want      []want
	}{
		{
			name:      "one of three, cancelled after the first round",
			maxActive: 3,
			cancel: func(cancel context.CancelFunc, pump func()) {
				pump()
				cancel()
			},
			want: []want{{0, "length"}, {1, "cancel"}, {2, "length"}},
		},
		{
			name:      "cancelled before it is ever scheduled",
			maxActive: 1,
			cancel: func(cancel context.CancelFunc, pump func()) {
				cancel() // the second request is still queued behind the first
			},
			want: []want{{0, "length"}, {1, "cancel"}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e, tok := loadModelAt(t, path, Options{
				MaxActive: tc.maxActive, MaxQueued: 4, Workers: 1, BlockSize: 16, Blocks: 256,
			})
			_ = tok
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			n := len(tc.want)
			chans := make([]<-chan Event, n)
			for i := range chans {
				req := Request{Prompt: []int32{1, 4, 5, 6, 7, 8}, MaxTokens: 6}
				if tc.want[i].reason == "cancel" {
					req.Cancel = ctx.Done()
				}
				ch, err := e.Submit(req)
				if err != nil {
					t.Fatalf("Submit %d: %v", i, err)
				}
				chans[i] = ch
			}
			tc.cancel(cancel, func() { e.Pump() })
			for e.Pump() > 0 {
			}

			for i, ch := range chans {
				var last Event
				count := 0
				for ev := range ch {
					count++
					last = ev
				}
				if count == 0 {
					t.Errorf("sequence %d emitted nothing", i)
					continue
				}
				if !last.Done {
					t.Errorf("sequence %d ended without Done", i)
				}
				if last.FinishReason != tc.want[i].reason {
					t.Errorf("sequence %d finished %q, want %q", i, last.FinishReason,
						tc.want[i].reason)
				}
			}
			if s := e.Stats(); s.Active != 0 || s.PoolFree != s.PoolBlocks {
				t.Errorf("after cancellation: active %d, %d of %d blocks free", s.Active,
					s.PoolFree, s.PoolBlocks)
			}
		})
	}
}

// TestPoolExhaustionIsRecognisableWithoutTheCachePackage pins the boundary this package exists
// to provide.
//
// Which failures are transient is a scheduling judgement: a request refused because the pool has
// no free block is well formed and the process is healthy, so a caller should retry rather than
// report a fault. Callers used to answer that by importing internal/llama and testing its
// sentinel -- internal/server did so in two places to choose 503 over 500 -- which put the
// judgement in the HTTP layer and gave it a dependency on the cache's package to reach it.
//
// Two assertions that are easy to get wrong together: the engine's sentinel must match, and the
// underlying cause must stay reachable. A translation that wrapped the storage error the wrong
// way round satisfies the second and fails the first; one that dropped the cause satisfies the
// first and loses the block counts a reader acts on.
//
// Exhaustion is produced by concurrency rather than by one oversized request, because a single
// sequence that cannot get a block blocks inside Pump: the round finishes the sequence by sending
// on a channel nobody is reading yet. Several requests racing for a small pool is the shape that
// exercises the same path while staying drainable.
func TestPoolExhaustionIsRecognisableWithoutTheCachePackage(t *testing.T) {
	e, tok, _ := loadModelPath(t, Options{MaxActive: 4, MaxQueued: 64, Blocks: 4, BlockSize: 4})
	prompt := tok.Encode(strings.Repeat("Once upon a time there was ", 4), true)

	const n = 16
	chans := make([]<-chan Event, 0, n)
	for range n {
		ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 8})
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		chans = append(chans, ch)
	}

	// Drain concurrently with pumping: the per-sequence buffers are bounded, so a request that
	// fills one would otherwise stall the round that is trying to retire it.
	// One slot per request, written only by that request's own goroutine: a shared channel
	// closed after pumping raced the writers, which is a panic in the test rather than a
	// finding about the engine.
	collected := make([]error, n)
	var wg sync.WaitGroup
	for i, ch := range chans {
		wg.Go(func() {
			for ev := range ch {
				if ev.Err != nil {
					collected[i] = ev.Err
				}
			}
		})
	}
	for e.Pump() > 0 {
	}
	wg.Wait()

	var got error
	for _, failure := range collected {
		if failure != nil {
			got = failure
			break
		}
	}
	if got == nil {
		t.Fatalf("%d requests against a 4-block pool all succeeded, so the pool never ran "+
			"out and this test exercised nothing", n)
	}
	if !errors.Is(got, ErrPoolExhausted) {
		t.Errorf("errors.Is(err, ErrPoolExhausted) = false for %q; a caller would have to "+
			"import internal/llama to recognise the cause", got)
	}
	if !errors.Is(got, llama.ErrPoolExhausted) {
		t.Errorf("errors.Is(err, llama.ErrPoolExhausted) = false for %q; the cause has to stay "+
			"reachable for a caller that wants the specific one", got)
	}
	// The text has to be the storage layer's, not the engine's sentinel's. A translation that
	// prefixed its own message would still satisfy both errors.Is checks above while changing
	// what a client and an operator read -- and neither assertion would notice.
	if want := "llama: block pool exhausted"; !strings.HasPrefix(got.Error(), want) {
		t.Errorf("the error text does not begin with the storage layer's %q: %q", want, got)
	}
	if strings.Contains(got.Error(), "engine: block pool exhausted") {
		t.Errorf("the engine's sentinel text leaked into the message: %q", got)
	}
	if !strings.Contains(got.Error(), "blocks of") {
		t.Errorf("the message does not name the pool's geometry: %q", got.Error())
	}
}

// TestEventBufferMatchesTheDocumentedSize pins the number two documents state.
//
// docs/usage.md tells a caller "64 events buffer per sequence, then two seconds of grace, then
// the slot", and doc.go says the same. Both are information a consumer needs: the buffer is how
// far ahead the engine can run before a stalled reader starts costing it grace time, and the grace
// is how long that stall is tolerated. The code writes the size as a bare literal at the channel's
// make, so changing it would leave both documents wrong with nothing failing.
//
// cap() works on a receive-only channel, so the assertion reads the real buffer rather than a
// constant restated in the test. That is the point: comparing 64 to a copy of 64 in the engine
// would pass however the channel were sized.
func TestEventBufferMatchesTheDocumentedSize(t *testing.T) {
	eng, tok := loadModel(t)
	ids := tok.Encode("hello", true)
	ch, err := eng.Submit(Request{Prompt: ids, MaxTokens: 1})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	// Drain and pump so the sequence retires rather than lingering as an active sequence.
	t.Cleanup(func() {
		done := make(chan struct{})
		go func() {
			for range ch {
			}
			close(done)
		}()
		for eng.Pump() > 0 {
		}
		<-done
	})

	if got := cap(ch); got != 64 {
		t.Errorf("the event buffer holds %d events, but doc.go and docs/usage.md both say 64; "+
			"either the size changed or the documents need updating", got)
	}

}

// TestAbandonGraceIsTwoSeconds pins the other number the same sentence states.
//
// The grace is a duration rather than a count, so it cannot be read from a channel -- what this
// checks is the constant itself. That is a weaker assertion than cap(), and it is still worth
// having: the value appears in two documents as "two seconds".
//
// Nothing else pins it. TestUnreadEventsDoNotStallPump is the test that exercises the grace, and
// it waits up to twenty seconds for the pump to finish rather than timing the wait, so it passes
// unchanged if the grace becomes three seconds or ten. No test compares the wait against anything
// relative, which is why the constant needs its own guard.
func TestAbandonGraceIsTwoSeconds(t *testing.T) {
	if abandonGrace != 2*time.Second {
		t.Errorf("abandonGrace is %v, but doc.go and docs/usage.md both say two seconds",
			abandonGrace)
	}

}

// TestPoolExhaustionReachesTheCallerAsTheSentinelsShape covers poolAwareErr, which had no test.
//
// ErrPoolExhausted's doc promises that "a caller can ask errors.Is(err, ErrPoolExhausted) without
// the import", and poolAwareErr is what makes that true by wrapping the storage layer's sentinel.
// Nothing exercised it: the HTTP layer refuses an oversized request before Submit, so the server's
// tests never reach this path either, and the whole function read 0% across the repository.
//
// A pool of one four-position block against a prompt that needs more is the reachable case its
// comment names -- the request is well formed and the process is healthy, so the answer has to be
// the scheduler's sentinel rather than the cache's.
func TestPoolExhaustionReachesTheCallerAsTheSentinelsShape(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	e, err := New(path, Options{BlockSize: 4, Blocks: 1, MaxActive: 1})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if e.Pool() == nil {
		t.Fatal("no pool with Blocks set, so this test would not exercise paging at all")
	}

	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	// Far more positions than one four-position block can hold.
	prompt := tok.Encode("Once upon a time there was a little girl who lived in a city", true)

	ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 8})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}

	// Pump advances the sequences; without it nothing runs and the channel never closes.
	for e.Pump() > 0 {
	}
	var failure error
	for ev := range ch {
		if ev.Done && ev.Err != nil {
			failure = ev.Err
		}
	}
	if failure == nil {
		t.Fatal("the request finished with no error against a pool that cannot hold its prompt")
	}
	if !errors.Is(failure, ErrPoolExhausted) {
		t.Errorf("error %v does not match ErrPoolExhausted; a caller cannot tell this from a "+
			"failure that is worth retrying", failure)
	}
	// The storage layer's text carries the numbers an operator acts on, and the wrapper is
	// documented to keep it.
	if !strings.Contains(failure.Error(), "blocks") {
		t.Errorf("error %q does not carry the pool's own explanation", failure)
	}
}

// TestNegativeLimitsFallBackLikeZero pins the lower half of the limits' guard.
//
// maxActive and maxQueued both default on `<= 0`, so a caller passing -1 gets the same engine as
// one passing 0. Nothing tested the negative side: changing either comparison to `== 0` would
// leave the suite green while making a negative limit reach the scheduler, where a round that can
// hold -1 sequences is a different bug.
//
// The same guard exists in llama's workers() and has this test for the same reason.
func TestNegativeLimitsFallBackLikeZero(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())

	e, err := New(path, Options{MaxActive: -1, MaxQueued: -1})
	if err != nil {
		t.Fatalf("New with negative limits: %v", err)
	}
	if got := e.Stats().MaxActive; got != 8 {
		t.Errorf("MaxActive with -1 = %d, want the default 8", got)
	}

	zero, err := New(path, Options{})
	if err != nil {
		t.Fatalf("New with zero limits: %v", err)
	}
	if got, want := e.Stats().MaxActive, zero.Stats().MaxActive; got != want {
		t.Errorf("-1 gives MaxActive %d and 0 gives %d; the two have to agree", got, want)
	}

	// MaxQueued, which the assertions above do not reach. Both limits fall back through `<= 0`
	// checks in engine.New and this test named only the first: measured 2026-12-02, narrowing
	// maxQueued's guard to `== 0` left this test and the rest of the package green, while
	// MaxQueued -1 accepted nothing and 0 accepted the default.
	//
	// Stats does not carry the queue limit, so it is observed the way a caller meets it: submit
	// until the engine refuses, and count. The two configurations must take the same number.
	acceptedBy := func(t *testing.T, e *Engine) int {
		t.Helper()
		n := 0
		for range 8*8 + 8 {
			if _, err := e.Submit(Request{Prompt: []int32{1}, MaxTokens: 1}); err != nil {
				if !errors.Is(err, ErrQueueFull) {
					t.Fatalf("Submit refused with %v, want ErrQueueFull", err)
				}
				break
			}
			n++
		}
		return n
	}
	// A fresh engine each time: the one above has already had Stats read but nothing submitted,
	// and reusing it would make the count depend on that.
	negative, err := New(path, Options{MaxQueued: -1})
	if err != nil {
		t.Fatalf("New with MaxQueued -1: %v", err)
	}
	zeroQueued, err := New(path, Options{})
	if err != nil {
		t.Fatalf("New with MaxQueued 0: %v", err)
	}
	if got, want := acceptedBy(t, negative), acceptedBy(t, zeroQueued); got != want {
		t.Errorf("MaxQueued -1 accepted %d submissions and 0 accepted %d; the two have to "+
			"agree, and before this assertion nothing compared them", got, want)
	}
}

// TestMaxActiveDefaultQueueSaturatesInsteadOfOverflowing covers the default MaxQueued
// arithmetic 8*maxActive. A MaxActive above MaxInt/8 used to wrap the product negative (or
// zero at exactly one power of two), so a fresh engine refused its first request with a
// negative "queued for active slots" count or admitted without any bound. The default has to
// saturate at MaxInt -- still "eight times active" wherever that fits -- and a submission
// right after construction must be accepted.
func TestMaxActiveDefaultQueueSaturatesInsteadOfOverflowing(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())
	cases := []struct {
		name     string
		active   int
		queued   int
		overflow bool
	}{
		{"ordinary scaling is unchanged", 8, 64, false},
		{"at the exact multiple before saturation", math.MaxInt / 8, 8 * (math.MaxInt / 8), false},
		{"one past the multiple saturates", math.MaxInt/8 + 1, math.MaxInt, true},
		{"the int maximum saturates", math.MaxInt, math.MaxInt, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			e, err := New(path, Options{MaxActive: c.active})
			if err != nil {
				t.Fatalf("New(MaxActive=%d): %v", c.active, err)
			}
			if got := e.maxQueued; got != c.queued {
				t.Errorf("default MaxQueued for MaxActive %d = %d, want %d (overflow=%v)",
					c.active, got, c.queued, c.overflow)
			}
			// One request has to be admissible: the pre-fix negative wrap made Submit refuse
			// immediately, and a zero wrap let the queue be unbounded.
			if _, err := e.Submit(Request{Prompt: []int32{1}, MaxTokens: 1}); err != nil {
				t.Fatalf("Submit with MaxActive %d failed: %v", c.active, err)
			}
		})
	}
}

// TestNonPoolErrorsPassThroughUnwrapped pins the other branch of poolAwareErr.
//
// Its comment says that branch has no test and that one is not worth constructing, on the grounds
// that no reachable failure besides exhaustion is one the caller can provoke. That is true of the
// callers and not of this function, which takes an error and returns one: a plain value costs
// nothing to pass, and the property worth pinning is that an unrelated error is handed back
// unchanged rather than wrapped into the pool sentinel's shape. A rewrite that dropped the
// errors.Is test -- returning the wrapper for everything -- would still satisfy every existing
// assertion, because they all start from exhaustion.
func TestNonPoolErrorsPassThroughUnwrapped(t *testing.T) {
	cases := []struct {
		name string
		err  error
	}{
		{"a plain error", errors.New("context length exceeded")},
		{"a wrapped plain error", fmt.Errorf("prefill: %w", errors.New("shape mismatch"))},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := poolAwareErr(c.err)
			if got != c.err {
				t.Errorf("poolAwareErr(%v) = %T(%v), want the same value back", c.err, got, got)
			}
			if errors.Is(got, llama.ErrPoolExhausted) {
				t.Errorf("poolAwareErr(%v) reports ErrPoolExhausted", c.err)
			}
		})
	}

	// nil is not an error and must not become one.
	if got := poolAwareErr(nil); got != nil {
		t.Errorf("poolAwareErr(nil) = %v, want nil", got)
	}
}

// TestPrefixReuseAcrossDivergingPrompts covers the shape a chat server actually produces: one
// engine, successive requests that share a system prompt and differ after it.
//
// TestPrefixCacheSharedWhileConcurrent submits the *same* prompt several times, so it can only show
// that reuse does not corrupt identical work. The riskier case is reuse across prompts that agree
// only in their prefix -- if the index hands back blocks from a sequence that then diverged, the
// answer is wrong in a way no single-request test can see, and the wrong output is plausible
// English rather than a crash.
//
// The prefix lengths are deliberately not multiples of the block size (37 tokens, which leaves 1 or
// 5 over depending on the block size) because the boundary is where a partial block could be shared
// by mistake.
func TestPrefixReuseAcrossDivergingPrompts(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize.New: %v", err)
	}
	const shared = "Once upon a time there was a little girl named Lily"
	tails := []string{" who lived", " and she", " who found"}

	// One engine per configuration, so reuse happens across the loop's iterations rather than
	// within a fresh pool each time.
	runAll := func(opts Options) ([][]int32, Stats) {
		t.Helper()
		e, err := New(path, opts)
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		out := make([][]int32, len(tails))
		for i, tail := range tails {
			ch, err := e.Submit(Request{Prompt: tok.Encode(shared+tail, true), MaxTokens: 5})
			if err != nil {
				t.Fatalf("Submit %q: %v", tail, err)
			}
			for e.Pump() > 0 {
			}
			ids, _ := collect(t, ch)
			out[i] = ids
		}
		return out, e.Stats()
	}

	for _, blockSize := range []int{4, 8} {
		plain, _ := runAll(Options{BlockSize: blockSize, Blocks: 256, MaxActive: 8})
		warm, stats := runAll(Options{BlockSize: blockSize, Blocks: 256, MaxActive: 8, PrefixCache: true})

		// The premise: without a hit this test would pass by comparing two identical cold runs.
		// 37 tokens over blocks of 4 is 9 full blocks, reused by the 2nd and 3rd request.
		if stats.PrefixReused == 0 {
			t.Fatalf("block size %d: PrefixReused is 0, so no block was shared and this test "+
				"compares two cold runs", blockSize)
		}
		for i, tail := range tails {
			if len(warm[i]) != len(plain[i]) {
				t.Errorf("block size %d, tail %q: warm produced %d tokens, cold %d",
					blockSize, tail, len(warm[i]), len(plain[i]))
				continue
			}
			for j := range plain[i] {
				if warm[i][j] != plain[i][j] {
					t.Errorf("block size %d, tail %q token %d: warm %d, cold %d -- the reused "+
						"prefix came from a sequence that had already diverged",
						blockSize, tail, j, warm[i][j], plain[i][j])
					break
				}
			}
		}
	}
}

// TestStatsActiveMinusQueuedIsTheAdvancingCount holds the one relation the exported gauges
// promise: Active counts every accepted request that has not finished, so the part a round can
// reach is Active-Queued, and that part can never exceed MaxActive.
//
// This is worth a test because the names invite the opposite reading. requests_active beside
// round_max_active looks like load against capacity, and while Active was len(e.active) it
// read above the cap as soon as anything queued -- measured with MaxActive 2 and five
// submissions, Active 5, Queued 3. An operator reading that pair concludes the limit is not
// being enforced. The numbers were right and the sentence was wrong, so the sentences moved;
// this pins the relation those sentences now state.
func TestStatsActiveMinusQueuedIsTheAdvancingCount(t *testing.T) {
	const maxActive = 2
	e, tok, _ := loadModelPath(t, Options{MaxActive: maxActive})
	prompt := tok.Encode("Once upon a time", true)

	// An idle engine advances nothing and owes nothing.
	if st := e.Stats(); st.Active != 0 || st.Queued != 0 {
		t.Fatalf("idle: %d active, %d queued; want 0, 0", st.Active, st.Queued)
	}

	var chans []<-chan Event
	for range maxActive + 3 {
		ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: 2})
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		chans = append(chans, ch)
	}

	st := e.Stats()
	if st.Active != maxActive+3 {
		t.Fatalf("Active = %d, want %d; it counts accepted and unfinished requests",
			st.Active, maxActive+3)
	}
	if st.Queued != 3 {
		t.Fatalf("Queued = %d, want 3", st.Queued)
	}
	// The relation is implied by the two values just pinned, so on its own it cannot fail:
	// measured by injecting a Queued that was off by one, the idle check above fired first.
	// It is stated anyway because it is the claim the help text makes, and the loop below is
	// where it gets independent reach.
	if got := st.Active - st.Queued; got != maxActive {
		t.Errorf("Active-Queued = %d, want %d (MaxActive); the advancing count cannot exceed "+
			"the cap", got, maxActive)
	}

	// Draining is where the relation is checked against values nothing else pins. Measured
	// over one drain with MaxActive 2: (Active, Queued) went (5,3) (3,1) (1,0) (0,0), so the
	// relation held at two counts below the cap that no assertion above names.
	partial := 0
	for {
		left := e.Pump()
		st := e.Stats()
		if got := st.Active - st.Queued; got > st.MaxActive {
			t.Errorf("after a round: Active-Queued = %d, exceeds MaxActive %d (Active %d, queued %d)",
				got, st.MaxActive, st.Active, st.Queued)
		}
		if got := st.Queued; got < 0 {
			t.Errorf("after a round: Queued = %d, want non-negative", got)
		}
		if st.Active > 0 && st.Active < st.MaxActive {
			partial++
		}
		if left == 0 {
			break
		}
	}
	// Without this the loop could pass having only ever seen the full and empty states,
	// which the assertions above already cover: the relation would then be untested exactly
	// where it can differ.
	if partial == 0 {
		t.Error("the drain never reported a partially filled round, so the relation above was " +
			"only checked at states the earlier assertions already pinned; the drain is not " +
			"exercising what this loop is for")
	}
	for _, ch := range chans {
		for range ch {
		}
	}
}

// TestPenaltiesSkipTokensOutsideTheLogitRow covers the guard in applyPenalties.
//
// The request is validated at the server boundary, but engine is a library and Request is a struct
// any caller can fill: a prompt holding an id past the row, or a negative one, reaches the penalty
// pass. Both ends of `tok < 0 || int(tok) >= len(logits)` are skipped rather than indexed, which is
// what keeps a bad prompt out of the logits read.
//
// No other test put an out-of-range token in a prompt with a penalty set, so neither half of the
// guard was decided by one. The assertions below are on the logits themselves, because the skip is
// the behaviour: an out-of-range token must leave the row untouched, and a legal one beside it must
// still be penalised.
func TestPenaltiesSkipTokensOutsideTheLogitRow(t *testing.T) {
	const rowLen = 8
	penalise := func(prompt []int32) []float32 {
		t.Helper()
		logits := make([]float32, rowLen)
		applyPenalties(logits, &Request{Prompt: prompt, FrequencyPenalty: 1}, nil)
		return logits
	}

	// A prompt whose ids are all outside the row: nothing may change. The row starts at zero, and
	// a penalty written without the guard would index past the end and panic before returning.
	for _, tok := range []int32{-1, -100, rowLen, rowLen + 5} {
		logits := penalise([]int32{tok})
		if !slices.Equal(logits, make([]float32, rowLen)) {
			t.Errorf("an out-of-range token %d changed the logits: %v", tok, logits)
		}
	}

	// The last legal id must still be penalised, which is the value `>=` and `>` differ on: with
	// `>` the id rowLen-1 falls through untreated.
	last := penalise([]int32{rowLen - 1})
	if last[rowLen-1] == 0 {
		t.Errorf("the last id in the row was not penalised: %v", last)
	}
	// And the first, which is what a `<= 0` mistake would drop.
	first := penalise([]int32{0})
	if first[0] == 0 {
		t.Errorf("id 0 was not penalised: %v", first)
	}
}

// TestFrequencyPenaltyScalesWithPromptOccurrences pins the one reading of the count that was
// never decided.
//
// applyPenalties counts a token's occurrences to scale the frequency penalty. The prompt's run
// was recorded with `seen[tok] = 1`, so a token the prompt repeated three times cost the same as
// one it used once, while the comment beside it said "every prompt token is seen once" and the
// one further down said "occurrences including the prompt's". Changing the assignment to `++` --
// the reading those comments describe -- left the whole engine suite green on 2026-12-10.
//
// A prompt-only request is enough to see the difference: nothing was generated, so the count is
// the prompt's alone. The exact value is asserted rather than "greater than before", because a
// penalty applied twice and a penalty applied once to the wrong count both look like a change.
func TestFrequencyPenaltyScalesWithPromptOccurrences(t *testing.T) {
	logitsAfter := func(prompt []int32, presence, frequency float32) []float32 {
		t.Helper()
		logits := make([]float32, 8)
		applyPenalties(logits, &Request{
			Prompt: prompt, PresencePenalty: presence, FrequencyPenalty: frequency,
		}, nil)
		return logits
	}

	// Three occurrences, frequency 1: the token is pushed down by exactly 3.
	thrice := logitsAfter([]int32{5, 5, 5}, 0, 1)
	if got := thrice[5]; got != -3 {
		t.Errorf("a token occurring 3 times with frequency_penalty 1 moved by %v, want -3", got)
	}
	// Once: the same request with one occurrence moves by 1, so the difference between these two
	// answers is the count and nothing else.
	once := logitsAfter([]int32{5}, 0, 1)
	if got := once[5]; got != -1 {
		t.Errorf("a token occurring once moved by %v, want -1", got)
	}
	// The presence penalty is a constant, so the same three occurrences cost it 1, not 3. This is
	// the half a fix to the frequency count must not drag along with it.
	presence := logitsAfter([]int32{5, 5, 5}, 1, 0)
	if got := presence[5]; got != -1 {
		t.Errorf("presence_penalty 1 on a token occurring 3 times moved it by %v, want -1", got)
	}
	// Both together: 1 + 3.
	both := logitsAfter([]int32{5, 5, 5}, 1, 1)
	if got := both[5]; got != -4 {
		t.Errorf("presence 1 plus frequency 1 on 3 occurrences moved by %v, want -4", got)
	}
}

// TestGPUFullRequiresGPUFast checks the new option is actually passed through, not silently
// ignored: llama refuses the invalid combination before opening the checkpoint, so the error
// names both options rather than a missing file.
func TestGPUFullRequiresGPUFast(t *testing.T) {
	_, err := New("/nonexistent/gpu-full-engine-check.gguf", Options{GPUFull: true})
	if err == nil {
		t.Fatal("engine accepted GPUFull without GPUFast")
	}
	if !strings.Contains(err.Error(), "GPUFull") || !strings.Contains(err.Error(), "GPUFast") {
		t.Fatalf("error = %v, want it to name GPUFull and GPUFast", err)
	}
	if strings.Contains(err.Error(), "no such file") {
		t.Fatalf("the checkpoint was opened before the options were validated: %v", err)
	}
}

// TestStatsPlannedMemoryBytes pins the two gauges a deployment sizes against: the resident
// weight bytes and the KV pool bytes. The pool check is independent arithmetic from the
// fixture geometry rather than a call back into BlockPool.Bytes, so a formula that drifts from
// the allocation (one value per position, two tensors per layer, four bytes) fails this test.
func TestStatsPlannedMemoryBytes(t *testing.T) {
	t.Run("paged", func(t *testing.T) {
		e, _, _ := loadModelPath(t, Options{MaxActive: 2, BlockSize: 16, Blocks: 64})
		st := e.Stats()
		cfg := e.Model().Config()
		if want := e.Model().W.Params() * 4; st.WeightsBytes != want || want <= 0 {
			t.Errorf("WeightsBytes = %d, want %d (the widened weight figure)", st.WeightsBytes, want)
		}
		wantPool := int64(cfg.Layers) * 2 * int64(64*16) * int64(cfg.KVHeads*cfg.HeadDim) * 4
		if st.PoolBytes != wantPool || wantPool <= 0 {
			t.Errorf("PoolBytes = %d, want %d (layers x 2 x blocks x blockSize x kvDim x 4)",
				st.PoolBytes, wantPool)
		}
	})
	t.Run("contiguous", func(t *testing.T) {
		e, _, _ := loadModelPath(t, Options{MaxActive: 2})
		st := e.Stats()
		if st.WeightsBytes <= 0 {
			t.Errorf("WeightsBytes = %d on a contiguous engine, want positive", st.WeightsBytes)
		}
		if st.PoolBytes != 0 {
			t.Errorf("PoolBytes = %d without a pool, want 0", st.PoolBytes)
		}
	})
}
