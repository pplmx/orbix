package engine

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/pplmx/orbix/internal/gguftest"
	"github.com/pplmx/orbix/internal/llama"
)

// TestCancelledEmbedLeavesTheQueue pins what a client hanging up while its embedding job is still
// queued does to the job: it leaves, so the pump never runs it.
//
// withdrawEmbed is the only code that removes an entry from the embed queue other than the pump
// draining it wholesale, and it had no test. A job left behind is not a reply to nobody -- the
// result channel is buffered, so the send would not block -- it is a forward pass the engine runs
// on behalf of a caller that will never read the answer, holding the model's single set of scratch
// buffers while a live request waits behind it.
//
// The pump is deliberately not started: that is what keeps the job queued rather than in flight,
// and the in-flight case is the other arm of Embed's select, which returns the pump's own answer.
func TestCancelledEmbedLeavesTheQueue(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())
	e, tok := loadModelAt(t, path, Options{Blocks: 8, BlockSize: 16, MaxActive: 2})

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		_, err := e.Embed(ctx, [][]int32{tok.Encode("hello", true)})
		done <- err
	}()

	// Wait for the job to be admitted. queuedEmbeds takes the same mutex Embed takes to append, so
	// observing 1 here means the append has happened and the goroutine is already in its select.
	waitFor(t, func() bool { return e.queuedEmbeds() == 1 })

	cancel()
	// Bounded rather than a plain receive: with the withdrawal broken, Embed falls through to
	// waiting on the result channel, and no pump is running to answer it. A bare receive would
	// turn that into a 100-second test timeout whose output names a goroutine dump instead of the
	// defect, which is how this same assertion first failed.
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Embed returned %v after cancellation, want context.Canceled", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Embed did not return after its context was cancelled: the job was left in the " +
			"queue, so the call fell through to waiting for a pump that was never started")
	}
	if got := e.queuedEmbeds(); got != 0 {
		t.Errorf("the embed queue holds %d jobs after a cancelled call, want 0: the withdrawal "+
			"missed it, so the pump will run a forward pass for a caller that is gone", got)
	}
}

// TestEmbedRunsAnUncancelledJob is the control for the test above.
//
// Without it, a withdrawEmbed that removed every entry unconditionally -- or an Embed that
// returned before queueing at all -- would satisfy the cancellation test while breaking the
// feature. Here the same shape with a live context must actually reach the model.
func TestEmbedRunsAnUncancelledJob(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())
	e, tok := loadModelAt(t, path, Options{Blocks: 8, BlockSize: 16, MaxActive: 2})

	vectors := make([][]float32, 0)
	done := make(chan error, 1)
	go func() {
		v, err := e.Embed(context.Background(), [][]int32{tok.Encode("hello", true)})
		vectors = v
		done <- err
	}()

	waitFor(t, func() bool { return e.queuedEmbeds() == 1 })
	// Pump's return value counts active *generation* sequences, so an embed-only round reports 0
	// however much it did. The job having run is therefore read from the queue and the reply, not
	// from that number.
	e.Pump()
	if err := <-done; err != nil {
		t.Fatalf("Embed: %v", err)
	}
	if len(vectors) != 1 || len(vectors[0]) == 0 {
		t.Fatalf("Embed returned %d vectors, want 1 non-empty", len(vectors))
	}
}

// waitFor blocks until cond holds, bounded so a broken condition fails rather than hangs.
//
// It sleeps between polls instead of spinning. The condition is "the Embed goroutine got as far as
// appending its job", and that goroutine needs the same engine mutex this loop takes, so a tight
// spin starves the very thing being waited for -- measured: an unpaused loop reported "condition
// never held" while the injected code under it was behaviourally unchanged.
func waitFor(t *testing.T, cond func() bool) {
	t.Helper()
	for range 2000 {
		if cond() {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatal("condition never held")
}

// TestWithdrawEmbedRemovesOnlyItsOwnJob pins the identity rule withdrawEmbed's comment describes.
//
// The entries are matched on the result channel, not on the sequences slice: two jobs may share a
// backing array (a caller that reuses one), and matching on it would remove whichever came first.
// A withdrawal that removed the wrong entry would answer the wrong caller and leave a job behind,
// and neither shows up in a reply -- one caller gets another's vector, the other waits forever.
//
// Called directly rather than through Embed, because the arm it covers is the one where the job is
// no longer queued, and reaching that from outside needs the pump to be mid-pass at the moment the
// context is cancelled -- a window this test cannot occupy deterministically.
func TestWithdrawEmbedRemovesOnlyItsOwnJob(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())
	e, tok := loadModelAt(t, path, Options{Blocks: 8, BlockSize: 16, MaxActive: 4})

	shared := [][]int32{tok.Encode("hello", true)}
	first := embedRequest{sequences: shared, result: make(chan embedResult, 1)}
	second := embedRequest{sequences: shared, result: make(chan embedResult, 1)}
	e.mu.Lock()
	e.embeds = append(e.embeds, first, second)
	e.mu.Unlock()

	if !e.withdrawEmbed(second) {
		t.Fatal("withdrawEmbed reported a queued job as absent")
	}
	if got := e.queuedEmbeds(); got != 1 {
		t.Fatalf("queue holds %d jobs after withdrawing one of two, want 1", got)
	}
	// The survivor has to be the first one: the two share a sequences slice, so only the result
	// channel distinguishes them.
	e.mu.Lock()
	survivor := e.embeds[0]
	e.mu.Unlock()
	if survivor.result != first.result {
		t.Error("withdrawEmbed removed the wrong job: both share a sequences slice, and the one " +
			"left is not the one it was not asked about")
	}

	// And a job that is not queued reports false rather than removing whatever is there.
	if e.withdrawEmbed(second) {
		t.Error("withdrawEmbed reported an absent job as removed")
	}
	if got := e.queuedEmbeds(); got != 1 {
		t.Errorf("queue holds %d jobs after withdrawing an absent one, want 1", got)
	}
}

// TestEmbedRefusesWhenItsQueueIsFull covers the bound that decides how many embedding jobs may
// wait at once.
//
// The limit is MaxActive, the same one a generation request meets, and it is checked before the
// job is appended. No other test told `>=` from `>` there: filling the queue needs a pump that is
// not running and a sequence of calls that the existing tests never make.
//
// The queue is filled by calling Embed on a goroutine rather than by writing the field, so the
// test exercises the same path a caller does.
func TestEmbedRefusesWhenItsQueueIsFull(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 32}.Write(t, t.TempDir())
	e, tok := loadModelAt(t, path, Options{MaxActive: 1})
	ids := tok.Encode("hi", true)

	// No pump runs during this test, so the first job stays queued and holds the only slot.
	started := make(chan struct{})
	go func() {
		close(started)
		_, _ = e.Embed(context.Background(), [][]int32{ids})
	}()
	<-started
	waitFor(t, func() bool { return e.queuedEmbeds() == 1 })

	// With the slot taken the next call is refused rather than queued, which is what keeps an
	// unbounded number of callers from each holding a cache.
	//
	// Called on a goroutine with a deadline rather than inline: a bound that is wrong admits the
	// call instead of refusing it, and an admitted call then waits for a pump this test never
	// starts. Inline, that is a hang rather than a failure -- measured, the first version of this
	// test sat until the harness killed it and reported nothing about the bound.
	refused := make(chan error, 1)
	go func() {
		_, err := e.Embed(context.Background(), [][]int32{ids})
		refused <- err
	}()
	select {
	case err := <-refused:
		if !errors.Is(err, ErrQueueFull) {
			t.Fatalf("second Embed returned %v, want ErrQueueFull: the queue holds MaxActive jobs "+
				"already (%d of %d), so accepting another would make the bound mean nothing",
				err, e.queuedEmbeds(), e.MaxActive())
		}
	case <-time.After(5 * time.Second):
		t.Fatalf("second Embed neither returned nor was refused within 5s: it was admitted past "+
			"a full queue (MaxActive %d, queued %d) and is now waiting for a pump that never runs",
			e.MaxActive(), e.queuedEmbeds())
	}
	if got := e.queuedEmbeds(); got != 1 {
		t.Errorf("queue holds %d jobs after a refusal, want 1: a refused call must not be enqueued", got)
	}

	// The first Embed is still blocked on its result, which only a pump can deliver. Draining
	// the queue lets it return instead of leaving a goroutine parked on a channel forever --
	// `goroutineleak` counted that one, and a package-level leak assertion cannot tell it from
	// a real one.
	for e.Pump() > 0 {
	}
}

// TestEmbedAcceptsASequenceThatFillsTheContext covers the inclusive end of the length check.
//
// A sequence of exactly ContextLen tokens is a legitimate embedding request -- the window is full,
// not overflowed -- and the check is `len(seq) > cfg.ContextLen`. As `>=` it refuses that request
// with a message claiming the context is shorter than the sequence it just accepted the length of.
// Measured 2026-12-10: eight tokens against an eight-position window were queued before the flip
// and answered "engine: embed sequence 0 is 8 tokens, context is 8" after it.
//
// The one over the boundary is asserted too, so the check is not satisfied by removing it.
func TestEmbedAcceptsASequenceThatFillsTheContext(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 8}.Write(t, t.TempDir())
	e, _ := loadModelAt(t, path, Options{MaxActive: 1})
	n := e.Model().Config().ContextLen

	full := make([]int32, n)
	for i := range full {
		full[i] = 1
	}
	done := make(chan error, 1)
	go func() {
		_, err := e.Embed(context.Background(), [][]int32{full})
		done <- err
	}()
	// It has to reach the queue rather than being refused, and the pump is what answers it.
	// A refusal would return from Embed before the job was ever queued, so the wait is the
	// discrimination: falling through to Pump means the length check let it through.
	waitFor(t, func() bool { return e.queuedEmbeds() == 1 })
	e.Pump()
	if err := <-done; err != nil {
		t.Fatalf("a sequence of exactly %d tokens was refused: %v", n, err)
	}

	// One more is over the window, and the error has to name both numbers so a caller can see
	// which one to shorten.
	over := append(append([]int32{}, full...), 1)
	if _, err := e.Embed(context.Background(), [][]int32{over}); err == nil {
		t.Fatalf("a sequence of %d tokens was accepted against a %d-token context", len(over), n)
	} else if !strings.Contains(err.Error(), "context is") {
		t.Errorf("error %q does not say the context is what was exceeded", err)
	}
}

// TestEmbedPoolExhaustionMatchesTheSentinel pins the translation runEmbeds performs.
//
// A paged cache takes blocks lazily as prefill writes positions, so an embedding batch can run
// out of pool exactly as a generated sequence can. Before runEmbeds applied poolAwareErr, the
// storage layer's error reached the server untranslated and was answered as a 500 -- telling a
// client the server had broken when the fix was capacity. The contract is the same one prefill
// and decode keep: a caller can recognise a transient failure with errors.Is(err, ErrPoolExhausted)
// without importing internal/llama.
func TestEmbedPoolExhaustionMatchesTheSentinel(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())
	e, _ := loadModelAt(t, path, Options{MaxActive: 2, Blocks: 1, BlockSize: 8})
	seq := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9}

	done := make(chan error, 1)
	go func() {
		_, err := e.Embed(context.Background(), [][]int32{seq})
		done <- err
	}()
	waitFor(t, func() bool { return e.queuedEmbeds() == 1 })
	e.Pump()
	err := <-done
	if err == nil {
		t.Fatal("Embed succeeded although one block of 8 positions cannot hold 9 tokens")
	}
	if !errors.Is(err, ErrPoolExhausted) {
		t.Errorf("errors.Is(err, ErrPoolExhausted) = false for %v; an exhausted pool must "+
			"match the scheduler's sentinel so callers can tell capacity from a fault", err)
	}
	if !strings.Contains(err.Error(), "block pool exhausted") {
		t.Errorf("error %q does not keep the pool's own sentence with its geometry", err)
	}
}

// TestReleaseAllToleratesANilCache covers the nil guard in the shared cleanup helper.
//
// The engine fills a caches slice as it builds it, and a failure part way through leaves the
// entries after it nil before releaseAll sees them -- so the helper has to skip them and still
// reset the ones it has. As `c == nil` it calls Reset on the nil entry (panic) and skips the real
// ones (leaking their blocks), and no test reached either half: the ordinary paths always build
// the whole slice.
func TestReleaseAllToleratesANilCache(t *testing.T) {
	path := gguftest.Model{ContextLen: 64}.Write(t, t.TempDir())
	eng, err := New(path, Options{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfg := eng.Model().Config()
	cache, err := llama.NewKVCache(cfg, cfg.ContextLen)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}
	ids := []int32{int32(cfg.BOSID), 1, 2}
	if _, err := eng.Model().Prefill(cache, ids, 0); err != nil {
		t.Fatalf("Prefill: %v", err)
	}
	if cache.Len() == 0 {
		t.Fatal("the cache holds nothing to reset; this test would assert nothing")
	}

	releaseAll([]llama.Cache{nil, cache})

	if got := cache.Len(); got != 0 {
		t.Errorf("the non-nil cache still holds %d positions; releaseAll skipped it", got)
	}
}

// TestEmbedRefusesABatchWiderThanMaxActive covers the per-call bound.
//
// Each sequence in a batch holds its own KV cache, built before the pump runs, so an unbounded
// input list let one Embed reserve an arena per input -- with the contiguous layout, memory grew
// with the number of inputs and not with MaxActive at all. The bound is MaxActive, the same
// round's worth of work a generation round advances, and the refusal names both numbers so a
// caller knows to split the batch. A batch of exactly MaxActive is still served, which is the
// control that pins the comparison as > rather than >=.
func TestEmbedRefusesABatchWiderThanMaxActive(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())
	e, tok := loadModelAt(t, path, Options{MaxActive: 2})
	ids := tok.Encode("hi", true)

	// Bounded rather than inline: a regression that admits the batch leaves the call waiting for
	// a pump this test never starts, which is a hang instead of a failure.
	over := [][]int32{ids, ids, ids}
	refused := make(chan error, 1)
	go func() {
		_, err := e.Embed(context.Background(), over)
		refused <- err
	}()
	select {
	case err := <-refused:
		if err == nil {
			t.Fatal("Embed accepted 3 sequences with MaxActive 2")
		}
		if errors.Is(err, ErrQueueFull) {
			t.Errorf("the batch refusal reports ErrQueueFull (%v); a too-wide batch is not a full queue", err)
		}
		for _, want := range []string{"3 sequences", "MaxActive 2", "split"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not name %q", err, want)
			}
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Embed neither refused the too-wide batch nor returned within 5s: it was " +
			"admitted and is now waiting for a pump that never runs")
	}
	if got := e.queuedEmbeds(); got != 0 {
		t.Errorf("queue holds %d jobs after a refused batch, want 0", got)
	}

	// Exactly MaxActive is the inclusive side and must reach the model.
	done := make(chan error, 1)
	var vectors [][]float32
	go func() {
		v, err := e.Embed(context.Background(), [][]int32{ids, ids})
		vectors = v
		done <- err
	}()
	waitFor(t, func() bool { return e.queuedEmbeds() == 1 })
	e.Pump()
	if err := <-done; err != nil {
		t.Fatalf("Embed refused a batch of exactly MaxActive: %v", err)
	}
	if len(vectors) != 2 {
		t.Errorf("Embed returned %d vectors for 2 sequences, want 2", len(vectors))
	}
}
