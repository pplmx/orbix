package verify

import (
	"sync"
	"testing"

	"github.com/pplmx/orbix/internal/engine"
	"github.com/pplmx/orbix/internal/gguftest"
)

// TestEngineExactlyOneTerminalEventPerDrainedSequence is invariant E1.
//
// Domain: every combination of maxActive in {1,2,4}, maxTokens in {0,1,5} and request
// count in {1,3,7}. All requests are submitted before the first pump and every channel is
// drained concurrently, so no sequence is abandoned. For every sequence the check is
// complete: exactly one Done event, a reason from the closed enum, Generated equal to the
// tokens delivered, and no token event after the terminal one (the channel closes at the
// terminal event, so a post-terminal event is unrepresentable in a correct engine).
func TestEngineExactlyOneTerminalEventPerDrainedSequence(t *testing.T) {
	path := writeModel(t, gguftest.Model{NoEOS: true, ContextLen: 200})
	tok, _ := loadTokenizer(t, path)
	prompt := tok.Encode("Once upon a time", true)
	validReason := map[string]bool{}
	for _, r := range engine.FinishReasons() {
		validReason[r.String()] = true
	}

	for _, maxActive := range []int{1, 2, 4} {
		for _, budget := range []int{0, 1, 5} {
			for _, count := range []int{1, 3, 7} {
				eng, err := engine.New(path, engine.Options{
					MaxActive: maxActive, MaxQueued: 64, Workers: 1,
				})
				if err != nil {
					t.Fatalf("engine.New: %v", err)
				}
				chans := make([]<-chan engine.Event, count)
				for i := range chans {
					ch, err := eng.Submit(engine.Request{Prompt: prompt, MaxTokens: budget})
					if err != nil {
						t.Fatalf("Submit %d: %v", i, err)
					}
					chans[i] = ch
				}
				if got := eng.Stats().Active; got != count {
					t.Fatalf("active %d, want %d accepted", got, count)
				}

				var wg sync.WaitGroup
				type result struct {
					tokens, done int
					reason       string
					generated    int
					postDone     int
				}
				results := make([]result, count)
				roundTokens := map[int]int{}
				var roundMu sync.Mutex
				for i, ch := range chans {
					wg.Go(func() {
						sawDone := false
						for ev := range ch {
							if ev.HasToken {
								if sawDone {
									results[i].postDone++
								}
								results[i].tokens++
								roundMu.Lock()
								roundTokens[ev.Round]++
								roundMu.Unlock()
							}
							if ev.Done {
								if sawDone {
									results[i].postDone++
								}
								sawDone = true
								results[i].done++
								results[i].reason = ev.FinishReason
								results[i].generated = ev.Generated
							}
						}
					})
				}
				var pump sync.WaitGroup
				pump.Go(func() {
					for eng.Pump() > 0 {
					}
				})
				pump.Wait()
				wg.Wait()

				totalTokens := 0
				for i, r := range results {
					if r.done != 1 {
						t.Fatalf("maxActive %d budget %d count %d: sequence %d had %d Done events",
							maxActive, budget, count, i, r.done)
					}
					if !validReason[r.reason] {
						t.Fatalf("sequence %d finished with unknown reason %q", i, r.reason)
					}
					if r.postDone != 0 {
						t.Fatalf("sequence %d emitted after its terminal event", i)
					}
					totalTokens += r.tokens
					if r.reason != "abandoned" && r.generated != r.tokens {
						t.Fatalf("sequence %d: Generated = %d, delivered %d", i, r.generated, r.tokens)
					}
				}
				for round, n := range roundTokens {
					if n > maxActive {
						t.Fatalf("maxActive %d budget %d count %d: round %d generated %d tokens",
							maxActive, budget, count, round, n)
					}
				}
				stats := eng.Stats()
				if stats.Active != 0 {
					t.Fatalf("Active after pumping = %d", stats.Active)
				}
				if stats.RequestsSubmitted != uint64(count) || stats.RequestsFinished != uint64(count) {
					t.Fatalf("submitted %d finished %d, want %d each",
						stats.RequestsSubmitted, stats.RequestsFinished, count)
				}
				var reasons uint64
				for _, n := range stats.FinishedByReason {
					reasons += n
				}
				if reasons != stats.RequestsFinished {
					t.Fatalf("finish-reason buckets sum to %d, total is %d", reasons, stats.RequestsFinished)
				}
				if stats.TokensGenerated != uint64(totalTokens) {
					t.Fatalf("TokensGenerated = %d, delivered %d", stats.TokensGenerated, totalTokens)
				}
			}
		}
	}
}

// TestActiveCountsQueuedRequests is the counterexample to the plausible reading
// "Active never exceeds MaxActive".
//
// It does: Active is every accepted request that has not finished, queued ones included,
// and the documented bound is Active-Queued <= MaxActive. This test pins the distinction
// because a reader who took the naive invariant for granted would treat the gauge as a
// broken limit. Domain: three requests under one active slot, which is the smallest case
// that separates the two readings.
func TestActiveCountsQueuedRequests(t *testing.T) {
	path := writeModel(t, gguftest.Model{NoEOS: true, ContextLen: 200})
	tok, _ := loadTokenizer(t, path)
	prompt := tok.Encode("Once upon a time", true)
	eng, err := engine.New(path, engine.Options{MaxActive: 1, MaxQueued: 8, Workers: 1})
	if err != nil {
		t.Fatalf("engine.New: %v", err)
	}
	const requests = 3
	chans := make([]<-chan engine.Event, requests)
	for i := range chans {
		ch, err := eng.Submit(engine.Request{Prompt: prompt, MaxTokens: 1})
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		chans[i] = ch
	}
	st := eng.Stats()
	if st.Active != requests {
		t.Fatalf("Active = %d, want %d accepted", st.Active, requests)
	}
	if st.Queued != requests-1 {
		t.Fatalf("Queued = %d, want %d", st.Queued, requests-1)
	}
	if st.Active-st.Queued != st.MaxActive {
		t.Fatalf("Active-Queued = %d, want the MaxActive bound %d", st.Active-st.Queued, st.MaxActive)
	}

	var wg sync.WaitGroup
	for _, ch := range chans {
		wg.Go(func() {
			for range ch {
			}
		})
	}
	for eng.Pump() > 0 {
	}
	wg.Wait()
}
