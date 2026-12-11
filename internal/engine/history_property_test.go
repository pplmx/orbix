package engine

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/pplmx/orbix/internal/otel"
)

// TestHistoryCancellationPublishesExactlyOneTerminalEvent generalises the cancellation fixes
// across every point a cancel can land.
//
// The event stream has one ending, not zero and not two: a caller that reads until the channel
// closes must see exactly one terminal event, no token after it, and a Generated total that
// counts the token events it actually received. Cancellation used to be able to leave a
// sequence without a terminal event, and a failed sequence used to finish without Done -- both
// are the same defect from the reader's side, a stream that cannot tell success from a cut.
//
// Regression: 9d8f454 a failed sequence still reports Done, so every ending is observable.
// Regression: c2468be count a token only once the caller has it, which is what makes the
// terminal total agree with the delivered events.
// Regression: 4307554 check the window before the token leaves, and 59f6df3 mark a cancelled
// request as an error on its span while the event stream stays a plain Done.
//
// The cancel points include before the first round, between rounds, and after the sequence
// would already have finished (where the property is the ordinary length ending). One engine
// and one tokenizer are reused; each request has its own cancel channel and buffer.
func TestHistoryCancellationPublishesExactlyOneTerminalEvent(t *testing.T) {
	e, tok := loadModel(t)
	prompt := tok.Encode("Once upon a time", true)
	const maxTokens = 20

	for _, cancelAfter := range []int{0, 1, 2, 3, 5, -1} {
		name := fmt.Sprintf("cancel after %d rounds", cancelAfter)
		if cancelAfter < 0 {
			name = "no cancellation"
		}
		t.Run(name, func(t *testing.T) {
			var cancel chan struct{}
			if cancelAfter >= 0 {
				cancel = make(chan struct{})
			}
			ch, err := e.Submit(Request{Prompt: prompt, MaxTokens: maxTokens, Cancel: cancel})
			if err != nil {
				t.Fatalf("Submit: %v", err)
			}
			for range cancelAfter {
				if e.Pump() == 0 {
					break
				}
			}
			if cancel != nil {
				close(cancel)
			}
			// The sequence is now either finished or about to be: a closed cancel and a
			// spent budget both end it on the next round. Bounded so a cancellation that
			// never fires fails here instead of hanging the package.
			for rounds := 0; e.Active() > 0; rounds++ {
				if rounds > 500 {
					t.Fatalf("the sequence is still active after 500 rounds; cancellation did not end it")
				}
				e.Pump()
			}

			var (
				terminals int
				tokens    int
				last      Event
				afterTerm bool
			)
			for ev := range ch {
				isTerminal := ev.Done || ev.Err != nil
				if isTerminal {
					terminals++
					last = ev
					afterTerm = true
					continue
				}
				if afterTerm {
					t.Fatalf("token event after the terminal event: %+v", ev)
				}
				if ev.HasToken {
					tokens++
				}
			}
			if terminals != 1 {
				t.Fatalf("the stream had %d terminal events, want exactly one", terminals)
			}
			if last.Err != nil {
				t.Fatalf("cancellation reported an error event: %v", last.Err)
			}
			if last.Generated != tokens {
				t.Fatalf("terminal event reports Generated=%d but the caller received %d token "+
					"events", last.Generated, tokens)
			}
			if cancelAfter < 0 {
				if last.FinishReason != "length" {
					t.Fatalf("uncancelled sequence finished with %q, want length", last.FinishReason)
				}
				if tokens != maxTokens {
					t.Fatalf("uncancelled sequence delivered %d tokens, want %d", tokens, maxTokens)
				}
				return
			}
			if last.FinishReason != "cancel" {
				t.Fatalf("cancelled sequence finished with %q, want cancel", last.FinishReason)
			}
			if tokens > maxTokens {
				t.Fatalf("cancelled sequence delivered %d tokens past a %d-token budget",
					tokens, maxTokens)
			}
			if cancelAfter == 0 && tokens != 0 {
				t.Fatalf("a sequence cancelled before its first round delivered %d tokens", tokens)
			}
		})
	}
}

// TestHistoryTranscriptStaysUTF8ForEveryRole generalises the two role-encoding fixes over every
// byte a request can put in a role.
//
// A role arrives from JSON, so it is an arbitrary Go string: a multi-byte rune, a truncated
// rune, a lone continuation byte, or any raw byte at all. Capitalising the first byte rather
// than the first rune split é down the middle; writing an invalid first byte through left the
// transcript invalid. Either way the encoder turned the damage into token-per-byte garbage, and
// the request answered 200 with a prompt that did not say who was speaking.
//
// Regression: 0d006ef the neutral transcript cut a multi-byte role in half.
// Regression: 8bc75d1 keep the neutral transcript valid UTF-8 for an invalid role.
//
// The domain is all 256 single bytes plus the prefixes of representative multi-byte runes, and
// the assertion is the one the tokenizer needs: the whole transcript is valid UTF-8, and a valid
// first rune is uppercased without losing the rest of the role.
func TestHistoryTranscriptStaysUTF8ForEveryRole(t *testing.T) {
	check := func(t *testing.T, role string) {
		t.Helper()
		got := RenderChatPrompt([]Turn{{Role: role, Text: "body"}})
		if !utf8.ValidString(got) {
			t.Fatalf("RenderChatPrompt(role=%q) = %q, which is not valid UTF-8", role, got)
		}
	}

	for b := 0; b < 256; b++ {
		role := string([]byte{byte(b)})
		t.Run(fmt.Sprintf("single byte %#x", b), func(t *testing.T) { check(t, role) })
	}

	// The multi-byte runes the first-byte slice used to cut, and every proper prefix of their
	// encodings, which is what a truncation at a chunk boundary can hand over.
	for _, r := range []rune{'é', '中', '🎉'} {
		enc := []byte(string(r))
		for cut := 1; cut < len(enc); cut++ {
			role := string(enc[:cut])
			t.Run(fmt.Sprintf("prefix %#x of %q", role, r), func(t *testing.T) { check(t, role) })
		}
		// The whole rune is valid, so its capitalisation is the one rule that must still work:
		// the transcript starts with the uppercased rune followed by the rest of the role.
		role := string(r) + "tail"
		got := RenderChatPrompt([]Turn{{Role: role, Text: "body"}})
		wantPrefix := strings.ToUpper(string(r)) + "tail: body\n"
		if !strings.HasPrefix(got, wantPrefix) {
			t.Fatalf("RenderChatPrompt(role=%q) = %q, want prefix %q", role, got, wantPrefix)
		}
	}
}

// TestHistoryPenaltiesScaleWithEveryOccurrenceCount generalises 601ae8a: frequency_penalty is
// proportional to how many times a token appears, and the prompt's occurrences count.
//
// Counting the prompt's run as a single occurrence made a token repeated three times in the
// prompt cost the same as one that appeared once. The fix's test pins one and three
// occurrences; the rule is about every count, and the two penalties have to stay distinct:
// presence is a flat amount per distinct token, frequency is multiplied by the count.
//
// Regression: 601ae8a count a prompt token's occurrences for frequency_penalty.
func TestHistoryPenaltiesScaleWithEveryOccurrenceCount(t *testing.T) {
	const vocab = 8
	// A token id outside the row is skipped by the implementation, so count 0 must mean
	// "unseen" rather than "appears once outside the row".
	outOfRange := []int32{-1, vocab, 99}
	for _, presence := range []float32{0, 0.5, -1, 2} {
		for _, frequency := range []float32{0, 0.5, -1.5, 2} {
			for promptCount := 0; promptCount <= 4; promptCount++ {
				for outCount := 0; outCount <= 3; outCount++ {
					prompt := make([]int32, 0, promptCount+len(outOfRange))
					for range promptCount {
						prompt = append(prompt, 3) // the counted token
					}
					prompt = append(prompt, outOfRange...)
					out := make([]int32, outCount)
					for i := range out {
						out[i] = 3
					}
					logits := make([]float32, vocab)
					for i := range logits {
						logits[i] = float32(i) + 1
					}
					want := append([]float32(nil), logits...)
					seen := promptCount + outCount
					if seen > 0 {
						want[3] -= presence + frequency*float32(seen)
					}

					applyPenalties(logits, &Request{
						Prompt:           prompt,
						PresencePenalty:  presence,
						FrequencyPenalty: frequency,
					}, out)
					for i := range logits {
						if logits[i] != want[i] {
							t.Fatalf("presence=%v frequency=%v prompt=%d out=%d: logits[%d] = %v, "+
								"want %v (the token appears %d times)", presence, frequency,
								promptCount, outCount, i, logits[i], want[i], seen)
						}
					}
				}
			}
		}
	}
}

// TestHistoryCancelledSpanIsErrorAtEveryCancelPoint generalises 59f6df3: a cancelled request
// is a plain Done on the event stream -- the caller that would see an error is the one that
// left -- but its trace span has to be marked as an error, because a span marked ok disappears
// from a query for failed requests.
//
// The fix's test cancels before the first round, the arm where the sequence has not started.
// The mapping is checked here at three points, including after tokens were generated, because a
// future branch that marked only the not-started case would pass the single witness.
//
// Regression: 59f6df3 mark a cancelled request as an error on its span.
func TestHistoryCancelledSpanIsErrorAtEveryCancelPoint(t *testing.T) {
	ctx := context.Background()
	e, tok := loadEngine(t, Options{MaxActive: 1})

	for _, cancelAfter := range []int{0, 1, 3} {
		t.Run(fmt.Sprintf("cancel after %d rounds", cancelAfter), func(t *testing.T) {
			var mu sync.Mutex
			var bodies [][]byte
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				b, _ := io.ReadAll(r.Body)
				mu.Lock()
				bodies = append(bodies, b)
				mu.Unlock()
				_, _ = w.Write([]byte(`{}`))
			}))
			defer srv.Close()

			exp, err := otel.NewExporter(otel.ExporterOptions{
				Endpoint: srv.URL,
				Interval: time.Hour,
			})
			if err != nil {
				t.Fatalf("NewExporter: %v", err)
			}
			defer func() { _ = exp.Close() }()

			cancel := make(chan struct{})
			ch, err := e.Submit(Request{
				Prompt: tok.Encode("Once upon a time", true), MaxTokens: 20,
				Trace: exp, Cancel: cancel,
			})
			if err != nil {
				t.Fatalf("Submit: %v", err)
			}
			for range cancelAfter {
				if e.Pump() == 0 {
					break
				}
			}
			close(cancel)
			for rounds := 0; e.Active() > 0; rounds++ {
				if rounds > 500 {
					t.Fatal("the sequence is still active after 500 rounds")
				}
				e.Pump()
			}
			var sawCancel bool
			for ev := range ch {
				if ev.Err != nil {
					t.Fatalf("cancel must not surface as an event error: %v", ev.Err)
				}
				if ev.Done && ev.FinishReason == "cancel" {
					sawCancel = true
				}
			}
			if !sawCancel {
				t.Fatal("the event stream never reported finish_reason cancel")
			}
			if err := exp.Flush(ctx); err != nil {
				t.Fatalf("Flush: %v", err)
			}
			mu.Lock()
			body := string(bytes.Join(bodies, nil))
			mu.Unlock()
			if !strings.Contains(body, "cancel") {
				t.Fatalf("span does not record the cancel: %s", body)
			}
			// 1 is ok, 2 is error in OTLP's status code.
			if !strings.Contains(body, `"status":{"code":2`) {
				t.Fatalf("cancelled span is not marked error: %s", body)
			}
		})
	}
}
