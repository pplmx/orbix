package llama

import (
	"fmt"
	"os"
	"testing"
)

// BenchmarkDecodeShortContext measures the shape `orbix bench --concurrency 1` runs:
// one request at a time, a short prompt and a bounded number of decode steps, with
// the cache reset between requests so every token is paid for at the positions a
// short reply actually uses.
//
// BenchmarkDecode deliberately walks its cache to the window's end, so its ns/op is
// an average over positions up to ContextLen and is dominated by attention at long
// contexts. This benchmark keeps the positions at the short end, where the cost is
// the weight read per token; the two answer different questions.
func BenchmarkDecodeShortContext(b *testing.B) {
	m := loadRealB(b)
	cfg := m.Config()
	cache, err := NewKVCache(cfg, cfg.ContextLen)
	if err != nil {
		b.Fatal(err)
	}
	prompt := make([]int32, 11)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	const decodeTokens = 128

	b.ReportAllocs()
	b.ResetTimer()
	generated := 0
	for range b.N {
		if err := cache.Reset(); err != nil {
			b.Fatal(err)
		}
		if _, err := m.Prefill(cache, prompt, 0); err != nil {
			b.Fatal(err)
		}
		for step := range decodeTokens {
			if _, err := m.Forward(cache, int(prompt[0]), len(prompt)+step); err != nil {
				b.Fatal(err)
			}
		}
		generated += decodeTokens
	}
	elapsed := b.Elapsed().Seconds()
	b.ReportMetric(float64(generated)/elapsed, "tok/s")
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(generated)/1e6, "ms/token")
}

// TestDecodeShortContextMatchesSerial is the differential check for an optimisation
// that touches the decode path: with one worker and with many, the logits after a
// short prefill and a decode step must be bit-identical. It is here so the
// benchmark above has a correctness guard next to it, not in a separate file.
func TestDecodeShortContextMatchesSerial(t *testing.T) {
	path := os.Getenv("MODEL")
	if path == "" {
		t.Skip("set MODEL to a GGUF file")
	}
	serial, err := NewWithOptions(path, Options{Workers: 1})
	if err != nil {
		t.Fatalf("NewWithOptions(serial): %v", err)
	}
	parallel, err := NewWithOptions(path, Options{Workers: 8})
	if err != nil {
		t.Fatalf("NewWithOptions(parallel): %v", err)
	}
	prompt := make([]int32, 11)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	cfg := serial.Config()
	sc, err := NewKVCache(cfg, cfg.ContextLen)
	if err != nil {
		t.Fatal(err)
	}
	pc, err := NewKVCache(cfg, cfg.ContextLen)
	if err != nil {
		t.Fatal(err)
	}
	want, err := serial.Prefill(sc, prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	want = append([]float32(nil), want...)
	got, err := parallel.Prefill(pc, prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(want) != len(got) {
		t.Fatalf("logits lengths %d and %d", len(want), len(got))
	}
	for i := range want {
		if want[i] != got[i] {
			t.Fatalf("prefill logits differ at %d: serial %v, parallel %v", i, want[i], got[i])
		}
	}
	for step := range 32 {
		pos := len(prompt) + step
		want, err = serial.Forward(sc, int(prompt[0]), pos)
		if err != nil {
			t.Fatal(err)
		}
		want = append([]float32(nil), want...)
		got, err = parallel.Forward(pc, int(prompt[0]), pos)
		if err != nil {
			t.Fatal(err)
		}
		if len(want) != len(got) {
			t.Fatalf("step %d: logits lengths %d and %d", step, len(want), len(got))
		}
		for i := range want {
			if want[i] != got[i] {
				t.Fatalf("step %d: logits differ at %d: serial %v, parallel %v", step, i, want[i], got[i])
			}
		}
	}
}

// BenchmarkDecodeShortContextWorkers sweeps the kernel fan-out over the same
// short-context shape. It exists to separate two explanations for a slow decode:
// the weights have to be read (a bandwidth floor that a wider split can lower)
// and each projection's goroutine spawn and join costs a fixed amount (a price
// that a wider split raises). Which one dominates at this model's projection
// sizes is a measurement, not a reading of parts().
func BenchmarkDecodeShortContextWorkers(b *testing.B) {
	path := os.Getenv("MODEL")
	if path == "" {
		b.Skip("set MODEL to a GGUF file")
	}
	for _, workers := range []int{1, 2, 4, 8, 16, 32, 64, 128} {
		b.Run(fmt.Sprintf("workers=%d", workers), func(b *testing.B) {
			m, err := NewWithOptions(path, Options{Workers: workers})
			if err != nil {
				b.Fatalf("NewWithOptions: %v", err)
			}
			cfg := m.Config()
			cache, err := NewKVCache(cfg, cfg.ContextLen)
			if err != nil {
				b.Fatal(err)
			}
			prompt := make([]int32, 11)
			for i := range prompt {
				prompt[i] = int32(i + 1)
			}
			const decodeTokens = 128
			b.ResetTimer()
			generated := 0
			for range b.N {
				if err := cache.Reset(); err != nil {
					b.Fatal(err)
				}
				if _, err := m.Prefill(cache, prompt, 0); err != nil {
					b.Fatal(err)
				}
				for step := range decodeTokens {
					if _, err := m.Forward(cache, int(prompt[0]), len(prompt)+step); err != nil {
						b.Fatal(err)
					}
				}
				generated += decodeTokens
			}
			b.ReportMetric(float64(generated)/b.Elapsed().Seconds(), "tok/s")
		})
	}
}
