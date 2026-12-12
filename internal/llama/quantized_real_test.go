package llama

import (
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/pplmx/orbix/internal/gguf"
)

// realModelPath is the checkpoint these tests run on. MODEL is the repository's existing
// convention for a real GGUF file (see reference_real_test.go and perf_audit_test.go), and both
// tests here skip without it so `go test ./...` stays independent of a multi-gigabyte file.
func realModelPath(tb testing.TB) string {
	tb.Helper()
	path := os.Getenv("MODEL")
	if path == "" {
		tb.Skip("set MODEL to a GGUF file")
	}
	return path
}

// TestQuantizedMatchesWidenedOnRealModel is the differential check on trained weights: the
// synthetic fixtures agree on every shape but their values are one deterministic sequence, while
// a checkpoint brings the numerical range the fixtures cannot -- activations several orders of
// magnitude larger, a 150k-wide output projection, and scales taken from training.
//
// It compares prefill and the first decode steps at two worker counts. Every value must match by
// bit, so a wrong scale field, a nibble read in the wrong order, or a split that reassociated an
// addition fails here rather than merely changing the sampled text.
func TestQuantizedMatchesWidenedOnRealModel(t *testing.T) {
	path := realModelPath(t)
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	cfg, err := LoadConfig(f)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	prompt := make([]int32, 72)
	for i := range prompt {
		prompt[i] = int32((i*7 + 1) % cfg.VocabSize)
	}

	for _, workers := range []int{1, 4, 128} {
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
			if got, want := fused.W.Params(), wide.W.Params(); got != want {
				t.Fatalf("Params() = %d on the quantized load, want %d", got, want)
			}

			wideCache, err := NewKVCache(wide.Config(), len(prompt)+8)
			if err != nil {
				t.Fatal(err)
			}
			fusedCache, err := NewKVCache(fused.Config(), len(prompt)+8)
			if err != nil {
				t.Fatal(err)
			}
			want, err := wide.Prefill(wideCache, prompt, 0)
			if err != nil {
				t.Fatalf("widened Prefill: %v", err)
			}
			got, err := fused.Prefill(fusedCache, prompt, 0)
			if err != nil {
				t.Fatalf("quantized Prefill: %v", err)
			}
			equalBits(t, "prefill logits", want, got)

			for step := range 8 {
				pos := len(prompt) + step
				want, err := wide.Forward(wideCache, int(prompt[0]), pos)
				if err != nil {
					t.Fatalf("widened Forward at %d: %v", pos, err)
				}
				got, err := fused.Forward(fusedCache, int(prompt[0]), pos)
				if err != nil {
					t.Fatalf("quantized Forward at %d: %v", pos, err)
				}
				equalBits(t, fmt.Sprintf("decode logits at %d", pos), want, got)
			}
		})
	}
}

// TestQuantizedLoadIsSmallerOnRealModel is a load-only measurement, in its own process so the
// resident figure is the model's rather than the test binary's. Set ORBIX_QUANTIZED=1 to load the
// fused representation.
//
// Run it twice and compare the `rss` lines:
//
//	MODEL=/tmp/qwen.gguf go test -run TestQuantizedLoadIsSmallerOnRealModel -v ./internal/llama/
//	MODEL=/tmp/qwen.gguf ORBIX_QUANTIZED=1 go test -run TestQuantizedLoadIsSmallerOnRealModel -v ./internal/llama/
func TestQuantizedLoadIsSmallerOnRealModel(t *testing.T) {
	path := realModelPath(t)
	quantized := os.Getenv("ORBIX_QUANTIZED") == "1"

	start := time.Now()
	m, err := NewWithOptions(path, Options{Workers: runtime.GOMAXPROCS(0), QuantizedWeights: quantized})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	loadTime := time.Since(start)

	encoded, widened := residentBytes(m.W)
	t.Logf("quantized=%v quantized_tensors=%v load=%v params=%d resident_matrix_bytes=%d "+
		"widened_equivalent_bytes=%d rss_after_load=%d",
		quantized, m.W.Quantized(), loadTime, m.W.Params(), encoded, widened, readRSS(t))
	if m.W.Quantized() != quantized {
		t.Fatalf("Quantized() = %v with the option set to %v", m.W.Quantized(), quantized)
	}
}

// BenchmarkDecodeQuantized measures the shape a single streaming request runs: a 72-token prompt
// and 128 decode steps, reported as tokens per second of the decode loop. The prefill is outside
// the measurement because the two paths share it in shape and the question is the per-token cost.
//
// Run with the two arms as sub-benchmarks:
//
//	MODEL=/tmp/qwen.gguf go test -run '^$' -bench BenchmarkDecodeQuantized -benchtime=1x -count=3 ./internal/llama/
func BenchmarkDecodeQuantized(b *testing.B) {
	path := os.Getenv("MODEL")
	if path == "" {
		b.Skip("set MODEL to a GGUF file")
	}
	for _, workers := range benchmarkWorkers(b) {
		if workers > runtime.GOMAXPROCS(0) {
			continue
		}
		for _, quantized := range []bool{false, true} {
			name := fmt.Sprintf("float32/workers=%d/batch=%d", workers, decodeBatchSize(b))
			if quantized {
				name = fmt.Sprintf("quantized/workers=%d/batch=%d", workers, decodeBatchSize(b))
			}
			b.Run(name, func(b *testing.B) {
				m, err := NewWithOptions(path, Options{Workers: workers, QuantizedWeights: quantized})
				if err != nil {
					b.Fatalf("load: %v", err)
				}
				if !m.W.Quantized() && quantized {
					b.Fatal("the quantized arm kept nothing encoded")
				}
				cfg := m.Config()
				const promptLen, decodeTokens = 72, 128
				prompt := make([]int32, promptLen)
				for i := range prompt {
					prompt[i] = int32((i*7 + 1) % cfg.VocabSize)
				}
				cache, err := NewKVCache(cfg, promptLen+decodeTokens)
				if err != nil {
					b.Fatal(err)
				}

				b.ReportAllocs()
				b.ResetTimer()
				var decodeNanos int64
				for range b.N {
					if err := cache.Reset(); err != nil {
						b.Fatal(err)
					}
					if _, err := m.Prefill(cache, prompt, 0); err != nil {
						b.Fatal(err)
					}
					start := time.Now()
					for step := range decodeTokens {
						if _, err := m.Forward(cache, int(prompt[step%promptLen]), promptLen+step); err != nil {
							b.Fatal(err)
						}
					}
					decodeNanos += time.Since(start).Nanoseconds()
				}
				b.StopTimer()
				seconds := float64(decodeNanos) / 1e9
				b.ReportMetric(float64(decodeTokens*b.N)/seconds, "tok/s")
				b.ReportMetric(float64(decodeNanos)/float64(decodeTokens*b.N)/1e6, "ms/token")
			})
		}
	}
}

// BenchmarkDecodeStepQuantized is the same measurement through DecodeStep, which is how the
// engine advances a request: a single sequence is a one-row batched decode, a different kernel
// call than Forward's MatVec.
//
//	MODEL=/tmp/qwen.gguf ORBIX_BENCH_WORKERS=128 go test -run '^$' -bench BenchmarkDecodeStepQuantized -benchtime=1x -count=3 -timeout 30m ./internal/llama/
func BenchmarkDecodeStepQuantized(b *testing.B) {
	path := os.Getenv("MODEL")
	if path == "" {
		b.Skip("set MODEL to a GGUF file")
	}
	for _, workers := range benchmarkWorkers(b) {
		if workers > runtime.GOMAXPROCS(0) {
			continue
		}
		for _, quantized := range []bool{false, true} {
			name := fmt.Sprintf("float32/workers=%d/batch=%d", workers, decodeBatchSize(b))
			if quantized {
				name = fmt.Sprintf("quantized/workers=%d/batch=%d", workers, decodeBatchSize(b))
			}
			b.Run(name, func(b *testing.B) {
				m, err := NewWithOptions(path, Options{Workers: workers, QuantizedWeights: quantized})
				if err != nil {
					b.Fatalf("load: %v", err)
				}
				cfg := m.Config()
				const decodeTokens = 128
				batch := decodeBatchSize(b)
				promptLen := 72
				if batch > 1 {
					promptLen = 8
				}
				caches := make([]Cache, batch)
				prompts := make([][]int32, batch)
				for j := range batch {
					prompts[j] = make([]int32, promptLen)
					for i := range prompts[j] {
						prompts[j][i] = int32((i*7 + j + 1) % cfg.VocabSize)
					}
				}
				for j := range caches {
					c, err := NewKVCache(cfg, promptLen+decodeTokens)
					if err != nil {
						b.Fatal(err)
					}
					caches[j] = c
				}
				stepTokens := make([]int32, batch)
				b.ReportAllocs()
				b.ResetTimer()
				var decodeNanos int64
				for range b.N {
					for j := range caches {
						if err := caches[j].Reset(); err != nil {
							b.Fatal(err)
						}
						if _, err := m.Prefill(caches[j], prompts[j], 0); err != nil {
							b.Fatal(err)
						}
					}
					start := time.Now()
					for step := range decodeTokens {
						for j := range batch {
							stepTokens[j] = prompts[j][step%promptLen]
						}
						if _, err := m.DecodeStep(caches, stepTokens); err != nil {
							b.Fatal(err)
						}
					}
					decodeNanos += time.Since(start).Nanoseconds()
				}
				b.StopTimer()
				seconds := float64(decodeNanos) / 1e9
				tokens := float64(decodeTokens * batch * b.N)
				b.ReportMetric(tokens/seconds, "tok/s")
				b.ReportMetric(float64(decodeNanos)/tokens/1e6, "ms/token")
			})
		}
	}
}

// benchmarkWorkers returns the fan-out list the decode benchmarks sweep, defaulting to a small
// sweep and overridable with ORBIX_BENCH_WORKERS so a run can measure only the configuration it
// cares about without waiting for the others.
func benchmarkWorkers(b *testing.B) []int {
	spec := os.Getenv("ORBIX_BENCH_WORKERS")
	if spec == "" {
		return []int{16, 32, 128}
	}
	b.Helper()
	var out []int
	for _, field := range strings.Split(spec, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(field))
		if err != nil {
			b.Fatalf("ORBIX_BENCH_WORKERS: %v", err)
		}
		out = append(out, n)
	}
	return out
}

// decodeBatchSize returns how many sequences one decode step advances. The default is one
// sequence, the shape this package's benchmark has always measured; ORBIX_BENCH_BATCH raises it
// for the batched case, where the widened kernel amortises one weight read over several rows and
// the fused path does not.
func decodeBatchSize(b *testing.B) int {
	spec := os.Getenv("ORBIX_BENCH_BATCH")
	if spec == "" {
		return 1
	}
	n, err := strconv.Atoi(spec)
	if err != nil || n < 1 {
		b.Fatalf("ORBIX_BENCH_BATCH: bad batch size %q", spec)
	}
	return n
}

// readRSS returns this process's resident set size in bytes, or 0 when the file is unavailable.
//
// /proc is Linux-specific and this file only runs on a Linux host with a real checkpoint; the
// test logs rather than asserts the value, so a platform without it produces a 0 in one log line
// instead of a failure about the measurement tool.
func readRSS(t *testing.T) int64 {
	t.Helper()
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0
	}
	for line := range strings.SplitSeq(string(data), "\n") {
		rest, ok := strings.CutPrefix(line, "VmRSS:")
		if !ok {
			continue
		}
		var kb int64
		if _, err := fmt.Sscanf(strings.TrimSpace(rest), "%d kB", &kb); err != nil {
			return 0
		}
		return kb * 1024
	}
	return 0
}
