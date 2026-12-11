package llama

import (
	"encoding/binary"
	"math"
	"sort"
	"testing"
)

// FuzzTemperatureNext drives the sampler every token of a temperature-based request goes through,
// with the logits a broken checkpoint can produce and the parameters a caller can send.
//
// Two properties matter, and neither is about the distribution: the id has to be inside the row (an
// index the engine then feeds back as a token), and with top-k in effect the chosen logit has to be
// one of the k largest -- a truncation that let a lower logit through would silently widen the set
// the caller asked to narrow. NaN and infinite logits are included because a model whose arithmetic
// went wrong produces them, and the sampler has to answer with a usable id rather than panic or
// index past the row.
func FuzzTemperatureNext(f *testing.F) {
	seed := func(vals ...float32) []byte {
		out := make([]byte, len(vals)*4)
		for i, v := range vals {
			binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
		}
		return out
	}
	nan := float32(math.NaN())
	inf := float32(math.Inf(1))
	f.Add(seed(1, 5, 3, 0), float32(1), 0, float32(0), uint32(1<<31))
	f.Add(seed(1, 5, 3, 0), float32(0.5), 2, float32(0), uint32(0))
	f.Add(seed(nan, 1, 2), float32(1), 0, float32(0), uint32(1<<31))
	f.Add(seed(inf, 1, 2), float32(1), 0, float32(0), uint32(1<<31))
	f.Add(seed(-inf, -inf), float32(1), 0, float32(0), uint32(0))
	f.Add(seed(1, 5, 3, 0), nan, 0, float32(0), uint32(1<<31))
	f.Add(seed(1, 5, 3, 0), float32(1), -1, float32(math.NaN()), uint32(1<<31))

	f.Fuzz(func(t *testing.T, data []byte, temp float32, topK int, topP float32, draw uint32) {
		n := max(len(data)/4, 1)
		logits := make([]float32, n)
		for i := range logits {
			if 4*i+4 <= len(data) {
				logits[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
			}
		}
		s := Temperature{
			Temp:      temp,
			TopK:      topK,
			TopP:      topP,
			NextFloat: func() float64 { return float64(draw) / (1 << 32) },
		}
		id := s.Next(logits)
		if id < 0 || int(id) >= len(logits) {
			t.Fatalf("Next returned %d for a row of %d", id, len(logits))
		}

		// The temperature has to be one a distribution can be built from before the row's values
		// mean anything: every other value falls back to greedy, which compares them raw.
		usableTemp := temp > 0 && !math.IsNaN(float64(temp)) && !math.IsInf(float64(temp), 0)
		if topK > 0 && topK < len(logits) && usableTemp && allFinite(logits) {
			// Ties cannot be told apart by id alone, so the answer only has to be at least as
			// likely as the k-th largest.
			sorted := append([]float32(nil), logits...)
			sort.Slice(sorted, func(i, j int) bool { return sorted[i] > sorted[j] })
			if logits[id] < sorted[topK-1] {
				t.Fatalf("Next chose id %d with logit %v, below the %d-th largest %v of %v",
					id, logits[id], topK, sorted[topK-1], logits)
			}
		}
	})
}

// allFinite reports whether every value is a finite number.
func allFinite(vals []float32) bool {
	for _, v := range vals {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return false
		}
	}
	return true
}
