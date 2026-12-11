package llama

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"testing"
)

// FuzzTokenLogprobs drives the log-probability computation with the rows a broken forward pass
// produces and the parameters a caller sends, and checks that what comes back can be encoded.
//
// The function's own comment says why that matters: a value JSON cannot represent makes the
// whole response fail to encode, which is the bug that skipping -Inf alternatives fixed -- a
// constrained row is mostly -Inf, and an alternative whose log probability is -Inf turned a
// request for logprobs into a 200 with an empty body. NaN and +Inf reach the same place from the
// other direction: a checkpoint whose arithmetic went wrong hands the sampler a row full of them,
// and a caller who asked for logprobs must still get a body.
//
// The ordering is the other property: alternatives descend, no alternative carries a probablity
// JSON cannot encode, and none names a token whose logit is -Inf (the mask's "forbidden").
func FuzzTokenLogprobs(f *testing.F) {
	seed := func(vals ...float32) []byte {
		out := make([]byte, len(vals)*4)
		for i, v := range vals {
			binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
		}
		return out
	}
	nan := float32(math.NaN())
	inf := float32(math.Inf(1))
	f.Add(seed(1, 5, 3, 0), int32(1), float32(1), 2)
	f.Add(seed(nan, 1, 2), int32(1), float32(1), 2)
	f.Add(seed(inf, 1, 2), int32(1), float32(1), 2)
	f.Add(seed(float32(math.Inf(-1)), 1), int32(1), float32(1), 2)
	f.Add(seed(0, 0, 0), int32(0), float32(0), 3)
	f.Add(seed(1, 2), int32(0), float32(1), 100)

	f.Fuzz(func(t *testing.T, data []byte, chosen int32, temp float32, top int) {
		n := max(len(data)/4, 1)
		logits := make([]float32, n)
		for i := range logits {
			if 4*i+4 <= len(data) {
				logits[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
			}
		}
		lp, alts := TokenLogprobs(logits, chosen, temp, top)

		// Whatever a caller does with the numbers, the response has to be encodable.
		if _, err := json.Marshal(map[string]any{"lp": lp, "alts": alts}); err != nil {
			t.Fatalf("TokenLogprobs(%v, %d, %v, %d) = %v, %v: %v", logits, chosen, temp, top,
				lp, alts, err)
		}
		if len(alts) > max(top, 0) {
			t.Fatalf("%d alternatives for top %d", len(alts), top)
		}
		for i, a := range alts {
			if a.ID < 0 || int(a.ID) >= len(logits) {
				t.Fatalf("alternative %d names id %d of a row of %d", i, a.ID, len(logits))
			}
			if math.IsInf(float64(logits[a.ID]), -1) {
				t.Fatalf("alternative %d names the forbidden token %d", i, a.ID)
			}
			if i > 0 && a.Logprob > alts[i-1].Logprob {
				t.Fatalf("alternatives rise at %d: %v then %v", i, alts[i-1].Logprob, a.Logprob)
			}
		}
	})
}
