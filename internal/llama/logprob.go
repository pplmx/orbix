package llama

import (
	"math"
	"slices"
)

// Alternative is one of the most likely tokens at a position, with its log probability.
//
// It mirrors what the OpenAI schema calls a top logprob: the token and how likely the model
// thought it was, so a caller can see how close the choice was to a different one.
type Alternative struct {
	// ID is the token index.
	ID int32
	// Logprob is the natural logarithm of this token's probability under the same
	// distribution TokenLogprobs reports for the sampled token.
	Logprob float32
}

// MaxTopLogprobs is the largest number of alternatives TokenLogprobs will return.
//
// OpenAI's chat endpoint caps top_logprobs at 20, and a longer list would be a longer
// response than any client asked for. The bound is here rather than at the HTTP layer
// because it is a property of what a logprob list is useful for: past a couple of dozen
// candidates the numbers are all below -10 and say nothing about the choice.
const MaxTopLogprobs = 20

// TokenLogprobs describes the distribution one token was drawn from.
//
// logits is the forward pass's output row for the position the token was sampled at -- the
// same row the sampler saw -- and chosen is the token that was emitted. temp is the request's
// temperature, applied the way the sampler applies it so the reported probabilities are the
// ones the draw was made from.
//
// Both returned values are the model's own: the chosen token's log probability and the most
// likely alternatives, computed from a log-softmax over the whole vocabulary. That is
// deliberately not the truncated distribution a TopK or TopP sampler draws from. Reporting the
// truncated one would give a token logprob of 0 whenever top_k is 1, which says "this was
// certain" about a position where the model was merely narrowed by a setting -- the number a
// caller reads is meant to describe how surprising the token was to the model, not how the
// request was configured.
//
// A temperature that is not a finite positive number is treated as 1. Greedy sampling
// divides by nothing, so the raw distribution is the honest one to describe; dividing by zero
// would make every logprob NaN and dividing by an infinite temperature would make them all
// equal.
//
// top bounds the alternatives returned; values at or below zero compute none, and values above
// MaxTopLogprobs are cut to it. The alternatives are the highest logits, which for a fixed
// positive temperature is the same order as the highest probabilities.
//
// The cost is two passes over the vocabulary plus a bounded selection, and it runs only for
// tokens a caller asked to have described -- the sampling path itself is untouched.
//
// A row with no distribution to describe -- empty, every logit -Inf, or one of them NaN or +Inf --
// answers zero and no alternatives rather than a NaN. A log probability JSON cannot encode makes
// the whole response fail to encode, which is what the caller sees instead of a reply; the chosen
// token's own value is held to the same rule.
func TokenLogprobs(logits []float32, chosen int32, temp float32, top int) (float32, []Alternative) {
	if len(logits) == 0 {
		return 0, nil
	}
	scale := temp
	if !(scale > 0) || math.IsInf(float64(scale), 0) {
		// Covers zero, negative, NaN and +Inf in one condition: none of them is a divisor.
		scale = 1
	}

	// log-softmax, with the maximum subtracted first so exp cannot overflow. Two passes
	// rather than an online one because the second is a plain range over a slice, which is
	// what makes this readable in a repository whose point is being readable.
	// `>= maxScaled` is the same function: the initial value is -Inf, and a -Inf logit either
	// leaves it there (the loop is then a no-op) or, with `>=`, is the one value that "wins", so
	// the all--Inf row still reaches the guard below.
	maxScaled := float32(math.Inf(-1))
	for _, l := range logits {
		if v := l / scale; v > maxScaled {
			maxScaled = v
		}
	}
	if math.IsInf(float64(maxScaled), -1) {
		// Every logit was -Inf, or the row was entirely NaN. There is no distribution to
		// describe, and a log probability of NaN would poison whatever a caller does with it.
		return 0, nil
	}
	var sum float64
	for _, l := range logits {
		sum += math.Exp(float64(l/scale - maxScaled))
	}
	logSumExp := float64(maxScaled) + math.Log(sum)
	if math.IsInf(logSumExp, 0) || math.IsNaN(logSumExp) {
		// The normaliser is not a number, so nothing derived from it is: a +Inf logit makes
		// maxScaled infinite, and a NaN one makes exp(NaN) - max NaN, either of which leaves the
		// sum without a value. Reporting any of it puts a NaN or an infinity in the response, and
		// encoding/json refuses both -- the same failure the -Inf alternatives caused before they
		// were skipped, from the other end of the range. A row like this has no distribution to
		// describe, which is the answer the all-NaN case above already gives.
		//
		// The two checks below would reach the same answer on their own, one value at a time:
		// every logit minus a non-finite normaliser is non-finite, so the chosen value is caught
		// there and every alternative is skipped. This one is kept because it says the reason
		// once, and because a later edit that loosens either value check should not have to
		// rediscover that the row had no normaliser at all.
		return 0, nil
	}

	chosenLogprob := float32(0)
	if chosen >= 0 && int(chosen) < len(logits) {
		// Checked after the narrowing, not before: the difference of two finite values can still
		// leave float32's range, and the field is a float32 whatever float64 thought of it.
		lp := float32(float64(logits[chosen]/scale) - logSumExp)
		if math.IsInf(float64(lp), 0) || math.IsNaN(float64(lp)) {
			// The chosen token's own value is not representable. In production the sampler cannot
			// pick a token whose logit is -Inf -- a mask writes that and the draw only reaches
			// allowed entries -- but the answer still has to be encodable, and a probability of
			// exactly zero (or a meaningless one) is not something this field can say.
			return 0, nil
		}
		chosenLogprob = lp
	}

	if top <= 0 {
		return chosenLogprob, nil
	}
	top = min(top, MaxTopLogprobs)
	return chosenLogprob, topAlternatives(logits, scale, logSumExp, top)
}

// topAlternatives returns the top highest-logit tokens with their log probabilities, in
// descending order.
//
// It keeps a bounded, sorted slice rather than sorting the vocabulary: top is at most
// MaxTopLogprobs, so a full sort would spend most of its work on candidates nobody reads.
//
// Tokens whose logit is negative infinity are skipped. A constraint sets every forbidden entry to
// that value, so a masked row is mostly -Inf, and including one would report a "most likely token"
// whose probability is exactly zero -- and whose log probability is a float JSON cannot encode,
// which made a constrained request asking for alternatives answer 200 with an empty body. A finite
// logit far enough below the row's maximum reaches the same place once it is scaled, so the check
// is on the log probability rather than on the logit alone.
func topAlternatives(logits []float32, scale float32, logSumExp float64, top int) []Alternative {
	best := make([]Alternative, 0, top)
	// worst is the logit of the last entry, the cutoff a new candidate has to beat to enter.
	worst := float32(math.Inf(-1))
	for i, l := range logits {
		if math.IsInf(float64(l), -1) {
			continue
		}
		if len(best) == top && l <= worst {
			// The common case by a wide margin: most of a 32k vocabulary loses here without
			// touching the slice. `<=` keeps the first of equal logits, and since the walk runs
			// in token order that is the lower id -- which is also what the tie-break below
			// would decide, so a candidate that ties at the cutoff changes nothing either way.
			continue
		}
		lp := float32(float64(l/scale) - logSumExp)
		if math.IsInf(float64(lp), 0) || math.IsNaN(float64(lp)) {
			// A finite logit can still be so far below the row's maximum that dividing by a small
			// temperature overflows float32 to -Inf, which is the same zero-probability entry a
			// -Inf logit produces and is left out for the same reason.
			continue
		}
		a := Alternative{ID: int32(i), Logprob: lp}
		pos, _ := slices.BinarySearchFunc(best, l, func(existing Alternative, want float32) int {
			// Descending by logit, so the slice stays ordered for the next search.
			switch other := logits[existing.ID]; {
			case other > want:
				return -1
			case other < want:
				return 1
			}
			// Equal logits keep token order, so the output is deterministic. This is the only
			// comparison whose equality case matters, which is why the two above can be written
			// either way: a candidate always carries a higher id than everything already in the
			// slice (the walk is in token order), so an equal logit sorts after them here just as
			// it would there.
			switch {
			case existing.ID < int32(i):
				return -1
			case existing.ID > int32(i):
				return 1
			}
			return 0
		})
		best = slices.Insert(best, pos, a)
		// `>= top` is the same function: an insert raises the length by one, so the slice is at
		// top only when it was one short, and `best[:top]` on a top-length slice is the slice.
		if len(best) > top {
			best = best[:top]
		}
		worst = logits[best[len(best)-1].ID]
	}
	return best
}
