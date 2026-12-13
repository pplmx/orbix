package parallel

import "fmt"

// ExpertShard is one rank's contiguous range of expert ids, [Start, End).
type ExpertShard struct {
	Rank  int
	Start int
	End   int
}

// PlanExperts divides experts evenly across ranks. The first remainder ranks
// receive one extra expert; every expert is assigned exactly once.
func PlanExperts(experts, ranks int) ([]ExpertShard, error) {
	if experts <= 0 {
		return nil, fmt.Errorf("parallel: %d experts, want a positive count", experts)
	}
	if ranks <= 0 {
		return nil, fmt.Errorf("parallel: %d ranks, want a positive count", ranks)
	}
	if ranks > experts {
		return nil, fmt.Errorf("parallel: %d ranks for %d experts leaves a rank empty", ranks, experts)
	}
	base, rem := experts/ranks, experts%ranks
	out := make([]ExpertShard, ranks)
	start := 0
	for rank := range ranks {
		count := base
		if rank < rem {
			count++
		}
		out[rank] = ExpertShard{Rank: rank, Start: start, End: start + count}
		start += count
	}
	return out, nil
}

// Owner returns the rank that owns expert and whether the id is in range.
func Owner(shards []ExpertShard, expert int) (int, bool) {
	for _, shard := range shards {
		if expert >= shard.Start && expert < shard.End {
			return shard.Rank, true
		}
	}
	return 0, false
}

// ContextChunk is one rank's contiguous positions [Start, End) of a prefill
// sequence or a decode KV range.
type ContextChunk struct {
	Rank  int
	Start int
	End   int
}

// PlanContext divides positions evenly across ranks for prefill context
// parallelism. The chunks are contiguous, non-overlapping and cover every
// position; the last rank receives the remainder positions.
func PlanContext(positions, ranks int) ([]ContextChunk, error) {
	if positions <= 0 {
		return nil, fmt.Errorf("parallel: %d positions, want a positive count", positions)
	}
	if ranks <= 0 {
		return nil, fmt.Errorf("parallel: %d ranks, want a positive count", ranks)
	}
	if ranks > positions {
		return nil, fmt.Errorf("parallel: %d ranks for %d positions leaves a rank empty", ranks, positions)
	}
	base, rem := positions/ranks, positions%ranks
	out := make([]ContextChunk, ranks)
	start := 0
	for rank := range ranks {
		count := base
		if rank >= ranks-rem {
			count++
		}
		out[rank] = ContextChunk{Rank: rank, Start: start, End: start + count}
		start += count
	}
	return out, nil
}

// PlanKVHeads divides the KV heads across ranks for decode context
// parallelism. The GQA group boundary is the caller's responsibility: a rank
// that owns a KV head also owns the query heads mapped to it.
func PlanKVHeads(heads, ranks int) ([]ContextChunk, error) {
	return PlanContext(heads, ranks)
}

// Route maps expert ids to the ranks that own them, preserving the input order
// inside each rank. Duplicate ids are reported rather than silently merged:
// a token routed twice to the same expert is usually a router bug, and the
// all-to-all payload would otherwise be ambiguous.
func Route(shards []ExpertShard, expertIDs []int) ([][]int, error) {
	if len(shards) == 0 {
		return nil, fmt.Errorf("parallel: no expert shards")
	}
	out := make([][]int, len(shards))
	seen := make(map[int]bool, len(expertIDs))
	for _, id := range expertIDs {
		if seen[id] {
			return nil, fmt.Errorf("parallel: expert %d appears more than once", id)
		}
		seen[id] = true
		rank, ok := Owner(shards, id)
		if !ok {
			return nil, fmt.Errorf("parallel: expert %d is outside the planned shards", id)
		}
		out[rank] = append(out[rank], id)
	}
	return out, nil
}
