package parallel

import (
	"slices"
	"testing"
)

func TestPlanExpertsCoversEveryExpertOnce(t *testing.T) {
	shards, err := PlanExperts(16, 4)
	if err != nil {
		t.Fatal(err)
	}
	if len(shards) != 4 {
		t.Fatalf("got %d shards, want 4", len(shards))
	}
	var covered []int
	for _, shard := range shards {
		if shard.End <= shard.Start {
			t.Errorf("rank %d has empty range [%d,%d)", shard.Rank, shard.Start, shard.End)
		}
		for e := shard.Start; e < shard.End; e++ {
			covered = append(covered, e)
		}
	}
	if len(covered) != 16 {
		t.Fatalf("covered %d experts, want 16", len(covered))
	}
	for i, e := range covered {
		if e != i {
			t.Fatalf("coverage[%d] = %d, want %d (shards %v)", i, e, i, shards)
		}
	}
}

func TestPlanExpertsPutsRemainderOnLowestRanks(t *testing.T) {
	shards, err := PlanExperts(10, 4)
	if err != nil {
		t.Fatal(err)
	}
	want := []ExpertShard{{0, 0, 3}, {1, 3, 6}, {2, 6, 8}, {3, 8, 10}}
	if !slices.Equal(shards, want) {
		t.Fatalf("shards = %v, want %v", shards, want)
	}
}

func TestPlanExpertsRejectsImpossibleLayouts(t *testing.T) {
	for _, tc := range []struct {
		experts, ranks int
	}{
		{0, 2}, {4, 0}, {2, 4},
	} {
		if _, err := PlanExperts(tc.experts, tc.ranks); err == nil {
			t.Errorf("PlanExperts(%d,%d) accepted an impossible layout", tc.experts, tc.ranks)
		}
	}
}

func TestOwnerAndRoute(t *testing.T) {
	shards, err := PlanExperts(8, 2)
	if err != nil {
		t.Fatal(err)
	}
	if rank, ok := Owner(shards, 5); !ok || rank != 1 {
		t.Fatalf("Owner(5) = %d,%v, want rank 1", rank, ok)
	}
	if _, ok := Owner(shards, 8); ok {
		t.Error("Owner(8) accepted an out-of-range expert")
	}
	routed, err := Route(shards, []int{6, 1, 2})
	if err != nil {
		t.Fatal(err)
	}
	want := [][]int{{1, 2}, {6}}
	if len(routed) != len(want) {
		t.Fatalf("routed = %v, want %v", routed, want)
	}
	for rank := range want {
		if !slices.Equal(routed[rank], want[rank]) {
			t.Fatalf("rank %d routed = %v, want %v", rank, routed[rank], want[rank])
		}
	}
	if _, err := Route(shards, []int{1, 1}); err == nil {
		t.Error("Route accepted a duplicate expert id")
	}
	if _, err := Route(shards, []int{9}); err == nil {
		t.Error("Route accepted an out-of-range expert id")
	}
}

func TestPlanContextIsContiguousAndComplete(t *testing.T) {
	chunks, err := PlanContext(10, 3)
	if err != nil {
		t.Fatal(err)
	}
	want := []ContextChunk{{0, 0, 3}, {1, 3, 6}, {2, 6, 10}}
	if !slices.Equal(chunks, want) {
		t.Fatalf("chunks = %v, want %v", chunks, want)
	}
	next := 0
	for _, chunk := range chunks {
		if chunk.Start != next {
			t.Fatalf("chunk %v starts at %d, want %d", chunk, chunk.Start, next)
		}
		next = chunk.End
	}
	if next != 10 {
		t.Fatalf("chunks end at %d, want 10", next)
	}
}

func TestPlanKVHeadsMatchesContextPartition(t *testing.T) {
	heads, err := PlanKVHeads(8, 4)
	if err != nil {
		t.Fatal(err)
	}
	if len(heads) != 4 || heads[0].Start != 0 || heads[3].End != 8 {
		t.Fatalf("KV head chunks = %v", heads)
	}
}
