package llama

import (
	"slices"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/parallel"
)

func TestRouteEPGroupsUsesOwnerRankPlan(t *testing.T) {
	shards, err := parallel.PlanExperts(4, 2)
	if err != nil {
		t.Fatal(err)
	}
	work := []epGroupWork{{expert: 2, n: 1}, {expert: 0, n: 1}, {expert: 3, n: 1}, {expert: 1, n: 1}}
	got, err := routeEPGroups(shards, work)
	if err != nil {
		t.Fatalf("routeEPGroups: %v", err)
	}
	want := [][]int{{1, 3}, {0, 2}}
	if len(got) != len(want) {
		t.Fatalf("got %d ranks, want %d", len(got), len(want))
	}
	for r := range want {
		if !slices.Equal(got[r], want[r]) {
			t.Fatalf("rank %d entries = %v, want %v", r, got[r], want[r])
		}
	}
}

func TestRouteEPGroupsRejectsDuplicateExpert(t *testing.T) {
	shards, err := parallel.PlanExperts(4, 2)
	if err != nil {
		t.Fatal(err)
	}
	_, err = routeEPGroups(shards, []epGroupWork{{expert: 1}, {expert: 1}})
	if err == nil || !strings.Contains(err.Error(), "expert 1 appears more than once") {
		t.Fatalf("error = %v, want duplicate expert 1 rejection", err)
	}
}

func TestPlanContextSplitsOddPromptLikePCP2(t *testing.T) {
	chunks, err := parallel.PlanContext(9, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) != 2 || chunks[0] != (parallel.ContextChunk{Rank: 0, Start: 0, End: 4}) ||
		chunks[1] != (parallel.ContextChunk{Rank: 1, Start: 4, End: 9}) {
		t.Fatalf("PlanContext(9,2) = %v, want 0:0-4 and 1:4-9", chunks)
	}
}
