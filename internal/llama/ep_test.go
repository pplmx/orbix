package llama

import (
	"slices"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/parallel"
	"github.com/pplmx/orbix/internal/qmat"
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

// TestEPExchangePlanOrdersByLocalExpert checks the NCCL exchange packing: the exchange protocol
// requires each rank's entries in ascending local expert order regardless of the work order the
// router produced, and unpacking must put every row back on its original work entry.
func TestEPExchangePlanOrdersByLocalExpert(t *testing.T) {
	shards, err := parallel.PlanExperts(4, 2)
	if err != nil {
		t.Fatal(err)
	}
	// Work order is deliberately not ascending by expert, and rank 1 is empty.
	work := []epGroupWork{
		{expert: 2, n: 2, x: []float32{1, 2, 3, 4}},
		{expert: 1, n: 1, x: []float32{5, 6}},
		{expert: 0, n: 2, x: []float32{7, 8, 9, 10}},
	}
	// local maps every global expert to its offset within the owner's shard.
	local := []int{0, 1, 0, 1}
	byRank, err := routeEPGroups(shards, work)
	if err != nil {
		t.Fatal(err)
	}
	plan := epExchangePlan(work, byRank)
	if len(plan) != 2 || !slices.Equal(plan[0], []int{2, 1}) || !slices.Equal(plan[1], []int{0}) {
		t.Fatalf("exchange plan = %v, want rank 0 entries [2 1] and rank 1 entry [0]", plan)
	}
	xwork, flat := epExchangeInputs(work, plan, local, 2)
	wantWork := [][]qmat.EPExpertWork{
		{{Expert: 0, Rows: 2}, {Expert: 1, Rows: 1}},
		{{Expert: 0, Rows: 2}},
	}
	if len(xwork) != len(wantWork) {
		t.Fatalf("exchange work = %v, want %v", xwork, wantWork)
	}
	for r := range wantWork {
		if !slices.Equal(xwork[r], wantWork[r]) {
			t.Fatalf("rank %d exchange work = %+v, want %+v", r, xwork[r], wantWork[r])
		}
	}
	wantFlat := []float32{7, 8, 9, 10, 5, 6, 1, 2, 3, 4}
	if !slices.Equal(flat, wantFlat) {
		t.Fatalf("flat exchange input = %v, want %v", flat, wantFlat)
	}
	// The exchange returns rows in plan order across ranks; splitting must restore each
	// original work entry's rows.
	flatOut := []float32{70, 80, 90, 100, 50, 60, 10, 20, 30, 40}
	res, err := splitEPExchange(flatOut, work, plan, 2)
	if err != nil {
		t.Fatalf("splitEPExchange: %v", err)
	}
	wantRes := [][][]float32{
		{{10, 20}, {30, 40}},
		{{50, 60}},
		{{70, 80}, {90, 100}},
	}
	if len(res) != len(wantRes) {
		t.Fatalf("split returned %d entries, want %d", len(res), len(wantRes))
	}
	for i := range wantRes {
		if !slices.EqualFunc(res[i], wantRes[i], slices.Equal) {
			t.Fatalf("work entry %d rows = %v, want %v", i, res[i], wantRes[i])
		}
	}
}

func TestEPExchangePlanRejectsShortResult(t *testing.T) {
	shards, err := parallel.PlanExperts(4, 2)
	if err != nil {
		t.Fatal(err)
	}
	work := []epGroupWork{{expert: 0, n: 3, x: make([]float32, 6)}}
	byRank, err := routeEPGroups(shards, work)
	if err != nil {
		t.Fatal(err)
	}
	plan := epExchangePlan(work, byRank)
	if _, err := splitEPExchange(make([]float32, 4), work, plan, 2); err == nil ||
		!strings.Contains(err.Error(), "4 values for 3 rows") {
		t.Fatalf("short result error = %v, want the row count mismatch named", err)
	}
}
