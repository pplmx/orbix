package main

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestParseGoTestOutput(t *testing.T) {
	text := `=== RUN   TestAlpha
    --- PASS: TestAlpha (0.01s)
=== RUN   TestAlpha/beta
    --- PASS: TestAlpha/beta (0.02s)
=== RUN   TestGamma
    --- SKIP: TestGamma (0.00s)
--- FAIL: TestDelta (0.03s)
goos: linux
goarch: amd64
pkg: example/pkg
cpu: AMD EPYC 7742 128-Core Processor
BenchmarkDecode/quantized/workers=32/batch=1-128   	10	123456 ns/op	789.5 tok/s	321.0 B/op	5 allocs/op
BenchmarkDecode/quantized/workers=32/batch=1-128   	10	124000 ns/op	780.0 tok/s	321.0 B/op	5 allocs/op
BenchmarkDecode/quantized/workers=32/batch=1-128   	10	122000 ns/op	800.0 tok/s	321.0 B/op	5 allocs/op
PASS
`
	stats, metrics := parseGoTestOutput(text)
	if stats.Passed != 2 || stats.Failed != 1 || stats.Skipped != 1 {
		t.Fatalf("stats = %+v, want passed=2 failed=1 skipped=1", stats)
	}
	if got, want := stats.PassedNames, []string{"TestAlpha", "TestAlpha/beta"}; len(got) != len(want) || got[0] != want[0] || got[1] != want[1] {
		t.Fatalf("passed names = %v, want %v", got, want)
	}
	if stats.FailedNames[0] != "TestDelta" || stats.SkippedNames[0] != "TestGamma" {
		t.Fatalf("failed/skipped names = %v / %v", stats.FailedNames, stats.SkippedNames)
	}
	if len(metrics) != 4 {
		t.Fatalf("got %d metrics, want 4: %+v", len(metrics), metrics)
	}
	byKey := make(map[string]Metric)
	for _, m := range metrics {
		byKey[m.Key] = m
	}
	ns, ok := byKey["BenchmarkDecode/quantized/workers=32/batch=1 ns/op"]
	if !ok {
		t.Fatalf("missing ns/op metric; keys = %v", keys(metrics))
	}
	if ns.Median != 123456 {
		t.Errorf("ns/op median = %v, want 123456", ns.Median)
	}
	if ns.Min != 122000 || ns.Max != 124000 {
		t.Errorf("ns/op min/max = %v/%v, want 122000/124000", ns.Min, ns.Max)
	}
	if len(ns.Samples) != 3 {
		t.Errorf("ns/op samples = %v, want 3", ns.Samples)
	}
	// The metric key is the label a later compare names; it must not include the -128 suffix
	// the go tool appends for default GOMAXPROCS.
	if strings.Contains(ns.Name, "-128") {
		t.Errorf("benchmark name kept the GOMAXPROCS suffix: %q", ns.Name)
	}
	tok, ok := byKey["BenchmarkDecode/quantized/workers=32/batch=1 tok/s"]
	if !ok {
		t.Fatalf("missing tok/s metric; keys = %v", keys(metrics))
	}
	if tok.Median != 789.5 {
		t.Errorf("tok/s median = %v, want 789.5", tok.Median)
	}
	for _, m := range metrics {
		if m.Unit == "B/op" || m.Unit == "allocs/op" {
			continue
		}
		if math.IsNaN(m.Median) {
			t.Errorf("%s median is NaN", m.Key)
		}
	}
}

func keys(ms []Metric) []string {
	out := make([]string, len(ms))
	for i, m := range ms {
		out[i] = m.Key
	}
	return out
}

func TestMediaEvenAndOdd(t *testing.T) {
	if got := median([]float64{4, 1, 3, 2}); got != 2.5 {
		t.Errorf("even median = %v, want 2.5", got)
	}
	if got := median([]float64{9, 1, 5}); got != 5 {
		t.Errorf("odd median = %v, want 5", got)
	}
}

func TestLedgerRoundTripAndIDs(t *testing.T) {
	dir := t.TempDir()
	ledger, err := openLedger(dir)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Date(2026, 12, 17, 1, 2, 3, 0, time.UTC)
	id := ledger.NewRecordID("TP8 Check", now)
	if id != "20261217-010203-tp8-check" {
		t.Fatalf("id = %q", id)
	}
	rec := Record{
		ID:        id,
		CreatedAt: now.Format(time.RFC3339),
		Kind:      "test",
		Label:     "TP8 Check",
		Command:   []string{"go", "test"},
		Tests:     TestStats{Passed: 3},
	}
	if err := ledger.Save(rec); err != nil {
		t.Fatal(err)
	}
	// A second record in the same second must get a suffix rather than overwrite.
	if got := ledger.NewRecordID("TP8 Check", now); got == id || !strings.HasSuffix(got, "-2") {
		t.Fatalf("second id = %q, want %s-2", got, id)
	}
	got, err := ledger.Load(id)
	if err != nil {
		t.Fatal(err)
	}
	if got.Tests.Passed != 3 || got.Label != "TP8 Check" {
		t.Fatalf("loaded = %+v", got)
	}
	if _, err := ledger.Load("../escape"); err == nil {
		t.Fatal("Load accepted a traversal id")
	}
	if _, err := ledger.Load("does-not-exist"); err == nil {
		t.Fatal("Load accepted a missing id")
	}
}

func TestLedgerRecordFileLayout(t *testing.T) {
	ledger, err := openLedger(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	rec := Record{ID: "a", CreatedAt: "2026-12-17T00:00:00Z", Label: "a"}
	if err := ledger.Save(rec); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(ledger.recordsDir(), "a.json")); err != nil {
		t.Fatalf("record file: %v", err)
	}
	list, err := ledger.List()
	if err != nil {
		t.Fatal(err)
	}
	if len(list) != 1 || list[0].ID != "a" {
		t.Fatalf("list = %+v", list)
	}
}

func TestFindMatchesEveryTerm(t *testing.T) {
	ledger, err := openLedger(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	records := []Record{
		{ID: "r1", CreatedAt: "2026-12-17T00:00:01Z", Label: "tp8 decode", Hypothesis: "shard kv heads", Tags: []string{"tp"}},
		{ID: "r2", CreatedAt: "2026-12-17T00:00:02Z", Label: "pp8 prefill", Hypothesis: "stage overlap"},
		{ID: "r3", CreatedAt: "2026-12-17T00:00:03Z", Label: "cpu decode", Notes: "tp8 rejected"},
	}
	for _, r := range records {
		if err := ledger.Save(r); err != nil {
			t.Fatal(err)
		}
	}
	hits, err := ledger.Find("tp8")
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 2 || hits[0].ID != "r1" || hits[1].ID != "r3" {
		t.Fatalf("find tp8 = %+v", hits)
	}
	hits, err = ledger.Find("TP8 KV")
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 1 || hits[0].ID != "r1" {
		t.Fatalf("find TP8 KV = %+v", hits)
	}
	hits, err = ledger.Find("no-such-term")
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 0 {
		t.Fatalf("find missing term = %+v", hits)
	}
}

func recordWithSample(id string, medianVal float64) Record {
	return Record{
		ID:          id,
		CreatedAt:   "2026-12-17T00:00:00Z",
		Command:     []string{"go", "test", "-bench", "X"},
		Environment: Environment{GPUAvailable: true, GPUs: []GPU{{Name: "A100"}}},
		Metrics: []Metric{{
			Key: "X tok/s", Name: "X", Unit: "tok/s",
			Samples: []float64{medianVal, medianVal, medianVal},
			Median:  medianVal, Min: medianVal, Max: medianVal,
		}},
	}
}

func TestCompare(t *testing.T) {
	base := recordWithSample("base", 100)
	cases := []struct {
		name      string
		candidate Record
		direction string
		minGain   float64
		verdict   ComparisonVerdict
	}{
		{"maximize pass", recordWithSample("c", 110), "maximize", 0.05, VerdictPass},
		{"maximize below gain", recordWithSample("c", 102), "maximize", 0.05, VerdictFail},
		{"maximize inferior", recordWithSample("c", 90), "maximize", 0, VerdictFail},
		{"minimize pass", recordWithSample("c", 90), "minimize", 0.05, VerdictPass},
		{"minimize inferior", recordWithSample("c", 110), "minimize", 0, VerdictFail},
		{"unknown direction", recordWithSample("c", 110), "sideways", 0, VerdictInconclusive},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := compareRecords(base, tc.candidate, "X tok/s", tc.direction, tc.minGain)
			if got.Verdict != tc.verdict {
				t.Fatalf("verdict = %s (%s), want %s", got.Verdict, got.Reason, tc.verdict)
			}
		})
	}
}

func TestCompareRejectsMismatchedConditions(t *testing.T) {
	base := recordWithSample("base", 100)
	cand := recordWithSample("c", 120)
	cand.Command = []string{"go", "test", "-bench", "Y"}
	got := compareRecords(base, cand, "X tok/s", "maximize", 0)
	if got.Verdict != VerdictInconclusive {
		t.Fatalf("verdict = %s, want INCONCLUSIVE; warnings = %v", got.Verdict, got.Warnings)
	}
	if len(got.Warnings) == 0 {
		t.Fatal("mismatched command produced no warning")
	}

	cand2 := recordWithSample("c2", 120)
	cand2.Environment.GPUs = []GPU{{Name: "H100"}}
	got = compareRecords(base, cand2, "X tok/s", "maximize", 0)
	if got.Verdict != VerdictInconclusive {
		t.Fatalf("different GPU verdict = %s, want INCONCLUSIVE", got.Verdict)
	}
}

func TestCompareMissingMetric(t *testing.T) {
	base := recordWithSample("base", 100)
	cand := recordWithSample("c", 110)
	got := compareRecords(base, cand, "Y tok/s", "maximize", 0)
	if got.Verdict != VerdictInconclusive || !strings.Contains(got.Reason, "not present") {
		t.Fatalf("missing metric = %+v", got)
	}
}

func TestCompareNeedsSamplesAndSpread(t *testing.T) {
	base := recordWithSample("base", 100)
	one := recordWithSample("c", 120)
	one.Metrics[0].Samples = []float64{120}
	got := compareRecords(base, one, "X tok/s", "maximize", 0)
	if got.Verdict != VerdictInconclusive || !strings.Contains(got.Reason, "samples") {
		t.Fatalf("single-sample verdict = %s (%s), want INCONCLUSIVE", got.Verdict, got.Reason)
	}

	noisy := recordWithSample("c", 120)
	noisy.Metrics[0] = Metric{
		Key: "X tok/s", Name: "X", Unit: "tok/s",
		Samples: []float64{90, 120, 150}, Median: 120, Min: 90, Max: 150,
	}
	got = compareRecords(base, noisy, "X tok/s", "maximize", 0)
	if got.Verdict != VerdictInconclusive || !strings.Contains(got.Reason, "spread") {
		t.Fatalf("noisy verdict = %s (%s), want INCONCLUSIVE", got.Verdict, got.Reason)
	}
}

func TestIdleGPUError(t *testing.T) {
	gpus := []GPU{
		{Index: 0, Name: "A100", MemoryUsed: 0, Utilization: 0},
		{Index: 1, Name: "A100", MemoryUsed: 100, Utilization: 0},
		{Index: 2, Name: "A100", MemoryUsed: 0, Utilization: 50},
	}
	if msg := IdleGPUError(gpus, 1); msg != "" {
		t.Fatal("one idle card out of three should satisfy need=1")
	}
	msg := IdleGPUError(gpus, 2)
	if msg == "" {
		t.Fatal("only one idle card should not satisfy need=2")
	}
	for _, want := range []string{"need 2", "have 1", "1(100MiB,0%)", "2(0MiB,50%)"} {
		if !strings.Contains(msg, want) {
			t.Errorf("message %q missing %q", msg, want)
		}
	}
	if msg := IdleGPUError(gpus, 0); msg != "" {
		t.Errorf("need=0 returned %q", msg)
	}
}

func TestParseSkipsNoBenchmarkSuffix(t *testing.T) {
	text := "--- PASS: TestOnly\nBenchmarkSolo-8   1  10.0 ns/op\n"
	stats, metrics := parseGoTestOutput(text)
	if stats.Passed != 1 || len(metrics) != 1 {
		t.Fatalf("stats=%+v metrics=%+v", stats, metrics)
	}
	if metrics[0].Name != "BenchmarkSolo" {
		t.Fatalf("name = %q, want BenchmarkSolo", metrics[0].Name)
	}
}

// TestLedgerRefusesOverwrite pins the immutability contract: saving a second record under an
// existing id fails, leaves the original bytes intact, and a traversal id is rejected before any
// file is written.
func TestLedgerRefusesOverwrite(t *testing.T) {
	ledger, err := openLedger(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	first := Record{ID: "keep", CreatedAt: "2026-12-17T00:00:00Z", Label: "first"}
	if err := ledger.Save(first); err != nil {
		t.Fatal(err)
	}
	before, err := os.ReadFile(ledger.recordPath("keep"))
	if err != nil {
		t.Fatal(err)
	}
	second := first
	second.Label = "second"
	if err := ledger.Save(second); err == nil || !strings.Contains(err.Error(), "already exists") {
		t.Fatalf("overwrite error = %v, want already exists", err)
	}
	after, err := os.ReadFile(ledger.recordPath("keep"))
	if err != nil {
		t.Fatal(err)
	}
	if string(before) != string(after) {
		t.Fatal("existing record bytes changed after a refused overwrite")
	}
	for _, bad := range []string{"", "../escape", "a/b", ".."} {
		if err := ledger.Save(Record{ID: bad}); err == nil || !strings.Contains(err.Error(), "invalid record id") {
			t.Errorf("Save(%q) error = %v, want invalid record id", bad, err)
		}
	}
}

// TestParseDeviceList checks the explicit GPU list: spaces and duplicates are handled, and an
// empty, negative or non-numeric entry is an error rather than a silently shorter list.
func TestParseDeviceList(t *testing.T) {
	got, err := ParseDeviceList(" 2, 0,2, 5 ")
	if err != nil {
		t.Fatalf("ParseDeviceList: %v", err)
	}
	if len(got) != 3 || got[0] != 2 || got[1] != 0 || got[2] != 5 {
		t.Fatalf("ParseDeviceList = %v, want [2 0 5]", got)
	}
	if got, err := ParseDeviceList(""); err != nil || len(got) != 0 {
		t.Fatalf("empty list = %v, %v; want nil, nil", got, err)
	}
	for _, spec := range []string{"0,,1", "-1", "x", "1,"} {
		if _, err := ParseDeviceList(spec); err == nil {
			t.Errorf("ParseDeviceList(%q) succeeded, want an error", spec)
		}
	}
}

// TestIdleDeviceError checks the per-index preflight: a missing card and a busy card are named
// separately, and a list where every index is idle passes.
func TestIdleDeviceError(t *testing.T) {
	gpus := []GPU{
		{Index: 0, Name: "A100", MemoryUsed: 0, Utilization: 0},
		{Index: 1, Name: "A100", MemoryUsed: 1024, Utilization: 0},
		{Index: 2, Name: "A100", MemoryUsed: 0, Utilization: 77},
	}
	if msg := IdleDeviceError(gpus, []int{0}); msg != "" {
		t.Fatalf("idle device 0 reported %q", msg)
	}
	msg := IdleDeviceError(gpus, []int{0, 1, 2, 7})
	for _, want := range []string{"required GPU(s) 0,1,2,7", "missing 7", "1(1024MiB,0%)", "2(0MiB,77%)"} {
		if !strings.Contains(msg, want) {
			t.Errorf("message %q missing %q", msg, want)
		}
	}
	if msg := IdleDeviceError(gpus, nil); msg != "" {
		t.Errorf("empty index list reported %q", msg)
	}
}

// TestCompareFlagsBusyGPUsAndModelMismatch covers the preflight-era comparability guards: a
// record captured while a card was busy, or against a different checkpoint fingerprint, must not
// become a PASS even when the numbers look better.
func TestCompareFlagsBusyGPUsAndModelMismatch(t *testing.T) {
	base := recordWithSample("base", 100)
	base.Environment.Models = []ModelFile{{Env: "MODEL", Path: "/models/a.gguf", Size: 10, Hash: "aaaa"}}
	busy := recordWithSample("busy", 120)
	busy.Environment.Models = base.Environment.Models
	busy.Environment.GPUs = []GPU{{Name: "A100", MemoryUsed: 2048}}
	got := compareRecords(base, busy, "X tok/s", "maximize", 0)
	if got.Verdict != VerdictInconclusive || !containsWarning(got.Warnings, "busy GPUs") {
		t.Fatalf("busy-GPU verdict = %s, warnings = %v", got.Verdict, got.Warnings)
	}

	moved := recordWithSample("moved", 120)
	moved.Environment.Models = []ModelFile{{Env: "MODEL", Path: "/elsewhere/a.gguf", Size: 10, Hash: "aaaa"}}
	if got := compareRecords(base, moved, "X tok/s", "maximize", 0); got.Verdict != VerdictPass {
		t.Fatalf("same hash at a different path should stay comparable: %s (%s)", got.Verdict, got.Reason)
	}
	other := recordWithSample("other", 120)
	other.Environment.Models = []ModelFile{{Env: "MODEL", Path: "/models/a.gguf", Size: 10, Hash: "bbbb"}}
	got = compareRecords(base, other, "X tok/s", "maximize", 0)
	if got.Verdict != VerdictInconclusive || !containsWarning(got.Warnings, "model checkpoints differ") {
		t.Fatalf("model-mismatch verdict = %s, warnings = %v", got.Verdict, got.Warnings)
	}
}

func containsWarning(warnings []string, want string) bool {
	for _, w := range warnings {
		if strings.Contains(w, want) {
			return true
		}
	}
	return false
}

// TestCommandEnvAssignments covers the documented `env KEY=VALUE ... command` form: leading
// assignments are captured, an option or the command itself stops the parse, and a plain
// command returns nothing.
func TestCommandEnvAssignments(t *testing.T) {
	got := CommandEnvAssignments([]string{"env", "CGO_ENABLED=0", "MODEL=/tmp/a.gguf", "ORBIX_EP_RANKS=4", "go", "test", "MODEL=late"})
	if got["CGO_ENABLED"] != "0" || got["MODEL"] != "/tmp/a.gguf" || got["ORBIX_EP_RANKS"] != "4" {
		t.Fatalf("assignments = %v", got)
	}
	if _, ok := got["late"]; ok {
		t.Fatalf("assignments leaked past the command: %v", got)
	}
	if got := CommandEnvAssignments([]string{"go", "test"}); len(got) != 0 {
		t.Fatalf("plain command produced %v", got)
	}
	if got := CommandEnvAssignments([]string{"env", "-i", "MODEL=/tmp/a.gguf", "go", "test"}); len(got) != 0 {
		t.Fatalf("env option produced %v", got)
	}
}

// TestMergeCommandEnvCapturesWrappedSettings pins the gap the earlier records had: the documented
// commands pass MODEL and ORBIX_* through an `env` wrapper, so the record must see those values
// and hash the checkpoint even though the rsi process never inherited them.
func TestMergeCommandEnvCapturesWrappedSettings(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path, []byte("checkpoint bytes"), 0o600); err != nil {
		t.Fatal(err)
	}
	env := Environment{Env: map[string]string{"CGO_ENABLED": "0"}}
	merged := MergeCommandEnv(env, []string{"env", "MODEL=" + path, "ORBIX_BENCH_BATCH=8", "go", "test"})
	if merged.Env["MODEL"] != path || merged.Env["ORBIX_BENCH_BATCH"] != "8" {
		t.Fatalf("merged env = %v", merged.Env)
	}
	if _, leaked := merged.Env["go"]; leaked {
		t.Fatalf("merged env captured the command: %v", merged.Env)
	}
	if len(merged.Models) != 1 || merged.Models[0].Env != "MODEL" || merged.Models[0].Hash == "" || merged.Models[0].Size != int64(len("checkpoint bytes")) {
		t.Fatalf("models = %+v", merged.Models)
	}
	if env.Env["MODEL"] != "" {
		t.Fatalf("MergeCommandEnv mutated its input: %v", env.Env)
	}
}
