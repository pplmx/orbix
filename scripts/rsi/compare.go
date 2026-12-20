package main

import (
	"fmt"
	"math"
)

// ComparisonVerdict is the conclusion of comparing a candidate against a baseline on one metric.
// PASS means the candidate is better by at least the requested gain and the two records are
// comparable; INCONCLUSIVE means the records differ in conditions or a metric is missing, so the
// number cannot be called a win; FAIL means the candidate did not clear the gain.
type ComparisonVerdict string

const (
	VerdictPass         ComparisonVerdict = "PASS"
	VerdictFail         ComparisonVerdict = "FAIL"
	VerdictInconclusive ComparisonVerdict = "INCONCLUSIVE"
)

// Comparison is the machine-readable result of compare.
type Comparison struct {
	BaselineID   string            `json:"baseline_id"`
	CandidateID  string            `json:"candidate_id"`
	Metric       string            `json:"metric"`
	Direction    string            `json:"direction"`
	MinGain      float64           `json:"min_gain"`
	Baseline     float64           `json:"baseline_median"`
	Candidate    float64           `json:"candidate_median"`
	Delta        float64           `json:"delta"`
	RelativeGain float64           `json:"relative_gain"`
	Verdict      ComparisonVerdict `json:"verdict"`
	Reason       string            `json:"reason"`
	Warnings     []string          `json:"warnings,omitempty"`
}

func findMetric(rec Record, key string) (Metric, bool) {
	for _, m := range rec.Metrics {
		if m.Key == key {
			return m, true
		}
	}
	return Metric{}, false
}

// compareRecords compares one metric across two records. It refuses to call a result PASS when the
// records are missing the metric or were taken under different GPU sets/commands: a faster number
// from a cold card or another workload is not a candidate win.
func compareRecords(baseline, candidate Record, metricKey, direction string, minGain float64) Comparison {
	cmp := Comparison{
		BaselineID:  baseline.ID,
		CandidateID: candidate.ID,
		Metric:      metricKey,
		Direction:   direction,
		MinGain:     minGain,
	}
	bm, okB := findMetric(baseline, metricKey)
	cm, okC := findMetric(candidate, metricKey)
	if !okB || !okC {
		cmp.Verdict = VerdictInconclusive
		missing := metricKey
		if !okB {
			missing = "baseline " + metricKey
		}
		if !okC {
			missing = "candidate " + metricKey
		}
		cmp.Reason = fmt.Sprintf("metric %s not present", missing)
		return cmp
	}
	cmp.Baseline = bm.Median
	cmp.Candidate = cm.Median
	cmp.Delta = cm.Median - bm.Median
	if bm.Median == 0 {
		cmp.Verdict = VerdictInconclusive
		cmp.Reason = "baseline median is zero, relative gain is undefined"
		return cmp
	}
	cmp.RelativeGain = (cm.Median - bm.Median) / math.Abs(bm.Median)
	if len(bm.Samples) < 2 || len(cm.Samples) < 2 {
		cmp.Verdict = VerdictInconclusive
		cmp.Reason = fmt.Sprintf("fewer than two samples (baseline n=%d, candidate n=%d); rerun with -count=3",
			len(bm.Samples), len(cm.Samples))
		return cmp
	}

	var warnings []string
	if baseline.Environment.GPUAvailable != candidate.Environment.GPUAvailable {
		warnings = append(warnings, "GPU availability differs between records")
	}
	if !sameGPUModel(baseline, candidate) {
		warnings = append(warnings, "GPU model set differs between records")
	}
	if !gpusIdleAtStart(baseline.Environment) || !gpusIdleAtStart(candidate.Environment) {
		warnings = append(warnings, "a record was taken with busy GPUs")
	}
	if !sameModelFiles(baseline.Environment.Models, candidate.Environment.Models) {
		warnings = append(warnings, "model checkpoints differ between records")
	}
	if len(baseline.Command) != len(candidate.Command) {
		warnings = append(warnings, "command differs between records; metrics may not be comparable")
	} else {
		for i := range baseline.Command {
			if baseline.Command[i] != candidate.Command[i] {
				warnings = append(warnings, "command differs between records; metrics may not be comparable")
				break
			}
		}
	}
	if baseline.Environment.GitDirty || candidate.Environment.GitDirty {
		warnings = append(warnings, "a record was taken with a dirty working tree")
	}
	cmp.Warnings = warnings

	better := false
	switch direction {
	case "maximize":
		better = cm.Median > bm.Median
	case "minimize":
		better = cm.Median < bm.Median
	default:
		cmp.Verdict = VerdictInconclusive
		cmp.Reason = fmt.Sprintf("unknown direction %q", direction)
		return cmp
	}
	if !better {
		cmp.Verdict = VerdictFail
		cmp.Reason = fmt.Sprintf("candidate %.6g is not better than baseline %.6g (%s)", cm.Median, bm.Median, direction)
		return cmp
	}
	gain := cmp.RelativeGain
	if direction == "minimize" {
		gain = -gain
	}
	if gain < minGain {
		cmp.Verdict = VerdictFail
		cmp.Reason = fmt.Sprintf("gain %.4f is below the required %.4f", gain, minGain)
		return cmp
	}
	// A delta smaller than the observed spread is not evidence of a change. With two or three
	// samples the spread is a crude noise floor, but it is the one the record actually carries;
	// the gate exists so a single noisy run cannot be recorded as a win.
	spread := math.Max(bm.Max-bm.Min, cm.Max-cm.Min)
	if math.Abs(cmp.Delta) <= spread {
		cmp.Verdict = VerdictInconclusive
		cmp.Reason = fmt.Sprintf("delta %.6g is within observed spread %.6g; add samples or widen the workload",
			cmp.Delta, spread)
		return cmp
	}
	if len(warnings) > 0 {
		cmp.Verdict = VerdictInconclusive
		cmp.Reason = "candidate improved but records are not directly comparable: " + warnings[0]
		return cmp
	}
	cmp.Verdict = VerdictPass
	cmp.Reason = fmt.Sprintf("candidate improved by %.2f%% against baseline", gain*100)
	return cmp
}

func sameGPUModel(a, b Record) bool {
	if len(a.Environment.GPUs) != len(b.Environment.GPUs) {
		return false
	}
	for i := range a.Environment.GPUs {
		if a.Environment.GPUs[i].Name != b.Environment.GPUs[i].Name {
			return false
		}
	}
	return true
}

// gpusIdleAtStart reports whether every card in the record's opening sample had zero memory and
// zero utilization. Preflight now refuses to start a GPU run on a busy card, but legacy records
// may predate that check and must not be compared as if the machine had been idle. A record with
// no GPU availability (no nvidia-smi) has no busy card to report.
func gpusIdleAtStart(env Environment) bool {
	if !env.GPUAvailable {
		return true
	}
	for _, g := range env.GPUs {
		if g.MemoryUsed != 0 || g.Utilization != 0 {
			return false
		}
	}
	return true
}

// sameModelFiles compares the checkpoint fingerprints two records saw. Empty metadata on both
// sides is comparable (legacy records); differing environments, sizes or SHA-256 digests are not.
// When both hashes are present they are compared instead of paths, so the same checkpoint at two
// local paths is not mistaken for a mismatch.
func sameModelFiles(a, b []ModelFile) bool {
	if len(a) == 0 && len(b) == 0 {
		return true
	}
	if len(a) != len(b) {
		return false
	}
	byEnv := make(map[string]ModelFile, len(b))
	for _, m := range b {
		byEnv[m.Env] = m
	}
	for _, left := range a {
		right, ok := byEnv[left.Env]
		if !ok {
			return false
		}
		if left.Hash != "" && right.Hash != "" {
			if left.Hash != right.Hash {
				return false
			}
			continue
		}
		if left.Path != right.Path || left.Size != right.Size {
			return false
		}
	}
	return true
}
