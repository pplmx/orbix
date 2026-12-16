package main

import (
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// TestStats summarizes the PASS/FAIL/SKIP lines of a go test -v run.
type TestStats struct {
	Passed       int      `json:"passed"`
	Failed       int      `json:"failed"`
	Skipped      int      `json:"skipped"`
	PassedNames  []string `json:"passed_names,omitempty"`
	FailedNames  []string `json:"failed_names,omitempty"`
	SkippedNames []string `json:"skipped_names,omitempty"`
}

// Metric aggregates repeated samples of one benchmark unit. Key is "<benchmark> <unit>" and is
// what compare --metric names; the samples are the runs' raw values so a reader can recompute.
type Metric struct {
	Key     string    `json:"key"`
	Name    string    `json:"name"`
	Unit    string    `json:"unit"`
	Samples []float64 `json:"samples"`
	Median  float64   `json:"median"`
	Min     float64   `json:"min"`
	Max     float64   `json:"max"`
}

var (
	testStatusLine  = regexp.MustCompile(`^\s*--- (PASS|FAIL|SKIP): (\S+)`)
	benchmarkSuffix = regexp.MustCompile(`-\d+$`)
)

// parseGoTestOutput extracts verbose test statuses and go test -bench metrics from a combined
// stdout/stderr log. Lines that match neither pattern are ignored rather than treated as errors:
// tests print arbitrary prose next to their status lines.
func parseGoTestOutput(text string) (TestStats, []Metric) {
	var stats TestStats
	type agg struct {
		name    string
		unit    string
		samples []float64
	}
	var order []string
	byKey := make(map[string]*agg)
	for _, line := range strings.Split(text, "\n") {
		if m := testStatusLine.FindStringSubmatch(line); m != nil {
			name := m[2]
			switch m[1] {
			case "PASS":
				stats.Passed++
				stats.PassedNames = append(stats.PassedNames, name)
			case "FAIL":
				stats.Failed++
				stats.FailedNames = append(stats.FailedNames, name)
			case "SKIP":
				stats.Skipped++
				stats.SkippedNames = append(stats.SkippedNames, name)
			}
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 4 || !strings.HasPrefix(fields[0], "Benchmark") {
			continue
		}
		if _, err := strconv.Atoi(fields[1]); err != nil {
			continue
		}
		name := benchmarkSuffix.ReplaceAllString(fields[0], "")
		for i := 2; i+1 < len(fields); i += 2 {
			value, err := strconv.ParseFloat(fields[i], 64)
			if err != nil {
				break
			}
			unit := fields[i+1]
			if unit == "" || strings.HasPrefix(unit, "-") {
				break
			}
			key := name + " " + unit
			a, ok := byKey[key]
			if !ok {
				a = &agg{name: name, unit: unit}
				byKey[key] = a
				order = append(order, key)
			}
			a.samples = append(a.samples, value)
		}
	}
	sort.Strings(order)
	metrics := make([]Metric, 0, len(order))
	for _, key := range order {
		a := byKey[key]
		// Samples keep run order: the first run of a session reads lower than the rest
		// (docs/performance.md), and sorting here would hide that from a reader.
		sorted := append([]float64(nil), a.samples...)
		sort.Float64s(sorted)
		m := Metric{Key: key, Name: a.name, Unit: a.unit, Samples: a.samples}
		m.Min = sorted[0]
		m.Max = sorted[len(sorted)-1]
		m.Median = medianSorted(sorted)
		metrics = append(metrics, m)
	}
	return stats, metrics
}

func medianSorted(sortedSamples []float64) float64 {
	n := len(sortedSamples)
	if n == 0 {
		return math.NaN()
	}
	if n%2 == 1 {
		return sortedSamples[n/2]
	}
	return (sortedSamples[n/2-1] + sortedSamples[n/2]) / 2
}

func median(samples []float64) float64 {
	cp := append([]float64(nil), samples...)
	sort.Float64s(cp)
	return medianSorted(cp)
}
