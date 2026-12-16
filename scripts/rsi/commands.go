package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"
	"text/tabwriter"
)

func encodeJSON(w *os.File, v any) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}

func cmdRun(args []string, stdout, stderr *os.File) int {
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	fs.SetOutput(stderr)
	label := fs.String("label", "", "short experiment name (required)")
	kind := fs.String("kind", "experiment", "test, benchmark or experiment")
	hypothesis := fs.String("hypothesis", "", "what change and why")
	notes := fs.String("notes", "", "free-form notes")
	var tags multiFlag
	fs.Var(&tags, "tag", "tag (repeatable)")
	ledgerDir := fs.String("ledger", defaultLedgerDir(), "ledger directory")
	timeout := fs.Int("timeout-minutes", 0, "kill the command after N minutes (0 = no limit)")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	cmdArgs := fs.Args()
	if len(cmdArgs) == 0 {
		_, _ = fmt.Fprintln(stderr, "rsi run: a command is required after --")
		return 2
	}
	if cmdArgs[0] == "--" {
		cmdArgs = cmdArgs[1:]
	}
	id, code, err := executeRun(runOptions{
		label:          *label,
		hypothesis:     *hypothesis,
		notes:          *notes,
		tags:           tags,
		kind:           *kind,
		ledgerDir:      *ledgerDir,
		timeoutMinutes: *timeout,
		command:        cmdArgs,
	})
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	_ = id
	return code
}

func cmdList(args []string, stdout, stderr *os.File) int {
	fs := flag.NewFlagSet("list", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ledgerDir := fs.String("ledger", defaultLedgerDir(), "ledger directory")
	kind := fs.String("kind", "", "only this kind")
	tag := fs.String("tag", "", "only records with this tag")
	asJSON := fs.Bool("json", false, "print JSON")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	ledger, err := openLedger(*ledgerDir)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "rsi list: %v\n", err)
		return 1
	}
	records, err := ledger.List()
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "rsi list: %v\n", err)
		return 1
	}
	var filtered []Record
	for _, r := range records {
		if *kind != "" && r.Kind != *kind {
			continue
		}
		if *tag != "" && !hasTag(r, *tag) {
			continue
		}
		filtered = append(filtered, r)
	}
	if *asJSON {
		if err := encodeJSON(stdout, filtered); err != nil {
			_, _ = fmt.Fprintf(stderr, "rsi list: %v\n", err)
			return 1
		}
		return 0
	}
	if len(filtered) == 0 {
		_, _ = fmt.Fprintln(stdout, "no records")
		return 0
	}
	tw := tabwriter.NewWriter(stdout, 2, 4, 2, ' ', 0)
	_, _ = fmt.Fprintln(tw, "ID\tCREATED\tKIND\tLABEL\tEXIT\tTESTS\tMETRICS")
	for _, r := range filtered {
		tests := fmt.Sprintf("P%d/F%d/S%d", r.Tests.Passed, r.Tests.Failed, r.Tests.Skipped)
		metricText := ""
		if len(r.Metrics) > 0 {
			metricText = fmt.Sprintf("%s=%.6g %s", r.Metrics[0].Key, r.Metrics[0].Median, r.Metrics[0].Unit)
			if len(r.Metrics) > 1 {
				metricText += fmt.Sprintf(" (+%d)", len(r.Metrics)-1)
			}
		}
		_, _ = fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%d\t%s\t%s\n",
			r.ID, r.CreatedAt, r.Kind, r.Label, r.ExitCode, tests, metricText)
	}
	if err := tw.Flush(); err != nil {
		_, _ = fmt.Fprintf(stderr, "rsi list: %v\n", err)
		return 1
	}
	return 0
}

func hasTag(r Record, tag string) bool {
	for _, t := range r.Tags {
		if t == tag {
			return true
		}
	}
	return false
}

func cmdShow(args []string, stdout, stderr *os.File) int {
	fs := flag.NewFlagSet("show", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ledgerDir := fs.String("ledger", defaultLedgerDir(), "ledger directory")
	asJSON := fs.Bool("json", false, "print the raw record")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(stderr, "rsi show: usage: rsi show ID")
		return 2
	}
	ledger, err := openLedger(*ledgerDir)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "rsi show: %v\n", err)
		return 1
	}
	rec, err := ledger.Load(fs.Arg(0))
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	if *asJSON {
		if err := encodeJSON(stdout, rec); err != nil {
			_, _ = fmt.Fprintf(stderr, "rsi show: %v\n", err)
			return 1
		}
		return 0
	}
	_, _ = fmt.Fprintf(stdout, "id:         %s\n", rec.ID)
	_, _ = fmt.Fprintf(stdout, "created:    %s\n", rec.CreatedAt)
	_, _ = fmt.Fprintf(stdout, "kind:       %s\n", rec.Kind)
	_, _ = fmt.Fprintf(stdout, "label:      %s\n", rec.Label)
	_, _ = fmt.Fprintf(stdout, "command:    %s\n", strings.Join(rec.Command, " "))
	_, _ = fmt.Fprintf(stdout, "exit:       %d (%.2fs)\n", rec.ExitCode, float64(rec.DurationMs)/1000)
	_, _ = fmt.Fprintf(stdout, "commit:     %s %s dirty=%v\n", rec.Environment.GitCommit, rec.Environment.GitBranch, rec.Environment.GitDirty)
	if rec.Environment.GPUAvailable {
		_, _ = fmt.Fprintf(stdout, "gpus:       %d\n", len(rec.Environment.GPUs))
		for _, g := range rec.Environment.GPUs {
			_, _ = fmt.Fprintf(stdout, "  %d %s %d/%d MiB util=%d%%\n", g.Index, g.Name, g.MemoryUsed, g.MemoryTotal, g.Utilization)
		}
	} else {
		_, _ = fmt.Fprintf(stdout, "gpus:       unavailable (%s)\n", rec.Environment.GPUError)
	}
	if rec.Hypothesis != "" {
		_, _ = fmt.Fprintf(stdout, "hypothesis: %s\n", rec.Hypothesis)
	}
	if rec.Notes != "" {
		_, _ = fmt.Fprintf(stdout, "notes:      %s\n", rec.Notes)
	}
	_, _ = fmt.Fprintf(stdout, "tests:      passed=%d failed=%d skipped=%d\n", rec.Tests.Passed, rec.Tests.Failed, rec.Tests.Skipped)
	for _, name := range rec.Tests.FailedNames {
		_, _ = fmt.Fprintf(stdout, "  FAIL %s\n", name)
	}
	if len(rec.Metrics) > 0 {
		_, _ = fmt.Fprintln(stdout, "metrics:")
		for _, m := range rec.Metrics {
			_, _ = fmt.Fprintf(stdout, "  %s\n", m.Key)
			_, _ = fmt.Fprintf(stdout, "    median=%.6g min=%.6g max=%.6g n=%d samples=%v\n",
				m.Median, m.Min, m.Max, len(m.Samples), m.Samples)
		}
	}
	_, _ = fmt.Fprintf(stdout, "stdout log: %s\nstderr log: %s\n", rec.StdoutLog, rec.StderrLog)
	return 0
}

func cmdFind(args []string, stdout, stderr *os.File) int {
	fs := flag.NewFlagSet("find", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ledgerDir := fs.String("ledger", defaultLedgerDir(), "ledger directory")
	asJSON := fs.Bool("json", false, "print JSON")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() < 1 {
		_, _ = fmt.Fprintln(stderr, "rsi find: usage: rsi find QUERY")
		return 2
	}
	query := strings.Join(fs.Args(), " ")
	ledger, err := openLedger(*ledgerDir)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "rsi find: %v\n", err)
		return 1
	}
	hits, err := ledger.Find(query)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "rsi find: %v\n", err)
		return 1
	}
	if *asJSON {
		if err := encodeJSON(stdout, hits); err != nil {
			_, _ = fmt.Fprintf(stderr, "rsi find: %v\n", err)
			return 1
		}
		return 0
	}
	if len(hits) == 0 {
		_, _ = fmt.Fprintln(stdout, "no matches")
		return 0
	}
	for _, r := range hits {
		_, _ = fmt.Fprintf(stdout, "%s  [%s] %s", r.ID, r.Kind, r.Label)
		if r.Hypothesis != "" {
			_, _ = fmt.Fprintf(stdout, " - %s", r.Hypothesis)
		}
		_, _ = fmt.Fprintln(stdout)
	}
	return 0
}

func cmdCompare(args []string, stdout, stderr *os.File) int {
	fs := flag.NewFlagSet("compare", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ledgerDir := fs.String("ledger", defaultLedgerDir(), "ledger directory")
	metric := fs.String("metric", "", "metric key (required)")
	direction := fs.String("direction", "maximize", "maximize or minimize")
	minGain := fs.Float64("min-gain", 0, "minimum required relative gain, e.g. 0.05")
	asJSON := fs.Bool("json", false, "print JSON")
	requirePass := fs.Bool("require-pass", false, "exit 1 unless the verdict is PASS")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 2 {
		_, _ = fmt.Fprintln(stderr, "rsi compare: usage: rsi compare BASELINE_ID CANDIDATE_ID --metric KEY")
		return 2
	}
	if *metric == "" {
		_, _ = fmt.Fprintln(stderr, "rsi compare: --metric is required")
		return 2
	}
	if *direction != "maximize" && *direction != "minimize" {
		_, _ = fmt.Fprintf(stderr, "rsi compare: --direction must be maximize or minimize, got %q\n", *direction)
		return 2
	}
	ledger, err := openLedger(*ledgerDir)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "rsi compare: %v\n", err)
		return 1
	}
	baseline, err := ledger.Load(fs.Arg(0))
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	candidate, err := ledger.Load(fs.Arg(1))
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	cmp := compareRecords(baseline, candidate, *metric, *direction, *minGain)
	if *asJSON {
		if err := encodeJSON(stdout, cmp); err != nil {
			_, _ = fmt.Fprintf(stderr, "rsi compare: %v\n", err)
			return 1
		}
	} else {
		_, _ = fmt.Fprintf(stdout, "baseline:  %s  %s = %.6g\n", cmp.BaselineID, cmp.Metric, cmp.Baseline)
		_, _ = fmt.Fprintf(stdout, "candidate: %s  %s = %.6g\n", cmp.CandidateID, cmp.Metric, cmp.Candidate)
		_, _ = fmt.Fprintf(stdout, "delta:     %+.6g  relative %+.2f%%\n", cmp.Delta, cmp.RelativeGain*100)
		for _, w := range cmp.Warnings {
			_, _ = fmt.Fprintf(stdout, "warning:   %s\n", w)
		}
		_, _ = fmt.Fprintf(stdout, "verdict:   %s (%s)\n", cmp.Verdict, cmp.Reason)
	}
	if *requirePass && cmp.Verdict != VerdictPass {
		return 1
	}
	return 0
}
