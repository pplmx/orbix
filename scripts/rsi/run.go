package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"time"
)

type runOptions struct {
	label          string
	hypothesis     string
	notes          string
	tags           []string
	kind           string
	ledgerDir      string
	timeoutMinutes int
	command        []string
}

// executeRun runs one experiment, writes its record and logs, and returns the command's exit code
// together with the record id. A failing command is still a recorded result: the experiment's
// verdict is the record, not the process exit alone.
func executeRun(opts runOptions) (string, int, error) {
	if opts.label == "" {
		return "", 2, fmt.Errorf("rsi run: --label is required")
	}
	if len(opts.command) == 0 {
		return "", 2, fmt.Errorf("rsi run: a command is required after --")
	}
	if opts.kind == "" {
		opts.kind = "experiment"
	}
	switch opts.kind {
	case "test", "benchmark", "experiment":
	default:
		return "", 2, fmt.Errorf("rsi run: --kind must be test, benchmark or experiment, got %q", opts.kind)
	}
	ledger, err := openLedger(opts.ledgerDir)
	if err != nil {
		return "", 1, err
	}
	if err := ensureDir(ledger.recordsDir()); err != nil {
		return "", 1, err
	}
	now := time.Now().UTC()
	id := ledger.NewRecordID(opts.label, now)
	stdoutPath := filepath.Join(ledger.recordsDir(), id+".stdout.log")
	stderrPath := filepath.Join(ledger.recordsDir(), id+".stderr.log")
	stdoutFile, err := os.Create(stdoutPath)
	if err != nil {
		return "", 1, fmt.Errorf("rsi run: create stdout log: %w", err)
	}
	defer func() { _ = stdoutFile.Close() }()
	stderrFile, err := os.Create(stderrPath)
	if err != nil {
		return "", 1, fmt.Errorf("rsi run: create stderr log: %w", err)
	}
	defer func() { _ = stderrFile.Close() }()

	cwd, err := os.Getwd()
	if err != nil {
		return "", 1, fmt.Errorf("rsi run: getwd: %w", err)
	}
	env := MergeCommandEnv(ProbeEnvironment(context.Background(), cwd, true), opts.command)

	timeout := time.Duration(opts.timeoutMinutes) * time.Minute
	ctx := context.Background()
	var cancel context.CancelFunc
	if timeout > 0 {
		ctx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}
	cmd := exec.CommandContext(ctx, opts.command[0], opts.command[1:]...)
	cmd.Dir = cwd
	cmd.Stdout = io.MultiWriter(os.Stdout, stdoutFile)
	cmd.Stderr = io.MultiWriter(os.Stderr, stderrFile)

	started := time.Now()
	runErr := cmd.Run()
	duration := time.Since(started)

	timedOut := errors.Is(ctx.Err(), context.DeadlineExceeded)
	exitCode := 0
	if runErr != nil {
		var exitErr *exec.ExitError
		switch {
		case errors.As(runErr, &exitErr):
			exitCode = exitErr.ExitCode()
		case timedOut:
			exitCode = 124
		default:
			exitCode = 1
			fmt.Fprintf(os.Stderr, "rsi run: start command: %v\n", runErr)
		}
	}
	if timedOut && exitCode == 0 {
		exitCode = 124
	}

	stdoutText, _ := os.ReadFile(stdoutPath)
	stderrText, _ := os.ReadFile(stderrPath)
	// The record keeps a bounded tail for a reader scanning JSON; the full logs stay on disk.
	combined := string(stdoutText) + "\n" + string(stderrText)
	if len(combined) > 8000 {
		combined = combined[len(combined)-8000:]
	}
	tests, metrics := parseGoTestOutput(string(stdoutText) + "\n" + string(stderrText))

	rec := Record{
		ID:          id,
		CreatedAt:   now.Format(time.RFC3339),
		Kind:        opts.kind,
		Label:       opts.label,
		Hypothesis:  opts.hypothesis,
		Notes:       opts.notes,
		Tags:        opts.tags,
		Command:     append([]string(nil), opts.command...),
		Cwd:         cwd,
		DurationMs:  duration.Milliseconds(),
		ExitCode:    exitCode,
		TimedOut:    timedOut,
		Environment: env,
		Tests:       tests,
		Metrics:     metrics,
		StdoutLog:   stdoutPath,
		StderrLog:   stderrPath,
		OutputTail:  combined,
	}
	if err := ledger.Save(rec); err != nil {
		return "", 1, err
	}
	fmt.Printf("rsi: recorded %s (%s) in %s\n", id, ledger.recordPath(id), ledger.Dir)
	return id, exitCode, nil
}
