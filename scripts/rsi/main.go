// Command rsi is Orbix's local RSI ledger: it records local GPU verification and benchmark runs
// as immutable JSON records, compares two records on one metric, and searches prior results so
// the next experiment builds on them instead of repeating them.
//
// It is a local tool, not part of the Orbix binary, and lives under scripts/ like the other
// cross-check tools. Typical uses:
//
//	go run ./scripts/rsi preflight --require-idle-gpus 8
//	go run ./scripts/rsi run --label tp8-check --kind test -- go test -count=1 -v ./internal/llama
//	go run ./scripts/rsi list
//	go run ./scripts/rsi find "tp8"
//	go run ./scripts/rsi compare <baseline-id> <candidate-id> --metric "BenchmarkTensorParallel/tp8/batch=8 tok/s" --direction maximize --min-gain 0.05
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"
)

func main() {
	os.Exit(runMain(os.Args[1:], os.Stdout, os.Stderr))
}

func runMain(args []string, stdout, stderr *os.File) int {
	if len(args) == 0 {
		printUsage(stderr)
		return 2
	}
	switch args[0] {
	case "preflight":
		return cmdPreflight(args[1:], stdout, stderr)
	case "run":
		return cmdRun(args[1:], stdout, stderr)
	case "list":
		return cmdList(args[1:], stdout, stderr)
	case "show":
		return cmdShow(args[1:], stdout, stderr)
	case "find":
		return cmdFind(args[1:], stdout, stderr)
	case "compare":
		return cmdCompare(args[1:], stdout, stderr)
	case "-h", "--help", "help":
		printUsage(stdout)
		return 0
	default:
		_, _ = fmt.Fprintf(stderr, "rsi: unknown command %q\n", args[0])
		printUsage(stderr)
		return 2
	}
}

func printUsage(w *os.File) {
	_, _ = fmt.Fprintf(w, `rsi - local experiment ledger for Orbix

Usage:
  rsi preflight [--ledger dir] [--require-idle-gpus N] [--require-idle-devices LIST] [--models] [--quiet]
  rsi run --label NAME [--kind test|benchmark|experiment] [--hypothesis TEXT]
          [--notes TEXT] [--tag TAG ...] [--ledger dir] [--timeout-minutes N]
          -- COMMAND [ARGS...]
  rsi list [--ledger dir] [--kind KIND] [--tag TAG] [--json]
  rsi show ID [--ledger dir] [--json]
  rsi find QUERY [--ledger dir] [--json]
  rsi compare BASELINE_ID CANDIDATE_ID --metric KEY [--direction maximize|minimize]
          [--min-gain FRACTION] [--ledger dir] [--json] [--require-pass]

The default ledger is .cache/rsi (ignored by git). Records are immutable JSON under
<ledger>/records with stdout and stderr logs beside them.
`)
}

func defaultLedgerDir() string {
	if v := os.Getenv("RSI_LEDGER"); v != "" {
		return v
	}
	return ".cache/rsi"
}

// multiFlag collects repeated --tag values.
type multiFlag []string

func (m *multiFlag) String() string { return strings.Join(*m, ",") }
func (m *multiFlag) Set(v string) error {
	if v == "" {
		return errors.New("empty tag")
	}
	*m = append(*m, v)
	return nil
}

func cmdPreflight(args []string, stdout, stderr *os.File) int {
	fs := flag.NewFlagSet("preflight", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ledgerDir := fs.String("ledger", defaultLedgerDir(), "ledger directory")
	requireIdle := fs.Int("require-idle-gpus", 0, "fail unless at least N GPUs are idle")
	requireDevices := fs.String("require-idle-devices", "", "fail unless these comma-separated GPU indices are idle")
	withModels := fs.Bool("models", false, "hash configured model checkpoints")
	quiet := fs.Bool("quiet", false, "suppress the JSON environment on stdout")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	indices, err := ParseDeviceList(*requireDevices)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "rsi preflight: --require-idle-devices: %v\n", err)
		return 2
	}
	if _, err := openLedger(*ledgerDir); err != nil {
		_, _ = fmt.Fprintf(stderr, "rsi preflight: %v\n", err)
		return 1
	}
	cwd, err := os.Getwd()
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "rsi preflight: %v\n", err)
		return 1
	}
	env := ProbeEnvironment(context.Background(), cwd, *withModels)
	if !*quiet {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(env); err != nil {
			_, _ = fmt.Fprintf(stderr, "rsi preflight: %v\n", err)
			return 1
		}
	}
	if env.GPUAvailable {
		if msg := IdleGPUError(env.GPUs, *requireIdle); msg != "" {
			_, _ = fmt.Fprintf(stderr, "rsi preflight: %s\n", msg)
			return 1
		}
		if msg := IdleDeviceError(env.GPUs, indices); msg != "" {
			_, _ = fmt.Fprintf(stderr, "rsi preflight: %s\n", msg)
			return 1
		}
	} else if *requireIdle > 0 || len(indices) > 0 {
		_, _ = fmt.Fprintf(stderr, "rsi preflight: no GPU available (%s)\n", env.GPUError)
		return 1
	}
	return 0
}
