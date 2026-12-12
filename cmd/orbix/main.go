// Command orbix is the Orbix CLI.
//
// The CLI is a thin shell around the engine packages: it parses flags, opens
// files, and prints results. Inference itself lives in the packages under
// internal/ and the public orbix package, so the same code paths are used by
// the server, the REPL, and embedded callers.
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
)

func main() {
	os.Exit(report(run(os.Args[1:]), os.Stderr))
}

// report writes the message for err and returns the status the process should exit with.
//
// It is separate from main so the mapping from an error to an exit status is testable: main
// calls os.Exit, which ends the test binary.
func report(err error, w io.Writer) int {
	if err == nil {
		return 0
	}
	// -h and -help are a request for the usage text, which the flag package has already
	// printed, not a failure. The stdlib's own ExitOnError exits 0 for exactly this case;
	// returning it as an error made every command's help exit 1 with an extra
	// "orbix: flag: help requested" line on stderr, while `orbix help` exited 0 -- so the two
	// documented ways to see help disagreed, and a script probing `orbix serve -h` to check
	// the binary read a healthy binary as a broken command.
	if errors.Is(err, flag.ErrHelp) {
		return 0
	}
	// The write is best effort for the same reason it is in chat.go: the only way it fails is
	// a closed or broken stderr, and a CLI reporting a failure has nothing left to report on
	// if the channel for reporting is gone. Exiting non-zero is what a caller can act on.
	_, _ = fmt.Fprintln(w, "orbix:", err)
	return 1
}

// run dispatches a command. It returns an error rather than exiting so tests
// can call it directly.
func run(args []string) error {
	if len(args) == 0 {
		usage()
		return nil
	}
	switch args[0] {
	case "run":
		return cmdRun(args[1:])
	case "bench":
		return cmdBench(args[1:])
	case "chat":
		return cmdChat(args[1:])
	case "serve":
		return cmdServe(args[1:])
	case "healthcheck":
		return cmdHealthcheck(args[1:])
	case "gpu-info":
		return cmdGPUInfo(args[1:])
	case "model":
		return cmdModel(args[1:])
	// The same courtesy help gets, for the other flag every CLI has. Before this,
	// `orbix --version` exited 1 with `unknown command "--version"` while `orbix --help`
	// printed the usage and exited 0, so the two conventions disagreed for no reason a user
	// could see. `-v` is accepted because that is the short form the habit reaches for.
	case "version", "-v", "--version":
		return cmdVersion(args[1:])
	case "help", "-h", "--help":
		// `orbix help <command>` has to reach that command's own help, not the top-level one.
		// It used to print the same overview for every argument, so `orbix help serve` and
		// `orbix help` were the same output and the flags were reachable only by guessing that
		// `-h` was the form that worked. The argument is turned into the command's own `-h`
		// rather than printing a second usage table here: the text is the flag package's,
		// generated from the FlagSet that parses the flags, so there is nothing to keep in step.
		if len(args) > 1 && !isHelpOnly(args[1]) {
			return helpFor(args[1])
		}
		usage()
		return nil
	default:
		return fmt.Errorf("unknown command %q, run \"orbix help\"", args[0])
	}
}

// helpFor prints the help of one command by running it with -h.
//
// Errors are not returned: `orbix help serve` is a request for text, and a command whose flags
// the help cannot be produced for is still an unknown command as far as the caller is concerned.
//
// `model` belongs in the same case as the rest. A separate case for it said the opposite -- "the
// only case that is not -h-able is model, whose help lives on the subcommand" -- and the claim was
// wrong in both directions: `model -h` works, and it prints the same text, because this branch is
// `run([]string{command, "-h"})` with command being "model" either way. Measured by folding the
// two cases into one: `help model` printed byte-identical output both times, so the second case
// was unreachable in behaviour as well as redundant in code.
func helpFor(command string) error {
	switch command {
	case "run", "chat", "serve", "bench", "healthcheck", "gpu-info", "version", "model":
		return run([]string{command, "-h"})
	case "help":
		usage()
		return nil
	default:
		return fmt.Errorf("unknown command %q, run \"orbix help\"", command)
	}
}

// isHelpOnly reports whether the argument is one of the help flags, so `orbix --help -h` still
// prints the overview rather than looking for a command called "-h".
func isHelpOnly(arg string) bool {
	return arg == "-h" || arg == "--help"
}

func usage() {
	fmt.Print(`Orbix - a pure-Go LLM inference engine.

Usage:
  orbix <command> [arguments]

Commands:
  run <prompt>           Generate text from a prompt
  chat                   Interactive REPL with conversation history
  serve                  Serve an OpenAI-compatible HTTP API
  bench                  Measure generation throughput; --suite runs every scenario
  model inspect <path>   Print GGUF metadata, tensor types, quantization
  healthcheck            Probe a running server's /healthz
  gpu-info               Print CUDA devices and the driver version
  version                Print version and build info
  help                   Print this message

Run "orbix <command> -h" for command-specific flags.
`)
}
