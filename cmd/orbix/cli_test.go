package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"

	"github.com/pplmx/orbix/internal/llama"
	"github.com/pplmx/orbix/internal/tokenize"
)

// The CLI tests drive run() directly, which keeps them free of subprocesses
// and lets them assert on stdout content rather than on exit codes alone.

func TestRunNoArgsPrintsUsage(t *testing.T) {
	out := captureStdout(t, func() {
		if err := run(nil); err != nil {
			t.Fatalf("run(nil) = %v", err)
		}
	})
	for _, want := range []string{"Usage:", "model inspect", "version"} {
		if !strings.Contains(out, want) {
			t.Errorf("usage output missing %q:\n%s", want, out)
		}
	}
}

// TestRunBareHelpPrintsUsage covers the argument count the help branch reads.
//
// `orbix help` with nothing after it prints the overview; `orbix help serve` reaches serve's own
// help. The guard is `len(args) > 1 && !isHelpOnly(args[1])`, and relaxing it to `>= 1` reads
// args[1] on a one-element slice: measured 2026-12-10, run([]string{"help"}) panicked with an
// index-out-of-range error instead of printing anything.
//
// The bare form is the one the usage text tells the reader to run, so it is worth its own case
// rather than being covered only as a side effect of a subcommand's help.
func TestRunBareHelpPrintsUsage(t *testing.T) {
	for _, args := range [][]string{{"help"}, {"-h"}, {"--help"}} {
		t.Run(strings.Join(args, " "), func(t *testing.T) {
			out := captureStdout(t, func() {
				if err := run(args); err != nil {
					t.Fatalf("run(%v) = %v", args, err)
				}
			})
			if !strings.Contains(out, "Usage:") {
				t.Errorf("run(%v) printed no usage text:\n%s", args, out)
			}
		})
	}
	// The two-argument form is TestHelpForACommandPrintsThatCommandsFlags' subject; what this test
	// adds is only that the guard tells the two apart without reading args[1] on the bare one.
}

// TestCommandHelpIsNotAFailure covers the exit status of `orbix <command> -h`.
//
// The usage text tells the reader to run exactly that to see a command's flags, and the flag
// package prints them and returns flag.ErrHelp to say "nothing went wrong, this was a request
// for help". Reporting it as an error made every one of those commands exit 1 with an extra
// "orbix: flag: help requested" line, while `orbix help` exited 0 -- two documented paths to
// the same information, disagreeing on whether asking for it succeeded.
//
// The assertion is on report's status rather than on a subprocess, because main calls
// os.Exit: the mapping is what has to be right, and testing it directly also keeps the test
// from depending on an exec.
func TestCommandHelpIsNotAFailure(t *testing.T) {
	// Every command that has its own flag set. `version` and `help` are absent because they
	// handle -h themselves and never reach the flag package; they are covered below.
	//
	// What this does not need to cover is whether the help text lists the flags the command
	// accepts: the text is flag.PrintDefaults', generated from the same FlagSet that does the
	// parsing, so the two cannot disagree unless someone stops using the package. Checked by
	// hand when this test was extended -- run 10 flags, chat 10, serve 13, bench 11, gpu-info 1, each
	// matching its own registrations plus the shared ones in flags.go -- and the only way to
	// break the property is to hand-write a usage line, which is why there is no test for it.
	commands := [][]string{
		{"run", "-h"},
		{"chat", "-h"},
		{"bench", "-h"},
		{"serve", "-h"},
		{"gpu-info", "-h"},
		{"model", "inspect", "-h"},
	}
	for _, args := range commands {
		t.Run(strings.Join(args, " "), func(t *testing.T) {
			var stderr bytes.Buffer
			// The flag package writes the help text itself; discard it so the test output
			// stays readable, and keep stderr only to prove nothing extra was added.
			old := os.Stderr
			devnull, err := os.Open(os.DevNull)
			if err != nil {
				t.Fatal(err)
			}
			os.Stderr = devnull
			err = run(args)
			os.Stderr = old
			_ = devnull.Close()

			if got := report(err, &stderr); got != 0 {
				t.Errorf("report(run(%v)) = %d, want 0 for a help request", args, got)
			}
			if strings.Contains(stderr.String(), "help requested") {
				t.Errorf("help request reported as an error: %q", stderr.String())
			}
		})
	}

	// The half that has to keep failing: a genuine error still exits non-zero and still says
	// what went wrong, so the help case above cannot pass by mapping everything to 0.
	var stderr bytes.Buffer
	if got := report(errors.New("boom"), &stderr); got != 1 {
		t.Errorf("report(err) = %d, want 1", got)
	}
	if !strings.Contains(stderr.String(), "boom") {
		t.Errorf("error message not written to stderr: %q", stderr.String())
	}
	if got := report(nil, &stderr); got != 0 {
		t.Errorf("report(nil) = %d, want 0", got)
	}
}

// TestHelpForACommandPrintsThatCommandsFlags covers `orbix help <command>`.
//
// It printed the same overview for every argument, so the only way to reach a command's flags
// was to guess that `-h` was the form that worked -- while `orbix help` advertised itself in the
// command list as the way to get help. The assertion is the flag list, not the overview: a
// command's own help names its flags and the overview does not.
func TestHelpForACommandPrintsThatCommandsFlags(t *testing.T) {
	// One flag that belongs to the command and appears in no other, so a match cannot come from
	// the overview or from another command's table.
	cases := []struct{ command, flag string }{
		{"run", "-ctx"},
		{"chat", "-system"},
		{"serve", "-max-queued"},
		{"bench", "-suite"},
	}

	for _, c := range cases {
		t.Run(c.command, func(t *testing.T) {
			// The text goes to stderr: the flag package writes its help there, which is the
			// stream `orbix run -h` has always used. And the error is flag.ErrHelp, which
			// report turns into exit 0 -- reaching the caller as a non-nil error here is
			// expected, and treating it as failure would contradict the top-level contract.
			out := captureStderr(t, func() {
				if err := run([]string{"help", c.command}); err != nil && !errors.Is(err, flag.ErrHelp) {
					t.Errorf("help %s: %v", c.command, err)
				}
			})
			if !strings.Contains(out, c.flag) {
				t.Errorf("help %s does not mention %s, so it is not that command's help:\n%s",
					c.command, c.flag, out)
			}
			if strings.Contains(out, "Commands:") {
				t.Errorf("help %s printed the top-level overview instead of the command's flags:\n%s",
					c.command, out)
			}
		})
	}
}

// TestHelpCoversTheRemainingCommands covers the branches TestHelpForACommandPrintsThatCommandsFlags
// leaves out.
//
// That test drives four commands through `run([]string{"help", cmd})`. It skips `model` and
// `help`, and both were untested. Checking them turned up a wrong comment rather than a wrong
// behaviour: helpFor had a separate `case "model"` justified by "the only case that is not
// -h-able is model, whose help lives on the subcommand", and folding it into the ordinary case
// printed byte-identical output, because the branch was `run([]string{command, "-h"})` with
// command being "model" either way. The case is gone and the comment now says so.
//
// What this test keeps is the observable fact that made the redundancy invisible: `help model`
// prints the subcommand's usage.
//
// `help help` is asserted through helpFor directly rather than through run, and the difference
// matters. Driving it as run([]string{"help", "help"}) cannot tell the branch from the
// alternative implementation -- run([]string{"help", "-h"}) reaches usage() through the top-level
// help case -- so that form was measured green under the swap and removed.
//
// Calling helpFor is a different question: it asserts the branch returns nil and writes the
// overview. Replacing its body with return fmt.Errorf(...) turns it red, which the run-level
// version could not, because at that level the top-level dispatcher had already chosen the path.
func TestHelpCoversTheRemainingCommands(t *testing.T) {
	t.Run("help help returns nil and prints the overview", func(t *testing.T) {
		out := captureStdout(t, func() {
			if err := helpFor("help"); err != nil {
				t.Errorf("helpFor(\"help\") = %v, want nil", err)
			}
		})
		if !strings.Contains(out, "Commands:") {
			t.Errorf("helpFor(\"help\") did not print the overview:\n%s", out)
		}
	})

	t.Run("help model runs model's own help", func(t *testing.T) {
		// model writes its usage to stdout rather than through the flag package's stderr, so the
		// stream differs from the four commands the other test covers.
		out := captureStdout(t, func() {
			if err := run([]string{"help", "model"}); err != nil {
				t.Errorf("help model: %v", err)
			}
		})
		if !strings.Contains(out, "model inspect") {
			t.Errorf("help model does not name the subcommand:\n%s", out)
		}
	})

}

// TestHelpForAnUnknownCommandFails keeps the new argument handling from swallowing a typo.
//
// `orbix help serv` should say the command is unknown, not print the overview and exit 0, which
// would read as "help for serv" having succeeded.
func TestHelpForAnUnknownCommandFails(t *testing.T) {
	err := run([]string{"help", "nosuchcommand"})
	if err == nil {
		t.Fatal("help for an unknown command reported success")
	}
	if !strings.Contains(err.Error(), "nosuchcommand") {
		t.Errorf("error %q does not name the command", err)
	}
}

func TestRunUnknownCommand(t *testing.T) {
	err := run([]string{"nope"})
	if err == nil {
		t.Fatal("run(unknown) succeeded, want error")
	}
	if !strings.Contains(err.Error(), "unknown command") {
		t.Errorf("error = %v, want it to mention an unknown command", err)
	}
}

func TestModelInspectRequiresPath(t *testing.T) {
	// Three arguments, three different mistakes, three different fixes. Asserting only that
	// each failed would let all three collapse onto one message -- and the wrong one would
	// still send the caller to the right flag only by luck. Measured: the three read
	// "want exactly one file path, got 0", "missing subcommand, want \"inspect\"" and
	// "unknown subcommand \"bogus\", want \"inspect\"".
	cases := []struct {
		args []string
		want []string
	}{
		{[]string{"model", "inspect"}, []string{"one file path", "got 0"}},
		{[]string{"model"}, []string{"missing subcommand", "inspect"}},
		{[]string{"model", "bogus"}, []string{"unknown subcommand", "bogus", "inspect"}},
	}
	for _, c := range cases {
		err := run(c.args)
		if err == nil {
			t.Errorf("%v succeeded, want error", c.args)
			continue
		}
		for _, w := range c.want {
			if !strings.Contains(err.Error(), w) {
				t.Errorf("%v: error %q does not mention %q", c.args, err, w)
			}
		}
	}
}

// TestModelInspectNamesAFlagAfterThePath covers the mistake Go's flag package invites.
//
// flag stops parsing at the first non-flag argument, so `inspect ./m.gguf --json` parses no
// flags and counts --json as a second path. The old message was "want exactly one file path,
// got 2", which is true and does not help: the caller passed one path and believes the flag was
// honoured.
//
// Checked by running both orders against the same fixture: `inspect --json ./m.gguf` prints
// JSON, `inspect ./m.gguf --json` errored. The message now names the flag and where it has to
// go.
func TestModelInspectNamesAFlagAfterThePath(t *testing.T) {
	err := run([]string{"model", "inspect", "model.gguf", "--json"})
	if err == nil {
		t.Fatal("a flag after the path was accepted, want an error")
	}
	msg := err.Error()
	if !strings.Contains(msg, "before the path") {
		t.Errorf("error %q does not say where the flag belongs", msg)
	}
	if !strings.Contains(msg, "--json") {
		t.Errorf("error %q does not name the flag that was misplaced", msg)
	}

	// A genuinely extra path must still report the count rather than blaming a flag.
	err = run([]string{"model", "inspect", "a.gguf", "b.gguf"})
	if err == nil {
		t.Fatal("two paths were accepted, want an error")
	}
	if strings.Contains(err.Error(), "before the path") {
		t.Errorf("two paths produced the flag-order message: %q", err)
	}
}

func TestModelInspectMissingFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "absent.gguf")
	err := run([]string{"model", "inspect", path})
	if err == nil {
		t.Fatal("inspect on a missing file succeeded, want error")
	}
}

func TestModelInspectHuman(t *testing.T) {
	path := writeTestModel(t)
	out := captureStdout(t, func() {
		if err := run([]string{"model", "inspect", path}); err != nil {
			t.Fatalf("inspect: %v", err)
		}
	})

	// The summary must name the architecture and count what it found. Column
	// padding is tabwriter's business, so match on the label and value as
	// separate fields rather than on exact spacing.
	for _, want := range []string{
		"Architecture",
		"llama",
		"GGUF version",
		"Metadata entries",
		"Tensors",
		"token_embd.weight",
		"Q4_0",
		"F32",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output missing %q:\n%s", want, out)
		}
	}
	if !hasField(out, "Tensors", "2") {
		t.Errorf("output missing the tensor count 2:\n%s", out)
	}
	if !hasField(out, "Architecture", "llama") {
		t.Errorf("output missing the architecture:\n%s", out)
	}
	// Dimensions are printed outermost-first, which is not ggml's storage
	// order, so a [4 2] tensor reads as "2 x 4".
	if !strings.Contains(out, "2 x 4") {
		t.Errorf("output missing the transposed shape %q:\n%s", "2 x 4", out)
	}
}

// TestModelInspectPreTokenizerLinesAgree covers a pair of lines that read as a contradiction.
//
// The summary printed "pre-tokenizer (none)" for a file with no tokenizer.ggml.pre key, and the
// next line said "Pre-tokenizer implemented". Both statements are true under this project's
// rules -- an absent key means llama.cpp applies no pre-tokenizer, which this package implements
// by not splitting -- but together they read as "there is none" followed by "it works", and both
// checkpoints tested, a gpt2 vocabulary and a SentencePiece one, displayed exactly that, because
// neither file declares the key.
//
// The test asserts the two lines do not disagree rather than pinning one wording: a file with no
// key must not be described as having no pre-tokenizer alongside a claim that one is implemented.
func TestModelInspectPreTokenizerLinesAgree(t *testing.T) {
	path := writeTestModel(t)
	out := captureStdout(t, func() {
		if err := run([]string{"model", "inspect", path}); err != nil {
			t.Fatalf("inspect: %v", err)
		}
	})

	summary := valueOfField(t, out, "Tokenizer")
	verdict := valueOfField(t, out, "Pre-tokenizer")

	if strings.Contains(summary, "(none)") {
		t.Errorf("the summary says the file has no pre-tokenizer (%q), which the line below "+
			"contradicts when it reports one as implemented", summary)
	}
	// The property that matters: a summary saying nothing is configured and a verdict saying
	// something is implemented cannot both be about the same file.
	if strings.Contains(summary, "(none)") && strings.Contains(verdict, "implemented") {
		t.Errorf("the two pre-tokenizer lines contradict each other: summary %q, verdict %q",
			summary, verdict)
	}
	if verdict == "" {
		t.Fatalf("no Pre-tokenizer line in the output:\n%s", out)
	}
}

// valueOfField returns the value column of a labelled line, or "" when the label is absent.
//
// The output is tabwriter-aligned, so the label and value are separated by runs of spaces rather
// than by a fixed separator; splitting on the first such run keeps the check independent of the
// column widths.
func valueOfField(t *testing.T, out, label string) string {
	t.Helper()
	for line := range strings.SplitSeq(out, "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, label) {
			continue
		}
		rest := strings.TrimPrefix(trimmed, label)
		if rest == "" || (rest[0] != ' ' && rest[0] != '\t') {
			continue // a longer label sharing this prefix
		}
		return strings.TrimSpace(rest)
	}
	return ""
}

func TestModelInspectJSON(t *testing.T) {
	path := writeTestModel(t)
	out := captureStdout(t, func() {
		if err := run([]string{"model", "inspect", "--json", path}); err != nil {
			t.Fatalf("inspect --json: %v", err)
		}
	})

	var got struct {
		Version       uint32         `json:"version"`
		Alignment     int64          `json:"alignment"`
		TensorDataLoc int64          `json:"tensor_data_offset"`
		Metadata      map[string]any `json:"metadata"`
		Tensors       []struct {
			Name   string   `json:"name"`
			Dims   []uint64 `json:"dims"`
			Type   string   `json:"type"`
			Offset uint64   `json:"offset"`
			Bytes  *int64   `json:"bytes"`
		} `json:"tensors"`
	}
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("output is not valid JSON: %v\n%s", err, out)
	}
	if got.Version != 3 {
		t.Errorf("version = %d, want 3", got.Version)
	}
	if got.Alignment != 32 {
		t.Errorf("alignment = %d, want 32", got.Alignment)
	}
	if got.TensorDataLoc <= 0 || got.TensorDataLoc%32 != 0 {
		t.Errorf("tensor_data_offset = %d, want a positive multiple of 32", got.TensorDataLoc)
	}
	if len(got.Tensors) != 2 {
		t.Fatalf("tensors = %d, want 2", len(got.Tensors))
	}
	if got.Tensors[0].Name != "token_embd.weight" || got.Tensors[0].Type != "F32" {
		t.Errorf("tensor[0] = %+v", got.Tensors[0])
	}
	// A known size proves the byte accounting made it through the CLI.
	if got.Tensors[0].Bytes == nil || *got.Tensors[0].Bytes != 32 {
		t.Errorf("tensor[0].bytes = %v, want 32", got.Tensors[0].Bytes)
	}
	// The values keep their GGUF type. This is the assertion whose absence let the output ship
	// as a map of strings: a script reading a numeric field had to parse "128" back out, which
	// is the work a --json flag exists to remove.
	if v, ok := got.Metadata["general.architecture"]; !ok {
		t.Error("metadata missing general.architecture")
	} else if _, isStr := v.(string); !isStr {
		t.Errorf("a GGUF string decoded as %T, want string", v)
	}
	// An integer field is a JSON number, and the value is checked as well as the type:
	// encoding/json decodes any JSON number into float64, so a type check alone would pass
	// for a field whose string form happened to be numeric.
	if v, ok := got.Metadata["llama.block_count"]; !ok {
		t.Error("metadata missing llama.block_count")
	} else if f, isNum := v.(float64); !isNum {
		t.Errorf("llama.block_count decoded as %T (%v), want a number", v, v)
	} else if f != 1 {
		t.Errorf("llama.block_count = %v, want 1", f)
	}
	// A float field is a number at its own precision, not the widened float64 spelled out in
	// full: 1e-5 as a float32 is 9.999999747378752e-06, and printing that is noise the file
	// cannot justify.
	if v, ok := got.Metadata["llama.attention.layer_norm_rms_epsilon"]; !ok {
		t.Error("metadata missing llama.attention.layer_norm_rms_epsilon")
	} else if f, isNum := v.(float64); !isNum {
		t.Errorf("the epsilon decoded as %T (%v), want a number", v, v)
	} else if f != 1e-5 {
		t.Errorf("epsilon = %v, want 1e-5 (float32 precision, not the widened double)", f)
	}
	// An array stays a summary: a tokenizer carries three arrays of tens of thousands of
	// entries, and inlining them would bury the rest of the document.
	if v, ok := got.Metadata["tokenizer.ggml.tokens"]; ok {
		if _, isStr := v.(string); !isStr {
			t.Errorf("an array decoded as %T (%v), want the summary string", v, v)
		}
	}
}

// TestVersionJSONAndUnknownArgs covers the two things `version` got wrong.
//
// It read its arguments itself -- it only looked for -h -- so `version --json` printed the human
// report and exited zero. A build script piping that into a JSON parser got a parse error where
// the flag said success. The other commands refuse an unknown flag through the flag package;
// this one silently ignored it.
//
// The JSON exists because this is the command a script reads: the cross-build job checks that an
// artifact reports cgo:false, and parsing a two-column text report for that is worse than parsing
// a document.
// TestRunAcceptsWorkers covers the flag `run` was missing while every other command had it.
//
// run builds the model through llama.New directly rather than through the engine, so the worker
// flag the engine-based commands register never reached it: the one parameter that decides a
// single stream's speed could not be set. Measured on the fixture, 1 worker gave 63.5 tok/s and
// 32 gave 248.3 -- a command whose default reported "this is slow" with no way to ask for more.
// TestNegativeCacheFlagsNameTheOneGiven covers a message that was true and unhelpful.
//
// Both cache flags were checked together and reported as "must not be negative", so a caller
// who typed `--blocks -1` was told that --blocks and --block-size were both wrong. Working out
// which one they had given meant re-reading their own command line.
//
// The prefix comes from the caller, so the same check reports serve, chat and bench correctly;
// the test uses serve and asserts each message names only the flag that was negative.
func TestNegativeCacheFlagsNameTheOneGiven(t *testing.T) {
	path := chatModel(t)

	err := run([]string{"serve", "--model", path, "--blocks", "-1"})
	if err == nil {
		t.Fatal("serve --blocks -1 succeeded, want an error")
	}
	if !strings.Contains(err.Error(), "--blocks") {
		t.Errorf("error %q does not name --blocks", err)
	}
	if strings.Contains(err.Error(), "--block-size") {
		t.Errorf("error %q blames --block-size, which was not given", err)
	}

	err = run([]string{"serve", "--model", path, "--block-size", "-1"})
	if err == nil {
		t.Fatal("serve --block-size -1 succeeded, want an error")
	}
	if !strings.Contains(err.Error(), "--block-size") {
		t.Errorf("error %q does not name --block-size", err)
	}
	if strings.Contains(err.Error(), "--blocks must") {
		t.Errorf("error %q blames --blocks, which was not given", err)
	}
}

func TestRunAcceptsWorkers(t *testing.T) {
	path := chatModel(t)

	out := captureStdout(t, func() {
		if err := run([]string{"run", "--model", path, "--workers", "4",
			"--max-tokens", "2", "Once upon a time"}); err != nil {
			t.Fatalf("run --workers: %v", err)
		}
	})
	if strings.TrimSpace(out) == "" {
		t.Error("run --workers produced no output")
	}

	// A negative count is refused rather than reaching the kernel runner, which would divide
	// the work by a non-positive number.
	err := run([]string{"run", "--model", path, "--workers", "-1", "x"})
	if err == nil {
		t.Fatal("run --workers -1 succeeded, want an error")
	}
	if !strings.Contains(err.Error(), "workers") {
		t.Errorf("error %q does not name --workers", err)
	}
}

func TestVersionJSONAndUnknownArgs(t *testing.T) {
	out := captureStdout(t, func() {
		if err := run([]string{"version", "-json"}); err != nil {
			t.Fatalf("version -json: %v", err)
		}
	})
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("version -json did not produce JSON: %v\n%s", err, out)
	}
	for _, want := range []string{"version", "commit", "built", "go", "platform", "cgo"} {
		if _, ok := got[want]; !ok {
			t.Errorf("version -json is missing %q; got %v", want, got)
		}
	}
	if _, ok := got["cgo"].(bool); !ok {
		t.Errorf("cgo is %T, want bool: %v", got["cgo"], got["cgo"])
	}

	// An unknown argument must fail rather than print the report and exit zero.
	if err := run([]string{"version", "--bogus"}); err == nil {
		t.Error("version --bogus succeeded, want an error")
	} else if !strings.Contains(err.Error(), "--bogus") {
		t.Errorf("error %q does not name the argument", err)
	}
}

func TestVersionCommand(t *testing.T) {
	out := captureStdout(t, func() {
		if err := run([]string{"version"}); err != nil {
			t.Fatalf("version: %v", err)
		}
	})
	for _, want := range []string{"orbix ", "commit:", "go:", "platform:"} {
		if !strings.Contains(out, want) {
			t.Errorf("version output missing %q:\n%s", want, out)
		}
	}

	// Every field's value starts in the same column. This report is read by a person comparing two
	// builds, mostly to answer "is this binary the commit I think it is", and a value that starts
	// further left than its neighbours makes that scan slower for no reason. The check caught a real
	// case: "platform:" carried no padding while every other label did, and "CGO_ENABLED:" sat flush
	// against its value because the label is exactly as wide as the column was.
	var columns []int
	for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
		if !strings.HasPrefix(line, "  ") {
			continue
		}
		// Where the value begins: the label is separated from it by a run of spaces after a colon.
		// Searching for ":" alone finds the hour inside a timestamp, and counting from the colon
		// without skipping the padding would measure the label's length rather than the column.
		colon := strings.Index(line, ":")
		if colon < 0 {
			continue
		}
		rest := line[colon+1:]
		trimmed := strings.TrimLeft(rest, " ")
		if trimmed == "" || len(trimmed) == len(rest) {
			// No padding: the value is flush against the colon, which is the failure this check is
			// for rather than a line to measure.
			columns = append(columns, -1)
			continue
		}
		columns = append(columns, len(line)-len(trimmed))
	}
	if len(columns) < 4 {
		t.Fatalf("found %d labelled fields, want at least 4:\n%s", len(columns), out)
	}
	for _, c := range columns[1:] {
		if c != columns[0] {
			t.Errorf("value column varies: %v (from %v)", columns, columns[0])
			break
		}
	}
}

func TestFormatBytes(t *testing.T) {
	tests := map[int64]string{
		0:               "0 B",
		512:             "512 B",
		1024:            "1.00 KiB",
		1024 * 1024:     "1.00 MiB",
		3 * 1024 * 1024: "3.00 MiB",
	}
	for in, want := range tests {
		if got := formatBytes(in); got != want {
			t.Errorf("formatBytes(%d) = %q, want %q", in, got, want)
		}
	}
}

func TestFormatShape(t *testing.T) {
	tests := []struct {
		dims []uint64
		want string
	}{
		{nil, "scalar"},
		{[]uint64{64}, "64"},
		{[]uint64{64, 4096}, "4096 x 64"},
		{[]uint64{8, 4, 2}, "2 x 4 x 8"},
	}
	for _, tc := range tests {
		if got := formatShape(tc.dims); got != tc.want {
			t.Errorf("formatShape(%v) = %q, want %q", tc.dims, got, tc.want)
		}
	}
}

// captureStdout runs fn with os.Stdout redirected and returns what it wrote.
func captureStdout(t *testing.T, fn func()) string {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	old := os.Stdout
	os.Stdout = w
	done := make(chan string, 1)
	go func() {
		var buf bytes.Buffer
		buf.ReadFrom(r)
		done <- buf.String()
	}()

	defer func() {
		os.Stdout = old
	}()
	fn()
	w.Close()
	os.Stdout = old
	return <-done
}

// hasField reports whether some line starts with label and has want as its
// whitespace-separated second field. Tabwriter output is aligned with runs of
// spaces whose width depends on neighbouring labels, so tests must not pin
// the exact gap.
func hasField(out, label, want string) bool {
	for _, line := range strings.Split(out, "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[0] == label && fields[1] == want {
			return true
		}
	}
	return false
}

// TestNegativeSamplingFlagsAreRejected checks the sampling flags that have no sensible value
// outside their range.
//
// Both --temp and --top-k are tested with "> 0" to decide whether they apply, so a negative
// value means greedy decoding and no top-k cut -- the opposite of turning sampling down.
// --top-p is a probability and is out of range at both ends.
//
// The flags are checked before the model is opened, so this needs no checkpoint.
func TestNegativeSamplingFlagsAreRejected(t *testing.T) {
	cases := []struct {
		cmd  string
		args []string
		want string
	}{
		{"run", []string{"--model", "unused.gguf", "--temp", "-1", "hi"}, "--temp"},
		{"run", []string{"--model", "unused.gguf", "--top-k", "-1", "hi"}, "--top-k"},
		// --top-p is a probability, so both ends are meaningless: below 0 and above 1. It
		// is refused rather than clamped because 0 and 1 both read as "no limit" to some
		// callers and "only the best token" to others.
		{"run", []string{"--model", "unused.gguf", "--top-p", "-0.5", "hi"}, "--top-p"},
		{"run", []string{"--model", "unused.gguf", "--top-p", "1.5", "hi"}, "--top-p"},
		{"chat", []string{"--model", "unused.gguf", "--temp", "-1"}, "--temp"},
		{"chat", []string{"--model", "unused.gguf", "--top-k", "-1"}, "--top-k"},
		{"chat", []string{"--model", "unused.gguf", "--top-p", "-0.5"}, "--top-p"},
		{"chat", []string{"--model", "unused.gguf", "--top-p", "1.5"}, "--top-p"},
	}
	for _, c := range cases {
		t.Run(c.cmd+" "+c.want, func(t *testing.T) {
			var err error
			if c.cmd == "run" {
				err = cmdRun(c.args)
			} else {
				err = cmdChat(c.args)
			}
			if err == nil {
				t.Fatalf("%s accepted %v", c.cmd, c.args)
			}
			if !strings.Contains(err.Error(), c.want) {
				t.Errorf("error %q does not name %s", err, c.want)
			}
			if strings.Contains(err.Error(), "unused.gguf") {
				t.Errorf("error %q came from opening the model, so the flag was not validated", err)
			}
		})
	}
}

// TestNegativeMaxTokensIsRejected checks the flag that produced a silent empty answer.
//
// The engine rejected a negative count, but only on the path through Submit; run reaches the
// model through Generate, which had no check, so --max-tokens -1 printed nothing and exited
// successfully. Both commands must refuse it rather than leave the user looking at blank
// output with no error.
func TestNegativeMaxTokensIsRejected(t *testing.T) {
	err := cmdRun([]string{"--model", "unused.gguf", "--max-tokens", "-1", "hi"})
	if err == nil {
		t.Fatal("run accepted --max-tokens -1")
	}
	// The message names the flag as the user typed it, which is what makes it findable.
	if !strings.Contains(err.Error(), "max-tokens") {
		t.Errorf("error %q does not name --max-tokens", err)
	}
}

// TestGenerateRejectsNegativeMaxTokens covers the library check that the command relies on.
func TestGenerateRejectsNegativeMaxTokens(t *testing.T) {
	// A nil model is enough: the check runs before anything touches the weights.
	var m *llama.Model
	if _, err := m.Generate(nil, []int32{1}, nil, llama.GenerateOptions{MaxTokens: -1}); err == nil {
		t.Fatal("Generate accepted a negative MaxTokens")
	} else if !strings.Contains(err.Error(), "negative") {
		t.Errorf("error %q does not say the count was negative", err)
	}
}

// TestEveryNumericFlagRefusesNegatives is a sweep rather than a list of cases chosen by
// reading the code.
//
// Eight flags on these commands turned a negative value into the default by comparing with
// "<= 0" or "> 0", so the server or the sampler carried on with something other than what was
// asked for. Each was found one at a time, by passing a wrong value and noticing nothing
// happened. Driving every numeric flag through the same wrong value is what turns that into a
// check: the next flag added to any of these commands either rejects negatives or fails here.
//
// A sweep is only as good as its list, and this one had a hole: serve --max-tokens was never
// in it, and that flag accepted -5, which server.Config replaced with the 256-token default.
// Nothing failed, because the internal/server test that says "every command in cmd/orbix
// refuses a negative --max-tokens" is a comment rather than a check. The lesson is worth more
// than the row: the list is written by hand, so a command gaining a flag does not add itself,
// and the comment asserting the property is what made the gap invisible.
//
// The assertion is deliberately on the message naming the flag, because an error from opening
// the model would also be non-nil and would say nothing about the flag.
func TestEveryNumericFlagRefusesNegatives(t *testing.T) {
	cases := []struct {
		name string
		run  func() error
		flag string
	}{
		{"run --max-tokens", func() error {
			return cmdRun([]string{"--model", "unused.gguf", "--max-tokens", "-1", "hi"})
		}, "--max-tokens"},
		{"run --temp", func() error {
			return cmdRun([]string{"--model", "unused.gguf", "--temp", "-1", "hi"})
		}, "--temp"},
		{"run --top-k", func() error {
			return cmdRun([]string{"--model", "unused.gguf", "--top-k", "-1", "hi"})
		}, "--top-k"},
		{"run --ctx", func() error {
			return cmdRun([]string{"--model", "unused.gguf", "--ctx", "-1", "hi"})
		}, "--ctx"},
		{"chat --max-tokens", func() error {
			return cmdChat([]string{"--model", "unused.gguf", "--max-tokens", "-1"})
		}, "--max-tokens"},
		{"chat --temp", func() error {
			return cmdChat([]string{"--model", "unused.gguf", "--temp", "-1"})
		}, "--temp"},
		{"chat --top-k", func() error {
			return cmdChat([]string{"--model", "unused.gguf", "--top-k", "-1"})
		}, "--top-k"},
		{"chat --workers", func() error {
			return cmdChat([]string{"--model", "unused.gguf", "--workers", "-1"})
		}, "--workers"},
		{"serve --max-queued", func() error {
			return cmdServe([]string{"--model", "unused.gguf", "--max-queued", "-1"})
		}, "--max-queued"},
		{"serve --max-tokens", func() error {
			return cmdServe([]string{"--model", "unused.gguf", "--max-tokens", "-1"})
		}, "--max-tokens"},
		{"serve --workers", func() error {
			return cmdServe([]string{"--model", "unused.gguf", "--workers", "-1"})
		}, "--workers"},
		{"bench --concurrency", func() error {
			return cmdBench([]string{"--model", "unused.gguf", "--concurrency", "-1"})
		}, "--concurrency"},
		{"bench --requests", func() error {
			return cmdBench([]string{"--model", "unused.gguf", "--requests", "-1"})
		}, "--requests"},
		{"bench --max-tokens", func() error {
			return cmdBench([]string{"--model", "unused.gguf", "--max-tokens", "-1"})
		}, "--max-tokens"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := c.run()
			if err == nil {
				t.Fatalf("%s accepted a negative value", c.name)
			}
			msg := err.Error()
			if !strings.Contains(msg, c.flag) {
				t.Errorf("error %q does not name %s", msg, c.flag)
			}
			if strings.Contains(msg, "unused.gguf") {
				t.Errorf("error %q came from opening the model, so the flag was not validated", msg)
			}
		})
	}
}

// TestRunRefusesContextPastTheTrainedWindow covers the one --ctx value that looks usable and is not.
//
// The flag's help says "0 uses the model's trained amount", which reads as though any other value is
// allowed. A larger one is not: the rope table is built from the trained context, so a bigger cache
// asks it for positions it does not hold and the decode loop fails mid-run with "position 128 outside
// the rope table" -- after the prompt has been processed and part of the answer printed. Extending a
// model past its window needs rope scaling, and the engine applies only what the file carries:
// rope.scale_linear is honoured, every other scheme is refused at load, and no flag adds one.
//
// Checked against a constructed model so the numbers are exact: the fixture's ContextLen is the
// window, and one token past it is the smallest request that must be refused.
func TestRunRefusesContextPastTheTrainedWindow(t *testing.T) {
	const window = 64
	path := gguftest.Model{NoEOS: true, ContextLen: window}.Write(t, t.TempDir())

	// Anything up to the trained window is usable, as long as the prompt fits -- "hi" encodes to
	// three tokens against this vocabulary, so the smaller cases leave room for it.
	for _, n := range []string{"8", fmt.Sprint(window)} {
		if err := cmdRun([]string{"--model", path, "--ctx", n, "--max-tokens", "1", "hi"}); err != nil {
			t.Errorf("--ctx %s was refused: %v", n, err)
		}
	}

	err := cmdRun([]string{"--model", path, "--ctx", fmt.Sprint(window + 1), "hi"})
	if err == nil {
		t.Fatal("--ctx past the trained window was accepted")
	}
	// The message has to say what the limit is and why it exists; "outside the rope table" from
	// inside the decode loop does neither.
	for _, want := range []string{"--ctx", fmt.Sprint(window + 1), "rope scaling"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %q", err, want)
		}
	}
}

// TestRunSeedOnlyMattersWithTemperature pins the condition the --seed help text states.
//
// A seed without --temp does nothing: greedy decoding is already deterministic, so every run
// prints the same text and the seed is unread. That is documented in the flag's help and in
// the server's request struct, but nothing tested it, and "seed=42 gives the same answer
// twice" reads like the seed working when it is the decoder ignoring it.
//
// The test drives the command rather than the sampler so it covers the wiring: a seed with
// no temperature must be byte-identical across runs, and with a temperature the same seed
// must still reproduce while different seeds diverge.
func TestRunSeedOnlyMattersWithTemperature(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 256}.Write(t, t.TempDir())

	run := func(args ...string) string {
		t.Helper()
		return captureStdout(t, func() {
			base := []string{"--model", path, "--max-tokens", "12", "Once upon a time"}
			if err := cmdRun(append(args, base...)); err != nil {
				t.Fatalf("cmdRun(%v): %v", args, err)
			}
		})
	}

	// Without --temp: greedy, so the seed changes nothing and every run matches.
	greedyA := run("--seed", "42")
	greedyB := run("--seed", "99")
	if greedyA != greedyB {
		t.Errorf("greedy output differed across seeds:\n%q\n%q", greedyA, greedyB)
	}

	// With --temp: the same seed reproduces, and a different seed is expected to diverge.
	sampledA := run("--temp", "1.5", "--seed", "42")
	sampledB := run("--temp", "1.5", "--seed", "42")
	if sampledA != sampledB {
		t.Errorf("the same seed and temperature produced different text:\n%q\n%q", sampledA, sampledB)
	}
	// A different seed on random weights should differ; if it does not, the run is so short
	// or the distribution so flat that the test cannot tell, which is worth knowing rather
	// than asserting.
	if other := run("--temp", "1.5", "--seed", "7"); other == sampledA {
		t.Logf("seed 7 and seed 42 gave the same %d-token text; "+
			"this run cannot distinguish seeds, but reproducibility held", len(sampledA))
	}
}

// TestBenchReportsPrefixReuse covers the line that tells an operator whether turning on
// --prefix-cache did anything.
//
// Without it a one-off bench printed the same report whether sharing happened or not, so a run
// whose prompt was too short to fill a block looked identical to one where the cache was broken.
// --suite has always reported the number for its reuse pair; this is the single-run path.
//
// It used to be gated on MODEL, on the reasoning that the figures only exist once real weights
// have prefilled something. That is not what the gate did: the fixture's weights are as real as
// any checkpoint's as far as block reuse is concerned, because reuse counts prompt positions
// attached from the prefix index and never looks at a value. Measured on the fixture with the
// prompt below: 784 positions reused. The gate therefore skipped, in CI, the only test of the
// line this test exists for.
func TestBenchReportsPrefixReuse(t *testing.T) {
	// Long enough to span more than one default 16-position block, which is the condition for
	// anything to be shareable at all. The context has to hold it with room to generate.
	path := gguftest.Model{NoEOS: true, ContextLen: 256}.Write(t, t.TempDir())
	longPrompt := strings.Repeat("word ", 24)

	cases := []struct {
		name string
		args []string
		want string
		why  string
	}{
		{
			name: "cache off prints no reuse line",
			args: []string{"--model", path, "--max-tokens", "2", "--concurrency", "2",
				"--requests", "4", "--prompt", longPrompt},
			want: "",
			why:  "a run that could not reuse anything should not claim a figure",
		},
		{
			name: "cache on with a shareable prompt prints a count",
			args: []string{"--model", path, "--max-tokens", "2", "--concurrency", "2",
				"--requests", "8", "--prefix-cache", "--blocks", "128", "--block-size", "16",
				"--prompt", longPrompt},
			want: "prompt positions",
			why:  "the requests share a prompt that spans whole blocks, so some of it is reused",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			out := captureStdout(t, func() {
				if err := cmdBench(c.args); err != nil {
					t.Fatalf("cmdBench: %v", err)
				}
			})
			got := false
			for _, line := range strings.Split(out, "\n") {
				if strings.HasPrefix(line, "reused:") {
					got = true
					if c.want == "" {
						t.Errorf("unexpected reuse line: %q", line)
					} else if !strings.Contains(out, c.want) {
						t.Errorf("reuse line %q does not contain %q", line, c.want)
					}
				}
			}
			if c.want != "" && !got {
				t.Errorf("no reuse line printed; want one containing %q (%s)\noutput:\n%s",
					c.want, c.why, out)
			}
			if c.want == "" && got {
				t.Errorf("a reuse line was printed for a run whose cache was off (%s)", c.why)
			}
		})
	}
}

// TestBenchRejectsCacheFlagsWithoutABlockPool covers the two cache settings that bench
// accepted and then either ignored or crashed on.
//
// --prefix-cache without --blocks used to complete the whole measurement and then panic on
// the run's last print: the reuse note reads the pool's block size to explain why nothing was
// shared, and without --blocks there is no pool. A panic after a full benchmark is worse than
// an early error in both directions -- the numbers look like a finished result and the exit
// status is a crash -- and the underlying setting was wrong even when the print was reached.
//
// --block-size without --blocks was the quieter version of the same mistake: the run stayed on
// the contiguous cache while the report printed a contiguous footprint, so the size that was
// passed appeared nowhere and nothing said it had been dropped.
//
// Both are rejected before the model is opened, so this needs no checkpoint. The last case is
// the accepting half: --blocks with --prefix-cache must still reach the model, or the check
// could pass by refusing every combination.
func TestBenchRejectsCacheFlagsWithoutABlockPool(t *testing.T) {
	rejected := []struct {
		name string
		args []string
		want string
		why  string
	}{
		{
			name: "prefix cache without a pool",
			args: []string{"--prefix-cache"},
			want: "--blocks",
			why:  "the reuse note dereferences the pool, so the run panicked after measuring",
		},
		{
			name: "block size without a pool",
			args: []string{"--block-size", "32"},
			want: "--blocks",
			why:  "the contiguous cache stayed in place and the block size appeared nowhere",
		},
	}
	for _, c := range rejected {
		t.Run(c.name, func(t *testing.T) {
			args := append([]string{"--model", "unused.gguf", "--max-tokens", "1"}, c.args...)
			err := cmdBench(args)
			if err == nil {
				t.Fatalf("cmdBench accepted %v; %s", c.args, c.why)
			}
			if !strings.Contains(err.Error(), c.want) {
				t.Errorf("error %q does not mention %q", err, c.want)
			}
			if strings.Contains(err.Error(), "unused.gguf") {
				t.Errorf("error %q came from opening the model, so the flag was not validated", err)
			}
		})
	}

	// --blocks alone is a valid paged configuration, so it has to get past validation. Without
	// a checkpoint the next thing it does is fail on the model path, which names the file.
	err := cmdBench([]string{"--model", "unused.gguf", "--max-tokens", "1", "--blocks", "64",
		"--prefix-cache"})
	if err == nil || !strings.Contains(err.Error(), "unused.gguf") {
		t.Errorf("--blocks with --prefix-cache was rejected by validation: %v", err)
	}
}

// TestBenchPrefixCacheReportsReuseWithoutPanicking is the accepting half of the check above,
// on a real run rather than on the validation.
//
// The rejection test proves the two broken combinations stop early; this proves the same
// command still works when every flag is supplied, which is the half that a check written too
// broadly would break. It reaches the reuse note at the end of the run -- the last print, and
// the one that used to dereference a nil pool -- so a panic on the success path fails here.
func TestBenchPrefixCacheReportsReuseWithoutPanicking(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 256}.Write(t, t.TempDir())
	// Long enough to fill more than one 16-position block, so the note's "nothing to share"
	// branch is not the one that happens to be exercised.
	prompt := strings.Repeat("word ", 40)

	out := captureStdout(t, func() {
		err := cmdBench([]string{"--model", path, "--max-tokens", "1", "--concurrency", "1",
			"--requests", "2", "--prefix-cache", "--blocks", "64", "--block-size", "16",
			"--prompt", prompt})
		if err != nil {
			t.Fatalf("cmdBench: %v", err)
		}
	})
	// The report must still describe a paged cache rather than falling back to the
	// contiguous line, which is how the ignored --block-size used to read.
	if !strings.Contains(out, "paged") {
		t.Errorf("output does not describe a paged cache:\n%s", out)
	}
	if !strings.Contains(out, "reused:") {
		t.Errorf("output has no reuse line:\n%s", out)
	}
}

// TestBenchSuiteRefusesFlagsItWouldIgnore covers the six settings --suite takes and then
// never reads.
//
// The suite fixes concurrency, request count, admission policy, and cache shape because those
// are the variables its rows compare: letting a flag override one would delete the comparison
// the table exists to make. Accepting the flag anyway was the defect. `--suite --policy bogus`
// ran the entire table and exited 0 without ever parsing the value, and `--suite --concurrency
// 32` printed eight scenarios measured at other concurrencies with nothing in the output to
// say the flag had been dropped -- so an operator had no way to tell a typo from a setting
// the suite honoured.
//
// The check walks fs.Visit rather than comparing values against defaults, and both cases below
// exist to prove it: --policy's default and --concurrency's default are valid values, and the
// test passes flags set to exactly those. A comparison against the default would accept both.
func TestBenchSuiteRefusesFlagsItWouldIgnore(t *testing.T) {
	cases := []struct {
		name string
		args []string
		want []string
		why  string
	}{
		{
			name: "policy at its default value",
			args: []string{"--policy", "fifo"},
			want: []string{"--policy"},
			why:  "the suite picks a policy per scenario, so the value is never read",
		},
		{
			name: "concurrency at its default value",
			args: []string{"--concurrency", "1"},
			want: []string{"--concurrency"},
			why:  "the suite sets MaxActive per scenario, so the value is never read",
		},
		{
			name: "several at once, all named",
			args: []string{"--requests", "9", "--prefix-cache", "--block-size", "32"},
			want: []string{"--requests", "--prefix-cache", "--block-size"},
			why:  "an operator passing three wrong flags should learn about all three at once",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			args := append([]string{"--model", "unused.gguf", "--suite"}, c.args...)
			err := cmdBench(args)
			if err == nil {
				t.Fatalf("cmdBench accepted %v with --suite; %s", c.args, c.why)
			}
			// Every ignored flag has to be named: reporting the first one and stopping
			// turns a single fix into as many runs as there were flags.
			for _, w := range c.want {
				if !strings.Contains(err.Error(), w) {
					t.Errorf("error %q does not mention %s", err, w)
				}
			}
			if strings.Contains(err.Error(), "unused.gguf") {
				t.Errorf("error %q came from opening the model, so the flags were not checked", err)
			}
		})
	}

	// The flags the suite does read must stay accepted, or the check could pass by rejecting
	// every option. Without a checkpoint they fail on the model path, which names the file.
	err := cmdBench([]string{"--model", "unused.gguf", "--suite", "--max-tokens", "4",
		"--prompt", "Once upon a time", "--workers", "2"})
	if err == nil || !strings.Contains(err.Error(), "unused.gguf") {
		t.Errorf("--suite rejected the flags it does use: %v", err)
	}
}

// TestBenchSuiteRunsEndToEnd is the accepting half of the flag check above, on the path the
// check gates rather than on validation alone.
//
// Every existing suite test calls the scenarios directly, so nothing covered the command that
// wires them together: `cmdBench --suite` builds the prompt, sizes the table, and prints the
// conditions. The flag-validation change sits between the two, which is exactly where a
// check written slightly too broadly would trade a silent ignore for a broken command.
//
// The assertions are on structure, not on numbers: throughput on a fixture varies with the
// machine, so what has to hold is that every scenario produced a row, none of them failed,
// and the header names the conditions that make the numbers judgeable.
func TestBenchSuiteRunsEndToEnd(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 256}.Write(t, t.TempDir())

	out := captureStdout(t, func() {
		err := cmdBench([]string{"--model", path, "--suite", "--max-tokens", "1",
			"--prompt", "Once upon a time", "--workers", "2"})
		if err != nil {
			t.Fatalf("cmdBench --suite: %v", err)
		}
	})

	// The conditions belong above the table: a throughput figure without them cannot be
	// compared against anything, which is what the suite exists to allow.
	for _, want := range []string{"model:", "prompt:", "generating:", "machine:", "go:", "SCENARIO"} {
		if !strings.Contains(out, want) {
			t.Errorf("output missing the %q line:\n%s", want, out)
		}
	}
	// A scenario that failed prints "failed:" in its NOTE column instead of numbers, so its
	// absence is what distinguishes a complete table from one that skipped a row.
	if strings.Contains(out, "failed:") {
		t.Errorf("a scenario failed:\n%s", out)
	}
	// Every row in the table, in the order scenarioList declares them.
	for _, name := range []string{
		"single stream", "batch x4", "batch x16", "paged x16",
		"prefix no reuse", "prefix reuse x4", "policy shortest", "policy fifo",
	} {
		if !strings.Contains(out, name) {
			t.Errorf("output missing the %q row:\n%s", name, out)
		}
	}
}

// TestRunRefusesFlagsAfterThePrompt covers the shape flag.Parse accepts silently.
//
// Go's flag package stops at the first non-flag, so `orbix run "Once upon a time" --stats`
// parsed no flags at all: it generated the default 128 tokens where 8 were asked for, with
// no stats line, and exited 0. Neither the ignored budget nor the missing output says which
// argument was the problem. `model inspect` already refuses this shape; run now does too,
// and the message names the flag that landed after the prompt.
func TestRunRefusesFlagsAfterThePrompt(t *testing.T) {
	err := cmdRun([]string{"--model", "unused.gguf", "Once upon a time", "--max-tokens", "8"})
	if err == nil {
		t.Fatal("run accepted a flag after the prompt, which flag.Parse silently drops")
	}
	for _, want := range []string{"--max-tokens", "after"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %q", err, want)
		}
	}
}

// TestCommandsThatTakeOnlyFlagsRefuseAStrayArgument covers the commands whose whole input
// is flags: chat, serve and bench have no positional argument, yet flag.Parse stops at the
// first non-flag word, so a stray word silently discarded every flag after it.
//
// Measured before this check: `bench --model m extra --max-tokens 1 --requests 1` ran with
// the default 32 tokens and 1 request, ignoring both flags after "extra", and exited 0;
// `bench --model m --max-tokens 1 --requests 1 extra` also exited 0. The refusal names the
// argument, and when a flag was stranded behind it also names that flag and where it belongs.
func TestCommandsThatTakeOnlyFlagsRefuseAStrayArgument(t *testing.T) {
	const m = "unused.gguf"
	for _, c := range []struct {
		name string
		args []string
		want []string
	}{
		{"chat trailing", []string{"chat", "--model", m, "hello"},
			[]string{"chat:", `unexpected argument "hello"`}},
		{"serve trailing", []string{"serve", "--model", m, "--addr", "127.0.0.1:0", "extra"},
			[]string{"serve:", `unexpected argument "extra"`}},
		{"bench trailing", []string{"bench", "--model", m, "--max-tokens", "1", "extra"},
			[]string{"bench:", `unexpected argument "extra"`}},
		{"bench flag stranded behind it", []string{"bench", "--model", m, "extra", "--max-tokens", "1"},
			[]string{"bench:", `unexpected argument "extra"`, "--max-tokens", "before it"}},
		{"chat flag stranded behind it", []string{"chat", "--model", m, "hello", "--max-tokens", "1"},
			[]string{"chat:", `unexpected argument "hello"`, "--max-tokens", "before it"}},
		{"serve flag stranded behind it", []string{"serve", "--model", m, "extra", "--addr", "127.0.0.1:0"},
			[]string{"serve:", `unexpected argument "extra"`, "--addr", "before it"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			err := run(c.args)
			if err == nil {
				t.Fatalf("run(%v) = nil; a stray argument must be refused", c.args)
			}
			msg := err.Error()
			for _, want := range c.want {
				if !strings.Contains(msg, want) {
					t.Errorf("error %q does not mention %q", msg, want)
				}
			}
			if strings.Contains(msg, m) {
				t.Errorf("error %q names the model file, so validation ran after the open", msg)
			}
		})
	}
}

// TestRunPromptIsEveryRemainingWord covers the other half: a prompt typed without quotes.
// TestRunPromptIsEveryRemainingWord covers the other half: a prompt typed without quotes.
//
// `orbix run Once upon a time` used to prefill only "Once" and discard the rest, which shows
// up as a prompt token count of 2 rather than 5 and is easy to mistake for tokenizer
// behaviour. The words are joined instead, and a single quoted word still yields itself.
func TestRunPromptIsEveryRemainingWord(t *testing.T) {
	cases := []struct {
		args []string
		want string
	}{
		{[]string{"Once", "upon", "a", "time"}, "Once upon a time"},
		{[]string{"Once upon a time"}, "Once upon a time"},
		{[]string{"Once"}, "Once"},
	}
	for _, c := range cases {
		fs := flag.NewFlagSet("run", flag.ContinueOnError)
		if err := fs.Parse(c.args); err != nil {
			t.Fatalf("Parse(%v): %v", c.args, err)
		}
		got, err := promptFromArgs(fs, c.args)
		if err != nil {
			t.Fatalf("promptFromArgs(%v): %v", c.args, err)
		}
		if got != c.want {
			t.Errorf("promptFromArgs(%v) = %q, want %q", c.args, got, c.want)
		}
	}

	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	if _, err := promptFromArgs(fs, nil); err == nil {
		t.Error("promptFromArgs accepted no arguments")
	}
}

// TestRunDashDashAllowsADashLeadingPrompt covers the one thing "--" is for.
//
// `orbix run -- "-5 degrees outside"` was refused with "flags must come before the prompt",
// so a prompt beginning with a dash could not be passed at all. flag.Parse consumes the
// separator and hands back what follows, which leaves fs.Args() looking identical to the
// case where no separator was used -- so the original argument list is what says which
// happened, and promptFromArgs now takes it.
//
// The second half pins that the check it replaced still works: without a separator, a flag
// after a prompt word is still an error rather than a prompt word.
func TestRunDashDashAllowsADashLeadingPrompt(t *testing.T) {
	cases := []struct {
		name string
		args []string
		want string
	}{
		{"dash-leading prompt after --", []string{"--", "-5 degrees outside"}, "-5 degrees outside"},
		{"-- between a flag and the prompt", []string{"-n", "4", "--", "-dash"}, "-dash"},
		{"-- with a normal prompt", []string{"--", "hello there"}, "hello there"},
		{"words after -- keep their dashes", []string{"--", "a", "-b"}, "a -b"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			fs := flag.NewFlagSet("run", flag.ContinueOnError)
			// One real flag, so the case that puts "--" after a flag parses the way the
			// command's own FlagSet would. Without it, Parse rejects the flag itself and the
			// separator never reaches promptFromArgs -- which is a test that fails for a
			// reason having nothing to do with what it claims to check.
			n := fs.Int("n", 0, "a flag before the separator")
			if err := fs.Parse(c.args); err != nil {
				t.Fatalf("Parse(%v): %v", c.args, err)
			}
			if strings.Contains(c.name, "between a flag") && *n != 4 {
				t.Fatalf("-n parsed as %d, want 4: the flag before -- was not read", *n)
			}
			got, err := promptFromArgs(fs, c.args)
			if err != nil {
				t.Fatalf("promptFromArgs(%v): %v", c.args, err)
			}
			if got != c.want {
				t.Errorf("promptFromArgs(%v) = %q, want %q", c.args, got, c.want)
			}
		})
	}

	t.Run("a flag after a prompt word is still refused", func(t *testing.T) {
		args := []string{"hello", "--max-tokens"}
		fs := flag.NewFlagSet("run", flag.ContinueOnError)
		if err := fs.Parse(args); err != nil {
			t.Fatalf("Parse: %v", err)
		}
		_, err := promptFromArgs(fs, args)
		if err == nil {
			t.Fatal("a flag after a prompt word was accepted")
		}
		if !strings.Contains(err.Error(), "--max-tokens") {
			t.Errorf("error %q does not name the misplaced flag", err)
		}
	})

	t.Run("a lone -- is a missing prompt", func(t *testing.T) {
		fs := flag.NewFlagSet("run", flag.ContinueOnError)
		if err := fs.Parse([]string{"--"}); err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if _, err := promptFromArgs(fs, []string{"--"}); err == nil {
			t.Error("a lone -- was accepted as an empty prompt")
		}
	})
}

// TestFormatValueKeepsUTF8Whole covers the metadata table's truncation.
//
// formatValue cuts long values to a fixed byte width so one row stays readable, and the
// offset it used to cut at had no relation to rune boundaries. A metadata string is
// arbitrary UTF-8 -- a checkpoint name in Chinese, a chat template with an emoji -- so
// slicing at byte 57 can land inside a three-byte character and produce a string that is not
// valid UTF-8. Measured before the fix: "a" followed by twenty "中" is 61 bytes, and the
// result was 60 bytes that utf8.ValidString rejected. It reaches the terminal as mojibake and
// breaks a pipeline that parses the --json output.
//
// The sweep is over the byte lengths around the boundary rather than one case, because the
// previous cut was correct whenever the boundary happened to fall on a character edge: a
// single example could pass while the bug was present.
func TestFormatValueKeepsUTF8Whole(t *testing.T) {
	// Every prefix length from 0 to 2 and every count of three-byte characters that puts the
	// total within a few bytes of the 60-byte limit.
	for prefix := 0; prefix < 3; prefix++ {
		for n := 18; n <= 21; n++ {
			in := strings.Repeat("a", prefix) + strings.Repeat("中", n)
			got := formatValue(gguf.Value{Type: gguf.TypeString, Str: in})
			if !utf8.ValidString(got) {
				t.Errorf("formatValue(%d-byte %q) = %q, which is not valid UTF-8", len(in), in, got)
			}
			if len(got) > 60 {
				t.Errorf("formatValue(%d-byte input) = %d bytes, want at most 60", len(in), len(got))
			}
			// A value that fits is returned unchanged, multibyte or not.
			if len(in) <= 60 {
				if got != in {
					t.Errorf("formatValue(%q) = %q, want it unchanged", in, got)
				}
			} else if !strings.HasSuffix(got, "...") {
				t.Errorf("formatValue(%d-byte input) = %q, want an ellipsis suffix", len(in), got)
			}
		}
	}

	// The array form is a count, not a truncation, and stays as it was.
	got := formatValue(gguf.Value{Type: gguf.TypeArray, Array: make([]gguf.Value, 7)})
	if got != "7 values" {
		t.Errorf("formatValue(array) = %q, want \"7 values\"", got)
	}
}

// TestReportFormatsTheMessageAndTheStatus covers the mapping from an error to what a caller
// sees: the line on stderr and the exit status.
//
// The "orbix: " prefix is how a script and a human tell this program's complaint apart from
// whatever else was on the terminal -- it was in the message for every command and nothing
// asserted it, so removing it passed the cmd suite.
func TestReportFormatsTheMessageAndTheStatus(t *testing.T) {
	t.Run("success is silent", func(t *testing.T) {
		var w bytes.Buffer
		if got := report(nil, &w); got != 0 {
			t.Errorf("report(nil) = %d, want 0", got)
		}
		if w.Len() != 0 {
			t.Errorf("report(nil) wrote %q to stderr", w.String())
		}
	})

	t.Run("an error is prefixed and non-zero", func(t *testing.T) {
		var w bytes.Buffer
		err := errors.New("something went wrong")
		if got := report(err, &w); got != 1 {
			t.Errorf("report(error) = %d, want 1", got)
		}
		got := w.String()
		if !strings.HasPrefix(got, "orbix: ") {
			t.Errorf("stderr line %q does not start with the program name", got)
		}
		if !strings.Contains(got, "something went wrong") {
			t.Errorf("stderr line %q does not carry the message", got)
		}
	})

	t.Run("help is a success", func(t *testing.T) {
		// The flag package prints the usage itself and returns ErrHelp; treating that as a
		// failure made every command's -h exit 1 with an extra complaint on stderr.
		var w bytes.Buffer
		if got := report(flag.ErrHelp, &w); got != 0 {
			t.Errorf("report(flag.ErrHelp) = %d, want 0", got)
		}
		if w.Len() != 0 {
			t.Errorf("report(flag.ErrHelp) wrote %q, want nothing", w.String())
		}
	})

	t.Run("a wrapped help is still a success", func(t *testing.T) {
		// errors.Is is what makes this work through wrapping, which is how a command that
		// passes the flag package's error up reports it.
		var w bytes.Buffer
		if got := report(fmt.Errorf("serve: %w", flag.ErrHelp), &w); got != 0 {
			t.Errorf("report(wrapped ErrHelp) = %d, want 0", got)
		}
	})

	t.Run("a writer that fails does not change the status", func(t *testing.T) {
		// The write is best effort: a CLI reporting a failure has nothing left to report on
		// if stderr is gone, and the exit status is what a caller can act on.
		if got := report(errors.New("boom"), failingWriter{err: errors.New("closed")}); got != 1 {
			t.Errorf("report with a broken writer = %d, want 1", got)
		}
	})
}

// TestUsageAndDispatchAgree checks the help text against the dispatcher in both directions.
//
// A command that dispatches but is absent from the usage text is unreachable in practice: the
// only way to learn it exists is to read main.go. The reverse is a help line promising something
// the binary does not do. The existing usage test spot-checks three strings, so a newly added
// command that nobody documented -- or a documented one whose case was dropped -- still passed.
//
// Each name is exercised through run() rather than compared as text: dispatching is the property
// that matters, and a command that is listed but errors out from its own flag parsing has still
// been dispatched.
func TestUsageAndDispatchAgree(t *testing.T) {
	// The commands that appear under "Commands:" in the usage text.
	out := captureStdout(t, func() {
		if err := run(nil); err != nil {
			t.Fatalf("run(nil) = %v", err)
		}
	})
	var listed []string
	inCommands := false
	for _, line := range strings.Split(out, "\n") {
		if strings.HasPrefix(line, "Commands:") {
			inCommands = true
			continue
		}
		if inCommands {
			if strings.TrimSpace(line) == "" {
				break
			}
			if name, rest, ok := strings.Cut(strings.TrimSpace(line), " "); ok && rest != "" {
				listed = append(listed, name)
			}
		}
	}
	if len(listed) < 5 {
		t.Fatalf("parsed only %d commands from the usage text: %v", len(listed), listed)
	}

	for _, name := range listed {
		// "model inspect" is the one subcommand form; its name is "model" in the dispatcher.
		cmd := name
		if cmd == "model" {
			// Dispatched through its own subcommand check; a bare "model" is an error naming
			// the subcommand, which still proves the case exists.
			err := run([]string{"model"})
			if err == nil || !strings.Contains(err.Error(), "inspect") {
				t.Errorf("usage lists %q but run([model]) returned %v", name, err)
			}
			continue
		}
		// A command that reaches its own flag parsing is dispatched. -h makes that happen
		// without doing work, and report() maps the resulting ErrHelp to success.
		done := make(chan error, 1)
		go func() {
			defer func() { _ = recover() }()
			done <- run([]string{cmd, "-h"})
		}()
		select {
		case err := <-done:
			if err != nil && !errors.Is(err, flag.ErrHelp) {
				// A command may legitimately refuse -h or require a model first; what must not
				// happen is "unknown command", which is the dispatcher not having the case.
				if strings.Contains(err.Error(), "unknown command") {
					t.Errorf("usage lists %q but the dispatcher does not know it: %v", name, err)
				}
			}
		case <-time.After(20 * time.Second):
			// serve with -h exits immediately; a hang here would mean the command started
			// working, which this test cannot allow.
			t.Errorf("%q did not return from -h", name)
		}
	}

	// The reverse direction: every command the dispatcher knows must be listed. The set is
	// restated here rather than parsed out of main.go's switch -- the spelling is not stable
	// enough to read mechanically -- and the cost of that choice is that adding a command
	// means touching both main.go and this list. That is the point: the second edit is what
	// makes someone notice the usage text has not been updated, and both loops below fail
	// when the two sides drift.
	all := []string{"run", "bench", "chat", "serve", "model", "healthcheck", "gpu-info", "version", "help"}
	for _, name := range all {
		if !slices.Contains(listed, name) {
			t.Errorf("the dispatcher knows %q but the usage text does not list it", name)
		}
	}
	for _, name := range listed {
		if !slices.Contains(all, name) {
			t.Errorf("the usage text lists %q, which no test knows is dispatched", name)
		}
	}

	// And a name the dispatcher rejects must not be listed.
	if err := run([]string{"definitely-not-a-command"}); err == nil {
		t.Error("an unknown command was accepted")
	}
}

// TestVersionAcceptsBothFlagSpellings covers both spellings of one flag, not just one.
//
// `version --json` printing the human report and exiting zero is the failure this guards: a build
// script piping that into a JSON parser gets a parse error where the flag said success. A test
// that only calls `-json` leaves the other spelling unchecked, so narrowing the case back to the
// single-dash form passes.
//
// Both spellings are used elsewhere in this CLI (every command's -h and --help are one case),
// which is what makes the single-dash-only version a defect rather than a choice.
func TestVersionAcceptsBothFlagSpellings(t *testing.T) {
	for _, flag := range []string{"-json", "--json"} {
		t.Run(flag, func(t *testing.T) {
			out := captureStdout(t, func() {
				if err := run([]string{"version", flag}); err != nil {
					t.Fatalf("version %s: %v", flag, err)
				}
			})
			var got map[string]any
			if err := json.Unmarshal([]byte(out), &got); err != nil {
				t.Fatalf("version %s did not produce JSON: %v\n%s", flag, err, out)
			}
			if _, ok := got["version"]; !ok {
				t.Errorf("version %s produced no version field: %v", flag, got)
			}
		})
	}

	for _, flag := range []string{"-h", "--help"} {
		t.Run(flag, func(t *testing.T) {
			out := captureStdout(t, func() {
				if err := run([]string{"version", flag}); err != nil {
					t.Fatalf("version %s: %v", flag, err)
				}
			})
			if !strings.Contains(out, "Usage:") {
				t.Errorf("version %s printed %q, want the usage line", flag, out)
			}
		})
	}
}

// TestVersionJSONOmitsAnUnknownCgoEnabled covers the omitempty on cgo_enabled.
//
// The field is a pointer so a binary with no build info to read it from can leave it out
// entirely rather than report a false. Dropping omitempty would print `"cgo_enabled": null`,
// which a script reading the field would have to special-case -- and `cgo` already answers the
// question for every binary, so null is worse than absent.
//
// The condition cannot be forced in-process, since a test binary always has build info. What is
// pinned instead is the encoding contract itself: a nil pointer produces no key, which is what
// the struct's tag asks for.
func TestVersionJSONOmitsAnUnknownCgoEnabled(t *testing.T) {
	type probe struct {
		CgoEnabled *string `json:"cgo_enabled,omitempty"`
	}
	b, err := json.Marshal(probe{})
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	if strings.Contains(string(b), "cgo_enabled") {
		t.Errorf("a nil cgo_enabled was encoded as %s, want the key absent", b)
	}

	// And when it is known, it is present as a string.
	v := "0"
	b, err = json.Marshal(probe{CgoEnabled: &v})
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	if !strings.Contains(string(b), `"cgo_enabled":"0"`) {
		t.Errorf("a known cgo_enabled encoded as %s", b)
	}
}

// captureStderr is captureStdout for the half of a report that goes to stderr.
func captureStderr(t *testing.T, fn func()) string {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	old := os.Stderr
	os.Stderr = w
	done := make(chan string, 1)
	go func() {
		var buf bytes.Buffer
		buf.ReadFrom(r)
		done <- buf.String()
	}()

	defer func() {
		os.Stderr = old
	}()
	fn()
	w.Close()
	os.Stderr = old
	return <-done
}

// TestRunStatsReport covers `run --stats`, which is the only place a caller sees the model's
// parameter count, its load time, and whether the window is what stopped generation.
//
// None of it had a test: reading the whole output as the completion, dropping the prompt
// prefix, or reporting a parameter count of zero all passed the cmd suite. The window note is
// the part a reader needs most -- a run that asked for 16 tokens and produced 9 otherwise looks
// like the model stopped early.
func TestRunStatsReport(t *testing.T) {
	// A 64-position window, so a prompt of a few tokens plus a large budget fills it and the
	// note has to appear.
	path := gguftest.Model{NoEOS: true, ContextLen: 64}.Write(t, t.TempDir())

	var stdout string
	stderr := captureStderr(t, func() {
		stdout = captureStdout(t, func() {
			if err := run([]string{"run", "--model", path, "--stats", "--max-tokens", "200", "hi"}); err != nil {
				t.Fatalf("run: %v", err)
			}
		})
	})

	// The stats block goes to stderr, so stdout is the completion alone.
	for _, want := range []string{"model:", "params:", "load:", "prompt:", "gen:", "cache:"} {
		if !strings.Contains(stderr, want) {
			t.Errorf("stats report is missing %q:\n%s", want, stderr)
		}
	}
	// A parameter count of zero would be a fabricated number; the fixture has weights.
	if strings.Contains(stderr, "params: 0\n") {
		t.Errorf("stats report claims zero parameters:\n%s", stderr)
	}
	// The cache size is a byte figure in a report where every other number carries a unit.
	// It printed the raw count -- "1769472 bytes" on the fixture, "8589934592 bytes" on a
	// 128k-window checkpoint -- while serve's banner rendered the same quantity as MiB.
	//
	// The trailing "reserved" is what makes the figure mean what it is: cache.Bytes() covers
	// the whole window, not the positions in use, so on this fixture "10/128 positions,
	// 1.7 MiB" reads as 1.7 MiB spent on ten positions when the ten cost 50 KiB. Naming the
	// quantity is the difference between a reader sizing a deployment from the line and a
	// reader dividing by the wrong denominator.
	if !regexp.MustCompile(`cache:\s+\d+/\d+ positions, \d+(\.\d+)? (KiB|MiB|GiB) reserved`).
		MatchString(stderr) {
		t.Errorf("the cache line does not report a human-readable size marked reserved:\n%s", stderr)
	}
	if strings.Contains(stderr, "bytes\n") {
		t.Errorf("the cache line still prints a raw byte count:\n%s", stderr)
	}
	// "load:" has to cover the whole load, not only the weight loader. It used to start
	// timing after gguf.Open and tokenize.New, and on the 553 MiB Llama 3.2 checkpoint
	// gguf.Open alone takes 1.47 s -- measured, wall-clock exceeded load+gen by 2.4 s with
	// nothing in the report accounting for it.
	//
	// This asserts the shape rather than a duration: the fixture is a few kilobytes, so the
	// open it now includes is too fast for a threshold to separate reliably -- a first
	// attempt asserting load > 0 ms passed with the timer moved back. What is checkable here
	// is that the line parses and reads as a duration; the timing window itself is pinned by
	// the comment in run.go and by the measurement it records.
	if !regexp.MustCompile(`load:\s+\d+(\.\d+)?(ns|µs|ms|s)\b`).MatchString(stderr) {
		t.Errorf("the load line is not a duration:\n%s", stderr)
	}

	// The completion on stdout must not repeat the prompt: the prompt is echoed only with
	// --echo, which is not set here.
	if strings.Contains(stdout, "hi") && strings.Count(stdout, "hi") > 0 {
		// The fixture's output may coincidentally contain "hi", so this is checked through the
		// prompt's own words instead: the whole prompt would appear as a prefix.
		if strings.HasPrefix(stdout, "hi") {
			t.Errorf("stdout starts with the prompt, so the completion slice is wrong: %q", stdout)
		}
	}

	// The window note appears when the budget was cut by the window rather than by EOS.
	if !strings.Contains(stderr, "window is full") {
		t.Errorf("a run that filled the window did not say so:\n%s", stderr)
	}
}

// TestBenchRefusesAPromptPastTheContext covers both bench paths that encode the prompt.
//
// The single-measurement path and --suite each encode the prompt and refuse one that fills the
// window. Neither had a test: the refusal is a plain length comparison, but it is the difference
// between an error naming both numbers and an engine failure from inside the prefill, and the two
// paths duplicate it, so a fix to one would not reach the other.
//
// The prompt is long enough to encode past the fixture's 128-position window whatever the
// tokenizer does with it.
func TestBenchRefusesAPromptPastTheContext(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 128}.Write(t, t.TempDir())
	// Exactly 128 tokens once encoded -- measured, not derived -- so the >= boundary is what the
	// test exercises. A prompt far past the window cannot distinguish >= from >.
	long := strings.Repeat("a ", 123) + "done"

	for _, c := range []struct {
		name string
		args []string
		// The prompt length this case produces, measured rather than derived.
		length int
	}{
		// The 128 cases exercise the >= boundary: a prompt equal to the window is refused.
		// Their two numbers are equal, so on their own they cannot tell a swap in the message.
		{"single", []string{"bench", "--model", path, "--prompt", long}, 128},
		{"suite", []string{"bench", "--model", path, "--suite", "--prompt", long}, 128},
		// Both paths again, past the window by four, so the numbers differ and swapping them
		// changes the text. Both are needed: the two rejection sites are separate statements
		// (bench.go's suite branch and its single-measurement path), and a case covering only
		// one leaves the other free to print its arguments in either order.
		{"single, past the window", []string{"bench", "--model", path, "--prompt", long + " x y"}, 132},
		{"suite, past the window", []string{"bench", "--model", path, "--suite", "--prompt", long + " x y"}, 132},
	} {
		t.Run(c.name, func(t *testing.T) {
			err := run(c.args)
			if err == nil {
				t.Fatal("bench accepted a prompt past the context")
			}
			// Both numbers belong in the message: the prompt's length alone does not say the
			// window is smaller. Both are asserted as one sentence because the prompt here is
			// exactly 128 tokens and so is the context -- equal numbers cannot say which slot
			// each is in, and swapping them read the same (measured 2026-12-02).
			want := fmt.Sprintf("prompt is %d tokens, context is 128", c.length)
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error = %q, want it to contain %q", err.Error(), want)
			}
		})
	}
}

// TestBenchReportsWhetherPrefixReuseHappened covers the two lines bench prints about reuse.
//
// --prefix-cache is the one flag whose effect is invisible in a throughput number: a run where
// sharing worked and one where it could not apply print the same tok/s. The two messages exist to
// tell them apart, and neither had a test -- a run that reused nothing printed nothing, which is
// how the flag looked unimplemented.
//
// The sequential case is what makes reuse possible: runRequests submits every request at once, so
// with MaxActive as large as the count they all prefill together and none can attach a prefix
// another has not written yet.
func TestBenchReportsWhetherPrefixReuseHappened(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
	// Spans several 16-position blocks, so there is a whole block to publish and reuse.
	prompt := strings.Repeat("Once upon a time there was a girl. ", 4)

	t.Run("reuse that happened is counted", func(t *testing.T) {
		out := captureStdout(t, func() {
			err := run([]string{"bench", "--model", path, "--prompt", prompt,
				"--prefix-cache", "--blocks", "64", "--block-size", "16",
				"--requests", "2", "--concurrency", "1", "--max-tokens", "2"})
			if err != nil {
				t.Fatalf("bench: %v", err)
			}
		})
		if !strings.Contains(out, "prompt positions") {
			t.Errorf("bench did not report reused positions:\n%s", out)
		}
		if strings.Contains(out, "none") {
			t.Errorf("bench reported no reuse for a sequential run with a spanning prompt:\n%s", out)
		}
	})

	t.Run("reuse that could not apply says why", func(t *testing.T) {
		// A prompt shorter than one block leaves nothing to publish, so reuse cannot happen
		// however many requests run. This is the case the message is about -- and it is NOT the
		// concurrency: measured, four concurrent requests over a prompt spanning several blocks
		// reported 240 reused positions, because the batched prefill still publishes blocks for
		// the requests processed first in the batch.
		out := captureStdout(t, func() {
			err := run([]string{"bench", "--model", path, "--prompt", "hi",
				"--prefix-cache", "--blocks", "64", "--block-size", "16",
				"--requests", "4", "--concurrency", "4", "--max-tokens", "2"})
			if err != nil {
				t.Fatalf("bench: %v", err)
			}
		})
		if !strings.Contains(out, "reused:") {
			t.Errorf("bench printed no reuse line:\n%s", out)
		}
		if !strings.Contains(out, "none") {
			t.Errorf("bench claimed reuse for a prompt shorter than one block:\n%s", out)
		}
		// The explanation is the actionable part: it names the block size so the reader can
		// lengthen the prompt.
		if !strings.Contains(out, "block") {
			t.Errorf("the message does not mention the block:\n%s", out)
		}
	})
}

// TestBenchSuiteReportsWhichScenariosFailed covers the aggregation at the end of a suite.
//
// A scenario failing prints "failed:" in its NOTE column, and the whole run must also return an
// error. Without that the exit status is zero for a table that visibly contains a failure, which a
// script checking $? would read as a successful benchmark -- the numbers it captured would be the
// ones that did run, silently missing a row.
//
// The suite always uses scenarioList, so this drives runScenarios with an explicit pair: one entry
// that returns a result and one that fails. The names in the message are what a reader uses to find
// the row.
func TestBenchSuiteReportsWhichScenariosFailed(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 256}.Write(t, t.TempDir())
	opts := suiteOptions{model: path, prompt: []int32{1, 2, 3}, maxTok: 1, workers: 1}

	scenarios := []scenario{
		{name: "working", run: func(suiteOptions) (result, error) {
			return result{tokens: 1, elapsed: time.Millisecond}, nil
		}},
		{name: "broken", run: func(suiteOptions) (result, error) {
			return result{}, errors.New("simulated failure")
		}},
	}

	var err error
	out := captureStdout(t, func() { err = runScenarios(opts, scenarios) })
	if err == nil {
		t.Fatalf("a suite with a failing scenario returned nil:\n%s", out)
	}
	// The message has to say how many failed and name them, which is what locates the row.
	if !strings.Contains(err.Error(), "1 scenario(s) failed") {
		t.Errorf("error %q does not count the failures", err)
	}
	if !strings.Contains(err.Error(), "broken") {
		t.Errorf("error %q does not name the failed scenario", err)
	}
	if strings.Contains(err.Error(), "working") {
		t.Errorf("error %q names a scenario that succeeded", err)
	}
	// Both rows still appear in the table, so the successful one's numbers are not lost.
	for _, want := range []string{"working", "broken", "failed: simulated failure"} {
		if !strings.Contains(out, want) {
			t.Errorf("table missing %q:\n%s", want, out)
		}
	}

	// The all-good case returns nil, so the error means something.
	scenarios = scenarios[:1]
	out = captureStdout(t, func() { err = runScenarios(opts, scenarios) })
	if err != nil {
		t.Errorf("a suite with no failures returned %v:\n%s", err, out)
	}
}

// TestResolveModelReadsTheEnvironment covers the half of the model lookup that succeeds.
//
// The existing test sets ORBIX_MODEL to the empty string and checks the error mentions it, so the
// branch that reads a non-empty value was never taken. That branch is what makes the variable
// useful: a contributor with one checkpoint can export it and drop --model from every command.
//
// The returned path is asserted rather than only the absence of an error, so an implementation
// that accepted the variable and ignored it would fail.
func TestResolveModelReadsTheEnvironment(t *testing.T) {
	const path = "/somewhere/model.gguf"
	t.Setenv("ORBIX_MODEL", path)

	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	model := fs.String("model", "", "")
	if err := resolveModel(fs, model); err != nil {
		t.Fatalf("resolveModel with ORBIX_MODEL set: %v", err)
	}
	if *model != path {
		t.Errorf("model = %q, want %q", *model, path)
	}

	// An explicit flag wins over the variable, which is what lets a one-off command use a
	// different checkpoint without unsetting it.
	*model = "explicit.gguf"
	if err := resolveModel(fs, model); err != nil {
		t.Fatalf("resolveModel with both set: %v", err)
	}
	if *model != "explicit.gguf" {
		t.Errorf("model = %q, want the explicit value to win", *model)
	}
}

// TestResolveModelRefusesWhenNeitherSourceGivesOne covers the branch that returns an error.
//
// The other two branches were tested and this one was not, so the wording of the message -- the
// only thing a user sees when they forget -- was pinned by nothing, and an implementation that
// silently left the model empty would have passed. The command name is in the message because
// five commands share this function and the flag is the thing to fix.
func TestResolveModelRefusesWhenNeitherSourceGivesOne(t *testing.T) {
	// An empty variable is the same as an unset one: nothing fills the pointer.
	t.Setenv("ORBIX_MODEL", "")

	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	model := fs.String("model", "", "")
	err := resolveModel(fs, model)
	if err == nil {
		t.Fatal("resolveModel accepted an empty model with no environment fallback")
	}
	for _, want := range []string{"serve", "--model", "ORBIX_MODEL"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %q", err, want)
		}
	}
	if *model != "" {
		t.Errorf("model = %q; a refused resolve should not have written anything", *model)
	}
}

// TestRunRefusesAFileWithNoTokenizer covers run's startup check, which had no test.
//
// serve's equivalent was covered last round; run opens the same file and makes the same assumption
// one call earlier in its own sequence. A file with a valid header and no metadata is the smallest
// input that reaches it.
func TestRunRefusesAFileWithNoTokenizer(t *testing.T) {
	b := []byte("GGUF")
	b = append(b, 3, 0, 0, 0)         // version 3
	b = append(b, make([]byte, 8)...) // no tensors
	b = append(b, make([]byte, 8)...) // no metadata
	path := filepath.Join(t.TempDir(), "bare.gguf")
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatalf("writing the file: %v", err)
	}

	err := run([]string{"run", "--model", path, "hi"})
	if err == nil {
		t.Fatal("run accepted a file with no tokenizer")
	}
	if !strings.Contains(err.Error(), "tokenizer") {
		t.Errorf("error %q does not name the tokenizer", err)
	}
}

// TestRunRefusesContextAndPromptThatDoNotFit covers run's two size checks.
//
// Both are refusals a user meets on the first command they type: --ctx larger than the model's
// trained window, and a prompt longer than the window it is being run against. Neither had a test,
// so either could be removed and the failure would move into the cache or the forward pass, where
// the message names a slice length rather than the flag or the prompt.
//
// The two numbers in each message are what a reader needs to pick a smaller value, so both are
// asserted.
func TestRunRefusesContextAndPromptThatDoNotFit(t *testing.T) {
	const ctx = 128
	path := gguftest.Model{NoEOS: true, ContextLen: ctx}.Write(t, t.TempDir())

	t.Run("ctx past the trained window", func(t *testing.T) {
		err := run([]string{"run", "--model", path, "--ctx", "999", "--max-tokens", "1", "hi"})
		if err == nil {
			t.Fatal("run accepted --ctx past the trained window")
		}
		if !strings.Contains(err.Error(), "999") || !strings.Contains(err.Error(), "128") {
			t.Errorf("error %q does not give both numbers", err)
		}
		// The reason going beyond is refused, so the message does not read as an arbitrary limit.
		if !strings.Contains(err.Error(), "rope scaling") {
			t.Errorf("error %q does not say why the limit exists", err)
		}
	})

	t.Run("prompt longer than the context", func(t *testing.T) {
		long := strings.Repeat("word ", 300)
		err := run([]string{"run", "--model", path, "--max-tokens", "1", long})
		if err == nil {
			t.Fatal("run accepted a prompt longer than the context")
		}
		if !strings.Contains(err.Error(), "context is 128") {
			t.Errorf("error %q does not name the context", err)
		}
		if !strings.Contains(err.Error(), "prompt is") {
			t.Errorf("error %q does not name the prompt's length", err)
		}
	})

	// A prompt that fits still runs, so the refusals are about the sizes rather than about the
	// command being broken.
	out := captureStdout(t, func() {
		if err := run([]string{"run", "--model", path, "--max-tokens", "1", "Once upon a time"}); err != nil {
			t.Fatalf("a short prompt was refused: %v", err)
		}
	})
	if out == "" {
		t.Error("a short prompt produced no output")
	}
}

// TestRunRefusesAPromptOfExactlyTheContext covers the boundary the previous test cannot see.
//
// The check is >= rather than >, so a prompt that fills the window exactly is refused: there is no
// room left to generate into. A test that uses a prompt far past the window -- the 300-word case --
// passes under both comparisons, which is why widening the bound tenfold changed nothing when that
// test was written.
//
// Measured on the 128-position fixture: 126 repetitions of "a " encode to exactly 128 ids and are
// refused with "prompt is 128 tokens, context is 128".
func TestRunRefusesAPromptOfExactlyTheContext(t *testing.T) {
	const ctx = 128
	path := gguftest.Model{NoEOS: true, ContextLen: ctx}.Write(t, t.TempDir())
	tok, cfg, err := benchLoad(path)
	if err != nil {
		t.Fatalf("benchLoad: %v", err)
	}
	// run encodes with the model's own BOS rule, so the prompt is measured the same way here. An
	// earlier version used false and found a prompt one token short of the window.
	withBOS := cfg.BOSID >= 0

	// Find the repetition count whose encoding is exactly the window, rather than assuming one:
	// the count depends on the vocabulary the fixture builds.
	fill := ""
	for n := 1; n <= 4*ctx; n++ {
		fill = strings.Repeat("a ", n)
		if len(tok.Encode(fill, withBOS)) == ctx {
			break
		}
		fill = ""
	}
	if fill == "" {
		t.Fatalf("no repetition count encodes to exactly %d tokens", ctx)
	}
	if got := len(tok.Encode(fill, withBOS)); got != ctx {
		t.Fatalf("the constructed prompt is %d tokens, want %d", got, ctx)
	}

	err = run([]string{"run", "--model", path, "--max-tokens", "1", fill})
	if err == nil {
		t.Fatal("run accepted a prompt that fills the context exactly")
	}
	if !strings.Contains(err.Error(), "context is 128") {
		t.Errorf("error %q does not name the context", err)
	}

	// One token shorter still runs, so the refusal is about the boundary rather than about a
	// prompt this long being unusable.
	shorter := strings.Repeat("a ", 125)
	if got := len(tok.Encode(shorter, withBOS)); got >= ctx {
		t.Fatalf("the shorter prompt is %d tokens, which does not leave room", got)
	}
	captureStdout(t, func() {
		if err := run([]string{"run", "--model", path, "--max-tokens", "1", shorter}); err != nil {
			t.Errorf("a prompt that leaves room was refused: %v", err)
		}
	})
}

// TestBenchGeneratesItsWholeBudgetPastTheEventBuffer covers a defect that only appeared for
// a budget larger than the engine's per-sequence buffer.
//
// The single-measurement path pumped to exhaustion and drained the channels afterwards, so a
// budget over 64 events filled the buffer while Pump was running. The engine then waits two
// seconds for a reader and retires the sequence as abandoned, and the run reported 64 tokens,
// no finish line, and no explanation. Measured on an idle fixture before the fix, with
// --max-tokens 65, 100 and 200: every run generated exactly 64.
//
// The suite path already drained concurrently and its comment names this reason; this path was
// missed because its default budget is 32, which never reaches the buffer.
//
// The assertion is the token count against the budget, at the boundary and past it, so a fix
// that merely raised the buffer size would not pass.
func TestBenchGeneratesItsWholeBudgetPastTheEventBuffer(t *testing.T) {
	// A context large enough that the window is not what stops generation.
	path := gguftest.Model{NoEOS: true, ContextLen: 4096}.Write(t, t.TempDir())
	for _, budget := range []int{64, 65, 100} {
		t.Run(strconv.Itoa(budget), func(t *testing.T) {
			out := captureStdout(t, func() {
				if err := cmdBench([]string{"--model", path, "--max-tokens", strconv.Itoa(budget),
					"--concurrency", "1", "--requests", "1", "--workers", "2"}); err != nil {
					t.Fatalf("cmdBench: %v", err)
				}
			})
			if want := "generated:   " + strconv.Itoa(budget) + " tokens"; !strings.Contains(out, want) {
				t.Errorf("a %d-token budget did not generate that many:\n%s", budget, out)
			}
			// The finish line is what the abandoned path lost, so its presence is the
			// second half of the same fact.
			if !strings.Contains(out, "finish:") {
				t.Errorf("no finish line for a %d-token budget:\n%s", budget, out)
			}
		})
	}
}

// TestBenchSaysWhenTheWindowCutTheBudget covers the report a reader uses to compare two runs.
//
// The header promises --max-tokens per request and the total can come back smaller when the
// prompt leaves too little window. Before this line the report said nothing: the header read
// "100 tokens x 1 requests" and the run produced 6, with finish "length" reading as "the
// budget was reached" either way. A reader comparing that row against another would attribute
// the difference to the model rather than to a budget the window had already reduced.
func TestBenchSaysWhenTheWindowCutTheBudget(t *testing.T) {
	// A 32-position window against a 100-token budget: the prompt leaves about 21 positions.
	path := gguftest.Model{NoEOS: true, ContextLen: 32}.Write(t, t.TempDir())
	out := captureStdout(t, func() {
		if err := cmdBench([]string{"--model", path, "--max-tokens", "100",
			"--concurrency", "1", "--requests", "1", "--workers", "2"}); err != nil {
			t.Fatalf("cmdBench: %v", err)
		}
	})
	if !strings.Contains(out, "window cut the budget") {
		t.Errorf("a truncated run did not say why:\n%s", out)
	}
	// Both numbers, so the reader can tell how much of the budget survived.
	if !strings.Contains(out, "of 100 requested tokens") {
		t.Errorf("the note does not state the requested budget:\n%s", out)
	}
	if !strings.Contains(out, "32-position window") {
		t.Errorf("the note does not state the window:\n%s", out)
	}

	// A run whose budget fits must not print it: a note on every report stops being read.
	fits := captureStdout(t, func() {
		if err := cmdBench([]string{"--model", path, "--max-tokens", "2",
			"--concurrency", "1", "--requests", "1", "--workers", "2"}); err != nil {
			t.Fatalf("cmdBench: %v", err)
		}
	})
	if strings.Contains(fits, "window cut the budget") {
		t.Errorf("a run that fit its budget reported a cut:\n%s", fits)
	}
}

// TestBenchWindowCutNoteSurvivesAHugeRequestedProduct covers the accounting behind the
// window-cut note when wanted = max_tokens * requests overflows int.
//
// Both flags accept the whole int range, so `--max-tokens 9223372036854775807 --requests 2`
// made wanted wrap to -2: `generated < wanted` was false and the note vanished exactly when
// the cut was largest, while finish "length=2" read as an ordinary budget. The product now
// saturates at MaxInt64 and the note names the requested figure it can compare against.
func TestBenchWindowCutNoteSurvivesAHugeRequestedProduct(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 32}.Write(t, t.TempDir())
	const maxTok = "9223372036854775807"
	out := captureStdout(t, func() {
		if err := cmdBench([]string{"--model", path, "--max-tokens", maxTok,
			"--concurrency", "2", "--requests", "2"}); err != nil {
			t.Fatalf("cmdBench: %v", err)
		}
	})
	if !strings.Contains(out, "window cut the budget") {
		t.Errorf("a truncated run with an overflowing requested total did not say why:\n%s", out)
	}
	if want := "of " + maxTok + " requested tokens"; !strings.Contains(out, want) {
		t.Errorf("the note does not carry the saturated requested total %q:\n%s", want, out)
	}
}

// TestEveryCommandAgreesOnThePromptTokenCount checks the one number three commands each
// TestEveryCommandAgreesOnThePromptTokenCount checks the one number three commands each
// compute for themselves.
//
// run, bench and serve all encode the caller's prompt with the same tokenizer, and each
// reports the result: run as "prompt: N tokens", bench on the same line, and serve as
// usage.prompt_tokens. Nothing compared them, and a divergence would be close to invisible --
// every command would keep working, and the only symptom would be a budget computed against a
// different length than the one reported. Measured on the 4096-position fixture with one
// prompt: all three say 26.
//
// They are compared here rather than each being pinned to a literal because the literal is a
// property of the fixture's vocabulary, not of the agreement being tested: what matters is
// that the three paths cannot drift apart, and a test written against one implementation
// would pass while two others disagreed.
//
// serve is driven through its handler rather than a bound port, so this stays a unit test and
// runs everywhere.
func TestEveryCommandAgreesOnThePromptTokenCount(t *testing.T) {
	const prompt = "Explain KV caching in detail"
	path := gguftest.Model{NoEOS: true, ContextLen: 4096}.Write(t, t.TempDir())

	promptTokensFrom := func(prefix string, out string) int {
		t.Helper()
		for _, line := range strings.Split(out, "\n") {
			line = strings.TrimSpace(line)
			if !strings.HasPrefix(line, prefix) {
				continue
			}
			rest := strings.TrimPrefix(line, prefix)
			var n int
			if _, err := fmt.Sscanf(strings.TrimSpace(rest), "%d", &n); err != nil {
				t.Fatalf("could not read a count from %q: %v", line, err)
			}
			return n
		}
		t.Fatalf("no %q line in:\n%s", prefix, out)
		return 0
	}

	// run writes its counts to stderr, deliberately: stdout carries the generated text so a
	// shell can pipe it, and mixing the two would make every redirection carry statistics.
	// The flag's own help says "print timing and token counts to stderr".
	runOut := captureStderr(t, func() {
		if err := run([]string{"run", "--model", path, "--stats", "--max-tokens", "2", prompt}); err != nil {
			t.Fatalf("run: %v", err)
		}
	})
	fromRun := promptTokensFrom("prompt:", runOut)

	benchOut := captureStdout(t, func() {
		if err := run([]string{"bench", "--model", path, "--max-tokens", "2",
			"--concurrency", "1", "--requests", "1", "--prompt", prompt}); err != nil {
			t.Fatalf("bench: %v", err)
		}
	})
	fromBench := promptTokensFrom("prompt:", benchOut)

	// serve encodes with the tokenizer it was built from, and reports the result through
	// usage.prompt_tokens. That figure comes from len(promptTokens) in the handler, so the
	// number to compare is what tokenize produces for the same text -- the handler adds no
	// transformation beyond Encode.
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	cfg, err := llama.LoadConfig(gf)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	fromServe := len(tok.Encode(prompt, cfg.BOSID >= 0))

	if fromRun != fromBench || fromBench != fromServe {
		t.Errorf("the three commands disagree on the prompt length: run=%d bench=%d serve=%d",
			fromRun, fromBench, fromServe)
	}
	// And it must be a believable count for this prompt, not three zeros agreeing with each
	// other.
	if fromRun <= 0 {
		t.Errorf("all three reported %d prompt tokens", fromRun)
	}
}

// TestVersionAcceptsTheWholeWordFlag covers the one global flag that was rejected while its
// sibling was accepted.
//
// `orbix --help` printed the usage and exited 0, but `orbix --version` exited 1 with
// `unknown command "--version"` -- the same shape of argument, two opposite answers, and no
// reason a user could infer from the help text. Every CLI has both flags, so the failing half
// is the one that breaks a habit rather than the one that surprises.
//
// -v is accepted too because that is the short form the habit reaches for. The forwarding is
// asserted as well: --version passes its remaining arguments to the subcommand, so
// --version --json produces the JSON document rather than the text report.
func TestVersionAcceptsTheWholeWordFlag(t *testing.T) {
	for _, flag := range []string{"--version", "-v"} {
		t.Run(flag, func(t *testing.T) {
			out := captureStdout(t, func() {
				if err := run([]string{flag}); err != nil {
					t.Fatalf("%s: %v", flag, err)
				}
			})
			if !strings.HasPrefix(out, "orbix ") {
				t.Errorf("%s printed %q, want the version banner", flag, out)
			}
			// The text report, not just one line: a caller checking commit or cgo reads
			// these too.
			for _, want := range []string{"commit:", "go:", "platform:", "cgo:"} {
				if !strings.Contains(out, want) {
					t.Errorf("%s output is missing %q:\n%s", flag, want, out)
				}
			}
		})
	}

	// Argument forwarding, so the flag is a path to the subcommand and not a separate report.
	out := captureStdout(t, func() {
		if err := run([]string{"--version", "--json"}); err != nil {
			t.Fatalf("--version --json: %v", err)
		}
	})
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("--version --json did not print JSON: %v\n%s", err, out)
	}
	if _, ok := got["version"]; !ok {
		t.Errorf("--version --json produced no version field: %v", got)
	}

	// An unknown trailing argument is still refused, so accepting the flag did not turn into
	// accepting everything after it.
	if err := run([]string{"--version", "bogus"}); err == nil {
		t.Error("--version accepted an unknown argument")
	}
}

// TestNonFiniteSamplingFlagsAreRefused pins the flags that pass every range comparison.
//
// The checks for --temp and --top-p were written as "x < 0" and "x < 0 || x > 1", and NaN
// makes every one of those false: `orbix run --temp NaN` was accepted, reached the sampler,
// turned the softmax sum into NaN, and produced garbage tokens. +Inf passed too -- it divides
// every logit difference to zero, so the draw became uniform over the vocabulary. Neither
// printed an error, which is what makes the silently-wrong output the thing worth pinning.
//
// The library is guarded as well, but a flag that reads as accepted is a separate failure: the
// user typed a number and got no complaint, and the run cost a model load to produce nothing.
func TestNonFiniteSamplingFlagsAreRefused(t *testing.T) {
	path := chatModel(t)

	for _, c := range []struct {
		name string
		flag string
		args []string
	}{
		{"run temp NaN", "--temp", []string{"run", "--model", path, "--temp", "NaN", "hi"}},
		{"run temp +Inf", "--temp", []string{"run", "--model", path, "--temp", "+Inf", "hi"}},
		{"run temp -Inf", "--temp", []string{"run", "--model", path, "--temp", "-Inf", "hi"}},
		{"run top-p NaN", "--top-p", []string{"run", "--model", path, "--top-p", "NaN", "--temp", "1", "hi"}},
		{"chat temp NaN", "--temp", []string{"chat", "--model", path, "--temp", "NaN"}},
		{"chat top-p NaN", "--top-p", []string{"chat", "--model", path, "--top-p", "NaN", "--temp", "1"}},
		// A finite float64 above MaxFloat32 passes the finite check but narrows to +Inf,
		// which the sampler treats as unusable and decodes greedily. Refused like NaN, and
		// before the model is opened.
		{"run temp above float32", "--temp", []string{"run", "--model", path, "--temp", "1e39", "hi"}},
		{"chat temp above float32", "--temp", []string{"chat", "--model", path, "--temp", "1e39"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			err := run(c.args)
			if err == nil {
				t.Fatalf("%v was accepted, want a refusal", c.args)
			}
			if !strings.Contains(err.Error(), c.flag) {
				t.Errorf("error %q does not name %s", err, c.flag)
			}
			// It must be refused before the model is loaded: a run that reports the flag only
			// after paying for a load is still spending the user's time on it.
			if strings.Contains(err.Error(), "gguf") {
				t.Errorf("error %q came from the loader, not the flag check", err)
			}
		})
	}
}

// TestCacheFlagsAreValidatedBeforeTheModelLoads covers the three rejections in cacheFlags.
//
// They run before the model is opened, which is the point: an operator who mistyped a cache
// size should be told about it in milliseconds rather than after a multi-gigabyte load. That
// ordering is also what makes these testable without a model, which is why the table drives
// validate directly instead of going through serve or chat.
//
// The block-size case is the one with a real defect behind it. --block-size alone was
// accepted by chat and silently ignored: the flag sizes how a pool divides its blocks, and
// without --blocks there is no pool, so the engine kept its contiguous cache and reserved a
// whole context per request. The operator who passed the flag read "kv cache: contiguous" as
// the size they asked for. autoBlocks now separates the commands that size a pool themselves
// (chat, from the model's context) from the ones where the flag would do nothing.
func TestCacheFlagsAreValidatedBeforeTheModelLoads(t *testing.T) {
	build := func(t *testing.T, blocks, blockSize, workers int, registerWorkers bool) cacheFlags {
		t.Helper()
		fs := flag.NewFlagSet("t", flag.ContinueOnError)
		c := registerCacheFlags(fs, registerWorkers)
		if err := fs.Set("blocks", fmt.Sprint(blocks)); err != nil {
			t.Fatalf("set blocks: %v", err)
		}
		if err := fs.Set("block-size", fmt.Sprint(blockSize)); err != nil {
			t.Fatalf("set block-size: %v", err)
		}
		if registerWorkers {
			if err := fs.Set("workers", fmt.Sprint(workers)); err != nil {
				t.Fatalf("set workers: %v", err)
			}
		}
		return c
	}

	t.Run("the zero value passes", func(t *testing.T) {
		if err := build(t, 0, 0, 0, false).validate("t", false); err != nil {
			t.Errorf("all-zero cache flags were refused: %v", err)
		}
	})

	t.Run("blocks alone passes", func(t *testing.T) {
		if err := build(t, 8, 0, 0, false).validate("t", false); err != nil {
			t.Errorf("--blocks alone was refused: %v", err)
		}
	})

	for _, c := range []struct {
		name      string
		blocks    int
		blockSize int
		want      string
	}{
		{"blocks negative", -1, 0, "--blocks must not be negative"},
		{"block-size negative", 0, -1, "--block-size must not be negative"},
	} {
		t.Run(c.name, func(t *testing.T) {
			err := build(t, c.blocks, c.blockSize, 0, false).validate("t", false)
			if err == nil {
				t.Fatalf("validate accepted blocks=%d block-size=%d", c.blocks, c.blockSize)
			}
			if !strings.Contains(err.Error(), c.want) {
				t.Errorf("error %q does not contain %q; a single sentence about "+
					"\"the cache flags\" would leave the reader re-reading their command line",
					err, c.want)
			}
		})
	}

	t.Run("workers negative", func(t *testing.T) {
		err := build(t, 0, 0, -1, true).validate("t", false)
		if err == nil {
			t.Fatal("validate accepted a negative --workers")
		}
		if !strings.Contains(err.Error(), "--workers must not be negative") {
			t.Errorf("error %q does not name --workers", err)
		}
	})

	t.Run("block-size without blocks", func(t *testing.T) {
		err := build(t, 0, 16, 0, false).validate("serve", false)
		if err == nil {
			t.Fatal("a block size with no pool to divide was accepted")
		}
		// The message has to explain the consequence, not just the rule: "needs --blocks"
		// alone reads as a syntactic requirement rather than as memory being reserved.
		for _, want := range []string{"--block-size needs --blocks", "whole context"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not contain %q", err, want)
			}
		}
	})

	t.Run("block-size alone is fine when the caller sizes the pool", func(t *testing.T) {
		// chat computes --blocks from the model's context, so a block size on its own is
		// meaningful there and the same command line must not be refused.
		if err := build(t, 0, 16, 0, false).validate("chat", true); err != nil {
			t.Errorf("a block size was refused for a command that sizes its own pool: %v", err)
		}
	})

	t.Run("the prefix names the command", func(t *testing.T) {
		// serve and chat register the same flags, so the prefix is the only thing that tells a
		// reader which subcommand rejected them.
		err := build(t, -1, 0, 0, false).validate("serve", false)
		if err == nil {
			t.Fatal("validate accepted negative --blocks")
		}
		if !strings.HasPrefix(err.Error(), "serve: ") {
			t.Errorf("error %q does not start with the command name", err)
		}
	})
}

// TestBenchRejectsBadCountsBeforeOpeningTheModel covers the three numeric flags bench validates
// up front.
//
// They run before the model is opened, which is what makes this test cheap and what makes the
// validation worth having: bench is the command most likely to be pointed at a large
// checkpoint, so a mistyped count should be answered in microseconds rather than after a
// multi-gigabyte load.
//
// --requests is the one with a subtlety. Zero has a documented meaning -- one request per
// concurrency slot -- and the loop reaches that behaviour with "total <= 0", so a negative
// value used to behave exactly like zero. The comment says why that is wrong here rather than
// harmless: the request count is the sample size, and a mistyped one is not a smaller
// measurement but a different one.
func TestBenchRejectsBadCountsBeforeOpeningTheModel(t *testing.T) {
	// A path that cannot exist, so nothing but the count checks can succeed. If one of them
	// ever moved after the load, this would report a file error instead of the flag error and
	// the mismatch would be visible.
	t.Setenv("ORBIX_MODEL", filepath.Join(t.TempDir(), "missing.gguf"))

	for _, c := range []struct {
		name string
		args []string
		want string
	}{
		{"concurrency zero", []string{"--concurrency", "0"}, "--concurrency must be at least 1"},
		{"concurrency negative", []string{"--concurrency", "-1"}, "--concurrency must be at least 1"},
		{"max-tokens zero", []string{"--max-tokens", "0"}, "--max-tokens must be at least 1"},
		{"max-tokens negative", []string{"--max-tokens", "-5"}, "--max-tokens must be at least 1"},
		{"requests negative", []string{"--requests", "-1"}, "--requests must not be negative"},
	} {
		t.Run(c.name, func(t *testing.T) {
			err := cmdBench(c.args)
			if err == nil {
				t.Fatalf("cmdBench(%v) returned nil", c.args)
			}
			if !strings.Contains(err.Error(), c.want) {
				t.Errorf("error %q does not contain %q; a model error here would mean the "+
					"check had moved after the load", err, c.want)
			}
			if strings.Contains(err.Error(), "no such file") {
				t.Errorf("error %q mentions the model file, so this flag was rejected by the "+
					"load failing rather than by the check", err)
			}
		})
	}

	// The negative-requests message has to say what zero means, or a caller cannot tell
	// whether the fix is 0 or 1.
	t.Run("the requests message explains zero", func(t *testing.T) {
		err := cmdBench([]string{"--requests", "-1"})
		if err == nil {
			t.Fatal("cmdBench accepted --requests -1")
		}
		if !strings.Contains(err.Error(), "one per concurrency slot") {
			t.Errorf("error %q does not say what 0 means", err)
		}
	})
}

// TestBenchRejectsUnknownPolicyBeforeOpeningTheModel covers the policy name, which used to
// be parsed only after the checkpoint was opened, so a typo cost a full model load first.
// serve already validates it before its own load; bench has the same reason.
func TestBenchRejectsUnknownPolicyBeforeOpeningTheModel(t *testing.T) {
	t.Setenv("ORBIX_MODEL", filepath.Join(t.TempDir(), "missing.gguf"))

	err := cmdBench([]string{"--policy", "bogus"})
	if err == nil {
		t.Fatal("cmdBench accepted an unknown scheduling policy")
	}
	for _, want := range []string{"bogus", "fifo", "shortest", "fair"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %q", err, want)
		}
	}
	if strings.Contains(err.Error(), "no such file") {
		t.Errorf("error %q mentions the model file, so the policy was rejected by the load "+
			"failing rather than by the flag check", err)
	}
}

// TestBenchPrefixCacheNeedsAPagedPool is the bench counterpart to the serve check of the same
// name, and it covers a flag whose absence is invisible rather than noisy.
//
// --prefix-cache without --blocks leaves the contiguous cache in place. Nothing fails: the run
// completes, and the "reused: N prompt positions" line the flag exists to produce is simply
// never printed, because contiguous caches have no blocks to share. A reader comparing that
// absence against a run that did reuse cannot tell "reuse does not pay here" from "reuse was
// never on", which is why this is refused before the model opens rather than reported after.
//
// The message is asserted for both halves a caller needs: the flag they passed and the flag it
// requires. "cache flags are inconsistent" would leave them diffing their command line against
// the help text.
func TestBenchPrefixCacheNeedsAPagedPool(t *testing.T) {
	t.Setenv("ORBIX_MODEL", filepath.Join(t.TempDir(), "missing.gguf"))

	err := cmdBench([]string{"--prefix-cache"})
	if err == nil {
		t.Fatal("cmdBench accepted --prefix-cache without --blocks")
	}
	for _, want := range []string{"--prefix-cache", "--blocks"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not name %q", err, want)
		}
	}
	// Rejected by the check, not by the load: the same ordering assertion the count test makes.
	if strings.Contains(err.Error(), "no such file") {
		t.Errorf("error %q mentions the model file, so the flags reached the load before "+
			"being validated", err)
	}

	// The combinations that must keep working. A block size is optional, and --blocks without
	// --prefix-cache is an ordinary paged run with no reuse.
	for _, c := range []struct {
		name string
		args []string
	}{
		{"pool alone", []string{"--blocks", "8"}},
		{"pool with a block size", []string{"--prefix-cache", "--blocks", "8", "--block-size", "16"}},
		{"pool with reuse and no block size", []string{"--prefix-cache", "--blocks", "8"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			err := cmdBench(c.args)
			if err == nil {
				return // got past the flag checks, which is all this asserts
			}
			if strings.Contains(err.Error(), "prefix-cache needs") {
				t.Errorf("cmdBench(%v) was refused by the flag check: %v", c.args, err)
			}
		})
	}
}

// TestVersionJSONReportsCgoConsistently covers the two cgo fields and their relationship.
//
// The object carries both because they answer different questions: cgo is a bool derived from the
// build tag when debug info is unavailable, and cgo_enabled carries the recorded setting as a
// string when the binary still has it. Neither is redundant -- stripping the build info drops the
// string and leaves the bool, which is exactly when the fallback to the compile-time tag matters.
//
// What is checkable is that they agree whenever both are present: cgo is true exactly when
// cgo_enabled reads "1". A change that made one drift from the other would answer "is this binary
// cgo-free" two ways in one object.
func TestVersionJSONReportsCgoConsistently(t *testing.T) {
	out := captureStdout(t, func() {
		if err := run([]string{"version", "-json"}); err != nil {
			t.Fatalf("version -json: %v", err)
		}
	})
	var got struct {
		Cgo        bool    `json:"cgo"`
		CgoEnabled *string `json:"cgo_enabled"`
		Platform   string  `json:"platform"`
	}
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("version -json did not produce JSON: %v\n%s", err, out)
	}

	// The test binary is built the same way the package is, so build info is present; if it
	// ever is not, the assertion below should say so rather than pass vacuously.
	if got.CgoEnabled == nil {
		// A failure rather than a skip. The comment above says the absence "should say so rather
		// than pass vacuously", and a skip is the vacuous pass it describes: `go test` reports the
		// run as successful and lists the test as skipped, which nobody reads. The test binary is
		// built the same way the package is, so build info is present under every configuration
		// this repository's gates use; if it ever is not, that is news.
		t.Fatalf("this build carries no CGO_ENABLED setting, so the two cgo fields cannot be "+
			"compared; the test binary is built like the package, so this means the build "+
			"information was stripped rather than that the assertion does not apply. Output:\n%s",
			out)
	}
	switch *got.CgoEnabled {
	case "1":
		if !got.Cgo {
			t.Errorf("cgo_enabled is \"1\" but cgo is false: the object answers the same "+
				"question two ways\n%s", out)
		}
	case "0":
		if got.Cgo {
			t.Errorf("cgo_enabled is \"0\" but cgo is true\n%s", out)
		}
	default:
		t.Errorf("cgo_enabled = %q, want \"0\" or \"1\"", *got.CgoEnabled)
	}

	// The platform field is OS/arch with a slash, which is what a caller parses to decide
	// whether the binary is the one they expected.
	if strings.Count(got.Platform, "/") != 1 {
		t.Errorf("platform = %q, want os/arch", got.Platform)
	}
}

// TestHelpMentionsNoFlagTheCommandDoesNotAccept closes the gap the two rounds before this one
// found by hand, twice.
//
// TestHelpForACommandPrintsThatCommandsFlags checks that a command's help contains its own flags.
// Nothing checked the other direction, so help text could name a flag the command rejects. That
// happened: a shared string for --workers said a request "queued behind --max-active" waits the
// same, and --max-active is registered on serve and bench but not on run or chat, so
// `orbix run -h` documented a flag that `orbix run` refuses. A reader following the help gets a
// "flag provided but not defined" error and no reason to suspect the help.
//
// The check is mechanical: every --word in the output of `help <command>` must be a flag that
// command's FlagSet defines, or one of the few names the help legitimately refers to across
// commands (--model, which every command shares, and the values the flag package itself prints).
// It found the defect above when run against the tree that had it.
func TestHelpMentionsNoFlagTheCommandDoesNotAccept(t *testing.T) {
	// Flags one command's help names on purpose while describing another's. Kept short and
	// justified: an entry here is a claim that the reference is accurate, not a silencer.
	allowed := map[string]bool{
		"--model": true, // --model is on every command; the text may name it from any of them
	}

	for _, command := range []string{"run", "bench", "chat", "serve", "healthcheck", "model"} {
		t.Run(command, func(t *testing.T) {
			out := captureStderr(t, func() {
				if err := run([]string{"help", command}); err != nil && !errors.Is(err, flag.ErrHelp) {
					t.Fatalf("help %s: %v", command, err)
				}
			})

			// The flags this command actually defines, read from the same FlagSets the commands
			// register, so the two cannot drift.
			defined := commandFlagNames(t, command)

			for _, name := range flagsNamedIn(out) {
				if defined[name] || allowed[name] {
					continue
				}
				t.Errorf("help for %s names %s, which the command does not define; a reader who "+
					"follows that gets \"flag provided but not defined\" with nothing pointing "+
					"at the help text", command, name)
			}
		})
	}
}

// flagsNamedIn returns the --flag spellings in a help text, in order of first appearance.
func flagsNamedIn(text string) []string {
	var out []string
	seen := map[string]bool{}
	for _, tok := range strings.Fields(text) {
		// Strip trailing punctuation the prose adds: "--blocks," and "--max-active." are mentions.
		tok = strings.TrimRight(tok, ".,;:)")
		if !strings.HasPrefix(tok, "--") || len(tok) < 3 {
			continue
		}
		if seen[tok] {
			continue
		}
		seen[tok] = true
		out = append(out, tok)
	}
	return out
}

// commandFlagNames collects the flag names a command registers by running its setup with a
// FlagSet that records them.
//
// The commands parse into their own FlagSets inside runTo and friends, so this reads them the
// same way the help does -- by invoking the command with -h, which stops before any work -- and
// then asks the FlagSet it built. A command that gains a flag picks it up with no change here.
func commandFlagNames(t *testing.T, command string) map[string]bool {
	t.Helper()
	names := map[string]bool{}
	// The help output lists them one per line as "  -name value"; the flag package writes that
	// from the FlagSet it registered on. Reading it back is what keeps this in step without a
	// second registry to maintain.
	out := captureStderr(t, func() {
		if err := run([]string{command, "-h"}); err != nil && !errors.Is(err, flag.ErrHelp) {
			t.Fatalf("%s -h: %v", command, err)
		}
	})
	for _, line := range strings.Split(out, "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "-") || strings.HasPrefix(trimmed, "--") {
			continue
		}
		// The flag package prints one dash; the prose in the help strings uses two. Both spell
		// the same flag, so the table is keyed by the doubled form the comparison uses.
		name, _, _ := strings.Cut(trimmed, " ")
		if len(name) > 1 {
			names["--"+strings.TrimLeft(name, "-")] = true
		}
	}
	return names
}

// TestUsageBannerAndDispatchNameTheSameCommands closes a gap the per-command help tests leave
// open.
//
// Those tests check that each command answers `orbix help <name>`, and the banner is what
// `orbix help` prints; nothing compared the list in the banner with the dispatch that answers it.
// Renaming a case in the dispatch leaves the banner untouched, so both stay green while the
// banner advertises a command that no longer exists. Measured by renaming "bench" to "benchmark":
// `orbix bench` answered `unknown command "bench"` while `orbix help` still listed it.
func TestUsageBannerAndDispatchNameTheSameCommands(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatalf("pipe: %v", err)
	}
	saved := os.Stdout
	os.Stdout = w
	usage()
	os.Stdout = saved
	if err := w.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}
	out, err := io.ReadAll(r)
	if err != nil {
		t.Fatalf("read banner: %v", err)
	}

	var banner []string
	inBlock := false
	for _, line := range strings.Split(string(out), "\n") {
		switch {
		case strings.HasPrefix(line, "Commands:"):
			inBlock = true
		case !inBlock:
		case strings.TrimSpace(line) == "":
			inBlock = false
		default:
			banner = append(banner, strings.Fields(line)[0])
		}
	}
	if len(banner) != 9 {
		t.Fatalf("the banner lists %d commands, want 9: %v", len(banner), banner)
	}

	// The dispatch, read from the same source the arch guard reads: the first switch in main.go.
	src, err := os.ReadFile("main.go")
	if err != nil {
		t.Fatalf("read main.go: %v", err)
	}
	start := strings.Index(string(src), "switch")
	if start < 0 {
		t.Fatal("main.go has no switch")
	}
	body := string(src)[start:]
	if end := strings.Index(body, "\n\t}\n"); end >= 0 {
		body = body[:end]
	}
	var dispatch []string
	for _, line := range strings.Split(body, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "case ") {
			continue
		}
		for _, part := range strings.Split(strings.TrimPrefix(line, "case "), ",") {
			part = strings.TrimSpace(part)
			if !strings.HasPrefix(part, `"`) {
				continue
			}
			if q := strings.Index(part[1:], `"`); q >= 0 {
				part = part[:q+2]
			}
			if name := strings.Trim(part, `"`); !strings.HasPrefix(name, "-") {
				dispatch = append(dispatch, name)
			}
		}
	}
	if len(dispatch) != 9 {
		t.Fatalf("the dispatch has %d commands, want 9: %v", len(dispatch), dispatch)
	}

	slices.Sort(banner)
	slices.Sort(dispatch)
	if !slices.Equal(banner, dispatch) {
		t.Errorf("the banner advertises %v but the dispatch accepts %v; a name in one and not "+
			"the other means `orbix <name>` fails while `orbix help` still offers it", banner, dispatch)
	}
}

// TestRunPromptHandlesTheSeparator covers the `--` branch of promptFromArgs, which nothing drove.
//
// The separator is what lets a prompt start with a dash: `orbix run -- "-5 degrees outside"`.
// Where flag.Parse leaves it depends on what came before it -- consumed after the flags, or still
// in fs.Args() when Parse stopped at an earlier non-flag word -- and the branch has to strip it
// from the prompt either way. Neither the separator nor a leading-dash prompt appeared in the
// existing table, and flipping `case at >= 0` to `> 0` or `words[at+1:]` to `words[at-1]` left the
// package green on 2026-12-10: the first put a literal "--" into the prompt when the separator was
// the first remaining word, the second panicked with a negative slice bound on the same input.
func TestRunPromptHandlesTheSeparator(t *testing.T) {
	cases := []struct {
		name string
		args []string
		want string
	}{
		// Parse consumes the separator: fs.Args() no longer holds it, and the words after it are
		// the prompt, dash and all.
		{"separator before a dash prompt", []string{"--", "-5 degrees outside"}, "-5 degrees outside"},
		// Parse stopped at a non-flag word, so the separator is still in fs.Args() and has to be
		// dropped from the middle.
		{"separator between words", []string{"hello", "--", "world"}, "hello world"},
		// Two separators: the first terminates parsing, the second survives into fs.Args() at
		// index 0. Stripping it from the front is the case `at > 0` lost.
		{"separator as the first remaining word", []string{"--", "--", "x"}, "x"},
		// No separator at all still joins every word.
		{"no separator", []string{"hello", "world"}, "hello world"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			fs := flag.NewFlagSet("run", flag.ContinueOnError)
			fs.SetOutput(nil)
			if err := fs.Parse(c.args); err != nil {
				t.Fatalf("Parse(%v): %v", c.args, err)
			}
			got, err := promptFromArgs(fs, c.args)
			if err != nil {
				t.Fatalf("promptFromArgs(%v): %v", c.args, err)
			}
			if got != c.want {
				t.Errorf("promptFromArgs(%v) = %q, want %q", c.args, got, c.want)
			}
		})
	}
}

// TestRunStatsNotesAWindowCutOnlyWhenItCutSomething covers the two halves of the cut note.
//
// The note says the window cut the budget, so it belongs on a run that asked for more than the
// window had. Two shapes must not print it: a run that fits exactly (nothing was cut) and a run
// where the model stopped itself (fewer tokens, but the window had room). The second is why the
// condition tests the cache being full rather than just `n < maxTokens`; the first is why it also
// tests `n < maxTokens`. Relaxing the `&&` to `||` left the package green on 2026-12-10 and made
// an exact-fit run claim its budget had been cut.
//
// The prompt length is measured rather than assumed: the fixture's tokenizer decides it, and a
// hard-coded number would pin the vocabulary instead of the boundary.
func TestRunStatsNotesAWindowCutOnlyWhenItCutSomething(t *testing.T) {
	const nCtx = 64
	path := gguftest.Model{NoEOS: true, ContextLen: nCtx}.Write(t, t.TempDir())
	prompt := strings.Repeat("word ", 5)

	stats := func(maxTokens int) string {
		t.Helper()
		out := captureStderr(t, func() {
			if err := cmdRun([]string{"--model", path, "--max-tokens", fmt.Sprint(maxTokens),
				"--stats", prompt}); err != nil {
				t.Fatalf("cmdRun(max-tokens %d): %v", maxTokens, err)
			}
		})
		return out
	}

	// The prompt's own length, then the room the window leaves for generation.
	first := stats(1)
	m := regexp.MustCompile(`prompt: (\d+) tokens`).FindStringSubmatch(first)
	if m == nil {
		t.Fatalf("the stats report has no prompt line:\n%q", first)
	}
	promptTokens, err := strconv.Atoi(m[1])
	if err != nil {
		t.Fatalf("prompt token count %q: %v", m[1], err)
	}
	room := nCtx - promptTokens
	if room < 2 {
		t.Fatalf("the fixture leaves %d tokens of room, too few for a boundary", room)
	}

	// Exactly the room: the budget was reached, not cut, so no note.
	if out := stats(room); strings.Contains(out, "window is full") {
		t.Errorf("a budget of %d against %d tokens of room reported a cut:\n%q", room, room, out)
	}
	// One more than the room: the window cut it, so the note appears and names both numbers.
	over := stats(room + 1)
	if !strings.Contains(over, "window is full") {
		t.Errorf("a budget of %d against %d tokens of room did not report the cut:\n%q",
			room+1, room, over)
	}
	if want := fmt.Sprintf("%d-token window", nCtx); !strings.Contains(over, want) {
		t.Errorf("the note does not name the %s:\n%q", want, over)
	}
}

// TestBenchRefusesAPromptThatEncodesToNothing covers the zero-token prompt on a model without
// a BOS id. The earlier length guards only caught a prompt past the window, so this case loaded
// the model, printed the banner, and then failed inside the engine as "engine: empty prompt" on
// the single path and as "8 scenario(s) failed" on --suite -- neither naming --prompt. run, chat
// and serve all refuse after encoding, and bench now does too, in both its paths.
func TestBenchRefusesAPromptThatEncodesToNothing(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 128, BOSID: -1}.Write(t, t.TempDir())
	for _, c := range []struct {
		name string
		args []string
	}{
		{"single", []string{"bench", "--model", path, "--prompt", "", "--max-tokens", "2", "--requests", "1"}},
		{"suite", []string{"bench", "--model", path, "--suite", "--prompt", "", "--repeat", "1"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			var err error
			_ = captureStdout(t, func() { err = run(c.args) })
			if err == nil {
				t.Fatal("bench accepted a prompt that encodes to no tokens")
			}
			for _, want := range []string{"--prompt", "no tokens", "non-empty prompt"} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not mention %q", err, want)
				}
			}
		})
	}
}
