package main

// These are property tests for the rules the CLI's history of user-visible fixes
// converged on. The rest of the package is a table of the concrete values each fix
// was measured against; here the same rules are driven across a domain of values and
// combinations, so narrowing a check back to the one value a table used fails.
//
// The rules are:
//
//   - an invalid flag combination is refused before the model is opened, the refusal
//     names the flag and its data, and main's mapping makes it exit 1;
//   - every legal boundary value (0 where it is documented, 1 where it is the floor,
//     enormous values where no upper bound exists) reaches the model load instead of
//     being refused, and the shared registration keeps each flag in its own field;
//   - healthcheck's exit status is decided by the response status and body, with
//     every status other than 200 failing and naming its own code;
//   - an error message carries the value it is about and not a neighbouring one;
//   - truncation is total for every budget, including the ones below the ellipsis.

import (
	"bytes"
	"context"
	"flag"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/pplmx/orbix/internal/engine"
	"github.com/pplmx/orbix/internal/gguftest"
	"github.com/pplmx/orbix/internal/llama"
)

// historyAbsentModel is a path no test creates. Reaching it is how a test observes
// that flag validation passed: the model open is the next step, and its error names
// this string. An error that names it instead of a flag means the flag was not
// checked before the load, which is the ordering these tests are about.
const historyAbsentModel = "history-property-absent-model.gguf"

// historyExit maps an error through the same function main uses, so the status and
// the stderr line are the ones a script would see.
func historyExit(t *testing.T, err error) (int, string) {
	t.Helper()
	var stderr bytes.Buffer
	return report(err, &stderr), stderr.String()
}

// TestHistoryInvalidFlagCombinationsRefusedBeforeModelLoad sweeps each command's
// numeric and enum flags over illegal values, and asserts three things together:
// the error names the flag (not the missing model), the model path was never
// touched, and the exit status is non-zero.
//
// Regression: 2ad7e26 negative --requests, --ctx and bench counts were reinterpreted as the default
// Regression: f06ecdf serve --max-tokens -5 was replaced by 256 instead of refused
// Regression: a25b7f4 bench --repeat without --suite was ignored and exited 0
// Regression: b584074 serve --log-format was checked only after the checkpoint loaded
// Regression: 6624eee serve --addr was rejected only by net.Listen after the load
// Regression: 97d93a4 bench --suite accepted flags it never read
// Regression: 5f009b7 bench --prefix-cache without --blocks panicked after measuring
// Regression: 79a8b78 serve accepted --block-size without --blocks and ignored it
func TestHistoryInvalidFlagCombinationsRefusedBeforeModelLoad(t *testing.T) {
	type invocation struct {
		name string
		args []string
		want []string // substrings the message must carry, usually the flag name
		data []string // values the message must carry, where it carries them
	}

	var cases []invocation

	// run: each numeric flag at several negatives and the ends of the integer range,
	// plus the non-finite floats that pass every range comparison. Multiple values per
	// flag is the point: a check narrowed to -1 fails on -2.
	for _, tc := range []struct {
		flag   string
		values []string
	}{
		{"--max-tokens", []string{"-1", "-2", "-1000000", "-9223372036854775808"}},
		{"--workers", []string{"-1", "-2", "-1000000", "-9223372036854775808"}},
		{"--ctx", []string{"-1", "-2", "-1000000", "-9223372036854775808"}},
		{"--temp", []string{"-1", "-0.5", "NaN", "Inf", "-Inf"}},
		{"--top-k", []string{"-1", "-2", "-1000000", "-9223372036854775808"}},
		{"--top-p", []string{"-0.1", "-2", "1.0001", "2", "NaN", "Inf"}},
	} {
		for _, value := range tc.values {
			cases = append(cases, invocation{
				name: "run " + tc.flag + " " + value,
				args: []string{"run", "--model", historyAbsentModel, tc.flag, value, "hi"},
				want: []string{tc.flag},
			})
		}
	}

	// chat: the same flags, plus the zero budget and a negative block size. chat keeps
	// --block-size without --blocks legal (it sizes the pool itself), so only the
	// negative form belongs here.
	for _, value := range []string{"0", "-1", "-2", "-9223372036854775808"} {
		cases = append(cases,
			invocation{
				name: "chat --max-tokens " + value,
				args: []string{"chat", "--model", historyAbsentModel, "--max-tokens", value},
				want: []string{"--max-tokens"},
			},
		)
	}
	for _, tc := range []struct {
		flag   string
		values []string
	}{
		{"--workers", []string{"-1", "-7", "-9223372036854775808"}},
		{"--block-size", []string{"-1", "-16", "-9223372036854775808"}},
		{"--blocks", []string{"-1", "-4", "-9223372036854775808"}},
		{"--temp", []string{"-1", "NaN", "Inf"}},
		{"--top-k", []string{"-1", "-9"}},
		{"--top-p", []string{"-0.5", "1.5", "NaN", "Inf"}},
	} {
		for _, value := range tc.values {
			cases = append(cases, invocation{
				name: "chat " + tc.flag + " " + value,
				args: []string{"chat", "--model", historyAbsentModel, tc.flag, value},
				want: []string{tc.flag},
			})
		}
	}

	// serve: numeric bounds, the two flags that need a pool, and the three syntax
	// checks that have to run before the checkpoint does.
	for _, tc := range []struct {
		flag   string
		values []string
	}{
		{"--max-active", []string{"0", "-1", "-9223372036854775808"}},
		{"--max-queued", []string{"-1", "-8", "-9223372036854775808"}},
		{"--max-tokens", []string{"0", "-1", "-5", "-9223372036854775808"}},
		{"--workers", []string{"-1", "-3", "-9223372036854775808"}},
		{"--blocks", []string{"-1", "-2", "-9223372036854775808"}},
		{"--block-size", []string{"-1", "-32", "-9223372036854775808"}},
	} {
		for _, value := range tc.values {
			cases = append(cases, invocation{
				name: "serve " + tc.flag + " " + value,
				args: []string{"serve", "--model", historyAbsentModel, tc.flag, value},
				want: []string{tc.flag},
			})
		}
	}
	for _, addr := range []string{"not-an-addr", "127.0.0.1", "127.0.0.1:http", "host:port", "127.0.0.1:70000"} {
		c := invocation{
			name: "serve --addr " + strconv.Quote(addr),
			args: []string{"serve", "--model", historyAbsentModel, "--addr", addr},
			want: []string{"--addr"},
		}
		c.data = []string{addr}
		cases = append(cases, c)
	}
	for _, endpoint := range []string{
		"not-a-url", "localhost:4318", "ftp://collector:4318", "http://", "grpc://localhost:4317",
	} {
		cases = append(cases, invocation{
			name: "serve --otlp-endpoint " + strconv.Quote(endpoint),
			args: []string{"serve", "--model", historyAbsentModel, "--otlp-endpoint", endpoint},
			want: []string{"--otlp-endpoint"},
			data: []string{endpoint},
		})
	}
	cases = append(cases,
		invocation{
			name: "serve --block-size without --blocks",
			args: []string{"serve", "--model", historyAbsentModel, "--block-size", "16"},
			want: []string{"--block-size", "--blocks"},
		},
		invocation{
			name: "serve --prefix-cache without a pool",
			args: []string{"serve", "--model", historyAbsentModel, "--prefix-cache"},
			want: []string{"--prefix-cache", "--blocks"},
		},
		invocation{
			name: "serve negative --shutdown-grace",
			args: []string{"serve", "--model", historyAbsentModel, "--shutdown-grace", "-1s"},
			want: []string{"--shutdown-grace"},
		},
		invocation{
			name: "serve --log-format outside the choices",
			args: []string{"serve", "--model", historyAbsentModel, "--log-format", "yaml"},
			want: []string{"--log-format"},
			data: []string{"yaml"},
		},
		invocation{
			name: "serve --policy outside the choices",
			args: []string{"serve", "--model", historyAbsentModel, "--policy", "bogus"},
			want: []string{"bogus"},
		},
	)

	// bench: counts, the pool-dependent flags, and the two halves of --repeat.
	for _, tc := range []struct {
		flag   string
		values []string
	}{
		{"--concurrency", []string{"0", "-1", "-4", "-9223372036854775808"}},
		{"--max-tokens", []string{"0", "-1", "-1000", "-9223372036854775808"}},
		{"--requests", []string{"-1", "-2", "-9223372036854775808"}},
		{"--workers", []string{"-1", "-5", "-9223372036854775808"}},
		{"--blocks", []string{"-1", "-6", "-9223372036854775808"}},
		{"--block-size", []string{"-1", "-16", "-9223372036854775808"}},
	} {
		for _, value := range tc.values {
			cases = append(cases, invocation{
				name: "bench " + tc.flag + " " + value,
				args: []string{"bench", "--model", historyAbsentModel, tc.flag, value},
				want: []string{tc.flag},
			})
		}
	}
	cases = append(cases,
		invocation{
			name: "bench --block-size without --blocks",
			args: []string{"bench", "--model", historyAbsentModel, "--block-size", "16"},
			want: []string{"--block-size", "--blocks"},
		},
		invocation{
			name: "bench --prefix-cache without a pool",
			args: []string{"bench", "--model", historyAbsentModel, "--prefix-cache"},
			want: []string{"--prefix-cache", "--blocks"},
		},
		invocation{
			name: "bench --repeat without --suite",
			args: []string{"bench", "--model", historyAbsentModel, "--repeat", "3"},
			want: []string{"--repeat", "--suite"},
		},
		invocation{
			name: "bench --suite --repeat 0",
			args: []string{"bench", "--model", historyAbsentModel, "--suite", "--repeat", "0"},
			want: []string{"--repeat"},
			data: []string{"0"},
		},
		invocation{
			name: "bench --suite --repeat -1",
			args: []string{"bench", "--model", historyAbsentModel, "--suite", "--repeat", "-1"},
			want: []string{"--repeat"},
			data: []string{"-1"},
		},
		invocation{
			name: "bench --suite --concurrency is ignored by the suite",
			args: []string{"bench", "--model", historyAbsentModel, "--suite", "--concurrency", "2"},
			want: []string{"--concurrency"},
		},
		invocation{
			name: "bench --suite --policy is ignored by the suite",
			args: []string{"bench", "--model", historyAbsentModel, "--suite", "--policy", "fair"},
			want: []string{"--policy"},
		},
	)

	// The commands whose own argument handling is the rejection, and which therefore
	// never reach a model at all.
	for _, n := range []int{0, 2, 3, 4, 9} {
		args := []string{"model", "inspect"}
		for i := 0; i < n; i++ {
			args = append(args, fmt.Sprintf("path-%d.gguf", i))
		}
		cases = append(cases, invocation{
			name: "model inspect with " + strconv.Itoa(n) + " paths",
			args: args,
			want: []string{"got " + strconv.Itoa(n)},
		})
	}
	cases = append(cases,
		invocation{
			name: "model inspect flag after the path",
			args: []string{"model", "inspect", "a.gguf", "--json"},
			want: []string{"--json", "before the path"},
		},
		invocation{
			name: "model without a subcommand",
			args: []string{"model"},
			want: []string{"missing subcommand"},
		},
		invocation{
			name: "model with an unknown subcommand",
			args: []string{"model", "wat"},
			want: []string{"wat"},
		},
		invocation{
			name: "version with an unknown argument",
			args: []string{"version", "--nope"},
			want: []string{"--nope"},
		},
		invocation{
			name: "unknown command",
			args: []string{"wat"},
			want: []string{"wat"},
		},
		invocation{
			name: "healthcheck zero timeout",
			args: []string{"healthcheck", "--addr", "http://127.0.0.1:1", "--timeout", "0s"},
			want: []string{"--timeout", "must be positive"},
			data: []string{"0s"},
		},
		invocation{
			name: "healthcheck negative timeout",
			args: []string{"healthcheck", "--addr", "http://127.0.0.1:1", "--timeout", "-1s"},
			want: []string{"--timeout", "must be positive"},
			data: []string{"-1s"},
		},
	)

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := run(c.args)
			if err == nil {
				t.Fatalf("run(%v) = nil; the invocation is invalid and must be refused", c.args)
			}
			msg := err.Error()
			for _, want := range c.want {
				if !strings.Contains(msg, want) {
					t.Errorf("error %q does not carry %q; the refusal has to name what was wrong", msg, want)
				}
			}
			for _, want := range c.data {
				if !strings.Contains(msg, want) {
					t.Errorf("error %q does not carry the value %q it is about", msg, want)
				}
			}
			if strings.Contains(strings.Join(c.args, " "), historyAbsentModel) &&
				strings.Contains(msg, historyAbsentModel) {
				t.Errorf("error %q names the absent model, so validation ran after the open", msg)
			}

			status, stderr := historyExit(t, err)
			if status != 1 {
				t.Errorf("report() = %d, want 1 for a refused invocation", status)
			}
			if !strings.HasPrefix(stderr, "orbix: ") {
				t.Errorf("stderr line %q does not start with the program name", stderr)
			}
			for _, want := range c.want {
				if !strings.Contains(stderr, want) {
					t.Errorf("stderr line %q does not carry %q", stderr, want)
				}
			}
		})
	}
}

// TestHistoryLegalFlagBoundariesAccepted drives the other side: zero where the flag
// documents it, one at each floor, and very large values where the validation has no
// upper bound. Without this half every refusal above could be satisfied by a check
// that rejects everything.
//
// The final subtest pins that the shared flag registration puts each value in its own
// field. The values are pairwise distinct, so a copy that swaps two fields fails even
// though both fields accept the swapped value.
//
// Regression: 08b221b chat keeps --block-size without --blocks, which it sizes itself
// Regression: dd92439 --repeat is honoured by --suite
// Regression: f06ecdf --max-tokens below 1 is served's refusal, not run's
func TestHistoryLegalFlagBoundariesAccepted(t *testing.T) {
	t.Run("run", func(t *testing.T) {
		cases := []runFlags{
			{},
			{sampling: samplingFlags{temp: math.SmallestNonzeroFloat64}},
			{sampling: samplingFlags{temp: float64(math.MaxFloat32)}},
			{sampling: samplingFlags{topK: 1, topP: 1}},
			{sampling: samplingFlags{topK: 1_000_000}},
			{sampling: samplingFlags{topK: 0, topP: 0}},
			{workers: 1},
			{workers: 1_000_000},
			{maxTokens: 0}, // run's documented prefill-only value
			{maxTokens: 1},
			{maxTokens: math.MaxInt},
			{contextLen: 0},
			{contextLen: 1},
		}
		for _, v := range cases {
			if err := validateRunFlags(v); err != nil {
				t.Errorf("validateRunFlags(%+v) = %v, want nil", v, err)
			}
		}
	})

	t.Run("bench", func(t *testing.T) {
		cases := []benchFlags{
			{concurrency: 1, maxTokens: 1, requests: 0, repeat: 1,
				cache: newCacheFlags(0, 0), visit: flagsFor()},
			{concurrency: math.MaxInt, maxTokens: math.MaxInt, requests: math.MaxInt, repeat: 1,
				cache: newCacheFlags(0, 0), visit: flagsFor()},
			{concurrency: 64, maxTokens: 4096, requests: 100, repeat: 1,
				cache: newCacheFlags(16, 8), prefixCache: true,
				visit: flagsFor("prefix-cache", "blocks", "block-size")},
			{concurrency: 1, maxTokens: 1, requests: 0, repeat: 1,
				cache: newCacheFlags(0, 1), prefixCache: true, visit: flagsFor("prefix-cache", "blocks")},
			{concurrency: 1, maxTokens: 8, requests: 0, repeat: 1, suite: true,
				cache: newCacheFlags(0, 0),
				visit: flagsFor("suite", "model", "max-tokens", "prompt", "workers", "repeat")},
			{concurrency: 1, maxTokens: 8, requests: 0, repeat: 1000, suite: true,
				cache: newCacheFlags(0, 0), visit: flagsFor("suite", "repeat")},
		}
		for _, v := range cases {
			if err := validateBenchFlags(v); err != nil {
				t.Errorf("validateBenchFlags(%+v) = %v, want nil", v, err)
			}
		}
	})

	t.Run("chat sizes its own pool", func(t *testing.T) {
		// autoBlocks=true is what makes a block size without --blocks legal here and
		// illegal in serve and bench. The value is passed, not ignored: it must reach
		// the model load rather than a validation error.
		if err := (cacheFlags{
			blockSize: new(int), blocks: new(int), workers: new(int),
		}).validate("chat", true); err != nil {
			t.Errorf("chat refused the zero cache flags: %v", err)
		}
		blockSize, blocks, workers := 32, 0, 4
		if err := (cacheFlags{blockSize: &blockSize, blocks: &blocks, workers: &workers}).validate("chat", true); err != nil {
			t.Errorf("chat refused --block-size without --blocks, which it sizes itself: %v", err)
		}
		err := cmdChat([]string{"--model", historyAbsentModel, "--block-size", "32",
			"--max-tokens", "1", "--temp", "0.5", "--top-k", "0", "--top-p", "1", "--workers", "4"})
		if err == nil || !strings.Contains(err.Error(), historyAbsentModel) {
			t.Errorf("cmdChat with legal boundary flags = %v, want the absent model's open error", err)
		}
	})

	t.Run("serve", func(t *testing.T) {
		base := func() serveFlags {
			return serveFlags{
				addr:      ":8080",
				maxTokens: 256,
				maxActive: 8,
				maxQueued: 0,
				logFormat: defaultLogFormat,
				cache:     newCacheFlags(0, 0),
			}
		}
		cases := []serveFlags{
			base(),
			func() serveFlags {
				f := base()
				f.addr = "127.0.0.1:0"
				f.maxTokens = 1
				f.maxActive = 1
				f.maxQueued = 0
				f.logFormat = "off"
				f.shutdownGrace = 0 // documented "do not wait"
				return f
			}(),
			func() serveFlags {
				f := base()
				f.addr = "[::1]:8080"
				f.maxTokens = math.MaxInt
				f.maxActive = math.MaxInt
				f.maxQueued = math.MaxInt
				f.logFormat = "json"
				f.shutdownGrace = 1000 * time.Hour
				f.cache = newCacheFlags(16, 8)
				f.prefixCache = true
				return f
			}(),
			func() serveFlags {
				f := base()
				f.addr = ":0"
				f.maxQueued = 1
				f.otlpEndpoint = "http://localhost:4318"
				return f
			}(),
			func() serveFlags {
				f := base()
				f.otlpEndpoint = "https://collector.example.com:443"
				return f
			}(),
			func() serveFlags {
				f := base()
				f.cache = newCacheFlags(32, 64)
				return f
			}(),
		}
		for _, v := range cases {
			if err := validateServeFlags(v); err != nil {
				t.Errorf("validateServeFlags(%+v) = %v, want nil", v, err)
			}
		}
	})

	t.Run("legal commands reach the model load", func(t *testing.T) {
		cases := [][]string{
			{"run", "--model", historyAbsentModel, "--max-tokens", "0", "hi"},
			{"run", "--model", historyAbsentModel, "--ctx", "0", "--workers", "1", "hi"},
			{"bench", "--model", historyAbsentModel, "--concurrency", strconv.Itoa(math.MaxInt),
				"--max-tokens", "1", "--requests", strconv.Itoa(math.MaxInt)},
			{"bench", "--model", historyAbsentModel, "--max-tokens", "1",
				"--blocks", "8", "--block-size", "16", "--prefix-cache"},
			{"serve", "--model", historyAbsentModel, "--addr", "127.0.0.1:0",
				"--max-tokens", "1", "--max-active", "1", "--shutdown-grace", "0s",
				"--log-format", "off"},
			{"serve", "--model", historyAbsentModel, "--otlp-endpoint", "http://localhost:4318",
				"--blocks", "8", "--block-size", "16", "--prefix-cache"},
		}
		for _, args := range cases {
			err := run(args)
			if err == nil || !strings.Contains(err.Error(), historyAbsentModel) {
				t.Errorf("run(%v) = %v, want the absent model's open error, so the flags must have parsed", args, err)
			}
		}
	})

	t.Run("shared registration keeps each value in its own field", func(t *testing.T) {
		fs := flag.NewFlagSet("history-shared", flag.ContinueOnError)
		fs.SetOutput(io.Discard)
		model := modelFlag(fs)
		maxTokens := maxTokensFlag(fs, 7)
		cache := registerCacheFlags(fs, true)
		var sampling samplingFlags
		registerSamplingFlags(fs, &sampling)

		// Every value is distinct, so putting any one of them in another field fails.
		args := []string{
			"--model", "history-model.gguf",
			"--max-tokens", "11",
			"--block-size", "13",
			"--blocks", "17",
			"--workers", "19",
			"--temp", "0.25",
			"--top-k", "23",
			"--top-p", "0.75",
		}
		if err := fs.Parse(args); err != nil {
			t.Fatalf("Parse(%v): %v", args, err)
		}
		if got, want := *model, "history-model.gguf"; got != want {
			t.Errorf("--model = %q, want %q", got, want)
		}
		if got, want := *maxTokens, 11; got != want {
			t.Errorf("--max-tokens = %d, want %d", got, want)
		}
		if got, want := *cache.blockSize, 13; got != want {
			t.Errorf("--block-size = %d, want %d", got, want)
		}
		if got, want := *cache.blocks, 17; got != want {
			t.Errorf("--blocks = %d, want %d", got, want)
		}
		if got, want := *cache.workers, 19; got != want {
			t.Errorf("--workers = %d, want %d", got, want)
		}
		if got, want := sampling.temp, 0.25; got != want {
			t.Errorf("--temp = %v, want %v", got, want)
		}
		if got, want := sampling.topK, 23; got != want {
			t.Errorf("--top-k = %d, want %d", got, want)
		}
		if got, want := sampling.topP, 0.75; got != want {
			t.Errorf("--top-p = %v, want %v", got, want)
		}

		// The defaults are defaults, not the last value parsed: a registration that
		// reused one variable would show up as a non-default here.
		fs2 := flag.NewFlagSet("history-shared-defaults", flag.ContinueOnError)
		fs2.SetOutput(io.Discard)
		model2 := modelFlag(fs2)
		maxTokens2 := maxTokensFlag(fs2, 7)
		cache2 := registerCacheFlags(fs2, false)
		if err := fs2.Parse(nil); err != nil {
			t.Fatalf("Parse(nil): %v", err)
		}
		if *model2 != "" || *maxTokens2 != 7 || *cache2.blockSize != 0 || *cache2.blocks != 0 {
			t.Errorf("defaults = model %q max-tokens %d block-size %d blocks %d, want \"\" 7 0 0",
				*model2, *maxTokens2, *cache2.blockSize, *cache2.blocks)
		}
		if cache2.workers != nil {
			t.Errorf("registerCacheFlags(workers=false) registered --workers: %v", *cache2.workers)
		}
	})
}

// TestHistoryHealthcheckExitStatusFollowsResponse drives the probe across the status
// and body space. The rule is exact: 200 plus {"status":"ok"} is the only success, so
// every other status -- including the 2xx codes a "status < 300" check would accept --
// exits 1 and the message names the code it actually received.
//
// Regression: 2c1bd74 a bare host:port was parsed as a URL instead of being refused with the fix
// Regression: f443c6a --addr carrying /healthz produced /healthz/healthz and a 404
func TestHistoryHealthcheckExitStatusFollowsResponse(t *testing.T) {
	cases := []struct {
		name    string
		status  int
		body    string
		healthy bool
		want    []string // data the failure message must carry
	}{
		{"200 with the model", http.StatusOK, `{"status":"ok","model":"history-tiny"}`, true, nil},
		{"201 created", http.StatusCreated, `{"status":"ok","model":"history-tiny"}`, false, []string{"201"}},
		{"202 accepted", http.StatusAccepted, `{"status":"ok","model":"history-tiny"}`, false, []string{"202"}},
		{"204 no content", http.StatusNoContent, "", false, []string{"204"}},
		{"206 partial", http.StatusPartialContent, `{"status":"ok","model":"history-tiny"}`, false, []string{"206"}},
		{"299 other success", 299, `{"status":"ok","model":"history-tiny"}`, false, []string{"299"}},
		{"400 bad request", http.StatusBadRequest, `{"status":"ok","model":"history-tiny"}`, false, []string{"400"}},
		{"404 not found", http.StatusNotFound, `{"status":"ok","model":"history-tiny"}`, false, []string{"404"}},
		{"418 teapot", http.StatusTeapot, `{"status":"ok","model":"history-tiny"}`, false, []string{"418"}},
		{"503 unavailable", http.StatusServiceUnavailable, `{"status":"ok","model":"history-tiny"}`, false, []string{"503"}},
		{"200 not ok", http.StatusOK, `{"status":"loading","model":"history-tiny"}`, false, []string{`"loading"`}},
		{"200 empty object", http.StatusOK, `{}`, false, []string{`""`}},
		{"200 json that is not the body", http.StatusOK, `<html>not json</html>`, false, []string{"decode body"}},
		{"200 empty body", http.StatusOK, "", false, []string{"decode body"}},
	}

	for _, quiet := range []bool{true, false} {
		t.Run("quiet="+strconv.FormatBool(quiet), func(t *testing.T) {
			for _, c := range cases {
				t.Run(c.name, func(t *testing.T) {
					srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
						w.WriteHeader(c.status)
						if c.body != "" {
							_, _ = io.WriteString(w, c.body)
						}
					}))
					defer srv.Close()

					args := []string{"--addr", srv.URL, "--timeout", "2s"}
					if quiet {
						args = append(args, "--quiet")
					}
					var out string
					var err error
					out = captureStdout(t, func() { err = cmdHealthcheck(args) })
					status, stderr := historyExit(t, err)

					if c.healthy {
						if status != 0 {
							t.Fatalf("healthcheck against a healthy %d = %d (%s), want 0", c.status, status, stderr)
						}
						if stderr != "" {
							t.Errorf("a successful healthcheck wrote %q to stderr", stderr)
						}
						if quiet {
							if out != "" {
								t.Errorf("--quiet printed %q on success", out)
							}
						} else {
							for _, want := range []string{srv.URL, "history-tiny"} {
								if !strings.Contains(out, want) {
									t.Errorf("the report %q does not name %q", out, want)
								}
							}
						}
						return
					}

					if status != 1 {
						t.Fatalf("healthcheck against status %d = %d, want 1", c.status, status)
					}
					if err == nil {
						t.Fatalf("healthcheck against status %d returned nil", c.status)
					}
					msg := err.Error()
					if !strings.Contains(msg, "healthcheck") {
						t.Errorf("error %q does not name the command", msg)
					}
					if !strings.HasPrefix(stderr, "orbix: ") || !strings.Contains(stderr, msg) {
						t.Errorf("stderr line %q does not carry the message %q", stderr, msg)
					}
					for _, want := range c.want {
						if !strings.Contains(msg, want) {
							t.Errorf("error %q does not carry %q", msg, want)
						}
					}
					if c.status != http.StatusOK {
						if !strings.Contains(msg, strconv.Itoa(c.status)) {
							t.Errorf("error %q does not name the status %d it received", msg, c.status)
						}
						if !strings.Contains(msg, "200") {
							t.Errorf("error %q does not name the status it wants", msg)
						}
					}
					// The code in the message is this response's, not a template's. The
					// comparison is against "answered N" because the URL in the same line
					// can contain a three-digit sequence that is also a status code.
					if c.status == http.StatusTeapot && strings.Contains(msg, "answered 503") {
						t.Errorf("418 message also carries 503, so the status is not read from the response: %q", msg)
					}
					if c.status == http.StatusServiceUnavailable && strings.Contains(msg, "answered 418") {
						t.Errorf("503 message also carries 418, so the status is not read from the response: %q", msg)
					}
				})
			}
		})
	}

	t.Run("unreachable", func(t *testing.T) {
		dead := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
		addr := dead.URL
		dead.Close()

		var err error
		_ = captureStdout(t, func() {
			err = cmdHealthcheck([]string{"--addr", addr, "--timeout", "2s", "--quiet"})
		})
		status, stderr := historyExit(t, err)
		if status != 1 {
			t.Fatalf("healthcheck against a closed server = %d, want 1", status)
		}
		if err == nil || !strings.Contains(err.Error(), addr) {
			t.Errorf("error = %v, want it to name the URL %q that was unreachable", err, addr)
		}
		if !strings.HasPrefix(stderr, "orbix: ") {
			t.Errorf("stderr line %q does not start with the program name", stderr)
		}
	})

	t.Run("the probe path is accepted in --addr", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/healthz" {
				http.NotFound(w, r)
				return
			}
			_, _ = io.WriteString(w, `{"status":"ok","model":"history-tiny"}`)
		}))
		defer srv.Close()

		for _, addr := range []string{srv.URL, srv.URL + "/", srv.URL + "///", srv.URL + "/healthz", srv.URL + "/healthz/"} {
			var err error
			_ = captureStdout(t, func() {
				err = cmdHealthcheck([]string{"--addr", addr, "--quiet", "--timeout", "2s"})
			})
			if status, stderr := historyExit(t, err); status != 0 {
				t.Errorf("healthcheck --addr %q = %d (%s), want 0", addr, status, stderr)
			}
		}
	})
}

// TestHistoryErrorMessagesCarryTheirOwnData drives pairs of invocations that differ
// only in the value that is wrong. Each message has to carry its own value and not the
// other one: a template that prints the flag but not the offending value cannot tell
// "the server answered 404" from "the body did not parse", and a message built from a
// neighbour's value sends the caller to the wrong fix.
//
// Regression: bfaa5f9 inspect path --json named the argument count but not the misplaced flag
// Regression: 54ac977 a negative cache flag named both flags instead of the one typed
// Regression: 73e7084 inspect's "got 0" did not say ORBIX_MODEL is not used
func TestHistoryErrorMessagesCarryTheirOwnData(t *testing.T) {
	type probe struct {
		name    string
		invoke  func() error
		want    []string
		notWant []string
	}
	var cases []probe

	// Argument counts: the count in the message is the count the command received.
	for _, n := range []int{0, 2, 3, 4, 7} {
		n := n
		args := []string{"model", "inspect"}
		for i := 0; i < n; i++ {
			args = append(args, fmt.Sprintf("count-%d.gguf", i))
		}
		want := []string{"got " + strconv.Itoa(n)}
		notWant := []string{"got " + strconv.Itoa(n+1)}
		if n == 0 {
			notWant = []string{"got 1"}
		}
		cases = append(cases, probe{
			name:   "inspect with " + strconv.Itoa(n) + " paths",
			invoke: func() error { return run(args) },
			want:   want, notWant: notWant,
		})
	}

	// Two misplaced flags produce their own names, not one shared sentence.
	for _, flagName := range []string{"--json", "--bogus"} {
		flagName := flagName
		other := "--bogus"
		if flagName == "--bogus" {
			other = "--json"
		}
		cases = append(cases, probe{
			name:   "inspect flag " + flagName + " after the path",
			invoke: func() error { return run([]string{"model", "inspect", "a.gguf", flagName}) },
			want:   []string{flagName, "before the path"}, notWant: []string{other},
		})
	}

	// Two unknown subcommands and two unknown top-level commands name themselves.
	for _, name := range []string{"inspectt", "bogus"} {
		name := name
		other := "bogus"
		if name == "bogus" {
			other = "inspectt"
		}
		cases = append(cases, probe{
			name:   "model subcommand " + name,
			invoke: func() error { return run([]string{"model", name}) },
			want:   []string{name}, notWant: []string{other},
		})
	}
	for _, name := range []string{"alpha", "beta"} {
		name := name
		other := "beta"
		if name == "beta" {
			other = "alpha"
		}
		cases = append(cases, probe{
			name:   "command " + name,
			invoke: func() error { return run([]string{name}) },
			want:   []string{name}, notWant: []string{other},
		})
	}

	// A validation failure quotes the value it refused, so two bad values are
	// distinguishable in a log.
	for _, tc := range []struct {
		name   string
		args   []string
		want   string
		others []string
	}{
		{
			name:   "serve --addr one",
			args:   []string{"serve", "--model", historyAbsentModel, "--addr", "bad-addr-one"},
			want:   "bad-addr-one",
			others: []string{"bad-addr-two"},
		},
		{
			name:   "serve --addr two",
			args:   []string{"serve", "--model", historyAbsentModel, "--addr", "bad-addr-two"},
			want:   "bad-addr-two",
			others: []string{"bad-addr-one"},
		},
		{
			name:   "serve --otlp-endpoint one",
			args:   []string{"serve", "--model", historyAbsentModel, "--otlp-endpoint", "not-a-url"},
			want:   "not-a-url",
			others: []string{"ftp://collector:4318"},
		},
		{
			name:   "serve --otlp-endpoint two",
			args:   []string{"serve", "--model", historyAbsentModel, "--otlp-endpoint", "ftp://collector:4318"},
			want:   "ftp://collector:4318",
			others: []string{"not-a-url"},
		},
		{
			name:   "serve --log-format one",
			args:   []string{"serve", "--model", historyAbsentModel, "--log-format", "yaml"},
			want:   `"yaml"`,
			others: []string{`"toml"`},
		},
		{
			name:   "serve --log-format two",
			args:   []string{"serve", "--model", historyAbsentModel, "--log-format", "toml"},
			want:   `"toml"`,
			others: []string{`"yaml"`},
		},
		{
			name:   "version unknown argument one",
			args:   []string{"version", "--first"},
			want:   "--first",
			others: []string{"--second"},
		},
		{
			name:   "version unknown argument two",
			args:   []string{"version", "--second"},
			want:   "--second",
			others: []string{"--first"},
		},
		{
			name:   "run flag after prompt one",
			args:   []string{"run", "--model", historyAbsentModel, "hi", "--temp", "1"},
			want:   `"--temp"`,
			others: []string{`"--workers"`},
		},
		{
			name:   "run flag after prompt two",
			args:   []string{"run", "--model", historyAbsentModel, "hi", "--workers", "2"},
			want:   `"--workers"`,
			others: []string{`"--temp"`},
		},
	} {
		tc := tc
		cases = append(cases, probe{
			name:    tc.name,
			invoke:  func() error { return run(tc.args) },
			want:    []string{tc.want},
			notWant: tc.others,
		})
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := c.invoke()
			if err == nil {
				t.Fatalf("%s: returned nil, want an error", c.name)
			}
			msg := err.Error()
			for _, want := range c.want {
				if !strings.Contains(msg, want) {
					t.Errorf("error %q does not carry %q", msg, want)
				}
			}
			for _, notWant := range c.notWant {
				if strings.Contains(msg, notWant) {
					t.Errorf("error %q also carries %q, which belongs to another value", msg, notWant)
				}
			}
			status, stderr := historyExit(t, err)
			if status != 1 {
				t.Errorf("report() = %d, want 1", status)
			}
			for _, want := range c.want {
				if !strings.Contains(stderr, want) {
					t.Errorf("stderr line %q does not carry %q", stderr, want)
				}
			}
		})
	}
}

// TestHistoryBenchNumericBoundarySweep pins the rule rather than the sample: zero,
// negative, and very large values are handled the same way for every count flag, and
// --repeat exists only where a suite has rows to take the median of.
//
// Regression: a25b7f4 --repeat without --suite was accepted and exited 0
// Regression: dd92439 --suite --repeat 2 was refused by the documentation's own list, then honoured
// Regression: 2ad7e26 negative --requests and --concurrency were treated as their zero meanings
func TestHistoryBenchNumericBoundarySweep(t *testing.T) {
	t.Run("count flags", func(t *testing.T) {
		legal := []struct {
			flag   string
			values []int
		}{
			{"--concurrency", []int{1, 2, 64, math.MaxInt}},
			{"--max-tokens", []int{1, 2, 1000, math.MaxInt}},
			{"--requests", []int{0, 1, 1000, math.MaxInt}},
		}
		for _, tc := range legal {
			for _, v := range tc.values {
				err := cmdBench([]string{"--model", historyAbsentModel, tc.flag, strconv.Itoa(v)})
				if err == nil || !strings.Contains(err.Error(), historyAbsentModel) {
					t.Errorf("bench %s %d = %v, want it accepted and the absent model opened", tc.flag, v, err)
				}
			}
		}

		illegal := []struct {
			flag   string
			values []int
		}{
			{"--concurrency", []int{math.MinInt, -1000, -1, 0}},
			{"--max-tokens", []int{math.MinInt, -1000, -1, 0}},
			{"--requests", []int{math.MinInt, -1000, -1}},
		}
		for _, tc := range illegal {
			for _, v := range tc.values {
				err := cmdBench([]string{"--model", historyAbsentModel, tc.flag, strconv.Itoa(v)})
				if err == nil {
					t.Fatalf("bench %s %d was accepted", tc.flag, v)
				}
				if !strings.Contains(err.Error(), tc.flag) {
					t.Errorf("bench %s %d: error %q does not name the flag", tc.flag, v, err)
				}
				if strings.Contains(err.Error(), historyAbsentModel) {
					t.Errorf("bench %s %d: error %q came from the model open", tc.flag, v, err)
				}
			}
		}
	})

	t.Run("repeat only where there are rows", func(t *testing.T) {
		for _, repeat := range []int{math.MinInt, -100, -1, 0, 1, 2, 1000, math.MaxInt} {
			// Without --suite nothing reads the value, so an explicitly set one is
			// refused for every value, including the legal-looking 1 and 2.
			without := benchFlags{
				concurrency: 1, maxTokens: 1, repeat: repeat,
				cache: newCacheFlags(0, 0), visit: flagsFor("repeat"),
			}
			err := validateBenchFlags(without)
			if err == nil {
				t.Errorf("--repeat %d without --suite was accepted", repeat)
			} else {
				for _, want := range []string{"--repeat", "--suite"} {
					if !strings.Contains(err.Error(), want) {
						t.Errorf("--repeat %d without --suite: error %q does not name %q", repeat, err, want)
					}
				}
			}

			// With --suite the range check applies, and the message carries the
			// actual value so two bad values are distinguishable.
			with := benchFlags{
				concurrency: 1, maxTokens: 1, repeat: repeat, suite: true,
				cache: newCacheFlags(0, 0), visit: flagsFor("suite", "repeat"),
			}
			err = validateBenchFlags(with)
			if repeat >= 1 {
				if err != nil {
					t.Errorf("--suite --repeat %d = %v, want nil", repeat, err)
				}
				continue
			}
			if err == nil {
				t.Fatalf("--suite --repeat %d was accepted", repeat)
			}
			for _, want := range []string{"--repeat", strconv.Itoa(repeat)} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("--suite --repeat %d: error %q does not carry %q", repeat, err, want)
				}
			}
		}
	})
}

// TestHistoryBenchFinishLineIsReadable covers the line a reader uses to tell a
// truncated run from a complete one. It used to print the Go map value, so telling
// "length" from "stop" meant parsing "map[length:1]" by eye; and because map
// iteration is randomised, two runs of the same command could print the same data in
// a different order.
//
// Regression: 7aa12c5 the finish reasons were printed as %v of a map
func TestHistoryBenchFinishLineIsReadable(t *testing.T) {
	path := suiteModel(t)
	var benchErr error
	out := captureStdout(t, func() {
		benchErr = run([]string{
			"bench", "--model", path,
			"--max-tokens", "1",
			"--requests", "1",
			"--concurrency", "1",
		})
	})
	if benchErr != nil {
		t.Fatalf("bench: %v", benchErr)
	}

	var line string
	for _, l := range strings.Split(out, "\n") {
		if strings.HasPrefix(l, "finish:") {
			line = l
			break
		}
	}
	if line == "" {
		t.Fatalf("the report has no finish line, so a truncated run is indistinguishable from a complete one:\n%s", out)
	}
	if strings.Contains(line, "map[") {
		t.Errorf("finish line %q is still the Go map value", line)
	}
	body := strings.TrimSpace(strings.TrimPrefix(line, "finish:"))
	if body == "" {
		t.Fatalf("finish line %q names no reason", line)
	}
	for _, field := range strings.Fields(body) {
		name, count, ok := strings.Cut(field, "=")
		if !ok || name == "" {
			t.Errorf("finish line %q has field %q, want name=count", line, field)
			continue
		}
		if _, err := strconv.Atoi(count); err != nil {
			t.Errorf("finish line %q has count %q, want a number", line, count)
		}
	}
}

// TestHistoryRunPromptSeparatesFlagsFromPrompt drives the argument-order rule from
// both sides. A flag after the prompt is refused by name before the model opens;
// everything after "--" is a prompt word, even when it looks exactly like a flag.
//
// Regression: 29bebd8 flags after the prompt were silently ignored and the prompt truncated
// Regression: d801ddc "--" could not protect a dash-leading prompt, so the separator was useless
func TestHistoryRunPromptSeparatesFlagsFromPrompt(t *testing.T) {
	flags := []string{
		"--temp", "--top-k", "--top-p", "--seed", "--ctx", "--echo",
		"--stdin", "--workers", "--stats", "--max-tokens",
	}

	t.Run("a flag after the prompt is refused by name", func(t *testing.T) {
		for _, f := range flags {
			args := []string{"--model", historyAbsentModel, "Once", "upon", "a", "time", f}
			if f != "--echo" && f != "--stdin" && f != "--stats" {
				args = append(args, "1")
			}
			err := cmdRun(args)
			if err == nil {
				t.Errorf("run accepted %s after the prompt", f)
				continue
			}
			msg := err.Error()
			if !strings.Contains(msg, f) {
				t.Errorf("run %s after the prompt: error %q does not name the flag", f, msg)
			}
			if !strings.Contains(msg, "before the prompt") {
				t.Errorf("run %s after the prompt: error %q does not say where the flag belongs", f, msg)
			}
			if strings.Contains(msg, historyAbsentModel) {
				t.Errorf("run %s after the prompt: error %q came from the model open", f, msg)
			}
			if status, _ := historyExit(t, err); status != 1 {
				t.Errorf("run %s after the prompt: report() = %d, want 1", f, status)
			}
		}
	})

	t.Run("-- makes the same words prompt words", func(t *testing.T) {
		for _, f := range flags {
			err := cmdRun([]string{"--model", historyAbsentModel, "--", f})
			if err == nil {
				t.Errorf("run -- %s = nil; the model does not exist, so the prompt must have reached the open", f)
				continue
			}
			if !strings.Contains(err.Error(), historyAbsentModel) {
				t.Errorf("run -- %s = %v, want it treated as the prompt and the absent model opened", f, err)
			}
		}
		// More than one word after the separator, one of them dash-leading: the whole
		// sequence is still the prompt, not just the first word.
		err := cmdRun([]string{"--model", historyAbsentModel, "--", "-5", "degrees", "outside"})
		if err == nil || !strings.Contains(err.Error(), historyAbsentModel) {
			t.Errorf("run -- -5 degrees outside = %v, want the absent model opened", err)
		}
	})
}

// TestHistoryTruncateForDisplayIsTotal covers the helper both inspect tables use.
// Whatever the budget -- negative, below the ellipsis, exactly the input length, far
// above it -- the call returns, keeps a real prefix, and is honest about whether it
// cut: no panic, no rewrite, and valid UTF-8 whenever the input was valid.
//
// Regression: 9163eba a budget under the ellipsis sliced at a negative index and panicked
// Regression: d647c0c the cut landed inside a multi-byte rune
// Regression: 8f02e37 long tensor names were not truncated at all, so the row moved off screen
func TestHistoryTruncateForDisplayIsTotal(t *testing.T) {
	inputs := []string{
		"",
		"a",
		"blk.0.attn_q.weight",
		strings.Repeat("a", 61),
		strings.Repeat("中", 30),
		strings.Repeat("🙂", 30),
		"abc" + strings.Repeat("中", 25),
		strings.Repeat("\x80", 70),       // invalid UTF-8: every byte is a continuation
		"a\x80\x80",                      // invalid, but starts with an ASCII rune
		string([]byte{0xff, 0xfe, 0xfd}), // invalid at the first byte
		"abc\xc3",                        // a truncated two-byte rune at the end
	}
	budgets := []int{
		math.MinInt, -10, -1, 0, 1, 2, 3, 4, 5, 6, 10, 30, 59, 60, 61, 1000,
	}

	for _, in := range inputs {
		for _, max := range budgets {
			got := truncateForDisplay(in, max) // a panic fails the test
			switch {
			case len(in) <= max:
				if got != in {
					t.Errorf("truncateForDisplay(%q, %d) changed a string inside the budget: %q", in, max, got)
				}
			case max <= 0:
				if got != "" {
					t.Errorf("truncateForDisplay(%q, %d) = %q, want the empty string", in, max, got)
				}
			case max <= len("..."):
				if got != "..." {
					t.Errorf("truncateForDisplay(%q, %d) = %q, want the ellipsis alone", in, max, got)
				}
			default:
				if !strings.HasSuffix(got, "...") {
					t.Errorf("truncateForDisplay(%q, %d) = %q, want an ellipsis suffix", in, max, got)
					continue
				}
				prefix := strings.TrimSuffix(got, "...")
				if !strings.HasPrefix(in, prefix) {
					t.Errorf("truncateForDisplay(%q, %d) = %q, whose stem is not a prefix of the input", in, max, got)
				}
				if len(got) > max {
					t.Errorf("truncateForDisplay(%q, %d) = %q, over the byte budget", in, max, got)
				}
				if utf8.ValidString(in) && !utf8.ValidString(got) {
					t.Errorf("truncateForDisplay(%q, %d) = %q, which cuts a rune", in, max, got)
				}
			}
		}
	}
}

// TestHistoryHealthcheckAddressSyntax covers the flag whose value is a base URL, not
// the host:port its sibling --addr takes. A value with no scheme is a usage mistake
// with exactly one fix, so every such value is refused by name, with the value itself
// in the message, before any network call.
//
// Regression: 2c1bd74 a bare host:port reached http.Get as a URL and failed with a parser complaint
func TestHistoryHealthcheckAddressSyntax(t *testing.T) {
	for _, addr := range []string{
		"127.0.0.1:8080",
		"host:port",
		"[::1]:8080",
		"localhost/healthz",
		"//127.0.0.1:1",
	} {
		t.Run(addr, func(t *testing.T) {
			var err error
			_ = captureStdout(t, func() {
				err = cmdHealthcheck([]string{"--addr", addr, "--timeout", "1s"})
			})
			if err == nil {
				t.Fatalf("healthcheck accepted the scheme-less --addr %q", addr)
			}
			msg := err.Error()
			for _, want := range []string{"http://", "base URL", addr} {
				if !strings.Contains(msg, want) {
					t.Errorf("error %q does not carry %q; the caller needs the fix, not the parser error", msg, want)
				}
			}
			if status, stderr := historyExit(t, err); status != 1 {
				t.Errorf("report() = %d, want 1 (%s)", status, stderr)
			}
		})
	}
}

// TestHistoryInspectArgumentCountsAndEnvironment covers the command that deliberately
// does not read ORBIX_MODEL. Whatever the count of extra arguments, the message states
// that count; when the variable is set it also says the variable is not used here, and
// the variable's path never appears in the message as if it had been opened.
//
// Regression: 73e7084 bare `model inspect` with ORBIX_MODEL set said only "got 0"
func TestHistoryInspectArgumentCountsAndEnvironment(t *testing.T) {
	for _, env := range []string{"", "/history/env-model.gguf"} {
		t.Run("env="+strconv.Quote(env), func(t *testing.T) {
			t.Setenv("ORBIX_MODEL", env)
			for _, n := range []int{0, 2, 3, 7} {
				args := []string{"model", "inspect"}
				for i := 0; i < n; i++ {
					args = append(args, fmt.Sprintf("env-arg-%d.gguf", i))
				}
				err := run(args)
				if err == nil {
					t.Fatalf("%d paths were accepted", n)
				}
				msg := err.Error()
				if !strings.Contains(msg, "got "+strconv.Itoa(n)) {
					t.Errorf("%d paths: error %q does not state the count it received", n, msg)
				}
				if env == "" {
					if strings.Contains(msg, "ORBIX_MODEL") {
						t.Errorf("%d paths: error %q mentions ORBIX_MODEL with the variable unset", n, msg)
					}
				} else {
					if !strings.Contains(msg, "ORBIX_MODEL is not used here") {
						t.Errorf("%d paths: error %q does not say the variable is unused here", n, msg)
					}
					if strings.Contains(msg, env) {
						t.Errorf("%d paths: error %q used the environment path %q", n, msg, env)
					}
				}
			}
		})
	}

	// A named path is the only one read, even when the variable points at a file that
	// does not exist: that is the difference between "falls back" and "does not read".
	t.Setenv("ORBIX_MODEL", filepath.Join(t.TempDir(), "history-env-missing.gguf"))
	path := writeTestModel(t)
	var err error
	out := captureStdout(t, func() {
		err = run([]string{"model", "inspect", path})
	})
	if err != nil {
		t.Fatalf("inspect %q with ORBIX_MODEL set: %v", path, err)
	}
	if !strings.Contains(out, "Architecture") {
		t.Errorf("inspect's output does not describe the named file:\n%s", out)
	}
}

// TestHistoryRepeatNoteCoversTheAggregatedColumn drives the median note for several
// sample counts. The note has one job: say which column the median is of, and which
// columns are the first run's. A fixed "3" would satisfy the old single test and be
// wrong for every other --repeat value.
//
// Regression: 3660c09 "median of N runs" read as a statement about the whole row
func TestHistoryRepeatNoteCoversTheAggregatedColumn(t *testing.T) {
	for _, n := range []int{2, 3, 4, 5, 9} {
		t.Run(strconv.Itoa(n), func(t *testing.T) {
			times := make([]time.Duration, n)
			for i := range times {
				times[i] = time.Duration(i+1) * 100 * time.Millisecond
			}
			calls := 0
			sc := scenario{run: func(suiteOptions) (result, error) {
				calls++
				return result{
					elapsed:    times[calls],
					tokens:     100 + calls,
					firstToken: time.Duration(calls) * time.Millisecond,
				}, nil
			}}
			first := result{elapsed: times[0], tokens: 7, firstToken: 7 * time.Millisecond}
			got := repeatScenario(sc, suiteOptions{}, n, first)

			if calls != n-1 {
				t.Errorf("scenario ran %d additional times, want %d", calls, n-1)
			}
			sorted := slices.Clone(times)
			slices.Sort(sorted)
			if want := sorted[len(sorted)/2]; got.elapsed != want {
				t.Errorf("elapsed = %v, want %v (the upper middle of %v)", got.elapsed, want, times)
			}
			// The columns the median does not cover keep the first sample's values.
			if got.tokens != first.tokens || got.firstToken != first.firstToken {
				t.Errorf("result = %+v, want FIRST and TOKENS from the first sample (%+v)", got, first)
			}
			for _, want := range []string{
				fmt.Sprintf("median of %d runs for ELAPSED", n),
				"FIRST and TOKENS from the first run",
			} {
				if !strings.Contains(got.spread, want) {
					t.Errorf("spread %q does not carry %q", got.spread, want)
				}
			}
		})
	}

}

// TestHistoryBudgetRefusalReasons asserts the *reason* on the three budget refusals,
// not only the flag they name. Each reason is a different fact about the same value,
// and the historical defects were wrong or missing reasons.
//
// Regression: eb18d4b bench refused --max-tokens 0 without saying a 0.0 tok/s report is why
// Regression: ba5d7b7 serve's refusal blamed protocol expressibility instead of the 256-token default
// Regression: 6dd5c48 a raised policy-row budget was reported without saying it was raised
func TestHistoryBudgetRefusalReasons(t *testing.T) {
	t.Run("bench", func(t *testing.T) {
		for _, v := range []string{"0", "-1", "-1000", "-9223372036854775808"} {
			err := cmdBench([]string{"--model", historyAbsentModel, "--max-tokens", v})
			if err == nil {
				t.Fatalf("bench --max-tokens %s was accepted", v)
			}
			msg := err.Error()
			for _, want := range []string{"--max-tokens", "at least 1", "0.0 tok/s"} {
				if !strings.Contains(msg, want) {
					t.Errorf("--max-tokens %s: error %q does not carry %q", v, msg, want)
				}
			}
			if strings.Contains(msg, historyAbsentModel) {
				t.Errorf("--max-tokens %s: error %q came from opening the model", v, msg)
			}
		}
	})

	t.Run("serve", func(t *testing.T) {
		for _, v := range []string{"0", "-1", "-5", "-9223372036854775808"} {
			err := cmdServe([]string{"--model", historyAbsentModel, "--max-tokens", v})
			if err == nil {
				t.Fatalf("serve --max-tokens %s was accepted", v)
			}
			msg := err.Error()
			for _, want := range []string{"--max-tokens", "at least 1", "256"} {
				if !strings.Contains(msg, want) {
					t.Errorf("--max-tokens %s: error %q does not carry %q", v, msg, want)
				}
			}
		}
	})

	t.Run("raised note", func(t *testing.T) {
		for _, asked := range []int{1, 4, 59, 60} {
			for _, used := range []int{asked + 1, asked + 3, 63} {
				if used <= asked {
					continue
				}
				note := raisedNote(true, asked, used)
				for _, want := range []string{
					"--max-tokens " + strconv.Itoa(asked),
					strconv.Itoa(used),
				} {
					if !strings.Contains(note, want) {
						t.Errorf("raisedNote(true, %d, %d) = %q, want it to carry %q", asked, used, note, want)
					}
				}
				if got := raisedNote(false, asked, used); got != "" {
					t.Errorf("raisedNote(false, %d, %d) = %q, want empty", asked, used, got)
				}
			}
		}
	})
}

// TestHistorySuiteOnlyReadsItsFlagSet is the full version of the list-based check: it
// takes the flag names bench actually registers and the set the suite says it reads,
// and asserts the two agree in both directions. A flag added to bench is covered
// without editing this test, which is the failure mode the old four-item list had.
//
// Regression: 97d93a4 --suite accepted six flags it never read and exited 0
func TestHistorySuiteOnlyReadsItsFlagSet(t *testing.T) {
	defined := commandFlagNames(t, "bench") // keys are "--name"
	allowed := benchSuiteFlagSet()

	for name := range allowed {
		if !defined["--"+name] {
			t.Errorf("benchSuiteFlagSet names --%s, which bench does not define", name)
		}
	}

	for full := range defined {
		name := strings.TrimPrefix(full, "--")
		t.Run(name, func(t *testing.T) {
			v := benchFlags{
				concurrency: 1, maxTokens: 1, repeat: 1,
				cache: newCacheFlags(0, 0),
				suite: true,
				visit: flagsFor("suite", name),
			}
			err := validateBenchFlags(v)
			if allowed[name] {
				if err != nil {
					t.Errorf("the suite's own flag --%s was refused: %v", name, err)
				}
				return
			}
			if err == nil {
				t.Fatalf("--suite accepted --%s, which it never reads", name)
			}
			for _, want := range []string{"--" + name, "--suite"} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("the refusal for --%s does not carry %q: %v", name, want, err)
				}
			}
		})
	}
}

// TestHistoryShutdownOrderAndCancellation states the two ordering rules a drain has
// to keep for every grace period: in-flight handlers finish before the pump stops, and
// when the grace is too short to wait them out they are cancelled rather than left
// blocked on a pump that is about to stop.
//
// Regression: 8a36fe2 the pump was stopped before the drain, so in-flight streams had nothing to advance them
// Regression: a7bce5a a drain that gave up did not cancel the request contexts, so those handlers never returned
func TestHistoryShutdownOrderAndCancellation(t *testing.T) {
	t.Run("handlers finish before the pump stops", func(t *testing.T) {
		for _, grace := range []time.Duration{20 * time.Millisecond, 50 * time.Millisecond, 100 * time.Millisecond} {
			t.Run(grace.String(), func(t *testing.T) {
				var seq atomic.Int64
				var handlerAt, pumpAt atomic.Int64
				entered := make(chan struct{})
				handler := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					close(entered)
					// Comfortably inside the grace, so this measures ordering rather than
					// the grace value.
					time.Sleep(grace / 4)
					handlerAt.Store(seq.Add(1))
					_, _ = io.WriteString(w, "ok")
				})
				httpSrv := newHTTPServer(handler, time.Minute, time.Second)
				ln, err := net.Listen("tcp", "127.0.0.1:0")
				if err != nil {
					t.Fatalf("listen: %v", err)
				}
				t.Cleanup(func() { _ = httpSrv.Close() })
				go func() { _ = httpSrv.Serve(ln) }()
				go func() {
					r, err := http.Get("http://" + ln.Addr().String() + "/")
					if err == nil {
						_, _ = io.Copy(io.Discard, r.Body)
						_ = r.Body.Close()
					}
				}()
				select {
				case <-entered:
				case <-time.After(5 * time.Second):
					t.Fatal("the request never reached the handler")
				}

				var drainErr error
				_ = captureStdout(t, func() {
					drainErr = drainAndStop(httpSrv, func() {}, func() { pumpAt.Store(seq.Add(1)) }, grace)
				})
				if drainErr != nil {
					t.Fatalf("drainAndStop: %v", drainErr)
				}
				if handlerAt.Load() == 0 {
					t.Fatal("the handler had not finished when drainAndStop returned")
				}
				if pumpAt.Load() == 0 {
					t.Fatal("stopPump was never called")
				}
				if handlerAt.Load() > pumpAt.Load() {
					t.Errorf("the pump stopped before the in-flight handler finished")
				}
			})
		}
	})

	t.Run("a short grace cancels the handler", func(t *testing.T) {
		for _, grace := range []time.Duration{5 * time.Millisecond, 20 * time.Millisecond} {
			t.Run(grace.String(), func(t *testing.T) {
				entered := make(chan struct{})
				var handlerDone atomic.Bool
				base, cancelRequests := context.WithCancel(context.Background())
				handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					close(entered)
					<-r.Context().Done()
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = io.WriteString(w, "abandoned")
					handlerDone.Store(true)
				})
				httpSrv := newHTTPServerWithRequests(handler, time.Minute, time.Second, base)
				ln, err := net.Listen("tcp", "127.0.0.1:0")
				if err != nil {
					t.Fatalf("listen: %v", err)
				}
				t.Cleanup(func() { _ = httpSrv.Close() })
				go func() { _ = httpSrv.Serve(ln) }()
				got := make(chan string, 1)
				go func() {
					r, err := http.Get("http://" + ln.Addr().String() + "/")
					if err != nil {
						got <- "error: " + err.Error()
						return
					}
					b, _ := io.ReadAll(r.Body)
					_ = r.Body.Close()
					got <- string(b)
				}()
				select {
				case <-entered:
				case <-time.After(5 * time.Second):
					t.Fatal("the request never reached the handler")
				}

				var drainErr error
				_ = captureStdout(t, func() {
					drainErr = drainAndStop(httpSrv, cancelRequests, func() {}, grace)
				})
				if drainErr != nil {
					t.Fatalf("drainAndStop: %v", drainErr)
				}
				if !handlerDone.Load() {
					t.Fatal("the handler never observed cancellation; the client would get a dropped connection")
				}
				select {
				case body := <-got:
					if body != "abandoned" {
						t.Errorf("client read %q, want the handler's post-cancellation answer", body)
					}
				case <-time.After(5 * time.Second):
					t.Fatal("the client never received the handler's answer")
				}
			})
		}
	})
}

// TestHistoryBlockSizeAndPoolCapacity drives the two arithmetic rules around the
// paged pool. A block wider than the context is refused only when prefix reuse asked
// for it, because without reuse it is a working contiguous-like pool; and the capacity
// warning fires exactly when the pool cannot hold one request's context.
//
// Regression: 3aed97c a block wider than the context was accepted, so reuse could never fire
// Regression: 0422a62 a pool too small for one context started silently and only failed per request
func TestHistoryBlockSizeAndPoolCapacity(t *testing.T) {
	t.Run("block size versus context", func(t *testing.T) {
		for _, contextLen := range []int{1, 16, 64, 128} {
			for _, blocks := range []int{0, 1, 8} {
				for _, blockSize := range []int{0, 1, 16, contextLen - 1, contextLen, contextLen + 1, 2 * contextLen} {
					if blockSize < 0 {
						continue
					}
					for _, prefixCache := range []bool{false, true} {
						plan, err := planCache("history", llama.Config{ContextLen: contextLen},
							newCacheFlags(blockSize, blocks), false, prefixCache)
						effective := blockSize
						if effective <= 0 {
							effective = llama.DefaultBlockSize()
						}
						wantErr := prefixCache && blocks > 0 && effective > contextLen
						if !wantErr {
							if err != nil {
								t.Errorf("context %d, blocks %d, block-size %d, prefix-cache %v: %v",
									contextLen, blocks, blockSize, prefixCache, err)
								continue
							}
							if plan.blocks != blocks || plan.blockSize != effective {
								t.Errorf("context %d, blocks %d, block-size %d: plan = %+v, want %d/%d",
									contextLen, blocks, blockSize, plan, blocks, effective)
							}
							continue
						}
						if err == nil {
							t.Fatalf("context %d, blocks %d, block-size %d, prefix-cache: accepted, but no block can fill",
								contextLen, blocks, blockSize)
						}
						for _, want := range []string{
							"--block-size",
							"--prefix-cache",
							strconv.Itoa(effective),
							strconv.Itoa(contextLen),
						} {
							if !strings.Contains(err.Error(), want) {
								t.Errorf("context %d, block-size %d: error %q does not carry %q",
									contextLen, blockSize, err, want)
							}
						}
					}
				}
			}
		}
	})

	t.Run("capacity warning threshold", func(t *testing.T) {
		for _, contextLen := range []int{0, 1, 16, 64, 128} {
			for _, capacity := range []int{0, 1, 15, 16, 63, 64, 65, 128, 129} {
				got := poolCapacityWarning(capacity, contextLen)
				warn := contextLen > 0 && capacity < contextLen
				if !warn {
					if got != "" {
						t.Errorf("capacity %d, context %d: warning %q, want none", capacity, contextLen, got)
					}
					continue
				}
				if got == "" {
					t.Fatalf("capacity %d, context %d: no warning, but one request cannot fit", capacity, contextLen)
				}
				for _, want := range []string{
					strconv.Itoa(capacity),
					strconv.Itoa(contextLen),
					"400",
					"--blocks",
				} {
					if !strings.Contains(got, want) {
						t.Errorf("capacity %d, context %d: warning %q does not carry %q", capacity, contextLen, got, want)
					}
				}
			}
		}
	})
}

// TestHistoryHTTPServerTimeoutMapping pins the constructor's contract: both timeouts
// are the values it was given, and the two timeout fields that would cut a streaming
// generation stay unset. Fixed values would pass the old one-pair test; this sweeps
// the mapping.
//
// Regression: ec70d37 IdleTimeout was left at net/http's zero, which never expires
func TestHistoryHTTPServerTimeoutMapping(t *testing.T) {
	base, cancel := context.WithCancel(context.Background())
	defer cancel()

	for _, c := range []struct {
		idle, readHeader time.Duration
	}{
		{120 * time.Second, 10 * time.Second},
		{time.Second, time.Millisecond},
		{24 * time.Hour, time.Minute},
		{time.Millisecond, 0},
	} {
		for _, srv := range []*http.Server{
			newHTTPServer(http.NotFoundHandler(), c.idle, c.readHeader),
			newHTTPServerWithRequests(http.NotFoundHandler(), c.idle, c.readHeader, base),
		} {
			if srv.IdleTimeout != c.idle {
				t.Errorf("IdleTimeout = %v, want %v", srv.IdleTimeout, c.idle)
			}
			if srv.ReadHeaderTimeout != c.readHeader {
				t.Errorf("ReadHeaderTimeout = %v, want %v", srv.ReadHeaderTimeout, c.readHeader)
			}
			if srv.ReadTimeout != 0 {
				t.Errorf("ReadTimeout = %v, want 0: it would bound a long generation", srv.ReadTimeout)
			}
			if srv.WriteTimeout != 0 {
				t.Errorf("WriteTimeout = %v, want 0: it would cut a stream", srv.WriteTimeout)
			}
		}
	}
	if got := newHTTPServerWithRequests(http.NotFoundHandler(), time.Second, 0, base).BaseContext(nil); got != base {
		t.Errorf("BaseContext = %v, want the caller's context", got)
	}
}

// TestHistoryEarlyStopCount drives the accounting for requests that end on EOS
// before their budget. The count has to be every such request, for any request count
// and budget, or a row's short token total reads as a measurement bug.
//
// Regression: 23db9ea early stops were not counted, so a short row had no explanation
func TestHistoryEarlyStopCount(t *testing.T) {
	probe := gguftest.Model{ContextLen: 256, NoBytes: true}.Write(t, t.TempDir())
	eos := firstGreedyToken(t, probe)
	path := gguftest.Model{ContextLen: 256, NoBytes: true, EOSID: eos, BOSID: 1}.Write(t, t.TempDir())

	for _, n := range []int{1, 2, 5} {
		for _, maxTok := range []int{1, 4, 64} {
			res, err := runRequests(suiteOptions{
				model:   path,
				prompt:  []int32{1, 4, 5},
				maxTok:  maxTok,
				workers: 2,
			}, n, n, engine.Options{})
			if err != nil {
				t.Fatalf("%d requests at budget %d: %v", n, maxTok, err)
			}
			if res.earlyStops != n {
				t.Errorf("%d requests at budget %d: earlyStops = %d, want %d",
					n, maxTok, res.earlyStops, n)
			}
			if res.tokens > n*maxTok {
				t.Errorf("%d requests at budget %d: tokens = %d, over the total budget %d",
					n, maxTok, res.tokens, n*maxTok)
			}
			if maxTok >= 4 && res.tokens >= n*maxTok {
				t.Errorf("%d requests at budget %d: tokens = %d reached the full budget %d despite early stops",
					n, maxTok, res.tokens, n*maxTok)
			}
		}
	}
}

// TestHistoryPerStreamRate sweeps the request/concurrency grid. The report's
// per-stream figure divides by the streams that actually ran, min(requests,
// concurrency), not by the concurrency ceiling; the two agree only when the queues are
// saturated.
//
// Regression: 1c948c7 per stream divided by --concurrency even when fewer requests ran
func TestHistoryPerStreamRate(t *testing.T) {
	path := suiteModel(t)
	for _, c := range []struct{ requests, concurrency int }{
		{1, 2}, {1, 4}, {2, 4}, {3, 2}, {4, 4},
	} {
		t.Run(fmt.Sprintf("%d-requests-%d-concurrency", c.requests, c.concurrency), func(t *testing.T) {
			var runErr error
			out := captureStdout(t, func() {
				runErr = cmdBench([]string{
					"--model", path,
					"--max-tokens", "2",
					"--requests", strconv.Itoa(c.requests),
					"--concurrency", strconv.Itoa(c.concurrency),
					"--workers", "2",
				})
			})
			if runErr != nil {
				t.Fatalf("cmdBench: %v", runErr)
			}
			throughput := parseRate(t, out, "throughput:")
			perStream := parseRate(t, out, "per stream:")
			if throughput <= 0 || perStream <= 0 {
				t.Fatalf("rates are not positive: throughput %v, per stream %v", throughput, perStream)
			}
			streams := min(c.requests, c.concurrency)
			want := throughput / float64(streams)
			if diff := perStream - want; diff > want*0.02+0.05 || diff < -(want*0.02+0.05) {
				t.Errorf("per stream = %v; throughput %v over %d streams implies %v",
					perStream, throughput, streams, want)
			}
		})
	}
}

// TestHistoryEmptyPromptTerminates is the termination half of the empty-prompt bug:
// the widen loop must report the emptiness for any cache shape rather than spin.
//
// Regression: 848fba9 --suite hung forever when the prompt encoded to zero tokens
func TestHistoryEmptyPromptTerminates(t *testing.T) {
	o := testSuiteOptions(t)
	o.prompt = nil
	for _, opts := range []engine.Options{
		{MaxActive: 1, BlockSize: 16, Blocks: 1},
		{MaxActive: 1, BlockSize: 1, Blocks: 4096},
		{MaxActive: 1, BlockSize: 16, Blocks: 64},
	} {
		t.Run(fmt.Sprintf("block-%d-blocks-%d", opts.BlockSize, opts.Blocks), func(t *testing.T) {
			done := make(chan error, 1)
			go func() {
				_, err := runSequential(o, 1, opts)
				done <- err
			}()
			select {
			case err := <-done:
				if err == nil {
					t.Fatal("an empty prompt was accepted")
				}
				if !strings.Contains(err.Error(), "no tokens") {
					t.Errorf("error = %q, want it to name the empty prompt", err)
				}
			case <-time.After(2 * time.Second):
				t.Fatal("runSequential did not return; the widen loop is spinning")
			}
		})
	}
}

// TestHistoryNegativeCacheFlagIsNamedAlone drives the shared cache validation over
// every cache flag and command. A negative value names the flag that was typed and
// only that one, and a block size without a pool is refused where a pool is expected
// but kept for chat, which sizes its own.
//
// Regression: 54ac977 a negative cache flag named both flags instead of the one given
// Regression: 92e31df chat accepted --block-size without --blocks and silently ignored it
func TestHistoryNegativeCacheFlagIsNamedAlone(t *testing.T) {
	type command struct {
		prefix     string
		autoBlocks bool
	}
	commands := []command{
		{"serve", false},
		{"bench", false},
		{"chat", true},
	}
	flagNames := []string{"blocks", "block-size", "workers"}

	for _, cmd := range commands {
		for _, target := range flagNames {
			for _, value := range []int{math.MinInt, -7, -1} {
				t.Run(cmd.prefix+"-"+target+"-"+strconv.Itoa(value), func(t *testing.T) {
					var blocks, blockSize, workers int
					switch target {
					case "blocks":
						blocks = value
					case "block-size":
						blockSize = value
					case "workers":
						workers = value
					}
					err := (cacheFlags{blocks: &blocks, blockSize: &blockSize, workers: &workers}).
						validate(cmd.prefix, cmd.autoBlocks)
					if err == nil {
						t.Fatalf("%s --%s %d was accepted", cmd.prefix, target, value)
					}
					msg := err.Error()
					if !strings.Contains(msg, "--"+target) {
						t.Errorf("%s --%s %d: error %q does not name the flag that was given",
							cmd.prefix, target, value, msg)
					}
					for _, other := range flagNames {
						if other == target {
							continue
						}
						if strings.Contains(msg, "--"+other) {
							t.Errorf("%s --%s %d: error %q also names --%s",
								cmd.prefix, target, value, msg, other)
						}
					}
				})
			}
		}
	}

	// The combination check in both directions: refused for the commands that keep the
	// contiguous cache, accepted for the one that sizes a pool from the model.
	for _, cmd := range commands {
		blocks, blockSize, workers := 0, 16, 0
		err := (cacheFlags{blocks: &blocks, blockSize: &blockSize, workers: &workers}).
			validate(cmd.prefix, cmd.autoBlocks)
		if cmd.autoBlocks {
			if err != nil {
				t.Errorf("%s refused --block-size without --blocks, which it sizes itself: %v", cmd.prefix, err)
			}
			continue
		}
		if err == nil {
			t.Fatalf("%s accepted --block-size without --blocks", cmd.prefix)
		}
		for _, want := range []string{"--block-size", "--blocks"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("%s: error %q does not carry %q", cmd.prefix, err, want)
			}
		}
	}
}

// TestHistoryContextWindowBoundary scales the --ctx threshold with the model's own
// window. Both sides are checked, and the refusal carries the requested value, the
// trained window, and the reason (rope scaling), so the caller can tell what to change.
//
// Regression: 9f372fe --ctx past the trained window failed mid-decode after the prompt had run
func TestHistoryContextWindowBoundary(t *testing.T) {
	for _, window := range []int{16, 64, 256} {
		path := gguftest.Model{NoEOS: true, ContextLen: window}.Write(t, t.TempDir())
		for _, ctx := range []int{0, window} {
			var runErr error
			_ = captureStdout(t, func() {
				runErr = cmdRun([]string{"--model", path, "--ctx", strconv.Itoa(ctx),
					"--max-tokens", "1", "hi"})
			})
			if runErr != nil {
				t.Errorf("window %d, --ctx %d was refused: %v", window, ctx, runErr)
			}
		}
		for _, ctx := range []int{window + 1, 2 * window} {
			err := cmdRun([]string{"--model", path, "--ctx", strconv.Itoa(ctx),
				"--max-tokens", "1", "hi"})
			if err == nil {
				t.Fatalf("window %d accepted --ctx %d, past the trained window", window, ctx)
			}
			for _, want := range []string{
				"--ctx",
				strconv.Itoa(ctx),
				strconv.Itoa(window),
				"rope scaling",
			} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("window %d, --ctx %d: error %q does not carry %q",
						window, ctx, err, want)
				}
			}
		}
	}
}
