package main

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/pplmx/orbix/internal/engine"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
	"github.com/pplmx/orbix/internal/llama"
	"github.com/pplmx/orbix/internal/tokenize"
)

// The suite is a measurement tool, so its tests check the things that make its numbers
// trustworthy: that every scenario runs, that the pairs meant to isolate a mechanism
// actually differ, and that the table renders. They do not assert throughput values --
// those vary with the machine and with whatever else is running on it.

// textModel is a fixture whose generation produces actual characters.
//
// suiteModel's default vocabulary includes the 256 single-byte pieces, and the fixture's
// constructed weights drive generation onto a byte piece that never completes a character --
// measured: 24 generated tokens whose stream-decoded text is empty and whose DecodeCompletion is
// a single U+FFFD. That is correct behaviour for such a token run and useless for a test about
// what gets written, so the byte pieces are left out: every token in this vocabulary is a
// character, which the NoBytes doc comment names as the shape a stream-comparison test wants.
func textModel(t *testing.T) string {
	t.Helper()
	return gguftest.Model{NoEOS: true, NoBytes: true, ContextLen: 512}.Write(t, t.TempDir())
}

func suiteModel(t *testing.T) string {
	t.Helper()
	// A constructed model rather than a checkpoint: these tests check that every
	// scenario runs and that the pairs meant to isolate a mechanism differ, and neither
	// depends on the weights. A checkpoint would skip them wherever one is not on disk.
	return gguftest.Model{NoEOS: true, ContextLen: 512}.Write(t, t.TempDir())
}

func testSuiteOptions(t *testing.T) suiteOptions {
	t.Helper()
	path := suiteModel(t)
	tok, cfg, err := benchLoad(path)
	if err != nil {
		t.Fatalf("benchLoad: %v", err)
	}
	// A long enough prompt that prefix reuse has a prefix to reuse: with five tokens the
	// saved prefill is lost in the noise, and the pair would look identical.
	prompt := tok.Encode(strings.Repeat("Once upon a time there was a girl. ", 4), cfg.BOSID >= 0)
	if len(prompt) == 0 {
		t.Fatal("prompt encoded to nothing")
	}
	return suiteOptions{model: path, prompt: prompt, maxTok: 8, workers: 4}
}

func TestSuiteEveryScenarioRuns(t *testing.T) {
	o := testSuiteOptions(t)
	for _, sc := range scenarioList() {
		t.Run(sc.name, func(t *testing.T) {
			res, err := sc.run(o)
			if err != nil {
				t.Fatalf("%s: %v", sc.name, err)
			}
			if res.tokens <= 0 {
				t.Errorf("%s produced no tokens", sc.name)
			}
			if res.elapsed <= 0 {
				t.Errorf("%s took no measurable time", sc.name)
			}
			// A row whose first token never arrived would print "-" and hide the fact
			// that the scenario did not start.
			if res.firstToken <= 0 {
				t.Errorf("%s never reported a first token", sc.name)
			}
			if res.elapsed < res.firstToken {
				t.Errorf("%s finished (%v) before its first token (%v)", sc.name, res.elapsed, res.firstToken)
			}
		})
	}
}

// TestSuiteScenarioNamesAreUnique keeps the table readable: two rows with the same name
// would be indistinguishable in output.
func TestSuiteScenarioNamesAreUnique(t *testing.T) {
	seen := map[string]bool{}
	for _, sc := range scenarioList() {
		if seen[sc.name] {
			t.Errorf("duplicate scenario name %q", sc.name)
		}
		seen[sc.name] = true
		if strings.TrimSpace(sc.note) == "" {
			t.Errorf("scenario %q has no note; a number without a question is not readable", sc.name)
		}
	}
}

// TestSuitePrefixReuseBeatsNoReuse checks that the pair of rows exists to isolate reuse
// actually does: with a shared prompt long enough to matter, reuse must be faster.
//
// The margin is loose because this runs on a shared machine. The failure it catches is
// reuse being wired off entirely, which makes the two rows identical.
func TestSuitePrefixReuseBeatsNoReuse(t *testing.T) {
	o := testSuiteOptions(t)
	var reuse, plain result
	for _, sc := range scenarioList() {
		switch sc.name {
		case "prefix reuse x4":
			res, err := sc.run(o)
			if err != nil {
				t.Fatalf("%s: %v", sc.name, err)
			}
			reuse = res
		case "prefix no reuse":
			res, err := sc.run(o)
			if err != nil {
				t.Fatalf("%s: %v", sc.name, err)
			}
			plain = res
		}
	}
	// The elapsed times are logged but not asserted on. Comparing them was the original
	// check and it is not reliable here: the two runs happen back to back on a shared
	// machine, so a scheduling hiccup in the second one is enough to invert the comparison,
	// and the difference reuse makes on a fixture this size is milliseconds. What is
	// deterministic is the count -- reuse reports how many positions it served from the
	// prefix, and no reuse cannot report any.
	t.Logf("no reuse %v (%d reused), reuse %v (%d reused)",
		plain.elapsed, plain.prefixReused, reuse.elapsed, reuse.prefixReused)
	if plain.prefixReused != 0 {
		t.Errorf("the reuse-off row reported %d reused positions", plain.prefixReused)
	}
	if reuse.prefixReused == 0 {
		t.Error("the reuse-on row served no positions from the prefix, so reuse is not applied")
	}
}

// TestSuitePolicyPairsDiffer is the counterpart for the admission policies: the two rows
// differ only in policy, and the short request's latency is what a policy changes.
func TestSuitePolicyPairsDiffer(t *testing.T) {
	o := testSuiteOptions(t)
	var shortest, fifo result
	for _, sc := range scenarioList() {
		switch sc.name {
		case "policy shortest":
			res, err := sc.run(o)
			if err != nil {
				t.Fatalf("%s: %v", sc.name, err)
			}
			shortest = res
		case "policy fifo":
			res, err := sc.run(o)
			if err != nil {
				t.Fatalf("%s: %v", sc.name, err)
			}
			fifo = res
		}
	}
	// Compare the round the short request first ran, not the wall time. Two policies
	// reordering the same work differ by a few milliseconds on a small model, and a
	// millisecond comparison then measures which goroutine woke first -- this assertion
	// failed one run in six before the round was used instead.
	t.Logf("shortest first round %d, fifo %d", shortest.firstRound, fifo.firstRound)
	if shortest.firstRound >= fifo.firstRound {
		t.Errorf("shortest served the short request on round %d and fifo on round %d; "+
			"shortest must reach it sooner", shortest.firstRound, fifo.firstRound)
	}
}

// TestSuitePolicyRowExplainsRaisedTokenCount covers the note that keeps the table from
// contradicting its own header.
//
// The policy rows need a long request the queue can order, so they raise anything below 60
// tokens. Measured with --max-tokens 4: the header printed "generating: 4 tokens per request"
// and the policy rows reported 63, with nothing to say why. A reader comparing rows has no
// way to tell a bug in the token count from a deliberate floor.
//
// Both directions are asserted, because a note that appears unconditionally would be noise
// on every ordinary run.
func TestSuitePolicyRowExplainsRaisedTokenCount(t *testing.T) {
	// Below the floor: the note must say what was asked, what was used, and why.
	low := raisedNote(true, 4, 60)
	for _, want := range []string{"4", "60", "--max-tokens"} {
		if !strings.Contains(low, want) {
			t.Errorf("note %q does not mention %q", low, want)
		}
	}
	// Above the floor: silent.
	if got := raisedNote(false, 120, 120); got != "" {
		t.Errorf("note for a run that was not raised: %q", got)
	}

	// And the rows really do report the raised total: 60 long + 3 short.
	o := testSuiteOptions(t)
	o.maxTok = 4
	for _, sc := range scenarioList() {
		if sc.name != "policy shortest" && sc.name != "policy fifo" {
			continue
		}
		res, err := sc.run(o)
		if err != nil {
			t.Fatalf("%s: %v", sc.name, err)
		}
		if res.tokens != 63 {
			t.Errorf("%s generated %d tokens, want 63 (60 raised + 3 short)", sc.name, res.tokens)
		}
		if !strings.Contains(res.extra, "raised") {
			t.Errorf("%s note %q does not explain the raised count", sc.name, res.extra)
		}
	}
}

// TestSuiteRejectsFlagsItWouldIgnore covers the guard that replaced silent flag loss.
//
// This test used to say the suite "ignores --policy" and that a typo'd value "passes
// silently", which was true and was the defect: cmdBench now walks what was actually set and
// refuses anything the suite does not read. The comment survived the fix, so the test
// asserted the old behaviour -- that ParsePriority rejects a bad name -- which no longer
// describes anything the suite does with the flag.
//
// Driven through cmdBench rather than through a copied flag list, so the assertion is about
// the code path a caller takes. A copy of the allowed set inside the test would pass while
// the real one drifted.
func TestSuiteRejectsFlagsItWouldIgnore(t *testing.T) {
	model := suiteModel(t)

	// Each of these changes what the table would measure, so accepting it silently would
	// report numbers the operator did not ask for.
	for _, extra := range [][]string{
		{"--policy", "shortest"},
		{"--concurrency", "4"},
		{"--requests", "10"},
		{"--prefix-cache"},
	} {
		args := append([]string{"--model", model, "--suite", "--max-tokens", "1"}, extra...)
		err := cmdBench(args)
		if err == nil {
			t.Errorf("cmdBench accepted %v with --suite", extra)
			continue
		}
		if !strings.Contains(err.Error(), "--suite") {
			t.Errorf("%v: error %q does not say --suite is why", extra, err)
		}
	}

	// The flags the suite does use must still be accepted, or the guard would be satisfied
	// by refusing everything. Run with a one-token budget so the table finishes quickly.
	if err := cmdBench([]string{"--model", model, "--suite", "--max-tokens", "1", "--workers", "2"}); err != nil {
		t.Errorf("cmdBench rejected the flags --suite uses: %v", err)
	}
}

// TestEarlyStopsAreCounted checks the field that explains a token total shorter than the
// budget. The fixture here has a real end-of-sequence token, so a long enough budget
// eventually reaches it; a request that stops early must be counted rather than silently
// producing fewer tokens than its row's neighbours.
func TestEarlyStopsAreCounted(t *testing.T) {
	// A model that must stop on its first step, rather than one that happens to. The EOS
	// id is pointed at the piece this fixture's greedy path emits -- the score table is
	// derived from the vocabulary, so which piece wins is a property of the fixture and
	// not something a test should bet on.
	//
	// Finding it first is the honest way to do this: the alternative, choosing a
	// vocabulary that happens to reach EOS in a couple of steps, is what broke when the
	// fixture's words changed.
	probe := gguftest.Model{ContextLen: 256, NoBytes: true}.Write(t, t.TempDir())
	eos := firstGreedyToken(t, probe)
	path := gguftest.Model{ContextLen: 256, NoBytes: true, EOSID: eos, BOSID: 1}.Write(t, t.TempDir())
	o := suiteOptions{
		model:   path,
		prompt:  []int32{1, 4, 5},
		maxTok:  64,
		workers: 2,
	}
	res, err := runRequests(o, 2, 2, engine.Options{})
	if err != nil {
		t.Fatalf("runRequests: %v", err)
	}
	// On this fixture the greedy argmax walks to the end-of-sequence token within a few
	// steps, so both requests stop early. That is asserted rather than tolerated: a test
	// whose shortfall branch is never taken has not checked the accounting.
	if res.earlyStops != 2 {
		t.Fatalf("earlyStops = %d with a budget of %d and %d tokens produced; "+
			"both requests should have stopped on EOS", res.earlyStops, o.maxTok, res.tokens)
	}
	if res.tokens >= 2*o.maxTok {
		t.Errorf("tokens = %d reached the full budget despite %d early stops",
			res.tokens, res.earlyStops)
	}
}

// firstGreedyToken returns the id the model emits for a fixed prompt, so a test that
// needs generation to stop immediately can point EOS at it instead of hoping the
// vocabulary produces an end-of-sequence token on its own.
func firstGreedyToken(t *testing.T, path string) int {
	t.Helper()
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	cfg, err := llama.LoadConfig(gf)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	m, err := llama.New(path)
	if err != nil {
		t.Fatalf("llama.New: %v", err)
	}
	cache, err := llama.NewKVCache(cfg, cfg.ContextLen)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}
	logits, err := m.Prefill(cache, []int32{1, 4, 5}, 0)
	if err != nil {
		t.Fatalf("Prefill: %v", err)
	}
	best := 0
	for i, v := range logits {
		if v > logits[best] {
			best = i
		}
	}
	return best
}

// TestPrefixPairActuallyReuses pins what the prefix rows exist to show.
//
// The pair used to submit four requests to a MaxActive=4 engine, so all four prefilled
// together and no request ever arrived after another had cached its prefix: both rows
// printed the same throughput and no reader could tell whether reuse happened and did not
// help, or never happened. The scenario is sequential now, and this asserts that the reuse
// it claims to measure is real rather than assumed.
//
// A second trap sat behind the first, and it is the one the real command hit: a block is
// only published to the prefix index when its last position is written, so a prompt shorter
// than one block never produces anything to reuse. The command's default prompt is five
// tokens against a sixteen-position block, so even the sequential pair measured zero until
// the scenario extended its prompt to span two blocks.
//
// The test's own prompt is already long enough to span blocks, so it cannot tell the
// concurrent and sequential shapes apart -- both reuse once the prompt is long enough. What
// it does pin is that the reuse-on row reuses and the reuse-off row does not, which is the
// property the pair exists to demonstrate.
func TestPrefixPairActuallyReuses(t *testing.T) {
	o := testSuiteOptions(t)
	var off, on *result
	for _, sc := range scenarioList() {
		if sc.name != "prefix no reuse" && sc.name != "prefix reuse x4" {
			continue
		}
		res, err := sc.run(o)
		if err != nil {
			t.Fatalf("%s: %v", sc.name, err)
		}
		if sc.name == "prefix no reuse" {
			off = &res
		} else {
			on = &res
		}
	}
	if off == nil || on == nil {
		t.Fatal("the prefix scenarios are not both in the list")
	}
	if off.prefixReused != 0 {
		t.Errorf("reuse off reported %d reused positions, want 0", off.prefixReused)
	}
	if on.prefixReused == 0 {
		t.Error("reuse on reported no reused positions: the scenario does not exercise the " +
			"path it is named after")
	}
	// Three of the four requests should find the prefix; the first has nothing to find.
	if on.prefixReused%3 != 0 {
		t.Errorf("reused %d positions, which is not a multiple of the three later requests",
			on.prefixReused)
	}
}

// TestSubmitBenchBatchDoesNotPreallocateFromTheBatchCount covers the allocation the bench
// loop used to make with the batch size as its capacity.
//
// --concurrency and --requests accept the whole int range, so `bench --concurrency
// 9223372036854775807` (total defaults to the concurrency) reached make([]<-chan
// engine.Event, batch) and panicked with "makeslice: len out of range" before the first
// request. submitBenchBatch caps its reservation and appends; the second return here proves
// the submission callback runs at all with a batch far past MaxInt's usable range.
func TestSubmitBenchBatchDoesNotPreallocateFromTheBatchCount(t *testing.T) {
	var calls int
	chans, err := submitBenchBatch(math.MaxInt, func() (<-chan engine.Event, error) {
		calls++
		return nil, fmt.Errorf("stub submit %d", calls)
	})
	if err == nil {
		t.Fatal("submitBenchBatch returned nil error after a failing submit")
	}
	if chans != nil {
		t.Errorf("chans = %v after a failed submit, want nil", chans)
	}
	if calls != 1 {
		t.Errorf("submit ran %d times, want 1: the first failure ends the round", calls)
	}
	// And a normal batch keeps every channel in submission order.
	seq := []<-chan engine.Event{make(chan engine.Event), make(chan engine.Event)}
	i := 0
	got, err := submitBenchBatch(2, func() (<-chan engine.Event, error) {
		ch := seq[i]
		i++
		return ch, nil
	})
	if err != nil {
		t.Fatalf("submitBenchBatch(2): %v", err)
	}
	if len(got) != 2 || got[0] != seq[0] || got[1] != seq[1] {
		t.Errorf("channels = %v, want the two submitted in order", got)
	}
}

// TestBenchSingleMeasurement covers cmdBench's single-measurement path.
// TestBenchSingleMeasurement covers cmdBench's single-measurement path.
//
// The existing bench tests drive cmdBench twice and neither reaches this path: the rejection
// cases return on a validation error, and the accepted case passes --suite, which branches off
// at line 94 before any engine is built. So the whole single-run path -- opening the model,
// choosing a cache, running the load, and printing the report -- had no test, and
// Model.Runner() is called nowhere else in production, which is why it sat at 0% coverage.
//
// The report line is what is asserted: it is where the worker fan-out a caller asked for is
// echoed back, so a run whose options were silently dropped shows up here rather than only in
// numbers that look slightly wrong.
func TestBenchSingleMeasurement(t *testing.T) {
	model := suiteModel(t)

	out := captureStdout(t, func() {
		err := cmdBench([]string{
			"--model", model,
			"--max-tokens", "1",
			"--requests", "1",
			"--concurrency", "1",
			"--workers", "2",
		})
		if err != nil {
			t.Errorf("cmdBench: %v", err)
		}
	})

	// The report has to name the worker count it ran with. Comparing the number matters:
	// printing the flag's default would satisfy a test that only looked for the word.
	if !strings.Contains(out, "workers 2") {
		t.Errorf("bench report does not name the worker count:\n%s", out)
	}
	if !strings.Contains(out, "generating:  1 tokens x 1 requests") {
		t.Errorf("bench report does not describe the run:\n%s", out)
	}
	// A single measurement reports one run, not the suite's table, so the header must be the
	// one-line form and the kv cache line must be present for whichever cache was chosen.
	if !strings.Contains(out, "kv cache:") {
		t.Errorf("bench report has no kv cache line:\n%s", out)
	}
	if strings.Contains(out, "scenario") {
		t.Errorf("a single measurement printed a suite table:\n%s", out)
	}
}

// TestBenchPerStreamDividesByStreamsNotByTheCap covers a figure that was wrong by a factor.
//
// `per stream` divided throughput by --concurrency, which is a ceiling rather than a count.
// The submit loop honours min(concurrency, total requests), so asking for fewer requests than
// the cap allows runs that many streams -- and dividing by the cap then under-reports each
// stream's speed. Measured with `--requests 1 --concurrency 4`: one stream ran at 212.8 tok/s
// and the report said 53.2, because it divided by four.
//
// The two cases are asserted together, because the fix has to leave the ordinary case alone:
// with as many requests as the cap, the divisor is still the cap.
func TestBenchPerStreamDividesByStreamsNotByTheCap(t *testing.T) {
	model := suiteModel(t)

	run := func(args ...string) (throughput, perStream float64) {
		t.Helper()
		out := captureStdout(t, func() {
			if err := cmdBench(append([]string{"--model", model, "--workers", "2"}, args...)); err != nil {
				t.Errorf("cmdBench: %v", err)
			}
		})
		return parseRate(t, out, "throughput:"), parseRate(t, out, "per stream:")
	}

	// Fewer requests than the cap: one stream, so the two figures must agree.
	one, onePer := run("--max-tokens", "2", "--requests", "1", "--concurrency", "4")
	if one <= 0 || onePer <= 0 {
		t.Fatalf("rates were not positive: throughput %v, per stream %v", one, onePer)
	}
	if diff := one - onePer; diff > one*0.01 || diff < -one*0.01 {
		t.Errorf("with one request and --concurrency 4, throughput %v and per stream %v differ; "+
			"a single stream's rate is the throughput", one, onePer)
	}

	// Requests equal to the cap: the divisor is the cap, so per stream is a quarter.
	total, per := run("--max-tokens", "2", "--requests", "4", "--concurrency", "4")
	if total <= 0 || per <= 0 {
		t.Fatalf("rates were not positive: throughput %v, per stream %v", total, per)
	}
	want := total / 4
	if diff := per - want; diff > want*0.01 || diff < -want*0.01 {
		t.Errorf("with 4 requests at --concurrency 4, per stream is %v; throughput %v implies %v",
			per, total, want)
	}
}

// parseRate reads a tok/s figure from a labelled line of the bench report.
func parseRate(t *testing.T, out, label string) float64 {
	t.Helper()
	for line := range strings.SplitSeq(out, "\n") {
		rest, ok := strings.CutPrefix(strings.TrimSpace(line), label)
		if !ok {
			continue
		}
		fields := strings.Fields(rest)
		if len(fields) == 0 {
			continue
		}
		v, err := strconv.ParseFloat(fields[0], 64)
		if err != nil {
			t.Fatalf("parsing %q from %q: %v", fields[0], line, err)
		}
		return v
	}
	t.Fatalf("no %q line in:\n%s", label, out)
	return 0
}

// TestBenchRefusesABlockBiggerThanTheContext covers bench's copy of the prefix-cache trap.
//
// The run reports how many prompt positions it reused, and a reader compares that number
// against zero. A block larger than the context guarantees zero for a reason that has nothing
// to do with whether reuse pays, so the flag is refused rather than measured.
func TestBenchRefusesABlockBiggerThanTheContext(t *testing.T) {
	// The fixture's default window is 64 positions, so 1000 cannot fit.
	path := gguftest.Model{NoEOS: true}.Write(t, t.TempDir())
	err := cmdBench([]string{
		"--model", path, "--blocks", "8", "--block-size", "1000", "--prefix-cache",
		"--max-tokens", "1", "--concurrency", "1",
	})
	if err == nil {
		t.Fatal("bench accepted a block larger than the context with --prefix-cache")
	}
	for _, want := range []string{"--block-size", "1000", "64"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %q", err, want)
		}
	}
}

// TestTokPerSec covers the arithmetic behind the table's TOK/S column.
//
// The column is the reason anyone reads the suite, and tokPerSec had no test: inverting the
// division, or moving the zero guard from `<= 0` to `< 0`, both passed the cmd suite. The
// second is the one worth guarding -- an elapsed of exactly zero divides by zero, and a
// float64 division by zero yields +Inf or NaN rather than panicking, so the table would print
// "Inf" in a cell an operator reads as a measurement.
//
// A duration of exactly zero is not hypothetical: a scenario whose requests all fail
// immediately, or a clock at coarse resolution on a fast machine, produces one.
func TestTokPerSec(t *testing.T) {
	cases := []struct {
		name    string
		tokens  int
		elapsed time.Duration
		want    float64
	}{
		{"one second", 100, time.Second, 100},
		{"half a second", 50, 500 * time.Millisecond, 100},
		{"two seconds", 100, 2 * time.Second, 50},
		{"no tokens", 0, time.Second, 0},
		// The two states that must not divide: a zero duration and a negative one. Negative
		// is not producible by a monotonic clock, but the field is a plain Duration and the
		// guard exists for both.
		{"zero elapsed", 10, 0, 0},
		{"negative elapsed", 10, -time.Second, 0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			r := result{tokens: c.tokens, elapsed: c.elapsed}
			got := r.tokPerSec()
			if math.IsNaN(got) || math.IsInf(got, 0) {
				t.Fatalf("tokPerSec(%d tokens, %v) = %v, which is not a number a table can print",
					c.tokens, c.elapsed, got)
			}
			if got != c.want {
				t.Errorf("tokPerSec(%d tokens, %v) = %v, want %v",
					c.tokens, c.elapsed, got, c.want)
			}
		})
	}
}

// TestRowNoteExplainsTheRow covers the NOTE cell, which is where a surprising number is
// explained rather than left to look like a measurement bug.
//
// runSuite writes to os.Stdout, so none of this was reachable from a test before rowNote was
// extracted: raising the early-stop threshold, the reuse threshold or the failure threshold
// by one each passed the cmd suite. The clauses matter more than they look -- a row that
// generated fewer tokens than its neighbours, or two prefix rows that print the same
// throughput, are exactly the shapes a reader interprets as the tool being wrong.
func TestRowNoteExplainsTheRow(t *testing.T) {
	sc := scenario{name: "row", note: "baseline"}
	cases := []struct {
		name string
		res  result
		want string
	}{
		{"plain", result{}, "baseline"},
		{"extra", result{extra: "paged 8x16"}, "baseline; paged 8x16"},
		{"one early stop", result{earlyStops: 1},
			"baseline; 1 request(s) stopped early on EOS"},
		{"two early stops", result{earlyStops: 2},
			"baseline; 2 request(s) stopped early on EOS"},
		{"one reused position", result{prefixReused: 1},
			"baseline; 1 prompt positions reused"},
		{"many reused positions", result{prefixReused: 96},
			"baseline; 96 prompt positions reused"},
		{"all three", result{extra: "paged 8x16", earlyStops: 1, prefixReused: 32},
			"baseline; paged 8x16; 1 request(s) stopped early on EOS; 32 prompt positions reused"},
		// The spread leads, because it decides whether comparing this row to its neighbour means
		// anything. Appended at the end it would sit past a multi-clause note and be missed.
		{"spread leads", result{spread: "median of 3 runs, spread 6%", extra: "paged 8x16"},
			"median of 3 runs, spread 6%; baseline; paged 8x16"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := rowNote(sc, c.res); got != c.want {
				t.Errorf("rowNote = %q, want %q", got, c.want)
			}
		})
	}

	// A scenario's own note is not optional: every entry in the list has one, and the cell
	// opening with the description is what makes the table readable without the code.
	for _, s := range scenarioList() {
		if s.note == "" {
			t.Errorf("scenario %q has no note", s.name)
		}
	}
}

// TestRowLine covers the two shapes a row can take that are not a plain measurement.
//
// runSuite writes to os.Stdout, so the rendering inside it was unobservable: printing a failed
// scenario as a row of dashes, or a missing first-token time as "0s", both passed the cmd suite.
// Either would be read as a result rather than as an absence.
func TestRowLine(t *testing.T) {
	sc := scenario{name: "single", note: "baseline"}

	t.Run("a measurement", func(t *testing.T) {
		got := rowLine(sc, result{
			tokens:     64,
			elapsed:    500 * time.Millisecond,
			firstToken: 41 * time.Millisecond,
		}, nil)
		want := "single\t64\t500ms\t128.0\t41ms\tbaseline"
		if got != want {
			t.Errorf("rowLine = %q, want %q", got, want)
		}
		// Six cells, so a row cannot silently lose a column.
		if n := len(strings.Split(got, "\t")); n != 6 {
			t.Errorf("rowLine produced %d cells, want 6: %q", n, got)
		}
	})

	t.Run("a scenario that did not run", func(t *testing.T) {
		got := rowLine(sc, result{}, errors.New("model would not load"))
		if !strings.Contains(got, "failed:") {
			t.Errorf("rowLine = %q, want it to say the scenario failed", got)
		}
		if !strings.Contains(got, "model would not load") {
			t.Errorf("rowLine = %q, want it to carry the reason", got)
		}
		// Every measurement cell is a dash: a zero would read as a measurement of nothing.
		cells := strings.Split(got, "\t")
		for i := 1; i <= 4; i++ {
			if cells[i] != "-" {
				t.Errorf("cell %d = %q, want a dash for a scenario that did not run", i, cells[i])
			}
		}
	})

	t.Run("no first-token time recorded", func(t *testing.T) {
		got := rowLine(sc, result{tokens: 8, elapsed: time.Second}, nil)
		cells := strings.Split(got, "\t")
		if cells[4] != "-" {
			t.Errorf("first-token cell = %q, want a dash when none was recorded", cells[4])
		}
		// The rest of the row still has its numbers, or the dash would hide a real row.
		if cells[1] != "8" {
			t.Errorf("token cell = %q, want 8", cells[1])
		}
	})
}

// TestPrefixRowsActuallyDiffer covers the one comparison the suite exists to make.
//
// "prefix no reuse" and "prefix reuse x4" are printed as a pair, and the note says so: the
// reader is meant to compare them. Making them measure the same thing would leave the table
// looking correct while saying nothing -- the reuse row would report the same throughput for
// the same reason, and nothing distinguishes that from "reuse is having no effect".
//
// Every setting runSequential needs is checked here through the engine's own counter rather
// than through timing, so the assertion does not depend on how fast the machine is. Changing
// MaxActive from 1, shrinking the prompt-repetition target to one block, or dropping
// PrefixCache from the second row each made the two rows identical.
func TestPrefixRowsActuallyDiffer(t *testing.T) {
	o := testSuiteOptions(t)

	byName := map[string]scenario{}
	for _, sc := range scenarioList() {
		byName[sc.name] = sc
	}
	off, ok := byName["prefix no reuse"]
	if !ok {
		t.Fatal("the suite has no \"prefix no reuse\" row")
	}
	on, ok := byName["prefix reuse x4"]
	if !ok {
		t.Fatal("the suite has no \"prefix reuse x4\" row")
	}

	// Sequential order, so the two runs do not interfere through shared timing.
	offRes, err := off.run(o)
	if err != nil {
		t.Fatalf("%s: %v", off.name, err)
	}
	onRes, err := on.run(o)
	if err != nil {
		t.Fatalf("%s: %v", on.name, err)
	}

	// Reuse off must reuse nothing -- that is what makes the row a baseline rather than a
	// second measurement of the same thing.
	if offRes.prefixReused != 0 {
		t.Errorf("the reuse-off row reported %d reused positions, want 0", offRes.prefixReused)
	}
	// Reuse on must reuse something. A zero here means either the cache was never enabled for
	// this row, or the requests arrived together and had nothing to reuse from.
	if onRes.prefixReused == 0 {
		t.Errorf("the reuse-on row reported 0 reused positions; the pair cannot be compared")
	}
	// And both rows still did the same work, so the difference is the cache and not the load.
	if onRes.tokens != offRes.tokens {
		t.Errorf("the rows generated %d and %d tokens; they must do the same work",
			onRes.tokens, offRes.tokens)
	}
}

// TestRunSequentialRepeatsAShortPrompt covers the loop that makes a short prompt reusable.
//
// A block is published only when its last position is written, so a prompt shorter than one
// block never produces a reusable prefix and the reuse row measures zero however the cache is
// configured. The suite's own prompt is 90 tokens against a 16-position block, so that loop
// never runs in the table -- the protection is for a caller who passes something short, which is
// exactly the case a reader would not think to try.
//
// The assertion is on the engine's reuse counter rather than on the repeated text, because the
// count is what the row prints.
func TestRunSequentialRepeatsAShortPrompt(t *testing.T) {
	o := testSuiteOptions(t)
	// Three tokens against a 16-position block: nothing can be published without repeating.
	if len(o.prompt) < 3 {
		t.Fatalf("the suite prompt is only %d tokens", len(o.prompt))
	}
	o.prompt = o.prompt[:3]

	const blockSize = 16
	res, err := runSequential(o, 4, engine.Options{
		Workers: 2, BlockSize: blockSize, Blocks: 4096, PrefixCache: true,
	})
	if err != nil {
		t.Fatalf("runSequential: %v", err)
	}
	if res.prefixReused == 0 {
		t.Errorf("a 3-token prompt against a %d-position block reused nothing; the prompt has "+
			"to be repeated before anything can be published", blockSize)
	}
	// At least one whole block's worth of positions came from the shared prefix, which cannot
	// happen unless the prompt spans one.
	if res.prefixReused < blockSize {
		t.Errorf("reused %d positions, want at least one %d-position block",
			res.prefixReused, blockSize)
	}
}

// TestSuiteReuseRowPadsAShortPrompt covers the repetition runSequential applies to the caller's
// prompt.
//
// A prompt shorter than one block publishes nothing to the prefix index, so the reuse row would
// measure zero however the cache is configured. Repeating it to two blocks is what makes the row
// meaningful. The existing fixture's prompt is 90 tokens -- far past both one block and two -- so
// the loop never runs there and lowering the threshold from 2*block to 1*block changed nothing
// measurable.
//
// This test uses a three-token prompt, so the loop has to run, and asserts the row reports reuse
// across at least one block per request: four requests reusing one block each is the floor.
func TestSuiteReuseRowPadsAShortPrompt(t *testing.T) {
	path := suiteModel(t)
	tok, cfg, err := benchLoad(path)
	if err != nil {
		t.Fatalf("benchLoad: %v", err)
	}
	prompt := tok.Encode("hi", cfg.BOSID >= 0)
	if n := len(prompt); n >= 16 {
		t.Fatalf("the prompt is already %d tokens, so it does not need padding", n)
	}

	o := suiteOptions{model: path, prompt: prompt, maxTok: 4, workers: 1}
	var sc scenario
	for _, c := range scenarioList() {
		if c.name == "prefix reuse x4" {
			sc = c
		}
	}
	if sc.run == nil {
		t.Fatal("scenarioList has no prefix reuse row")
	}
	res, err := sc.run(o)
	if err != nil {
		t.Fatalf("%s: %v", sc.name, err)
	}
	// Four requests over a two-block prompt: the first fills it, and each of the other three reuses
	// both blocks, so four requests' worth is 96 positions -- measured. Padding to one block instead
	// reports 48, which is why the floor is two blocks rather than one.
	//
	// The number is not asserted exactly: it is the model's block count times the requests that
	// reused, and a different fixture would report a different total. What the threshold pins is
	// that the padded prompt spans two blocks, which is what the row's NOTE promises the reader.
	// Measured on this fixture: two blocks of padding report 96 reused positions and one block
	// reports 48, so the floor that separates them is above 48 and at or below 96. Three requests
	// reuse both blocks and the first reuses none, which is where 96 comes from; padding to one
	// block halves it.
	const twoBlocksPerRequest = 96
	if res.prefixReused <= twoBlocksPerRequest/2 {
		t.Errorf("a %d-token prompt reported %d reused positions; padding to one block instead of "+
			"two reports 48, so the prompt was padded to one block and the NOTE's \"two blocks\" "+
			"disagrees with the measurement", len(prompt), res.prefixReused)
	}
}

// TestResolveWorkers covers the default the printed header reports.
//
// The count is measurement metadata: a table pasted into a document says how many kernel workers
// produced it, so the header has to agree with what the run actually used. Zero and negative both mean
// "one per CPU", which is what the engine does when given none.
func TestResolveWorkers(t *testing.T) {
	cpus := runtime.GOMAXPROCS(0)

	// Spelled out rather than table-driven, because the default's value is the machine's CPU count and
	// a literal in a table would pin this test to the machine it was written on.
	if got := resolveWorkers(0); got != cpus {
		t.Errorf("resolveWorkers(0) = %d, want the CPU count %d", got, cpus)
	}
	if got := resolveWorkers(-5); got != cpus {
		t.Errorf("resolveWorkers(-5) = %d, want the CPU count %d", got, cpus)
	}
	// An explicit count is used as given, including one below the CPU count and one above it.
	if got := resolveWorkers(1); got != 1 {
		t.Errorf("resolveWorkers(1) = %d, want 1", got)
	}
	if got := resolveWorkers(cpus + 7); got != cpus+7 {
		t.Errorf("resolveWorkers(%d) = %d, want it unchanged", cpus+7, got)
	}
}

// TestResolveWorkersIsWhatTheHeaderPrints ties the helper to the line a reader sees.
//
// The header line is the only place this value surfaces, so a helper that returns the right number
// while the header interpolates something else would still be wrong.
func TestResolveWorkersIsWhatTheHeaderPrints(t *testing.T) {
	src, err := os.ReadFile("bench_suite.go")
	if err != nil {
		t.Fatalf("reading bench_suite.go: %v", err)
	}
	// The printf that emits the header must take its fourth argument from resolveWorkers' result.
	if !strings.Contains(string(src), "workers := resolveWorkers(o.workers)") {
		t.Error("the suite header no longer derives its worker count from resolveWorkers")
	}
	if strings.Contains(string(src), "workers := o.workers") {
		t.Error("the suite still uses the raw option for its header")
	}
}

// TestBenchPropagatesSetupErrors covers the failures that happen before any measurement.
//
// Each is a flag the operator got wrong, and each must reach the caller rather than being defaulted
// over: a bad --policy silently replaced by fifo would run the wrong experiment and print a table that
// looks right.
//
// The assertions are on what the error says, because a caller sees only the message; the policy
// error's own text comes from internal/engine, so the check is that it survives the trip unchanged.
func TestBenchPropagatesSetupErrors(t *testing.T) {
	model := suiteModel(t)

	t.Run("an unknown scheduling policy", func(t *testing.T) {
		err := cmdBench([]string{"--model", model, "--policy", "bogus", "--max-tokens", "1", "--concurrency", "1"})
		if err == nil {
			t.Fatal("bench ran with an unknown policy")
		}
		// The value the operator typed and the accepted set, both from the engine's message.
		for _, want := range []string{"bogus", "fifo", "shortest", "fair"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not mention %q", err, want)
			}
		}
	})

	t.Run("a prompt that fills the context", func(t *testing.T) {
		// The fixture's context is 512 positions; "a " is one token per repeat and the fixture's two
		// special tokens add two more, so this is 522 and comfortably past the limit.
		long := strings.Repeat("a ", 520)
		err := cmdBench([]string{"--model", model, "--prompt", long, "--max-tokens", "1", "--concurrency", "1"})
		if err == nil {
			t.Fatal("bench accepted a prompt longer than the context")
		}
		if !strings.Contains(err.Error(), "context is") {
			t.Errorf("error %q does not state the context limit", err)
		}
		// The two counts, since the message carries both and a reader compares them.
		if !strings.Contains(err.Error(), "512") {
			t.Errorf("error %q does not state the context size", err)
		}
	})

	// The boundary: 510 repeats encode to exactly 512 tokens, filling the context with no room to
	// generate. This is what pins `>=`; a 513-token prompt is refused either way.
	t.Run("a prompt that exactly fills the context", func(t *testing.T) {
		full := strings.Repeat("a ", 510)
		err := cmdBench([]string{"--model", model, "--prompt", full, "--max-tokens", "1", "--concurrency", "1"})
		if err == nil {
			t.Fatal("bench accepted a prompt with no room left to generate")
		}
		if !strings.Contains(err.Error(), "context is 512") {
			t.Errorf("error %q does not state the context size", err)
		}
	})
}

// TestRunRefusesAnEmptyEncoding covers the guard that fires before the model runs.
//
// A model that declares no BOS, given an empty prompt, encodes to nothing. Without the check the
// engine is handed an empty prompt and the failure surfaces there as a context complaint, which names
// neither the prompt nor the reason.
//
// built through the same fixture entry point the other CLI tests use; BOSID -1 is what removes the only
// token this prompt would have had.
func TestRunRefusesAnEmptyEncoding(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 64, BOSID: -1}.Write(t, t.TempDir())
	err := cmdRun([]string{"--model", path, "--max-tokens", "1", ""})
	if err == nil {
		t.Fatal("run accepted a prompt that encodes to nothing")
	}
	if !strings.Contains(err.Error(), "no tokens") {
		t.Errorf("error %q does not say the prompt encoded to nothing", err)
	}
}

// TestRunSeedZeroIsNotSeedZero covers the sentinel meaning "pick a seed".
//
// --seed 0 asks for a random seed rather than the reproducible zero, so two runs with it must be free
// to differ while two runs at --seed 7 must not. The check is on the sampler's behaviour through a real
// generation, since that is what the flag controls.
func TestRunSeedZeroIsNotSeedZero(t *testing.T) {
	model := suiteModel(t)

	// The same fixed seed twice: identical output, because the sampler is the only source of
	// variation and it is seeded the same way.
	first := captureStdout(t, func() {
		_ = cmdRun([]string{"--model", model, "--max-tokens", "8", "--temp", "1.2", "--seed", "7", "Once"})
	})
	second := captureStdout(t, func() {
		_ = cmdRun([]string{"--model", model, "--max-tokens", "8", "--temp", "1.2", "--seed", "7", "Once"})
	})
	if first != second {
		t.Errorf("two runs with --seed 7 differ:\n%q\n%q", first, second)
	}

	// Seed zero picks from the clock, so two runs must differ. Sixty-four samples at temperature 1.5
	// over a 32k vocabulary: identical text would mean both runs used the same seed, which is exactly
	// the defect this covers.
	//
	// Skipping on equality would defeat it -- the mutation that removes the sentinel makes the two runs
	// identical by construction, and a skip reports that as a pass.
	a := captureStdout(t, func() {
		_ = cmdRun([]string{"--model", model, "--max-tokens", "64", "--temp", "1.5", "--seed", "0", "Once"})
	})
	b := captureStdout(t, func() {
		_ = cmdRun([]string{"--model", model, "--max-tokens", "64", "--temp", "1.5", "--seed", "0", "Once"})
	})
	if a == b {
		t.Errorf("two --seed 0 runs produced identical text, so the sentinel did not reach the clock: %q", a)
	}
}

// writeFailer accepts writes until it has taken limit of them, then fails.
//
// A writer that always fails cannot show whether later writes are skipped: the first failure already
// ends the table, so the skip guard never gets a chance to matter.
type writeFailer struct {
	limit int
	took  int // successful writes
	calls int // every write, including the failing ones
	err   error
}

func (w *writeFailer) Write(p []byte) (int, error) {
	w.calls++
	if w.took >= w.limit {
		return 0, w.err
	}
	w.took++
	return len(p), nil
}

// TestWriteTableReportsAWriteFailure covers the path the suite takes when its output is gone.
//
// Nothing could reach it: the table is written to os.Stdout, which a test cannot make fail. It matters
// because a broken pipe is an ordinary outcome -- a benchmark piped into head does it -- and the caller
// needs to be told rather than getting a truncated table reported as success.
func TestWriteTableReportsAWriteFailure(t *testing.T) {
	wantErr := errors.New("broken pipe")
	rows := []suiteRow{
		{scenario: scenario{name: "first"}},
		{scenario: scenario{name: "second"}},
	}

	// Fails on the very first write: the header never lands.
	err := writeTable(&writeFailer{limit: 0, err: wantErr}, rows)
	if err == nil {
		t.Fatal("writeTable reported success with a failing writer")
	}
	if !errors.Is(err, wantErr) {
		t.Errorf("error %v does not carry the writer's error %v", err, wantErr)
	}
	if !strings.Contains(err.Error(), "write table") {
		t.Errorf("error %q does not say the table is what could not be written", err)
	}

	// Fails after the header: the rows are what goes missing, and the error is the same shape.
	err = writeTable(&writeFailer{limit: 1, err: wantErr}, rows)
	if err == nil {
		t.Fatal("writeTable reported success when the rows could not be written")
	}
	if !errors.Is(err, wantErr) {
		t.Errorf("error %v does not carry the writer's error %v", err, wantErr)
	}
}

// TestWriteTableSkipsWritesAfterTheFirstFailure covers the guard that stops appending to a broken
// stream.
//
// The first error is the one reported, and later rows must not each pay another failing write. The
// count is what distinguishes the guard from its absence: without it the writer sees one call per row.
func TestWriteTableSkipsWritesAfterTheFirstFailure(t *testing.T) {
	rows := make([]suiteRow, 0, 20)
	for i := range 20 {
		rows = append(rows, suiteRow{scenario: scenario{name: strings.Repeat("x", i)}})
	}
	// tabwriter buffers, so a failing Write only surfaces once a line is flushed. Two successful
	// writes then a failure is enough to make the guard observable: with it, no further Write happens.
	w := &writeFailer{limit: 2, err: errors.New("gone")}
	if err := writeTable(w, rows); err == nil {
		t.Fatal("writeTable reported success with a failing writer")
	}
	// The count of every write is what distinguishes the guard from its absence. Without it the
	// writer is called once per flushed line -- measured at 20 for ten rows -- so a bound of 4 sits
	// well clear of both outcomes.
	if w.calls > 4 {
		t.Errorf("the writer was called %d times; writes after the first failure were not skipped",
			w.calls)
	}
}

// TestRunEchoPrintsThePromptFirst covers --echo, which had no test.
//
// Without it a run prints only what the model generated, so a reader copying the output into a
// document gets an answer with no question. With it the prompt is printed first and the generated text
// follows, which is also why the code decodes only the generated part -- printing the whole output would
// repeat the prompt.
func TestRunEchoPrintsThePromptFirst(t *testing.T) {
	model := suiteModel(t)
	const prompt = "Once upon a time"

	withEcho := captureStdout(t, func() {
		if err := cmdRun([]string{"--model", model, "--max-tokens", "4", "--echo", prompt}); err != nil {
			t.Errorf("run --echo: %v", err)
		}
	})
	withoutEcho := captureStdout(t, func() {
		if err := cmdRun([]string{"--model", model, "--max-tokens", "4", prompt}); err != nil {
			t.Errorf("run: %v", err)
		}
	})

	if !strings.HasPrefix(withEcho, prompt) {
		t.Errorf("--echo output does not start with the prompt: %q", withEcho)
	}
	if strings.HasPrefix(withoutEcho, prompt) {
		t.Errorf("output without --echo starts with the prompt: %q", withoutEcho)
	}
	// And the prompt appears exactly once: the generated part must not repeat it.
	if n := strings.Count(withEcho, prompt); n != 1 {
		t.Errorf("--echo printed the prompt %d times, want 1: %q", n, withEcho)
	}
}

// TestRunWritesWhileItGenerates is the regression test for the output that used to arrive only
// at the end.
//
// Every token was collected and printed once, so a long reply showed nothing for as long as it
// took and an interrupted one printed nothing at all -- measured on a 200-token reply against
// Qwen2.5-0.5B: 0 bytes on stdout after 8 seconds, then 1096 bytes at the end. A user watching
// that cannot tell a slow run from a hung one, and a SIGTERM loses the whole reply.
//
// The property is observed from inside the writer, because it is about when the writes happen
// rather than what they say: a writer that records the byte count on each call must see more
// than one call, and must see bytes before the run returns. Recording the length at each call
// rather than the text keeps this independent of the weights -- a fixture's output is
// meaningless, its write pattern is not.
func TestRunWritesWhileItGenerates(t *testing.T) {
	model := textModel(t)

	// Counted separately from the write count: the stream decoder returns "" for a control
	// token and for a byte token that only completes part of a character, so a call that
	// carries nothing is ordinary and says nothing about buffering. What distinguishes
	// streaming from buffering is how many calls carry text.
	var withText int
	var total int
	w := writerFunc(func(p []byte) (int, error) {
		if len(p) > 0 {
			withText++
			total += len(p)
		}
		return len(p), nil
	})

	if err := runTo(w, []string{"--model", model, "--max-tokens", "24", "Once"}); err != nil {
		t.Fatalf("run: %v", err)
	}
	if total == 0 {
		t.Fatal("the run wrote no text at all")
	}
	// One text-bearing call means everything was buffered and written once, which is the
	// behaviour this test exists to prevent. 24 tokens through a stream decoder land in many
	// pieces; requiring 2 keeps the assertion independent of how the decoder chunks them.
	if withText < 2 {
		t.Errorf("text arrived in %d write(s) over a 24-token run; it is flushed only at the end", withText)
	}
}

// writerFunc adapts a function to io.Writer, so a test can observe each write without
// allocating a buffer it never reads.
type writerFunc func([]byte) (int, error)

func (f writerFunc) Write(p []byte) (int, error) { return f(p) }

// TestRunReportsAWriteFailure covers the streaming path's error handling.
//
// A broken pipe is an ordinary outcome here -- `orbix run ... | head -1` produces one as soon as
// head exits -- and the caller has to be told rather than getting a truncated reply reported as
// a complete one.
//
// The writer accepts a few writes and then fails, which is what makes this about the streaming
// path rather than about the final flush: a writer that fails on its first call is caught by the
// flush's own error check even when OnToken's error is thrown away, measured, so the test passed
// against an OnToken that swallowed failures. Failing after the stream has started means the run
// has to notice mid-generation.
func TestRunReportsAWriteFailure(t *testing.T) {
	model := textModel(t)
	wantErr := errors.New("broken pipe")

	// Three writes succeed; a 24-token run makes far more than that, so the failure lands
	// while tokens are still being produced.
	w := &writeFailer{limit: 3, err: wantErr}
	err := runTo(w, []string{"--model", model, "--max-tokens", "24", "Once"})
	if err == nil {
		t.Fatal("run reported success with a failing writer")
	}
	if !errors.Is(err, wantErr) {
		t.Errorf("error %v does not carry the writer's error %v", err, wantErr)
	}
	// The count is what separates "the write failure stopped generation" from "generation
	// ran to completion and the final flush happened to fail too". Both report an error
	// carrying wantErr, so the error alone cannot tell them apart -- measured: with OnToken's
	// error discarded, this test still passed. Stopping at the failure costs 4 calls (three
	// successes and the failure); ignoring it costs one per token the decoder emits, which for
	// this 24-token run is over 20. A bound of 10 sits well clear of both.
	if w.calls > 10 {
		t.Errorf("the writer was called %d times; generation continued after the write failed", w.calls)
	}
}

// TestRunOutputMatchesTheBufferedForm pins that streaming did not change the text.
//
// The stream decoder decides where to drop a leading space and how to reassemble a character
// split across tokens, and both rules can drift from DecodeCompletion's. Comparing the written
// bytes against DecodeCompletion over the same token sequence is the check that they have not:
// without it, a decoder change could alter every reply while every other test stayed green.
func TestRunOutputMatchesTheBufferedForm(t *testing.T) {
	model := textModel(t)
	const prompt = "Once upon a time"

	var got bytes.Buffer
	if err := runTo(&got, []string{"--model", model, "--max-tokens", "12", prompt}); err != nil {
		t.Fatalf("run: %v", err)
	}

	// The same generation through the non-streaming API the run used to call.
	gf, err := gguf.Open(model)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatal(err)
	}
	m, err := llama.New(model)
	if err != nil {
		t.Fatal(err)
	}
	cfg := m.Config()
	cache, err := llama.NewKVCache(cfg, cfg.ContextLen)
	if err != nil {
		t.Fatal(err)
	}
	promptTokens := tok.Encode(prompt, cfg.BOSID >= 0)
	out, err := m.Generate(cache, promptTokens, llama.Greedy{}, llama.GenerateOptions{MaxTokens: 12})
	if err != nil {
		t.Fatal(err)
	}
	want := tok.DecodeCompletion(out[len(promptTokens):]) + "\n"

	if got.String() != want {
		t.Errorf("streamed output differs from DecodeCompletion of the same tokens:\n got %q\nwant %q",
			got.String(), want)
	}
}

// TestRunWarnsBeforeCuttingABudgetToTheWindow covers the preflight note.
//
// The cut was reported only in the --stats block after generation, so `--max-tokens 40000`
// against a 32768-token window generated for minutes with nothing to say the number had been
// replaced. The note names the budget, the window and the room left, which are the three figures
// a caller needs to decide whether to lower it.
//
// It goes to stderr: stdout carries the reply, and a note mixed into it would corrupt a run
// whose output is piped into a file.
func TestRunWarnsBeforeCuttingABudgetToTheWindow(t *testing.T) {
	// A context small enough that an ordinary budget overshoots it.
	path := gguftest.Model{NoEOS: true, ContextLen: 32}.Write(t, t.TempDir())

	// --max-tokens well past the window: the note must appear.
	errOut := captureStderr(t, func() {
		stdout := captureStdout(t, func() {
			if err := runTo(io.Discard, []string{"--model", path, "--max-tokens", "500", "Once"}); err != nil {
				t.Errorf("run: %v", err)
			}
		})
		_ = stdout
	})
	// The three numbers, not the words around them: the budget asked for, and the count that
	// will actually be produced. The 32-position window minus the prompt leaves 26 tokens --
	// "Once" encodes to 6 here, because the fixture vocabulary splits it by character -- and 26
	// is the figure a caller acts on, where asserting the phrase "window" would pass against a
	// note that never said how many tokens the run would produce.
	for _, want := range []string{"500", "26", "at most"} {
		if !strings.Contains(errOut, want) {
			t.Errorf("the preflight note does not mention %q:\n%s", want, errOut)
		}
	}
	// And it must not claim the window is what stopped this run: generation has not started,
	// so nothing has been cut yet. That sentence belongs to the --stats note printed after.
	if strings.Contains(errOut, "was cut to") {
		t.Errorf("the preflight note reports a cut that has not happened:\n%s", errOut)
	}

	// A budget that fits: no note, or every run would print one.
	quiet := captureStderr(t, func() {
		_ = captureStdout(t, func() {
			if err := runTo(io.Discard, []string{"--model", path, "--max-tokens", "4", "Once"}); err != nil {
				t.Errorf("run: %v", err)
			}
		})
	})
	if strings.Contains(quiet, "at most") {
		t.Errorf("a budget that fits still produced the preflight note:\n%s", quiet)
	}
}

// TestRunAcceptsABudgetFarPastTheWindow covers the crash the budget reaches through Generate.
//
// `run --max-tokens 9223372036854775807` passed the raw budget to llama.Generate, which sized its
// output slice len(prompt)+MaxTokens: that overflows to a negative length and makeslice panics
// with "cap out of range" before the first token is decoded. A budget past the window is a
// documented, normal request -- the preflight note already says how many tokens will actually be
// generated -- so it must be cut by the window rather than crash. The budget here is the largest
// int, and the note names both it and the room the 32-position window leaves.
func TestRunAcceptsABudgetFarPastTheWindow(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 32}.Write(t, t.TempDir())
	var runErr error
	errOut := captureStderr(t, func() {
		_ = captureStdout(t, func() {
			runErr = runTo(io.Discard, []string{"--model", path,
				"--max-tokens", "9223372036854775807", "Once"})
		})
	})
	if runErr != nil {
		t.Fatalf("run with the largest budget failed: %v", runErr)
	}
	for _, want := range []string{"9223372036854775807", "at most"} {
		if !strings.Contains(errOut, want) {
			t.Errorf("the preflight note does not mention %q:\n%s", want, errOut)
		}
	}
}

// TestRunSeedSelectsTheStream adds the half TestRunSeedZeroIsNotSeedZero cannot check.
//
// That test compares two runs at the same seed, which stays green if the seed is ignored
// entirely -- an ignored seed also produces two identical runs. The property a seed actually
// promises is that it selects the stream, so two different seeds must produce different text.
//
// The greedy half is the doc comment on --seed made checkable: it says seed "has no effect
// without --temp, because greedy decoding is already deterministic". Three different seeds at a
// fixed budget are compared for equality, and only the absence of --temp makes that the right
// answer.
func TestRunSeedSelectsTheStream(t *testing.T) {
	model := suiteModel(t)
	run := func(args ...string) string {
		return captureStdout(t, func() {
			_ = cmdRun(append([]string{"--model", model}, args...))
		})
	}

	// Two different seeds must not agree. Temperature 1.5 and a 48-token budget put enough
	// samples on the stream that agreement would mean the seed is not reaching the sampler.
	const budget = "48"
	a := run("--max-tokens", budget, "--temp", "1.5", "--seed", "7", "Once")
	b := run("--max-tokens", budget, "--temp", "1.5", "--seed", "8", "Once")
	if a == b {
		t.Errorf("--seed 7 and --seed 8 produced identical text, so the seed does not select the "+
			"stream: %q", a)
	}

	// And with no temperature the flag must do nothing: greedy is already deterministic, so
	// every seed is the same run.
	first := run("--max-tokens", "24", "--seed", "1", "Once")
	for _, seed := range []string{"2", "99", "12345"} {
		got := run("--max-tokens", "24", "--seed", seed, "Once")
		if got != first {
			t.Errorf("--seed %s changed greedy output, so the flag is not ignored without --temp "+
				"as its help says:\nseed 1: %q\nseed %s: %q", seed, first, seed, got)
		}
	}
}

// TestRowLineKeepsAFailureOnOneLine covers what a multi-line error would do to the table.
//
// tabwriter ends a row at a newline, so an error carrying one splits the failure across two
// rows: the measurement cells of the second row are whatever the message happened to contain,
// and every row below shifts out of alignment. One message makes the whole table unreadable,
// which is worse than a truncated one because a reader trusts a table that lines up.
//
// The errors bench receives today are single-line -- ErrQueueFull and ErrPoolExhausted and the
// wrappers around them -- so this was invisible rather than wrong. It is pinned because the
// table's readability depends on a property of code owned by another package.
func TestRowLineKeepsAFailureOnOneLine(t *testing.T) {
	sc := scenario{name: "single"}
	for _, c := range []struct {
		name string
		err  error
		want []string
	}{
		{"a newline", errors.New("first line\nsecond line"), []string{"first line", "second line"}},
		{"a carriage return", errors.New("first\rsecond"), []string{"first", "second"}},
		{"a tab", errors.New("first\tsecond"), []string{"first", "second"}},
		{"all three", errors.New("alpha\nbeta\ngamma\tdelta"), []string{"alpha", "beta", "gamma", "delta"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			got := rowLine(sc, result{}, c.err)
			if strings.ContainsAny(got, "\n\r") {
				t.Errorf("rowLine = %q, which ends the row early or rewinds the line", got)
			}
			// Six cells exactly. A tab inside the message would have made seven, which
			// tabwriter renders as a column that nothing else has.
			if n := len(strings.Split(got, "\t")); n != 6 {
				t.Errorf("rowLine produced %d cells, want 6: %q", n, got)
			}
			// Every word of the message survives, so the failure is still diagnosable after
			// the separator was replaced.
			for _, want := range c.want {
				if !strings.Contains(got, want) {
					t.Errorf("rowLine = %q does not contain %q", got, want)
				}
			}
		})
	}
}

// TestScenarioFailureDoesNotStopTheSuite covers the property runScenarios exists for.
//
// A scenario that fails has to print its reason in the NOTE column and let the rest run: the
// table is the deliverable, and a row missing because an earlier row failed reads as a scenario
// that was never asked for. The exit status still has to be non-zero, or a failed row would
// read as a successful run.
//
// Nothing pinned the continuation before this: the existing suite test asserts that no scenario
// fails on a good model and that a failed one prints "failed:", both of which hold whether or
// not the loop breaks early.
func TestScenarioFailureDoesNotStopTheSuite(t *testing.T) {
	var ran []string
	ok := func(name string) scenario {
		return scenario{name: name, run: func(suiteOptions) (result, error) {
			ran = append(ran, name)
			return result{}, nil
		}}
	}
	broken := scenario{name: "broken", run: func(suiteOptions) (result, error) {
		ran = append(ran, "broken")
		return result{}, errors.New("deliberate")
	}}

	// runScenarios writes the table to os.Stdout, so the output is captured rather than
	// asserted on: what this test is about is which scenarios ran and what was returned.
	out := captureStdout(t, func() {
		err := runScenarios(suiteOptions{model: "m", maxTok: 1},
			[]scenario{ok("first"), broken, ok("last")})
		if err == nil {
			t.Error("runScenarios reported success despite a failed scenario")
		} else if !strings.Contains(err.Error(), "broken") {
			t.Errorf("error %q does not name the failed scenario", err)
		}
	})

	if want := []string{"first", "broken", "last"}; fmt.Sprint(ran) != fmt.Sprint(want) {
		t.Errorf("scenarios that ran = %v, want %v: a failure stopped later scenarios", ran, want)
	}
	// Both the failure and the scenario after it have to reach the table.
	for _, want := range []string{"failed: deliberate", "last"} {
		if !strings.Contains(out, want) {
			t.Errorf("the table does not contain %q:\n%s", want, out)
		}
	}
}

// TestRepeatScenarioKeepsTheMedian covers the aggregation a --repeat run relies on. The scenario
// here returns a different elapsed time on each call, so the median is a value that could only
// have come from the sorted middle -- not the first sample, not the last, and not the mean.
func TestRepeatScenarioKeepsTheMedian(t *testing.T) {
	times := []time.Duration{500 * time.Millisecond, 100 * time.Millisecond, 900 * time.Millisecond}
	var calls int
	sc := scenario{
		name: "synthetic",
		note: "three samples",
		run: func(suiteOptions) (result, error) {
			d := times[calls]
			calls++
			return result{elapsed: d}, nil
		},
	}

	first, err := sc.run(suiteOptions{})
	if err != nil {
		t.Fatalf("first run: %v", err)
	}
	got := repeatScenario(sc, suiteOptions{}, 3, first)

	if want := 500 * time.Millisecond; got.elapsed != want {
		t.Errorf("elapsed = %v, want %v (the middle of 100/500/900)", got.elapsed, want)
	}
	if calls != 3 {
		t.Errorf("scenario ran %d times, want 3 (the first sample counts as one)", calls)
	}
	// The spread is stated as a range so a reader can see how far the samples went, not just
	// that they varied. 900/100 is the widest the three could be.
	for _, want := range []string{"median of 3 runs", "800%", "0.10s", "0.90s"} {
		if !strings.Contains(got.spread, want) {
			t.Errorf("spread %q does not mention %q", got.spread, want)
		}
	}
	// Which column the median covers, because the clause reads as if it covered the row. Only
	// elapsed is aggregated: the scenario below returns a different first-token latency per call,
	// and the surviving value is the first run's rather than any of the others'.
	//
	// Worth pinning rather than leaving to the wording, because FIRST is the noisier column by a
	// wide margin -- measured on qwen2 0.5B over three suite runs, ELAPSED held within 5% while
	// FIRST ranged 127 to 173 ms. A clause promising a median over a row whose least stable
	// column was never aggregated is the kind of claim a table invites a reader to trust.
	if !strings.Contains(got.spread, "for ELAPSED") {
		t.Errorf("spread %q does not say the median covers ELAPSED alone; the row's FIRST and "+
			"TOKENS come from the first run", got.spread)
	}
	if !strings.Contains(got.spread, "FIRST and TOKENS from the first run") {
		t.Errorf("spread %q does not say which columns are unaggregated", got.spread)
	}
}

// TestRepeatScenarioAggregatesOnlyElapsed is the behavioural half of the clause above.
//
// The wording could be right while the code aggregated everything, or the reverse. This drives a
// scenario whose firstToken and tokens differ on every call and asserts that the surviving result
// carries run 1's values while elapsed is the sorted middle.
func TestRepeatScenarioAggregatesOnlyElapsed(t *testing.T) {
	calls := 0
	sc := scenario{
		run: func(suiteOptions) (result, error) {
			calls++
			// 3s, 1s, 2s: the median is the third call's elapsed, deliberately not the first's.
			// Tokens and firstToken rise with the call number so any of them surviving from run 1
			// is visible.
			elapsed := []time.Duration{3 * time.Second, time.Second, 2 * time.Second}[calls-1]
			return result{
				elapsed:    elapsed,
				tokens:     10 * calls,
				firstToken: time.Duration(calls) * 100 * time.Millisecond,
			}, nil
		},
	}
	first, err := sc.run(suiteOptions{})
	if err != nil {
		t.Fatalf("first run: %v", err)
	}
	got := repeatScenario(sc, suiteOptions{}, 3, first)

	if want := 2 * time.Second; got.elapsed != want {
		t.Errorf("elapsed = %v, want %v: the median is the middle of 3s/1s/2s", got.elapsed, want)
	}
	if got.tokens != 10 {
		t.Errorf("tokens = %d, want 10 from the first run; this test exists to pin that the "+
			"median does not cover it", got.tokens)
	}
	if got.firstToken != 100*time.Millisecond {
		t.Errorf("firstToken = %v, want the first run's 100ms; if this starts failing because the "+
			"code began aggregating the column, the spread clause has to change with it",
			got.firstToken)
	}
}

// TestRepeatScenarioKeepsTheFirstSampleWhenALaterRunFails checks the failure path. Averaging over
// a shortfall would report a row as if it had more samples than it does, so the first result is
// returned unchanged and the row's number stays one the reader can trace.
func TestRepeatScenarioKeepsTheFirstSampleWhenALaterRunFails(t *testing.T) {
	var calls int
	sc := scenario{
		run: func(suiteOptions) (result, error) {
			calls++
			if calls > 1 {
				return result{}, errors.New("second run failed")
			}
			return result{elapsed: 2 * time.Second, tokens: 7}, nil
		},
	}
	first, _ := sc.run(suiteOptions{})
	got := repeatScenario(sc, suiteOptions{}, 3, first)
	if got.elapsed != 2*time.Second || got.tokens != 7 {
		t.Errorf("result = %+v, want the first sample unchanged", got)
	}
	if got.spread != "" {
		t.Errorf("spread = %q, want empty: the median of one sample is not a median", got.spread)
	}
}

// TestRunSequentialRejectsAnEmptyPrompt covers the loop that widens the prefix rows' prompt.
//
// It appends o.prompt to itself until the copy spans two blocks, which never terminates when
// o.prompt is empty -- measured: runSequential with an empty prompt ran for the full five-second
// timeout without returning. The CLI cannot reach it today, because Encode prepends BOS whenever
// the model defines one, so a prompt of "" arrives as a single token; a model without a BOS would
// encode "" to nothing. The guard turns that into an error rather than a hang.
func TestRunSequentialRejectsAnEmptyPrompt(t *testing.T) {
	o := testSuiteOptions(t)
	o.prompt = nil

	done := make(chan error, 1)
	go func() {
		_, err := runSequential(o, 1, engine.Options{MaxActive: 1, BlockSize: 16, Blocks: 4096})
		done <- err
	}()
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("an empty prompt was accepted; the widen loop would not terminate")
		}
		// The message has to say what is empty, not just that something was.
		if !strings.Contains(err.Error(), "no tokens") {
			t.Errorf("error = %q, want it to name the empty prompt", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("runSequential did not return; the widen loop is spinning")
	}
}

// TestRepeatScenarioTakesTheUpperMiddleForEvenCounts pins which of the two middles four samples
// give.
//
// The three-sample test above cannot see the choice: with 100/500/900 there is one middle, and any
// implementation that sorts and indexes lands on it. Four samples have two, and the code takes the
// upper one -- 300 out of 100/200/300/400, not the 250 a midpoint would give. Either is defensible;
// what matters is that it is fixed, because two runs of the same scenario are compared against
// each other and a summary that changed with the sample count would make that comparison depend on
// `--repeat` rather than on the machine.
func TestRepeatScenarioTakesTheUpperMiddleForEvenCounts(t *testing.T) {
	times := []time.Duration{
		100 * time.Millisecond, 200 * time.Millisecond,
		300 * time.Millisecond, 400 * time.Millisecond,
	}
	var calls int
	sc := scenario{
		name: "synthetic even count",
		run: func(suiteOptions) (result, error) {
			d := times[calls]
			calls++
			return result{elapsed: d}, nil
		},
	}
	first, err := sc.run(suiteOptions{})
	if err != nil {
		t.Fatalf("first run: %v", err)
	}
	got := repeatScenario(sc, suiteOptions{}, 4, first)
	if want := 300 * time.Millisecond; got.elapsed != want {
		t.Errorf("elapsed = %v, want %v (the upper middle of 100/200/300/400, not the 250 midpoint)",
			got.elapsed, want)
	}
	if calls != 4 {
		t.Errorf("scenario ran %d times, want 4", calls)
	}
	if !strings.Contains(got.spread, "median of 4 runs") {
		t.Errorf("spread %q does not say how many runs it summarised", got.spread)
	}
}

// TestRepeatScenarioToleratesAHugeRepeatCountWhenALaterRunFails pins the aggregation's
// allocation against the --repeat flag's whole int range.
//
// --repeat is a count with no documented upper bound, so validateBenchFlags accepts
// math.MaxInt. repeatScenario preallocated its elapsed slice with capacity n, and with
// --suite --repeat 9223372036854775807 make panicked with "makeslice: cap out of range" before
// the second sample could run. A later scenario failure is already reported by returning the
// first result; that path must be reachable rather than panic.
func TestRepeatScenarioToleratesAHugeRepeatCountWhenALaterRunFails(t *testing.T) {
	first := result{elapsed: 5 * time.Second}
	var calls int
	sc := scenario{
		name: "synthetic",
		run: func(suiteOptions) (result, error) {
			calls++
			return result{}, fmt.Errorf("sample %d failed", calls)
		},
	}
	got := repeatScenario(sc, suiteOptions{}, math.MaxInt, first)
	if got != first {
		t.Errorf("result = %+v, want the first sample unchanged after the later failure", got)
	}
	if calls != 1 {
		t.Errorf("scenario ran %d times after the first sample, want 1 (the second run fails)", calls)
	}
}

// TestSuiteRowsReportTheirRealBudget covers the two notes that describe how a row was run.
// TestSuiteRowsReportTheirRealBudget covers the two notes that describe how a row was run.
//
// The policy rows raise the long request's budget to a floor so there is a queue to order, and
// the NOTE says when that happened -- otherwise the table contradicts its own header. The
// condition is `long < 60`, and `<=` makes a caller who asked for exactly 60 read "raised from
// --max-tokens 60": a change that did not happen, reported as one.
//
// The median clause has the same shape one level up: `repeatScenario` runs only when `n > 1`,
// because one sample has no spread to report. Relaxed to `>= 1` every row of a default run grows
// a "median of 1 runs, spread 0%" clause. Both flips left the package green on 2026-12-10.
//
// Both are asserted on one suite run at exactly the floor, which is the only budget where the two
// "did it change" answers differ.
func TestSuiteRowsReportTheirRealBudget(t *testing.T) {
	path := suiteModel(t)
	out := captureStdout(t, func() {
		if err := cmdBench([]string{"--model", path, "--suite", "--max-tokens", "60",
			"--workers", "2"}); err != nil {
			t.Fatalf("cmdBench: %v", err)
		}
	})

	// The rows ran, so the assertions below are about something.
	for _, want := range []string{"policy shortest", "policy fifo"} {
		if !strings.Contains(out, want) {
			t.Fatalf("the table has no %q row:\n%s", want, out)
		}
	}
	// A budget of exactly the floor was not raised, so no row may say it was.
	if strings.Contains(out, "raised from") {
		t.Errorf("a budget of 60 -- the floor itself -- was reported as raised:\n%s", out)
	}
	// One sample per row, so no median clause.
	if strings.Contains(out, "median of") {
		t.Errorf("a default run reported a median over its single sample:\n%s", out)
	}

	// The other side: a budget below the floor does get raised, and the note has to say so or the
	// row's 63 tokens contradict the header's 1.
	raised := captureStdout(t, func() {
		if err := cmdBench([]string{"--model", path, "--suite", "--max-tokens", "1",
			"--workers", "2"}); err != nil {
			t.Fatalf("cmdBench: %v", err)
		}
	})
	if !strings.Contains(raised, "raised from --max-tokens 1") {
		t.Errorf("a raised policy row did not say so:\n%s", raised)
	}
}

// TestRunRequestsReportsAPagedPoolAndCountsNoEarlyStops covers two fields of a suite row that
// describe how the run went.
//
// A row on the paged cache names the pool in its NOTE, so a reader can tell which shapes were
// compared; the guard is `if pool := eng.Pool(); pool != nil`, and inverting it leaves every
// paged row with an empty note. A row whose requests all reached their budget has no early stops:
// the counter is `mine < o.maxTok`, and relaxed to `<=` every complete request counts, so a
// clean run reports "2 request(s) stopped early on EOS" -- a claim about the model that the run
// contradicts. Neither flip failed before: the reuse tests assert prefixReused and the early-stop
// test only drives the case where requests *do* stop early.
func TestRunRequestsReportsAPagedPoolAndCountsNoEarlyStops(t *testing.T) {
	path := gguftest.Model{NoEOS: true, ContextLen: 256}.Write(t, t.TempDir())
	tok, cfg, err := benchLoad(path)
	if err != nil {
		t.Fatalf("benchLoad: %v", err)
	}
	o := suiteOptions{
		model:   path,
		prompt:  tok.Encode("hi", cfg.BOSID >= 0),
		maxTok:  4,
		workers: 2,
	}
	res, err := runRequests(o, 2, 1, engine.Options{
		Workers: 2, BlockSize: 16, Blocks: 4096, MaxActive: 1,
	})
	if err != nil {
		t.Fatalf("runRequests: %v", err)
	}

	// Every request reached its four-token budget, so nothing stopped early.
	if res.tokens != 2*o.maxTok {
		t.Fatalf("tokens = %d, want %d: the fixture was supposed to run to the budget",
			res.tokens, 2*o.maxTok)
	}
	if res.earlyStops != 0 {
		t.Errorf("earlyStops = %d on a run that reached its budget; every request would be "+
			"reported as having stopped on end-of-sequence", res.earlyStops)
	}
	// The row names the pool it ran on. Both shapes of row need this: runSequential builds its
	// result separately from runRequests, and each has its own pool guard.
	if !strings.Contains(res.extra, "paged 4096x16") {
		t.Errorf("extra = %q, want it to name the pool the row ran on", res.extra)
	}
	seq, err := runSequential(o, 2, engine.Options{
		Workers: 2, BlockSize: 16, Blocks: 4096, MaxActive: 1, PrefixCache: true,
	})
	if err != nil {
		t.Fatalf("runSequential: %v", err)
	}
	if !strings.Contains(seq.extra, "paged 4096x16") {
		t.Errorf("runSequential extra = %q, want the pool shape too", seq.extra)
	}
}
