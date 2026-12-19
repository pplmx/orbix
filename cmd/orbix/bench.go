package main

import (
	"flag"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/pplmx/orbix/internal/engine"
	"github.com/pplmx/orbix/internal/llama"
)

// cmdBench implements "orbix bench": measure generation throughput.
//
// The number that matters for a serving engine is tokens per second under
// concurrency, not single-stream latency. Reporting both is what shows whether
// interleaving requests buys anything on a given machine.
//
// With --suite, it runs a fixed set of scenarios instead and prints them as one
// table. A single number answers one question about one machine; the suite is what
// shows which of the engine's mechanisms actually pay for themselves, and it is the
// baseline any later optimisation has to beat.
func cmdBench(args []string) error {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	model := modelFlag(fs)
	maxTokens := maxTokensFlag(fs, 32)
	concurrency := fs.Int("concurrency", 1, "requests in flight at once")
	cache := registerCacheFlags(fs, true)
	prefixCache := fs.Bool("prefix-cache", false, "reuse KV blocks across requests that share a prompt prefix")
	quantizedWeights := fs.Bool("quantized-weights", false,
		"keep Q4_0/Q8_0 matrices encoded instead of widening them at load; compare both "+
			"paths before choosing, because only some tensor formats are kept and load is slower")
	gpuDevice := gpuDeviceFlag(fs)
	gpuFast := gpuFastFlag(fs)
	gpuFull := gpuFullFlag(fs)
	gpuDevicesSpec := gpuDevicesFlag(fs)
	parallel := parallelFlag(fs)
	policy := fs.String("policy", "fifo", "admission policy when more requests are ready than --concurrency: fifo, shortest, or fair")
	requests := fs.Int("requests", 0, "total requests; 0 means one per concurrency slot")
	prompt := fs.String("prompt", "Once upon a time", "prompt for each request")
	suite := fs.Bool("suite", false, "run the fixed scenario suite instead of one measurement")
	repeat := fs.Int("repeat", 1, "with --suite, run each scenario this many times and report the "+
		"median and the spread; one sample cannot tell a real difference from run-to-run noise")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := resolveModel(fs, model); err != nil {
		return err
	}
	if err := validateBenchFlags(benchFlags{
		concurrency: *concurrency,
		maxTokens:   *maxTokens,
		requests:    *requests,
		suite:       *suite,
		repeat:      *repeat,
		prefixCache: *prefixCache,
		cache:       cache,
		gpuDevice:   *gpuDevice,
		gpuFast:     *gpuFast,
		gpuFull:     *gpuFull,
		gpuDevices:  *gpuDevicesSpec,
		parallel:    *parallel,
		visit:       fs.Visit,
	}); err != nil {
		return err
	}
	total := *requests
	if total <= 0 {
		total = *concurrency
	}

	// The suite builds its own engines per scenario and encodes its own prompt, so it
	// branches before the single-measurement path constructs one it would not use.
	if *suite {
		tok, cfg, err := benchLoad(*model)
		if err != nil {
			return err
		}
		promptIDs := tok.Encode(*prompt, cfg.BOSID >= 0)
		if len(promptIDs) >= cfg.ContextLen {
			return fmt.Errorf("bench: prompt is %d tokens, context is %d", len(promptIDs), cfg.ContextLen)
		}
		return runSuite(suiteOptions{
			model:   *model,
			prompt:  promptIDs,
			maxTok:  *maxTokens,
			repeat:  *repeat,
			workers: *cache.workers,
		})
	}

	// Same trap as serve and chat -- a block the context cannot fill is never published to the
	// prefix index, so --prefix-cache would measure a run that reused nothing while claiming the
	// flag was on -- and the same guard, from the same place. bench used to run it under a
	// weaker condition than serve (it did not require --blocks), so one command line could be
	// refused by serve and accepted here.
	m, err := openModel("bench", *model)
	if err != nil {
		return err
	}
	plan, err := planCache("bench", m.cfg, cache, false, *prefixCache)
	if err != nil {
		return err
	}
	tok := m.tok
	schedPolicy, err := engine.ParsePriority(*policy)
	if err != nil {
		return err
	}
	eng, err := engine.New(*model, engine.Options{
		MaxActive:        *concurrency,
		Policy:           schedPolicy,
		Workers:          *cache.workers,
		BlockSize:        plan.blockSize,
		Blocks:           plan.blocks,
		PrefixCache:      *prefixCache,
		QuantizedWeights: *quantizedWeights,
		GPUDevice:        gpuDeviceOption(*gpuDevice),
		GPUFast:          *gpuFast,
		GPUFull:          *gpuFull,
		GPUDevices:       gpuDeviceList(*gpuDevicesSpec),
		Parallel:         *parallel,
	})
	if err != nil {
		return err
	}
	// The benchmark's own engines are the only owners of model-scoped device memory here, and
	// a run that reselected a device per scenario would otherwise leave contexts resident.
	defer func() { _ = eng.Close() }()
	cfg := eng.Model().Config()
	// BOS comes from the model's own ids: a model that defines none must be
	// encoded without one, which is why this happens after loading the config.
	promptTokens := tok.Encode(*prompt, cfg.BOSID >= 0)
	if len(promptTokens) >= cfg.ContextLen {
		return fmt.Errorf("bench: prompt is %d tokens, context is %d", len(promptTokens), cfg.ContextLen)
	}

	fmt.Printf("model:       %s\n", cfg)
	fmt.Printf("params:      %d\n", eng.Model().W.Params())
	fmt.Printf("prompt:      %d tokens\n", len(promptTokens))
	fmt.Printf("generating:  %d tokens x %d requests, concurrency %d, %s policy, workers %d\n",
		*maxTokens, total, *concurrency, schedPolicy, eng.Model().Runner().Workers())
	if dcp := eng.Model().DCPGPUStats(); len(dcp) > 0 {
		q, kv := eng.Model().DCPHeads()
		for i, st := range dcp {
			fmt.Printf("gpu-dcp:     rank %d device %d local q heads %d kv heads %d, %s fast weights\n",
				i, st.Device, q, kv, humanBytes(st.FastWeightBytes))
		}
		fmt.Printf("gpu-full:    decode-context-parallel attention, %d ranks (non-bit-exact)\n", len(dcp))
	} else if ep := eng.Model().EPGPUStats(); len(ep) > 0 {
		experts := eng.Model().EPExperts()
		for i, st := range ep {
			fmt.Printf("gpu-ep:      rank %d device %d experts %v, %s fast weights\n",
				i, st.Device, experts[i], humanBytes(st.FastWeightBytes))
		}
		fmt.Printf("gpu-full:    expert-parallel FFN, CPU attention/router, %d ranks (non-bit-exact)\n", len(ep))
	} else if tp := eng.Model().TPGPUStats(); len(tp) > 0 {
		widths := eng.Model().TPWidths()
		heads := eng.Model().TPHeads()
		backend := "host all-reduce"
		if eng.Model().TPNCCL() {
			backend = "NCCL"
		}
		for i, st := range tp {
			fmt.Printf("gpu-tp:      rank %d device %d q heads %d FFN width %d, %s fast weights (%s)\n",
				i, st.Device, heads[i], widths[i], humanBytes(st.FastWeightBytes), backend)
		}
		fmt.Printf("gpu-full:    whole-layer device forward, %d TP ranks (non-bit-exact)\n", len(tp))
	} else if pp := eng.Model().PPGPUStats(); len(pp) > 0 {
		ranges := eng.Model().PPRanges()
		for i, st := range pp {
			fmt.Printf("gpu-pp:      stage %d device %d layers [%d,%d), %s fast weights\n",
				i, st.Device, ranges[i][0], ranges[i][1], humanBytes(st.FastWeightBytes))
		}
		fmt.Printf("gpu-full:    whole-layer device forward, %d PP stages (non-bit-exact)\n", len(pp))
	} else if st, ok := eng.Model().GPUStats(); ok {
		fmt.Printf("gpu:         device %d, %s, %s encoded on the device "+
			"(single-row Q4_0/Q8_0 projections only)\n",
			st.Device, matrixCount(st.Matrices), humanBytes(st.WeightBytes))
		if st.FastMatrices > 0 {
			fmt.Printf("gpu fast:    %s, %s dequantized to FP32 for cuBLAS (non-bit-exact)\n",
				matrixCount(st.FastMatrices), humanBytes(st.FastWeightBytes))
		}
		if *gpuFull {
			fmt.Printf("gpu-full:    whole-layer device forward (RMSNorm/residual + KV/attention + FFN + " +
				"final norm/lm_head; up to 8 live sequences; non-bit-exact)\n")
		}
	} else if st, ok := eng.Model().GPUStats(); ok {
		fmt.Printf("gpu:         device %d, %s, %s encoded on the device "+
			"(single-row Q4_0/Q8_0 projections only)\n",
			st.Device, matrixCount(st.Matrices), humanBytes(st.WeightBytes))
		if st.FastMatrices > 0 {
			fmt.Printf("gpu fast:    %s, %s dequantized to FP32 for cuBLAS (non-bit-exact)\n",
				matrixCount(st.FastMatrices), humanBytes(st.FastWeightBytes))
		}
		if *gpuFull {
			fmt.Printf("gpu-full:    whole-layer device forward (RMSNorm/residual + KV/attention + FFN + " +
				"final norm/lm_head; up to 8 live sequences; non-bit-exact)\n")
		}
	}
	if pool := eng.Pool(); pool != nil {
		fmt.Printf("kv cache:    paged, %d blocks x %d positions = %.2f MiB shared\n",
			pool.Blocks(), pool.BlockSize(), float64(pool.Bytes())/(1<<20))
	} else {
		perSeq := kvBytesPerRequest(cfg)
		fmt.Printf("kv cache:    contiguous, %.2f MiB reserved per request\n",
			float64(perSeq)/(1<<20))
	}
	fmt.Println()

	start := time.Now()
	var generated int
	var firstToken time.Duration
	reason := map[string]int{}

	for done := 0; done < total; {
		// Submit up to the concurrency bound, then pump until something finishes.
		batch := min(*concurrency, total-done)
		chans := make([]<-chan engine.Event, batch)
		for i := range batch {
			ch, err := eng.Submit(engine.Request{
				Prompt:    promptTokens,
				MaxTokens: *maxTokens,
				Sampler:   llama.Greedy{},
			})
			if err != nil {
				return fmt.Errorf("bench: submit: %w", err)
			}
			chans[i] = ch
		}
		// Drain concurrently with pumping. The per-sequence buffer holds 64 events, and a
		// budget larger than that fills it while Pump is still running: the engine then waits
		// two seconds for a reader and retires the sequence as abandoned, so the run stops at
		// 64 tokens and reports no finish reason at all. Measured before this fix, with
		// --max-tokens 65, 100 and 200 against an idle fixture: every one generated exactly
		// 64, printed no "finish:" line, and said nothing about why.
		//
		// The suite already drains this way and its comment names the reason. This path was
		// left behind because its default budget is 32, which never reaches the buffer -- so
		// the defect only appeared for a caller who asked for more than twice the default.
		// engine.Drive owns the drain-pump-join sequence; this closure is only the counting.
		var tokMu sync.Mutex
		var tokCount int
		var seqErr error
		var reasonMu sync.Mutex
		engine.Drive(eng, chans, func(ch <-chan engine.Event) {
			var mine int
			for ev := range ch {
				tokMu.Lock()
				if firstToken == 0 {
					firstToken = time.Since(start)
				}
				tokMu.Unlock()
				if ev.Err != nil {
					tokMu.Lock()
					if seqErr == nil {
						seqErr = ev.Err
					}
					tokMu.Unlock()
					continue
				}
				if ev.HasToken {
					mine++
				}
				if ev.Done {
					reasonMu.Lock()
					reason[ev.FinishReason]++
					reasonMu.Unlock()
				}
			}
			tokMu.Lock()
			tokCount += mine
			tokMu.Unlock()
		})
		if seqErr != nil {
			return fmt.Errorf("bench: %w", seqErr)
		}
		tokMu.Lock()
		generated += tokCount
		tokMu.Unlock()
		done += batch
	}

	elapsed := time.Since(start)
	perSec := float64(generated) / elapsed.Seconds()
	// The window can cut the budget, and until this line existed the report did not say so:
	// the header promised `--max-tokens` per request and the total came back smaller, with
	// `finish: length` reading as "the budget was reached" in either case. Measured with a
	// 4091-token prompt against a 4096-position window and --max-tokens 100: the header said
	// "100 tokens x 1 requests" and the run generated 6, which a reader comparing two rows
	// would take as a throughput difference rather than as two different budgets.
	//
	// `run --stats` has said this since the cut was noticed there; this is the same fact for
	// the command whose whole purpose is measurement. Stated as a ratio of what was asked
	// for, because the interesting number is how much of the budget the window left.
	wanted := *maxTokens * total
	shortfall := 0
	if reason["length"] > 0 && generated < wanted {
		shortfall = wanted - generated
	}
	fmt.Printf("generated:   %d tokens\n", generated)
	fmt.Printf("elapsed:     %v\n", elapsed.Round(time.Millisecond))
	fmt.Printf("throughput:  %.1f tok/s\n", perSec)
	if firstToken > 0 {
		// The same figure the suite reports as FIRST: how long until the first token came
		// back, which is the prefill plus whatever the first sample costs. It is a reading
		// with its own noise (docs/cli.md records 127-173 ms across suite runs of one
		// checkpoint), but a one-off bench that moves projections to a device is exactly the
		// case where the reader needs it next to the throughput.
		fmt.Printf("first token: %v\n", firstToken.Round(time.Millisecond))
	}
	// The divisor is how many streams were actually in flight, not the --concurrency cap.
	// Those differ whenever fewer requests were asked for than the cap allows: measured with
	// `--requests 1 --concurrency 4`, one stream ran and the old line reported 53.2 tok/s by
	// dividing a single stream's 212.8 by four. The bound the submit loop honours is
	// min(concurrency, total), so that is what this divides by.
	streams := min(*concurrency, total)
	fmt.Printf("per stream:  %.1f tok/s\n", perSec/float64(streams))
	if len(reason) > 0 {
		// Sorted and spelled out rather than printed as a map: this is the line a reader uses to
		// tell a truncated run from a complete one, and "map[length:8 stop:4]" makes them parse Go
		// syntax to find out. Sorted because map iteration order is random, and two runs of the same
		// benchmark should print the same report.
		parts := make([]string, 0, len(reason))
		for _, k := range slices.Sorted(maps.Keys(reason)) {
			parts = append(parts, fmt.Sprintf("%s=%d", k, reason[k]))
		}
		fmt.Printf("finish:      %s\n", strings.Join(parts, " "))
	}
	if shortfall > 0 {
		// The position budget, not a model quirk: prompt + generated cannot exceed the window,
		// so the engine stops at the boundary and reports "length". Naming both numbers is what
		// makes the figure comparable with another run of the same shape.
		fmt.Printf("note:        the %d-position window cut the budget: %d of %d requested tokens\n",
			cfg.ContextLen, generated, wanted)
	}
	// Only when the flag was on, and only when there is something to report: a "0 reused" line
	// on a run that could not have reused anything would read as a defect rather than as a
	// measurement. The suite already prints this for its reuse pair; a one-off bench with
	// --prefix-cache was the one place an operator could turn sharing on and get no feedback
	// about whether it did anything.
	if *prefixCache {
		if reused := eng.Stats().PrefixReused; reused > 0 {
			fmt.Printf("reused:      %d prompt positions\n", reused)
		} else {
			// Concurrent requests prefill together, so none of them can attach a prefix another
			// has not written yet. Saying so is the difference between "sharing is broken" and
			// "sharing cannot apply to this shape of run" -- the reuse pair in --suite is
			// sequential for exactly this reason.
			// Reuse works at whole blocks, so the default five-token prompt has nothing to
			// share however many requests run. Measured on this model: a prompt that spans a
			// 16-position block reports reuse at both concurrency 1 and concurrency 16, so
			// concurrency is not the variable -- prompt length is.
			fmt.Printf("reused:      none (a prompt shorter than one %d-position block leaves no\n"+
				"             whole block to share, whatever the concurrency)\n", eng.Pool().BlockSize())
		}
	}
	if st, ok := eng.Model().GPUStats(); ok {
		fmt.Printf("gpu:         %d calls, %d kernels, %d rows, %v on device\n",
			st.Calls, st.Launches, st.Rows, time.Duration(st.DeviceNanos).Round(time.Millisecond))
	}
	return nil
}

// benchFlags is what cmdBench read from its flags, before validation.
type benchFlags struct {
	concurrency int
	maxTokens   int
	requests    int
	suite       bool
	repeat      int
	prefixCache bool
	cache       cacheFlags
	gpuDevice   int
	gpuFast     bool
	gpuFull     bool
	gpuDevices  string
	parallel    string
	// visit reports the flags that were set explicitly, which the suite check needs: a
	// default is indistinguishable from an explicit equal value, and the point there is to
	// tell the operator their flag did nothing.
	visit func(func(*flag.Flag))
}

// validateBenchFlags refuses every flag combination bench cannot honour.
//
// The suite check is the interesting one. The suite fixes its own concurrency, request count,
// admission policy and cache shape -- those are the variables its rows compare -- so accepting a
// flag and ignoring it would remove the comparison the table exists to make. Passing
// `--suite --policy bogus` used to run the whole table and exit 0 with the invalid value never
// read, and `--suite --concurrency 32` printed a table of eight scenarios measured at other
// concurrencies with nothing to say so.
func validateBenchFlags(v benchFlags) error {
	if v.gpuDevice < -1 {
		return fmt.Errorf("bench: --gpu-device must be -1 (CPU) or a non-negative device index, got %d", v.gpuDevice)
	}
	devices, err := parseGPUDevices(v.gpuDevices)
	if err != nil {
		return fmt.Errorf("bench: %w", err)
	}
	if v.parallel != "" && v.parallel != "pp" && v.parallel != "tp" && v.parallel != "ep" && v.parallel != "dcp" {
		return fmt.Errorf("bench: --parallel %q is not supported; use pp, tp, ep or dcp", v.parallel)
	}
	if len(devices) > 0 {
		if v.parallel != "pp" && v.parallel != "tp" && v.parallel != "ep" && v.parallel != "dcp" {
			return fmt.Errorf("bench: --gpu-devices requires --parallel pp, tp, ep or dcp")
		}
		if v.parallel == "ep" {
			if !v.gpuFast {
				return fmt.Errorf("bench: --parallel ep requires --gpu-fast")
			}
			if v.gpuFull {
				return fmt.Errorf("bench: --parallel ep does not support --gpu-full")
			}
		} else if !v.gpuFast || !v.gpuFull {
			return fmt.Errorf("bench: --gpu-devices requires --gpu-fast and --gpu-full")
		}
		if v.gpuDevice >= 0 {
			return fmt.Errorf("bench: --gpu-devices is exclusive with --gpu-device")
		}
	} else if v.parallel != "" {
		return fmt.Errorf("bench: --parallel requires --gpu-devices")
	}
	if v.gpuFull && !v.gpuFast {
		return fmt.Errorf("bench: --gpu-full requires --gpu-fast (the whole-layer device path needs the fast backend)")
	}
	if len(devices) == 0 {
		if v.gpuFull && v.gpuDevice < 0 {
			return fmt.Errorf("bench: --gpu-full requires --gpu-device (device KV/attention runs on a CUDA device)")
		}
		if v.gpuFast && v.gpuDevice < 0 {
			return fmt.Errorf("bench: --gpu-fast requires --gpu-device (the fast path runs on a CUDA device)")
		}
	}
	if v.concurrency < 1 {
		return fmt.Errorf("bench: --concurrency must be at least 1")
	}
	if v.maxTokens < 1 {
		// The reason differs from serve's and chat's, which is why the sentence is not shared:
		// here the value is the measurement's workload. A zero would not fail -- throughput is
		// generated/elapsed, so the figure would be 0.0 tok/s rather than a division by zero --
		// and that is the problem. A benchmark reporting 0.0 looks like a measurement that found
		// a slow server, not like one that was asked to measure nothing.
		return fmt.Errorf("bench: --max-tokens must be at least 1; it is the workload each " +
			"request generates, and a run of zero-token requests reports 0.0 tok/s rather than " +
			"an error")
	}
	// Zero has a documented meaning here -- one request per concurrency slot -- and the code
	// reaches it with "total <= 0", so a negative value was silently the same as zero. The
	// difference matters in a benchmark: the number of requests is the sample size, and a
	// mistyped one is not a smaller measurement but a different one.
	if v.requests < 0 {
		return fmt.Errorf("bench: --requests must not be negative (0 means one per " +
			"concurrency slot)")
	}
	// The suite fixes its own concurrency, request count, admission policy, and cache shape:
	// those are the variables the rows compare, so letting a flag override them would remove
	// the comparison the table exists to make. Which is exactly why the flags cannot be
	// accepted and left unread. Passing `--suite --policy bogus` used to run the whole table
	// and exit 0 with the invalid value never looked at, and `--suite --concurrency 32` printed
	// a table of eight scenarios measured at other concurrencies with nothing to say so.
	//
	// Checked by walking what was actually set rather than by comparing against defaults: a
	// default is indistinguishable from an explicit equal value, and the point is to tell the
	// operator their flag did nothing.
	if v.suite {
		var ignored []string
		usedBySuite := benchSuiteFlagSet()
		v.visit(func(f *flag.Flag) {
			if !usedBySuite[f.Name] {
				ignored = append(ignored, "--"+f.Name)
			}
		})
		if len(ignored) > 0 {
			return fmt.Errorf("bench: --suite measures a fixed set of scenarios and does not use %s;"+
				" drop the flag, or run without --suite to measure one configuration",
				strings.Join(ignored, ", "))
		}
	}
	if err := v.cache.validate("bench", false); err != nil {
		return err
	}
	// Two settings only take effect with a pool, and both used to be accepted and then ignored:
	// the run stayed on the contiguous cache while the report still described what the operator
	// asked for. --prefix-cache was worse than ignored -- the reuse note at the end of the run
	// dereferenced the pool that --blocks would have created, so the run measured everything and
	// then panicked on its last print instead of reporting.
	//
	// Checked before the model is opened, so a mistyped run costs nothing. The suite is exempt
	// because it configures its own cache for each scenario and uses neither flag.
	if v.prefixCache && (*v.cache.blocks) == 0 {
		return fmt.Errorf("bench: --prefix-cache needs a paged cache; add --blocks (and " +
			"optionally --block-size), or drop --prefix-cache")
	}

	// --repeat decides how many samples a row's median comes from, and only the suite has rows.
	// Without --suite it was accepted and then never read, so `--repeat 3` looked like a request
	// for three samples of one configuration and measured one. The suite path did refuse a value
	// below 1, which made the flag's two halves disagree: `--repeat 0` failed with `--suite` and
	// exited 0 without it. Both halves are checked here now, by walking what was set rather than
	// comparing against the default, for the reason the suite check already gives.
	//
	// --repeat 0 without --suite used to be accepted because the check lived inside the suite
	// branch; measured 2026-12-10, `bench --repeat 0` exited 0 with a normal report.
	repeatSet := false
	v.visit(func(f *flag.Flag) {
		if f.Name == "repeat" {
			repeatSet = true
		}
	})
	if !v.suite && repeatSet {
		return fmt.Errorf("bench: --repeat only applies to --suite, which uses it to decide how " +
			"many samples each row's median comes from; drop the flag, or add --suite")
	}
	if v.repeat < 1 {
		return fmt.Errorf("bench: --repeat must be at least 1, got %d", v.repeat)
	}

	return nil
}

// benchSuiteFlagSet is the set of flags --suite honours, and the single definition the test and
// the documentation are checked against.
//
// It is a function rather than a literal inside the check because three places name this set --
// here, the test, and docs/cli.md -- and they drifted: --repeat was added to the flag and to
// neither of the other two, so the documentation told a reader it would be refused. A fresh map
// per call keeps a caller from mutating the one the check sees.
func benchSuiteFlagSet() map[string]bool {
	return map[string]bool{
		"model": true, "max-tokens": true, "prompt": true, "workers": true, "suite": true,
		// --repeat is the one flag the suite does read: it decides how many samples each
		// row's median comes from.
		"repeat": true,
	}
}
