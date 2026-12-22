# Performance expectations

Orbix is a learning project, and these are the shapes to expect:

- **CPU inference by default.** `serve --gpu-device N` and `bench --gpu-device N` opt a
  single-stream decode into a CUDA row-dot path. The section near the end of this page measures
  it: about 15% faster for the one matrix it selects on Qwen2.5-0.5B Q4_0, and slower for
  broader uploads. For production GPU throughput, use vLLM, SGLang, or TensorRT-LLM.

**Figures marked "measured" in this document are snapshots, not thresholds.** They came from one
machine at one time and move with the checkpoint, the host's load and the allocator. What does not
move -- a status code, a header, a bound, an arithmetic relation -- is stated as such and has a
test; the snapshots do not, and deliberately so: a guard that reddened when a latency changed
would redden on unrelated commits and then be skipped out of habit. To reproduce one, run the
command the paragraph names, with the flags and checkpoint it names; where a paragraph gives a
figure without a command, treat it as the shape to expect rather than a target.

**The first run of a command reads lower than the rest.** Any figure that took repeated runs
quotes a median for this reason, but a reader reproducing one may take only the first. On
stories15M-q4_0 the first `orbix bench --concurrency 1 --max-tokens 32 --requests 16` of a session
took 3.65 s against 2.05 s and 1.99 s for the next two, roughly 1.8x slower; a separate session
measured 54.4 tok/s first and 249.6 on the rerun, a break of 4.5x.

The size of the gap is not reproducible -- it moves with the host like every other figure here --
so what to keep is the direction: discard the first sample of a session, or run the command twice
and read the second.

- **Prefill throughput improves with prompt length, within the window.** Attention is O(n^2) but
  parallelises over positions, while the projections are O(n) over columns that do not grow, so
  the growing term is the one that gains workers.

  Measured on gemma-3-270m-it-Q8_0 with `go test -run '^$' -bench BenchmarkPrefillByLength
  -benchtime=3s -count=3 ./internal/llama/` and `MODEL` set, three runs at each length:

  | prompt tokens | ms/token, three runs      |
  | ------------- | ------------------------- |
  | 32            | 5.61, 5.47, 5.21          |
  | 64            | 4.40, 4.36, 4.41          |
  | 128           | 4.24, 3.96, 3.91          |
  | 256           | 3.51, 3.55, 3.56          |
  | 512           | 3.34, 3.31, 3.28          |

  Monotone in all three runs. The spread within one length is 0.05 to 0.40 ms and the sweep spans
  2.1 ms end to end (5.43 to 3.31, the means of three runs), so the direction is larger than the
  noise -- which is the condition for stating a trend at all.

  Re-measured 2026-11-29 on the same host at load average 0.66, `-count=5`:

  | prompt tokens | ms/token, five runs           | spread |
  | ------------- | ----------------------------- | ------ |
  | 32            | 5.09, 5.21, 5.42, 5.47, 6.00  | 0.91   |
  | 64            | 4.33, 4.34, 4.36, 4.37, 4.42  | 0.09   |
  | 128           | 3.87, 3.89, 3.89, 3.89, 3.90  | 0.03   |
  | 256           | 3.51, 3.52, 3.54, 3.56, 3.57  | 0.06   |
  | 512           | 3.24, 3.24, 3.26, 3.29, 3.30  | 0.06   |

  These hold under load, which is worth knowing because the long-prompt sweep below does not.
  Re-run 2026-12-03 at load average 18.98, `-count=1`: 5.68, 4.37, 3.98, 3.83, 3.31 ms/token at
  32/64/128/256/512, which is within 8.2% of the five-run median at every length and inside its
  range at two of the five -- 32 and 64 -- at thirty times the load. That is the reading to take
  rather than "every one lands inside": the high-load run is 0.2% to 8.2% above the medians with
  one sign, not scattered across them. The difference from the sweep below is what dominates each
  figure: here a fixed per-call cost (the last-token projection, measured at 10.6 ms in situ)
  spreads over the tokens, so the host has little to say; there the growing term is the work
  itself.

  32 is the only row that moves, and its spread is ten to thirty times the others'. That is not
  noise around a steady value. Measured directly rather than inferred -- the same loop over
  prompts of 1, 2, 4, 8, 16 and 32 tokens gives 31.1, 33.8, 47.0, 67.1, 100.7 and 160.8 ms.
  Least squares over all six is `29.3 ms + 4.20 ms/token`, with residuals of -2.41, -3.91, +0.89,
  +4.18, +4.18 and -2.93 ms in order of n. They are not random and they are not a parabola:
  the middle four are monotone up then flat, and the last turns down. Adding an `n^2` term does
  fit better -- the worst residual halves, 4.18 ms to 1.99 ms -- but it comes in at -0.034 with a
  t of -4.6 on three degrees of freedom, the opposite sign to the one attention would give. Over
  this range the cost is linear in n to within 4.2 ms, which is the useful part: attention's
  quadratic term is not what separates these rows, and the curvature that is measurable there
  bends the other way.
  At n=32 the whole constant is 0.92 ms/token of the 5.03 measured (29.3/32), so both the level
  and its spread are a per-call cost divided by 32 instead of by 512.

  Much of that 29.3 ms is the last-token projection. `finishBatch` runs one
  `MatVec(logits, outputWeight, hidden, VocabSize, Hidden)` per call regardless of n -- 168M
  multiply-adds at vocab 262144 / hidden 640 -- and two measurements bracket its share:

    - Calling that MatVec alone gives 12.3, 12.8 and 13.3 ms.
    - Removing the call from `finishBatch` and re-running the prefill loop drops n=1 from 31.1
      to 20.5 ms, so **in situ it is 10.6 ms**, not 12.8. The isolated benchmark starts with a
      cold output weight; in the loop the preceding layers have already streamed it.

  10.6 ms of a 29.3 ms constant is 36%. Divided by 32 that part alone is 0.33 ms/token, against
  the 0.92 above for the constant as a whole.
  The same ablation at n=32 came out too noisy to use (148.9-166.4 ms across three runs against
  a 160.8 baseline, 12% spread), so only the n=1 figure is quoted.

  A projection that costs the same whatever n is also why this table flattens: 10.6 ms outweighs
  the entire layer stack at n=1 (4.2 ms) and is 6.6% of the 160.8 ms at n=32.

  The constant is not `cache.Reset`: benchmarking only the reset gives 0.3 ns/op at both n=32 and
  n=512, about 1e-8 of the effect. The remaining 18.7 ms (29.3 minus the projection) is spread
  over 18 layers, about 1.0 ms each, and is not attributed further here.

  That series ran at load average 9.12, the five-run table at 0.66, and n=32 landed at 5.03 and
  5.09 ms/token -- 1.2% apart. `Prefill` does fan out (`m.run.Parallel(n, ...)` splits the
  positions across min(workers, n) goroutines), so that agreement is not explained by the
  benchmark avoiding concurrency. It matters because it separates two explanations for the
  spread: load would move every row (it did not -- 512 stayed at 3.24), and the 32-token row is
  the one that moves in both runs. **`BenchmarkPrefillByLength` was written for this paragraph**: nothing in the
  repository varied the prompt length before, because `benchPrompt` fixes 64 tokens, so the claim
  had no command behind it.

  The figures this replaces came from Llama 3.2 1B Q2_K: 52 ms per token at 155 tokens, 40 ms at
  614. Same direction, larger model, and no command recorded. The ratio between them is 1.30x
  over a 4.0x length change; the sweep above is 1.64x over a 16x length change (5.43 to 3.31,
  the means of three runs). A smaller gain over a larger stretch is not a contradiction -- the
  per-token cost flattens as the prompt grows, so a sweep that starts at 155 gains less than one
  that starts at 32 -- but it is the kind of comparison that has to be made between two measured
  runs, not between one run and a recollection.

  **Past 512 tokens the quadratic term starts to win**, which is why the sweep above stops where
  it does and says nothing about a long prompt. Measured through the server on Qwen2.5-0.5B
  (32768-position window), one request at a time, `max_tokens: 1`, by posting a prompt of N words
  repeated and reading `usage.prompt_tokens` back:

  | prompt tokens | total        | ms/token |
  | ------------- | ------------ | -------- |
  | 1002          | 16.7 s       | 16.6     |
  | 2002          | 20.6 s       | 10.3     |
  | 4002          | 47.4 s       | 11.8     |
  | 8002          | 104.4 s      | 13.0     |

  ms/token falls to 10.3 and then climbs, so there is a minimum and the attention term is what
  puts it there. Least squares over these four points and the total milliseconds fits
  `11.0 ms/token + 2.57e-4 ms/token^2` with residuals of +5.4, -2.4, -0.6 and +0.2 s; the
  quadratic coefficient is 2.57e-4 rather than the -0.034 the 1..32 range gave, because at these
  lengths the term is large enough to see. At 8002 tokens it accounts for about 16 s of the
  104 s, which is the difference between the 13.0 measured and the 11.0 linear part.

  Two things follow for anyone sizing a long prompt. The floor is about 11 ms/token on this
  model regardless of length, so the total is roughly linear until the quadratic part takes over,
  and the take-over is gradual: 8000 tokens already costs 104 s to prefill. Nothing here is a
  bound the code enforces -- the window allows 32768 -- so a caller who sends the largest
  prompt the window accepts waits minutes, not seconds. That is the shape to expect from
  reference kernels on one CPU implementation, and the reason the constant and the quadratic
  term are quoted separately is so the two can be reasoned about apart.

  These four points came from one run each, on a host at load average 2.3; they are a shape, not
  a threshold. Re-run them with the same method -- a repeated word, `max_tokens: 1`, reading
  `usage.prompt_tokens` rather than assuming one token per word -- before quoting a figure.

  **Re-run once to check which part is the shape and which is the machine.** Same method, same
  checkpoint, load average 9.45 instead of 2.3:

  | prompt tokens | round one              | re-run        |     |
  | ------------- | ---------------------- | ------------- | --- |
  | 1002          | 16.7 s (16.6 ms/token) | 9.1 s (9.04)  |     |
  | 2002          | 20.6 s (10.3)          | 16.9 s (8.46) |     |
  | 4002          | 47.4 s (11.8)          | 33.5 s (8.37) |     |
  | 8002          | 104.4 s (13.0)         | 71.2 s (8.90) |     |

  The multipliers do not survive -- every figure moved, and the fitted constant went from 10.96
  to 8.13 ms/token -- but the **shape does**: ms/token falls to a minimum and climbs back,
  bottoming at 2002-4002 tokens both times, and the fitted quadratic coefficient is positive in
  both runs (2.57e-4 against 9.41e-5). Both are consistent with the same reading, attention
  overtaking the linear part somewhere above 2000 tokens; the coefficient itself is a property
  of the machine and the moment, not of the model.

  That is the line worth drawing. The direction -- the minimum exists, the take-over is gradual,
  the window does not bound the cost -- is reproducible and is what a caller should reason from.
  The seconds are not, and quoting them without the load average would make them look like
  measurements of the code.

- **Treat the numbers here as indicative, not as a benchmark.** They came from a shared machine
  whose load drifted more than the effects measured. `orbix bench` prints its own conditions.

- **Reference kernels are not optimized per instruction.** No SIMD and no assembly, because a
  kernel that cannot be read in the repository's own language defeats the point. The speed
  comes from parallelism over independent outputs instead, which took decoding on stories15M
  from 65 to 235 tok/s on a 128-core EPYC.

  How much of that a given `--workers` value buys, measured on gemma-3-270m-it-Q8_0 with a
  10-token prompt and 20 decode steps each, one process:

  | `--workers` | ms/token | speed-up |
  | ----------- | -------- | -------- |
  | 1           | 315.83   | 1.00x    |
  | 2           | 141.33   | 2.23x    |
  | 4           | 70.16    | 4.50x    |
  | 8           | 42.31    | 7.46x    |
  | 16          | 30.64    | 10.31x   |
  | 32          | 34.32    | 9.20x    |
  | 64          | 32.27    | 9.79x    |
  | 128         | 25.67    | 12.30x   |

  The curve is not monotone: 32 workers measured slower than 16, and 64 only just beat 16. The
  end of the table is the figure for a machine like this one, 12.3x on 128 cores.

  Why 32 sat above 16 in that run is not established, and a later one did not reproduce the
  ordering at all: re-running the same checkpoint on 2026-11-29 (`orbix bench --concurrency 1
  --max-tokens 20 --workers 16|32`, prompt left at the bench default of 5 tokens rather than the
  10 above, so the conditions are close but not identical) gave 30.0/28.5/28.1 tok/s at 16
  against 32.1/32.0/33.5 at 32 -- 32 ahead in all three pairs, the opposite way round. Two runs
  disagreeing on the direction is evidence that this part of the curve is host noise rather than
  a property of the split rule, which is worth knowing before anyone tunes anything against it.

  The 2026-11-29 re-run reproduces. Same command and conditions again on 2026-12-03 at load
  average 3.81: 28.1/28.4/28.8 tok/s at 16 against 29.6/30.1/31.6 at 32. 32 leads in all three
  pairs, as it did then, and the overall level sits 4.1% below that run's -- the pairwise
  changes are -6.3%, -0.4% and +2.5% on the sixteen-worker row against -7.8%, -5.9% and -5.7%
  on the thirty-two-worker one, so the shortfall is on both rows and one of the six is the wrong
  sign. So there are now two re-runs agreeing with each other and both reversed from the
  original table -- which makes "host noise" the supported reading rather than a guess, and
  still leaves the original ordering unexplained.

  What did not reproduce is the absolute level of the low-worker rows. Measured again at 1, 4,
  8 and 16 workers with the 10-token prompt the table used: 313, 83, 47.5 and 34.3 ms/token
  against the table's 315.83, 70.16, 42.31 and 30.64. The `--workers 1` row agrees to 1%, and
  the rest are 12-18% slower, so the speed-ups read 1.00x, 3.8x, 6.6x and 9.1x against 1.00x,
  4.50x, 7.46x and 10.31x. A ratio built on a one-worker baseline inherits that baseline's
  spread: five runs at `--workers 1` here gave 3.4/2.9/3.2/3.0/3.3 tok/s, a 17% spread against
  the smallest, and the 4-worker row above is 83 ms/token, or 12.05 tok/s. Dividing that by the
  smallest of the five gives 4.15x where the median gives 3.77x. Take the median of several runs
  before forming a ratio, and do not quote one to two decimals -- which is the same conclusion
  the batched-versus-sequential paragraph below reaches by a different route.

  Why 32 sits above 16 is not established. `parts()` splits a projection into
  `min(workers, work/workPerWorker)` pieces, so the number of pieces stops growing once the work
  per piece would fall below 16384 multiply-adds, and a plausible reading is that the middle rows
  sit where more goroutines share a fixed total rather than each getting a full slice. That is an
  inference from reading the split rule, not a measurement -- the numbers above are what was
  measured.

  The arithmetic behind that reading is checkable without a benchmark. With
  `workPerWorker = 1<<14` and `minParallelWork = 1<<15` (`kernel/pool.go`), a projection of
  409600 multiply-adds -- 640x640, one of gemma-3-270m's -- gives:

  ```text
  workers   1   2   4   8  16  32  64 128
  parts     1   2   4   8  16  25  25  25
  ```

  So above 16 workers the piece count is pinned at 25 while the goroutine count keeps rising:
  rows 32, 64 and 128 all run the same 25-way split. A larger projection of 1310720 gives 80
  parts at 128 workers instead, which is why the plateau shows up on some shapes and not others.
  This still does not explain why 32 measured *slower* than 16 -- equal work over more goroutines
  should cost, not save -- but it does say the two rows are not comparing 16-way against 32-way. What the last row rests on is firmer: the kernels are bound by reading weights, so
  once the bus is saturated more workers cannot read the same bytes faster, and 12.3x is that
  ceiling rather than a scheduling choice.

  The default is 0, meaning `GOMAXPROCS`, so the last row is what an unconfigured server already
  does. A smaller value is for a host running several processes -- see the note on
  `--workers` in configuration.md.

- **Parallelism is over independent outputs, never over a reduction.** The split picks which
  goroutine computes which output element -- rows for a matvec, columns for a transposed product
  -- and never splits the dot product, so float32 addition is never reassociated and the
  parallel result is bit-identical to the serial one. A split reduction would be faster on paper
  and would silently change every number compared against llama.cpp.

- **A model runs in its trained context, and no larger.** The rope table is built for that
  window, so `--ctx` accepts a smaller value and refuses a larger one. Going past it needs rope
  scaling beyond the linear one: `rope.scale_linear` and the newer `rope.scaling.factor` are
  applied (`factor` is the context-extension factor, so the rotation uses its reciprocal, and it
  wins when both are present; `rope.scaling.type = none` forces the unscaled rotation); any
  other `rope.scaling.type` is refused at load rather than ignored, because running a
  YaRN-trained model on the plain rotation produces plausible text instead of an error. A
  budget larger than the window is cut to fit, and `--stats` prints a note naming the window,
  the budget asked for and the count actually produced.

- **Scheduling turns concurrency into throughput.** A round prefills every pending prompt and decodes every active sequence in one pass, so total throughput scales with concurrency: on stories15M-q4_0 with 32 generated tokens per request it goes 239 tok/s at one stream to 655 tok/s at sixteen, medians of seven interleaved runs. Per-stream speed still drops as streams are added, because the model is one shared resource.
  Re-run 2026-11-29 with `orbix bench --concurrency 1|16 --max-tokens 32 --requests 16`, three
  pairs: sixteen streams held at 657.4/661.1/659.2 tok/s, so that end reproduces, while one
  stream read 258.5/253.6/255.8 -- 6 to 8% above the recorded 239. Read the pair for its
  direction (2.74x recorded, 2.54x in this re-run); the single-stream figure is the one that
  moves, which is also the one that most depends on what else the host is doing.

- **The same shape holds on a real checkpoint, not only on the tiny one.** Measured on
  gemma-3-270m-it-Q8_0 with a 4-token prompt and 30 generated tokens, one process, four load
  levels: total throughput rises with concurrency, and per-request latency rises with it too.

  | concurrent requests | tok/s | per-request latency |
  | ------------------- | ----- | ------------------- |
  | 1                   | 30.7  | 975 ms              |
  | 2                   | 48.2  | 1244 ms             |
  | 4                   | 69.8  | 1717 ms             |
  | 8                   | 82.4  | 2909 ms             |

  Every request in a burst finishes at the same time -- at concurrency 4 the four latencies were
  1724, 1724, 1724 and 1725 ms -- because a round advances all active sequences together. That
  is why throughput gains and per-request latency loses: the model is one shared resource, and
  more streams divide it. The mean of those four is 1724, which is 0.4% above the 1717 the table
  records for the same row; the page does not explain that difference, and it is small enough
  that the round-together reading above is what the four numbers are here to show.

  **The sentence above does not say how the load was applied**, and that is the part a reader
  needs to reproduce it. Re-run on 2026-11-29 over HTTP -- `orbix serve --blocks 512
  --block-size 16` on the same checkpoint, `max_tokens: 30`, one `curl` per request launched
  together, wall clock around the whole burst -- the shape holds and the numbers diverge at the
  top:

  | concurrent requests | tok/s (recorded) | tok/s (HTTP re-run) | latency (recorded) | latency (HTTP) |
  | ------------------- | ---------------- | ------------------- | ------------------ | -------------- |
  | 1                   | 30.7             | 32.2                | 975 ms             | 913 ms         |
  | 2                   | 48.2             | 47.9                | 1244 ms            | 1233 ms        |
  | 4                   | 69.8             | 58-61               | 1717 ms            | 1948-2044 ms   |
  | 8                   | 82.4             | 68-71               | 2909 ms            | 3369-3493 ms   |

  The first two rows agree to within 7%; from four streams up the re-run is 15% lower on
  throughput and 18% higher on latency. Nothing was refused (`orbix_requests_refused_queue_full_total`
  stayed 0) and `orbix_round_max_active` reached 8, so all eight really ran together -- the
  difference is not a queueing artefact. It is either the HTTP path's per-request overhead being
  visible at these sizes, or two different ways of applying the load. **That is why the method
  sentence had to be added: a table with a load level but no load method can be reproduced only
  by guessing, and a 15% gap is larger than the run-to-run spread.**

  What does reproduce exactly is the mechanism claim above: the four latencies in one burst were
  2086, 2086, 2086 and 2089 ms, which is the same shape as the 1724, 1724, 1724, 1725 recorded
  here. Requests in a round finish within single-digit milliseconds of each other whatever the
  absolute cost, because a round advances every active sequence together. A reader can check that
  property without matching any number in the table -- and it is the property the paragraph is
  actually about.

  **The 15% gap is the HTTP path, not a different run.** Driving the same four load levels
  through `engine.Submit` directly -- same checkpoint, same 4-token prompt, same 30 tokens,
  `MaxActive` equal to the concurrency, and the pool the bench suite uses
  (`Blocks: 4096, BlockSize: 16`) -- gives three runs, 32.1/44.4/67.4/77.6 tok/s at one, two,
  four and eight streams, then 32.3/50.1/66.4/77.9 and 33.1/42.6/64.7/80.8, against 32.2, 47.9,
  58-61 and 68-71 over HTTP. At eight streams the in-process path is 9-14% faster; at one and
  two the three runs straddle the HTTP figure rather than sitting on one side of it.

  So the recorded table is consistent with an in-process measurement, and the HTTP numbers in
  the re-run above are what the same load costs over the wire.

  The first attempt at those in-process numbers is worth keeping because of what it got wrong.
  It passed no `Blocks` at all and produced 33.2, 49.6, **44.0, 43.7** -- four and eight streams
  *slower* than two. My first reading of that was "the default pool is too small". There is no
  such default: `Blocks == 0` does not mean a small pool, it means **no pool** -- the engine
  keeps the contiguous layout, where every sequence reserves its whole context as soon as it is
  submitted (`engine.Options` says so). Four streams were not waiting for blocks; they were each
  holding a full-window cache. Supplying `Blocks: 4096, BlockSize: 16` switched on paging and
  the curve straightened out.

  That distinction is easy to lose: both failures look like "concurrency does not help", and
  neither reports anything. The way to tell them apart is to look at which layout ran, which
  `Options` documents and nothing logs.

  The cost is not subtle once it is counted. This checkpoint has 18 layers, 1 KV head, head dim
  256 and a 32768-token window, and `NewKVCache(cfg, cfg.ContextLen)` allocates for all of it:

  ```text
  contiguous, per sequence      1.21 GB     (18 x 1 x 256 x 2 x 32768 x 4 bytes)
  contiguous, 8 concurrent      9.66 GB     (eight of the figure above)
  paged, per sequence at 34 positions   1.77 MB  (3 blocks of 16, 589824 bytes each)
  ```

  Every figure above is arithmetic from this checkpoint's shape, not a reading: multiply the same
  factors and you get the same numbers. The paged row used to say 1.3 MB, which is neither two
  blocks (1.18 MB) nor three (1.77 MB); 34 positions needs ceil(34/16) = 3 blocks, and the row now
  says what that comes to. The old figure matched no configuration, which is the failure this kind
  of arithmetic is easy to produce and hard to notice.

  Almost three orders of magnitude, for a request that uses 34 positions: 1.21 GB against
  1.77 MB is 683x. That is why four contiguous streams measured slower than two: each held a
  full window. The paged pool the suite configures (4096 blocks of 16) is 65536 positions in
  total, shared by every sequence, which is what makes the 4- and 8-stream rows exist at all.

  **This section used to say the reverse**: "latency per request fell from 1493 ms to 496 ms
  across that range and then flattened between four and eight". A shared model cannot make each
  request faster by adding requests to it, so that sentence was not a stale measurement but a
  description of something that cannot happen. The earlier throughput figures (20.1, 36.8, 60.5,
  61.5 tok/s) were replaced by the row above rather than kept beside it: they came from a run
  whose load was not recorded, and mixing two runs in one table is how this document acquired
  numbers nobody could reproduce. Both figures here come from one process, one checkpoint, and
  the same prompt as the table above.

  The plateau the old paragraph attributed to memory bandwidth is not in this data: eight
  concurrent requests are still 18% faster than four. Whether a plateau exists at 16 or 32 was
  not measured, and the paragraph no longer claims one for a machine nobody here controlled.

  Two further figures, kept because they are what a single request actually costs: decoding is
  28.3 ms per token, and a 64-token prefill is 276 ms batched against 1799 ms one token at a
  time -- a 6.5x gain from the sub-batching that the sequential path cannot have.

  Re-measured here on the same checkpoint with `MODEL` set and
  `go test -run '^$' -bench 'BenchmarkDecode|BenchmarkPrefillSequential|BenchmarkPrefillBatched'
  -benchtime=3s -count=3 ./internal/llama/`, medians of three: 29.9 ms per token decoding, 283 ms
  batched against 1782 ms sequential, a 6.30x gain. Every figure lands within 6% of the one
  above, which is the useful outcome -- these were written in the same session as the throughput
  numbers that turned out to describe an impossible direction, and they survived re-measurement
  where those did not.

  Run again on 2026-11-29 on an idle 128-core host (load 4.3, 94.6% idle), same command and same
  checkpoint: 32.0 ms per token decoding (31.7-32.3 over three runs), 275 ms batched against
  1923 ms sequential (274-286 and 1914-1954). Dividing the medians gives **6.99x**; the three
  per-run ratios were 7.14x, 6.95x and 6.73x, whose median is 6.95x, so the two methods differ
  only in the second decimal and agree to two significant figures. Each interval is 1.9% of its
  median for decoding, 4.4% for batched and 2.1% for sequential, so the numbers are stable; what
  moved is the ratio.

  That makes three independent readings of the same comparison -- 6.30x when written, 6.84x in
  an earlier re-measurement, 6.99x here -- both later ones above the recorded figure. What moved
  is the sequential cost: 1923 ms against the 1799 recorded, 6.9% more, while the batched cost is
  flat at 275 against 276, 0.4% less. So the gain here comes from the sequential path paying
  more, not the batched path paying less. Decoding belongs to a different benchmark and is not
  part of this ratio; it reads 32.0 against the 28.3 first recorded, 13.1% slower. A shared
  machine's load drifts more than the effect being measured -- the bullet above on treating these
  numbers as indicative says so -- so the honest reading is that 6.30x is the low end of a spread
  rather than the value, and the ratio should not be quoted to two decimal places at all.

- **A shared prompt costs almost nothing the second time.** With `--prefix-cache`, a request
  whose prompt starts with blocks the pool already computed attaches them instead of prefilling
  again. This is the case a chat application has -- a system prompt and earlier turns re-sent
  verbatim.

  The effect is easiest to see where prefill dominates: four sequential requests sharing one
  prompt against the synthetic fixture, `--max-active 1`, 32 generated tokens each, one request
  to warm the pool first: 778 tok/s with the flag against 602 tok/s without, a 1.29x gain.
  `orbix_prefix_positions_reused_total` states the reuse directly, and it is the number to read
  when a measurement does not match an expectation -- a reuse figure of 0 says the prompt did not
  share a prefix, whatever the throughput says.

  On the TP2 GPU path a reused prefix uploads its adopted whole blocks into the device slots and
  prefills the suffix on the device; a 400-token prompt took 3.28 s cold and 0.14-0.16 s on the
  next two requests, with `orbix_prefix_positions_reused_total` at 800 (two hits). Both numbers
  predate the device suffix path and are kept as the host-upload baseline.

  This paragraph used to give "101.0 tok/s against 139.5 ... with the 96 reused positions
  reported", without saying which model, prompt or token counts produced it. Those figures could
  not be reproduced here: on gemma-3-270m the same shape of test shows a 1.08x gain, and no
  combination tried landed near 101 or 139. A ratio from a run nobody can reconstruct is worse
  than no number, because it invites a comparison -- 1.29x here against 1.38x there -- that
  would look like a regression in the flag rather than a difference between two unstated setups.

The intended comparison is not "Orbix vs vLLM on an A100". It is "what does it take to make LLM inference work in pure Go, and what do I learn by building it?"

## Is a 100x speed-up reachable?

No. Against the machine-wide bandwidth this host actually delivered, a single stream tops out at
16.5x to 20.3x, and 100x of the sixteen-slot throughput needs 1.55x more multiply-adds per second
than 128 cores of this kernel can issue. The largest speed-up on the audited inference path is a
19.3x kernel microbenchmark, and it applies to a shape whose split uses every worker; the
audited workload gets 1.28x from widening the kernels and 2.00x from putting eight requests in
flight. One component outside that path, the JSON grammar mask, is 22-35x faster per step (see
below), 1.27x end to end on a 0.5B checkpoint; it runs only for `response_format: json_object`
and does not move the token-generation roofline.

**Conditions.** Two AMD EPYC 7742 sockets (128 cores, 2 NUMA nodes, 512 MiB L3), 2 TiB RAM,
Go 1.27.4 linux/amd64. `nproc` is 128. The host is shared: its load average was 9.4 to 9.8 for
the table below, 7.5 to 15.7 for the sessions quoted later, and each figure names the session
when two were taken. The checkpoint is `.cache/stress.gguf`, written by `just fixture`: 4
layers, 256 hidden, 64 ffn, 2 heads, 2 KV heads, head dim 128, 4096 positions, vocabulary 363,
F32 -- 39 tensors and 5,733,376 bytes of tensor data. `orbix bench` prints the same shape and
the 1,433,344 parameters.

The two baselines are medians of three runs:

| command setting                 | tok/s, three runs      | median |
| ------------------------------- | ---------------------- | ------ |
| `--concurrency 1 --requests 8`  | 836.4, 896.4, 856.4    | 856.4  |
| `--concurrency 16 --requests 8` | 1685.2, 1714.0, 1875.4 | 1714.0 |

```sh
go build -o /tmp/orbix-perf ./cmd/orbix
/tmp/orbix-perf bench --model .cache/stress.gguf --concurrency 1 --max-tokens 128 --requests 8
/tmp/orbix-perf bench --model .cache/stress.gguf --concurrency 16 --max-tokens 128 --requests 8
```

`--repeat` is refused here: without `--suite` it controls how many samples a suite row takes, not
how many times the single measurement runs, so three runs of the whole command is the same thing
done explicitly. A second session at load average 7.5 read 891.4/868.8/925.7 tok/s at one stream
and 1659.3/1696.3/1653.3 at sixteen -- 4% above and 3% below the table, in opposite directions,
which is the drift these figures have.

**Bytes per token.** A decode step reads every weight that takes part in a matrix-vector product
once, plus the K/V positions attention scans. For this checkpoint the count is arithmetic, not a
reading:

- tensor data is 5,733,376 bytes;
- the embedding matrix is 363 x 256 and a token reads one row, not the tensor: subtract 371,712
  bytes and add 1,024, so a token reads 5,362,688 bytes of weights;
- K/V is 8,192 bytes per position (4 layers x 2 KV heads x 128 head dim x 2 for keys and values x
  4 bytes); the audited reply covers positions 11 through 138, mean 74.5, so its mean K/V read is
  610,304 bytes;
- mean bytes per decoded token: 5,972,992 (5.70 MiB).

The tensor sizes come from

```sh
orbix model inspect --json .cache/stress.gguf | python3 -c '
import json, sys
b = {t["name"]: t["bytes"] for t in json.load(sys.stdin)["tensors"]}
print(sum(b.values()) - b["token_embd.weight"] + 256 * 4)'
```

**Bandwidth.** The floor a kernel cannot go below is bytes divided by measured read bandwidth.
`BenchmarkDRAMRead` sums a 512 MiB `[]float32` with eight accumulators per worker, so the loop is
bound by the loads rather than by the latency of one accumulator:

```sh
go test -run '^$' -bench '^BenchmarkDRAMRead$' -benchtime=3x -count=3 ./internal/kernel/
```

Measured one worker read 8.6-9.3 GB/s (best sample 9.34, session medians 8.88-9.08); 32 workers
read 90.0-93.4 GB/s in one session and 49.8-79.4 GB/s in the others; 128 workers never exceeded
51 GB/s, so more goroutines than the memory system can feed make it worse, not better. The other two
denominators are the kernel's own achieved read rate -- 84.1 GB/s, derived below from
`BenchmarkRunnerCrossover` -- and the theoretical DDR4 peak: two sockets x eight DDR4-3200
channels x 8 bytes x 3.2 GT/s = 409.6 GB/s. That last number is arithmetic from the processor
model, not a measurement, which is why it is the one used to close the question.

With the current 1.168 ms per token (1 / 856.4 s, the single-stream median above):

| read bandwidth                 | min time/token, weights | min time/token, with K/V | max multiple, 1 stream |
| ------------------------------ | ----------------------- | ------------------------ | ---------------------- |
| 9.34 GB/s, one worker          | 574 us                  | 640 us                   | 2.03x / 1.83x          |
| 84.1 GB/s, kernel at 32000x288 | 63.8 us                 | 70.9 us                  | 18.3x / 16.5x          |
| 93.4 GB/s, 32-worker probe     | 57.4 us                 | 64.0 us                  | 20.3x / 18.3x          |
| 409.6 GB/s, DDR4 arithmetic    | 13.1 us                 | 14.6 us                  | 89.2x / 80.1x          |

The two multipliers in each row use the two byte counts above; they are not a range. The row the
100x question turns on is the last: for one stream, 100x is 11.68 us/token, or 5,362,688 B /
11.68 us = 459.3 GB/s of weight reads (511.5 GB/s with K/V). That is 4.9x the best bandwidth
measured here and 12% above the theoretical DRAM peak, so a single stream cannot reach 100x even
with a kernel that read at the hardware's advertised maximum and did no arithmetic at all.

**Aggregate throughput is bounded from the other side.** At the `--concurrency 16` setting above
(eight requests in flight), 100x is 171,400 tok/s. A token costs 1,340,672 multiply-adds against
the weights -- one per weight -- so 100x needs 229.8 GMAC/s. The kernel evaluates one output row
per serial dot product, and the serial rows of `BenchmarkRunnerCrossover` measure 1.09-1.17
GMAC/s on one core (288x288: 82,944 MACs in 71.2 us; 768x288: 221,184 in 190.4 us; 32000x288:
9,216,000 in 8.45 ms). Perfect scaling over 128 cores at the best of those rates is 148.5 GMAC/s,
or 110,750 tok/s: 129x the single-stream baseline and still 1.55x short of 229.8 GMAC/s. The
missing factor is not scheduling. It is that a row's dependent `float32` additions cannot be
reassociated without changing the numbers, so the per-core multiply-add rate is fixed by the
contract that keeps parallel results bit-identical to the serial ones.

**The microbenchmark and the end-to-end number measure different shapes.**
`BenchmarkRunnerCrossover` on 32000x288 is the fastest use of the machine measured anywhere:

```sh
go test -run '^$' -bench 'BenchmarkRunnerCrossover' -benchtime=2s -count=3 ./internal/kernel/
```

serial 8.97/8.45/8.36 ms against parallel 434.8/438.4/450.9 us, a 19.3x speed-up at the median.
The 164-170 GB/s in its `MB/s` column is twice the bytes it really reads: `SetBytes(work*8)`
counts a multiply and an add as two bytes per element, while each call reads 36,864,000 bytes of
weights, so 36,864,000 B / 438.4 us = 84.1 GB/s. That is the rate the roofline's third row uses.
The end-to-end gain is lower because the split rule is written in multiply-adds, and this
checkpoint's projections are small:

| projection                  | multiply-adds | `parts()` |
| --------------------------- | ------------- | --------- |
| attn q/k/v/o, 256 x 256     | 65,536        | 4         |
| ffn gate/up/down, 64 x 256  | 16,384        | 1         |
| output, 363 x 256           | 92,928        | 5         |
| vocabulary case, 32000x288  | 9,216,000     | 128       |

`parts()` is `min(workers, work/16384)` with `minParallelWork = 32768` (`internal/kernel/pool.go`),
so the vocabulary-shaped kernel uses every worker, while a decode token uses four or five at most,
leaves the three FFN projections serial, and pays a spawn-and-join barrier for each of the 28
projections inside the four layers (and one more for the output projection). The worker sweep over
the audited shape is the same ceiling:

```sh
MODEL=$PWD/.cache/stress.gguf go test -run '^$' -bench '^BenchmarkDecodeShortContextWorkers$' \
  -benchtime=2s -count=3 ./internal/llama/
```

one worker 710.6-716.5 tok/s, four 915.3-970.2, eight 931.2-962.0, sixteen 925.2-948.1, 128
928.8-937.4. The median gain from parallelism is 1.34x (959.5 tok/s at eight workers against
715.7 at one), and every row above four is inside the spread of the four-worker row. The same
widths through the CLI (`orbix bench --model .cache/stress.gguf --concurrency 1 --max-tokens 128
--requests 8 --workers N`, three runs each) read 665.7/824.3/853.4/850.1 tok/s at 1/2/4/128
workers, so the end-to-end gain is 1.28x and the plateau is in the same place.

**Where the time goes.** `-cpuprofile` over `BenchmarkDecode` and `BenchmarkPrefillBatched`
(3 s each, `-count=1`, at load 9-10):

```sh
MODEL=$PWD/.cache/stress.gguf go test -run '^$' -bench '^BenchmarkDecode$' -benchtime=3s \
  -cpuprofile /tmp/decode.prof -o /tmp/llama.test ./internal/llama/
go tool pprof -top -nodecount=15 /tmp/llama.test /tmp/decode.prof

MODEL=$PWD/.cache/stress.gguf go test -run '^$' -bench '^BenchmarkPrefillBatched$' -benchtime=3s \
  -cpuprofile /tmp/prefill.prof -memprofile /tmp/prefill.mem -o /tmp/llama.test ./internal/llama/
go tool pprof -top -nodecount=15 /tmp/llama.test /tmp/prefill.prof
go tool pprof -top -nodecount=15 -sample_index=alloc_space /tmp/llama.test /tmp/prefill.mem
```

`BenchmarkDecode` is dominated by `llama.attend` at 64.4%, then `kernel.matVecRows` at 19.2% and
`math.archExp` at 3.0%. That is the shape of a decode whose cache has walked to the window's end:
attention over the context, not the weight read, and it is why that benchmark's ns/op is not the
short-reply cost. A serial short-context run instead puts 78.0% in `matVecRows` and 9.5% in
`attend`; its command is the worker sweep above with
`-bench '^BenchmarkDecodeShortContextWorkers$/workers=1$'` and the same `-cpuprofile` flags.
`BenchmarkPrefillBatched` is 61.4% `matMulTransposedCols` and 5.3% `attend`, with the rest spread
over runtime scheduling -- `lock2` 4.9%, `futex` 3.0%, `runqgrab` 2.8%, `stealWork` 2.0% --
because that pass averages 10.5 cores busy (50.7 s of samples in 4.8 s wall).

Two per-token costs that are easy to mistake for the weight read:

- a 128-token request allocates 27,648 objects (1.78 MB, about 216 per generated token) in
  `BenchmarkDecodeShortContext`;
- a 64-token prefill allocates 4.44 MB in 7,519 objects per op, of which the per-layer score
  buffers are 4 layers x 64 workers x 4096 positions x 4 B = 4.19 MB. The allocation profile
  attributes 86% of that run's allocation to the `scoreBuffers` line; the source of the second
  figure is documented next to that function, including why hoisting the buffers onto the model
  has not been done.

```sh
MODEL=$PWD/.cache/stress.gguf go test -run '^$' -bench '^BenchmarkDecodeShortContext$' \
  -benchtime=3s -count=3 ./internal/llama/
MODEL=$PWD/.cache/stress.gguf go test -run '^$' -bench '^BenchmarkPrefillBatched$' \
  -benchtime=1s -count=1 -benchmem ./internal/llama/
```

Neither is the reason a stream is where it is; both are the kind of number that a change has to
move before it is worth making.

**Two suspected hotspots, both measured small.** The streaming stop gate (`stopGate` in
`internal/server`) keeps every byte it has seen and rescans the whole prefix for every stop
string on every push, which is quadratic in the text. `BenchmarkStopGatePush` and
`BenchmarkStopGateReply` measure it: a 512-byte reply pushed four bytes at a time costs 47.4 us,
2 KiB costs 473 us, 32 KiB in 64-byte pushes 4.84 ms and 128 KiB 65.5 ms. Four times the text
costs 10x to 13.5x the time, which is the quadratic term, so the term is real:

```sh
go test -run '^$' -bench '^BenchmarkStopGate' -benchtime=1s -count=3 ./internal/server/
```

At the audited shape it is also 0.03% of the 149.5 ms the 128 tokens take to generate, and even a
full 4096-position window (about 16 KiB of text, 48 ms extrapolated from the 512-byte row) is 1%
of the generation it accompanies. The tokenizer is linear at 4.1 MB/s: 1 KiB in 238 us, 16 KiB in
4.0 ms, 256 KiB in 64 ms.

```sh
MODEL=$PWD/.cache/stress.gguf go test -run '^$' -bench '^BenchmarkEncodeLargeInput$' \
  -benchtime=2s -count=3 ./internal/tokenize/
```

The benchmark's 11-token prompt tokenizes in a few microseconds, and a 16 KiB prompt is 4 ms
against a prefill whose 64-token row is already 10.4 ms and grows with prompt length, so neither
the gate nor the tokenizer is where a large factor could come from.

**The one large factor: the JSON mask.** Constrained decoding calls `jsongrammar.Mask.Apply`
once per generated token over the whole vocabulary. The implementation before this audit cloned
the parser position for every entry, replayed the token's bytes, and asked `MinClose` -- which
allocates the suffix -- how many bytes the ending still needed. On a 152,000-entry vocabulary
built from 1-4 byte pieces over JSON's alphabet, that measured 7.381 ms per step at the start of
a document and 15.388 ms after `{"a": [1, 2, `, with 22,488 and 190,005 allocations.

The replacement walks a byte trie of the vocabulary: a prefix the grammar refuses prunes every
token under it, the per-token state copy is a private arena, and the budget question is answered
by a length count rather than an allocated suffix. The same two steps measure 0.329 ms and
0.445 ms, 22.4x and 34.6x faster, with the scratch buffers reused after the first step (the
benchmark's steady-state allocation count is zero):

```sh
go test -run '^$' -bench 'BenchmarkMaskApply' -benchtime=2s -count=3 ./internal/jsongrammar/
```

The trie costs 14.2-14.5 ms and 10.7 MB to build, so it is built once per server -- the
tokenizer cannot change after `server.New` -- and shared by every constrained request. A mask
built on a shared index costs 0.139 us instead of 14.2 ms (`BenchmarkNewMask` versus
`BenchmarkNewMaskReuse`); on the 363-token fixture, `BenchmarkNewJSONConstraintUncached` takes
55.0 us against `BenchmarkNewJSONConstraintCached` at 0.223 us, 242x:

```sh
go test -run '^$' -bench 'BenchmarkNewMask' -benchtime=2s -count=3 ./internal/jsongrammar/
go test -run '^$' -bench 'BenchmarkNewJSONConstraint|BenchmarkJSONConstraintMask' \
  -benchtime=2s -count=3 ./internal/server/
```

The pre-optimisation figures came from the tree before this change (`HEAD` was then `3a0d521`);
the old algorithm is kept verbatim in `mask_optimization_test.go`, which compares the two on a
matrix of vocabularies, parser positions, token budgets and row lengths and requires the same
masked logits and the same allowed counts (`TestApplyMatchesReference`,
`TestAllowedMatchesReference`, `TestWalkMatchesReferenceAndParses`).

The end-to-end effect was measured on a real checkpoint, not inferred. Qwen2.5-0.5B-Instruct
Q4_0 has the same 151,936-entry vocabulary and 2.3 GiB of resident float32 weights; one request
at a time, 72 prompt tokens and 128 generated tokens at temperature 0, with the binary from the
parent of this change (`3a0d521`) and the current one serving the same file on two ports:

| request                                    | old, seconds                  | new, seconds                  | speed-up   |
| ------------------------------------------ | ----------------------------- | ----------------------------- | ---------- |
| `response_format: json_object`, three each | 9.329 / 9.236 / 8.912 (9.236) | 7.278 / 7.413 / 7.283 (7.283) | **1.268x** |
| no constraint, control                     | 7.313 / 7.485 / 7.414 (7.414) | 7.385 / 7.184 / 7.254 (7.254) | 1.022x     |

The control is what the shared host did between runs; beyond it the constrained runs gain 1.24x.
The two builds returned byte-identical content in both modes (JSON
`f1a8764328e83e00a111d57415ea1c5ed9b8cbd340f6d996c8e4db349e7282c1`, plain
`4b4615d9e952a687b3e5c0e5dc91cc054a2458a3fcba1dadefbf8fedb0c86246`), so the difference is
the mask and not a different sample. The constrained minus unconstrained time is the mask's
in-situ cost: 14.2 ms per token before, 0.23 ms after, a 62x reduction in the component against
22-35x for the synthetic benchmark rows. The end-to-end gain is smaller than the earlier
arithmetic predicted because this model's decode step is 58 ms, not the 25 ms the arithmetic
assumed: the mask was 20% of the step, and Amdahl's law leaves 1.27x.

```sh
git worktree add /tmp/orbix-baseline 3a0d521
(cd /tmp/orbix-baseline && CGO_ENABLED=0 go build -o /tmp/orbix-baseline-bin ./cmd/orbix)
CGO_ENABLED=0 go build -o /tmp/orbix-head-bin ./cmd/orbix
/tmp/orbix-baseline-bin serve --model /path/to/qwen2.5-0.5b-instruct-q4_0.gguf \
  --addr 127.0.0.1:18081 --blocks 2048 --block-size 16 --max-active 1 --max-tokens 160 &
/tmp/orbix-head-bin serve --model /path/to/qwen2.5-0.5b-instruct-q4_0.gguf \
  --addr 127.0.0.1:18082 --blocks 2048 --block-size 16 --max-active 1 --max-tokens 160 &
python3 scripts/bench_json_mode.py --addr http://127.0.0.1:18081 --mode json --count 3
python3 scripts/bench_json_mode.py --addr http://127.0.0.1:18082 --mode json --count 3
```

The mask itself cannot be 100x faster than it is now: 0.329 ms over 152k entries is 2.2 ns per
entry, so another 100x would be 0.02 ns per entry, below one CPU cycle each. Only an algorithm
that stopped visiting nearly every entry could get there, which is a different algorithm rather
than a faster version of this one. The engine as a whole is bounded by the bandwidth and
multiply-add arithmetic above, where the same request moves 2.3 GiB of weights per token.

**Quantized weights: memory and throughput.** The default load path widens every tensor to
float32, which is why a 0.5B checkpoint is 2.3 GiB resident. `--quantized-weights` (serve and
bench) instead keeps 2-D Q4_0/Q8_0 matrices in their encoded blocks and decodes each block
inside the multiply; `internal/qmat` does that with the same float32 values and accumulation
order, and the two paths are compared bit for bit in `internal/llama/quantized_test.go`. On
Qwen2.5-0.5B Q4_0, medians of three to five runs each:

| figure           |         float32 |      `--quantized-weights` |
| ---------------- | --------------: | -------------------------: |
| resident weights | 2,520,383,488 B | 422,496,256 B (5.97x less) |
| RSS after load   |         2.99 GB |       0.53 GB (5.61x less) |
| load time        |         2.547 s |            2.782 s (+9.2%) |
| batch-1 decode   |     19.14 tok/s |        44.20 tok/s (+131%) |
| batch-2 decode   |     29.82 tok/s |        31.08 tok/s (+4.2%) |
| batch-3 decode   |     34.70 tok/s |        35.69 tok/s (+2.9%) |
| batch-4 decode   |     37.77 tok/s |       42.35 tok/s (+12.1%) |
| batch-5 decode   |     39.38 tok/s |       47.49 tok/s (+20.6%) |
| batch-6 decode   |     42.75 tok/s |       49.06 tok/s (+14.8%) |
| batch-7 decode   |     43.79 tok/s |       51.96 tok/s (+18.7%) |
| batch-8 decode   |     46.30 tok/s |       56.31 tok/s (+21.6%) |

Three changes produced those figures, and all keep each output's p-ascending sum unchanged. The
batched loop decodes a weight row once and keeps four activation rows' accumulators in flight,
instead of finishing one row's dependent dot product before starting the next. The single-stream
path fuses the query/key/value and gate/up projections -- they share their input vector -- into
one dispatch, so a token pays 97 projection barriers instead of 169; the four interleaved output
rows in each row-dot routine are the other half of the gain. The remaining 72 barriers separate
dependent projections (attention output, the down projection, and the final logits), and a
spawn-based dispatch leaves those barriers in place: the fused single-stream path without the
session measured 23.53 tok/s. The one-sequence quantized `DecodeStep` now wraps the whole step
in `kernel.Runner.RunSession`: a fixed group of participants spins on a generation counter,
each stage publishes its pieces to them, and the caller runs pieces too. The spawn-and-wake
cost of the 97 dispatches disappears, and the same count measured **42–44 tok/s** (44.20 in the
final 1–8 sweep).

That last change is a latency-for-CPU trade, not a free win: the session keeps about half the
Ps spinning for the duration of a single-sequence decode and measured about **twice the CPU
time per token**, against a 1.8x reduction in wall time. Plain CPU batches of two or more, and the
float32 path, do not use a session; EP batch decode does. CPU batches keep their previous CPU
behaviour. `--workers` caps the
participants (`min(workers, GOMAXPROCS/2)`), so a CPU-limited pod can bound them; retest on a
different machine class, because the half-of-Ps rule is a measured plateau on this 128-Ps host,
not a portable constant.

The first version of this section reported 40.49 tok/s at batch eight and called the batched
form a loss; the row-interleaved loop is what changed that. A later pass added a two-row arm
(two weight rows decoded per iteration), a three-accumulator arm for a batch of three, and one
pool reservation per call instead of one per worker. Batch five then got its own five-row
remainder arm (42.88 to 47.49) and batch six two three-row groups. Every batch from one to
eight now leads the widened path; batch eight measured 56.31 in the final sweep.
The flag is still off by default, but the reason is coverage rather than a throughput loss: only
Q4_0/Q8_0 tensors whose rows end on a 32-weight block boundary are kept encoded (a 3-D expert
stack is split per expert when each slice is block-aligned), so other formats and F32 tensors
widen exactly as before, and load is 9.2% slower. Measure the checkpoint before enabling it; the
command below prints both arms.

```sh
MODEL=/path/to/qwen2.5-0.5b-instruct-q4_0.gguf ORBIX_BENCH_WORKERS=128 \
  go test -run '^$' -bench BenchmarkDecodeStepQuantized -benchtime=2s -count=5 \
  -timeout 30m ./internal/llama/
# add ORBIX_BENCH_BATCH=8 for the batched shape
```

**Conclusion.** A 100x speed-up is not reachable for this code path on this host. One stream
cannot exceed 20.3x against the best bandwidth measured on weights alone (18.3x once the reply's
K/V is counted), 18.3x against the kernel's own achieved read (16.5x with K/V), 1.83x against one
core, and 89.2x/80.1x even against the theoretical DRAM peak, because 100x would need
459.3-511.5 GB/s and the host's memory system tops out at 409.6 GB/s. Aggregate throughput
cannot either: 100x of the sixteen-slot baseline needs 229.8 GMAC/s against a bit-identical
ceiling of 148.5 GMAC/s. The largest parallelism gain measured is the 19.3x microbenchmark, which
moves 21.0 GMAC/s against the 148.5 GMAC/s the same arithmetic allows if every core runs at the
serial rate; and it is one large projection, not a token -- the end-to-end path spends its time
in 28 small projections per token, four or five workers wide. A future attempt at large factors
would have to change the execution model (persistent workers, a batched matrix multiply that
reads weights once for many rows, attention split over heads) and would still face the 409.6
GB/s and 148.5 GMAC/s arithmetic above. It would not be a tuning change.

**Limits.** The checkpoint is a synthetic F32 fixture: it is small enough that per-token fixed
costs are a large share, and its quantization is not the quantized path a real model takes. The
bandwidth probe is a sum over an array, not the kernel's own access pattern, and its peak moved
by 2x between sessions on a shared host. The DDR4 peak and the 128-core sum are arithmetic, not
measurements. The figures are snapshots with the commands above; they are not thresholds.

## GPU row-dot bring-up

`internal/cuda` binds the CUDA driver API and carries Q4_0/Q8_0 row-dot kernels that are
bit-identical to `quant.BlockCodec.DotRow`; `internal/qmat` owns the device worker goroutine and
`internal/llama` dispatches to it behind the opt-in `GPUDevice` option, surfaced as
`serve --gpu-device` and `bench --gpu-device`. The CPU path is the default and unchanged, and the
integrated measurements below are why the option stays off by default: the output projection it
selects measured about 15% faster for a single stream, and offloading more than that is slower.

### The kernel alone

Measured 2026-12-12 on one NVIDIA A100-SXM4-80GB (device 1, idle; device 0 was busy) in a host
with two AMD EPYC 7742 sockets, driver 595.45.04 (CUDA 13.2), Go 1.27.5, PTX compiled by nvcc
12.9 for compute_80. Three runs of 2 s each:

```sh
ORBIX_CUDA_DEVICE=1 go test -run '^$' -bench '^BenchmarkRowDotQ4_0$' \
  -benchtime=2s -count=3 ./internal/cuda/
```

The CPU column is `quant.BlockCodec.DotRow` on one goroutine. "Resident" means the encoded matrix
is already in device memory, so an iteration is launch, sync and the output copy back; "upload"
copies the encoded matrix from host memory on every iteration and includes that time.

| Q4_0 shape   | CPU (three runs)       | GPU, weights resident (three runs) | GPU, upload every call (three runs) |
| ------------ | ---------------------- | ---------------------------------- | ----------------------------------- |
| 151936 x 896 | 179.4, 175.0, 173.6 ms | 0.373, 0.367, 0.366 ms             | 5.85, 5.98, 5.84 ms                 |
| 4864 x 896   | 5.524, 5.530, 5.549 ms | 0.081, 0.077, 0.077 ms             | 0.260, 0.260, 0.260 ms              |
| 896 x 4864   | 5.483, 5.477, 5.478 ms | 0.313, 0.308, 0.305 ms             | 0.491, 0.491, 0.493 ms              |

A repeat of the same command later in the session, with the host load average at 23.06 and
545 MiB already allocated on device 1, moved every column by at most 4% except the vocabulary
shape's upload row, whose three samples were 6.05, 6.00 and 8.95 ms -- the last one is the
shared host, not the copy. The direction and the ranking did not change.

Resident weights, the kernel is 17.8x to 477x faster than the single-goroutine CPU row dot. The
gap follows the grid rather than the byte count: one thread per row means the 896-row shape
launches four blocks on a 108-SM device and reaches 8 GB/s, while 151936 rows fill it and reach
209 GB/s. Uploading the matrix every call costs the vocabulary shape a factor of 16 (5.85 ms
against 0.367 ms) and still leaves it 30x ahead; 77 MB at about 13 GB/s is the PCIe cost, and the
smaller shapes pay relatively less because their matrices are smaller. This table is not a
serving claim: the engine's CPU matvec runs through a `kernel.Runner` worker pool, not one
goroutine, and the integrated comparison below is the one that decides the option.

### The integrated decode step

A device model uploads encoded matrices at load and dispatches only matrices at or above
`gpuMinElems` (64M weights) in the output/feed-forward roles. On Qwen2.5-0.5B Q4_0 that selects
only the 151936 x 896 output projection; every other projection stays on the CPU, and a
one-sequence quantized decode keeps its spin session because those CPU projections still use it.
In the projection-only mode prefill and batches of two or more stay on the CPU; `--gpu-full` and PP/TP/DCP run prefill and batches on the device. The activation is uploaded, one kernel is
launched and one output copy is downloaded per decode step.

Measured 2026-12-12 on the same host and device, host load average 9.3, driver and Go as above,
2 s x 3:

```sh
MODEL=/tmp/qwen2.5-0.5b-instruct-q4_0.gguf ORBIX_CUDA_DEVICE=1 \
  ORBIX_BENCH_WORKERS=128 go test -run '^$' \
  -bench 'BenchmarkDecodeStepQuantized/(quantized|quantized-gpu)' -benchtime=2s -count=3 ./internal/llama/
```

`quantized` is the CPU session; `quantized-gpu` is the shipped selective upload;
`quantized-gpu-all` (the same benchmark's second arm) uploads every encoded matrix so the
per-dispatch cost is measurable. The GPU columns are the benchmark's own counters, so the claim
that the large matrix ran on the device is a number, not an assumption.

| configuration                           | matrices | dispatches/token | device ms/token  | tok/s, three runs   |
| --------------------------------------- | -------- | ---------------- | ---------------- | ------------------- |
| CPU session                             | 0        | 0                | -                | 43.74, 42.93, 42.71 |
| output projection only (shipped)        | 1        | 1                | 0.96, 0.96, 2.02 | 50.49, 49.75, 49.94 |
| output + FFN, session kept (experiment) | 73       | 49               | 14.8, 15.1, 14.8 | 36.13, 36.22, 36.61 |
| every encoded matrix                    | 170      | 97               | 22.6, 22.3, 22.3 | 31.03, 30.53, 31.11 |

The second row is the whole design: one matrix, one dispatch per token, about 1 ms of device
time against a 23 ms decode step, and 49.94 against 42.93 tok/s median -- roughly 16% faster.
That gain is only there because the dispatch test is a map lookup. Sending every candidate call
to the worker to be told "this matrix is not uploaded" costs about 96 extra channel round trips
per token, and with that cost the same configuration measured 42-43 tok/s: equal to the CPU, not
faster. The model therefore remembers the set it uploaded, and a matrix that stayed on the CPU
is rejected without a job. The 73-matrix row is the experiment that decided the floor: keeping
the CPU session and offloading the feed-forward matrices as well measured 36.1-36.6 tok/s, so
those matrices do not pay their dispatch cost on this device and checkpoint. The last row, every
matrix, is the slowest: 97 upload/launch/sync/copy sequences per token, 22.3 ms of device time
-- about the CPU session's entire decode step -- for a kernel whose rows launch a handful of
blocks each.

The session is doing real work in those numbers, and that was measured too, because a device
model could otherwise be conflating "the GPU is slower" with "the session disappeared": forcing
the session off for the one-matrix configuration measured 24.18 and 23.28 tok/s, against 49-50
with it. `gpuCoversAll` decides it: only a model whose every encoded matrix is on the device
skips the session, which no selective upload does. (The 2.02 ms device sample in the table is
the first of the three; the other two are 0.96.) The FFN experiment was run by lowering
`gpuMinElems` to `1 << 20` and re-running the command above; the shipped value is `64 << 20`, so
on a larger checkpoint (7B's gate/up/down projections are 67.9M weights each) those matrices
would qualify and this page's measurements say to expect them to be slower, not faster.

The end-to-end CLI shape agrees. `orbix bench --concurrency 1 --max-tokens 128 --requests 4
--workers 128`, three runs each, measured 47.8, 46.9 and 48.0 tok/s on the CPU session and 55.4,
55.2 and 54.9 with the output projection on device -- about 15% faster -- with the device's own
counter reporting 0.49-0.58 s of device time for the 512 generated tokens (about 1 ms/token).
First-token times were 123, 118 and 165 ms on the CPU and 152, 138 and 114 ms on the device:
that column is noise at this workload, which is the shape docs/cli.md warns about, so the
throughput figure is the one to read.

**Decision.** The device path is explicit opt-in, default off, and keeps the CPU session. Its
selection is the 64M-weight floor in the output/feed-forward roles, which on Qwen2.5-0.5B Q4_0
means only the vocabulary projection; that configuration measured roughly 15% faster for a
single stream, while offloading the feed-forward matrices as well measured 15-17% slower and
offloading everything measured 27-28% slower. It stays off by default because the gain is one
matrix on one checkpoint, needs `--quantized-weights` semantics, a CUDA device and
linux/amd64, and does not apply to prefill or batching; a larger checkpoint's FFN matrices
cross the floor and are expected to lose, so measure before enabling. Making the broader path
faster needs a different kernel (several threads per row, or a batched multiply over several
activation rows) and a way to keep activations resident between dependent projections; adding
more matrices to the upload is the wrong direction, as the 49- and 97-dispatch rows show. The
bit-for-bit requirement is unchanged and is checked by
`TestGPUQuantizedMatchesCPUOnRealModel` on a real checkpoint, which also asserts that the
attention projections stayed on the CPU.

## GPU server soak and the next-step decision

The sections above price one kernel and the shipped output-projection path. This one records a
real server soak on both paths, the CUDA graph prototype that asks whether synchronization can be
collapsed, and the work a GPU attention or full-layer path would need. The recommendation is at
the end.

### Server soak, CPU against output-only GPU

Both arms ran the same checkpoint, server flags and client workload; the only difference is the
device. CPU uses `--gpu-device -1 --quantized-weights` so both sides load the same encoded
representation, and the GPU arm uses `--gpu-device 1`.

```sh
go build -o /tmp/orbix ./cmd/orbix
/tmp/orbix serve --model /tmp/qwen2.5-0.5b-instruct-q4_0.gguf --addr 127.0.0.1:18080 \
  --max-active 1 --max-tokens 32 --workers 128 --gpu-device -1 --quantized-weights
/tmp/orbix serve --model /tmp/qwen2.5-0.5b-instruct-q4_0.gguf --addr 127.0.0.1:18080 \
  --max-active 1 --max-tokens 32 --workers 128 --gpu-device 1
python3 scripts/soak.py --addr http://127.0.0.1:18080 --model qwen2.5-0.5b-instruct \
  --duration 180s --concurrency 1 --max-tokens 32 --pid <server pid>
```

Each arm offered five mixed workloads (chat, SSE, early disconnect, JSON, embeddings) for 180 s
at concurrency 1, then stopped with SIGTERM. The host is shared, so the pair was run twice; the
one-minute load average at the start of each run is recorded because it moved between arms.

| arm    | requests | tokens | tok/s | p50   | p95   | max RSS  | max threads | load at start |
| ------ | -------- | ------ | ----- | ----- | ----- | -------- | ----------- | ------------- |
| CPU #1 | 269      | 3942   | 21.9  | 0.66s | 1.09s | 2.37 GiB | 113         | 17.0          |
| GPU #1 | 287      | 4225   | 23.5  | 0.65s | 0.98s | 2.50 GiB | 118         | 43.3          |
| CPU #2 | 272      | 4006   | 22.3  | 0.65s | 1.06s | 2.38 GiB | 115         | 26.3          |
| GPU #2 | 291      | 4266   | 23.7  | 0.63s | 0.98s | 2.49 GiB | 118         | 44.0          |

All four runs were clean: 0 5xx, 0 transport errors, 0 protocol errors, every request 2xx
(including the intentional disconnects), `active=queued=0` after the drain, and a zero exit
status. The GPU
arms ran under the higher load in both pairs and still produced about 7% more tokens per second
with p95 about 8-10% lower. The mixed workload includes embeddings and the JSON grammar path, which the
device does not touch, so the decode-only comparison earlier in this section remains the clean
measure of the projection.

The shutdown line is the GPU counter proof: 4512 calls / 4512 kernels / 685,535,232 rows /
3.976 s on device in the first run, and 4557 / 692,372,352 / 4.163 s in the second. Calls equal
the generated tokens plus one per request (one output projection per prefill and per decoded
token), and rows equal calls times the 151936-row vocabulary: one matrix of 137.9 MiB sits on
the device and nothing else does. Per-call device time is 0.88-0.91 ms. `serve` now prints this
line at shutdown; the benchmark path prints the same counters.

RSS was stable across the two runs of each arm: CPU 2.37/2.38 GiB, GPU 2.50/2.49 GiB. The
GPU delta is about the 137.9 MiB upload plus the context, and the three to five extra threads
are consistent with the device worker and driver. No lifecycle bug surfaced in either 180 s run: the counters kept
advancing, the pump drained, and `Close` released the context on SIGTERM. No minimal fix was
needed.

### Can a CUDA graph collapse the synchronizations?

The prototype in `internal/cuda` is a small stream and graph API: `NewStream`, `BeginCapture`,
`EndCapture`, `Instantiate`, `Launch`, `Sync`. `TestGraphReplaysRowDotChain` captures a chain of
row-dot kernels, replays the instantiated graph twice, and requires every output to match the CPU
row dot bit for bit. The overhead benchmark uses the same real kernel on a deliberately small
64 x 256 Q4_0 matrix, so the device work is a few microseconds and driver, launch and
synchronization costs dominate -- the shape that decides whether 97 dispatches per token are
worth collapsing.

```sh
ORBIX_CUDA_DEVICE=1 go test -run '^$' -bench BenchmarkLaunchSyncOverhead \
  -benchtime=1s -count=3 ./internal/cuda/
```

The host load average was 14.5 when this ran, and the device was idle. Values are three runs.

| path                                        | measured, three runs       | per dispatch             |
| ------------------------------------------- | -------------------------- | ------------------------ |
| one launch + one sync                       | 20.3, 20.5, 20.4 us        | same                     |
| 97 launches + 97 syncs                      | 2.04, 1.92, 2.00 ms        | 21.1, 19.8, 20.6 us      |
| 97 launches + 1 sync (stream batching)      | 1.104, 1.100, 1.097 ms     | 11.4, 11.3, 11.3 us      |
| 97 kernels + 1 graph launch + 1 sync        | 1.004, 1.007, 0.992 ms     | 10.4, 10.4, 10.2 us      |
| one-kernel graph + 1 sync                   | 19.2, 19.6, 19.4 us        | -                        |
| activation upload, 3.5 KiB                  | 10.0, 10.2, 9.9 us         | -                        |
| logits download, 594 KiB                    | 77.7, 75.5, 106.1 us       | -                        |
| capture + instantiate, 97 kernels, one-time | 331, 329, 330 us           | -                        |

The reading is narrower than "graphs make it fast":

- On the shipped output-only path there is one dispatch per token. A graph changes 20.4 us to
  19.4 us, which is noise; the graph has nothing to collapse.
- The saving in the 97-dispatch design is almost entirely from **removing 96 synchronizations**,
  and stream batching already gets it: 2.0 ms to 1.10 ms. A graph takes that to 1.00 ms -- about
  0.10 ms, or 9% of the batched path. The architectural requirement is one sync per token, not a
  graph; a graph only removes the CPU-side launch calls after that.
- Against the full-upload measurement earlier in this page (22.2-23.0 ms of device time and about
  32 ms per token), even removing the whole 2 ms dispatch chain is about 6%, and the graph's
  share of that is about 0.1 ms (~0.3%). The device time is the kernels and the copies, not the
  driver calls.
- A graph also requires stable device pointers and a whole token's kernel sequence that can be
  enqueued without a host round-trip. The current design synchronizes because CPU attention reads
  each projection's output; capturing that sequence is only possible after the layer itself moves
  to the device.
- Internal copies in the 97-dispatch design cost about 1 ms per token for activation uploads
  alone (10 us x 97), plus output downloads; a device-resident layer would remove those, but the
  boundary copies (activation up, logits down) remain.

### What a GPU attention or full layer would take

The current device path runs the vocabulary projection only. A full layer needs these pieces,
with the CPU implementations they would replace:

| piece                    | today                         | device work                                                        | effort | bit-exact risk                  |
| ------------------------ | ----------------------------- | ------------------------------------------------------------------ | ------ | ------------------------------- |
| RMSNorm                  | `kernel.RMSNorm`              | row norm kernel, same reduction order                              | 1-2 d  | low                             |
| Q/K/V/O, gate/up/down    | qmat row dots                 | existing row-dot kernel, 7 launches per layer, or fused            | 2-3 d  | none (already bit-equal)        |
| bias and residual adds   | `kernel.AddBias`/`AddInPlace` | elementwise kernels                                                | 1 d    | low                             |
| RoPE                     | precomputed cos/sin           | upload the same table, same float32 multiply order                 | 1-2 d  | medium                          |
| KV append and attention  | host KV cache, `attend`       | device KV cache and block indirection, 24 KiB per position         | 3-5 d  | high (layout, state)            |
| softmax and weighted sum | `kernel.Softmax` + dot        | per-head reduction; serial order to stay bit-equal, poor occupancy | 3-6 d  | high (`expf` vs `math.ArchExp`) |
| SiLU * up                | `kernel.SiLU`                 | elementwise kernel                                                 | 1 d    | low                             |
| final norm + lm_head     | row dot                       | already on the device                                              | -      | none                            |
| orchestration, tests     | `Model.DecodeStep`            | device buffers, one sync per token, session removal, graph         | 5-10 d | high                            |

That is roughly 15-25 engineer-days before performance tuning, for one checkpoint family. The
memory budget is larger too: all 170 encoded matrices are about 403 MiB (422 MB) on the device
instead of 137.9 MiB, and a 32k-position KV cache at 24 KiB per position is about 768 MiB per
sequence on top of that.

The benefit is bounded by the earlier decomposition. The full-upload path measured about
32 ms per token, of which 22.2-23.0 ms was device time and the rest CPU work around it; the CPU
session measured about 23 ms. Offloading attention could remove most of the ~9.7 ms CPU residual
but adds device attention time, and graph or stream batching removes about 1-2 ms. To beat the
CPU session, the projection kernels themselves would have to fall from ~22 ms to below ~13 ms
(and the attention work would have to fit in the remainder). No measurement yet shows that:
the output projection is the one shape where the current kernel wins, and the 896-row matrices
launch only a few blocks on a 108-SM device.

### Recommendation

**No-go for full GPU, attention, and graphs now.** Keep the GPU path at output-only, opt-in and
default off, as shipped. The 180 s server soak shows the shipped path is stable and modestly
ahead on a real mixed workload, and the graph prototype shows the synchronization chain is worth
at most about 1-2 ms per token -- not the 20+ ms of device time that keeps a full-upload decode
behind the CPU session.

Revisit if, in this order:

1. A row-dot kernel redesign (several threads per row, or a batched multiply over activation
   rows) brings the full-weight device time on the 0.5B checkpoint below roughly 13 ms per
   token, and the benchmark is repeated on a quiet host. Without that, no amount of attention
   or graph work can make a full layer faster than the CPU.
2. A full-GPU layer is measured with **one sync per token** via stream batching. A CUDA graph is
   then a possible further 0.1 ms; it should be adopted only if a profile shows launch overhead
   is still material after batching.
3. Bit-exactness for attention can be met without silently weakening the existing tests --
   including reduction order and the exponential implementation -- or the project explicitly
   accepts a tolerance for attention while keeping row dots bit-exact. That is a product
   decision, not a kernel detail.
4. The workload is batched decode, not one stream. A batch reuses each weight read across
   sequences and changes the economics; the single-stream numbers here do not predict it.

Until then the honest claim is what the measurements support: the output projection on the
device is about 15% faster for a single stream and freely skippable, and moving more of the
decode to the GPU is currently slower, not a tuning away from faster.

## cuBLAS FP32 fast path

The sections above kept the exact row-dot kernel and found that its one-thread-per-row shape is
what loses on the 896-row projections; the output-only selection then ties the CPU rather than
using the A100. This section tests the alternative the hardware suggests: dequantize the
projections once, keep them in device memory, and multiply through cuBLAS. It is an opt-in path,
`--gpu-fast`, and it is **not bit-exact**; the exact row-dot path is unchanged and remains the
default.

### Phase A: the vendor GEMM alone

The cuBLAS binding is a purego `dlopen("libcublas.so.12")` package. A row-major weight matrix W
is the column-major transpose cuBLAS wants, so a GEMV is `op(A) = T, m = rows, n = 1, k = cols`
with `lda = cols`. The measurements below use synthetic Q4_0-shaped matrices dequantized on the
host to FP16 or FP32, uploaded once, and one synchronization per call. The CPU baselines are the
row-dot and CPU-session numbers earlier in this page; they are not repeated here.

Measured 2026-12-12 on the A100-SXM4-80GB (device 1), two EPYC 7742 sockets, driver 595.45.04,
libcublas 12.9.1.4, Go 1.27.5, host load average 10.5. Three runs of 1 s:

```sh
ORBIX_CUDA_DEVICE=1 go test -run '^$' -bench 'BenchmarkGemvQwenShapes|BenchmarkTokenDeviceTime' \
  -benchtime=1s -count=3 ./internal/cublas/
```

| shape (rows x cols) | FP16 GEMV, three runs         | FP32 GEMV, three runs         |
| ------------------- | ----------------------------- | ----------------------------- |
| 151936 x 896        | 186, 185, 186 us              | 344, 333, 333 us              |
| 4864 x 896          | 22.2, 22.1, 22.1 us           | 22.0, 22.0, 21.8 us           |
| 896 x 4864          | 23.5, 23.2, 23.3 us           | 23.6, 23.5, 23.4 us           |
| 896 x 896           | 19.4, 21.0, 21.0 us           | 21.6, 21.5, 21.6 us           |
| 128 x 896           | 19.3, 19.1, 19.2 us           | 19.9, 19.6, 19.7 us           |

Against the baselines earlier in this page, the vendor library changes the ranking: cuBLAS wins
on the small FFN/down shapes by a wide margin but only ties the row-dot kernel on the vocabulary
projection (the row-dot numbers are the resident column of the bring-up table, which did not
include the per-call activation upload):

| Q4_0 shape   | CPU DotRow, one goroutine | GPU row-dot, resident | cuBLAS FP32 GEMV, incl. sync |
| ------------ | ------------------------- | --------------------- | ---------------------------- |
| 151936 x 896 | 173.6-179.4 ms            | 0.366-0.373 ms        | 0.333-0.344 ms               |
| 4864 x 896   | 5.52-5.55 ms              | 77-81 us              | 21.8-22.0 us                 |
| 896 x 4864   | 5.48 ms                   | 305-313 us            | 23.4-23.6 us                 |

The table is per call and includes the synchronization, so it is not the kernel's throughput. A
whole token's 97 projections were measured twice: with one synchronization after all 97, and with
one after every call. The one-sync number is the device-time lower bound; the sync-each number is
the current qmat pattern.

| policy                    | FP16, three runs        | FP32, three runs        |
| ------------------------- | ----------------------- | ----------------------- |
| 97 GEMVs, one sync        | 1.16, 1.15, 1.12 ms     | 1.69, 1.70, 1.69 ms     |
| 97 GEMVs, one sync each   | 2.41, 2.44, 2.38 ms     | 2.90, 2.91, 2.91 ms     |

Batch GEMM (column-major activations, FP16 weights, FP32 output; 1 s x 3) measured 192-200 us for
lm_head at batch 8 and 208 us at batch 32, 22.0-22.3 us / 23.9-24.8 us for the FFN shape, and
26.4-26.6 us / 25.9-26.0 us for the down shape. Batching helps the vocabulary projection because
one weight read serves more rows; it is not what the single-stream target needs.

The conclusion of Phase A is the one the current page has been pointing at: **the A100 is not the
bottleneck for these projections.** All 97 projections through cuBLAS take 1.69 ms per token with
one synchronization (FP32), against a 23 ms CPU session and 31 ms for the row-dot full upload.
The remaining cost is integration: activation uploads, output downloads, 97 driver round-trips,
and the CPU attention/norm between projection groups.

`cublasSgemv_v2` beat `cublasGemmEx` with n=1 on the FFN and down shapes (21.1 vs 21.5-22.6 us and
22.6 vs 23.3 us) and tied on lm_head; the fast path below therefore uses SGEMV.

### Phase B: `--gpu-fast` end to end

`serve --gpu-fast --gpu-device N` and `bench --gpu-fast --gpu-device N` dequantize every encoded
matrix to FP32 once, keep 2.35 GiB on the device for Qwen2.5-0.5B, and route every single-row
projection through cuBLAS. q/k/v and gate/up share one activation upload, one synchronization and
one combined download per group; o, down and the vocabulary projection are one call each. The
attention, normalization, SiLU, sampling and prefill/batched decode stay on the CPU. The exact
row-dot path is untouched and still selected without `--gpu-fast`.

Measured 2026-12-12, host load average 8.6-11, 2 s x 3 unless noted:

```sh
MODEL=/tmp/qwen2.5-0.5b-instruct-q4_0.gguf ORBIX_CUDA_DEVICE=1 ORBIX_BENCH_WORKERS=128 \
  go test -run '^$' -bench 'BenchmarkDecodeStepQuantized/(quantized|quantized-gpu-fast)/workers=128' \
  -benchtime=2s -count=3 ./internal/llama/
```

| path                          | tok/s, three runs                 | median | ms/token, three runs              | device ms/token              |
| ----------------------------- | --------------------------------- | ------ | --------------------------------- | ---------------------------- |
| CPU session (`quantized`)     | 55.44, 54.82, 55.43               | 55.43  | 18.04, 18.24, 18.04               | -                            |
| GPU exact, output only        | 63.46, 65.76, 63.32               | 63.46  | 15.76, 15.21, 15.79               | 0.94, 1.32, 1.21             |
| GPU fast, all projections     | 85.26, 87.70, 87.55               | 87.55  | 11.73, 11.40, 11.42               | 5.31, 5.07, 5.13             |
| GPU fast, 32 workers (5 runs) | 91.67, 92.25, 92.77, 93.68, 90.61 | 92.25  | 10.91, 10.84, 10.78, 10.68, 11.04 | 5.24, 4.95, 4.88, 5.66, 5.36 |

The fast path is now **1.58x** the CPU session at 128 workers (87.55 against 55.43), and 1.67x
at 32 workers (92.25 against 55.43), so the 2x-old-CPU / 86 tok/s target is met. The counters
explain the remaining cost: 12417 calls over 128 tokens is 97 groups per token, 170 matrices /
2.35 GiB FP32 on device, and about 5.1 ms of device time against 1.7 ms of cuBLAS kernel time.
About 3.4 ms is the per-group activation upload, output download, driver dispatch and wait; the
remaining ~6.0 ms is the CPU attention/norm/sampling that the task keeps on the host.

**What closed the gap.** The earlier 61 tok/s measurement was before two changes: the single-row
attention head loop was parallelized (which also raised the CPU session from 43 to 55 tok/s), and
q/k/v plus gate/up were concatenated into one FP32 device matrix per group, so each group is one
large cuBLAS GEMV rather than three or two. The remaining headroom is the 97 group calls and the
host attention/norm work, not the hardware; `--workers 32` measured better than the default 128
on this host, so the worker count should be tuned with the benchmark before choosing a serving
configuration.

### Numerical contract and correctness

The fast path is FP32 weights and cuBLAS accumulation, not `quant.BlockCodec.DotRow`'s order.
`TestGPUFastMatchesCPUOnRealModel` compares the real Qwen logits against the CPU session: prefill
max absolute difference 2.1e-5 (relative 1.7e-5), eight decode steps max absolute 4.2e-5, and the
greedy token sequence identical. The test fails above a 1e-3 relative tolerance; the exact path's
`TestGPUQuantizedMatchesCPUOnRealModel` still compares bit for bit and is unchanged.

Lifecycle reuses the existing worker/context: the cuBLAS handle and the FP32 copies are created
on the GPU worker goroutine, and `Model.Close`/`Engine.Close` destroy the handle and buffers
before the CUDA context. There is no separate fast-path context. The binding loads
`libcublas.so.12` from the host, which the distroless image does not ship; only libcuda comes in
through the NVIDIA container runtime, so `--gpu-fast` in a container needs the toolkit library
mounted or a CUDA-based derived image.

**Decision.** Keep the exact row-dot path as the default and `--gpu-fast` as an explicit,
non-bit-exact opt-in. Phase A proves the hardware is not the limit; Phase B reached 87.55 tok/s
at 128 workers and 92.25 at 32 with 2.35 GiB of device weights, so the 86 target is met without
a GPU attention kernel. The remaining work is transfer/launch tuning (pinned or async copies)
and, if the target moves again, a device attention kernel.

## Parallel single-stream attention

The fast path's Phase B left ~8.5 ms/token of CPU work around the projections; the largest
independent piece is the per-head attention loop, which ran one head after another. A decode step
has one position but 14 heads on Qwen2.5-0.5B, and each head reads the same q row and
keys/values, writes a disjoint output slice, and needs only its own score buffer. The head loop
is now parallel for `n == 1`; the CPU batches of two or more keep the serial per-sequence loop.

The buffers are allocated once per decode batch, not per layer: `decodeBatch.headScores` holds one
`ContextLen` vector per head. `ensureHeadScores` also covers a batch that was first used for n > 1
and is later reused for one sequence. Errors from the head workers are collected under a mutex
(the `attErr` pattern the prefill path already uses), and every worker runs the same `attend` in
the same order with its own buffers, so the result is bit-identical to the serial loop.

`m.run.Parallel(cfg.Heads, ...)` uses `min(workers, heads)` participants; with `--workers 1` it is
the old serial loop. The unexported `serialAttention` option (test/benchmark only) measures that
difference without changing arithmetic.

### Measurements

Qwen2.5-0.5B Q4_0 single-stream DecodeStep, 2 s x 3, host load average 11.0, workers 128:

```sh
MODEL=/tmp/qwen2.5-0.5b-instruct-q4_0.gguf ORBIX_CUDA_DEVICE=1 ORBIX_BENCH_WORKERS=128 \
  go test -run '^$' -bench 'BenchmarkDecodeStepQuantized/(quantized|quantized-gpu|quantized-gpu-fast|quantized-gpu-fast-serial|quantized-gpu-fast-session|quantized-gpu-fast-serial-session)/workers=128' \
  -benchtime=2s -count=3 ./internal/llama/
```

| path                                  | tok/s, three runs                 | median | ms/token                          |
| ------------------------------------- | --------------------------------- | ------ | --------------------------------- |
| CPU session                           | 55.44, 54.82, 55.43               | 55.43  | 18.04, 18.24, 18.04               |
| GPU exact, output only                | 63.46, 65.76, 63.32               | 63.46  | 15.76, 15.21, 15.79               |
| gpu-fast, serial heads, session off   | 66.46, 62.34, 66.42               | 66.42  | 15.05, 16.04, 15.06               |
| gpu-fast, parallel heads, session off | 76.32, 74.56, 75.85               | 75.85  | 13.10, 13.41, 13.18               |
| gpu-fast, parallel heads, session on  | 79.04, 76.82, 80.69               | 79.04  | 12.65, 13.02, 12.39               |
| gpu-fast, parallel + merged, 128      | 85.26, 87.70, 87.55               | 87.55  | 11.73, 11.40, 11.42               |
| gpu-fast, parallel + merged, 32       | 91.67, 92.25, 92.77, 93.68, 90.61 | 92.25  | 10.91, 10.84, 10.78, 10.68, 11.04 |
| gpu-fast, serial heads, session on    | 56.09, 53.98, 54.61               | 54.61  | 17.83, 18.53, 18.31               |

Parallel heads raise the fast path from 66.4 to 75.9 tok/s at the median (15.06 to 13.18 ms), and
also raise the CPU session from 43.3 to 55.4 tok/s and the output-only path from 50.7 to 63.5 --
the loop is shared, so all three benefit. The fast path's CPU residual (total minus the reported
device time) fell from about 8.9 ms to about 6.9 ms per token; that is the 8.5 ms bucket the
previous section identified, and roughly 2 ms of it was the serial attention loop. The merged
q/k/v and gate/up weight groups then take it to **87.55 tok/s at 128 workers and 92.25 at 32**
(the 32-worker arm is five runs; the others three), which clears the 86 target.

Session on/off is not a reliable win: the 2 s x 3 set favored on (79.04 vs 75.85), while a
five-run repeat gave medians 78.19 for off and 77.14 for on. The difference is inside the host
noise, and the fast path issues no qmat CPU jobs, so the default stays off; the unexported
`gpuFastSession` switch remains for the comparison. The worker-count effect is real on this host:
32 workers are consistently faster than 128 because the host-side norm/sampling and copy staging
are small, latency-bound pieces.

### Remaining bottleneck

The parallel head loop removes the largest serial CPU section but not the rest of the CPU bucket:
norm, RoPE, KV append, SiLU, residual adds and sampling still run per token, and the fast path
still makes 97 grouped device calls (one GEMV per group after the concatenation), about 5.1 ms of
copies/dispatch/wait on top of the 1.7 ms of kernels. The target is met; further work would be
pinned/async transfers, a GPU attention kernel, or moving norm/SiLU to the device, all of which
change the numeric or CPU contract.

Correctness: the existing CPU and exact GPU tests still compare bit for bit, including
`TestDecodeStepMatchesForward` and `TestGPUQuantizedMatchesCPUOnRealModel`; the fast path's
`TestGPUFastMatchesCPUOnRealModel` remains at max absolute logit difference 4.2e-5 with identical
greedy tokens. A `-race` run over the decode/forward tests passes, and race detection is what
covers the new concurrent `attend` calls.

## Merged projection groups and pinned staging

Task-33 raised the fast path to 79 tok/s but left two costs visible in the counters: the qkv and
gate/up groups each issued one cuBLAS GEMV per component (three and two), and every group's
activation upload and output download went through pageable memory with a context
synchronization. Task-34 removed both.

At upload time, `UploadFastGroup` dequantizes each group's matrices into one contiguous FP32
device matrix, concatenating their rows; `FastGroupMatVec` issues **one** GEMV for the whole group
and splits the downloaded output back into q/k/v or gate/up. o, down and lm_head stay single
matrices. A token now makes 97 groups and 97 kernels instead of 97 groups and 169 kernels. The
fast path also runs its copies on a dedicated CUDA stream with page-locked host buffers:
`CopyToAsync` for the activation, `Sgemv` on the stream, `CopyFromAsync` for the output, then one
stream synchronization per group. The cuBLAS handle is bound to that stream.

Unlike task-33's fast path, the fast session now stays enabled by default: with the projection
work gone from the CPU, the session's job is to dispatch the 14 parallel attention heads, and it
measures faster than spawning a group per layer. `gpuFastSessionOff` is the unexported comparison
switch.

### Measurements

Qwen2.5-0.5B Q4_0 single-stream DecodeStep, 2 s x 3 and 2 s x 5, host load average 5-13,
`ORBIX_BENCH_WORKERS=32`:

| run        | tok/s, three/five values                 | median |
| ---------- | ---------------------------------------- | ------ |
| 2 s x 3    | 92.72, 93.19, 91.12                      | 92.72  |
| 2 s x 5    | 91.67, 92.25, 92.77, 93.68, 90.61        | 92.25  |

The target of 86 tok/s is met in both runs. The same path measured 87.16, 84.47 and 83.23 tok/s
(median 84.47) at `ORBIX_BENCH_WORKERS=128`; the worker count matters because the session may
occupy up to half the Ps, and the fast path's CPU work is 14 attention heads, not 128 rows of
matmul. `--workers 32` is the measured setting for `--gpu-fast`; the existing CPU session still
wants the larger fan-out for its projections. The device time is 4.9-5.7 ms/token and the reported
kernel count is 12417 per 128 tokens, exactly 97 per token.

At workers=32 the CPU session alone measures 38.9-40.1 tok/s, so the fast path is about 2.3x that
session; against the 55.4 tok/s CPU session at workers=128 it is about 1.7x. The 86 target was
defined against the earlier 43 tok/s CPU session; it is met as a fixed number, and the worker
tuning is why both baselines moved.

Correctness is unchanged: `TestGPUFastMatchesCPUOnRealModel` still has max absolute logit
difference 4.4e-5 with identical greedy tokens (the FP32 accumulation order is the only
difference); the exact row-dot path remains bit-identical. The merged group layout is validated
by the same real-model test, which exercises q/k/v and gate/up through the concatenated buffers.

The remaining CPU cost is the attention itself, normalization, SiLU, residual and sampling. The
next step, if the target moves again, is to keep q/k/v and attention on the device (device KV
cache plus decode-attention kernel), which is a separate change and does not affect this
bit-exactness contract.

## Device KV cache and decode attention

The merged-GEMV fast path still sent qkv to the host, ran RoPE and attention on the CPU, and sent
the attention output back for o. Task-35 keeps that segment on the device: a single sequence's KV cache lives in device memory, qkv and o stay device-resident, and four PTX kernels do
the bias, RoPE, KV append and decode attention. A CPU prefill still uploads its cache once after
`Prefill`; the GPUFull path prefills on the device instead. A prefix-indexed cache uploads its
adopted whole host blocks into the device slot and runs the suffix on the device, writing the new
positions back into fresh host blocks.

Layouts and kernels:

- `qkv_bias`: q/k/v bias on the concatenated `[qdim | kvdim | kvdim]` qkv output.
- `rope_qk`: the same NEOX/adjacent pairing as `rope.apply`, one thread per dimension pair.
- `kv_append`: copies the new k/v into `[kvHead][maxPos][headDim]` device caches.
- `attention_decode`: one block per head; scores, max/sum softmax and weighted value sum in
  float32, with the 1/sqrt(headDim) scale the CPU `attnParams` applies.

The device path is exposed as `--gpu-full` on `serve` and `bench`, with the exported
`llama.Options.GPUFull` / `engine.Options.GPUFull` underneath. It requires `--gpu-fast` and
`--gpu-device` (or `--gpu-devices` with a parallel mode); EP accepts it too, with rank 0 owning
the device attention/KV and its expert FFN on the owner ranks. It supports up to eight live
sequences, and `orbix model inspect --gpu` lists the model features each mode refuses (see
[CLI](cli.md#cli-reference)); each cache gets a device KV slot, the CPU
prefill cache is uploaded once per slot, and the device cache appends during decode. qmat exposes
`InitDeviceAttention` and `UploadDeviceKV` on its worker; the whole-layer path drives the
attention kernels inside it, and EP uses the per-layer
`DeviceAttentionPrefillLayer`/`DeviceAttentionForwardLayer`/`DeviceAttentionForwardBatchLayer`
entries on a `SkipFFN` state. (The earlier single-layer `DeviceAttention` helper was removed; the
batch and prefill entries replace it.) Attention output is downloaded once per layer, then the
existing CPU post-norm/residual runs.

Correctness: `TestGPUDeviceAttentionMatchesFast` loads the same Qwen2.5-0.5B checkpoint twice --
fast with CPU attention and fast with device attention -- and compares eight decoded logits. The
maximum absolute logit difference measured 9.8e-6 (relative 8.9e-6), with identical greedy
tokens; `TestAttentionKernels` checks the four kernels against a CPU reference before llama uses
them. The exact and CPU paths are untouched.

### Measurements

Qwen2.5-0.5B Q4_0 single-stream DecodeStep, 2 s x 3, `ORBIX_BENCH_WORKERS=32`, host load 5-13:

| path                        | tok/s, three runs   | median | ms/token    | device ms/token |
| --------------------------- | ------------------- | ------ | ----------- | --------------- |
| gpu-fast (CPU attention)    | 91.44, 88.70, 91.64 | 91.44  | 10.94-11.27 | 5.29-5.92       |
| gpu-fast + device attention | 109.7, 108.1, 105.9 | 108.1  | 9.12-9.45   | 5.39-5.61       |

The device path is about 18% faster and removes the CPU attention segment, but the **120 tok/s
target is not met**: 120 tok/s is 8.33 ms, and the median path spends 5.56 ms on the device plus
about 3.5 ms on the CPU. The device arm's counters read 73 calls and 193 kernel launches per
token (24 device-attention layers plus the FFN/lm_head groups), against 97/97 for the fast path.
The device KV cache at a 32k context is about 805 MiB per sequence (24 layers x 2 KV heads x
32768 positions x 64 values x 4 bytes x K and V). The remaining CPU work is the per-layer
RMSNorm, SiLU, residual adds and sampling; the FFN gate/up and down projections still round-trip
to the host. The device attention
kernels themselves are not the bottleneck (the qkv/o host round-trip was removed; the device time
is slightly above the CPU-attention fast path because the four kernels and the KV append are added
while the qkv download is removed).

The next stage the task names is the FFN: keep gate/up, SiLU/mul, down and the residual in one
device segment. That removes two host synchronizations per layer and the CPU SiLU, which is the
remaining ~3 ms; it is not part of this task.

## Device FFN segment

The device-attention path still sent the feed-forward inputs and outputs across the host: gate/up
downloaded 2*ffn values, the CPU ran SiLU/mul, the result was uploaded for down, and the down
output was downloaded again. Task-36 keeps that segment on the device. A new `silu_mul` kernel
transforms the `[gate | up]` buffer in place, down reads the transformed device buffer, and only
the down output is downloaded. The caller still performs the per-layer RMSNorm, residual and post
norm on the CPU; that is deliberate -- this stage removes the two FFN host round-trips and the
CPU activation, not the remaining normalizations.

The device FFN segment historically used a single-layer `qmat.DeviceFFN` helper sharing the fast
stream, pinned input, device output buffer and cuBLAS handle; `DeviceAttentionLayer` carries
`GateUp` and `Down`, and `DeviceAttentionConfig` carries `FFN`. That helper has since been
removed in favour of the whole-layer/batch entries; the llama branch still runs the FFN after
`ffnNorm` and before the post-norm/residual, so a numerical difference can only come from the
device SiLU/down segment.

### Measurements

Qwen2.5-0.5B Q4_0 single-stream DecodeStep, 2 s x 3, `ORBIX_BENCH_WORKERS=32`:

| path                          | tok/s, three runs   | median    | ms/token  | device ms/token |
| ----------------------------- | ------------------- | --------- | --------- | --------------- |
| device attention, FFN on CPU  | 109.7, 108.1, 105.9 | 108.1     | 9.12-9.45 | 5.39-5.61       |
| device attention + device FFN | 167.9, 173.3, 153.5 | **167.9** | 5.77-6.52 | 4.45-4.94       |

Both targets are met: the median is above 150 tok/s, and the worst sample is 153.5. The device
arm reports 49 calls and 217 kernel launches per token (24 device-attention segments, 24 device
FFN segments and the vocabulary projection), against 73/193 for device attention alone and 97/97
for the host-FFN fast path. The CPU residual is about 1.4 ms/token, mostly the two RMSNorms,
residual adds and sampling; the device segment is 4.45-4.94 ms.

Correctness: with the device FFN enabled, `TestGPUDeviceAttentionMatchesFast` still compares
eight decoded logits against the CPU-attention fast path: max absolute difference 8.2e-6,
relative 7.7e-6, identical greedy tokens. `TestSiLUMulKernel` checks the activation against the
same expression on the CPU; `TestAttentionKernels` covers the attention path, and
`TestAttentionSoftcapKernel` plus `TestGPUFullAttentionSoftcapFixture` /
`TestExpertParallelGPUFullSoftcapFixture` cover the `tanh(score/cap)*cap` score cap the CPU path
applies, and `TestAttentionWindowKernel` covers the decode sliding-window mask. The gemma2
fixtures `TestGPUFullPostNormsFixture`, `TestExpertParallelGPUFullPostNormsFixture` and
`TestParallelPostNormsFixtures` cover post-norms, sliding windows and the GELU gate against the
CPU reference. The exact row-dot and CPU paths are unchanged.

The device path is available to users as `serve --gpu-fast --gpu-full --gpu-device N` and the same
flags on `bench`; both print a `gpu-full:` banner line after the `gpu fast:` weights line. It
remains non-bit-exact; the model-feature gate is listed by `orbix model inspect --gpu`. The
measured 167.9 tok/s median is the whole user-visible path, not the unexported test hook.

The next step, if the target moves again, is the whole-layer device path: keep the hidden row on
the device across attention and FFN, add RMSNorm and residual kernels, and download only logits.
That would remove the remaining ~1.4 ms CPU residual and the per-layer norm copies; it was not
needed to reach 150 tok/s and is a larger change to the numeric and buffer ownership contract.

## GPU batch decode

`--gpu-full` now supports more than one live sequence. Each cache is assigned one of eight device
KV slots (`Model.deviceSlotFor`); a CPU prefill uploads that cache's K/V into its slot once, while
the GPU prefill writes it directly, and the engine returns the slot from `finish` so the next
request can use it. The decode path loops
the batch rows through the existing device attention and FFN segments; the CPU cache is kept
complete by appending the rotated K/V that the device attention returns, so a later CPU-path
fallback sees the same positions. Slot exhaustion past eight live sequences is an explicit error
rather than a silent CPU fallback.

This is a functional batch path, not yet a single batched GEMM: the qkv/o/FFN projections still
issue one cuBLAS GEMV per row on the same stream, which is why the aggregate gain is about 2.4x
rather than the batch-8 arithmetic limit. The attention/FFN kernels are also launched per row.
The next optimization is a row-major GEMM (a transpose kernel around `cublasGemmEx`) and batched
attention blocks.

### Correctness

`TestGPUFullBatchMatchesFast` loads the same Qwen2.5-0.5B checkpoint twice and compares every
sequence's logits for batches of 2, 4 and 8 over eight decoded steps against the fast CPU
attention reference. All sequences stay inside the 1e-3 relative fast-path tolerance and keep the
same greedy tokens. Single-stream `TestGPUDeviceAttentionMatchesFast` still passes at max
absolute 8.2e-6, and the slot-release path is exercised by the server smoke below.

### Performance

Qwen2.5-0.5B Q4_0, `ORBIX_BENCH_WORKERS=32`, 2 s x 3 for batch 8 and 1 s snapshots for 2/4:

| batch | CPU session, tok/s  | GPUFull, tok/s          | GPUFull / CPU | GPUFull ms/token | device ms/token  |
| ----- | ------------------- | ----------------------- | ------------- | ---------------- | ---------------- |
| 2     | 27.68               | 97.90                   | 3.54x         | 10.21            | 4.18             |
| 4     | 35.45               | 105.6                   | 2.98x         | 9.47             | 4.11             |
| 8     | 50.43, 50.85, 51.48 | **119.2, 123.4, 127.8** | **2.43x**     | 8.39, 8.11, 7.82 | 4.22, 4.19, 4.12 |

The batch-8 target was 2x the CPU session; the measured median is 123.4 vs 50.85 tok/s, or
2.43x, so it is met. The batch-8 arm reports 49 calls and 217 kernel launches per token (24
device-attention segments, 24 device-FFN segments and the vocabulary projection), the same shape
as the single-stream device path. Single-stream GPUFull measured 158.3, 166.9 and 173.5 tok/s
(median 166.9) after the slot change, inside the previous 153.5-173.3 range, so there is no
single-stream regression.

Server smoke: `serve --gpu-device 2 --gpu-fast --gpu-full --max-active 8 --workers 32`, two
rounds of eight concurrent completions, returned 16/16 HTTP 200 and shut down cleanly; the
engine released each sequence's slot between rounds, so the second round did not hit the
eight-slot limit.

## Whole-layer device forward

The device batch path still spent time uploading a normalized hidden row and downloading the
attention and FFN outputs for every layer. Task-39 keeps the hidden row resident on the device for
the whole token: `rmsnorm` and `residual_add` kernels join the attention/FFN kernels, and
`qmat.DeviceForward` runs attnNorm → qkv/o → attention → residual → ffnNorm → gate/up → SiLU →
down → residual for every layer, then the final norm and lm_head, returning logits. The CPU
supplies only the embedding row, uploads the per-layer RoPE rows once per token, and samples the
downloaded logits.

The kernels are the same PTX image: `rmsnorm` reduces one row in a 256-thread block,
`residual_add` is elementwise, and the existing `qkv_bias`/`rope_qk`/`kv_append`/
`attention_decode`/`silu_mul` are reused. `DeviceAttentionConfig` now carries the output norm,
lm_head and epsilon; each layer carries its two norm weights. The whole-layer path is what
`--gpu-full` runs; the older per-layer device methods remain as internal building blocks.

A GPUFull model no longer mirrors decode K/V into the CPU cache: every decode goes through the
device forward, so there is no CPU fallback for a GPUFull sequence. Prefill runs on the device;
a prefix-indexed cache uploads its adopted whole host blocks into the slot first and writes only
the new positions back into fresh host blocks.

### Correctness

`TestGPUDeviceAttentionMatchesFast` now exercises the whole-layer path: max absolute logit
difference 9.1e-6, relative 9.1e-6, identical greedy tokens. `TestGPUFullBatchMatchesFast` still
passes batches 2, 4 and 8, and `TestRMSNormResidualKernels` checks the two new kernels against
their CPU expressions. The exact row-dot and CPU paths are unchanged.

### Performance

Qwen2.5-0.5B Q4_0, `ORBIX_BENCH_WORKERS=32`, 2 s x 3:

| path                      | tok/s, three runs   | median    | ms/token  | device ms/token |
| ------------------------- | ------------------- | --------- | --------- | --------------- |
| single-stream whole-layer | 279.2, 290.1, 285.9 | **285.9** | 3.45-3.50 | 3.38-3.51       |
| batch 8 whole-layer       | 309.8, 307.1, 314.7 | **309.8** | 3.18-3.26 | 3.05-3.14       |

The single-stream target was 180-200 tok/s and the batch-8 target was at least 150; both are
exceeded. The whole-layer arm reports one call per token and 314 kernel launches per token (13 kernels per
layer -- two RMSNorms, two residuals, qkv/gate-up/down GEMVs and the attention kernels -- plus the
final norm and lm_head); the CPU residual is just the logits download and sampling. Server smoke with
`--gpu-fast --gpu-full --max-active 8` returned 16/16 HTTP 200 across two concurrent rounds.

This is still a per-sequence device forward for a batch: eight sequences are looped on the device
stream, which is why the batch-8 aggregate is close to the single-stream rate rather than eight
times it. The next step is one batched GEMM + batched attention launch per layer.

## GPU batched prefill

`--gpu-full` now prefills a single sequence on the device as well. `qmat.DevicePrefill` uploads
the embedded rows once, runs every layer's RMSNorm, q/k/v GEMM, bias, batch RoPE, KV append,
causal prefill attention, o GEMM, residual, FFN, residual, and finally the last row's final norm
and lm_head. The projection weights stay resident; the hidden rows and KV never return to the
host, and only the final token's logits are downloaded. The rows>1 projections use cuBLAS
`GemmEx`; the causal attention is the new PTX `attention_prefill` kernel (one block per query head,
static 32-key tiles, online softmax). The CPU prefill is still the fallback and the reference for
the exact/CPU path; PP, TP and DCP have their own device prefill entry points, described in their
sections below and in [Tensor parallel](#tensor-parallel).

| prompt | CPU prefill             | GPU prefill              | ratio |
| ------ | ----------------------- | ------------------------ | ----- |
| 512    | 3.76 s                  | 72 ms                    | 52.3x |
| 1,024  | 9.66 s                  | 191 ms                   | 50.5x |
| 4,096  | 69.4 s                  | **774 ms**               | 89.7x |
| 8,192  | 215 s (earlier CPU run) | 8.15 s (earlier kernel)  | 26.4x |

The 4k target of 1.5 s is met with margin. These are the prefill call alone on one A100
(2026-12-14, load average 21), with the CPU reference built from the same Qwen2.5-0.5B Q4_0
checkpoint; `MODEL=... go test -count=1 -run TestGPUFullPrefillLongPrompt -v ./internal/llama`
produced the 512/1k/4k rows. The 8,192 row predates the FlashAttention kernel rewrite and was not
re-measured. The implementation keeps one GEMM per projection and one attention pass per layer;
at 4k the remaining cost is the prefill attention kernel plus the cuBLAS projections, not host
transfers. No per-kernel event breakdown was recorded; the total is the reported number.
Blackwell/tensor-core paths are not used.

### Profiling and attention optimization

`ORBIX_PREFILL_PROFILE=1` wraps `qmat.DevicePrefill` in CUDA events and prints per-stage totals.
After the FlashAttention-style rewrite, a 4,096-token run profiled at **820 ms**:

| stage        | ms  | share     |
| ------------ | --- | --------- |
| attention    | 577 | **70.4%** |
| gate/up GEMM | 109 | 13.2%     |
| down GEMM    | 56  | 6.8%      |
| qkv GEMM     | 54  | 6.6%      |
| other stages | ~22 | ~2.7%     |

The new kernel is `attention_prefill`: one block per 16-query tile and head, 32-key K/V tiles
staged once for the whole query tile, online softmax per query in shared memory, and float4
score/accumulator loads (64-wide heads use 16 of the 32 accumulator groups per query, and
128-wide heads use all 32). The previous per-query/head block spent 1.93 s in attention; the Q16
tile brought that to 0.47-0.58 s and the total from 2.15 s to 0.82-0.92 s. Larger Q tiles (32),
larger K tiles (64/128), a 128-thread block, and a scalar 4-query warp variant were measured and
either were slower or failed the logit check; the Q16 x 32 x float4 configuration is the retained
one. The shared-memory tiles were later widened from 64 to 128 head dims so Llama/Qwen3-style
128-wide heads can prefill on the device too. FP32 throughout; TF32 remains off because the
earlier trial exceeded the 1e-3 tolerance.

The 4k target below 1.5 s is met (0.86 s wall). Attention is still the largest single stage, but
the remaining time is split across four GEMMs and the attention kernel rather than one
pathological block.

### PP4 prefill

`DevicePrefillHidden` gives a non-final PP stage the same batched prefill path while returning the
full hidden rows to the host. PP4 uses it stage by stage; the last stage uses the normal
DevicePrefill for logits. This is a single-sequence pipeline, so the stages run serially and the
hidden rows cross the host between every pair.

| prompt | CPU     | PP4 prefill | ratio |
| ------ | ------- | ----------- | ----- |
| 32     | 0.30 s  | 66 ms       | 4.5x  |
| 512    | 3.84 s  | 100 ms      | 38x   |
| 1,024  | 8.65 s  | 338 ms      | 26x   |
| 4,096  | 63.8 s  | 2.42 s      | 26x   |
| 8,192  | 205.6 s | 8.50 s      | 24x   |

PP4 is correct (logits and eight decode steps against CPU in `TestPipelineParallelPrefill`) but
is slightly slower than single-device GPU prefill at 4k/8k (1.11 vs 0.86, 2.46 vs 2.19): each
stage's local KV is filled, but the hidden rows travel through host memory between four serially
executed stages, and the last stage carries the lm_head. There is no pipeline overlap for a
single sequence. TP and DCP also prefill on the device now; see
[Tensor parallel](#tensor-parallel) and
[DCP prefill with FlashAttention](#dcp-prefill-with-flashattention). Their per-rank KV is written
during prefill, so the KV upload path is only reached by the CPU fallback.

Limitations: single sequence, head dimension <=128 and divisible by four, causal prefill only
(per-layer sliding windows are applied as a mask), no overlap for PP4, and the attention kernel
remains the dominant single stage. A cache with a host prefix index uploads its adopted whole
blocks into the device slot, prefills the suffix on the device, and writes the new positions back
into fresh host blocks without modifying the shared blocks (see the `--prefix-cache` note in
[Configuration](configuration.md)). The batched GEMM and prefill attention are additive to the
existing exact/CPU paths; a device failure returns an error rather than silently changing
numerics.

## Pipeline parallel

`--gpu-devices 4,5,6,7 --parallel pp` splits the transformer layers into contiguous stages, one
CUDA context per stage. Each stage uploads only its layer range's fast projections and owns only
that range's device KV slots; the last stage also owns the final norm and lm_head. Prefill runs on
the device too: `DevicePrefillHidden` executes each stage's local layers and returns the hidden
rows, and every stage writes its own local KV. A prefix-indexed cache uploads its adopted whole
blocks into each stage's slot, runs the suffix on the device, and writes the new positions back
into fresh host blocks. Decode sends the hidden row through host memory between
stages and downloads logits only at the last one.

Batch decode for n > 1 runs one `DeviceForwardBatch` per stage over the whole batch, then hands
the hidden rows to the next stage through host memory; a single sequence runs the stages in order
with `DeviceForward`. There is no cross-stage overlap: each stage's qmat worker finishes the batch
before the next stage starts, and the only sequence-level overlap the earlier per-sequence
goroutine path provided was removed together with that dead path.

### Correctness and memory

`TestPipelineParallelMatchesSingle` (real Qwen2.5-0.5B, 8 decode steps) compares PP2 and PP4
against a single-device whole-layer reference; both pass every sequence's logits within the
fast-path tolerance and keep the same greedy tokens. The stage ranges were `[[0,12],[12,24]]` for
PP2 and six-layer ranges for PP4, with no gap or overlap.
`TestPipelineParallelBatchMatchesSingle` repeats the comparison for eight sequences through PP4,
and `TestPipelineParallelBatch2And4MatchSingle` covers batches 2 and 4; all per-sequence logits
and greedy tokens agree.

Fast-weight upload per stage for PP4: **341.2, 341.2, 341.2, 860.6 MiB** (the last stage carries
the 151936-row lm_head). At `--max-active 8`, `nvidia-smi` while serving showed **2335, 2335,
2335, 2855 MiB** per GPU, including the eight KV slots (about 1.6 GiB of KV per six-layer stage)
and context. The total fast weight footprint is 1884 MiB versus roughly 2.5 GiB for the
single-device whole-layer path, which also keeps the token embedding resident; PP does not upload
the embedding because the CPU still embeds the token.

### Performance

Qwen2.5-0.5B Q4_0, `-benchtime=2s -count=3`, two rounds on idle 8xA100 (commit `d266ff6`), with
`BenchmarkPipelineParallel` (batch 1 and 8). Each value is a round median; records
`pp-b1-r1`, `pp-b1-r2`, `pp-b8-r1`, `pp-b8-r2`:

| path | batch 1 tok/s (r1/r2) | batch 8 tok/s (r1/r2) |
| ---- | --------------------- | --------------------- |
| PP1  | 281.6 / 289.3         | 1149.0 / 1164.0       |
| PP2  | 279.9 / 282.0         | 1066.0 / 1057.0       |
| PP4  | 248.8 / 250.2         | 1007.0 / 981.8        |
| PP8  | 228.4 / 230.1         | 964.4 / 903.7         |

The earlier PP table (single device 307.1, PP4 647.7 at batch 8) predates the batched GPUFull and
batched per-stage forward changes and is retired. On the current path PP1 is the fastest arm at
both batch sizes; PP2/PP4/PP8 trade stage parallelism for one host round trip per stage, and the
single-device batched whole-layer forward already removes the per-layer dispatch that PP used to
divide. PP remains useful for fitting weights and KV across cards, not as a throughput win for
this model. A single sequence pays the serial stage chain (PP4 248.8 vs PP1 281.6 tok/s).

CLI smoke: `serve --gpu-devices 4,5,6,7 --parallel pp --gpu-fast --gpu-full --max-active 8`
answered two rounds of eight concurrent completions with 16/16 HTTP 200 and shut down cleanly;
the banner prints the stage range and fast-weight figure for each device.

Limitations: batch decode runs one batched forward per stage with no cross-stage overlap; stages
communicate through host memory, not P2P; each stage owns eight device KV slots; a prefix-indexed
cache uploads adopted whole blocks per stage and runs the suffix on the device; and the exact/CPU
paths remain the default. A true P2P ring and a stage scheduler that can fill the last layer with
partial micro-batches are the next steps, not more layer splitting.

## Tensor parallel

Tensor parallel is complete through the attention-head split. With NCCL the q heads are split
7/7 for TP2 and 4/3/4/3 for TP4 (each GQA group's 7 q heads split 4+3, so every rank's heads
attend one KV head and the rank keeps only that KV head); without NCCL the q heads stay evenly
split 4/4/3/3 and KV plus k/v projections are replicated. A rank projects only its local q rows,
runs attention for its local heads against its local KV, and multiplies by the o columns
belonging to those heads. The FFN is split by rows (gate/up) and columns (down).

The TP ranks now share an NCCL communicator (`internal/nccl`, purego over `libnccl.so.2`). A
local attention partial is all-reduced **in place on the device**, the residual is added on the
device, then the local FFN runs and its partial is all-reduced and residually added the same way.
The hidden row never comes back to the host between layers; only the embedding upload at the
start of a token and the final logits download cross PCIe. There are two NCCL collectives per
layer, one for attention and one for FFN. Norms, residuals, KV and the intermediate hidden are
replicated; q/o and the FFN are sharded.

`qmat.DeviceTPTokenNCCL` queues a whole token -- every layer's attention, o all-reduce, residual,
FFN, FFN all-reduce and residual -- in one dispatch, after uploading that token's rope rows once
into the whole-layer device table. Rank 0 finishes with the norm/lm_head and one synchronization;
the other ranks synchronize once so their pinned upload buffers are reusable. The layer-by-layer
calls this replaced paid a dispatch and a stream synchronization per phase, 48 of each per token
on this model; the measurements below show that host-side cost was the dominant single-stream
penalty, not the collective payload.

For a batch, `qmat.DeviceTPTokensNCCL` moves the collectives outside the sequence loop: each layer
computes every sequence's local attention partial into one `[n,hidden]` buffer, all-reduces that
buffer once, applies the residuals, then runs every sequence's local FFN into the same buffer and
all-reduces once. A batch step pays two collectives per layer instead of two per sequence, and
the payload grows from `hidden` to `n*hidden` floats.

NCCL uses the CUDA primary context, so the TP qmat workers open the primary context
(`OpenGPUPrimary`) while the single-device and PP paths keep their explicit contexts. If
`libnccl.so.2` is unavailable the TP path falls back to the host all-reduce and the banner says
so; the fallback is also what CI without NCCL uses.

`--gpu-devices 4,5,6,7 --parallel tp` (or TP2) selects it; it requires `--gpu-fast` and
`--gpu-full`, and is exclusive with `--gpu-device`. `qmat.DeviceTPTokensNCCL` runs a step (one
sequence or a batch); `attention_decode` takes a q-head start so a rank's local heads map to the
correct GQA KV head.

### Correctness

`TestTensorParallelMatchesSingle` checks TP2/TP4 against the single-device whole-layer reference
for eight decode steps; all logits are within the fast-path tolerance and every greedy token
agrees. `TestTensorParallelBatchMatchesSingle` repeats the comparison for eight sequences through
TP4, and `TestTensorParallelBatch2MatchesSingle` covers both TP2 and TP4 with a batch of two.
`TestTensorParallelBatchPositions` decodes a 3-token and a 5-token sequence together, so the
per-sequence position and rope-row selectors are exercised rather than every row entering a step
at the same position.
`TestTensorParallelPrefillLongPrompt` covers prefill at 64/512/4,096 tokens (below). The tests
also assert the head splits are 7/7 and 4/3/4/3 when KV is sharded. The `-race` sampling and
the Close/release paths
pass, including repeated model construction on the primary context.

`TestTensorParallelFixture` runs TP2/TP4 against the single-device path on a synthetic Q8_0
fixture (96 hidden, 6 q heads, 2 KV heads, 128-wide FFN), so the parallel paths stay testable
without a real checkpoint. Its 6/2 head split makes rank 1 of TP4 cover both KV heads, which is
the qHeadStart case a 7/7 TP2 split cannot reach.

### Memory

Fast weights per rank for TP4: **481.6, 471.1, 481.6, 471.1 MiB** (q heads 4/3/4/3 and one
lm_head vocabulary slice each); total about 1.9 GiB, down from ~2.5 GiB in the single-device
whole-layer path. At `--max-active 8`, `nvidia-smi` showed **4409, 4387, 4409, 4387 MiB** with
KV sharded; before the KV split the same setup measured 7485, 7485, 7477, 7477 MiB because the
eight-slot KV cache was replicated (6.4 GiB per rank). NCCL and primary-context buffers still
add a few hundred MiB per card.

### Performance

Qwen2.5-0.5B Q4_0, one host and session, `go test -run '^$' -bench '^BenchmarkTensorParallel$'
-benchtime=1x -count=3` with `ORBIX_PP_DEVICES=4,5,6,7` and `ORBIX_BENCH_BATCH` 1 or 8. Each cell
is the median of three runs; the single-device row was re-measured at every stage. The stages are
the per-layer dispatch/synchronize path (`0032ccf`), the fused token (`5f18dff`), the batch
collectives, and the batched final norm/lm_head; load average ranged from 5 to 44 across the runs.

| stage          | batch | single | TP2   | TP4   |
| -------------- | ----- | ------ | ----- | ----- |
| per-layer      | 1     | 282.9  | 142.2 | 116.1 |
| fused token    | 1     | 279.4  | 269.3 | 259.9 |
| batch collect  | 1     | 283.8  | 266.3 | 254.0 |
| per-layer      | 8     | 315.7  | 157.7 | 129.7 |
| fused token    | 8     | 320.5  | 301.7 | 296.9 |
| batch collect  | 8     | 315.9  | 397.5 | 408.1 |
| batched final  | 8     | 309.6  | 414.2 | 423.7 |
| sharded final  | 1     | 294.0  | 299.8 | 290.4 |
| sharded final  | 8     | 317.7  | 450.8 | 467.0 |
| kv shard       | 1     | 286.8  | 298.1 | 290.6 |
| kv shard       | 8     | 315.0  | 441.5 | 420.3 |

The fused-token stage removed 48 dispatches and 48 stream synchronizations per token and
preloaded the rope rows, lifting single-stream TP by 1.9x (TP2) and 2.2x (TP4) to within 3.6-7%
of one device. The batch stage then moved the collectives out of the sequence loop: at batch 8 a
step issues 48 all-reduces (two per layer) instead of 384, with each payload eight times larger.
TP2 rose from 301.7 to 397.5 tok/s and TP4 from 296.9 to 408.1, which is 1.26x and 1.29x faster
than the 315.9 tok/s single device — the first configuration in which TP beats one card. Batch 1
is unchanged within noise (266.3 and 254.0 against 283.8).

The batched-final stage then removed the per-sequence tail: rank 0 previously ran one
norm/lm_head/download/sync per sequence, so *n* row-wise GEMVs read the 544 MiB lm_head eight
times and synchronized eight times. It now normalizes all rows in one launch and projects them
with one GEMM, reading the weights once and synchronizing once. TP2 rose from 397.5 to 414.2
tok/s and TP4 from 408.1 to 423.7, 1.34x and 1.37x the 309.6 tok/s single device measured in the
adjacent control run. No other stage was re-measured for that row because the single-token path
and the layer loop are untouched.

The amortized call count is 96 per batch step for TP2 and 192 for TP4, which is 12 and 24 per
token at batch 8; bytes per token are unchanged at 344,064 and 688,128 because the payload grows
with the batch. A single-stream step still pays 48 collectives on the critical path, the batch
loop does not overlap a collective with another rank's compute, and each q head still reads one
KV head, so TP's GPU time per token (4.3-9.0 ms) is higher than one device's 3.1 ms; the
wall-time win comes from the ranks running in parallel and the barrier count dropping. lm_head
is sharded on rank boundaries when the vocabulary divides, and KV is split by head on both TP2
and TP4 when NCCL is present. The next steps are overlap across sequences and P2P communication.

The sharded-final stage moved lm_head off rank 0: each rank keeps a contiguous vocabulary slice
(when NCCL is present and `VocabSize` divides by the rank count), projects its slice, and
`AllGather`s the logits; rank 0 downloads the full row and returns it. At batch 8 TP2 rose from
414.2 to 450.8 tok/s and TP4 from 423.7 to 467.0, 1.42x and 1.47x the adjacent 317.7 tok/s
single-device control. Batch 1 also reached parity for TP2 (299.8 against 294.0) and narrowed TP4
to 290.4, where the earlier stages were 7-10% behind. Per-card memory became TP2 7,975 MiB on each
rank (was 8,235/7,713) and TP4 7,485/7,485/7,477/7,477. The gather is one `AllGather` per row,
`VocabCount` floats each; the old rank-0 full matrix is the fallback when NCCL is missing or the
vocabulary does not divide evenly.

CLI smoke: TP4 serve with `--max-active 8` answered four concurrent completions with 200 and shut
down cleanly; the banner labels the all-reduce backend (`NCCL` or `host all-reduce`).

Limitations: a single-stream step still issues 96/192 host-side collectives per batch step (48
per rank), one rank's collective does not overlap the other's compute; lm_head is
vocabulary-sharded when NCCL is present and the vocabulary divides, otherwise rank 0 holds it;
KV is split when NCCL is present (q heads split 7/7 on TP2 and 4/3/4/3 on TP4) and replicated
without it. NCCL buffers
and the primary context add some memory.

KV was the other replicated structure. Each rank kept all 8 slots for all 24 layers; with
Qwen2.5-0.5B's 2 KV heads x 64 head dim x 32,768 positions x 2 tensors x 4 bytes that is 6.4 GB
per rank (768 MiB at a 4k context). With NCCL, `enableTP` now makes the q-head split
group-aligned: TP2's 7/7 split puts rank 0 on KV head 0 and rank 1 on KV head 1, and TP4 splits
each GQA group's 7 q heads as 4/3, so ranks 0-1 own KV head 0 and ranks 2-3 own KV head 1 (KV is
halved, not quartered). Each rank gets its KV slice (k/v weight and bias slices, local
`Heads`/`KVHeads`, `QStart` 0), the attention and prefill kernels read only that local KV, the
existing o all-reduce sums the partials, and `uploadTPKV` uploads only the local heads for a
CPU-prefilled cache. Without NCCL the q heads stay evenly split and KV stays replicated.
TP2 per-card memory fell from 7,975 to 4,853 MiB and TP4 from 7,485/7,477 to
4,409/4,387/4,409/4,387 MiB (the KV cache accounts for the ~3.1 GiB). Throughput showed no
clear regression: TP2 batch 8 measured 441.5 tok/s against 315.0 single (1.40x) and TP4 420.3
against 315.0, with wide per-run spread on this shared host (TP2 395-452, TP4 372-425); a
same-session A/B against the pre-KV commit gave TP4 414.1 median with 383-454 spread, so the
memory win is the reason to keep the split. Batch 1 was 298.1 (TP2) and 290.6 (TP4) against
286.8 single. Attention is a small share of the step, which is why the KV memory falls while
wall time changes little.
NCCL's protocol and algorithm are left at its defaults. A sweep on this host found one
workload-dependent setting worth knowing about rather than baking in: `NCCL_ALGO=Tree
NCCL_PROTO=LL` moved TP4 batch-1 from 253-255 to 265-270 tok/s in an ABBA test, did nothing for
TP2, and cost about 3.5% at batch 8 (408 to 393). It is an environment knob for a batch-1
deployment, not a default.

### Batched decode and eight-card measurements

Batch decode now launches one residual kernel for the whole `[n, hidden]` buffer per layer
instead of one per sequence. Same protocol on 8xA100 (device 0–7, batch 8, `-benchtime=2s
-count=3`, baseline commit `8af4561`, candidate `c0c7db0`, Qwen2.5-0.5B Q4_0):

| path | baseline median tok/s | candidate median tok/s | change |
| ---- | --------------------- | ---------------------- | ------ |
| TP1  | 317.4                 | 312.1                  | -1.7%  |
| TP2  | 438.5                 | 464.5                  | +5.9%  |
| TP4  | 456.5                 | 489.5                  | +7.2%  |
| TP8  | 420.1                 | 451.9                  | +7.6%  |
| PP8  | 797.8                 | 791.6                  | -0.8%  |

TP2 and TP8 clear the ledger's spread and gain gates (PASS); TP4's delta is inside its observed
spread (INCONCLUSIVE); TP1/PP8 move within noise and do not use the batched TP residual path.
The same run also measured PP8 decode at 797.8 tok/s and forced TP8/PP8 correctness to run in
the full suite. Raw records live in `.cache/rsi/records/`; rerun with the command in
`docs/rsi.md`.

### Batched per-layer projections

The TP batch decode path now runs one row-major GEMM per layer for the local qkv, o, gate/up
and down projections instead of one GEMV per sequence. Norm, bias, RoPE, SiLU, KV append and
attention stay per-sequence kernels, while residual adds remain one kernel over the whole
`[n, hidden]` block. Strict A/B with the same command on 8xA100, batch 8, `-benchtime=2s -count=3`
— baseline built from clean commit `5f0120f`, candidate from clean `d0d5119`:

| path | baseline tok/s | candidate tok/s | change | ledger verdict |
| ---- | -------------- | --------------- | ------ | -------------- |
| TP2  | 451.6          | 809.1           | +79.2% | PASS           |
| TP4  | 470.1          | 790.9           | +68.2% | PASS           |
| TP8  | 460.7          | 765.0           | +66.1% | PASS           |

All three paths pass the ledger's spread/gain gates (same command, same GPU model, clean
trees). All three pass the real-model `TestTensorParallelMatchesSingle`,
`TestTensorParallelBatchMatchesSingle` and `TestTensorParallelBatch2MatchesSingle` comparisons
(1e-3 fast-path tolerance and greedy tokens). TP1 is unchanged (single-device path does not use
the batched kernels); TP8/PP8 correctness also remains green.

### Batched decode attention and KV append

TP batch decode now launches one `kv_append_batch` and one `attention_decode_batch` per layer, with
the per-sequence slot/position metadata uploaded once per step as int32 device arrays. This removes
the remaining `2*(n-1)*layers` per-sequence launches per batch step. Same command and 8xA100 host,
batch 8, `-benchtime=2s -count=3` — baseline from clean `bedbd79`, candidate from the batched
attention commit:

| path | baseline tok/s | candidate tok/s | change |
| ---- | -------------- | --------------- | ------ |
| TP2  | 832.4          | 1193            | +43.3% |
| TP4  | 823.8          | 1307            | +58.7% |
| TP8  | 721.7          | 1156            | +60.2% |

The batched kernels are compared against their single-sequence forms in
`TestAttentionBatchKernels`; real-model TP2/TP8 batch correctness remains inside the 1e-3
fast-path tolerance with matching greedy tokens. The table uses clean-tree ledger records
(`20261217-022242-tp-attn-batch-baseline` vs `20261217-024043-tp-attn-batch-clean`), all in the
same command and GPU model; the ledger verdict is PASS for all three paths.

### TP degree, batch size, and communication share

The same 8xA100 host measured TP1/TP2/TP4/TP8 at batch 1, 2 and 8 with the same command
(`BenchmarkTensorParallel`, `-benchtime=2s -count=3`, Qwen2.5-0.5B Q4_0; ledger labels
`tp-matrix-batch1`, `tp-matrix-batch2`, `tp-attn-batch-clean`):

| batch | TP1 tok/s | TP2 tok/s | TP4 tok/s | TP8 tok/s |
| ----- | --------- | --------- | --------- | --------- |
| 1     | 282.4     | 294.8     | 282.1     | 263.9     |
| 2     | 309.2     | 490.1     | 507.2     | 453.0     |
| 8     | 311.8     | 1193      | 1307      | 1156      |

Batch 1 is dominated by per-token collective latency: TP2/TP4/TP8 issue 12/24/48 all-reduces per
token, so all three sit at single-card speed or below, and per-card `gpu-ms/token` rises from
3.49 (TP1) to 6.42/13.24/29.26. At batch 8 the collectives amortize across the batch and TP2/TP4
beat one card by 3.8-4.2x, while TP4 peaks and TP8 loses the extra sharding to 48 collectives per
layer pair.

`ORBIX_TP_PROFILE=1` records CUDA events around the two all-reduces per layer in the batched TP
path. On the same workload (batch 8, `-benchtime=1x` probe) all-reduce accounts for about 20% of
the stream timeline on TP2, 30-37% on TP4 and 35-43% on TP8; per-rank totals occasionally jump
from ~4.6 ms to 5-7 ms when one rank arrives late, which the other ranks pay at the collective.
This is why packing more TP ranks behind the same layer loop stops helping: the extra rank
shortens the GEMMs but lengthens the collective critical path.

An NCCL environment sweep at batch 8 was negative: `NCCL_ALGO=Tree NCCL_PROTO=LL` fails in the
prefill logits `AllGather` with `ncclInvalidUsage`, and `NCCL_ALGO=Ring NCCL_PROTO=LL` gives
1154/1224/1175 tok/s for TP2/TP4/TP8, inside the default-config noise. No algorithm/protocol
override is baked in. Raw ledger records: `tp-nccl-tree-ll-b8`, `tp-nccl-ring-ll-b8`,
`tp-profile-probe`, `tp-profile-probe-all`.

### Single-GPU GPUFull batch forward

`GPUFull` batch decode now runs one whole-layer batched forward per step instead of calling
`DeviceForward` once per sequence. The existing `decodeBatchBuffers` (shared with TP) hold the
per-step buffers; one GEMM per layer serves qkv/o/gate-up/down, one `rmsnorm`, one batched KV
append, one batched decode-attention kernel and one batched residual per layer.

Same-command 8xA100 measurement, batch 8, `-benchtime=2s -count=3` (ledger records
`20261217-051825-gpufull-batch8-baseline` from clean `d5fa700` and
`20261217-052309-gpufull-batch8-clean` from clean `1476c16`):

| path            | baseline tok/s | candidate tok/s | change  |
| --------------- | -------------- | --------------- | ------- |
| GPUFull batch 8 | 317.0          | 1166            | +267.8% |

The baseline spends about 3.1-3.4 ms/token and 1032 GPU calls per benchmark iteration; the
candidate spends 0.82-0.97 ms/token and 272-408 calls. `TestGPUFullBatchMatchesFast` (batches
2/4/8 over eight decode steps) and the single-device GPU tests still pass within the 1e-3
fast-path tolerance with matching greedy tokens.

### Pipeline-parallel batched decode forward

PP batch decode now runs one `DeviceForwardBatch` per stage for the whole batch instead of
`DeviceForward` once per sequence, so each stage pays one GEMM/rmsnorm/batch-attention/residual
set per step. Same-command 8xA100 measurement, batch 8, `-benchtime=2s -count=3`, baseline from
clean `b8e7377` (`pp-batch8-baseline`) and clean `e1a2772` (`pp-batch8-clean`):

| path | baseline tok/s | candidate tok/s | change  |
| ---- | -------------- | --------------- | ------- |
| PP2  | 465.8          | 1078            | +131.4% |
| PP4  | 651.2          | 963.2           | +47.9%  |

`TestPipelineParallelMatchesSingle`, `TestPipelineParallelBatchMatchesSingle`,
`TestPipelineParallelBatch2And4MatchSingle` and `TestPipelineParallelPrefill` pass within the
1e-3 fast-path tolerance with matching greedy tokens.

### Serving

The engine numbers carry through to HTTP. The single, TP2 and TP4 rows were re-measured after
the lm_head and KV sharding (TP2/TP4 five runs, single two); the PP4 and DCP2 rows are the
earlier four-path matrix. Each uses `serve --max-active 8 --max-queued 64 --gpu-fast
--gpu-full` and 80 non-streaming completions of 48 tokens from a 41-token prompt at concurrency
8. The long-prompt column is one 2,201-token prompt with eight output tokens; TP2/TP4 show the
observed range across runs because this shared host drifted more than the shard changed the
number.

| path   | devices | tok/s         | p50    | p95    | 2,201-token prompt |
| ------ | ------- | ------------- | ------ | ------ | ------------------ |
| single | 1       | 281           | 1.36 s | 1.44 s | 0.36-0.39 s        |
| TP2    | 2       | 352 (319-367) | 1.06 s | 1.17 s | 0.24-0.38 s        |
| TP4    | 4       | 349 (294-367) | 1.08 s | 1.20 s | 0.20-0.35 s        |
| PP4    | 4       | 511           | 0.73 s | 0.87 s | 0.40-0.46 s        |
| DCP2   | 2       | 149           | 2.56 s | 2.71 s | 0.31-0.35 s        |

PP4 gave 1.82x the single-device throughput and the lowest p50. TP2 and TP4 sit at 1.25x and
1.24x here, with p50 about 1.06-1.08 s; the engine's batch-1 gain after sharding (~10%) is
largely absorbed by HTTP and admission overhead at concurrency 8, so the shard shows up in the
per-card memory (TP2 4,853 MiB, TP4 4,409/4,387 MiB) more than in this throughput column. PP4's
long prompt is slower than one device because a single sequence crosses the four stages serially.
DCP2 is deliberately not a throughput path: halving the KV heads for long contexts is its point,
so it pays a per-layer collective and measures 0.53x, while a 2,201-token prompt still answers in
the same range as one device. At concurrency 1 the engine now measures 298 (TP2) and 291 (TP4)
against 287 (single) at batch 1; HTTP concurrency 1 was not re-measured after the shard.

Every request returned 200, both ranks' `orbix_gpu_*` counters advanced, and
`orbix_requests_active`/`queued` returned to zero. SSE streaming was checked separately on TP2
and PP4: each produced 18 `data:` events plus `[DONE]` for a 16-token completion. Through the
Caddy pool a 64-token stream produced 66 `data:` events plus `[DONE]`, with a time-to-first-byte
of 13-15 ms (146 ms cold) against 238-410 ms totals, so the proxy forwards rather than buffers
the stream. The non-streaming matrix above covers all four paths. This is an integration check
against live servers, not a capacity claim for a production pool. Across sessions the TP2 HTTP
ratio has ranged from 1.24x to 1.33x depending on host load (352 against 281 here; 374 against
282 earlier), so treat the third digit as noise.

Two TP2 replicas (cards 4,5 and 6,7) behind the retry Caddy profile, 160 completions of 48 tokens
each, all 200:

| concurrency | tok/s (two runs) | p50           |
| ----------- | ---------------- | ------------- |
| 8           | 668.2, 711.3     | 534-549 ms    |
| 16          | 742.8, 760.9     | 1001-1014 ms  |
| 32          | 746.9, 748.4     | 2028-2033 ms  |

The pool saturates around 750 tok/s, about 2.1x one TP2 replica at concurrency 8, and p50
doubles from 8 to 16 because the eight-slot admission limit queues the extra streams. This is
still a two-replica integration check, not a capacity guarantee.

EP2 on the TinyMixtral Q8 checkpoint (`--gpu-devices 4,5 --parallel ep --gpu-fast`; EP does not
need `--gpu-full`, and this smoke run did not pass it) also served end to end: a 16-token
completion returned 200 in 0.35 s, and the streaming form produced 18 `data:` events plus
`[DONE]`. The checkpoint advertises the model name
`TinyMistral 248M SFT v4`, which is what a client has to send.

The four-replica data-parallel pool on one host measured 1058-1096 tok/s at p50 345 ms for the
same workload (80 requests, concurrency 8), about 3.8x one device. [`deployment.md`](deployment.md)
documents the failure test: with the pool's retry profile, killing one of four replicas under
load left 300 of 300 requests at 200, and the restarted replica was re-admitted by the health
check.

### Prefill

TP prefill is device-resident too. `qmat.DevicePrefillTP` reuses the Q16/K32 causal kernel on each
rank's contiguous q-head slice against its local KV (the full replicated KV without NCCL) and
runs the local gate/up→SiLU→down shard; each layer all-reduces the o partial and then the FFN
partial in place
(two host-issued collectives per layer, `rows*hidden` F32 each, 14.7 MB at 4k). The final
norm/lm_head runs on every rank when lm_head is vocabulary-sharded (otherwise only the final
rank), and every rank writes its own device KV during the pass, so decode starts from that cache
without an upload. `attention_prefill` gained a q-head start argument for this: head `h` of a
slice maps to KV head `(qHeadStart+h)/group`. That matters when a slice crosses a GQA group
boundary, as the even 4/4/3/3 TP4 fallback does; the KV-sharded 4/3/4/3 split is group-aligned,
but the kernel still supports crossing.

`TestTensorParallelPrefillLongPrompt` compares TP2/TP4 with the single-device whole-layer path at
64, 512 and 4,096 tokens, then runs eight decode steps on each. All logits pass the 1e-3
fast-path tolerance and every greedy token agrees; the test also asserts each rank's device
counters advanced during the prefill, so a silent fallback to CPU prefill cannot pass it.

Measured with `MODEL=... go test -count=3 -run TestTensorParallelPrefillLongPrompt -v
./internal/llama` on Qwen2.5-0.5B Q4_0 at load average 21. Each cell lists its samples in run
order (milliseconds); 64 tokens is the first prefill of each fresh model, so its first warm-up
sample is dropped and two remain:

| prompt | single device       | TP2                 | TP4                 |
| ------ | ------------------- | ------------------- | ------------------- |
| 64     | 21.6, 22.5          | 45.2, 41.5          | 71.1, 73.4          |
| 512    | 64.8, 56.1, 57.9    | 46.5, 48.0, 48.9    | 48.3, 51.3, 70.7    |
| 4,096  | 723.7, 684.1, 699.2 | 447.8, 419.2, 463.0 | 337.7, 334.0, 333.0 |

Medians: 4k single device 699 ms, TP2 448 ms (1.56x), TP4 334 ms (2.09x); 512 single device
58 ms, TP2 48 ms, TP4 51 ms. At 64 tokens both TP configurations are slower than one device
(median 43 ms against 22 ms for TP2): the 48 collectives (two per layer over 24 layers) are paid
over only 64 rows of work. The CPU prefill of the same 4k prompt is about 66 s, so the device
path is what makes long prompts usable; TP gains most where the rows make the sharded GEMMs
dominate the barrier cost.

### Grouped EP batch dispatch

For batch decode EP now groups selected rows by owning expert and calls `ExpertFFNBatch` once
per distinct expert group. `ExpertFFNBatch` runs one gate/up GEMM stack, one `silu_mul_rows`
kernel and one down GEMM for all rows in the group, with one pinned upload and one download,
instead of one dispatch per token-expert pair. Gate/up matrices are uploaded both as packed
handles and as a single `FastGroup` per local expert; single-sequence EP keeps the per-expert
path.

Same-command 8xA100 measurement, EP2 batch 8, `-benchtime=2s -count=3`, baseline clean
`b8e7377` (`ep-batch8-baseline`) vs candidate (`ep-batch8-candidate`):

| path        | baseline tok/s | candidate tok/s | change |
| ----------- | -------------- | --------------- | ------ |
| EP2 batch 8 | 122.6          | 161.6           | +31.8% |

`TestExpertParallelMatchesCPU`, `TestExpertParallelBatchMatchesCPU` and
`TestExpertParallelPagedCache` pass.

### Batched DCP decode

DCP2 batch decode now uses `DeviceDCPTokensNCCL`: one dispatch per rank runs the whole batch
through one qkv GEMM, one batched KV append/attention, one `[n,hidden]` o all-reduce, one
replicated FFN and one residual per layer. Previously the o all-reduce was per sequence per layer
(one collective per layer and token), so batch 8 paid eight collectives per layer; the batch now
pays one per layer with an `n*hidden` payload.

Same-command 8xA100 measurement, DCP2 batch 8, `-benchtime=2s -count=3`, baseline clean
`68969ea` with the benchmark harness (`dcp-batch8-baseline-clean`) and clean candidate
(`dcp-batch8-clean`):

| path         | baseline tok/s | candidate tok/s | change |
| ------------ | -------------- | --------------- | ------ |
| DCP2 batch 8 | 149.4          | 993.5           | +565%  |

`TestDecodeContextParallelBatchMatchesCPU` (batch 2 x 2 steps against the quantized CPU
reference) and `TestDecodeContextParallelLongPrompt/prompt=64` pass.

### EP dense projections on the GPU

EP now uploads each layer's replicated dense weights (q/k/v/o) and the output projection to the
first rank's fast state and routes `matMulTransposed` rows > 1 through the new
`qmat.FastMatMul` / `FastGroupMatMul` cuBLAS GEMMs. Before this, EP kept the replicated dense
projections on the quantized CPU path, and a CPU profile of the batch-8 decode showed about 83% of
CPU samples in `matMulColsRow` / `decodeQ8_0` running those replicated projections. Attention and
its KV remain on the CPU.

Same-command 8xA100 measurement, EP2 batch 8, `-benchtime=2s -count=3`, clean baseline `12cd42d`
(`ep-dense-batch8-baseline`) vs clean candidate `4ab7767` (`ep-dense-batch8-clean`):

| path        | baseline tok/s | candidate tok/s | change |
| ----------- | -------------- | --------------- | ------ |
| EP2 batch 8 | 145.9          | 255.9           | +75.4% |

`TestExpertParallelMatchesCPU`, `TestExpertParallelBatchMatchesCPU` and
`TestExpertParallelPagedCache` pass; the new `TestGPUFastMatMulMatchesCPU` and
`TestGPUFastGroupMatMulMatchesCPU` cover the batched cuBLAS GEMMs at rows 1/2/3/8.

### EP grouped q/k/v GEMM

EP batch decode now uploads each layer's q/k/v weights as one `FastGroup` on the first rank and
runs `projectQKV` as a single `FastGroupMatMul` per layer instead of three `FastMatMul` calls. That
removes two GPU dispatches per layer — 24 per batch-8 decode step at 12 layers — and the
`epDenseFast` per-matrix path stays for layers whose q/k/v group is incomplete or for single-row
steps.

Re-measured on an idle host (load average 4.5-10.9, EP2 batch 8, `-benchtime=2s -count=5`,
clean trees, alternating baseline `68bd854` / candidate `59c554a`):

| round | baseline median tok/s | candidate median tok/s | change |
| ----- | --------------------- | ---------------------- | ------ |
| 1     | 472.7                 | 510.5                  | +8.0%  |
| 2     | 452.2                 | 517.5                  | +14.4% |

The earlier shared-load runs (load average 40-50) had been noisy, and the idle pairs confirm the
grouped path is a consistent win. The structural effect is visible in `GPUStats` too: EP2 batch 8
now issues 68.8 GPU calls and 244.1 launches per step, against ~92.8 calls before the grouping.
Ledger records: `ep-qkv-idle-base-r1`, `ep-qkv-idle-cand-r1`, `ep-qkv-idle-base-r2`,
`ep-qkv-idle-cand-r2`.

`TestExpertParallelMatchesCPU`, `TestExpertParallelBatchMatchesCPU` and
`TestExpertParallelPagedCache` pass.

### Parallel batched decode attention

With the EP dense projections on the GPU, a CPU profile of EP2 batch 8 showed `attend` taking
about 70% of remaining CPU samples. `decodeBatch.attention` now spreads `(sequence, head)` pairs
across the kernel workers for `n > 1` when `parallelAttention` is on (the default), using a
per-worker score-buffer pool indexed by `Runner.Parallel`'s slot so concurrently softmaxed heads
never share a logits buffer. `serialAttention` still forces the serial loop.

Same-command 8xA100 measurement, EP2 batch 8, `-benchtime=2s -count=3`, clean baseline
`92361fe`/`ep-dense-batch8-clean` (265.4 tok/s) vs clean candidate
`ep-attn-par-batch8-clean`:

| path        | baseline tok/s | candidate tok/s | change |
| ----------- | -------------- | --------------- | ------ |
| EP2 batch 8 | 265.4          | 457.5           | +72.4% |

`TestParallelBatchAttentionMatchesSerial` compares a four-sequence batch step bit for bit
against the serial attention loop; the existing `TestParallelAttentionMatchesSerial`,
`TestBatchMatchesSequential`, `TestDecodeStepMatchesForward`, `TestGPUFullBatchMatchesFast` and
`TestTensorParallelBatchMatchesSingle` tests also pass.

### EP single-row GPU fast path

Single-row EP decode previously kept q/k/v, o and lm_head on the quantized CPU path: the EP
fast dispatch guarded on `rows > 1`, so a batch-1 step paid the CPU row dots for every replicated
projection. The guard is gone; `epFastMatMul` calls `FastMatMul` (which chooses SGEMMV for one row
and a batched GEMM otherwise), `epFastMatMulQKV` calls `FastGroupMatVec` for one row, and
`matVec` routes the replicated output projection through `epFastMatVec`. The CPU row-dot session
still runs around the step, so the non-projection CPU work is unchanged.

Same-command 8xA100 measurement, EP2 batch 1, `-benchtime=2s -count=3`, clean baseline `8cd49ea`
(`ep-batch1-baseline`) vs clean `f8e26f1` (`ep-batch1-clean`):

| path         | baseline tok/s | candidate tok/s | change |
| ------------ | -------------- | --------------- | ------ |
| EP2 batch 1  | 160.3          | 185.7           | +15.9% |

Batch 8 was re-checked on the same idle host after the change: `ep-batch8-after-b1fix` measured
507.6-530.0 tok/s (median 509.6), in line with the 510.5-517.5 tok/s recorded for grouped-QKV
`59c554a`, so the single-row path did not regress the batch path. `TestExpertParallelMatchesCPU`,
`TestExpertParallelBatchMatchesCPU` and `TestExpertParallelPagedCache` pass.

### EP prefill expert groups on the GPU

The EP prefill path ran every expert through the CPU `feedForwardMoERows` loop, even though the
decode path already grouped rows per expert on the owner GPUs. `feedForwardMoERows` now takes the
layer index and, when EP ranks are open, runs each distinct expert's gathered rows through
`ExpertFFNBatch` on its owner GPU before the residual add; the CPU expert loop stays as the
non-EP fallback. `feedForwardRows`/`feedForwardMoERows` gained the layer index for the qmat lookup.

`BenchmarkExpertParallelPrefill` compares a 64-token TinyMixtral prompt on the CPU and EP2. Clean
same-command records (`-benchtime=2s -count=3`, baseline `6d619be` with only the benchmark harness
vs candidate `676135e`):

| path        | baseline ep2 tok/s | candidate ep2 tok/s | change | cpu control   |
| ----------- | ------------------ | ------------------- | ------ | ------------- |
| EP2 prefill | 78.33              | 1135                | +1349% | 71.29 / 72.54 |

`TestExpertParallelMatchesCPU`, `TestExpertParallelBatchMatchesCPU` and
`TestExpertParallelPagedCache` pass; ledger records are `ep-prefill-baseline-shell` and
`ep-prefill-clean`.

### Concurrent EP expert dispatch

EP decode and prefill previously called each expert's FFN on its owner rank one after another,
so the two GPU owners ran serially even when a layer's tokens split across both. `runEPGroups`
now groups the gathered expert rows by owner rank, runs one goroutine per owner so different
ranks' FFN stacks overlap, and keeps the ascending-expert accumulation order of the serial loop;
single-row steps call `ExpertFFN`, multi-row groups call `ExpertFFNBatch` (including the
grouped gate/up GEMM).

Clean interleaved EP2 batch-8 A/B on an idle host (`-benchtime=2s -count=5`, baseline `2c3999f`
vs candidate `916a06d`):

| round | baseline median tok/s | candidate median tok/s | change |
| ----- | --------------------- | ---------------------- | ------ |
| 1     | 534.6                 | 708.7                  | +32.6% |
| 2     | 559.6                 | 722.5                  | +29.1% |

Ledger records: `ep-conc-base-r1`, `ep-conc-cand-r1`, `ep-conc-base-r2`, `ep-conc-cand-r2`.
`TestExpertParallelMatchesCPU`, `TestExpertParallelBatchMatchesCPU` and
`TestExpertParallelPagedCache` pass.

### EP batched decode in a kernel session

Batch decode normally stays on the spawn path; the session existed only for `n == 1`. In EP both
the projections and the expert FFNs run on the GPU, so the remaining parallel work per layer is
the attention head dispatch across `(sequence, head)` pairs. `DecodeStep` now wraps `n > 1` in
`RunSession` whenever EP ranks are open, removing the spawn and join per attention dispatch.

Three interleaved clean EP2 batch-8 rounds on an idle host (`-benchtime=2s -count=5`, baseline
`4ea29f5` vs candidate `7e112d7`):

| round | baseline median tok/s | candidate median tok/s | change |
| ----- | --------------------- | ---------------------- | ------ |
| 1     | 700.0                 | 802.9                  | +14.7% |
| 2     | 723.3                 | 805.5                  | +11.4% |
| 3     | 666.9                 | 767.1                  | +15.0% |

Ledger records: `ep-sess-base-r1`/`ep-sess-cand-r1`, `ep-sess-base-r2`/`ep-sess-cand-r2`, and
`ep-sess-base-r3`/`ep-sess-cand-r3`. `TestExpertParallelMatchesCPU`,
`TestExpertParallelBatchMatchesCPU` and `TestExpertParallelPagedCache` pass.

### EP local expert groups in one dispatch

Batch decode no longer dispatches each local expert's FFN separately on its owner GPU.
`qmat.ExpertFFNBatchMany` takes one activation upload, one output download and one stream
synchronization for every local expert entry on a rank, and `runEPGroups` concatenates that
rank's gathered expert rows into one call. The grouped gate/up and down matrix math is unchanged;
only the host/device dispatch boundary moved.

Three interleaved clean EP2 batch-8 rounds on 8xA100 (load average 5.2-10.0,
`-benchtime=2s -count=5`, baseline `602398d` vs candidate `6c85f80`):

| round | baseline median tok/s | candidate median tok/s | change |
| ----- | --------------------- | ---------------------- | ------ |
| 1     | 818.9                 | 827.0                  | +1.0%  |
| 2     | 788.3                 | 827.8                  | +5.0%  |
| 3     | 782.6                 | 835.1                  | +6.7%  |

The direction is positive in all three rounds; individual RSI verdicts are `INCONCLUSIVE`
because the observed spread exceeds the median delta, so this is a modest improvement rather than
a throughput claim. Ledger records: `ep-many2-base-r1`/`ep-many2-cand-r1`,
`ep-many2-base-r2`/`ep-many2-cand-r2`, `ep-many2-base-r3`/`ep-many2-cand-r3`.
`TestExpertParallelMatchesCPU`, `TestExpertParallelBatchMatchesCPU`,
`TestExpertParallelPagedCache` and `TestGPUEPGroupedSingleAndBatchMatchCPU` pass.

### EP host exchange plan scratch: no measurable gain

`epExchangePlan`/`epExchangeInputs` allocate the per-rank plan and flat activation every layer.
A candidate reused those buffers on `Model` (plan, per-rank work lists, flat activation). Clean
same-command comparison on an idle 2xA100 host, EP2 batch 8, `-benchtime=2s -count=3`, baseline
`3d28d35` (`ep-plan-base-r1`, median 724.3 tok/s) vs dirty candidate (`ep-plan-cand-r1`, median
718.1 tok/s): delta -6.2 tok/s, -0.86%, RSI `FAIL` (the 5% gate was not reached). A pprof
allocation profile of decode puts the host plan helpers (`splitEPExchange` plus
`epExchangeInputs`) at about 3% of allocation bytes, so the reuse is below measurement noise. The
candidate was reverted; the allocation helpers stay as they are. Record names: `ep-plan-base-r1`,
`ep-plan-cand-r1`; the candidate record is marked dirty because the change was never committed.

### EP and context-parallel status

The data-parallel, pipeline-parallel, tensor-parallel and expert-parallel paths are wired into
the engine and measured (Expert parallel below uses TinyMixtral). Decode context parallel (DCP)
has a wired two-rank prototype below, with four-rank DCP when the model has enough heads.

[`internal/parallel`](../internal/parallel/plan.go) computes contiguous expert ranges
(`PlanExperts`), routes expert ids to their owner (`Route`), and splits prefill positions or KV
heads into contiguous context chunks (`PlanContext`, `PlanKVHeads`). EP uses `PlanExperts` for
its rank ranges and `Route` to map each layer's distinct expert ids to owner ranks; DCP uses
`PlanKVHeads`. The planners reject empty ranges, duplicate expert ids and out-of-range experts,
and their tests cover
completeness and remainders without a CUDA context. `validateServeFlags` and `validateBenchFlags` reject `--parallel pcp`, and
`TestServeRejectsFlagCombinationsThatCannotWork` plus `TestBenchRejectsFlagsItWouldIgnore` pin the
anti-wiring. DCP's measurements are in the section below; the planner tests alone are not an
inference speed result.

## Expert parallel

The TinyMixtral-4x248M-MoE Q8_0 checkpoint loads on the CPU as a 12-layer, hidden-1024,
FFN-4096 model with **4 experts and top-2 routing**. Without `--quantized-weights` the loader
widens its 3-D expert stacks to F32, which is sufficient for this EP prototype; with
`--quantized-weights` a block-aligned Q8_0 stack is split into one encoded matrix per expert and
each EP rank uploads only its own experts as F32 device weights.
`--gpu-devices 4,5 --parallel ep --gpu-fast` puts experts 0/1 on GPU4 and 2/3 on GPU5. Without
`--gpu-full` attention, the KV and the router stay on the CPU; with `--gpu-full` rank 0 owns the
device attention kernels and the device KV cache (up to eight live slots) while the router, the
residual and the sampling stay on the CPU. Encoded dense projections and lm_head can run on
rank 0's GPU. Each rank owns its expert matrices, grouped gate/up runs with cuBLAS, and the
initial prototype's two-expert shape is recorded in the historical numbers below.

A decode step computes the router on the CPU and, without `--gpu-full`, attention on the CPU
too; with `--gpu-full` attention, RoPE, KV append and the output projection run on rank 0's
device before each layer's rows are batched by owner rank into grouped expert GEMMs. The returned
hidden rows are summed with the routing weight on the host either way.
With `libnccl.so.2` present (`qmat.ExpertFFNExchangeNCCL`), rank 0 holds the batch and each
layer's row exchange between rank 0 and the expert owners runs as grouped NCCL Send/Recv on every
rank's primary context: a metadata group carries each owner its local-expert row counts, then a
payload group sends its rows and a return group brings the expert outputs back. A peer with no
rows gets zero counts and adds no payload or return operation, and rank 0 adds none for it;
rank 0's own experts run locally without a transfer. Without NCCL the host dispatch above
remains the fallback, and the startup banner names the backend (`NCCL Send/Recv` or `host
dispatch`). There is still no NCCL
all-to-all — this is point-to-point between rank 0 and each owner — and the dense projections are
replicated or rank-0 uploaded rather than expert-sharded. The initial prototype processed batch
rows one at a time; later sections record the grouped batch path and its measurements.

### Correctness

`TestExpertParallelMatchesCPU` compares eight decode steps of EP2 against the quantized CPU
reference on the real checkpoint; every logit is within the fast-path tolerance and every greedy
token agrees, and the test asserts the 2/2 expert split. `TestExpertParallelBatchMatchesCPU`
repeats this for eight sequences. `TestExpertParallelGPUFullMatchesCPU` runs batch 1 and batch 8
with `--gpu-full` against the same reference, prefilling through the rank-0 device attention and
the owner-rank experts; the synthetic `TestExpertParallelFixture`/`TestExpertParallelFixtureFourRanks`
run 2 and 4 ranks in both modes (`GPUFull` off and on), and `TestExpertParallelGPUFullPrefixCache`
covers prefix reuse uploading adopted blocks and prefilling the suffix on the device. The model's
config is checked as `Experts=4`,
`ExpertUsed=2` before either model opens.

### Memory and performance

Each rank's fast weights are **1.1 GiB** (two experts, F32). While serving EP2, nvidia-smi showed
about **+1.6 GiB per rank** including the cuBLAS/context buffers; attention/KV/router weights
and the full CPU model remain resident once, and rank 0 also holds the uploaded dense and lm_head
copies.

Earlier runs on a busy GPU pair measured EP2 single-stream at 113.0 tok/s and batch 8 at
115-121 tok/s against about 45 tok/s CPU, but a second workload was using GPU4-7 at 99% and those
figures predate the NCCL exchange and the rank-0 device attention path. They are not a baseline.

### EP2 GPUFull versus CPU-attention EP2

Three clean RSI runs each on a 2xA100 pair with both GPUs idle at run start
(`ORBIX_PP_DEVICES=0,1`, `ORBIX_EP_MODEL=/tmp/orbix-models/tiny-mixtral-q8.gguf`, commit
`6175c40`, `-benchtime=2s -count=3`, host `load average` 2.7-10.0), using
`BenchmarkExpertParallel` (decode) and `BenchmarkExpertParallelPrefill`:

| Round | b1 EP2 | b1 EP2-full | b8 EP2 | b8 EP2-full | prefill EP2 | prefill EP2-full |
| ----- | ------ | ----------- | ------ | ----------- | ----------- | ---------------- |
| r1    | 190.7  | 238.7       | 765.4  | 942.2       | 1256        | 2506             |
| r2    | 194.7  | 228.9       | 742.9  | 924.8       | 1112        | 2265             |
| r3    | 193.5  | 228.1       | 727.9  | 915.3       | 1257        | 2542             |

Every value is a median `tok/s` (decode) or `tokens/s` (prefill). `ep2-full` beats `ep2` in all
nine comparisons: batch-1 decode by 17.6-25.2%, batch-8 decode by 23.1-25.7%, and prefill by
99.5-103.7% (about 2x, the CPU attention half moves to rank 0). The quantized CPU reference in
the same runs was 54.3-54.8 (b1), 55.6-57.6 (b8) and 126.4-129.5 tok/s (prefill). Records:
`ep-full-b1-r1..r3` and `ep-full-b8-r1..r3`. Rerun with:

- `ORBIX_EP_MODEL=... ORBIX_PP_DEVICES=0,1 ORBIX_BENCH_BATCH=1 go test -run '^$' -count=3 -bench '^BenchmarkExpertParallel(Prefill)?$' -benchtime=2s ./internal/llama`
- `ORBIX_EP_MODEL=... ORBIX_PP_DEVICES=0,1 ORBIX_BENCH_BATCH=8 go test -run '^$' -count=3 -bench '^BenchmarkExpertParallel/(cpu|ep2|ep2-full)/batch=8$' -benchtime=2s ./internal/llama`

The remaining CPU work in the `ep2-full` arm is the router, residual sum and sampling; the next
subsection records the profile that decided the P1-2 overlap question.

CLI smoke: EP2 serve answered a completion with 200 and shut down cleanly; the banner names each
rank's devices and expert ids. Errors are explicit: EP refuses a dense model, a repeated device,
or a rank count outside 2..Experts.

Limitations and next steps: EP4 is measured above (faster than EP2 at batch 8, slower at batch 1,
on this four-expert checkpoint); moving the router to the GPU was tried and reverted (see the
router RSI note). The sharding, routing and device-attention arithmetic is what this prototype
proves.

### EP4 GPUFull versus CPU-attention EP4

`ORBIX_EP_RANKS=4` runs the same benchmarks with TinyMixtral's four experts one per rank
(`ep4` / `ep4-full`). Three rounds on the same 4xA100 set, `ORBIX_PP_DEVICES=0,1,2,3`, commit
`01e7c58`, `-benchtime=2s -count=3`, host load average 1.2-8.8; each value is the round median:

| Round | b1 EP4 | b1 EP4-full | b8 EP4 | b8 EP4-full | prefill EP4 | prefill EP4-full |
| ----- | ------ | ----------- | ------ | ----------- | ----------- | ---------------- |
| r1    | 189.5  | 226.7       | 751.8  | 980.9       | 1180        | 2642             |
| r2    | 186.4  | 218.0       | 760.6  | 1052.0      | 1165        | 2508             |
| r3    | 185.8  | 218.9       | 798.3  | 1050.0      | 1119        | 2311             |

`ep4-full` beats `ep4` in all nine comparisons: batch-1 decode by 17.0-19.6%, batch-8 decode by
30.5-38.3%, and prefill by 107-124%. The same-round quantized CPU reference was 54.4-57.9 tok/s
for batch-1 decode, 56.2-57.2 for batch-8 decode and 127.9-129.0 tokens/s for prefill. Against
EP2, EP4 is slower at batch 1 (218.0-226.7 vs 228.1-238.7 tok/s) but faster at batch 8
(980.9/1052.0/1050.0 vs 942.2/924.8/915.3 tok/s). Records: `ep4-full-b1-r1..r3` and
`ep4-full-b8-r1..r3`.

### EP exchange profile and the P1-2 overlap decision

A CPU profile of the EP2 GPUFull batch-8 decode loop on the idle pair (2026-12-20, commit
`a0904df`, `-benchtime=30x -count=1 -cpuprofile`; the benchmark run measured 960.9 tok/s and
1.041 ms/token) puts 32.2% of samples in `ExpertFFNExchangeNCCL` (14.49s of 45.04s). Inside it,
`Stream.Sync` is 17.7% (7.96s: 3.89s after rank 0 downloads the returned rows, 3.16s in peers'
final sync, 0.91s after the metadata receive), `epFFNRows` 7.3%, and the three NCCL groups
together 4.6% (`epGroup`: metadata 0.63s, payload 0.69s, return 0.73s). `runEPGroups` is 2.6% and
the host plan helpers are well below that.

Rerun with:

```sh
env CGO_ENABLED=0 ORBIX_EP_MODEL=/tmp/orbix-models/tiny-mixtral-q8.gguf \
  ORBIX_PP_DEVICES=0,1 ORBIX_BENCH_BATCH=8 go test ./internal/llama -run '^$' \
  -bench '^BenchmarkExpertParallel/ep2-full/batch=8$' -benchtime=30x -count=1 \
  -cpuprofile /tmp/ep-full-b8.prof
```

The profile does not show a host-enqueue or payload-size bottleneck. The exchange already sends
metadata, payload and return rows to every peer in one NCCL group per phase, so there is no
per-owner serial enqueue to pipeline; rank 0 sends payload right after metadata without waiting
for an acknowledgement, and all ranks run their local expert rows inside the same exchange call,
so peer FFN execution already overlaps rank 0's own local experts. At batch 8 the exchanged
payload is about 64 KiB per layer (16 routed rows × 1024 hidden × 4 bytes), so chunking rows to
overlap transfer with compute would add synchronizations without hiding peer FFN time. The
blocking sync is the data dependency: rank 0 cannot finish the layer before its peers return
their rows. Hiding that would need cross-layer or cross-sequence pipelining (splitting the batch
into micro-batches or a second stream with events), which is a larger change with its own
correctness surface and no evidence here that it would pay. P1-2 therefore closes with this
profile and no code change; reopen it if a 4-rank or larger-batch profile shows the host groups
or payload transfer, rather than peer FFN dependency, dominating.

### EP NCCL exchange versus host dispatch

The NCCL exchange is a transport change, not a speed claim: on the same TinyMixtral checkpoint
(EP2, `ORBIX_PP_DEVICES=0,1`, `-benchtime=2s -count=3`) three interleaved rounds on 2026-12-20
compared `ORBIX_NCCL_LIB=/nonexistent` (host dispatch) with the default NCCL Send/Recv path.
The metric is `BenchmarkExpertParallel/ep2/batch=N tok/s`:

| Batch | Host fallback tok/s (r1/r2/r3 medians) | NCCL tok/s (r1/r2/r3 medians) | Delta      |
| ----- | -------------------------------------- | ----------------------------- | ---------- |
| 1     | 225.2 / 230.0 / 224.5                  | 189.9 / 193.4 / 193.6         | about -15% |
| 8     | 758.0 / 771.9 / 785.0                  | 697.3 / 700.0 / 721.7         | about -8%  |

The host fallback is consistently faster at both batch sizes on this 2-rank, single-host setup;
NCCL adds metadata/payload/return synchronizations, and the exchange stays at roughly 0.7 of the
host throughput at batch 8. This is why the NCCL path is kept for its transport contract and
multi-peer shape, not advertised as a speedup: the correctness record is
`TestExpertParallelFixture`, `TestExpertParallelFixtureFourRanks` and
`TestExpertFFNExchangeNCCLMatchesLocalBatches`; the RSI records are `ep-nccl-host-b1-r1..r3`,
`ep-nccl-cand-b1-r1..r3`, `ep-nccl-host-b8-r1..r3` and `ep-nccl-cand-b8-r1..r3`. Note that RSI's
compare command warns that the `ORBIX_NCCL_LIB` command differs between baseline and candidate;
the numbers above are the per-run medians, not a PASS verdict from compare. Re-run with the
`ORBIX_NCCL_LIB` env var set to a missing path for the host side and unset for NCCL.

### GPU router RSI check and revert

Commit `0f87aa4` uploaded each layer's router with the EP replicated dense weights and scored
batched rows with one FastMatMul on rank 0. Three clean RSI rounds on 2026-12-20 compared it with
a worktree that reverted only that commit (`1299747`), using the same command on an idle
GPU pair (EP2, batch 8, `-benchtime=2s -count=3`):

| Round | Baseline tok/s | Candidate tok/s | Delta  | Verdict              |
| ----- | -------------- | --------------- | ------ | -------------------- |
| r1    | 714.5          | 727.8           | +1.86% | FAIL (below 5% gate) |
| r2    | 733.6          | 738.7           | +0.70% | FAIL (below 5% gate) |
| r3    | 706.6          | 687.7           | -2.67% | FAIL                 |

The records are `ep-router-base-clean-r1..r3` and `ep-router-cand-clean-r1..r3` in
`.cache/rsi/records/`; rerun with
`ORBIX_EP_MODEL=/tmp/orbix-models/tiny-mixtral-q8.gguf ORBIX_PP_DEVICES=0,1 ORBIX_BENCH_BATCH=8 go test -run '^$' -bench '^BenchmarkExpertParallel/ep2/batch=8$' -benchtime=2s -count=3 ./internal/llama`.
Because the candidate never reached the 5% RSI gate and lost in one round, `0f87aa4` was
reverted: the batch EP router is back on the CPU, and the router is not uploaded with the
replicated dense weights. Re-open this only with a profile that shows the router is a meaningful
share of step time and a change that includes top-k/softmax or a larger batch effect.

## Decode context parallel

The context-parallel prototype is DCP (decode context parallel). Qwen2.5-0.5B has 14 q heads and
2 KV heads; DCP2 gives each rank **one KV head** and the seven q heads that GQA maps to it. A
model with four KV heads can run DCP4: each rank owns one KV head and the q heads mapped to it.
The q, k, v and o projections are sharded by those local heads, each rank keeps only its slice of
the KV cache, and the o partials are NCCL-all-reduced to the full attention output. RMSNorm, the
residual and the full FFN are replicated on every rank (the FFN is duplicated compute, not an
all-reduce). Prefill runs on the device with the same o all-reduce (`DevicePrefillDCP`); a
prefix-indexed cache uploads its adopted whole blocks into each rank's local slot split by KV
head, runs the suffix on the device, and writes the new positions back into fresh host blocks. Decode keeps the hidden row on the device and only downloads logits from rank 0.

`--gpu-devices 4,5 --parallel dcp --gpu-fast --gpu-full` selects it; the rank count must divide
both Heads and KVHeads (2 or 4 for a model with enough heads) and `libnccl.so.2` is required. The
banner prints each rank's local q/KV head counts and fast-weight size.

### Correctness

`TestDecodeContextParallelLongPrompt` compares DCP2 against the quantized CPU reference on real
prompts of **4,096 and 8,192 tokens**, decoding four steps each; every logit is inside the
fast-path tolerance and every greedy token agrees. It also asserts the 7 q / 1 KV head split. The
test logs prefill time and the all-reduce counters; Close and the NCCL communicator teardown run
after each case.

### Performance and bottleneck

The initial prototype's measured prefill was CPU-bound because prefill was not parallelised:

| prompt | CPU reference prefill | DCP2 prefill (CPU + KV upload) |
| ------ | --------------------- | ------------------------------ |
| 4,096  | 66.7 s                | 65.9 s                         |
| 8,192  | 210.8 s               | 216.6 s                        |

Those figures are historical; the later device-prefill path is recorded in
[DCP prefill with FlashAttention](#dcp-prefill-with-flashattention). With eight decode steps, early
4,096-token runs measured **51.7 ms/step** and 8,192-token runs **75.1 ms/step**. The decode path
uses one NCCL collective per layer: for eight steps that is 192 collectives and 688,128 bytes per
rank (86,016 B/token/rank).

Per-rank KV is half the single-device cache (one KV head instead of two); at the fixed eight-slot
allocation that is about 3.2 GiB versus 6.4 GiB. Per-rank fast weights on Qwen2.5-0.5B are
**1.8 GiB (rank 0, with lm_head) and 1.3 GiB (rank 1)**. The cost is duplicated FFN compute and
duplicated norm/residual work on both ranks. Decode is much slower than one device at these
contexts: 51.7 ms/step at 4k and 75.1 ms/step at 8k, so the per-layer 3.5 KiB collective latency
and stream synchronisation dominate; this prototype is about correctness and memory, not speed.

Limitations: the rank count must divide the q and KV heads, FFN/norm are replicated, and
long-context decode was not benchmarked cleanly while the GPU was shared. PP and DCP have
device-prefill entry points. The PCP position-split prefill prototype was retired; only `--parallel
pp`, `tp`, `ep` and `dcp` remain.

## DCP prefill with FlashAttention

DCP2 now prefills on the device too. `qmat.DevicePrefillDCP` reuses the Q16/K32 causal prefill
kernel on each rank's local q heads (7) and local KV head (1); the o GEMM produces a partial
hidden, an NCCL in-place all-reduce (F32, `rows*hidden`) combines it, and the residual/FFN are
replicated on both ranks. Only rank 0 runs the final norm/lm_head. The decode path is unchanged
and continues from the same per-rank local KV.

`TestDecodeContextParallelPrefill` compares 512/1k/4k prompt logits with the CPU reference and
then runs eight decode steps on both; all pass the 1e-3 fast-path tolerance and greedy tokens
agree. Prefill times on Qwen2.5-0.5B Q4_0:

| prompt | CPU    | DCP2 prefill |
| ------ | ------ | ------------ |
| 512    | 3.86 s | 329 ms       |
| 1,024  | 9.51 s | 365 ms       |
| 4,096  | 66.7 s | **594 ms**   |

The 4k target (<5 s) is met with a wide margin. The remaining DCP cost is the two-rank o
collective (one per layer) and the replicated FFN; attention is local and split by q/KV head.
TP prefill is implemented separately in [Tensor parallel](#tensor-parallel): it needs the full
KV on each rank with a local q range and a second all-reduce for the FFN shard.

## Roadmap

The roadmap is a learning path as much as a feature list. Each version adds one conceptual layer.

**The labels below are the plan's, not the release list.** Four of them are tagged -- `v0.1.0`,
`v0.2.0`, `v0.3.0`, `v0.4.0` -- and the rest name the layer that work belongs to. `v0.5` and
`v1.0` describe features that are in the tree -- `bench --suite`, `/metrics`,
`--otlp-endpoint` -- but no release was cut for them, which is why `git tag` does not list them
and why there is no changelog section to read. Most of them are also named in
`CHANGELOG.md`'s "What works today"; `serve --log-format` is the exception, whose access logging
appears there (`log/slog`, under `server`) without the flag that selects text, json or off. That is the roadmap being a reading order rather than a release
schedule; the distinction matters because a reader who wants v0.5's notes will not find them.

- [x] `v0.1` — GGUF loader, F32/F16/BF16/Q4_0/Q8_0 decode, reference kernels, SentencePiece
  tokenizer, Llama forward pass, `orbix run` and `model inspect`.
- [x] `v0.2` — Continuous batching and a paged KV cache with prefix reuse, the 32-weight block
  formats, Qwen2.
- [x] `v0.3` — `orbix serve` with SSE, client-disconnect cancellation, the `priority` field,
  Mistral's sliding window, chat templates, mixture of experts.
- [x] `v0.4` — The five K-quants a checkpoint carries (`Q2_K`-`Q6_K`) plus IQ4_NL, and a prefix
  index that records which block continues which, so eviction gives up a chain's end.
  `Q8_K` is the one K-quant not decoded, because it is a conversion-tool intermediate.
- [x] `v0.5` — `bench --suite`, `/metrics`, `--otlp-endpoint`, `serve --log-format`.
- [x] `v1.0` — A CI matrix building five targets and testing two, and the reading path this
  file documents. "Stable" means the interfaces are settled enough to read as a whole.

Every version on that list is complete, which means less than a green checklist suggests: each
layer has an implementation correct against its reference and small enough to read. It does not
mean production-ready -- the GPU paths are single-node only, there is no queuing beyond one
process, and no architecture
beyond the Llama family. The roadmap was a reading order, and it is finished.

## Design principles

1. **No CGo, ever.** `CGO_ENABLED=0` is the only supported configuration; the CUDA driver is
   loaded through purego's `dlopen`, not an `import "C"` wrapper.
2. **Scheduling and caching are first-class.** The kernel is not the whole engine; continuous
   batching and KV reuse are what separate a serving engine from a script.
3. **GGUF is the model format.** No proprietary formats, no Python conversion step.
4. **Go conventions are load-bearing.** Explicit interfaces, directional dependencies,
   `context.Context` everywhere, no reflection-heavy magic.
