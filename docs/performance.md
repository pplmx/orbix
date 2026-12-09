# Performance expectations

Orbix is a learning project, and these are the shapes to expect:

- **CPU-only.** No GPU support. For GPU throughput, use vLLM, SGLang, or TensorRT-LLM.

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
  scaling beyond the linear one: `rope.scale_linear` is applied, and any other
  `rope.scaling.type` is refused at load rather than ignored, because running a YaRN-trained
  model on the plain rotation produces plausible text instead of an error. A budget larger than
  the window is cut to fit, and `--stats` prints a note naming the window, the budget asked for
  and the count actually produced.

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

  This paragraph used to give "101.0 tok/s against 139.5 ... with the 96 reused positions
  reported", without saying which model, prompt or token counts produced it. Those figures could
  not be reproduced here: on gemma-3-270m the same shape of test shows a 1.08x gain, and no
  combination tried landed near 101 or 139. A ratio from a run nobody can reconstruct is worse
  than no number, because it invites a comparison -- 1.29x here against 1.38x there -- that
  would look like a regression in the flag rather than a difference between two unstated setups.

The intended comparison is not "Orbix vs vLLM on an A100". It is "what does it take to make LLM inference work in pure Go, and what do I learn by building it?"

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
mean production-ready -- there is no GPU path, no queuing beyond one process, and no architecture
beyond the Llama family. The roadmap was a reading order, and it is finished.

## Design principles

1. **No CGo, ever.** `CGO_ENABLED=0` is the only supported configuration.
2. **Scheduling and caching are first-class.** The kernel is not the whole engine; continuous
   batching and KV reuse are what separate a serving engine from a script.
3. **GGUF is the model format.** No proprietary formats, no Python conversion step.
4. **Go conventions are load-bearing.** Explicit interfaces, directional dependencies,
   `context.Context` everywhere, no reflection-heavy magic.
