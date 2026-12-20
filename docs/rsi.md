# Local RSI experiments

GitHub Actions has no GPU host, so the real-model GPU correctness and performance evidence lives
on the shared machine. This page describes the local ledger that records those runs, compares two
runs on one metric and searches prior results so an optimization idea starts from earlier
evidence instead of a memory of it.

## What the ledger is

`go run ./scripts/rsi` is a local-only Go tool. It stores one immutable JSON record per run, plus
the run's stdout and stderr logs, under `.cache/rsi/records/` (ignored by git). The JSON record
carries the command, git commit and dirty flag, GPU model and utilization, load average, model
checkpoint SHA-256, parsed test counts and benchmark samples. Nothing in the repository is
modified by a run, so the ledger can be deleted without losing source.

## Commands

```bash
# Check that the machine really has the cards the experiment needs.
go run ./scripts/rsi preflight --require-idle-gpus 8 --models

# Fail unless the specific device list is idle (the form `just gpu-test` uses).
ORBIX_PP_DEVICES=0,1,2,3 ORBIX_CUDA_DEVICE=0 \
go run ./scripts/rsi preflight --quiet --require-idle-devices "$ORBIX_PP_DEVICES,$ORBIX_CUDA_DEVICE"

# Record a real-model correctness run on all eight A100s.
MODEL=/tmp/orbix-models/qwen2.5-0.5b-instruct-q4_0.gguf \
ORBIX_EP_MODEL=/tmp/orbix-models/tiny-mixtral-q8.gguf \
ORBIX_CUDA_DEVICE=0 ORBIX_PP_DEVICES=0,1,2,3,4,5,6,7 \
go run ./scripts/rsi run --label gpu-8xa100 --kind test \
  --tag gpu --tag 8xa100 -- \
  env CGO_ENABLED=0 MODEL=/tmp/orbix-models/qwen2.5-0.5b-instruct-q4_0.gguf \
  go test -count=1 -timeout 40m -v \
  -run 'Test(PipelineParallel|DecodeContextParallel|ExpertParallel|TensorParallel|DevicePrefixCache|GPUFull|GPUDevice|GPUFast)' \
  ./internal/llama

# List, inspect and search records.
go run ./scripts/rsi list --tag gpu
go run ./scripts/rsi show <record-id>
go run ./scripts/rsi find "tp8 prefill"

# Compare a candidate against a baseline on one metric with repeated samples.
go run ./scripts/rsi compare --metric "BenchmarkTensorParallel/tp8/batch=8 tok/s" \
  --direction maximize --min-gain 0.05 --require-pass <baseline-id> <candidate-id>
```

## Comparison rules

`compare` reads the median of each record's samples for the named metric key. The key is the output
of `go test -bench`: `<benchmark name> <unit>`, with the `-128` GOMAXPROCS suffix stripped. A
record keeps the raw samples in run order -- the first run of a session reads lower than the rest
and sorting would hide it.

A PASS requires all of:

- both records contain the metric;
- each side has at least two samples, so a single -benchtime point is INCONCLUSIVE;
- the median delta is larger than the larger of the two observed min-max spreads;
- the relative gain reaches `--min-gain` in the requested direction;
- the GPU model set and the command are the same, no record's opening GPU sample shows a busy
  card, the checkpoint fingerprints match (by SHA-256 when both records have one, by path and
  size for legacy records without models metadata), and neither tree was dirty.

Anything else is FAIL (candidate is not better) or INCONCLUSIVE (not comparable or inside the
noise). Warnings name the mismatch. This is deliberately conservative: a faster number from a
cold card or another workload is not a candidate win.

`rsi run` captures settings passed through the documented `env KEY=VALUE ...` form into the
record's `environment.env` and hashes those checkpoint paths; a record saved under an existing id
is refused rather than overwritten. `just gpu-test` runs `rsi preflight --quiet
--require-idle-devices` over the configured device lists before the suite and can be skipped with
`ORBIX_GPU_PREFLIGHT=0`; a host without `nvidia-smi` skips the check automatically.

## Recorded run fields

| Field                                  | Meaning                                                               |
| -------------------------------------- | --------------------------------------------------------------------- |
| `kind`                                 | `test`, `benchmark` or `experiment`                                   |
| `label`, `hypothesis`, `notes`, `tags` | Why the run happened, searchable by `find`                            |
| `environment.gpus`                     | Each card's model, used memory and utilization at run time            |
| `environment.models`                   | Checkpoint path, size and SHA-256 (paths remain local)                |
| `tests`                                | Counts and names of PASS/FAIL/SKIP lines from `-v` output             |
| `metrics`                              | Per-key raw samples, median, min and max parsed from benchmark output |
| `stdout_log`, `stderr_log`             | Full logs beside the record                                           |

## Scope

The ledger records evidence; it does not run an agent loop by itself. The loop is the normal task
workflow: read `engineering-notes.md`, `performance.md` and `rsi find` hits; run
`preflight --require-idle-gpus`; apply one hypothesis in an isolated worktree or branch; run the
tests and the frozen benchmark; `rsi run` the result; compare against the recorded baseline; and
write rejected directions into `engineering-notes.md` so the next round does not repeat them.

The ledger itself needs only the Go toolchain. GPU commands require a CUDA host with
`nvidia-smi`; `preflight` reports `gpu_available=false` rather than failing when the driver is
absent.
