# Troubleshooting

Things that went wrong often enough to be worth writing down. Most are about running Orbix
locally; the last two are about verifying changes to it.

## Downloading a checkpoint

`dl` wraps `aria2c -c -x 16 -s 16 -k 1M`.

**Do not write "it is N times faster than curl".** The same 18.2 MiB file measured four times on
one host gave `dl` 12 s and 257 s, `curl` 32.8 s and 133 s — in one of those windows `curl` was
faster. Link variance dwarfs the difference between the tools, so a single comparison says nothing.

Two properties are reproducible, and they are the reason to use it:

- **`-c` resumes.** Interrupting with `timeout 6 dl` leaves an `.aria2` control file; running it
  again finishes the download, and the result matched the complete file byte for byte at
  19,077,344 bytes. `curl` without `-C -` throws away 18 MB and starts over.
- **Multiple connections survive a bad link.** `dl`'s `CN:` count falls from 16 to 2–7 as Hugging
  Face's CDN limits concurrency, but it recovers after hitting 0. A single `curl` connection
  fails outright on `CONNECT tunnel failed, response 503` and downloads nothing.

Two traps:

- **`-o` is relative to the working directory.** `dl -o /tmp/x.gguf URL` writes to
  `$PWD/tmp/x.gguf`, not `/tmp/x.gguf`. Use `dl -d /tmp -o x.gguf`, or `cd` to the target first.
- **`-q` swallows the progress line.** While debugging, drop it so `CN:` and `DL:` are visible.

Hugging Face's `models/` paths redirect through `models-moved/` to a CDN. The redirect log is
long and does not indicate failure; check for the final `STATUS:OK` and the file's byte count.

## Stopping a server you started

**Do not use `pkill -f`.** It matches the full command line, and the shell that runs the cleanup
has the pattern in its own command line — `bin/orbix serve`, and even `bin/orbix ser[v]e`, still
contains the literal `serve` that bash passes to `-c`. The pattern matches itself and kills the
shell before any later command runs.

Find the pid by listening port instead, and match the port rather than the process name:

```bash
port=8080
pid=$(ss -ltnp 2>/dev/null | grep ":$port " | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2)
[ -n "$pid" ] && kill "$pid"
```

**The port has to be in the pattern.** An earlier version of this snippet matched every
`pid=` line and then filtered by `cmdline` containing `orbix` -- which selects every orbix server
on the machine, not the one being cleaned up. On a host running two other servers it selected
all three, and killing them would have taken down somebody else's work. Filtering by program
name answers "which of these is an orbix", while the question is "which of these owns the port I
started".

Or record the pid when starting (`nohup ... & echo $! > /tmp/orbix.pid`) and
`kill "$(cat /tmp/orbix.pid)"`.

`pgrep -f` has the same fault as `pkill -f` when it is used to find the pid, and the mistake is
easier to make because it does not kill the shell that runs it: with `nohup /tmp/o serve ... &`
from inside a `bash -c`, `pgrep -f "addr 127.0.0.1:PORT"` can return the wrapper as well as the
server, and whatever the pipeline keeps is what gets signalled. Measured 2026-12-03 while
testing the shutdown grace: the pid taken this way was the wrapper, `kill -TERM` went to a
process that was already about to exit, the server kept running, and a stream that should have
been cut at the grace arrived complete with `[DONE]` -- a result that looks like the server
ignoring the flag. `ss -ltnp` names the process holding the socket, and only that pid answers
the question "which process is the server":

```bash
ss -ltnp 2>/dev/null | grep ":18310" | grep -oE 'pid=[0-9]+' | cut -d= -f2
```

The value of getting this right is that it makes the shutdown contract checkable at all. With
the listening pid, `--shutdown-grace 1s` and a long stream cut 125 chunks in with no `[DONE]`,
the server logging `a response was still in flight when the 1s grace expired; it was cut`; at
`--shutdown-grace 60s` the same short request finished with all 22 chunks and its `[DONE]`
intact. That measurement predates the current error-chunk shape (`finish_reason: "error"` naming
the shutdown, no `[DONE]`) and records the cut itself; both halves are what docs/usage.md
describes, and neither is observable if the signal goes to the wrong process.

## Starting a server in a script

Start with `nohup ... &`, then poll `/healthz` rather than sleeping for a fixed time. Give the
port a literal or compute it (`$((19000 + w))`); `--addr 127.0.0.1:193$w` looks fine for a
one-digit `w` and produces port `193128` when `w=128`. Set `--blocks` and `--block-size`
explicitly to match what the test intends.

**A readiness loop needs a way to fail.** This one reports success unconditionally:

```bash
for i in $(seq 1 120); do curl -sf A && curl -sf B && break; sleep 1; done
echo ready
```

`break` only runs on success, so falling out of the loop after 120 attempts reaches the same
`echo`. A mistyped port meant server B never started, every `curl` failed, and the script still
printed "ready" — the next step then compared against a peer that did not exist. Either `exit 1`
after the loop, or track whether `break` ran:

```bash
ok=0
for i in $(seq 1 120); do curl -sf "$url" && { ok=1; break; }; sleep 1; done
[ "$ok" = 1 ] || { echo "server did not become healthy" >&2; exit 1; }
```

Printing "ready" is not evidence that anything is ready.

## GPU libraries

The GPU paths load their libraries at run time, so a missing one is a load failure rather than a
start-up error, and each missing library has its own sentence. The image builds only carry what
the file system has; the host driver is injected, never baked in.

| Symptom                                                  | Missing piece                                           | Fix                                                                                                                                                                                                            |
| -------------------------------------------------------- | ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `CUDA driver unavailable: dlopen libcuda.so.1: ...`      | the host driver, not in any image                       | inject it: Docker `--gpus all`, podman a CDI spec plus `--device nvidia.com/gpu=all` (or `--runtime nvidia-container-runtime`), Kubernetes the GPU overlay with `runtimeClassName: nvidia` and a device plugin |
| `qmat: open cuBLAS: cublas: dlopen libcublas.so.12: ...` | cuBLAS, which the distroless `Dockerfile` does not have | deploy an image built from `Dockerfile.gpu`; `--gpu-fast`/`--gpu-full` need it                                                                                                                                 |
| `llama: DCP requires libnccl.so.2 for the o all-reduce`  | NCCL, absent from a custom base image                   | install a pinned `libnccl2`; `Dockerfile.gpu`'s CUDA runtime base already has `libnccl2=2.27.3-1+cuda12.9`                                                                                                     |
| `llama: TP NCCL rank 1: nccl: ...`                       | NCCL present, a collective failed                       | usually `/dev/shm` (a pod defaults to 64 MiB; the TP/DCP overlays mount 1 GiB), a driver/CUDA mismatch, or ranks not seeing the same cards; `NCCL_DEBUG=INFO` prints NCCL's diagnosis                          |

TP is the one path that treats a missing library as a slowdown instead of an error: without
`libnccl.so.2` it all-reduces on the host, and the startup banner says `(host all-reduce)` where
a working NCCL run says `(NCCL)`. A present library that fails to initialise is a load error, not
a fallback, because falling back would hide the failure the operator asked about.

Check the libraries inside the image, without a GPU:

```bash
podman run --rm --entrypoint /bin/sh <image> -c \
  'ldconfig -p | grep -E "libcublas\.so\.12|libnccl\.so\.2"; ldd "$(ldconfig -p | sed -n "s/.*=> //p" | grep libnccl | head -1)"'
```

`scripts/verify_gpu_image.sh` does exactly this and then runs `orbix gpu-info` when a runtime is
available; [Deployment](deployment.md#the-gpu-image) has the build. The distroless image can
still run `gpu-info` with the driver injected -- it only needs libcuda -- so `gpu-info` passing
does not mean the image has cuBLAS.

## GPU tests on a shared host

The GPU tests open device 0 by default. On a shared machine a training job or another agent
often holds it, and `just check` can fail inside `internal/cuda` with
`CUDA_ERROR_OUT_OF_MEMORY` — the tests are fine, the card is not free. The helpers read:

- `ORBIX_CUDA_DEVICE=N` for the single-device tests (`internal/cuda`, `internal/cublas`);
- `ORBIX_PP_DEVICES=a,b,c,d` for the TP/PP/EP/DCP tests in `internal/llama` and `internal/qmat` (four cards; eight
  cards also run PP8 and TP8).

If the free cards are 4–7, point the helpers at them:

```bash
ORBIX_CUDA_DEVICE=4 ORBIX_PP_DEVICES=4,5,6,7 just check
```

or remap at the driver level, which also moves tests that open index 0 directly:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 ORBIX_PP_DEVICES=0,1,2,3 just check
```

The remap form is what gets `TestContextMemInfo` onto a free card; inside the process the four
devices are then indices 0–3. Without a CUDA driver the GPU tests skip instead of failing.

## Verifying that a test can tell right from wrong

A test's discriminating power comes from changing the code and rerunning, not from reading it.

- **`go build` before `go test`.** An injection that does not compile makes `go test` report the
  previous binary's result. Two rounds once concluded "the test does not catch this" when the
  package had simply failed to build.

- **Confirm the injection hit its target.** `str.replace` without a qualifier hits the first
  occurrence, so a construction that appears twice can be tested in the wrong place. Run
  `git diff` before trusting the result.

- **The injected change must be observable.** `_ = make([]byte, 64)` is removed by the compiler,
  so a green suite means nothing was injected. Writing to a package-level variable was what made
  an allocation assertion fail as intended.

- **Do not assert against the same constant the code uses.** Changing the constant moves both
  sides and the test passes. Write the literal value.

- **Restore immediately**, in the same command, and confirm with `git status --short`. Keep the
  original with `cp file /tmp/file.bak` rather than relying on `git stash`.

- **Never read a command's exit status through a pipe.** `orbix serve ... | head -3; echo $?`
  prints `head`'s status, not the server's. This has produced a false "the product is broken"
  conclusion five times in this repository, twice within minutes of writing the warning down, so
  the rule is mechanical: when a status is wanted, redirect the output instead.

  ```bash
  orbix serve --model M >/tmp/out.log 2>&1
  echo "exit=$?"        # orbix's own status
  cat /tmp/out.log
  ```

  `>/dev/null` works when the output is not needed at all. `set -o pipefail` inside a subshell
  also works, but it only helps the commands that failed -- a `head` that exited 0 still wins
  when the producer was killed by SIGPIPE.

  The same trap hides in `$(...)`: `if out=$(cmd | head -1); then` tests `head`.

- **Delete the code under test and see whether the test is still green.** AGENTS.md states this
  as the way to settle "there is no test for this"; it applies equally to a test that exists and
  does not discriminate. A `--timeout 0s` case asserting `err != nil` also passed for the
  connection failure the missing `--addr` produced, so deleting the whole timeout check left it
  green -- it was testing whether anything listened on the default port.

  The same reading works backwards on document guards. A test comparing `x != 5`, where the
  comment above quotes a number and the 5 is a separate copy of that same fact, will not notice
  the document being rewritten, because both sides still hold a 5. Read the number out of the
  document instead, or compare the two spellings against each other.

### Reading a survivor, and the three shapes it takes

An injected change that no test notices is a question, not a gap. Three answers cover every one seen in this
repository, and telling them apart changes what you do next:

- **Missing case.** No test passes the value the comparison separates. The refcount bound was
  exercised with id 99 against a four-block pool, which every spelling of `<`, `<=`, `>` and `>=`
  rejects; the boundary is `total` and `-1`, and neither was passed. Fix: add the case.
- **Paired guard.** Two places prevent the same outcome, so flipping either alone changes nothing
  a caller sees. A zero-length span is dropped twice -- once where it is built, once where spans
  are trimmed -- and flipping both is what turns the suite red. Fix: nothing; say in a comment
  which two guards pair up, and assert the end property rather than which one acted.
- **Unreachable or equivalent.** Locally it is `left < 0` where `left == 0` returns the same value
  either way, or an id one past the end that a fixture's own normalisation can never produce. Fix:
  a comment saying why, because a test here would pass without judging anything.

**A scan that stays at the same survivor count after new tests is not evidence those tests failed
to help.** The paired-guard shape above produces exactly that: the count does not move because the
second guard is still doing the work. Read the site before concluding the test is toothless, and
read it by weakening *both* guards rather than one. The round that found this is in
[engineering notes](engineering-notes.md), which is where per-run counts belong.

### Arithmetic constants

A constant inside an expression is the kind of site that hides longest. `internal/quant/dequant.go`
is almost entirely such constants -- the `-8`
that puts a Q4_0 code in the range -8..7, the `-16` and `hi<<4` that rebuild a Q5_0 code, the
`>> 4` that takes a high nibble -- and a wrong one there produces plausible numbers rather than a
crash, which is the failure mode that hides longest.

There is no recipe for these; do it by hand, one constant at a time, with the same discipline:

```bash
cp internal/quant/dequant.go /tmp/dq.bak
trap 'cp /tmp/dq.bak internal/quant/dequant.go' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# change exactly one constant, then:
go test ./internal/quant/ -count=1
```

**The trap is not ceremony.** Without it, interrupting the run -- Ctrl-C, a shell that closes, a
`kill` from a timeout -- leaves the edited constant in the tree, and the next `go build` compiles
it. Checked here: a script holding the edit was sent SIGTERM and the file stayed modified,
with `git status --short` showing it.

The signal traps turn a signal into `exit`, so the `EXIT` arm runs the same restore. Writing
`trap ... EXIT INT TERM` in one line looks equivalent and is not: bash defers a handler until the
running child finishes, so a signal arriving while `go test` is in flight fires it only after that
child exits.

**Bash defers even that, by one child.** Sending `TERM` to the shell's own pid while it waits on
`go test` runs the handler after that child returns -- which is not an interruption at all.
Checked here: the edit survived both the one-line form and the `exit N` form when the
signal went to the pid alone, and was restored immediately when it went to the process group
(`kill -TERM -$pgid`), because the child died with it. So a run whose timeout targets one process
can still leave the tree modified; `git status --short` after it is the check that catches that,
and `kill -9` is a case no trap covers.

A run that changed `-8` to `-7`, `-16` to `-15` and `>> 4` to `>> 3` in turn had the suite fail
each time, so the decoder's own tests do pin its arithmetic. That is the result to expect from a
package whose tests compare against ggml's published layouts; the point of the exercise is to
know it rather than assume it.

**An arithmetic mutation is only convincing if the constant is the only thing changed.** Typing
two edits into one attempt is the same mistake as an unverified `str.replace` -- the failure then
belongs to whichever edit mattered, and the one that did not is now recorded as covered.

## When CI is red and everything is green locally

Check whether the two environments differ in something a test reads, rather than in the code.

The longest instance of this: a test read `git tag` to check a release name. A developer checkout
has the tags; `actions/checkout` defaults to a depth-1 clone with none. CI was red for three days
across five runs while every local `just check` passed, because nothing compared the two
conditions.

Reproducing it takes one command:

```bash
git clone --depth 1 file:///path/to/repo /tmp/shallow
cd /tmp/shallow && go test -count=1 ./...
```

To confirm the cause rather than guess it, `git fetch --unshallow --tags` in that clone and run
the same test again.

That test is gone -- it went with the rest of the self-built guards in 766c9e0 -- so no job sets
`fetch-depth: 0` for its sake any more. `release.yml`'s `publish` job still does, and its reason
is different: `git describe` reads the tags to produce the released version. The rule that
survives is the one the reproduction above demonstrates: **run the suite in a shallow clone
before blaming the code**, and if a test needs history or tags, say so in a comment beside that
job's checkout step.

The general shape: **before concluding a test is wrong, check whether it is being given what it
reads.** A test that passes locally and fails in CI is usually reading the environment.

## When a test's bound is really a measurement of the machine

`TestTCPResetStopsGeneration` asserted that fewer than `budget/4` tokens were generated after a
client sent a TCP reset. It passed on linux (2 tokens) and failed on darwin (26).

The engine was not at fault. Writing to a reset socket keeps succeeding until the peer's RST is
processed, so the engine can finish batched rounds and count those tokens as delivered. How many
fit depends on the socket buffer and how fast the loopback is.

Raising the bound does not fix this, and the first attempt at it looked reasonable: the whole
budget instead of a quarter. Injecting `Cancel: nil` then showed the run stops at the *window*,
32 of 40 -- under the new bound, so a broken engine would have passed. **A bound that the
injection cannot cross is not a bound.**

What separates the two cases without depending on timing is which way the sequence ended:
cancelled ends `FinishCancel`, not cancelled ends `FinishLength`. Measured both ways after two
chunks each. The test asserts the reason now.

The general shape: **when a test's number changes with the machine, assert a state instead of a
quantity.** Enum values, flags and recorded reasons do not move when the hardware does.

## A note on what "no production caller" means

Zero callers is a question, not a conclusion. Three normal explanations cover most of them:

- **A serial reference for a parallel path.** `kernel.MatMul`, `MatVec` and `Dot` exist so the
  parallel versions have something to compare against.
- **Exported for tests, and documented as such.** `gguf.OpenCount` says so in its first line.
- **Called by a test helper.** `f16.FromFloat32` looks uncalled until you notice that
  `dequant_test.go`'s `encodeF16` is a caller; a scan that excludes `_test.go` from "production"
  cannot see it.

Before deleting an exported API, run `grep -rn "<name>(" --include=*.go` across the whole tree,
tests included, and rule out all three.
