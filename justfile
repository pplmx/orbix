# Orbix development entry points.
#
# CGO_ENABLED=0 is exported for every recipe rather than inherited from the environment,
# because a build that accidentally picks up CGo is the one failure mode this project cannot
# tolerate. Exporting it here means the recipes stay correct even if the caller exported
# CGO_ENABLED=1.
#
# `set shell` is bash with -u: an unset variable in a recipe is an error rather than an empty
# string. That is the behaviour the previous Makefile got from `set -e` plus explicit checks,
# and it is what keeps a typo from turning into a silent no-op.

set shell := ["bash", "-uc"]

BIN := "bin/orbix"
PKG := "./..."
VERSION := `git describe --tags --always --dirty 2>/dev/null || echo dev`
COMMIT := `git rev-parse --short HEAD 2>/dev/null || echo none`
DATE := `date -u +%Y-%m-%dT%H:%M:%SZ`
LDFLAGS := "-s -w -X main.version=" + VERSION + " -X main.commit=" + COMMIT + " -X main.date=" + DATE

export CGO_ENABLED := "0"

# Every platform the project claims to build for. The list is short on purpose: each entry is
# a platform somebody runs the binary on, and a platform with no user is a build that breaks
# without anyone noticing.
CROSS_TARGETS := "linux/amd64 linux/arm64 darwin/amd64 darwin/arm64 windows/amd64"

# Per-target fuzz budget. A run that reports FAIL has written the input to the package's
# testdata/fuzz, and that file belongs in the commit that fixes it.
FUZZTIME := env("FUZZTIME", "30s")

# The commit range `just commits` checks. Defaults to a whole branch; a shallow CI checkout has
# no origin/main, so the workflow passes its own range explicitly.
RANGE := env("RANGE", "origin/main..HEAD")
MODEL := env("MODEL", "")
FIXTURE := env("FIXTURE", ".cache/stress.gguf")

# Which tests `just mutate` runs against each flip: `pkg` for the package named on the command
# line, `all` for the whole repository. Declared here because just rejects a command-line override
# of a variable the file never mentions, so the assignment has to exist even though the recipe
# reads it through the environment.
SCOPE := env("SCOPE", "pkg")

# The local gate. `just` with no arguments runs this.
default: check

# compile the orbix binary into bin/
build:
    @mkdir -p "$(dirname {{BIN}})"
    go build -trimpath -ldflags '{{LDFLAGS}}' -o {{BIN}} ./cmd/orbix
    @echo "built {{BIN}} ({{VERSION}})"

# run the unit test suite with CGo disabled
test:
    @# -count=1 disables the test result cache. A cached pass is a pass that did not run, and
    @# the gate exists to run things: a contributor who changes a test helper and sees green
    @# from a cached binary has learned nothing.
    go test -count=1 {{PKG}}

# run the unit test suite under the race detector
test-race:
    @# The race detector requires cgo, so this recipe overrides the CGo ban for itself only.
    @# That does not weaken the build: the ban exists so no shipping binary ever links C, and
    @# this recipe produces no binary -- it is a test instrument. Without the override the
    @# recipe could never have succeeded, because CGO_ENABLED=0 is exported to every recipe.
    @# -tags race makes the build detectable from a test. go doesn't define one for -race, and
    @# timing assertions have to know: race instrumentation slows the binary by several times,
    @# so a wall-clock budget that measures the algorithm would measure the instrumentation
    @# instead.
    CGO_ENABLED=1 go test -count=1 -race -tags race {{PKG}}

# check the suite for order dependencies and state leaks
isolate:
    @# Two properties `test` cannot show, because it runs each package once in source order.
    @#
    @# -shuffle=on runs each package's tests in a different order. A test that only passes
    @# because an earlier one left something behind -- a package-level table, a file, an
    @# environment variable -- fails here and names its seed, so the failure reproduces.
    @#
    @# -count=2 runs every test twice in one process. A test that is not idempotent, or that
    @# closes something the second run needs, fails on the second pass. The engine and the
    @# paged cache hold the state that matters, but the flag is cheap everywhere.
    @#
    @# Not part of `check`: a shuffled failure names a seed rather than a bug, and the gate
    @# is meant to answer yes or no. Run this after touching test helpers, package-level
    @# variables, or anything with a Close.
    go test -count=2 -shuffle=on {{PKG}}

# Writes a synthetic checkpoint big enough for `just stress` to interrupt.
#
# The same generator the test suite uses, scaled up. Random weights, so the generated text is
# meaningless -- the stress script measures whether a disconnect is handled, not what the model
# said. Pass FIXTURE= elsewhere to keep it out of the tree; the default lands in .cache.
fixture:
    @mkdir -p "$(dirname {{FIXTURE}})"
    @go run ./scripts/genfixture -out {{FIXTURE}}

# The release workflow builds through docker/build-push-action, which handles buildx, QEMU and
# the manifest list. This recipe builds one architecture on the machine it runs on, which is what
# a developer wants to test with -- reproducing a two-platform manifest locally would need an
# emulator for no benefit.
#
# The image is not published anywhere: this is for checking that the Dockerfile still builds and
# that the version string inside agrees with the checkout.
#
# build the container image locally, with the same metadata a release passes
docker:
    @command -v docker >/dev/null 2>&1 || { \
        echo "docker not found: the container image cannot be built here" >&2; \
        exit 1; \
    }
    docker build \
        --build-arg VERSION={{VERSION}} \
        --build-arg COMMIT={{COMMIT}} \
        --build-arg DATE={{DATE}} \
        -t orbix:dev \
        .
    @docker run --rm orbix:dev version

# drive a race-enabled server with concurrent mixed load
stress:
    @# The race detector needs cgo, and the server it instruments is the thing under test, so
    @# this builds a race binary rather than reusing bin/orbix. Like `test-race`, it produces no
    @# shippable artifact.
    @#
    @# What this covers that `test-race` cannot: the unit tests only race the concurrency that
    @# appears in them. This exercises the paths a deployed server actually mixes -- plain
    @# requests, SSE streams, and clients that disconnect mid-stream -- against one engine, which
    @# is where KV block recycling and goroutine teardown collide.
    @#
    @# Needs a model that generates for long enough to interrupt. Either a real checkpoint
    @# (`just MODEL=/path/to.gguf stress`) or one from `just fixture`, which writes a scaled-up
    @# gguftest fixture to .cache: `just fixture && just MODEL=.cache/stress.gguf stress`. The
    @# default in-repo fixture is too small -- it finishes in single-digit milliseconds, so no
    @# client gets a chance to hang up -- but the scaled one is not: it reported 3 cancelled on
    @# two consecutive runs.
    @test -n "{{MODEL}}" || {         echo "stress: needs MODEL=<checkpoint>, or run 'just fixture' and pass .cache/stress.gguf" >&2;         exit 1; }
    @mkdir -p .cache
    @CGO_ENABLED=1 go build -race -o .cache/orbix-race ./cmd/orbix
    @scripts/stress.sh .cache/orbix-race "{{MODEL}}"

# cross-check a GGUF file against an independent parser, tensor by tensor
xcheck:
    @# The readers a repository can compare against itself are all its own: the parser, its
    @# fixtures, and the converter that wrote them. A wrong assumption in that set is invisible
    @# to every test built on it, and it is exactly the kind of assumption -- a dimension order,
    @# a block layout, where a tensor's bytes begin -- that produces plausible numbers rather
    @# than a crash. The `gguf` Python package is an implementation nobody here wrote, so it is
    @# the second opinion.
    @#
    @# Compares type, dimensions and SHA-256 of the stored bytes for every tensor, so a wrong
    @# offset fails even when the shape agrees. Measured on four files -- 33, 57, 201 and 290
    @# tensors -- all agreeing; shifting the reported offset by one byte fails every tensor that
    @# has a neighbour, which is the property this exists for.
    @#
    @# Needs uv for the Python side and ./bin/orbix for the Go side, for the same reason `docs`
    @# and `hooks` are separate recipes: a contributor with only the Go toolchain should not be
    @# blocked by a check that needs Python.
    @command -v uv >/dev/null 2>&1 || { \
        echo "uv not found: install it (https://docs.astral.sh/uv/) or skip this check"; \
        exit 1; \
    }
    @test -n "{{MODEL}}" || { echo "xcheck: needs MODEL=/path/to.gguf" >&2; exit 1; }
    @test -x {{BIN}} || { echo "xcheck: {{BIN}} not found; run \`just build\` first" >&2; exit 1; }
    uv run --with gguf python3 scripts/gguf_xcheck.py "{{MODEL}}" {{BIN}}

# cross-check the chat template subset against real Jinja2
jinja-diff:
    @# internal/chat evaluates a subset of Jinja2, and its own tests compare against strings
    @# typed by hand -- which can share a blind spot with the code. Real Jinja2 is an
    @# implementation nobody here wrote, so it is the second opinion, the same role gguf plays
    @# for the container. No model file is needed: the corpus is in the script.
    @#
    @# This ran by hand only until 2026-11-26, and the cost of that is measured: `namespace()`
    @# was implemented in 2605ec3 while still listed as unsupported here, so the tool exited 1
    @# from that commit onward and nothing noticed. A gate nobody runs is not a gate.
    @#
    @# Needs uv for the Python side, for the same reason `docs` and `hooks` are separate
    @# recipes: a contributor with only the Go toolchain should not be blocked by a check that
    @# needs Python. It does need `go`, because the Go side is built from the script at run time.
    @command -v uv >/dev/null 2>&1 || { \
        echo "uv not found: install it (https://docs.astral.sh/uv/) or skip this check"; \
        exit 1; \
    }
    uv run --with jinja2 python3 scripts/jinja_diff.py

# cross-check the pre-tokenizer against the pattern OpenAI published
xcheck-pre:
    #!/usr/bin/env bash
    # The expectations in internal/tokenize come from llama.cpp's expressions, so a misreading
    # of either the pattern or the reference is repeated in both the code and its test. The
    # script transcribes GPT-2's regex from openai/gpt-2 and the Llama 3 one from the BPE
    # tokenizer's source, so the two sides are written from different origins.
    #
    # A shebang recipe because this is two commands with a temporary file between them: the
    # dump test writes the Go side's output and the script compares it. A plain recipe would
    # not carry the environment variable from one line to the next -- each line of a plain
    # recipe is its own shell, which is the mistake the `just fuzz` recipe documents at length.
    #
    # The dump lands under $TMPDIR rather than in .cache/: the script takes a path, so writing
    # it into the tree would leave an untracked artifact behind on every run.
    set -euo pipefail
    command -v uv >/dev/null 2>&1 || { \
        echo "uv not found: install it (https://docs.astral.sh/uv/) or skip this check"; \
        exit 1; \
    }
    out=$(mktemp -d)
    trap 'rm -rf "$out"' EXIT
    ORBIX_PREDUMP="$out/pre.json" go test ./internal/tokenize/ -run TestDumpPreSplit -count=1
    uv run --with regex python3 scripts/pre_xcheck.py "$out/pre.json"

# cross-check the dequantizers against ggml's published block layouts
xcheck-quant:
    #!/usr/bin/env bash
    # internal/quant's own comment says an interleaving mistake yields a "plausible-looking but
    # completely scrambled matrix", which passes any test written from the same reading. The
    # script decodes the same bytes from quantize.c's layout, independently.
    set -euo pipefail
    command -v uv >/dev/null 2>&1 || { \
        echo "uv not found: install it (https://docs.astral.sh/uv/) or skip this check"; \
        exit 1; \
    }
    out=$(mktemp -d)
    trap 'rm -rf "$out"' EXIT
    ORBIX_QUANTDUMP="$out/q.json" go test ./internal/quant/ -run TestDumpDequant -count=1
    uv run --with numpy python3 scripts/quant_xcheck.py "$out/q.json"

# cross-check RoPE against numpy, from the rotation's definition
xcheck-rope:
    #!/usr/bin/env bash
    # A wrong pairing (adjacent versus half-offset) or a wrong frequency produces plausible
    # floats rather than an error, so the Go tests -- which pin the same reading -- cannot see
    # it. The script rotates the same input with numpy from the RoFormer definition.
    set -euo pipefail
    command -v uv >/dev/null 2>&1 || { \
        echo "uv not found: install it (https://docs.astral.sh/uv/) or skip this check"; \
        exit 1; \
    }
    out=$(mktemp -d)
    trap 'rm -rf "$out"' EXIT
    ORBIX_ROPEDUMP="$out/rope.json" go test ./internal/llama/ -run TestDumpRope -count=1
    uv run --with numpy python3 scripts/rope_xcheck.py "$out/rope.json"

# cross-check gguftest's synthetic fixture against the Python gguf parser
xcheck-fixture:
    @# The fixture is what most tests in this repository run on, and it is parsed by the same
    @# reader those tests exercise -- so a wrong field in it is invisible everywhere
    @# downstream. Parsing the same bytes with an independent implementation is the only way
    @# to see that. The script writes the fixture through a Go test it generates on the spot,
    @# so there is nothing to run first -- but it does need ./bin/orbix to read the file back,
    @# so `just build` has to have run.
    @command -v uv >/dev/null 2>&1 || { \
        echo "uv not found: install it (https://docs.astral.sh/uv/) or skip this check"; \
        exit 1; \
    }
    @test -x {{BIN}} || { echo "xcheck-fixture: {{BIN}} not found; run \`just build\` first" >&2; exit 1; }
    uv run --with gguf python3 scripts/fixture_xcheck.py

vet:
    go vet {{PKG}}

# format every Go file
fmt:
    gofmt -l -w .

# run golangci-lint
lint:
    #!/usr/bin/env bash
    set -euo pipefail
    command -v golangci-lint >/dev/null 2>&1 || {
        echo "golangci-lint not found: install it (https://golangci-lint.run/docs/welcome/install/) or run CI's check job"
        exit 1
    }
    # .golangci.yml is a v2 configuration and golangci-lint v1 refuses to read one. Its own
    # message is about the config file rather than the toolchain, so a reader has no way to
    # learn that the fix is a different binary, and `just check` goes red on a clean tree --
    # the failure mode this gate exists to prevent. Measured with mise resolving v1.64.8
    # while CI pins v2.15.0: check failed with "you are using a configuration file for
    # golangci-lint v2 with golangci-lint v1".
    #
    # A shebang recipe rather than a plain one: the body is handed to bash verbatim, so `$`
    # needs no escaping. The first attempt wrote `$$` in a plain recipe and just turned it
    # into the PID, which made the version probe a file name.
    #
    # The check used to look only at `command -v golangci-lint` -- the first match on PATH --
    # and refuse when it was v1. That is right about what it measures and wrong about what a
    # contributor can act on: with both versions installed, PATH order decides, and the gate
    # reported a missing toolchain while a working v2 sat one directory further along.
    # Measured on this host: mise's shim resolves v1.64.8 first, v2.15.0 third, and
    # `just check` failed on an otherwise clean tree until the absolute path was typed by hand.
    #
    # So: walk every candidate and take the first that reports major 2. `type -ap` is what makes
    # that possible without guessing install locations, and it is a bash builtin the shebang
    # already requires. The candidates go into an array because just reads a recipe body by
    # indentation: a string carrying a literal newline ends the recipe, and a `$(printf ...)`
    # that would have carried one loses its trailing newline to command substitution.
    mapfile -t candidates < <(type -ap golangci-lint 2>/dev/null || true)
    picked=""
    seen=()
    report=()
    for bin in "${candidates[@]}"; do
        [ -n "$bin" ] || continue
        # A path can appear twice on PATH; probe and report each one once.
        case " ${seen[*]:-} " in *" $bin "*) continue ;; esac
        seen+=("$bin")
        # The major number is the first digit run after "version". v1 prints "version v1.64.8"
        # and v2 prints "version 2.15.0"; the leading `v` is optional.
        v="$("$bin" --version 2>/dev/null | sed -n 's/.*version v\{0,1\}\([0-9][0-9]*\).*/\1/p' | head -1)"
        if [ "${v:-}" = "2" ]; then
            picked="$bin"
            break
        fi
        report+=("${v:-unknown}  $bin")
    done
    if [ -z "$picked" ]; then
        echo "no golangci-lint v2 on PATH: .golangci.yml is a v2 config and v1 refuses to read it"
        for row in "${report[@]}"; do
            echo "  $row"
        done
        echo "install golangci-lint v2 (CI pins v2.15.0): https://golangci-lint.run/docs/welcome/install/"
        exit 1
    fi
    "$picked" run

# run kernel and engine benchmarks
bench:
    go test -run '^$' -bench . -benchmem {{PKG}}

# The targets live beside the code they check and `just test` runs their seed corpus on every
# run, which is what keeps a known crash from coming back. This recipe is for finding new ones:
# it runs each target for FUZZTIME, so a full pass costs a couple of minutes and is worth doing
# before a release rather than on every save.
#
# run every fuzz target for a short time
fuzz:
    #!/usr/bin/env bash
    set -euo pipefail
    for pkg in $(go list ./...); do
        dir=$(go list -f '{{'{{'}}.Dir{{'}}'}}' "$pkg")
        # Anchored to the line start and to a full declaration: an unanchored
        # "func Fuzz[A-Za-z0-9_]*" also matches prose that mentions the phrase, and
        # gatesdoc_test.go does discuss `func Fuzz` in a comment. That produced a target
        # named "Fuzz", whose -fuzz "^Fuzz$" matched nothing, and `set -e` then stopped the
        # loop -- so five packages after quant were never fuzzed at all. A recipe that
        # scrapes source text has to say what a declaration looks like, not what it starts with.
        targets=$(grep -hoE '^func Fuzz[A-Za-z0-9_]*\(f \*testing\.F\)' "$dir"/*_test.go 2>/dev/null \
            | sed -E 's/^func (Fuzz[A-Za-z0-9_]*)\(.*/\1/' | sort -u || true)
        for t in $targets; do
            echo "==> $pkg $t ({{FUZZTIME}})"
            # The `$` is written `\$`: a shebang recipe's body is handed to bash as written,
            # so `$$` there is bash's PID, not just's escape for a literal dollar. That made
            # the pattern `^FuzzParse1234`, which matches no target.
            out=$(go test "$pkg" -run '^$' -fuzz "^$t\$" -fuzztime {{FUZZTIME}} 2>&1) || {
                printf '%s\n' "$out"
                exit 1
            }
            # Go answers a -fuzz regexp matching nothing with this warning and exit 0, so
            # without the check the recipe exits "ok" having fuzzed nothing -- which is how
            # the `$$` bug above survived: every run reported success.
            if printf '%s' "$out" | grep -q 'no fuzz tests to fuzz'; then
                echo "$t matched no fuzz target in $pkg" >&2
                exit 1
            fi
            printf '%s\n' "$out" | tail -2
        done
    done
    echo "fuzz: ok"

# the full local gate - format, vet, test, lint
check: vet test lint
    #!/usr/bin/env bash
    set -euo pipefail
    unformatted=$(gofmt -l .)
    if [ -n "$unformatted" ]; then
        echo "gofmt needed on:"
        echo "$unformatted"
        # Name the recipe that fixes it. check reports rather than rewrites -- a gate that
        # edited the tree would make "did I change this?" unanswerable -- so the fix has to be
        # somewhere, and it is `just fmt`.
        #
        # Single quotes, not double: this body is handed to bash as written, so backticks in a
        # double-quoted string are command substitution. The first draft did that and printed
        # "run internal/engine/zz_fmt.go to fix" -- it ran the filename.
        echo 'run `just fmt` to fix'
        exit 1
    fi
    echo "check: ok"

# lint Markdown with rumdl
docs:
    @# CI runs this as its own job, and the repository's convention is that Markdown is code:
    @# the README is the entry page, everything under docs/ is the body, and each package's
    @# doc.go is its authoritative description, so a malformed table or a broken link is a
    @# defect like any other. It walks the tree, so a page under docs/ is linted whether or
    @# not the README links it; what it does not see is the package doc.go files, which are Go.
    @# It is a separate recipe rather than part of `check` because rumdl is a Python-era tool
    @# that a Go-only contributor may not have, and `check` should stay runnable with the Go
    @# toolchain and golangci-lint alone.
    @command -v rumdl >/dev/null 2>&1 || { \
        echo "rumdl not found: install it (https://rumdl.dev) or run CI's docs job"; \
        exit 1; \
    }
    rumdl check .

# run the pre-commit hooks over every tracked file
hooks:
    @# The hooks check what `just check` cannot see -- trailing whitespace and final newlines in
    @# non-Go files, YAML/TOML/JSON syntax, merge-conflict markers. Measured: a whitespace-only
    @# line appended to a workflow file left `check` green.
    @#
    @# A separate recipe because prek is a Rust binary that a Go-only contributor may not have,
    @# for the same reason `docs` is separate from `check`. CI runs it as its own job with
    @# --all-files, which is the same command.
    @command -v prek >/dev/null 2>&1 || { \
        echo "prek not found: install it (https://prek.j178.dev) or run CI's prek job"; \
        exit 1; \
    }
    prek run --all-files

# check commit messages against the Conventional Commits format
commits:
    @# The commit-msg hook does this for each commit as it is made, but a hook only runs where
    @# `prek install` ran. CI needs the same check over a range rather than one message, and
    @# `cz check --rev-range` is that command. prek's file-oriented run cannot substitute:
    @# commit-msg hooks need a message file and are skipped by `prek run --all-files`.
    @command -v cz >/dev/null 2>&1 || { \
        echo "cz not found: install commitizen (https://commitizen-tools.github.io/commitizen/)"; \
        exit 1; \
    }
    @# An empty range is not a pass. cz exits 3 with "No commit found", which reads as a tool
    @# failure; the case that produces it here is a checkout whose origin/main is already at
    @# HEAD -- a local clone made from the working repository, where there is nothing to check.
    @# Said plainly so the message names the situation rather than the tool's internal code.
    @# One shell line on purpose: `just` runs each recipe line in its own shell, so an `exit`
    @# inside a multi-line `if` leaves the rest of the recipe running.
    @n=$(git rev-list --count {{RANGE}} 2>/dev/null || echo 0); \
    if [ "$n" = "0" ]; then \
        echo "commits: {{RANGE}} is empty, so there is nothing to check;"; \
        echo "         pass RANGE=<base>..HEAD to choose the range (CI uses its push range)"; \
        exit 0; \
    fi; \
    cz check --rev-range {{RANGE}}

# build every supported platform with CGo disabled
cross:
    #!/usr/bin/env bash
    set -euo pipefail
    for target in {{CROSS_TARGETS}}; do
        os=${target%/*}
        arch=${target#*/}
        ext=""
        if [ "$os" = "windows" ]; then ext=".exe"; fi
        out="bin/orbix-$os-$arch$ext"
        echo "building $out"
        GOOS=$os GOARCH=$arch go build -trimpath -ldflags '{{LDFLAGS}}' -o "$out" ./cmd/orbix
        # A build that silently acquired cgo would still compile and still start, so the setting
        # Go records in the binary is read back rather than trusted. `go version -m` parses that
        # record; it works for every target, including the four this host cannot run, and it is
        # the same command CI's "verify no CGo" step uses -- so a green local cross means that
        # step will be green too.
        if ! go version -m "$out" | grep -q 'CGO_ENABLED=0'; then
            echo "$out was not built with CGO_ENABLED=0" >&2
            exit 1
        fi
    done

# A skip is not a failure, and a rising count is how coverage disappears without anything going
# red: every one of these needs a checkpoint or a fixture the runner does not have. The gate cannot
# show it -- `just test` runs without -v, and a second -v pass inside check would double the
# suite's time -- so it is its own recipe, for when the question is "what am I not testing"
# rather than "does it pass".
#
# Counts the tests this tree skips, which is the number CI prints on every run.
#
# The `|| true` on the old version made the recipe report zero for two different situations:
# a run that skipped nothing, and a run that failed before reaching any skip. Measured on a
# throwaway module with one failing and one skipping test: the pipeline printed `count=1 exit=0`
# while `go test` alone exited 1. The count itself was unaffected here because grep -c still sees
# the skip line, but the exit status said the suite was fine.
#
# So the test exit is captured before the grep rather than after it. A failing suite still prints
# its skip count -- that number is what this recipe is for -- and then fails, because a recipe
# whose whole purpose is to report on a suite must not report on one that did not run.
skips:
    #!/usr/bin/env bash
    set -euo pipefail
    log=$(mktemp)
    trap 'rm -f "$log"' EXIT
    status=0
    # The gate count goes with the skip count because the number alone is unreadable: 10 on a
    # machine with six checkpoints and 10 on a machine that lost one of them are different news,
    # and the two figures sit in different documents. Printed first, so a run that fails later
    # still says which shape it was measuring.
    gates=0
    for v in MODEL QWEN2_MODEL QWEN3_MODEL GEMMA_MODEL GEMMA2_MODEL GEMMA3_MODEL \
             MISTRAL_MODEL MIXTRAL_MODEL MODEL_KQUANT MODEL_Q4_1 MODEL_Q5_0 MODEL_Q5_1 \
             MODEL_IQ4_NL CODER_MODEL; do
        if [ -n "${!v:-}" ]; then gates=$((gates + 1)); fi
    done
    printf 'gates set: %d of 14\n' "$gates"
    go test ./... -count=1 -v >"$log" 2>&1 || status=$?
    printf 'skipped: %s\n' "$(grep -ac '^--- SKIP' "$log" || true)"
    if [ "$status" -ne 0 ]; then
        echo "just skips: the suite failed (exit $status), so this count describes a broken run" >&2
        exit "$status"
    fi

# Coverage measured the only way it answers "is this dead code": every package instrumented, every
# package's tests running.
#
# The plain form, `go test -cover ./pkg`, instruments only `pkg`, so a function called from a test
# in another package reads 0%. AGENTS.md records that as a trap -- `Float32s` shown at 0% while
# tokenize's tests call it constantly -- but nothing produced the other number, so each case had to
# be chased by hand. Measured with -coverpkg=./... no package of the engine has a function at 0%; what remains is
# three `main` functions and scripts/count.go, which has no test file. Six others that read 0% per package (gguf's Float32s and Int32s,
# tokenize's FIMMarkerNames and PreName, llama's DefaultBlockSize before it got a test) are all at
# 100% here.
#
# Two of the six remaining are `main` in cmd/orbix and scripts/genfixture -- nothing can call those.
# The other four are scripts/count.go's own helpers, and that package has no test file at all: it is
# a development tool, not a layer of the engine. Both groups are why this recipe prints the list
# rather than asserting it is empty.
#
# Slow, because instrumentation applies to every package on every run: about 50s against the plain
# form's 35s. That is why it is not in `check`.
coverage:
    #!/usr/bin/env bash
    set -euo pipefail
    out=$(mktemp)
    trap 'rm -f "$out"' EXIT
    go test -coverpkg=./... -coverprofile="$out" ./... >/dev/null
    # -func prints one line per function; the total row is dropped so it does not look like a
    # function nobody calls.
    go tool cover -func="$out" | grep -v '^total:'
    echo
    echo "functions at 0%:"
    go tool cover -func="$out" | awk '$3=="0.0%" {print "  " $0}'

# Flips one boolean return at a time in a source file and reports which flips the suite notices.
#
# `just coverage` says a line never ran; this says whether the tests can tell when it changes.
# They are different questions, and the second is the one that found a handler writing two JSON
# documents while every test decoded the first: checkModel's `return false` was reachable and
# covered, and flipping it to true still left the suite green.
#
# Every candidate is mutated, rebuilt and rerun on its own, so a file with twenty sites takes
# twenty passes. Only `return true` and `return false` on a line by themselves are candidates --
# the narrow shape whose flip cannot change the syntax around it. A flip that fails to build is
# reported as such rather than counted as caught, because a site the compiler rejects proves
# nothing about the tests.
#
# What a survivor means depends on reading the site: a rejection path whose response was already
# written before the value is read is mutation-equivalent, and a branch whose comment says it
# cannot be reached is documented rather than untested. The recipe finds them; it cannot judge
# them.
#
# PKG and FILE pick the target. PKG is the import path used for the test run and FILE the source
# file, which are not derivable from each other for the top-level cmd package.
#
# SCOPE decides which tests run against the flip. `pkg` is the package named by PKG, `all` is
# everything.
#
# The narrow default reports false survivors, and that is not a corner case -- it is what a
# fixture package looks like. internal/gguftest builds the GGUF files that llama, engine and server
# test against, and almost nothing in gguftest's own tests reads the weights those fixtures carry:
# flipping `return true` inside `isNorm` (which decides whether a tensor gets 1s or pseudo-random
# values) left `go test ./internal/gguftest` green while `go test ./...` failed in internal/llama
# and internal/server. So both of that function's sites read as survivors under SCOPE=pkg, and a
# reader would have written them down as a gap in the repository's tests. Measured 2026-11-29.
#
# The same applies in reverse: a survivor in internal/llama may be caught by internal/engine's
# tests, which drive the model end to end. Prefer SCOPE=all when the site is in a package other
# packages build on, and treat the narrower run as the quick pass rather than the verdict.
#
# One caveat about SCOPE=all: it runs internal/arch, whose guards compare documents against line
# counts. A flip that changes the number of lines in a file -- which is not the flip's point, but is
# what happens when a `return true` becomes `return false` on a line of its own and stays on one
# line -- can then be reported as `caught` by a size-table guard rather than by a test of the
# behaviour. That is a false "caught", the mirror of the false "survived" above, and it cost a
# round here: a flip in internal/server/server.go read as caught because internal/arch failed with
# "the document says 3536 test lines, measured 3694" -- a figure that was already stale from an
# unrelated new test file, not from the flip. Check that the package that failed is the one whose
# behaviour you meant to test before believing a `caught`, and make sure the tree is green before
# starting: `just mutate` has no way to tell a pre-existing failure from a flip it caused.
mutate file pkg:
    #!/usr/bin/env bash
    set -euo pipefail
    src="{{file}}"
    test_pkg="{{pkg}}"
    # Interpolated by just rather than read from the environment: SCOPE is a justfile variable
    # declared with env(), and a recipe's script does not inherit that assignment as an exported
    # shell variable. `SCOPE=all just mutate ...` therefore reached this line as an empty string,
    # and the recipe silently ran the narrow scope while the caller believed otherwise.
    scope="{{SCOPE}}"
    case "$scope" in
        pkg) test_args="./$test_pkg"; build_args="./$test_pkg" ;;
        all) test_args="./..."; build_args="./..." ;;
        *) printf 'unknown SCOPE %s: use pkg or all\n' "$scope" >&2; exit 2 ;;
    esac
    [ -f "$src" ] || { echo "no such file: $src" >&2; exit 1; }
    sites=$(grep -nE '^\s*return (true|false)$' "$src" | cut -d: -f1 || true)
    if [ -z "$sites" ]; then
        echo "no boolean returns in $src"
        exit 0
    fi
    backup=$(mktemp)
    cp "$src" "$backup"
    trap 'cp "$backup" "$src"; rm -f "$backup"' EXIT
    total=$(printf '%s\n' "$sites" | wc -l)
    printf '%s: %d candidate site(s), tests from %s\n' "$src" "$total" "$test_args"
    survived=0
    for line in $sites; do
        cp "$backup" "$src"
        # awk rather than a nested heredoc: just parses the recipe body for its own syntax, and a
        # second << inside a shebang recipe is parsed as justfile text.
        awk -v n="$line" 'NR == n { if ($0 ~ /true/) sub(/true/, "false"); else sub(/false/, "true") } { print }' \
            "$backup" > "$src"
        if ! go build "$build_args" 2>/dev/null; then
            printf '  line %s: build failed after the flip\n' "$line"
            continue
        fi
        if go test "$test_args" -count=1 >/dev/null 2>&1; then
            printf '  line %s: SURVIVED -- no test notices this flip\n' "$line"
            survived=$((survived + 1))
        else
            printf '  line %s: caught\n' "$line"
        fi
    done
    cp "$backup" "$src"
    # Exits 0 even when something survived. A survivor is a question, not a failure: the caller
    # has to read the site to decide whether it is mutation-equivalent, a documented unreachable
    # arm, or a gap. Exiting non-zero would make the recipe unusable in a script that scans a
    # whole package, where most survivors are expected and only the reading tells them apart.
    printf '%d of %d survived -- read each site before treating it as a gap\n' "$survived" "$total"

# Breaks a document claim and reports whether its guard notices.
#
# This is the document-side counterpart of `just mutate`: that one asks whether a test can tell
# when the code changes, this one asks whether a guard can tell when the document it protects is
# wrong. Both are needed because a guard can be present, be green, and no longer be looking.
#
# The recipe exists because that failure was found six times in one session, and each time by hand:
# deliberately corrupting the claim and watching the test. Doing it by hand is why only three of
# the twenty-odd document guards had ever been checked this way.
#
# The dangerous part of automating it is the silent no-op. A search string that no longer appears
# makes the edit a no-op, the guard stays green, and the report says the guard has no teeth when in
# fact nothing was tested. Measured once already: a run that substituted "14 个门禁" reported GREEN
# because the document actually says "由 **14** 个环境变量控制". So the recipe refuses to continue
# when the pattern misses, and it reports the byte delta instead of "passed".
#
# DOC is the file, PATTERN the text to replace, WITH what to replace it with, and GUARD the test to
# run. A pattern that matches more than once is replaced only at its first occurrence, which is
# what a reader changing one claim does too.
#
# GUARD's package is found by looking for the function, not by listing directories. The first
# version named `./internal/arch ./internal/quant` -- the two packages the guards happened to live
# in when it was written -- and `go test -run` on a name nothing matches exits 0. So a guard in
# `internal/llama` and a name that does not exist at all both reported GREEN, which reads as "this
# guard has no teeth" and is a conclusion about a test that never ran. Measured on both:
# TestModelsDocListsEverySupportedArchitecture and TestNoSuchGuardNamedPromptly each printed
# `GREEN after breaking it`. A run that cannot see the guard now exits 2 instead of answering.
#
# The `=== RUN` line is checked for the same reason one layer down: a package that does not compile
# exits non-zero without running the test, and that failure would be reported as RED -- a guard
# with teeth, when nothing was executed.
#
# Every argument is read from `$1`..`$4` and none is interpolated with `{{...}}`. just substitutes
# `{{...}}` into the script text before bash sees it, so a pattern containing an ordinary pair of
# backticks was evaluated as a command substitution: `just check-guard docs/models.md '`BF16`'
# 'BF17' TestModelsDocListsEveryDecodableFormat` printed `BF16: command not found`, replaced the
# empty string with the text `BF17`, and reported GREEN -- "this guard has no teeth" -- about a
# document that had not been touched. Most claims worth checking in this repository are written
# inside backticks, so that is the common case rather than an edge one. `set positional-arguments`
# keeps the words as words.
set positional-arguments

check-guard doc pattern with guard:
    #!/usr/bin/env bash
    set -euo pipefail
    doc="$1"
    pattern="$2"
    replacement="$3"
    guard="$4"
    [ -f "$doc" ] || { echo "no such file: $doc" >&2; exit 1; }
    before=$(grep -cF -- "$pattern" "$doc" || true)
    if [ "$before" -eq 0 ]; then
        printf '%s does not contain %s\n' "$doc" "$pattern" >&2
        echo "the substitution would be a no-op, so a green result would prove nothing" >&2
        exit 2
    fi
    # Anchored at the start of the line and followed by the signature, so a name quoted in a
    # comment does not send the search to a package that does not define it. Single-quoted so the
    # backslashes reach grep unchanged; TestCheckGuardRecipeFindsThePackageOfEveryTest reads this
    # very expression out of the justfile and applies it to every test declaration in the tree.
    files=$(grep -rlE "^func ${guard}\(t \*testing\.T\)" --include='*_test.go' . || true)
    if [ -z "$files" ]; then
        printf 'no _test.go file in this repository defines %s\n' "$guard" >&2
        echo "go test -run on a name nothing matches exits 0, so any verdict here would describe" >&2
        echo "a test that never ran; check the name" >&2
        exit 2
    fi
    pkgs=$(printf '%s\n' "$files" | while IFS= read -r f; do dirname "$f"; done | sort -u)
    backup=$(mktemp)
    log=$(mktemp)
    cp "$doc" "$backup"
    trap 'cp "$backup" "$doc"; rm -f "$backup" "$log"' EXIT
    # -c rather than a nested heredoc: just parses the recipe body for its own syntax, and a
    # second << inside a shebang recipe is parsed as justfile text. Same reason `mutate` uses awk.
    python3 -c 'import sys; p=sys.argv[1]; t=open(p).read(); open(p,"w").write(t.replace(sys.argv[2], sys.argv[3], 1))' \
        "$doc" "$pattern" "$replacement"
    if cmp -s "$doc" "$backup"; then
        echo "the edit changed nothing; the pattern matched bytes the file does not have" >&2
        exit 2
    fi
    wanted=$(printf '%s\n' "$pkgs" | wc -l)
    status=0
    # Unquoted on purpose: pkgs is a newline-separated list of package paths.
    go test $pkgs -run "^${guard}$" -count=1 -v >"$log" 2>&1 || status=$?
    ran=$(grep -cF "=== RUN   ${guard}" "$log" || true)
    if [ "$ran" -lt "$wanted" ]; then
        printf 'the guard ran %d time(s) across %d package(s) (go test exited %d)\n' \
            "$ran" "$wanted" "$status" >&2
        head -20 "$log" >&2
        echo "an edit was made and some package did not execute it -- a build failure there" >&2
        echo "would otherwise read as RED, which is a verdict on a test that never ran" >&2
        exit 2
    fi
    if [ "$status" -eq 0 ]; then
        printf 'GREEN after breaking it -- %s has no teeth (looked in %s)\n' "$guard" "$pkgs"
        exit 1
    fi
    printf 'RED after breaking it -- %s notices (looked in %s)\n' "$guard" "$pkgs"

# Prints the version cz would bump to and the changelog section it would write, then stops. The
# real bump is a person's decision: it writes a tag, and a tag is what `git describe` turns into
# the version a binary reports.
#
# show what the next release would be, without changing anything
release-preview:
    @command -v cz >/dev/null 2>&1 || { \
        echo "cz not found: install commitizen (https://commitizen-tools.github.io/commitizen/)"; \
        exit 1; \
    }
    cz bump --dry-run --yes

# `major_version_zero` is on in .cz.toml, so a breaking change before 1.0 bumps the minor rather
# than the major -- the project is pre-1.0 and says so in the README.
#
# bump the version, write CHANGELOG.md, and tag
release:
    @command -v cz >/dev/null 2>&1 || { \
        echo "cz not found: install commitizen (https://commitizen-tools.github.io/commitizen/)"; \
        exit 1; \
    }
    cz bump --yes

# The list mirrors .gitignore's artifact entries rather than naming only bin/: a `clean` that
# leaves 7 MiB of rumdl cache and stray test binaries is a clean that surprises the next person
# to look at the working tree.
#
# `coverage.*` is listed separately from `*.out` because it is a different name, not a different
# extension: `go test -coverprofile=coverage.out` is caught by the `*.out` pattern, but the same
# run redirected to coverage.html or coverage.txt -- which is what producing a browsable report
# looks like -- was left behind while .gitignore called it ignored.
#
# remove everything the build and the tools leave behind
clean:
    @# The compiler's own cache is shared across projects and lives outside the tree; removing
    @# it here would slow every other Go checkout on the machine.
    @rm -rf bin .rumdl_cache .cache
    @# `go build ./...` writes ./orbix at the module root; .gitignore lists it for the same
    @# reason and this list mirrors that one.
    @rm -f orbix
    @find . -name '*.test' -type f -delete
    @find . -name '*.out' -type f -delete
    @find . -name '*.prof' -type f -delete
    @find . -name 'coverage.*' -type f -delete
    @echo "clean: removed bin/, caches, and test/profiling artifacts"
