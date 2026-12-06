# Orbix development entry points.
#
# CGO_ENABLED=0 is exported here rather than inherited, so a caller who exported CGO_ENABLED=1
# cannot make a recipe build with CGo. `set shell` is bash with -u, so a typo in a variable name
# fails instead of expanding to an empty string.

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

# Write a synthetic checkpoint big enough for `just stress` to interrupt.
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

# Run go vet, a subset of `check`. Narrow it with `just PKG=./internal/gguf vet`.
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
    # A shebang recipe so the body reaches bash verbatim. Walk every golangci-lint on PATH and take
    # the first that reports major 2: .golangci.yml is a v2 configuration, and PATH order decides
    # which binary a bare `golangci-lint` resolves to.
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
            # The coverage line, not the last two lines.
            #
            # `tail -2` printed PASS and `ok <pkg>` -- the two lines that say the run finished
            # and nothing about whether it explored anything. Go reports the exec rate and the
            # count of inputs that reached new coverage on every tick, and that count is the
            # only evidence a fuzz target is doing work rather than re-running its seeds.
            # Measured while adding this: one target reached 58 corpus entries in 20 seconds at
            # ~1.2M execs/sec, while a target whose seed corpus already covers its input space
            # reports "new interesting: 0" for the whole run. Both print PASS.
            printf '%s\n' "$out" | grep 'new interesting' | tail -1 ||
                printf '  (no coverage line; the run may have been too short to report one)\n'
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

# A rising skip count is how coverage disappears without anything going red: each skip needs a
# checkpoint the runner does not have. The gate cannot show it without a second -v pass, so this is
# its own recipe. The test exit is captured before the grep: a failing suite still prints its skip
# count and then fails, since a recipe that reports on a suite must not report on one that did not run.


# Count the tests this run skipped, and the number of checkpoints that were set.
skips:
    #!/usr/bin/env bash
    set -euo pipefail
    log=$(mktemp)
    trap 'rm -f "$log"' EXIT
    status=0
    # A skip count alone is unreadable -- 10 on a machine with six checkpoints and 10 on one that
    # lost a checkpoint are different news -- so the gate count is printed beside it.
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

# The plain form, `go test -cover ./pkg`, instruments only `pkg`, so a function called from another
# package's tests reads 0%. Measured with -coverpkg=./...: Two of the seven remaining are `main` in cmd/orbix and scripts/genfixture. The other five are scripts/count.go's own helpers, and that package has no test file.
# That is why the recipe prints the list instead of asserting it is empty.
#
# Slow (instrumentation covers every package), which is why it is not in `check`.

# Report per-function coverage with every package instrumented.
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

# PKG is the test package, FILE the source file. SCOPE=pkg (default) or SCOPE=all picks which tests
# run; prefer `all` for a package other packages build on, since a survivor under `pkg` may be caught
# downstream. A survivor is not a defect until the site is read -- a rejection path whose return
# value is read after the response is written is mutation-equivalent.
#
# SCOPE=all also runs internal/arch, whose guards compare documents against line counts, so a flip
# can be reported as caught by a size-table guard. Confirm the failing package is the one whose
# behaviour you meant to test, and start from a green tree.

# `mutate` finds sites with `^\s*return (true|false)$`, so it never sees `>` versus `>=` -- and that
# is the shape this repository has been bitten by: an embedding window that rejected a legal input,
# and a guard whose `<=` fast path silently reordered a round. Both were found by flipping
# comparisons by hand, which is neither reproducible nor cheap to repeat.
#
# The flip is `>`<->`>=` and `<`<->`<=`. Those pairs differ only on equality, so a flip survives
# exactly when no test puts the value on the boundary -- which is the property worth knowing.
#
# Same contract as `mutate`: exits 0 even with survivors, because a survivor is a question, not a
# verdict. Sites that do not compile after the flip are counted separately, and -timeout bounds a
# flip that makes a test wait forever.

# Flip each comparison operator in a file and report which flips the suite notices.
mutate-cmp file pkg:
    #!/usr/bin/env bash
    set -euo pipefail
    src="{{file}}"
    test_pkg="{{pkg}}"
    test_pkg="${test_pkg#./}"
    scope="{{SCOPE}}"
    case "$scope" in
        pkg) test_args="./$test_pkg"; build_args="./$test_pkg" ;;
        all) test_args="./..."; build_args="./..." ;;
        *) printf 'unknown SCOPE %s: use pkg or all\n' "$scope" >&2; exit 2 ;;
    esac
    [ -f "$src" ] || { echo "no such file: $src" >&2; exit 1; }
    # Same baseline as `mutate`, and for the same reason: a red tree makes every flip look caught.
    if ! go test "$test_args" -count=1 -timeout 120s >/dev/null 2>&1; then
        printf 'the suite is already red before any flip, so every verdict below would describe '\
               'that failure rather than the edit\n' >&2
        printf 'go test %s exited non-zero on an unmodified tree; start from a green one\n' \
               "$test_args" >&2
        exit 2
    fi
    # One entry per (line, comparison) pair, "LINE:WHICH". Counting the operators on the line
    # matters: `id < 0 || int(id) >= v` holds two, and flipping both at once hides which half a
    # test actually notices.
    sites=$(grep -nE '^\s*if .*(>=|<=|>|<) .*\{$' "$src" | while IFS=: read -r ln _; do
        text=$(sed -n "${ln}p" "$src")
        n=$(printf '%s' "$text" | grep -oE '>=|<=|>|<' | wc -l)
        i=1
        while [ "$i" -le "$n" ]; do printf '%s:%s\n' "$ln" "$i"; i=$((i + 1)); done
    done || true)
    if [ -z "$sites" ]; then
        echo "no comparison sites in $src"
        exit 0
    fi
    backup=$(mktemp)
    cp "$src" "$backup"
    trap 'cp "$backup" "$src"; rm -f "$backup"' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    total=$(printf '%s\n' "$sites" | wc -l)
    printf '%s: %d comparison site(s), tests from %s\n' "$src" "$total" "$test_args"
    survived=0
    unbuildable=0
    arch_note=0
    done_sites=0
    for site in $sites; do
        line=${site%%:*}
        which=${site##*:}
        cp "$backup" "$src"
        # Progress to stderr, one line per site, so a run that is killed part way says how far it
        # got. Measured 2026-12-06: a file with 79 sites was stopped by the caller's timeout after
        # roughly 45 of them, and the output ended mid-list with no way to tell which sites had
        # been tested -- the survivors it had printed were real, but the absence of a verdict for
        # the rest read exactly like the absence of a survivor.
        done_sites=$((done_sites + 1))
        printf '  [%d/%d] line %s op %s\r' "$done_sites" "$total" "$line" "$which" >&2
        # Exactly one operator per line is flipped, and which one is decided before the edit.
        # Flipping every operator on the line turns `id < 0 || int(id) >= v` into
        # `id <= 0 || int(id) > v` -- two changes at once, so a test that catches either one
        # reports the pair as caught and a survivor says nothing about which half was unnoticed.
        # Measured: with the all-operators version, a new test for the `>=` half still reported
        # SURVIVED because the `<` half went red first.
        #
        # awk picks the operator to flip by position: the nth comparison on the line, where n
        # cycles over the sites found there. A line with one operator therefore yields one
        # mutant, and a line with two yields two runs rather than one.
        awk -v n="$line" -v which="$which" '
            NR != n { print; next }
            {
                ops = 0
                out = ""
                rest = $0
                while (match(rest, />=|<=|>|</)) {
                    ops++
                    op = substr(rest, RSTART, RLENGTH)
                    if (ops == which) {
                        if (op == ">=")      op = ">"
                        else if (op == ">")  op = ">="
                        else if (op == "<=") op = "<"
                        else                 op = "<="
                    }
                    out = out substr(rest, 1, RSTART - 1) op
                    rest = substr(rest, RSTART + RLENGTH)
                }
                print out rest
            }' "$backup" > "$src"
        if ! go build "$build_args" 2>/dev/null; then
            printf '  line %s op %s: build failed after the flip\n' "$line" "$which"
            unbuildable=$((unbuildable + 1))
            continue
        fi
        if go test "$test_args" -count=1 -timeout 120s >/dev/null 2>&1; then
            printf '  line %s op %s: SURVIVED -- no test puts this value on the boundary\n' "$line" "$which"
            survived=$((survived + 1))
        else
            # Name the package that failed. With SCOPE=all the tree includes internal/arch, whose
            # guards compare documents against line counts, so a flip that changes a file's length
            # is reported as caught by a size-table guard -- which says nothing about behaviour.
            # Measured 2026-12-05: flipping `sliding_window > 0` to `>= 0` failed only that guard,
            # and the run read as "caught" until the package was printed.
            pkg=$(go test "$test_args" -count=1 -timeout 120s 2>&1 |
                  grep -E '^FAIL\s' | head -1 | awk '{print $2}' || true)
            printf '  line %s op %s: caught%s\n' "$line" "$which" "${pkg:+ by $pkg}"
            if [ -n "$pkg" ] && [ "$pkg" != "./$test_pkg" ] && [ "$scope" = all ]; then
                arch_note=$((arch_note + 1))
            fi
        fi
    done
    cp "$backup" "$src"
    if [ "$unbuildable" -gt 0 ]; then
        printf '%d of %d site(s) never tested: the flip did not compile\n' "$unbuildable" "$total"
    fi
    printf '%d of %d survived -- read each site before treating it as a gap\n' "$survived" "$total"
    if [ "$arch_note" -gt 0 ]; then
        printf '%d caught by a package other than %s; under SCOPE=all, internal/arch compares\n' \
            "$arch_note" "$test_pkg"
        printf 'documents against line counts, so those verdicts may say nothing about behaviour\n'
    fi

# Flip each boolean return in a file and report which flips the suite notices.
mutate file pkg:
    #!/usr/bin/env bash
    set -euo pipefail
    src="{{file}}"
    test_pkg="{{pkg}}"
    test_pkg="${test_pkg#./}"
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
    # A suite that is already red makes every verdict vacuous: each flip would read "caught" and
    # the summary would describe the pre-existing failure, not the edit. check-guard has done this
    # for its whole life; the two mutate recipes did not, and a scan run while a document's line
    # counts were mid-edit reported every site as caught for that reason.
    if ! go test "$test_args" -count=1 -timeout 120s >/dev/null 2>&1; then
        printf 'the suite is already red before any flip, so every verdict below would describe '\
               'that failure rather than the edit\n' >&2
        printf 'go test %s exited non-zero on an unmodified tree; start from a green one\n' \
               "$test_args" >&2
        exit 2
    fi
    sites=$(grep -nE '^\s*return (true|false)$' "$src" | cut -d: -f1 || true)
    if [ -z "$sites" ]; then
        echo "no boolean returns in $src"
        exit 0
    fi
    backup=$(mktemp)
    cp "$src" "$backup"
    # EXIT alone is not enough: bash runs it on a normal exit and on `exit`, but a SIGTERM or a
    # Ctrl-C ends the script without it, leaving src holding whatever flip was in the file when
    # the signal arrived. Measured by letting a run hit its timeout: two source files stayed
    # modified, and the next `go build` compiled them. The signals are trapped onto `exit` so the
    # same restore path runs.
    trap 'cp "$backup" "$src"; rm -f "$backup"' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    total=$(printf '%s\n' "$sites" | wc -l)
    printf '%s: %d candidate site(s), tests from %s\n' "$src" "$total" "$test_args"
    survived=0
    unbuildable=0
    for line in $sites; do
        cp "$backup" "$src"
        # awk rather than a nested heredoc: just parses the recipe body for its own syntax, and a
        # second << inside a shebang recipe is parsed as justfile text.
        awk -v n="$line" 'NR == n { if ($0 ~ /true/) sub(/true/, "false"); else sub(/false/, "true") } { print }' \
            "$backup" > "$src"
        if ! go build "$build_args" 2>/dev/null; then
            printf '  line %s: build failed after the flip\n' "$line"
            unbuildable=$((unbuildable + 1))
            continue
        fi
        # -timeout is set below go test's 10-minute default on purpose. A flip can make a test
        # wait for something that never arrives, and without this the verdict takes ten minutes to
        # arrive; more importantly, a run cut short by an outside limit writes nothing, and a
        # scanner that decides by pattern-matching output reads that silence as a survivor.
        # Here the limit is go test's own, so it reports a timeout panic the same way it reports
        # any other failure -- caught.
        if go test "$test_args" -count=1 -timeout 120s >/dev/null 2>&1; then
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
    # The unbuildable count is reported rather than folded into the total: a site whose flip
    # does not compile was never tested, and a summary of "0 of 6 survived" over six of those
    # reads as a clean sweep. Measured with the wrong package name -- every site reported
    # "build failed after the flip" and the summary still said "0 of 6 survived".
    if [ "$unbuildable" -gt 0 ]; then
        printf '%d of %d site(s) never tested: the flip did not compile, so this run says ' \
            "$unbuildable" "$total"
        printf 'nothing about them\n'
    fi
    printf '%d of %d survived -- read each site before treating it as a gap\n' "$survived" "$total"

# DOC is the file, PATTERN the text to replace, WITH the replacement, GUARD the test to run.
#
# Two kinds of edit make any verdict meaningless, and both exit 2 rather than reporting one:
#
#   - PATTERN matches no bytes, or the replacement reproduces them. The guard stays green and this
#     recipe would report a toothless guard for an edit that never happened.
#   - PATTERN matches more than one place. `str.replace(..., 1)` edits the first, while the guard
#     may read another -- so the same guard reports RED or GREEN depending on which copy the
#     pattern lands in, and the copy the guard reads is untouched. Measured 2026-12-02: a sentence
#     present three times in one document sent the edit to the wrong two.
#
# A third is not about the edit at all: two runs of this recipe at the same time edit one document,
# so each one's baseline and each one's verdict describe the other's half-written file. Measured
# 2026-12-06 by starting three concurrently: all three failed, one with the GREEN case reporting RED
# and another with RED reporting GREEN, while the same command run alone passed. A lock serialises
# them instead. `mutate` and `mutate-cmp` need no lock because they edit a file this test does not
# read, but the two gates that run the whole suite at once -- `just test-race` and `just isolate` --
# both reach this recipe, and running those side by side is exactly what a busy developer does.
#
# GUARD's package is found by looking for the function, since `go test -run` on a name nothing
# matches exits 0.
#
# Arguments are positional rather than interpolated with `{{...}}`, which just substitutes before
# bash sees the script: a claim written inside backticks was then run as a command substitution.
set positional-arguments

# Break a claim in a doc and report whether the guard watching it turns red.
check-guard doc pattern with guard:
    #!/usr/bin/env bash
    set -euo pipefail
    doc="$1"
    pattern="$2"
    replacement="$3"
    guard="$4"
    [ -f "$doc" ] || { echo "no such file: $doc" >&2; exit 1; }
    # One run at a time, because the edit below is applied to the document every run shares. flock
    # on the document itself rather than a lock file beside it: no stray file to clean up, and the
    # lock is released when this process exits however it exits. The wait is silent and unbounded
    # -- these runs take seconds, and a bounded wait would trade a wait for an intermittent failure
    # to diagnose. Where flock is absent the run proceeds unlocked, which is the behaviour before
    # this line rather than a new failure mode.
    if command -v flock >/dev/null 2>&1; then
        exec 9<"$doc"
        flock 9
    fi
    before=$(grep -cF -- "$pattern" "$doc" || true)
    if [ "$before" -eq 0 ]; then
        printf '%s does not contain %s\n' "$doc" "$pattern" >&2
        echo "the substitution would be a no-op, so a green result would prove nothing" >&2
        exit 2
    fi
    # More than one hit means the edit and the guard may be looking at different copies. Reported
    # with the line numbers so the caller can name the one they mean in PATTERN.
    if [ "$before" -gt 1 ]; then
        printf '%s contains %s in %d places:\n' "$doc" "$pattern" "$before" >&2
        grep -nF -- "$pattern" "$doc" >&2 || true
        echo "Edit the copy the guard reads: narrow the pattern until it matches once, or the" >&2
        echo "verdict below would describe a different copy from the one the guard checks." >&2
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
    # The signals are trapped onto `exit` for the same reason `mutate` does it: EXIT does not run
    # when the script is killed, and what stays behind here is a document with the break written
    # into it. That is worse than a modified source file, because a source file fails the next
    # build, while a broken document is still valid Markdown and only shows up as a guard that
    # has stopped agreeing with it.
    trap 'cp "$backup" "$doc"; rm -f "$backup" "$log"' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    # Baseline first. A guard that is already red on an unedited tree makes every later verdict
    # vacuous -- the RED below would be reported as "notices", attributing an existing failure to
    # this edit. Measured 2026-12-02 by adding an unconditional t.Error: the recipe printed
    # "RED after breaking it -- notices" and exited 0.
    baseline=0
    # Unquoted on purpose: pkgs is a newline-separated list of package paths.
    go test $pkgs -run "^${guard}$" -count=1 >/dev/null 2>&1 || baseline=$?
    if [ "$baseline" -ne 0 ]; then
        printf '%s already fails before any edit (go test exited %d)\n' "$guard" "$baseline" >&2
        echo "so a RED here would describe the existing failure, not this edit; fix it first" >&2
        exit 2
    fi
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
    # -x so the count is the guard's own line, not also its subtests: `=== RUN   TestFoo`
    # prefixes `=== RUN   TestFoo/sub`, and a guard with twelve subtests counted as twelve runs
    # would satisfy the check below on its own. Measured on TestCommentsDoNotNarrateTheirOwnHistory:
    # 12 lines match without -x, 1 with it, against wanted=1.
    ran=$(grep -cxF "=== RUN   ${guard}" "$log" || true)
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
