# Contributing to Orbix

This is primarily a personal learning project, but issues and design discussions are welcome --
especially if you are learning LLM inference yourself and spot something unclear.

## Getting started

The commands below are [just](https://just.systems) recipes. `just` is not usually preinstalled:
`cargo install just`, `brew install just`, `winget install --id Casey.Just --exact`, or a
release binary. Each recipe is a short shell command; the justfile is the readable list.

```bash
git clone https://github.com/pplmx/orbix
cd orbix

just test    # CGO_ENABLED=0 go test ./...
just check   # the local gate: vet, test, lint, gofmt -- run this before pushing
just build   # CGO_ENABLED=0 go build -o bin/orbix ./cmd/orbix
```

`just --list` prints every recipe with a one-line description; that command is the reference, and
this file does not keep a copy of it. The rest of this section is about which of them to run when.

## Writing release notes

The tag workflow publishes a **draft** with the artifacts attached and a placeholder body. The
notes are a separate piece of writing, and GitHub's generated version is not it: `v0.1.0` got
three renovate-bot pull requests and `v0.2.0` got one compare link. A release page is what a
newcomer reads first, and a commit log assumes they already know the project.

The page opens with **one plain sentence** saying what the project is — a reader arriving from a
link has no other context — and then has these sections:

1. **Install** — the `go install` line and, once there is an image, the `docker run` line. A
   version-pinned command, so the page can be copied as written.
2. **What it does** — capabilities, not commits. Format and architecture counts belong here,
   with the number checked against `scripts/quant_xcheck.py` and the `archSpecs` map rather than
   remembered.
3. **In this release** — the delta, described by what changed for a user. `v0.3.0`'s entry is
   the unprivileged uid and what it costs; nothing about the CI plumbing that produced it.
4. **Sizing or a quick start** — whichever the reader needs to do anything.

That is the whole page. Two things deliberately do not appear:

- **A tagline or slogan block.** Centred marketing lines at the top of a release page are noise:
  the sentence above already says what the project is, and a reader who wants the pitch can
  follow the link to the README.
- **A "known limits" section.** Pre-alpha status, the absent authentication and the reference
  kernels are the README's job, where they sit next to the reasoning. Repeating them here made
  every page end on a disclaimer, and a disclaimer that appears everywhere stops being read.

Keep `CHANGELOG.md` as the commit-level record and link to it rather than reproducing it.

### Keep the lines short

Aim for **80 columns of display width**, counting a CJK character as two. The first version of
these notes had a 382-character paragraph; GitHub renders prose at roughly 95 columns, so it
wrapped twice and read as a wall. There is no figure for the current pages: they live on the
release pages rather than in the tree, so no command here can measure them -- wrap by eye and
check the rendered page.

Two shapes help more than the number:

- **Tables instead of prose lists.** Capabilities and sizing figures read faster as rows, and a
  table forces each cell to be short.
- **A quoted line (`>`) to open each subsection.** It gives the eye a place to land and gives the
  scanner something to jump between.

Code blocks and bare URLs are exempt — folding either would break copy-paste. Everywhere else
the limit applies, including inside list items.

`just docs` does not check release notes: they are not files in the tree. This is a rule to
follow while writing, not a gate that will catch you.

## The gates, and where they differ

`just check` is what a contributor runs before pushing; it needs the Go toolchain and
golangci-lint **v2**, because `.golangci.yml` is a v2 configuration and a v1 binary refuses to
read one. The recipe checks the version and says so, rather than letting the linter's own
message about the config stand in for it.

`just docs` runs `rumdl check .` over the repository's Markdown, and needs rumdl at the version
`.pre-commit-config.yaml` pins -- a newer one has rules the pinned CI run does not, so the recipe
refuses a mismatch rather than answering differently from CI. `just hooks` runs the pre-commit
hooks through prek, which fetches its own rumdl from the `rev` in that file, so the two agree by
construction once the recipe's check passes. Both are separate targets rather than part of `check`
because neither tool is in the Go toolchain, and `check` should stay runnable with Go and
golangci-lint alone.

They differ in what they do on a problem: `just docs` reports and leaves the file alone, while
`just hooks` **rewrites** it (`rumdl` and `rumdl-fmt` pass `--fix`, and `end-of-file-fixer` and
`mixed-line-ending` edit in place). A hook that changed something exits non-zero; re-stage the
file and look at what it did rather than assuming the edit was cosmetic. `just check` sees Go
files only, which is why a stray whitespace line under `.github/workflows/` leaves it green and
`just hooks` catches it.

Run `prek install` once to make the hooks fire on every commit; it writes shims under
`.git/hooks/`, which git does not track.

`just deploy-check` parses `deploy/kubernetes` and `deploy/prometheus` and asserts the
relationships the manifests rely on -- the selector against the pod template, probe paths and
ports against the container, `terminationGracePeriodSeconds` against `--shutdown-grace` plus the
server's settle, claim names against the claims, the PDB selector against the pods -- and then
runs `promtool check rules`. Run it after editing anything under `deploy/`; it needs uv and
promtool, so like `docs` and `hooks` it is not part of `check`.

## Fuzzing

`just fuzz` searches rather than gates. Its targets cover the paths that take input this project
did not produce: the GGUF container, the quantization decoders, the hyperparameters the model
loader reads, the kernel shapes a caller chooses, the chat template parser, the request body's
content and envelope, the caller's template variables, the tokenizer's pre-split, decode, and
encode/decode round trip, the JSON grammar a constrained reply is held to, and the reply's own
text as it is rewritten on the way out -- the stop-string gate, the tool-call gate and the span
scanner behind it, the closer, and the boundary a logprob list is cut at. Each keeps a seed
corpus that `go test` replays on every run, so a crash found once stays fixed; reading a file or
a user's text is the part that runs on someone else's input, and a panic during it takes the
process down rather than returning an error. `just --list` and the `Fuzz` declarations under
`internal/` are the list; neither this page nor any other restates how many there are.

## Cross-checking a checkpoint

`just MODEL=/path/to.gguf xcheck` parses the same file with the Python `gguf` package -- an
implementation nobody here wrote -- and compares every tensor's type, dimensions and the
SHA-256 of its stored bytes. It needs uv and `just build` first.

This is the check for the assumption a repository cannot test against itself. The parser, the
fixtures and the converter that wrote them share every assumption, so a wrong one is invisible
to all three: a dimension order reversed, a block layout misread, or an offset measured from the
wrong base all produce plausible numbers rather than an error. A second reader is what notices.

Measured on four checkpoints -- 33, 57, 201 and 290 tensors -- every tensor agreed. The script's
own failure modes were checked by breaking them: shifting the reported offset by one byte fails
every tensor with a neighbour, and reversing the reported dimensions fails every non-square one.
The second is worth knowing about because it is the mistake to make while writing such a
comparison: `gguf`'s `shape` is already in the file's stored order, the same order orbix prints
as `dims`, and reversing one side to "match" turns 112 of TinyLlama's 201 tensors into reported
disagreements.

## Cross-checking the layers below the server

Five more checks are the same idea applied to the parts that feed the model, and none of them
needs a checkpoint:

| Recipe                | This side                     | The other side                            |
| --------------------- | ----------------------------- | ----------------------------------------- |
| `just xcheck-pre`     | `internal/tokenize` pre-split | GPT-2's and Llama 3's published regexes   |
| `just xcheck-quant`   | `internal/quant` dequantizers | ggml's `quantize.c` block layouts         |
| `just xcheck-rope`    | `internal/llama` RoPE         | numpy, from the RoFormer definition       |
| `just xcheck-f16`     | `internal/f16` conversions    | numpy, from IEEE 754 binary16             |
| `just xcheck-fixture` | gguftest's synthetic model    | the Python `gguf` package reading it back |

The failure these exist for is one that produces plausible output rather than an error: a
nibble interleaving read the wrong way yields a scrambled matrix, and a wrong RoPE pairing
yields floats of the right magnitude. Both pass every test written from the same reading, which
is why each script writes its expectations from an outside source instead.

They all run in CI. Each writes its Go side to a temporary directory through a `go test -run`
inside the recipe, so nothing is left in the tree.

## Cross-checking the chat template

`just jinja-diff` renders a corpus of templates through `internal/chat` and through real Jinja2,
and diffs the text. It needs uv but no checkpoint: the corpus is in the script, and the Go side
is compiled at run time.

The same reasoning as above applies one layer up. The package's own tests assert against strings
typed by hand, which can share a blind spot with the code they check. Jinja2 is the reference
that does not.

A template using a construct outside the documented subset is expected to be **refused** rather
than rendered, and those cases are counted separately from disagreements, so "we declined to
evaluate this" does not read as a pass. The script's `SUBSET` table is the thing that decides
what the check can catch: a construct implemented but never given a case is one where a
regression goes unnoticed. `2605ec3` is the measured example -- `namespace()` shipped while
still listed as unsupported, so the tool exited 1 from that commit until a later one fixed the
table.

## Stressing the server without a checkpoint

`just stress` needs a model to generate from and a request long enough to interrupt mid-stream.
`just fixture` writes one -- random weights, a few megabytes -- so the disconnect path is
reachable on a machine with no checkpoint:

```bash
just fixture && just MODEL=.cache/stress.gguf stress
```

The weights are random, so the generated text is meaningless. That is fine: the script measures
whether a disconnect is handled, not what the model said. It fails on a DATA RACE, a 5xx, an
active gauge that did not return to zero, or a run in which nothing was cancelled -- the last
condition is what keeps it from reporting ok after testing nothing.

## Constraints CI enforces

CI enforces `CGO_ENABLED=0` on every platform. A build that requires CGo is a build that fails.

Renovate keeps the workflow's pinned actions current: `.github/renovate.json` extends
`config:recommended`, so a new `actions/checkout`, `actions/setup-go`, or lint action release
arrives as a pull request rather than as a stale pin nobody notices. Nothing in the build
depends on it -- the versions in `ci.yml` are the ones used.

## Contributing with an AI agent

Read [`AGENTS.md`](AGENTS.md) first. It records the no-CGo constraint, layering rules, interface
contracts, and naming conventions.
