# Invariants

What this document collects: properties the code relies on but does not state as types, each
with a bounded machine check, an argument, or both. It is an audit of the current tree, not a
specification the code is generated from.

## Scope and method

The catalog covers `internal/kernel`, `internal/quant`, `internal/gguf`, `internal/tokenize`,
`internal/llama`, `internal/engine`, `internal/server` and `internal/jsongrammar`. Each entry
below names the file that enforces the property, the domain the check covers, and the command
that reruns it.

Statuses have fixed meanings:

| Status             | Meaning                                                                                                                                                        |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **proved**         | An argument from the code's structure: case analysis, induction, or a partition argument. The code-to-argument correspondence is a claim, not machine-checked. |
| **exhaustive**     | A Go check that enumerates an explicitly bounded domain. It is complete for that domain and says nothing outside it.                                           |
| **model-checked**  | TLC exhausts the reachable states of an abstract TLA+ model. The refinement gap to Go is listed under [Formal models](#formal-models).                         |
| **counterexample** | The stated property does not hold; an executable case shows why.                                                                                               |

New finite-domain evidence lives in `internal/verify` (test-only; it imports the packages it
observes and nothing imports it). The commands below run from the repository root:

```bash
go test -count=1 -run <TestName> ./internal/verify
```

The TLA+ commands need `formal/tla2tools.jar`; see [formal/README.md](../formal/README.md) for
the download line, the Java version, and the recorded output.

## Invariant table

| ID  | Class      | Statement                                                                                                                                                                                                                             | Location                                                               | Status                                       | Evidence                                                                                                                                                                                                     |
| --- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- | -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| K1  | Core       | `Runner.MatVec` and `Runner.MatMulTransposed` return bit-identical values to the serial kernels for every shape that passes validation, at any worker count, including through `RunSession` where callers install a session.          | `internal/kernel/pool.go`, `ops.go`, `session.go`                      | proved + exhaustive                          | `go test -run TestParallel ./internal/verify`                                                                                                                                                                |
| K2  | Core       | Every kernel that takes more than one slice rejects a short buffer, a negative shape or an overflowing dimension product with an error, never a panic.                                                                                | `internal/kernel/ops.go`, `pool.go`                                    | exhaustive                                   | `go test -run TestKernelsRefuseShortBuffers ./internal/verify`                                                                                                                                               |
| Q1  | Core       | A quantized decode accepts only a whole number of codec blocks and exactly the byte count those blocks occupy; codec block sizes and byte sizes agree with `gguf`'s table; unsupported types are refused by name.                     | `internal/quant/dequant.go`, `internal/gguf/types.go`                  | exhaustive                                   | `go test -run TestQuantDecode ./internal/verify`                                                                                                                                                             |
| G1  | Core       | Every prefix of a GGUF file either fails to parse or yields a file whose every tensor read returns the advertised byte count or an error; no panic, no short success.                                                                 | `internal/gguf/gguf.go`, `reader.go`                                   | exhaustive (one fixture, every prefix)       | `go test -run TestGGUFEveryTruncationIsAnErrorOrARecoverableOpen ./internal/verify`                                                                                                                          |
| G2  | Core       | A single metadata value is bounded by 64 MiB, an array by 64 Mi elements and 64 MiB decoded; an over-limit claim is refused before allocation and the error names the claim and the limit.                                            | `internal/gguf/reader.go`                                              | exhaustive (claim table)                     | `go test -run TestGGUFMetadataClaimsAreBounded ./internal/verify`                                                                                                                                            |
| B1  | Core       | A block's reference count never goes negative; the free stack holds exactly the zero-reference blocks, each once; acquire takes only a free block; release reaches the free stack only through zero.                                  | `internal/llama/paged.go` (`BlockPool`)                                | model-checked + proved                       | `java -cp formal/tla2tools.jar tlc2.TLC -config formal/BlockPool.cfg -metadir /tmp/tlc/blockpool formal/BlockPool.tla`                                                                                       |
| L1  | Core       | In a pool with prefix reuse off, a paged cache that has appended `n` positions holds `ceil(n/blockSize)` blocks, the pool holds the rest, and `Reset` returns every block.                                                            | `internal/llama/paged.go`, `prefix.go`                                 | exhaustive                                   | `go test -run TestPagedCacheBlockAccounting ./internal/verify`                                                                                                                                               |
| L2  | Core       | A prefix match reports exactly the whole-block part of the longest token prefix shared with a remembered prompt, never a partial block and never one block id twice.                                                                  | `internal/llama/prefix.go`, `paged.go`                                 | exhaustive (structural) + proved (numerical) | `go test -run TestPrefixMatchIsTheLongestWholeBlockPrefix ./internal/verify`                                                                                                                                 |
| L3  | Core       | A sequence that cannot get a block returns `ErrPoolExhausted`, never holds more blocks than the pool owns, and `Reset` leaves the pool whole.                                                                                         | `internal/llama/paged.go`                                              | exhaustive + proved                          | `go test -run TestPoolExhaustionIsReportedAndLeavesNothingHeld ./internal/verify`                                                                                                                            |
| E1  | Core       | A drained sequence receives exactly one terminal event, with a defined finish reason and `Generated` equal to the tokens delivered; nothing is emitted after the terminal event; finish-reason buckets sum to the total.              | `internal/engine/engine.go` (`finish`, `emit`, `Pump`)                 | exhaustive + model-checked                   | `go test -run TestEngineExactlyOneTerminalEventPerDrainedSequence ./internal/verify`                                                                                                                         |
| E2  | Core       | At most `MaxActive` sequences advance per round, and each advancing sequence emits at most one token per round. `Active` includes queued requests, so the bound is `Active-Queued <= MaxActive`, not `Active <= MaxActive`.           | `internal/engine/engine.go` (`Pump`, `admit`), `stats.go`              | model-checked + exhaustive                   | `go test -run TestEngineExactlyOneTerminalEventPerDrainedSequence ./internal/verify`; `java -cp formal/tla2tools.jar tlc2.TLC -config formal/Scheduler.cfg -metadir /tmp/tlc/scheduler formal/Scheduler.tla` |
| N1  | Core       | **Refuted:** `Stats.Active <= MaxActive`. Three queued requests under one slot report `Active = 3`.                                                                                                                                   | `internal/engine/stats.go`                                             | counterexample                               | `go test -run TestActiveCountsQueuedRequests ./internal/verify`                                                                                                                                              |
| S1  | Core       | For a fixed reply and stop list, the concatenated streamed content equals the blocking body cut at the earliest stop, both transports report the same finish reason, and no byte at or after the cut is released.                     | `internal/server/server.go` (`stopGate`, `cutAtStop`, `safePrefixLen`) | proved + exhaustive (bounded)                | `go test -run TestStreamingAgreesWithBlockingAtEveryStop ./internal/verify`                                                                                                                                  |
| S2  | Core       | A reply to `response_format: {"type":"json_object"}` parses as JSON on both transports for every budget from 0 to 8, including a budget that expires mid-document.                                                                    | `internal/server/jsonformat.go`, `internal/jsongrammar`                | exhaustive (bounded) + proved                | `go test -run TestJSONObjectRepliesParseUnderEveryBudget ./internal/verify`                                                                                                                                  |
| J1  | Core       | Every prefix the JSON grammar accepts is a prefix of some valid JSON document; every prefix it calls complete is valid JSON; a refused byte leaves the state unchanged.                                                               | `internal/jsongrammar/grammar.go`                                      | exhaustive (bounded) + cross-checked         | `go test -run TestJSONGrammarAcceptedPrefixesComplete ./internal/verify`                                                                                                                                     |
| J2  | Core       | If the mask allows token `id` with `after` tokens remaining, the token keeps the document grammar-valid and either the text is already valid JSON or a suffix of at most `after` bytes closes it; allowing is monotone in the budget. | `internal/jsongrammar/mask.go`                                         | exhaustive (bounded) + proved                | `go test -run TestJSONMaskBudgetIsSound ./internal/verify`                                                                                                                                                   |
| T1  | Peripheral | `Decode(Encode(s)) == s` for valid UTF-8 text, including a leading space and multi-byte runes.                                                                                                                                        | `internal/tokenize/tokenize.go`                                        | exhaustive (bounded) + repo sweep            | `go test -run TestTokenizerRoundTripOverAlphabet ./internal/verify`; `go test -run TestRoundTripEveryRuneByteLevel ./internal/tokenize`                                                                      |
| T2  | Peripheral | A control piece is matched whole by `EncodeWithSpecials`, ordinary `Encode` never produces a control id, and decoding one contributes no text.                                                                                        | `internal/tokenize/tokenize.go`                                        | exhaustive (fixture) + proved                | `go test -run TestTokenizerControlPiecesAreMatchedWhole ./internal/verify`                                                                                                                                   |
| R1  | Peripheral | Rotating at position 0 is the identity, dimensions at or above `RopeDim` are untouched, and both layouts preserve the head's norm.                                                                                                    | `internal/llama/rope.go`                                               | proved + repo tests                          | `go test -run TestRope ./internal/llama`                                                                                                                                                                     |
| M1  | Peripheral | Only a stop string that encodes to exactly one token reaches the engine's early-out; a multi-token stop is cut from decoded text, so the engine cannot stop on a token that is not the stop.                                          | `internal/server/server.go` (`stopTokenIDs`)                           | proved + repo tests                          | `go test -run TestMultiTokenStopString ./internal/server && go test -run TestSingleTokenStopReachesTheEngine ./internal/server`                                                                              |

## Details and proofs

### K1 — parallel kernels are the serial kernels

**Statement.** For any `m, n, k` and any worker count, when the shape checks pass,
`Runner.MatVec` equals `MatVec` and `Runner.MatMulTransposed` equals `MatMulTransposed` bit
for bit, not within a tolerance.

**Proof.** Both serial kernels compute each output element to completion in one accumulation
loop whose order is fixed: `MatVec` sums `p` in increasing order; `MatMulTransposed` also sums
`p` in increasing order inside `matMulTransposedCols`. The parallel versions split only the
output index set: `Runner.MatVec` splits rows of `dst`; `Runner.MatMulTransposed` splits
contiguous column bands, or rows when `splitOverRows` says the row split has more work. In all
three bodies the per-element loop is the same loop, in the same order, with the same float32
operands. Therefore no sum is reassociated and every result is bit-identical. The split
functions are a partition: `split` advances `lo` by `chunk` until `n`, clamps each `hi` to `n`,
and the `parts <= 1` arm runs the whole range once. `RunSession` changes only how a piece is
published to workers, not the index partition or loop body, so the same partition argument
covers session-dispatched pieces for every quantized DecodeStep batch shape (single-stream and
EP batch).

**Machine check.** `TestParallelKernelsAreBitIdenticalToSerial` covers every shape in
`m ∈ {0,1,2,3,5}`, `n ∈ {0,1,2,3,7,16}`, `k ∈ {0,1,2,3,8,17}` and workers
`{-1,0,1,2,3,4,8,64}`; `TestParallelVisitsEveryIndexOnce` checks that `Parallel` visits every
index exactly once for counts 0 through 17. The domain is finite and complete for the grid;
the proof above is what extends it to other shapes.

### K2 — shape errors are errors

**Statement.** A kernel that takes multiple slices returns a non-nil error for any buffer
shorter than its declared shape, for a negative dimension, or for a dimension product that
overflows `int`. It does not index the slices first.

**Proof.** `checkMatVec`, `checkMatMul` and `checkMatMulTransposed` are called before the
bodies run; each compares every required length and checks `n*k`-style products in an order
that avoids the overflow it reports. `MatMul` additionally refuses a nil `b` when `k*n > 0`.
The remaining elementwise kernels follow the same pattern (`AddBias`, `RMSNorm`,
`AddInPlace`, `MulInPlace`, `Dot`). Nothing in the loop bodies is reachable with a short
slice, because the only way past the checks establishes the minimum lengths.

**Machine check.** `TestKernelsRefuseShortBuffers` takes one valid call per kernel and
shortens each operand by one, then adds the two overflow-shaped dimensions. The test also
fails on a panic. `RMSNorm` is checked only on `dst` and `weight`: its `n` is `len(src)`, so a
shorter `src` is a smaller legal normalization, not an error.

### Q1 — quantized decoding consumes whole blocks

**Statement.** For a registered codec with block size `b` and encoded block size `s`,
`Decode(t, src, dst)` succeeds only when `len(dst) = b*k` for some `k >= 0` and
`len(src) = s*k`; it writes exactly `len(dst)` values and returns an error for every other
length before touching `dst`. `gguf.QuantType.Size(n)` reports the same byte count and refuses
a partial block the same way.

**Proof.** `Decode` computes `n := len(dst)`, rejects `n%b != 0`, computes
`want := n/b*s`, rejects `len(src) != want`, and only then calls the codec. Every codec decodes
`n/b` whole blocks and writes exactly `b` values per block, so its writes are bounded by
`len(dst)`. The `codecs` table and `gguf`'s `quantSizes` table are separate copies of the same
block geometry; the check below compares them through the public `BlockSize` and `Size`
methods for every named type.

**Machine check.** `TestQuantDecodeBlockAccounting` scans type ids 0..255, which contains
every `QuantType` constant this build defines (the largest is 41), and for each supported type
checks block counts 0..4 plus `src` one byte short, one byte long and one element past a block
boundary. It also asserts that the shortened/lengthened cases leave `dst` untouched. The
completeness boundary is the id range and the block-count range, not all possible tensors;
above those sizes the arithmetic is the same and `Size` refuses an overflowing byte count.

### G1 — the GGUF parser is total on its input

**Statement.** For any byte prefix of a valid GGUF file, `gguf.Open` either returns an error
or returns a `*File` for which every `TensorData` call either fails its range check or returns
exactly the advertised number of bytes. No prefix causes a panic, and no accepted reader
returns fewer bytes with a nil error.

**Proof.** `Read` uses `io.ReadFull` for every fixed-width field, so a short file ends in an
error at the field it truncated. Counts are bounded only in their preallocation, so a claimed
count that the file cannot hold fails on the read that runs out of bytes, not on an
allocation. `TensorData` converts the tensor offset and length with explicit non-negative and
sum checks before seeking, so a range that starts or ends outside the file is refused before
a reader is created. The exhaustive check below verifies both halves for every truncation
point of one generated file.

**Machine check.** `TestGGUFEveryTruncationIsAnErrorOrARecoverableOpen` writes a fixture, then
calls `Open` on every prefix and reads every advertised tensor. The domain
is complete for that file, not for arbitrary adversarial bytes; the metadata limits in G2 are
what bounds the other direction.

### G2 — metadata claims cannot decide an allocation

**Statement.** A string or byte run larger than 64 MiB is refused before allocating. A
metadata array larger than 64 Mi echoed elements is refused before its slice is grown, and an
honest array whose decoded `[]gguf.Value` form would exceed 64 MiB is refused at the element
that crosses the budget. The error names the claim and the limit.

**Proof.** `reader.bytes` checks `n > maxMetadataBytes` before `make`, then reads in 4 KiB
chunks and appends only bytes that arrive; the capacity is `min(n, 4096)`, so a false claim
costs what the file delivers. `reader.array` checks `n > maxArrayElements`, starts the slice
at capacity `min(n, 64)`, and subtracts each decoded element's size from a budget that starts
at `maxDecodedArrayBytes`. The three limits are independent because an element's cost is not
one byte: a `uint8` element costs 96 bytes as a `Value`.

**Machine check.** `TestGGUFMetadataClaimsAreBounded` builds one synthetic file per claim:
1, 64 MiB and 64 MiB + 1 bytes for a string; 2^40 for an array count; and a 700000-element
`uint8` array, whose elements cross the decoded budget. Each over-limit case asserts the
refusal names both numbers; the empty-string case asserts a zero claim is accepted.

### B1 — block reference counting

**Statement.** For a `BlockPool`, `refs[b] >= 0` always; `free` contains exactly the blocks
with `refs = 0`, no block twice; `acquire` removes a block only from `free` and sets its count
to one; `retain` increments only a positive count; `release` decrements only a positive count
and appends to `free` only at zero.

**Proof.** `acquire` pops a block from `free` (which holds only zero-count blocks) and assigns,
rather than increments, `refs[id] = 1`; `retain` refuses an unreferenced id; `release`
refuses an unreferenced id, decrements, and appends only when the result is zero. The three
code paths that call them — `PagedKVCache` append, `adopt`, `PrefixIndex.Remember` — use the
same API. The invariant is an induction over operations: initially `free` is every block and
all counts are zero; each operation preserves the partition.

**Model check.** `BlockPool.tla` models a free stack, a per-block counter, `acquire`,
`retain` and `release` for three blocks with counts up to two. TLC checks the five state invariants
and deadlock freedom. The model does not include the prefix index or KV storage; see the
[refinement gap](#what-the-models-abstract).

### L1 — paged block accounting

**Statement.** With prefix reuse off, after a fresh `PagedKVCache` has appended `n` positions
from a pool of `B` blocks of size `b`, `BlocksHeld = ceil(n/b)`, `Len = n`, and
`Free = B - ceil(n/b)`. `Reset` returns every held block, so `BlocksHeld = 0` and `Free = B`.

**Proof.** `ensureBlocks(pos)` computes `need = pos/b + 1`, compares it with `len(blocks)`,
and appends exactly one block when the new position crosses a boundary; it refuses a jump of
more than one block. `Prefill` writes positions in order, so the calls are for positions
`0..n-1` and the block count is the number of distinct values of `pos/b`, which is
`ceil(n/b)`. `Reset` iterates every recorded id and releases it; `release` returns each to
`free` because with no prefix index a fresh cache holds the only reference.

**Machine check.** `TestPagedCacheBlockAccounting` runs block sizes 1, 2, 4 and 16 and every
`n` from 1 to the smaller of 33 and the context length, asserting the three counts and the
post-`Reset` state at every point.

### L2 — prefix matching reports a whole-block prefix

**Statement.** Given a prompt `P1` whose complete blocks were remembered, and a second prompt
`P2`, `PrefillWithPrefix` attaches exactly `b * floor(L/b)` leading positions, where `L` is
the length of the longest common token prefix of `P1` and `P2`, and reports that count as
`ReusedPositions`. It never reports a partial block and never adopts one block id twice. The
attached keys and values are numerically identical to a fresh prefill of those positions.

**Proof (structural).** `Match` walks `P2` in whole blocks, computes the chain key from the
running parent and the block's token hash, looks the key up, and compares the stored token run
because the hash may collide. It stops at the first block that is absent or unequal, and it
also stops if the block id was already returned, so the result is a prefix whose length is a
multiple of `b` and no longer than `L`. `Remember` stores only runs of exactly `b` tokens, and
only when `rememberFullBlock` sees `(pos+1) % b == 0`, so a block becomes reusable only when
its contents stop changing. `adopt` refuses a non-empty cache and a repeated id, which is the
point where the shared-block read-only rule is enforced.

**Proof (numerical).** Reuse skips the projections and attention for the adopted positions;
by construction those blocks are the ones the earlier prefill wrote for the same tokens at the
same positions, because the chain key includes the position. `internal/llama` asserts the
result equality exactly: `TestLogitsForCachedMatchesAFreshPrefill` and
`TestPagedPrefillMatchesContiguous`. This document treats those as the numerical half rather
than repeating the argument.

**Machine check.** `TestPrefixMatchIsTheLongestWholeBlockPrefix` enumerates all 31 binary
prompts of length 0 through 4 and all 961 pairs, creating a fresh pool per pair so no earlier
prompt can contribute a longer match. It asserts `ReusedPositions`, `Len` and `BlocksHeld` for
every non-empty pair.

**Known boundary.** The check covers one block size (2). A change to `Remember`'s block-size
arithmetic is covered by `internal/llama`'s own tests but not by this sweep; the proof is what
extends it.

### L3 — exhaustion is an error, not a leak

**Statement.** When `acquire` finds an empty free list and the prefix index has nothing to
evict, it returns `ErrPoolExhausted`; a cache that hit that error holds no more blocks than
the pool owns; `Reset` returns those blocks.

**Proof.** `acquire` loops while `len(free) == 0`, first trying `evictOne`; it returns the
sentinel only when there is no index or eviction made no room. `ensureBlocks` does not append
the failed id. The cache's block list therefore contains only successful acquires, at most
`B` of them, and `Reset` releases each.

**Machine check.** `TestPoolExhaustionIsReportedAndLeavesNothingHeld` uses a two-block pool
and a prompt one position past its capacity, asserts `errors.Is(err, ErrPoolExhausted)`, then
asserts `Free == Blocks` after `Reset`. The eviction side (a remembered prefix gives up a
block before the pool reports exhaustion) is `TestAcquireEvictsARememberedPrefixBeforeRefusing`
in `internal/llama`.

### E1 — one terminal event per drained sequence

**Statement.** For every sequence whose caller drains its event channel, the channel carries
exactly one event with `Done == true`, whose `FinishReason` is one of the five defined
reasons, and for which `Generated` equals the number of token events delivered. No event
follows the terminal one, and the channel is closed exactly once. The engine's
`requests_finished_total` and `finished_by_reason` totals agree for the same requests.

**Proof.** The only writer of a sequence's event channel is `emit`, called from the pump
goroutine. A sequence leaves `e.active` in `finish`, which also closes the channel, and the
pump only advances sequences taken from `e.active` under the lock at the start of a round.
Every terminal path calls `finish` exactly once and returns without adding the sequence to
`decode`: `sample` returns `false` after finishing a sequence, `prefill` returns after its
error path, `decode` finishes each batch member and returns, and `reapAbandoned` finishes each
abandoned sequence exactly once because `finish` removes it from the map. `finish` emits the
terminal event before closing. Therefore a drained channel has one terminal event and then
closes.

**Exception.** An abandoned sequence is defined to receive no terminal event: `emit` refuses
everything once `abandoned` is set, and `finish` calls it anyway, so the terminal event is
dropped and the channel closes. The statement above is scoped to drained sequences; the
`Event.Generated` comment in `internal/engine/engine.go` records the measured consequence.

**Machine check.** `TestEngineExactlyOneTerminalEventPerDrainedSequence` covers three
`MaxActive` values, three token budgets and three request counts, drains every channel
concurrently, and checks the terminal count, the reason enum, `Generated`, the absence of
post-terminal events, the round token bound, and the counter sums. The abstract lifecycle is
also model-checked by `Scheduler.tla`.

### E2 — the round bound

**Statement.** A pump round advances at most `MaxActive` sequences; each advancing sequence
contributes at most one token event. `Stats.Active` counts accepted-not-finished requests
including queued ones, so `Active - Queued <= MaxActive` is the correct reading. (The naive
`Active <= MaxActive` is false; see N1.)

**Proof.** `Pump` snapshots `e.active`, sorts by id, and calls `admit(seqs, e.maxActive,
policy)`, which returns at most `e.maxActive` sequences. The phases below iterate only that
slice. In the sample phase each sequence emits at most one token; the decode phase does not
emit tokens. A terminal event is not a token event. `Stats.Queued` is
`max(0, len(active) - maxActive)` under the same lock, so the subtraction is exactly the size
of the advancing subset, bounded by `MaxActive`.

**Model check.** `Scheduler.tla` makes a round choose a set `S` and asserts
`Cardinality(S) <= MaxActive`; the injected variant removes the guard and TLC reports it.
The Go check groups events by the `Round` field stamped at the top of the round and asserts
that no round carries more than `MaxActive` token events.

### N1 — a plausible invariant that does not hold

`Stats.Active` is not the number of sequences a round can advance. `Submit` publishes a
sequence into `e.active` immediately; the queue limit is `len(active) - maxActive`. With
`MaxActive` 1 and three submissions before the first pump, `Active` is 3, `Queued` is 2, and
`Active-Queued` is 1. `TestActiveCountsQueuedRequests` asserts both sides of that distinction.
The corrected bound is E2.

### S1 — the stop gate and the blocking body cut at the same place

**Statement.** Let `T` be a reply's decoded text and `S` a stop list. Let `cut(T,S)` be the
prefix of `T` before the earliest occurrence of any non-empty `s ∈ S`, or all of `T` when
none occurs. Feeding `T` to `stopGate.push` in arbitrary chunks, then calling `flush`, and
concatenating the released strings yields `cut(T,S)`; the gate reports a match exactly when
`T` contains one; no released byte lies at or after the match. The blocking path returns the
same `cut(T,S)` and the same finish reason.

**Proof.** The gate keeps two indices into `seen`: `sent` (bytes the client has) and `seen`
(all text so far). Its invariant is `sent <= cut(seen,S)` when a match exists, and
`sent <= safePrefixLen(seen,S)` otherwise, where `safePrefixLen` is the largest prefix that
does not end in a proper prefix of any stop string.

- *No match in `push`.* The bytes released are `seen[sent:safe]`; `safe` is chosen so the
  held suffix contains every possible start of a future match, and any match wholly inside
  the released part would already have been found. So the invariant holds.
- *A match, with no earlier possible partial.* `earliestPartialStop` returns -1, meaning no
  proper prefix of any stop ends before `len(kept)`; the released suffix from `sent` ends
  exactly at the cut and the gate reports the match.
- *A match, with an earlier possible partial at `hold`.* `earliestPartialStop` only returns
  indices `i < len(kept)`, so releasing up to `hold` keeps `sent` strictly before the cut.
  The complete match is not reported yet, because a longer stop starting earlier could still
  win; a later `push` or `flush` settles it.
- *Flush.* If a match exists, it releases up to `min(len(kept), len(seen))` and reports it;
  otherwise it releases the rest. Concatenation is therefore `cut(T,S)` exactly.

The blocking path calls `cutAtStop` on the same decoded text, so both transports agree.

**Machine check.** `TestStreamingAgreesWithBlockingAtEveryStop` fixes one greedy reply,
enumerates every distinct 1- and 2-rune substring as a stop string plus one string
the reply does not contain, and compares blocking and streaming content and finish reason for
all of them. This is complete for those stop lengths on that reply, not for arbitrary text.
`TestStopGateHoldsBackAPartialMatch`, `TestStopGateReleasesTextBeforeTheHeldTail`,
`TestStopGateDropsTheStopAndEverythingAfterIt` and `TestCutAtStopChoosesTheLeftmostMatch` pin
the individual transitions. The proof above is what covers the unbounded text case; it assumes
the code matches the case description, which no test can establish for all inputs.

### S2 — a constrained reply parses at every budget

**Statement.** A `/v1/completions` reply requested with
`response_format: {"type":"json_object"}` parses with `encoding/json` on both transports for
every `max_tokens` from 0 through 8, including a budget that ends inside an open document.

**Proof.** The reply path appends `jsonSuffix(text)`, which replays the text through
`jsongrammar.State` and appends `State.Finish`; J1 says a finishable prefix plus its finish is
valid JSON. The mask admits a token only when `Allowed(id, remaining-1)` holds; J2 says that
step leaves either a valid document or a state closable within the remaining bytes, one byte
per token, so an induction on the budget shows the reply is closable when the budget expires.
The server's JSON suffix is the same `Finish`, so the two halves meet.

**Machine check.** `TestJSONObjectRepliesParseUnderEveryBudget` performs both transports at
budgets 0..8 and validates every body. `TestJSONObjectRepliesAlwaysParse`,
`TestJSONObjectStreamsParseableUnderEveryBudget` and
`TestJSONObjectStreamsTheSameTextAsItBlocks` cover the same contract end to end in
`internal/server`.

### J1 — accepted prefixes are prefixes of JSON

**Statement.** For a state reached by feeding bytes to `State.Step`, if `Step` accepted every
byte then (a) the bytes are a prefix of at least one valid JSON text, (b) if `Complete()` is
true the bytes are valid JSON, and (c) a refused byte leaves the state unchanged.

**Proof.** The machine is a deterministic prefix grammar for JSON's `text`, `value`, object,
array, string, number and literal productions; every accepting transition corresponds to a
production rule, and the only accepting states are the positions in that grammar. The
exhaustive check compares the machine to `encoding/json` on the bounded domain; the repository
test `TestPrefixAgreesWithEncodingJSON` does the same over a wider alphabet and depth.

**Machine check.** `TestJSONGrammarAcceptedPrefixesComplete` walks the prefix tree of all
strings of at most four bytes over `{}[]":, 012.-e\tn`, a 17-byte alphabet chosen to reach every
state class. For a finishable accepted prefix it conjoins `State.Finish` and requires valid
JSON; for a complete one it requires the bytes themselves to be valid JSON; for the states
where `Finish` refuses to invent a missing byte (an open escape, half a character, a literal
or number still owed input) it records the state as a legal prefix with a required
continuation rather than asserting a suffix. The domain is complete for that alphabet and
depth; it is not a proof for deeper nesting, which the proof argument supplies.

### J2 — the mask's budget rule is sound

**Statement.** For a state reachable through the mask, if `Allowed(id, after)` is true then
replaying `id`'s bytes succeeds; if the resulting text is not already valid JSON, the grammar
accepts some suffix of at most `after` bytes that completes the document; and
`Allowed(id, after)` implies `Allowed(id, after+1)`.

**Proof.** `Allowed` clones the state, replays the token, and returns false if any byte is
refused. When `MinClose` is non-negative it compares it with `after`; when the state is
unfinishable it computes the bytes still owed (continuation bytes, `\u` digits, an escape's
closing quote) and requires them plus the repaired state's `MinClose` to fit. Each token emits
at least one byte, so bytes are an upper bound on tokens. The monotonicity follows because
every comparison is `needed <= after`.

**Machine check.** `TestJSONMaskBudgetIsSound` explores every sequence of at most three
tokens from an 11-token set, every token and every `after` in 0..3, and independently searches
the repair alphabet for a suffix within the budget. It also asserts monotonicity. The domain is
bounded by token set and depth; the proof is the general argument.

### T1 — tokenizer round trip

**Statement.** For valid UTF-8 text `s`, `Decode(Encode(s, false)) == s`. The exact-inverse claim covers
the leading space: a SentencePiece vocabulary adds a dummy space marker while encoding and
`Decode` removes exactly that one; a byte-level vocabulary does neither.

**Proof.** Encoding emits a piece per vocabulary entry; decoding renders each piece back
through the same vocabulary family's convention, buffers byte-fallback runs until they form a
character, and trims the dummy prefix only when `addSpacePrefix` was set. The two families are
kept apart because rendering a SentencePiece piece through the byte table is not a no-op.

**Machine check.** `TestTokenizerRoundTripOverAlphabet` checks every string of at most four
runes over `{a, Z, space, é, 北, ., newline, 0}`. The repository's
`TestRoundTripEveryRuneByteLevel` checks every Unicode code point against a byte-level fixture,
and `TestRoundTripText` covers strings. The bounded check is not a proof for arbitrary
strings, because the encoder is not obviously concatenative across chunk boundaries.

### T2 — control tokens are matched whole

**Statement.** For each control piece `C` of the fixture, `EncodeWithSpecials(C, false)`
returns exactly `[id(C)]`; `Encode(C, false)` returns no control id; `Decode([id(C)])` is the
empty string.

**Proof.** `EncodeWithSpecials` scans for the longest special prefix at each position, emits
its id, and encodes the gaps as text; `Encode` calls only the text path, which cannot produce
a control token because control pieces are not in the text index. `Decode` skips tokens whose
type is `Control`, which is why a control piece contributes no text.

**Machine check.** `TestTokenizerControlPiecesAreMatchedWhole` covers the fixture's three
control pieces and a marker in the middle of ordinary text. The domain is the fixture's
control list; a vocabulary with different control pieces is covered by the tokenizer's own
tests.

### R1 — RoPE's boundary cases

**Statement.** `rope.apply(x, 0)` returns `x` unchanged; dimensions `[RopeDim, HeadDim)` are
not touched; the rotation preserves the head's norm in exact arithmetic.

**Proof.** `newRope` builds `cos[0] = 1` and `sin[0] = 0`, and `apply` at position 0 computes
`x0*1 - x1*0` and `x0*0 + x1*1`. The loop runs `k < dims/2` and writes only the paired
indices, so the tail is never addressed. Each pair is a plane rotation, which preserves the
sum of squares; float32 rounding makes the test's tolerance non-zero.

**Evidence.** `go test -run 'TestRopeAtZeroIsIdentity|TestRopeLeavesTailUntouched|TestRopePreservesNorm' ./internal/llama`.
The cross-implementation check is `just xcheck-rope`.

### M1 — the engine's stop optimization cannot stop on the wrong token

**Statement.** The token ids passed to `engine.Request.Stop` come only from stop strings that
encode to exactly one token. A stop string that encodes to zero or more than one token
contributes no id; its cut is made from the decoded text by `cutAtStop`.

**Proof.** `stopTokenIDs` appends `enc[0]` only when `len(enc) == 1`; the comment on the
function records the failure that rule prevents: passing the first token of `" Paris"` makes
the engine stop at the first space of a reply. Every stop string, single-token or not, is
still cut from the text by the same `cutAtStop` path, so the optimization changes only when
generation ends, never where the reply is cut.

**Evidence.** `go test -run 'TestMultiTokenStopString|TestSingleTokenStopReachesTheEngine' ./internal/server`.

## Formal models

Two TLA+ models live in [`formal/`](../formal/README.md). Both are run with TLC 2.19 from
`tla2tools.jar`; the download line and the expected output are in that directory's README.

### BlockPool — reference counting and release

`formal/BlockPool.tla` models `BlockPool`'s free stack and `refs` array. `Acquire` pops the
last free block and assigns count one; `Retain` increments a positive count; `Release`
decrements and appends to free only at zero. The constants are three blocks and a maximum
count of two, which is enough to exercise every transition pair.

```bash
java -cp formal/tla2tools.jar tlc2.TLC -config formal/BlockPool.cfg -metadir /tmp/tlc/blockpool formal/BlockPool.tla
```

Recorded result: **no error**, 121 states generated, 38 distinct, depth 7, no deadlock.
TLC checks `RefsNonNegative`, `FreeDisjoint`, `FreeComplete`, `FreeUnique` and `Accounting`.

### Scheduler — terminal events and the round bound

`formal/Scheduler.tla` models `Submit`, one pump round choosing at most `MaxActive` sequences,
and per-sequence `emit` / `finish` / `abandon` outcomes. Three requests and `MaxActive = 2`
give a finite state graph with a quiescent self-loop once every request is done, so TLC's
deadlock check does not report the end of the run as a deadlock.

```bash
java -cp formal/tla2tools.jar tlc2.TLC -config formal/Scheduler.cfg -metadir /tmp/tlc/scheduler formal/Scheduler.tla
```

Recorded result: **no error**, 686 states generated, 125 distinct, depth 6, no deadlock.
TLC checks `TerminalAtMostOnce`, `ClosedAtMostOnce`, `DoneHasBeenClosed` and `RoundBound`.

### The checker has teeth

Each model has an injected fault selected by `InjectBug = TRUE` in a separate config. These
are not claims about the Go code; they show that a TLC run reporting no error is a statement
about the checked invariants rather than about TLC starting up.

```bash
java -cp formal/tla2tools.jar tlc2.TLC -config formal/BlockPoolBug.cfg -metadir /tmp/tlc/blockpoolbug formal/BlockPool.tla
java -cp formal/tla2tools.jar tlc2.TLC -config formal/SchedulerBug.cfg -metadir /tmp/tlc/schedulerbug formal/Scheduler.tla
```

`BlockPoolBug.cfg` makes `Release` push a block that still has holders. TLC exits non-zero
after four states with a trace whose last state is `refs = <<0, 0, 1>>`, `free = <<1, 2, 3>>`,
violating `FreeDisjoint`. `SchedulerBug.cfg` makes a finished request eligible again and drops
the round bound. TLC exits non-zero after four states with `closes = <<2, 0, 0>>`,
`terminals = <<2, 0, 0>>`, violating `TerminalAtMostOnce` and `ClosedAtMostOnce`.

### What the models abstract

A model check is not a proof about the Go program. The abstraction gaps:

- **BlockPool has no prefix index, eviction policy or KV storage.** `Remember` and
  `evictTail` are ordinary `retain`/`release` calls in the model. The model does not check
  that eviction picks a tail, only that the accounting survives whatever calls it.
- **The free stack's order is not part of the checked property.** `Acquire` pops the end, so
  TLC explores orders, but no LIFO or locality invariant is claimed.
- **The reference count is capped at two.** Counts above that are the same arithmetic,
  unbounded; the cap is what keeps the state graph finite.
- **Scheduler has no channels, prompts, decode or sampling.** `emit` is a state-preserving
  step: it says a request advanced, not what it emitted. The terminal event is a counter that
  stands for `finish` emitting `Done` and closing the channel.
- **Scheduler has no caller and no `abandonGrace`.** An abandoned request is a transition to
  done with zero terminals, which matches the Go engine's documented "no Done for an
  abandoned stream". The timed wait in `emit` is not modelled.
- **No liveness.** Neither spec has a fairness constraint; TLC checks safety only.
- **The constants are tiny.** Three blocks or three requests expose the local accounting
  bugs because those bugs are local; the Go checks in `internal/verify` are what cover the
  larger finite domains.

## Known limitations

- **No invariant claims numerical finiteness.** A quantized block's scale is an F16 pattern
  from the file and can represent infinity or NaN; the loader has its own NaN-scale check
  (`TestNaNScaleTensorMustNameARealTensor`), but "all activations stay finite" is not
  established here.
- **G1 enumerates every prefix of one fixture, not arbitrary malicious files.** The parser's
  other error paths are covered by `internal/gguf`'s own tests; a total-function proof for
  arbitrary bytes is not attempted.
- **T1's bounded alphabet is not all text.** The repository's every-code-point sweep covers
  single runes on a byte-level vocabulary; arbitrary concatenations rely on the encoder's
  construction rather than on an enumerated domain.
- **S1's finite sweep uses stop strings of one and two runes.** The proof covers longer
  stops and overlapping stops; only the individual gate transitions are tested, not every
  chunking of every text.
- **J1 and J2 are exhaustive only for shallow depth.** The grammar's own tests reach deeper
  documents, but neither this document nor those tests prove the automaton for all nesting.
- **E1's "exactly one" is scoped to a drained caller.** An abandoned sequence receives zero
  terminal events by design; the model records that as at most one, not exactly one.
- **The engine's decode-failure path is unexercised by the checks here.** Reaching it needs a
  cache the engine did not build; `internal/engine`'s comment on that arm records the same
  limitation.
