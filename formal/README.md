# Formal models

Two TLA+ models of Orbix internals, checked with TLC. They are small on purpose: each one
isolates the accounting a concurrent or cached structure depends on, and the state space is
small enough to exhaust in seconds.

| Model       | Go source                                                        | What it checks                                                                                                                         |
| ----------- | ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `BlockPool` | `internal/llama/paged.go` (`BlockPool`)                          | free/referenced partition, no free of a block with holders, no duplicate free entries                                                  |
| `Scheduler` | `internal/engine/engine.go` (`Submit`, `Pump`, `finish`, `emit`) | at most one terminal event and one channel close per request, a done request is closed, at most `MaxActive` requests advance per round |

## Running TLC

Java 17 or newer is required. Download the checker next to these files (the jar is not
committed; it is a 2.2 MB binary):

```bash
cd formal
curl -L -o tla2tools.jar https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/tla2tools.jar
cd ..
```

Check both models. Each command is independent, and `-metadir` keeps TLC's own state files
out of the repository:

```bash
java -cp formal/tla2tools.jar tlc2.TLC -config formal/BlockPool.cfg -metadir /tmp/tlc/blockpool formal/BlockPool.tla
java -cp formal/tla2tools.jar tlc2.TLC -config formal/Scheduler.cfg -metadir /tmp/tlc/scheduler formal/Scheduler.tla
```

Expected tail of the first run:

```text
Model checking completed. No error has been found.
121 states generated, 38 distinct states found, 0 states left on queue.
The depth of the complete state graph search is 7.
```

Expected tail of the second:

```text
Model checking completed. No error has been found.
686 states generated, 125 distinct states found, 0 states left on queue.
The depth of the complete state graph search is 6.
```

The state counts are properties of the constants in the `.cfg` files, not of the Go program.
Changing `N`, `Requests` or `MaxActive` changes them. Both runs finish in under a second at
these constants (TLC prints `Finished in 00s`); TLC is single-threaded here and the state
space is tiny. Both normal configs set `CHECK_DEADLOCK TRUE`, so "no error" also means no
reachable state was left without a successor; the all-done state has the `Quiescent`
self-loop for exactly that reason.

## Showing the checker has teeth

Each model has one deliberately injected fault selected by `InjectBug = TRUE`. The same
`.tla` file runs both configurations; only the `.cfg` differs.

```bash
java -cp formal/tla2tools.jar tlc2.TLC -config formal/BlockPoolBug.cfg -metadir /tmp/tlc/blockpoolbug formal/BlockPool.tla
java -cp formal/tla2tools.jar tlc2.TLC -config formal/SchedulerBug.cfg -metadir /tmp/tlc/schedulerbug formal/Scheduler.tla
```

Both exit non-zero. The BlockPool trace ends with a block released while it still has a
holder, and `FreeDisjoint` reports the violation:

```text
Error: Invariant Invariants is violated.
...
/\ refs = <<0, 0, 1>>
/\ free = <<1, 2, 3>>
```

The Scheduler trace ends with a second finish for the same request, and
`TerminalAtMostOnce` reports it:

```text
Error: Invariant Invariants is violated.
...
/\ closes = <<2, 0, 0>>
/\ terminals = <<2, 0, 0>>
```

`SchedulerBug.cfg` also removes the `MaxActive` bound from a round. TLC reports the first
invariant it reaches, which is `TerminalAtMostOnce`; the round bound is a separate
conjunct of the same `Invariants` operator.

## Refinement gap

A model check is not a proof about the Go code. What the models abstract away, and what a
reader should therefore not conclude from them:

- **BlockPool does not model the prefix index, eviction, or KV storage.** In Go,
  `PrefixIndex.Remember` takes a reference and `evictTail` releases one under the pool's
  lock; both are ordinary `retain`/`release` calls in this model. The model does not check
  that eviction picks a tail, only that whatever calls it keep the accounting.
- **The free list's order is not meaningful to the checked property.** `Acquire` pops the
  end of a sequence, so TLC explores orders, but there is no chain or LIFO invariant.
- **The Scheduler model abstracts away prompt prefill, decode, sampling, and channels.**
  "emit" is a state-preserving step; it records that a request advanced, not what it
  emitted. The terminal-event property is modelled as a counter that the Go implementation
  keeps as `finish` being called once and `close(s.events)` appearing at the end of it.
- **The Scheduler model does not model the caller.** The Go engine abandons a sequence whose
  event buffer stays full for `abandonGrace`; the model has an `abandon` action but no
  timed wait. A real sequence can therefore receive zero terminal events (abandoned), which
  the model records as `done` with `terminals = 0`; the checked invariants say "at most
  one", which is the part the drain path relies on.
- **Neither model checks liveness.** There is no fairness constraint, so TLC says nothing
  about a request eventually finishing; it only checks the safety state graph.
- **The constants are tiny.** Three blocks / three requests is enough to expose the
  accounting bugs above because they are local, but a TLC run at these sizes does not
  substitute for the exhaustive Go checks in `internal/verify`.
