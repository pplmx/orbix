--------------------------- MODULE BlockPool ---------------------------
(***************************************************************************)
(* A model of internal/llama/BlockPool's reference counting: blocks move   *)
(* between a free stack and their holders, retain adds a holder, release   *)
(* drops one, and a block returns to the free stack only at refcount zero. *)
(*                                                                         *)
(* The model is deliberately smaller than the Go type: it has no prefix    *)
(* index, no KV storage and no allocator. What it keeps is the accounting  *)
(* every one of those depends on.                                          *)
(*                                                                         *)
(* InjectBug = TRUE is a deliberate fault used to show that TLC is actually *)
(* checking the invariants, not merely running. With it on, a release of a *)
(* block that still has holders also pushes the block onto the free stack, *)
(* which is exactly the double-free shape the Go guards prevent.            *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, TLC

CONSTANTS N,        \* number of blocks in the pool
          MaxRef,   \* largest reference count the model explores
          InjectBug \* TRUE injects the release-with-holders fault

BlockSet == 1..N

VARIABLES refs, free

vars == <<refs, free>>

Init ==
    /\ refs = [b \in BlockSet |-> 0]
    /\ free = [i \in 1..N |-> i]        \* all blocks start free, lowest first

\* acquire: pop the last free block (Go's free list is a stack) and give it
\* one reference. A block can only be acquired from the free stack.
Acquire ==
    /\ free # <<>>
    /\ LET b == free[Len(free)]
           rest == SubSeq(free, 1, Len(free) - 1)
       IN /\ refs[b] = 0
          /\ refs' = [refs EXCEPT ![b] = 1]
          /\ free' = rest

\* retain: add a holder to a block that already has at least one.
Retain(b) ==
    /\ b \in BlockSet
    /\ refs[b] > 0
    /\ refs[b] < MaxRef
    /\ refs' = [refs EXCEPT ![b] = @ + 1]
    /\ free' = free

\* release: drop one holder; the block returns to the free stack exactly when
\* the count reaches zero. The InjectBug branch frees it early as well.
Release(b) ==
    /\ b \in BlockSet
    /\ refs[b] > 0
    /\ LET r == refs[b] - 1
       IN /\ refs' = [refs EXCEPT ![b] = r]
          /\ free' = IF r = 0 \/ InjectBug THEN Append(free, b) ELSE free

Next ==
    \/ Acquire
    \/ \E b \in BlockSet: Retain(b) \/ Release(b)

Spec == Init /\ [][Next]_vars

\* Safety: a reference count is never negative, a block on the free stack is
\* never referenced, every unreferenced block is on the free stack exactly
\* once, and the two sets partition the pool.
RefsNonNegative == \A b \in BlockSet: refs[b] >= 0

FreeDisjoint == \A i \in 1..Len(free): refs[free[i]] = 0

FreeComplete == \A b \in BlockSet: refs[b] = 0 => \E i \in 1..Len(free): free[i] = b

FreeUnique == \A i, j \in 1..Len(free): free[i] = free[j] => i = j

Accounting ==
    Len(free) + Cardinality({b \in BlockSet : refs[b] > 0}) = N

\* With InjectBug = TRUE, FreeDisjoint must fail.
Invariants ==
    /\ RefsNonNegative
    /\ FreeDisjoint
    /\ FreeComplete
    /\ FreeUnique
    /\ Accounting

=============================================================================
