-------------------------- MODULE Scheduler ---------------------------
(***************************************************************************)
(* A model of the engine's request lifecycle: Submit admits a request, a    *)
(* pump round advances at most MaxActive of the admitted requests, and each *)
(* advance either emits a token, finishes the request, or abandons it.     *)
(*                                                                         *)
(* The properties TLC checks are the ones a reader of the event stream      *)
(* relies on: a request gets at most one terminal event, its channel is     *)
(* closed at most once, a request that is done has been closed, and a round *)
(* never advances more than MaxActive requests.                             *)
(*                                                                         *)
(* InjectBug = TRUE is a deliberate fault used to prove the checker looks   *)
(* at these properties. It makes already-finished requests eligible again,  *)
(* so a second finish can add a second terminal event, and it drops the     *)
(* MaxActive bound on the set a round may advance.                          *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS Requests, MaxActive, InjectBug

Statuses == {"queued", "running", "done"}
Actions == {"emit", "finish", "abandon"}

VARIABLES status, terminals, closes, picked

vars == <<status, terminals, closes, picked>>

Init ==
    /\ status = [r \in Requests |-> "queued"]
    /\ terminals = [r \in Requests |-> 0]
    /\ closes = [r \in Requests |-> 0]
    /\ picked = 0

Running == {r \in Requests : status[r] = "running"}

\* Requests a round may choose from. The injected fault also offers done
\* requests, which is how a second terminal event becomes reachable.
Eligible ==
    IF InjectBug
    THEN {r \in Requests : status[r] # "queued"}
    ELSE Running

Admit(r) ==
    /\ status[r] = "queued"
    /\ status' = [status EXCEPT ![r] = "running"]
    /\ UNCHANGED <<terminals, closes, picked>>

\* One pump round. S is the set advanced this round (at most MaxActive in the
\* real engine); choice gives every request in S one action. A round with an
\* empty S is not a pump: the engine counts a round only when it had work.
Pump(S, choice) ==
    /\ S \subseteq Eligible
    /\ S # {}
    /\ (InjectBug \/ Cardinality(S) <= MaxActive)
    /\ choice \in [S -> Actions]
    /\ status' = [r \in Requests |->
         IF r \notin S THEN status[r]
         ELSE IF choice[r] = "emit" THEN "running" ELSE "done"]
    /\ terminals' = [r \in Requests |->
         terminals[r] + (IF r \in S /\ choice[r] = "finish" THEN 1 ELSE 0)]
    /\ closes' = [r \in Requests |->
         closes[r] + (IF r \in S /\ choice[r] \in {"finish", "abandon"} THEN 1 ELSE 0)]
    /\ picked' = Cardinality(S)

\* A self-loop only after every request has finished. Without it TLC would
\* report the legitimate end of the run as a deadlock; before it, a stuck
\* state is a real deadlock.
Quiescent ==
    /\ \A r \in Requests: status[r] = "done"
    /\ UNCHANGED vars

Next ==
    \/ \E r \in Requests: Admit(r)
    \/ \E S \in SUBSET Eligible: \E choice \in [S -> Actions]: Pump(S, choice)
    \/ Quiescent

Spec == Init /\ [][Next]_vars

\* Safety properties.
TerminalAtMostOnce == \A r \in Requests: terminals[r] <= 1

ClosedAtMostOnce == \A r \in Requests: closes[r] <= 1

DoneHasBeenClosed == \A r \in Requests: status[r] = "done" => closes[r] = 1

\* Each round advances at most MaxActive requests. This is the property that
\* keeps a burst from allocating a batch whose scratch dwarfs the model.
RoundBound == picked <= MaxActive

Invariants ==
    /\ TerminalAtMostOnce
    /\ ClosedAtMostOnce
    /\ DoneHasBeenClosed
    /\ RoundBound

=============================================================================
