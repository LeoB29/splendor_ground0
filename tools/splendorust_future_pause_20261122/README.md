# Cooperative pause and checkpoint reuse for future runs

This separate version leaves all existing frozen experiments unchanged. It is
execution infrastructure plus an end-to-end qualification runner, not a new
strength study or an approved training-data loader.

## What changes

1. A SQLite transaction serializes each decision permit with a pause request.
   Once pause is requested, no new move or game lease is admitted.
2. Already admitted moves finish under their original complete-response clocks.
   A durable response and independently checked transition advance the cursor.
   A true deadline outcome remains a forfeit; an uncertain dispatch never retries.
3. Each lane checkpoints its exact next state and shuts down its owned service.
   The owner records actual worker/service exits before declaring the run paused.
4. Resume consumes one coordinator-bound checkpoint handoff. It starts the next
   undispatched move in fresh processes, retaining original absolute deadlines.
5. Previously passed verification is represented by a compact, scoped receipt.
   Resume verifies that receipt, checkpoint, source/model bindings and new tail.
   It does not reread the entire old raw archive twice.

The coordinator database is a trusted local authority; a hash is not a signature
against someone who can rewrite both the database and all evidence. Capsule
digests/inventories come from an immutable SQLite seal, not the editable capsule
or its auxiliary publication file. Changed, stale or swapped checkpoints reject.

## Evidence reuse has an explicit limit

Fast resume means **previous semantic verification reused**. It does not mean
every historical raw byte was freshly checked. Raw evidence is retained and a
full final integrity pass is mandatory. Changed old evidence can therefore be
detected at final verification even after a fast resume. Neither a checkpoint
nor this infrastructure's final-integrity receipt grants scientific acceptance.
A future study must retain its own game accounting, model replay, statistical
stopping and acceptance requirements.

`verifier.py` independently checks new corrected-rule transitions, original
clocks, exact coordinator records, ownership, closure and exhaustive source
partition. Transition rechecks are not counted as scientific whole-game replays.

## Interfaces

- `coordinator.py`: transactional dispatch/drain/checkpoint/resume, single-use
  leases and handoffs, failure/unknown states, truthful timeout cleanup.
- `receipts.py`: scoped capsule sealing, strict path validation, trusted-tip
  verification and explicit final-integrity requirement.
- `service.py`: isolated decision service with parent-supervised send and complete
  response receipt, original deadlines and exact Windows Job cleanup.
- `runtime.py`: actual multi-process integration, small-record publication,
  checkpoint reuse and final raw-archive integrity check.
- `qualify.py`: four-lane deterministic and two-lane unchanged EF8A512 fixtures,
  pause during outstanding requests, fresh-process continuation, exact trajectory
  comparison, corrected-rule counterexamples and corruption tests.

The supplied `create_run` produces explicitly labelled qualification fixtures.
Integrating this API into a future scientific collector or benchmark requires a
separately frozen plan and its actual player/rules/data-entrypoint qualification.
It is not permission to launch a study or relabel historical training targets.

For an already prepared future fixture, from the repository root with the normal
project Python path:

```text
python -B -m tools.splendorust_future_pause_20261122.runtime run --root <future-root>
python -B -m tools.splendorust_future_pause_20261122.runtime pause --root <future-root>
python -B -m tools.splendorust_future_pause_20261122.runtime status --root <future-root>
python -B -m tools.splendorust_future_pause_20261122.runtime resume --root <future-root>
python -B -m tools.splendorust_future_pause_20261122.runtime final-integrity --root <future-root>
```

`pause` requests draining; only a `PAUSED` checkpoint with actual exits confirms
completion. `resume` is an explicit action, never a timer or automatic retry.
The executable fixture runner refuses the namespaces of old experiments.

If a process dies after a dispatch but before a trustworthy durable disposition,
ordinary resume refuses it. Diagnosing such a failure remains separate work;
clock resets, replacement games and retries are never silently authorized.

## Qualification on 22 November 2026

The final combined suite passed 200 tests, with one Windows file-symlink test
skipped because its creation privilege was unavailable. The separate real
directory-junction containment test passed.

Actual qualification passed in 274 seconds:

- Four deterministic workers: all eight resumed decisions, complete outputs and
  states exactly matched uninterrupted execution.
- Two unchanged EF8A512 workers: all four resumed decisions, complete outputs and
  states exactly matched uninterrupted execution; 11 corrected-rule edge cases
  also passed using the actual network.
- Pause was requested while decisions were active. Only those decisions finished;
  all owned workers/services exited before checkpoint handoff. Original 119/120
  second decision allowances and absolute study deadlines stayed unchanged.
- Forged checkpoint publication and a second resume were rejected. Deliberate
  historical-byte corruption was detected by the final integrity audit.
- Checkpoint verification plus handoff took 15.46 seconds in the deterministic
  fixture and 16.71 seconds with EF8A, with zero historical lane-file reads.
  These measurements include the explicit preflight check and resume validation,
  but exclude fresh-worker startup. They are small-fixture measurements, not a
  timing guarantee for arbitrary future studies.

The first process fixture exposed a duplicate-resume error-contract defect;
it failed closed and dispatched no duplicate move. The defect was corrected.
A separate test run exposed an overly tight host-wall assertion in the simulated
blocked-transport test; only that test was corrected, retaining the move clocks.
Both failed attempts and the original source snapshot are preserved.

Evidence: `outputs/splendorust_future_pause_combined_20261122_03`,
`outputs/splendorust_future_pause_actual_20261122_02`, its `_evidence` folder,
and independent reviews in `outputs/splendorust_future_pause_20261122_01/reviews`.
This qualification does not alter or resume the current live4096 experiment.
