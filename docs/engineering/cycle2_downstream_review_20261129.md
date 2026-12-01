# Review of the downstream fix candidate — 29 November 2026

Reviewer: Claude Code advisor (session 9b4ca6e0). Codex wrote the candidate (12:27–12:40) and ran out of usage before reporting.
This is an engineering review of unfinished code. It is not an `independent_review` of any stage contract, and it approves nothing.

> **Update, 29 Nov 19:45:** collection stopped at c201 at 15:59, and the waiting coordinator then stopped itself (see AGENT_CURRENT.md). Section 4 and missing piece 1, the retirement tool, no longer apply. The handover check must be redone for a self-stopped predecessor and a new collection request. R1 and S1–S3 still apply.

**Verdict:** a sound base, but not ready. It needs one required change, three recommended changes, and the missing operator steps (section 3).

## 1. What was checked and is correct

- **Scope of real changes.** Each candidate file was compared with its closest original, ignoring package renames. Only these differ:
  - live: `audit.py`, `control.py`, `execution.py`, `lane.py`, `launcher.py`, `ownership.py` (imports and supervision only);
  - training: `seal.py`, `worker.py` (one import each);
  - binding: `checker.py` (imports and the live execution authority);
  - new or renamed: `database.py`, `cleanup.py`, `queue.py`, `queue_launcher.py`, `training_launcher.py`, `training_driver.py`, `training_execution.py`, `binding_execution.py`, `handover.py`, `prepare.py`, `inventory.py`, `training_preparation.py`.
- **Training package.** It equals the production package `training_20261125_v3`, apart from the package name and the executor import. `training_driver.train_all` is line-for-line identical to production `pipeline_v3.train_all`; only collection-only code was dropped.
- **Live package.** It uses the production v1 and v2 files.
  - Only the database and supervision imports changed.
  - v2's `qualification_recovery` dispatch is intentionally absent; it is not needed for play.
- **Database.** The busy wait is set when the connection opens (`database.py:23`), and the old `PRAGMA busy_timeout=10000` reset is gone. This is the only SQLite connection in the candidate.
- **Job list.** Every Job read in the training, binding, live and queue supervisors goes through the bounded 28 Nov reader:
  - `custody.observe` / `empty_proof` / `completion_proof` via `outer_custody.JobCustody`;
  - live `ownership.observe_job` via `cleanup.observe_job`.
- **Handover check.** `handover.verify_retired_queue` is strict. It requires:
  - the exact 29 Nov request (fc7764a2…);
  - an observed failed exit with an empty, fully accounted Job;
  - the old observer gone;
  - no intents, delegations or results;
  - all old destinations unused.
- **Tests.** I re-ran the 19 candidate tests, and they pass (7 min 51 s). Most of that time is the real 300 s locked-writer test.

## 2. Findings

### Required before production

**R1 — the 300 s database wait can turn a long disk stall into a timeout loss** (`database.py:20`).
- A move's clock starts at dispatch (`try_dispatch`), and stall time counts against its 120 s allowance (`control.py:79`).
- In batch c157, normal moves took a median of 2.5 s (99th percentile 3.8 s). The move caught in the 28 Nov stall took **46.6 s**.
- With a 300 s wait, a stall of roughly 115–300 s would no longer stop the run. The stalled move would pass its 120 s deadline and be committed as a deadline forfeit, which changes a game.
- The old 10 s wait stopped the run instead, and that stop was recoverable.
- **Fix:** set the wait to about **90 s**. That covers every stall seen so far (17–46 s). A stall long enough to threaten a move deadline still stops the run cleanly. Update `test_database.py:43` to match (61 s survives; 90 s fails).

### Recommended

**S1 — the cleanup budget can be zero** (`cleanup.py:13–23`).
- `CleanupBudget.remaining()` is 0 once the stage clock has expired, which is exactly the case when a stage fails on its deadline.
- Forced retirement then fails immediately and records `cleanup_errors`. That blocks the next recovery, which requires a failed exit with `cleanup_errors == []`.
- The original code gave 5 s.
- **Fix:** give the budget a floor, for example at least 30 s. Cleanup after a deadline doesn't affect any result.

**S2 — clean-completion proofs still wait only 5 s:**
- `training_execution.py:277`, `binding_execution.py:275`, `queue_launcher.py:292`, `training_launcher.py:173`: `empty_proof(forced=False)`;
- live `execution.py:393` and `launcher.py:269`: `else 5`.

During a disk stall, a worker's child processes can take longer than 5 s to disappear. A successful stage would then be marked failed. This is unchanged from production, but the brief asked for these timeouts to be checked.
- **Fix:** about 60 s. It only waits while something is still exiting.

**S3 — `close_lanes` builds its budget before closing anything** (`cleanup.py:30`).
- `live control.run_epoch` defaults to `boundary=lambda: None` (`control.py:84`), which has no clock fields, so `close_lanes` would raise before releasing any handle.
- Production always passes a real `Boundary`, so the risk is low.
- **Fix:** build the budget inside the `try`, falling back to a fixed 30 s.

### Notes (no change needed)

- Test outputs were written inside the cycle's preparation folder (`downstream_20261129_01/test_runs`, `training/downstream_20261129_01/tests`). They are clearly labelled and harmless.
- When the old coordinator is retired, its own observer cleans up with the old immediate-retry custody. If that cleanup records an error, `verify_retirement` refuses the handover, which fails safe. The Job holds a single process, so this is unlikely.
- `queue.__init__` publishes `predecessor_retired.json` without overwrite, so the new queue folder can be used only once. This is consistent with the single-attempt rule.

## 3. Missing pieces (unfinished, not defects)

1. **A retirement tool** that stops only the waiting 29 Nov coordinator driver, chosen by exact identity:
   - the identity is the pid and creation time in `PREP/succession_recovery_20261129/scientific_driver01/driver_release.json`;
   - before terminating, it checks the creation time and that the command line equals `succession_launch_recovery_20261129.command(request,'driver')`;
   - it terminates with a nonzero code and never touches the observer, collection or anything else;
   - it has a dry-run mode, and afterwards it runs `handover.verify_retired_queue`.
2. **A helper to run the candidate trainer qualification** on the approved candidate qualification stage, with the original release, mirroring `PREP/training/actual_qualification01`. The original took about 45 s.
3. **Unsigned training contracts:** `prepare.training_contracts()` has not been run.
4. **Codex's own summary**, including any known gaps.

## 4. Timing

- **Retiring the old coordinator is the only step with a deadline.** It must happen before collection is accepted, around **11:00 Monday 30 Nov** (an estimate; 191 of 272 batches were done at 13:00 Sunday). Otherwise the old coordinator launches training with the old code, and this route closes.
- **The new queue can launch later.** It reads the collection result whenever it starts, so its launch can follow the remaining reviews (Monday or Tuesday). Training simply starts later.
- **Fallback:** if the candidate isn't ready on Monday morning, leave the old coordinator alone. Training and live then run with today's code and today's stop risk.

## 5. Order of work

1. Codex: R1, S1–S3, the retirement tool (dry run only), the qualification helper, `prepare.training_contracts()`, and tests. No self-review, no launch, no retirement.
2. Advisor: review the changes and the unsigned training contracts, publish the training stage review, and run the trainer qualification.
3. Codex or advisor: `prepare.binding_contract`, then `prepare.queue_contract`, then the advisor's reviews.
4. User, Monday morning before about 10:00: approve retiring the old coordinator (dry run first). Then launch the new queue from terminal `c1` once its stage is approved.
