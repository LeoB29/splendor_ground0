# Follow-up for the implementing agent — 29 November 2026 (rewritten after the c157 recovery launch)

This replaces section C and the prompt of `agent_resume_handoff_20261128.md`.
Sections A, B (token rules), D4 (launch lesson) and D5 (continuity notes) still apply.

## 1. What happened

- **The 28 Nov recovery collection stopped on 28 Nov at 18:54 Paris, during batch c157**, after the c137 exact replay had passed and c137–c156 had been accepted.
  - Lane 2 raised `sqlite3.OperationalError: database is locked`.
  - It came from `tools/splendorust_future_pause_20261122/coordinator.py` `_db()`, which uses `connect(timeout=10)`, during `commit_transition`.
  - The cause was a system-wide disk write stall:
    - no coordinator writes between 18:54:07 and 18:54:50;
    - ESENT event 508 records a 27-second write at 18:54:50 while Windows Update's BITS service was active;
    - similar stalls were logged on 23 Nov (31 s and 17 s);
    - the SSD reports healthy.
  - This was not the job-list check.
  - The 28 Nov coordinator stopped with it.
- **On 29 Nov the Claude Code advisor built and launched a c157 rerun recovery**, at the user's request ("actually resume yourself for now please").
  - **Collection driver:** `PREP/collection/scientific_recovery_20261129_01` (request 12cc65d4…).
    - It reruns all of c157 into `outputs/splendorust_cycle2_collection_20261125_01/amended_recovery_20261129_01/c157`.
    - It requires the 56 committed plies of the failed c157 to match exactly on 11 fields; otherwise it stops with no second attempt. The committed plies are recorded in `PREP/collection/recovery_20261129_01/failed_partial_c157.json`.
    - Then it runs c158–c271 into `cells/` and the final acceptance.
  - **Replacement coordinator:** `PREP/succession_recovery_20261129/scientific_driver01`. Trainer, binding review and live bindings are unchanged.
  - **Code:** new files only. They are copies of the 28 Nov recovery files with targeted changes:
    - `reproduction_20261129.py`;
    - `launch_recovery_20261129.py`;
    - `pipeline_recovery_20261129.py`;
    - `succession_recovery_20261129.py`;
    - `succession_launch_recovery_20261129.py`;
    - `tests/test_recovery_20261129.py`.
  - **Checks:** 175 recovery tests pass, and an independent reviewer approved. The reviews are in `PREP/reviews/collection_c157_rerun_contract01.json` and `PREP/reviews/succession_recovery_20261129_contract01.json`.
  - The original failed batch, both earlier drivers and both earlier queues stay recorded as FAILED.
- **Clocks:**
  - The collection phase cap ends around 4 Dec 22:00 Paris; about 36 hours of play remain.
  - The global ceiling is 16 Dec 20:09 Paris.
  - Releases are bound to the current Windows boot, so a restart would very likely end the cycle. The user is pausing Windows Update.
- **Do not launch any second collector or coordinator. Do not edit frozen files.**

## 2. Your task: the robustness fixes (task D2, widened)

The running collection still has two weak points inside its frozen workers. Both stop the run fail-closed.

- **Job-list check:** `tools/splendorust_collection4096_resume_20261118_v2/ownership.py` `members()` retries 8 times with no wait. This caused the c137 stop.
- **Database wait:** `future_pause_20261122/coordinator.py` `_db()` waits only 10 seconds. This caused the c157 stop.

The training and live stages use the same code: the live stage imports the same `Coordinator` and `JobCustody` in `tools/splendorust_cycle2_live_20261125/lane.py`, `control.py` and `execution.py`. The coordinator will launch them automatically, with this old code, once collection is accepted.

1. **Investigate cheaply.** Find the simplest qualified way to give training and the live stage:
   - a bounded-wait job-list enumeration (reuse `tools/splendorust_cycle2_recovery_20261128/job_snapshot.py`);
   - a database wait that survives a stall of a minute or more (busy timeout set before the first statement, roughly 300 s).

   Check the 10-second custody timeouts on the abort path too. Neither change may alter any game or score.
2. **Say how it would reach production**, given that the running coordinator is frozen and will launch training and live itself. Most likely this means a planned replacement coordinator once collection finishes. Include whether a collection stop before then would be a good moment to add the same fixes to the collection workers as well.
3. **Propose it to the user in plain language**, with the cost and timing, **before implementing anything**. Use separate versioned files only.

Do not review your own work, publish any `independent_review`, or launch anything. The Claude Code advisor will do the independent review, and the user launches.

## 3. Monitoring (read-only)

- Accepted batches: `ls PREP/collection/scientific_recovery_20261129_01/accepted_cells | wc -l`. Add 157 to that count for the earlier batches, then multiply by 16 to get games.
- The c157 comparison result appears as `c157_rerun_comparison.json` in that folder.
- Failures appear as `driver_result.json` / `observed_driver_exit.json` with status `failed`.

## 4. Message to paste into the same Codex chat

```
Update: collection is running again, but not as my first message said. It stopped on 28 Nov at 18:54 at batch c157 (disk stall), and on 29 Nov the Claude Code advisor built and launched a c157 rerun recovery plus a replacement coordinator. Do not launch, restart or duplicate anything, and do not edit frozen files. If you already started on D2 or wrote anything, tell me what in two lines.

Read docs/engineering/agent_resume_handoff_20261129.md (short) and do section 2: find the simplest safe way to give the training and live stages the two fixes (job-list wait, and a much longer database wait), and how it would reach production given the frozen running coordinator. Come back to me with a plain-language proposal, cost and timing before implementing anything. Same token rules: no helper agents, no printing files over ~20 KB, never read AGENT_CURRENT.md or AGENT_HANDOFF.md in full.
```
