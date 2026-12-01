# Cycle-2 live stage: clock-domain recovery plan — 1 December 2026

Author: Claude Code advisor (session 9b4ca6e0), at the user's request ("Yes, plan the fix").
This is a plan only. Nothing has been built, changed, approved or launched. The failed route and its evidence stay untouched.

## 1. What happened

- **Training passed** at 09:57 Paris. Both cycle-2 models were committed and evaluated offline.
- **Live stage, first attempt:**
  - 10:03:29: the live phase clock started.
  - 10:08–10:09: the endpoint checks passed.
  - 10:10–10:12: four lanes started operational games 0–3, loaded the three models and passed graph parity.
  - 10:12:23: lane 2 asked for the first move of `operational_0001_s0` and failed in `clock.admitted_start` with "Same qualified monotonic/performance hardware clock domain". The other lanes, the epoch, the live driver and the coordinator then stopped, as designed.
- **No move was searched or returned.** Every service reports `guarded_decisions: 0`. The only completed request in each lane was model warm-up (`request-00000001`, about 45 s). The single granted token (lane 2, `5a29d037…`) has `response: null`.
- **Where the evidence is (read only):**
  - `outputs/splendorust_cycle2_live_20261125_01/cells/operational/epoch_0000/`;
  - `PREP/live/downstream_c201_01/scientific_driver/`;
  - `PREP/downstream_c201_01/scientific_driver/driver_result.json`.

## 2. Root cause

The live code assumes `time.monotonic()` and `time.perf_counter()` are the same clock. This is true on Python 3.13 and later. It is never true on the route's interpreter, Anaconda Python 3.12.7 on Windows:

| Clock | Windows source on 3.12 | Resolution | Used for |
|---|---|---|---|
| `time.monotonic()` | `GetTickCount64()` | 15.6 ms | token dispatch and deadlines (`database.clock()`), lane observation times, replay tokens |
| `time.perf_counter()` | `QueryPerformanceCounter()` | 100 ns | move receipts (`PersistentWorker`), service timing, admitted start |

On this machine, after about 8 days of uptime, `monotonic − perf_counter` measured between −20 and −36 ms (median −28 ms). Both clocks count from boot, so their values look alike. They are still two different clocks.

The failing equality check is only the first symptom. The same assumption sits in other places:

- **Move-clock checks that mix the two clocks:**
  - `clock.py:37` (`start <= perf_counter_ns() < end`, where the window comes from a monotonic deadline);
  - `clock.py:58`;
  - `database.py:236–240`. This check requires `received_monotonic <= now['monotonic']`, but `received_monotonic` is a perf_counter receipt (`lane.py:64`). With a 28 ms offset it would fail at random whenever a receipt is checked within about 28 ms.
- **Audit, verifier and bridge comparisons:** `verifier.py:65`, `transport.py:218`, `service_audit.py:362`, `protocol_bridge.py:14`, `audit.py:112/128`.

**Why the pre-launch checks missed it:**

- `tests/test_clock.py`, inherited from `tools/splendorust_cycle2_live_20261125`, replaces `time.get_clock_info` with a fake same-clock value. Its refusal test even encodes the real 3.12 situation as an expected refusal.
- No qualification or fixture run ever made an admitted decision. No JSON under `PREP/live/` contains `admitted_start_perf_counter_ns`.
- So everything after admission has never run for real either: receipts, database receipt checks, audits, replays and acceptance in live mode.

The bug dates from the 25 November live package. It was copied into `_v2` and into `cycle2_live_downstream_20261129`. The advisor's storage scans did not cause it.

## 3. Fix design (recommended): one move-clock domain, perf_counter

- **All move bookkeeping uses `time.perf_counter()` / `perf_counter_ns()`.** That is token dispatch, token deadlines, the database meta deadlines, receipts, lane observations and replay tokens. On Python 3.10+ for Windows this clock is QueryPerformanceCounter: system-wide, monotonic and not adjustable. It is also the clock that Python 3.13 uses for `monotonic()`, so the original design intent is kept.
- **The cycle and phase cutoffs stay on `time.monotonic()`.** These are the release `monotonic_origin` and `*_monotonic_deadline`, used in `common.py:182–189`, `lane.py:115`, `transport.py:78`, `execution.py` and `launcher.py`. They are never compared with move clocks.
- **Keep the field names** (`dispatch_monotonic`, `deadline_monotonic`, …) to keep the change small and the bridges to frozen sources intact. Each token and database meta also gets an explicit `clock: "perf_counter"` field and `clock_implementation: "QueryPerformanceCounter()"`.
- **Replace the impossible equality check** with checks on the real interpreter:
  - `get_clock_info('perf_counter')` is monotonic and not adjustable;
  - its implementation equals the token's declared `clock_implementation`;
  - the token's declared clock is `perf_counter`.
- **Minimal edit set** (to be confirmed by the audit in §5):
  - `database.clock()`: `monotonic` → `perf_counter`, `monotonic_ns` → `perf_counter_ns`;
  - `lane.py:73` (`observed_monotonic`);
  - `replay.py:31`;
  - `clock.py:25` and `:32`.
  The comparisons listed in §2 then become same-domain without further edits.

**Rejected alternatives:**
- **Switch to Python 3.13.** This would change the qualified runtime, and native modules, torch and the Rust extension would need rebuilding.
- **Correct for the measured offset.** The offset is not fixed, and GetTickCount64 is only accurate to 15.6 ms.
- **Only delete the failing check.** The other comparisons in §2 would still mix the two clocks and could fail at random.

## 4. Recovery package and run (new versioned files only)

- **New package** `tools/splendorust_cycle2_live_recovery_20261201`: a copy of `cycle2_live_downstream_20261129` plus a recovery copy of `database.py`, with only the declared edits.
  - A bridge check, like `protocol_bridge`/`source_bridge`, proves that each changed file equals its frozen original plus exactly the declared replacements, and that every other file is byte-identical.
  - The four failed downstream packages and the inherited `_20261125` packages stay unchanged.
- **New folders:**
  - preparation: `PREP/live_recovery_20261201/` (as built; this plan first named it `PREP/live/recovery_20261201_01/`);
  - live output root: `outputs/splendorust_cycle2_live_recovery_20261201_01/`.
  - The failed root and its `coordinator.sqlite` are only ever read as evidence files; the database is never opened.
- **Same science:**
  - same committed models (`cycle2_r0`, `cycle2_r1`, reference `larger_r0`, with the same weight hashes);
  - same live pair schedule (`reservation01/live_pair_schedule.json`, d577c16d…) with no redraw;
  - same 512 simulations, 3 worlds, 120 s / 119 s allowances, 4 lanes and CPU placement;
  - same sequential design, looks, stopping rules and replay rule;
  - adoption still needs the user's decision.
- **Operational games 0–7** restart from ply 0 with the same seeds. The first attempt produced no move, so there is nothing observed to hide or reuse. A recovery admission record states this from the evidence in §1. Main games are untouched.
- **What the old coordinator would have done after live is reproduced:** final acceptance in live `acceptance` mode, then the outer checks in `queue.execute` after `delegate('live', …)`. This runs as a small recovery succession step.
- **A recovery authorization record** holds the user's approval, worded as in earlier recoveries (`recovery_authorization.json`).

## 5. Verification before any launch (the lesson of this failure)

1. **Clock-domain audit.** Find every clock read and every comparison of clock fields on the live path, across the full import closure, including the inherited `local_player_qualification_128/clock.py`, `splendorust_future_pause_20261122`, the phased-verification spool and the bridges. Classify each as a move clock or a cycle cutoff, and show that no comparison crosses the two. Keep a static test that enforces this.
2. **Unit tests without mocked clock info.** Each clock test also runs against the real `time.get_clock_info` of the route interpreter. Existing tests that fake a shared clock are kept only alongside a real-interpreter case.
3. **A real smoke run on this machine with the route interpreter.** It uses engineering setups only and never a reserved live pair. Real models, native search, the recovery database and admitted tokens make at least one complete game per lane (about 5–10 minutes). The run then goes through receipt checks, the database receipt, lane audit, replay, and an acceptance fixture. Pass: every admitted decision has an `admitted_start_perf_counter_ns` receipt and every check passes.
4. **Fixture success, failure and nonzero runs**, as before, plus the bridge proof from §4.
5. **An independent read-only reviewer** (fresh subagent, given code and files, not conclusions) approves each frozen stage.
6. **The user's go-ahead** for the launch.

## 6. Clocks and timeline

- **Fixed:** model cutoff 14 Dec 20:09 Paris (`model_unix_deadline` 1797275348), total cutoff 16 Dec 20:09. The recovery never extends either.
- **Live length:** up to 3,600 games at about 50 games/h on 4 lanes, so at most about 72 h plus replay overhead. It can stop early at a look (every 400 games, about 8 h).
- **Possible schedule:**
  - build 1–2 Dec;
  - tests, smoke run and review 2–3 Dec;
  - launch about 4 Dec;
  - live ends by about 7–8 Dec at worst;
  - final acceptance by about 10 Dec.
  - That leaves about 4 days of slack before the model cutoff.

## 7. Decisions for the user (recommendations first)

- **D1, live phase budget.** The original 7-day live budget started at 10:03 today, so it ends on 8 Dec at 10:03.
  - Recommended: give the recovery a fresh 7-day live allowance from its own launch, never past the model cutoff of 14 Dec 20:09. The phase budget is an engineering allowance, the failed attempt used 9 minutes of it, and the scientific cutoffs stay fixed.
  - Alternative: keep 8 Dec 10:03. It is feasible but leaves less than a day of slack.
- **D2, reboot policy.** The cycle clocks and tokens are bound to the current boot (`cycle_boot_identity.json`).
  - Recommended: no reboot until the live stage ends (about 8 Dec), with Windows Update paused. Binding a new boot would need extra, separately qualified mapping work.
  - Alternative: design the recovery to bind a fresh boot identity at its launch. This allows one planned reboot first, but adds about a day of work and review.
- **D3, who builds it.**
  - Recommended: the advisor builds it here, as with the c201 adaptation, with an independent reviewer.
  - Alternative: hand this plan to Codex.

## 9. Implementation status (1 December 2026, about 12:30 Paris)

The user approved building it here with the recommended choices ("Build the recovery here with the recommended choices?" → "Yes, build it here").

- **Package** `tools/splendorust_cycle2_live_recovery_20261201/`: 31 copied modules (21 byte-identical, 10 with declared edits) plus 6 new ones.
  - Copied and edited: `__init__`, `common`, `clock`, `lane`, `control`, `audit`, `replay`, `execution`, `launcher`, and `database` (from the downstream package).
  - New: `recovery_bridge`, `inventory`, `failed_attempt`, `prepare_recovery`, `smoke`, `acceptance_recovery`.
  - `recovery_bridge.verify()` proves the copies are the originals plus only the declared edits.
- **Tests:** `tests/test_recovery_clock.py`, 13 passed, on the real clocks with no faked clock information. One test shows the original move database refusing a real receipt checked right after a move (receipt about 28 ms ahead), which confirms the second, latent bug.
- **Failed-attempt record:** `PREP/live_recovery_20261201/failed_attempt.json` (2f9d2ca6…). It confirms no move was searched, returned or applied, and no game record exists.
- **Preparation attempt 01** (`prepared01/`):
  - implementation plan 458421d4…: only the source closure, execution authority, adapter bridge and a new `live_recovery` key differ from the predecessor;
  - contract digest 46623fdd…;
  - frozen stage `scientific_freeze.json` dffd7e1e…, with approval record `PREP/reviews/live_recovery_20261201_scientific_contract01.json` (a0da4354…).
- **Real trial** `smoke01/`:
  - four lanes on engineering seeds, never reserved pairs; four complete games, 210 admitted moves, 3–6 s per move;
  - clean service and native exits;
  - the reviewer's own runs of `service_audit.verify_services` and `verifier.verify_move` on all 210 moves passed.
- **Independent review:** a fresh read-only subagent gave "APPROVE WITH NON-BLOCKING NOTES" with no blocking findings. Its notes are recorded in the approval.
  - The main residual risk: the operational cell's pause/resume, audit, replay, block, look and acceptance paths have not run for real. By review they are clock-consistent; a non-clock bug would stop the run inside the excluded operational cell.
- **Not done yet:** the driver request and the launch.
  - The 168 h phase clock starts when the request is prepared, so it is prepared right before launch.
  - Launch needs the user's go-ahead, from the Terminal-panel tab c1.
- **Freeze discipline until the run ends:**
  - no edit to any `.py` in the recovery package or the four downstream packages;
  - no change to the bound evidence or the bound older documents;
  - no reboot, and Windows Update stays paused.

## 10. Recovery attempt R1 failed at its first cell write; attempt 02 prepared (1 Dec, 12:37–13:10)

- **R1 timeline:** after the user's "Yes, launch it", R1 was launched at 12:37 from tab c1.
  - The request (`scientific_driver/driver_request.json` 74ab601f…) was prepared at 12:36:55; launch receipt c2164ff2….
  - Both endpoint phases passed: actual_endpoints at 12:37 and its audit at 12:42.
  - At 12:44:15 the first operational play phase was refused at the very first cell write (`control.create_cell` writing `config.json`), with "CYCLE2: New evidence boundary".
- **Cause:** the frozen cycle publisher `tools/splendorust_cycle2_20261125/common.py publish()` admits only the cycle OUT, PREP and the three original stage roots. The recovery's live OUT (`outputs/splendorust_cycle2_live_recovery_20261201_01`) was outside them. The trial run never wrote into OUT, so it did not catch this.
- **Nothing ran:** no lane, token, move or game. The R1 output root holds only two empty folders. Everything exited cleanly and is recorded in `failed_recovery01.json` (4561bd0c…).
- **Fix** (one declared edit): `OUT = PREP/live_recovery_20261201/live_r02`, inside the allowed preparation tree. Attempt-numbered, because an existing cell root would be continued, not recreated.
  - Driver folders are now numbered (`scientific_driverNN`).
  - The acceptance step accepts a numbered driver.
  - A new test checks that every recovery output path is publishable.
- **Attempt 02:** `prepared02/` (plan d40a55b6…, contract 8f106d3d…), with the R1 record and its evidence bound. A new trial run `smoke02` is under way; the stage is not yet reviewed or frozen.

## 8. Not affected

- The training result and committed models.
- The collection.
- The 1 Dec cleanup of the collection4096 bulk data. The live stage never reads those folders (checked; see `AGENT_CURRENT.md`).
