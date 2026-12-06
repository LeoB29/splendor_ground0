# Cheaper checks: same guarantees, less waiting

5 December 2026. **This is a brief only.** It authorizes no code freeze, no measurement
run, no game and no change to any frozen package, player, setting, data or evidence.
It is the "check overhead" follow-up named in the "Not in scope" section of
`docs/engineering/splendorust_batched_evaluation_brief_20261202.md`.

Everything below comes from saved evidence: file timestamps of phase and lane records,
saved results and reading the frozen code. No phase, game or check was re-run. Two tiny
read-only timing probes (stat cost, and one compaction step on 30 saved records) were
made while reading the code. Nothing was written to any evidence folder, and no
coordinator.sqlite was opened.

**Update, same day: Step 0 part 1 has been run** (read-only unit probes on saved R2
records, approved by the user). Its results are in the next section, "Step 0 results".
They explain the gap that §2.7 left open, and they change the order of work in §4–§7.
Part 2 (profiling a whole phase in place) was not run and is not needed for the main
question.

**Update, 6 December 2026: A0 has been qualified** (read-only, on all five R2 main
blocks and the operational cell). Same verdicts and proofs as R2; every tampering case
refused. Measured per block: audit 5.29 h down to 1.15 h (alone) or about 2 h (four at
once), block check 0.96 h down to 0.26-0.44 h. A block would take about 8.3 h, or about
10.4 h in the safe case, against 14.5 h. Details: section "A0 qualification results".

## In short

- **Where the time goes.** In the cycle-2 live test (R2) a 400-game block took 14.5 h on
  average (12.5–16.2 h).
  - Games were being played for only 4.9 h of it (34%).
  - The other 9.6 h went to checks and the waits between them.
- **Why.** Most check time is the same work done several times, on one CPU core:
  - every move is fully re-verified three times: twice in the audit, once more in the block check;
  - each block's ~120,000 files are re-hashed six times by the driver;
  - the 805 MB of frozen program files are re-hashed dozens of times per block;
  - every file access re-checks every parent folder;
  - every check phase is pinned to one logical CPU (CPU 8), while the other 19 sit idle.
- **The biggest single cause is one read call (found by Step 0).** The live checks read
  every saved file with `stream.read(256*MiB+1)`. On this Windows machine a read call costs
  time in proportion to the size *asked for*, not the size of the file: about 46 ms of
  kernel CPU time per call, even for a 6.5 KB move file. Asking only for what the file holds
  takes 0.03–0.1 ms. This one pattern explains the "3–10 times" gap the code reading could
  not, and probably about 5 h of each 14.5 h block.
- **Recommendation.** One new versioned check package that keeps the same checks and the
  same records:
  - **first, read files without the oversized read request (new option A0)**. Same bytes, same
    256 MiB cap, same hashes; the results were identical in every probe;
  - spread the remaining checks over the idle performance cores;
  - read each file once, and reuse inside one pass what that pass has already proved;
  - let lanes take the next unplayed game.
- **Estimated effect, to be confirmed by qualification on whole blocks:**
  - live block: 14.5 h down to about 9–10 h with A0 alone, about 6.5–7.5 h with A0 and A3;
  - full 3,600-game live test: 130 h down to about 60–70 h;
  - collection cell: not affected by A0 (its code reads differently); 18.5 min down to
    about 11–12 min if checks overlap the next cell's play.

## Step 0 results (read-only unit probes, 5 December 2026)

**What was run.**
- New package `tools/splendorust_check_probe_20261205/probe.py`, output root
  `outputs/splendorust_check_probe_20261205_01` (12 runs, about 29 min, no failures).
  Smoke runs: `..._smoke02` to `..._smoke04`; `..._smoke01` is an aborted first try (a
  guard bug in the probe, fixed).
- Each run is one windowless child process (`CREATE_NO_WINDOW`, like the phase workers),
  running the frozen R2 functions on saved R2 records, with `verify_runtime_sources()` at
  startup.
  - It calls `common.artifact`, `common.read_bound`, `verifier.verify_game`,
    `verifier.read_decision_source` and the `shared_records._records` compaction
    generator, with output going to memory.
  - Its samples were 4 games from main_01 (warm) plus 2 not-yet-touched games and one
    service life per run from other blocks (cold).
- An audit hook blocked any write under the repository outside the new output root,
  any coordinator.sqlite open and any sqlite access. No frozen file, evidence or setting
  was changed.
- **Six conditions**, in counterbalanced order, two rounds each:
  - CPU 8 (performance core, as in R2) with Windows power throttling left at default, turned off, and forced on (EcoQoS);
  - CPU 16 (efficiency core) at default and with throttling off;
  - unpinned with throttling off.
- **Probe extras:**
  - Python's `cProfile` ran once per CPU-8-default run, after the timed part.
  - An in-memory "what if" pass swapped `common.read` and `shared_records._read_bound`, inside the probe process only, for versions that differ only in how they ask for the bytes. It then re-ran the same work and compared the results.
- **Machine:** light background load (Firefox, about 22% total CPU); 31 GB free commit; 12–13 GB free memory.

**1. The probes reproduce the in-run costs.** The earlier "3–10 times cheaper" figures came
from simplified replicas that did not use the frozen read helper.

| Item (median of 2 runs) | In R2 (from timestamps) | Frozen code, CPU 8 | Frozen code, E-core 16 | Read fixed, CPU 8 | Read fixed, E-core 16 |
|---|---|---|---|---|---|
| Game-record step, per move | 60–70 ms (outer rebuild) | 51 ms | 62–65 ms | 4.8 ms | 9.0 ms |
| verify_game, per move | 131–176 ms (block check, upper bound) | 133–137 ms | 170–172 ms | 38 ms | 70 ms |
| Compaction, per service record | 246–377 ms (closing, upper bound, on E-cores) | 169–177 ms | 196–207 ms | 22–23 ms | 39–40 ms |
| Transport read and unpack (gzip), per move | – | 10 ms | 18 ms | 8 ms | 14.5 ms |

**2. Where the time goes inside those items.** Profile, CPU 8:

| Item | Inside the `read` call | Total |
|---|---|---|
| Game-record step, per move | 49.6 ms | 58 ms |
| verify_game, per move | 95.8 ms | 170 ms |
| Compaction, per record | 159 ms | 197 ms |

- The rest of verify_game is real validation work: replaying rules, checking reservations, clocks and hashes.
- Every slow read goes through `common.read` (`common.py:86`) or `shared_records._read_bound` (`shared_records.py:71,76`). Both ask for `256*MiB+1` bytes.

**3. The read cost follows the size asked for, not the file size.** Measured on five 6.5 KB
move files, 20 repeats:

| Size asked for | CPU 8 | E-core 16 |
|---|---|---|
| plain `read()` | 0.05 ms | – |
| 64 KiB | 0.03 ms | 0.09 ms |
| 1 MiB | 0.23 ms | 0.30 ms |
| 16 MiB | 2.7 ms | 2.9 ms |
| 64 MiB | 10.6 ms | 11.6 ms |
| 256 MiB + 1 | 45.6 ms (43 ms kernel time) | 56 ms |

- That is about 0.17 ms per MiB asked for, almost all of it kernel CPU time.
- Python's buffered reader passes the whole request to Windows, so each call hands the kernel a 256 MiB destination. The most likely explanation is that Windows prepares (zero-fills) that whole destination each time. That mechanism is not proven; the cost is measured.
- Gzip files pay less (2.7 ms against 0.7 ms on 113 KB transports), because the inner reads use normal sizes.
- Not NTFS compression: the R2 files are stored uncompressed.
- Not antivirus: scanning would follow opens and file content, not the size of the destination buffer.
- Consistent with the slower blocks 4–5 (each call needs 256 MiB of fresh memory), but that link was not tested.

**4. The fix keeps the results identical.** In all 12 runs, with the read changed only
(bounded chunked read, same 256 MiB cap, same hash of the same bytes), these matched
exactly:
- every game-record row;
- the verify_game result;
- the hashes and lengths of all four compaction outputs (wire, gzip wire, forensic, gzip forensic).

**5. CPU time against waiting time.** The work is CPU time, not waiting.
- CPU share was 0.85–0.97 for every main probe. The slow read is kernel CPU time.
- First touch ("cold") against repeat ("warm"): +9% for the game-record step, +2% for compaction, +50% for the gzip transport read. The cold files were probably still in the 13 GB Windows file cache, so true disk-cold reads were not tested.

**6. Machine settings (D).**
- **Power throttling:** default, off and forced EcoQoS were within ±5% of each other in every probe, which is noise. Opting check workers out of throttling would not help.
- **Core type matters.** Efficiency core 16 against performance core 8:
  - 1.2–1.3 times slower on the frozen code;
  - 1.6–1.9 times slower on Python work, and on everything once the read is fixed;
  - SHA-256 hashing is not slower on efficiency cores.

  The closing pass runs on the lane controllers (CPUs 12–15, efficiency cores). Parallel check workers should use performance cores.
- **Unpinned:** about the same as CPU 8 (0.92–0.99 times).

**7. Path checks (part of A1).**
- `os.stat` takes 6–7 µs on CPU 8 (15–16 µs on an efficiency core). `safe_path` makes 30 stat calls (0.34 ms).
- Per move, the game-record step makes 238 stat calls and 4 opens; verify_game makes 494 stat calls and 8 opens. Per compaction record: 550 stat calls and 4 opens.
- That is about 2–4 ms per move on CPU 8: under 2% today, about 10% once the read is fixed. Worth trimming, but secondary.

**8. What this means per R2 block (estimate).**

| Phase (h per block) | Now | With A0 only | Basis |
|---|---|---|---|
| Lane closing (compaction) | 1.18 | 0.25–0.35 | 207 → 39 ms per record on E-cores |
| Outer game-record rebuild | 0.40 | 0.05–0.10 | 51–65 → 5–9 ms per move |
| Audit | 5.29 | 1.7–2.8 | code count, see below |
| Block check | 0.96 | 0.25–0.30 | verify_game 137 → 38 ms per move |
| Driver hash passes and commits | 1.48 | 1.3–1.4 | 1 MiB chunks cost about 0.2 ms per small file |
| Play, including tail | 4.88 | about 4.8 | lanes rebuild a game record per move, about 2% of play |
| **Block total** | **14.5** | **about 9–10** | |

**How the audit figure was counted.** The audit took 856 ms per move in R2. Counting its
calls in `audit.py:61–148` and `service_audit.py:288–410` gives, per move:
- one `verify_move`;
- a `read_bound` of the move;
- a plain read of its dispatch file;
- a `read_bound` of the service link;
- two more reads of that link in the service audit, plus gzip source and input reads;
- one compaction-record rebuild;
- one more `verify_game` share.

At the measured costs these come to about 700 ms of the 856 ms, which fits. The fix removes
about 400–590 ms of that.
- This is an estimate from code counting multiplied by measured unit costs, not a measurement of the audit.
- Qualification of the new package on saved blocks will give the real figure.

**Answer to the Step 0 question (which of A1, A3 and D matter most).**
1. **A new item, A0 (fix the read request), dominates.** It is about 5 h of the 9.6 h of checks per block. It is a narrow change with identical results.
2. **A3 (parallel checks on idle performance cores) comes next.** What is left after A0 is single-core CPU work, mainly the audit (about 2–3 h) and the driver's hash passes (about 1.4 h).
3. **A1 (read once, fewer path checks) is useful but smaller:** roughly 0.3–0.6 h per block after A0.
4. **D:** throttling does not matter. Core type does (use performance cores). Memory pressure probably mattered through this same read pattern and should matter less after A0. Antivirus is not the cause of this cost.

**Part 2 is not needed for this question.** The audit split above is an estimate. Running
the new package's equivalence qualification on saved blocks (§6) measures it directly,
without opening any coordinator.sqlite in place.

## A0 qualification results (read-only, 5–6 December 2026)

**Verdict: A0 passed.** On all five R2 main blocks and on the operational cell, the checks
gave the same verdicts and the same proofs with A0 as R2 recorded. Every tampering case was
still refused. The measured timings below replace the §8 estimates for the parts that were
measured. Approved by the user ("Yes, start A0"); read-only; no coordinator.sqlite opened; no
frozen file, setting or evidence changed; nothing committed.

**What was run.**
- New versioned package `tools/splendorust_checks_v2_20261205/`:
  - `reads.py`: the two A0 read helpers and their in-process binding. The frozen
    `common.py` and `shared_records.py` hashes are pinned; binding refuses on any mismatch.
  - `placement.py`: one performance core per worker.
  - `guard.py`: blocks any write under the repository outside the run's output root, and
    any coordinator.sqlite or sqlite access.
  - `faults.py`: the tampering cases. `qualify.py`: the runner. `tests/`: unit cases.
- **The A0 read.**
  - The first request is the open file's size plus one byte.
  - A 64 KiB read then confirms the end of the file, and 1 MiB pieces follow if the file grew.
  - It returns exactly the bytes `stream.read(256*MiB+1)` returns: same 256 MiB cap and
    refusal, same gzip detection, same strict JSON, same hash of the same bytes.
- **Every worker:** a windowless child process with `verify_runtime_sources()` at startup,
  pinned to one performance core, with the guard on.
- **Runs** (all under `outputs/`):
  - `splendorust_checks_v2_20261205_tests_01`: 50 unit counterexamples, and the frozen
    package's own tests run with and without A0;
  - `..._ops02`: operational cell, frozen reads then A0, 10 tampering cases, and a kill test
    (`..._ops01` is invalid, see "Limits"; `..._smoke01` is a smoke run);
  - `..._main01`: main_00 to main_03 with A0, four at once on CPUs 2, 4, 6 and 8;
  - `..._main02`: main_04 with A0, alone on CPU 8.
- **Each main run re-did, from saved R2 records:**
  - the closing proof of each of the block's 4 service lives;
  - the rebuild of all 400 game records;
  - the full audit (22,122–22,340 moves);
  - the block check (400 games).

  The old reader was not re-run on the main blocks; R2's own timings serve as "before".

**Equivalence.**

| Check | Result |
|---|---|
| Audit (5 main blocks; operational epoch 1) | Same as R2's saved result, except the one difference declared in advance: the audit's file list now also includes the block's `epoch_0000/capsule.json` (operational: `epoch_0001/capsule.json`), written after the original audit. All original entries identical and in the same order. |
| Block check (5 main blocks; operational) | Identical to R2's saved result. |
| Closing proofs (20 main lives, 111,250 records; 8 operational lives) | All pass. Both original compressed byte streams exact in every life. |
| Game records (2,000 main games; operational) | Every rebuilt record equals the saved `game.json`. |
| Operational cell, frozen reads against A0 | Same results from both. |
| Frozen package's own tests | Same outcomes with and without A0 (8 pass; 6 blocked by the guard in both runs). |

**Declared in advance** (recorded in each run's `plan.json`):
- the audit file-list difference above, allowed only for files created after the original
  audit;
- three live guards are skipped because they open coordinator.sqlite: the lane's coordinator
  handle, the audit's reuse guard, and the closed-snapshot read. The saved coordinator
  snapshot is used instead;
- results are compared in memory instead of being published;
- the run's time and parent checks are replaced by the harness's own;
- temporary audit spool files go to the run folder;
- operational cell only: only the last epoch is re-derived; the earlier one is authenticated
  through the saved previous audit.

**Tampering cases (operational cell, A0): all 10 refused**, each at a frozen check:

| Case | Refusal |
|---|---|
| Byte flipped on disk in a move file | "Exact unchanged bound artifact" |
| Two moves swapped | "Exact unchanged bound artifact" |
| Byte flipped in a transport, a service link or an input | "Changed retained shared-record input" |
| Byte flipped in a game record (block check) | "Missing artifact or parent directory" |
| Byte flipped after hashing, before parsing: move file | JSON error |
| Byte flipped after hashing, before parsing: service link | "Changed retained shared-record input" |
| Move file missing | file not found |
| Extra file in the move folder | "Move directory contains only immutable files" |

- **Kill test:** the worker was killed mid-audit. No result was written, and the run was
  marked failed.
- **Unit counterexamples (all passed):**
  - a file of exactly the cap reads, and one byte over is refused (plain and gzip);
  - a file changed after it was opened is refused;
  - a folder replaced by a link is refused;
  - wrong size hints never change the bytes.

**Measured timings.**

Hours per block. R2 is the in-run mean from §1.1, with its range in brackets. "Alone" is
main_04 on CPU 8 with nothing else running. "Four at once" is the range for main_00 to
main_03.

| Step | R2 (old reader) | A0 alone | A0, four at once |
|---|---|---|---|
| Audit | 5.29 (4.70–5.91) | 1.15 | 1.91–1.98 |
| Block check | 0.96 (0.82–1.10) | 0.26 | 0.42–0.44 |
| Game-record rebuild, 400 games | 0.40 | 0.07 | 0.07 |
| One service-log rebuild, one life | about 0.42 (25 min, efficiency core) | 0.06–0.08 | 0.06 |

- **Audit per move:** 185 ms on main_04 alone, against 911 ms for the same block in R2.
- **Operational cell, both readers on CPU 0:**
  - audit 438 s → 84 s;
  - block check 452 s → 83 s;
  - closing 116 s → 15 s;
  - games 31 s → 5 s.
- **Memory:** peak 0.63 GB per main worker. On the operational cell: 0.08 GB with A0, 0.35 GB
  with frozen reads.
- **Running four at once cost about 70% more time per block:**
  - CPU time rose (audit about 4,400 s against 3,520 s alone);
  - the workers also waited on each other (audit wall time 7,050 s against about 4,400 s of CPU).

  Parallel checks (A3) will therefore gain less than the core count suggests.
- **About 25% of A0's audit CPU time (alone) is still kernel time.** Code reading points to
  path checks and hashing in 1 MiB pieces. A 64 KiB variant ("A0b") was not tried.

**What this means per block (for re-sizing the cycle-3 live time cap).**

| Phase (h per block) | R2 | A0, checks alone on a performance core | A0, safe case | Basis |
|---|---|---|---|---|
| Play, including tail | 4.88 | 4.88 | 4.88 | not affected by A0 |
| Lane closing | 1.18 | 0.15–0.25 | 1.18 | Measured rebuild 3.5 min on a performance core. Lanes close in parallel on efficiency cores (1.6–1.9 times slower), two rebuilds each. Applies only if A0 is also bound inside the lanes; the safe case assumes it is not. |
| Game-record rebuild | 0.40 | 0.07 | 0.12 | measured; safe case on an efficiency core |
| Audit | 5.29 | 1.15 | 1.98 | measured: alone / four at once |
| Block check | 0.96 | 0.26 | 0.44 | measured: alone / four at once |
| Replay | 0.26 | 0.26 | 0.26 | not measured |
| Driver passes and commits | 1.48 | 1.48 | 1.48 | not measured (driver run skipped by the user's decision, 6 December) |
| Look and startup | 0.03 | 0.03 | 0.03 | |
| **Block total** | **14.47** | **about 8.3** | **about 10.4** | |

- R2's blocks varied from 12.5 h to 16.2 h (about 13% either side of the mean). A cap sized from
  these figures needs a similar margin.
- The driver passes mostly hash through their own routine, not the two A0 helpers. They are
  kept at R2's figure here. This errs on the long side, which is the safe direction for a
  cap.

**Limits and gaps.**
- **Not measured:**
  - the driver passes (1.48 h) and the replay (0.26 h);
  - final acceptance (2.7 h, once per test).
- **Timed alone on one block only** (main_04).
- **Lane closing:** whether A0 is bound inside the live lanes is a decision for cycle 3's
  stage contract.
- **For real use, cycle 3 needs a new versioned stage contract.**
  - It names where the A0 helpers are bound (check phases; lane closing; final acceptance)
    and which performance cores are used.
  - It needs its own approval.
  - Today's frozen in-run checks already used CPU 8, a performance core.
- **Not re-run:** 6 of the frozen package's own tests. They create throwaway
  coordinator.sqlite files, which the guard blocks. They were blocked identically with and
  without A0.
- **The operational cell's epoch-0 audit cannot be re-derived** on today's grown folder tree,
  with either reader. In `..._ops01` both refused at the same frozen check, so ops01 is
  invalid as qualification. Only the last epoch is re-derived from ops02 onwards (declared).
- **Skipped live guards:** they need coordinator.sqlite. They are unchanged frozen code that
  A0 does not touch.
- **Disk-cold reads** (files not in the Windows cache) were not tested separately. One
  main_04 life took 288 s against about 210 s for the others, probably a cold read.

**Cycle-4 candidates** (per the user's decision of 5 December): A1, A2, A3, B (only with
the user's explicit yes), C1–C4 and E. A0b (hashing in 64 KiB pieces) is a possible small
addition.

## 1. Where the time goes (measured)

### 1.1 Live test R2, per 400-game block (hours)

Sources:
- phase files under `PREP/live_recovery_20261201/scientific_driver02/work/phases/`;
- lane files under `PREP/live_recovery_20261201/live_r02/cells/main_0k/epoch_0000/lane_*/`;
- the 2,000 `game.json` files.

`PREP` = `outputs/splendorust_cycle2_preparation_20261125_01`. Script and notes are in
section 9.

| Step | What it is | B1 | B2 | B3 | B4 | B5 | Mean |
|---|---|---|---|---|---|---|---|
| Play, all 4 lanes busy | games | 4.87 | 4.11 | 4.33 | 4.62 | 4.37 | 4.46 |
| Play tail | some lanes done, waiting for the slowest | 0.81 | 0.17 | 0.43 | 0.42 | 0.28 | 0.42 |
| Closing pass, lanes | service-log compaction (2.2) | 1.35 | 0.99 | 1.15 | 1.32 | 1.08 | 1.18 |
| Closing pass, games | rebuild of all 400 game records (2.4) | 0.41 | 0.37 | 0.42 | 0.44 | 0.38 | 0.40 |
| Driver before audit | re-hash cell, build scope | 0.21 | 0.19 | 0.36 | 0.31 | 0.27 | 0.27 |
| **Audit** | independent saved-only audit | 5.33 | 4.70 | 4.92 | 5.91 | 5.61 | **5.29** |
| Audit commit | fresh hash of whole scope | 0.11 | 0.10 | 0.11 | 0.33 | 0.31 | 0.19 |
| Driver before replay | reuse pass, seal | 0.17 | 0.16 | 0.17 | 0.40 | 0.40 | 0.26 |
| Replay | 4 games, 220 decisions re-run | 0.25 | 0.23 | 0.25 | 0.29 | 0.30 | 0.26 |
| Driver before block | re-hash cell, build scope | 0.16 | 0.16 | 0.32 | 0.25 | 0.41 | 0.26 |
| Block check | | 0.93 | 0.82 | 0.87 | 1.10 | 1.08 | 0.96 |
| Block commit | fresh hash of whole scope | 0.21 | 0.23 | 0.13 | 0.37 | 0.29 | 0.25 |
| Driver before look | reuse pass | 0.21 | 0.22 | 0.17 | 0.44 | 0.19 | 0.25 |
| Look and startup | | 0.02 | 0.02 | 0.03 | 0.04 | 0.03 | 0.03 |
| **Total** | | 15.03 | 12.47 | 13.65 | 16.22 | 14.99 | **14.47** |

- **Totals:** 72.4 h for 2,000 games, of which games were played for 24.4 h (34%).
- **Against the starting figures:**
  - play share 31–38% (stated 30–38%);
  - closing pass 1.36–1.76 h, mean 1.58 (stated about 1.75);
  - audit 4.7–5.9 h;
  - replay 0.23–0.30 h;
  - block check 0.8–1.1 h plus its 0.1–0.4 h commit;
  - driver waits 0.73–1.40 h per block, or 1.06–2.10 h with the two commits.
- **Final acceptance, once per test:**
  - 2.7 h on 4 Dec (16:11–18:54), single-threaded on CPU 8;
  - it re-verified 572,735 files (15.86 GB) but read about 48 GB;
  - the driver and observer then took 11 more minutes to close.

### 1.2 Cycle-2 collection, per 16-game cell (minutes)

Cells c000–c136, the first collection driver, before the c137 stop. Sources:
- `PREP/collection/scientific_driver02/phases/cNNN_{collect,replay,audit}/`;
- `outputs/splendorust_cycle2_collection_20261125_01/cells/cNNN/epoch_0000/lane_*/`.

| Step | Mean | Share |
|---|---|---|
| Startup | 0.23 | 1% |
| Play, all 4 lanes busy | 10.02 | 54% |
| Play tail | 1.44 | 8% |
| Lane closing and execution record | 0.11 | 1% |
| Replay | 2.49 | |
| Audit | 2.23 | |
| Audit commit | 0.60 | |
| Driver waits | 1.35 | |
| **Checks after play** | **6.67** | **36%** |
| **Cell** | **18.48** (median 17.87) | |

- **Share.** Checks take about 36% of a cell, plus 8% of tail.
  - This is more than the 26–30% measured on 5 November on the older EF8A-era collector.
- **Closing pass.** Collection lanes write their result within seconds of the last game. The live test's long lane closing does not show up in the collect phase.
- **Not traced.** The collection check code was not read for this brief. It shares many modules with the live test; confirm before building.

### 1.3 How the cores are used

Sources: the placement block of `PREP/live_recovery_20261201/prepared02/implementation_plan.json`,
and `allowed_modes` in its `scientific_freeze.json`.

- **Play:**
  - each lane's network service is pinned to one performance core: CPUs 0, 2, 4, 6, with twins 1, 3, 5, 7 kept free;
  - the lane controllers run on efficiency cores 12–15, inside a play allowance of 12–19.
- **Checks:** audit, replay, block check, look and final acceptance are all pinned to CPU 8 (performance core 8/9). That is one logical CPU of 20.
- **Idle cores.**
  - During play, CPUs 8–11 are idle.
  - During checks, 19 of 20 logical CPUs are idle.
- **Move-time headroom is large.** Over 109,230 R2 moves:
  - median 2.9 s;
  - 99.9% under 7 s;
  - slowest 34 s;
  - the limit is 120 s (cycle-3 draft).

## 2. What the checks do, and why they are slow (code reading)

Paths are relative to `tools/splendorust_cycle2_live_recovery_20261201/` unless stated
otherwise. Statements with file references are facts read from the code. Anything marked
"estimate" is arithmetic, not a measurement.

### 2.1 Every move is verified three times

1. **Audit, decision loop.** `verify_move` runs per decision (audit.py:104).
   - The loop then reads the same move and transport files again (audit.py:105–108).
2. **Audit, game pass.** The audit then calls `verify_game` for each of the 400 games (audit.py:146–148).
   - That runs `verify_move` on every move again (verifier.py:85).
3. **Block check.** The block check runs `verify_game` on all 400 games a third time (owner.py:92).

`verify_move` is heavy (verifier.py:49–74; teacher_variability `qualification.py:328–420`). It:
- decodes the ~113 KB transport record and unpacks the result;
- checks the ~513 network callbacks;
- rebuilds the state and the legal moves about six times;
- re-simulates the rules.

**Estimate:** the block check does one such pass over 22,340 moves in 49–66 min, so about
140–170 ms per move per pass in the run. That is about 1 h per pass, and three passes per
block.

### 2.2 Service logs are rebuilt and re-checked several times

**Closing pass, per lane** (`shared_records.compact`, shared_records.py:322–361):
- rebuilds the wire and forensic streams from about 5,540 request records: 743 MB plus 1.23 GB uncompressed per lane;
- then `verify()` rebuilds them a second time;
- hashes the two originals three times and checks the retained records twice;
- only then deletes the two duplicates.

Each rebuild took about 25 min, judging from the manifest's timestamp. The work is
single-threaded per lane, on an efficiency core.

**Audit, per lane** (service_audit.py):
- builds the same streams again into temporary spool files (92–117);
- loops over every request, re-reading and re-unpacking it (348–376);
- unpacks each request a third time for the forensic check (404–409);
- streams both spools back and re-checks the retained records twice (115, 149).

**Estimate:** each decision's result is unpacked about 8 times across play closing,
audit and block check.

### 2.3 The driver re-hashes the whole block six times

Per block, the driver makes these full-scope passes:
1. **Before the audit:** `closure.cell` hashes every file of the cell, about 112,000 files (closure.py:56–80, 232–242).
2. **After the audit, commit:** a fresh hash of the whole scope (cache.py:347–360; phased_verification `checkpoints.py:245–264`, `content.py:152–183`).
   - The scope is about 122,000 files and 4.5–4.7 GB, including earlier phase folders and 805 MB of checker files.
   - The commit writes a 36–38 MB `completion.json`, a full copy of the scope specification.
3. **Straight after the commit:** `cache.reuse` (driver.py:76) hashes it all again in a new epoch.
4. **Before the block check:** `closure.cell` again.
5. **After the block check, commit:** fresh hash again.
6. **After the block commit:** reuse pass again.

**Time.** Each pass took 6–19 min in blocks 1–3 and 11–26 min in blocks 4–5, about 1.5 h
per block in all.

**These passes are required.** The design requires them: every new reuse epoch freshly
hashes its complete input closure, and timestamps, sizes or old checksums never authorize
reuse (phased_verification README; content.py:1–7). They can be made cheaper. They cannot
be skipped without changing the guarantee.

### 2.4 Fixed costs repeated many times

- **The frozen stage is re-hashed on every check.**
  - `validate_stage` covers 1,548 sources (484 MB, including cargo.exe and three 57 MB checkpoints) and 1,278 runtime files (322 MB, including the 243 MB torch_cpu.dll).
  - It runs on every `validate_request` and `validate_exit` (execution.py:135–158): an estimated 45–50 times per block, mostly from warm cache.
- **Two reads per file.** `read_bound` hashes a file and then reads it again to parse it (common.py:121).
- **Parent-folder checks on every access.** Every resolve or verify checks each parent folder with stat/lstat (common.py:40–49; future_pause `receipts.py:75–96`). Estimates:
  - about 45 stat calls per resolve;
  - about 4,400 per decision in the audit;
  - about 480 per compaction record.

  On Windows, each such call can be expensive.
- **Repeated snapshot reads.** The 84 MB coordinator snapshot is read, and its event chain re-hashed, several times per phase (owner.py:30–38; audit.py:175–199).
- **A second game-record pass.**
  - After the drain, control.py:130–131 rebuilds all 400 game records. Each lane already did this as each game ended (lane.py:106).
  - This is the "closing pass, games" row, about 25 min. Writing the coordinator snapshot itself takes 3 s.

### 2.5 Why play has a tail

- Each lane plays a fixed quarter of the games: `config['specs'][lane::4]` (lane.py:94). The audit checks exactly this order (audit.py:79–97).
- The drain starts only when all four lanes have finished (control.py:114).
- Lanes that finish early wait 10–49 min per block (mean 25 min).

### 2.6 Final acceptance reads 48 GB to verify 15.9 GB

- **What it does** (acceptance.py:6–32; closure.py:298–311). `closure.final` rebuilds a fresh inventory for every cell:
  - it hashes each file;
  - it reads the 84 MB snapshot about five times;
  - it re-walks the phase chain, so early blocks' phase folders are hashed up to seven times;
  - it adds 13 more `validate_stage` calls;
  - then it runs the mandatory fresh `verify_closure` over all 15.9 GB.
- **The read total.** A rough tally comes to about 48 GB, which matches the I/O reading on 4 Dec. That is an estimate from code, not a measurement.
- **Closing.** Afterwards the driver and the observer each re-validate all 37 phase exits (driver.py:139–141; launcher.py:142).
- **A weaker spot.** The final comparison uses file descriptions computed minutes earlier in the same run. It is not compared against the descriptions committed after each block. Option E would make it stronger.

### 2.7 What the code does not explain

**Since explained by Step 0** (see "Step 0 results"). The "predicted" figures below
match what the probes measured with the read request fixed (22–23 ms per compaction
record, 5–9 ms per game-record step). The observed figures match the frozen read
helper's `read(256*MiB+1)` cost. The text below is kept as written before the probes.

**Observed costs are 3–10 times what the code predicts.**

| Item | Predicted | Observed |
|---|---|---|
| Compaction record | about 24 ms, from a warm read-only probe | about 280 ms |
| Full-scope driver pass | 6–9 min | 6–19 min (blocks 1–3), 11–26 min (blocks 4–5) |
| Outer game-record rebuild | about 7 ms per move | about 70 ms per move |

**The growth in blocks 4–5 is mostly the environment.**
- The code predicts at most 5–20% growth on the block side and none on the audit side.
- Yet the audit commit's scope stayed the same size, and it took three times longer (6.5 to 19.5 min).
- Those blocks had the tightest memory: free commit 6.8 GB, with Firefox at 11.5 GB.

**Possible causes (none measured):**
- the file cache being pushed out by memory pressure;
- Windows power throttling of background processes without a window. Check workers start with `CREATE_NO_WINDOW` (execution.py:366–367);
- efficiency-core pinning, for the closing pass;
- antivirus scanning on each open of many small files;
- the cost of Python stat calls on Windows, which may open a file handle each time.

## 3. Rules for any change

1. **Every check stays.** That means every check in the cycle plan's `retained_full_checks`:
   - corrected_rules, targets, model_import, exact_replays;
   - wire_and_forensic, clocks, statistics, raw_integrity;
   - native_ownership, actual_exits, complete_cleanup.
2. **Every record stays.** This covers:
   - phase requests, results, exits, candidates, commits, completions, scopes and reuse records;
   - component results, game records and manifests;
   - the final acceptance.
3. **Fresh content hashes stay where the design requires them:**
   - each new epoch hashes its full input closure;
   - metadata never authorizes reuse;
   - the final complete byte-integrity pass stays mandatory.
4. **Failures.** Fail closed, preserve every failure, no retries.
5. **New code only.**
   - Work goes in a new versioned package and new output roots.
   - Frozen packages, R2 evidence and bound documents stay untouched.
   - Corrected rules apply. `verify_runtime_sources()` runs at startup in every new worker, including each parallel check worker.
6. **The player does not change:** same network, numerics, 512 simulations, three worlds, cpuct and 120 s move allowance.

## 4. Options

The options fall into five groups:
- **A:** same checks, same records, cheaper implementation (recommended).
- **C:** orchestration changes.
- **B:** dropping a repeated recomputation (needs an explicit yes; small gain once A lands).
- **D:** the machine environment.
- **E:** the final acceptance.

Savings are per R2-like block of 14.5 h unless stated. All savings are estimates.

### Step 0. Profile first (measurement only)

**Status.** Part 1 done on 5 December 2026; results are in "Step 0 results" near the top.
Part 2 was not run and is not needed.

**Goal.** Explain the 3–10 times gap between predicted and observed costs before building
anything.

**What it involves:**
1. **Unit probes on saved files, read-only.** Time `verify_move`, result unpacking, the parent-folder check, file hashing and one compaction-record rebuild on a few hundred saved R2 records. Count opens and stat calls. Two settings:
   - inside a windowless child process pinned to CPU 8, started the way the phase workers are;
   - in a plain foreground process.

   Repeat with power throttling turned off for the process, on a performance core and on an efficiency core, and with the machine quiet and loaded.
2. **Only if probes leave the gap unexplained:** profile one whole frozen phase function in place, with every write redirected to a new root.
   - The frozen code binds exact paths, so a copy elsewhere does not work as it stands.
   - Audit spool files currently go to `PREP/live_recovery_20261201/spools`.
   - This harness needs its own review, and the user's approval to read that block's coordinator.sqlite.

**Output.** Time per step, CPU time against waiting time, call counts, and which of A1, A3
and D matter most.

**Cost and conditions.** A few hours of machine time. Needs the user's go-ahead, and
nothing else running.

### A0. Read files without the oversized read request (added after Step 0)

**What.**
- In the new package's equivalents of `common.read` and `shared_records._read_bound`, stop asking for `256*MiB+1` bytes in one call.
- Instead, ask for at most the file's size plus one byte, or read in chunks of 64 KiB to 1 MiB, until end of file or the cap.
- Keep everything else as it is:
  - the same 256 MiB cap, and rejection above it;
  - gzip detection;
  - strict JSON decoding;
  - hashing exactly the bytes that are decoded.
- Optionally, use 64 KiB instead of 1 MiB chunks for small files in the content-epoch hashing (`content.py:102`) and the acceptance hashing (`acceptance.py:84`).

**Saving.** About 5 h per R2-like block: 14.5 h down to about 9–10 h. The phase-by-phase
estimate is in "Step 0 results", item 8.

**Risk.** Low. Only the way bytes are requested changes; the bytes, hashes, caps and
checks do not. Probe evidence: identical rows, verdicts and compaction output hashes in all
12 runs.

**Qualification.** As in §6, plus three counterexamples:
- a file of exactly the cap must still read;
- a file one byte over the cap must still fail;
- in `_read_bound`, a file changed after its descriptor was taken must still fail, because the bytes actually read are hashed.

### A1. Read each file once per pass

**What.**
- Hash and parse the same in-memory bytes. This removes the second read in `read_bound`, the triple hashing of compaction originals, the six reads of each link file and the repeated snapshot reads.
- Check each parent folder once at the start of a pass and once at its end, not on every access. The tree is closed: its writers have exited and are proven absent.
- Validate the frozen stage once per process, not on every call.

**Saving.** About 1–2 h per block, a wide range that Step 0 narrows. It also speeds up
collection checks and the final acceptance.

**Risk: low.**
- Reading once also closes today's window between hashing and parsing a file, so it is slightly stronger.
- Residual for the reviewer: a folder swapped for a link and back during a pass, with no writer alive, would go unseen between the two checks.

**Qualification.** Section 6, plus counterexamples: a file changed between hash and
parse; a folder replaced by a link.

### A2. Reuse proven results inside one audit process

**What.**
- In the audit's game pass, `verify_game` reuses the `verify_move` results the same process computed minutes earlier on hash-identical bytes. Game-level checks (order, outcome, score, no repeated response) still run.
- In the audit's service checks, unpack each request record once.
- The component result is unchanged.

**Saving.** About 1.0–1.5 h per block.

**Risk: low to medium.** The reuse key must include everything the result depends on:
- the move bytes' hash;
- the before-state hash;
- ply, spec, plan and profile.

**Qualification.** Section 6, plus a counterexample: a game record that names a different
move file than the lane order did.

### A3. Spread checks over idle cores

**What.** Order-preserving parallel versions:
- **Audit.** The four lanes are independent chains, and each decision's check needs only its own saved before-state. Run 6–8 worker processes once play has ended (cores 0–19 are free then) and merge results in the frozen order.
- **Block check:** `verify_game` per game in parallel.
- **Closing pass:** decode records in parallel inside each lane, with a single ordered stream writer. Use the lane's model core, idle after the service exits.
- **Outer game-record rebuild:** per game in parallel, inside play's existing 8-CPU allowance.
- **Driver passes:** hash files with a thread pool. File reads and hashing release Python's lock.
- **Final acceptance:** build cell inventories in parallel.

**Saving, together with A1–A2:**

| Step | Now | After A1–A3 |
|---|---|---|
| Audit | 5.3 h | about 0.5–1 h |
| Block check | 1.0 h | about 0.2–0.3 h |
| Closing pass | 1.6 h | about 0.3–0.6 h |
| Driver passes | 1.5 h | about 0.4–0.6 h |

**Risk: medium.**
- **Memory.** The audit peaked at 0.84 GB, so 8 workers need about 7 GB. The plan caps are 4 GiB per process and 12 GiB in total, and R2's free commit fell to 6.8 GB while Firefox was open.
- **Contention.** Antivirus and the file system may serialise many parallel opens.
- **Ordering bugs.**
- **Contract.** The frozen contract allows only CPU 8 for check modes, so a new stage contract must name the extra CPUs.

**Qualification.** Section 6, plus:
- identical results with 1, 2, 4 and 8 workers and shuffled scheduling;
- a worker killed mid-pass leaves no partial commit;
- memory caps hold.

### C1. Let lanes take the next unplayed game

**What.**
- Replace the fixed `specs[lane::4]` split with a shared queue in frozen order.
- Record which lane played each game.
- The audit checks that every scheduled game was played exactly once, by one lane, from its frozen initial state.

**Saving.**
- **Live:** about 0.3–0.4 h per block (the 0.42 h tail shrinks to a few minutes).
- **Collection:** about 1.2 min per cell (about 7%).

**Risk: low to medium.** Schedule and lease code is safety-critical. Statistics are not
affected: block membership and seeds are unchanged.

**Evidence that games do not depend on the lane.**
- Each block's four replayed games are the first two pairs: games 0–3, one per lane under the fixed split.
- All four were reproduced exactly on one model core, CPU 2 (replay.py:10–17, 72).

**Qualification.**
- Counterexamples: a game played twice, a game missing, a game claimed by two lanes.
- Exact replays.
- One short engineering run, on unreserved seeds as in smoke02.

### C2. Audit games during play

**What.** This is the cycle-3 draft's idea.
- Check each finished game on idle CPUs 8–11 while the block plays.
- After the drain, check the last games and bind every result to the sealed snapshot with a fresh hash pass.
- It keeps the barrier before the next block.

**Saving.**
- Before A: up to about 4.5 h per block.
- After A: only about 0.3–0.7 h more.

**Risk: medium.**
- Sharing cache, memory bandwidth and disk with play could slow moves, and timeouts count as losses.
- Files are checked before their writer has exited, so the binding pass must re-hash them.

**Qualification.**
- A bounded engineering run measuring move times with and without the concurrent audit.
- Fault injection.

**Recommendation.** Keep in reserve. Not needed for cycle 3 if A lands.

### C3. Collection: check cell k while cell k+1 plays

**What.**
- Collection has no sequential looks, so there is no statistical barrier between cells.
- Checks already run on CPU 8, and play on CPUs 0–7 and 12–19.
- **Replay must move.** Replay borrows a lane's model core: replay.py:72 uses `plan['cpus'][1]`, which is CPU 2. During overlap it must move to an idle core such as CPU 10. Exact replays already show outputs do not depend on which model core is used.

**Saving.**
- Up to the 6.7 min of checks per 18.5 min cell (36%).
- About 25–30 h over a 4,352-game collection: 84 h down to about 55 h, or about 50 h with C1.

**Risk: medium.**
- **Contention with play.**
- **Failure handling.** If cell k fails after cell k+1 has started, stop and keep cell k+1 as preserved, unaccepted evidence.

**Qualification.**
- Trace the collection check code first.
- A contention measurement on a bounded engineering run.
- Fault injection.

### C4. Live test: play block k+1 during block k's checks

- **What it would change.** The frozen setting `barrier_before_next_block: true` (plan `original_configuration`).
- **What it would need.** Removing it needs a new statistical qualification, as the cycle-3 draft says.
- **Gain.** After A, at most about 1.5–2.5 h per block.
- **Recommendation.** Not for cycle 3.

### B. Drop a repeated recomputation across phases (only with the user's explicit yes)

- **B1.** The block check binds the audit's committed move verification by fresh hash, the phased-verification reuse pattern, instead of a third `verify_game` pass.
- **B2.** Compaction makes one rebuild, compares it with the original digests, then hash-checks the committed manifest, instead of two full rebuilds.
- **B3.** Drop the outer 400-game rebuild (control.py:130–131). The lane's own record and the audit's `verify_game` remain.
- **B4.** Drop the reuse pass straight after each commit (driver.py:76). Its only use is the `reuse` field in `commits/*.json`, so this removes a record and conflicts with the rules above.

**Saving.** About 0.3–0.6 h per block once A is in place.

**Risk.** Each item removes a repeat that a reviewer may see as a deliberate independent
check.

**Recommendation.** Not worth it once A lands.

### D. Machine environment (no change to the checks)

- **D1. Keep the machine quiet during runs.**
  - Close large applications; Firefox was at 11–12 GB.
  - Keep at least about 15 GB of free commit.
  - Blocks 4–5's driver passes ran about 3 times slower than blocks 1–3 under memory pressure.
  - Saving: about 0.5–1 h on affected blocks, at no cost.
- **D2. Power throttling and core type.** Step 0 result:
  - throttling makes no difference (±5%, noise);
  - core type does. Efficiency cores are 1.2–1.3 times slower on today's code and 1.6–1.9 times slower once A0 lands.
  - So the new package should put the closing pass and any parallel check workers on performance cores. That is a placement decision in the new package, not a change to the frozen one.
- **D3. Antivirus.**
  - Excluding output folders from scanning is a security setting and the user's own decision; this brief does not recommend it.
  - Step 0 found that the main cost is not antivirus: it follows the size of the read request, not file opens or content.

### E. Final acceptance

**What.**
- Hash each file once in the final epoch. Sharing hashes inside one epoch is allowed (content.py:3–6).
- Hash in parallel.
- Compare the final fresh hashes against each block's committed scope descriptions as well. That is stronger than today's check.

**Saving.** 2.7 h down to about 0.7–1 h, once per live test, plus about 10 min at driver exit.

**Qualification.** As A, plus a counterexample: a file changed after its block's commit
must fail.

## 5. Expected effect (estimates, updated after Step 0; to be replaced by qualification numbers)

| | Now | With A0 only | With A0–A3, C1, D1 |
|---|---|---|---|
| Live block (400 games) | 14.5 h | about 9–10 h | about 7 h (6.5–7.5 h) |
| Live test, 2,000 games (R2) | 72 h | about 47 h | about 35 h (32–38 h) |
| Live test, 3,600 games (cycle-3 cap) | about 130 h | about 85 h | about 65 h (60–70 h) |
| Final acceptance | 2.7 h | not measured | about 1 h |
| Collection cell (16 games) | 18.5 min | unchanged | about 15–16 min with A only; about 11–12 min with C3 |
| Collection, 4,352 games | about 84 h | unchanged | about 50–60 h with C3 |

- **What sets the floor.** Game play: about 4.9 h per live block, or 4.5 h with C1.
- **Step 0 settled the environment question.** The gap was mostly the read request (A0), not the environment. Throttling does not matter. Core type does, so check workers belong on performance cores.
- **Why the range narrowed.** About 5 h of the per-block gain now rests on a measured unit cost and a one-line cause. The remaining 2–3 h depends on how well the audit and the driver's hash passes parallelise (A3).

## 6. Qualification common to every option

1. **New code.** A new versioned package, for example `tools/splendorust_checks_v2_<date>`. The frozen checkers stay unchanged as the reference.
2. **Equivalence on saved evidence, read-only.** Test on:
   - all five R2 main blocks;
   - the R2 operational cell, which exercises the pause, resume and replay-resume paths;
   - a sample of cycle-2 collection cells.

   Require the same pass or fail, and identical proof content: component results, scopes and completions. Fields allowed to differ (times, process ids, new-root paths) must be declared in advance.
3. **Counterexamples at every changed site must fail closed:**
   - one flipped byte in a move, transport, link, input or game file;
   - a missing or extra file;
   - two moves swapped;
   - a folder replaced by a link;
   - a file changed between hash and parse;
   - a worker killed mid-pass.

   All existing negative tests must still pass.
4. **Determinism.** The same output with 1, 2, 4 and 8 workers and shuffled scheduling, repeated.
5. **Resources.** Process and total memory caps honoured; peak memory reported.
6. **Contract.** A new stage contract naming the CPUs for each check mode, then independent review and freeze.
7. **Speed claims.** Only from whole, fully verified blocks including all checks, as in the batched-evaluation brief. Microbenchmarks do not count.
8. **First real use at low stakes.** For example the optional 800-game EF8A check in the cycle-3 draft, which the advisor suggested as a shakedown.

## 7. Suggested order (inside the user's time box for speed work)

1. **Step 0 profile.** Part 1 done (5 December 2026); part 2 not needed.
2. **A0 first, then A1–A3 and E**, in one new package, qualified for equivalence on saved evidence. No games needed.
   - A0 alone is the cheapest large gain: a small, mechanical change with identical results in the probes.
   - If time is short, A0 with performance-core placement can be qualified and used on its own.
3. **C1**, if time allows. It needs one short engineering run.
4. **C3 for collection**, after its check code has been traced.
5. **C2, C4 and B** only if later needed.

This work does not touch the player. It is independent of the batched-evaluation work
and can run alongside its preparation. Measurements on this machine must not overlap,
because one would distort the other's timings.

## 8. Not in scope

- **Cycle 2.** R2 is finished and accepted. Nothing here changes its evidence, package or record.
- **Network speed and the player.** See the batched-evaluation brief.
- **Security settings**, such as antivirus exclusions.
- **Hardware.**
- **Launching anything.**

## 9. Sources and method

- **Live timings:** a read-only script in the session scratchpad. It reads `os.stat` times of:
  - phase `request`, `release`, `result`, `commit` and `observed_exit` files;
  - lane `start`, `complete_ready`, `custody` and `result` files;
  - epoch `checkpoint`, `execution` and `capsule` files;
  - all 2,000 `game.json` files.

  Per-block segments sum exactly to each block's total.
- **Collection timings:** the same method over 137 cells.
- **Placement:** `PREP/live_recovery_20261201/prepared02/implementation_plan.json` (placement) and `scientific_freeze.json` (`allowed_modes`).
- **Frozen stage size:** `scientific_freeze.json` (`sources`, `runtime_inputs`).
- **Earlier figures:**
  - `AGENT_CURRENT.md`, 1–5 December R2 sections;
  - `docs/strategy/splendorust_speed_priorities_and_cycle3_comments_20261205.md`;
  - `docs/strategy/splendorust_third_learning_cycle_20261204.md`, for move-time statistics and the barrier note.
- **Code reading:** the R2 package and the modules it imports, notably:
  - `tools/splendorust_phased_verification_20261124` (README, `content.py`, `checkpoints.py`);
  - `tools/splendorust_teacher_variability_20261113/qualification.py`;
  - `tools/splendorust_future_pause_20261122/receipts.py`.

  Key claims were re-checked against the source: the triple `verify_move`, `validate_stage`, the fixed lane split, the outer game-record rebuild and compaction.
- **Step 0 part 1 (5 December 2026):**
  - probe package `tools/splendorust_check_probe_20261205/` (`probe.py`), output roots `outputs/splendorust_check_probe_20261205_01` (`plan.json`, `runs/*/result.json`, `summary.json`, `inrun_reference.json`) and `..._smoke01`–`..._smoke04`;
  - two read-only micro-scripts in the session scratchpad (`read_size_probe.py`, `read_size_scaling.py`), which read 5–12 saved move, game and transport files and print timings.

  The in-run references (`inrun_reference.json`) use the same file-timestamp method as above.
