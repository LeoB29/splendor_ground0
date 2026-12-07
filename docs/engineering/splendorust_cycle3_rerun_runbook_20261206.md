# Cycle-3 one-cell rerun: per-incident runbook (6 December 2026; package reviewed before the scientific freeze)

Package: `tools/splendorust_cycle3_rerun_20261206/` (design note section 8). This draft uses the main runbook's
conventions (`$py`, `$P3`, `$S`, the tool shell versus the user's Terminal tab, the **[CLOCK]** and **[BOOT]** markers)
and adds `$R`:

```powershell
$py = 'C:\Users\leoba\anaconda3\python.exe'
$P3 = 'outputs/splendorust_cycle3_preparation_20261206_01'
$S  = 'tools.splendorust_cycle3_20261206'
$R  = 'tools.splendorust_cycle3_rerun_20261206'
```

Nothing here has been run on the real tree. The route is tested end to end on a temporary workspace in
`$R/tests/` (stand-in phase workers and driver exits; real SQLite copies, WAL and non-WAL).

`NN` is the rerun number that `diagnose` prints (01 for the first incident, then 02, ...). `KKK` is the failed cell.
`<failed root>` is the PREP3-relative root of the driver that stopped: `collection/scientific_driver01` for the first
stop, a resumed root such as `collection/scientific_driver02`, or `collection/scientific_rerun_NN` for a stop of an
earlier rerun driver (a chain).

## What it covers, and what it does not

- **Covered:** a fail-closed stop inside one schedule cell (its collect, tail, replay or audit phase), when:
  - the driver result is the frozen "Owned phase failed; preserve it and stop";
  - every recorded error is either a fixed propagation text at its own place or one of the declared outcomes, matched
    by exact text:
    - **c201:** an untracked Job member, plain or with cycle 3's explained details;
    - **c137:** the Job member list did not settle;
    - **c157:** "database is locked";
  - every earlier cell has an accepted record (across the chain of drivers);
  - every recorded owner is absent (process id plus creation time);
  - same boot as the cycle clock.
- **Not covered (stop; a human decision and a separately reviewed amendment, as in cycle 2):**
  - a reboot (every stage refuses);
  - a stop at driver start-up or in the final collection acceptance;
  - any other error text anywhere in the failed attempt (a service failure record included);
  - a second stop in a cell that was already rerun once;
  - a comparison mismatch.

## R0. First response (no command that writes)

- Do not relaunch, retry, move or delete anything. The failed driver root and the failed cell folder
  `outputs/splendorust_cycle3_collection_20261206_01/cells/cKKK/` stay exactly as they are, for good.
- Look (tool shell, read-only):

  ```powershell
  & $py -B -m "$R.cli" status --root <failed root>
  ```

  - Expect: `driver_exit` failed with exit code 1, `observer_alive` false, the last phase `cKKK_<collect|tail|replay|audit>`
    failed.
- Note the time **[CLOCK]**. The rerun keeps the ORIGINAL 216 h stage clock of `scientific_driver01` (no new allowance).
  Remaining time = first `phase_clock.json` `unix_start` + 777,600 s minus now. The remaining cells need about
  18.6 min each (cycle 2's rate), plus the final acceptance. If it cannot fit, stop and decide.

## R1. Diagnose (tool shell, read-only except the new record; minutes) [BOOT]

```powershell
& $py -B -m "$R.cli" diagnose --failed-root <failed root>
```

- **Writes:** `$P3/collection/rerun_NN/failed_cell.json` (exclusively).
- **Reads the database from a copy:** `coordinator.sqlite` (and `coordinator.sqlite-wal` when non-empty) are copied
  byte for byte into a private temporary folder (`%TEMP%\cycle3_rerun_db_*`, or `--copy-parent <folder>`), hashed,
  read, re-hashed and deleted. The original files are never opened by SQLite.
- **Prints:** `rerun` (NN), `cell_id`, `phase`, `known_causes`, `committed_plies`, `all_games_finished`, `uncommitted`,
  `identities`, `database_read` (`mode=ro&immutable=1`, or `mode=ro` when a WAL was present).
- **Duration:** every earlier accepted cell's audit is re-validated through `owner.verified_phase` (about 1-2 s each,
  so up to about 9 min for a late stop).
- **Refusal = stop.** Every refusal message names the check. Nothing is written when it refuses.

## R2. Prepare the incident contract (tool shell, about a minute)

```powershell
& $py -B -m "$R.cli" prepare --failed-cell "$P3/collection/rerun_NN/failed_cell.json"
```

- **Writes** under `$P3/collection/rerun_NN/`:
  - `rerun_contract.json`. It binds:
    - the original scientific freeze, the first driver's request, phase clock and release;
    - every driver of the chain (request, observed exit, observer result, driver result);
    - the accepted records c000 to c(K-1);
    - the diagnosis;
    - the amended destination `outputs/splendorust_cycle3_collection_20261206_01/amended_rerun_NN/cKKK`;
    - the new driver root `$P3/collection/scientific_rerun_NN`;
    - the remaining cells, the comparison fields;
    - `scientific_attempts` 1 and `mismatch` "stop";
  - `source_bridge.json` (the rerun bridge's `verify`, including the frozen cycle-3 bridge);
  - `stage_contract.json`: the original scientific stage minus its review, with no execution modes of its own, plus
    the rerun package's source closure and the four rerun bindings;
  - `prepared.json`: a summary for the reviewer and the review's required fields.

## R3. Compact independent review of the incident (reviewer)

- **Writes:** `$P3/reviews/collection_rerun_NN_contract.json` (this exact path).
- **Required fields** (R2 prints them):
  - `schema` = `cycle2_independent_stage_contract_review_v1`;
  - `status` = "passed", `approved` = true, `blocking_findings` = [];
  - `stage_contract` and `stage_contract_sha256`;
  - `rerun_contract` and `failed_cell` (the descriptors R2 printed);
  - `rerun_launch_approved` = true.
- **What it judges:** the incident, not the code (the package was reviewed before the scientific freeze):
  - the cause and the error records;
  - every owner absent;
  - the committed plies and the uncommitted frontier;
  - the prefix across the chain;
  - the destination, the remaining time on the original clock.

## R4. Freeze the rerun stage (tool shell, about a minute)

```powershell
& $py -B -m "$R.cli" freeze --contract "$P3/collection/rerun_NN/stage_contract.json" --review "$P3/reviews/collection_rerun_NN_contract.json"
```

- **Writes:** `$P3/collection/rerun_NN/rerun_freeze.json` = stage contract + `independent_review`.
- **What it checks:**
  - the review binds this exact stage, contract and diagnosis;
  - the stage is recomputed exactly;
  - the incident is revalidated (failed cell folder byte for byte, owners absent, same boot);
  - the destination and driver root are still new.

## R5. User gates (no command)

- The user's go for the rerun launch.
- As before the 216 h run: Windows Update paused, sleep off, no reboot, heavy applications closed, disk floor.

## R6. Rerun driver request (Terminal, immediately before R7) [CLOCK][BOOT]

```powershell
& $py -B -m "$S.collection_stage" preflight      # "can_launch": true and "cycle_clock": "valid_same_boot"
& $py -B -m "$R.cli" driver --stage "$P3/collection/rerun_NN/rerun_freeze.json"
```

- **Writes:** `$P3/collection/scientific_rerun_NN/phase_clock.json` (a copy of the first driver's clock with
  `inherited_clock`: the original deadline, no new allowance) and `driver_request.json`.
- **Prints:** `launch`, the exact command for R7 (absolute request path and its sha256).

## R7. Launch the rerun driver (Terminal only) [BOOT]

Run the printed command, which has this form:

```powershell
& $py -B -m tools.splendorust_cycle3_rerun_20261206.launch launch --request "<absolute path>\scientific_rerun_NN\driver_request.json" --sha256 <sha256>
```

- It checks the corrected-rules sources, then refuses before writing anything if the shell is in a Windows Job
  without breakaway.
- **What happens:**
  1. The driver validates the whole incident again, including every prefix audit (minutes).
  2. It collects the whole cell cKKK again into `amended_rerun_NN/cKKK`, with the same schedule entry, teacher and
     scientific stage.
  3. It compares every ply the failed attempt committed on the declared fields, plus each finished game's header.
     It writes `scientific_rerun_NN/cKKK_rerun_comparison.json` (`passed_exact_reproduction`, or
     `passed_exact_committed_prefix` when some games had not finished). A mismatch stops the driver.
  4. Replay and audit of cKKK, then c(K+1) to c271 as in the frozen driver, then the collection acceptance over all
     272 audits.

## R8. Monitoring, pause and resume

- **Status** (tool shell, read-only):

  ```powershell
  & $py -B -m "$R.cli" status --root collection/scientific_rerun_NN
  ```

  - Expect `comparisons: ["cKKK_rerun_comparison.json"]` after cKKK's collect, and no c(K+1) phase before it.
- **Pause** (as runbook 20a):

  ```powershell
  & $py -B -m "$R.cli" pause --root collection/scientific_rerun_NN --reason "<why>"
  ```

- **Resume** (Terminal, immediately before its launch) [CLOCK][BOOT]:

  ```powershell
  & $py -B -m "$R.cli" driver --stage "$P3/collection/rerun_NN/rerun_freeze.json" --root collection/scientific_rerun_NN_resume01 --resume-from "$P3/collection/scientific_rerun_NN/observed_driver_exit.json"
  ```

  then the printed launch command. The resumed root must sit beside the rerun root and start with
  `scientific_rerun_NN_resume` (use `_resume01`, `_resume02`, ...). It keeps the same clock and release and inherits
  the comparison.
- **A reboot cannot be resumed.**

## R9. If the rerun driver stops

- **In cKKK itself, or on a comparison mismatch:** not covered. Stop, preserve everything, human decision.
- **In a later cell with a declared cause:** a chained rerun. Repeat from R0 with
  `--failed-root collection/scientific_rerun_NN` (or its last resumed root). The next rerun is NN+1. Its contract
  binds the whole chain, and its acceptance requires every comparison of the chain.

## R10. Accept (tool shell, minutes; then the independent closeout)

```powershell
& $py -B -m "$R.cli" accept --exit "$P3/collection/<last rerun driver root>/observed_driver_exit.json"
```

- **Writes:** `collection_check.json` in that driver root (schema `cycle3_collection_rerun_self_check_v1`).
- **What it checks:**
  - a clean exit (native closure and absence, copied launcher);
  - the acceptance phase re-validated;
  - the acceptance ran under the original scientific stage over 272 audits, starting with the accepted prefix;
  - `accepted_cycle2_collection` with 4,096 + 256 games, 0 updates, engineering excluded and raw integrity passed;
  - every rerun of the chain has its exact comparison record.
- **Then:**
  - the independent closeout `$P3/reviews/collection_rerun_NN_closeout.json` (NN = the last rerun);
  - the training stage. It must accept this driver's acceptance (design 8.7; not built yet).
- **Not changed:** the failed drivers and the failed cell folders stay failed and preserved. They are not part of the
  corpus.
