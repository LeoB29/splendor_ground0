# Cycle-3 collection qualification stage: runbook (draft, 6 December 2026)

Draft for `docs/engineering/splendorust_cycle3_collection_runbook_20261206.md`. Nothing in it has been run on the
real tree. The route is tested end to end on a temporary workspace in
`tools/splendorust_cycle3_20261206/tests/test_collection_stage.py`. That test goes as far as the driver's own
admission and never launches anything.

## How cycle 2 did the same stage (25 November)

1. **Plan:** `prepare.py` wrote `OUT2/plan.json`, approved by an independent reviewer (`PREP2/reviews/proposal01.json`).
2. **Seeds:** the seed reservation wrote `PREP2/reservation01/` (binding sha `de615cf7…`; 6,160 targets; 2,630 files;
   264 s).
3. **Cycle clock:** written by `qualify_execution.original_clock()` at the first excluded ownership fixture
   (`PREP2/execution01`). The boot identity was written outside the packages.
   - These clocks never changed afterwards, through four qualification attempts, the collection, training and live.
4. **Stage preparation** (inline `stage_preparation_v3.prepare_collection`) wrote `PREP2/collection/prepared_root0N/`:
   - `inventory.json`;
   - `effective/implementation_plan.json` and the other collector records;
   - `qualification_contract.json` and `result.json`.
5. **Review:** an independent review of the exact contract was recorded in
   `reviews/collection_qualification_contract0N.json` (schema `cycle2_independent_stage_contract_review_v1`). It
   required this order:
   1. detached fixture;
   2. independent validation of its exit;
   3. `collection_qualification`;
   4. independent acceptance before the production freeze.
6. **Freeze:** `freeze_contract` wrote `collection/qualification_freeze0N.json`.
7. **Detached fixture** (`detached_v4_01`, 300 s allowance, about 22 s):
   - `launch_v4.prepare_driver`;
   - then `python -B -m tools.splendorust_cycle2_20261125.launch_v4 launch --request R --sha256 S`;
   - then an ad hoc `qualification.json`.
8. **Qualification run** (`collection/actual_qualificationNN`, 12 h stage clock):
   - the driver request, then the same launch;
   - a postlaunch review while it ran;
   - an independent closeout (`collection_actual_qualification04_closeout.json`).
   - Measured phases:
     - counterexamples: about 80 s;
     - engineering play: about 6 min, including the mid-move pause;
     - tail audit: 7 s;
     - replay prefix: 15 s;
     - replay continuation: 8.6 min;
     - final audit: 47 s.
   - In total, about 17 min of phases.
9. **Scientific contract:** `scientific_contract04` reused the qualified implementation plan and source lists, with
   `purpose=scientific`, operation `collection`, 216 h, and bindings to the qualification exit and closeout.

Cycle 3 follows the same route with:
- `plan.py`, `reservation.py`, `cycle_clock.py` and `stage_preparation.py`;
- the new glue `collection_stage.py`: fixed destinations, a stricter review check, a Windows Job pre-check before
  launch, and acceptance self-checks.

## Does the qualification stage need the cycle clock?

**Yes, as in cycle 2.**
- The copied `launch.prepare_driver` and `launch.request` call `execution.check_release`.
- The release consists of `cycle_clock.json` and `cycle_boot_identity.json`.
- `Boundary` checks the global and model deadlines continuously in the observer, the driver and every worker.

So the clock must exist before the first driver request: the detached fixture.
- Write it immediately before that request.
- From that moment:
  - **the 21-day overall and 19-day model ceilings run.** They cover qualification, collection, training, live and
    final acceptance (phase caps 12 h + 216 h + 48 h + 168 h + 48 h = 20.5 days);
  - **the cycle is tied to the current boot.** After any reboot, every cycle-3 stage refuses, by design, and nothing
    resets the clocks.

Markers used below: **[CLOCK]** starts a clock, **[BOOT]** depends on the current boot.

## Conventions

```powershell
cd C:\Users\leoba\Desktop\splendor_ground0
$env:PYTHONDONTWRITEBYTECODE = '1'
$py = 'C:\Users\leoba\anaconda3\python.exe'      # the pinned interpreter; a different python is refused
$P3 = 'outputs/splendorust_cycle3_preparation_20261206_01'
$S  = 'tools.splendorust_cycle3_20261206'
```

**Shells:**
- **Tool shell:** the coordinator's own shell.
  - It runs inside a Windows Job without breakaway; `preflight` reports `"can_launch": false` there.
  - It can run every step except the two launches.
- **Terminal:** the user's Terminal tab.
  - It must report `"can_launch": true` in `preflight` before any launch.
  - A launch refused by the operating system after the observer logs were opened burns that driver root.
  - The `collection_stage launch` wrapper refuses earlier, before writing anything.

Always use the full `$py`. `validate_stage` requires the worker interpreter to be the pinned one.

**Paths:**
- `--contract`, `--review`, `--stage`, `--request` and `--exit` take repository-relative paths, as earlier steps print
  them.
- `--folder`, `--destination` and `--root` are relative to PREP3.

## Steps

### 0. Gates (no command)

- The independent source review of both cycle-3 packages is done (design 5.6). Both packages are in their final bytes.
  - Any later edit of a top-level module of either package invalidates the contract. That is fail-closed:
    `require_candidate_sources` and source verification refuse it.
- The qualification-only results are recorded (design 7.6).
- The user's go for the cycle-3 collection plan is on record ("Yes, go", 6 December).
- **Before step 7**, the user has done all of the following, for the whole cycle:
  - paused Windows Update;
  - turned sleep off;
  - agreed not to reboot.
- Do not run the reservation scan alongside another timing-sensitive run. It reads about 1–3 GiB of JSON (memory note:
  no content scans during runs).

### 1. Verify (tool shell, about 2 min)

```powershell
& $py -B -m tools.splendorust_cycle3_20261206.bridge verify
& $py -B -m pytest -p no:cacheprovider tools/splendorust_cycle3_20261206/tests tools/splendorust_cycle3_collection_20261206/tests -q
& $py -B -m "$S.collection_stage" preflight
```

- **Writes:** nothing. pytest uses temporary folders: pass `--basetemp` under your scratch folder.
- **Check:**
  - `verify` passed with 44 sites;
  - 284 passed, 3 skipped (final bytes: root 173, collector 111 + 3 skipped; the qualification package adds 31,
    315 in all);
  - `preflight` shows `plan`, `binding` and `cycle_clock` all `null`, `bridge` "passed" and `free_gib` ≥ 131
    (144.6 on 6 December).

### 2. Plan (tool shell, about 1 s)

```powershell
& $py -B -m "$S.plan" show      # review this output (independent plan review, as cycle 2's proposal01)
& $py -B -m "$S.plan" write
```

- **Writes:** `$P3/cycle/plan.json`, exclusively and once.
- **Preconditions:** the approved bytes are at `$P3/approval/cycle3_plan_approved_c7ed5490.md` (sha256 c7ed5490…);
  `plan.py` refuses otherwise.
- **Check:**
  - `preflight` shows the plan descriptor;
  - `approval.approved_text_verified_at_build` is true;
  - `assessment.bootstrap_seed` is 202612063.
- From now on, the four `source_inputs` must stay byte-identical:
  - the rules note;
  - the guard;
  - `sequential.py`;
  - the approved bytes.

  The strategy and design notes may change; they are bound in the plan as dated records only.

### 3. Seed reservation (tool shell, background, 5–20 min, bound 1 h)

```powershell
& $py -B -m "$S.reservation" reserve
```

- **Writes** to `$P3/reservation01/`:
  - `seed_registry.json`, `live_pair_schedule.json` and `reservation.json`, from the child scan;
  - `observed_scan_exit.json` and `binding.json`, from the parent.
- The child is a plain python process with no games or models, so the tool shell is fine.
- **Preconditions:**
  - the plan is written (cycle 2's order);
  - `$P3/reservation01` does not exist;
  - no cycle-3-seeded output exists outside PREP3 and `outputs/splendorust_cycle3_collection_20261206_01`. The
    qualification-only outputs are under `$P3/qualification`, which is excluded.
- **Check:**
  - exit 0;
  - `preflight` shows `binding.targets` 6160, with `checked` and `elapsed_seconds`.
- **On a collision:**
  - `seed_registry.json` has status `failed`, the exit is nonzero, and there is no binding;
  - stop and report. Never redraw seeds.

### 4. Prepare the qualification contract (tool shell, about 1–2 min)

```powershell
& $py -B -m "$S.collection_stage" prepare
```

- **Writes** to `$P3/collection/prepared01/`:
  - `inventory.json`;
  - in `effective/`: `capture_profile.json`, `schedule.json`, `capture_provenance.json`, `source_equivalence.json`,
    `qualification_cases.json` and `implementation_plan.json`;
  - `qualification_contract.json`;
  - `result.json`.
- **Preconditions:**
  - plan and binding exist;
  - topology selects model CPUs `[0,2,4,6]`;
  - every top-level module of both packages is final.
- **Check `result.json`:**
  - `stage_contract_sha256`;
  - `source_counts`: local about 1,150 or more, external_runtime 1,278;
  - `runtime_rebindings`: expect 0. Otherwise list which interpreter or library files changed since RES3;
  - `unresolved_module_strings`: expect only `tools.splendorust_cycle3_training_20261206.worker`.

### 5. Independent review of the contract (reviewer, not root)

- **Writes:** `$P3/reviews/collection_qualification_contract01.json`.
- **Required fields:**
  - `schema` = `cycle2_independent_stage_contract_review_v1`;
  - `status` = "passed";
  - `approved` = true;
  - `blocking_findings` = [];
  - `stage_contract` = the contract descriptor from `result.json`;
  - `stage_contract_sha256` = the digest from `result.json`.
- **Recommended:** `required_execution_order`, as `result.json` lists it. Model the record on cycle 2's
  `collection_qualification_contract01.json`.

### 6. Freeze (tool shell, about 10–30 s)

```powershell
& $py -B -m "$S.collection_stage" freeze --contract "$P3/collection/prepared01/qualification_contract.json" --review "$P3/reviews/collection_qualification_contract01.json"
```

- **Writes:** `$P3/collection/qualification_freeze01.json`.
- **What it checks:**
  - the review is under `$P3/reviews`, with the right schema and status, and binds the exact contract;
  - the digest is equal;
  - then it re-runs `execution.validate_stage`.
- **Check:** record the printed descriptor and its sha256.
- **Done 6 December 2026:** `qualification_freeze01.json`, 462,239 bytes, sha256
  `8a55cce2d7a6b79c6a26141dce97fc43c48a86eb88acf51e5700b19662c94e51` (3.8 s, `validate_stage` re-run passed). Review
  record `collection_qualification_contract01.json` sha256 `8abbe927…` (approved, no blocking findings).

### 6a. Deep breakaway probe (Terminal, before step 7; writes nothing)

`preflight`'s `can_launch` looks only at the innermost Job (review finding 5). On 6 December the Claude tool shell
reported `"can_launch": true` while a breakaway child was still inside an outer Job, so `can_launch` alone is not
enough. The probe starts one child with the launcher's flags (`launch.py:132`) and asks whether it is in any Job:

```powershell
& $py -I -B tools/splendorust_cycle3_launch_probe_20261206/breakaway_probe.py
```

- The probe sits in its own folder, outside both bound packages; `candidate_sources` globs only those two folders.
- **Required:** exit 0 and `breakaway_child_in_any_job 0`. Exit 1 (still in a Job) or 2 (refused): do not launch from
  that shell. Nothing was written, so no clock is affected.
- On 6 December the PowerShell tool shell gave exit 1 and the Bash tool shell exit 2.
- Run it in the same Terminal tab that will launch, before step 7, so a failing tab never starts the cycle clock.

### 7. Cycle clock (tool shell, about 1 s) [CLOCK][BOOT]

Run this only when steps 8–12 follow immediately.

```powershell
& $py -B -m "$S.cycle_clock" write
& $py -B -m "$S.cycle_clock" release
```

- **Writes:** `$P3/cycle/cycle_clock.json` and `$P3/cycle/cycle_boot_identity.json`, once. A second write refuses.
- **Starts:** the 21-day overall and 19-day model clocks. From here on, a reboot ends the cycle (fail-closed).
- **Check:**
  - `release` validates;
  - `preflight` shows `cycle_clock` "valid_same_boot";
  - note the `boot_id` (`windows:7e444005…` on 6 December).

### 8. Detached-fixture driver request (Terminal, immediately before step 9) [CLOCK][BOOT]

```powershell
& $py -B -m "$S.collection_stage" preflight          # must show "can_launch": true here
& $py -B -m "$S.collection_stage" driver --operation detached_fixture --stage "$P3/collection/qualification_freeze01.json"
```

- **Writes:** `$P3/collection/detached_fixture01/phase_clock.json` and `driver_request.json`.
- **Starts:** the 300 s phase allowance, so launch at once.
- Use `--seconds 900` if a hand-off between shells is unavoidable; the frozen limit is 12 h.
- **Check:** the printed `request` descriptor. The printed `launch` command is step 9.

### 9. Launch the detached fixture (Terminal only, about 25 s) [BOOT]

Use the frozen launcher with the request sha256 that step 8 printed (cycle 2's form; review finding 1). It refuses a
request whose bytes differ from that hash:

```powershell
& $py -B -m "$S.launch" launch --request "$P3/collection/detached_fixture01/driver_request.json" --sha256 <request sha256 printed by step 8>
```

- Step 8 prints the same line as `frozen_launch`.
- The `collection_stage launch --request` wrapper would also work, but it re-reads the hash from disk instead of taking
  the operator's. Its own Job pre-check is the shallow one; step 6a replaces it.

- **Writes:**
  - observer logs, `launch_release.json` and `launch_receipt.json`;
  - then, from the observer and driver: `observer_claim.json`, `driver_release.json`, `original_release.json`,
    `phases/owned_fixture/*`, `driver_result.json`, `observed_driver_exit.json` and `observer_result.json`.
- **Check** (tool shell):

  ```powershell
  & $py -B -m "$S.collection_stage" status --root collection/detached_fixture01
  ```

  Wait until `driver_exit` is passed with code 0, and `observer_alive` is false.

### 10. Accept the fixture (tool shell, about 30 s; then the independent reviewer)

```powershell
& $py -B -m "$S.collection_stage" accept-fixture --exit "$P3/collection/detached_fixture01/observed_driver_exit.json"
```

- **Writes:** `$P3/collection/detached_fixture01/qualification.json`.
- **What it checks:**
  - exit 0;
  - complete Job closure;
  - every identity is absent;
  - the owned phase is re-validated.
- Then the reviewer independently validates the detached exit (cycle 2's step 2 of the required order).

### 11. Qualification driver request (Terminal, immediately before step 12) [CLOCK][BOOT]

```powershell
& $py -B -m "$S.collection_stage" driver --operation collection_qualification --stage "$P3/collection/qualification_freeze01.json"
```

- **Writes:** `$P3/collection/actual_qualification01/phase_clock.json` and `driver_request.json`.
- **Starts:** the 12 h qualification stage clock.

### 12. Launch the qualification (Terminal only; 20–40 min expected, capped at 12 h) [BOOT]

```powershell
& $py -B -m "$S.launch" launch --request "$P3/collection/actual_qualification01/driver_request.json" --sha256 <request sha256 printed by step 11>
```

(Same form as step 9; step 11 prints it as `frozen_launch`.)

- **Writes** under `$P3/collection/actual_qualification01/`, in addition to step 9's receipts:
  - `phases/counterexamples`;
  - `engineering_pause`, `engineering_tail_audit`, `engineering_continue`;
  - `engineering_replay_pause`, `engineering_replay_continue`;
  - `engineering_final_audit`;
  - `phase_scopes/` and `phase_commits/`.
- It also writes `outputs/splendorust_cycle3_collection_20261206_01/engineering01/cell`: the four excluded engineering
  games, from the reserved engineering seeds.
- **Check:**
  - `status --root collection/actual_qualification01` (read-only) while it runs;
  - an optional independent postlaunch review, as cycle 2's `collection_postlaunch0N`.
- **On failure:**
  - preserve everything and do not delete `engineering01/cell`;
  - a rerun needs a new engineering cell root, which `pipeline.py` hard-codes. That means a declared bridge edit plus
    a new prepare, review and freeze;
  - the cycle clock is not rewritten.

### 13. Accept the qualification (tool shell, about 1 min; then the independent closeout)

```powershell
& $py -B -m "$S.collection_stage" accept-qualification --exit "$P3/collection/actual_qualification01/observed_driver_exit.json"
```

- **Writes:** `$P3/collection/actual_qualification01/qualification_check.json`.
- **What it checks:**
  - exit 0 and closure;
  - the counterexample and final-audit exits are re-validated;
  - the engineering acceptance shows 4 games, replays equal to roots, and 0 updates.
- **Then:** the independent closeout `$P3/reviews/collection_actual_qualification01_closeout.json`, as cycle 2's
  closeout schema.

### 14. Next stage (not covered here)

The scientific contract, as cycle 2's `scientific_contract04`:
- the same implementation plan and source/runtime lists;
- `purpose` scientific, operation `collection`, 216 h;
- bindings to the qualification exit and closeout.

Then its own review, freeze and launch on the user's go, using the same cycle clock. Its glue is written and sits
inside the frozen qualification bytes (steps 14 onwards below): any later fix to it means a new qualification
contract.

# Cycle-3 scientific collection stage: runbook steps 14 onwards (draft, 6 December 2026)

This continues `round4/runbook.md`, using the same conventions (`$py`, `$P3`, `$S`, the shells, the path rules and the
markers **[CLOCK]** and **[BOOT]**). Nothing here has been run on the real tree. The route is tested end to end on a
temporary workspace in `tests/test_collection_stage.py`: prepare-scientific, freeze-scientific, `validate_stage`, the
216 h driver request, `pipeline.Driver` admission, the launch pre-check, pause, resume and acceptance. Real driver
exits are replaced by a stand-in, because native custody cannot be produced in a test.

## How cycle 2 did it (25 November and after)

1. **Contract.** `PREP2/collection/scientific_contract04.json` had no builder. It was `qualification_freeze04`
   with these changes:
   - removed: the review and the qualification-only fields (inherited clock, prefix, failed predecessor);
   - set: `purpose` = scientific, `driver_operations` = `["collection"]`, `stage_seconds` = 777,600 (216 h);
   - added: `collection_qualification_exit` (the qualification's observed driver exit) and
     `collection_qualification_review` (the independent closeout);
   - kept: the implementation plan and the source/runtime lists.
2. **Review.** `reviews/collection_scientific_contract04.json`, schema `cycle2_independent_stage_contract_review_v1`,
   with `production_launch_approved: true`, `actual_qualification_exit`, `qualification_closeout` and
   `stage_contract_sha256`.
3. **Freeze.** `collection/scientific_freeze04.json` (sha `e36144f7…`) = contract + `independent_review`.
4. **First driver.** It failed before any model work, because its root lay outside the collector's allowlist.
5. **Second driver.** `scientific_driver02` was a path-only recovery that kept the original stage clock.
   - It ran `pipeline_v4.collect_all` for 42.4 h: 137 cells accepted, 412 owned phases.
   - Cell c137 then failed (the Job member-list race, now fixed by cycle-3 custody).
   - The cycle was completed with separate recovery packages (`scientific_recovery_*`).
   - Rate: about 18.6 min per 16-game cell, so about 84 h for all 272 cells, plus the final acceptance (24 h mode cap).

## Cycle-3 differences

- The contract is derived by `collection_stage prepare-scientific`. It binds five records:
  - the qualification freeze;
  - the qualification's observed driver exit;
  - its driver result;
  - `qualification_check.json`;
  - the independent closeout.
- It refuses unless all of these hold:
  - the qualification passed;
  - it was accepted (self-check) and closed out independently;
  - it ran under the same original cycle clock and boot;
  - the package bytes are still the qualified ones;
  - the contract differs from the qualification contract only in purpose, operation and stage clock.
- The freeze requires the review to bind the exact contract, with `production_launch_approved: true`, the
  qualification exit and the closeout.
- The driver root is `$P3/collection/scientific_driver01`, inside the collector allowlist (cycle 2's driver01 lesson).

## Steps

### 14. Independent qualification closeout (reviewer)

- **Writes:** `$P3/reviews/collection_actual_qualification01_closeout.json`.
- **Required fields:**
  - `schema` = `cycle2_independent_actual_qualification_closeout_v1`;
  - `status` = "passed";
  - `actual_driver_exit` = the descriptor of `$P3/collection/actual_qualification01/observed_driver_exit.json`;
  - `actual_driver_exit_code` = 0.
- Model it on cycle 2's `collection_actual_qualification04_closeout.json`.
- **Preconditions:** step 13 has written `qualification_check.json`.

### 15. Prepare the scientific contract (tool shell, about 30–60 s)

```powershell
& $py -B -m "$S.collection_stage" prepare-scientific --exit "$P3/collection/actual_qualification01/observed_driver_exit.json" --closeout "$P3/reviews/collection_actual_qualification01_closeout.json"
```

- **Writes:** `$P3/collection/scientific_contract01.json`.
- **Prints:** the contract descriptor, its digest and the review's required fields.
- **What it checks:**
  - the actual qualification exit, again: native closure, absence, phase re-validation;
  - the qualification freeze, via `validate_stage`. This hashes the source and runtime lists, about 400 MiB;
  - the self-check and the closeout;
  - same clock and boot.
- **Preconditions:**
  - the same boot as the cycle clock;
  - no package module edited since the qualification freeze.
- **Check:** `stage_contract_sha256`. The contract keys are the qualification freeze's keys minus
  `independent_review`, plus the five `collection_qualification_*` bindings.

### 16. Independent review of the scientific contract (reviewer)

- **Writes:** `$P3/reviews/collection_scientific_contract01.json`.
- **Required fields** (step 15 prints them):
  - `schema` = `cycle2_independent_stage_contract_review_v1`;
  - `status` = "passed";
  - `approved` = true;
  - `blocking_findings` = [];
  - `stage_contract`;
  - `stage_contract_sha256`;
  - `production_launch_approved` = true;
  - `actual_qualification_exit`;
  - `qualification_closeout`.

### 17. Freeze the scientific stage (tool shell, about 30 s)

```powershell
& $py -B -m "$S.collection_stage" freeze-scientific --contract "$P3/collection/scientific_contract01.json" --review "$P3/reviews/collection_scientific_contract01.json"
```

- **Writes:** `$P3/collection/scientific_freeze01.json`.
- **What it checks:**
  - the exact review and production approval;
  - every binding verified;
  - `validate_stage` again.
- **Check:** record the descriptor.

### 18. User gates before the 216 h run (no command)

- The user's go for the scientific launch.
- Windows Update paused, sleep off, no reboot, heavy applications closed.
- Free disk ≥ 131 GiB (`preflight`).
- No other model work on CPUs 0/2/4/6, 8 or 12–19. Cycle 2 waited for its trainer qualification to exit first.

### 19. Scientific driver request (Terminal, immediately before step 20) [CLOCK][BOOT]

```powershell
& $py -I -B tools/splendorust_cycle3_launch_probe_20261206/breakaway_probe.py   # exit 0 required (step 6a)
& $py -B -m "$S.collection_stage" preflight      # "can_launch": true and "cycle_clock": "valid_same_boot"
& $py -B -m "$S.collection_stage" driver --operation collection --stage "$P3/collection/scientific_freeze01.json"
```

- **Writes:** `$P3/collection/scientific_driver01/phase_clock.json` and `driver_request.json`.
- **Starts:** the 216 h stage clock.
- **What it checks:**
  - a frozen scientific stage with all five bindings;
  - the release equals the qualification's release (same original clock);
  - same boot.

### 20. Launch the scientific collection (Terminal only) [BOOT]

```powershell
& $py -B -m "$S.launch" launch --request "$P3/collection/scientific_driver01/driver_request.json" --sha256 <request sha256 printed by step 19>
```

(Same form as step 9; step 19 prints it as `frozen_launch`.)

- **Expected duration:** about 3.5–4 days, from cycle 2's rate of 18.6 min per cell over 272 cells, plus the final
  acceptance. Hard cap 216 h.
- **Writes:**
  - under the driver root: step 9's receipts, `phases/cNNN_collect|replay|audit`, `phase_scopes/`,
    `phase_commits/`, `accepted_cells/cNNN.json`, then `phases/collection_acceptance` and `driver_result.json`;
  - game data: `outputs/splendorust_cycle3_collection_20261206_01/cells/cNNN/` (4,096 training games plus 256 sealed
    assessment games).
- **Monitoring** (tool shell, read-only, any time):

  ```powershell
  & $py -B -m "$S.collection_stage" status --root collection/scientific_driver01
  ```

  It reports `accepted_cells`, the phase states and `observer_alive`. An independent postlaunch review is optional,
  as cycle 2's `collection_postlaunch_scientific02`.
- **Done (6 December 2026, 20:21 +01:00):** steps 18-20 from the Terminal tab "cycle3 launch". Probe: not in a Job,
  breakaway child in no Job. Preflight: can_launch true, cycle clock valid on the same boot, 142.6 GiB free.
  Request `scientific_driver01/driver_request.json` sha `b348b850fa105925ab7cf98a0033e57a52c3f48098822820543b211717acd941`;
  stage clock start 2026-12-06T19:21:17Z (hard cap Tue 15 December 20:21 +01:00); receipt `launch_receipt.json` sha
  `6591791a219b48c699bb490e3232acabc71eefdd74cf12979a7e6f9dbe20263a`; `c000_collect` running at 20:21:59.

### 20a. Clean pause and resume (only if needed, same boot) [BOOT]

1. Pause (tool shell or Terminal):

   ```powershell
   & $py -B -m "$S.collection_stage" pause --root collection/scientific_driver01 --reason "<why>"
   ```

   - **Writes:** `pause_request.json`. The driver drains the active cell (audit, seal), returns `paused`, and the
     observer exits cleanly.
   - **Check:** `status` shows the driver exit passed and `driver_result` status `paused`.
2. Resume (Terminal, immediately before the launch):

   ```powershell
   & $py -B -m "$S.collection_stage" driver --operation collection --stage "$P3/collection/scientific_freeze01.json" --root collection/scientific_driver02 --resume-from "$P3/collection/scientific_driver01/observed_driver_exit.json"
   ```

   then `launch --request "$P3/collection/scientific_driver02/driver_request.json"`.
3. The resumed request keeps the original phase clock and release. No new 216 h allowance is granted.
4. **A reboot cannot be resumed:** every stage refuses after a reboot, and no clock is reset.

### 20b. On a failure

- The driver stops at the first failed owned phase and keeps everything.
- Do not retry a move and do not delete a cell.
- A rerun of one failed cell needs the prebuilt one-cell rerun (design 4.3 / 7.7). It does not exist yet: see the
  open questions.

### 21. Accept the scientific collection (tool shell, minutes; then the independent closeout)

```powershell
& $py -B -m "$S.collection_stage" accept-scientific --exit "$P3/collection/scientific_driver01/observed_driver_exit.json"
```

If the run was resumed, use the last driver root.

- **Writes:** `collection_check.json` in that driver root.
- **What it checks:**
  - exit 0 and complete closure;
  - the acceptance phase re-validated;
  - `accepted_cycle2_collection` with 4,096 + 256 games, 0 updates, engineering excluded and raw integrity passed;
  - `completed_games` = 4,352.
- **Then:** the independent closeout `$P3/reviews/collection_scientific_closeout01.json`, followed by the training
  stage (not covered).
