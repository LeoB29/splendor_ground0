# Cycle-3 training: runbook DRAFT (6 December 2026; revised after package review 01; nothing here has been run on the real tree)

Package: `tools/splendorust_cycle3_training_stage_20261206/` (GL3, design B.6). TR3
(`tools/splendorust_cycle3_training_20261206/`) does not exist until step T4. Conventions follow the collection and
rerun runbooks: `$py`, `$P3`, the tool shell versus the user's Terminal tab, **[CLOCK]** (starts a clock) and **[BOOT]**
(depends on the current boot).

```powershell
Set-Location C:\Users\leoba\Desktop\splendor_ground0
$py = 'C:\Users\leoba\anaconda3\python.exe'
$P3 = 'outputs/splendorust_cycle3_preparation_20261206_01'
$S  = 'tools.splendorust_cycle3_20261206'
$T  = 'tools.splendorust_cycle3_training_stage_20261206'
```

Every `$T.cli` and `$T.same_training` command calls `verify_runtime_sources()` first (AGENTS.md). Path arguments are
repository-relative POSIX paths of existing records; `--folder`, `--destination` and `--root` are relative to `$P3`.
Every command prints one canonical JSON value. A refusal prints a `CYCLE2: ...` or `CYCLE3_TRAINING_BRIDGE: ...`
message naming the check and writes nothing; a refusal means stop and look, never retry with changed inputs.

Always run python with `-B` and `$env:PYTHONDONTWRITEBYTECODE = '1'` in every shell used here: the bridge refuses any
`__pycache__` in GL3 or TR3 (review 01 N1), so a stray `.pyc` stops `package_files`, `verify`, `preflight` and `render`.

**Deadline (review 01 N9):** `preflight` requires at least 216 h (48 h training stage + 168 h live) before the model
cutoff, so it refuses from about **2026-12-16T11:26Z** on. If the collection ends later, stop and decide; the margin is
a design value, not something to edit here.

Order versus design C.2: the admission (C.2 step 3) comes FIRST, because `render`, `preflight` and `prepare` all
require a valid admission and no pending rerun (B.7, D10). C.2 numbering is given in brackets.

## Preconditions

- The scientific collection driver (or its resume chain, or an accepted one-cell rerun) has ended and been accepted:
  `collection_check.json` exists in its driver root (collection runbook step 21, or the rerun runbook's `accept`).
- No rerun is pending: no `$P3/collection/rerun_NN/` or `$P3/collection/scientific_rerun_NN*/` above the accepted one.
- The independent GL3/TR3 package review exists (T0). GL3 and the TR3 render are not edited after it.

## T0. Independent package review (reviewer; may be written during the collection)

Print the fields the review must bind (read-only; tool shell):

```powershell
& $py -B -c "import json; from tools.splendorust_cycle3_training_stage_20261206 import bridge as b; print(json.dumps(dict(package_files=b.package_files(), tr3_rendered={n: b._sha(b.render(n)) for n in sorted(b.ORIGINALS)}), indent=1))"
```

- **Writes (reviewer):** `$P3/reviews/training_package02.json` with `schema` =
  `cycle3_independent_training_package_review_v1`, `status` passed, `approved` true, `blocking_findings` [], and
  exactly the printed `package_files` (every GL3 file, tests included) and `tr3_rendered`.
- Review 01 (`training_package01.json`, sha 123409c9...) FAILED (B1) and stays as evidence: `stage.check_package_review`
  refuses it by path even if a passed record appeared there. The stage takes the review explicitly (`prepare
  --package-review`), and only a passed review whose pins equal the current bytes is accepted.
- `stage.check_package_review` compares both byte for byte at every later step; any GL3 edit needs a new review.

## T1. Independent collection closeout (reviewer) — after the collection acceptance

Print the fields this package requires (read-only; replace the driver root if the run was resumed or rerun):

```powershell
& $py -B -m "$T.cli" closeout-template --check "$P3/collection/scientific_driver01/collection_check.json"
```

- **Writes (reviewer):** the `destination` printed, i.e. `$P3/reviews/collection_scientific_closeout01.json`, or for a
  rerun `$P3/reviews/collection_rerun_NN_closeout.json`.
- **Schema** `cycle3_independent_collection_closeout_v1` (defined by GL3; no frozen code defines it): `status` passed,
  `approved` true, `blocking_findings` [], `collection_check`, `actual_driver_exit`, `collection_acceptance`,
  `collection_acceptance_exit` exactly as printed, and `training_use_approved` true.
- **Rerun case also (review 01 N7):** `rerun_contract`, `rerun_package_review` as printed, and three manual checks the
  rerun package review left to people, each true only after doing it (the printed `manual_checks` describe them):
  `incident_error_records_checked_in_full` (every traceback of the failed attempt read in full, chained context too; no
  phase exited 0 without its worker result.json; no `failure.json.pending.*` and no service `startup_failure.json`
  with an undeclared error), `chain_starts_at_scientific_driver01_confirmed`, `audit_k_from_amended_folder_confirmed`.
- The admission (T2) also requires, by sha256 (review 01 N6), that the chain starts at
  `collection/scientific_driver01/driver_request.json` (b348b850...) under `collection/scientific_freeze01.json`
  (053e382f...).

## T2. Admit the collection (tool shell, about 1 min) [C.2 step 3]

```powershell
& $py -B -m "$T.cli" admit --check "$P3/collection/scientific_driver01/collection_check.json" --closeout "$P3/reviews/collection_scientific_closeout01.json"
```

- **Writes:** `$P3/training/admission01/admission.json` (once).
- **Checks:** the frozen driver-exit validation; the acceptance phase (component collection, mode acceptance, under the
  ORIGINAL scientific stage, 272 audits); `accepted_cycle2_collection` with 4,096 + 256 games, 0 updates, teacher
  cycle2_r0/b1cfd8a0, raw integrity passed, the stage's implementation plan and the corrected identity; the chain
  starts at `collection/scientific_driver01`. Rerun case also: RR3 stage and incident record, audit K from its own
  `amended_rerun_NN` folder, every accepted audit from a driver of the chain, exact comparisons, a reviewed rerun
  package version (F8). Then the closeout, and no rerun pending above the admitted one.

## T3. Preflight (tool shell, read-only, about 1 min) [C.2 step 1; repeat before T8 and T11] [BOOT]

```powershell
& $py -B -m "$T.cli" preflight
```

- **Checks (C.4):** admission re-derived; no pending rerun; TR3 absent or equal to its render (a partial TR3, a
  `__pycache__` or any non-.py file in it is refused by name); same boot as the cycle clock; at least
  max(48 h, 48 h stage + 168 h live) = 216 h before the model cutoff (refuses from about 2026-12-16T11:26Z); commit
  headroom >= 12 GB (close Firefox and Factorio); free disk >= `final_reserve` + 6 GB + the live estimate (`--live-gb`,
  default 53); no PROJECT process pinned to CPU 0 or 8; R3/C3/RR3/R2/DS2 pins and both frozen bridges; the shell's Job
  state.
- **CPU rule (review 01 N14):** a process restricted to a strict CPU subset containing CPU 0 or 8 is a project process
  when `splendor` (any case) appears in its command line, executable path or working folder (every collection, rerun,
  audit and trainer worker runs `python -B -u -m tools.splendorust_...` from the repository), or when it is a python
  process whose command line cannot be read. Project processes refuse (`pinned_cpu0_or_8`); any other pinned process is
  only reported (`pinned_other`) and never refuses. The preflight process and its parents are excluded.
- `--quick` skips re-deriving the admission (the other checks still run).

## T4. Render TR3 into the repository (tool shell, about 1 min) and test it [C.2 step 2]

```powershell
& $py -B -m "$T.cli" render
& $py -B -m "$T.cli" verify
```

- **Writes:** the 8 TR3 modules at `tools/splendorust_cycle3_training_20261206/` (all rendered in memory first, then a
  fresh folder, create-only) and `$P3/training/source_bridge01.json`. Re-running is idempotent (an existing TR3 must
  equal its render).
- **Partial TR3 (review 01 N2):** if writing fails part-way (disk, power), `verify`, `preflight` and `render` refuse with
  `Partial TR3 at ...: missing [...]`; it is never completed in place. Stop; removing the partial folder is a person's
  decision (record it), after which `render` writes a fresh one.
- **Expect:** `rendered_sha256` equal to the reviewed `tr3_rendered` (T0) and to `final_hashes_02.txt`.
- **Expected failures (review 01 N10):** once TR3 exists, the frozen R3 tests
  `tools/splendorust_cycle3_20261206/tests/test_root_imports.py:151` and `tests/test_stage_preparation.py:52` FAIL BY
  DESIGN (they assert TR3 is absent). Do not edit them; GL3's own tests below are the post-render check.
- Then the tests against the real path (one process, spare CPUs, low priority; the "after" items stay skipped here):

```powershell
$env:CUDA_VISIBLE_DEVICES = ''; $env:PYTHONDONTWRITEBYTECODE = '1'; $env:CYCLE3_TRAINING_TESTS_REAL_TR3 = '1'
& $py -B -c "import psutil,sys; p=psutil.Process(); p.cpu_affinity([10,11]); p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS); import pytest; sys.exit(pytest.main(['-p','no:cacheprovider','--basetemp',r'C:\Users\leoba\AppData\Local\Temp\cycle3_training_tests_01','-q','tools/splendorust_cycle3_training_stage_20261206/tests']))"
Remove-Item Env:CYCLE3_TRAINING_TESTS_REAL_TR3
```

## T5. Prepare the qualification contract (tool shell, minutes: full runtime inventory) [C.2 step 4]

```powershell
& $py -B -m "$T.cli" prepare --admission "$P3/training/admission01/admission.json" --package-review "$P3/reviews/training_package02.json"
```

- **Writes:** `$P3/training/prepared01/inventory.json`, `qualification_contract.json`, `result.json`.
- **Checks:** admission, package review, source-bridge record; TR3 OUTPUT/PREPARATION are the allowlisted roots (F14);
  every stage output path has an allowed writer; the frozen `sp.inventory` (R3/C3 seeds, now reaching TR3 through
  R3's module table) leaves no unresolved module string; GL3's own closure; the whole TR3 bound and equal to its
  render; TR3 `validate_plan` and `execution.effective_plan` accept the scientific collection's implementation plan.
- This is the first step that hashes the full runtime inventory (`FreshContentEpoch`); run it only after the
  collection has ended. If the runtime drifted, pass a derived plan with `--implementation <path>` (F13).
- The printed `review.required` lists the fields of the independent review.

## T6. Independent review and freeze of the qualification stage (reviewer, then tool shell, ~1 min) [C.2 step 4]

- **Writes (reviewer):** `$P3/reviews/training_qualification_contract01.json`, `schema`
  `cycle2_independent_stage_contract_review_v1`, with the `required` fields from `result.json`.

```powershell
& $py -B -m "$T.cli" freeze --contract "$P3/training/prepared01/qualification_contract.json" --review "$P3/reviews/training_qualification_contract01.json"
```

- **Writes:** `$P3/training/qualification_freeze01.json` (the frozen `sp.freeze_contract`), then validated by the
  frozen `execution.validate_stage`.

## T7. Same-training check (optional, recommended, F4; Terminal tab; CPU 0; ~0.5 h; ~2.5 GB) [C.2 step 5]

```powershell
& $py -B -m "$T.same_training" run
```

- **Writes:** only `$P3/training/same_training01/` (order, replayed checkpoint, `same_training.json`).
- **Checks:** (a) TR3 rebuilds cycle 2's fit_r0 `order.u32le` byte for byte under the cycle-2 constants (set on TR3's
  common module only inside the harness); (b) restore checkpoint 7110, replay update 7111, `compare_update` and the
  final `tree_sha256`. Engineering evidence only; never a stage input.
- **Scope (review 01 N12):** it runs under the cycle-2 constants (to compare with cycle 2's bytes), so it does NOT
  exercise the cycle-3 parent route (cycle2_r0) or the cycle-3 order; T8 is the check of those.
- It pins itself to CPU 0: run it only when CPU 0 is idle (T3).

## T8. Owned training qualification (Terminal tab; CPU 0; minutes to tens of minutes, < 1 GB) [C.2 step 6] [BOOT]

Repeat T3 first.

- **Timing (review 01 N8):** every TR3 `fit.load_parent` goes R2 `checkpoint.source_model_bytes` -> TR2
  `seal.validate_commitment` -> DS2 `training_execution.validate_exit` (boot-bound `check_release` and a
  FreshContentEpoch over the cycle-2 runtime); the qualification calls it about 8 times, so plan for minutes to tens of
  minutes, not one. A reboot between here and the end of T12 breaks this route (and the cycle clock): do not reboot.
- `qualify` refuses inside a Job without breakaway before writing anything (review 01 N4).

```powershell
& $py -B -m "$T.cli" qualify --stage "$P3/training/qualification_freeze01.json"
```

- **Runs:** `R3.execution.run_stage` for component training, mode qualification (CPU 0, 14,400 s cap) with inputs
  `collection_qualification_exit` = `$P3/collection/actual_qualification01/phases/counterexamples/observed_exit.json` and
  the 4 engineering games of `C3.schedule.engineering()` under `G3/engineering01/cell/games/`.
- **Writes:** `$P3/training/actual_qualification01/` (request, observed exit, worker records). A second attempt needs
  `--root training/actual_qualification02`; never delete a failed attempt.
- Use the Terminal tab: the executor creates its own Job and the tool shell is inside a Job (qualify refuses there).
- Then the "after" tests D14 (parent loader, torch, about 1 GB) and D17, one at a time:

```powershell
$env:CUDA_VISIBLE_DEVICES = ''; $env:PYTHONDONTWRITEBYTECODE = '1'; $env:CYCLE3_TRAINING_TESTS_REAL_TR3 = '1'; $env:CYCLE3_TRAINING_TESTS_AFTER = '1'
& $py -B -c "import psutil,sys; p=psutil.Process(); p.cpu_affinity([10,11]); p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS); import pytest; sys.exit(pytest.main(['-p','no:cacheprovider','--basetemp',r'C:\Users\leoba\AppData\Local\Temp\cycle3_training_tests_02','-q','tools/splendorust_cycle3_training_stage_20261206/tests/test_gl3_after.py']))"
Remove-Item Env:CYCLE3_TRAINING_TESTS_AFTER; Remove-Item Env:CYCLE3_TRAINING_TESTS_REAL_TR3
```

## T9. Independent qualification closeout (reviewer, ~0.5 h) [C.2 step 7]

```powershell
& $py -B -m "$T.cli" qualification-closeout --exit "$P3/training/actual_qualification01/observed_exit.json"
```

- Prints the required fields (read-only). **Writes (reviewer):** `$P3/reviews/training_qualification01_closeout.json`,
  `schema` `cycle3_independent_training_qualification_closeout_v1` (defined by GL3), `status` passed, `approved` true,
  `blocking_findings` [], `qualification_exit`, `qualification_result`, `qualification_stage`.
- Review 01 N5: every later step checks the closeout against the stage and exit it covers: `qualification_stage` must
  be the frozen training qualification stage, the exit is re-validated under it, and its result must match.

## T10. Scientific contract, review, freeze (tool shell + reviewer, ~1 h) [C.2 step 8]

```powershell
& $py -B -m "$T.cli" prepare-scientific --exit "$P3/training/actual_qualification01/observed_exit.json" --closeout "$P3/reviews/training_qualification01_closeout.json"
```

- **Writes:** `$P3/training/scientific_contract01.json`: the qualified stage with only `purpose` scientific,
  `driver_operations` ['training'], `stage_seconds` 172,800 and the four bindings (qualification freeze, exit, result,
  closeout) changed; same boot and cycle clock as the qualification.
- **Writes (reviewer):** `$P3/reviews/training_scientific_contract01.json` with the printed `required` fields,
  including `production_launch_approved` true.

```powershell
& $py -B -m "$T.cli" freeze-scientific --contract "$P3/training/scientific_contract01.json" --review "$P3/reviews/training_scientific_contract01.json"
```

- **Writes:** `$P3/training/scientific_freeze01.json`.

## T11. Driver request (Terminal, immediately before T12) [C.2 step 9] [CLOCK][BOOT]

Repeat T3 first (`--quick` is enough if T3 just passed in full).

```powershell
& $py -B -m "$T.cli" request --stage "$P3/training/scientific_freeze01.json" --qualification-exit "$P3/training/actual_qualification01/observed_exit.json" --admission "$P3/training/admission01/admission.json"
```

- **Writes:** `$P3/training/scientific_driver01/phase_clock.json` (the 48 h phase clock starts now) and
  `driver_request.json` with `inputs` = {training_qualification_exit, collection_acceptance, collection_acceptance_exit}
  (the frozen `prepare_driver` cannot write `inputs`; R3 `pipeline.train_all` reads them). Validated by the frozen
  `launch.request`, then (review 01 B1) the inputs must equal exactly the admitted collection's acceptance and exit
  plus the stage's qualification exit. Prints the GL3 and the frozen launch command lines, both hash-pinned.
- `--root` (review 01 N11) accepts only `training/scientific_driverNN` (e.g. `training/scientific_driver02` for a
  second attempt); anything else refuses before writing.

## T12. Launch (Terminal only) [C.2 steps 9-10] [BOOT]

Copy the `launch` line T11 printed (review 01 N3, the collection convention):

```powershell
& $py -B -m "$T.cli" launch --request "$P3/training/scientific_driver01/driver_request.json" --sha256 <sha256 printed by T11>
```

- Refuses a request whose sha256 differs from `--sha256` first; then inside a Job without breakaway; re-checks the
  request (B1 inputs) and stage, then the frozen `launch.launch`.
- **Runs:** 11 phases (training cache and audit, fit r0/r1 and audits, commit, assessment cache and audit, offline,
  offline audit); model phases on CPU 0, others on CPU 8, controller on 12-19. About 9-10 h if the corpus is about as
  large as cycle 2's (unverified until the acceptance); capped at 48 h.
- **Monitor (tool shell, read-only):**

```powershell
& $py -B -m "$T.cli" status --root training/scientific_driver01
```

- On a failure: the driver stops at the first failed owned phase and keeps everything; no retry, no deletion; a
  resume or rerun of training is not designed here (stop and decide).

## T13. Accept and close out (tool shell ~min; reviewer ~1 h) [C.2 step 11]

```powershell
& $py -B -m "$T.cli" accept --exit "$P3/training/scientific_driver01/observed_driver_exit.json"
```

- **Writes:** `$P3/training/training_check.json` (`cycle3_training_scientific_self_check_v1`): the frozen driver-exit
  validation, `models_fixed` 2 with no checkpoint or seed selection and no automatic promotion, the request and stage
  re-checked (B1 inputs), the final offline audit exit, and TR3 `seal.validate_commitment` (both fixed models and the
  cycle2_r0 parent lineage).
- **Population (review 01 B1), recorded as `population`:** the commitment's `sealed_population.collection_acceptance`
  and `.collection_acceptance_exit` equal the admission's; `corpus_acceptance` == `sealed_population.training_cache_acceptance`
  == the driver's `training_cache`; both cache acceptances `independently_verified` with role train/assessment; both
  cache manifests (`cycle2_cache_v1`) name the admitted `collection_acceptance`/`_exit`, `qualification_only` false,
  `historical_data_relabelled` false, `commitment` null (train) or the driver's commitment (assessment); the train
  manifest == `sealed_population.training_cache_manifest`; the offline result names the same commitment and caches.
- **Then (reviewer):** `$P3/reviews/training_scientific_closeout01.json`. The live stage is designed separately.
