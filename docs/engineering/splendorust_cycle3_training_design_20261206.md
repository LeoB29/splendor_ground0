# Cycle-3 training package: design (6 December 2026)

Status: **design for building and testing only.** The user's go to build the training package while the collection
runs: "Start it" (6 December, A0 session). Sections A-F are the read-only design draft (written by a design agent
while the cycle-3 scientific collection was running; citations checked in part by the A0 session). Section G records
the A0 session's decisions on F and the build rules. This note does not authorize creating TR3 at its forced path,
freezing a training stage or launching training: each needs the steps in C.2, independent reviews and the user's go.

## Abbreviations

| Short | Path |
|---|---|
| T | `tools/` |
| P2 | `outputs/splendorust_cycle2_preparation_20261125_01` |
| P3 | `outputs/splendorust_cycle3_preparation_20261206_01` |
| G3 | `outputs/splendorust_cycle3_collection_20261206_01` |
| TR2 | `T/splendorust_cycle2_training_downstream_20261129` (the cycle-2 trainer that ran) |
| DS2 | `T/splendorust_cycle2_downstream_20261129` (cycle-2 downstream coordinator, executor and launcher) |
| R3 | `T/splendorust_cycle3_20261206` (frozen cycle-3 root) |
| C3 | `T/splendorust_cycle3_collection_20261206` (frozen cycle-3 collector) |
| RR3 | `T/splendorust_cycle3_rerun_20261206` (prebuilt one-cell rerun) |
| R2 | `T/splendorust_cycle2_live_recovery_20261201` (its `checkpoint.py` is hash-pinned by the R3 bridge) |
| TR3 | `T/splendorust_cycle3_training_20261206` (new trainer; the name is forced, see B.2) |
| GL3 | new glue package, suggested `T/splendorust_cycle3_training_stage_20261207` (any name the frozen bytes do not use) |

"(unverified)" marks a claim I did not check against a file.

---

## A. How cycle 2's training actually ran

### A.1 Packages

| Package | Role in the run |
|---|---|
| TR2: `common, corpus, fit, offline, qualification, seal, worker` (+ `__init__`, tests) | The trainer. It is a copy of `T/splendorust_cycle2_training_20261125_v3` and differs only in: `common.PACKAGE`; `seal.py:19`, which imports `DS2.training_execution.validate_exit`; and `worker.py:64`, which imports `DS2.training_execution.worker`. Before that, v1→v2→v3 changed only the imports of `execution_v2/v3/v4` and collection `v1/v2/v3`. |
| DS2: `queue, training_preparation, training_launcher, training_driver, training_execution, prepare, qualify, inventory, cleanup` | The downstream coordinator: it waits for the collection, accepts it, checks the trainer qualification, writes the driver request and launches training, then prepares live. It also holds the executor that owns each phase worker. |
| `T/splendorust_cycle2_collection_20261125_v3` (`data`, `schedule`) | Imported by `TR2/corpus.py:11` and `TR2/qualification.py:8`. These are the loader and the game schedule. |
| `T/splendorust_live4096_20261120/checkpoint.py` | Parent loader (`TR2/fit.py:16,45`), used through `source_model_bytes('larger_r0')`. It reads the raw zip and does not call `torch.load`. It is also the EF8A anchor route (`TR2/offline.py:36-41,125-127`). |
| Numerics imported unchanged | `T/splendorust_full_corpus_20261110/fit` and `T/splendorust_data_size_20261113/fit` (`TR2/fit.py:17-23`): AdamW construction, `recorded_step`, `compare_update`. |
| Guard | Through `T/future_training_rules_20261021`, the executor calls `verify_runtime_sources()` and passes the result to `run_mode`. The trainer refuses unless it equals `guard.SOURCE_HASHES` (`TR2/worker.py:18-20`). |

### A.2 Stages and flow

1. **Two frozen stages.** Both are `cycle2_stage_freeze_v1`, each a contract plus an independent review: `P2/downstream_c201_01/training/qualification_freeze.json` (ac66b035…) and `.../scientific_freeze.json` (28dc9526…).
   - The two have the same 12 allowed modes, both have `controller_cpus` 12–19, and both have `automatic_retries` 0.
   - The qualification stage has `stage_seconds` 43200 and `driver_operations` []. The scientific stage has 172800 and ['training'].
   - Sources: 1,200. Runtime inputs: 1,278.
   - (Read from the freezes' `allowed_modes`; the adaptation note's table is at `docs/engineering/cycle2_downstream_c201_adaptation_20261130.md:100`.)
2. **Owned trainer qualification.** `DS2/qualify.py` ran mode `qualification` through `DS2.training_execution.run_stage` at `P2/training/downstream_c201_01/actual_qualification02`.
   - The inputs (its `request.json`) were the collection counterexample exit `P2/collection/actual_qualification03/phases/counterexamples/observed_exit.json` and the 4 excluded engineering games.
3. **Coordinator.** The coordinator was launched on 1 Dec at 00:53 Paris (`AGENT_CURRENT.md:732-747`).
   - It admitted the stopped 29 Nov queue, waited on the c201 collection, and accepted it, re-running the c137/c157/c201 comparisons (`DS2/queue.py`).
   - It checked that the qualified stage and the scientific stage have equal `implementation_plan`, `sources`, `runtime_inputs` and `runtime_rebindings` (`queue.qualified_trainer`).
   - It wrote the driver request: `P2/training/downstream_c201_01/scientific_driver/driver_request.json` (5c6f8c7e…), with `inputs`:
     - `collection_acceptance` = `P2/collection/scientific_recovery_c201_01/phases/collection_acceptance/worker/component_result.json` (b99d0668…);
     - `collection_acceptance_exit` = the `observed_exit.json` beside it (da5f04e6…);
     - `training_qualification_exit` = `.../actual_qualification02/observed_exit.json` (3f9f8b9f…).
   - It launched a detached observer and driver at 00:55:24.
4. **Driver.** `DS2/training_driver.train_all` ran 11 phases in a fixed order, each through `run_stage`, which starts a new owned worker under a Windows Job (`custody`, `observed_exit.json`, `validate_exit`). The phase order:
   1. `training_cache`
   2. `training_cache_audit`
   3. `fit_r0`
   4. `fit_audit_r0`
   5. `fit_r1`
   6. `fit_audit_r1`
   7. `commit_both_models`
   8. `assessment_cache`
   9. `assessment_cache_audit`
   10. `offline_evaluation`
   11. `offline_saved_audit`
5. **Seal.** `seal.commit` wrote `all_models_committed.json` (0c667954…) before any assessment read.
   - The assessment phases need a `Release` token from the commitment (`TR2/worker.py:35-55`).
   - `seal.mark_opened` writes `outputs/splendorust_cycle2_training_20261125_01/assessment_opened.json` (`seal.py:142-143`; the file exists, dated 1 Dec 09:23).
   - Fitting and new commitments refuse once that file exists (`fit.py:199`, `seal.py:58`).

### A.3 Clocks, caps, placement, memory: actual cycle-2 numbers

Caps:
- Stage: 48 h.
- Each phase: 12 h; qualification 4 h.
- Plan limits: `process_rss` 4 GiB, `aggregate_rss` 12 GiB, `disk_floor` 5 GiB, `final_reserve` 16 GiB.

The driver started at 00:55:20 and passed at 09:57 (`AGENT_CURRENT.md:715,745`). Per-phase values come from each phase's `observed_exit.json` under `P2/training/downstream_c201_01/scientific_driver/phases/`:

| Phase | CPU | Model? | Wall | Peak RSS |
|---|---|---|---|---|
| training_cache | 8 | no | 3.57 h | 0.12 GB |
| training_cache_audit | 8 | no | 3.41 h | 2.39 GB |
| fit_r0 | 0 | yes | 0.70 h | 2.8 GB |
| fit_audit_r0 | 8 | no | ~0.01 h | 2.6 GB |
| fit_r1 | 0 | yes | 0.71 h | similar (unverified) |
| commit_both_models | 8 | no | ~0 | small |
| assessment_cache / audit | 8 | no | 0.22 h / 0.14 h | small |
| offline_evaluation | 0 | yes | 0.15 h | 1.75 GB |
| offline_saved_audit | 8 | no | 0.04 h | small |
| **Total** | | | **≈ 9.0 h** | |

- **Corpus.** The training corpus has 227,525 eligible roots, which gives 7,111 updates of 32 (the final batch is 5). The assessment corpus has 14,189 rows from 256 games.
- **Files.**
  - Training cache: `tokens.raw` 1.35 GB, `index.jsonl` 236 MB. The index is loaded fully into RAM; the arrays are memory-mapped (`TR2/corpus.py`).
  - Assessment cache: `assessment_cache/worker/tokens.raw` 84 MB.
  - Predictions: `cycle2_r0.jsonl` 61 MB per model.
  - Per-update records: 17–60 KB each.
  - Retained checkpoints: 0, 7110 and 7111, about 57 MB each.
  - Total training disk use: about 5 GB (`AGENT_CURRENT.md:777`).
- **Placement.**
  - Model modes run on CPU 0, and the trainer refuses any other affinity (`TR2/worker.py:25`).
  - Non-model modes run on CPU 8.
  - The controller runs on CPUs 12–19.
  - Numerics: float32, 1 thread and 1 interop thread (`TR2/fit.py:26-29`).

### A.4 Inputs

- **Collection.** The recovered c201 collection: the acceptance under `P2/collection/scientific_recovery_c201_01/`, with 4,096 training games and 256 assessment games. Its teacher was `larger_r0`, which `TR2/corpus.py:36` and `seal.py:44` check.
- **Parent.** `larger_r0` (1965afb0…), from `outputs/splendorust_training4096_20261120_01/jobs/larger_r0/worker/checkpoints/7101/` and its live export (`TR2/common.py:21-27`).
- **Plan.** `cycle2_plan_v1`, checked by `common.validate_plan` (`TR2/common.py:107-118`). The recipe is at `TR2/common.py:31-36`. The fit seeds were 202611071 and 202611072, and the bootstrap seed 202611251 (`TR2/offline.py:69-71,143`).

### A.5 Outputs

- **Commitment.** `.../commit_both_models/worker/all_models_committed.json` (0c667954…):
  - `cycle2_r0` → weights b1cfd8a0…, checkpoint manifest 8e7d7584…, checkpoint `.../fit_r0/worker/checkpoints/7111/checkpoint.pt` (57,480,552 B, 71670d7e…);
  - `cycle2_r1` → e7da3317….
- **Run records.** Driver result: `P2/training/downstream_c201_01/scientific_driver/driver_result.json` (status `passed`), plus the offline results and audit and the assessment-opened marker.
- **Adoption (4 Dec).** `outputs/splendorust_cycle2_adoption_20261204_01/adoption.json` (0be3dc5a…). It binds the 7111 checkpoint, the commitment 0c667954, the state export bbe30d7e…, `model.bin` 0a342b31… and the research profile 1601c2ed….

### A.6 What the qualification proved (and what it did not)

`TR2/qualification.py:87-120`, in a worker on CPU 0; it passed in 45.7 s worker time (66 s end to end, `AGENT_CURRENT.md:769`), with peak 0.76 GB.

| Proved | How |
|---|---|
| The policy's counterexamples go through the real training loader | `structural_cache` (`:11-41`) replays the collector's own counterexample rows, which must have status `passed_actual_collector_counterexamples`. It re-runs `qualify_captured_rows` and requires the result to equal the collector's loader proof. It then writes features with the production writer, reads them back through mmap and the index, and requires the batch bytes to equal the collector's `collate_arrays`. |
| The production cache path works on real games | `engineering_cache` (`:44-84`): the 4 excluded engineering games go through the cache writer, `open_cache`, `Dataset` and `collate`, and every row and byte is checked. |
| The parent loads and the step is exact and reproducible | 2 seeds × batch sizes (32, 31, 3, 1) = 16 disposable optimizer calls (`:93-114`). Each call uses a fresh AdamW from `load_parent`, saves before and after, restores, repeats the step, and requires an identical `tree_sha256`. Independent batch arithmetic is checked to 2e-5. |
| No scientific contact | No assessment records are read, and no production fit is run (`:115-119`). |
| **Not proved** | It does not check the real corpus size, the time or memory of the full cache audit, the order file, the commit or seal flow, or offline. Those are first exercised in the scientific run. |

### A.7 Failures and recoveries

1. **Trainer versions followed the execution successions.** The trainer went through v1→v3 by changing imports only, then got a downstream copy for c201 (see A.1).
2. **The c201 collection incident.** It caused a separate downstream adaptation: the DS2 package plus the TR2 copy, an admission of the recovered collection and new freezes (`docs/engineering/cycle2_downstream_c201_adaptation_20261130.md`). The cycle-3 collection design asks for this to be designed in from the start (`docs/engineering/splendorust_cycle3_collection_design_20261206.md:593-597`).
3. **Trainer qualification attempt 01 failed with a `MemoryError`.** The system commit charge was 69.7 of 71.8 GB, with Firefox using about 23 GB and Factorio about 5 GB. Attempt 02 passed after memory was freed (`AGENT_CURRENT.md:769`). The plan has `available_ram_admission: false`, so memory is a manual pre-launch check.
4. **The training itself** passed all 11 phases on the first try, with no retries.
5. **Downstream: live stopped at its first move** because of a clock-check bug. R2 is the recovery (`AGENT_CURRENT.md:711`). That was a live problem, not a training one.

---

## B. Proposed cycle-3 route

### B.1 Route A (recommended): train through the frozen cycle-3 root

```
GL3 (outside every frozen stage, pinned by its package review)
  admission  -> picks the accepted collection (scientific or rerun) and writes the admission record
  stage      -> inventory (frozen sp.inventory) + training modes + contracts -> independent reviews -> sp.freeze_contract
  qualify    -> frozen R3.execution.run_stage(component='training', mode='qualification')
  driver     -> writes driver_request.json with 'inputs' (frozen launch.prepare_driver cannot), then runs frozen launch.request() on it
  launch     -> frozen R3 launch (detached observer + driver), from the user's Terminal tab
frozen R3 pipeline.Driver.execute -> train_all (R3/pipeline.py:210-241)
  -> R3.execution.run_stage -> worker: verify_runtime_sources -> importlib(MODULES['training']).run_mode(...)
     (R3/execution.py:26-29, 320-348)
TR3.worker.run_mode  (bridge copy of TR2 with declared edits)
```

There is no queue or coordinator. Each step is a manual command, reviewed by a person (see F9).

### B.2 What the frozen bytes force

| Forced by | Value |
|---|---|
| `R3/execution.py:28` | Package `tools.splendorust_cycle3_training_20261206`, with module `worker` |
| `R3/execution.py:344-348` | `worker.run_mode(mode, plan, inputs, folder, boundary, runtime_sources)` |
| `R3/pipeline.py:213-237` | Mode names `qualification, cache_train, audit_train, fit_r0, fit_r1, fit_audit_r0, fit_audit_r1, commit, cache_assessment, audit_assessment, offline, offline_audit`. Phase labels as in cycle 2. Input keys `training_qualification_exit`, `collection_acceptance`, `collection_acceptance_exit`, `cache_manifest`, `cache_acceptance`, `fit_result`, `records`, `commitment`, `training_cache`, `assessment_cache`, `offline_result`. |
| `R3/pipeline.py:228` | Fit ids `cycle3_r0` and `cycle3_r1` (also in `P3/cycle/plan.json`) |
| `R3/pipeline.py:212` | The driver request must carry `inputs`. `R3/launch.py:45-66` (`prepare_driver`) does not write it, and `request()` (`:19-42`) does not refuse extra keys. So GL3 writes the request itself and validates it with the frozen `request()`. |
| `R3/execution.py:96-122` | The stage is `cycle2_stage_freeze_v1` and binds both frozen cycle-3 packages at their current bytes, with no `qualification_prefix` (`R3/stage_preparation.py:46-51`). It binds an independent review, and its pinned runtime inputs include the interpreter. Extra keys are allowed. |
| `R3/execution.py:236-237` | Each phase's `(component, mode, model, seconds, cpus)` must appear exactly in `allowed_modes`. |
| `R3/pipeline.py:26-36` | Resume is collection-only. A failed training driver cannot be resumed and needs a fresh stage attempt (see F7). |
| `R3/execution.py:49-69` | Same boot, original cycle clock, and model cutoff 2026-12-25T11:26:39Z (`AGENT_CURRENT.md:4-5`). A reboot ends cycle 3. |
| `P3/cycle/plan.json` `limits.phase_seconds.training` = 172800 | The training stage cap is 48 h (it is in the approved plan). |

### B.3 Trainer TR3: bridge copies of TR2 with declared edits

The GL3 bridge works like `R3/bridge.py:300-385`:
- it pins the original sha256 of each TR2 file;
- each edit is an exact `(before, after, count)`;
- `render`, `write(base=…)` (create-only) and `verify(base=…)`, which refuses undeclared modules and pins the modules imported unchanged.

The internal `cycle2_*` schema labels stay unchanged, as in cycle-3 design 7.4.

| TR2 module | TR3 module | Declared edits (TR2 line numbers) |
|---|---|---|
| `__init__.py` | same | Docstring: "larger_r0" → "cycle2_r0" (cosmetic; optional) |
| `common.py` | same | `:12` PACKAGE → TR3.<br>`:13` STUDY → `splendorust_cycle3_20261206_v1` (the plan's `study_id`; it feeds the order key).<br>`:14` OUTPUT → `outputs/splendorust_cycle3_training_20261206_01`.<br>`:15` PREPARATION → `P3/training`.<br>`:16-17` FIT_IDS, SEEDS → `cycle3_r0/r1`, `202612061/202612062`.<br>`:21-27` PARENT_WEIGHTS b1cfd8a0…; PARENT_MANIFEST = 7111 `checkpoint_manifest.json` (8e7d7584…); PARENT_CHECKPOINT = 7111 `checkpoint.pt` (57,480,552 B, 71670d7e…); PARENT_EXPORT = bbe30d7e… (path = the implementation plan's `teacher.export_manifest`; the builder confirms the hash).<br>Add PARENT_COMMITMENT (0c667954…) and ADOPTION (0be3dc5a…).<br>`:107-117` `validate_plan` for `cycle3_plan_v1`: identity; teacher `cycle2_r0`/b1cfd8a0 with the same checkpoint and export; `training.{games 4096, assessment_games 256, fit_ids, seeds, recipe, parent 'cycle2_r0', parent_weights_sha256, initialization}`; `assessment.{models, bootstrap_draws 20000, bootstrap_seed 202612063}`; `adoption == ADOPTION`.<br>IDENTITY, EF8A_ANCHOR, MODEL_SOURCE_SHA, PARAMETERS and RECIPE are unchanged (`P3/cycle/plan.json` keeps the recipe verbatim). |
| `corpus.py` | same | `:11` → `from tools.splendorust_cycle3_collection_20261206 import data as source, schedule` (C3 `data.py` is byte-identical to the cycle-2 v3 copy, fbf9d2ba…).<br>`:18` → `from tools.splendorust_cycle3_20261206.execution import validate_exit`.<br>`:36` teacher `'larger_r0'` → `'cycle2_r0'`. The status stays `accepted_cycle2_collection`, which C3 still writes. |
| `fit.py` | same | Keep `:16` (the live4096 `parent_export` is still the EF8A route used by offline) and add `from tools.splendorust_cycle2_live_recovery_20261201 import checkpoint as parent_source`.<br>`:45` → `parent_source.source_model_bytes('cycle2_r0', c.PARENT_COMMITMENT, boundary=boundary)`.<br>`:46-47` → require `manifest['source_checkpoint']==c.PARENT_CHECKPOINT`, `manifest['source_manifest']==c.PARENT_MANIFEST` and weights == PARENT_WEIGHTS.<br>`:102,114` initialization → `adopted_cycle2_r0_model_only_fresh_AdamW_and_seeded_RNG`. |
| `offline.py` | same | `:13` MODEL_IDS → `('cycle2_r0', *FIT_IDS, 'EF8A_anchor')` (the plan's order).<br>`:36` `'cycle2_r0'` → `fit.load_parent`.<br>`:82,85,104,173,187,204` reference `'larger_r0'` → `'cycle2_r0'`.<br>`:125-128` split `saved_state`: EF8A keeps `fit.parent_export.source_model_bytes('parent')`; `cycle2_r0` uses `fit.parent_source.source_model_bytes('cycle2_r0', c.PARENT_COMMITMENT)`.<br>`:69,71,143` bootstrap seed 202611251 → 202612063. |
| `qualification.py` | same | `:8` → the C3 `data`/`schedule` import.<br>`:13` → `R3.execution.validate_exit`. |
| `seal.py` | same | `:19` → `from tools.splendorust_cycle3_20261206.execution import validate_exit`.<br>`:44` teacher → `'cycle2_r0'`. |
| `worker.py` | same | `:44,48` `'cycle2_'` → `'cycle3_'`.<br>`:64` → `from tools.splendorust_cycle3_20261206.execution import worker`. |
| `tests/test_training.py` | TR3 tests | The same ~40 tests under the same declared edits, plus D. |

Before rendering, the builder re-greps TR2 for `larger_r0`, `cycle2_`, `2026110`, `2026112` and `splendorust_(cycle2|live4096|training4096)`. Every hit must be either edited or listed as deliberately kept (the `cycle2_*` schema labels; the EF8A route through live4096).

### B.4 Parent route

The parent is `cycle2_r0`, identified as a corrected-rules warm start.

- **Route.** `R2.checkpoint.source_model_bytes('cycle2_r0', commitment)` (`R2/checkpoint.py:31-67`):
  - it validates the cycle-2 commitment through TR2 `seal`;
  - it checks the endpoint metadata (fit id, final step, parent larger_r0);
  - it reads the model tensors from the committed zip, hash by hash, without `torch.load`.
  - Then `fit.load_parent` builds the model and checks `state_digest == b1cfd8a0` (`TR2/fit.py:48-53`).
- **Why this route.**
  - R2 is already hash-pinned by the R3 bridge and is a seed of every cycle-3 stage (`R3/stage_preparation.py:31,59`), so the route adds no new sources.
  - It accepts `cycle2_r0` (`R2/common.py:17`).
  - The cycle-3 teacher was loaded from the same committed bytes, through R2's export route. A test (D) also runs `R2.candidate_sources(PARENT_EXPORT)` to show that export bytes equal source bytes, so parent equals teacher.
- **Metadata.** It records the warm start's hash and its lineage `cycle2_r0 ← larger_r0` (policy `docs/engineering/future_training_rules_20261021.md:71-73`).

### B.5 Values that change

| Value | Cycle 2 | Cycle 3 | Source |
|---|---|---|---|
| Plan | `cycle2_plan_v1` | `cycle3_plan_v1`, `P3/cycle/plan.json` (32768a6a…) | plan |
| Study id (order key) | `splendorust_cycle2_20261125_v1` | `splendorust_cycle3_20261206_v1` | plan |
| Fit ids / seeds | cycle2_r0/r1; 202611071/2 | cycle3_r0/r1; 202612061/2 | plan; design 3.3 |
| Parent | larger_r0, 1965afb0… | cycle2_r0, b1cfd8a0… | plan, adoption |
| Teacher check in corpus/seal | larger_r0 | cycle2_r0 | C3 implementation plan |
| Offline models | larger_r0, r0, r1, EF8A | cycle2_r0, cycle3_r0, cycle3_r1, EF8A_anchor | plan `assessment.models` |
| Bootstrap seed | 202611251 | 202612063 | plan |
| Collector / loader | cycle-2 collection v3 | C3 (same `data.py` bytes) | |
| Exit validator | `execution_v4` / DS2 `training_execution` | `R3.execution` | |
| Output / preparation roots | `outputs/..._cycle2_training_20261125_01`, `P2/training` | `outputs/splendorust_cycle3_training_20261206_01`, `P3/training` | new |
| Recipe, caps, CPUs, RSS limits | (A.3) | **unchanged** | plan `limits` |

### B.6 GL3 modules (new code)

| Module | Job |
|---|---|
| `bridge.py` | Renders and verifies TR3 (B.3). It pins the R3, C3, RR3, R2 and guard bytes that GL3 relies on, and refuses if any changed. |
| `admission.py` | Picks the collection to train on and writes `P3/training/admission01/admission.json`, binding `collection_acceptance`, `collection_acceptance_exit`, the self-check, the closeout and the chain. Three cases:<br>(a) **Scientific:** `P3/collection/scientific_driver01` (or its resume chain), with its `collection_check.json` (`cycle3_collection_scientific_self_check_v1`, `R3/collection_stage.py:~350-365`) and the closeout `P3/reviews/collection_scientific_closeout01.json`.<br>(b) **Rerun:** `P3/collection/scientific_rerun_NN`, with its `collection_check.json` (`cycle3_collection_rerun_self_check_v1`, `RR3/cli.py:~186-193`) and the closeout `P3/reviews/collection_rerun_NN_closeout.json`. Review N1's notes are added as checks: the chain must start at `scientific_driver01`, and audit K must come from `G3/amended_rerun_NN`.<br>(c) Refuse anything else.<br>In all cases it requires the C3 acceptance status `accepted_cycle2_collection`, 4,096 training and 256 assessment games, teacher `cycle2_r0`/b1cfd8a0, and the identity. Which rerun package version is used is decided from what the rerun stage binds (F8). |
| `stage.py` | Builds the inventory with the frozen `sp.inventory(plan_item)` and requires `unresolved_module_strings == []`. The training worker string must now resolve to TR3, and its whole closure must be bound.<br>Training modes copy the 12 rows of the cycle-2 freeze exactly (model modes on CPU 0, others on CPU 8, 14400 s for qualification, 43200 s otherwise).<br>Two contracts, differing only in `purpose`, `stage_seconds` (43200 vs 172800), `driver_operations` ([] vs ['training']) and the review: both bind the same `implementation_plan`, which reuses `P3/collection/prepared01/effective/implementation_plan.json` if TR3's `validate_plan` accepts it (F13). Extra bound keys: `training_package_review` and `collection_admission`.<br>A training output-path check, covering root-written paths (`sp.root_publishable`) and trainer-written paths (TR3 `common.destination`), as the R1 lesson requires.<br>Freezing goes through the frozen `sp.freeze_contract`. |
| `request.py` | Writes the training driver request: `prepare_driver`'s fields plus `inputs`. It refuses unless:<br>• the qualification exit passed, is `training/qualification` under this qualification freeze, and has its independent closeout;<br>• the qualification and scientific stages have equal `implementation_plan`, `sources`, `runtime_inputs` and `runtime_rebindings` (cycle 2's `queue.qualified_trainer`, which frozen `train_all` lacks);<br>• the admission and its closeout are valid.<br>It then calls frozen `launch.request(item)`. |
| `cli.py` | `preflight` (memory, disk, boot, clocks, no TR3 rendered too early), `render`, `verify`, `admit`, `prepare`, `freeze`, `qualify`, `request`, `launch`, `accept` (training self-check, the analogue of `accept_scientific`) and `status`. |
| `same_training.py` | Optional engineering check (C.2 step 5). It is not evidence and not part of any stage. |
| `tests/` | See D. |

### B.7 Build-order hazard: when TR3 may exist on disk

- **How sources get bound.**
  - `sp.source_closure` (`R3/stage_preparation.py:73-110`) follows any string constant that names a module (`:101-105`). `R3/execution.py:28` names the TR3 worker.
  - `RR3/rerun.py:474-478` seeds its closure with RR3, which imports `R3.execution`.
  - So once TR3 exists, any rerun stage built afterwards binds TR3's bytes. `check_stage(recompute=True)` (`:506-509`) also recomputes that closure at diagnose, prepare, freeze, driver request and admission.
- **The failure modes.**
  - If TR3 appears after a rerun stage is frozen, the recompute differs and the rerun refuses.
  - If TR3 is edited after being bound, `validate_stage` fails.
  - Note that `tools` has no `__init__.py`; it is a namespace package.
- **Rule.** Do not create `T/splendorust_cycle3_training_20261206/` until:
  - the collection's final acceptance (scientific or rerun) and its closeout are written;
  - no rerun is pending.
- **Until then:**
  - GL3 is built and tested under its own name. No frozen file names it, so no frozen closure reaches it.
  - TR3 is rendered only into temporary roots, with `bridge.write(base=tmp)` and then `sys.path` or namespace import from tmp.
  - Tests run with `-B`, `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`, so no `__pycache__` or `.pytest_cache` ends up under `tools`.
- **Unverified point.** Whether `accept_scientific` recomputes any closure is unchecked. The rule above avoids depending on it.

### B.8 Remaining differences from cycle 2 (accepted, each in F)

1. **No 60 s clean-exit wait or 30 s cleanup floor** (DS2 `training_execution`/`cleanup.py`). R3 calls `custody.empty_proof(forced=False)` only after the worker has exited with code 0 (`R3/execution.py:264-278`). The trainer starts no child processes, so the shorter wait carries little risk, and the cycle-3 collection already runs on this executor.
2. **The frozen `train_all` does not check that the qualified stage equals the scientific stage**, so GL3's `request.py` does (B.6). It is re-checked at `accept`.
3. **No automatic chaining to live**: it was a coordinator feature and is out of scope.

### B.9 Route B (not recommended)

Route B would copy DS2's executor and driver (cycle-2 style), with a cycle-3 training executor that names TR3.
- **Costs:** more new code, a second executor next to the frozen one, and loss of the property that "every cycle-3 stage runs on the frozen root" (which the collection already qualifies). It still needs the same TR3 package.
- **Benefit:** only the 60 s exit wait.

---

## C. Qualification plan

### C.1 During the collection (now until about 10 Dec)

Do no executable training work on real artifacts. Allowed:
- write GL3 and its bridge declarations;
- render TR3 into temporary roots only;
- run model-free tests (D, items marked "now") at low priority on the spare CPUs 1, 3, 5, 7, 9–11;
- use no torch import where avoidable, keep RSS under about 1 GB, and do no hashing of the full runtime inventory (`FreshContentEpoch` over about 1,278 runtime files is heavy I/O).

Then an independent package review records every GL3 file hash and the rendered TR3 hashes, using RR3's pinning model (`docs/engineering/splendorust_cycle3_collection_design_20261206.md:630-636`). After the review, neither package is edited without a new review.

### C.2 After the final collection acceptance and closeout

| # | Step | CPU | Time (est.) | Output |
|---|---|---|---|---|
| 1 | `preflight` (see C.4) | — | min | record |
| 2 | `render` TR3 into the repo; `verify`; re-run TR3 and GL3 tests against the real path | spare | ~0.5 h | bridge verify record |
| 3 | `admit` the collection (B.6) | 8 | min | `P3/training/admission01/` |
| 4 | Inventory and contracts; independent review; freeze the qualification stage | — | 1–2 h | `P3/training/qualification_freeze01.json` |
| 5 | (Optional, recommended, F4) **Same-training check**: TR3 numerics with cycle-2 constants bound in a qualification-only harness, on cycle 2's saved cache.<br>(a) Rebuild cycle 2's `order.u32le` for `cycle2_r0`; it must be byte-equal.<br>(b) Restore cycle-2 checkpoint 7110, replay update 7111 and require equality with `updates/007111.json` and the 7111 `tree_sha256`.<br>It calls `verify_runtime_sources()` first (AGENTS.md: "including fit-only jobs") and writes only to its own scratch/`P3/training/same_training01` folder. | 0 | ~0.5 h, ~2.5 GB | record |
| 6 | Owned trainer qualification: `R3.execution.run_stage(component='training', mode='qualification')`. Inputs:<br>• `collection_qualification_exit` = `P3/collection/actual_qualification01/phases/counterexamples/observed_exit.json` (passed);<br>• `engineering_games` = `G3/engineering01/cell/games/engineering_000{0..3}/game.json` with the specs of `C3.schedule.engineering()` (`schedule.py:23`). | 0 | ~1 min, < 1 GB | `P3/training/actual_qualification01/` |
| 7 | Independent qualification closeout | — | ~0.5 h | `P3/reviews/training_qualification01_closeout.json` |
| 8 | Scientific contract; independent review; freeze | — | ~1 h | `P3/training/scientific_freeze01.json` |
| 9 | `request` and `launch` from the user's Terminal tab | 12–19 | min | `P3/training/scientific_driver01/` |
| 10 | Training, 11 phases | 0 / 8 | ~9–10 h if the corpus is about as large as cycle 2's (unverified until acceptance) | driver result |
| 11 | `accept` and the independent training closeout | — | ~1 h | `P3/training/training_check.json`, `P3/reviews/training_scientific_closeout01.json` |

### C.3 Policy end-to-end counterexamples (`docs/engineering/future_training_rules_20261021.md:47-54`)

| Required | Where it is checked in this route |
|---|---|
| Six corrected faces; noble after a non-purchase; several eligible nobles; noble-triggered final round; gold payment and returns; private reserve reconstruction | In the collector's actual counterexamples (C3 qualification, `passed_actual_collector_counterexamples`). They are replayed by TR3 `qualification.structural_cache` through `qualify_captured_rows`, and the result must equal the collector's proof. |
| Corrected costs and legality in the **encoded training batch** | `structural_cache` compares the production writer, mmap, index and `collate` output with the collector's `collate_arrays`. `engineering_cache` checks each `Dataset.collate` batch against the source rows. |
| Old or missing identity, mismatched hashes, historical reconstruction rejected | The `qualify_captured_rows` rejection cases (the same set as the collector's), plus IDENTITY checks in the cache manifest and checkpoint metadata. |
| `verify_runtime_sources()` at startup of every worker | `R3/execution.py:337` passes the result into `run_mode`, and TR3 `worker.py:20` requires it to equal `SOURCE_HASHES`. The same-training script calls it too. |
| The selected entry point itself passes (not just a helper) | Step 6 runs the actual TR3 worker under the actual R3 executor and the frozen qualification stage. |

### C.4 Pre-launch checks (`preflight`, repeated before steps 6 and 9)

- **Same boot** as the cycle clock.
- **Time before the model cutoff:** at least 48 h, and at least stage time plus 168 h for live (see C.5).
- **Memory:** the system commit charge has at least 12 GB headroom, and Firefox and Factorio are closed. Attempt 01 in cycle 2 failed with a `MemoryError`, and `available_ram_admission` is false.
- **Disk:** free space of at least `final_reserve` 16 GiB + about 6 GB for training + the live estimate. Cycle 2 noted that live needed about 42–53 GB (`AGENT_CURRENT.md:777`); the live team confirms.
- **CPUs 0 and 8 are idle:** no collection, rerun or audit process is left.
- **Clean tree:** the TR3, GL3, R3, C3, RR3 and R2 bytes are unchanged against their reviews.
- **Coordinator database:** never open any `coordinator.sqlite`.

### C.5 Timeline and slack

- **Expected path.** The collection is expected to end about Thu 10 Dec at 08:40 Paris (`AGENT_CURRENT.md`, a forecast). Then:
  - C.2 steps 1–9 take about 4–7 h;
  - training takes about 9–10 h;
  - the closeout takes about 1 h.
  - An accepted training result is therefore likely by about 11 Dec, if no rerun is needed.
- **Worst case, each stage at its cap.** The collection driver's phase clock ends 2026-12-15T19:21:17Z (`P3/collection/scientific_driver01/phase_clock.json`). Adding 48 h of training and 168 h of live gives 2026-12-24T19:21Z, against a model ceiling of 2026-12-25T11:26:39Z: **about 16 h of slack** before gaps between stages.
- **Discrepancy.** The reviewer note says about 23 h (`AGENT_CURRENT.md:31`); which assumption differs is unverified (F12).
- **Latest live start.** For 168 h of live inside the ceiling, live must start by 2026-12-18T11:26Z.

---

## D. Tests for the builder

"Now" means model-free and safe to run during the collection. "After" needs real artifacts, torch, or TR3 at its real path.

| # | Test | When |
|---|---|---|
| D1 | Bridge: every TR2 original matches its pinned sha256; every edit site is present exactly `count` times; `render` is deterministic; `write(base=tmp)` is create-only; `verify(base=tmp)` refuses an undeclared module, a changed byte or a changed imported-unchanged pin | now |
| D2 | Re-grep the rendered TR3 for `larger_r0`, `cycle2_r`, `202611`, `execution_v4`, `splendorust_cycle2_downstream`, `cycle2_collection`. Only allowlisted hits (schema labels, the EF8A route) may remain | now |
| D3 | TR3 `validate_plan` accepts the real `P3/cycle/plan.json` and the chosen implementation plan, and refuses a one-field mutation of each checked field (fit id, seed, recipe key, parent, bootstrap seed, model list, adoption, identity) | now (small JSON) |
| D4 | `fit_identity` / `dimensions`: seeds 202612061/2; `ceil(N/32)` steps; final batch; retained {0, steps−1, steps}; edge cases N = 1, 32, 33 | now |
| D5 | Order key uses the cycle-3 STUDY: a synthetic index gives a different permutation from cycle 2's constants, and the same one on repeat | now (no torch) |
| D6 | Import closure of rendered TR3 (in tmp): it imports C3 `data`/`schedule` and `R3.execution`, never `execution_v4`, DS2 or the cycle-2 collector. With TR3 present in tmp, `sp.source_closure` over R3 seeds has no unresolved strings | now |
| D7 | Admission, with synthetic records: accepts the scientific case, the resumed scientific chain and the rerun case. Refuses a missing or failed closeout; a rerun chain not starting at `scientific_driver01`; audit K not from `amended_rerun_NN`; the wrong teacher; the wrong counts; a self-check schema mismatch; a `collection_acceptance` from a qualification or fixture | now |
| D8 | Stage contracts: 12 modes exactly as cycle 2; qualification and scientific differ only in the four allowed fields; `unresolved_module_strings` must be empty; the output-path check refuses an OUTPUT or PREPARATION outside the allowlists (R1 lesson) | now (stand-in inventory) |
| D9 | Request writer: the output passes frozen `launch.request` (with a stand-in `validate_stage` and clock, as in the RR3 tests). Refuses a stage mismatch, a qualification under another freeze, a non-`qualification` mode, a failed qualification, a missing closeout or missing input keys | now (stand-ins) |
| D10 | Rendering-order guard: `preflight` and `render` refuse while the collection is unaccepted, a rerun is pending, or `T/splendorust_cycle3_training_20261206` already exists with other bytes | now |
| D11 | Worker guard: `run_mode` refuses runtime sources that are not equal to `SOURCE_HASHES`, the wrong CPU affinity for model modes, and fit ids other than `cycle3_*` | now (stub boundary) |
| D12 | Seal: refuses a fit or commit after `assessment_opened.json`; the assessment modes need a release from the matching commitment (the cycle-2 tests, re-pointed) | now |
| D13 | Copies of TR2's ~40 tests under the same declared edits | now, where model-free; the rest after |
| D14 | Parent loader on real bytes: `load_parent` gives b1cfd8a0 with the right group digests; `R2.candidate_sources(PARENT_EXPORT)` shows export bytes equal source bytes; refuses a tampered commitment or manifest | after (torch, about 1 GB) |
| D15 | Offline helpers with synthetic predictions: the reference is `cycle2_r0`, the bootstrap uses seed 202612063 with 20,000 draws, and drift against both anchors works | now (no model) |
| D16 | The same-training check (C.2 step 5) | after |
| D17 | Owned qualification (C.2 step 6) | after |

---

## E. Interface to the later live stage (not designed here)

**Training hands over:**
- the commitment `.../commit_both_models/worker/all_models_committed.json` and its exit;
- for `cycle3_r0` and `cycle3_r1`: checkpoint manifests, endpoint metadata, last-update replays and fit audits;
- the driver's `observed_driver_exit.json` and `driver_result.json`;
- `P3/training/training_check.json` and the training closeout;
- offline results and audit (descriptive only; plan `assessment.live_launch_selection_gate: false`);
- the `assessment_opened.json` marker;
- the admission record (which collection was used).

**Fixed by the plan:** `live_checkpoint_bindings_fixed_after_training_commit`. There is no promotion and no checkpoint selection; `train_all` returns `automatic_promotion=False` (`R3/pipeline.py:239-241`).

**Notes for the live designers:**
- R2's `checkpoint.py` cannot load cycle-3 endpoints: `MODEL_IDS` lists only larger_r0, cycle2_r0 and cycle2_r1, and `endpoint_metadata` validates against cycle-2 trainer constants (`R2/checkpoint.py:22-28`; `R2/common.py:17`). Live needs a declared-edit copy: TR3 imports, the model ids, and the reference branch pointed at `cycle2_r0` through R2.
- Live inherits the same boot and cycle clock. It must start by 2026-12-18T11:26Z for 168 h, and earlier to allow its own closeout.

---

## F. Open questions and decisions for the user

| # | Question | Recommendation |
|---|---|---|
| F1 | Route A (frozen R3 root plus GL3 glue) or Route B (a cycle-2-style executor copy)? | **A.** Less new code; the same executor as the running collection. |
| F2 | Accept R3's shorter exit handling (no 60 s wait or 30 s cleanup floor)? | **Accept, and record it in the contract review.** The check runs only after a clean exit and the trainer starts no child processes. |
| F3 | When may TR3 exist at its forced path? | **Only after the final collection acceptance and closeout with no rerun pending** (B.7). Build and test in temporary roots until then. |
| F4 | Run the same-training check (C.2 step 5)? | **Yes.** About 30 min on CPU 0, and it proves that the declared edits left the cycle-2 numerics bit-identical. It is optional: the owned qualification alone meets the policy. |
| F5 | Parent route? | **R2 `source_model_bytes('cycle2_r0', commitment)`**, plus a test that the export equals the source (B.4). |
| F6 | Keep the internal `cycle2_*` schema labels? | **Yes**, as cycle-3 design 7.4 does. Renaming them would multiply edit sites without any safety gain. |
| F7 | If training fails: before the seal opens, use a new stage attempt (no resume exists). After `assessment_opened.json`, TR3 refuses to refit. | Pre-seal: a fresh driver attempt under the same freeze, after a reviewed diagnosis. Post-seal: **stop for a user decision**, because any refit after opening needs a reviewed amendment. No recovery is designed in advance. |
| F8 | Which rerun package version (RR3 v1 or the planned v2) must admission accept? | **Decide from the rerun stage's bound sources**, and accept only versions that have an independent package review. |
| F9 | Launch manually or through a waiting queue? | **Manual, from the Terminal tab.** The collection end time and the need for a rerun are uncertain, and a queue would add code, a long-lived waiter and a database. |
| F10 | Pre-launch memory and disk (C.4) | Close Firefox and Factorio before steps 6 and 9; check commit headroom and disk; confirm the live disk estimate before training starts. |
| F11 | Stage and phase caps | **Keep 48 h for the stage (it is in the plan) and 12 h per phase**, as in cycle 2. Expected use is about 10 h. |
| F12 | Slack: about 16 h by my arithmetic (C.5) against about 23 h in the reviewer note | Ask the reviewer which assumption differs. Either way, do not start a rerun after about 13 Dec without re-computing the slack. |
| F13 | Training implementation plan: reuse `P3/collection/prepared01/effective/implementation_plan.json`, or build a training-only one (cycle 2 had a separate `P2/downstream_c201_01/training/implementation_plan.json`)? | **Reuse it if TR3 `validate_plan` accepts it.** It is the reviewed scientific plan plus collection detail, so it adds no new artifact. Otherwise build one with the frozen `effective_plan` preserve rule. |
| F14 | TR3 OUTPUT root: a separate `outputs/splendorust_cycle3_training_20261206_01`, as in cycle 2, or under `P3/training`? | **Separate**, mirroring cycle 2. Only the trainer writes there, and GL3's output-path check covers it. |

---

## G. Decisions and build rules (A0 session, 6 December 2026)

### G.1 Decisions on F

| # | Decision |
|---|---|
| F1 | Route A. |
| F2 | Accept; the training contract review records it. |
| F3 | As recommended. Checked: the RUNNING scientific stage is not affected by a new folder. At run time `R3.execution.validate_stage` calls `require_candidate_sources`, which compares only the modules of the two frozen packages (`R3/stage_preparation.py:38-51`); the closure is computed only at prepare (`:143`). The hazard is a rerun stage, which recomputes its closure (B.7). |
| F4 | Yes, after the collection acceptance (about 30 min, CPU 0). |
| F5 | R2 route. |
| F6 | Keep the `cycle2_*` schema labels. |
| F7 | As recommended. No recovery is designed in advance; a post-seal failure goes to the user. |
| F8 | Admission accepts only rerun package versions with an independent package review record: v1 = `P3/reviews/rerun_package01.json` (83f6564d…); a v2 only after its own review. The version is read from the rerun stage's bound sources. |
| F9 | Manual launch from the user's Terminal tab. |
| F10 | `preflight` refuses with less than 12 GB commit headroom; the user closes Firefox and other heavy apps before steps 6 and 9. Disk: the 131 GiB cycle-3 need measured on 5 December already includes training and live; `preflight` checks free space against `final_reserve` + training + the live estimate. |
| F11 | Keep 48 h for the stage and 12 h per phase. |
| F12 | Resolved: the reviewer's ~23 h was computed before the launch, from the cycle-clock start (12:26 +01:00). The scientific driver started at 20:21, about 7.9 h later, which gives the draft's ~16 h. Both are right for their start times. Expected use is far below the caps (collection about 84 h of 216 h). |
| F13 | Reuse the collection's implementation plan if TR3 `validate_plan` accepts it. |
| F14 | Separate root `outputs/splendorust_cycle3_training_20261206_01`, covered by the output-path check. Checked: `R3.execution`'s `Boundary` is a clock/release boundary, not a path allowlist (`R3/execution.py:246,332`); `R3.common.publish` allows only `P3/cycle`, `P3` and `G3` (`R3/common.py:48-50`), so every root-written path (driver and phase folders) must lie under `P3/training`. |

### G.2 Build rules while the collection runs

- **GL3 name:** `T/splendorust_cycle3_training_stage_20261206`. No frozen cycle-3 byte names it (grep, 6 December).
- **TR3** is rendered only into temporary roots. Nothing creates `T/splendorust_cycle3_training_20261206` before the
  final collection acceptance and closeout with no rerun pending (D10 guards it).
- **Tests:** `-B`, `PYTHONDONTWRITEBYTECODE=1`, `-p no:cacheprovider`, `--basetemp` under the session scratch folder.
  One test process at a time, pinned to CPUs 10-11 at below-normal priority (the collection uses 0/2/4/6, 8 and 12-19;
  1/3/5/7/9 are hyper-thread siblings of busy cores). Keep RSS under about 1.5 GB. No GPU (`CUDA_VISIBLE_DEVICES`
  empty). No package installs. Never open a `coordinator.sqlite`. No hashing of the full runtime inventory. Read only
  small JSON files by path; the only game files read are the 4 engineering games under `G3/engineering01`.
- Items marked "after" in D wait for the collection acceptance.
- **Package review:** after the build, an independent review records every GL3 file hash and the rendered TR3 hashes.
  Neither is edited after the review without a new review.
