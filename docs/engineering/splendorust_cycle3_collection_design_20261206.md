# Cycle-3 collection: design of the new versioned packages

6 December 2026. **Design for building and testing only.**
- Approved plan: `docs/strategy/splendorust_third_learning_cycle_20261204.md` (approved text sha256
  `c7ed5490dbf8e06c6953e759b25828c6ecdb6b5951db24f3d6fbe4e1a266f6e1`).
- The user's yes to this collection plan: "Yes, go" (6 December, A0 session).
- This note covers new code, tests and one 4-game engineering run.
- It does **not** authorize the scientific collection launch. That needs an independent review, a source freeze and the user's go.
- No frozen package, stage, evidence or bound document is edited.

Abbreviations:
- `T` = `tools`.
- `PREP2` = `outputs/splendorust_cycle2_preparation_20261125_01`.
- `PREP3` = `outputs/splendorust_cycle3_preparation_20261206_01` (new).

## 1. What cycle 3 collects

| Item | Value |
|---|---|
| Games | 4,096 training, 128 validation, 128 offline (the 256 sealed held-out games), 4 engineering. Same splits as cycle 2. |
| Players | cycle2_r0 in both seats. |
| Recipe | Unchanged: 512 simulations, three worlds, cpuct, 120 s per move, precision, network. |

**Teacher identity.**
- Bound to `outputs/splendorust_cycle2_adoption_20261204_01/adoption.json` (sha256 `0be3dc5a…`), tensor digest `b1cfd8a0…`.
- Export: `PREP2/live/downstream_c201_01/prepared/effective/checkpoints/cycle2_r0/<digest>/`.
- **Not** `prepared_clone03/.../cycle2_r0/1965afb0…`: that folder holds larger_r0's weights.

**Corrected rules** (`docs/engineering/future_training_rules_20261021.md`): same as cycle 2.
- The ruleset identity is bound in the plan and checked against the guard.
- `verify_runtime_sources()` runs at startup in every worker, and each lane and service saves its receipt.
- Data contract `corrected_training_data_v1`.

## 2. Packaging

There are two new packages. Both cycle-2 packages have a `common.py` imported relatively, so they cannot share one.

| New package | Built from |
|---|---|
| `T/splendorust_cycle3_20261206/` (root orchestration) | `T/splendorust_cycle2_20261125/` |
| `T/splendorust_cycle3_collection_20261206/` (collector) | `T/splendorust_cycle2_collection_20261125_v3/` and its base schedule |

**Method: declared-edit copies.** This is the pattern of the accepted R2 live route,
`T/splendorust_cycle2_live_recovery_20261201/recovery_bridge.py`. A `bridge.py` in the root package:
- pins the sha256 of every frozen original and lists, per file, the exact text replacements with their exact counts;
- `render()` refuses any original whose hash differs or whose replacement count differs, and keeps line endings;
- `write()` only creates missing copies, never overwrites;
- `verify()` checks that every copy equals `render(original)` and that no undeclared top-level module exists;
- the `verify()` output is saved and bound in the stage, like `recovery_source_bridge.json` in R2.

**Child processes apply nothing at startup.** Their command lines and module tables name the cycle-3
packages, and relative imports inside the copies bind to cycle-3 modules.

**Why not a startup swap (as A0's tests did):**
- spawn children re-run the stage worker's `-m` module as `__mp_main__`, and that module's command string is hard-coded and re-checked;
- many cycle-specific values (allowlists, cell roots, CPU lists) are literals inside function bodies.

**Imported unchanged (frozen, hash-bound):**
- `T/splendorust_future_pause_20261122` receipts, support and service (used as base classes);
- `T/splendorust_collection4096_resume_20261118_v2/ownership.py`, `_WindowsJob`, `child_environment`;
- `phased_verification`, `T/future_training_rules_20261021.py`, topology;
- `T/splendorust_cycle2_downstream_20261129/database.py` as the database (see c157).

**Module table:**

| Cycle-2 module | Cycle-3 module | Edits (summary) |
|---|---|---|
| root `common.py` | root `common.py` | output roots, publish allowlist, teacher and parent identity, adoption binding |
| `execution_v4.py` | `execution.py` | module table and worker command, cycle-clock path, custody import |
| `launch_v4.py` | `launch.py` | observer module string, custody import |
| `pipeline_v4.py` | `pipeline.py` | literal roots, training identity |
| `audit_cache_v4.py` | `audit_cache.py` | none (byte-identical) |
| collector `common.py` | collector `common.py` | teacher, weights, roots |
| `schedule.py` (base, imported by v3) | `schedule.py` | new domain, purpose and schema strings |
| `service.py` | `service.py` | cycle-3 custody (c137, c201) |
| `control.py` | `control.py` | database import (c157), member listing (c137) |
| `collector.py` | `collector.py` | database import (c157) |
| `owner.py` | `owner.py` | `validate_exit` from cycle-3 `execution` (cycle 2's points back to the cycle-2 executor) |
| `adapters.py` | `adapters.py` | teacher loader (see 3.4) |
| `audit.py`, `replay.py` | same names | package names only |
| `data.py`, `qualification.py` | same names | none (byte-identical) |

**New code:**
- `custody.py` (c137 and c201);
- `stage_preparation.py`, `reservation.py`, `plan.py`;
- a teacher loader;
- a cycle-clock writer;
- `tests/`.

**Not copied:** cycle 2's recovery modules (`*_20261128.py`, `*_20261129.py`, `*_c201.py`).

## 3. Values that change

### 3.1 Output roots
- `PREP3` holds preparation, stages, reviews and drivers. The cycle output root is placed under `PREP3`, as in the R2 recovery, because R1 failed when an output folder lay outside the publisher's boundary.
- Game data goes to `outputs/splendorust_cycle3_collection_20261206_01`.
- The publish allowlist names exactly these roots. A test before the freeze runs every path the stage will write through the publisher and must pass.

### 3.2 Game seeds
- New domains:
  - collection `splendorust_cycle3_collection_20261206_v1`;
  - live `splendorust_cycle3_live_20261206_v1`.
- **The reservation scan now includes cycle 2's roots.** Cycle 2 excluded its own roots, which made sense then. It excludes only cycle 3's own new roots.
- Collection and live seeds must not collide with each other or with any registered seed. The registered-glob JSONs were all kept by the 5 December cleanup.
- `binding.json` is written by `reservation.py`. In cycle 2 no tool wrote it.
- The live reference is cycle2_r0. Cycle 2 hard-coded `'larger_r0'` in `reservation.py`.

### 3.3 Training seeds
- **202612061 and 202612062.** Cycle 2 reused cycle 1's 202611071 and 202611072, while the plan asks for new seeds. These values appear nowhere in `T`.
- New fit identifiers. The parent is cycle2_r0's exact weights, with fresh optimizer state.
- They are written into the cycle-3 `plan.json`, which the collection freeze binds, so they are registered before collection.

### 3.4 Teacher loader
- The frozen `T/splendorust_live4096_resume3_20261123/checkpoint.py` accepts only parent, larger_r0 and larger_r1 (`WEIGHTS`), so it refuses cycle2_r0.
- The cycle-3 loader binds the adoption record and loads cycle2_r0 through the same evaluation route as cycle 2's collector, so only the weights differ.
- **To be confirmed during the build:** the cycle2_r0 export is in the format the collector's native adapter loads. R2 played cycle2_r0 through `T/splendorust_cycle2_live_recovery_20261201/checkpoint.py`.

### 3.5 Clocks
- Collection stage clock: 216 h, as in cycle 2.
- `cycle_clock.json`, with the 21-day overall and 19-day model ceilings and the same-boot identity, is written by a cycle-3 tool when the launch is prepared. No writer existed in cycle 2's package.

### 3.6 CPUs
Unchanged, on the same machine:

| Work | CPUs |
|---|---|
| Observer and collection workers | 12–19 |
| Lanes | 12–15 |
| Decision services | 0/2/4/6 |
| Audit | 8 |

`topology.py` asserts these.

### 3.7 Runtime inventory
- The inherited runtime inputs are re-hashed, as in cycle 2: interpreter, native binary and libraries listed in `outputs/splendorust_live4096_resume3_20261123_01/freeze.json`.
- Drift is recorded as `runtime_rebindings`.

## 4. The three fixes

### 4.1 c137: the Job member list changes while it is read
- **Today:** `ownership.Kernel.members` (`ownership.py:60-75`) makes 8 immediate retries and then fails.
  - Both custody kernels inherit it.
  - Call sites: `future_pause/service.py:62,91`, `v3/service.py:63,92`, `control.py:115`.
  - Processes: observer, driver, stage worker, lane workers.
  - Cycle 2's fix (`T/splendorust_cycle2_recovery_20261128/job_snapshot.py`, 0.5 s bound) reached the outer observers only.
- **Cycle 3:** `custody.BoundedKernel.members` reads the list until two consecutive reads agree, pausing 20 ms between reads, for at most 5 s.
  - If no two consecutive reads agree within 5 s, it fails as before (fail-closed).
  - It returns the same type. Each read's count and process ids are kept for diagnosis.
- **Reach:** all five call sites, because every copy that uses a custody or lists members imports the cycle-3 custody. That covers the service, control, execution and launch copies.

### 4.2 c157: "database is locked" during a disk stall
- **Today:** the future_pause coordinator connects with a 10 s timeout and sets `PRAGMA busy_timeout=10000` (`coordinator.py:90, 132-134`).
- **Cycle 3:** every copy that opens the database imports the reviewed `T/splendorust_cycle2_downstream_20261129/database.py` instead.
  - It waits 90 s (`BUSY_SECONDS = 90`).
  - It is otherwise byte-identical, with the same schema.
  - Users: driver, stage worker and lanes (`collector.py:8` and `control.py:11` are among them).

### 4.3 c201: an untracked extra process in a lane's Job
- **The check stays fail-closed** (`v3/service.py:96-97`, `future_pause/service.py:95-96`). An untracked member still stops the batch. Accepting it would weaken the custody of who could have written the game files.
- **New: each read records its members** in all four supervising custodies (observer, driver, stage worker, lane).
  - Recorded per member: process id, image name, parent process id and creation time.
  - The last reads are kept in a bounded log, together with the member counts, and saved under a new key in the custody proof. Existing validators check named keys only.
  - On a failure the message keeps the original text and adds the details.
  - Cycle 2 could not explain c201, because only the driver's phase custody saw the process and it kept no name or parent.
- **New: a prebuilt exact rerun of one failed cell.** It is designed, tested and reviewed before the freeze, in the pattern of cycle 2's c201 rerun. A stop then costs about an hour instead of a day.

## 5. Qualification before the freeze

1. **Bridge:**
   - `verify()` passes and every original hash matches;
   - a changed original, or a wrong replacement count, is refused.
2. **Unit counterexamples** (package `tests/`):
   - **custody:**
     - a list that settles is accepted;
     - a list that never settles within 5 s is refused;
     - an untracked member is refused, and its details are recorded;
   - **database:** a lock held 30 s is waited out; a lock held beyond 90 s fails;
   - **publish:** every stage output path is publishable, and a path outside is refused;
   - **seeds:**
     - no collision with any registered seed, cycle 2 included;
     - collection and live seeds do not collide;
     - the domains are new;
   - **teacher:** larger_r0's clone named "cycle2_r0" is refused; the exact cycle2_r0 is accepted;
   - **corrected rules:** the end-to-end counterexamples the policy requires.
3. **Same play as cycle 2.**
   - Configure the cycle-3 collector with cycle 2's teacher (larger_r0) and seed domain, rerun saved cycle-2 games, and compare.
   - The records must be byte-identical apart from declared fields.
   - This shows the copies and fixes do not change play. Cycle 2's exact reruns (c137, c157, c201) show its games can be reproduced.
4. **Teacher identity.** cycle2_r0 through the new loader must reproduce recorded R2 cycle2_r0 decisions on a sample of positions.
5. **A 4-game engineering run** of the full cycle-3 collection stage, started from the user's Terminal tab. Tool shells run inside a Windows Job that blocks the launcher's breakaway.
6. **Independent review**, recorded under `PREP3/reviews/`, then the source freeze.

The scientific launch starts only on the user's go. Before it:
- the user pauses Windows Update, keeps sleep off, does not reboot and closes heavy apps;
- free disk space is checked again (about 131 GiB needed; 146.7 GB free on 5 December).

## 6. Freezing the new packages

- `stage_preparation.py` lists its source seeds explicitly. That includes string, `importlib` and `-m` targets and every package `__init__.py`.
  - Cycle 2's freeze missed `future_pause/__init__.py`, because its dependency walk follows only plain imports.
  - Its stage-preparation seeds named the v3 orchestration while the run used v4.
- The packages keep their modules at top level, since the freeze globs skip subfolders. Tests live in `tests/`, outside the freeze.
- The cycle-3 `validate_stage` enforces the packages' own `candidate_sources`.

## 7. Settled during the build, recorded here before the review

### 7.1 Teacher loader (3.4), settled 6 December

**Export.** Every descriptor in the adoption record matches on bytes and sha256. The tensor digest recomputed from
`model.bin` is `b1cfd8a0…`, with no trailing bytes.

**Format.** The binary format is identical to the larger_r0 export cycle 2 collected with: same 81 tensors, offsets and
size. Only the manifest differs:
- schemas `cycle2_state_only_checkpoint_v1` and `cycle2_state_only_tensors_v1`;
- extra keys `source_model_id` and `qualification_only`.

The frozen RES3 loader therefore refuses cycle2_r0. The R2 live loader
(`T/splendorust_cycle2_live_recovery_20261201/checkpoint.py`) accepts it.

**The R2 loader also accepts the wrong model.** It accepts the `prepared_clone03` "cycle2_r0" clone, which holds
larger_r0's bytes. So the R2 loader and the model's name cannot be the only check.

**New `teacher.py` (collector package).** It binds exact constants:
- the adoption record `0be3dc5a…`;
- weights `b1cfd8a0…` and the three group digests;
- the manifest, `model.bin`, `state_tensors.json`, source checkpoint, commitment and research profile descriptors.

**Its `load_candidate`** runs these steps in order:
1. read the adoption record by exact bytes and check each field;
2. require the item to be the exact manifest descriptor;
3. require `model_id == source_model_id == 'cycle2_r0'` and `qualification_only is False`, with all descriptors equal;
4. call the R2 loader;
5. re-check the loaded digests.

**The adapter edit** (`adapters.py:101` and `:183`) replaces the RES3 checkpoint import with `from . import teacher as
checkpoint`. The collector `common.py` sets `TEACHER = 'cycle2_r0'` and `WEIGHTS = 'b1cfd8a0…'`. About 20 uses follow
from these two constants.

**Tests.** Accept the exact export. Refuse:
- the clone;
- a copy of the real export at another path;
- a tampered adoption copy;
- both larger_r0 exports;
- cycle2_r1.

**Freeze.** The R2 checkpoint module and its imports go into the freeze seeds. A real load proves the training-record
chain the R2 loader walks: 21,043 descriptors were checked read-only, none missing.

**Search route.** The same as R2's (float32, one thread, same graph module, 512 simulations, three worlds, cpuct 0.4,
depth 64, 119 s). Only the native binary and adapter class differ: the capture route against the research route.
Cycle 2 showed the two routes agree exactly for larger_r0 on 16 frozen cases.

### 7.2 Teacher identity check (5.4)

- Re-run recorded R2 cycle2_r0 decisions through the cycle-3 capture service, starting from each saved move's
  `before` state.
- Compare as cycle 2's `compare_capture_reference` does:
  - the action;
  - the trace;
  - visits, Q, root value and network value against R2's research records.

  `profile_id` and R2's sampling records are excluded.
- Sample: all 282 replayed R2 decisions (about 15 minutes).
- Coverage gaps:
  - none of the 282 is a forced pass;
  - none is past turn 124.

  The 16 frozen qualification cases cover those, run with the adoption research profile.

### 7.3 Same-play check (5.3)

**Which games.** The 4 cycle-2 engineering games (`engineering_0000`–`0003`, 212 plies; an excluded split, not
training data).
- Saved twice under `outputs/splendorust_cycle2_collection_20261125_01/engineering/` and `…/engineering_retry01/`.
- Those two saved runs already agree on every compared field.

**Fields compared:** as cycle 2's exact reruns compared them (`reproduction_20261128.py:11`), per ply:
- `before`, `observer`, `action`, `after`, `result`;
- `trace`, `training_capture`, `teacher`, `spec`, `ply`, `actor`;

plus the game header without rows, and the exact ply count and order.

**Declared differences:**
- the `capture_profile` descriptor inside `teacher`;
- any renamed cycle-3 schema, purpose or `teacher_id` strings, unless same-play mode takes cycle 2's values.

`clock`, `dispatch`, `forensic`, `inference_journal`, `lane` and `route` are not compared, as in cycle 2.

**Same-play mode** is a separate, explicitly named qualification-only binding to cycle 2's exact larger_r0 teacher,
loaded through RES3.
- It has its own output folder and its own release.
- The scientific plan validation must refuse it.
- It does not weaken the cycle-3 seed reservation, which will see cycle 2's seeds.

**Time:** about 3–5 minutes for the 4 games.

### 7.4 Build decisions, 6 December (first build round)

**Internal labels.** Internal `cycle2_*` schema and format labels stay unchanged, because the formats are unchanged.
This covers stage, request, result and driver schemas, accepted-cell labels, coordinator snapshot schemas, data
schemas and the seed-binding schema. Only identity, seed domain, output roots, teacher and study change.

**Packaging details:**
- `audit_cache.py` gets one relative-import edit, because `execution_v4` is copied as `execution.py`. The other two
  byte-identical copies stay unchanged.
- The training entry in the module table names a cycle-3 training package that is not built yet. Training fails
  closed until it exists.
- Collection drivers must live under `PREP3/collection/`.
- Line endings are kept per file; the originals are mixed CRLF and LF.

**Custody** (`custody.py`):
- The settle check is: two consecutive frozen reads must agree, at most 5 s, 20 ms pauses only after a disagreement
  or an unstable read.
- Recording keeps the last 64 listings and up to 256 distinct members. It is saved in every empty-Job proof under
  `cycle3_job_member_reads`.
- The refusal message is the frozen text, then `; cycle3 member details: ` and JSON.
- Real Job tests found that a child started with `CREATE_NO_WINDOW` gains a `conhost.exe` in its Job about 50 ms
  after it is assigned. The recording now captures this; it may bear on c201.

**Observer.** The observer now also calls `verify_runtime_sources()` at startup. Cycle 2's observer did not.

**Recovery prefix.** The copied pipeline's `recovery_prefix` import is unresolved and fails closed. The cycle-3 stage
carries no qualification prefix.

### 7.5 Build decisions, 6 December (round 3: seeds, plan, clock, stage)

**Seed reservation** (`reservation.py`):
- Targets: 6,160 in all.
  - 4,356 collection;
  - 1,804 live: 4 operational pairs and 1,800 main pairs. Reference cycle2_r0; candidates cycle3_r0 and cycle3_r1.
- The scan runs in a child process. The parent observes the child's actual exit code, writes
  `observed_scan_exit.json`, and writes `binding.json` (cycle 2's key set) only after a clean exit.
- The scan reads only files matching the registered-glob basenames, across all of `outputs/`, cycle 2 included.
  It excludes only `PREP3` and the cycle-3 games root. Its estimated run is 5–20 minutes.
- Ordering rule: the real reservation runs before any cycle-3-seeded output is written outside the excluded roots.

**Plan** (`plan.py`):
- Schema `cycle3_plan_v1`. The teacher is checked first.
- Seeds 202612061 and 202612062; fit ids cycle3_r0 and cycle3_r1; fresh AdamW.
- The recipe is copied verbatim. Every leaf that differs from cycle 2 is declared and tested in both directions.
- It carries an approval block. The adoption record does not itself authorize new collection.

**Cycle clock** (`cycle_clock.py`):
- Writes `PREP3/cycle/cycle_clock.json` and the boot identity once, in cycle 2's formats, with the 21-day and
  19-day ceilings.
- The copied `check_release` refuses after a reboot. The clocks are never rewritten.

**Stage preparation** (`stage_preparation.py`):
- The source closure follows imports, string, `importlib` and `-m` targets, and every parent `__init__.py`: 453
  files, a strict superset of cycle 2's walker.
- Runtime inputs are re-hashed from the RES3 freeze.
- Contracts are as in cycle 2's `scientific_freeze04`.
- The output-path check is tested against the real publisher.
- One new declared edit: the copied `validate_stage` calls `require_candidate_sources`.

Format labels such as `cycle2_original_clock_v1` and `cycle2_live_pairs_v1` stay unchanged (see 7.4).

**Approved plan bytes.** The approved bytes of the plan (c7ed5490…) were not kept, because the file gained dated
decision notes afterwards. They are being reconstructed by the session that made those edits. Until they are, the
cycle-3 plan binds the approved digest as a declaration.

### 7.6 Qualification results, 6 December (qualification-only package `T/splendorust_cycle3_qualification_20261206/`)

All runs are under `PREP3/qualification/`. Nothing in the scientific packages was edited for them.

**Teacher identity (`teacher_identity_01`): 282 of 282 replayed R2 cycle2_r0 decisions matched.**
- Checked: action, trace, visits, Q, root value and network value. The copied `compare_capture_reference` passed
  282 times.
- 59 were two-phase decisions.
- Run time 711 s; R2 recorded 860 s for the same decisions.

**Collector's own qualification (`collector_cases_01`):** `passed_actual_collector_counterexamples`. 16 of 16
comparisons passed, including forced pass, turn 123 and turn 124.

**Same play (`same_play_01`): 212 of 212 plies of the 4 cycle-2 engineering games matched both saved runs.**
- The only difference was the declared capture-profile path. Its bytes and sha256 are identical (`55cfd63f…`).
- The two saved runs also agree with each other.
- What it covers: schedule, initial snapshot, a cycle-3 service with the cycle-3 custody, the adapters, the
  teacher's search, decision validation and game records.
- Left to the 4-game engineering run:
  - lanes, database and leases;
  - control, owner, execution, launch and pipeline;
  - the cell audit and replay selection;
  - lane and stage custody;
  - publish, reservation and clocks.

**How the qualification-only bindings work.** They swap values at runtime, inside qualification processes only:
- output roots go to `PREP3/qualification`;
- for same-play, cycle 2's teacher and seed domain are used.

The bindings refuse outside their entry modules, and the scientific `validate_plan` refuses the same-play teacher.

**Approved plan bytes.** They were reconstructed exactly by the session that made the later edits: sha256
`c7ed5490…`, 18,810 bytes. They are stored at `PREP3/approval/cycle3_plan_approved_c7ed5490.md` and bound by the
cycle-3 plan.

### 7.7 Still open

**Cycle-3 release.** Cycle 2's release expires on 14 December (model) and 16 December (total). Cycle 3 needs its own
release and clock.

**The prebuilt one-cell rerun (4.3).** Still to be designed. Section 4.3 says it is designed, tested and reviewed
before the freeze; the qualification stage does not need it (review finding 2), so this now means before the
scientific freeze, unless the user agrees to amend 4.3.

### 7.8 Qualification freeze and its independent review, 6 December

- **Review:** a fresh agent, not the builder, saw the code, the rules and cycle 2's precedent review but not the
  builder's conclusions. Record `PREP3/reviews/collection_qualification_contract01.json` (10,460 bytes, sha256
  `8abbe92772dcdad0674058bd597cefde8fa27bcb7f2be147647853cafb96e406`): approved, no blocking findings. It re-hashed
  all 2,492 bound descriptors (0 mismatches), re-ran the suites (root 173, collector 111 + 3 skipped, qualification 31)
  and diffed every copy against its rendered original.
- **Freeze:** `PREP3/collection/qualification_freeze01.json`, 462,239 bytes, sha256
  `8a55cce2d7a6b79c6a26141dce97fc43c48a86eb88acf51e5700b19662c94e51`; `validate_stage` re-run passed.
- **Non-blocking findings and what was done:**
  1. The `collection_stage launch` wrapper re-reads the request hash instead of taking the operator's `--sha256`.
     Runbook steps 9, 12 and 20 now use cycle 2's form, the frozen launcher with `--sha256`.
  2. The prebuilt one-cell rerun is not built (see 7.7).
  3. The database counterexample of 5.2 is not in the cycle-3 suites. Cycle 2's reviewed test
     `T/splendorust_cycle2_downstream_20261129/tests/test_database.py` exercises the same hash-pinned `database.py`
     (61 s lock waited out, 90 s lock fails). Re-run on 6 December after the freeze: 3 passed in 160 s (61 s hold
     committed after the wait; 90 s hold raised "locked" after 98 s). The tested `database.py` is the bound file
     (36,221 bytes, sha256 `51327e38…`, equal to the freeze's descriptor).
  4. Documentation drift (test counts; "scientific glue not built"). Fixed in the runbook and `AGENT_CURRENT.md`. The
     scientific glue is inside the frozen bytes, so a fix to it needs a new qualification contract.
  5. `shell_job()` checks breakaway on the innermost Job only. Confirmed: the Claude PowerShell tool shell reports
     `can_launch: true`, yet a breakaway child stays in an outer Job (the Bash tool shell is refused outright). The
     launcher refuses such an observer, but only after opening its logs, which burns the driver root. Added
     `T/splendorust_cycle3_launch_probe_20261206/breakaway_probe.py`, a read-only probe with the launcher's flags,
     outside both bound packages; runbook step 6a requires exit 0 in the launching Terminal before the cycle clock.
  6. Some runtime inputs are unbound (stdlib, site `.pth` hooks, the exec'd `models.py`, the capture exe), as in
     cycle 2's accepted contract. Not a regression.
  7. The source closure over-includes (stricter). `tools.splendorust_cycle3_training_20261206.worker` does not
     resolve; it fails closed if dispatched.
  8. Execution order relies on the review and acceptance gates, as in cycle 2.
  9. Custody records enlarge proofs (capped at 64 reads, 256 members); recording never raises.
  10. The `cycle3_schedule_v1` literal is unchecked. Cosmetic.

### 7.9 Qualification run and closeout, 6 December

- Cycle clock written 2026-12-06T11:26:39Z (boot `windows:7e4440055f87ef118e969f713fc29610`; 21-day ceiling
  27 December 11:26:39Z). Windows Update paused by the user until 27 December 11:25:58Z.
- Detached fixture: exit 0 in about 24 s; independently validated
  (`PREP3/reviews/collection_detached_fixture01_validation.json`, `0ed913f5…`).
- 4-game qualification (`PREP3/collection/actual_qualification01`): all seven phases passed, driver exit 0 after about
  21 minutes; self-check `qualification_check.json` `4a28b5c6…`. Independent closeout
  `PREP3/reviews/collection_actual_qualification01_closeout.json` (`ee3d2fda…`): passed, no blocking findings.
  - 4 engineering games, 208 moves, all replays equal, every move by the exact cycle2_r0 (`b1cfd8a0…`).
  - c137: 1 settle retry among the 1,464 kept member reads (a lane shutting down during the pause; settled after 4
    reads); 0 unsettled. c201: 0 untracked members in 28 proofs. c157: no lock wait occurred, so not exercised here;
    its counterexample is covered by the re-run test in 7.8.
- Still before the scientific freeze: the prebuilt one-cell rerun (7.7; design in section 8).

## 8. Prebuilt one-cell rerun (design, 6 December; built, tested and reviewed before the scientific freeze)

This implements 4.3. Precedent: cycle 2's c201 rerun (`T/splendorust_cycle2_20261125/failed_batch_c201.py`,
`reproduction_c201.py`, `pipeline_recovery_c201.py`, `launch_recovery_c201.py`; records under
`PREP2/collection/recovery_c201_01/` and `scientific_recovery_c201_01/`). Cycle 2 wrote each rerun by hand after the stop,
with the cell, game ids and failure hashes hard-coded. Cycle 3 prepares the same route in advance, parameterised by the
failed driver, so that a stop costs about an hour (diagnose, prepare, compact review, freeze, launch) instead of a day.

### 8.1 Purpose and limits

- After a fail-closed stop inside one scientific cell:
  1. rerun that whole cell exactly into a separate amended folder;
  2. compare every ply the failed attempt committed with the rerun;
  3. then continue with the remaining cells and the normal collection acceptance.
- No check is weakened:
  - the stop stays recorded as failed and nothing is relabelled;
  - the failed cell's original folder is preserved untouched and excluded from the corpus;
  - the custody rules are unchanged.
- It takes only stops it can prove clean: known fail-closed causes, all owners absent, an exact accepted prefix.
  Anything else refuses, and then needs a separately reviewed amendment, as cycle 2 did by hand.
- **Not covered:**
  - a reboot (the cycle ends; every stage refuses);
  - a stop outside a cell (driver start-up, the final collection acceptance);
  - a second stop in a cell that was already rerun once (stop for a human decision);
  - a comparison mismatch (stop).

### 8.2 Package

- New package `T/splendorust_cycle3_rerun_20261206/`.
  - It imports the frozen cycle-3 packages unchanged and never edits them. Both are bound by the qualification freeze and
    will be bound by the scientific freeze, and `candidate_sources` globs only those two folders.
  - The driver and launcher are declared-edit copies of the cycle-3 root `pipeline.py` and `launch.py`, made by a bridge
    in the pattern of `bridge.py` (pinned originals, exact replacement counts, `verify`).
  - New modules: the diagnosis, the rerun contract (origin, prefix, comparison) and a CLI.
- Phase workers keep running the frozen cycle-3 code under the ORIGINAL scientific stage. Only the observer and driver run
  rerun-package code, as cycle 2's `pipeline_recovery_c201` did.
- Every new observer, driver and worker entry point calls `verify_runtime_sources()` at startup (AGENTS.md).

### 8.3 Per-incident flow (runbook to be written with the package)

1. **`diagnose`** (read-only) on the failed driver root.
   - From the driver result's executions it finds the failed cell and phase.
   - It records:
     - the error text;
     - every recorded identity and its absence;
     - the cleanup errors;
     - the committed plies per game.
   - Committed plies come from a byte-identical copy of the cell's `coordinator.sqlite`, opened read-only and immutable
     (the `failed_batch_c201` pattern), never from the original.
   - It writes `PREP3/collection/rerun_NN/failed_cell.json` exclusively, binding a descriptor of every file of the
     failed cell's folder.
2. **`prepare`** writes the rerun contract. It binds:
   - the original scientific freeze;
   - the first scientific driver's request, phase clock and release;
   - for every driver in the chain: request, observed exit, observer result and driver result;
   - the accepted-cell records c000 to c(K-1), across those drivers;
   - the diagnosis;
   - the amended destination `GAMES3/amended_rerun_NN/cKKK`;
   - the remaining cells;
   - the comparison fields (cycle 2's: game header without rows, and the move-row fields);
   - `scientific_attempts` 1 and `mismatch` "stop".
3. **A compact independent review** of that contract. The code itself was reviewed before the scientific freeze; this
   review judges the incident.
4. **`freeze`**: the contract plus the review make the rerun stage; it re-runs the validation.
5. **`driver`** writes the rerun driver request:
   - under the original release;
   - under the ORIGINAL scientific stage clock (216 h from the first scientific driver request; no new allowance);
   - on the same boot.
6. **Launch from the Terminal tab:**
   - after the breakaway probe;
   - with the copied launcher and `--sha256`.
7. **Acceptance:**
   - the normal collection acceptance over all 272 audits;
   - the rerun comparison record;
   - an independent closeout.

### 8.4 When the failed attempt is accepted for a rerun (refuse otherwise)

- **The failed driver:**
  - its result is "failed", with the frozen pipeline's fail-closed error "Owned phase failed; preserve it and stop";
  - its last execution is a phase (collect, tail, replay or audit) of exactly one schedule cell cKKK;
  - every earlier cell has an accepted-cell record whose audit passes `owner.verified_phase`;
  - cKKK has no accepted-cell record.
- **Owners:** every recorded identity is absent, by process id plus creation time. That covers the observer, the driver,
  the failed phase's custody identities, and the lanes and services that custody recorded.
- **Cleanup errors:** each must match, by exact text, one of a declared list of known fail-closed outcomes:
  - c201: an untracked Job member, including cycle 3's explained message;
  - c137: a member list that did not settle;
  - c157: database locked.

  Any other error refuses.
- **Preserved folder:** the failed cell's original folder must be byte-identical to the diagnosis descriptors.
- **Same boot** as the cycle clock.
- **Chains:**
  - a rerun driver may itself be the failed driver of a later rerun (cycle 2 had three stops in a row), and the
    accepted prefix may span drivers;
  - a cell already rerun once may not be rerun again.

### 8.5 Rerun, comparison and continuation

- **The rerun:**
  - the whole cell cKKK is collected from scratch with the same schedule entry (seeds and games), the same teacher and the
    same stage, into `GAMES3/amended_rerun_NN/cKKK`;
  - then replay and audit, as in the frozen driver.
- **The comparison, before any successor cell:**
  - every ply the failed attempt committed must equal the rerun on the declared fields;
  - for each game that finished, the game header too;
  - plies the failed attempt did not commit are not compared;
  - a mismatch stops the run.
- **The comparison record** is `cKKK_rerun_comparison.json`:
  - status `passed_exact_committed_prefix`, or `passed_exact_reproduction` when every game had finished;
  - label `amended_exact_reproduction`;
  - `historical_execution` "failed".
- **Continuation:** cells c(K+1) to c271 as in the frozen driver, then the same collection acceptance over all 272 audits.
  The prefix audits come from the earlier drivers, then the rerun's.
- **Pause and resume** of a rerun driver work as for the frozen driver (runbook 20a).

### 8.6 Tests

Tests run end to end on a temporary workspace with stand-in driver exits, as in `tests/test_collection_stage.py`.

- **Accepts** each known cause (c201, c137, c157) with every owner absent.
- **Refuses:**
  - an unknown cleanup error;
  - a live owner;
  - a changed file in the failed cell's folder;
  - a gap or a reordered prefix;
  - a failed cell that already has an accepted record;
  - a second rerun of the same cell;
  - a comparison mismatch in one field of one committed ply;
  - a new stage-clock allowance;
  - a different boot, stage or plan;
  - an existing destination.
- **A chain of two reruns** works.
- **Bridge:**
  - refuses a changed original or a wrong replacement count;
  - `verify` passes;
  - no frozen file changes.

### 8.7 Downstream

The training package (not built yet) must accept the collection acceptance of either the scientific driver or a rerun
driver. Cycle 2 needed a separate adaptation for this (`docs/engineering/cycle2_downstream_c201_adaptation_20261130.md`);
cycle 3 designs it in from the start.

### 8.8 Build, 6 December

- **Package:** `T/splendorust_cycle3_rerun_20261206/`, written by the cycle-3 build agent.
  - Modules: `bridge.py`, `cli.py`, `diagnose.py`, `rerun.py`.
  - Copies made by the bridge: `launch.py` (7 replacement sites) and `pipeline.py` (14 sites) of the frozen root package,
    from pinned originals.
  - Tests: 67 (route 6, refusals 52, bridge 9). Re-run by the coordinator: 67 passed in 7 min.
  - File hashes: the build notes in the shared notes folder (`cycle3_rerun_build_notes.md`), and the independent
    package review once written.
- **Frozen packages unchanged:**
  - both bridge verifies pass;
  - `validate_stage` on `qualification_freeze01` passes;
  - no file in either frozen folder has changed since 11:30 on 6 December;
  - no bytecode caches.
- **Per-incident runbook:** `docs/engineering/splendorust_cycle3_rerun_runbook_20261206.md` (from the build draft).
- **Deviations from 8.1-8.6.** All are stricter readings, except 7, which is harmless because the failed folder is
  excluded from the corpus.
  1. The database copy opens `mode=ro` when a `-wal` file is present, because `immutable=1` ignores WAL frames (tested).
     The copies are re-hashed after the read.
  2. Every recorded error, and every `failure.json` in the phase and cell folders, must be either a fixed propagation
     text or a declared outcome. Anything else refuses, a service failure record included.
  3. A member recorded without a creation time must not exist at all.
  4. Added commands: `pause` and `accept` (`collection_check.json`, closeout `reviews/collection_rerun_NN_closeout.json`),
     and a `prepared.json` summary.
  5. The copied launcher refuses inside a Windows Job before writing anything.
  6. The comparison is published right after the rerun cell's collect, before its replay and audit.
  7. Leftover `game.json.pending.*` files are allowed in the failed cell.
  8. Fixed names for the incident review and the resume roots.
  9. The deep prefix re-validation (`owner.verified_phase`, about 1-2 s per cell) runs at diagnose and at driver
     admission only.
- **Answers to the build's open questions:**
  1. **Pinning.** The scientific freeze cannot bind this package: its contract is already reviewed, and its source list
     covers only the two frozen folders. The pin is therefore the independent package review record. It lists every
     file's sha256 and the bridge verify. At an incident:
     - `prepare` binds the package's source closure into the incident stage;
     - the incident reviewer checks those bytes against the package review.

     The package must not be edited after its review; an edit needs a new package review.
  2. Refusing any other error text, a service failure record included, is intended: an unknown cause needs a human
     decision.
  3. The training package requirement (8.7) stands.
  4. Up to about 9 minutes of deep validation, twice, on the original clock, is acceptable.
  5. The tests use stand-in native exits, as do the cycle-3 scientific-route tests. That is a known limitation.
