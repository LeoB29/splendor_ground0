# Cycle-3 live stage: design and stage contract (LV3), 7 Dec 2026

Status: **built and unit-tested, never run.** No game, stage, driver, GPU job or timing run was started while
building it (the cycle-3 collection was running). The stage contract text in section 1 needs the user's approval
before anything in the runbook (`splendorust_cycle3_live_runbook_20261207.md`) starts.

Package: `tools/splendorust_cycle3_live_20261207/` (LV3). It is a declared-edit copy of the accepted cycle-2 live
recovery route R2 (`tools/splendorust_cycle2_live_recovery_20261201/`), built with R2's own recovery-bridge pattern:
every original is pinned by sha256, every edit is a declared replacement with an exact site count, and
`bridge.verify()` proves the copies equal the originals plus those edits only (no undeclared module, file or cache).
Frozen packages (R2, A0, R3, C3, RR3, GL3, TR3) are imported, never edited.

## 1. Stage contract (cycle-3 live, version `cycle3_live_v1`), for approval

1. **Models.** Reference `cycle2_r0` (weights `b1cfd8a0...`), loaded exactly as R2 loads it, through R2's own
   checkpoint route from the cycle-2 commitment. Candidates `cycle3_r0` and `cycle3_r1` are the two endpoints of the
   accepted cycle-3 training commitment, admitted through `PREP3/live/admission01/admission.json` (section 6).
   Designated candidate `cycle3_r0`. No checkpoint or seed selection. No automatic promotion: adoption stays a user
   decision.
2. **Games.** The R3 plan's live design, unchanged: 8 operational games (4 swapped-seat pairs, with R2's injected
   move and replay pause/resume), then up to 9 looks of 400 games (1,800 pairs, alternating `cycle3_r0`/`cycle3_r1`)
   from the R3 reservation (domain `splendorust_cycle3_live_20261206_v1`,
   `PREP3/reservation01/live_pair_schedule.json`), max 3,600 games, timeouts count as losses. The sequential rule is
   R2's qualified rule rebound to cycle 3 (`cycle2_sequential_rebinding_v1`, label map `larger_r0 -> cycle3_r0`,
   `larger_r1 -> cycle3_r1`, reference `cycle2_r0`); it equals `plan.json live.sequential` exactly (tested).
3. **Play.** Unchanged: 512 simulations, 3 worlds, 120 s per move, 119 s internal guard, 4 lanes, corrected
   two-player rules (`splendor_base_qualified_rules_20261018_v1`, catalogue `db477691...`).
4. **Verification.** Every R2 check is kept, fail-closed: qualification and its audit against the `cycle2_r0`
   goldens from R2's own qualification, audit, replay, block check and look after every block, lane closing
   (compact, verify, delete inside each lane process), and final acceptance with the complete byte-integrity
   closure. A0 only lowers the cost of two read functions (section 3). Nothing is skipped, sampled or cached
   beyond R2's own `audit`/`block` reuse.
5. **CPUs.** As in section 2. Check phases on performance core 8, checked at the start of every check phase.
6. **Time.** One 168 h phase on the R3 cycle clock. Latest start: **2026-12-18T11:26:39Z** (model ceiling
   2026-12-25T11:26:39Z minus 168 h). `request` and `launch` refuse after that time.
7. **Order.** A shakedown (section 5) first, closed out by an independent review. The scientific stage must run
   exactly the shaken-down code. `launch` refuses otherwise.
8. **Outputs.** Only under `outputs/splendorust_cycle3_preparation_20261206_01/live/` (PREP3/live), inside R3's
   publish boundary and outside R3's cycle root and the collection tree. Every kind of output path is tested
   publishable through the frozen R3 `publish`. The prefix is shorter than R2's, so paths are no longer than R2's.
9. **Launch.** Pinned to a hash (`cli launch --request P --sha256 H`) from the user's Terminal tab, through R3's
   shell-Job pre-check. Each driver, worker, lane and service calls `verify_runtime_sources()` when it starts, as in
   R2. LV3's CLI and bridge call it too.

## 2. CPU map (host: performance cores 0-11 with hyper-threading, efficiency cores 12-19)

| Role | CPUs | Source |
|---|---|---|
| Model services (one per lane) | 0, 2, 4, 6 (siblings 1/3/5/7 idle) | R2, unchanged |
| Lane controllers, including lane closing (compaction with A0) | 12-15 | R2, unchanged |
| Driver, launcher, qualification controllers | 12-19 (`controller_cpus`) | R2, unchanged |
| Check phases: qualification_audit, audit, replay, block, look, acceptance | **8** (sibling 9 idle) | R2's audit CPU. New: verified at each phase start (actual affinity == [8], a performance core by A0 `placement.performance_cpus()`, not a play CPU) |
| Tests and tools | 10-11, below-normal priority | never during the live stage |

Checks and play never overlap, because a block barrier separates them. CPU 8 is already a performance core, so the
check CPU stays where R2 put it. `stage.check_cpus()` refuses a host where 8 or 0/2/4/6 are not performance cores,
or where a controller CPU is one. Contracts must keep R2's allowed modes exactly; this is tested against R2's frozen
`scientific_freeze.json`.

## 3. Where A0 is bound

A0 (`tools/splendorust_checks_v2_20261205/reads.py`, pinned) is bound as **two declared source edits**, with no
runtime monkey-patching:

- `common.read(path)` becomes `a0.read(common, path)`.
- `shared_records._read_bound(item, boundary)` becomes `a0.read_bound_record(common, shared_records, item, boundary)`.

These run the same path checks, descriptor and bound checks, hashes, gzip handling, 256 MiB cap and strict JSON. The
only change is that they no longer make a 256 MiB read request. Because every phase module uses LV3 `common`
(tested), the bound reads reach:

- **Check phases.** qualification_audit, audit, replay, block and look, through `owner.run_mode`, `audit`,
  `replay`, `verifier`, `service_audit` and `qualification`.
- **Game-record rebuild.** `verifier.verify_game` in replay and block.
- **Final acceptance.** `acceptance.analyze` and `closure.final`.
- **Lane closing.** `transport.close` calls LV3 `shared_records.compact` (compact, verify, delete) inside each lane
  process on CPUs 12-15. `compact`, `verify`, `verified_context`, `inspect_context`, `_records` and `_header` read
  through `_read_bound`.

This matches A0's own scope: R2 `common.read` and `shared_records._read_bound`. Control records read through R3's
frozen root `common` are unchanged: requests, exits and clocks in `execution`, `launcher`, `cache` and
`sequential`. R2 read those through the cycle-2 root in the same way.

## 4. Every declared difference from R2

LV3 has 33 copies: the 32 R2 modules plus `sequential.py` from `tools/splendorust_cycle2_20261125/`, which R2 used
by import. 12 copies are byte-identical (adapters, audit, clock, closure, compression, control, database,
ownership, protocol_bridge, service_audit, source_bridge, transport). There are 71 edit sites in 21 files, plus 7
new modules.

- **Identities** (`common`, `checkpoint`, `qualification`, `service`, `schedule`, `lane`, `verifier`, `replay`,
  `acceptance`, `sequential`, `provenance`):
  - The reference changes from `larger_r0` to `cycle2_r0`. Candidates become `cycle3_r0`/`cycle3_r1`, with
    `cycle3_r0` designated. `MODEL_IDS` and the label map follow.
  - `checkpoint` loads `cycle2_r0` through R2's `checkpoint.source_model_bytes('cycle2_r0', cycle-2 commitment)`
    and checks it against TR3's `PARENT_MANIFEST`/`PARENT_CHECKPOINT`/`PARENT_WEIGHTS`. It reads its training
    payload through R2's `fit`. The candidates come from TR3.
  - `provenance` walks the cycle-2 commitment, then the cycle-3 commitment. The live4096 prior is dropped.
  - Qualification goldens are R2's actual `cycle2_r0` qualification transports (requests 14 and 17).
- **Roots and outputs** (`common`, `execution`, `launcher`, `cache`, `acceptance_recovery`, `sequential`):
  - The root `common` is R3's: cycle plan, cycle clock, boot identity and publish boundary. `PREP` = PREP3/live,
    cells in `live01`, and shakedown cells in `shakedown01`.
  - Worker and launcher module names point to LV3.
  - The acceptance record is `PREP3/live/live_acceptance_<driver>.json`, schema `cycle3_live_acceptance_v1`.
- **A0** (`common.read`, `shared_records._read_bound`): see section 3.
- **Check placement** (`owner.run_mode`): `route.require_check_placement(plan, mode)` runs right after plan
  validation in every check mode.
- **Block geometry** (`owner`, `driver`, `acceptance`, `schedule`):
  - R2's hard-coded 400/200/9 now come from `route.of_plan(plan)`, which returns exactly R2's geometry for a
    scientific plan and refuses any schedule other than the R3 reservation.
  - The look-phase names (`look_0400`...) and the cells root come from the same function.
- **Shakedown** (`contracts`, `execution`, `launcher`, `preparation_v2`, `acceptance`, `acceptance_recovery`):
  - Stage purpose `shakedown` and driver operation `live_shakedown` are added, with a 24 h cap.
  - A shakedown contract is allowed only for a plan that has the bound `shakedown` key, and that plan can run
    only as `live_shakedown`.
  - Science acceptance refuses any `shakedown_only` result or a non-science status.
  - `preparation_v2.prepare(extra=...)` adds the `cycle3_live` binding (and the shakedown key) to the plan. It
    never overrides an existing key.
- **Sequential** (`acceptance`): the science route runs the unchanged rule. A shakedown plan gets a descriptive
  look instead.

New modules:

- `bridge`: render, write and verify.
- `route`: geometry, markers and check placement.
- `inventory`: the stage binds every LV3 file, R2 original and A0 helper.
- `admission`: training admission.
- `shakedown`: schedule, seed check and self-check.
- `stage`: package review, prepare, freeze, request, hash-pinned launch, cycle clock and outputs.
- `cli`.

New records carry the corrected ruleset/catalogue: the admission, the `cycle3_live` plan binding (with the
`verify_runtime_sources()` receipt), and the shakedown check.

## 5. Shakedown (user decision of 6 Dec 2026; replaces the 800-game EF8A check)

The shakedown runs the same route end to end with the real admitted `cycle3_r0`/`cycle3_r1`. It covers:

- qualification and its audit;
- the operational cell (8 games with the injected pauses);
- 2 blocks of 16 games;
- lane closing with A0, audit, replay, block check and looks;
- final acceptance with the complete closure.

That is 40 games in total. It uses its own seed domain, `splendorust_cycle3_live_shakedown_20261207_v1`. Its seeds
are checked against every target of the cycle-3 and cycle-2 reservation bindings and the recomputed R3
collection/live targets, with no collisions (tested). Its schedule is `PREP3/live/shakedown_schedule01/` and its
cells are under `PREP3/live/shakedown01/`. It runs from its own frozen stage with a 24 h cap.

Every pair, game spec, block, look and acceptance it produces is marked `shakedown_only=True,
counts_toward_cycle3_test=False`. Science refuses such records in the route, the schedule, acceptance, the
launcher and the acceptance record (tested). `cli accept-shakedown` writes the self-check, which requires the
exact phase counts. An independent closeout (`PREP3/reviews/live_shakedown_closeout01.json`) must then approve it
before the scientific request.

The shakedown does **not** exercise:

- the sequential arithmetic, because a descriptive look stands in (the rule is R2's qualified rule, run for real
  in cycle 2);
- a clean user pause/resume of the driver;
- the full registered-file seed scan. Its schedule is never science.

Stand-in models were not built (not cheap). The shakedown therefore runs after training acceptance.

## 6. Admission of the training result

`cli admit` re-derives everything before it writes `PREP3/live/admission01/admission.json`:

- the GL3 self-check `PREP3/training/training_check.json` (`cycle3_training_scientific_self_check_v1`): two fixed
  models, no selection or promotion, clean owned exits;
- the training driver's actual exit, through the frozen R3 launcher (operation `training`, passed, same
  commitment);
- the commitment, through TR3 `seal.validate_commitment` (same weights and checkpoints as the self-check);
- the independent closeout `PREP3/reviews/training_scientific_closeout01.json`. Its fields are defined here, see
  question 1.

Every later step re-derives the admission exactly.

## 7. Tests

`tools/splendorust_cycle3_live_20261207/tests` has 129 tests. They are model-free. TR3 is rendered by GL3's bridge
into a temporary root, never at its forced path. The tests ran pinned to CPUs 10-11 at below-normal priority with
`-B -p no:cacheprovider` and left no caches. They cover:

- bridge verify and tamper cases;
- A0 in every phase, including the lane-closing path;
- the CPU map and check placement;
- R2 modes and geometry;
- publishable outputs and refusals;
- admission refusals;
- hash-pinned launch refusal;
- seed-domain non-collision;
- shakedown records that cannot count;
- the latest start;
- corrected-rules initial states and envelope refusals.

## Open questions for the user

1. **Training closeout fields.** GL3 leaves the training closeout schema to the live design. LV3 defines
   `cycle3_training_closeout_v1`, approved by an independent reviewer, with these fields: status, approved,
   blocking findings, the exact self-check, driver exit, commitment and models, and `live_use_approved`. Approve?
2. **Check CPU.** The conservative choice keeps R2's CPU 8 for every check phase, which is single-core as in R2,
   and only adds the placement check. Using more performance cores for checks would change R2's verified route.
   That is left for cycle 4. Agree?
3. **Shakedown coverage.** The shakedown does not exercise the sequential arithmetic, a user pause/resume, or the
   full seed-registry scan. Is this enough, or should a third block or a deliberate pause be added?
4. **Timeline.** The shakedown, its review, the scientific prepare/review/freeze and launch must all fit between
   training acceptance and **2026-12-18T11:26:39Z**. After that, `request` and `launch` refuse, and the decision
   comes back to you. Shakedown duration was not measured (no timing runs). Its cap is 24 h.
5. **Runtime rebindings.** Preparation re-hashes R2's external runtime inputs (interpreter and libraries) and
   records any changes as `runtime_rebindings`, as R2 did. If the cycle-2 commitment's provenance walk refuses
   because of a changed runtime file, preparation stops (fail-closed), and that needs a decision.
6. **Control-record reads.** Execution, launcher, cache and sequential read through R3's frozen root `common`,
   which is not A0. This is the same as A0's own scope. Agree that this stays unchanged?
7. **Observer.** As in R2, the observer role does not call `verify_runtime_sources()`, because it runs no games.
   Every game-running process calls it. OK?

### Decisions on the open questions (user, 7 December 2026)

The user accepted the A0 session's recommended answers to all seven questions ("Yes, accept them"):
1. LV3's `cycle3_training_closeout_v1` fields are approved as listed.
2. Every check phase stays on CPU 8, single-core as in R2; the 168 h cap covers even R2's slower block speed.
3. Shakedown coverage is enough as designed (the sequential rule is cycle 2's code unchanged); no third block or
   deliberate pause.
4. Timeline accepted: the latest live start stays 2026-12-18T11:26:39Z; training is expected about 11 Dec.
5. Fail-closed on a changed runtime file is kept; such a refusal comes back to the user.
6. Control-record reads stay on R3's frozen `common`, outside A0's scope.
7. The observer does not call `verify_runtime_sources()`, as in R2.

These answers do not approve the section-1 contract as a whole, freeze anything or launch anything. The contract
text is put to the user with the independent review after the shakedown, since the shakedown may change it.
