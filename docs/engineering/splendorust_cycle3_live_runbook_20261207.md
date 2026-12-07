# Cycle-3 live stage: runbook (LV3), 7 Dec 2026

Nothing here starts before three things are true:

- the user has approved the stage contract in `splendorust_cycle3_live_design_20261207.md`;
- the cycle-3 training stage is accepted;
- the machine is quiet (no collection, training or other heavy job running).

The latest scientific start is **2026-12-18T11:26:39Z**. The tools refuse after that.

Run every command from the repository root with `C:\Users\leoba\anaconda3\python.exe -B` and
`PYTHONDONTWRITEBYTECODE=1`. `CLI` below means `python -B -m tools.splendorust_cycle3_live_20261207.cli`. Every
CLI command calls `verify_runtime_sources()` first and prints JSON. `PREP3` means
`outputs/splendorust_cycle3_preparation_20261206_01`. Paths given to the CLI are repository-relative POSIX paths.

## 0. Preconditions

- GL3 `cli accept` has written `PREP3/training/training_check.json` (status passed).
- TR3 is at its forced path. GL3 renders it after the collection admission, and GL3's bridge verify passes.
- `CLI verify` passes.
- The tests pass with the real TR3, pinned to CPUs 10-11 at below-normal priority:
  `CYCLE3_LIVE_TESTS_REAL_TR3=1 python -B -m pytest -p no:cacheprovider tools/splendorust_cycle3_live_20261207/tests`.
  Afterwards, there must be no `__pycache__` or `.pytest_cache` under `tools/`.
- `CLI preflight` shows:
  - `can_launch: true`;
  - free disk of at least the final reserve plus about 53 GB;
  - this host's CPU map, with checks on performance core 8;
  - a valid same-boot cycle clock;
  - the time left before the latest start.

## 1. Training closeout and admission

1. `CLI closeout-template --check PREP3/training/training_check.json` prints the fields of
   `PREP3/reviews/training_scientific_closeout01.json`, schema `cycle3_training_closeout_v1`.
2. An independent reviewer checks the training result and writes that record: approved, no blocking findings,
   `live_use_approved: true`, and the exact self-check, driver exit, commitment and models.
3. `CLI admit --check PREP3/training/training_check.json --closeout PREP3/reviews/training_scientific_closeout01.json`
   writes `PREP3/live/admission01/admission.json`. It re-derives the self-check, the actual training driver exit
   (R3 launcher) and the commitment (TR3 seal).

## 2. Package review

1. `CLI package-review-template` lists every LV3 file with its hash.
2. An independent reviewer reviews the package and writes `PREP3/reviews/live_package01.json` with schema
   `cycle3_live_package_review_v1`, status passed, approved, no blocking findings, and `package_files` exactly as
   printed. The reviewer covers:
   - the design doc;
   - `bridge.verify`;
   - the declared edits;
   - the A0 binding sites;
   - the CPU map;
   - the tests.

   After this record, any change to LV3 refuses every later step.

## 3. Shakedown (excluded, never science)

1. `CLI shakedown-schedule` writes `PREP3/live/shakedown_schedule01/live_pair_schedule.json` and its
   `seed_check.json` (no collision with any reservation).
2. `CLI prepare --kind shakedown --admission PREP3/live/admission01/admission.json --package-review PREP3/reviews/live_package01.json`
   writes `PREP3/live/shakedown_prepared01/shakedown_contract.json`, together with the implementation plan, the
   bridge record and the checkpoints.
3. `CLI stage-review-template --contract PREP3/live/shakedown_prepared01/shakedown_contract.json` prints the review
   fields. An independent reviewer writes `PREP3/reviews/live_shakedown_contract01.json` with approved, no blocking
   findings, `stage_contract` and `stage_contract_sha256`.
4. `CLI freeze --kind shakedown --contract PREP3/live/shakedown_prepared01/shakedown_contract.json --review PREP3/reviews/live_shakedown_contract01.json`
5. `CLI request --kind shakedown --stage PREP3/live/shakedown_prepared01/shakedown_freeze.json --name shakedown_driver01`
   prints the launch command.
6. In the **user's Terminal tab**, outside any Job without breakaway, run:
   `CLI launch --request PREP3/live/shakedown_driver01/driver_request.json --sha256 <printed hash>`.
   Then wait for `observed_driver_exit.json`. The cap is 24 h. Do not touch the machine meanwhile.
7. `CLI accept-shakedown --exit PREP3/live/shakedown_driver01/observed_driver_exit.json` writes
   `shakedown_check.json`. It requires a completed acceptance marked `shakedown_only`, every phase count, and the
   complete byte-integrity closure.
8. An independent reviewer writes `PREP3/reviews/live_shakedown_closeout01.json` with schema
   `cycle3_live_shakedown_closeout_v1`, approved, no blocking findings, and `shakedown_check`. The reviewer
   inspects:
   - the lane-closing artifacts (`shared_records` manifests, deleted streams verified);
   - check-phase affinities ([8]);
   - the phase log;
   - that no shakedown record sits under `PREP3/live/live01`.

   If the shakedown fails, stop and report. A fix means a new LV3 version, a new package review and a new shakedown.

## 4. Scientific live stage

1. `CLI prepare --kind scientific --admission PREP3/live/admission01/admission.json --package-review PREP3/reviews/live_package01.json`
   writes `PREP3/live/prepared01/scientific_contract.json`.
2. An independent stage review writes `PREP3/reviews/live_scientific_contract01.json`, using
   `CLI stage-review-template`. Then run
   `CLI freeze --kind scientific --contract PREP3/live/prepared01/scientific_contract.json --review PREP3/reviews/live_scientific_contract01.json`.
3. `CLI request --kind scientific --stage PREP3/live/prepared01/scientific_freeze.json --name scientific_driver01`.
   It refuses in three cases:
   - the shakedown closeout is missing;
   - the code differs from the shaken-down stage;
   - it is past the latest start.
4. In the user's Terminal tab:
   `CLI launch --request PREP3/live/scientific_driver01/driver_request.json --sha256 <printed hash>`.
   The cap is 168 h. A look runs every 400 games. The driver stops at the sequential boundary or after 3,600 games.
   Do not run other jobs on the machine. Pause and resume work exactly as in R2.

## 5. Acceptance and closeout

1. `CLI accept --request PREP3/live/scientific_driver01/driver_request.json` writes
   `PREP3/live/live_acceptance_scientific_driver01.json` (schema `cycle3_live_acceptance_v1`). It refuses any
   shakedown result.
2. An independent live closeout review checks the acceptance, the sequential result and the closure.
3. There is no automatic promotion and no next cycle. Adopting `cycle3_r0` is the user's decision.
