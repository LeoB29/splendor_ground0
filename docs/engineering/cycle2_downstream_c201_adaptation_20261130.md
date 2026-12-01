# Downstream coordinator adapted to the c201 collection — 30 November 2026

Author: Claude Code advisor (session 9b4ca6e0), at the user's request ("You build it here").
This is engineering work on the untracked downstream candidate. It approves nothing and launches nothing.

## Why

- Cycle 2 collection finished and passed on 30 Nov at 18:49:54 Paris (4352 games), from the c201 rerun driver
  `PREP/collection/scientific_recovery_c201_01` (request `9d48aeda…`).
- No coordinator was waiting. The 29 Nov waiting queue (`PREP/succession_recovery_20261129/scientific_driver01`,
  request `fc7764a2…`) had stopped itself on 29 Nov at 15:59, when it read the failed c157-route collection result.
- The downstream candidate (`tools/splendorust_cycle2_downstream_20261129` and the `*_downstream_20261129`
  packages) was written to take over from that queue by a forced retirement, and to wait on the c157-route collection.
  It is now adapted to a self-stopped predecessor and to the c201 collection.

## Changes (all in the untracked candidate; no frozen file touched)

| File | Change |
|---|---|
| `handover.py` | Rewritten. `verify_self_stop` and `verify_stopped_queue` replace the forced-retirement check (`verify_retirement`, `verify_retired_queue`). New constants: `SUCCESSOR = PREP/downstream_c201_01/scientific_driver`, `COLLECTION`, `COLLECTION_SHA`, `STOP`, `WAIT`. |
| `queue.py` | Config key `retiring_queue_request` → `predecessor_queue_request`; schema `cycle2_downstream_configuration_c201_v1`; collection driver `launch_recovery_c201`; `accepted_collection` adds the c201 checks; the predecessor receipt is `predecessor_stopped.json`. |
| `queue_launcher.py` | Calls `verify_stopped_queue`; c201 message. |
| `prepare.py` | New destination `downstream_c201_01` for every contract and runtime folder; the queue configuration sets `predecessor_queue_request` and the c201 `collection_request`; the queue contract also binds `inventory.c201_sources()`. |
| `inventory.py` | `c201_sources()`: `reproduction_c201.py`, `launch_recovery_c201.py`, `pipeline_recovery_c201.py` and `failed_complete_c201.json`, the same bytes the collection stage froze. |
| `qualify.py` | New. A single-use trainer qualification on the approved candidate qualification stage, mirroring `PREP/training/actual_qualification01`. It has a `--dry-run` mode against the unsigned contract. |
| `__init__.py` | Docstring. |
| `tests/test_handover.py` | Rewritten against the real predecessor files (read-only), with mutation cases. |
| `tests/test_collection_c201.py` | New. Real admission of the finished collection, plus mutation cases. |
| `tests/test_supervision.py` | The collection driver is now `launch_recovery_c201`. |

R1 and S1–S3 from `cycle2_downstream_review_20261129.md` were already applied on 29 Nov and are unchanged:
the 90 s database wait, the 30 s cleanup floor, the 60 s clean-exit waits, and the clock-less boundary.

## What the new checks require

**Predecessor (self-stopped):**
- the exact request `fc7764a2…`;
- `driver_result.json` has status failed, payload `None` and no delegations, and its error ends with
  "Failed or alien driver result stops succession", raised from `completed_driver` inside the collection `wait_driver`;
- the observed exit is nonzero and bound to that result, with `cleanup_errors` `[]`, the observer failed, and the exact
  predecessor command;
- the Job is empty and fully accounted (forced retirement after the nonzero exit), and no identity is alive;
- the collection it waited on is the c157-route request bound as `prior_request` by the c201 recovery contract, and its
  result is failed;
- no `collection_closed.json`, intents or delegations, and every old downstream folder is unused;
- the plan, clone recovery and polling are the same as the old configuration;
- the successor waits on exactly the c201 request `9d48aeda…`.

**Collection admission (`accepted_collection`):**
- the closed driver is the c201 root;
- the c137 and c157 receipts in the payload equal the ones bound by `reproduction_c201.contract()`;
- the c201 receipt is `scientific_recovery_c201_01/c201_rerun_comparison.json` and equals a fresh
  `reproduction_c201.compare_batch(COPY)`: 16 games, 854 plies, the 11 fields, failed historical execution;
- the existing c157 and c137 re-comparisons, 4352 games, and the independent collection acceptance are unchanged.

## Verification so far

- Real predecessor: `verify_stopped_queue` passes (9 s).
- Real collection: `completed_driver` (with `launch_recovery_c201.validate_driver_exit`) and the full
  `accepted_collection` pass in 62 s, including all three batch re-comparisons and `corpus.validate_collection_exit`.
- The candidate trainer's `corpus.collection_manifest(..., 'train')` accepts the real training manifest: 4096 games,
  16 of them from the amended c201 folder.
- `test_handover.py` and `test_collection_c201.py`: 37 passed (86 s).

## Independent code review (30 Nov)

- **Reviewer:** a fresh Claude subagent, read-only. It was given only file paths, facts and questions.
- **Verdict:** "APPROVE WITH NON-BLOCKING NOTES", no blocking findings.
- **What it checked:**
  - every predicate against the real records;
  - `launch_recovery_c201` API compatibility with the queue;
  - that the queue never launches collection;
  - the config key set and the import closure: 1447 sources, every imported repo module bound;
  - that `qualify.py` mirrors the original request;
  - 13 extra negative cases of its own.
- **Notes applied afterwards:**
  1. The handover now also requires the observer error to end with "Observed driver exit zero" and `custody.actual_exit_confirmed`.
  2. `verify_stopped_queue` now checks that the c201 request's stage binds exactly `recovery_c201_01/recovery_contract.json`, that it equals `reproduction_c201.contract()`, and the prior request sha.
  3. New downstream folders must be disjoint from the old ones and from `SUCCESSOR`.
  4. `verify_runtime_sources()` now runs first in `Coordinator.__init__`.
  5. More negative tests: observer error, identities, swapped exit codes, owned identities, a reused old folder, a different waited collection, the failed c157-route collection refused by `completed_driver`, and `qualify.arguments` mirroring and refusals.
  6. Docstring fix.
- **Notes left as they are (pre-existing, as in the approved predecessor):**
  - the inherited qualification stage lists the scientific modes too; `qualify.py` and the queue pin the mode;
  - the five package `__init__.py` files are outside the source closure;
  - the frozen reproduction modules hash the original c157 and c201 `coordinator.sqlite` as raw bytes (not a database connection);
  - end-of-run re-checks fail closed after any source edit or a reboot.
- **Tests after the fixes:** `test_handover.py` and `test_collection_c201.py`, 48 passed (94 s).

## Stage approvals and preparation runs (30 Nov evening)

The user approved running the preparation checks ("Yes, run them"). The coordinator launch still needs the user's go-ahead.
Every approval below came from a fresh, read-only Claude reviewer: "APPROVE WITH NON-BLOCKING NOTES", no blocking findings.
Approval records are in `PREP/reviews/downstream_c201_*_contract01.json`, and each frozen stage is the contract plus that record.
Helper scripts were kept out of the frozen packages: `connector_contract.py`, `approve.py`, `qualify02.py`, `connector_run.py` and `negative_run.py`, in the session scratchpad.

| Step | Artifact | Result |
|---|---|---|
| Unsigned training contracts | `PREP/downstream_c201_01/training/{implementation_plan,qualification_contract,scientific_contract}.json` (a2438579…, cf99cc42…, aa988a9a…) | Built by `prepare.training_contracts()`; `qualify --dry-run` OK |
| Training approval | `training/qualification_freeze.json` ac66b035…, `training/scientific_freeze.json` 28dc9526… | Only `sources`, `implementation_plan` and the review differ from freeze03; recipe unchanged |
| Trainer qualification, attempt 01 | `PREP/training/downstream_c201_01/actual_qualification01/request.json` only | Stopped in `validate_request` with MemoryError before any worker started. The system was out of commit memory (69.7/71.8 GB, Firefox about 23 GB and Factorio about 5 GB). Preserved. |
| Trainer qualification, attempt 02 | `.../actual_qualification02/observed_exit.json` 3f9f8b9f… | **passed** (66 s); frozen `qualify.run` with only the folder changed |
| Connector contract and approval | `binding_connector/stage_contract.json` 3615445e…, `stage_freeze.json` 98278283… | `connector_freeze01` with the candidate sources |
| Connector run | `binding_connector/actual_connector01/observed_exit.json` 764ff562… | **passed_qualification**: 7 mutations rejected, 0 model calls |
| Binding-review contract and approval | `binding/{static_inventory,template,stage_contract}.json` (f6f154f2…, c8ba3458…, 7d3d097f…), `binding/stage_freeze.json` b1caf526… | Built by `prepare.binding_contract`; template changes limited to the training stage, inventory and new folders |
| Negative binding review | `binding/actual_negative01/observed_exit.json` f5c5776a… | **refused** invalid inputs ("Only eight frozen binding inputs"), exit 1, clean custody |
| Unsigned coordinator contract | `queue/stage_contract.json` fc0caa12…, `queue/configuration.json` 2bb79fd8… | Built by `prepare.queue_contract`; key set, c201 request and predecessor checked |

Reviewer notes kept for later:
- **(binding N1)** `tools/splendorust_cycle2_collection_20261125_v3/service.py` runs in the binding and live supervisors, through `job_snapshot`, but is bound only indirectly: by the training stage, the inherited queue stage and the final live contract.
- Any edit to the four downstream packages now invalidates every stage.
- The packages are untracked in git; a snapshot commit would protect them.

## Coordinator approval and launch request

- Coordinator stage: `queue/stage_freeze.json` cad9f086…. Review record `downstream_c201_queue_contract01.json`; canonical contract digest eea5ccf4….
- Launch request, prepared but **not launched**: `PREP/downstream_c201_01/scientific_driver/driver_request.json`, sha256 `976a0d55c12e769817fc152f69b5edad80f1059e48aa216c28a48d5441c70aa9`.
- Launch, after the user's go-ahead, from the repo root in an unsandboxed terminal:
  `C:\Users\leoba\anaconda3\python.exe -B -m tools.splendorust_cycle2_downstream_20261129.queue_launcher launch --request "<abs path>" --sha256 976a0d55…`
- Launch-day conditions from the reviewer:
  - free memory first;
  - pause Windows Update and keep sleep off, because the release is bound to this boot;
  - free another 15–20 GB of disk before live starts (about 2 days in);
  - edit no package `.py` file until the route ends.

## Launch (1 December 2026, 00:53 Paris)

- Go-ahead from the user: "Factorio closed and updates paused, launch it". Launched from terminal tab c1.
- Pre-launch state:
  - commit 42.1/65.8 GB;
  - C: 62.5 GB free;
  - no Python process running.
- Launch receipt: `scientific_driver/launch_receipt.json`, sha256 c5436455…, status launched.
- Progress:
  - 00:53:50 predecessor admitted (`predecessor_stopped.json`);
  - 00:54:03 `collection_closed.json`;
  - 00:55:20 training intent (training request 5c6f8c7e…);
  - 00:55:55 the training_cache phase worker started.
- All stderr logs were empty a few minutes after launch.

## Open points

- Test outputs still go to the old test-only folders (`PREP/downstream_20261129_01/test_runs`,
  `PREP/training/downstream_20261129_01/tests`). These are no longer production destinations.
- The untracked-member risk at a delegated driver's final exit remains, as before: a failed exit stops progression,
  with no automatic acceptance.
