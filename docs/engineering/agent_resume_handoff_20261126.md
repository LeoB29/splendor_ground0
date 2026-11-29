# Resume handoff for a fresh implementing agent — 26 November 2026, 10:30 Paris

Short, readable entry point. `AGENT_CURRENT.md` (top sections) remains the detailed,
authoritative continuity record with every hash; this note does not replace it.

## 1. Where the project stands

**Live4096 is finished and closed.** The fine-tuned models beat EF8A, proven at 2,000 games:
54.1% pooled (+29 Elo measured; realistic true gain about +20 to +30 after early-stopping
bias). larger_r0 53.9%, larger_r1 54.3%, so the recipe gives consistent results. Recovered
three times after interruptions, all of them disclosed; independent audit passed. Final report:
`docs/engineering/splendorust_verified_live4096_and_audit_closeout_20261125.md`.

**The user adopted larger_r0** as the new working reference and teacher on 25 November,
and authorized one full cycle: collect, train, then compare. EF8A stays byte-identical
as the permanent anchor. Roadmap: `docs/strategy/splendorust_second_learning_cycle_20261125.md`.

**Cycle 2 is RUNNING unattended** (started 25 Nov ~22:10 Paris).
- OUT  = `outputs/splendorust_cycle2_20261125_01` (adoption.json, plan.json sha ac2f5cc2…)
- PREP = `outputs/splendorust_cycle2_preparation_20261125_01`
- Collection data = `outputs/splendorust_cycle2_collection_20261125_01/cells`

| Stage | What happens | Status at 10:30 on 26 Nov |
|---|---|---|
| 1. Collection | r0 self-play, 512 sims / 3 worlds / 120 s per move, four CPU lanes. 4,096 training games plus 256 sealed assessment games, which makes 4,352 games in 272 cells of 16 | **704 / 4,352 games** (44 of 272 cells accepted, c000–c043); c044 collecting. About 58 games/hour, so roughly 62 hours left. Rough finish: **night of 28–29 Nov** (estimate, not a promise) |
| 2. Training | Two fixed seeds, one pass each from r0's weights, with a fresh optimizer and the same recipe. Both final models and replays are fixed before the sealed games are opened | Launches automatically when collection is fully accepted |
| 3. Binding review | Independent approval of the exact new model files | Automatic |
| 4. Live test | cycle2 models vs r0 in swapped-seat pairs, same search. Looks every 400 games, maximum 3,600, same superiority/harm/futility rules. **cycle2_r0 is predesignated** | Automatic, after 8 fresh operational games pass |

The hard ceiling is **16 Dec 2026, 20:09 Paris**. It is a deadline, not a forecast.

## 2. Processes that must not be touched or duplicated

Check identities by command line plus birth time, never by PID alone.

- Collection observer `launch_v4 observer` (PID 16896 at handoff), which owns
  `pipeline_v4` (25252) and the current `execution_v4 worker` plus its lane children.
  Request `PREP/collection/scientific_driver02/driver_request.json`, sha e554f1dd….
- Succession observer `succession_launch_v3 observer` (6460), which owns coordinator `succession_v3` (39944).
  Folder `PREP/succession_v3/scientific_driver01`. It checks small receipts every 15 s. It waits on
  `collection_waiting.json`, which points to the e554 request.

**Do NOT launch a second collector, coordinator, trainer or live driver.** Do not edit any
frozen source under `tools/splendorust_cycle2_20261125/`, any frozen stage, plan, data or receipt.

## 3. What is and is not authorized

- Authorized: ordinary transitions that have already passed, i.e. collection → training → binding review → live test.
  No new user permission is needed for those.
- NOT authorized without the user's explicit go-ahead in chat:
  - retries, recoveries or relaunches after any failure;
  - resuming after a pause (the plan says a pause or failure **ends progression with saved evidence**);
  - a third cycle;
  - promoting any model;
  - deleting evidence;
  - committing or pushing.
- Corrected two-player rules only, and `verify_runtime_sources()` in every new worker (see AGENTS.md).
  Any fix goes into a NEW versioned file. Failed attempts stay recorded as failed.

## 4. The new agent's job

1. **Monitor read-only.** Progress = `ls PREP/collection/scientific_driver02/accepted_cells | wc -l`
   (×16 games); per-cell phases in `.../phases` (collect → replay → audit). Succession state:
   `*_waiting / intent / delegation / closed / result / observed_driver_exit / observer_result`
   receipts under `PREP/succession_v3/scientific_driver01` and later `PREP/training/scientific_driver01`,
   `PREP/live/...`. A result file alone is not proof; also confirm clean actual exits.
2. **On failure or stall**: do not restart anything. Preserve everything and diagnose from receipts and logs.
   Write a short incident note, then tell the user in plain language with a proposed fix. Wait for their go-ahead.
3. **At each stage boundary**: confirm independent acceptance happened. Update `AGENT_CURRENT.md`
   (CRLF line endings; prepend a new dated section) and give the user a one-paragraph plain-language update.
4. **When the live test ends**:
   - require full independent acceptance and clean shutdown of all owners and observers;
   - make 1–2 simple charts;
   - update the continuity files;
   - report under "What this result establishes / The next step / The broader picture";
   - recommend, but do not promote, a model.

## 5. Known operational risks

- **Windows Update rebooted the machine during live4096** (21 Nov). The user should pause
  updates for the whole cycle. Only the user can change that setting; the agent must not.
- **A DPC_WATCHDOG_VIOLATION blue-screen happened on 23 Nov** (driver unknown, not fixed).
  A crash now would end automatic progression and need a user-approved recovery.
- **Disk**: 118 GiB free at handoff. Old pre-18-Oct outputs were deleted on 21 Nov at the user's request
  (receipt `outputs/storage_cleanup_20261121_01`). Never delete evidence for space without asking.
- Normal and heavy everyday use of the PC is fine. Measured over the first 39,563 collection moves
  (c000–c043), the median move took 2.5 s and the slowest 7.2 s, against the 120 s limit.
  Times were unchanged during the hours the user was active. The search lanes are pinned to 4 of 20 logical CPUs
  (0/2/4/6), and the coordinators to 12–19. The real risks are a restart, shutdown, logoff or sleep;
  ending python processes; and exhausting RAM or disk. RAM had only ~4.8 GiB free of 31.8 at handoff,
  mostly the user's own apps. Sleep is set to "never" on mains (it is a desktop).

## 6. Repository state

Branch `leoba/machine-switch`. `AGENT_CURRENT.md` and `AGENT_HANDOFF.md` are modified, with many untracked
docs, tools and tests from live4096 and cycle 2. Nothing has been committed since 2379b08. Commit only when the user asks:
use `git -c core.autocrlf=false`, and exclude `outputs/`, `external/`, `.codex_*`, `tmp/`, `output/`.

Talk to the user in plain language. They prefer short, concrete status over hashes and jargon.
