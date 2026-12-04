# Third learning cycle: draft plan for approval

4 December 2026. **DRAFT. Not approved.** This note authorizes nothing: no code freeze,
collection, training, live play or storage cleanup. It is the advisor's proposal for
the user to approve, change or reject. It does not change any historical experiment,
frozen package, bound document or evidence.

## Where we stand

On 4 December the user approved adopting **cycle2_r0** as the working reference and
data teacher ("let's adopt it"). EF8A stays the permanent historical anchor and
larger_r0 stays preserved as cycle2_r0's parent.

- Adoption record: `outputs/splendorust_cycle2_adoption_20261204_01/adoption.json`,
  sha256 `0be3dc5aa7ad22659cbcfbc59544a44f4cf2cada007fc56f20a3826a6daeed0b`, written by
  `tools/splendorust_cycle2_adoption_20261204/adoption.py`.
- It binds the accepted R2 result
  (`recovery_acceptance_scientific_driver02.json`, sha256 `c8bb0b97…`) and cycle2_r0's
  exact weights (tensor digest `b1cfd8a0b8aa839dd365524d93878b467145d00b4c87adaeae79d1362ff1a323`,
  state export `bbe30d7e…`, 512-simulation research profile `1601c2ed…`).
- Cycle 2 result against larger_r0: 53.875% pooled over 2,000 games, sequential interval
  50.67–57.07%, stopped for superiority at the fifth check, about +27 Elo. The designated
  cycle2_r0 scored 52.2% on its own 500 pairs, passing the agreed sanity rule; it is not
  separately proven better. cycle2_r1 (55.55%) was not selected.
- Cycle 1 gained a similar amount over EF8A (54.10%). Two gains of this size suggest
  roughly +55 Elo over EF8A in total, but that has **not** been measured directly.

## The question for cycle 3

Does the improvement compound a second time? Cycle 2 showed that games from an improved
player can train a stronger successor once more. Keeping the recipe fixed makes cycle 3 a
clean repeat of that question. Changing the recipe at the same time would make a pass or
fail hard to interpret.

## Proposed cycle (same recipe as cycle 2)

1. **Collect** 4,096 new training games plus 256 new sealed held-out games, with cycle2_r0
   in both seats. Earlier corpora stay preserved and are not counted as new data.
2. **Train** two fixed seeds for one complete pass, both starting from cycle2_r0's exact
   model weights with fresh optimizer state. Architecture, both heads, learning rate,
   policy target and the outcome/search value mixture stay unchanged. Two new seeds are
   registered before collection. The update count comes from the accepted positions.
3. **Keep the held-out games sealed** until both final models and their exact last-update
   replays are committed. They describe learning behaviour only and cannot select a
   checkpoint, seed or recipe.
4. **Test** both successors against cycle2_r0 in fresh swapped-seat pairs with equal
   search: 512 simulations, three worlds, 120 seconds per complete move (119-second
   internal guard), timeouts count as losses. Same sequential test: a check every 400
   games, at most 3,600 games, the same superiority, harm and futility rules.
   **Predesignate cycle3_r0**, whichever seed scores higher. Adoption again needs a
   proven pooled result, cycle3_r0's own score above 50%, and the user's explicit yes.

All collection, fitting and evaluation use the corrected two-player rules
(`docs/engineering/future_training_rules_20261021.md`), bind the corrected ruleset and
catalogue in new metadata, and call `verify_runtime_sources()` in every worker. Old
targets are never relabelled. Teacher and parent identity bind to the adoption record above.

## What changes: engineering only

Cycle 2 reached its result in about 9 days from its clock start (25 Nov 20:09 to the
accepted result on 4 Dec), but needed three collection recoveries and a live-clock
recovery whose first attempt also failed. Cycle 3 should start from the routes that
actually finished, with their fixes built in and qualified before launch rather than
added mid-run:

- **Collection** stopped three times: c137 (all games saved, but the lane workers did not
  exit cleanly, so the batch was recovered by exact reproduction), c157 (a system-wide
  disk write stall while Windows Update was active locked the coordinator database) and
  c201 (an unidentified short-lived extra process in a lane's Windows Job at close).
  Build in the bounded process-list sampling, the longer bounded database wait and
  job-list retries for inner workers, and a reviewed treatment of an untracked Job member.
  Pause Windows Update for the run.
- **Live play** stopped at its first move: the clock check compared two different Windows
  clocks on Python 3.12. The accepted R2 route uses one clock (perf_counter). Run the real
  admitted-decision path on the real interpreter before freezing.
- **Recovery R1** failed at its first write: an output folder lay outside the publisher's
  allowed boundary. Test that every output path is publishable before freezing.

All of this goes into new versioned cycle-3 packages. Frozen cycle-2 packages, stages,
evidence and documents are not edited. Independent review and a source freeze still come
before each stage, and only passed acceptance with clean actual exits releases the next
stage. Ceilings as before: 21 days overall, 19 days for model work. These are ceilings,
not an estimate.

## Prerequisite: disk space

C: has only about **31 GB free** (4 December). It was 137 GB free on 1 December. The
cycle-2 collection alone holds about 73 GiB and the R2 live evidence about 16 GB. Cycle 2's
plan kept a 16 GiB final reserve and a 5 GiB floor. Cycle 3 cannot start safely without a
cleanup. Next step: measure where the space went, then propose a receipted cleanup in the
established pattern (delete bulk game data, keep all records, never delete anything a
frozen contract names). That cleanup needs its own explicit yes.

## Decisions for the user

1. **Approve the cycle as written** (same recipe, cycle2_r0 as teacher and opponent,
   predesignated cycle3_r0)?
2. **Direct check against EF8A?** Options:
   - none, as in cycle 2;
   - **(advisor's recommendation)** a fixed 800-game, descriptive-only comparison of
     cycle2_r0 against EF8A, run after cycle 3's live test so it cannot delay or
     interfere with it. It would measure whether the two gains really added up. It has
     no stopping rule and no adoption role, and would take about 1–1.5 days.
3. **Storage**: may the advisor measure disk use now and bring a cleanup proposal?

## Outside this cycle

The faster-evaluation work (`docs/engineering/splendorust_batched_evaluation_brief_20261202.md`)
stays a separate engineering task. R2 has now exited, so its first measurements could be
approved separately. A faster route would only enter a later cycle after qualification.
Recipe, network size, search budget, six-world, GPU and external-opponent changes are also
outside this cycle. So are the pre-reveal token-return/noble restriction and the
forced-pass/deadlock conventions. No automatic fourth cycle or promotion.
