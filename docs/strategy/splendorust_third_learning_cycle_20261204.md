# Third learning cycle: draft plan for approval

4 December 2026, revised 5 December 2026. **DRAFT. Not approved.** This note authorizes
nothing: no code freeze, measurement, collection, training, live play or storage
cleanup. It is the advisor's proposal for the user to approve, change or reject. It
does not change any historical experiment, frozen package, bound document or evidence.

The 5 December revision folds in the reviewed comments of
`docs/strategy/splendorust_speed_priorities_and_cycle3_comments_20261205.md`. The user
intends to try speed improvements before cycle 3 starts.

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
  separately proven better. cycle2_r1 (55.55%) was not selected. The 3.3-point gap
  between the seeds is 1.5 standard errors, within what chance explains.
- **Distance from EF8A, not measured directly.**
  - The adopted models' own scores are larger_r0 53.9% against EF8A (+27 Elo) and
    cycle2_r0 52.2% against larger_r0 (+15). That adds up to about +42 Elo, or about 56%.
  - Adding the pooled results instead gives about +55 Elo (58%), but they include the
    unadopted r1 seeds.
  - Both figures are uncertain. cycle2_r0's own score alone spans about −6 to +36 Elo,
    and pooled scores at a superiority stop tend to run high.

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

## What the live test is likely to do

Gains often shrink from one cycle to the next. Advisor simulation of the unchanged
frozen rule (live4096_sequential_v1 code, cross-checked on 300 paths), with R2's pair
outcomes reweighted to each assumed true gain. It reproduces the original qualification
at +17 Elo (81.5% against 81.6% proven).

| True gain | Proven better | Futility stop | Unresolved at 3,600 | Average games | Past 2,000 games |
|---|---|---|---|---|---|
| +27 Elo | 99.6% | 0.2% | 0.2% | 1,920 | 26% |
| +17 Elo (design target) | 80.5% | 10.3% | 9.2% | 2,690 | 74% |
| +15 Elo | 69.6% | 17.4% | 12.9% | 2,800 | 80% |
| +10 Elo | 36.0% | 45.1% | 18.9% | 2,900 | 85% |

So cycle 3's test will probably run longer than cycle 2's, which stopped at 2,000 games.
At R2's speed (about 15 h per 400-game block, 12.5–16.2 h measured), all 3,600 games
would take about 140–150 h including final acceptance. R2's live phase had a 168 h cap.
**The cycle-3 live time cap must be sized for a full 3,600-game run at measured block
times**, not at cycle 2's actual length.

## What a non-pass means (decided now, before any data)

- **Proven better:** the adoption decision as usual. Nothing is promoted automatically.
- **Futility stop or unresolved at 3,600 games:** cycle2_r0 stays the working reference.
  "Unresolved" does not mean "equal". The same recipe is not simply rerun. Any next step
  is a separate decision about changing the recipe (for example more games per cycle or
  more passes), with its own plan.
- **Harm:** cycle2_r0 stays the reference, and the advisor reports to the user before
  anything else is planned.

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

## Speed work before cycle 3

The user wants to try speed improvements first. To keep cycle 3 a clean repeat:

- **Time box.** The user sets a fixed period for the speed work before it starts.
  Only improvements qualified within it enter cycle 3; the rest wait for cycle 4.
- **Prefer speed-ups that leave the player unchanged.** Cheaper checks are the main one:
  in R2, play was only about 24 of 72 hours across the five blocks. Every verification
  guarantee and record stays; only the cost may drop.
  - Profile the audit first. Block 4's audit stored 112,229 files for 22,340 moves in
    about 5.9 h, roughly 5 files per second. Its CPU use has not been measured.
  - Explain why the gaps between phases grew (1.1 h in block 2, about 2 h in blocks 4–5).
  - Re-measure the share of collection time spent on checks from cycle 2's own records;
    the 26–30% figure comes from a 5 November test of the older EF8A-era collector.
  - **Audit each game as soon as it finishes, while the block is still playing.** This
    keeps the frozen wait-before-next-block barrier. Removing that barrier (playing block
    k+1 during block k's audit) would change the frozen statistical settings that the
    original qualification is tied to, so it would need a new statistical qualification,
    not only an engineering review.
  - There is CPU room for this. Across all 109,230 R2 moves the median took 2.9 s, 99.9%
    took under 7 s and the slowest 34 s, against the 120 s limit; none took over 60 s.
- **No GPU route in cycle 3.** Its arithmetic differs slightly from the CPU route, so the
  teacher could choose different moves in close positions. Even "collection only" would
  then produce data from a slightly different player. The GPU route waits for cycle 4,
  unless it is first shown to choose identical moves and the user approves that binding.
- **Same recipe.** Speed changes must not alter 512 simulations, three worlds, cpuct, the
  120 s move allowance, precision or the network.

## Prerequisite: disk space

C: has only about **31 GB free** (4 December). It was 137 GB free on 1 December. The
cycle-2 collection alone holds about 73 GiB and the R2 live evidence about 16 GB. Cycle 2's
plan kept a 16 GiB final reserve and a 5 GiB floor. Cycle 3 cannot start safely without a
cleanup. Next step: measure where the space went, then propose a receipted cleanup in the
established pattern (delete bulk game data, keep all records, never delete anything a
frozen contract names). That cleanup needs its own explicit yes.

## Decisions for the user

1. **Approve the cycle as written**: same recipe, cycle2_r0 as teacher and opponent,
   predesignated cycle3_r0, the non-pass meanings above, and a live time cap sized for
   3,600 games.
2. **Time box for the speed work**: how long, before cycle 3 starts.
3. **Direct check against EF8A**: a fixed 800-game, descriptive-only comparison of
   cycle2_r0 against EF8A, with no stopping rule and no adoption role, about 1.5 days.
   - What it can show: whether cycle2_r0 has fallen back against the anchor, for example
     by learning to beat larger_r0 specifically. Expected about 56%, ±3.4 points (±24 Elo).
   - What it cannot show: how much cycle 2 added. +27, +42 and +55 Elo all lie within
     the noise. Measuring that to ±10 Elo would need about 4,500 games.
   - Reading fixed in advance: if the upper end of its 95% interval is below 53.9%
     (larger_r0's own score against EF8A), pause before cycle 3 and discuss; otherwise
     proceed.
   - **Advisor's recommendation on timing:**
     - **before cycle 3** if the live code changes (for example cheaper checks), because
       it is then the new code's first real run at low stakes. It adds about 1.5 days
       before cycle 3, and the new live code must be ready first.
     - **after cycle 3**, or not at all, if cycle 3 reuses R2's live route unchanged.
4. **Storage**: may the advisor measure disk use now and bring a cleanup proposal?

## Outside this cycle

The faster-evaluation work (`docs/engineering/splendorust_batched_evaluation_brief_20261202.md`)
stays a separate engineering task. Its Phase 0 measurements could be approved separately
now that R2 has exited. A GPU route would only enter a later cycle after qualification.
Recipe, network size, search budget, six-world, GPU and external-opponent changes are also
outside this cycle. So are the pre-reveal token-return/noble restriction and the
forced-pass/deadlock conventions. No automatic fourth cycle or promotion.
