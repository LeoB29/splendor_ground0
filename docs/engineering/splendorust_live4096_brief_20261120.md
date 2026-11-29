# Live test: do the 4,096-game models beat EF8A?

20 November 2026. **Brief for the implementing agent. Preparation only: build,
test, review and freeze. Do not launch.** The user will authorize the launch
separately, after a quiet-machine check. The user asked for this plan in the
advisory session ("let's plan the live test, prepare everything"). The brief was
revised after one independent review (verdict: approve with changes; all findings
applied below).

## Why this test

The training4096 study (accepted; freeze `c1a14396…`; closeout
`outputs/splendorust_training4096_closeout_20261120/`) showed a clear offline gain.
The two one-pass models trained on 4,096 games (`larger_r0`, `larger_r1`) closed
6.5% of the teacher gap, against 4.7% for the historical 1,024-game one-pass
models. Playing strength was not tested. The closeout recommends a fresh paired
live comparison of **both** fixed larger-corpus checkpoints against the original
EF8A at a matched search budget, prospectively powered for modest gains. It
rules out best-seed selection, ensembles, automatic promotion, new collection
and extra training arms.

The previous live screen of trained models (full-corpus study, 12 November, 128
simulations) scored 53.75% for the 1,024-game mixed models against EF8A, with a
97.5% interval of [48.50, 58.875]. That was unresolved, so small gains remain
plausible but unproven.

## Players (all fixed; no selection)

| Role | Model | Committed manifest (SHA256) | Weights SHA256 |
|---|---|---|---|
| Candidate A | `larger_r0` (seed 202611071) | `outputs/splendorust_training4096_20261120_01/jobs/larger_r0/worker/checkpoints/7101/checkpoint_manifest.json` (`559c0e90…`) | `1965afb0043dfb5a49d2e18aa3f4417c3d147331336af739b3c4051c69125aeb` |
| Candidate B | `larger_r1` (seed 202611072) | `…/jobs/larger_r1/worker/checkpoints/7101/checkpoint_manifest.json` (`69e9b1c8…`) | `df0c2d5903318ecbe7bab856fdaa0306b52a7804d5d448b8f14a33527f7dd945` |
| Reference | EF8A | `outputs/external_opponent_search_20261018_02/splendorust_model.pt` (`ef8a4521…`) | `32cdd9466befc527d265a356be65200c3666a4fa8a82cfefdc40b327b2f529db` |

Bind them through `outputs/splendorust_training4096_20261120_01/all_checkpoints_committed.json`.
The final step is 7101; no other step, seed or arm is eligible. All three players
use identical search: 512 total simulations, three worlds, cpuct 0.4, depth 64,
dynamic FPU, float32, CPU, inference batch 1, the original shared-stream mode, and
the six-world study's move guards (119 s internal, 120 s external). The only
difference between players is the network weights. Disclose the inherited
internal conventions unchanged: the late-game native heuristic, forced pass and
deadlock handling, and pre-reveal auxiliary choices.

**Importing the candidates.** Import them state-only: copy the exact committed
float32 tensors into the unchanged model. Use
`tools/splendorust_full_corpus_20261110/strength/checkpoint.py` as a pattern, but
write a new importer for this study. That file's identity checks are hard-wired
to the full-corpus checkpoints (step 1782, schema
`learning_diagnostic_checkpoint_manifest_v1`, 57,022 records). Training4096 uses
schema `training4096_checkpoint_manifest_v1`: step 7101, 227,203 records, last
batch 3, 4,096 games. The tensor layout (81 tensors) and model source `0a554cd2…`
are the same, so state-only import is feasible.

Check each loaded network:
- it reproduces its committed weights hash and passes the 11-case graph parity;
- on fixed qualification positions, its outputs match the training-side model
  exactly, or within a tolerance declared before any model runs if the graph
  differs;
- EF8A goes through the same loading and inference route as the candidates, so
  all three players differ only in their weights.

A numerical rejection is a valid stop, not something to tune around.

## Corrected rules (mandatory)

Follow `docs/engineering/future_training_rules_20261021.md` and AGENTS.md: the
corrected two-player environment, ruleset `splendor_base_qualified_rules_20261018_v1`,
catalogue `db4776918e612eee5a6f2617719c85ec5f413d592bbab0a64058babc83a70312`,
turn contract `atomic_prereveal_completed_turn_v1`. Call `verify_runtime_sources()`
once at startup in every worker. The chosen entry point must integrate the
policy's checks and pass its end-to-end counterexamples before launch. No
historical default environment, old decoder or legacy loader.

## Design

**Each candidate gets its own setups.** Each fresh setup is played by exactly one
candidate, twice against EF8A with seats swapped: one *pair*.
- Within each 400-game block, 100 pairs go to `larger_r0` and 100 to `larger_r1`,
  interleaved in a fixed, frozen order.
- Draws score ½. Scores are from the candidate's side. The pair score is the mean
  of its two games.

**Why separate setups.** Both candidates were fine-tuned from EF8A at learning
rate 1e-5, and search seeds derive from the position. Their games from the same
setup could therefore be nearly identical. Counting such games as independent
would inflate the false-positive rate: in Gaussian checks, sharing setups raised
it to about 3–4.5% for within-setup correlations of 0.1–0.3. Separate setups make
pairs independent, at no extra cost.

**Primary question.** Is the score of the 4,096-game recipe above 50% against
EF8A at 512 simulations? The statistic is the mean pair score over all complete
pairs of both candidates, balanced by design. One-sided false-positive
allowance: 2.5%, the same standard as the six-world study.

**Sequential checker.** Reuse the qualified six-world checker
(`tools/splendorust_sixworld512_20261114_v2/sequential.py` and
`statistical_qualification.py`). Keep unchanged:
- the unit, `complete_swapped_seat_pair`;
- looks after 200, 400, …, 1,800 pairs (400, 800, …, 3,600 games): nine looks,
  maximum **3,600 games / 1,800 pairs**;
- `OBF_CONSTANT = 2.18`;
- both Student/skew tail guards and the pair-variance floor 0.05.

Its version 1 without the guards failed the finite null grid (3.07%); version 2
passed (2.17%). Change only what this design needs:
- remove the teacher-noninferiority tier;
- set the harm boundary at 50% instead of 48%;
- simplify futility as below.

Requalify on the finite null grid. **Null error must be ≤ 2.5%**, a hard
requirement. Report power at +17 Elo. It is expected around 0.79–0.82, and it is
**not a launch gate**. If it comes out below 0.75, report to the user before
freezing. Never tune the boundary to raise it.

**Stopping rules**, checked at each look in this order:
1. **Proven better:** the adjusted lower bound L > 50%. Stop.
2. **Proven worse:** the adjusted upper bound U < 50%. Stop.
3. **Maximum sample:** at 3,600 games, classify by rules 1–2; otherwise unresolved.
4. **Futility (from 800 games):** if conditional power to prove superiority under
   the +17 Elo planning alternative (score 52.44%) is below 10%, stop as
   unresolved.

No sample extension, threshold change, seed selection or subgroup decision.

**Looks use schedule order, not finishing order.** Look *k* uses exactly the first
200k pairs of the frozen schedule. Games that finish first tend to be shorter,
and game length can correlate with the result, so "whatever has finished" would
bias the score. Put a barrier at each look: lanes finish the block, the replay
check runs, the look is computed, and only then does the next block start. Any
game outside the decision set is preserved and reported, never scored.

**Seeds and seats.** Report each candidate's own score with an ordinary 95%
interval; these are descriptive, with about 900 pairs each at most. Report seats
as diagnostics.

## Outcome rules

**USER DECISION REQUIRED BEFORE FREEZE: which rule decides "better"?**
The training4096 closeout said to "keep existing promotion rules". The historical
gates for trained models were:
- official score ≥ 55%;
- lower 95% bound > 50%;
- each seat ≥ 50%.

The six-world comparison (14 November) dropped the 55% and each-seat gates, but
that approval covered a search-setting change, not a new network. The 55% bar
needs about +35 Elo. Under it, a real gain of +15–25 Elo would almost certainly
count as "not promoted". The advisor recommends the superiority rule below. The
historical gates must be reported descriptively either way. The user's choice is
recorded here:

> Chosen rule: ________ (filled in after the user confirms)

**Recommended table (superiority rule).** L and U are the sequentially adjusted
bounds at the stopping look.

| Result | Evidence | Reading |
|---|---|---|
| Proven better | L > 50% | The 4,096-game recipe (both seeds pooled) beats EF8A at 512. This supports adopting **`larger_r0`** (designated now, before any game) as the new reference and next teacher, if its own score is above 50%. `larger_r0` on its own is **not** proven better; the above-50% check is a pre-declared sanity condition. The user decides; nothing is promoted automatically. |
| Proven worse | U < 50% | Keep EF8A. The offline gain did not carry into play at 512. |
| Futility stop or maximum sample without either | — | Unresolved. Keep EF8A. Any gain is probably below about +17 Elo. **Not** proof of equality. |

`larger_r0` is designated in advance so the seed that happened to score higher is
never picked. If the two seed scores clearly disagree, report it; do not switch
the designated model.

## Planning numbers (model-free; not a guarantee)

Gaussian simulation with the 1 November pair variance 0.1151, plus a sensitivity
case at 0.125, the checker's constant 2.18, no tail guards:
`docs/engineering/splendorust_live4096_planning_sim_20261120.py`. The real
checker's guards lower power slightly.

| True gain | Score | P(prove better) | Mean games |
|---|---:|---:|---:|
| none | 50.0% | ~1.9% | ~2,250 |
| +10 Elo | 51.4% | ~35–38% | ~2,900 |
| +17 Elo | 52.4% | ~79–82% | ~2,650–2,700 |
| +25 Elo | 53.6% | ~98–99% | ~2,000–2,100 |

Gains near +10 Elo will usually stay unresolved. Say so plainly in the report.

## Running in parallel (the main time saving)

Use four parallel lanes, as in the 20 November parallel-throughput pilot
(`tools/splendorust_parallel_throughput_20261120/live/`):
- one model service per lane, on logical CPUs 0, 2, 4 and 6 (one per physical P-core);
- controllers and supervision on CPUs 12–19.

In that pilot's live stage, four lanes gave **50.0 games/h against 19.0 for one
lane (2.64×)**. All 884 decisions were identical across the two set-ups, as were
root visits, value bytes and outcomes. Phase times were stable. Those games were
EF8A against EF8A; this matchup has the same architecture and search, so speed
should be similar. That pilot failed later, in its collection stage, and was never
independently accepted. Treat its live numbers as strong in-run evidence, not as
accepted qualification. This study qualifies its own route.

**Copy, don't import, the pilot's live modules.** Copy what is needed into the new
package and fix the bug below there. Do not import from the unaccepted pilot.

**Three networks per lane (new code).** The inherited live adapter assumes one
unchanged EF8A model and builds one graph, and the full-corpus study ran one model
per service.
- Each lane's single service holds three model/graph pairs keyed by weights hash.
- Each pair passes its own graph parity.
- Every player uses the same inference route.
- Lanes pull games from one ordered queue, so any lane can play any game.

Peak RSS is expected around 2–3 GB in total; the pilot peaked at 2.2 GB with one
network per lane. Set the caps from the qualification run.

**Known bug: do not inherit it.** The pilot failed because a worker read a file
that another process had created but not yet written. Non-atomic writers of
polled files in that package:
- `collection/launch.py:49` (`release.json`; failed);
- `launcher.py:24` (`root_release.json`, read at `owner.py:249`);
- `collection/collector.py:39` (`ready.json`, polled at `launch.py:44`).

(`owner.json` is already written atomically; `runtime.py:31` is only a latent
reader pattern.) Every writer of a file another process waits for must publish
it atomically: write a temporary name, fsync, then rename. Readers must also
reject a partial file with a bounded retry. Add a test that starts the readers
*before* the file is published; the pilot's tests never did this.

**Same moves in parallel.** At each barrier, before the look, replay serially on
one lane:
- the first `larger_r0` pair and the first `larger_r1` pair of that block (4
  games per block, at most 36 games);
- plus all operational games.

Require identical actions, root visits, value bytes and outcomes. Any mismatch is
technical incompletion.

**Expected time:** about 50 games/h, so typically 45–60 hours and at most about
72 hours at 3,600 games. Add qualification, operational games, replays and final
acceptance, perhaps 6–10 hours. Serially (19 games/h) the same run would take
5–8 days. Six lanes (CPUs 8 and 10 are idle) was never tested; it is not part of
this study.

## Disk space (check before launch)

The pilot's live folder held 679 MB for 32 games, about 21 MB per game including
its identity proofs. If this study writes 10–21 MB per game, 3,600 games need
roughly 40–75 GB. Drive C: had 66 GB free on 20 November.
- Measure bytes per game during the qualification and operational games.
- Set an evidence cap.
- The launch check must refuse unless free space is at least 1.25 × (measured
  bytes per game × 3,600) + 5 GiB.

Lossless, qualified compression of evidence is allowed. Deleting or moving
existing study outputs is **not** approved. If space is short, report it to the
user before freezing.

## Fresh setups and operational games

- Draw setups from a new deterministic domain: 1,800 for the main sample plus the
  operational ones.
- Check them against the whole registry with the Python directory walk (no `rg`),
  as the 20 November pilot did. That scan took 341 s of a 600 s bound and is
  growing, so give it a bound of at least 30 minutes.
- Freeze the schedule, every initial state and the candidate assignment before
  any model runs.
- Play a few excluded operational pairs first: for example two per candidate
  (8 games), which never enter the score.
- These are evaluation games: they are never used as training data.

## Execution policy (inherit unless stated)

Inherit the six-world v2 live policy:
- Timeouts forfeit the game and stay in the score.
- No failed decision is retried.
- Other model, legality, evidence or resource errors stop the study as
  technical incompletion; never invent results.
- A 2,000-ply limit or an unresolved forced-pass deadlock is technical
  incompletion.
- Exact process identities, Windows jobs, actual exits and cleanup are required.
- No silent retry, clock reset or replacement game. Preserve every failure.

Suggested caps:
- overall 120 h, model cutoff 108 h;
- actual RSS ceilings sized from the qualification run;
- the disk rule above.

The launch check must refuse if another study package's code is running, using
the pattern from the corrected pilot gate.

## Deliverables before freeze

1. A new, separately versioned package and output folder, such as
   `tools/splendorust_live4096_<date>` and `outputs/splendorust_live4096_<date>_01`.
   Do not edit the pilot, six-world, training4096 or full-corpus sources.
2. Model-free tests, including:
   - the atomic-publish counterexample (readers polling before publication);
   - the schedule-order look rule and barrier;
   - balanced candidate assignment;
   - stop-rule precedence and the outcome table;
   - the `larger_r0` designation.
3. Statistical requalification of the checker for this design.
4. Actual-model qualification of all three networks in one service.
5. A detached ownership fixture.
6. At least one independent review, approved.
7. A freeze binding all of the above, including the user's chosen outcome rule.
8. A short continuity entry in `AGENT_CURRENT.md`.

Do not launch. After the freeze, report:
- the freeze SHA;
- the planned maximum time and disk need;
- the exact launch command and the authorization file format.

## Report after the study (for later)

- **Plain summary first:** the score with its interval, in Elo too; the stop
  reason; each candidate's score; seat diagnostics; move times.
- **Speed:** wall time against the serial estimate.
- **Charts:** one or two at most.
- **No automatic follow-up:** no promotion, collection or training starts by
  itself.
