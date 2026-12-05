# Speed-up priorities and comments on the cycle-3 draft (advisor note)

5 December 2026. Advisor recommendations for the user and the next chat. **This note
authorizes nothing**: no code freeze, measurement, collection, training or live play.
The user intends to try some speed improvements before starting cycle 3.

Related documents:
- `docs/engineering/splendorust_batched_evaluation_brief_20261202.md` (faster network evaluation);
- `docs/strategy/splendorust_third_learning_cycle_20261204.md` (cycle-3 draft, not approved).

## 1. Where the time goes (measured)

**Cycle-2 live test (R2).** Phase timestamps are in `AGENT_CURRENT.md`, 2–4 Dec sections.
Each 400-game block took 12.5–16 h:

| Step | Per block | Notes |
|---|---|---|
| Playing games | 4.3–5.7 h | only about 30–38% of block time |
| Closing pass of the play phase | 1.4–1.8 h | after the last game finishes |
| Independent audit | 4.7–5.9 h | about one CPU core busy |
| Spot replays | about 0.3 h | |
| Block check | 0.8–1.1 h | |
| Gaps between phases | 1.1 h (block 2) rising to about 2 h (blocks 4–5) | the rise may mean start-up checks grow with accumulated evidence; worth confirming |

- **Totals:** blocks 1–5 took about 72 h of wall time, of which only about 24 h was game play.
- **Final acceptance:** 2.7 h. It verified 572,735 files (15.9 GB) but read about 48 GB to do so.

**Collection.** Checks took about 26–30% of collection time, per the batched-evaluation brief.

**Network cost.** The network has 4.8M parameters, a 6-layer transformer, and costs about 0.3 GFLOP per position. A lone search takes about 6.5 s per move with about 513 network calls, so about 12–13 ms per call. The network arithmetic is probably most of that.

## 2. The three speed ideas, in priority order

### Priority 1 — Cheaper checks (biggest reliable gain, lowest risk)

- **Why first:**
  - Checks are about two-thirds of live-test time and about a quarter of collection time. That share is measured, not a hypothesis.
  - The player does not change, because network outputs stay identical. So a qualified version can be used in cycle 3 without any player-identity question.
- **Rule:** keep every verification guarantee and every record. Only the cost may drop.
- **Ideas to assess:**
  - stop re-reading and re-hashing the same files several times;
  - use idle cores for audits (the machine has 20 threads);
  - shorten per-phase start-up, and explain why the gaps grew;
  - overlap block k's audit with block k+1's play. The frozen cycle-2 design has a barrier before each block, so this would be a reviewed design change. Moves take about 6.5 s against a 120 s limit, so headroom is large, but timeouts count as losses, so it must be qualified.
- **Rough potential:** a live block might fall from about 15 h to about 8–10 h. This is an advisor guess; measure it.
- **First step:** a paper-only brief from saved evidence. Proposed as a task card on 5 Dec.

### Priority 2 — Large batches on the GPU (biggest possible gain, uncertain)

- **Idea:** feed the RX 7800 XT 64–256 positions at once from many parallel games, instead of 8. The earlier 8-row attempt gained only about 8%. The hypothesis is about 10x network throughput, but it is unproven.
- **Do Phase 0 now:** it is cheap measurement only, and its result decides go or park. Predeclared reading:
  - at least 5x with exactly reproducible outputs: build it;
  - under 2x: park it;
  - in between: ask the user.
- **Caveats:**
  - The GPU route is a separate implementation, because its float32 outputs differ slightly. Any strength comparison must name each player's route.
  - After batching, per-position Python work (inputs, hashing, journal) becomes the next limit.
  - Phase 1 is a substantial build plus qualification.
- Mainly speeds up **collection**, where game play dominates. Live tests gain less unless checks also get cheaper.

### Priority 3 — Run the network inside the Rust search process (lowest)

- **Idea:** remove the Python service and the per-call pipe. This was suggested in chat on 1 Dec and corrected in the brief: the arithmetic is the same on the same CPU, so only the overhead around it is saved.
- **Rough potential:** perhaps 10–30% (an advisor guess). Phase 0 item 3, the CPU call split, measures it.
- **When to pursue:** only if the GPU route fails and the split shows large overhead. Rust may return later to speed up per-position host work under GPU batching.

### Suggested order

1. **In parallel now, mostly paper work:**
   - disk measurement and cleanup proposal (C: has about 31 GB free, which cycle 3 needs anyway);
   - checks brief;
   - Phase 0 code and review.
2. **Phase 0 measurements** on a quiet machine, with no other runs.
3. **Decide what to build** from the results, within a time box (see below).

## 3. Comments on the cycle-3 draft

**Agree with:**
- the same recipe as cycle 2, which makes cycle 3 a clean repeat;
- cycle2_r0 as teacher and opponent;
- predesignated cycle3_r0;
- sealed held-out games;
- collection and live fixes built in and qualified before launch;
- disk cleanup first.

**Changes suggested:**

1. **Write down in advance what a non-pass would mean.** The unchanged sequential test from scratch (advisor simulation, normal approximation):

   | True gain | Proven better | Futility stop | Unresolved at 3,600 games |
   |---|---|---|---|
   | +27 Elo (cycle 2 pooled) | 99% | 0% | 0% |
   | +17 Elo (design target) | 80% | 10% | 10% |
   | +15 Elo (cycle2_r0's own) | 69% | 18% | 13% |
   | +10 Elo | 36% | 46% | 18% |

   Gains often shrink with each cycle. Keep the test, but state beforehand what a futility stop or an unresolved result leads to: for example, change the recipe (more data, more passes) rather than repeat it.

2. **Run the EF8A check before cycle 3, not after.**
   - **Shakedown:** it can serve as the first real run of the new live code, including any cheaper checks, at low stakes.
   - **Premise check:** if cycle2_r0 is not clearly ahead of EF8A, cycle 3's premise needs rethinking.
   - **Cost:** about 1–1.5 days.
   - **Precision:** 800 games give about ±24 Elo, which separates "the gains added up" from "no real gain".

3. **Correct the expected total gain.** The adopted chain is about +42 Elo over EF8A, not +55:
   - larger_r0 scored 53.9% against EF8A, about +27;
   - cycle2_r0 scored 52.2% against larger_r0, about +15.

   The +55 figure adds the pooled results, which include unadopted r1 seeds. So the EF8A check should expect about 56%.

4. **Sequencing with the speed work** (new, because cycle 3 now follows it):
   - **Time-box the speed work.** Decide in advance which improvements must be qualified in time for cycle 3; anything not ready waits for cycle 4.
   - **Prefer speed-ups that leave the player unchanged.** Cheaper checks are the main example.
   - **If the GPU route is used,** bind it explicitly. For example, use it for collection only and keep the live test on the accepted CPU route, or name both players' routes in the live design. Never mix routes silently.
   - **Keep the "same recipe" principle.** Speed changes must not alter 512 simulations, three worlds, cpuct, the 120 s move allowance, precision or the network.

**Smaller points:**
- The 3.3-point gap between cycle2_r0 (52.2%) and cycle2_r1 (55.55%) is about 1.5 standard errors, within what chance explains.
- No change is needed for it.
