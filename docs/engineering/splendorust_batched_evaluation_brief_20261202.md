# Faster games: measure the network cost, then batch it across many games

2 December 2026. **This is a brief only.** It authorizes preparation: code in a new
versioned package, model-free tests and independent review. It does NOT authorize
any measurement, game, collection or training run. Nothing in it may touch the
running cycle-2 live stage (recovery R2) or any frozen player, source, setting,
data or evidence. Measurements on this machine wait until the R2 driver has
exited, or until the user explicitly approves an earlier, bounded run.

## Why

Every stage of the programme (collection, live strength tests and their exact
replays) spends most of its time evaluating the same network inside the search.
A faster evaluation route speeds up all of them at once. Hardware is not the
first step. The current software uses only part of this machine, and the one
GPU attempt fed it batches far too small to matter.

**Correction.** On 1 December the advisor suggested in chat that moving network
evaluation into the Rust search process would give a several-fold speed-up. That
assumed a small network. The network is a 6-layer transformer (below), so on a
CPU the arithmetic itself is most of each call. In-process CPU evaluation would
remove the pipe and Python overhead but not the arithmetic. The brief therefore
measures first and points at large-batch GPU evaluation as the main hypothesis.

## Evidence (verify each before relying on it)

- **The network.** `graph_identity.json` and `graph_ir.txt` in any cycle-2
  service folder, e.g.
  `outputs/splendorust_cycle2_preparation_20261125_01/live_recovery_20261201/smoke02/lane_0/live/services/life_0000/service/models/cycle2_r0/`:
  - frozen TorchScript, float32, CPU, one thread, MKL with AVX2;
  - 4,780,883 parameters; input 31 tokens x 48 features; output 83 (81 policy, 2 value);
  - 6 encoder layers, width 256, 8 heads, feed-forward 1024, learned positions.
  - Arithmetic: about 24.9 million multiply-adds per layer, 149 million for the
    network, so **about 0.30 GFLOP per position**. A position takes milliseconds
    on one core at batch 1, even before any service overhead.
- **CPU scaling.** `outputs/splendorust_gpu_concurrency_report_20261105_01/results.md`:
  - one search alone made 9.23 decisions/min (about 6.5 s each);
  - four concurrent searches made 33.42/min;
  - eight concurrent searches missed their deadlines.
  - The pilot brief estimates about 513 network callbacks per decision
    (`docs/engineering/splendorust_parallel_throughput_pilot_brief_20261115.md`).
- **The GPU route measured so far.** AMD Radeon RX 7800 XT (16 GB) through
  `torch_directml`. Fixed 8-row physical batches, one outstanding request per
  game, 16 concurrent searches.
  - From `outputs/splendorust_gpu_costs_report_20261105_01/results_v2.md`:
    - network roundtrip 10.50 ms per 8-row batch inside search, 6.26 ms isolated;
    - per-batch host work about 9 ms: input preparation 3.97, receipts and hashes
      2.40, journal 2.50.
  - Whole collector: compiled GPU16 made 55.37 games/h against 51.15 for CPU8,
    about +8% (`docs/strategy/splendorust_learning_roadmap_20261106.md`).
  - At 8 rows a batch is about 2.4 GFLOP. That is a tiny load for this card, so
    the batches were dominated by latency and fixed overhead.
- **Idle capacity.** i5-13600KF: 6 performance plus 8 efficiency cores, 20 threads;
  32 GB DDR5-6000.
  - During collection4096 the collector used about 4.7 of 20 threads, and the
    machine 38–48% (pilot brief).
  - Cycle-2 live R2 runs 4 model lanes and plays about 70 games/h.
  - In R2 block 1, play took about 5.75 h, then the closing pass about 1.75 h
    (`AGENT_CURRENT.md`).

## Hypothesis

On the CPU route the network arithmetic is the main cost of each call. On the
GPU route, batches of 8 positions with one outstanding request per game leave the
card mostly idle. If batches of 64–256 positions are drawn from many concurrent
games, the hypothesis is that network throughput rises by about an order of
magnitude. After that, the limit would be per-position host work: Python input
construction, request/output hashing, journal writes and native pipes. That work
would then need to be done per batch and vectorised, with no record dropped.

This is a hypothesis to test, not an established cause or an ETA.

## Phase 0: measurement only (no games, no training)

Run after the R2 driver exits. Use frozen r0 weights, corrected rules and saved
positions from accepted evidence. Every worker calls `verify_runtime_sources()`
once at startup.

1. **Network throughput by batch size.**
   - CPU TorchScript route at batches 1, 2 and 8, one thread.
   - DirectML route at fixed physical batches 8, 32, 64, 128, 256 and 512.
   - Record positions per second, per-batch latency (median and 95th
     percentile), host and device memory.
   - This is the throughput ceiling, not whole-game speed.
2. **Exactness within route.** For each batch size B, check that each row's
   float32 output bytes are independent of its slot, of the other rows and of
   repetition.
   - Every exact replay check depends on this.
   - If outputs are not invariant at some B, that B is unusable, unless a fixed
     physical batch with zero padding restores invariance, as at 8 rows today.
   - Report the result per B.
3. **CPU call split.** For one lone CPU search on saved openings, split each
   call into network forward and everything else. Reuse the qualified timing
   observer pattern from the GPU cost study. This bounds what lean in-process
   CPU evaluation could save.

**Predeclared reading:**
- **Go to Phase 1 GPU batching** if two things hold at some batch B. The DirectML
  route must sustain at least 5x the measured four-lane CPU network throughput,
  with B-invariant exact outputs.
- **Gain below 2x at every invariant B:** park GPU batching. Use the CPU split to
  decide whether a lean CPU service is worth a separate brief.
- **In between:** report it as mixed and ask the user. Do not tune thresholds
  after seeing the results.

## Phase 1: batched evaluation route (only after Phase 0 and the user's go-ahead)

One GPU evaluation service with a fixed physical batch B chosen from Phase 0,
fed by N concurrent native searches (N roughly B to 2B), each playing its own
game.
- **Host work vectorised:** inputs built per batch. Receipts still hash every
  request and output, but in batch form. Journal appends are batched and stay
  durable. No verification record is removed.
- **Unchanged:** search, 512 simulations, three worlds, cpuct, depth,
  precision, deadlines and the 120 s research move allowance.
- **No batching inside one search tree.** Virtual loss or leaf parallelism
  changes the search and would be a separate player study.
- **Exact replay** reproduces each decision's recorded batch composition,
  unless Phase 0 proved row outputs invariant at B.
- **Qualification:** the existing corrected-rules entrypoint suite,
  slot/companion invariance at B, and whole-game exact replays.
- **Success measure:** completed, fully verified games per hour on whole games,
  including all checks. Isolated microbenchmarks do not count.

## Rules

- New versioned package only (for example `tools/splendorust_batched_eval_<date>`)
  and new output roots. No edits to frozen packages, players, settings or evidence.
- Corrected two-player rules and catalogue for any new collection, fitting or
  evaluation, per `docs/engineering/future_training_rules_20261021.md`.
  `verify_runtime_sources()` at startup in every new worker.
- **Separate implementation:** the GPU route is a separately qualified
  implementation, and its float32 outputs differ from the CPU route.
  - A strength comparison must bind each player's route in its design.
  - Results from one route are never relabelled as the other's.
  - Historical targets are never relabelled.
- **Unchanged numerics:** no precision change (bf16, fp16, int8) and no network
  rewrite. Either would make a new player and needs its own study.
- **Failures:** preserve every failure. A failed gate is a valid negative result,
  not permission to retry or tune.

## Not in scope

- **Cycle 2:** no part of this brief, and it does not change the running live
  stage or its schedule.
- **Strength:** no strength claim. Faster generation enables larger or broader
  studies but does not by itself make a stronger player.
- **Hardware:** no purchases. If Phase 0 shows DirectML itself is the limit,
  a different GPU stack or card becomes a question for the user, with numbers.
- **Check overhead:** the closing pass of about 1.75 h per 400-game block, and
  checks at 26–30% of collection time, are the runner-up speed-up. They deserve
  their own brief after this one.
