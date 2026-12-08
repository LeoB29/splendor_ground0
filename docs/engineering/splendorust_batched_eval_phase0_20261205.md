# Batched evaluation, Phase 0 protocol (measurement only)

5 December 2026 (revised the same day after an independent code review, still
before any measurement). Implements Phase 0 of
`docs/engineering/splendorust_batched_evaluation_brief_20261202.md`. This file
fixes the design and the reading **before any measurement**. It authorizes no
game, collection, training or change to any frozen package, player or evidence.
Measurements run only after the user's explicit go-ahead, which the controller
records verbatim.

Code: `tools/splendorust_batched_eval_20261205/` (new package).
Outputs: `outputs/splendorust_batched_eval_20261205_01/` (new root, a few MB).

## Inputs

- **Model:** adopted `cycle2_r0`, tensor digest `b1cfd8a0…`, loaded byte-exactly
  through the accepted cycle-2 live loader from the state export bound by
  `outputs/splendorust_cycle2_adoption_20261204_01/adoption.json`.
- **Network inputs (1,024 rows):** 31x48 float32 root encodings from the
  independently verified cycle-2 training cache (corrected rules, accepted
  collection), reached through adoption -> model commitment -> cache acceptance
  -> cache manifest; the whole 1.35 GB token file is hashed. Fixed stride rule:
  for slot k, the first finite, byte-distinct row in
  `[floor(k*227525/1024), +8)`. Only tokens and legal masks are used, never a
  target. They are teacher-collection inputs, so they are realistic positions
  but not the hypothetical leaves a search also evaluates. (Slot k's window is
  `[start_k, min(start_k + 8, start_(k+1)))`; on 5 Dec every slot took its
  first candidate.)
- **Search openings (16 decisions):** the first two `cycle2_r0` moves of the
  first eight `cycle2_r0` games (by game index) in accepted R2 block `main_00`,
  reached through adoption -> R2 acceptance -> block result -> game -> move.
  Each comes with its accepted full search result.

`control prepare` builds this small panel without loading any model. It was
built on 5 Dec 2026 (`panel/panel.json`, 137,930 bytes, sha256 `8e5cbd88…`);
the controller refuses any other panel.

## Routes

- **CPU:** the exact frozen TorchScript graph that served `cycle2_r0` in R2
  (`tools.splendorust_inference_opt_20261025.graph`), float32, one thread.
  Before any use, its graph identity must equal the accepted R2 identity
  (weights, options, torch build, threads, shapes, trace warnings) and its graph
  IR text must equal the accepted R2 `graph_ir.txt` (`42091636…`) after removing
  TorchScript's per-process type-name counters (`.___torch_mangle_N`; R2's
  service built three graphs, so its copy carries `_194`). The raw IR hashes are
  recorded descriptively. All eleven recorded R2 parity outputs must then
  reproduce bit for bit.
- **DirectML (RX 7800 XT):** the existing full-transformer primitive form of the
  same network (`full_transformer_primitives_v1`, GPU probe of 5 Nov), float32,
  unchanged weights (digest checked on the device before and after).
  - `compiled`: traced and frozen at each fixed physical batch with the options
    of the qualified GPU16 compiled route (no numerical optimization; the
    six-block mathematical operator sequence is checked).
  - `eager`: the same primitive module run directly.
  - Both are one separately identified implementation family whose float32
    outputs differ from the CPU route. An unsupported operation makes that cell
    invalid (a valid negative, not retried). Python warnings are recorded for
    the whole DirectML process: a backend fallback warning anywhere (including
    model transfer) invalidates every cell, and so does a fallback line on the
    worker's stderr (scanned by the controller with the probe's detector).

## Phase order (once each, no retry)

The controller pins itself to the efficiency cores (12-19), as the R2
controllers were. Before creating the run folder it checks the pinned panel,
free disk, and a quiet machine over 3 s (total CPU at most 15%, no native
search binary running, no other Python process above 2% of a CPU); a refused
start leaves nothing behind. It always kills its workers and writes
`results.json`/`results.md`, even after a failure or Ctrl+C.

1. **CPU, one lane** (logical CPU 0, the R2 lane-0 model pin): exactness at B =
   1, 2, 8; then timing, 3 rounds (orders 1-2-8, 8-2-1, 1-2-8); each round is
   10 warm-ups, then timed batches until **both** at least 50 batches and at
   least 5 s (so at least 15 s per B, like each four-lane window).
2. **CPU, four lanes** (CPUs 0, 2, 4, 6, the four R2 model pins), one process per
   lane, same graph and checks. Synchronized 15-second windows: B = 1, 2, 8, 1,
   2 s apart, started by an atomically published `go.json`. Wall-clock time only
   aligns the lanes; each lane's rate is its batches over its own monotonic
   (`perf_counter`) span. A window is valid if every lane ran in it and lane
   starts differ by at most 0.5 s.
3. **DirectML** (process pinned to the performance cores 0-11; runs whenever
   phase 1 passed, since it needs the CPU batch-1 outputs): for each
   implementation and B = 8, 32, 64, 128, 256, 512: build, exactness, numerical
   comparison with the CPU batch-1 outputs; then timing, 3 rounds (ascending,
   descending, ascending B) of 5 warm-ups and timed batches until both at least
   50 batches and at least 5 s.
3b. **DirectML repeat (descriptive):** a second, fresh process rebuilds every
   valid and invariant cell and reruns its base order; the report says whether
   the output bytes repeat across processes. Not part of the reading.
4. **CPU split, one lone search** (CPU 0; the native search inherits the pin, as
   in R2).

Timed scope for both routes: a prepared host float32 tensor, the full forward,
and a host float32 copy of the output (for DirectML: host to GPU, forward, then
a blocking copy back). Garbage collection runs before every timed loop or
window and is disabled inside it, identically on both routes. Python list conversion is excluded equally and is
measured instead in phase 4. Recorded: positions per second (rows over summed
batch latency), per-batch latency median and 95th percentile (linear
interpolation), per-round throughput, host memory (RSS, peak working set) and
device memory (`torch_directml.gpu_memory`, as reported).

## Exactness within route (per B)

Each of the 1,024 rows is run in four full physical batch arrangements: base
order, the base order again, and two fixed permutations (other slots, other
companions); plus zero-padded partial batches (16 batches with one real row at
a moved slot, and two half-filled batches). B is **invariant** if every row's 83
float32 output bytes are identical in all of them. Reported per B with mismatch
counts. Cross-B equality and DirectML-vs-CPU error are reported descriptively.

## CPU split

Runs the frozen R2 decision function (`_ordinary` of the cycle-2 live recovery
adapters) for `cycle2_r0`, search 512, three worlds, on the same model, native
binary, profile and graph. One excluded warm-up decision, then four cells in
the fixed order control, observed, observed, control over the 16 openings.

- Every decision must reproduce its accepted R2 result exactly (canonical JSON,
  including callbacks, visits, worlds and action).
- Observed cells install instance-local wrappers (pipes, callback, frozen graph
  call) on the one adapter and remove them afterwards; nothing global changes.
  The pipe wrapper is the GPU cost study's `TimedPipe`, reused unchanged.
- Observer qualified: all results exact, pooled observed/control wall ratio
  at most 1.05 and both paired ratios at most 1.10 (the GPU cost study's gate).
- Split per decision: network forward (the compiled graph call only), Python
  callback overhead (tensor/list conversion, hashing, checks), pipe writes,
  waiting on the native search and pipe, and other Python work. Lean in-process
  CPU evaluation keeps the forward, so it could save at most the non-network
  share (an upper bound that also contains native search time) and plausibly at
  least the Python host share.
- Scope: transport packing and the per-decision forensic journal of the live
  service are outside the clock.

## Predeclared reading (from the brief; not tuned after results)

- **CPU reference:** four-lane CPU network throughput = sum over the four lanes
  of rows per second at **B = 1** (the live callback size), the mean of the two
  B = 1 windows. Both windows must be valid.
- **Qualifying DirectML cell:** an (implementation, B) that built, ran with no
  backend fallback, gave finite outputs, left the weights unchanged, and is
  invariant. Both implementations are eligible; the report names the cell.
- **GO to Phase 1 GPU batching** if some qualifying cell that is also within the
  GPU probe's prospectively fixed numerical tolerances against CPU reaches at
  least 5.0x the CPU reference.
- **PARK GPU batching** if every qualifying cell is below 2.0x (or none
  qualifies; the report then says it is not a speed result). Then the CPU split decides whether a lean CPU service is worth a
  separate brief.
- **MIXED** otherwise: report and ask the user. This includes a qualifying cell
  at 5x or more when no such cell is within the numerical tolerances (a
  tolerance miss is neither a speed negative nor a go).
- Descriptive only, never part of the reading: the best cell against the best
  valid four-lane window at any B.
- A technical failure of phases 1-3 (crash, timeout) is reported as
  **incomplete**, never as a negative result, and is not retried.
- These are network-throughput ceilings from saved roots, not whole-game speed.
  No strength claim.

## Corrected rules and preservation

Every worker (and the controller) calls `verify_runtime_sources()` once at
startup and saves the receipt. All inputs are corrected-rules accepted
evidence; no new games, data or targets are created, so the new-collection
entry-point counterexample suite is not applicable. The split's search route is
the R2-qualified route and is checked by exact reproduction of 16 accepted
decisions. All outputs are exclusive new files under the new root; failures are
preserved. Worker caps: 30 min (CPU one lane), 20 min (four lanes), 40 min
(DirectML), 20 min (DirectML repeat), 45 min (split). The whole study root is
checked against a 256 MiB cap at the end; going over it is reported as a
failure (exit code 1), not as a result. If the DirectML worker's stderr could
not be scanned, the reading is incomplete. The controller waits on workers in
1-second steps, so Ctrl+C stops it promptly; it then kills the running worker
and still writes the summary.

## Commands

```
python -B -m tools.splendorust_batched_eval_20261205.control prepare
python -B -m tools.splendorust_batched_eval_20261205.control run --approved "<user's words>"
python -B -m pytest -q -p no:cacheprovider tools/splendorust_batched_eval_20261205/tests
```
