# Batched GPU evaluation service, Phase 1: code only (7-8 December 2026)

Status: **code and model-free tests only. Not run on the GPU, not qualified, not in any cycle.**
The user approved the design on 7 December ("Yes, go"). It builds on the Phase 0 result
(outputs/splendorust_batched_eval_20261205_01/run_02: GO, eager B128 at 18x the CPU reference,
row-invariant with zero padding). It may enter cycle 4 only after its own qualification and
the CPU-against-GPU check on cycle2_r0, both later and both needing the user's go.

Package: `tools/splendorust_batched_gpu_service_20261207/`

## What it does

Many games run at once. Each game drives its own native search exactly as today. The only
change is where the network runs: each network call goes to one GPU service process, which
gathers calls from many games into one fixed batch of 128 positions.

- **GPU service** (`service.py`, `gpu_forward.py`): one process owns the card. It runs the
  plain (eager) `full_transformer_primitives_v1` network for cycle2_r0 on DirectML, built as
  in the Phase 0 eager cells: the GPU copy of the model is made inside `torch.inference_mode`
  and every call runs inside it. Batch size is fixed at 128; a part-full batch is padded with
  zero rows. Rows are placed first come, first served. A batch starts when 128 rows are
  waiting or when the oldest row has waited 2 ms.
- **Game hosts** (`host.py`): several processes, each playing many games at once on threads.
  Each running game holds one slot and has at most one position waiting at a time, so a
  search is never batched with itself.
- **Client** (`client.py`): `GpuForward.infer(adapter, tokens, batch)` has the same signature
  and return type as the frozen CPU route's `FrozenForward.infer`. The decision code, its
  per-call hashing (`callback_sha256`, float32 bit hashes) and its records are unchanged.
  The same error messages are kept for malformed or non-finite input and output.
- **Transport** (`slab.py`, `wire.py`): one shared-memory block (an input row and an output
  row per slot) and two one-way pipes per host carrying small fixed-format messages.
- **Records** (`journal.py`): the service writes an append-only journal in which each line
  carries the hash of the line before it. Records are forced to disk every 64 lines and at
  close. There is one record per batch: rows used, a hash of the full padded input, a hash of
  the full output, a digest of which game slot and call filled each position, and the
  forward time. Each game keeps its own (batch, position, call) receipts. Hosts write one
  record per game in the same chained format. Each batch record is about 400 bytes: about
  200 MB per hour at the full Phase 0 rate.
- **Identity** (`identity.py`): the route identity names the implementation, the batch size
  (128), the device, the library versions, the weights and the corrected rules. It always
  says `cpu_equivalent: false` and `qualified: false`, because qualification is recorded
  separately. Every journal and host file is bound to its digest. Production mode accepts
  only the DirectML implementation at batch 128 with the cycle2_r0 weights.
- **Launcher** (`launch.py`): creates a fresh run folder, then starts the service and the
  hosts in separate processes. It waits up to a fixed allowance; the service then gets a
  60 s grace period to close its journal. It then writes `run.json`, which contains:
  - a seal for each journal (line count, last-line hash, file hash);
  - the game counts added up from the hosts (ok, failed, not started);
  - any record problems.

  Every journal must end with an end or failure record, which catches whole lines cut off
  the end.
- **stderr**: the service sends its stderr (Python and native layers) to
  `service_stderr.log`. The launcher scans it with Phase 0's fallback rule, and any match
  fails the run. The service also sets a 1 ms timer resolution, so the 2 ms gather wait is
  not stretched to a 15.6 ms tick. Before each batch it reads every request already waiting.
- **Weights**: the GPU weights are checked unchanged when the route is built and again at the
  end of the run.

Every process (launcher, service, each host) calls the corrected-rules source check
`verify_runtime_sources()` once at startup, through `common.startup_guard()`.

## Failure rules

- Any of these fails the whole service, so every waiting game gets an error:
  - a forward error, or any warning during the forward (for example a CPU fallback);
  - a wrong output shape or type;
  - any non-finite output, padding rows included;
  - a protocol error (wrong slot, a second outstanding row, a sequence gap).
  
  Nothing is retried and nothing falls back to the CPU.
- A game whose decision deadline passes before its reply fails on its own, and its slot is
  retired for the rest of the run. If the reply arrives later it is counted and ignored, so
  it can never reach another game. That slot's game worker stops, so the remaining games use
  the other slots.
- No new game starts after a service failure. Games that never start are recorded as
  `not_started`, not as failed.
- Waits are bounded:
  - each game's waits, including the wait to send, are bounded by its decision deadline;
  - the journal queue fails the service after 60 s rather than block on a stalled disk.
- A host process that disconnects is recorded in the journal and the other hosts continue.
- A failed game is recorded as a failure and never replayed.

## Choice made with the user

Per-call Python work (decoding the search's request, building inputs, hashing) stays exactly
as today and is simply spread over host processes. It is not vectorised. In the lone search
this work is about 16% of decision time, about 0.7 ms per call. Bulk processing is left for
later, if a measurement shows it is the limit.

## Known risks, to be checked at qualification

1. **Host CPU may be the limit, not the GPU.** The machine has 14 cores (20 threads). At
   about 0.7 ms of Python work per call, all host processes together may deliver fewer than
   the roughly 18,000 positions per second the GPU can take.
2. **Memory.** The machine has 31.8 GB of RAM. Each running game has its own native search
   process, so RAM may limit how many games can run at once (the target is 128-256).
3. **Batch-one callbacks only.** Batch-two and batch-eight callbacks are refused. The
   corrected-rules entrypoint suite must confirm that live search sends only one position
   per call.
4. **Error messages differ in two edge cases.** In both, the decision fails either way.
   - An input too large for float32: the CPU route raises a torch error, while this route
     raises "Nonfinite model input".
   - A non-numeric token: this route raises "numeric tokens only".
5. **Journal size.** At the full Phase 0 rate the service journal grows by about 200 MB per
   hour. Compressing or rotating it may be needed for long collection runs.

## Not done yet (each needs the user's go)

1. Qualification on the GPU, after cycle 3's live test. Steps:
   - Reproduce the Phase 0 eager B128 panel outputs byte for byte through this service.
   - Run the corrected-rules entrypoint suite through the actual entry point.
   - Check that outputs do not depend on batch slot or companion rows, on real search
     positions.
   - Replay whole games exactly. A single decision replayed alone runs in padded batches, so
     row-invariance makes it reproduce exactly.
2. The CPU-against-GPU check on cycle2_r0, as a separately identified implementation.
3. Measuring verified whole games per hour, the success measure.
4. Connecting the service to the cycle-4 collector or live runner under the cycle-4
   contract. The `play(game, forward)` game function is that integration point.

## Independent review (8 December)

A read-only review found one serious bug. After one deadline miss, a host marked almost all
of its remaining games as failed: the game thread kept taking games with no free slot. It
also found six smaller issues:
- unbounded queue and lock waits;
- no stderr fallback scan;
- late or nearly empty batches;
- token type checks that differed from the CPU route;
- launcher joins and ordering of the final writes;
- cut-off journal ends that went undetected.

All are fixed and covered by new tests. The review found the reply routing sound: a late
reply cannot reach another game. It also found the DirectML builder's use of the Phase 0 and
probe functions correct.

## Tests

The 44 tests are model-free and use a fake row-invariant network. They cover:
- the message formats;
- batch gathering;
- the identity rules;
- the journal chain, including torn and edited lines;
- shared memory;
- float32 rounding against the callback bit hashes;
- the real service loop with real pipes, including deadline misses, forward faults, protocol
  errors and lost hosts;
- more games than slots after a deadline miss;
- a fallback line on stderr;
- an end-to-end run with real processes.

They load no torch and use no GPU. Run them on CPUs 10-11 at below-normal priority with no
bytecode:

    start "" /affinity C00 /belownormal /wait cmd /c <script that sets PYTHONDONTWRITEBYTECODE=1 and runs>
    python -B -m pytest -p no:cacheprovider tools/splendorust_batched_gpu_service_20261207/tests
