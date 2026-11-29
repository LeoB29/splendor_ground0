# Faster verification without dropping checks

Design notes, 24 November 2026. Source inspection only; no implementation,
benchmark, model, game, or historical archive scan was run for these notes.
The active `splendorust_live4096_final_audit_20261124_01` audit stays unchanged.
Its successful full result and actual cleanup must become the reference before
heavy qualification starts. A failed attempt is never a passed checkpoint.

## What the existing evidence supports

The preceding acceptance worker took about 6 h 25 min before its final
read-provenance failure. Saved snapshots demonstrated genuine evidence-file
progress, rather than a deadlock. In one early ten-second observation it used
9.42 CPU seconds and read 72.82 MB; system CPU dominated the early cumulative
sample. This suggests considerable OS work, but does not measure which function
caused it. No speedup factor is established yet.

The source does establish repeated work. A successful service goes through the
following passes inside `live/transport.py::verify_services` and its caller:

| Pass | Work that remains necessary | Repeated work available to share |
| --- | --- | --- |
| Shared-record context creation | Authenticate inputs; reconstruct exact raw wire, gzip wire, and gzip forensic hashes | Decode/unpack each complete response; generate both logical streams |
| `_verify_retained` | Detect an early retained record changing during the scan | Reopen/authenticate all link, input, and response files |
| Transport clock loop | Original clocks, identity, request order, paths, limits, decoded-result binding | Rehash/read/unpack the same records |
| Wire reader | Readiness, solicited response set, packed results, complete EOF hash | `_records` reconstructs both streams again, even though only wire is consumed |
| Forensic reader | Complete hash chain, original prevalidation event, terminal hash, complete gzip bytes | `_records` reconstructs both streams again; forensic gzip is produced and then decompressed |
| Forensic expected-event iterator | Bind every forensic event to its request and returned result | Read/unpack the same inputs and responses again |
| `audit.ordinary_sources` | Exact source-use population, no extra or duplicated ordinary request | Another link/input read and authentication pass |

The existing opaque `shared_records.verified_context` already avoids running
the complete reconstruction again merely to open each reader. A generic cache
of that manifest is therefore not the missing optimization. The remaining
reader passes themselves reconstruct and validate all records again.

`common.verify` followed by `common.read` also hashes and decodes through separate
opens. `common.read` opens once to inspect gzip magic and again to read. Repeated
`Path.resolve`, canonical-path checks, parent-liveness queries, and stop-file
checks add OS work at very frequent boundaries. These are source-confirmed call
patterns, not yet a ranked timing profile.

## First implementation target

Introduce a separate, one-service-at-a-time authenticated stream. It reads each
link, input, and response once into bounded immutable bytes, verifies the exact
physical descriptor, parses strictly, and unpacks the response once. Each record
then feeds the existing transport, clock, request-population, wire, forensic,
and source-use predicates. Keep the validators explicit and independently
testable rather than allowing a shared generator to assert its own correctness.

Generate each original logical byte stream once into hash sinks. Preserve the
exact codec, gzip headers, compression levels, line endings, per-event forensic
flushes, sequence/hash chain, and EOF checks. Compare every resulting descriptor
with the original committed manifest. The hashes of the original compressed
streams remain mandatory even if semantic validation can consume the
authenticated uncompressed bytes directly.

Retain the post-scan physical reauthentication and exact inventory check. A
record verified early must not silently change while later records are read.
The first version should preserve the current game-ledger pass separately;
fusing game traversal with service order would enlarge the change and is not
needed to remove the multiple service reconstructions.

The stream holds one complete request/result plus bounded codec buffers and a
compact source/identity index. Do not retain thousands of full result objects
or introduce a process-wide mutable cache. A per-service immutable context is
discarded on completion/failure. Do not share such contexts between independent
audits or deserialize the existing opaque context as a durable proof.

## Durable phase checkpoints

Use source-bound, atomically published receipts after completed phases: inherited
checkpoint admission, each new lane/service audit, each saved replay audit,
the statistics chain, each historical archive root, external obligations, and
final aggregation. The parent must bind the actual successful child exit and
cleanup before treating a worker result as reusable.

Each receipt needs the exact phase/schema, source hashes, scientific freeze,
parameters, ordered dependency receipts, transitive byte descriptors, path-set
and absence obligations, result/proof, and process/clock provenance. Publish
only after all predicates and post-scan mutation checks complete. Publish the
overall success only after every required phase and actual exit is accepted.
An exception preserves already completed receipts and never fabricates the
interrupted phase's result.

Reuse requires reauthentication of the pinned input bytes and relevant path-set
and absence obligations. Size and modification time alone are insufficient:
bytes can change while those values are restored. A SHA-only input pass can
reuse expensive semantic, gzip-reconstruction, and arithmetic results without
repeating those computations. All distinct independently required predicates
remain represented in the authenticated proof graph.

Final full raw-byte integrity remains compulsory. A saved archive receipt is
proof of a completed earlier check, not proof that files remain unchanged
forever. Do not replace the final hash pass with a metadata-only shortcut or
assume a Windows change journal is trustworthy without separately qualifying
that substantially larger design. Per-root receipts primarily prevent a late
unrelated failure from losing successful semantic work and its provenance.

## Secondary targets, after measurement

1. Use the same bytes for descriptor authentication and strict JSON/gzip decode,
   following the existing `_read_bound` approach. This reduces opens and removes
   a verify/read substitution window.
2. Consider retaining an exact parent-process handle for liveness checks instead
   of repeatedly constructing a process object and querying its birth/status.
   Check liveness at the same boundaries; bind the handle's original birth and
   close it explicitly. Do not weaken deadline, stop, or ownership checks.
3. Measure path normalization and safe-path costs separately. Do not cache away
   link/junction/escape checks merely because paths are unchanged strings.
4. Keep progress-write cooldown measured from completed durable publication.
   Keep resource checks separate and recheck deadlines/stop/owner after blocking
   work. Never reintroduce a recursive archive-size scan at every record.

Avoid parallelizing several large archive scans as the first change. It can
increase disk contention and memory pressure while obscuring whether redundant
work has actually been removed.

## Qualification and measurement plan

Before the active audit finishes: inspect code and prepare fixture definitions
only. No full saved-service audit, archive scan, or model/game process competes
with it. After its acceptance and cleanup, pin that complete result as the
reference and freeze a separate implementation and bounded test plan.

1. Verify measurement overhead on a fixed small fixture. Count physical opens,
   bytes hashed/decoded, normalization calls, boundary calls, reconstructed
   records, and elapsed/user/system CPU. Use in-memory counters and a single end
   receipt rather than per-record durable logs. Check instrumentation-on and
   instrumentation-off outputs are identical; report overhead.
2. Differentially test original versus new validators on deterministic fixtures
   and fixed small saved services/replays. Compare complete canonical scientific
   proofs, logical byte-stream hashes, request populations, timing arrays,
   timeout classification, and rejection outcomes, not just a `passed` flag.
3. Include tampered compressed bytes, changed input/link/result, duplicate or
   missing request, changed expected original gzip hash, altered codec/flush
   behavior, truncated/prefix-only consumption, malformed/duplicate/nonfinite
   JSON, and an early record changed after first validation. Keep all historical
   failed-attempt and logging-exception distinctions.
4. Exercise phase interruption before and after receipt publication; failed or
   incomplete child exit; wrong source/freeze/schedule; stale or swapped receipts;
   byte tampering with preserved size/mtime; changed directory inventories;
   symlink/junction/alias escape; original/local clock expiry; and stop/owner loss.
   Demonstrate that only genuinely completed, correctly rebound phases resume.
5. Run fixed interleaved original/new saved-only benchmarks under the same CPU,
   deadline, memory, and disk constraints. Use small-to-medium evidence first;
   record warm-cache effects and all failures. A full original benchmark need
   not be repeated merely to collect another duration if its reference result
   and provenance already suffice; any timing comparison must disclose that.
6. The first integration is deliberately limited to a reusable service phase:
   qualify an original baseline, a fresh accelerated verification, and a
   checkpoint-reuse verification on a fixed closed service, plus the original
   checker regressions. This does not require repeating the whole 2,000-game
   audit. A later integration into complete acceptance must preserve every
   caller predicate through explicit source bridges and compare its complete
   proof against the accepted reference, excluding only explicitly listed
   execution/receipt paths and measured runtime fields. Keep exact scientific,
   raw-integrity, exception, and stopping conclusions. Require independent
   review plus actual exit/cleanup before recommending adoption.

The first performance claim should state measured wall time, CPU time, bytes
read and peak memory. Do not promise a target speedup before qualification, and
do not change players, deadlines, outcomes, evidence, or verification criteria.
