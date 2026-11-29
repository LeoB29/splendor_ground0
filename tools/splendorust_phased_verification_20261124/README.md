# Reusable saved-evidence verification phases

This separate version accelerates closed-service verification and preserves its
successful result as a reusable phase. It does not change any player, rule,
decision clock, replay obligation, statistical test or prior attempt.

The first integration deliberately targets service logs. They are repeatedly
decoded during lane, replay and final acceptance. The new reader reconstructs
their authenticated wire and forensic streams once into bounded derived spools.
Every original predicate, original compressed/raw digest and complete stream
check remains. Failed lifetimes use the original checker. Failed derived spools
are preserved; only successful owned temporary spools are removed.

## Checkpoint contract

Each phase binds the original scientific plan, exact checker/runtime sources,
physical dependencies, complete directory membership, required absences and
explicit predecessor/dependency references. A result is pending until its
supervisor observes actual exit zero, verifies native ownership and cleanup,
and confirms every exact worker identity has gone. Only then can it publish a
completion and commit. Failed and incomplete attempts remain available.

Reusing a commit requires a trusted reference supplied by the coordinator; a
file claiming it is the latest checkpoint is not sufficient. Every new reuse
epoch freshly hashes the complete transitive input closure. Size, timestamps,
old checksums and file names alone cannot authorize reuse. The current runtime,
codec and original service-process absences are checked again. Reuse skips
semantic decoding, not physical integrity.

The separate `acceptance.py` and `audit.py` bridges retain the complete original
predicates and allow an explicit `services=ServicePhaseVerifier(...)` callback.
The generic checkpoint machinery can support additional phases later, but the
present performance qualification covers closed services only. The original
final raw-archive pass and actual final owner exit still run. This is not a
shortcut to certify the running benchmark, nor a migrated training entry point.

## Qualification

Small source/synthetic tests are prepared on CPU2 while the unchanged current
audit continues. The separately frozen qualification waits for that audit's
independently verified completion and cleanup before using the fixed final b04
replay service. It runs no models or games.

It compares the original checker, new cold checker and reusable checkpoint on
identical saved evidence, in counterbalanced order, checking exact proof equality
against the original saved service audit. Actual successful/failed worker exits,
an apparently successful result followed by nonzero exit, and reuse after a
later failed phase are exercised. All input, path, source, chain and corruption
counterexamples remain in the test suite. Every measured repetition is retained.

The qualification allows six hours after the current audit, with a bounded
twelve-hour wait and eighteen-hour total ceiling, all within the original study's
absolute deadline. It has actual 2 GiB process / 8 GiB aggregate memory bounds and
5 GiB free-disk floor; no resource-forecast admission stop is added. Failed
qualification attempts cannot overwrite earlier ones. The OS file cache is not
controlled, so small-fixture speedups are not full-study timing guarantees.

The EF8A reference and all failed scientific attempts remain unchanged. A passed
engineering qualification does not promote a model or replace final scientific
acceptance.
