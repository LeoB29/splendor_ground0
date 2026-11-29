# Second learning cycle: build on the accepted improvement

25 November 2026. The user has approved adopting **larger_r0** as the working
reference and teacher, retaining **EF8A** as the permanent historical anchor,
and running the next collection, training and strength-test cycle after its
implementation qualifies. This supersedes earlier prospective notes that kept
EF8A as the working reference. It does not change any historical experiment.

## Why this is the next step

The completed 4,096-game recipe scored 54.10% against EF8A, with a sequentially
adjusted interval of 50.98–57.21%. The accepted result includes two fixed training
seeds. The designated r0 scored 53.90%; its own superiority was not separately
established. Adopting that predesignated model follows the agreed decision rule
without selecting the better-looking seed after seeing scores.

The next question is whether the improvement can compound: can games generated
by the improved player teach a successor that beats that player? One successful
iteration is encouraging, but it does not yet establish a reliable training loop
or superhuman play.

## The next cycle

1. Generate **4,096 new training games and 256 new held-out games** with r0 in
   both seats. The old corpus remains preserved and is not counted as new data.
2. Train **two fixed seeds for one complete pass**, both starting from r0's
   exact model weights with fresh optimizer state. Keep the architecture, both
   heads, learning rate, policy target and outcome/search value mixture unchanged.
   Derive the update count from the actual accepted positions.
3. Keep the held-out games sealed until both final models and their exact
   final-update replays are committed. Use them to report learning behaviour;
   they cannot select a checkpoint, seed or revised recipe.
4. Compare both successors with r0 in fresh swapped-seat pairs, with equal
   search budgets. Retain the existing sequential test: scheduled checks every
   400 games, at most 3,600 games, and the same superiority, harm and futility
   rules. Predesignate **cycle2_r0**, regardless of which seed scores higher.

Collection and live play retain 512 simulations, three worlds, the accepted
float32 network/search implementations and corrected two-player rules. The
research allowance remains 120 seconds per complete move, with its 119-second
internal guard. Live timeouts remain losses; collection failures cannot become
invented training outcomes. The one-second deployment goal remains a separate
later engineering question.

EF8A remains byte-identical and available for future direct comparisons. The
next live test measures the incremental gain over r0. Its score must not be
presented as a fresh direct result against EF8A or against human players.

## Execution and evidence

Use separate versioned collection, training and live adapters. Qualify their
actual corrected-rule, target, model-import, ownership and replay paths. The
collection entry point must prove that importing r0 does not silently fall back
to EF8A. The trainer must load only r0's model tensors, not its old optimizer.

Use four independent CPU lanes where qualified. Integrate transactional pause
and resume so a pause drains current decisions under their original clocks and
resumes at the next undispatched move. Unexpected exits with uncertain active
decisions still cannot silently restart a clock or replace a game.

Use the qualified reusable verification phases where their complete scope is
bound and freshly checked. Keep the original game, exact replay, statistics,
raw-archive integrity and actual-exit checks. The previously measured 39-fold
improvement applies to reused closed-service checks, not to an entire audit.

Freeze the scientific design before collection. Freeze each stage's reviewed
implementation before it runs; downstream preparation may proceed while
collection is running. Only passed acceptance and clean actual exits can release
the next stage. Current authorization covers this cycle; no repeated permission
request is needed for those already specified transitions.

The generous proposed ceiling is 21 days overall and 19 days for model work,
with separate phase caps clipped to those original clocks. These are ceilings,
not an ETA. Prior receipts suggest roughly 10–14 days at the maximum live sample,
with substantial uncertainty until the new route is measured. Actual memory,
disk and clock safeguards remain; forecasts and available-RAM stability are not
launch gates. Preserve all failures and do not delete old evidence for space.

No automatic third iteration or model promotion is included. Report the new
cycle's result and recommendation first. External-opponent, six-world, GPU,
network-size, search-budget and recipe changes remain outside this cycle.

## Exact adoption and accepted evidence

The prospective adoption receipt is
`outputs/splendorust_cycle2_20261125_01/adoption.json`.
It binds r0's model tensor digest
`1965afb0043dfb5a49d2e18aa3f4417c3d147331336af739b3c4051c69125aeb`,
its original checkpoint and qualified native export, EF8A's immutable bytes,
and the accepted scientific proof and independent closeout.

The predecessor remains labelled a thrice-amended recovered benchmark: its
12 approved interrupted-move retries, qualified duplicate-log gap, all earlier
failed attempts and separately recovered final verification remain disclosed.
The new cycle does not inherit permission to make any new such exception.
