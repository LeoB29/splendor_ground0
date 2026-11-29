# Live4096 restart recovery â€” 21 November 2026

Status: the user explicitly authorized four disclosed retries and qualified
recovery on 21 November. The separate execution recovery is being implemented
and qualified; it has not yet launched. Players, original deadlines and
preserved evidence remain unchanged.

## Observed interruption

The original attempt is `outputs/splendorust_live4096_20261120_02`, freeze SHA256
`51e6eb11a3053d3f6b117250ba307222e88027dca77aed5e853adbbeaf50e7ea`.
Windows Update requested a planned restart at 03:29:10 Paris on 21 November;
Windows shut down at 03:29:39 and booted at 03:29:52. The original observer,
launcher, owner and workers are absent. No clean exit is invented for them.

There are 229 completed game receipts and four unfinished games. The original
attempt never reached its first 400-game look. No partial strength result is
used to choose recovery, retries, games or stopping rules.

| Original lane | Game | Interrupted ply (zero-based) | Request |
|---|---|---:|---|
| 0 | g0230 | 31 | request-00003021 |
| 1 | g0231 | 25 | request-00003279 |
| 2 | g0229 | 34 | request-00003330 |
| 3 | g0232 | 15 | request-00003209 |

Each game has a durable dispatch and request input, but no accepted response
or trusted receipt clock for that request. Full wire, clock-event and forensic
streams end at the preceding request. The forensic chains retain complete
prior records but lack their closing gzip trailer because the service was
terminated. That incomplete closure remains explicitly recorded.

These are host-interrupted decisions, not confirmed 120-second timeout losses.
No saved model result or original clock can be reconstructed for them. Neither
discarding these games nor pretending the restart was a timeout is permitted.

## Authorized policy exception

The frozen protocol prohibits retrying a dispatched interrupted move. The
ordinary-continuation checker therefore rejects all four boundaries. After
reviewing the concrete four-move proposal, the user selected "Allow four
disclosed retries and qualified recovery (Recommended)". This explicit exception
does not alter the original attempt or authorize other retries.

A concrete proposed amendment is saved at
`outputs/splendorust_live4096_recovery_preparation_20261121_01/admission/inspection01/amendment_proposal.json`.
It permits exactly one fresh attempt for each of the four listed moves,
each with the existing 119-second internal and 120-second external limits.
No other move can be retried; any failure of the retry is preserved. A genuine
deadline failure continues to be a loss under the existing rule.

Under that amendment, the original attempt stays incomplete. Any eventual
result is explicitly an amended recovered benchmark, not completion of the
unmodified original frozen attempt. The exception is recorded in
`outputs/splendorust_live4096_recovery_preparation_20261121_01/four_move_authorization.json`. Preparing and testing the admission
checker does not constitute qualification of the execution runner.

## Invariants for an execution recovery

- Retain every original file, completed game, accepted transition, original
  interruption, claim, input, clock and forensic stream. Bind the preservation
  inventory and recheck it before final acceptance.
- Preserve both fixed trained checkpoints and EF8A, corrected rules/catalogue,
  512 simulations, three worlds, search settings, precision and four-lane CPU
  placement. EF8A remains the reference.
- Keep the original 1,800 paired setups, assignments and ordering, maximum
  3,600 games, 400-game barriers, mandatory serial replays, sequential arithmetic
  and consideration criteria. Do not replace or rerandomize a game.
- Reuse the 229 completed game results after independent saved-evidence audit.
  Continue each unfinished game from its independently reconstructed state.
  Retry claims bind the exact original dispatch hash and are single-use.
- Keep original completed response clocks and scientific packets unchanged.
  The four disclosed new attempts get new clocks; they never overwrite or
  impersonate the original interrupted attempts.
- Original process cleanup is evidenced by the shutdown and exact-identity
  absence audit. It is not reported as a successful original process exit.
  New processes require the existing native ownership, actual exit and cleanup
  checks, and the independent final acceptance still precedes completion.
- No scheduled chat automation, new training, collection, external opponents,
  sample expansion or automatic model promotion.

## Original deadlines across reboot

Original UTC origin: `2026-11-20T23:46:41.973923Z`.

- Model work cutoff: **27 November 00:46:41.973923 Paris**.
- Overall cutoff: **29 November 00:46:41.973923 Paris**.

The reboot resets Windows' monotonic epoch. The previous monotonic origin
`409376.203` is not reusable. At recovery launch, capture a new monotonic anchor
immediately before a UTC anchor and map each original absolute UTC cutoff into
the new epoch. Enforce both the mapped monotonic cutoff and original UTC cutoff.
A negative mapped origin is legitimate. No fresh 144/192-hour allowance is
granted, and downtime consumes the original budget.

The original actual RSS, total evidence and disk-floor limits remain. The
evidence limit must account for preserved original plus recovery evidence,
without counting it as additional scientific games.

## Qualification and launch sequence

1. Authenticate the four raw boundaries, all 229 completed games, the 105
   accepted moves in unfinished games, original source/model inputs, and full
   original evidence inventory. Run no new model during this stage.
2. Qualify fail-closed admission, exact retry scope, unchanged scientific
   bindings, clock mapping, expiry, mutation detection and single-use claims.
3. Bind the specific four-move exception, now granted by the user, to the exact
   proposal and original dispatches.
4. Implement the separate execution recovery and independent acceptance path;
   require exact replay fixtures, actual owned-process checks and independent
   review. Reuse only explicitly bound, unchanged prior player qualification.
   Requalify all three actual networks and the corrected entrypoint (183 cases),
   then exactly replay four already completed original games (indices 0-3).
   These are verification replays, not new scientific games or retries of the
   four unanswered moves. Saved-boundary tests separately exercise continuation,
   prefix corruption, token consumption, mixed provenance and duplicate rejection.
   Qualification has a four-hour stage bound within the original model cutoff.
5. Freeze that execution recovery separately, recheck absence, preservation,
   inputs and original deadlines, then launch only if every required check
   passes. The current admission-only package is not this launchable runner.
6. Finish the first 400-game block in original schedule order, its mandatory
   serial replays and the first scheduled look. Continue subsequent blocks only
   as allowed by the unchanged stopping rules. Final acceptance distinguishes
   original saved evidence from new execution and reports all four exceptions.

All preparation receipts are separate under
`outputs/splendorust_live4096_recovery_preparation_20261121_01`.

## Execution implementation map (prospective)

Use a separate version of the existing controller/runtime, rather than changing
the frozen implementation in place or globally weakening its verifier. The
recovered first block requires an explicit mixed-evidence receipt; subsequent
blocks can retain the existing scheduler and ordinary lane audit behavior.

- Original completed game indices are 0 through 228. Reuse them under their
  original plan/controller bindings, with the independent saved-game audit.
- Resume indices 229 through 232 first on their original lanes: lane 0 gets
  230, lane 1 gets 231, lane 2 gets 229, lane 3 gets 232. This is four fixed
  continuation jobs, not a new allocation of setups or seats.
- The fresh once-only queue contains original indices 233 through 399. The
  recovered block therefore consists of 229 preserved endings and 171
  continuation/fresh endings, exactly the original 400 games.
- A continuation journal references the entire original journal, including its
  unanswered final dispatch. A fresh attempt-2 event binds the original
  dispatch hash and a single-use retry claim. It does not rewrite old process
  identities, dispatch times, response clocks or accepted transitions.
- A mixed-game verifier reconstructs the old accepted prefix under the old
  plan, validates the exact listed retry, then validates new decisions under
  the separately frozen recovery. It must reject an omitted old move, changed
  state, unlisted/duplicate retry or any result after a terminal position.
- Old service lives require a distinct interrupted-prefix audit, not the
  successful-exit checker. The inherited forensic verifier supports an
  explicitly unfinished final request and an unclosed gzip stream while
  checking all prior observer/action/research records. Bind raw wire packets,
  trusted clock events, saved inputs/links, startup identities and current
  exact absence. Do not call the host interruption a deadline loss.
- New service lives keep the normal graph admission, source, actual clock,
  forensic, native ownership, closure and cleanup checks. Their lane source
  inventory contains only newly executed decisions; the combined block also
  checks uniqueness across original completed games, original accepted
  prefixes and new decisions.
- The first block's independent acceptance checks both evidence generations,
  and its original mandatory replay set still runs before the first look.
  Old failed owners never receive fabricated successful execution receipts.
- Test actual continuation on excluded, already completed qualification
  trajectories whose outcomes are known. This must not execute any of the four
  pending main-study decisions before their retry claims are frozen and
  authorized. Include interrupted/duplicate/rejected-retry fixtures and exact
  output checks for the unchanged networks.

This is a design for the remaining execution work, not a claim that an
execution recovery has already passed qualification.
