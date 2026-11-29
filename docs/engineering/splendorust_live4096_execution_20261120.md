# Live4096 implementation and qualification

This is the separate implementation of the 20 November live4096 brief.
The user explicitly chose the sequentially adjusted lower bound above 50%
on 20 November. Historical 55% and per-seat gates remain descriptive; no model
is adopted automatically. larger_r0 is designated before any games.

The main benchmark is NOT authorized to launch by this preparation task.
Preparation includes model-free statistical qualification, exact three-network
import/graph/corrected-entrypoint qualification, eight excluded operational games
and their serial full-game reproductions, independent review, and final freeze.
The full 1,800-pair main schedule and all initial states are frozen before the
first model call in a separate qualification plan. This plan cannot run main games.

The qualification plan is capped at six hours overall and five hours of model
work, with 4 GiB per process and 12 GiB aggregate initial ceilings. The final
benchmark uses 120 hours overall and a 108-hour model cutoff. Its actual RSS
and evidence caps are determined from qualification with an explicit margin.
No available-RAM or CPU-speed forecast gate is introduced. The brief's actual
disk admission formula and exclusion of other running studies are mandatory.
The seed-registry scan uses a separate 30-minute model-free bound.

All new cross-process polled JSON receipts, including release/owner/result files,
are written to a temporary name, flushed to disk and atomically renamed. Polling
readers use an original bounded retry clock. The inherited trusted clock writes
its private working receipts synchronously; these are read only after its write
returns, never polled. Successful working receipts are then losslessly archived
before their final references are published. Existing studies and evidence are untouched.
Unaccepted pilot modules are copied, identified as such, and separately tested;
they are not imported as accepted dependencies. Native Windows Job membership
and original process handles determine ownership, never a recursive PID tree.

Every live lane holds three networks, each with its own graph and identical
inference/search route. All outputs and imported weights must match exactly.
512 simulations, three worlds, cpuct 0.4, depth 64, float32, dynamic FPU,
shared-stream mode, 119-second internal and 120-second external clocks remain
fixed. Corrected rules and the inherited late heuristic, pre-reveal auxiliary
choices and forced-pass/deadlock conventions are disclosed in the brief.

Main play has a barrier every 400 games, exactly the scheduled complete pairs,
balanced between both candidates. Selected entire games are reproduced serially
before each look. A timeout is retained as a loss; the failed decision is never
retried. Other scientific, resource, evidence or legality errors stop incomplete.
Operational failures stop qualification. No replacement games, boundary tuning,
seed selection, threshold changes, automatic promotion or follow-up study.

Final launch requires a separate explicit user authorization file binding the
final freeze and confirming a quiet machine. The preparation closeout supplies
the exact command and format. No such authorization file is created here.
