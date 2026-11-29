# Live4096 amended recovery running — 21 November 2026

The user authorized exactly one disclosed 120-second retry for each of four moves interrupted by the Windows Update restart. The separate recovery launched at 14:06 Paris. Its startup preservation check passed, all four workers started, and all four interrupted games finished naturally by 14:21:17 Paris. At confirmation, the workers were continuing the remaining scheduled games with no new failure or stop.

## What was preserved

The original attempt `outputs/splendorust_live4096_20261120_02` remains incomplete and unchanged. Its 229 completed games, 105 accepted moves in unfinished games, four unanswered dispatches and incomplete shutdown records are retained. The new run is explicitly an **amended recovered benchmark**.

The players remain EF8A and the two fixed 4,096-game checkpoints, each using 512 simulations and three worlds. Rules, samples, seat pairing, search, precision, 120-second move limit, timeout-loss policy and sequential criteria are unchanged. Maximum 3,600 games; scheduled checks every 400 games. EF8A remains the reference.

Original deadlines remain **27 November 00:46:41.973923 Paris** for model work and **29 November 00:46:41.973923 Paris** overall. The new monotonic clock maps to those original absolute deadlines; no fresh study allowance was granted.

## Qualification and actual continuation

- 138 source-bound recovery tests passed.
- 183 actual network and corrected-rules cases passed.
- Four original completed games reproduced all 222 decisions exactly.
- Independent acceptance and post-exit review passed; all 49 qualification process identities were absent.
- The original full-service audit matched all 12,831 accepted decisions across responses, clocks, inputs, links and forensic records.
- Full preservation checks covered all 39,575 original files. The first saved-game audit's preparation time-cap failure and its qualified continuation remain preserved.
- Independent inspection confirmed exactly four attempt-2 tokens, each bound to its original position, lane and owner. Each first retry used request 2; the following ordinary move used attempt 1 and request 3. Original journal/input hashes were unchanged.

| Lane | Interrupted game | Zero-based ply | Retry time |
|---|---:|---:|---:|
| 0 | 230 | 31 | 3.873 s |
| 1 | 231 | 25 | 3.240 s |
| 2 | 229 | 34 | 3.017 s |
| 3 | 232 | 15 | 3.176 s |

All four games subsequently finished naturally without a recorded deadline failure. These launch checks establish a qualified continuation; they do not establish playing strength or replace the scheduled replay and final acceptance checks. No partial scores were examined.

## Current execution and receipts

- Frozen runtime: `tools/splendorust_live4096_resume_20261121` (do not edit).
- Main output: `outputs/splendorust_live4096_resume_20261121_01`.
- Main freeze SHA256: `3f92822b88dae527fd08ff10626a4b0d276509c1c0136819774d12fee2863d66`.
- Preparation: `outputs/splendorust_live4096_recovery_preparation_20261121_01`.
- Final launch confirmation: `resume_confirmed01.json` in preparation.
- Independent actual-continuation review: `reviews/first_four_continuations01.json`, SHA256 `2b743528ff8f4ee7606cf2748cc72c2d7dd1f48f46d56fd7e7697b93b89f111c`.
- Observer PID 14652, birth 1795266373.8697493; launcher PID 30892, birth 1795266374.346042; owner PID 32096, birth 1795266378.6134222. The outer observer's retained native handle confirmed it is outside the tool's transient Windows Job.
- Worker identities: lane 0 PID27540/birth1795267135.5141492; lane 1 PID33464/birth1795267135.4908316; lane 2 PID34720/birth1795267135.4353044; lane 3 PID33508/birth1795267135.467121.

The four unfinished games retained their original lanes. The shared queue then continues indices 233–399, combining the retained 229 endings with 171 resumed/new endings at the first 400-game barrier. Mandatory serial replays and sequential analysis follow automatically, with later blocks determined by the unchanged stopping rules. All four retry permissions have been consumed; no additional retries are authorized. Do not start a duplicate run. No scheduled chat automation was created.

The research question remains whether the offline improvement from training on 4,096 games produces stronger live play than the original EF8A network at the same search budget. This recovery preserves that comparison and its disclosed limitations.
