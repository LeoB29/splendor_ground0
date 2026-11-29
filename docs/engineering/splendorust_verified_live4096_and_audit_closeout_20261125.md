# Accepted training benchmark and faster verification — 25 November 2026

Both authorized jobs completed automatically overnight. Independent closeout on
25 November confirmed the saved results, actual clean child exits, native
ownership and absence of every recorded process. Nothing remains running.

## Training benchmark: accepted recovered result

The corrected final audit finished at about **04:47 Paris**, after **6 hours
14 minutes**. It accepted all **2,000 games**, **111,226 playing decisions**,
**20 exact whole-game replays** (1,132 replayed decisions) and **zero timeout
forfeits**. Complete preservation checks covered all three historical archives:
268,113 files and 18,798,012,001 bytes. No game or model was rerun by finalization.

The two fixed training seeds together scored **54.10% against EF8A**, with a
sequentially adjusted interval of **50.98–57.21%**. This passes the frozen pooled
superiority rule at matched 512 simulations and three worlds. Descriptive scores
were 53.90% for predesignated `larger_r0` and 54.30% for `larger_r1`, with 1,000
games each. Individual superiority of `larger_r0` was not separately established.

The result remains labelled **thrice_amended_recovered_benchmark**, with the
12 previously approved interrupted-move retries and qualified duplicate-log gap
disclosed. The original and subsequent failed attempts remain preserved and
incomplete; the successful saved-only final verification is reported separately.
No new scientific exception was added.

This supports considering the predesignated `larger_r0` as the next working
reference and teacher, exactly as the original decision table specified. Do not
select `larger_r1` because its descriptive score happens to be higher. **EF8A
remains the reference until the user approves a change**, and should remain a
permanent comparison anchor afterward. No adoption or new training has launched.

## Faster verification: bounded qualification passed

Qualification started automatically at **04:47:29 Paris** and finished at
**04:59:08**, taking about **11 minutes 39 seconds** after the audit. All **298
tests passed**, with zero skips. The two deliberate failure cases produced the
intended exits 1 and 7 and could not create a successful checkpoint. Earlier
successful work remained reusable after those failures. There were no unexpected
new failures; all failed test and experiment attempts remain available.

The fixed sample was the final b04 serial replay service: 233 requests,
232 accepted decisions across four replay games. The original, new first-check
and reused-checkpoint routes returned exactly the same accepted proof.

| Route | Measured runs, seconds | Median |
|---|---|---:|
| Original checker | 177.141, 159.828 | 168.485 s |
| New first check, including checkpoint publication | 121.969, 115.781 | 118.875 s |
| Reused checkpoint, including fresh content checks | 4.485, 4.297, 4.203 | 4.297 s |

The new first check used **29.44% less time**. Reuse used **97.45% less time**
than the original checker, equivalent to **39.21 times faster** for this fixed
service. Each reuse freshly hashed roughly 446.5 MB across 3,132–3,133 input and
receipt files; it did not rely on file timestamps or the old integrity claim.
The operating-system file cache was uncontrolled, and the sample is small.

These are **service-level measurements, not an entire-audit speedup**. Game and
replay validation, global checks and final full-archive integrity remain required.
The separate source bridges expose the qualified service-phase callback; a future
study must bind it into its own frozen entry point and qualify that integration.
No current or historical frozen checker was changed.

## Evidence and next decision

- Scientific accepted proof: `outputs/splendorust_live4096_final_audit_20261124_01/worker/result.json`.
- Original automatic closeout: `outputs/splendorust_phased_verification_20261124_01/current_audit_closeout.json`.
- Engineering result and observed coordinator exit: `outputs/splendorust_phased_verification_20261124_01/qualification.json` and `observed_qualification_exit.json`.
- Independent combined closeout: `outputs/splendorust_phased_verification_preparation_20261124_01/reviews/closeout01.json`, SHA `bf779cb593bbe019c65459d5f0812e97dac3427014a22139cb11402575536259`.
- Presentation figure and source metadata: `outputs/splendorust_verified_closeout_20261125_01/results_v2.png` and `figure_metadata_v2.json`.

The closeout freshly confirmed 231 historical/audit identities and 17 engineering
identities absent. Actual supervised child exits were zero and cleanup was clean.
Outer observer results and exact absence were checked; no unavailable directly
observed outer-observer exit code is claimed. Original absolute deadlines and
bounded local allowances were respected.

Recommended next decision: approve or decline adoption of the predesignated
`larger_r0`, then prepare the next bounded self-play/training cycle with EF8A as
the permanent anchor and the qualified verification component integrated. Further
audit optimization should follow measured remaining costs. No further study,
model promotion, external testing or data collection was authorized or launched
by this closeout.
