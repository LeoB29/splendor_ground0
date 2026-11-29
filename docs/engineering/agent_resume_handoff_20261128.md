# Fresh-chat handoff for the implementing agent — 28 November 2026, 12:45 Paris

This replaces `agent_resume_handoff_20261126.md` as the short entry point.
`AGENT_CURRENT.md` (top section only) holds the hashes.

## A. How to start the chat (for the user)

1. In Codex, open a **brand-new chat**. Do not continue or fork the old project chat from 17 October:
   it has made 16,834 model calls and sits near full memory, so every step re-sends about 180,000 tokens.
2. Do not resume the old helper agents (`final_audit_independent_20261124`, `recovery_boundary_20261123`,
   `live_acceptance_delay`). Each carries 140,000–200,000 tokens of its own history.
3. Paste the prompt in section E.
4. One task per chat. When a stage finishes, start a new chat with a fresh short note rather than continuing.
5. If it starts several helper agents at once, or prints large files, stop it and point it back to section B.

## B. Token rules for the agent (mandatory)

- Read only this note and the **first section** of `AGENT_CURRENT.md` (`head -c 6000`).
  `AGENT_CURRENT.md` is 2.1 MB and `AGENT_HANDOFF.md` 1.7 MB; never read either in full.
  If you need older detail, `grep` for a specific term.
- Never print a file over about 20 KB. Freeze, stage and contract files are 450 KB or more, and some exit receipts exceed 1 MB.
  Extract fields with a small Python one-liner instead.
- **No helper or sub-agents** unless the user explicitly asks. If an independent review is required, use exactly one fresh,
  non-forked reviewer and give it only file paths and the question.
- Prefer few, larger steps over many tiny ones. Check status from small receipts only.

## C. Where things stand

- **Collection is running again** (relaunched 28 Nov 12:40 with the user's approval, by the Claude Code advisor).
  - Driver `PREP/collection/scientific_recovery_20261128_01`.
  - First it replays failed batch c137 exactly into
    `outputs/splendorust_cycle2_collection_20261125_01/amended_recovery_20261128_01/c137`.
    If any move differs, it stops, with no second attempt.
  - Then it continues c138–c271 into `cells/` and runs final acceptance.
  - 2,192 of 4,352 games were accepted before the stop. About 58 games/hour, so roughly **37–40 hours to go:
    finish around 30 Nov late morning**. This is an estimate.
- **Automatic coordinator is running again**: `PREP/succession_recovery_20261128/scientific_driver01`.
  It waits for the recovery collection, then launches the unchanged trainer, the binding review and the live test vs r0.
- Original failed batch, driver and queue stay recorded as FAILED. Deadline ceiling: **16 Dec 2026, 20:09 Paris**.
- PREP = `outputs/splendorust_cycle2_preparation_20261125_01`.
- **Do not launch any second collector or coordinator. Do not edit frozen files.**

## D. The tasks

1. **Monitor read-only.** Accepted batches: `ls PREP/collection/scientific_recovery_20261128_01/accepted_cells | wc -l`
   (+137 earlier; ×16 games). The c137 result appears as `c137_exact_reproduction.json` in that folder.
   Failures appear as `driver_result.json` / `observed_driver_exit.json` with status `failed`.
2. **Main engineering task: the job-list fix before the live test.**
   - Cause of the 27 Nov stop: `tools/splendorust_collection4096_resume_20261118_v2/ownership.py` `members()`.
     It retries 8 times with no wait when Windows briefly reports more assigned processes than listed,
     which happens while a worker is exiting.
   - The bounded-wait fix (`tools/splendorust_cycle2_recovery_20261128/job_snapshot.py`) is active only in the outer observers.
     Inner collection workers still use the old loop, so collection may stop again. That would be a clean stop; the user accepted this risk.
   - The live stage imports the same module (`tools/splendorust_cycle2_live_20261125/ownership.py`).
   - Work out, cheaply and in plain language, the simplest qualified way to apply the fix to the training and live stages
     before the live test launches. The coordinator will otherwise launch them automatically with the old code.
   - Propose it to the user and implement only after their go-ahead. Separate versioned files only.
3. **If anything stops**, preserve everything and diagnose from receipts. Then tell the user in plain language with a fix,
   and wait for their go-ahead.
4. **Launch lesson.** Agent tool shells run inside a Windows Job that forbids breakaway, and the launchers refuse such observers.
   A failed launch leaves exclusive log files that block a clean retry. Before any launch, test breakaway, or have the user
   run the command in their own terminal.
5. At stage boundaries, prepend a short dated section to `AGENT_CURRENT.md` (CRLF line endings) and give the user a one-paragraph update.
   No commits or pushes unless the user asks.

## E. Prompt to paste

```
You are the implementing agent for the Splendor research project (C:\Users\leoba\Desktop\splendor_ground0), starting fresh.

First read ONLY: AGENTS.md, docs/engineering/agent_resume_handoff_20261128.md, and the first 6000 bytes of AGENT_CURRENT.md. Follow the token rules in section B of the handoff strictly: no helper/sub-agents unless I ask, never print files over ~20 KB, never read AGENT_CURRENT.md or AGENT_HANDOFF.md in full.

Cycle 2 collection and the automatic coordinator were relaunched on 28 Nov at 12:40 and are running. Do not launch, restart or duplicate anything, and do not edit frozen files.

1. Give me a short plain-language status: is the c137 exact reproduction done and did it match, how many games out of 4,352 are accepted, rate, rough finish time, any problems.
2. Then work on task D2 (the job-list fix for the training/live stages): investigate cheaply, and come back to me with the simplest safe option and its cost before implementing anything.
```
