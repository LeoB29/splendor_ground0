# Live4096: qualified, frozen and awaiting launch

Finalized 20 November 2026. **The main comparison has not launched.** The brief
requires a separate user launch decision and quiet-machine confirmation. No
actual launch authorization file has been created.

## Frozen experiment

Freeze: [outputs/splendorust_live4096_20261120_02/freeze.json](C:/Users/leoba/Desktop/splendor_ground0/outputs/splendorust_live4096_20261120_02/freeze.json)

SHA256: `51e6eb11a3053d3f6b117250ba307222e88027dca77aed5e853adbbeaf50e7ea`

Both fixed step-7101 models, `larger_r0` and `larger_r1`, face original EF8A at
512 simulations, three worlds, cpuct 0.4, depth 64, dynamic FPU, float32 and batch 1.
Maximum 3,600 games: 1,800 independent swapped-seat pairs, balanced between the
two candidates. Nine scheduled looks occur every 400 games, in schedule order,
after the mandatory serial replay barrier.

The user chose **sequentially adjusted lower bound above 50%**. Historical 55%
and each-seat gates remain descriptive. `larger_r0` was designated before play;
pooled superiority plus its own observed score above 50% supports consideration,
not automatic adoption or an individual superiority claim. EF8A remains the
reference until the user decides.

Corrected rules/catalogue and the disclosed inherited late heuristic, pre-reveal
choices, forced-pass and deadlock conventions are unchanged. The decision guards
remain 119 seconds internally and 120 seconds externally. Timeouts are losses;
failed decisions are never retried. Other failures stop the study as incomplete.

## Qualification and acceptance

- All **230 model-free tests** passed.
- All three networks passed exact state import, graph/training-side parity and
  corrected-entrypoint qualification: **183 decision cases**.
- **Eight fresh operational games**, 434 playing decisions, and exact full-game
  replays of all eight games and 434 decisions passed. Zero timeouts or game failures.
- Independent saved-evidence acceptance passed. All seven owned executions
  exited with code 0 and clean cleanup. All **137 exact process identities**,
  including owner, launcher and observer, were independently found absent.

Original playing clocks: mean 2.529 seconds, median 2.682 seconds, 95th percentile
3.130 seconds, maximum 3.908 seconds. These qualify the research budget;
406 of 434 completed moves exceeded one second. Operational games are excluded
from the strength result and from training.

The earlier version and all preparation failures are preserved. Version 2 uses
qualified lossless shared records: original clock/input/summary records reconstruct
the original wire and forensic gzip bytes exactly. Only redundant successful,
closed version-2 logs are removed. Failed lifetimes and earlier evidence remain
intact. Per-audit verification contexts remove duplicate reconstruction passes
while retaining physical-input, complete-stream and terminal-hash checks.

## Resource envelope and measured forecast

| Quantity | Frozen or measured value |
|---|---:|
| Overall hard limit | 192 hours / 8 days |
| Model-work cutoff, including intervening checks and replays | 144 hours / 6 days |
| Verification window remaining after that cutoff | 48 hours |
| Per-process / aggregate RSS ceilings | 2 GiB / 8 GiB |
| Main evidence cap | 52.83 GiB |
| Required free space, including 5 GiB reserve | 57.83 GiB |
| Free space observed at freeze | 62.20 GiB |
| Maximum-sample forecast through last model/replay | 110.9 hours |
| Maximum-sample forecast including final acceptance | 156.5 hours / about 6.5 days |

The brief's 120/108-hour figures were suggested caps. The 192/144-hour envelope
was chosen and independently reviewed **before this version's qualification
freeze**, after measuring the substantial readback cost. No active or frozen
clock was extended. Move deadlines, players, sample and statistical rules did
not change.

The forecast includes serial audit time and conservatively scales startup from
eight games. A 20% broad slowdown projects 187.8 hours total, within 192 hours;
this is a scenario, not a confidence bound or guarantee. Earlier scheduled
stopping would shorten the run. Launch admission still requires sufficient
actual free disk and no other study package running. No available-RAM or
speed-forecast admission gate was added.

![Measured storage allowances](C:/Users/leoba/Desktop/splendor_ground0/outputs/splendorust_live4096_preparation_20261120_02/closeout/storage_allowance_v2.png)

## Evidence

- [Independent source review](C:/Users/leoba/Desktop/splendor_ground0/outputs/splendorust_live4096_preparation_20261120_02/reviews/final_independent01.json)
- [Independent post-exit review](C:/Users/leoba/Desktop/splendor_ground0/outputs/splendorust_live4096_preparation_20261120_02/closeout/independent_review.json)
- [Actual closeout checks](C:/Users/leoba/Desktop/splendor_ground0/outputs/splendorust_live4096_preparation_20261120_02/closeout/checks01.json)
- [Measured timing forecast and assumptions](C:/Users/leoba/Desktop/splendor_ground0/outputs/splendorust_live4096_preparation_20261120_02/forecast02/timing_forecast.md)
- [Qualified storage and execution protocol](C:/Users/leoba/Desktop/splendor_ground0/docs/engineering/splendorust_live4096_storage_execution_20261120.md)

## Exact future authorization and launch

**Example format only.** Write this file only after the user explicitly approves
launch and confirms the machine is quiet. Its future location is
`C:/Users/leoba/Desktop/splendor_ground0/outputs/splendorust_live4096_20261120_02/main_launch_authorization.json`:

```json
{
  "explicit_user_launch": true,
  "machine_quiet_confirmed": true,
  "plan": {
    "path": "outputs/splendorust_live4096_20261120_02/freeze.json",
    "bytes": 1246524,
    "sha256": "51e6eb11a3053d3f6b117250ba307222e88027dca77aed5e853adbbeaf50e7ea"
  }
}
```

The exact entry point, with workspace working directory and `PYTHONPATH` set to
`C:/Users/leoba/Desktop/splendor_ground0/src;C:/Users/leoba/Desktop/splendor_ground0`, is:

```powershell
& 'C:/Users/leoba/anaconda3/python.exe' -B -u -m tools.splendorust_live4096_20261120_v2.observer --authorization 'C:/Users/leoba/Desktop/splendor_ground0/outputs/splendorust_live4096_20261120_02/main_launch_authorization.json'
```

For a Codex tool launch, use the qualified detached method below instead of
leaving that observer inside a transient tool-owned Windows Job. This recipe
launches the same entry point once and records its exact identity. It is
documentation only and has not been run for main play.

```python
import ctypes, ctypes.wintypes as w, subprocess, sys, psutil
from tools.splendorust_live4096_20261120_v2 import common as c
from tools.splendorust_live4096_20261120_v2.owner import child_environment

authorization = c.OUT / 'main_launch_authorization.json'
auth = c.read(authorization)
c.require(auth.get('explicit_user_launch') is True
          and auth.get('machine_quiet_confirmed') is True
          and auth.get('plan') == c.artifact(c.PLAN), 'Exact later user authorization')
c.require(not (c.OUT / 'launcher_claim.json').exists()
          and not (c.OUT / 'claim.json').exists(), 'No duplicate or reset run')
folder = c.OUT / 'detached_main_launch'
folder.mkdir(parents=True, exist_ok=False)
args = [sys.executable, '-B', '-u', '-m', c.PACKAGE + '.observer',
        '--authorization', str(authorization)]
flags = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
         | subprocess.CREATE_BREAKAWAY_FROM_JOB)
with (folder / 'stdout.log').open('xb') as out, (folder / 'stderr.log').open('xb') as err:
    process = subprocess.Popen(args, cwd=c.ROOT, env=child_environment(),
        stdin=subprocess.DEVNULL, stdout=out, stderr=err, creationflags=flags)
    identity = dict(pid=process.pid, created=psutil.Process(process.pid).create_time())
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.IsProcessInJob.argtypes = [w.HANDLE, w.HANDLE, ctypes.POINTER(w.BOOL)]
    kernel.IsProcessInJob.restype = w.BOOL
    in_job = w.BOOL()
    c.require(kernel.IsProcessInJob(w.HANDLE(int(process._handle)), None,
              ctypes.byref(in_job)) and not in_job.value,
              'Retained observer handle is outside tool Job')
    c.save(folder / 'launch_receipt.json', dict(plan=c.artifact(c.PLAN),
        authorization=c.artifact(authorization), identity=identity, command=args,
        creation_flags=flags, retained_handle_checked=True,
        outside_tool_windows_job=True, time=c.now()))
```

Use the same Python executable and environment as qualification. The frozen
launcher independently rechecks source hashes, role, topology, storage and
competing studies before claiming its original clocks. Never retry a failed
decision, replace a game, reuse a claim or edit the freeze. Do not recreate
scheduled chat monitors. No promotion, collection or training follows automatically.

## What this result establishes

The trained models and EF8A use a qualified common playing route, completed moves
reproduce exactly, and the full evidence allowance fits the drive. Playing-strength
evidence will come from the main comparison; these operational games do not answer it.

## The next step

Launch this frozen comparison after the separate user decision and quiet-machine
confirmation required by the brief. Verification and reporting are automatic parts
of the frozen owner pipeline. Main play has not started.

## The broader picture

Training on 4,096 games improved offline learning measures over the smaller corpus.
This comparison tests whether that improvement becomes stronger play under equal
search. A reproducible gain would support the next learning cycle. Unresolved or
harmful results keep EF8A as the reference and inform the next research choice.
