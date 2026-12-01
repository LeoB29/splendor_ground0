"""Read-only admission of the failed first live attempt (1 Dec 2026, 10:03-10:12 Paris).

Proves from preserved files only (never the failed coordinator.sqlite) that:
  * training passed and committed both endpoints before the live stage started;
  * the live attempt stopped at the first admitted move of operational_0001_s0 (lane 2, ply 0) on
    the clock-domain check, and the coordinator and live driver failed closed;
  * no move was searched, returned or applied: one dispatch token exists and it has no response,
    every service made zero guarded decisions, and no game record exists;
  * on this interpreter time.monotonic and time.perf_counter are different clocks.
The recovery replays the same reserved schedule from the start; operational games are excluded
from the science, and no main game was dispatched.
"""
import json
import time
from . import common as c

FAILED_OUT = c.ROOT / 'outputs/splendorust_cycle2_live_20261125_01'
OLD_PREP = c.root.PREP
LIVE_DRIVER = OLD_PREP / 'live/downstream_c201_01/scientific_driver'
QUEUE_DRIVER = OLD_PREP / 'downstream_c201_01/scientific_driver'
TRAINING_DRIVER = OLD_PREP / 'training/downstream_c201_01/scientific_driver'
CLOCK_ERROR = 'CYCLE2: Same qualified monotonic/performance hardware clock domain'
RESUME_ERROR = 'CYCLE2: Failed or unknown decisions cannot resume'


def _read(path, items):
    items.append(c.artifact(path))
    return c.read(path)


def verify():
    items = []
    queue = _read(QUEUE_DRIVER / 'driver_result.json', items)
    c.require(queue['status'] == 'failed' and queue['payload'] is None and
              queue['error'].rstrip().endswith('Failed or alien driver result stops succession') and
              [d['kind'] for d in queue['delegations_pending_or_complete']] == ['training', 'live'],
              'Coordinator failed closed after delegating training and live')
    training = _read(TRAINING_DRIVER / 'driver_result.json', items)
    c.require(training['status'] == 'passed' and training['error'] is None and training['payload']['models_fixed'] == 2 and
              all(training['payload'][k] is False for k in ('checkpoint_selection', 'best_seed_selection', 'automatic_promotion')),
              'Training passed with both fixed endpoints and no selection')
    live = _read(LIVE_DRIVER / 'driver_result.json', items)
    c.require(live['status'] == 'failed' and live['payload'] is None and
              'Failed phase preserved; no implicit retry' in live['error'] and
              [x['path'].split('/')[-2] for x in live['executions']] == ['actual_endpoints', 'actual_endpoints_audit', 'operational_play_e0000'],
              'Live driver passed both endpoint phases and failed in the first operational play phase')
    play = _read(LIVE_DRIVER / 'work/phases/operational_play_e0000/result.json', items)
    c.require(play['status'] == 'failed' and 'Lane failure is preserved; no retries' in play['error'], 'Play phase failed closed')
    cells = FAILED_OUT / 'cells'
    c.require(sorted(p.name for p in cells.iterdir()) == ['operational'], 'Only the operational cell was ever started')
    cell = cells / 'operational'
    c.require(not (cell / 'games').exists(), 'No game record was written')
    epoch = cell / 'epoch_0000'
    c.require(sorted(p.name for p in cell.iterdir() if p.is_dir()) == ['epoch_0000'], 'One epoch only')
    epoch_failure = _read(epoch / 'failure.json', items)
    c.require('Lane failure is preserved; no retries' in epoch_failure['error'] and epoch_failure['no_retry'] is True,
              'Epoch failed closed without retry')
    lanes = {}
    for lane in range(4):
        folder = epoch / f'lane_{lane}'
        dispatches = sorted((folder / 'dispatches').glob('*.json')) if (folder / 'dispatches').exists() else []
        failure = _read(folder / 'failure.json', items) if (folder / 'failure.json').exists() else None
        service = folder / 'live/services/life_0000'
        exit_path = service / 'service/service_exit.json'
        service_exit = _read(exit_path, items) if exit_path.exists() else None
        events = (service / 'transport/events.jsonl').read_text().splitlines()
        items.append(c.artifact(service / 'transport/events.jsonl'))
        rows = [json.loads(line) for line in events if line.strip()]
        c.require(len(rows) <= 1 and all(r['request_id'] == 'request-00000001' and r['deadline_seconds'] == 300.0 for r in rows),
                  'At most the single 300 s graph-admission request completed; no 120 s move request')
        if service_exit is not None:
            c.require(service_exit['guarded_decisions'] == 0 and service_exit['requests'] == 1,
                      'Service made zero guarded decisions')
        lanes[lane] = dict(failure=failure is not None, dispatches=[p.name for p in dispatches],
                           graph_admission_completed=len(rows) == 1, service_exit=service_exit is not None)
        if lane == 2:
            c.require(failure is not None and CLOCK_ERROR in failure['error'] and failure['token']['status'] == 'ACTIVE'
                      and failure['token']['response'] is None and failure['token']['ply'] == 0
                      and failure['token']['game_id'] == 'operational_0001_s0', 'Lane 2 stopped on the clock check before any search')
            c.require(len(dispatches) == 1 and dispatches[0].stem == failure['token']['token_id'], 'The single dispatch token')
            dispatch = _read(dispatches[0], items)
            c.require(dispatch['token'] == failure['token'], 'Dispatch file equals the failed token')
        elif lane in (1, 3):
            c.require(failure is not None and RESUME_ERROR in failure['error'] and failure['token'] is None and not dispatches,
                      'Lanes 1 and 3 stopped before dispatch')
        else:
            c.require(failure is None and not dispatches and not rows, 'Lane 0 was still in graph admission when stopped')
    monotonic, perf = time.get_clock_info('monotonic'), time.get_clock_info('perf_counter')
    return dict(schema='cycle2_live_failed_attempt_v1', status='admitted_failed_attempt', failed_live_root=FAILED_OUT.relative_to(c.ROOT).as_posix(),
                failed_game='operational_0001_s0', failed_ply=0, failed_lane=2, failed_check=CLOCK_ERROR,
                moves_searched=0, moves_returned=0, moves_applied=0, games_recorded=0, main_games_dispatched=0, lanes=lanes,
                interpreter_clocks=dict(monotonic=monotonic.implementation, perf_counter=perf.implementation,
                                        same=monotonic.implementation == perf.implementation),
                training_passed=True, evidence=items, read_only=True, coordinator_database_opened=False)


def record():
    value = verify()
    c.require(value['interpreter_clocks']['same'] is False, 'Root cause reproduced on this interpreter')
    return c.save(c.PREP / 'failed_attempt.json', value)


R1_DRIVER = c.PREP / 'scientific_driver'
R1_OUT = c.ROOT / 'outputs/splendorust_cycle2_live_recovery_20261201_01'
BOUNDARY_ERROR = 'CYCLE2: New evidence boundary'


def verify_recovery01():
    """Recovery attempt R1 (launched 1 Dec 12:37): refused at its first cell write, before any lane or move."""
    items = []
    live = _read(R1_DRIVER / 'driver_result.json', items)
    c.require(live['status'] == 'failed' and live['payload'] is None and
              'Failed phase preserved; no implicit retry' in live['error'] and
              [x['path'].split('/')[-2] for x in live['executions']] == ['actual_endpoints', 'actual_endpoints_audit', 'operational_play_e0000'],
              'R1 passed both endpoint phases and failed in the first operational play phase')
    observer = _read(R1_DRIVER / 'observer_result.json', items)
    c.require(observer['status'] == 'failed', 'R1 observer recorded the failure')
    for name in ('actual_endpoints', 'actual_endpoints_audit'):
        items.append(c.artifact(R1_DRIVER / 'work/phases' / name / 'observed_exit.json'))
    play = _read(R1_DRIVER / 'work/phases/operational_play_e0000/result.json', items)
    c.require(play['status'] == 'failed' and BOUNDARY_ERROR in play['error'] and 'in create_cell' in play['error'] and
              "c.save(root/'config.json',config)" in play['error'], 'Refused at the first cell configuration write')
    files = [p for p in R1_OUT.rglob('*') if p.is_file()] if R1_OUT.exists() else []
    dirs = sorted(p.relative_to(R1_OUT).as_posix() for p in R1_OUT.rglob('*') if p.is_dir()) if R1_OUT.exists() else []
    c.require(files == [] and dirs in ([], ['cells', 'cells/operational']), 'R1 output root holds no file: no cell, lane, token or game')
    return dict(schema='cycle2_live_failed_recovery_attempt_v1', status='admitted_failed_attempt', attempt='R1',
                driver_root=R1_DRIVER.relative_to(c.ROOT).as_posix(), output_root=R1_OUT.relative_to(c.ROOT).as_posix(),
                empty_directories=dirs, failed_check=BOUNDARY_ERROR, cause='live OUT outside the frozen cycle publisher allowlist',
                lanes_started=0, tokens=0, moves_searched=0, moves_returned=0, moves_applied=0, games_recorded=0,
                main_games_dispatched=0, evidence=items, read_only=True)


def record_recovery01():
    return c.save(c.PREP / 'failed_recovery01.json', verify_recovery01())
