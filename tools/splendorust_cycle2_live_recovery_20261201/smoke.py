"""Real pre-launch trial of the recovered move path on engineering positions (never a reserved pair).

Each requested lane runs in its own process on its live model and controller CPUs, with the real
recovery implementation plan, the three committed models, the nine native search processes, a real
recovery move database, real admitted tokens and the original trusted perf_counter receipts. Each
lane plays one complete game from a seed in its own smoke domain, so the admitted decision, the
database receipt and transition checks, the clean service exit and the evidence compaction all run
for real before any scientific launch. Nothing here is science: outputs stay in the recovery
preparation folder and no reserved live pair is used.

usage: python -B -m tools.splendorust_cycle2_live_recovery_20261201.smoke --folder <PREP/smokeNN> --lanes 0 1 2 3
           --plan <PREP/preparedNN/implementation_plan.json>
"""
import argparse
import hashlib
import multiprocessing
import time
import traceback
from pathlib import Path

from . import common as c

DOMAIN = 'cycle2_live_recovery_20261201_smoke_v1'
CANDIDATES = ('cycle2_r0', 'cycle2_r1')


def seed(lane):
    return int(hashlib.sha256(f'{DOMAIN}|{lane}'.encode()).hexdigest(), 16)


def game_spec(lane):
    return dict(stage='engineering_smoke', block=None, game_id=f'smoke_lane{lane}', game_index=lane, pair_index=None,
                candidate=CANDIDATES[lane % 2], candidate_seat=(lane // 2) % 2, reference='larger_r0',
                seed_decimal=str(seed(lane)), start_player=0, simulations=512, world_pool=3,
                internal_seconds=119., complete_seconds=120.)


def initial(spec):
    from tools.future_training_rules_20261021 import decode_training_snapshot
    from tools.external_strength_screen_20261018 import rules
    state = rules.CorrectedEnv(seed=int(spec['seed_decimal'])).initial_state()
    state.current_player = state.start_player = spec['start_player']
    snapshot = rules.serialize_snapshot(state)
    decode_training_snapshot(snapshot)
    return snapshot


def require_unreserved(lanes):
    from tools.splendorust_cycle2_20261125 import reservation
    reserved = {int(p['seed_decimal']) for p in reservation.live_pairs()}
    c.require(not reserved.intersection(seed(lane) for lane in lanes), 'Smoke seeds are never reserved live pairs')


def run_lane(folder, plan_item, release_item, lane, max_plies):
    from . import lane as live_lane, transport
    from .database import Coordinator
    folder = Path(folder)
    manager = token = None
    try:
        from tools.future_training_rules_20261021 import verify_runtime_sources
        plan = c.validate_plan(c.read_bound(plan_item))
        sources = verify_runtime_sources()
        c.require(sources == plan['corrected_source_receipt'], 'Corrected smoke lane startup')
        release = c.read_bound(release_item)
        check = lambda: c.boundary(plan, release, model=True)
        check()
        spec = game_spec(lane)
        state = initial(spec)
        coord = Coordinator.create(folder / 'coordinator.sqlite',
            lanes={lane: dict(game_id=spec['game_id'], state=state, lease=dict(spec=spec, plan=plan_item, cell_id='smoke'))},
            model_deadline_utc=release['model_unix_deadline'], total_deadline_utc=release['unix_deadline'],
            provenance=dict(schema=DOMAIN, plan=plan_item, lane=lane))
        manager = transport.Services(folder / 'live', plan, dict(plan=plan_item, limits=release), check, 'operational', 2,
            model_cpu=plan['cpus'][lane], controller_cpus=[plan['placement']['controller_cpus'][lane]],
            original_allowed=plan['placement']['original_allowed'])
        manager.start()
        owner = dict(identity=c.identity(), lane=lane, smoke=DOMAIN)
        moves, seconds = [], []
        while True:
            check()
            row = coord.lane_snapshot(lane)
            if row['terminal'] or row['next_ply'] >= max_plies:
                break
            token = coord.try_dispatch(lane, epoch=0, game_id=spec['game_id'], ply=row['next_ply'],
                                       before_sha256=row['state_sha256'], owner=owner)
            c.require(token['granted'] is True and token['move_clock'] == 'perf_counter', 'Granted perf_counter token')
            c.save(folder / 'dispatches' / f'{token["token_id"]}.json', dict(token=token, before=row['state']))
            began = time.perf_counter()
            move, clock = live_lane.perform_decision(manager, token, row['state'], spec)
            seconds.append(time.perf_counter() - began)
            c.require(move['failure'] is None and clock['status'] == 'ok', 'Every smoke decision answered in time')
            c.require(clock['admission'] == token and type(clock['admitted_start_perf_counter_ns']) is int
                      and clock['admitted_start_perf_counter_ns'] <= token['dispatch_monotonic_ns']
                      and abs(clock['admitted_start_perf_counter_ns'] / 1e9 - token['dispatch_monotonic']) < 1e-6
                      and token['dispatch_monotonic'] <= clock['received_perf_counter_ns'] / 1e9 <= token['deadline_monotonic'],
                      'Admitted origin and receipt in the token clock domain')
            item = c.save(folder / 'games' / spec['game_id'] / 'moves' / f'{row["next_ply"]:04d}.json', move)
            live_lane.commit_move(coord, token, move, clock, item)
            moves.append(item)
            token = None
        final = coord.lane_snapshot(lane)
        exits = manager.finish()
        manager = None
        log = coord.verify_log()
        c.save(folder / 'result.json', dict(status='passed', lane=lane, spec=spec, moves=moves, plies=final['next_ply'],
            terminal=final['terminal'], winner=final['state']['state']['winner'] if final['terminal'] else None,
            decision_seconds=dict(max=max(seconds), mean=sum(seconds) / len(seconds)), service_exits=exits,
            database_log=log, identity=c.identity(), time=c.now()))
        return 0
    except BaseException:
        c.save(folder / 'failure.json', dict(error=traceback.format_exc(), lane=lane, token=token, identity=c.identity()))
        return 1
    finally:
        if manager is not None:
            try:
                manager.close()
            except BaseException:
                pass


def _child(folder, plan_item, release_item, lane, max_plies):
    raise SystemExit(run_lane(folder, plan_item, release_item, lane, max_plies))


def main(folder, lanes, plan_path, max_plies=c.MAX_PLIES):
    folder = c.safe_path(Path(folder).absolute(), output=True)
    c.require(not folder.exists() and lanes and len(set(lanes)) == len(lanes) and set(lanes) <= {0, 1, 2, 3},
              'Fresh smoke folder and distinct live lanes')
    require_unreserved(lanes)
    plan_path = c.safe_path(Path(plan_path).absolute())
    c.require(c.allowed_output(plan_path) and plan_path.name == 'implementation_plan.json', 'A recovery implementation plan')
    plan_item = c.artifact(plan_path)
    release_item = c.read(c.root.PREP / 'live/downstream_c201_01/scientific_driver/driver_request.json')['release_item']
    c.verify([release_item])
    started = c.now()
    context = multiprocessing.get_context('spawn')
    processes = {lane: context.Process(target=_child, args=(str(folder / f'lane_{lane}'), plan_item, release_item, lane, max_plies))
                 for lane in lanes}
    for process in processes.values():
        process.start()
    for process in processes.values():
        process.join()
    rows = {}
    for lane, process in processes.items():
        result = folder / f'lane_{lane}' / 'result.json'
        rows[lane] = dict(exit_code=process.exitcode, result=c.artifact(result) if result.exists() else None,
                          failure=c.artifact(folder / f'lane_{lane}' / 'failure.json') if (folder / f'lane_{lane}' / 'failure.json').exists() else None)
    passed = all(r['exit_code'] == 0 and r['result'] is not None and r['failure'] is None for r in rows.values())
    summary = c.save(folder / 'smoke_result.json', dict(schema=DOMAIN, status='passed' if passed else 'failed', lanes=rows,
        plan=plan_item, release=release_item, seeds={lane: str(seed(lane)) for lane in lanes}, started=started, finished=c.now(),
        science=False, reserved_pairs_used=0))
    print(c.canonical(summary))
    return 0 if passed else 1


if __name__ == '__main__':
    from tools.future_training_rules_20261021 import verify_runtime_sources
    verify_runtime_sources()
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', required=True)
    parser.add_argument('--lanes', type=int, nargs='+', required=True)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--max-plies', type=int, default=c.MAX_PLIES)
    args = parser.parse_args()
    raise SystemExit(main(args.folder, args.lanes, args.plan, args.max_plies))
