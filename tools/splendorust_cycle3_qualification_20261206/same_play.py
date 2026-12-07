"""Check B, same play as cycle 2 (design 7.3). QUALIFICATION ONLY, same-play mode.

binding.install_same_play binds this process (and its spawned decision services, which re-run this module as
``__mp_main__``) to cycle 2's teacher larger_r0 (RES3 loader, same_play_teacher) and cycle 2's seed domain.
The 4 cycle-2 engineering games are then replayed from their initial states with the cycle-3 code path:
schedule.engineering() -> data.initial_snapshot -> replay.token -> collector.decision (cycle-3 Service with
cycle-3 custody, serve, adapters.initialize/Teacher.choose, data.validate_row with audit.verify_move and the
accepted decode_row) -> common.save of each move -> collector.game_record. Four lanes, one Service each on
CPUs 0/2/4/6, game i on lane i as in cycle 2. Each game follows the replayed actions (no forcing).

Comparison (compare.game) against BOTH saved cycle-2 runs, and the two saved runs against each other as a
control: header without rows, exact ply count and order, and per ply the fields of
reproduction_20261128.py:11. Declared difference: the capture_profile descriptor inside teacher.

    python -B -m tools.splendorust_cycle3_qualification_20261206.same_play [--name NAME] [--check-inputs]
"""
import argparse
import json
import sys
import threading
import time
import traceback

from tools.splendorust_cycle3_collection_20261206 import common as cc
from . import binding

if __name__ in ('__main__', '__mp_main__'):
    BINDING = dict(output=binding.bind_output_root(__spec__.name, __name__),
                   same_play=binding.install_same_play(__spec__.name, __name__))

SAVED = 'outputs/splendorust_cycle2_collection_20261125_01/'
RUNS = dict(engineering=SAVED + 'engineering/cell', engineering_retry01=SAVED + 'engineering_retry01/cell')
GAMES = tuple(f'engineering_{i:04d}' for i in range(4))
EXPECTED_PLIES = 212
CYCLE2_CAPTURE_PROFILE = dict(bytes=2159, sha256='55cfd63f040230fc8edfeebee354e29a0bc624db5cb05ae49b7c69f39cbe6501')
CYCLE2_GLOBAL_PLAN = dict(path='outputs/splendorust_cycle2_20261125_01/plan.json', bytes=7531,
                          sha256='ac2f5cc2b274ee667f8a28b685f767b5fdb02e400e0cf3cf0673c9aa5d376f29')
# Cycle-3 strings that differ from cycle 2 (collector package). None enters a compared field in same-play mode.
RENAMED = [
    dict(where='collector common.SCHEMA (plan collector_schema)', cycle2='splendorust_cycle2_collection_v1',
         cycle3='splendorust_cycle3_collection_v1', in_compared_fields=False),
    dict(where='collector common.TEACHER / WEIGHTS (spec.teacher_id, teacher record)', cycle2='larger_r0 / 1965afb0...',
         cycle3='cycle2_r0 / b1cfd8a0...', in_compared_fields=True, same_play='cycle 2 values bound'),
    dict(where='schedule.DOMAIN (spec.seed_decimal)', cycle2='splendorust_cycle2_collection_20261125_v1',
         cycle3='splendorust_cycle3_collection_20261206_v1', in_compared_fields=True, same_play='cycle 2 value bound'),
    dict(where='schedule purpose for non-engineering splits', cycle2='fresh_corrected_cycle2_source',
         cycle3='fresh_corrected_cycle3_source', in_compared_fields=False, note='engineering purpose unchanged'),
    dict(where='schedule.build() schema', cycle2='cycle2_schedule_v1', cycle3='cycle3_schedule_v1', in_compared_fields=False),
    dict(where='preparation capture profile purpose', cycle2='cycle2_corrected_r0_selfplay_capture',
         cycle3='cycle3_corrected_cycle2_r0_selfplay_capture', in_compared_fields=False,
         same_play='cycle 2 value used; it lies inside the capture_profile file (declared descriptor)'),
    dict(where='collector common.PREP / OUT', cycle2='cycle 2 roots', cycle3='cycle 3 roots', in_compared_fields=False,
         same_play='bound to the qualification folder'),
]


def saved_headers():
    out = {}
    for run, base in RUNS.items():
        out[run] = {}
        for game_id in GAMES:
            item = cc.artifact(f'{base}/games/{game_id}/game.json')
            out[run][game_id] = dict(item=item, document=cc.read_artifact(item))
    return out


def check_saved(headers):
    from tools.splendorust_cycle3_collection_20261206 import schedule
    specs = schedule.engineering()
    teachers = []
    for run in RUNS:
        for index, game_id in enumerate(GAMES):
            document = headers[run][game_id]['document']
            cc.require(document['spec'] == specs[index] and document['spec']['game_id'] == game_id,
                       'Cycle-3 schedule.engineering() in same-play mode equals the saved cycle-2 spec')
            profile = document['teacher']['capture_profile']
            cc.require(profile['bytes'] == CYCLE2_CAPTURE_PROFILE['bytes'] and profile['sha256'] == CYCLE2_CAPTURE_PROFILE['sha256'],
                       'Saved cycle-2 capture profile identity')
            teachers.append(dict(document['teacher'], capture_profile=None))
    cc.require(all(t == teachers[0] for t in teachers), 'One cycle-2 teacher in all saved headers (apart from capture_profile)')
    plies = {run: sum(len(headers[run][g]['document']['rows']) for g in GAMES) for run in RUNS}
    cc.require(set(plies.values()) == {EXPECTED_PLIES}, 'Both saved runs hold 212 plies')
    return specs, plies


def same_play_teacher_record(folder, saved_teacher, capture_native):
    from . import common, same_play_teacher
    cc.require(saved_teacher['model_id'] == cc.TEACHER == same_play_teacher.MODEL_ID and
               saved_teacher['weights_sha256'] == cc.WEIGHTS == same_play_teacher.WEIGHTS and
               saved_teacher['export_manifest'] == same_play_teacher.EXPORT_MANIFEST and
               saved_teacher['capture_native'] == capture_native, 'Saved cycle-2 teacher is the same-play binding')
    profile = common.capture_profile(folder, model_id=cc.TEACHER, weights=cc.WEIGHTS,
                                     source_checkpoint=saved_teacher['source_checkpoint'],
                                     purpose='cycle2_corrected_r0_selfplay_capture',
                                     artifacts=[CYCLE2_GLOBAL_PLAN, saved_teacher['export_manifest'],
                                                saved_teacher['source_checkpoint'], capture_native])
    cc.require(profile['bytes'] == CYCLE2_CAPTURE_PROFILE['bytes'] and profile['sha256'] == CYCLE2_CAPTURE_PROFILE['sha256'],
               "Rebuilt capture profile is byte-identical to cycle 2's")
    return dict(saved_teacher, capture_profile=profile)


def play(lane, spec, service, plan, release, out):
    from tools.splendorust_cycle3_collection_20261206 import collector, data, replay
    from tools.splendorust_cycle3_collection_20261206.service import identity
    started = time.perf_counter()
    try:
        before = data.initial_snapshot(spec)
        for ply in range(2000):
            token = replay.token(before, spec, ply, release,
                                 dict(identity=identity(), purpose='cycle3_same_play_qualification', lane=lane))
            row = collector.decision(service, token, before, spec, lane, plan['teacher'])
            cc.save(out['root'] / 'games' / spec['game_id'] / 'moves' / f'{ply:04d}.json', row)
            before = row['after']
            if before['state']['terminal']:
                break
        else:
            raise ValueError('Bounded game did not terminate')
        out['plies'][lane] = ply + 1
    except BaseException:
        out['errors'][lane] = traceback.format_exc()
    finally:
        out['seconds'][lane] = time.perf_counter() - started


def service_evidence(folder):
    teacher_identity = cc.read(folder / 'teacher_identity.json')
    runtime = cc.read(folder / 'actual_runtime_qualification.json')
    final = cc.read(folder / 'runtime_final.json')
    graph = cc.read(folder / 'graph' / 'graph_identity.json')
    return dict(teacher_model_id=teacher_identity['teacher']['model_id'], state_export=teacher_identity['state_export'],
                runtime_model_id=runtime['model_id'], runtime_weights=runtime['weights_sha256'],
                neural_cases=runtime['neural_cases'], encoder_refusals=runtime['expected_encoder_refusals'],
                final=final, graph_model_id=graph['model_id'], graph_weights=graph['accepted_weights_sha256'])


def compare_all(folder, headers, games):
    from . import compare
    results = dict(replay_vs_engineering=[], replay_vs_engineering_retry01=[], control_engineering_vs_retry01=[])
    for game_id in GAMES:
        replayed = cc.read_artifact(games[game_id])
        replayed_rows = [cc.read_artifact(item) for item in replayed['rows']]
        saved = {run: (headers[run][game_id]['document'],
                       [cc.read_artifact(item) for item in headers[run][game_id]['document']['rows']]) for run in RUNS}
        for run in RUNS:
            results['replay_vs_' + run].append(compare.game(replayed, saved[run][0], replayed_rows, saved[run][1]))
        results['control_engineering_vs_retry01'].append(
            compare.game(saved['engineering'][0], saved['engineering_retry01'][0], saved['engineering'][1], saved['engineering_retry01'][1]))
        del replayed_rows, saved
    return results


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='same_play_01')
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args(argv)
    from . import common
    sources = common.startup_sources()
    headers = saved_headers()
    specs, plies = check_saved(headers)
    if args.check_inputs:
        print(json.dumps(dict(status='inputs_valid', plies=plies, specs=specs, bound_state=binding.state()), indent=1))
        return None
    from . import compare
    from tools.splendorust_cycle3_collection_20261206 import collector
    from tools.splendorust_cycle3_collection_20261206.service import Service
    started_wall, started = time.time(), time.perf_counter()
    folder = common.run_folder(args.name)
    receipt = common.save_receipt(folder, sources)
    observed, chosen = common.placement()
    teacher = same_play_teacher_record(folder, headers['engineering'][GAMES[0]]['document']['teacher'], common.native())
    plan = common.plan(teacher, observed, chosen)
    release = common.release(hours=2.)
    cc.save(folder / 'run.json', dict(schema='cycle3_same_play_run_v1', check='design_7_3_same_play', qualification_only=True,
        command=[sys.executable, '-B', '-m', __spec__.name, *sys.argv[1:]], binding=BINDING, bound_state=binding.state(),
        runtime_sources=receipt, plan=plan, release=release, saved={run: {g: headers[run][g]['item'] for g in GAMES} for run in RUNS},
        specs=specs, fields=list(compare.FIELDS),
        declared_difference='capture_profile descriptor inside teacher', renamed_cycle3_strings=RENAMED, started_utc=started_wall))
    services, cleanups = [], []
    out = dict(root=folder, plies={}, errors={}, seconds={})
    try:
        for lane in range(4):
            services.append(Service(folder / 'epoch_0000' / f'lane_{lane}' / 'service', 'r0_capture',
                                    options=cc.service_options(plan, plan['cpus'][lane]),
                                    model_deadline_utc=release['model_unix_deadline'], total_deadline_utc=release['unix_deadline']))
        startup_seconds = time.perf_counter() - started
        threads = [threading.Thread(target=play, args=(lane, specs[lane], services[lane], plan, release, out), daemon=True)
                   for lane in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        play_seconds = time.perf_counter() - started - startup_seconds
        cc.require(not out['errors'], 'Every lane completed its game: ' + json.dumps(out['errors'])[:4000])
        while services:
            cleanups.append(services[0].close())
            services.pop(0)
    except BaseException:
        cc.save(folder / 'failure.json', dict(error=traceback.format_exc(), lanes=dict(plies=out['plies'], errors=out['errors'])))
        raise
    finally:
        for service in services:
            service.abort()
    games = {spec['game_id']: collector.game_record(folder, plan, spec) for spec in specs}
    evidence = {f'lane_{lane}': service_evidence(folder / 'epoch_0000' / f'lane_{lane}' / 'service') for lane in range(4)}
    comparisons = compare_all(folder, headers, games)
    passed = {name: all(g['status'] == 'passed' for g in results) for name, results in comparisons.items()}
    total = sum(out['plies'].values())
    summary = dict(schema='cycle3_same_play_summary_v1', qualification_only=True,
        status='passed' if passed['replay_vs_engineering'] and passed['replay_vs_engineering_retry01'] and total == EXPECTED_PLIES
        else 'mismatch', passed=passed, replayed_plies=total, plies_by_game={specs[l]['game_id']: out['plies'][l] for l in range(4)},
        games=games, comparisons=comparisons, service_evidence=evidence,
        timing=dict(wall_seconds=time.perf_counter() - started, service_startup_seconds=startup_seconds,
                    play_seconds=play_seconds, lane_seconds=out['seconds']),
        service_cleanups=cleanups, declared_difference='capture_profile descriptor inside teacher',
        renamed_cycle3_strings=RENAMED)
    item = cc.save(folder / 'summary.json', summary)
    brief = {name: [dict(game=g['game_id'], status=g['status'], plies=g['plies'], header=g['header'], ply_count=g['ply_count'],
                         mismatching_plies=len(g['mismatching_plies']), first_mismatch=g['first_mismatch'],
                         declared_header=g['declared_header']['differing_keys'], declared_rows=g['declared_rows_differing_keys'])
                    for g in results] for name, results in comparisons.items()}
    print(json.dumps(dict(status=summary['status'], passed=passed, replayed_plies=total, comparisons=brief,
                          evidence=evidence, timing=summary['timing'], summary_file=item), indent=1, default=str))
    return summary


if __name__ == '__main__':
    main()
