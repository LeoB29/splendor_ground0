"""Check A, teacher identity (design 7.2). QUALIFICATION ONLY.

Re-runs all 282 replayed R2 cycle2_r0 decisions through the cycle-3 capture route: one cycle-3 collector
Service (backend r0_capture: service.serve -> adapters.initialize -> teacher.load_candidate on the exact
adopted cycle2_r0 export -> Teacher.choose), driven by collector.decision from each saved R2 move's
``before`` state. The observer is derived inside the route as collector.py:20-22 and R2 lane.py:41-43 derive
it (rules.observation_payload(decode_training_snapshot(before))); it must equal the saved R2 observer.
Each decision is compared with R2's recorded result by compare.identity (cycle 2's compare_capture_reference
components). Every decision is run and reported; any mismatch makes the run's status 'mismatch'.

    python -B -m tools.splendorust_cycle3_qualification_20261206.teacher_identity [--name NAME] [--check-inputs]

--check-inputs reads and validates the R2 inputs only (no service, no model, nothing written).
"""
import argparse
import base64
import gzip
import hashlib
import json
import statistics
import sys
import time
import traceback

from tools.splendorust_cycle3_collection_20261206 import common as cc
from . import binding

if __name__ in ('__main__', '__mp_main__'):
    BINDING = binding.bind_output_root(__spec__.name, __name__)

R2_COMPONENT = ('outputs/splendorust_cycle2_preparation_20261125_01/live_recovery_20261201/scientific_driver02/work/phases/'
                'main_{:02d}_replay/worker/component_result.json')
EXPECTED = 282
WEIGHTS = 'b1cfd8a0b8aa839dd365524d93878b467145d00b4c87adaeae79d1362ff1a323'


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def r2_index():
    """The replayed cycle2_r0 moves named by R2's five main-block replay component results."""
    components, entries = [], []
    for block in range(5):
        item = cc.artifact(R2_COMPONENT.format(block))
        component = cc.read_artifact(item)
        cc.require(component['status'] == 'passed_whole_game_replays', 'Passed R2 replay component')
        components.append(item)
        for move in component['selection']['moves']:
            if move['model_id'] == 'cycle2_r0':
                entries.append(dict(block=block, entry=move))
    cc.require(len(entries) == EXPECTED and len({x['entry']['original']['path'] for x in entries}) == EXPECTED,
               'All 282 distinct replayed R2 cycle2_r0 decisions')
    return components, entries


def r2_decision(block, entry):
    """Authenticated saved move, its transport source and the decoded R2 result; inputs validated."""
    from tools import future_training_rules_20261021 as guard
    from tools.external_strength_screen_20261018 import rules
    from . import common
    move = cc.read_artifact(entry['original'])
    cc.require(move['schema'] == 'cycle2_live_move_v1' and move['model_id'] == 'cycle2_r0' and move['failure'] is None and
               move['source'] == entry['source'] and move['spec'] == entry['spec'] and move['ply'] == entry['ply'],
               'Saved R2 move equals its replay selection entry')
    source = json.loads(gzip.decompress(common.read_exact(entry['source'])))
    cc.require(source['status'] == 'ok' and source['accepted'] is True, 'Accepted R2 transport response')
    packed_info = source['result']
    packed = base64.b64decode(packed_info['data_b64'], validate=True)
    cc.require(len(packed) == packed_info['compressed_bytes'] and _sha(packed) == packed_info['compressed_sha256'],
               'Exact R2 compressed result')
    raw = gzip.decompress(packed)
    cc.require(len(raw) == packed_info['raw_bytes'] and _sha(raw) == packed_info['raw_sha256'], 'Exact R2 raw result')
    result = json.loads(raw)
    state = guard.decode_training_snapshot(move['before'])
    observer = rules.observation_payload(state)
    cc.require(observer == move['observer'] and cc.digest(observer) == result['observer_sha256'] and
               state.current_player == move['actor'] == move['spec']['candidate_seat'] and
               source['admission']['before_sha256'] == cc.digest(move['before']), 'Derived observer equals R2 observer')
    cc.require(result['model_id'] == 'cycle2_r0' and result['weights_sha256'] == WEIGHTS and result['action'] == move['action']
               and not result['diagnostics']['forced_pass'] and
               len(result['research']['phases']) == len(result['diagnostics']['phases']) >= 1 and
               result['research']['phases'][0]['phase_kind'] == 'Main', 'R2 cycle2_r0 result with Main research phase 0')
    return dict(block=block, game=move['spec']['game_id'], ply=move['ply'], move_item=entry['original'],
                source_item=entry['source'], before=move['before'], result=result, r2_elapsed=source['elapsed_seconds'],
                phases=[p['phase_kind'] for p in result['research']['phases']])


def check_inputs():
    components, entries = r2_index()
    kinds = {}
    for item in entries:
        decision = r2_decision(item['block'], item['entry'])
        kinds[tuple(decision['phases'])] = kinds.get(tuple(decision['phases']), 0) + 1
    print(json.dumps(dict(status='inputs_valid', decisions=len(entries), components=components,
                          phase_kinds={'+'.join(k): v for k, v in kinds.items()}), indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='teacher_identity_01')
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args(argv)
    from . import common
    sources = common.startup_sources()
    if args.check_inputs:
        return check_inputs()
    from . import compare
    from tools.splendorust_cycle3_collection_20261206 import collector, replay
    from tools.splendorust_cycle3_collection_20261206.service import Service, identity
    started_wall, started = time.time(), time.perf_counter()
    folder = common.run_folder(args.name)
    receipt = common.save_receipt(folder, sources)
    observed, chosen = common.placement()
    components, entries = r2_index()
    teacher = common.cycle3_teacher(folder, common.native())
    plan = common.plan(teacher, observed, chosen)
    release = common.release(hours=2.)
    cc.save(folder / 'run.json', dict(schema='cycle3_teacher_identity_run_v1', check='design_7_2_teacher_identity',
        qualification_only=True, command=[sys.executable, '-B', '-m', __spec__.name, *sys.argv[1:]], binding=BINDING,
        bound_state=binding.state(), runtime_sources=receipt, plan=plan, release=release, r2_components=components,
        decisions=[dict(block=x['block'], original=x['entry']['original'], source=x['entry']['source']) for x in entries],
        comparison='compare.identity == cycle 2 compare_capture_reference components; R2 sampling records and profile_id excluded',
        started_utc=started_wall))
    service, records, cleanup = None, [], None
    try:
        service = Service(folder / 'service', 'r0_capture', options=cc.service_options(plan, plan['cpus'][0]),
                          model_deadline_utc=release['model_unix_deadline'], total_deadline_utc=release['unix_deadline'])
        startup_seconds = time.perf_counter() - started
        for index, item in enumerate(entries):
            decision = r2_decision(item['block'], item['entry'])
            spec = dict(game_id=f'identity_{index:03d}', game_index=index, split='engineering',
                        purpose='teacher_identity_qualification_only')
            token = replay.token(decision['before'], spec, decision['ply'], release,
                                 dict(identity=identity(), purpose='cycle3_teacher_identity_check'))
            begin = time.perf_counter()
            row = collector.decision(service, token, decision['before'], spec, 0, plan['teacher'])
            seconds = time.perf_counter() - begin
            move = cc.save(folder / 'moves' / f'{index:03d}.json', row)
            verdict = compare.identity(row, decision['result'])
            record = dict(index=index, block=decision['block'], r2_game=decision['game'], ply=decision['ply'],
                          phases=decision['phases'], action_type=row['action']['action_type'],
                          r2_move=decision['move_item'], r2_source=decision['source_item'], capture_move=move,
                          seconds=seconds, r2_elapsed_seconds=decision['r2_elapsed'], **verdict)
            cc.save(folder / 'comparisons' / f'{index:03d}.json', record)
            records.append(record)
            if verdict['status'] != 'passed' or index % 20 == 0 or index == len(entries) - 1:
                print(f'{index + 1}/{len(entries)} {decision["game"]} ply {decision["ply"]} {verdict["status"]} '
                      f'{seconds:.2f}s mismatches={sorted(verdict["mismatches"])}', flush=True)
            del row, decision
        cleanup = service.close()
        service = None
    except BaseException:
        cc.save(folder / 'failure.json', dict(error=traceback.format_exc(), completed=len(records),
                                              mismatches=[r['index'] for r in records if r['status'] != 'passed']))
        raise
    finally:
        if service is not None:
            service.abort()
    mismatches = [dict(index=r['index'], r2_game=r['r2_game'], ply=r['ply'], fields=sorted(r['mismatches']),
                       details=r['mismatches']) for r in records if r['status'] != 'passed']
    components_passed = {}
    for record in records:
        for name, ok in record['checks'].items():
            components_passed.setdefault(name, [0, 0])
            components_passed[name][0 if ok else 1] += 1
    seconds = [r['seconds'] for r in records]
    summary = dict(schema='cycle3_teacher_identity_summary_v1', qualification_only=True,
        status='passed' if len(records) == EXPECTED and not mismatches else 'mismatch',
        decisions=len(records), passed=sum(r['status'] == 'passed' for r in records), mismatch_count=len(mismatches),
        mismatches=mismatches, eligible=sum(r['eligible'] for r in records),
        multi_phase=sum(len(r['phases']) > 1 for r in records),
        component_pass_fail=components_passed,
        official_compare_capture_reference_passed=sum(r['compare_capture_reference'] == 'passed' for r in records),
        profile_ids=sorted({cc.canonical(r['profile_ids']) for r in records}),
        timing=dict(wall_seconds=time.perf_counter() - started, service_startup_seconds=startup_seconds,
                    decision_seconds_total=sum(seconds), decision_seconds_median=statistics.median(seconds),
                    decision_seconds_max=max(seconds), r2_elapsed_seconds_total=sum(r['r2_elapsed_seconds'] for r in records)),
        service_cleanup=cleanup, comparisons=[f'comparisons/{i:03d}.json' for i in range(len(records))],
        coverage_gaps='no forced pass among the 282; none past turn 124 (covered by the collector qualification cases)')
    item = cc.save(folder / 'summary.json', summary)
    print(json.dumps(dict(summary={k: v for k, v in summary.items() if k not in ('comparisons', 'service_cleanup')},
                          summary_file=item), indent=1, default=str))
    return summary


if __name__ == '__main__':
    main()
