"""Excluded actual native-ownership fixtures; no models, games or fits."""
from pathlib import Path
import time
from . import common as c, execution


def source_closure():
    from tools.splendorust_search512_20261101.preparation import python_dependencies
    seeds = [Path(execution.__file__), Path(c.__file__), Path(__file__)]
    return [c.artifact(p) for p in python_dependencies(seeds)]


def original_clock():
    path = c.OUT/'cycle_clock.json'
    if not path.exists():
        plan = c.read(c.PLAN)
        mono, wall = time.monotonic(), time.time()
        c.publish(path, dict(schema='cycle2_original_clock_v1', plan=c.artifact(c.PLAN),
                             unix_origin=wall, monotonic_origin=mono,
                             unix_deadline=wall+plan['limits']['total_seconds'],
                             monotonic_deadline=mono+plan['limits']['total_seconds'],
                             model_unix_deadline=wall+plan['limits']['model_seconds'],
                             model_monotonic_deadline=mono+plan['limits']['model_seconds'],
                             purpose='Original bounded cycle clock from first excluded engineering launch'))
    clock = c.read(path)
    return {**{k:clock[k] for k in ('unix_origin','monotonic_origin','unix_deadline','monotonic_deadline',
                                   'model_unix_deadline','model_monotonic_deadline')}, 'clock':c.artifact(path)}


def run():
    root = c.PREP/'execution01'
    c.require(not root.exists(), 'Fresh preserved qualification attempt')
    modes = [dict(component='fixture', mode=m, model=False, seconds=120., cpus=[2])
             for m in execution.FIXTURES]
    stage = dict(schema='cycle2_stage_freeze_v1', purpose='qualification',
                 plan=c.artifact(c.PLAN), sources=source_closure(), allowed_modes=modes,
                 models=0, games=0, expected_exit_codes=[0,1,7])
    stage_item = c.publish(root/'freeze.json', stage)
    release = original_clock()
    results = []
    for mode, expected in zip(modes, (0,1,7), strict=True):
        result = execution.run_stage(root/mode['mode'], plan_item=c.artifact(c.PLAN),
                                     stage_item=stage_item, release=release, inputs={}, **mode)
        observed = execution.read_bound(result['execution'])
        c.require(observed['actual_exit_code'] == expected, 'Actual expected fixture exit')
        c.require(observed['all_owned_absent'] and observed['cleanup_errors'] == [], 'Every fixture cleaned exactly')
        c.require((result['status']=='passed') == (expected==0), 'Failure-shaped and success-shaped nonzero exits reject')
        results.append(result)
    return c.publish(root/'qualification.json', dict(status='passed', stage=stage_item, cases=results,
                                                    models=0, new_games=0, expected_failures_preserved=True,
                                                    actual_exit_codes=[0,1,7], all_owned_absent=True))


if __name__ == '__main__':
    print(c.canonical(run()))
