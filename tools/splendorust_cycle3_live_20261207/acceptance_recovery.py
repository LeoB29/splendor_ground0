"""Post-live checks the failed coordinator would have run (queue.execute after delegate('live')).

The recovery live driver is launched on its own, so these outer checks run here, once, after its
observer has closed. They mirror tools/splendorust_cycle2_downstream_20261129/queue.py lines
439-451 exactly and publish one receipt. No automatic promotion and no next cycle.
"""
from . import common as live
from . import execution, launcher
from tools.splendorust_cycle3_20261206 import common as c  # cycle 3: the frozen cycle-3 root (R3)


def verify(request_item):
    import re
    original = launcher.request(request_item)
    root = c.ROOT / original['root']
    c.require(original['operation'] == 'live' and root.parent == live.PREP and re.fullmatch(r'scientific_driver\d{2}', root.name),
              'A numbered recovery scientific live driver')
    exit_item = c.artifact(c.ROOT / original['root'] / 'observed_driver_exit.json')
    checked, result = launcher.validate_driver_exit(exit_item)
    c.require(checked == original and result['status'] == 'passed', 'Completed recovery live driver, not a pause')
    payload = result['payload']
    c.require(payload['qualification_only'] is False and payload['acceptance_execution'] is not None and
              payload['scientific_result'] is not None, 'Final scientific acceptance, not clone completion')
    c.require(payload['scientific_result']['status']=='passed_final_live_science' and
              'shakedown_only' not in payload['scientific_result'], 'Cycle 3: shakedown records never count as science')
    actual = execution.read_bound(payload['acceptance_execution'])
    outer = execution.validate_exit(actual)
    accepted_request = execution.read_bound(actual['request'])
    c.require(accepted_request['component'] == 'live' and accepted_request['mode'] == 'acceptance' and
              accepted_request['stage'] == original['stage'] and
              execution.read_bound(outer['payload']['result']) == payload['scientific_result'],
              'Exact actual final independent live acceptance')
    return dict(schema='cycle3_live_acceptance_v1', status='passed', driver_request=request_item, live=exit_item,
                stage=original['stage'], scientific_result=payload['scientific_result'], automatic_promotion=False,
                next_cycle_launched=False, retries=0)


def record(request_item):
    value = verify(request_item)
    name = value['driver_request']['path'].rsplit('/', 2)[-2]
    return live.save(live.PREP / f'live_acceptance_{name}.json', value)
