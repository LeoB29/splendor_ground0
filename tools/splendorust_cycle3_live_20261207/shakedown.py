"""Shakedown of the cycle-3 live route (new module, 7 Dec 2026; user decision of 6 Dec 2026, replaces the EF8A check).

The same route end to end on the real interpreter with the real admitted cycle3_r0/r1 (so it also proves candidate
loading on the real admitted-decision path): endpoint qualification and its audit, the operational cell (8 games with
the injected move and replay pause/resume), 2 short blocks of 16 games (8 swapped-seat pairs), lane closing with A0
(compact, verify, delete inside each lane process), audit, replay, block check, looks and final acceptance with the
complete byte-integrity closure. 40 games in all, on its own seed domain (route.SHAKEDOWN_DOMAIN) and its own cells
root (common.SHAKEDOWN_OUT). Every record is marked shakedown_only=True / counts_toward_cycle3_test=False; the
scientific route refuses such records (route, acceptance, launcher, acceptance_recovery).

Not exercised by the shakedown (declared in the design): the sequential arithmetic itself (a descriptive look stands
in; the rule is the unchanged qualified rule, run for real in cycle 2), a clean user pause/resume of the driver.

seed_check() compares the shakedown seeds with every target of the cycle-3 and cycle-2 reservation bindings and the
recomputed R3 collection/live targets. write_schedule() publishes the schedule and the check under PREP3/live.
accept() is the shakedown self-check (PREP3/live/<driver>/shakedown_check.json); it never counts toward the test.
"""
import re

from . import common as live, route
from tools.splendorust_cycle3_20261206 import common as c

SCHEDULE_FOLDER = 'shakedown_schedule01'
BINDINGS = ('outputs/splendorust_cycle3_preparation_20261206_01/reservation01/binding.json',
            'outputs/splendorust_cycle2_preparation_20261125_01/reservation01/binding.json')
KNOWN_DOMAINS = ('splendorust_cycle3_collection_20261206_v1', 'splendorust_cycle3_live_20261206_v1',
                 'splendorust_cycle2_live_20261125_v1')
CHECK_SCHEMA = 'cycle3_live_shakedown_self_check_v1'
DRIVER = re.compile(r'shakedown_driver\d{2}')


def schedule_path():
    return live.PREP / SCHEDULE_FOLDER / 'live_pair_schedule.json'


def schedule_document():
    return dict(schema='cycle2_live_pairs_v1', domain=route.SHAKEDOWN_DOMAIN, pairs=route.shakedown_pairs())


def seed_check(*, bindings=BINDINGS, reserved=None):
    """Shakedown seeds must be unique and absent from every reservation target (collection, engineering, live)."""
    from tools.splendorust_cycle3_20261206 import reservation
    pairs = route.shakedown_pairs()
    seeds = [int(p['seed_decimal']) for p in pairs]
    c.require(len(set(seeds)) == len(seeds) == route._complete(route.SHAKEDOWN)['pair_count'], 'Unique shakedown seeds')
    c.require(route.SHAKEDOWN_DOMAIN not in KNOWN_DOMAINS + (reservation.LIVE_DOMAIN, reservation.COLLECTION_DOMAIN),
              'A shakedown seed domain no reservation uses')
    if reserved is None:
        _, _, reserved = reservation.targets()
    rows = []
    for path in bindings:
        value = c.read(c.ROOT / path)
        targets = {int(x) for x in value['targets']}
        c.require(value['status'] == 'passed' and len(targets) == value['target_count'], 'Passed reservation binding')
        rows.append(dict(binding=c.artifact(c.ROOT / path), targets=len(targets), collisions=sorted(targets & set(seeds))))
    hits = sorted(set(reserved) & set(seeds))
    c.require(not hits and all(not r['collisions'] for r in rows), 'Shakedown seeds collide with a reserved seed')
    return dict(schema='cycle3_live_shakedown_seed_check_v1', status='passed', domain=route.SHAKEDOWN_DOMAIN,
                seeds=len(seeds), recomputed_cycle3_targets=len(reserved), recomputed_collisions=hits, bindings=rows,
                scope='cycle-3 and cycle-2 reservation bindings and the recomputed R3 targets; the full registered-file '
                      'scan is not repeated (the shakedown is never science; its schedule file is itself registered)',
                **route.SHAKEDOWN_MARKERS)


def write_schedule():
    check = seed_check()
    c.require(not schedule_path().exists(), 'The shakedown schedule is written once')
    item = c.publish(schedule_path(), schedule_document())
    check_item = c.publish(schedule_path().with_name('seed_check.json'), dict(check, schedule=item))
    return dict(schedule=item, seed_check=check_item)


def schedule_item():
    item = c.artifact(schedule_path())
    c.require(c.read(schedule_path()) == schedule_document(), 'Exact shakedown schedule document')
    check = c.read(schedule_path().with_name('seed_check.json'))
    c.require(check['status'] == 'passed' and check['schedule'] == item, 'Passed seed check of this exact schedule')
    return item


def coverage(state):
    """Phase coverage the shakedown must show (the modes of every current-run execution, in order)."""
    from . import execution
    modes = [execution.read_bound(execution.read_bound(item)['request'])['mode'] for item in state['executions']]
    g = route._complete(route.SHAKEDOWN)
    required = {'qualification': 1, 'qualification_audit': 1, 'block': 1 + g['blocks'], 'look': g['blocks'],
                'acceptance': 1}
    counts = {m: modes.count(m) for m in set(modes)}
    c.require(all(counts.get(m, 0) == n for m, n in required.items())
              and counts.get('play', 0) >= 1 + g['blocks'] and counts.get('audit', 0) >= 1 + g['blocks']
              and counts.get('replay', 0) >= 1 + g['blocks'], 'Every phase of the route ran: ' + repr(counts))
    return counts


def check_result(result):
    """Pure checks on the shakedown driver's final acceptance value."""
    c.require(type(result) is dict and result.get('status') == 'passed_shakedown_final'
              and all(result.get(k) == v for k, v in route.SHAKEDOWN_MARKERS.items())
              and result['sequential']['stop'] is True and result['sequential']['classification'] == 'shakedown_not_science'
              and result['automatic_promotion'] is False and 'raw_integrity' in result and 'content_finished' in result,
              'Completed shakedown final acceptance with its complete byte-integrity closure, marked shakedown-only')
    return result


def accept(exit_item):
    from . import execution, launcher
    original, result = launcher.validate_driver_exit(exit_item)
    root = c.ROOT / original['root']
    c.require(original['operation'] == 'live_shakedown' and root.parent == live.PREP and DRIVER.fullmatch(root.name),
              'A numbered shakedown driver')
    payload = result['payload']
    c.require(payload['status'] == 'passed' and payload['acceptance_execution'] is not None, 'Completed shakedown driver')
    actual = execution.read_bound(payload['acceptance_execution'])
    outer = execution.validate_exit(actual)
    request = execution.read_bound(actual['request'])
    c.require(request['mode'] == 'acceptance' and request['stage'] == original['stage']
              and execution.read_bound(outer['payload']['result']) == payload['scientific_result'],
              'Exact actual final shakedown acceptance')
    check_result(payload['scientific_result'])
    counts = coverage(payload['state'])
    stage = execution.read_bound(original['stage'])
    c.require(stage['purpose'] == 'shakedown', 'Shakedown stage')
    return c.publish(root / 'shakedown_check.json', dict(
        schema=CHECK_SCHEMA, status='passed', actual_driver_exit=exit_item, stage=original['stage'],
        driver_request=c.artifact(c.ROOT / original['root'] / 'driver_request.json'), phase_counts=counts,
        games=payload['scientific_result']['game_count'] + 8, acceptance_execution=payload['acceptance_execution'],
        rules=stage['cycle3_live']['rules'],
        independent_review_required='lane-closing compaction artifacts (shared_records manifests) and the A0 binding in '
                                    'every phase are checked by the reviewer, see the runbook', **route.SHAKEDOWN_MARKERS))
