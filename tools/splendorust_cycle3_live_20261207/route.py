"""Cycle-3 live route constants (new module, 7 Dec 2026): block geometry, shakedown markers and check placement.

The copied R2 modules call this module where R2 hard-coded the 400-game block geometry (declared edits in bridge.py).
The SCIENTIFIC geometry is exactly R2's: 4 operational pairs (8 games), 9 blocks of 200 pairs (400 games), the R3
live seed domain and reservation (PREP3/reservation01/live_pair_schedule.json), cells under common.OUT. The SHAKEDOWN
geometry (user decision of 6 Dec 2026; replaces the 800-game EF8A check) runs the same route on its own seed domain,
in short blocks, with its own cells root; every pair, game spec, block, look and acceptance record it produces is
marked shakedown_only=True and counts_toward_cycle3_test=False, and the scientific route refuses any such record.

Check placement (A0): check-mode workers verify at start that their actual affinity is exactly the plan's audit CPUs
(R2's CPU 8), a performance core by Windows CPU-set information (A0 placement.py), disjoint from every play CPU.
"""
import hashlib

from . import common as c

SCIENTIFIC_DOMAIN = 'splendorust_cycle3_live_20261206_v1'          # R3 plan.LIVE_DOMAIN / reservation.LIVE_DOMAIN
SCIENTIFIC_SCHEDULE = 'outputs/splendorust_cycle3_preparation_20261206_01/reservation01/live_pair_schedule.json'
SHAKEDOWN_DOMAIN = 'splendorust_cycle3_live_shakedown_20261207_v1'  # never used by any reservation (stage.py checks)
SHAKEDOWN_SECONDS = 24 * 3600                                      # shakedown stage cap (expected a few hours)
SCIENTIFIC = dict(profile='scientific', domain=SCIENTIFIC_DOMAIN, operational_pairs=4, pairs_per_block=200, blocks=9)
SHAKEDOWN = dict(profile='shakedown', domain=SHAKEDOWN_DOMAIN, operational_pairs=4, pairs_per_block=8, blocks=2)
MARKER_KEYS = ('shakedown_only', 'counts_toward_cycle3_test')
SHAKEDOWN_MARKERS = dict(shakedown_only=True, counts_toward_cycle3_test=False)
# Modes whose worker runs on the plan's audit CPUs (contracts.live_contract): these are the check phases.
CHECK_MODES = ('qualification_audit', 'audit', 'replay', 'block', 'look', 'acceptance')
CHECK_CPUS = [8]
MODEL_CPUS = [0, 2, 4, 6]
CONTROLLER_CPUS = [12, 13, 14, 15, 16, 17, 18, 19]
LANE_CPUS = [12, 13, 14, 15]


def _complete(geometry):
    value = dict(geometry)
    value['games_per_block'] = 2 * value['pairs_per_block']
    value['operational_games'] = 2 * value['operational_pairs']
    value['pair_count'] = value['operational_pairs'] + value['pairs_per_block'] * value['blocks']
    value['cells'] = (c.OUT if value['profile'] == 'scientific' else c.SHAKEDOWN_OUT) / 'cells'
    return value


def of_domain(domain):
    c.require(domain in (SCIENTIFIC_DOMAIN, SHAKEDOWN_DOMAIN), 'Only the cycle-3 live or the shakedown seed domain')
    return _complete(SCIENTIFIC if domain == SCIENTIFIC_DOMAIN else SHAKEDOWN)


def science_pairs():
    """The R3 reservation's live pairs (the frozen reservation module, cross-checked against this route)."""
    from tools.splendorust_cycle3_20261206 import reservation
    c.require(reservation.LIVE_DOMAIN == SCIENTIFIC_DOMAIN and tuple(reservation.CANDIDATES) == c.MODEL_IDS[1:]
              and reservation.REFERENCE == c.MODEL_IDS[0] and reservation.LIVE_COUNTS == (('operational', 4), ('main', 1800)),
              'R3 live reservation is the cycle-3 science schedule')
    return reservation.live_pairs()


def shakedown_pairs():
    """Same seed formula as the R3 reservation, on the shakedown domain, with the shakedown marker on every pair."""
    g = SHAKEDOWN
    result = []
    for stage, count in (('operational', g['operational_pairs']), ('main', g['pairs_per_block'] * g['blocks'])):
        for index in range(count):
            seed = str(int.from_bytes(hashlib.sha256(f'{SHAKEDOWN_DOMAIN}|{stage}|{index}'.encode()).digest(), 'big'))
            result.append(dict(stage=stage, pair_index=index, candidate=c.MODEL_IDS[1:][index % 2], seed_decimal=seed,
                               game_ids=[f'{stage}_{index:04d}_s0', f'{stage}_{index:04d}_s1'],
                               candidate_seats=[0, 1], reference=c.MODEL_IDS[0],
                               block=index // g['pairs_per_block'] if stage == 'main' else None, shakedown_only=True))
    return result


def live_pairs(geometry):
    return science_pairs() if geometry['profile'] == 'scientific' else shakedown_pairs()


def _is_shakedown(value):
    c.require(type(value) is dict and value.get('shakedown_only', True) is True, 'A shakedown marker is exactly True')
    return 'shakedown_only' in value


def pairs_for(value):
    """The pair family of a pair or game spec: marked ones are shakedown, unmarked ones are the R3 science pairs."""
    return shakedown_pairs() if _is_shakedown(value) else science_pairs()


def spec_marker(pair):
    return dict(shakedown_only=True) if _is_shakedown(pair) else {}


def of_pairs(pairs):
    c.require(type(pairs) is list and pairs and len({_is_shakedown(p) for p in pairs}) == 1, 'One pair family')
    return _complete(SHAKEDOWN if _is_shakedown(pairs[0]) else SCIENTIFIC)


def shakedown_binding(schedule_item):
    """The exact `shakedown` key of a shakedown implementation plan (bound in its frozen stage)."""
    return dict(schema='cycle3_live_shakedown_v1', domain=SHAKEDOWN_DOMAIN, schedule=schedule_item,
                operational_pairs=SHAKEDOWN['operational_pairs'], pairs_per_block=SHAKEDOWN['pairs_per_block'],
                blocks=SHAKEDOWN['blocks'], cells_root=(c.SHAKEDOWN_OUT / 'cells').relative_to(c.ROOT).as_posix(),
                stage_seconds=SHAKEDOWN_SECONDS, **SHAKEDOWN_MARKERS,
                purpose='end-to-end shakedown of the cycle-3 live route (user decision of 6 Dec 2026); never science')


def of_plan(plan):
    """R2's scientific geometry for a plan without a shakedown key; otherwise the exactly bound shakedown geometry."""
    c.require(type(plan) is dict and type(plan.get('schedule')) is dict, 'Implementation plan with a bound schedule')
    if 'shakedown' not in plan:
        c.require(plan['schedule']['path'] == SCIENTIFIC_SCHEDULE, 'Science plays only the R3 live reservation')
        return _complete(SCIENTIFIC)
    c.require(plan['shakedown'] == shakedown_binding(plan['schedule']) and plan['schedule']['path'] != SCIENTIFIC_SCHEDULE,
              'Exact bound shakedown geometry, schedule and markers')
    return _complete(SHAKEDOWN)


def markers(plan):
    return dict(SHAKEDOWN_MARKERS) if of_plan(plan)['profile'] == 'shakedown' else {}


def status(plan, final):
    if of_plan(plan)['profile'] == 'scientific':
        return 'passed_final_live_science' if final else 'passed_live_look'
    return 'passed_shakedown_final' if final else 'passed_shakedown_look'


def shakedown_look(pairs, looks, geometry):
    """Descriptive stand-in for the sequential look in the shakedown: stops after its last block, decides nothing."""
    c.require(geometry['profile'] == 'shakedown' and 1 <= looks <= geometry['blocks']
              and len(pairs) == looks * geometry['pairs_per_block'], 'Complete shakedown blocks only')
    return dict(schema='cycle3_shakedown_look_v1', look=looks, pairs=len(pairs), stop=looks == geometry['blocks'],
                stop_reason='shakedown_schedule_complete' if looks == geometry['blocks'] else None,
                classification='shakedown_not_science', automatic_promotion=False, **SHAKEDOWN_MARKERS)


def require_check_placement(plan, mode, *, affinity=None, performance=None):
    """Check modes: actual affinity == the plan's audit CPUs == [8], a performance core, disjoint from play CPUs."""
    if mode not in CHECK_MODES:
        return None
    if affinity is None:
        import psutil
        affinity = psutil.Process().cpu_affinity()
    if performance is None:
        from tools.splendorust_checks_v2_20261205 import placement as a0
        performance = a0.performance_cpus()
    cpus = sorted(affinity)
    play = set(plan['cpus']) | set(plan['placement']['controller_cpus'])
    c.require(cpus == sorted(plan['placement']['audit_cpus']) == CHECK_CPUS and set(cpus) <= set(performance)
              and not set(cpus) & play, 'Check phase on the A0-verified performance core, never on a play CPU')
    return cpus


def cpu_map():
    return dict(
        model_services=dict(cpus=MODEL_CPUS, note='one per lane, performance cores; siblings 1/3/5/7 left idle (R2)'),
        lane_controllers=dict(cpus=LANE_CPUS, allowance=CONTROLLER_CPUS,
                              note='efficiency cores; lane closing (compaction with A0) runs here, as in R2'),
        driver_and_launcher=dict(cpus=CONTROLLER_CPUS, note='stage controller_cpus (R2)'),
        qualification=dict(cpus=CONTROLLER_CPUS, service_cpu=MODEL_CPUS[0], note='R2 contract'),
        check_phases=dict(cpus=CHECK_CPUS, modes=list(CHECK_MODES),
                          note='performance core 8 (sibling 9 idle); verified at each check-phase start with A0 '
                               'placement; never a play CPU; play and checks never overlap (block barrier)'),
        tests_and_tools=dict(cpus=[10, 11], note='below-normal priority; never during the live stage'))
