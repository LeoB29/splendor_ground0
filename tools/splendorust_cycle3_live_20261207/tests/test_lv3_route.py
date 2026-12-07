"""CPU map, R2 geometry for science, shakedown seed domain and the shakedown markers."""
import json

import pytest

SCHEDULE = 'outputs/splendorust_cycle3_preparation_20261206_01/reservation01/live_pair_schedule.json'
SHAKEDOWN_SCHEDULE = 'outputs/splendorust_cycle3_preparation_20261206_01/live/shakedown_schedule01/live_pair_schedule.json'
P_CORES = list(range(12))       # this host: 6 hyper-threaded performance cores (0-11), 8 efficiency cores (12-19)


def _plan(schedule_path=SCHEDULE, shakedown=None):
    value = dict(schedule=dict(path=schedule_path, bytes=1, sha256='0' * 64), cpus=[0, 2, 4, 6],
                 placement=dict(controller_cpus=list(range(12, 20)), audit_cpus=[8]))
    if shakedown is not None:
        value['shakedown'] = shakedown
    return value


def _shakedown_plan(route):
    plan = _plan(SHAKEDOWN_SCHEDULE)
    plan['shakedown'] = route.shakedown_binding(plan['schedule'])
    return plan


# ---------------------------------------------------------------- CPU map

def test_cpu_map_matches_r2_topology_and_puts_checks_on_a_free_p_core(lv3):
    route, stage = lv3.route, lv3.stage
    value = stage.check_cpus(performance=P_CORES)
    assert value['check_phases']['cpus'] == [8] and value['model_services']['cpus'] == [0, 2, 4, 6]
    assert value['lane_controllers']['cpus'] == [12, 13, 14, 15]
    assert set(route.CHECK_MODES) == {'qualification_audit', 'audit', 'replay', 'block', 'look', 'acceptance'}
    assert value['tests_and_tools']['cpus'] == [10, 11]


@pytest.mark.parametrize('performance', [list(range(8)), list(range(20)), [0, 2, 4, 6, 9]])
def test_cpu_map_refused_when_check_cpu_is_not_a_free_p_core(lv3, performance):
    with pytest.raises(ValueError, match='CPU map'):
        lv3.stage.check_cpus(performance=performance)


def test_this_host_cpu_map(lv3):
    # Read-only Windows CPU-set query (A0 placement); no affinity or priority change.
    assert lv3.stage.check_cpus()['performance_cpus'][:9] == list(range(9))


def test_check_placement_at_phase_start(lv3):
    route = lv3.route
    plan = _plan()
    assert route.require_check_placement(plan, 'audit', affinity=[8], performance=P_CORES) == [8]
    assert route.require_check_placement(plan, 'play', affinity=[12, 13], performance=P_CORES) is None
    for mode in route.CHECK_MODES:
        with pytest.raises(ValueError, match='performance core'):
            route.require_check_placement(plan, mode, affinity=[12], performance=P_CORES)
    with pytest.raises(ValueError, match='performance core'):
        route.require_check_placement(plan, 'block', affinity=[8], performance=[0, 1, 2])
    with pytest.raises(ValueError, match='performance core'):
        route.require_check_placement(dict(plan, cpus=[0, 2, 4, 8]), 'look', affinity=[8], performance=P_CORES)
    with pytest.raises(ValueError, match='performance core'):
        route.require_check_placement(dict(plan, placement=dict(plan['placement'], audit_cpus=[9])), 'replay',
                                      affinity=[9], performance=P_CORES)


def test_r2_modes_equal_the_r2_freeze(lv3, root):
    stage = lv3.stage
    freeze = json.loads((root.ROOT / stage.R2_FREEZE['path']).read_bytes())
    assert root.artifact(root.ROOT / stage.R2_FREEZE['path']) == stage.R2_FREEZE
    assert freeze['allowed_modes'] == stage.R2_MODES
    assert freeze['controller_cpus'] == lv3.route.CONTROLLER_CPUS and freeze['cacheable_modes'] == ['audit', 'block']
    assert freeze['stage_seconds'] == stage.LIVE_SECONDS and freeze['driver_operations'] == ['live']


# ---------------------------------------------------------------- geometry and schedules

def test_science_geometry_is_r2(lv3):
    g = lv3.route.of_plan(_plan())
    assert (g['games_per_block'], g['blocks'], g['operational_games'], g['pair_count']) == (400, 9, 8, 1804)
    assert g['cells'] == lv3.common.OUT / 'cells' and g['domain'] == 'splendorust_cycle3_live_20261206_v1'
    assert lv3.route.markers(_plan()) == {}


def test_science_plays_only_the_r3_reservation(lv3, root):
    schedule = lv3.schedule
    item = root.artifact(root.ROOT / SCHEDULE)
    pairs = schedule.load(item)
    assert pairs == lv3.route.science_pairs() and len(pairs) == 1804
    games = schedule.block(item, 8)
    assert len(games) == 400 and not any('shakedown_only' in g for g in games)
    assert all(schedule.validate_spec(g) == g for g in games[:4])
    assert len(schedule.operational(item)) == 8
    with pytest.raises(ValueError):
        schedule.block(item, 9)


def test_sequential_rebinding_equals_r3_plan(lv3, root):
    plan = json.loads((root.ROOT / 'outputs/splendorust_cycle3_preparation_20261206_01/cycle/plan.json').read_bytes())
    assert lv3.sequential.specification() == plan['live']['sequential']
    assert plan['live']['seed_domain'] == lv3.route.SCIENTIFIC_DOMAIN


def test_shakedown_geometry(lv3):
    route = lv3.route
    g = route.of_plan(_shakedown_plan(route))
    assert (g['games_per_block'], g['blocks'], g['operational_games'], g['pair_count']) == (16, 2, 8, 20)
    assert g['cells'] == lv3.common.SHAKEDOWN_OUT / 'cells' and g['domain'] == route.SHAKEDOWN_DOMAIN
    assert route.markers(_shakedown_plan(route)) == route.SHAKEDOWN_MARKERS
    assert route.SHAKEDOWN_SECONDS == 24 * 3600


@pytest.mark.parametrize('case', ['science_path', 'other_domain', 'wrong_blocks', 'marker_false'])
def test_shakedown_binding_must_be_exact(lv3, case):
    route = lv3.route
    plan = _shakedown_plan(route)
    if case == 'science_path':
        plan['schedule'] = dict(plan['schedule'], path=SCHEDULE)
        plan['shakedown'] = route.shakedown_binding(plan['schedule'])
    elif case == 'other_domain':
        plan['shakedown'] = dict(plan['shakedown'], domain=route.SCIENTIFIC_DOMAIN)
    elif case == 'wrong_blocks':
        plan['shakedown'] = dict(plan['shakedown'], blocks=9)
    else:
        plan['shakedown'] = dict(plan['shakedown'], counts_toward_cycle3_test=True)
    with pytest.raises(ValueError):
        route.of_plan(plan)


def test_science_plan_refuses_any_other_schedule(lv3):
    with pytest.raises(ValueError, match='Science plays only the R3 live reservation'):
        lv3.route.of_plan(_plan(SHAKEDOWN_SCHEDULE))


def test_shakedown_pairs_are_marked_and_specs_stay_in_their_family(lv3):
    route, schedule = lv3.route, lv3.schedule
    pairs = route.shakedown_pairs()
    assert len(pairs) == 20 and all(p['shakedown_only'] is True for p in pairs)
    assert [p['candidate'] for p in pairs if p['stage'] == 'main'] == ['cycle3_r0', 'cycle3_r1'] * 8
    spec = schedule.expand(pairs[5])[1]
    assert spec['shakedown_only'] is True and schedule.validate_spec(spec) == spec
    with pytest.raises(ValueError):
        schedule.validate_spec({k: v for k, v in spec.items() if k != 'shakedown_only'})
    with pytest.raises(ValueError):
        schedule.validate_spec(dict(spec, shakedown_only=False))
    science = schedule.expand(route.science_pairs()[5])[1]
    with pytest.raises(ValueError):
        schedule.validate_spec(dict(science, shakedown_only=True))


def test_shakedown_schedule_document_loads(lv3, tmp_path, monkeypatch):
    shakedown, schedule = lv3.shakedown, lv3.schedule
    document = shakedown.schedule_document()
    path = tmp_path / 'live_pair_schedule.json'
    path.write_text(json.dumps(document), encoding='utf-8')
    monkeypatch.setattr(lv3.common, 'read_bound', lambda item, boundary=lambda: None: json.loads(path.read_bytes()))
    pairs = schedule.load(dict(path='x', bytes=1, sha256='0' * 64))
    assert pairs == route_pairs(lv3) and len(schedule.block(dict(path='x', bytes=1, sha256='0' * 64), 1)) == 16


def route_pairs(lv3):
    return lv3.route.shakedown_pairs()


# ---------------------------------------------------------------- seed-domain non-collision

def test_shakedown_seeds_do_not_collide(lv3):
    value = lv3.shakedown.seed_check()
    assert value['status'] == 'passed' and value['seeds'] == 20 and value['recomputed_collisions'] == []
    assert all(row['collisions'] == [] and row['targets'] > 0 for row in value['bindings'])
    assert value['shakedown_only'] is True and value['counts_toward_cycle3_test'] is False


def test_seed_collision_is_refused(lv3):
    seed = int(lv3.route.shakedown_pairs()[3]['seed_decimal'])
    with pytest.raises(ValueError, match='collide'):
        lv3.shakedown.seed_check(reserved={seed})


def test_shakedown_domain_is_distinct(lv3):
    from tools.splendorust_cycle3_20261206 import reservation
    route = lv3.route
    domains = {route.SHAKEDOWN_DOMAIN, route.SCIENTIFIC_DOMAIN, reservation.LIVE_DOMAIN, reservation.COLLECTION_DOMAIN}
    assert len(domains) == 3 and route.SCIENTIFIC_DOMAIN == reservation.LIVE_DOMAIN
    science = {p['seed_decimal'] for p in route.science_pairs()}
    assert not science & {p['seed_decimal'] for p in route.shakedown_pairs()}


# ---------------------------------------------------------------- corrected rules

def test_initial_states_are_corrected_rules(lv3):
    from tools import future_training_rules_20261021 as guard
    from tools.external_strength_screen_20261018 import rules
    guard.verify_runtime_sources()
    for spec in (lv3.schedule.expand(lv3.route.shakedown_pairs()[0])[0],
                 lv3.schedule.expand(lv3.route.science_pairs()[4])[1]):
        snapshot = lv3.schedule.initial(spec)
        assert snapshot['ruleset_id'] == guard.RULESET_ID and snapshot['catalogue_sha256'] == guard.CATALOGUE_SHA256
        guard.decode_training_snapshot(snapshot)
        with pytest.raises(Exception):
            guard.decode_training_snapshot(dict(snapshot, ruleset_id='historical'))
        with pytest.raises(Exception):
            guard.decode_training_snapshot(dict(snapshot, catalogue_sha256='0' * 64))
        assert rules.serialize_snapshot(rules.deserialize_snapshot(snapshot)) == snapshot
    with pytest.raises(ValueError):
        lv3.schedule.initial(dict(lv3.schedule.expand(lv3.route.science_pairs()[4])[1], seed_decimal='1'))


def test_every_worker_entry_verifies_runtime_sources(lv3):
    import inspect
    for module, name in (('execution', 'worker'), ('launcher', 'driver'), ('cli', 'main'), ('bridge', 'main')):
        source = inspect.getsource(getattr(getattr(lv3, module), name))
        assert 'verify_runtime_sources()' in source, (module, name)
    assert 'verify_runtime_sources()' in inspect.getsource(lv3.lane)
    assert 'verify_runtime_sources()' in inspect.getsource(lv3.service)
