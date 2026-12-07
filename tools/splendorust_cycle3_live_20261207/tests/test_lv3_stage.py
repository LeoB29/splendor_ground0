"""Publishable outputs, hash-pinned launch, latest start, and shakedown records that can never count."""
import json
from types import SimpleNamespace

import pytest

PREP = 'outputs/splendorust_cycle3_preparation_20261206_01/'
SHAKEDOWN_SCHEDULE = PREP + 'live/shakedown_schedule01/live_pair_schedule.json'
R2_PREFIX = 'outputs/splendorust_cycle2_preparation_20261125_01/live_recovery_20261201/'


# ---------------------------------------------------------------- publishable outputs

@pytest.mark.parametrize('attempt', [1, 2, 99])
def test_every_output_path_is_admitted_by_both_writers(lv3, attempt):
    paths = lv3.stage.check_outputs(lv3.stage.output_paths(attempt))
    assert len(paths) == len(set(paths)) > 40
    assert all(p.startswith(PREP + 'live/') for p in paths)


def test_every_output_path_actually_publishes(lv3, root, tmp_path, monkeypatch):
    """The frozen R3 publish itself, re-rooted into a temporary mirror of the repository."""
    real = root.ROOT
    monkeypatch.setattr(root, 'ROOT', tmp_path)
    monkeypatch.setattr(root, 'PREP', tmp_path / PREP.rstrip('/'))
    monkeypatch.setattr(root, 'OUT', tmp_path / PREP / 'cycle')
    for path in lv3.stage.output_paths():
        relative = path.relative_to(real).as_posix()
        item = root.publish(tmp_path / relative, dict(ok=True))
        assert item['path'] == relative and lv3.common.allowed_output(path)


@pytest.mark.parametrize('relative', [
    'outputs/splendorust_cycle3_preparation_20261206_01/cycle/live.json',       # the R3 cycle root
    'outputs/splendorust_cycle3_collection_20261206_01/live.json',               # the running collection
    R2_PREFIX + 'scientific_driver03/driver_request.json',                       # R2's tree
    'tools/splendorust_cycle3_live_20261207/x.json',
    'outputs/splendorust_cycle3_preparation_20261206_01/live/CON/x.json',
    'outputs/splendorust_cycle3_preparation_20261206_01/live/x./y.json'])
def test_outside_or_alias_output_refused(lv3, root, relative):
    with pytest.raises(ValueError):
        lv3.stage.check_outputs([root.ROOT / relative])


def test_output_prefix_is_not_longer_than_r2(lv3, root):
    prefix = lv3.common.PREP.relative_to(root.ROOT).as_posix() + '/'
    assert prefix == PREP + 'live/' and len(prefix) <= len(R2_PREFIX)


def test_lv3_destination_refuses_outside(lv3, root):
    with pytest.raises(ValueError, match='New cycle2 live output only'):
        lv3.common.destination(root.ROOT / PREP / 'cycle/x.json')


# ---------------------------------------------------------------- hash-pinned launch

@pytest.fixture
def no_launch(lv3, monkeypatch):
    calls = []
    monkeypatch.setattr(lv3.launcher, 'launch', lambda item: calls.append(item) or 'LAUNCHED')
    monkeypatch.setattr(lv3.launcher, 'request', lambda item: calls.append(('request', item)) or {})
    return calls


def test_launch_refuses_wrong_sha_before_anything(lv3, root, no_launch):
    item = root.artifact(root.ROOT / PREP / 'cycle/plan.json')
    for bad in ('0' * 64, item['sha256'].upper(), None, item['sha256'][:-1]):
        with pytest.raises(ValueError, match='pinned sha256'):
            lv3.stage.launch(item, bad)
    missing = dict(path=PREP + 'live/scientific_driver01/driver_request.json', bytes=1, sha256='f' * 64)
    with pytest.raises(ValueError, match='pinned sha256'):
        lv3.stage.launch(missing, '0' * 64)
    assert no_launch == []


def test_launch_refuses_changed_request_bytes(lv3, root, no_launch):
    item = root.artifact(root.ROOT / PREP / 'cycle/plan.json')
    changed = dict(item, sha256='e' * 64)
    with pytest.raises(ValueError):
        lv3.stage.launch(changed, changed['sha256'])
    assert no_launch == []


def test_cli_launch_refuses_wrong_sha(lv3, no_launch, capsys):
    with pytest.raises(ValueError, match='pinned sha256'):
        lv3.cli.main(['launch', '--request', PREP + 'cycle/plan.json', '--sha256', '0' * 64])
    assert no_launch == []


def test_cli_verifies_runtime_sources_first(lv3, monkeypatch, capsys):
    from tools import future_training_rules_20261021 as guard
    seen = []
    original = guard.verify_runtime_sources
    monkeypatch.setattr(guard, 'verify_runtime_sources', lambda: seen.append(1) or original())
    assert lv3.cli.main(['verify']) == 0
    assert seen == [1] and json.loads(capsys.readouterr().out)['status'] == 'passed'


def test_launcher_main_pins_the_request_hash(lv3):
    import inspect
    source = inspect.getsource(lv3.launcher)
    assert "c.require(item['sha256']==args.sha256,'Exact driver request hash')" in source
    assert "'--sha256',item['sha256']" in source


# ---------------------------------------------------------------- the cycle clock

def test_latest_start_is_model_ceiling_minus_168h(lv3, root):
    clock = json.loads((root.ROOT / PREP / 'cycle/cycle_clock.json').read_bytes())
    latest = lv3.stage.latest_start(clock)
    assert latest == clock['model_unix_deadline'] - 168 * 3600
    import datetime
    assert datetime.datetime.fromtimestamp(latest, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M') == '2026-12-18T11:26'
    assert lv3.stage.check_start(clock, now=latest) == 0
    with pytest.raises(ValueError, match='latest start'):
        lv3.stage.check_start(clock, now=latest + 1)


# ---------------------------------------------------------------- contracts

def _contract(lv3, kind):
    k = lv3.stage.KINDS[kind]
    return dict(schema='cycle2_stage_freeze_v1', purpose=kind, allowed_modes=[dict(x) for x in lv3.stage.R2_MODES],
                controller_cpus=lv3.route.CONTROLLER_CPUS, driver_operations=[k['operation']], stage_seconds=k['seconds'],
                cacheable_modes=['audit', 'block'], automatic_retries=0, observed_exit_required=True,
                original_clocks_required=True)


@pytest.mark.parametrize('kind', ['scientific', 'shakedown'])
def test_contract_check(lv3, kind):
    contract = _contract(lv3, kind)
    assert lv3.stage.check_contract(contract, kind) == contract
    other = 'shakedown' if kind == 'scientific' else 'scientific'
    with pytest.raises(ValueError):
        lv3.stage.check_contract(contract, other)
    for change in (dict(stage_seconds=1), dict(automatic_retries=1), dict(cacheable_modes=['audit']),
                   dict(controller_cpus=[8, 9]), dict(driver_operations=['live', 'live_shakedown'])):
        with pytest.raises(ValueError):
            lv3.stage.check_contract(dict(contract, **change), kind)
    moved = _contract(lv3, kind)
    moved['allowed_modes'][3]['cpus'] = [12]
    with pytest.raises(ValueError):
        lv3.stage.check_contract(moved, kind)


# ---------------------------------------------------------------- shakedown records never count

def _science_plan():
    return dict(schedule=dict(path=PREP + 'reservation01/live_pair_schedule.json', bytes=1, sha256='0' * 64))


def _shakedown_plan(route):
    plan = dict(schedule=dict(path=SHAKEDOWN_SCHEDULE, bytes=1, sha256='0' * 64))
    plan['shakedown'] = route.shakedown_binding(plan['schedule'])
    return plan


def _phases(lv3, geometry, marker, monkeypatch):
    blocks = []
    for index in range(geometry['blocks']):
        pairs = [dict(pair_index=i, candidate=('cycle3_r0', 'cycle3_r1')[i % 2], score=1.0)
                 for i in range(index * geometry['pairs_per_block'], (index + 1) * geometry['pairs_per_block'])]
        blocks.append(dict(stage='main', block=index, games=[0] * geometry['games_per_block'], pairs=pairs, **marker))
    values = {'operational': dict(stage='operational', games=[0] * 8)}
    values.update({f'b{i}': b for i, b in enumerate(blocks)})
    monkeypatch.setattr(lv3.owner, 'verified_phase', lambda item, mode, plan: (values[item], dict(result=item)))
    return dict(operational_execution='operational', block_executions=[f'b{i}' for i in range(len(blocks))])


def test_science_acceptance_refuses_shakedown_blocks(lv3, monkeypatch):
    geometry = lv3.route.of_plan(_science_plan())
    inputs = _phases(lv3, geometry, lv3.route.SHAKEDOWN_MARKERS, monkeypatch)
    inputs['block_executions'] = inputs['block_executions'][:1]
    with pytest.raises(ValueError, match='Exact ordered frozen prefix'):
        lv3.acceptance.analyze(_science_plan(), inputs, lambda: None, final=False)


def test_shakedown_acceptance_is_marked_and_refuses_unmarked_blocks(lv3, monkeypatch):
    route = lv3.route
    plan = _shakedown_plan(route)
    inputs = _phases(lv3, route.of_plan(plan), route.SHAKEDOWN_MARKERS, monkeypatch)
    value = lv3.acceptance.analyze(plan, inputs, lambda: None, final=False)
    assert value['status'] == 'passed_shakedown_look' and value['shakedown_only'] is True
    assert value['counts_toward_cycle3_test'] is False and value['game_count'] == 32
    assert value['sequential']['classification'] == 'shakedown_not_science' and value['sequential']['stop'] is True
    inputs = _phases(lv3, route.of_plan(plan), {}, monkeypatch)
    with pytest.raises(ValueError, match='Exact ordered frozen prefix'):
        lv3.acceptance.analyze(plan, inputs, lambda: None, final=False)


def _recovery(lv3, monkeypatch, result, operation='live', name='scientific_driver01'):
    root = lv3.common.ROOT
    original = dict(operation=operation, root=(lv3.common.PREP / name).relative_to(root).as_posix(), stage='S')
    payload = dict(qualification_only=False, acceptance_execution='A', scientific_result=result)
    monkeypatch.setattr(lv3.acceptance_recovery, 'launcher', SimpleNamespace(
        request=lambda item: original, validate_driver_exit=lambda item: (original, dict(status='passed', payload=payload))))
    monkeypatch.setattr(lv3.acceptance_recovery, 'execution', SimpleNamespace(
        read_bound=lambda item: dict(request='R', component='live', mode='acceptance', stage='S') if item != 'P' else result,
        validate_exit=lambda actual: dict(payload=dict(result='P'))))
    monkeypatch.setattr(lv3.acceptance_recovery.c, 'artifact', lambda path: dict(path=str(path), bytes=1, sha256='0' * 64))
    return dict(path=original['root'] + '/driver_request.json', bytes=1, sha256='0' * 64)


def test_scientific_acceptance_record_refuses_shakedown_results(lv3, monkeypatch):
    good = dict(status='passed_final_live_science', game_count=800)
    item = _recovery(lv3, monkeypatch, good)
    assert lv3.acceptance_recovery.verify(item)['status'] == 'passed'
    for bad in (dict(good, shakedown_only=True), dict(good, status='passed_shakedown_final'),
                dict(good, shakedown_only=False)):
        item = _recovery(lv3, monkeypatch, bad)
        with pytest.raises(ValueError, match='shakedown records never count'):
            lv3.acceptance_recovery.verify(item)
    item = _recovery(lv3, monkeypatch, good, operation='live_shakedown', name='shakedown_driver01')
    with pytest.raises(ValueError, match='numbered recovery scientific live driver'):
        lv3.acceptance_recovery.verify(item)


def test_shakedown_self_check_requires_markers(lv3):
    shakedown = lv3.shakedown
    result = dict(status='passed_shakedown_final', automatic_promotion=False, raw_integrity={}, content_finished={},
                  sequential=dict(stop=True, classification='shakedown_not_science'), **lv3.route.SHAKEDOWN_MARKERS)
    assert shakedown.check_result(result) == result
    for bad in (dict(result, counts_toward_cycle3_test=True), dict(result, status='passed_final_live_science'),
                {k: v for k, v in result.items() if k != 'shakedown_only'}, dict(result, automatic_promotion=True)):
        with pytest.raises(ValueError):
            shakedown.check_result(bad)


def test_launcher_and_contract_keep_shakedown_out_of_science(lv3):
    import inspect
    launcher = inspect.getsource(lv3.launcher)
    assert "c.require(('shakedown' in effective)==(value['operation']=='live_shakedown')," in launcher
    assert "stage['purpose']=='shakedown' and value['seconds']==stage['stage_seconds']==SHAKEDOWN_SECONDS" in launcher
    assert "stage['purpose']=='scientific' and value['seconds']==stage['stage_seconds']" in launcher
    assert "c.require(('shakedown' in plan)==(purpose=='shakedown')" in inspect.getsource(lv3.contracts)
    assert lv3.launcher.OPERATIONS == ('live', 'live_qualification', 'detached_fixture', 'live_shakedown')


def test_request_names_are_kind_specific(lv3):
    import re
    assert re.fullmatch(lv3.stage.KINDS['scientific']['driver'] + r'\d{2}', 'scientific_driver01')
    assert not re.fullmatch(lv3.stage.KINDS['shakedown']['driver'] + r'\d{2}', 'scientific_driver01')
    assert lv3.stage.KINDS['scientific']['seconds'] == 168 * 3600
