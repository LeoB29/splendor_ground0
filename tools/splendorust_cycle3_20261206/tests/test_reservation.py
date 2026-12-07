"""Cycle-3 seed reservation on temporary workspaces (design 3.2 and 5.2). The real scan is never run here."""
import json
import shutil
import sys

import pytest

from tools.splendorust_cycle3_20261206 import common as c, reservation as r
from tools.splendorust_cycle3_collection_20261206 import common as cc, schedule as collection
from tools.splendorust_live4096_resume3_20261123 import common as scanner_common

PREP3 = 'outputs/splendorust_cycle3_preparation_20261206_01'
CYCLE2_BINDING = 'outputs/splendorust_cycle2_preparation_20261125_01/reservation01/binding.json'


@pytest.fixture(scope='module')
def target_set():
    return r.targets()


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path / 'ws'
    (root / 'outputs').mkdir(parents=True)
    prep = root / PREP3
    monkeypatch.setattr(c, 'ROOT', root)
    monkeypatch.setattr(c, 'PREP', prep)
    monkeypatch.setattr(c, 'OUT', prep / 'cycle')
    monkeypatch.setattr(c, 'PLAN', prep / 'cycle' / 'plan.json')
    monkeypatch.setattr(scanner_common, 'ROOT', root)
    monkeypatch.setattr(cc, 'ROOT', root)
    source = root / 'tools/splendorust_cycle3_20261206/reservation.py'
    source.parent.mkdir(parents=True)
    shutil.copyfile(r.SOURCE, source)
    monkeypatch.setattr(r, 'SOURCE', source)
    return root


def _put(root, relative, value):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value), encoding='utf-8')
    return path


def _a_target(target_set):
    return sorted(target_set[2])[17]


def _passed_exit():
    return dict(schema='cycle3_observed_scan_exit_v1', command=['scan'], pid=1, actual_exit_code=0,
                unix_start=1.0, unix_end=2.0, monotonic_start=1.0, monotonic_end=2.0)


def _preparation_check(binding_item):
    """The exact acceptance the collector's preparation.py applies to the seed-registry binding."""
    binding = cc.read_artifact(binding_item)
    registry = cc.read_artifact(binding['registry'])
    targets = binding['targets']
    ours = collection.build()['specifications'] + collection.engineering()
    cc.require(binding['schema'] == 'cycle2_seed_registry_binding_v1' and binding['status'] == 'passed' and
               type(binding['observed_scan_exit_code']) is int and binding['observed_scan_exit_code'] == 0 and
               binding['collection_specifications_sha256'] == cc.digest(ours) and binding['target_sha256'] == cc.digest(targets) and
               binding['target_count'] == len(targets) == len(set(targets)) and
               {s['seed_decimal'] for s in ours} <= set(targets) and registry['status'] == 'passed' and registry['collisions'] == [] and
               registry['target_count'] == binding['target_count'] and registry['skipped_oversized'] == [],
               'Authenticated complete prior registry scan covers every fresh collection/engineering seed')
    cc.verify([binding['scanner_source']])
    return binding


def test_the_preparation_check_above_is_the_collectors():
    import inspect
    from tools.splendorust_cycle3_collection_20261206 import preparation
    source = inspect.getsource(preparation.prepare)
    for line in ("binding['schema']=='cycle2_seed_registry_binding_v1' and binding['status']=='passed' and",
                 "type(binding['observed_scan_exit_code']) is int and binding['observed_scan_exit_code']==0 and",
                 "binding['collection_specifications_sha256']==c.digest(ours) and binding['target_sha256']==c.digest(targets) and",
                 "registry['target_count']==binding['target_count'] and registry['skipped_oversized']==[],",
                 "c.verify([binding['scanner_source']])"):
        assert line in source


# ---------------------------------------------------------------- the reserved setups

def test_collection_and_live_seeds_are_new_and_disjoint(target_set):
    specs, pairs, found = target_set
    assert len(specs) == 4356 and len(pairs) == 1804 and len(found) == 6160
    assert r.COLLECTION_DOMAIN == collection.DOMAIN and r.LIVE_DOMAIN == 'splendorust_cycle3_live_20261206_v1'
    from tools.splendorust_cycle2_20261125 import reservation as cycle2
    from tools.splendorust_cycle2_collection_20261125 import schedule as cycle2_collection
    theirs = {int(x['seed_decimal']) for x in cycle2.live_pairs()}
    theirs |= {int(x['seed_decimal']) for x in cycle2_collection.build()['specifications'] + cycle2_collection.engineering()}
    assert not found & theirs
    live = {int(x['seed_decimal']) for x in pairs}
    assert not live & {int(x['seed_decimal']) for x in specs}


def test_live_pairs_follow_cycle2s_reserved_shape_with_the_cycle3_names(target_set):
    from tools.splendorust_cycle2_20261125 import reservation as cycle2
    ours, theirs = target_set[1], cycle2.live_pairs()
    assert [(x['stage'], x['pair_index'], x['game_ids'], x['candidate_seats'], x['block']) for x in ours] == \
           [(x['stage'], x['pair_index'], x['game_ids'], x['candidate_seats'], x['block']) for x in theirs]
    assert {x['reference'] for x in ours} == {'cycle2_r0'}
    assert [x['candidate'] for x in ours[:4]] == ['cycle3_r0', 'cycle3_r1'] * 2
    assert sum(x['stage'] == 'main' for x in ours) * 2 == 3600 and sum(x['stage'] == 'operational' for x in ours) == 4
    assert r.live_pairs() == ours


def test_scan_globs_are_the_frozen_scanners():
    from tools.splendorust_live4096_resume3_20261123 import schedule
    assert r.REGISTERED_GLOBS is schedule.REGISTERED_GLOBS == (
        '*manifest*.json', '*schedule*.json', '*seed_registry*.json', '*reserved_panel*.json',
        '*freeze*.json', '*selection*.json', '*reservation*.json')
    assert r.registered_files is schedule.registered_files and r.scan_registered is schedule.scan_registered


# ---------------------------------------------------------------- scans on temporary workspaces

def test_collision_free_scan_writes_the_records_and_a_binding_the_collector_accepts(workspace, target_set):
    _put(workspace, 'outputs/old_study_01/run_manifest.json', {'seed': 123456789012345678901234567890, 'x': '42'})
    _put(workspace, 'outputs/splendorust_cycle2_collection_20261125_01/cells/c000/cell_manifest.json', {'n': 7})
    reservation = r.scan()
    folder = workspace / PREP3 / 'reservation01'
    registry = c.read(folder / 'seed_registry.json')
    assert registry['status'] == 'passed' and registry['collisions'] == [] and registry['target_count'] == 6160
    assert sorted(x['path'] for x in registry['checked']) == [
        'outputs/old_study_01/run_manifest.json',
        'outputs/splendorust_cycle2_collection_20261125_01/cells/c000/cell_manifest.json']
    assert reservation == c.artifact(folder / 'reservation.json')
    result = r.bind(_passed_exit())
    binding = _preparation_check(result['binding'])
    assert binding['targets'] == [str(x) for x in sorted(target_set[2])]
    assert binding['scanner_source'] == c.artifact(r.SOURCE) and binding['registry'] == c.artifact(folder / 'seed_registry.json')
    # Exactly cycle 2's binding key set (cycle 2's binding is a named record; read-only).
    cycle2 = json.loads((_real_root() / CYCLE2_BINDING).read_text(encoding='utf-8'))
    assert set(binding) == set(cycle2) and binding['schema'] == cycle2['schema']
    assert c.read(folder / 'observed_scan_exit.json')['actual_exit_code'] == 0


def _real_root():
    from pathlib import Path
    return Path(r.__file__).resolve().parents[2]


def test_a_registered_seed_collision_is_preserved_and_refused(workspace, target_set):
    seed = _a_target(target_set)
    _put(workspace, 'outputs/old_study_01/panel_schedule.json', {'rows': [{'seed_decimal': str(seed)}]})
    with pytest.raises(ValueError, match='Seed collision preserved; never redraw'):
        r.scan()
    folder = workspace / PREP3 / 'reservation01'
    registry = c.read(folder / 'seed_registry.json')
    assert registry['status'] == 'failed' and registry['collisions'] == ['outputs/old_study_01/panel_schedule.json']
    assert not (folder / 'reservation.json').exists()
    with pytest.raises(ValueError, match='Complete reservation records'):
        r.bind(_passed_exit())
    assert not (folder / 'binding.json').exists()


def test_cycle2_roots_are_scanned(workspace, target_set):
    seed = _a_target(target_set)
    for relative in ('outputs/splendorust_cycle2_collection_20261125_01/cells/c000/manifest.json',
                     'outputs/splendorust_cycle2_preparation_20261125_01/collection/scientific_freeze04.json',
                     'outputs/splendorust_cycle2_20261125_01/plan_freeze.json'):
        _put(workspace, relative, [seed])
    with pytest.raises(ValueError, match='Seed collision'):
        r.scan()
    registry = c.read(workspace / PREP3 / 'reservation01' / 'seed_registry.json')
    assert len(registry['collisions']) == 3 and registry['own_outputs_excluded'] == []


def test_only_cycle3s_own_roots_are_excluded(workspace, target_set):
    seed = _a_target(target_set)
    own = [PREP3 + '/collection/engineering_schedule.json', PREP3 + '/cycle/plan_manifest.json',
           'outputs/splendorust_cycle3_collection_20261206_01/cells/c000/manifest.json']
    for relative in own:
        _put(workspace, relative, {'seed_decimal': str(seed)})
    _put(workspace, 'outputs/splendorust_cycle3_qualification_20261206_01/same_play_manifest.json', {'other': 5})
    r.scan()
    registry = c.read(workspace / PREP3 / 'reservation01' / 'seed_registry.json')
    assert registry['status'] == 'passed' and sorted(registry['own_outputs_excluded']) == sorted(own)
    assert [x['path'] for x in registry['checked']] == ['outputs/splendorust_cycle3_qualification_20261206_01/same_play_manifest.json']
    assert registry['excluded_roots'] == [PREP3 + '/cycle', PREP3, 'outputs/splendorust_cycle3_collection_20261206_01']


def test_unregistered_and_hidden_files_are_outside_the_frozen_scope(workspace, target_set):
    seed = _a_target(target_set)
    _put(workspace, 'outputs/old/games/train_0000/game.json', {'seed': str(seed)})
    _put(workspace, 'outputs/.hidden/x_manifest.json', {'seed': str(seed)})
    r.scan()
    assert c.read(workspace / PREP3 / 'reservation01' / 'seed_registry.json')['checked'] == []


def test_a_unicode_escaped_seed_is_found_by_the_semantic_fallback(workspace, target_set):
    escaped = ''.join('\\u%04x' % ord(ch) for ch in str(_a_target(target_set)))
    _put(workspace, 'outputs/old/x_selection.json', '{"seed": "' + escaped + '"}')
    with pytest.raises(ValueError, match='Seed collision'):
        r.scan()
    registry = c.read(workspace / PREP3 / 'reservation01' / 'seed_registry.json')
    assert registry['unicode_semantic_fallbacks'] == ['outputs/old/x_selection.json']


def test_scan_and_binding_are_deterministic(tmp_path, monkeypatch, target_set):
    results = []
    for name in ('one', 'two'):
        root = tmp_path / name
        (root / 'outputs').mkdir(parents=True)
        with monkeypatch.context() as m:
            prep = root / PREP3
            for module, attr, value in ((c, 'ROOT', root), (c, 'PREP', prep), (c, 'OUT', prep / 'cycle'),
                                        (scanner_common, 'ROOT', root), (cc, 'ROOT', root)):
                m.setattr(module, attr, value)
            source = root / 'tools/splendorust_cycle3_20261206/reservation.py'
            source.parent.mkdir(parents=True)
            shutil.copyfile(r.SOURCE, source)
            m.setattr(r, 'SOURCE', source)
            _put(root, 'outputs/a/one_manifest.json', {'v': [1, 2, 3]})
            r.scan()
            r.bind(_passed_exit())
            folder = prep / 'reservation01'
            registry = c.read(folder / 'seed_registry.json')
            registry.pop('elapsed_seconds')
            binding = c.read(folder / 'binding.json')
            binding.pop('registry')
            results.append(((folder / 'live_pair_schedule.json').read_bytes(), registry, binding))
    assert results[0] == results[1]


def test_scan_refuses_an_existing_reservation_folder(workspace):
    (workspace / PREP3 / 'reservation01').mkdir(parents=True)
    with pytest.raises(ValueError, match='Unique preserved setup reservation'):
        r.scan()


# ---------------------------------------------------------------- the observed exit code

def test_the_parent_observes_the_actual_exit_code_of_a_separate_process(workspace):
    for code in (0, 3):
        observed = r.observe_scan([sys.executable, '-I', '-B', '-c', f'raise SystemExit({code})'])
        assert observed['actual_exit_code'] == code and observed['pid'] > 0
    assert r.scan_command()[-3:] == ['-m', 'tools.splendorust_cycle3_20261206.reservation', 'scan']


def test_a_nonzero_observed_exit_refuses_the_binding_even_with_complete_records(workspace):
    r.scan()
    with pytest.raises(ValueError, match='Observed scan exit code zero'):
        r.bind(dict(_passed_exit(), actual_exit_code=1))
    folder = workspace / PREP3 / 'reservation01'
    assert c.read(folder / 'observed_scan_exit.json')['actual_exit_code'] == 1 and not (folder / 'binding.json').exists()


def test_a_tampered_record_refuses_the_binding(workspace):
    r.scan()
    folder = workspace / PREP3 / 'reservation01'
    schedule = folder / 'live_pair_schedule.json'
    schedule.write_bytes(schedule.read_bytes().replace(b'cycle2_r0', b'larger_r0'))
    with pytest.raises(ValueError, match='Exact reservation records'):
        r.bind(_passed_exit())


def test_cli_usage():
    assert r.main(['bogus']) == 2
