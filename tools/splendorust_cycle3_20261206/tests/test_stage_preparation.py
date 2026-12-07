"""Cycle-3 stage inventory, contracts, candidate sources and output paths. Real tree read-only; writes on temp only."""
from copy import deepcopy
import inspect
import json
from pathlib import Path
import sys

import pytest

from tools.splendorust_cycle3_20261206 import bridge, common as c, execution, stage_preparation as sp

PREP3 = 'outputs/splendorust_cycle3_preparation_20261206_01'
CYCLE2_FREEZE = 'outputs/splendorust_cycle2_preparation_20261125_01/collection/scientific_freeze04.json'


@pytest.fixture(scope='module')
def closure():
    return sp.source_closure(sp.source_seeds())


def _relative(paths):
    root = c.ROOT.resolve()
    return {Path(p).resolve().relative_to(root).as_posix() for p in paths}


# ---------------------------------------------------------------- source seeds and closure (real tree, read-only)

def test_seeds_are_both_packages_the_unchanged_imports_the_r2_loader_and_the_guard():
    seeds = _relative(sp.source_seeds())
    for folder in bridge.PACKAGES.values():
        names = {p.name for p in (c.ROOT / folder).glob('*.py')}
        assert '__init__.py' in names and {folder + '/' + n for n in names} <= seeds
    assert set(bridge.IMPORTED_UNCHANGED) <= seeds
    assert {sp.R2_CHECKPOINT, sp.GUARD} <= seeds


def test_the_closure_covers_the_init_gap_and_the_cycle2_walker(closure):
    files, unresolved = closure
    found = _relative(files)
    assert 'tools/splendorust_future_pause_20261122/__init__.py' in found
    assert {'tools/splendorust_cycle2_downstream_20261129/database.py', sp.R2_CHECKPOINT,
            'tools/splendorust_cycle3_collection_20261206/teacher.py', sp.GUARD} <= found
    for path in found:  # every package a module lives in contributes its __init__.py
        parent = (c.ROOT / path).parent
        while parent != c.ROOT and parent.is_relative_to(c.ROOT):
            if (parent / '__init__.py').is_file():
                assert (parent / '__init__.py').relative_to(c.ROOT).as_posix() in found
            parent = parent.parent
    from tools.splendorust_search512_20261101.preparation import python_dependencies
    assert _relative(python_dependencies(sp.source_seeds())) < found
    assert all(x.startswith('tools.') for x in unresolved)
    assert 'tools.splendorust_cycle3_training_20261206.worker' in unresolved


def test_string_importlib_and_dash_m_targets_are_followed(tmp_path, monkeypatch):
    root = tmp_path / 'ws'
    files = {
        'tools/__init__.py': '',
        'tools/a/__init__.py': '',
        'tools/a/main.py': ("import importlib, subprocess, sys\n"
                            "def run():\n"
                            "    importlib.import_module('tools.b.lazy')\n"
                            "    subprocess.run([sys.executable, '-m', 'tools.c.entry'])\n"
                            "    return __import__('tools.d.dunder'), 'tools.e.table.', 'tools.missing.worker', 'not.a.module'\n"
                            "from .sibling import thing\n"),
        'tools/a/sibling.py': 'thing = 1\n',
        'tools/b/__init__.py': '', 'tools/b/lazy.py': '',
        'tools/c/__init__.py': '', 'tools/c/entry.py': 'from tools.f import deep\n',
        'tools/d/dunder.py': '',  # namespace package: no __init__.py to add
        'tools/e/__init__.py': '', 'tools/e/table.py': '',
        'tools/f/__init__.py': '', 'tools/f/deep.py': '',
        'tools/unused/__init__.py': '', 'tools/unused/x.py': '',
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding='utf-8')
    monkeypatch.setattr(c, 'ROOT', root)
    found, unresolved = sp.source_closure([root / 'tools/a/main.py'])
    assert _relative(found) == set(files) - {'tools/unused/__init__.py', 'tools/unused/x.py'}
    assert unresolved == ['tools.missing.worker']


# ---------------------------------------------------------------- candidate sources

def _stage():
    return dict(schema='cycle2_stage_freeze_v1', plan={'path': 'other'}, sources=deepcopy(sp.candidate_sources()))


def test_candidate_sources_are_every_top_level_module_of_both_packages():
    paths = [x['path'] for x in sp.candidate_sources()]
    assert len(paths) == len(set(paths)) and all(p.count('/') == 2 for p in paths)
    for package, names in bridge.NEW_MODULES.items():
        assert {bridge.PACKAGES[package] + '/' + n for n in names} <= set(paths)
    sp.require_candidate_sources(_stage())


@pytest.mark.parametrize('tamper, message', [
    (lambda s: s['sources'].pop(), 'bind every module'),
    (lambda s: s['sources'][0].__setitem__('sha256', '0' * 64), 'bind every module'),
    (lambda s: s.__setitem__('qualification_prefix', []), 'no qualification prefix'),
    (lambda s: s.__setitem__('sources', None), 'Complete frozen stage source closure'),
])
def test_require_candidate_sources_refuses(tamper, message):
    stage = _stage()
    tamper(stage)
    with pytest.raises(ValueError, match=message):
        sp.require_candidate_sources(stage)


def test_validate_stage_enforces_candidate_sources_before_anything_else(monkeypatch):
    stage = _stage()
    monkeypatch.setattr(execution, 'read_bound', lambda item: stage)
    stage['qualification_prefix'] = []
    with pytest.raises(ValueError, match='no qualification prefix'):
        execution.validate_stage({'path': 'x'}, {'path': 'plan'})
    del stage['qualification_prefix']
    stage['sources'] = stage['sources'][1:]
    with pytest.raises(ValueError, match='bind every module'):
        execution.validate_stage({'path': 'x'}, {'path': 'plan'})
    stage['sources'] = sp.candidate_sources()
    with pytest.raises(ValueError, match='Exact separately frozen implementation stage'):
        execution.validate_stage({'path': 'x'}, {'path': 'plan'})  # plan mismatch: the next check


def test_the_validate_stage_edit_is_declared_in_the_bridge():
    edits = [e for e in bridge.EDITS['root/execution.py'] if 'require_candidate_sources' in e[1]]
    assert len(edits) == 1 and edits[0][2] == 1
    assert 'require_candidate_sources(stage)' in inspect.getsource(execution.validate_stage)


# ---------------------------------------------------------------- inventory and contracts on a temporary workspace

@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path / 'ws'
    prep = root / PREP3
    for name, text in {'tools/__init__.py': '', 'tools/p1/__init__.py': '', 'tools/p1/run.py': 'from tools.p2 import helper\n',
                       'tools/p2/__init__.py': '', 'tools/p2/helper.py': 'X = "tools.missing.worker"\n',
                       'tools/p3/__init__.py': '', 'tools/p3/entry.py': '', 'tools/guard.py': '', 'tools/r2.py': '',
                       'tools/kept.py': 'kept = 1\n', 'docs/rules.md': 'rules\n'}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding='utf-8')
    external = tmp_path / 'ext' / 'runtime.dll'
    external.parent.mkdir()
    external.write_bytes(b'runtime-1')
    for module, attr, value in ((c, 'ROOT', root), (c, 'PREP', prep), (c, 'OUT', prep / 'cycle'),
                                (c, 'PLAN', prep / 'cycle' / 'plan.json'),
                                (bridge, 'PACKAGES', {'root': 'tools/p1', 'collector': 'tools/p3'}),
                                (bridge, 'IMPORTED_UNCHANGED', {}), (sp, 'GUARD', 'tools/guard.py'), (sp, 'R2_CHECKPOINT', 'tools/r2.py')):
        monkeypatch.setattr(module, attr, value)
    plan = c.publish(c.PLAN, dict(source_inputs=[c.artifact(root / 'docs/rules.md')]))
    interpreter = sp.runtime_artifact(sys.executable)
    stale = dict(sp.runtime_artifact(external), sha256='0' * 64, bytes=1)
    previous = c.publish(prep / 'previous_freeze.json',
                         dict(worker_inputs=[interpreter, stale, c.artifact(root / 'tools/kept.py')]))
    return dict(root=root, plan=plan, previous=previous, external=external, interpreter=interpreter, stale=stale)


def test_inventory_rehashes_runtime_inputs_records_rebindings_and_pins_the_interpreter(workspace):
    result = sp.inventory(workspace['plan'], previous_freeze=workspace['previous']['path'])
    assert result['schema'] == 'cycle3_stage_inventory_v1' and result['plan'] == workspace['plan']
    current = sp.runtime_artifact(workspace['external'])
    assert result['runtime_inputs'] == sorted([workspace['interpreter'], current], key=lambda x: x['path'])
    assert result['runtime_rebindings'] == [dict(prior=workspace['stale'], current=current)]
    assert [x['path'] for x in result['sources']] == sorted(
        ['docs/rules.md', 'tools/__init__.py', 'tools/guard.py', 'tools/kept.py', 'tools/p1/__init__.py', 'tools/p1/run.py',
         'tools/p2/__init__.py', 'tools/p2/helper.py', 'tools/p3/__init__.py', 'tools/p3/entry.py', 'tools/r2.py'])
    assert result['unresolved_module_strings'] == ['tools.missing.worker']
    assert result['previous_freeze'] == workspace['previous']


def test_inventory_refuses_an_unpinned_interpreter_and_a_changed_local_input(workspace):
    prep = c.PREP
    c.publish(prep / 'no_interpreter.json', dict(worker_inputs=[workspace['stale']]))
    with pytest.raises(ValueError, match='Pinned actual interpreter'):
        sp.inventory(workspace['plan'], previous_freeze=PREP3 + '/no_interpreter.json')
    (workspace['root'] / 'tools/kept.py').write_text('kept = 2\n', encoding='utf-8')
    with pytest.raises(ValueError):
        sp.inventory(workspace['plan'], previous_freeze=workspace['previous']['path'])


def test_collection_contracts_keep_cycle2s_modes_cpus_and_clocks(workspace):
    inventory = sp.inventory(workspace['plan'], previous_freeze=workspace['previous']['path'])
    implementation = dict(path=PREP3 + '/collection/prepared01/effective/implementation_plan.json', bytes=1, sha256='1' * 64)
    qualification = sp.collection_contract(implementation, inventory, purpose='qualification')
    scientific = sp.collection_contract(implementation, inventory, purpose='scientific')
    assert qualification['stage_seconds'] == 12 * 3600 and scientific['stage_seconds'] == 216 * 3600
    assert qualification['driver_operations'] == ['collection_qualification', 'detached_fixture']
    assert scientific['driver_operations'] == ['collection']
    assert qualification['plan'] == workspace['plan'] and 'qualification_prefix' not in qualification
    cycle2 = json.loads((Path(sp.__file__).resolve().parents[2] / CYCLE2_FREEZE).read_text(encoding='utf-8'))
    for key in ('schema', 'allowed_modes', 'controller_cpus', 'cacheable_modes', 'stage_seconds', 'observed_exit_required',
                'automatic_retries', 'original_clocks_required', 'driver_operations'):
        assert scientific[key] == cycle2[key], key
    with pytest.raises(ValueError, match='Declared stage purpose'):
        sp.collection_contract(implementation, inventory, purpose='other')


def test_freeze_contract_binds_the_independent_review_and_the_frozen_stage_validates(workspace):
    inventory = sp.inventory(workspace['plan'], previous_freeze=workspace['previous']['path'])
    implementation = c.publish(c.PREP / 'collection/prepared01/effective/implementation_plan.json', dict(x=1))
    contract = sp.collection_contract(implementation, inventory, purpose='scientific')
    contract_item = c.publish(c.PREP / 'collection/scientific_contract.json', contract)
    wrong = c.publish(c.PREP / 'reviews/wrong.json', dict(approved=True, blocking_findings=[], stage_contract_sha256='0' * 64))
    with pytest.raises(ValueError, match='Exact independent stage contract approval'):
        sp.freeze_contract(contract_item, wrong, c.PREP / 'collection/scientific_freeze01.json')
    blocked = c.publish(c.PREP / 'reviews/blocked.json',
                        dict(approved=True, blocking_findings=['x'], stage_contract_sha256=c.digest(contract)))
    with pytest.raises(ValueError, match='Exact independent stage contract approval'):
        sp.freeze_contract(contract_item, blocked, c.PREP / 'collection/scientific_freeze01.json')
    review = c.publish(c.PREP / 'reviews/review01.json',
                       dict(approved=True, blocking_findings=[], stage_contract_sha256=c.digest(contract)))
    with pytest.raises(ValueError, match='New evidence boundary'):
        sp.freeze_contract(contract_item, review, workspace['root'] / 'outputs/other/freeze.json')
    frozen = sp.freeze_contract(contract_item, review, c.PREP / 'collection/scientific_freeze01.json')
    stage = c.read(c.resolve(frozen))
    assert stage == {**contract, 'independent_review': review}
    assert execution.validate_stage(frozen, workspace['plan']) == stage
    with pytest.raises(ValueError, match='Existing evidence is immutable'):
        sp.freeze_contract(contract_item, review, c.PREP / 'collection/scientific_freeze01.json')


# ---------------------------------------------------------------- output paths

def test_stage_outputs_under_the_collection_preparation_are_publishable():
    rows = sp.check_stage_outputs(c.PREP / 'collection' / 'driver01')
    assert len(rows) == 12 and {x['writer'] for x in rows} == {'root', 'both'}


@pytest.mark.parametrize('driver, message', [
    (PREP3 + '/drivers/x', 'New collection destinations only'),
    ('outputs/splendorust_cycle2_preparation_20261125_01/collection/driver09', 'New evidence boundary'),
    ('outputs/other/driver01', 'New evidence boundary'),
    (PREP3 + 'x/collection/driver01', 'New evidence boundary'),
])
def test_stage_outputs_outside_the_writers_boundaries_are_refused(driver, message):
    with pytest.raises(ValueError, match=message):
        sp.check_stage_outputs(c.ROOT / driver)


def test_root_publishable_agrees_with_the_real_publisher(tmp_path, monkeypatch):
    root = tmp_path / 'ws'
    root.mkdir()
    prep = root / PREP3
    for attr, value in (('ROOT', root), ('PREP', prep), ('OUT', prep / 'cycle'), ('PLAN', prep / 'cycle' / 'plan.json')):
        monkeypatch.setattr(c, attr, value)
    cases = [PREP3 + '/cycle/a.json', PREP3 + '/collection/driver01/b.json', sp.GAMES3 + '/cells/c000/c.json',
             'outputs/other/d.json', PREP3 + 'x/e.json', 'outputs/splendorust_cycle3_collection_20261206_02/f.json',
             PREP3 + '/CON.json', PREP3 + '/trailing./g.json', 'tools/h.json']
    for case in cases:
        try:
            sp.root_publishable(root / case)
            predicted = True
        except ValueError:
            predicted = False
        try:
            c.publish(root / case, {})
            actual = True
        except ValueError:
            actual = False
        assert predicted is actual, case
    assert [case for case in cases if (root / case).exists()] == cases[:3]


def test_the_root_publish_allowlist_is_the_checked_one():
    source = inspect.getsource(c.publish)
    assert "allowed = (OUT, PREP,\n               ROOT / 'outputs/splendorust_cycle3_collection_20261206_01')" in source
    assert sp.GAMES3 == 'outputs/splendorust_cycle3_collection_20261206_01'
