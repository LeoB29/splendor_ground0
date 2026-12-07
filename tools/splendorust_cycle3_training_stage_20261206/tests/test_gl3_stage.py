"""D8: training stage contracts, inventory (stand-in), the GL3 closure, output paths, the package review and bridge record.

The real cycle-2 training freezes are read by explicit path (two JSON files of about 460 KB) only to compare the 12
mode rows and the clocks. The inventory test uses a stand-in sp.inventory (no runtime-inventory hashing) over a temporary
root holding the rendered TR3; the closure test uses a mirror root (repository files copied as the closure reaches them).
"""
from copy import deepcopy
import hashlib
import json
import shutil

import pytest

from tools.splendorust_cycle3_20261206 import common as c, execution, stage_preparation as sp
from tools.splendorust_cycle3_training_stage_20261206 import admission, bridge, stage as st
from conftest import REAL, TR3_REAL

P2T = 'outputs/splendorust_cycle2_preparation_20261125_01/downstream_c201_01/training/'
CYCLE2_FREEZES = {'qualification_freeze.json': 'ac66b035', 'scientific_freeze.json': '28dc9526'}
P3 = 'outputs/splendorust_cycle3_preparation_20261206_01'


@pytest.fixture(scope='module')
def cycle2_freezes():
    loaded = {}
    for name, prefix in CYCLE2_FREEZES.items():
        raw = (REAL / P2T / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest().startswith(prefix), name
        loaded[name.split('_')[0]] = json.loads(raw)
    return loaded


CANDIDATES = []


@pytest.fixture(scope='module', autouse=True)
def real_candidates():
    """Every R3/C3 module at its current bytes, hashed once over the real tree (before any root is patched)."""
    CANDIDATES[:] = sp.candidate_sources()
    yield
    CANDIDATES.clear()


def stand_in_inventory():
    return dict(sources=list(CANDIDATES), runtime_inputs=[dict(path='C:/runtime/python.exe', bytes=1, sha256='a' * 64)],
                runtime_rebindings=[], unresolved_module_strings=[])


def bound(name):
    return dict(path=f'{P3}/training/{name}.json', bytes=10, sha256='b' * 64)


def contract(purpose='qualification', inventory_value=None):
    return st.training_contract(dict(path=f'{P3}/collection/prepared01/effective/implementation_plan.json', bytes=1,
                                     sha256='c' * 64), inventory_value or stand_in_inventory(), purpose=purpose,
                                plan_item=dict(path=f'{P3}/cycle/plan.json', bytes=1, sha256='d' * 64),
                                package_review=bound('package_review'), collection_admission=bound('admission'),
                                source_bridge=bound('source_bridge'))


# ---------------------------------------------------------------- modes and clocks

def test_twelve_modes_exactly_as_cycle2(cycle2_freezes):
    for purpose, freeze in cycle2_freezes.items():
        assert freeze['allowed_modes'] == st.training_modes(), purpose
        assert freeze['controller_cpus'] == st.CONTROLLER_CPUS == sp.CONTROLLER_CPUS and freeze['cacheable_modes'] == []
    assert cycle2_freezes['qualification']['stage_seconds'] == st.QUALIFICATION_SECONDS == 43200
    assert cycle2_freezes['scientific']['stage_seconds'] == st.SCIENTIFIC_SECONDS == 172800
    assert cycle2_freezes['qualification']['driver_operations'] == [] and cycle2_freezes['scientific']['driver_operations'] == ['training']
    assert [m['mode'] for m in st.training_modes()] == list(st.MODES) and len(st.MODES) == 12
    assert {m['mode'] for m in st.training_modes() if m['cpus'] == [0]} == set(st.MODEL_MODES)


def test_scientific_clock_is_the_plan_training_phase(plan):
    assert plan['limits']['phase_seconds']['training'] == st.SCIENTIFIC_SECONDS


def test_tr3_worker_modes_equal_the_stage_modes():
    text = bridge.render('worker.py').decode('utf-8')
    assert "MODES=('qualification','cache_train','audit_train','fit_r0','fit_r1','fit_audit_r0','fit_audit_r1',\n       'commit','cache_assessment','audit_assessment','offline','offline_audit')" in text
    assert "MODEL_MODES=('qualification','fit_r0','fit_r1','offline')" in text


def test_mode_spec_is_unique():
    stage = dict(allowed_modes=st.training_modes())
    assert st.mode_spec(stage, 'qualification') == dict(component='training', mode='qualification', model=True,
                                                         seconds=14400., cpus=[0])
    with pytest.raises(ValueError):
        st.mode_spec(dict(allowed_modes=st.training_modes() * 2), 'fit_r0')
    with pytest.raises(ValueError):
        st.mode_spec(stage, 'live')


# ---------------------------------------------------------------- contracts

def test_qualification_and_scientific_contracts_differ_only_in_the_allowed_fields():
    qualification, scientific = contract('qualification'), contract('scientific')
    changed = sorted(k for k in set(qualification) | set(scientific) if qualification.get(k) != scientific.get(k))
    assert changed == ['driver_operations', 'purpose', 'stage_seconds']
    assert qualification['schema'] == 'cycle2_stage_freeze_v1' and qualification['cacheable_modes'] == []
    assert all(k in qualification for k in st.EXTRA) and qualification['automatic_retries'] == 0
    # the scientific contract actually frozen is the qualified stage plus the four qualification bindings
    qualified = dict(qualification, independent_review=bound('review'))
    derived = dict({k: v for k, v in qualified.items() if k != 'independent_review'}, purpose='scientific',
                   driver_operations=['training'], stage_seconds=st.SCIENTIFIC_SECONDS,
                   **{k: bound(k) for k in st.BINDINGS})
    assert set(st.same_stage(qualified, derived)) == set(st.SCIENTIFIC_ONLY)


@pytest.mark.parametrize('key,value', [('sources', []), ('allowed_modes', []), ('cacheable_modes', ['offline']),
                                       ('controller_cpus', [0, 8]), ('implementation_plan', bound('other_plan')),
                                       ('runtime_inputs', []), ('runtime_rebindings', [{'x': 1}]),
                                       ('collection_admission', bound('admission02')), ('automatic_retries', 1)])
def test_same_stage_refuses_any_other_difference(key, value):
    qualified = contract('qualification')
    scientific = dict(qualified, purpose='scientific', driver_operations=['training'], stage_seconds=st.SCIENTIFIC_SECONDS)
    scientific[key] = value
    with pytest.raises(ValueError):
        st.same_stage(qualified, scientific)


def test_contract_requires_a_declared_purpose_and_every_candidate_source():
    with pytest.raises(ValueError):
        contract('fixture')
    inventory_value = stand_in_inventory()
    inventory_value['sources'] = inventory_value['sources'][1:]
    with pytest.raises(ValueError, match='every module of both cycle-3 packages'):
        contract('qualification', inventory_value)


# ---------------------------------------------------------------- inventory (stand-in) and the GL3 closure

@pytest.fixture
def rendered_root(tmp_path, monkeypatch):
    root = tmp_path / 'ws'
    bridge.write(root)
    monkeypatch.setattr(c, 'ROOT', root)
    monkeypatch.setattr(c, 'PREP', root / P3)
    monkeypatch.setattr(c, 'OUT', root / P3 / 'cycle')
    monkeypatch.setattr(c, 'PLAN', root / P3 / 'cycle' / 'plan.json')
    monkeypatch.setattr(st, 'gl3_closure', lambda: ([dict(path=bridge.GL3 + '/stage.py', bytes=1, sha256='e' * 64)],
                                                    [bridge.GL3 + '/stage.py']))
    return root


def inventory_stand_in(monkeypatch, *, unresolved=(), drop=None):
    def inventory(plan_item, previous_freeze=None):
        sources = [s for s in st.tr3_sources() if s['path'] != drop] + [dict(path='tools/x.py', bytes=1, sha256='f' * 64)]
        return dict(schema='stand_in', sources=sources, runtime_inputs=[], runtime_rebindings=[],
                    unresolved_module_strings=list(unresolved))
    monkeypatch.setattr(sp, 'inventory', inventory)


def test_inventory_binds_the_whole_rendered_tr3(rendered_root, monkeypatch):
    inventory_stand_in(monkeypatch)
    value = st.inventory(dict(path='p', bytes=1, sha256='0' * 64))
    assert value['schema'] == 'cycle3_training_stage_inventory_v1' and len(value['tr3']) == 8
    assert [x['sha256'] for x in value['tr3']] == [bridge._sha(bridge.render(n)) for n in sorted(bridge.ORIGINALS)]
    assert all(x in value['sources'] for x in value['tr3']) and value['glue_seeds'] == [bridge.GL3 + '/stage.py']


def test_inventory_refuses_unresolved_module_strings(rendered_root, monkeypatch):
    inventory_stand_in(monkeypatch, unresolved=[bridge.MODULE + '.worker'])
    with pytest.raises(ValueError, match='No unresolved module string'):
        st.inventory(dict(path='p', bytes=1, sha256='0' * 64))


def test_inventory_refuses_a_partly_bound_tr3(rendered_root, monkeypatch):
    inventory_stand_in(monkeypatch, drop=bridge.PACKAGE + '/offline.py')
    with pytest.raises(ValueError, match='whole rendered TR3 is bound'):
        st.inventory(dict(path='p', bytes=1, sha256='0' * 64))


def test_inventory_refuses_tr3_bytes_other_than_the_render(rendered_root, monkeypatch):
    target = rendered_root / bridge.PACKAGE / 'fit.py'
    target.write_bytes(target.read_bytes() + b'\n# changed\n')
    inventory_stand_in(monkeypatch)
    with pytest.raises(ValueError, match='Bound TR3 equals the declared render'):
        st.inventory(dict(path='p', bytes=1, sha256='0' * 64))


def test_gl3_closure_today_names_only_the_absent_tr3():
    seeds = sorted((REAL / bridge.GL3).glob('*.py'))
    _, unresolved = sp.source_closure(seeds)
    assert unresolved == [bridge.MODULE, bridge.MODULE + '.worker']
    with pytest.raises(ValueError, match='Every module string of the training glue resolves'):
        st.gl3_closure()


def test_gl3_closure_resolves_once_tr3_is_rendered(tmp_path, monkeypatch):
    real = c.ROOT.resolve()
    mirror = tmp_path / 'mirror'
    bridge.write(mirror)

    def bring(path):
        relative = path.resolve().relative_to(real)
        target = mirror / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(real / relative, target)
        for parent in relative.parents:
            init = real / parent / '__init__.py'
            if parent.parts and init.is_file() and not (mirror / parent / '__init__.py').exists():
                (mirror / parent).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(init, mirror / parent / '__init__.py')
        return target.resolve()
    original = sp.resolve_module

    def resolve(module):
        found = original(module)
        if found is not None:
            return found
        for base in (real, real / 'src'):
            target = base.joinpath(*module.rstrip('.').split('.'))
            for candidate in (target.with_suffix('.py'), target / '__init__.py'):
                if candidate.is_file():
                    return bring(candidate)
        return None
    for path in sorted((real / bridge.GL3).glob('*.py')):
        bring(path)
    monkeypatch.setattr(c, 'ROOT', mirror)
    monkeypatch.setattr(sp, 'resolve_module', resolve)
    items, seeds = st.gl3_closure()
    paths = {x['path'] for x in items}
    assert {bridge.PACKAGE + '/' + n for n in bridge.ORIGINALS} <= paths
    assert {bridge.GL3 + '/' + n for n in ('admission.py', 'bridge.py', 'cli.py', 'request.py', 'stage.py')} <= paths
    assert seeds == sorted(f'{bridge.GL3}/{p.name}' for p in (real / bridge.GL3).glob('*.py'))


def test_trainer_refuses_before_render():
    assert not TR3_REAL.exists()
    with pytest.raises(ValueError, match='TR3 is rendered'):
        st.trainer('common')


# ---------------------------------------------------------------- output paths (R1 lesson, F14)

def test_trainer_roots_are_the_allowlisted_ones():
    assert st.check_trainer_roots(bridge.TRAINER_OUTPUT, bridge.TRAINER_PREPARATION) == dict(
        output='outputs/splendorust_cycle3_training_20261206_01', preparation=f'{P3}/training')


@pytest.mark.parametrize('output,preparation', [
    ('outputs/splendorust_cycle2_training_20261125_01', f'{P3}/training'),
    ('outputs/splendorust_cycle3_training_20261206_01', 'outputs/splendorust_cycle2_preparation_20261125_01/training'),
    ('outputs/splendorust_cycle3_training_20261206_01', f'{P3}/collection'),
    (f'{P3}/training_output', f'{P3}/training')])
def test_trainer_roots_refuse_outside_the_allowlists(output, preparation):
    with pytest.raises(ValueError):
        st.check_trainer_roots(output, preparation)


def test_trainer_output_must_be_a_separate_root(monkeypatch):
    for inside in (f'{P3}/training_output', 'outputs/splendorust_cycle3_collection_20261206_01/training'):
        monkeypatch.setattr(bridge, 'TRAINER_OUTPUT', inside)
        with pytest.raises(ValueError, match='separate root'):
            st.check_trainer_roots(inside, bridge.TRAINER_PREPARATION)


def test_every_stage_output_path_has_an_allowed_writer():
    rows = st.check_outputs(c.PREP / st.DRIVER_ROOT)
    assert {r['writer'] for r in rows} == {'root', 'trainer'} and len(rows) == len(st.stage_output_paths(c.PREP / st.DRIVER_ROOT))
    assert all(r['path'].startswith((P3 + '/training/', P3 + '/reviews/', bridge.TRAINER_OUTPUT + '/')) for r in rows)


@pytest.mark.parametrize('output,preparation', [('outputs/splendorust_cycle2_training_20261125_01', None),
                                                (None, f'{P3}/collection'), (None, 'outputs/other')])
def test_check_outputs_refuses_trainer_roots_outside_the_allowlists(output, preparation):
    with pytest.raises(ValueError, match='New training/preparation output only'):
        st.check_outputs(c.PREP / st.DRIVER_ROOT, output=output, preparation=preparation)


@pytest.mark.parametrize('path', ['outputs/splendorust_cycle2_training_20261125_01/x.json',
                                  f'{P3}/collection/scientific_driver01/x.json',
                                  'outputs/splendorust_cycle3_training_20261206_01/../frozen/x.json', 'tools/x.py'])
def test_trainer_publishable_refuses(path):
    with pytest.raises(ValueError):
        st.trainer_publishable(c.ROOT / path)


def test_driver_root_outside_p3_is_refused():
    with pytest.raises(ValueError):
        st.check_outputs(c.ROOT / 'outputs/splendorust_cycle2_preparation_20261125_01/training/scientific_driver')


def test_rendered_tr3_destination_accepts_every_trainer_path(tr3, tmp_path, monkeypatch):
    root = tmp_path / 'ws'
    root.mkdir()
    monkeypatch.setattr(c, 'ROOT', root)
    monkeypatch.setattr(c, 'PREP', root / P3)
    monkeypatch.setattr(c, 'OUT', root / P3 / 'cycle')
    monkeypatch.setattr(tr3.common, 'ROOT', root)
    for writer, path in st.stage_output_paths(c.PREP / st.DRIVER_ROOT):
        if writer == 'trainer':
            tr3.common.destination(path)
        else:
            sp.root_publishable(path)
    with pytest.raises(ValueError):
        tr3.common.destination(root / P3 / 'collection' / 'x.json')


# ---------------------------------------------------------------- package review and source-bridge record

@pytest.fixture
def review_root(tmp_path, monkeypatch):
    root = tmp_path / 'ws'
    shutil.copytree(REAL / bridge.GL3, root / bridge.GL3, ignore=shutil.ignore_patterns('__pycache__'))
    bridge.write(root)
    for attr, value in (('ROOT', root), ('PREP', root / P3), ('OUT', root / P3 / 'cycle'),
                        ('PLAN', root / P3 / 'cycle' / 'plan.json')):
        monkeypatch.setattr(c, attr, value)
    return root


def package_review(**changes):
    value = dict(schema=st.PACKAGE_REVIEW_SCHEMA, status='passed', approved=True, blocking_findings=[], reviewer='test',
                 package_files=bridge.package_files(c.ROOT),
                 tr3_rendered={n: bridge._sha(bridge.render(n)) for n in sorted(bridge.ORIGINALS)})
    value.update(changes)
    return c.publish(c.PREP / st.PACKAGE_REVIEW, value)


def test_package_review_binds_gl3_and_the_tr3_render(review_root):
    item = package_review()
    assert st.check_package_review(item)['reviewer'] == 'test'
    assert [x['path'] for x in bridge.package_files(c.ROOT)] == [x['path'] for x in bridge.package_files(REAL)]
    stage_file = review_root / bridge.GL3 / 'stage.py'
    stage_file.write_bytes(stage_file.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='glue unchanged since its review'):
        st.check_package_review(item)


@pytest.mark.parametrize('change', [dict(status='failed'), dict(blocking_findings=['B1']), dict(schema='other'),
                                    dict(tr3_rendered={'fit.py': '0' * 64})])
def test_package_review_refusals(review_root, change):
    with pytest.raises(ValueError):
        st.check_package_review(package_review(**change))


def test_failed_package_review_01_is_refused(review_root):
    """Review 01 failed (B1): its record stays as evidence and never binds a training stage, even if a passed record
    appeared at its path. The stage takes the package review explicitly (prepare --package-review); the next one is
    reviews/training_package02.json."""
    real = REAL / P3 / 'reviews' / 'training_package01.json'
    review01 = json.loads(real.read_bytes())
    assert review01['status'] == 'failed' and review01['approved'] is False and review01['blocking_findings']
    copy = c.PREP / 'reviews' / 'training_package01.json'
    copy.parent.mkdir(parents=True)
    copy.write_bytes(real.read_bytes())
    with pytest.raises(ValueError, match='Package review 01 failed'):
        st.check_package_review(c.artifact(copy))
    copy.unlink()
    passed = c.publish(copy, dict(schema=st.PACKAGE_REVIEW_SCHEMA, status='passed', approved=True, blocking_findings=[],
                                  package_files=bridge.package_files(c.ROOT),
                                  tr3_rendered={n: bridge._sha(bridge.render(n)) for n in sorted(bridge.ORIGINALS)}))
    with pytest.raises(ValueError, match='Package review 01 failed'):
        st.check_package_review(passed)
    assert st.PACKAGE_REVIEW == 'reviews/training_package02.json'
    assert st.check_package_review(package_review())['status'] == 'passed'


@pytest.mark.parametrize('change', [dict(approved=False), dict(package_files=[]), dict(status='passed_with_findings')])
def test_package_review_02_must_pass_and_match_the_current_bytes(review_root, change):
    with pytest.raises(ValueError):
        st.check_package_review(package_review(**change))


def test_source_bridge_record_equals_the_verify_of_the_rendered_tr3(review_root):
    verified = bridge.summary(bridge.verify(c.ROOT))
    item = c.publish(c.PREP / st.SOURCE_BRIDGE, dict(schema=st.SOURCE_BRIDGE_SCHEMA, status='passed', verify=verified))
    assert st.check_source_bridge(item)['verify']['base_is_repository'] is False
    other = c.publish(c.PREP / 'training/source_bridge02.json', dict(schema=st.SOURCE_BRIDGE_SCHEMA, verify=verified))
    with pytest.raises(ValueError):
        st.check_source_bridge(other)
    target = review_root / bridge.PACKAGE / 'seal.py'
    target.write_bytes(target.read_bytes() + b'\n')
    with pytest.raises(ValueError):
        st.check_source_bridge(item)


# ---------------------------------------------------------------- preparation and freeze refusals

def test_prepare_refuses_without_an_admission(review_root):
    missing = dict(path=f'{P3}/{admission.DESTINATION}', bytes=1, sha256='0' * 64)
    with pytest.raises((ValueError, OSError)):
        st.prepare(missing, missing)
    assert not (c.PREP / st.PREPARED).exists()


def test_freeze_refuses_a_non_qualification_contract(review_root, monkeypatch):
    monkeypatch.setattr(sp, 'require_candidate_sources', lambda stage: None)
    for purpose, changes in (('scientific', {}), ('qualification', dict(allowed_modes=st.training_modes()[:-1])),
                             ('qualification', dict(stage_seconds=st.SCIENTIFIC_SECONDS))):
        value = dict(contract(purpose), **changes)
        item = c.publish(c.PREP / f'training/contract_{purpose}_{len(changes)}_{len(value["allowed_modes"])}.json', value)
        with pytest.raises(ValueError, match='Training qualification contract'):
            st.freeze(item, item)
    assert not (c.PREP / st.QUALIFICATION_FREEZE).exists()


def test_freeze_scientific_refuses_a_contract_without_the_bindings(review_root, monkeypatch):
    monkeypatch.setattr(sp, 'require_candidate_sources', lambda stage: None)
    value = contract('scientific')
    item = c.publish(c.PREP / 'training/scientific_contract_x.json', value)
    with pytest.raises(ValueError, match='Training scientific contract'):
        st.freeze_scientific(item, item)
    assert not (c.PREP / st.SCIENTIFIC_FREEZE).exists()
