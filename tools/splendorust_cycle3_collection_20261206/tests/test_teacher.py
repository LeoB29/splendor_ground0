"""Cycle-3 teacher binding (design 7.1): accept the exact adopted cycle2_r0 export, refuse every other model.

Read-only. The real loads read model.bin and walk the R2 training-record chain. Copies (the export
manifest at another path, a tampered adoption record) are written under the pytest temp folder only.
"""
import hashlib
import json
from pathlib import Path

import pytest

from tools.splendorust_cycle3_collection_20261206 import teacher as t
from tools.splendorust_cycle3_collection_20261206 import common as cc
from tools.splendorust_cycle2_live_recovery_20261201 import checkpoint as r2

W0 = '1965afb0043dfb5a49d2e18aa3f4417c3d147331336af739b3c4051c69125aeb'  # larger_r0
LIVE = 'outputs/splendorust_cycle2_preparation_20261125_01/live/'
CLONE = dict(path=LIVE + 'prepared_clone03/effective/checkpoints/cycle2_r0/' + W0 + '/checkpoint_manifest.json',
             bytes=4531, sha256='fa0eb96c8bada3f9b1768a49f121f8f9751509f64e512ecd2d080cb7867af9a6')
LARGER_R0_RES3 = dict(path='outputs/splendorust_live4096_preparation_20261120_02/checkpoints/larger_r0/' + W0
                      + '/checkpoint_manifest.json',
                      bytes=4589, sha256='98c0cb03809798401d0536fc55bae1e56b0816e67065e8635ad05ee070691c76')
LARGER_R0_C201 = dict(path=LIVE + 'downstream_c201_01/prepared/effective/checkpoints/larger_r0/' + W0
                      + '/checkpoint_manifest.json',
                      bytes=4805, sha256='f016838ec43c04145fcf8293f2205d7b91f3d805bc899bfb62ba2efe7221001f')
CYCLE2_R1 = dict(path=LIVE + 'downstream_c201_01/prepared/effective/checkpoints/cycle2_r1/'
                 'e7da331705f7ca581cbc96a3b9f386d7170b16d9cad38479f6f99b05bb69732e/checkpoint_manifest.json',
                 bytes=5340, sha256='b400cadf506c38ecd17ca1ac8f4d141e09e4a8d953f1b3d938bf6b629f9fc3c5')
WRONG = [pytest.param(CLONE, id='prepared_clone03_cycle2_r0'), pytest.param(LARGER_R0_RES3, id='larger_r0_res3'),
         pytest.param(LARGER_R0_C201, id='larger_r0_c201_copy'), pytest.param(CYCLE2_R1, id='cycle2_r1')]


def _file(descriptor):
    raw = (cc.ROOT / descriptor['path']).read_bytes()
    return dict(path=descriptor['path'], bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def _refused_at(step, call, *args, **kwargs):
    with pytest.raises(t.TeacherRefusal) as found:
        call(*args, **kwargs)
    assert found.value.step == step and str(found.value).startswith(f'CYCLE3_TEACHER step {step}: ')
    assert isinstance(found.value, ValueError)
    return str(found.value)


def _no_load(monkeypatch):
    """Make any step-4 call a test failure: a refusal must come before the R2 loader runs."""
    def forbidden(*args, **kwargs):
        raise AssertionError('the R2 loader must not be reached')
    monkeypatch.setattr(r2, 'load_candidate', forbidden)


# ---------------------------------------------------------------- the constants

def test_constants_equal_the_adoption_record_the_manifest_and_the_files():
    raw = (cc.ROOT / t.ADOPTION['path']).read_bytes()
    assert _file(t.ADOPTION) == t.ADOPTION and t.ADOPTION_FILE == cc.ROOT / t.ADOPTION['path']
    adoption = json.loads(raw)
    assert adoption['weights_sha256'] == t.WEIGHTS and adoption['data_teacher'] == t.MODEL_ID
    for key, expected in t.ADOPTION_DESCRIPTORS.items():
        assert adoption[key] == expected, key
    manifest = json.loads((cc.ROOT / t.STATE_EXPORT['path']).read_bytes())
    for key, expected in t.MANIFEST_DESCRIPTORS.items():
        assert manifest[key] == expected, key
    assert manifest['metadata']['weights_sha256'] == t.WEIGHTS and manifest['metadata']['group_sha256'] == t.GROUPS
    assert set(manifest) == t.MANIFEST_KEYS and manifest['schema'] == t.STATE_SCHEMA
    # Every pinned descriptor matches the file on disk (bytes and sha256).
    for descriptor in (t.STATE_EXPORT, t.MODEL_BIN, t.STATE_TENSORS, t.SOURCE_CHECKPOINT, t.SOURCE_MANIFEST,
                       t.SOURCE_TENSOR_MANIFEST, t.SOURCE_COMMITMENT, t.MODEL_DEFINITION, t.RESEARCH_PROFILE):
        assert _file(descriptor) == descriptor, descriptor['path']
    assert 'prepared_clone03' not in t.STATE_EXPORT['path'] and t.WEIGHTS in t.STATE_EXPORT['path']


def test_about_twenty_teacher_constant_uses_follow_the_two_collector_constants():
    from tools.splendorust_cycle3_20261206 import common as root
    assert cc.TEACHER == root.TEACHER == t.MODEL_ID == 'cycle2_r0'
    assert cc.WEIGHTS == root.WEIGHTS == t.WEIGHTS
    assert root.EXPORT == cc.ROOT / t.STATE_EXPORT['path'] and root.EXPORT_SHA256 == t.STATE_EXPORT['sha256']
    assert root.RESEARCH_PROFILE == cc.ROOT / t.RESEARCH_PROFILE['path']
    assert root.RESEARCH_PROFILE_SHA256 == t.RESEARCH_PROFILE['sha256']
    assert root.ADOPTION == t.ADOPTION_FILE and root.ADOPTION_SHA256 == t.ADOPTION['sha256']
    # No copied collector module hard-codes a teacher name or weights digest outside common.py.
    for path in sorted(Path(cc.__file__).parent.glob('*.py')):
        if path.name in ('common.py', 'teacher.py'):
            continue
        text = path.read_text(encoding='utf-8')
        for literal in ("'larger_r0'", '"larger_r0"', W0, "'cycle2_r0'", '"cycle2_r0"', t.WEIGHTS):
            assert literal not in text, (path.name, literal)


# ---------------------------------------------------------------- acceptance (real load)

def test_the_exact_adopted_export_loads_through_the_five_steps_in_order(monkeypatch):
    order = []
    for step, name in enumerate(('check_adoption', 'check_item', 'check_manifest', 'load_r2', 'check_loaded'), 1):
        original = getattr(t, name)

        def recorded(*args, _step=step, _original=original, **kwargs):
            order.append(_step)
            return _original(*args, **kwargs)
        monkeypatch.setattr(t, name, recorded)
    calls = []
    model, manifest = t.load_candidate(dict(t.STATE_EXPORT), boundary=lambda: calls.append(1))
    assert order == [1, 2, 3, 4, 5] and len(calls) > 100
    assert manifest == json.loads((cc.ROOT / t.STATE_EXPORT['path']).read_bytes())
    assert manifest['model_id'] == manifest['source_model_id'] == cc.TEACHER and manifest['qualification_only'] is False
    # What the adapters read from the result.
    assert manifest['checkpoint'] == t.MODEL_BIN and manifest['source_checkpoint'] == t.SOURCE_CHECKPOINT
    assert r2.architecture.state_digest(model) == t.WEIGHTS == cc.WEIGHTS
    assert r2.architecture.group_digests(model) == t.GROUPS
    assert model.training is False and all(not part.training for part in model.modules())
    from tools.splendorust_selfplay_pilot_resume2_20261103 import training as service_architecture
    assert service_architecture.state_digest(model) == cc.WEIGHTS  # the service's final-weights check


# ---------------------------------------------------------------- refusals, each at its intended step

@pytest.mark.parametrize('item', WRONG)
def test_every_other_export_is_refused_at_step_2_before_any_load(monkeypatch, item):
    assert _file(item) == item  # a real, intact export manifest
    _no_load(monkeypatch)
    message = _refused_at(2, t.load_candidate, dict(item))
    assert 'Exact adopted cycle2_r0 export manifest descriptor' in message


@pytest.mark.parametrize('item, reason', [
    pytest.param(CLONE, 'model_id == source_model_id == cycle2_r0', id='prepared_clone03_cycle2_r0'),
    pytest.param(LARGER_R0_RES3, 'Exact state-only export schema', id='larger_r0_res3'),
    pytest.param(LARGER_R0_C201, 'model_id == source_model_id == cycle2_r0', id='larger_r0_c201_copy'),
    pytest.param(CYCLE2_R1, 'model_id == source_model_id == cycle2_r0', id='cycle2_r1')])
def test_step_3_alone_also_refuses_every_other_export(item, reason):
    """Defence in depth: were step 2 ever bypassed, the manifest check refuses each wrong model."""
    assert reason in _refused_at(3, t.check_manifest, dict(item))


def test_the_clone_carries_the_cycle2_r0_name_but_larger_r0_bytes():
    manifest = json.loads((cc.ROOT / CLONE['path']).read_bytes())
    assert manifest['model_id'] == 'cycle2_r0' and manifest['source_model_id'] == 'larger_r0'
    assert manifest['qualification_only'] is True and manifest['metadata']['weights_sha256'] == W0


def test_the_clone_that_the_r2_loader_accepts_is_refused_at_step_5():
    """The R2 loader alone accepts the clone (investigation finding); the step-5 digest check refuses it."""
    model, loaded = r2.load_candidate(dict(CLONE))
    assert loaded['model_id'] == 'cycle2_r0' and r2.architecture.state_digest(model) == W0
    assert 'Restored weights digest' in _refused_at(5, t.check_loaded, model, loaded, loaded)


def test_a_byte_identical_copy_of_the_export_at_another_path_is_refused_at_step_2(monkeypatch, tmp_path):
    raw = (cc.ROOT / t.STATE_EXPORT['path']).read_bytes()
    copy = tmp_path / 'elsewhere' / 'checkpoint_manifest.json'
    copy.parent.mkdir()
    copy.write_bytes(raw)
    item = dict(path=str(copy), bytes=len(raw), sha256=hashlib.sha256(copy.read_bytes()).hexdigest())
    assert item['bytes'] == t.STATE_EXPORT['bytes'] and item['sha256'] == t.STATE_EXPORT['sha256']
    _no_load(monkeypatch)
    _refused_at(2, t.load_candidate, item)
    relative = dict(item, path=copy.relative_to(copy.anchor).as_posix())
    _refused_at(2, t.load_candidate, relative)


@pytest.mark.parametrize('tamper', [
    pytest.param(lambda raw: raw.replace(b'"data_teacher":"cycle2_r0"', b'"data_teacher":"cycle2_r1"'),
                 id='data_teacher'),
    pytest.param(lambda raw: raw.replace(t.WEIGHTS.encode(), W0.encode()), id='weights'),
    pytest.param(lambda raw: raw + b'\n', id='trailing_byte'),
    pytest.param(lambda raw: raw[:-1], id='truncated')])
def test_a_tampered_adoption_record_is_refused_at_step_1(monkeypatch, tmp_path, tamper):
    raw = (cc.ROOT / t.ADOPTION['path']).read_bytes()
    changed = tamper(raw)
    assert changed != raw
    copy = tmp_path / 'adoption.json'
    copy.write_bytes(changed)
    monkeypatch.setattr(t, 'ADOPTION_FILE', copy)
    _no_load(monkeypatch)
    assert 'Exact adoption record bytes' in _refused_at(1, t.load_candidate, dict(t.STATE_EXPORT))
    # Step 1 comes first: a wrong item with a tampered record is still a step-1 refusal.
    _refused_at(1, t.load_candidate, dict(CYCLE2_R1))


def test_an_untampered_adoption_copy_passes_step_1(monkeypatch, tmp_path):
    copy = tmp_path / 'adoption.json'
    copy.write_bytes((cc.ROOT / t.ADOPTION['path']).read_bytes())
    monkeypatch.setattr(t, 'ADOPTION_FILE', copy)
    assert t.check_adoption()['working_reference'] == 'cycle2_r0'


def test_collector_constants_that_disagree_with_the_binding_are_refused_at_step_1(monkeypatch):
    monkeypatch.setattr(cc, 'TEACHER', 'larger_r0')
    _no_load(monkeypatch)
    _refused_at(1, t.load_candidate, dict(t.STATE_EXPORT))
    monkeypatch.setattr(cc, 'TEACHER', 'cycle2_r0')
    monkeypatch.setattr(cc, 'WEIGHTS', W0)
    _refused_at(1, t.load_candidate, dict(t.STATE_EXPORT))


@pytest.mark.parametrize('item', [
    pytest.param(dict(t.STATE_EXPORT, bytes=float(t.STATE_EXPORT['bytes'])), id='float_bytes'),
    pytest.param(dict(t.STATE_EXPORT, extra=1), id='extra_key'),
    pytest.param(dict(t.STATE_EXPORT, sha256=t.STATE_EXPORT['sha256'].upper()), id='upper_sha'),
    pytest.param(t.STATE_EXPORT['path'], id='bare_path')])
def test_a_near_miss_descriptor_is_refused_at_step_2(monkeypatch, item):
    _no_load(monkeypatch)
    _refused_at(2, t.load_candidate, item)


def test_step_5_refuses_a_loader_result_other_than_the_checked_manifest(monkeypatch):
    def substituted(item, *, boundary):
        manifest = json.loads((cc.ROOT / item['path']).read_bytes())
        return object(), dict(manifest, model_id='larger_r0')
    monkeypatch.setattr(r2, 'load_candidate', substituted)
    assert 'Loaded manifest equals the checked manifest' in _refused_at(5, t.load_candidate, dict(t.STATE_EXPORT))


def test_errors_raised_by_the_r2_loader_or_a_boundary_propagate_unchanged(monkeypatch):
    stop = TimeoutError('VARIABILITY_INTERNAL_DEADLINE: boundary')

    def stopped(item, *, boundary):
        raise stop
    monkeypatch.setattr(r2, 'load_candidate', stopped)
    with pytest.raises(TimeoutError) as found:
        t.load_candidate(dict(t.STATE_EXPORT))
    assert found.value is stop

    def boundary():
        raise stop
    with pytest.raises(TimeoutError) as found:
        t.load_candidate(dict(t.STATE_EXPORT), boundary=boundary)
    assert found.value is stop
