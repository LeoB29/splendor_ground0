"""Same-play mode stays qualification-only: the scientific cycle-3 route refuses larger_r0, and the bindings
refuse to install outside this package's entry modules. Model-free (no load reaches model.bin)."""
import pytest

from tools.splendorust_cycle3_collection_20261206 import common as cc
from tools.splendorust_cycle3_collection_20261206 import teacher as scientific_teacher
from tools.splendorust_cycle3_qualification_20261206 import binding, same_play_teacher

SAME_PLAY_TEACHER = dict(model_id='larger_r0', weights_sha256=binding.CYCLE2_WEIGHTS,
                         export_manifest=same_play_teacher.EXPORT_MANIFEST)


def test_this_process_is_unbound():
    assert cc.PREP == binding.SCIENTIFIC['PREP'] and cc.OUT == binding.SCIENTIFIC['OUT']
    assert cc.TEACHER == binding.SCIENTIFIC['TEACHER'] and cc.WEIGHTS == binding.SCIENTIFIC['WEIGHTS']


def test_scientific_plan_validation_refuses_the_same_play_teacher():
    plan = dict(collector_schema=cc.SCHEMA, teacher=SAME_PLAY_TEACHER)
    with pytest.raises(ValueError, match='Explicit adopted r0 teacher'):
        cc.validate_plan(plan)


def test_scientific_teacher_loader_refuses_the_cycle2_export_before_loading(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('no load may be reached')
    monkeypatch.setattr(scientific_teacher, 'load_r2', forbidden)
    with pytest.raises(scientific_teacher.TeacherRefusal) as found:
        scientific_teacher.load_candidate(same_play_teacher.EXPORT_MANIFEST)
    assert found.value.step == 2


def test_scientific_adapter_refuses_the_same_play_teacher_before_loading(monkeypatch):
    from tools.splendorust_cycle3_collection_20261206 import adapters
    monkeypatch.setattr(scientific_teacher, 'load_candidate', lambda *a, **k: (_ for _ in ()).throw(AssertionError('loaded')))
    with pytest.raises(ValueError, match='Explicit teacher binding'):
        adapters.initialize(SAME_PLAY_TEACHER, cc.PREP / 'never')


def test_same_play_teacher_refuses_without_binding_and_for_other_items(monkeypatch):
    from tools.splendorust_live4096_resume3_20261123 import checkpoint
    monkeypatch.setattr(checkpoint, 'load_candidate', lambda *a, **k: (_ for _ in ()).throw(AssertionError('loaded')))
    with pytest.raises(same_play_teacher.SamePlayRefusal) as found:
        same_play_teacher.load_candidate(same_play_teacher.EXPORT_MANIFEST)
    assert found.value.step == 1
    monkeypatch.setattr(cc, 'TEACHER', 'larger_r0')
    monkeypatch.setattr(cc, 'WEIGHTS', binding.CYCLE2_WEIGHTS)
    with pytest.raises(same_play_teacher.SamePlayRefusal) as found:
        same_play_teacher.load_candidate(scientific_teacher.STATE_EXPORT)
    assert found.value.step == 2


@pytest.mark.parametrize('spec_name,run_name', [
    ('tools.splendorust_cycle3_qualification_20261206.same_play', 'tools.splendorust_cycle3_qualification_20261206.same_play'),
    ('tools.splendorust_cycle3_collection_20261206.collector', '__main__'),
    ('tools.splendorust_cycle3_qualification_20261206.teacher_identity', '__main__'),
])
def test_same_play_binding_refuses_outside_its_entry(spec_name, run_name):
    with pytest.raises(ValueError):
        binding.install_same_play(spec_name, run_name)
    assert cc.TEACHER == binding.SCIENTIFIC['TEACHER']


def test_output_binding_refuses_outside_entries():
    with pytest.raises(ValueError):
        binding.bind_output_root('tools.splendorust_cycle3_collection_20261206.collector', '__main__')
    assert cc.PREP == binding.SCIENTIFIC['PREP']


def test_same_play_binding_needs_output_binding_first():
    with pytest.raises(ValueError, match='output root first'):
        binding.install_same_play('tools.splendorust_cycle3_qualification_20261206.same_play', '__main__')
    assert cc.TEACHER == binding.SCIENTIFIC['TEACHER']
