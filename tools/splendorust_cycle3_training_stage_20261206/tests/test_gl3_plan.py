"""D3 (TR3 validate_plan on the real plan and implementation plan), D4 (fit identity and dimensions), D5 (order key),
and the parent constants against the plan, C3 teacher.py, R3 common and the small parent JSON records."""
from copy import deepcopy
import hashlib
import json

import pytest

from tools.splendorust_cycle3_training_stage_20261206 import bridge, same_training
from conftest import REAL

MUTATIONS = [
    ('schema', None, 'cycle2_plan_v1'),
    ('study_id', None, 'splendorust_cycle2_20261125_v1'),
    ('identity', 'catalogue_sha256', '0' * 64),
    ('identity', 'ruleset_id', 'splendor_base_rules_v0'),
    ('teacher', 'model_id', 'larger_r0'),
    ('teacher', 'weights_sha256', bridge.OLD_WEIGHTS),
    ('teacher', 'source_checkpoint', {}),
    ('training', 'fit_ids', ['cycle2_r0', 'cycle2_r1']),
    ('training', 'seeds', [202611071, 202611072]),
    ('training', 'recipe', 'FIRST_KEY'),
    ('training', 'games', 4096.0),
    ('training', 'parent', 'larger_r0'),
    ('training', 'parent_weights_sha256', bridge.OLD_WEIGHTS),
    ('training', 'parent_source_checkpoint', {}),
    ('training', 'parent_export', {}),
    ('training', 'initialization', 'adopted_larger_r0_model_only_fresh_AdamW_and_seeded_RNG'),
    ('training', 'checkpoint_selection', True),
    ('training', 'best_seed_selection', 0),
    ('training', 'refit_after_assessment', True),
    ('assessment', 'bootstrap_seed', 202611251),
    ('assessment', 'bootstrap_seed', True),
    ('assessment', 'bootstrap_draws', 19999),
    ('assessment', 'models', ['larger_r0', 'cycle3_r0', 'cycle3_r1', 'EF8A_anchor']),
    ('assessment', 'models', ['cycle3_r0', 'cycle3_r1', 'EF8A_anchor']),
    ('permanent_anchor', 'sha256', '0' * 64),
    ('adoption', 'sha256', '0' * 64),
    ('source_inputs', None, []),
]


def mutate(plan, section, key, value):
    if key is None:
        plan[section] = value
    elif value == 'FIRST_KEY':
        recipe = plan[section][key]
        first = sorted(recipe)[0]
        recipe[first] = [recipe[first]]
    else:
        plan[section][key] = value
    return plan


# ---------------------------------------------------------------- D3

def test_validate_plan_accepts_the_real_plan_and_implementation_plan(tr3, plan, implementation_text):
    assert tr3.common.validate_plan(plan) is plan
    implementation = json.loads(implementation_text)
    assert tr3.common.validate_plan(implementation) is implementation
    for key in ('identity', 'teacher', 'training', 'assessment', 'permanent_anchor', 'adoption', 'study_id', 'schema'):
        if isinstance(plan[key], dict):  # effective_plan keeps every scientific key; the C3 plan adds capture fields
            assert {k: implementation[key][k] for k in plan[key]} == plan[key], key
        else:
            assert implementation[key] == plan[key], key


@pytest.mark.parametrize('section,key,value', MUTATIONS, ids=[f'{s}.{k}={str(v)[:12]}' for s, k, v in MUTATIONS])
def test_validate_plan_refuses_one_field_mutation_of_the_plan(tr3, plan, section, key, value):
    with pytest.raises((ValueError, KeyError, TypeError)):
        tr3.common.validate_plan(mutate(plan, section, key, value))


@pytest.mark.parametrize('section,key,value', MUTATIONS[::3], ids=[f'{s}.{k}' for s, k, _ in MUTATIONS[::3]])
def test_validate_plan_refuses_one_field_mutation_of_the_implementation_plan(tr3, implementation_text, section, key, value):
    with pytest.raises((ValueError, KeyError, TypeError)):
        tr3.common.validate_plan(mutate(json.loads(implementation_text), section, key, value))


def test_plan_binds_the_tr3_parent_constants(tr3, plan):
    c = tr3.common
    assert plan['teacher']['source_checkpoint'] == plan['training']['parent_source_checkpoint'] == c.PARENT_CHECKPOINT
    assert plan['teacher']['export_manifest'] == plan['training']['parent_export'] == c.PARENT_EXPORT
    assert plan['adoption'] == c.ADOPTION and plan['assessment']['bootstrap_seed'] == c.BOOTSTRAP_SEED == 202612063
    assert plan['training']['initialization'] == c.INITIALIZATION == bridge.INITIALIZATION
    assert (c.STUDY, c.FIT_IDS, c.SEEDS) == ('splendorust_cycle3_20261206_v1', ('cycle3_r0', 'cycle3_r1'), (202612061, 202612062))
    assert (c.OUTPUT, c.PREPARATION) == (bridge.TRAINER_OUTPUT, bridge.TRAINER_PREPARATION)


def test_parent_constants_agree_with_c3_teacher_and_r3_common(tr3):
    from tools.splendorust_cycle3_collection_20261206 import teacher
    from tools.splendorust_cycle3_20261206 import common as r3
    c = tr3.common
    assert c.PARENT_MODEL == teacher.MODEL_ID == r3.TEACHER == 'cycle2_r0'
    assert c.PARENT_WEIGHTS == teacher.WEIGHTS == r3.WEIGHTS == bridge.PARENT_WEIGHTS
    assert c.PARENT_EXPORT == teacher.STATE_EXPORT and c.PARENT_EXPORT['sha256'] == r3.EXPORT_SHA256
    assert c.PARENT_CHECKPOINT == teacher.SOURCE_CHECKPOINT and c.PARENT_MANIFEST == teacher.SOURCE_MANIFEST
    assert c.PARENT_COMMITMENT == teacher.SOURCE_COMMITMENT
    assert c.ADOPTION == teacher.ADOPTION and c.ADOPTION['sha256'] == r3.ADOPTION_SHA256
    assert c.IDENTITY == r3.IDENTITY and c.EF8A_ANCHOR == r3.ANCHOR_SHA
    assert c.PARENT_LINEAGE['fitted_from'] == dict(model_id='larger_r0', weights_sha256=bridge.OLD_WEIGHTS)


def test_small_parent_json_records_match_their_descriptors(tr3):
    """Only the four small JSON records (never the 57 MB checkpoint.pt: D14, after)."""
    c = tr3.common
    loaded = {}
    for name in ('PARENT_MANIFEST', 'PARENT_EXPORT', 'PARENT_COMMITMENT', 'ADOPTION'):
        item = getattr(c, name)
        raw = (REAL / item['path']).read_bytes()
        assert (len(raw), hashlib.sha256(raw).hexdigest()) == (item['bytes'], item['sha256']), name
        loaded[name] = json.loads(raw)
    manifest = loaded['PARENT_MANIFEST']['metadata']
    assert (manifest['fit_id'], manifest['weights_sha256'], manifest['checkpoint_step']) == ('cycle2_r0', c.PARENT_WEIGHTS, 7111)
    commitment = loaded['PARENT_COMMITMENT']
    assert commitment['status'] == 'both_fixed_models_committed'
    first = commitment['models'][0]
    assert (first['id'], first['weights_sha256'], first['checkpoint']) == ('cycle2_r0', c.PARENT_WEIGHTS, c.PARENT_MANIFEST)
    assert loaded['ADOPTION']['designated_candidate'] == 'cycle2_r0'


# ---------------------------------------------------------------- D4

@pytest.mark.parametrize('fit_id,repetition,seed', [('cycle3_r0', 0, 202612061), ('cycle3_r1', 1, 202612062)])
def test_fit_identity(tr3, fit_id, repetition, seed):
    assert tr3.common.fit_identity(fit_id) == dict(fit_id=fit_id, repetition=repetition, seed=seed)


@pytest.mark.parametrize('bad', ['cycle2_r0', 'cycle2_r1', 'cycle3_r2', 'larger_r0', None])
def test_fit_identity_refuses_other_fit_ids(tr3, bad):
    with pytest.raises(ValueError):
        tr3.common.fit_identity(bad)


@pytest.mark.parametrize('n,steps,last,retained', [(1, 1, 1, [0, 1]), (31, 1, 31, [0, 1]), (32, 1, 32, [0, 1]),
                                                   (33, 2, 1, [0, 1, 2]), (64, 2, 32, [0, 1, 2]), (65, 3, 1, [0, 2, 3]),
                                                   (227203, 7101, 3, [0, 7100, 7101])])
def test_dimensions_and_batches(tr3, n, steps, last, retained):
    dims = tr3.common.dimensions(n)
    assert dims == dict(rows=n, steps=steps, final_batch=last, retained_steps=retained)
    batches = list(tr3.fit.batches(list(range(n))))
    assert len(batches) == steps and len(batches[-1]) == last and all(len(b) == 32 for b in batches[:-1])
    assert [x for batch in batches for x in batch] == list(range(n))


@pytest.mark.parametrize('bad', [True, False, 0, -1, 1., '32', 4096 * 2000 + 1, None])
def test_strict_dimensions(tr3, bad):
    with pytest.raises(ValueError):
        tr3.common.dimensions(bad)


# ---------------------------------------------------------------- D5

def example(i, game=0):
    return dict(tokens=[float(i % 4)] * 1488, policy=[1.] + [0.] * 80, mask=[True] + [False] * 80, ply=i, actor=0,
                canonical_players=[0, 1], observer_sha256='a' * 64, row_sha256=hashlib.sha256(str(i).encode()).hexdigest(),
                root_input_sha256='b' * 64, value=[1., -1.], root_q_win_credit=.75, game_index=game, split='engineering',
                source_move=dict(path='synthetic/move.json', bytes=1, sha256='c' * 64))


@pytest.fixture
def order_workspace(tr3, tmp_path, monkeypatch):
    monkeypatch.setattr(tr3.common, 'ROOT', tmp_path)
    return tmp_path / tr3.common.PREPARATION


def test_order_key_uses_the_cycle3_study_and_seed(tr3, order_workspace):
    c = tr3.common
    rows = [example(i, game=i // 4) for i in range(67)]
    first, item = tr3.fit.prepare_order(rows, 'cycle3_r0', order_workspace / 'order0')
    again, _ = tr3.fit.prepare_order(deepcopy(rows), 'cycle3_r0', order_workspace / 'order0_repeat')
    other, _ = tr3.fit.prepare_order(rows, 'cycle3_r1', order_workspace / 'order1')
    assert first == again and sorted(first) == list(range(67)) and other != first
    restored, meta = tr3.fit.load_order(item, rows, 'cycle3_r0')
    assert restored == first and meta['steps'] == 3
    with same_training.cycle2_constants(c):
        old, _ = tr3.fit.prepare_order(rows, 'cycle2_r0', order_workspace / 'order_cycle2')
        with pytest.raises(ValueError):
            tr3.fit.load_order(item, rows, 'cycle2_r0')
    assert c.STUDY == 'splendorust_cycle3_20261206_v1' and c.FIT_IDS == ('cycle3_r0', 'cycle3_r1')
    assert sorted(old) == list(range(67)) and old != first


def test_cycle2_constants_harness_restores_tr3(tr3):
    c = tr3.common
    before = {k: getattr(c, k) for k in same_training.CYCLE2}
    with pytest.raises(RuntimeError):
        with same_training.cycle2_constants(c):
            assert c.STUDY == 'splendorust_cycle2_20261125_v1' and c.SEEDS == (202611071, 202611072)
            raise RuntimeError('leave the harness')
    assert {k: getattr(c, k) for k in same_training.CYCLE2} == before
