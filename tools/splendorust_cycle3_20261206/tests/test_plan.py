"""Cycle-3 global plan: read-only proposal on the real tree, exclusive write on a temporary workspace."""
from copy import deepcopy
import json

import pytest

from tools.splendorust_cycle3_20261206 import common as c, plan as p
from tools.splendorust_cycle3_collection_20261206 import teacher as t

PREP3 = 'outputs/splendorust_cycle3_preparation_20261206_01'


@pytest.fixture(scope='module')
def proposed():
    return p.proposal()


@pytest.fixture(scope='module')
def cycle2():
    return json.loads((c.ROOT / p.CYCLE2_PLAN['path']).read_text(encoding='utf-8'))


def _flat(value, prefix=''):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            out.update(_flat(item, prefix + '.' + key if prefix else key))
        return out
    return {prefix: value}


def _declared_paths():
    paths = []
    for key in p.DIFFERENCES:
        first, *rest = [x.strip() for x in key.split(' / ')]
        prefix = first.rpartition('.')[0]
        paths.append(first)
        paths.extend(prefix + '.' + x if prefix else x for x in rest)
    return paths


def test_the_proposal_validates_and_binds_the_approved_route(proposed):
    assert p.validate_plan(deepcopy(proposed)) == proposed
    assert proposed['teacher'] == p.expected_teacher() and proposed['teacher']['model_id'] == 'cycle2_r0'
    assert proposed['teacher']['weights_sha256'] == t.WEIGHTS == proposed['training']['parent_weights_sha256']
    training = proposed['training']
    assert training['seeds'] == [202612061, 202612062] and training['fit_ids'] == ['cycle3_r0', 'cycle3_r1']
    assert training['recipe']['optimizer_initialization'] == 'fresh' and training['parent'] == 'cycle2_r0'
    assert training['parent_export'] == t.STATE_EXPORT and training['parent_source_checkpoint'] == t.SOURCE_CHECKPOINT
    assert proposed['adoption'] == t.ADOPTION
    approval = proposed['approval']
    assert approval['approved_plan']['sha256'].startswith('c7ed5490') and approval['approved_plan']['words'] == 'ok, approve cycle 3 as written'
    assert approval['approved_plan']['date'] == approval['collection_plan_go']['date'] == '2026-12-06'
    assert approval['collection_plan_go']['words'] == 'Yes, go'
    assert approval['design_note'] == c.artifact(c.ROOT / p.DESIGN_NOTE)
    assert approval['adoption_authorizes_new_collection'] is False
    assert approval['approved_text_verified_at_build'] is True
    assert approval['approved_plan'] == dict(p.APPROVED_PLAN, words=p.APPROVAL_WORDS, date='2026-12-06',
                                             given='check-overhead session, relayed and confirmed in its transcript')
    assert approval['approved_plan']['path'] == PREP3 + '/approval/cycle3_plan_approved_c7ed5490.md'
    assert c.artifact(c.ROOT / approval['approved_plan']['path']) == p.APPROVED_PLAN
    assert {k: approval['approved_plan'][k] for k in ('path', 'bytes', 'sha256')} == dict(
        path=PREP3 + '/approval/cycle3_plan_approved_c7ed5490.md', bytes=18810,
        sha256='c7ed5490dbf8e06c6953e759b25828c6ecdb6b5951db24f3d6fbe4e1a266f6e1')
    record = approval['decision_record']
    assert {k: record[k] for k in ('path', 'bytes', 'sha256')} == c.artifact(c.ROOT / p.STRATEGY)
    assert record['date'] == '2026-12-06' and 'only approved_plan is the approval' in record['role']
    assert proposed['assessment']['bootstrap_seed'] == 202612063 and 202612063 not in training['seeds']


def test_only_immutable_inputs_are_reverified_by_every_stage(proposed):
    paths = [x['path'] for x in proposed['source_inputs']]
    assert paths == ['docs/engineering/future_training_rules_20261021.md', 'tools/future_training_rules_20261021.py',
                     'tools/splendorust_live4096_20261120/sequential.py', p.APPROVED_PLAN['path']]
    assert p.STRATEGY not in paths and p.DESIGN_NOTE not in paths
    assert proposed['source_inputs'][-1] == p.APPROVED_PLAN


def test_the_approved_bytes_are_required_at_build(monkeypatch):
    monkeypatch.setattr(p, 'APPROVED_PLAN', dict(p.APPROVED_PLAN, sha256='0' * 64))
    with pytest.raises(ValueError, match='Exact approved cycle-3 plan bytes'):
        p.proposal()


def test_the_corrected_rules_identity_is_cycle2s(proposed, cycle2):
    from tools import future_training_rules_20261021 as guard
    assert proposed['identity'] == cycle2['identity'] == dict(
        ruleset_id=guard.RULESET_ID, catalogue_sha256=guard.CATALOGUE_SHA256, turn_contract=guard.TURN_CONTRACT,
        origin='generated_under_declared_rules')


def test_every_difference_from_cycle2_is_declared_and_every_declaration_is_a_difference(proposed, cycle2):
    ours, theirs = _flat(proposed), _flat(cycle2)
    differing = {k for k in set(ours) | set(theirs) if ours.get(k, KeyError) != theirs.get(k, KeyError)}
    declared = _declared_paths()
    undeclared = {k for k in differing if not any(k == d or k.startswith(d + '.') for d in declared)}
    assert undeclared == {'no_automatic_third_cycle'}  # removed; 'no_automatic_fourth_cycle' replaces it
    stale = [d for d in declared if not any(k == d or k.startswith(d + '.') for k in differing)]
    assert stale == []
    assert proposed['training']['recipe'] == cycle2['training']['recipe'] == p.RECIPE
    assert proposed['limits'] == cycle2['limits']
    assert proposed['limits']['total_seconds'] == 21 * 86400 and proposed['limits']['model_seconds'] == 19 * 86400


@pytest.mark.parametrize('teacher', [
    'larger_r0_same_play', 'qualification_clone', 'other_weights', 'other_search', 'missing'])
def test_any_teacher_but_the_exact_cycle2_r0_binding_is_refused_first(proposed, cycle2, teacher):
    plan = deepcopy(proposed)
    if teacher == 'larger_r0_same_play':
        plan['teacher'] = deepcopy(cycle2['teacher'])
    elif teacher == 'qualification_clone':
        plan['teacher']['export_manifest'] = dict(plan['teacher']['export_manifest'], path=PREP3 + '/qualification/teacher.json')
    elif teacher == 'other_weights':
        plan['teacher']['weights_sha256'] = '0' * 64
    elif teacher == 'other_search':
        plan['teacher']['simulations'] = 256
    else:
        del plan['teacher']
    plan['schema'] = 'broken'  # the teacher check fires before any other check
    with pytest.raises(ValueError, match='Exact adopted cycle2_r0 teacher binding'):
        p.validate_plan(plan)


@pytest.mark.parametrize('change, message', [
    (lambda x: x['training'].__setitem__('seeds', [202611071, 202611072]), 'Fixed two-seed'),
    (lambda x: x['training']['recipe'].__setitem__('optimizer_initialization', 'resume'), 'Fixed two-seed'),
    (lambda x: x['training'].__setitem__('parent_weights_sha256', '1' * 64), 'Fixed two-seed'),
    (lambda x: x['assessment'].__setitem__('bootstrap_seed', 202611251), 'New cycle-3 assessment bootstrap seed'),
    (lambda x: x['approval'].__setitem__('approved_text_verified_at_build', False), 'Explicit cycle-3 approval'),
    (lambda x: x['approval']['approved_plan'].__setitem__('path', 'docs/strategy/splendorust_third_learning_cycle_20261204.md'),
     'Explicit cycle-3 approval'),
    (lambda x: x['live'].__setitem__('reference', 'larger_r0'), 'Fixed live test'),
    (lambda x: x['live'].__setitem__('seed_domain', 'splendorust_cycle2_live_20261125_v1'), 'Fixed live test'),
    (lambda x: x['collection'].__setitem__('seed_domain', 'other'), 'Fixed fresh collection'),
    (lambda x: x['limits'].__setitem__('total_seconds', 22 * 86400), '21-day overall'),
    (lambda x: x['identity'].__setitem__('catalogue_sha256', '2' * 64), 'Corrected-rules identity'),
    (lambda x: x['approval']['collection_plan_go'].__setitem__('words', 'go'), 'Explicit cycle-3 approval'),
    (lambda x: x['approval'].__setitem__('adoption_authorizes_new_collection', True), 'Explicit cycle-3 approval'),
    (lambda x: x.__setitem__('no_automatic_fourth_cycle', False), 'No automatic continuation'),
])
def test_other_plan_changes_are_refused(proposed, change, message):
    plan = deepcopy(proposed)
    change(plan)
    with pytest.raises(ValueError, match=message):
        p.validate_plan(plan)


def test_write_is_exclusive_on_a_temporary_workspace(tmp_path, monkeypatch, proposed):
    root = tmp_path / 'ws'
    root.mkdir()
    prep = root / PREP3
    monkeypatch.setattr(c, 'ROOT', root)
    monkeypatch.setattr(c, 'PREP', prep)
    monkeypatch.setattr(c, 'OUT', prep / 'cycle')
    monkeypatch.setattr(c, 'PLAN', prep / 'cycle' / 'plan.json')
    monkeypatch.setattr(p, 'proposal', lambda: deepcopy(proposed))
    item = p.write()
    assert item == c.artifact(c.PLAN) and item['path'] == PREP3 + '/cycle/plan.json'
    assert c.read(c.PLAN) == proposed
    before = c.PLAN.read_bytes()
    with pytest.raises(ValueError, match='The cycle-3 plan is written once'):
        p.write()
    assert c.PLAN.read_bytes() == before


def test_the_real_plan_path_is_the_prepared_cycle_folder():
    assert c.PLAN.relative_to(c.ROOT).as_posix() == PREP3 + '/cycle/plan.json'


def test_cli_usage():
    assert p.main(['bogus']) == 2
