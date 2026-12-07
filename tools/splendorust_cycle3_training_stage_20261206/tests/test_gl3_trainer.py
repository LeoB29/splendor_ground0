"""D11 (worker guards), D12 (seal), D13 (TR2's tests, under the same declared edits) and D15 (offline helpers).

TR2 has no tests of its own; its source package tools/splendorust_cycle2_training_20261125_v3 carries the synthetic
test suite (tests/test_training.py) that TR2's bytes were proven against. These are those tests, re-pointed exactly as
the bridge re-points the code: cycle-3 fit ids, seeds and study; the cycle2_r0 parent and reference; the R3 executor in
place of execution_v4; C3 in place of the v3 collector; the real P3/cycle/plan.json in place of the cycle-2 proposal.
Model-free only (no torch except where marked "after"); TR3 is the session render in a temporary root.
"""
from copy import deepcopy
import ast
import hashlib
import struct
from types import SimpleNamespace

import pytest

from tools.splendorust_cycle3_20261206 import execution as r3x
from tools.splendorust_cycle3_training_stage_20261206 import bridge
from conftest import after

c = corpus = fit = offline = seal = worker = qualification = None


@pytest.fixture(autouse=True)
def tr3_modules(tr3):
    globals().update(c=tr3.common, corpus=tr3.corpus, fit=tr3.fit, offline=tr3.offline, seal=tr3.seal,
                     worker=tr3.worker, qualification=tr3.qualification)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'ROOT', tmp_path)
    monkeypatch.setattr(corpus.source.c, 'ROOT', tmp_path)
    monkeypatch.setattr(corpus.source.c, 'PREP', tmp_path / c.PREPARATION)
    monkeypatch.setattr(corpus.source.c, 'OUT', tmp_path / c.OUTPUT)
    return tmp_path / c.PREPARATION


def example(i=0, *, game=0, split='engineering', actor=0):
    return dict(tokens=[float(i % 4)] * 1488, policy=[1.] + [0.] * 80, mask=[True] + [False] * 80,
                ply=i, actor=actor, canonical_players=[actor, 1 - actor], observer_sha256='a' * 64,
                row_sha256=hashlib.sha256(str(i).encode()).hexdigest(), root_input_sha256='b' * 64,
                value=[1., -1.], root_q_win_credit=.75, game_index=game, split=split,
                source_move=dict(path='synthetic/move.json', bytes=1, sha256='c' * 64))


# ---------------------------------------------------------------- D13: order, metadata, index, cache

def test_order_all_records_once_no_targets(workspace):
    rows = [example(i, game=i // 4) for i in range(67)]
    one, item = fit.prepare_order(rows, 'cycle3_r0', workspace / 'order0')
    restored, meta = fit.load_order(item, rows, 'cycle3_r0')
    assert restored == one and sorted(one) == list(range(67)) and meta['steps'] == 3
    changed = deepcopy(rows)
    for x in changed:
        x['value'] = [-1., 1.]
        x['root_q_win_credit'] = .01
    two, _ = fit.prepare_order(changed, 'cycle3_r0', workspace / 'order_repeat')
    other, _ = fit.prepare_order(rows, 'cycle3_r1', workspace / 'order1')
    assert two == one and other != one
    with pytest.raises(ValueError):
        fit.load_order(item, rows, 'cycle3_r1')
    rows[0]['row_sha256'] = 'd' * 64
    with pytest.raises(ValueError):
        fit.load_order(item, rows, 'cycle3_r0')


def test_order_rejects_duplicates(workspace):
    with pytest.raises(ValueError):
        fit.prepare_order([example(), example()], 'cycle3_r0', workspace / 'duplicate')


def test_order_authenticates_bytes(workspace):
    rows = [example(i) for i in range(33)]
    _, item = fit.prepare_order(rows, 'cycle3_r0', workspace / 'order')
    descriptor = c.read_bound(item)['order']
    c.resolve(descriptor).write_bytes(b'\0' * descriptor['bytes'])
    with pytest.raises(ValueError):
        fit.load_order(item, rows, 'cycle3_r0')


def metadata_fixture(plan, workspace, n=33):
    cache = c.save(workspace / 'cache.json', {})
    order = c.save(workspace / 'order.json', {})
    meta = fit.metadata(plan, 'cycle3_r0', cache, order, n)
    return dict(meta, checkpoint_step=meta['steps'], record_presentations=n, weights_sha256='d' * 64, group_sha256={})


def test_dynamic_checkpoint_metadata(plan, workspace):
    meta = metadata_fixture(plan, workspace)
    assert fit.validate_metadata(meta) == meta and meta['steps'] == 2
    assert meta['initialization'] == c.INITIALIZATION and meta['parent_weights_sha256'] == c.PARENT_WEIGHTS
    assert meta['study_id'] == c.STUDY and meta['seed'] == 202612061 and meta['parent_checkpoint'] == c.PARENT_CHECKPOINT


@pytest.mark.parametrize('key,value', [('steps', 7101), ('rows', True), ('checkpoint_step', 1.5), ('record_presentations', 32),
                                       ('qualification_only', 0), ('parent_weights_sha256', '0' * 64),
                                       ('parent_weights_sha256', bridge.OLD_WEIGHTS), ('checkpoint_selection', True),
                                       ('seed', 202612062), ('seed', 202611071), ('scope', 'policy'),
                                       ('catalogue_sha256', 'old'), ('study_id', 'splendorust_cycle2_20261125_v1'),
                                       ('initialization', 'adopted_larger_r0_model_only_fresh_AdamW_and_seeded_RNG')])
def test_metadata_rejections(plan, workspace, key, value):
    meta = metadata_fixture(plan, workspace)
    meta[key] = value
    with pytest.raises((ValueError, TypeError, KeyError)):
        fit.validate_metadata(meta)


def test_index_mixed_target_actor_and_source():
    x = example(actor=1)
    spec = dict(game_id='synthetic', game_index=0, split='engineering')
    row = corpus.index_row(x, spec)
    assert row['canonical_players'] == [1, 0] and row['root_q_source'] == x['source_move']
    expected = (1 + .837 * .5) / 1.837
    assert row['value'] == [expected, -expected] and row['terminal_value'] == [1., -1.]


@pytest.mark.parametrize('bad', [-.1, 1.1, float('nan'), True])
def test_mixed_target_rejects_invalid_q(bad):
    x = example()
    x['root_q_win_credit'] = bad
    with pytest.raises(ValueError):
        corpus.index_row(x, dict(game_id='s', game_index=0, split='engineering'))


def synthetic_cache(workspace, monkeypatch):
    specs = corpus.schedule.engineering()
    entries = []
    loaded = {}
    for j, spec in enumerate(specs):
        descriptor = c.save(workspace / 'sources' / f'{j}.json', {'synthetic': True})
        entries.append(dict(spec=spec, document=descriptor))
        examples = [example(i + j * 10, game=spec['game_index']) for i in range(3)]
        loaded[spec['game_id']] = dict(examples=examples, exclusions={}, plies=3)
    monkeypatch.setattr(corpus.source, 'load_game', lambda document, spec, **kw: loaded[spec['game_id']])
    return qualification.engineering_cache(entries, workspace / 'cache'), entries


def test_engineering_games_are_the_c3_ones():
    specs = corpus.schedule.engineering()
    assert [s['game_id'] for s in specs] == [f'engineering_{i:04d}' for i in range(4)]
    assert all(s['split'] == 'engineering' for s in specs)


@after('torch: Dataset.collate builds torch tensors')
def test_production_writer_mmap_index_batch(workspace, monkeypatch):
    dataset, _ = synthetic_cache(workspace, monkeypatch)
    assert len(dataset) == 12 and dataset.role == 'engineering'
    batch = dataset.collate([0, 5, 11])
    assert tuple(batch['tokens'].shape) == (3, 31, 48) and tuple(batch['value'].shape) == (3, 2)
    assert batch['weights'].tolist() == [1., 1., 1.]
    assert batch['value'].sum(dim=1).tolist() == [0., 0., 0.]
    assert dataset[5]['value'] == dataset.index[5]['value']


def test_production_cache_index_without_torch(workspace, monkeypatch):
    dataset, entries = synthetic_cache(workspace, monkeypatch)
    assert len(dataset) == 12 and dataset.role == 'engineering' and dataset.manifest['qualification_only'] is True
    assert dataset.manifest['teacher_weights_sha256'] == c.PARENT_WEIGHTS
    assert dataset[5]['value'] == dataset.index[5]['value']


def test_production_cache_corruption_rejected(workspace, monkeypatch):
    dataset, _ = synthetic_cache(workspace, monkeypatch)
    manifest = c.read_bound(dataset.acceptance)['manifest']
    path = c.resolve(dataset.manifest['arrays']['tokens'])
    del dataset
    with path.open('r+b') as stream:
        stream.write(struct.pack('<f', .5))
    with pytest.raises(ValueError):
        corpus.open_cache(manifest)


@pytest.mark.parametrize('field,value', [('role', 'train'), ('teacher_weights_sha256', 'x'),
                                         ('teacher_weights_sha256', bridge.OLD_WEIGHTS), ('catalogue_sha256', 'old'),
                                         ('rows', 0), ('commitment', {})])
def test_cache_identity_mismatch(workspace, monkeypatch, field, value):
    dataset, _ = synthetic_cache(workspace, monkeypatch)
    manifest = deepcopy(dataset.manifest)
    manifest[field] = value
    item = c.save(workspace / 'altered.json', manifest)
    with pytest.raises(ValueError):
        corpus.open_cache(item)


def test_assessment_refuses_before_manifest_read(monkeypatch):
    monkeypatch.setattr(c, 'read_bound', lambda *a, **k: pytest.fail('Sealed assessment was read'))
    with pytest.raises(ValueError):
        corpus.collection_manifest({}, 'assessment')


# ---------------------------------------------------------------- D12 / D13: seal, executions, commitment

def test_fake_release_and_commit_fingerprint(workspace):
    item = c.save(workspace / 'commitment.json', {'fixed': True})
    fake = seal.Release(item, c.digest({'fixed': True}), object())
    with pytest.raises(ValueError):
        seal.require_release(fake)
    valid = seal.Release(item, c.digest({'fixed': True}), seal._TOKEN)
    assert seal.require_release(valid) is valid
    c.resolve(item).write_text('{"fixed":false}\n')
    with pytest.raises(ValueError):
        seal.require_release(valid)


def execution_fixture(workspace, monkeypatch, mode='fit_r0'):
    inner = c.save(workspace / 'fit.json', {'status': 'complete'})
    request = c.save(workspace / 'request.json', {'component': 'training', 'mode': mode})
    receipt = c.save(workspace / 'exit.json', {'request': request})
    seen = []
    monkeypatch.setattr(r3x, 'validate_exit', lambda value: (seen.append(value) or {'payload': {'result': inner}}))
    return inner, receipt, seen


def test_exit_projects_outer_without_rewriting(workspace, monkeypatch):
    inner, receipt, seen = execution_fixture(workspace, monkeypatch)
    before = c.read_bound(receipt)
    result = seal.validate_execution(receipt, inner, mode='fit_r0')
    assert len(seen) == 1 and result == before == c.read_bound(receipt)


def test_exit_exact_input_binding(workspace, monkeypatch):
    inner, receipt, _ = execution_fixture(workspace, monkeypatch)
    with pytest.raises(KeyError):
        seal.validate_execution(receipt, inner, mode='fit_r0', expected_inputs={'cache_acceptance': inner})


@pytest.mark.parametrize('violation', ['inner', 'mode', 'validator_failure'])
def test_exit_projection_rejects_substitution(workspace, monkeypatch, violation):
    inner, receipt, _ = execution_fixture(workspace, monkeypatch)
    if violation == 'inner':
        inner = c.save(workspace / 'different.json', {})
    if violation == 'validator_failure':
        def fail(_):
            raise ValueError('No real successful owned exit')
        monkeypatch.setattr(r3x, 'validate_exit', fail)
    with pytest.raises(ValueError):
        seal.validate_execution(receipt, inner, mode='fit_r1' if violation == 'mode' else 'fit_r0')


@pytest.mark.parametrize('records', [[], [{'fit_id': 'cycle3_r0'}], [{'fit_id': 'cycle3_r1'}, {'fit_id': 'cycle3_r0'}],
                                     [{'fit_id': 'cycle2_r0'}, {'fit_id': 'cycle2_r1'}]])
def test_cannot_unlock_without_both_fixed_models(plan, workspace, records):
    with pytest.raises(ValueError):
        seal.commit(plan, records, workspace / 'commit')


def commitment_fixture(plan, workspace, monkeypatch, teacher=None):
    native = {}
    records = []
    source_manifest = c.save(workspace / 'training_manifest.json', {'metadata_only': True})
    assessment_manifest = c.save(workspace / 'sealed_assessment_manifest.json', {'must_stay_sealed': True})
    accepted = c.save(workspace / 'collection_acceptance.json', dict(
        status='accepted_cycle2_collection', teacher=teacher or plan['teacher'], training_manifest=source_manifest,
        assessment_manifest=assessment_manifest, plan=c.save(workspace / 'collection_plan.json', {}),
        schedule=c.save(workspace / 'schedule.json', {})))
    request = c.save(workspace / 'collection_request.json', dict(component='collection', mode='acceptance'))
    exit_item = c.save(workspace / 'collection_exit.json', dict(request=request, synthetic_native_id='collection'))
    native['collection'] = {'payload': {'result': accepted}}
    cache_manifest = c.save(workspace / 'cache_manifest.json', dict(
        schema='cycle2_cache_v1', role='train', qualification_only=False, collection_acceptance=accepted,
        collection_acceptance_exit=exit_item, source_manifest=source_manifest))
    cache = c.save(workspace / 'cache.json', dict(schema='cycle2_cache_acceptance_v1', status='independently_verified',
                                                  role='train', manifest=cache_manifest))
    order = c.save(workspace / 'order.json', {})
    for j, fit_id in enumerate(c.FIT_IDS):
        place = workspace / fit_id
        meta = dict(fit.metadata(plan, fit_id, cache, order, 33), checkpoint_step=2, record_presentations=33,
                    weights_sha256=str(j + 1) * 64, group_sha256={})
        checkpoint = c.save(place / 'checkpoint.json', {'fixture': 'tensor bits'})
        tensors = c.save(place / 'tensors.json', {})
        endpoint = c.save(place / 'endpoint.json', dict(metadata=meta, checkpoint=checkpoint, tensor_manifest=tensors))
        replay = c.save(place / 'replay.json', {'fixture': 'exact replay'})
        result = c.save(place / 'fit_result.json', dict(
            schema='cycle2_fit_result_v1', status='fit_complete', fit_id=fit_id, endpoint=endpoint, replay=replay,
            corpus_acceptance=cache, parent_weights_sha256=c.PARENT_WEIGHTS))
        proof = c.save(place / 'fit_audit.json', dict(
            schema='cycle2_fit_audit_v1', status='passed', result=result, fit_id=fit_id, endpoint=endpoint,
            final_update_exact=True, all_update_sources_checked=True, all_saved_tensor_bits_checked=True,
            corpus_acceptance=cache))
        exits = {}
        for role, inner, inputs in [('fit', result, {'cache_acceptance': cache}),
                                    ('audit', proof, {'cache_acceptance': cache, 'fit_result': result})]:
            mode = ('fit_' if role == 'fit' else 'fit_audit_') + fit_id[-2:]
            request = c.save(place / (role + '_request.json'), dict(component='training', mode=mode, inputs=inputs))
            observed = {'request': request, 'synthetic_native_id': f'{fit_id}_{role}'}
            native[observed['synthetic_native_id']] = {'payload': {'result': inner}}
            exits[role] = c.save(place / (role + '_exit.json'), observed)
        records.append(dict(fit_id=fit_id, fit_result=result, fit_audit=proof, fit_exit=exits['fit'], audit_exit=exits['audit']))
    monkeypatch.setattr(r3x, 'validate_exit', lambda receipt: native[receipt['synthetic_native_id']])
    return records


def test_both_endpoints_and_native_projections_unlock_once(plan, workspace, monkeypatch):
    records = commitment_fixture(plan, workspace, monkeypatch)
    item = seal.commit(plan, records, workspace / 'commit')
    committed = seal.validate_commitment(item)
    assert committed['parent_lineage'] == c.PARENT_LINEAGE and committed['study_id'] == c.STUDY
    assert [m['id'] for m in committed['models']] == ['cycle3_r0', 'cycle3_r1']
    assert [m['seed'] for m in committed['models']] == [202612061, 202612062]
    release = seal.acquire_release(item)
    opened = seal.mark_opened(release)
    assert c.read_bound(opened)['both_models_fixed'] is True
    assert seal.mark_opened(release) == opened
    with pytest.raises(ValueError):
        seal.commit(plan, records, workspace / 'late_commit')


def test_commitment_refuses_another_parent_lineage(plan, workspace, monkeypatch):
    records = commitment_fixture(plan, workspace, monkeypatch)
    item = seal.commit(plan, records, workspace / 'commit')
    value = c.read_bound(item)
    value['parent_lineage'] = dict(value['parent_lineage'], model_id='larger_r0')
    forged = c.save(workspace / 'forged' / 'all_models_committed.json', value)
    with pytest.raises(ValueError):
        seal.validate_commitment(forged)


def test_commit_binds_population_without_opening_sealed_bytes(plan, workspace, monkeypatch):
    records = commitment_fixture(plan, workspace, monkeypatch)
    original = c.read_bound
    opened = []

    def checked(item, *args, **kwargs):
        opened.append(item['path'])
        assert not item['path'].endswith('sealed_assessment_manifest.json')
        return original(item, *args, **kwargs)
    monkeypatch.setattr(c, 'read_bound', checked)
    item = seal.commit(plan, records, workspace / 'commit')
    release = seal.acquire_release(item)
    population = original(item)['sealed_population']
    assert population['assessment_manifest']['path'].endswith('sealed_assessment_manifest.json')
    assert release.commitment == item


@pytest.mark.parametrize('which', ['collection', 'execution', 'manifest'])
def test_assessment_cannot_borrow_release_for_different_population(plan, workspace, monkeypatch, which):
    records = commitment_fixture(plan, workspace, monkeypatch)
    commitment = seal.commit(plan, records, workspace / 'commit')
    release = seal.acquire_release(commitment)
    population = c.read_bound(commitment)['sealed_population']
    accepted = population['collection_acceptance']
    execution = population['collection_acceptance_exit']
    if which == 'collection':
        accepted = c.save(workspace / 'other_collection.json', {})
    elif which == 'execution':
        execution = c.save(workspace / 'other_exit.json', {})
    else:
        original = c.read_bound
        source = original(accepted)
        source['assessment_manifest'] = c.save(workspace / 'other_population.json', {'must_not_open': True})

        def substituted(item, *args, **kwargs):
            if item == accepted:
                return source
            assert not item['path'].endswith('other_population.json')
            return original(item, *args, **kwargs)
        monkeypatch.setattr(c, 'read_bound', substituted)
    with pytest.raises(ValueError):
        corpus.collection_manifest(accepted, 'assessment', acceptance_exit=execution, release=release)


@pytest.mark.parametrize('violation', ['wrong_fit', 'unpassed_audit', 'different_corpus', 'qualification_state'])
def test_complete_commit_rejects_mismatched_scientific_evidence(plan, workspace, monkeypatch, violation):
    records = commitment_fixture(plan, workspace, monkeypatch)
    if violation == 'wrong_fit':
        records[1]['fit_result'] = records[0]['fit_result']
    elif violation in ('unpassed_audit', 'different_corpus'):
        changed = c.read_bound(records[1]['fit_audit'])
        changed['status' if violation == 'unpassed_audit' else 'corpus_acceptance'] = 'invalid'
        records[1]['fit_audit'] = c.save(workspace / 'wrong_audit.json', changed)
    else:
        changed = c.read_bound(records[1]['fit_result'])
        changed['endpoint'] = records[0]['fit_result']
        records[1]['fit_result'] = c.save(workspace / 'wrong_result.json', changed)
    with pytest.raises((ValueError, KeyError)):
        seal.commit(plan, records, workspace / 'commit')


def test_commit_refuses_a_collection_by_another_teacher(plan, workspace, monkeypatch):
    teacher = dict(plan['teacher'], model_id='larger_r0', weights_sha256=bridge.OLD_WEIGHTS)
    records = commitment_fixture(plan, workspace, monkeypatch, teacher=teacher)
    with pytest.raises(ValueError):
        seal.commit(plan, records, workspace / 'commit')


class Corpus:
    def __init__(self, role='train', games=4096, qualification_only=False, n=33):
        self.role, self.n = role, n
        self.manifest = {'games': games, 'qualification_only': qualification_only}
        self.index = [example(i) for i in range(n)]

    def __len__(self):
        return self.n


def test_fit_rejects_disposable_cache_before_model(plan, monkeypatch):
    monkeypatch.setattr(fit, 'load_parent', lambda *a, **k: pytest.fail('Forbidden model creation'))
    dataset = SimpleNamespace(role='engineering', manifest={'games': 4, 'qualification_only': True})
    with pytest.raises(ValueError):
        fit.run_fit(plan, 'cycle3_r0', dataset, 'unused')


def test_fit_refuses_after_assessment_opened(plan, workspace, monkeypatch):
    """D12: no fit once the assessment is released (the same marker seal.commit refuses on)."""
    monkeypatch.setattr(fit, 'load_parent', lambda *a, **k: pytest.fail('Forbidden model creation'))
    monkeypatch.setattr(fit, 'prepare_order', lambda *a, **k: pytest.fail('No order after the release'))
    c.save(c.ROOT / c.OUTPUT / 'assessment_opened.json', {'opened': True})
    with pytest.raises(ValueError, match='No fitting after assessment release'):
        fit.run_fit(plan, 'cycle3_r0', Corpus(), workspace / 'fit')


@pytest.mark.parametrize('fit_id', ['cycle2_r0', 'larger_r0'])
def test_fit_refuses_non_cycle3_fit_ids_before_model(plan, workspace, monkeypatch, fit_id):
    monkeypatch.setattr(fit, 'load_parent', lambda *a, **k: pytest.fail('Forbidden model creation'))
    with pytest.raises(ValueError):
        fit.run_fit(plan, fit_id, Corpus(), workspace / 'fit')


# ---------------------------------------------------------------- D11: worker guards

def test_runtime_guard_before_any_mode(plan, workspace, monkeypatch):
    monkeypatch.setattr(fit, 'configure_runtime', lambda: pytest.fail('No model runtime before guard'))
    with pytest.raises(ValueError):
        worker.run_mode('fit_r0', plan, {}, workspace, lambda: None, {})
    changed = dict(worker.guard.SOURCE_HASHES)
    changed[sorted(changed)[0]] = '0' * 64
    with pytest.raises(ValueError, match='startup receipt'):
        worker.run_mode('fit_r0', plan, {}, workspace / 'w', lambda: None, changed)


@pytest.mark.parametrize('mode', ['qualification', 'fit_r0', 'fit_r1', 'offline'])
def test_model_modes_require_the_single_cpu0_route(plan, workspace, monkeypatch, mode):
    import psutil
    assert psutil.Process().cpu_affinity() != [0]
    monkeypatch.setattr(fit, 'configure_runtime', lambda: pytest.fail('No model runtime off CPU 0'))
    with pytest.raises(ValueError, match='CPU0'):
        worker.run_mode(mode, plan, {}, workspace / mode, lambda: None, worker.guard.SOURCE_HASHES)
    assert not (workspace / mode / 'startup.json').exists()


@pytest.mark.parametrize('mode', ['fit_r2', 'fit_cycle2_r0', 'training', 'live'])
def test_worker_refuses_undeclared_modes(plan, workspace, mode):
    with pytest.raises(ValueError):
        worker.run_mode(mode, plan, {}, workspace / 'w', lambda: None, worker.guard.SOURCE_HASHES)


def test_worker_refuses_the_cycle2_plan(plan, workspace):
    plan['study_id'] = 'splendorust_cycle2_20261125_v1'
    with pytest.raises(ValueError):
        worker.run_mode('audit_train', plan, {}, workspace / 'w', lambda: None, worker.guard.SOURCE_HASHES)


def test_worker_fit_ids_are_cycle3_only():
    text = bridge.render('worker.py').decode('utf-8')
    assert text.count("'cycle3_'+mode[-2:]") == 2 and "'cycle2_'+" not in text
    assert worker.MODES == ('qualification', 'cache_train', 'audit_train', 'fit_r0', 'fit_r1', 'fit_audit_r0',
                            'fit_audit_r1', 'commit', 'cache_assessment', 'audit_assessment', 'offline', 'offline_audit')
    assert worker.MODEL_MODES == ('qualification', 'fit_r0', 'fit_r1', 'offline')


def test_worker_dispatch_has_one_outer_startup(plan, workspace, monkeypatch):
    seen = []
    item = c.save(workspace / 'mock_audit.json', {})
    monkeypatch.setattr(worker.guard, 'verify_runtime_sources', lambda: pytest.fail('Component must not duplicate guard'))
    monkeypatch.setattr(corpus, 'audit', lambda value, folder, boundary, release=None: (seen.append((value, release)) or item))
    out = worker.run_mode('audit_train', plan, {'cache_manifest': {'mock': True}}, workspace / 'worker', lambda: None,
                          worker.guard.SOURCE_HASHES)
    assert out == {'result': item} and seen == [({'mock': True}, None)]
    startup = c.read(workspace / 'worker' / 'startup.json')
    assert startup['parent_lineage'] == c.PARENT_LINEAGE and startup['parent_weights_sha256'] == c.PARENT_WEIGHTS
    assert startup['runtime'] is None and startup['mode'] == 'audit_train'


# ---------------------------------------------------------------- D15 / D13: offline helpers

def test_offline_models_reference_and_anchor(plan):
    assert offline.MODEL_IDS == ('cycle2_r0', 'cycle3_r0', 'cycle3_r1', 'EF8A_anchor') == tuple(plan['assessment']['models'])
    text = bridge.render('offline.py').decode('utf-8')
    assert 'reference=c.PARENT_MODEL' in text and "permanent_anchor='EF8A_anchor'" in text and '202611251' not in text


def test_training_panel_fixed_four_per_game():
    rows = [example(i, game=g, split='train') for g in range(2) for i in range(9)]
    selected = offline.panel(rows)
    assert len(selected) == 8 and len([i for i in selected if i < 9]) == 4
    changed = deepcopy(rows)
    for row in changed:
        row['value'] = [-1, 1]
    assert offline.panel(changed) == selected


def test_losses_and_pooled_equal_game_means():
    e = example()
    e = corpus.index_row(e, dict(game_id='s', game_index=0, split='engineering')) | {k: example()[k] for k in corpus.LAYOUT}
    values = offline.metrics(e, [0.] * 81 + [offline.targets.f32(x) for x in e['value']])
    assert values['policy_ce'] == values['teacher_entropy'] == values['policy_kl'] == 0.
    assert values['mixed_value_mse'] < 1e-14
    rows = [dict(split='validation', game_index=0, metrics={'m': 0.})] * 3 + [dict(split='offline', game_index=1, metrics={'m': 10.})]
    summary = offline.summarize(rows)
    assert summary['splits']['assessment']['equal_game_means']['m'] == 5.
    assert summary['splits']['assessment']['roots'] == 4 and summary['splits']['assessment']['games'] == 2


def test_bootstrap_fixed_whole_game_rng():
    first = offline.paired_interval([1., 2., 3.])
    second = offline.paired_interval([1., 2., 3.])
    assert first == second and first['mean'] == 2. and first['games'] == 3 and first['draws'] == 20000
    assert first['seed'] == 202612063 == c.BOOTSTRAP_SEED
    with pytest.raises(ValueError):
        offline.paired_interval([1.], draws=19999)
    with pytest.raises(ValueError):
        offline.paired_interval([1.], seed=202611251)


def test_pooled_paired_report_keeps_partitions():
    metrics = ('policy_ce', 'policy_kl', 'mixed_value_mse', 'terminal_value_mse')
    summaries = {}
    for model in offline.MODEL_IDS:
        rows = [dict(split=split, game_index=i, metrics={key: 2. if model == 'cycle2_r0' else 1. for key in metrics})
                for i, split in enumerate(('validation', 'offline'))]
        summaries[model] = offline.summarize(rows)
    report = offline.comparisons(summaries)
    assert set(report) == {'cycle3_r0', 'cycle3_r1', 'EF8A_anchor'}
    assert set(report['cycle3_r0']) == {'validation', 'offline', 'assessment'}
    assert report['cycle3_r0']['assessment']['policy_ce']['mean'] == -1.
    assert report['cycle3_r0']['assessment']['policy_ce']['seed'] == 202612063
    assert report['cycle3_r0']['assessment']['teacher_gap_closed_fraction'] == .5


def test_structural_features_take_same_production_path_without_outcomes(workspace, monkeypatch):
    examples = [{k: v for k, v in example(i).items() if k not in ('value', 'root_q_win_credit', 'source_move')} for i in range(3)]
    sources = [corpus.source.c.save(workspace / 'moves' / f'{i}.json', {'index': i}) for i in range(3)]
    assert c.resolve(sources[0]).read_bytes().startswith(b'SPLJZ01\n')
    checked = {'six_corrected_faces': [1, 2, 3, 4, 5, 6]}
    proof = c.save(workspace / 'collector.json', dict(status='passed_actual_collector_counterexamples',
                                                      comparisons=[{'source': x} for x in sources], loader=checked))
    request = c.save(workspace / 'request.json', {'component': 'collection', 'mode': 'qualification'})
    exited = c.save(workspace / 'exit.json', {'request': request})
    monkeypatch.setattr(r3x, 'validate_exit', lambda _: {'payload': {'result': proof}})
    monkeypatch.setattr(corpus.source.accepted, 'build_qualification_cases', lambda: {'mock': 'cases'})
    monkeypatch.setattr(corpus.source.accepted, 'qualify_captured_rows', lambda cases, rows, **kwargs: checked)
    monkeypatch.setattr(corpus.source, 'decode_row', lambda row: dict(examples[row['index']], eligible=True))
    result = qualification.structural_cache(exited, workspace / 'structural')
    assert result['terminal_labels_fabricated'] is False and result['optimizer_calls'] == 0
    assert result['source_rows'] == sources and result['production_features_exercised'] is True


def test_structural_cache_refuses_a_non_qualification_collector_role(workspace, monkeypatch):
    request = c.save(workspace / 'request.json', {'component': 'collection', 'mode': 'acceptance'})
    exited = c.save(workspace / 'exit.json', {'request': request})
    monkeypatch.setattr(r3x, 'validate_exit', lambda _: {'payload': {'result': request}})
    with pytest.raises(ValueError, match='qualified collector role'):
        qualification.structural_cache(exited, workspace / 'structural')


def test_saved_value_output_drift_from_both_anchors(workspace):
    predictions = {}
    for i, model in enumerate(offline.MODEL_IDS):
        rows = [dict(game_index=g, ply=0, split=split, row_sha256='a' * 64, root_input_sha256='b' * 64,
                     output83=[0.] * 81 + [i / 4., -i / 4.]) for g, split in enumerate(('validation', 'offline'))]
        path = c.destination(workspace / (model + '.jsonl'))
        path.write_text(''.join(c.canonical(x) + '\n' for x in rows))
        predictions[model] = c.artifact(path)
    drift = offline.output_drift(predictions)
    assert set(drift) == {'cycle2_r0', 'EF8A_anchor'}
    mse = lambda anchor, model: drift[anchor][model]['splits']['assessment']['equal_game_means']['value_output_mse']
    assert mse('cycle2_r0', 'cycle2_r0') == 0. and mse('cycle2_r0', 'EF8A_anchor') == .75 ** 2
    assert mse('EF8A_anchor', 'cycle3_r1') == .25 ** 2 and mse('cycle2_r0', 'cycle3_r0') == .25 ** 2


def test_no_hidden_model_constructor_or_fixed_update_count():
    text = bridge.render('fit.py').decode('utf-8')
    tree = ast.parse(text)
    parent = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'load_parent')
    assert 'architecture.load_parent' not in ast.unparse(parent)
    assert 'parent_source.source_model_bytes' in ast.unparse(parent)
    assert not any(isinstance(x, ast.Constant) and type(x.value) is int and x.value in (7101, 7111) for x in ast.walk(tree))
    source = bridge.render('worker.py').decode('utf-8')
    assert 'tools.splendorust_cycle3_20261206.execution import worker' in source and 'verify_runtime_sources()' not in source


def test_exclusive_safe_output_and_json(workspace):
    path = workspace / 'exclusive.json'
    c.save(path, {'a': 1})
    with pytest.raises(ValueError):
        c.save(path, {'a': 2})
    assert c.read(path) == {'a': 1}
    with pytest.raises(ValueError):
        c.destination(c.ROOT / 'outputs/old/frozen.json')
    with pytest.raises(ValueError):
        c.destination(c.ROOT / 'outputs/splendorust_cycle3_preparation_20261206_01/collection/x.json')
    bad = workspace / 'duplicate.json'
    bad.write_text('{"x":1,"x":2}')
    with pytest.raises(ValueError):
        c.read(bad)
    bad.write_text('{"x":NaN}')
    with pytest.raises(ValueError):
        c.read(bad)
