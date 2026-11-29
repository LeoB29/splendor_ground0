from copy import deepcopy
import pytest
from tools.splendorust_live4096_resume3_20261123 import checkpoint_reuse as m


def descriptor(label):
    return dict(path=label, bytes=1, sha256='a' * 64)


def fixture():
    stage_items = [descriptor(f'stage{i}') for i in range(3)]
    replay_items = [descriptor(f'replay{i}') for i in range(3)]
    looks = [descriptor(f'look{i}') for i in range(3)]
    games = [dict(spec=dict(game_index=i), game=descriptor(f'g{i}')) for i in range(1200)]
    sources = [f'd{i:04d}' for i in range(2400)]
    records = [dict(source=descriptor(path), receipt_elapsed_seconds=3.) for path in sources]
    data = dict(status='passed', original_games=games,
                stage_proofs=[dict(receipt=stage_items[i], games=[dict(plies=2) for _ in range(400)]) for i in range(3)],
                replay_proofs=[dict(receipt=x) for x in replay_items],
                records=records, decision_sources=sources, executions=[])
    result = dict(schema=m.SCHEMA, status='passed_qualified_checkpoint_reuse',
                  source=descriptor('importer'),
                  original_plan=dict(path=(m.OLD / 'freeze.json').relative_to(m.ROOT).as_posix(), bytes=1, sha256=m.FREEZE),
                  blocks=[0, 1, 2], games_reused=1200, whole_game_replays_reused=12,
                  stage_proofs=stage_items, replay_proofs=replay_items, looks=looks,
                  prior_root_clean_exit_claimed=False, models_run=0, new_games_run=0,
                  new_retry_authorizations=0, prior_consumed_retry_exceptions=8,
                  previously_verified_evidence_reused=True, raw_archive_rehashed=False,
                  final_integrity_required=True, scientific_acceptance_granted=False,
                  original_model_utc_deadline=m.MODEL_DEADLINE, original_total_utc_deadline=m.TOTAL_DEADLINE,
                  accepted_decisions=2400, decision_sources_sha256=m.digest(sources),
                  accepted_records_sha256=m.digest(records), proof_data=descriptor('data'),
                  anchors=[descriptor('anchor')], archive_obligations=descriptor('archive'))
    return result, data


def test_exact_scope_and_partition():
    result, data = fixture()
    assert m.validate_result(result)
    assert m.validate_data(result, data)


@pytest.mark.parametrize('field,value', [
    ('schema', 'unqualified'), ('games_reused', 1542), ('whole_game_replays_reused', 8),
    ('blocks', [0, 1]), ('prior_root_clean_exit_claimed', True), ('models_run', 1),
    ('new_games_run', 1), ('new_retry_authorizations', 4), ('prior_consumed_retry_exceptions', 4),
    ('previously_verified_evidence_reused', False), ('raw_archive_rehashed', True),
    ('final_integrity_required', False), ('scientific_acceptance_granted', True),
    ('original_model_utc_deadline', m.MODEL_DEADLINE + 1),
    ('original_total_utc_deadline', m.TOTAL_DEADLINE + 1), ('accepted_decisions', 0),
])
def test_scope_mutations_reject(field, value):
    result, _ = fixture()
    result[field] = value
    with pytest.raises(ValueError):
        m.validate_result(result)


def test_wrong_predecessor_rejects():
    result, _ = fixture()
    result['original_plan']['sha256'] = 'f' * 64
    with pytest.raises(ValueError):
        m.validate_result(result)


@pytest.mark.parametrize('mutation', ['duplicate_game', 'missing_game', 'wrong_order', 'duplicate_source',
                                      'missing_source', 'changed_timing', 'timing_over_limit', 'wrong_receipt', 'lost_move'])
def test_data_counterexamples(mutation):
    result, data = fixture()
    if mutation == 'duplicate_game': data['original_games'][5] = data['original_games'][4]
    if mutation == 'missing_game': data['original_games'].pop()
    if mutation == 'wrong_order': data['original_games'].reverse()
    if mutation == 'duplicate_source': data['decision_sources'][1] = data['decision_sources'][0]
    if mutation == 'missing_source': data['decision_sources'].pop()
    if mutation == 'changed_timing': data['records'][0]['receipt_elapsed_seconds'] = 4.
    if mutation == 'timing_over_limit':
        data['records'][0]['receipt_elapsed_seconds'] = 121.
        result['accepted_records_sha256'] = m.digest(data['records'])
    if mutation == 'wrong_receipt': data['stage_proofs'][2]['receipt'] = descriptor('swapped')
    if mutation == 'lost_move': data['stage_proofs'][0]['games'][0]['plies'] = 1
    with pytest.raises(ValueError):
        m.validate_data(result, data)


def checkpoint_fixture():
    stage_item, replay_item, look_item = (descriptor(x) for x in ('stage', 'replay', 'look'))
    games = [dict(spec=dict(game_index=i, pair_index=i // 2), game=descriptor(f'g{i}')) for i in range(800, 1200)]
    stage = dict(status='passed', stage='main', block=2, ordered_games=games)
    replay = dict(status='passed', request=dict(kind='replay', mode='replay', games=[g['game'] for g in games[:4]]))
    look = dict(status='passed', look_pairs=600, preceding_stage=stage_item, preceding_serial_replays=replay_item,
                analysis=dict(decision=dict(stop=False)), independent_arithmetic_check=dict(status='passed'))
    return stage_item, replay_item, look_item, stage, replay, look, 2


def test_checkpoint_boundary():
    assert m.validate_checkpoint(*checkpoint_fixture())


@pytest.mark.parametrize('mutation', ['stop', 'replay_missing', 'replay_wrong', 'missing_game', 'look_unbound', 'arithmetic_failed'])
def test_checkpoint_counterexamples(mutation):
    args = list(checkpoint_fixture())
    stage, replay, look = args[3:6]
    if mutation == 'stop': look['analysis']['decision']['stop'] = True
    if mutation == 'replay_missing': replay['request']['games'].pop()
    if mutation == 'replay_wrong': replay['request']['games'][0] = descriptor('other')
    if mutation == 'missing_game': stage['ordered_games'].pop()
    if mutation == 'look_unbound': look['preceding_stage'] = descriptor('other')
    if mutation == 'arithmetic_failed': look['independent_arithmetic_check']['status'] = 'failed'
    with pytest.raises(ValueError):
        m.validate_checkpoint(*args)


def test_fast_loader_reads_only_sealed_compact_records(monkeypatch):
    result, data = fixture()
    calls = []
    documents = {'result': result, result['original_plan']['path']: dict(limits=dict(model_seconds=144*3600, total_seconds=192*3600)),
                 'anchor': {}, 'data': data}
    def read(item, boundary):
        calls.append(item['path'])
        return deepcopy(documents[item['path']])
    monkeypatch.setattr(m, 'read_bound', read)
    monkeypatch.setattr(m, 'artifact', lambda path: descriptor('importer'))
    loaded = m.load_verified(descriptor('result'))
    assert len(loaded['original_games']) == 1200
    assert loaded['final_integrity_required'] is True
    assert loaded['raw_archive_rehashed'] is False
    assert calls == ['result', result['original_plan']['path'], 'anchor', 'data']


def test_fast_loader_refuses_changed_checker(monkeypatch):
    result, _ = fixture()
    monkeypatch.setattr(m, 'read_bound', lambda *args: result)
    monkeypatch.setattr(m, 'artifact', lambda path: descriptor('changed'))
    with pytest.raises(ValueError, match='importer source unchanged'):
        m.load_verified(descriptor('result'))


def test_paths_cannot_escape_root():
    with pytest.raises(ValueError):
        m.path_for('../foreign')


def test_never_overwrite_import_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'PREP', tmp_path)
    monkeypatch.setattr(m, 'artifact', lambda path: descriptor('saved'))
    m.save_once(tmp_path / 'result.json', {'a': 1})
    with pytest.raises(FileExistsError):
        m.save_once(tmp_path / 'result.json', {'a': 2})


def test_duplicate_json_keys_reject():
    with pytest.raises(ValueError):
        m.unique([('a', 1), ('a', 2)])
