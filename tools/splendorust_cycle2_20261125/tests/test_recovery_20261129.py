"""c157 rerun recovery: real-origin checks and committed-prefix comparison on the actual saved moves."""
from copy import deepcopy
import json
import shutil
import uuid
from unittest.mock import patch

import pytest

from tools.splendorust_cycle2_20261125 import common as c, execution_v4 as ex
from tools.splendorust_cycle2_20261125 import reproduction_20261128 as first, reproduction_20261129 as r
from tools.splendorust_cycle2_collection_20261125_v3.common import read_artifact


@pytest.fixture(scope='module')
def origin():
    record = r.contract()
    prior, original = r.validate_origin(record)
    return record, prior, original


@pytest.fixture(scope='module')
def partial():
    return ex.read_bound(c.artifact(r.PARTIAL))


@pytest.fixture
def fake_copy():
    base = c.ROOT/'.claude_pytest_tmp_20261129'/uuid.uuid4().hex
    root = base/'c157'
    yield root
    shutil.rmtree(base, ignore_errors=True)


def write_games(root, partial, mutate=None):
    """Fake rerun: copies of saved original moves written as the rerun's own move files."""
    sources = {g['game_id']: [c.resolve(m['move']) for m in g['moves']] for g in partial['games']}
    for game_id, files in sources.items():
        files = files + [files[-1]]*3       # rerun games are longer than the committed prefix
        if mutate:
            files = mutate(game_id, files, sources)
        folder = root/'games'/game_id/'moves'
        folder.mkdir(parents=True)
        rows = []
        for index, source in enumerate(files):
            target = folder/f'{index:04d}.json'
            shutil.copyfile(source, target)
            rows.append(c.artifact(target))
        (root/'games'/game_id/'game.json').write_text(json.dumps(dict(spec=dict(game_id=game_id), rows=rows)))


def test_real_origin_and_157_accepted_cells(origin):
    record, prior, original = origin
    assert prior['root'] == r.PRIOR.relative_to(c.ROOT).as_posix()
    assert original['root'] == first.OLD.relative_to(c.ROOT).as_posix()
    assert len(r.accepted_prefix(record, prior, original)) == 157


def test_contract_fixes_destinations_and_single_attempt(origin):
    record = origin[0]
    assert record['root'] == r.DRIVER.relative_to(c.ROOT).as_posix()
    assert record['reproduction'] == r.COPY.relative_to(c.ROOT).as_posix()
    assert record['remaining_cells'] == list(range(158, 272))
    assert record['scientific_attempts'] == 1 and record['mismatch'] == 'stop'
    assert len(record['original_prefix']) == 137 and len(record['recovery_prefix']) == 20


def test_altered_record_is_rejected(origin):
    record = deepcopy(origin[0]); record['remaining_cells'] = list(range(157, 272))
    with pytest.raises(ValueError, match='Rerun must bind'):
        r.validate_origin(record)


def test_partial_is_56_contiguous_committed_plies(partial):
    assert partial['committed_plies'] == 56
    assert [g['game_id'] for g in partial['games']] == list(r.GAMES)
    assert {(u['game_id'], u['ply']) for u in partial['uncommitted']} == {
        ('train_2512', 13), ('train_2513', 15), ('train_2514', 14), ('train_2515', 14)}


def test_identical_rerun_passes(partial, fake_copy):
    write_games(fake_copy, partial)
    with patch.object(r, 'COPY', fake_copy):
        result = r.compare_batch(fake_copy, lambda: None)
    assert result['status'] == 'passed_exact_committed_prefix' and result['compared_plies'] == 56
    assert [g['compared_plies'] for g in result['games']] == [13, 15, 14, 14]


def test_swapped_plies_stop(partial, fake_copy):
    def swap(game_id, files, sources):
        return [files[1], files[0], *files[2:]] if game_id == 'train_2514' else files
    write_games(fake_copy, partial, swap)
    with patch.object(r, 'COPY', fake_copy), pytest.raises(ValueError, match='Exact ordered ply'):
        r.compare_batch(fake_copy, lambda: None)


def test_other_game_at_same_ply_stops(partial, fake_copy):
    def foreign(game_id, files, sources):
        return [sources['train_2513'][0], *files[1:]] if game_id == 'train_2512' else files
    write_games(fake_copy, partial, foreign)
    with patch.object(r, 'COPY', fake_copy), pytest.raises(ValueError, match='Exact ordered ply'):
        r.compare_batch(fake_copy, lambda: None)


def test_short_rerun_stops(partial, fake_copy):
    write_games(fake_copy, partial, lambda game_id, files, sources: files[:5] if game_id == 'train_2515' else files)
    with patch.object(r, 'COPY', fake_copy), pytest.raises(ValueError, match='covers the committed'):
        r.compare_batch(fake_copy, lambda: None)


def test_rerun_pointing_at_original_moves_stops(partial, fake_copy):
    write_games(fake_copy, partial)
    game = partial['games'][1]
    path = fake_copy/'games'/game['game_id']/'game.json'
    value = json.loads(path.read_text())
    value['rows'][:len(game['moves'])] = [m['move'] for m in game['moves']]
    path.write_text(json.dumps(value))
    with patch.object(r, 'COPY', fake_copy), pytest.raises(ValueError, match='belongs to the rerun folder'):
        r.compare_batch(fake_copy, lambda: None)


def test_only_predeclared_destination(partial, fake_copy):
    write_games(fake_copy, partial)
    with pytest.raises(ValueError, match='Only predeclared c157 rerun'):
        r.compare_batch(fake_copy, lambda: None)


@pytest.mark.parametrize('field', r.FIELDS)
def test_any_scientific_field_difference_stops(partial, field):
    row = read_artifact(partial['games'][0]['moves'][3]['move'])
    changed = deepcopy(row); changed[field] = {'altered': True}
    first.compare_rows(row, deepcopy(row))
    with pytest.raises(ValueError, match='Reproduction mismatch in '+field):
        first.compare_rows(row, changed)


class _StopAtCorpus(Exception):
    pass


def _coordinator_check(partial, fake_copy, tamper=None):
    from tools.splendorust_cycle2_20261125 import succession_recovery_20261129 as s
    from tools.splendorust_cycle2_training_20261125_v3 import corpus
    write_games(fake_copy, partial)
    recovery_root = fake_copy.parent/'driver'
    recovery_root.mkdir(parents=True)
    relative = recovery_root.relative_to(c.ROOT).as_posix()
    with patch.object(r, 'COPY', fake_copy), patch.object(s, 'RECOVERY_ROOT', relative):
        comparison = r.compare_batch(fake_copy, lambda: None)
        if tamper:
            tamper(comparison)
        (recovery_root/'c157_rerun_comparison.json').write_text(json.dumps(comparison))
        request = dict(root=relative)
        (recovery_root/'driver_request.json').write_text(json.dumps(request))
        payload = dict(c157_rerun_comparison=c.artifact(recovery_root/'c157_rerun_comparison.json'),
                       c137_exact_reproduction=c.artifact(c.ROOT/s.FIRST_RECOVERY_ROOT/'c137_exact_reproduction.json'),
                       status='passed', completed_games=4352, acceptance='acceptance-exit', collection_result='result')
        coordinator = object.__new__(s.Coordinator)
        coordinator.config = dict(collection_request=c.artifact(recovery_root/'driver_request.json'))
        coordinator.boundary = lambda: None
        closed = dict(request=request, result=dict(payload=payload, executions=['acceptance-exit']))
        def stop(*args):
            raise _StopAtCorpus()
        with patch.object(corpus, 'validate_collection_exit', stop):
            coordinator.accepted_collection(closed)


def test_coordinator_accepts_c157_comparison_and_real_c137(partial, fake_copy):
    with pytest.raises(_StopAtCorpus):
        _coordinator_check(partial, fake_copy)


def test_coordinator_rejects_altered_c157_receipt(partial, fake_copy):
    with pytest.raises(ValueError, match='every committed original c157 ply'):
        _coordinator_check(partial, fake_copy, lambda value: value.update(compared_plies=55))
