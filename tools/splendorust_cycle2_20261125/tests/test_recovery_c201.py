"""c201 rerun recovery: real-origin checks and complete 16-game comparison on the actual saved moves.

Fake reruns are byte copies of saved original moves written as the rerun's own files under a temporary
workspace folder; original evidence is only read.
"""
from copy import deepcopy
import json
import shutil
import uuid
from unittest.mock import patch

import pytest

from tools.splendorust_cycle2_20261125 import common as c, execution_v4 as ex
from tools.splendorust_cycle2_20261125 import reproduction_20261128 as first, reproduction_c201 as r
from tools.splendorust_cycle2_20261125 import launch_recovery_c201 as launch
from tools.splendorust_cycle2_collection_20261125_v3.common import read_artifact


@pytest.fixture(scope='module')
def origin():
    record = r.contract()
    prior, original = r.validate_origin(record)
    return record, prior, original


@pytest.fixture(scope='module')
def failed():
    return ex.read_bound(c.artifact(r.FAILED))


@pytest.fixture
def fake_copy():
    base = c.ROOT/'.claude_pytest_tmp_c201'/uuid.uuid4().hex
    yield base/'c201'
    shutil.rmtree(base, ignore_errors=True)


def write_games(root, failed, *, only=None, mutate=None, header=None):
    """Write fake rerun games. With `only`, write just those games (comparison stops before the rest)."""
    games = [g for g in failed['games'] if only is None or g['game_id'] in only]
    sources = {g['game_id']: [c.resolve(row) for row in ex.read_bound(g['game'])['rows']] for g in failed['games']}
    for game in games:
        game_id = game['game_id']
        original = ex.read_bound(game['game'])
        files = sources[game_id]
        if mutate:
            files = mutate(game_id, files, sources)
        folder = root/'games'/game_id/'moves'
        folder.mkdir(parents=True)
        rows = []
        for index, source in enumerate(files):
            target = folder/f'{index:04d}.json'
            shutil.copyfile(source, target)
            rows.append(c.artifact(target))
        value = {k: v for k, v in original.items() if k != 'rows'}
        if header:
            header(game_id, value)
        (root/'games'/game_id/'game.json').write_text(json.dumps(dict(value, rows=rows)))


def compare(root):
    with patch.object(r, 'COPY', root):
        return r.compare_batch(root, lambda: None)


def test_real_origin_and_201_accepted_cells(origin):
    record, prior, original = origin
    assert prior['root'] == r.PRIOR.relative_to(c.ROOT).as_posix()
    assert original['root'] == first.OLD.relative_to(c.ROOT).as_posix()
    audits = r.accepted_prefix(record, prior, original)
    assert len(audits) == 201 and len({a['path'] for a in audits}) == 201


def test_contract_fixes_destinations_and_single_attempt(origin):
    record = origin[0]
    assert record['root'] == r.DRIVER.relative_to(c.ROOT).as_posix()
    assert record['reproduction'] == r.COPY.relative_to(c.ROOT).as_posix()
    assert record['remaining_cells'] == list(range(202, 272))
    assert record['scientific_attempts'] == 1 and record['mismatch'] == 'stop'
    assert (len(record['original_prefix']), len(record['first_recovery_prefix']), len(record['recovery_prefix'])) == (137, 20, 44)


def test_altered_record_is_rejected(origin):
    record = deepcopy(origin[0]); record['remaining_cells'] = list(range(201, 272))
    with pytest.raises(ValueError, match='Rerun must bind'):
        r.validate_origin(record)


def test_failed_batch_is_16_complete_games(failed):
    assert failed['committed_plies'] == 854 and failed['uncommitted'] == []
    assert [g['game_id'] for g in failed['games']] == list(r.GAMES)
    for game in failed['games']:
        assert len(ex.read_bound(game['game'])['rows']) == game['plies']


def test_prior_cleanup_error_is_exactly_the_recorded_one(origin):
    exit_record = ex.read_bound(origin[0]['prior_failed_exit'])
    r.validate_prior_cleanup(exit_record)
    error = exit_record['cleanup_errors'][0]
    for change in ({'custody': {}}, {'cleanup_errors': []}, {'cleanup_errors': [error, error]},
                   {'cleanup_errors': [error.replace('untracked member', 'live member')]},
                   {'cleanup_errors': [error.replace('forced=True', 'forced=False')]}):
        with pytest.raises(ValueError, match='Only the recorded untracked-member'):
            r.validate_prior_cleanup(dict(exit_record, **change))


def test_identical_rerun_passes(failed, fake_copy):
    write_games(fake_copy, failed)
    result = compare(fake_copy)
    assert result['status'] == 'passed_exact_reproduction' and result['plies'] == 854
    assert [g['plies'] for g in result['games']] == [g['plies'] for g in failed['games']]


def test_swapped_plies_stop(failed, fake_copy):
    write_games(fake_copy, failed, only={'train_3216'},
                mutate=lambda game_id, files, sources: [files[1], files[0], *files[2:]])
    with pytest.raises(ValueError, match='Exact ordered ply'):
        compare(fake_copy)


def test_other_game_at_same_ply_stops(failed, fake_copy):
    write_games(fake_copy, failed, only={'train_3216'},
                mutate=lambda game_id, files, sources: [sources['train_3217'][0], *files[1:]])
    with pytest.raises(ValueError, match='Exact ordered ply'):
        compare(fake_copy)


@pytest.mark.parametrize('change', [lambda files: files[:-1], lambda files: files + [files[-1]]])
def test_different_ply_count_stops(failed, fake_copy, change):
    write_games(fake_copy, failed, only={'train_3216'}, mutate=lambda game_id, files, sources: change(files))
    with pytest.raises(ValueError, match='Exact ply count'):
        compare(fake_copy)


def test_different_game_header_stops(failed, fake_copy):
    write_games(fake_copy, failed, only={'train_3216'}, header=lambda game_id, value: value.update(winner='altered'))
    with pytest.raises(ValueError, match='Exact game identity'):
        compare(fake_copy)


def test_rerun_pointing_at_original_moves_stops(failed, fake_copy):
    write_games(fake_copy, failed, only={'train_3216'})
    path = fake_copy/'games/train_3216/game.json'
    value = json.loads(path.read_text())
    value['rows'] = ex.read_bound(failed['games'][0]['game'])['rows']
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='belongs to the rerun folder'):
        compare(fake_copy)


def test_only_predeclared_destination(fake_copy):
    with pytest.raises(ValueError, match='Only predeclared c201 rerun'):
        r.compare_batch(fake_copy, lambda: None)


def test_altered_diagnosis_is_rejected(origin, fake_copy):
    with patch.object(r, 'FAILED_SHA256', '0'*64):
        with pytest.raises(ValueError, match='Unchanged recorded failed c201 diagnosis'):
            r.validate_origin(origin[0])
        with pytest.raises(ValueError, match='Unchanged recorded failed c201 diagnosis'):
            compare(fake_copy)


@pytest.mark.parametrize('field', r.FIELDS)
def test_any_scientific_field_difference_stops(failed, field):
    row = read_artifact(ex.read_bound(failed['games'][0]['game'])['rows'][3])
    changed = deepcopy(row); changed[field] = {'altered': True}
    first.compare_rows(row, deepcopy(row))
    with pytest.raises(ValueError, match='Reproduction mismatch in '+field):
        first.compare_rows(row, changed)


def test_commands_name_the_c201_modules():
    item = c.artifact(r.PRIOR/'driver_request.json')    # any existing request; only the module names matter
    assert launch.command(item, 'driver')[4] == 'tools.splendorust_cycle2_20261125.pipeline_recovery_c201'
    assert launch.command(item, 'observer')[4:6] == ['tools.splendorust_cycle2_20261125.launch_recovery_c201', 'observer']
