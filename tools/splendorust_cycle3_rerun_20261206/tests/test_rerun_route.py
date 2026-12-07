"""End-to-end one-cell reruns on a temporary workspace (design note 8.3-8.6): each declared cause accepted with every
owner absent, comparison before any successor cell, pause/resume of a rerun driver, the normal collection acceptance
over all 272 audits, and a chain of two reruns."""
import sqlite3
import shutil
from pathlib import Path

from rerun_support import (DRIVER, EXITS, LANES, MEMBER, OBSERVER, WORKER, FakeRuns, PREP3, cs, drive, length, observe,
                           pause_hook, phases, pipeline, prep, proposed, rerun_failure, review_of, scientific_failure,
                           stand_ins, through_rerun_driver, through_scientific_freeze, workspace)
from tools.splendorust_cycle3_20261206 import common as c, execution, launch
from tools.splendorust_cycle3_rerun_20261206 import cli, launch as rl, pipeline as rp, rerun

GAMES3 = 'outputs/splendorust_cycle3_collection_20261206_01'


def _snapshot(relative):
    return rerun.folder_files(c.ROOT / relative)


def test_c201_complete_cell_rerun_with_pause_resume_and_acceptance(workspace, tmp_path, monkeypatch):
    fakes = FakeRuns(tmp_path)
    incident = scientific_failure(monkeypatch, fakes, 'c201')
    assert phases('scientific_driver01')[-1] == 'c002_collect' and 'c002_replay' not in phases('scientific_driver01')
    driver01 = _snapshot(PREP3 + '/collection/scientific_driver01')

    diagnosis = cli.run_diagnose('collection/scientific_driver01', tmp_path / 'dbcopy')
    failed = execution.read_bound(diagnosis['failed_cell'])
    assert diagnosis['failed_cell']['path'] == PREP3 + '/collection/rerun_01/failed_cell.json'
    assert (failed['cell_id'], failed['cell_index'], failed['phase']['label']) == ('c002', 2, 'c002_collect')
    assert failed['known_causes'] == ['c201'] and failed['all_games_finished'] is True and failed['uncommitted'] == []
    assert failed['committed_plies'] == sum(length(i) for i in range(16))
    assert failed['database']['read'] == 'mode=ro&immutable=1' and failed['database']['wal'] is None
    pids = {x['pid'] for x in failed['identities']}
    assert {DRIVER['pid'], OBSERVER['pid'], WORKER['pid'], MEMBER['pid']} | {x['pid'] for x in LANES} <= pids
    outcomes = {(x['source'].split('/')[-1], x['field'], x['outcome']) for x in failed['errors']}
    assert ('failure.json', 'error', 'c201') in outcomes and ('observed_driver_exit.json', 'cleanup_errors[0]', 'c201') in outcomes
    assert failed['cell_files'] == _snapshot(GAMES3 + '/cells/c002')
    assert not list((tmp_path / 'dbcopy').iterdir())  # the private database copy is gone

    prepared = execution.read_bound(cli.prepare(diagnosis['failed_cell']))
    record = execution.read_bound(prepared['rerun_contract'])
    assert record['destination'] == GAMES3 + '/amended_rerun_01/c002'
    assert record['root'] == PREP3 + '/collection/scientific_rerun_01'
    assert [x['root'] for x in record['drivers']] == [PREP3 + '/collection/scientific_driver01']
    assert [Path(x['path']).name for x in record['prefix']] == ['c000.json', 'c001.json']
    assert record['remaining_cells'][0] == 'c003' and len(record['remaining_cells']) == 269
    assert record['scientific_attempts'] == 1 and record['mismatch'] == 'stop' and record['earlier_reruns'] == []
    assert record['comparison_fields'] == list(rerun.FIELDS) and record['known_causes'] == ['c201']
    stage = execution.read_bound(prepared['stage_contract'])
    original = execution.read_bound(incident['route']['frozen'])
    assert stage['allowed_modes'] == [] and stage['cacheable_modes'] == []
    assert stage['original_scientific_stage'] == incident['route']['frozen']
    assert {k: v for k, v in stage.items() if k not in ('sources', 'allowed_modes', 'cacheable_modes') + rerun.RERUN_STAGE_KEYS} \
        == {k: v for k, v in original.items() if k not in ('sources', 'allowed_modes', 'cacheable_modes', 'independent_review')}
    assert all(x in stage['sources'] for x in original['sources'])
    assert PREP3 not in str(stage['rerun_source_closure']) and any(
        x['path'].startswith('tools/splendorust_cycle3_rerun_20261206/') for x in stage['sources'])

    review = c.publish(c.ROOT / prepared['review']['destination'], review_of(prepared))
    frozen = cli.freeze(prepared['stage_contract'], review)
    assert frozen['path'] == PREP3 + '/collection/rerun_01/rerun_freeze.json'
    issued = cli.driver(frozen)
    request = issued['request']
    assert issued['launch'][3:6] == ['tools.splendorust_cycle3_rerun_20261206.launch', 'launch', '--request']
    assert issued['launch'][-2:] == ['--sha256', request['sha256']]
    value, first = rl.request(request), launch.request(incident['request'])
    clock, first_clock = execution.read_bound(value['stage_clock']), execution.read_bound(first['stage_clock'])
    assert value['release'] == first['release'] and value['seconds'] == first['seconds'] == 216 * 3600
    assert clock['inherited_clock'] == first['stage_clock'] and clock['stage'] == frozen
    assert all(clock[k] == first_clock[k] for k in ('unix_start', 'monotonic_start', 'seconds', 'boot_identity'))
    assert rl.command(request, 'driver')[4] == 'tools.splendorust_cycle3_rerun_20261206.pipeline'

    # The rerun driver: c002 whole into the amended folder, compared, then a clean pause before its replay.
    fakes.hook('scientific_rerun_01', 'c002_collect', pause_hook('scientific_rerun_01'))
    result = drive(rp, request)
    assert result['status'] == 'paused', result['error']
    assert result['payload']['phase'] == 'replay' and result['payload']['next_cell'] == 'c002'
    root01 = prep('collection/scientific_rerun_01')
    comparison = execution.read_bound(c.artifact(root01 / 'c002_rerun_comparison.json'))
    assert comparison['status'] == rerun.EXACT and comparison['label'] == rerun.LABEL
    assert comparison['historical_execution'] == 'failed' and comparison['compared_plies'] == failed['committed_plies']
    assert c.read(root01 / 'inherited_release.json')['release'] == record['first_release']
    assert not (root01 / 'original_release.json').exists() and phases('scientific_rerun_01') == ['c002_collect']
    request_phase = execution.read_bound(execution.read_bound(result['executions'][0])['request'])
    assert request_phase['stage'] == incident['route']['frozen']  # phases run under the ORIGINAL scientific stage
    assert request_phase['inputs']['cell_root'] == str(c.ROOT / record['destination'])
    paused = observe(request)

    resumed = cli.driver(frozen, root='collection/scientific_rerun_01_resume01', resume_from=paused)['request']
    assert rl.request(resumed)['stage_clock'] == value['stage_clock']
    result = drive(rp, resumed)
    assert result['status'] == 'passed', result['error']
    payload = result['payload']
    assert payload['completed_games'] == 4352 and payload['rerun_comparisons'] == [c.artifact(root01 / 'c002_rerun_comparison.json')]
    resume_phases = phases('scientific_rerun_01_resume01')
    assert resume_phases[:2] == ['c002_audit', 'c002_replay'] and 'c002_collect' not in resume_phases
    assert 'c271_audit' in resume_phases and 'collection_acceptance' in resume_phases
    assert not (prep('collection/scientific_rerun_01_resume01') / 'c002_rerun_comparison.json').exists()
    acceptance = execution.read_bound(execution.read_bound(payload['acceptance'])['request'])
    audits = acceptance['inputs']['cell_executions']
    prefix = [execution.read_bound(c.artifact(prep(f'collection/scientific_driver01/accepted_cells/{x}.json')))['audit']
              for x in ('c000', 'c001')]
    assert len(audits) == 272 and audits[:2] == prefix
    assert [Path(x['path']).parts[-4] for x in audits[:3]] == ['scientific_driver01', 'scientific_driver01',
                                                                 'scientific_rerun_01_resume01']

    ended = observe(resumed)
    check = execution.read_bound(cli.accept(ended))
    assert check['status'] == 'passed' and check['completed_games'] == 4352 and check['rerun_comparisons'] == payload['rerun_comparisons']
    assert check['independent_closeout_required'] == PREP3 + '/reviews/collection_rerun_01_closeout.json'
    assert check['original_scientific_stage'] == incident['route']['frozen'] and check['resumed_from'] == paused

    # Nothing historical changed: the failed driver and the failed cell's original folder are byte-identical.
    assert _snapshot(PREP3 + '/collection/scientific_driver01') == driver01
    assert _snapshot(GAMES3 + '/cells/c002') == failed['cell_files']
    assert execution.read_bound(incident['exit'])['status'] == 'failed'
    report = cli.status('collection/scientific_rerun_01_resume01')
    assert 'collection_check.json' in report['present'] and report['accepted_cells'] == 270


def test_c137_rerun_is_compared_before_any_successor_cell(workspace, tmp_path, monkeypatch):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c137', cell='c001')
    steps = through_rerun_driver('collection/scientific_driver01', tmp_path / 'dbcopy')
    failed = execution.read_bound(steps['failed_cell'])
    assert failed['known_causes'] == ['c137'] and failed['cell_id'] == 'c001'
    assert any(x['outcome'] == 'c137' and x['source'].endswith('phases/c001_collect/result.json') for x in failed['errors'])
    fakes.hook('scientific_rerun_01', 'c001_audit', pause_hook('scientific_rerun_01'))
    result = drive(rp, steps['request'])
    assert result['status'] == 'paused' and result['payload']['next_cell'] == 'c002', result['error']
    assert phases('scientific_rerun_01') == ['c001_audit', 'c001_collect', 'c001_replay']
    root = prep('collection/scientific_rerun_01')
    assert (root / 'c001_rerun_comparison.json').exists() and (root / 'accepted_cells' / 'c001.json').exists()
    accepted = execution.read_bound(c.artifact(root / 'accepted_cells' / 'c001.json'))
    assert accepted['completed_games'] == 32 and accepted['stage'] == steps['frozen']


def test_a_stop_in_the_replay_phase_reruns_the_whole_cell(workspace, tmp_path, monkeypatch):
    fakes = FakeRuns(tmp_path)
    route = through_scientific_freeze(monkeypatch)
    stand_ins(monkeypatch, fakes)
    request = cs.driver('collection', route['frozen'])['request']
    fakes.fail('scientific_driver01', 'c001_replay', 'c137')
    assert drive(pipeline, request)['status'] == 'failed'
    observe(request)
    steps = through_rerun_driver('collection/scientific_driver01', tmp_path / 'dbcopy')
    failed = execution.read_bound(steps['failed_cell'])
    assert failed['phase']['label'] == 'c001_replay' and failed['phase']['mode'] == 'replay'
    assert failed['known_causes'] == ['c137'] and failed['all_games_finished'] is True
    fakes.hook('scientific_rerun_01', 'c001_audit', pause_hook('scientific_rerun_01'))
    result = drive(rp, steps['request'])
    assert result['status'] == 'paused', result['error']
    comparison = c.read(prep('collection/scientific_rerun_01') / 'c001_rerun_comparison.json')
    assert comparison['status'] == rerun.EXACT and comparison['finished_games'] == 16


def test_the_prefix_may_span_a_cleanly_resumed_scientific_driver(workspace, tmp_path, monkeypatch):
    fakes = FakeRuns(tmp_path)
    route = through_scientific_freeze(monkeypatch)
    stand_ins(monkeypatch, fakes)
    first = cs.driver('collection', route['frozen'])['request']
    fakes.hook('scientific_driver01', 'c001_audit', pause_hook('scientific_driver01'))
    assert drive(pipeline, first)['payload']['next_cell'] == 'c002'
    paused = observe(first)
    second = cs.driver('collection', route['frozen'], root='collection/scientific_driver02', resume_from=paused)['request']
    fakes.fail('scientific_driver02', 'c003_collect', 'c201')
    assert drive(pipeline, second)['status'] == 'failed'
    observe(second, **EXITS['c201'])
    steps = through_rerun_driver('collection/scientific_driver02', tmp_path / 'dbcopy')
    record = execution.read_bound(steps['prepared']['rerun_contract'])
    assert [x['kind'] for x in record['drivers']] == ['scientific', 'resume'] and record['cell_id'] == 'c003'
    assert [Path(x['path']).parts[-3] for x in record['prefix']] == ['scientific_driver01'] * 2 + ['scientific_driver02']
    assert record['first_release'] == c.artifact(prep('collection/scientific_driver01/original_release.json'))
    assert execution.read_bound(steps['failed_cell'])['chain_roots'] == [PREP3 + '/collection/scientific_driver01']
    driver = rp.Driver(steps['request'])  # the rerun driver's own admission
    assert driver.prefix == [execution.read_bound(c.artifact(prep(f'collection/{d}/accepted_cells/{x}.json')))['audit']
                             for d, x in (('scientific_driver01', 'c000'), ('scientific_driver01', 'c001'),
                                          ('scientific_driver02', 'c002'))]
    assert driver.science_stage == route['frozen'] and driver.comparison is None


def test_c157_partial_cell_is_read_from_its_wal_and_compared_on_committed_plies(workspace, tmp_path, monkeypatch):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c157')
    cell = c.ROOT / GAMES3 / 'cells/c002'
    assert (cell / 'coordinator.sqlite-wal').stat().st_size > 0
    # The WAL holds every decision: an immutable read ignores it and sees none (why the diagnosis reads mode=ro).
    probe = tmp_path / 'probe'
    probe.mkdir()
    for name in ('coordinator.sqlite', 'coordinator.sqlite-wal'):
        shutil.copyfile(cell / name, probe / name)
    db = sqlite3.connect(f'file:{(probe / "coordinator.sqlite").as_posix()}?mode=ro&immutable=1', uri=True)
    assert db.execute('select count(*) from decisions').fetchone()[0] == 0
    db.close()

    steps = through_rerun_driver('collection/scientific_driver01', tmp_path / 'dbcopy')
    failed = execution.read_bound(steps['failed_cell'])
    assert failed['database']['read'] == 'mode=ro' and failed['database']['wal']['bytes'] > 0
    assert failed['known_causes'] == ['c157'] and failed['all_games_finished'] is False
    finished = [g for g in failed['games'] if g['game'] is not None]
    assert 0 < len(finished) < 16 and failed['uncommitted'] and failed['committed_plies'] < sum(length(i) for i in range(16))
    assert failed['database']['decisions'] == failed['committed_plies'] + len(failed['uncommitted'])
    fakes.hook('scientific_rerun_01', 'c002_audit', pause_hook('scientific_rerun_01'))
    result = drive(rp, steps['request'])
    assert result['status'] == 'paused', result['error']
    comparison = c.read(prep('collection/scientific_rerun_01') / 'c002_rerun_comparison.json')
    assert comparison['status'] == rerun.PREFIX and comparison['compared_plies'] == failed['committed_plies']
    assert comparison['finished_games'] == len(finished) and comparison['uncompared_original_plies'] == failed['uncommitted']
    assert [x['reproduced_plies'] for x in comparison['games']] == [length(i) for i in range(16)]


def test_a_chain_of_two_reruns(workspace, tmp_path, monkeypatch):
    fakes = FakeRuns(tmp_path)
    incident = scientific_failure(monkeypatch, fakes, 'c201')
    first = through_rerun_driver('collection/scientific_driver01', tmp_path / 'dbcopy')
    # The first rerun reproduces c002, accepts c003 and stops in c004 (a second, different incident).
    rerun_failure(fakes, first['request'], 'c137', 'c004_collect')
    assert phases('scientific_rerun_01')[-1] == 'c004_collect'
    second = through_rerun_driver('collection/scientific_rerun_01', tmp_path / 'dbcopy')
    failed = execution.read_bound(second['failed_cell'])
    assert failed['rerun'] == 2 and failed['cell_id'] == 'c004' and failed['chain_roots'] == [
        PREP3 + '/collection/scientific_driver01']
    record = execution.read_bound(second['prepared']['rerun_contract'])
    assert [x['kind'] for x in record['drivers']] == ['scientific', 'rerun']
    assert [Path(x['path']).parts[-3] + '/' + Path(x['path']).name for x in record['prefix']] == [
        'scientific_driver01/c000.json', 'scientific_driver01/c001.json', 'scientific_rerun_01/c002.json',
        'scientific_rerun_01/c003.json']
    assert [x['cell_id'] for x in record['earlier_reruns']] == ['c002']
    assert record['first_request'] == incident['request']
    assert record['first_phase_clock'] == execution.read_bound(incident['request'])['stage_clock']
    value = rl.request(second['request'])
    assert execution.read_bound(value['stage_clock'])['inherited_clock'] == record['first_phase_clock']

    result = drive(rp, second['request'])
    assert result['status'] == 'passed', result['error']
    comparisons = result['payload']['rerun_comparisons']
    assert [Path(x['path']).name for x in comparisons] == ['c002_rerun_comparison.json', 'c004_rerun_comparison.json']
    check = execution.read_bound(cli.accept(observe(second['request'])))
    assert check['rerun_comparisons'] == comparisons
    assert check['independent_closeout_required'] == PREP3 + '/reviews/collection_rerun_02_closeout.json'
    audits = execution.read_bound(execution.read_bound(result['payload']['acceptance'])['request'])['inputs']['cell_executions']
    assert [Path(x['path']).parts[-4] for x in audits[:5]] == ['scientific_driver01', 'scientific_driver01',
                                                               'scientific_rerun_01', 'scientific_rerun_01',
                                                               'scientific_rerun_02']
    assert (c.ROOT / GAMES3 / 'amended_rerun_01/c002/games').is_dir() and (c.ROOT / GAMES3 / 'amended_rerun_02/c004/games').is_dir()
