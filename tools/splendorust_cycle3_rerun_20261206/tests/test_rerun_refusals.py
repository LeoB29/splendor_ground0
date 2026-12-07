"""Every refusal of design note 8.6 (and the 8.1 limits) on a temporary workspace: anything outside the declared
known fail-closed outcomes, a live owner, a changed preserved folder, a gap or reordered prefix, an accepted failed
cell, a second rerun of a cell, a comparison mismatch, a new stage-clock allowance, another boot/stage/plan, an
existing destination, an inexact review, and a launch from inside a Windows Job. Refusals write nothing new."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from rerun_support import (EXITS, FakeRuns, PREP3, cs, drive, observe, phases, prep, proposed, put, rerun_failure,
                           review_of, scientific_failure, tb, through_rerun_driver, workspace)
from tools.splendorust_cycle3_20261206 import common as c, custody, execution
from tools.splendorust_cycle3_rerun_20261206 import cli, launch as rl, pipeline as rp, rerun

GAMES3 = 'outputs/splendorust_cycle3_collection_20261206_01'
FAILED = 'collection/scientific_driver01'


def _diagnose(tmp_path):
    return cli.run_diagnose(FAILED, tmp_path / 'dbcopy')


def _nothing_prepared():
    assert not prep('collection/rerun_01').exists()


# ---------------------------------------------------------------- the recorded errors (8.4 cleanup errors)

@pytest.mark.parametrize('where', ['driver_exit_cleanup', 'driver_exit_untracked_variant', 'worker_result',
                                   'lane_failure', 'phase_cleanup', 'propagation_only'])
def test_any_error_outside_the_declared_outcomes_refuses(workspace, tmp_path, monkeypatch, where):
    fakes = FakeRuns(tmp_path)
    other = tb(RuntimeError, 'Some other cleanup failure')
    options = dict(
        driver_exit_cleanup=dict(exit_options=dict(cleanup=[other])),
        driver_exit_untracked_variant=dict(exit_options=dict(cleanup=[tb(RuntimeError, custody.UNTRACKED + '; other')])),
        worker_result=dict(worker_error=tb(ValueError, 'CYCLE2_COLLECTION: Exact replay mismatch')),
        lane_failure=dict(),
        phase_cleanup=dict(cleanup=[other]),
        propagation_only=dict())[where]
    cause = 'propagation_only' if where == 'propagation_only' else 'c201'
    scientific_failure(monkeypatch, fakes, cause, **options)
    if where == 'lane_failure':
        put(c.ROOT / GAMES3 / 'cells/c002/epoch_0000/lane_3/service/failure.json',
            dict(error=tb(BrokenPipeError, 'pipe closed'), no_retry=True))
    message = ('The failed attempt records one of the declared known fail-closed outcomes' if where == 'propagation_only'
               else 'Known fail-closed outcome only')
    with pytest.raises(ValueError, match=message):
        _diagnose(tmp_path)
    _nothing_prepared()


@pytest.mark.parametrize('record', ['exact_identity', 'member_without_creation_time'])
def test_a_live_owner_refuses(workspace, tmp_path, monkeypatch, record):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c157')
    live = execution.identity() if record == 'exact_identity' else dict(pid=os.getpid(), name='python.exe', ppid=None,
                                                                          created=None, gone=False)
    put(c.ROOT / GAMES3 / 'cells/c002/epoch_0000/lane_1/service/native_owned.json', dict(announcement=dict(member=live)))
    with pytest.raises(ValueError, match='absent|no longer exists'):
        _diagnose(tmp_path)
    _nothing_prepared()


# ---------------------------------------------------------------- the preserved folder

@pytest.mark.parametrize('when', ['prepare', 'freeze', 'driver', 'admission'])
@pytest.mark.parametrize('change', ['changed_move', 'new_file'])
def test_a_changed_failed_cell_folder_refuses(workspace, tmp_path, monkeypatch, when, change):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c201')
    cell = c.ROOT / GAMES3 / 'cells/c002'

    def alter():
        if change == 'changed_move':
            move = sorted((cell / 'games').glob('*/moves/0000.json'))[0]
            move.write_bytes(move.read_bytes() + b' ')
        else:
            put(cell / 'epoch_0000' / 'lane_0' / 'late.json', dict(note='written after the stop'))

    diagnosis = _diagnose(tmp_path)
    if when == 'prepare':
        alter()
        with pytest.raises(ValueError, match='preserved byte for byte'):
            cli.prepare(diagnosis['failed_cell'])
        assert not (prep('collection/rerun_01') / 'rerun_contract.json').exists()
        return
    prepared = execution.read_bound(cli.prepare(diagnosis['failed_cell']))
    review = c.publish(c.ROOT / prepared['review']['destination'], review_of(prepared))
    if when == 'freeze':
        alter()
        with pytest.raises(ValueError, match='preserved byte for byte'):
            cli.freeze(prepared['stage_contract'], review)
        assert not (prep('collection/rerun_01') / 'rerun_freeze.json').exists()
        return
    frozen = cli.freeze(prepared['stage_contract'], review)
    if when == 'driver':
        alter()
        with pytest.raises(ValueError, match='preserved byte for byte'):
            cli.driver(frozen)
        assert not prep('collection/scientific_rerun_01').exists()
        return
    request = cli.driver(frozen)['request']
    alter()
    result = drive(rp, request)
    assert result['status'] == 'failed' and 'preserved byte for byte' in result['error']
    assert phases('scientific_rerun_01') == [] and not (c.ROOT / GAMES3 / 'amended_rerun_01').exists()


# ---------------------------------------------------------------- the accepted prefix

@pytest.mark.parametrize('damage, message', [
    ('gap', 'next schedule cell after the exact accepted prefix'),
    ('renamed', 'Contiguous accepted prefix in schedule order'),
    ('reordered', 'Exact ordered accepted-cell record'),
])
def test_a_gap_or_reordered_prefix_refuses(workspace, tmp_path, monkeypatch, damage, message):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c201')
    accepted = prep(FAILED) / 'accepted_cells'
    if damage == 'gap':
        (accepted / 'c001.json').unlink()
    elif damage == 'renamed':
        (accepted / 'c001.json').rename(accepted / 'c003.json')
    else:
        first, second = (accepted / 'c000.json').read_bytes(), (accepted / 'c001.json').read_bytes()
        (accepted / 'c000.json').write_bytes(second)
        (accepted / 'c001.json').write_bytes(first)
    with pytest.raises(ValueError, match=message):
        _diagnose(tmp_path)
    _nothing_prepared()


def test_a_failed_cell_that_already_has_an_accepted_record_refuses(workspace, tmp_path, monkeypatch):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c201')
    accepted = prep(FAILED) / 'accepted_cells'
    shutil.copyfile(accepted / 'c001.json', accepted / 'c002.json')
    with pytest.raises(ValueError, match='The failed cell has no accepted record'):
        _diagnose(tmp_path)
    _nothing_prepared()


@pytest.mark.parametrize('where, message', [
    ('acceptance', 'stopped in one owned phase \\(collect, tail, replay or audit\\) of one schedule cell'),
    ('start_up', 'The failed driver ran at least one owned phase'),
])
def test_a_stop_outside_a_cell_refuses(workspace, tmp_path, monkeypatch, where, message):
    """8.1: a stop at driver start-up or in the final collection acceptance is not covered."""
    from rerun_support import pipeline, stand_ins, through_scientific_freeze
    fakes = FakeRuns(tmp_path)
    route = through_scientific_freeze(monkeypatch)
    stand_ins(monkeypatch, fakes)

    def stop(self):
        if where == 'start_up':
            c.require(False, 'Stand-in start-up failure')
        final = self.run('collection_acceptance', 'collection', 'acceptance',
                         dict(plan_item=self.stage['implementation_plan'], cell_executions=[]))
        pipeline.inner(final)
    monkeypatch.setattr(pipeline.Driver, 'collect_all', stop)
    request = cs.driver('collection', route['frozen'])['request']
    fakes.fail('scientific_driver01', 'collection_acceptance', 'c137')
    assert drive(pipeline, request)['status'] == 'failed'
    observe(request)
    with pytest.raises(ValueError, match=message):
        _diagnose(tmp_path)
    _nothing_prepared()


# ---------------------------------------------------------------- once per cell

def test_a_second_diagnosis_of_the_same_stop_refuses(workspace, tmp_path, monkeypatch):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c201')
    _diagnose(tmp_path)
    with pytest.raises(ValueError, match='One rerun per cell and per failed driver'):
        _diagnose(tmp_path)
    assert not prep('collection/rerun_02').exists()


def test_a_second_stop_in_a_cell_already_rerun_refuses(workspace, tmp_path, monkeypatch):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c201')
    steps = through_rerun_driver(FAILED, tmp_path / 'dbcopy')
    rerun_failure(fakes, steps['request'], 'c137', 'c002_collect')
    with pytest.raises(ValueError, match='already rerun once'):
        cli.run_diagnose('collection/scientific_rerun_01', tmp_path / 'dbcopy')
    assert not prep('collection/rerun_02').exists()


def test_a_comparison_mismatch_stops_before_any_successor_cell(workspace, tmp_path, monkeypatch):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c201')
    steps = through_rerun_driver(FAILED, tmp_path / 'dbcopy')
    fakes.tweaks[('scientific_rerun_01', 'c002_collect')] = (5, 1, 'action')
    result = drive(rp, steps['request'])
    assert result['status'] == 'failed' and rerun.final_line(result['error']) == 'ValueError: CYCLE2: Reproduction mismatch in action'
    root = prep('collection/scientific_rerun_01')
    assert not (root / 'c002_rerun_comparison.json').exists() and not (root / 'accepted_cells').exists()
    assert phases('scientific_rerun_01') == ['c002_collect']
    observe(steps['request'])
    with pytest.raises(ValueError):  # a mismatch is not a declared outcome, and the cell was already rerun
        cli.run_diagnose('collection/scientific_rerun_01', tmp_path / 'dbcopy')


@pytest.mark.parametrize('field', ['after', 'teacher', 'spec'])
def test_a_mismatch_in_any_declared_field_stops(workspace, tmp_path, monkeypatch, field):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c157')
    steps = through_rerun_driver(FAILED, tmp_path / 'dbcopy')
    fakes.tweaks[('scientific_rerun_01', 'c002_collect')] = (0, 0, field)  # game 0 finished in the failed attempt
    result = drive(rp, steps['request'])
    assert result['status'] == 'failed' and ('Reproduction mismatch in ' + field) in result['error']
    assert not (prep('collection/scientific_rerun_01') / 'c002_rerun_comparison.json').exists()


# ---------------------------------------------------------------- clocks, boot, stage, plan, destination

def _frozen(tmp_path, monkeypatch, fakes):
    incident = scientific_failure(monkeypatch, fakes, 'c201')
    diagnosis = _diagnose(tmp_path)
    prepared = execution.read_bound(cli.prepare(diagnosis['failed_cell']))
    review = c.publish(c.ROOT / prepared['review']['destination'], review_of(prepared))
    return incident, prepared, review, cli.freeze(prepared['stage_contract'], review)


@pytest.mark.parametrize('kind, message', [
    ('new_clock', 'Rerun keeps the original scientific stage clock'),
    ('longer_clock', 'Rerun keeps the original scientific stage clock'),
    ('more_seconds', 'Rerun driver keeps the original scientific request'),
    ('other_root', 'Exact rerun driver root'),
])
def test_a_new_stage_clock_allowance_refuses(workspace, tmp_path, monkeypatch, kind, message):
    import time
    fakes = FakeRuns(tmp_path)
    incident, prepared, review, frozen = _frozen(tmp_path, monkeypatch, fakes)
    first = execution.read_bound(incident['request'])
    stage = execution.read_bound(frozen)
    clock = dict(execution.read_bound(first['stage_clock']), stage=frozen, inherited_clock=first['stage_clock'])
    seconds = first['seconds']
    root = prep('collection/scientific_rerun_01')
    if kind == 'new_clock':
        clock.update(unix_start=time.time(), monotonic_start=time.monotonic())
    elif kind == 'longer_clock':
        clock.update(seconds=seconds + 3600.0)
        seconds = seconds + 3600.0
    elif kind == 'more_seconds':
        seconds = seconds - 1.0
        clock.update(seconds=seconds)
    else:
        root = prep('collection/scientific_rerun_09')
    clock_item = c.publish(root / 'phase_clock.json', clock)
    item = c.publish(root / 'driver_request.json', dict(first, root=root.relative_to(c.ROOT).as_posix(), stage=frozen,
                                                         stage_clock=clock_item, seconds=seconds, resume_from=None,
                                                         rerun_contract=stage['rerun_contract']))
    with pytest.raises(ValueError, match=message + '|Frozen driver allowance'):
        rl.request(item)
    with pytest.raises(ValueError):
        rp.Driver(item)


@pytest.mark.parametrize('when', ['diagnose', 'prepare', 'driver', 'admission'])
def test_a_different_boot_refuses(workspace, tmp_path, monkeypatch, when):
    from tools.splendorust_future_pause_20261122 import coordinator
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c201')
    other = lambda: 'windows:' + '00' * 16
    if when == 'diagnose':
        monkeypatch.setattr(coordinator, 'boot_id', other)
        with pytest.raises(ValueError, match='Cross-boot ordinary continuation is unqualified'):
            _diagnose(tmp_path)
        _nothing_prepared()
        return
    diagnosis = _diagnose(tmp_path)
    if when == 'prepare':
        monkeypatch.setattr(coordinator, 'boot_id', other)
        with pytest.raises(ValueError, match='Cross-boot ordinary continuation is unqualified'):
            cli.prepare(diagnosis['failed_cell'])
        return
    prepared = execution.read_bound(cli.prepare(diagnosis['failed_cell']))
    review = c.publish(c.ROOT / prepared['review']['destination'], review_of(prepared))
    frozen = cli.freeze(prepared['stage_contract'], review)
    if when == 'driver':
        monkeypatch.setattr(coordinator, 'boot_id', other)
        with pytest.raises(ValueError, match='Cross-boot ordinary continuation is unqualified'):
            cli.driver(frozen)
        assert not prep('collection/scientific_rerun_01').exists()
        return
    request = cli.driver(frozen)['request']
    monkeypatch.setattr(coordinator, 'boot_id', other)
    result = drive(rp, request)
    assert result['status'] == 'failed' and 'Cross-boot ordinary continuation is unqualified' in result['error']


def test_a_different_stage_refuses(workspace, tmp_path, monkeypatch):
    fakes = FakeRuns(tmp_path)
    incident, prepared, review, frozen = _frozen(tmp_path, monkeypatch, fakes)
    with pytest.raises(ValueError, match='Frozen one-cell rerun stage'):
        cli.driver(incident['route']['frozen'])  # the original scientific freeze is not a rerun stage
    stage = execution.read_bound(frozen)
    for changes in (dict(stage_seconds=stage['stage_seconds'] + 3600), dict(controller_cpus=[0, 1]),
                    dict(driver_operations=['collection', 'training'])):
        with pytest.raises(ValueError, match='Rerun stage keeps the original scientific stage|Frozen one-cell rerun stage'):
            rerun.check_stage(dict(stage, **changes), recompute=False)
    with pytest.raises(ValueError, match='Frozen one-cell rerun stage'):
        rerun.check_stage(dict(stage, allowed_modes=execution.read_bound(incident['route']['frozen'])['allowed_modes']),
                          recompute=False)
    contract = {k: v for k, v in stage.items() if k != 'independent_review'}
    fewer = [x for x in contract['sources'] if x['path'] != rerun.PACKAGE + '/cli.py']
    assert len(fewer) == len(contract['sources']) - 1
    with pytest.raises(ValueError, match='Exact rerun stage contract'):
        rerun.check_stage(dict(contract, sources=fewer), recompute=True)
    assert not prep('collection/scientific_rerun_01').exists()


def test_a_changed_plan_refuses(workspace, tmp_path, monkeypatch):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c201')
    c.PLAN.write_bytes(c.PLAN.read_bytes() + b'\n')
    with pytest.raises(ValueError):
        _diagnose(tmp_path)
    _nothing_prepared()


@pytest.mark.parametrize('when', ['prepare', 'freeze', 'driver', 'admission'])
def test_an_existing_destination_refuses(workspace, tmp_path, monkeypatch, when):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c201')
    destination = c.ROOT / GAMES3 / 'amended_rerun_01' / 'c002'
    diagnosis = _diagnose(tmp_path)
    if when == 'prepare':
        destination.mkdir(parents=True)
        with pytest.raises(ValueError, match='Fresh rerun driver root and amended destination'):
            cli.prepare(diagnosis['failed_cell'])
        return
    prepared = execution.read_bound(cli.prepare(diagnosis['failed_cell']))
    review = c.publish(c.ROOT / prepared['review']['destination'], review_of(prepared))
    if when == 'freeze':
        destination.mkdir(parents=True)
        with pytest.raises(ValueError, match='Fresh rerun driver root and amended destination'):
            cli.freeze(prepared['stage_contract'], review)
        return
    frozen = cli.freeze(prepared['stage_contract'], review)
    if when == 'driver':
        destination.mkdir(parents=True)
        with pytest.raises(ValueError, match='Fresh rerun driver root and amended destination'):
            cli.driver(frozen)
        assert not prep('collection/scientific_rerun_01').exists()
        return
    request = cli.driver(frozen)['request']
    destination.mkdir(parents=True)
    result = drive(rp, request)
    assert result['status'] == 'failed' and 'Fresh amended destination for the one rerun' in result['error']
    assert phases('scientific_rerun_01') == []


def test_a_successor_cell_folder_that_already_exists_refuses(workspace, tmp_path, monkeypatch):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c201')
    steps = through_rerun_driver(FAILED, tmp_path / 'dbcopy')
    (c.ROOT / GAMES3 / 'cells' / 'c003').mkdir(parents=True)
    result = drive(rp, steps['request'])
    assert result['status'] == 'failed' and 'Once-only new rerun or successor cell folder' in result['error']
    assert phases('scientific_rerun_01') == ['c002_audit', 'c002_collect', 'c002_replay']


# ---------------------------------------------------------------- review and launch

@pytest.mark.parametrize('changes, folder', [
    (dict(rerun_launch_approved=False), None), (dict(approved=False), None), (dict(blocking_findings=['x']), None),
    (dict(stage_contract_sha256='0' * 64), None), (dict(status='running'), None),
    (dict(failed_cell=dict(path='x', bytes=1, sha256='0' * 64)), None), (dict(), 'reviews/other_review.json'),
])
def test_the_freeze_needs_the_exact_incident_review(workspace, tmp_path, monkeypatch, changes, folder):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c201')
    prepared = execution.read_bound(cli.prepare(_diagnose(tmp_path)['failed_cell']))
    target = c.ROOT / prepared['review']['destination'] if folder is None else prep(folder)
    review = c.publish(target, review_of(prepared, **changes))
    with pytest.raises(ValueError, match='Independent approval of this exact incident|Independent incident review at its fixed path'):
        cli.freeze(prepared['stage_contract'], review)
    assert not (prep('collection/rerun_01') / 'rerun_freeze.json').exists()


def test_the_copied_launcher_refuses_inside_a_job_before_writing(workspace, tmp_path, monkeypatch):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c201')
    steps = through_rerun_driver(FAILED, tmp_path / 'dbcopy')
    root = c.resolve(steps['request']).parent
    before = sorted(x.name for x in root.iterdir())
    monkeypatch.setattr(cs, 'shell_job', lambda: dict(in_job=True, breakaway_ok=False, can_launch=False))
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: pytest.fail('nothing may be started in tests'))
    with pytest.raises(ValueError, match="launch from the user's Terminal tab"):
        rl.launch(steps['request'])
    assert sorted(x.name for x in root.iterdir()) == before


def test_pause_and_status_of_a_rerun_driver(workspace, tmp_path, monkeypatch):
    fakes = FakeRuns(tmp_path)
    scientific_failure(monkeypatch, fakes, 'c201')
    steps = through_rerun_driver(FAILED, tmp_path / 'dbcopy')
    with pytest.raises(ValueError, match='Pause only a launched, running rerun driver'):
        cli.pause('collection/scientific_rerun_01')
    root = c.resolve(steps['request']).parent
    c.publish(root / 'launch_receipt.json', dict(status='launched', identity=dict(pid=999999, created=1.0),
                                                request=steps['request']))
    assert execution.read_bound(cli.pause('collection/scientific_rerun_01'))['request'] == steps['request']
    report = cli.status('collection/scientific_rerun_01')
    assert report['present'] == ['driver_request.json', 'phase_clock.json', 'launch_receipt.json', 'pause_request.json']
    assert report['observer_alive'] is False
    with pytest.raises(ValueError, match='A resumed rerun driver needs an explicit new root'):
        cli.driver(steps['frozen'], root='collection/scientific_rerun_01_resume01')
