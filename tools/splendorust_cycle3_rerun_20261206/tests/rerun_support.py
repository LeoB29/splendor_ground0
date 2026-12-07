"""Shared helpers for the one-cell rerun tests (imported by the test modules; not a test module itself).

A temporary workspace in the pattern of tools/splendorust_cycle3_20261206/tests/test_collection_stage.py, the frozen
scientific route up to the scientific freeze, and stand-ins for what cannot run in a test:
- phase workers: FakeRuns.run_stage writes the owned-phase receipts (request, observed exit, inner result) and, for a
  failed or rerun cell, the cell folder itself (moves, game records, a real coordinator.sqlite with or without a WAL,
  lane owner and failure records); every recorded identity is a process that cannot exist (odd ids);
- driver processes: drive() is pipeline.run without its detached release wait; observe() writes the observer's
  receipts (driver exit, observer result) with the declared cleanup errors;
- launch.validate_driver_exit / execution.validate_exit check native custody of real processes; the stand-ins keep the
  request/result binding and status checks (the frozen tests' pattern).
The rerun package's own code runs unchanged: diagnosis (on a byte-identical SQLite copy), contract, stage, freeze,
driver request, the copied driver's admission and collection loop, comparison and acceptance. Nothing is launched.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import time
import traceback
import uuid

import pytest

from tools.splendorust_cycle3_20261206 import (bridge, collection_stage as cs, common as c, custody, cycle_clock,
                                               execution, launch, pipeline, plan as p, reservation as r,
                                               stage_preparation as sp)
from tools.splendorust_cycle3_collection_20261206 import adapters, common as cc
from tools.splendorust_cycle3_rerun_20261206 import bridge as rb, cli, launch as rl, pipeline as rp, rerun
from tools.splendorust_live4096_resume3_20261123 import common as scanner_common
from tools.splendorust_collection4096_resume_20261118_v2.collection.storage import encode_bytes

REAL = Path(c.__file__).resolve().parents[2]
PREP3 = 'outputs/splendorust_cycle3_preparation_20261206_01'
OLD_FREEZE = 'outputs/res3_like_01/freeze.json'

# Recorded identities: odd process ids never exist on Windows (ids are multiples of 4).
DRIVER = dict(pid=999999, created=1.0)
OBSERVER = dict(pid=999997, created=2.0)
WORKER = dict(pid=999995, created=3.0)
MEMBER = dict(pid=999991, created=5.0)
LANES = [dict(pid=999981 - 2 * k, created=10.0 + k) for k in range(4)]


def tb(kind, message):
    """A real traceback text whose final line is 'kind: message' (as the frozen code records them)."""
    try:
        raise kind(message)
    except kind:
        return traceback.format_exc()


def propagation(text):
    return tb(ValueError, text.split(': ', 1)[1])


def untracked(details=True):
    text = custody.UNTRACKED
    if details:
        text += custody.DETAILS_SEPARATOR + c.canonical(dict(
            job_accounting=dict(total=4, active=0), retained=[WORKER], reads_total=12,
            seen_not_retained=[dict(MEMBER, name='conhost.exe', ppid=WORKER['pid'], gone=False)],
            last_nonempty_reads=[dict(read=11, count=4)]))
    return tb(RuntimeError, text)


# ---------------------------------------------------------------- workspace and the frozen scientific route

@pytest.fixture(scope='module')
def proposed():
    return p.proposal()


@pytest.fixture
def workspace(tmp_path, monkeypatch, proposed):
    root = tmp_path / 'ws'
    files = {f'{folder}/{x.name}' for folder in bridge.PACKAGES.values() for x in (REAL / folder).glob('*.py')}
    files |= {f'{rb.PACKAGE}/{x.name}' for x in (REAL / rb.PACKAGE).glob('*.py')}
    files |= set(bridge.IMPORTED_UNCHANGED) | {sp.GUARD, sp.R2_CHECKPOINT} | {x['path'] for x in proposed['source_inputs']}
    for name in files:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REAL / name, root / name)
    (root / 'outputs/old_study_01').mkdir(parents=True)
    (root / 'outputs/old_study_01/run_manifest.json').write_text('{"seed": 12345}', encoding='utf-8')
    external = tmp_path / 'ext' / 'runtime.dll'
    external.parent.mkdir()
    external.write_bytes(b'runtime')
    (root / OLD_FREEZE).parent.mkdir(parents=True)
    (root / OLD_FREEZE).write_text(json.dumps(dict(worker_inputs=[sp.runtime_artifact(sys.executable),
                                                                  sp.runtime_artifact(external)])), encoding='utf-8')
    prep = root / PREP3
    for module, attr, value in ((c, 'ROOT', root), (c, 'PREP', prep), (c, 'OUT', prep / 'cycle'),
                                (c, 'PLAN', prep / 'cycle' / 'plan.json'), (cc, 'ROOT', root),
                                (cc, 'PREP', prep / 'collection'), (cc, 'OUT', root / sp.GAMES3),
                                (scanner_common, 'ROOT', root),
                                (r, 'SOURCE', root / 'tools/splendorust_cycle3_20261206/reservation.py'),
                                (sp, 'PREVIOUS_FREEZE', OLD_FREEZE)):
        monkeypatch.setattr(module, attr, value)
    monkeypatch.setattr(p, 'proposal', lambda: deepcopy(proposed))
    monkeypatch.setattr(adapters, 'source_equivalence', lambda: dict(status='source_equivalence_passed', models_run=0))
    monkeypatch.setattr(cs, 'shell_job', lambda: dict(in_job=False, breakaway_ok=None, can_launch=True))
    monkeypatch.setattr(launch, 'launch', lambda item: pytest.fail('launch.launch must not run in tests'))
    (tmp_path / 'dbcopy').mkdir()
    return root


def _passed_exit():
    return dict(schema='cycle3_observed_scan_exit_v1', command=['scan'], pid=1, actual_exit_code=0,
                unix_start=1.0, unix_end=2.0, monotonic_start=1.0, monotonic_end=2.0)


def _fake_driver_run(request_item, payload):
    root = c.resolve(request_item).parent
    result = c.publish(root / 'driver_result.json', dict(status='passed', identity=DRIVER, request=request_item,
                                                         payload=payload, error=None, executions=[]))
    return c.publish(root / 'observed_driver_exit.json', dict(
        status='passed', actual_exit_code=0, error=None, cleanup_errors=[], request=request_item, result=result))


def through_scientific_freeze(monkeypatch):
    """Frozen route (as in the frozen tests): plan, reservation, qualification freeze, cycle clock, a stand-in
    passed qualification, its self-check and closeout, the scientific contract, review and freeze."""
    p.write()
    r.scan()
    r.bind(_passed_exit())
    summary = c.read(c.resolve(cs.prepare()))
    review = c.publish(c.PREP / cs.REVIEW, dict(
        schema=cs.REVIEW_SCHEMA, status='passed', approved=True, blocking_findings=[],
        stage_contract=summary['contract'], stage_contract_sha256=summary['stage_contract_sha256'], reviewer='test',
        required_execution_order=cs.REQUIRED_ORDER))
    qfreeze = cs.freeze(summary['contract'], review)
    cycle_clock.write()
    stand_ins(monkeypatch, None)
    request = cs.driver('collection_qualification', qfreeze)['request']
    root = c.resolve(request).parent
    counter = c.publish(root / 'phases/counterexamples/observed_exit.json', dict(status='passed'))
    audit = c.publish(root / 'phases/engineering_final_audit/observed_exit.json', dict(status='passed'))
    accepted = c.publish(root / 'phases/engineering_final_audit/worker/component_result.json', dict(
        status='accepted_cycle2_cell', engineering=True, game_count=4, training_updates=0, replay_count=212,
        eligible_roots=212, cell_id='engineering'))
    exit_item = _fake_driver_run(request, dict(
        status='passed', counterexamples=counter, engineering_audit=audit, engineering_result=accepted,
        scientific_games=0, training_updates=0, actual_midmove_pause=True, original_clocks_retained=True))
    cs.accept_qualification(exit_item)
    closeout = c.publish(c.PREP / cs.CLOSEOUT, dict(
        schema=cs.CLOSEOUT_SCHEMA, status='passed', actual_driver_exit=exit_item, actual_driver_exit_code=0,
        engineering_games=4, production_launch_approved=False, reviewer='test'))
    prepared = cs.prepare_scientific(exit_item, closeout)
    review = c.publish(c.PREP / cs.SCIENTIFIC_REVIEW, dict(schema=cs.REVIEW_SCHEMA, reviewer='test',
                                                           **prepared['review']['required']))
    return dict(frozen=cs.freeze_scientific(prepared['contract'], review))


# ---------------------------------------------------------------- stand-ins for processes

def stand_ins(monkeypatch, fakes):
    for module in (launch, rl):
        def validate_driver_exit(item, *, paused=False, module=module):
            value = execution.read_bound(item)
            c.require(value['status'] == 'passed' and value['actual_exit_code'] == 0, 'Actual clean driver exit')
            original = module.request(value['request'])
            result = execution.read_bound(value['result'])
            c.require(result['status'] == ('paused' if paused else 'passed'),
                      'Exact completed or clean paused driver state')
            return original, result
        monkeypatch.setattr(module, 'validate_driver_exit', validate_driver_exit)
    monkeypatch.setattr(execution, 'validate_exit', lambda receipt, request_item=None: receipt)
    if fakes is not None:
        monkeypatch.setattr(execution, 'run_stage', fakes.run_stage)
        audit = lambda self, label, root, inputs: self.run(label, 'collection', 'audit', inputs)
        monkeypatch.setattr(pipeline.Driver, 'audit', audit)
        monkeypatch.setattr(rp.Driver, 'audit', audit)


def drive(module, item):
    """pipeline.run (frozen or copied) without the detached release wait; the driver's identity cannot exist."""
    root = c.resolve(item).parent
    error = payload = driver = None
    try:
        driver = module.Driver(item)
        payload = driver.execute()
        c.require(payload['status'] in ('passed', 'paused'), 'Explicit final driver disposition')
    except BaseException:
        error = traceback.format_exc()
    result = dict(status='failed' if error else payload['status'], identity=DRIVER, request=item, payload=payload,
                  error=error, executions=[] if driver is None else driver.executions)
    c.publish(root / 'driver_result.json', result)
    return result


PASSED_CUSTODY = dict(status='passed', forced_retirement=False, cleanup_errors=[], identities=[DRIVER, WORKER])
RETIRED_CUSTODY = dict(status='retired', forced_retirement=True, cleanup_errors=[], identities=[DRIVER, WORKER])


DEFAULT = object()


def observe(item, *, cleanup=(), custody=DEFAULT):
    """The observer's receipts after the driver ended (frozen launch.observer's record shape)."""
    root = c.resolve(item).parent
    result = c.read(root / 'driver_result.json')
    failed = result['status'] == 'failed'
    error = propagation(rerun.DRIVER_EXIT_ZERO) if failed else None
    record = dict(status='failed' if failed or cleanup else 'passed', request=item, identity=DRIVER,
                  observer_identity=OBSERVER, actual_exit_code=1 if failed else 0,
                  custody=(RETIRED_CUSTODY if failed else PASSED_CUSTODY) if custody is DEFAULT else custody,
                  error=error, cleanup_errors=list(cleanup), command=['stand-in'], observed_command=['stand-in'],
                  unix_start=time.time(), unix_end=time.time(), monotonic_start=time.monotonic(),
                  monotonic_end=time.monotonic(), result=c.artifact(root / 'driver_result.json'))
    receipt = c.publish(root / 'observed_driver_exit.json', record)
    c.publish(root / 'observer_result.json', dict(status=record['status'], identity=OBSERVER, request=item,
                                                observed_exit=receipt, exact_observer_absence_still_required=True))
    return receipt


# The observer's cleanup records for each declared cause (cycle 2's c201, c137 and c157 stops): c201's forced
# retirement itself failed with the untracked member (no custody proof); c137 and c157 retired the Job cleanly.
EXITS = {'c201': dict(cleanup=[untracked(details=False)], custody=None), 'c137': dict(), 'c157': dict()}


# ---------------------------------------------------------------- synthetic games and cells

def put(path, value, *, encoded=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (c.canonical(value) + '\n').encode()
    if encoded:
        raw = encode_bytes(raw)
    with path.open('xb') as stream:
        stream.write(raw)
    return dict(path=path.relative_to(c.ROOT).as_posix(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def length(index):
    return 4 + index % 4


def move_value(spec, ply, n, *, tweak=None):
    gid = spec['game_id']
    value = dict(schema='rerun_test_move_v1', game_id=gid, ply=ply, actor=ply % 2, spec=spec, teacher='cycle2_r0',
                 before=dict(game_id=gid, ply=ply, state=dict(terminal=False)),
                 after=dict(game_id=gid, ply=ply + 1, state=dict(terminal=ply + 1 == n)),
                 observer=dict(seat=ply % 2), action=dict(kind='take', ply=ply), result=dict(policy=[ply, 1]),
                 trace=dict(nodes=3 * ply), training_capture=dict(ply=ply, eligible=True))
    if tweak is not None:
        value[tweak] = dict(changed=True)
    return value


def game_value(spec, rows, n):
    return dict(schema='rerun_test_game_v1', spec=spec, route='cpu', teacher='cycle2_r0', reason='completed',
                initial=move_value(spec, 0, n)['before'], final=move_value(spec, n - 1, n)['after'], winner=0, rows=rows)


def write_games(root, cell, plan_item, *, tweak=None):
    """A complete rerun of the cell: every game whole, as the collector saves them."""
    put(root / 'config.json', dict(cell_id=cell['cell_id'], specs=cell['specifications'], plan=plan_item,
                                   engineering=False))
    for index, spec in enumerate(cell['specifications']):
        n, rows = length(index), []
        for ply in range(n):
            changed = tweak[2] if tweak is not None and tweak[:2] == (index, ply) else None
            rows.append(put(root / 'games' / spec['game_id'] / 'moves' / f'{ply:04d}.json',
                            move_value(spec, ply, n, tweak=changed), encoded=True))
        put(root / 'games' / spec['game_id'] / 'game.json', game_value(spec, rows, n))


def committed_count(index, n, complete):
    if complete or index % 4 == 0:
        return n
    return index % n


def write_db(root, rows, scratch, *, wal):
    """A real coordinator decisions table. With wal, the main file and its WAL are copied while the writer is open
    (the state a killed writer leaves); without, the closed database file."""
    build = Path(scratch) / ('dbbuild_' + uuid.uuid4().hex)
    build.mkdir()
    path = build / 'coordinator.sqlite'
    db = sqlite3.connect(path)
    try:
        if wal:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA wal_autocheckpoint=0')
        db.execute('CREATE TABLE decisions(token TEXT PRIMARY KEY,lane TEXT NOT NULL,game_id TEXT NOT NULL,'
                   'ply INTEGER NOT NULL,epoch INTEGER NOT NULL,status TEXT NOT NULL,body TEXT NOT NULL,'
                   'UNIQUE(game_id,ply))')
        db.commit()
        if wal:
            db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        db.executemany('INSERT INTO decisions VALUES (?,?,?,?,?,?,?)', rows)
        db.commit()
        if wal:
            shutil.copyfile(path, root / 'coordinator.sqlite')
            shutil.copyfile(build / 'coordinator.sqlite-wal', root / 'coordinator.sqlite-wal')
            assert (root / 'coordinator.sqlite-wal').stat().st_size > 0
    finally:
        db.close()
    if not wal:
        shutil.copyfile(path, root / 'coordinator.sqlite')


def decision(spec_index, spec, ply, status, source=None):
    token = f"{spec['game_id']}-{ply:04d}"
    lane = f'lane_{spec_index % 4}'
    body = dict(granted=True, token_id=token, lane=lane, epoch=0, game_id=spec['game_id'], ply=ply, status=status,
                before_sha256='0' * 64, owner=LANES[spec_index % 4], response=None)
    if status == 'COMMITTED':
        body['transition'] = dict(sha256='1' * 64, terminal=False, receipt=dict(
            token_id=token, before_sha256='0' * 64, after_sha256='2' * 64, response_sha256='3' * 64,
            next_ply=ply + 1, source=source))
    return (token, lane, spec['game_id'], ply, 0, status, c.canonical(body))


def write_failed_cell(root, cell, plan_item, cause, scratch, *, complete=None, wal=None):
    """The original cell folder a failed collect phase leaves: config, games (committed moves, finished game
    records, one unresolved frontier decision per unfinished game), the coordinator database, lane owner records
    and the failure records of the declared cause."""
    complete = cause != 'c157' if complete is None else complete
    wal = cause == 'c157' if wal is None else wal
    put(root / 'config.json', dict(cell_id=cell['cell_id'], specs=cell['specifications'], plan=plan_item,
                                   engineering=False))
    rows = []
    for index, spec in enumerate(cell['specifications']):
        n = length(index)
        count = committed_count(index, n, complete)
        items = []
        for ply in range(count):
            item = put(root / 'games' / spec['game_id'] / 'moves' / f'{ply:04d}.json', move_value(spec, ply, n),
                       encoded=True)
            items.append(item)
            rows.append(decision(index, spec, ply, 'COMMITTED', item))
        if count == n:
            put(root / 'games' / spec['game_id'] / 'game.json', game_value(spec, items, n))
        elif index % 2:
            # Responded and saved, never committed: a different (never compared) move file at the frontier.
            put(root / 'games' / spec['game_id'] / 'moves' / f'{count:04d}.json',
                dict(move_value(spec, count, n), action=dict(kind='uncommitted')), encoded=True)
            rows.append(decision(index, spec, count, 'RESPONDED'))
        else:
            rows.append(decision(index, spec, count, 'ACTIVE'))
    write_db(root, rows, scratch, wal=wal)
    epoch = root / 'epoch_0000'
    for k, ident in enumerate(LANES):
        put(epoch / f'lane_{k}' / 'owner.json', dict(identity=ident, epoch=0, lane=k, windows_job_assigned=True))
    lane_failure = propagation(rerun.LANE_FAILURE)
    if cause == 'c201':
        put(epoch / 'failure.json', dict(error=lane_failure, no_retry=True))
        put(epoch / 'lane_0' / 'failure.json', dict(error=untracked(), identity=LANES[0], no_retry=True, token=None))
    elif cause == 'c137':
        put(epoch / 'failure.json', dict(error=tb(ValueError, custody.UNSTABLE), no_retry=True))
    elif cause == 'c157':
        put(epoch / 'failure.json', dict(error=lane_failure, no_retry=True))
        put(epoch / 'lane_2' / 'failure.json', dict(error=tb(sqlite3.OperationalError, 'database is locked'),
                                                    identity=LANES[2], no_retry=True, token=None))
    elif cause == 'propagation_only':
        put(epoch / 'failure.json', dict(error=lane_failure, no_retry=True))
    return sum(committed_count(i, length(i), complete) for i in range(len(cell['specifications'])))


WORKER_ERRORS = {'c201': lambda: propagation(rerun.LANE_FAILURE), 'c137': lambda: tb(ValueError, custody.UNSTABLE),
                 'c157': lambda: propagation(rerun.LANE_FAILURE)}


def worker_error(cause):
    return WORKER_ERRORS.get(cause, lambda: propagation(rerun.LANE_FAILURE))()


class FakeRuns:
    """execution.run_stage stand-in: owned-phase receipts as files; failures, tweaks and hooks keyed by
    (driver root folder name, phase label)."""

    def __init__(self, scratch):
        self.scratch = Path(scratch)
        self.failures, self.tweaks, self.hooks = {}, {}, {}

    def fail(self, root_name, label, cause, **options):
        self.failures[(root_name, label)] = (cause, options)

    def hook(self, root_name, label, function):
        self.hooks.setdefault((root_name, label), []).append(function)

    def run_stage(self, folder, *, plan_item, stage_item, release, component, mode, inputs, model, seconds, cpus,
                  callback=lambda: None, semantic_spec=None):
        folder = Path(folder).absolute()
        c.require(not folder.exists(), 'Unique stage attempt; preserve prior failures')
        key = (folder.parent.parent.name, folder.name)
        request = dict(schema='cycle2_owned_stage_request_v1', plan=plan_item, stage=stage_item, release=release,
                       parent=DRIVER, local=dict(unix_start=time.time(), monotonic_start=time.monotonic(),
                                                 seconds=seconds), component=component, mode=mode, inputs=inputs,
                       model=model, cpus=cpus, semantic_spec=semantic_spec)
        request_item = put(folder / 'request.json', request)
        failure = self.failures.get(key)
        if mode == 'collect':
            cell_root, cell = Path(inputs['cell_root']), inputs['cell']
            later = [k for k in self.failures if k[0] == key[0] and k[1].startswith(cell['cell_id'] + '_')]
            if failure is not None:
                write_failed_cell(cell_root, cell, inputs['plan_item'], failure[0], self.scratch, **failure[1].get(
                    'cell', {}))
            elif later:  # a later phase of this cell fails: the collect itself completed every game
                write_failed_cell(cell_root, cell, inputs['plan_item'], None, self.scratch, complete=True, wal=False)
            elif 'amended_rerun_' in cell_root.as_posix():
                write_games(cell_root, cell, inputs['plan_item'], tweak=self.tweaks.get(key))
            value = dict(status='passed', all_cell_games_completed=True, cell=cell['cell_id'])
        elif mode == 'replay':
            value = dict(status='passed_selected_replays', cell=folder.name[:4])
        elif mode == 'audit':
            value = dict(status='accepted_cycle2_cell', cell_id=folder.name[:4], engineering=False)
        else:
            value = dict(status='accepted_cycle2_collection', training_games=4096, assessment_games=256,
                         training_updates=0, engineering_excluded=True, raw_integrity=dict(status='passed'),
                         cells=len(inputs['cell_executions']))
        for function in self.hooks.get(key, []):
            function()
        if failure is not None:
            cause, options = failure
            error = options.get('worker_error') or worker_error(cause)
            worker = put(folder / 'result.json', dict(status='failed', error=error, identity=WORKER,
                                                      request=request_item, stage=stage_item, payload=None))
            receipt = dict(schema='cycle2_observed_stage_exit_v1', status='failed', actual_exit_code=1,
                           error=propagation(rerun.WORKER_EXIT_ZERO), cleanup_errors=list(options.get('cleanup', [])),
                           result=worker, identity=WORKER, supervisor_identity=DRIVER, request=request_item,
                           custody=dict(status='retired', forced_retirement=True, cleanup_errors=[],
                                        identities=[WORKER, MEMBER]),
                           ownership_verified=False, all_owned_absent=False, observed_owned_identities=[WORKER, MEMBER],
                           payload=None)
            item = put(folder / 'observed_exit.json', receipt)
            return dict(status='failed', execution=item, result=worker, payload=None)
        inner = put(folder / 'worker' / 'component_result.json', value)
        receipt = dict(schema='cycle2_observed_stage_exit_v1', status='passed', actual_exit_code=0, error=None,
                       cleanup_errors=[], result=None, identity=WORKER, supervisor_identity=DRIVER, request=request_item,
                       custody=dict(status='passed', identities=[WORKER], cleanup_errors=[]),
                       payload={'result': inner})
        item = put(folder / 'observed_exit.json', receipt)
        return dict(status='passed', execution=item, result=None, payload={'result': inner})


# ---------------------------------------------------------------- incident and rerun steps

def prep(relative):
    return c.PREP / relative


def pause_hook(root_name):
    def publish():
        c.publish(prep('collection') / root_name / 'pause_request.json', dict(schema='cycle3_pause_request_v1',
                                                                            reason='test pause', time=c.now()))
    return publish


def scientific_failure(monkeypatch, fakes, cause, *, cell='c002', exit_options=None, **options):
    """The first scientific driver accepts the cells before `cell` and stops fail-closed in its collect phase."""
    route = through_scientific_freeze(monkeypatch)
    stand_ins(monkeypatch, fakes)
    request = cs.driver('collection', route['frozen'])['request']
    fakes.fail('scientific_driver01', cell + '_collect', cause, **options)
    result = drive(pipeline, request)
    assert result['status'] == 'failed' and rerun.final_line(result['error']) == rerun.OWNED_PHASE_FAILED
    exit_item = observe(request, **(EXITS.get(cause, {}) if exit_options is None else exit_options))
    return dict(route=route, request=request, exit=exit_item)


def rerun_failure(fakes, request, cause, label, **options):
    """A rerun driver (copied pipeline) that stops fail-closed in `label`."""
    fakes.fail(c.resolve(request).parent.name, label, cause, **options)
    result = drive(rp, request)
    assert result['status'] == 'failed' and rerun.final_line(result['error']) == rerun.OWNED_PHASE_FAILED, result['error']
    return observe(request, **EXITS.get(cause, {}))


def review_of(prepared, **changes):
    value = dict(prepared['review']['required'], schema=rerun.REVIEW_SCHEMA, reviewer='test')
    value.update(changes)
    return value


def through_rerun_driver(failed_root, scratch):
    """diagnose -> prepare -> compact review -> freeze -> driver request (the per-incident runbook)."""
    diagnosis = cli.run_diagnose(failed_root, scratch)
    prepared = execution.read_bound(cli.prepare(diagnosis['failed_cell']))
    review = c.publish(c.ROOT / prepared['review']['destination'], review_of(prepared))
    frozen = cli.freeze(prepared['stage_contract'], review)
    request = cli.driver(frozen)['request']
    return dict(diagnosis=diagnosis, prepared=prepared, review=review, frozen=frozen, request=request,
                failed_cell=diagnosis['failed_cell'])


def phases(root_name):
    folder = prep('collection') / root_name / 'phases'
    return sorted(x.name for x in folder.iterdir()) if folder.is_dir() else []
