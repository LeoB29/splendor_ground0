"""Clock-domain recovery tests on the REAL interpreter clocks (no faked get_clock_info).

The failed first live attempt passed every earlier test because those tests replaced
time.get_clock_info with a shared fake clock. These tests never do that.
"""
import ast
import time
from pathlib import Path

import pytest

from tools.splendorust_cycle2_live_recovery_20261201 import recovery_bridge, clock, database, replay
from tools.splendorust_cycle2_live_recovery_20261201 import common as c

PACKAGE_DIR = Path(recovery_bridge.__file__).parent
STATE = dict(schema='test_state_v1', value=1)
MOVE_FIELDS = ('dispatch_monotonic', 'deadline_monotonic', 'received_monotonic', 'observed_monotonic', 'paused_clock',
               'model_deadline_monotonic', 'total_deadline_monotonic')

# Every remaining time.monotonic() read: cycle/phase cutoffs from the release or local stopwatches.
ALLOWED_MONOTONIC = {
    ('common.py', "release['monotonic_origin']<=time.monotonic()<release[prefix+'monotonic_deadline'],'Original cycle cutoff; never a move loss')"),
    ('common.py', "key=(os.getpid(),digest(release));current=time.monotonic()"),
    ('common.py', "_last_resource_check[key]=time.monotonic()"),
    ('common.py', "release['monotonic_origin']<=time.monotonic()<release[prefix+'monotonic_deadline'],'Original cutoff after resource checks')"),
    ('execution.py', "wall, mono = time.time(), time.monotonic()"),
    ('execution.py', "end=time.monotonic()+timeout;handle=ownership.handle_value(custody.job.handle)"),
    ('execution.py', "if time.monotonic()>=end:raise RuntimeError('Live Job still owns members; no complete exit proof')"),
    ('execution.py', "local = dict(unix_start=time.time(), monotonic_start=time.monotonic(), seconds=seconds)"),
    ('execution.py', "start_mono, start_wall = time.monotonic(), time.time()"),
    ('execution.py', "monotonic_start=start_mono, monotonic_end=time.monotonic(), unix_start=start_wall, unix_end=time.time(),"),
    ('execution.py', "until = time.monotonic()+30"),
    ('execution.py', "c.require(time.monotonic()<until, 'Bounded parent release wait'); time.sleep(.025)"),
    ('lane.py', "c.require(min(release['model_unix_deadline']-time.time(),release['model_monotonic_deadline']-time.monotonic())>121.,"),
    ('launcher.py', "seconds=seconds,unix_start=time.time(),monotonic_start=time.monotonic(),boot_identity=release['boot_identity']))"),
    ('launcher.py', "end = time.monotonic()+30"),
    ('launcher.py', "c.require(time.monotonic()<end, 'Bounded detached launch release'); time.sleep(.025)"),
    ('launcher.py', "began_mono,began_wall=time.monotonic(),time.time();observed_command=None"),
    ('launcher.py', "monotonic_start=began_mono,monotonic_end=time.monotonic(),"),
    ('replay.py', "c.require(min(release['model_unix_deadline']-wall,release['model_monotonic_deadline']-time.monotonic())>121.,'Full unchanged replay allowance')"),
    ('transport.py', "c.require(self.owner['limits']['monotonic_deadline']-time.monotonic()>timeout+1,'Full original request allowance remains')"),
}


def _coordinator(tmp_path, *, decision_seconds=120, internal_seconds=119):
    lease = dict(spec=dict(game_id='g0'), plan=dict(path='x', bytes=1, sha256='0' * 64), cell_id='test')
    return database.Coordinator.create(tmp_path / 'coordinator.sqlite', lanes={0: dict(game_id='g0', state=STATE, lease=lease)},
        model_deadline_utc=time.time() + 3600, total_deadline_utc=time.time() + 7200,
        decision_seconds=decision_seconds, internal_seconds=internal_seconds, provenance=dict(test='recovery_clock'))


def _dispatch(coord):
    return coord.try_dispatch(0, epoch=0, game_id='g0', ply=0, before_sha256=database.digest(STATE), owner=dict(test=True))


def test_bridge_passes_and_lists_every_edit():
    value = recovery_bridge.verify()
    assert value['status'] == 'passed'
    assert value['edited'] == sorted(recovery_bridge.EDITS)
    assert len(value['modules']) == len(recovery_bridge.ORIGINAL_SHA256) == 31


def test_bridge_refuses_changed_original(monkeypatch):
    monkeypatch.setitem(recovery_bridge.ORIGINAL_SHA256, 'clock.py', '0' * 64)
    with pytest.raises(ValueError, match='Frozen original bytes'):
        recovery_bridge.verify()


def test_bridge_refuses_undeclared_edit(monkeypatch):
    edits = dict(recovery_bridge.EDITS)
    edits['clock.py'] = edits['clock.py'][:-1]
    monkeypatch.setattr(recovery_bridge, 'EDITS', edits)
    with pytest.raises(ValueError, match='only declared replacements'):
        recovery_bridge.verify()


def test_this_interpreter_has_two_clocks_and_the_original_check_refuses():
    from tools.splendorust_cycle2_live_downstream_20261129 import clock as original
    assert time.get_clock_info('monotonic').implementation != time.get_clock_info('perf_counter').implementation
    token = dict(granted=True, status='ACTIVE', token_id='t', clock_domain=original.boot_id(),
                 decision_seconds=120., internal_seconds=119.)
    with pytest.raises(ValueError, match='Same qualified monotonic/performance hardware clock domain'):
        original.admitted_start(token, 120.)


def test_real_database_token_is_admitted(tmp_path):
    coord = _coordinator(tmp_path)
    token = _dispatch(coord)
    assert token['granted'] is True and token['move_clock'] == 'perf_counter'
    meta = coord.meta_snapshot()
    assert meta['schema'] == 'cooperative_pause_coordinator_perf_counter_v1'
    start = clock.admitted_start(token, 120.)
    assert start <= time.perf_counter_ns() < start + 120_000_000_000
    assert abs(start / 1e9 - token['dispatch_monotonic']) < 1e-6


def test_token_without_move_clock_is_refused(tmp_path):
    token = dict(_dispatch(_coordinator(tmp_path)))
    del token['move_clock']
    with pytest.raises(ValueError, match='perf_counter hardware clock domain'):
        clock.admitted_start(token, 120.)


def _original_coordinator(tmp_path):
    from tools.splendorust_cycle2_downstream_20261129 import database as original
    lease = dict(spec=dict(game_id='g0'), plan=dict(path='x', bytes=1, sha256='0' * 64), cell_id='test')
    return original, original.Coordinator.create(tmp_path / 'original.sqlite', lanes={0: dict(game_id='g0', state=STATE, lease=lease)},
        model_deadline_utc=time.time() + 3600, total_deadline_utc=time.time() + 7200, provenance=dict(test='original_clock'))


def test_original_database_token_is_refused(tmp_path):
    """Tokens of the failed design (time.monotonic, no declared move clock) cannot enter a recovery move."""
    original, coord = _original_coordinator(tmp_path)
    token = coord.try_dispatch(0, epoch=0, game_id='g0', ply=0, before_sha256=original.digest(STATE), owner=dict(test=True))
    assert 'move_clock' not in token
    with pytest.raises(ValueError, match='perf_counter hardware clock domain'):
        clock.admitted_start(token, 120.)


def test_original_database_refuses_an_immediate_real_receipt(tmp_path):
    """The latent second bug: a perf_counter receipt is compared with a time.monotonic 'now'."""
    lead = time.perf_counter() - time.monotonic()
    if lead < 0.002:
        pytest.skip(f'perf_counter currently leads monotonic by {lead * 1000:.1f} ms; refusal not observable')
    original, coord = _original_coordinator(tmp_path)
    token = coord.try_dispatch(0, epoch=0, game_id='g0', ply=0, before_sha256=original.digest(STATE), owner=dict(test=True))
    receipt = dict(token_id=token['token_id'], status='ok', accepted=True, source=dict(path='x', bytes=1, sha256='1' * 64),
                   response_sha256='2' * 64, received_monotonic=time.perf_counter_ns() / 1e9, received_utc=time.time())
    with pytest.raises(ValueError, match='Trusted receipt is within the original active-move clock'):
        coord.record_response(token['token_id'], response_sha256='2' * 64, receipt=receipt)


def test_receipt_recorded_immediately_after_real_move(tmp_path):
    """The failed design compared a perf_counter receipt with a monotonic 'now' (about 28 ms behind)."""
    coord = _coordinator(tmp_path)
    token = _dispatch(coord)
    received = time.perf_counter_ns()
    receipt = dict(token_id=token['token_id'], status='ok', accepted=True, source=dict(path='x', bytes=1, sha256='1' * 64),
                   response_sha256='2' * 64, received_monotonic=received / 1e9, received_utc=time.time())
    bound = coord.record_response(token['token_id'], response_sha256='2' * 64, receipt=receipt)
    assert bound['receipt'] == receipt


def test_real_forfeit_observation_after_full_allowance(tmp_path):
    coord = _coordinator(tmp_path, decision_seconds=1, internal_seconds=1)
    token = _dispatch(coord)
    time.sleep(1.05)
    receipt = dict(token_id=token['token_id'], source=dict(path='x', bytes=1, sha256='1' * 64), accepted=False, status='timeout',
                   deadline_proved=True, kind='external_deadline', observed_utc=time.time(), observed_monotonic=time.perf_counter())
    outcome = dict(reason='timeout_forfeit', no_retry=True, winner=1, move=dict(path='m', bytes=1, sha256='3' * 64), classification='x')
    row = coord.record_forfeit(token['token_id'], receipt=receipt, outcome=outcome)
    assert row['terminal'] is True


def test_real_replay_token_is_admitted():
    release = dict(model_unix_deadline=time.time() + 3600, model_monotonic_deadline=time.monotonic() + 3600,
                   unix_deadline=time.time() + 7200)
    token = replay.admission(STATE, dict(game_id='g0'), 0, release)
    assert token['move_clock'] == 'perf_counter'
    start = clock.admitted_start(token, 120.)
    assert start <= time.perf_counter_ns()


def test_static_clock_domains():
    """Every time.monotonic()/monotonic_ns() call in code (not docstrings) is a declared cutoff or stopwatch."""
    found = set()
    for path in sorted(PACKAGE_DIR.glob('*.py')):
        if path.name == 'recovery_bridge.py':
            continue
        source = path.read_text(encoding='utf-8')
        lines = source.splitlines()
        for node in ast.walk(ast.parse(source)):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == 'time' and node.func.attr in ('monotonic', 'monotonic_ns')):
                assert node.func.attr == 'monotonic', f'No monotonic_ns move stamp: {path.name}:{node.lineno}'
                text = lines[node.lineno - 1].strip()
                found.add((path.name, text))
                assert not any(field in text for field in MOVE_FIELDS) or 'release[' in text, \
                    f'Move-clock field compared with time.monotonic: {path.name}: {text}'
    assert found == ALLOWED_MONOTONIC


def test_every_recovery_output_root_is_publishable():
    """Attempt R1 failed because its live OUT was outside the frozen cycle publisher allowlist."""
    import inspect
    source = inspect.getsource(c.root.publish)
    allowed = (c.root.OUT, c.root.PREP, c.ROOT / 'outputs/splendorust_cycle2_collection_20261125_01',
               c.ROOT / 'outputs/splendorust_cycle2_training_20261125_01', c.ROOT / 'outputs/splendorust_cycle2_live_20261125_01')
    assert 'allowed = (OUT, PREP,' in source
    for path in (c.OUT / 'cells/operational/config.json', c.PREP / 'scientific_driver02/driver_request.json',
                 c.PREP / 'spools/x.json', c.OUT / 'cells/main_00/epoch_0000/lane_0/start.json'):
        assert c.allowed_output(path)
        assert any(path.is_relative_to(p) for p in allowed)
    assert not c.OUT.is_relative_to(c.ROOT / 'outputs/splendorust_cycle2_live_20261125_01')


def test_recovery_namespace_is_separate():
    assert c.OUT == c.root.PREP / 'live_recovery_20261201' / 'live_r02'
    assert c.PREP == c.root.PREP / 'live_recovery_20261201'
    assert c.PACKAGE == 'tools.splendorust_cycle2_live_recovery_20261201'
    assert not c.allowed_output(c.ROOT / 'outputs/splendorust_cycle2_live_20261125_01/x.json')
    assert not c.allowed_output(c.root.PREP / 'live/downstream_c201_01/x.json')
