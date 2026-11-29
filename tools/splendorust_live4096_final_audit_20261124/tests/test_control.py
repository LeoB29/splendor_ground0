import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.splendorust_live4096_final_audit_20261124 import control as c, runner


@pytest.fixture
def output(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'ROOT', tmp_path)
    return c.directory(c.PREPARATION + '/unit_case')


def test_exclusive_durable_save_and_path_api(output):
    first = c.save(output / 'first.json', {'a': 1})
    second = c.save(output, 'nested/second.json', {'b': 2})
    assert c.read(Path(first['path'])) == {'a': 1}
    assert c.read(Path(second['path'])) == {'b': 2}
    with pytest.raises(ValueError, match='Exclusive'):
        c.save(output / 'first.json', {'a': 9})
    assert c.read(output / 'first.json') == {'a': 1}


@pytest.mark.parametrize('name', ['../old.json', '/outside.json', 'x\\y.json', 'x:stream', 'NUL',
                                  'x/../y', 'x//y', 'x./y', 'x /y'])
def test_destination_rejects_aliases_and_traversal(output, name):
    with pytest.raises(ValueError):
        c.save(output, name, {})


def test_old_output_write_forbidden(output):
    with pytest.raises(ValueError, match='Separate'):
        c.save(c.ROOT / 'outputs/splendorust_live4096_resume3_20261123_01/new.json', {})
    assert not (c.ROOT / 'outputs/splendorust_live4096_resume3_20261123_01').exists()


def test_publication_failure_preserves_pending_and_propagates(output, monkeypatch):
    def fail(_): raise OSError('fixture fsync failure')
    monkeypatch.setattr(c.os, 'fsync', fail)
    with pytest.raises(OSError, match='fsync failure'):
        c.save(output, 'failed.json', {'data': 4})
    assert not (output / 'failed.json').exists()
    assert json.loads((output / 'failed.json.pending').read_text()) == {'data': 4}


@pytest.fixture
def clocks(monkeypatch):
    state = SimpleNamespace(mono=10., wall=110.)
    monkeypatch.setattr(c, 'time', SimpleNamespace(monotonic=lambda: state.mono, time=lambda: state.wall))
    plan = {'local_seconds': 100}
    scientific = {'limits': {'total_seconds': 1000, 'process_rss': 100, 'aggregate_rss': 200, 'disk_floor': 50}}
    original = {'monotonic_origin': -100., 'unix_origin': 0.}
    local = {'monotonic_start': 0., 'unix_start': 100.}
    return state, plan, scientific, original, local


@pytest.mark.parametrize('field,value,match', [
    ('mono', 100., 'local'), ('wall', 200., 'local'),
    ('mono', 900., 'Original'), ('wall', 1000., 'Original'),
    ('mono', -101., 'Original'), ('wall', -1., 'Original')])
def test_original_and_tighter_local_dual_clocks(clocks, field, value, match):
    state, plan, scientific, original, local = clocks
    c.clock_check(plan, scientific, original, local)
    setattr(state, field, value)
    with pytest.raises(ValueError, match=match):
        c.clock_check(plan, scientific, original, local)


@pytest.fixture
def boundary(output, clocks, monkeypatch):
    state, plan, scientific, original, local = clocks
    state.rss, state.free, state.alive, state.writes, state.samples = 1, 100, True, [], []
    def memory(): state.samples.append(state.mono); return SimpleNamespace(rss=state.rss)
    monkeypatch.setattr(c, 'psutil', SimpleNamespace(Process=lambda: SimpleNamespace(memory_info=memory)))
    monkeypatch.setattr(c, 'shutil', SimpleNamespace(disk_usage=lambda root: SimpleNamespace(free=state.free)))
    monkeypatch.setattr(c, 'exact_alive', lambda i: state.alive)
    monkeypatch.setattr(c, 'identity', lambda: {'pid': 1, 'created': 1.})
    monkeypatch.setattr(c, 'status', lambda *a: state.writes.append(state.mono))
    return state, c.Boundary(plan, scientific, original, local, output, 'worker', {'pid': 2, 'created': 2.})


def test_resource_cadence_and_progress_are_separate(boundary):
    state, b = boundary
    b(); state.mono += 4; b(); state.mono += 1; b()
    assert state.samples == [10., 15.]
    assert state.writes == [10.]


@pytest.mark.parametrize('what,value,match', [('rss', 101, 'RSS'), ('free', 49, 'disk'), ('alive', False, 'supervising')])
def test_actual_resource_and_parent_failures(boundary, what, value, match):
    state, b = boundary; setattr(state, what, value)
    with pytest.raises(ValueError, match=match): b()


def test_stop_is_checked_even_during_cooldown(boundary):
    state, b = boundary; b(); (b.root / 'stop.json').write_text('{}')
    with pytest.raises(ValueError, match='fail-stop'): b()
    assert len(state.writes) == 1


@pytest.mark.parametrize('change,match', [('clock', 'local'), ('parent', 'supervising'), ('stop', 'fail-stop')])
def test_blocking_durable_progress_cannot_escape_fast_checks(boundary, monkeypatch, change, match):
    state, b = boundary
    def slow(*args):
        if change == 'clock': state.mono = 101
        elif change == 'parent': state.alive = False
        else: (b.root / 'stop.json').write_text('{}')
    monkeypatch.setattr(c, 'status', slow)
    with pytest.raises(ValueError, match=match): b()


def test_slow_progress_uses_completion_cooldown_and_resources_still_check(boundary, monkeypatch):
    state, b = boundary
    def slow(*args): state.writes.append(state.mono); state.mono += 35
    monkeypatch.setattr(c, 'status', slow)
    b(); b()
    assert state.writes == [10.] and state.samples == [10., 45.]


@pytest.fixture
def child_case(output, monkeypatch):
    plan = output / 'freeze.json'; plan.write_text('{}')
    state = SimpleNamespace(closed=False, returncode=None, polls=0, failure=False, finished=False,
                            observed=False, released=False, aggregate=1, rss=1)
    ident = {'pid': 123, 'created': 123.}
    class Process:
        def __init__(self, pid=None): self.pid = pid
        def create_time(self): return 123.
        def memory_info(self): return SimpleNamespace(rss=state.rss)
    class Proc:
        pid = 123
        @property
        def returncode(self): return state.returncode
        def poll(self):
            state.polls += 1
            if state.polls > 2: state.returncode = 1 if state.failure else 0
            return state.returncode
    class Job:
        def __init__(self, pid): self.handle = 4
        def close(self): state.closed = True
    def popen(command, **kwargs):
        c.save(output, 'worker/result.json', dict(status='failed' if state.failure else 'passed',
               identity=ident, plan=c.old.artifact(plan), error='intentional' if state.failure else None))
        return Proc()
    def observe(job, observed):
        observed[(123, 123.)] = ident; state.observed = True
        return state.aggregate
    def finish(proc, i):
        assert i == ident; state.finished = True
        if state.returncode is None: state.returncode = 1
    monkeypatch.setattr(c, 'psutil', SimpleNamespace(Process=Process))
    monkeypatch.setattr(c, '_WindowsJob', Job)
    monkeypatch.setattr(c.subprocess, 'Popen', popen)
    monkeypatch.setattr(c, 'child_environment', lambda: {})
    monkeypatch.setattr(c, 'observe_job', observe)
    monkeypatch.setattr(c, 'ownership_proofs', lambda j: ['bound-proof'])
    monkeypatch.setattr(c, 'verify_observations', lambda r: None)
    monkeypatch.setattr(c, 'finish_exact_process', finish)
    monkeypatch.setattr(c, 'wait_for_absence', lambda *a, **k: None)
    monkeypatch.setattr(c, 'identity', lambda: {'pid': 999, 'created': 999.})
    monkeypatch.setattr(c, 'exact_alive', lambda i: not state.closed)
    monkeypatch.setattr(c.time, 'sleep', lambda n: None)
    class B:
        scientific = {'limits': {'aggregate_rss': 10, 'process_rss': 5}}
        def __call__(self): pass
    return output, plan, state, B()


def test_child_success_requires_actual_exit_and_exact_cleanup(child_case):
    output, plan, state, b = child_case
    _, result = c.owned_child(output, 'worker', plan, c.old.sha(plan), {}, b)
    assert result['status'] == 'passed' and result['actual_exit_code'] == 0
    assert result['cleanup_errors'] == [] and state.closed and state.finished and state.observed
    release = c.read(output / 'worker/release.json')
    assert release['identity'] == {'pid': 123, 'created': 123.} and release['windows_job_assigned']


def test_failed_child_is_preserved_and_never_retried(child_case):
    output, plan, state, b = child_case; state.failure = True
    _, result = c.owned_child(output, 'worker', plan, c.old.sha(plan), {}, b)
    assert result['status'] == 'failed' and result['actual_exit_code'] == 1
    assert result['cleanup_errors'] == [] and result['retries'] == 0 and state.finished and state.closed
    assert c.read(output / 'worker/result.json')['status'] == 'failed'


@pytest.mark.parametrize('field,value', [('aggregate', 20), ('rss', 6)])
def test_child_actual_memory_failure_closes_only_owned_handles(child_case, field, value):
    output, plan, state, b = child_case; setattr(state, field, value)
    _, result = c.owned_child(output, 'worker', plan, c.old.sha(plan), {}, b)
    assert result['status'] == 'failed' and 'RSS' in result['error'] and state.closed and state.finished


def test_membership_failure_during_cleanup_still_closes_job(child_case, monkeypatch):
    output, plan, state, b = child_case
    original = c.observe_job
    def observe(job, observed):
        if state.returncode is not None: raise OSError('membership query failed')
        return original(job, observed)
    monkeypatch.setattr(c, 'observe_job', observe)
    _, result = c.owned_child(output, 'worker', plan, c.old.sha(plan), {}, b)
    assert result['status'] == 'failed' and result['cleanup_errors'] and state.closed and state.finished


def test_invalid_ownership_receipt_is_saved_as_failure(child_case, monkeypatch):
    output, plan, state, b = child_case
    def fail(_): raise ValueError('invalid ownership receipt')
    monkeypatch.setattr(c, 'verify_observations', fail)
    item, result = c.owned_child(output, 'worker', plan, c.old.sha(plan), {}, b)
    assert result['status'] == 'failed' and 'invalid ownership receipt' in result['error']
    assert c.read(Path(item['path'])) == result and state.closed


def test_runner_has_one_source_guard_and_only_saved_acceptance_dispatch():
    tree = ast.parse(Path(runner.__file__).read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert sum(isinstance(n.func, ast.Name) and n.func.id == 'verify_runtime_sources' for n in calls) == 1
    assert sum(isinstance(n.func, ast.Name) and n.func.id == 'verify_study' for n in calls) == 1
    text = Path(runner.__file__).read_text()
    assert 'from .acceptance import verify_study' in text
    assert 'additional_scientific_exceptions=0' in text
    assert 'live.worker' not in text and 'import torch' not in text and 'importlib' not in text
