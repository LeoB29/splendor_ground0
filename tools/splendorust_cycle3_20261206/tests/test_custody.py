"""c137/c201 custody counterexamples (design 4.1, 4.3 and 5.2): fake kernels plus real Windows Jobs."""
from copy import deepcopy
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import psutil
import pytest

from tools.splendorust_cycle3_20261206 import custody as cu
from tools.splendorust_future_pause_20261122 import service as frozen
from tools.splendorust_collection4096_resume_20261118_v2 import ownership


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeKernelBase:
    """Frozen kernel surface (as future_pause test_service.FakeKernel) with scriptable reads."""
    def __init__(self):
        self.rows = {1: dict(created=100.0, alive=True, code=0, name='python.exe', ppid=7),
                     2: dict(created=101.0, alive=True, code=0, name='splendorust.exe', ppid=1)}
        self.total = 2
        self.closed = []
        self.terminations = 0
        self.reads = []
        self.unopenable = set()

    def members(self, job):
        if self.reads:
            item = self.reads.pop(0)
            if isinstance(item, BaseException):
                raise item
            return list(item)
        return [pid for pid, row in self.rows.items() if row['alive']]

    def open(self, pid):
        return None if pid in self.unopenable else pid

    def close(self, handle):
        self.closed.append(handle)

    def belongs(self, handle, job):
        return handle in self.rows

    def alive(self, handle):
        return self.rows[handle]['alive']

    def pid(self, handle):
        return handle

    def creation(self, handle):
        return ownership.FILETIME_EPOCH + int(self.rows[handle]['created'] * 10_000_000)

    def accounting(self, job):
        return dict(total=self.total, active=sum(r['alive'] for r in self.rows.values()), terminated=self.terminations)

    def exit_code(self, handle):
        return self.rows[handle]['code']

    def terminate_job(self, job):
        self.terminations += sum(row['alive'] for row in self.rows.values())
        for row in self.rows.values():
            if row['alive']:
                row.update(alive=False, code=125)

    def process(self, pid):
        row = self.rows.get(pid)
        if row is None or row.get('gone'):
            raise psutil.NoSuchProcess(pid)
        def name():
            if row.get('name_error'):
                raise row['name_error']
            return row['name']
        return SimpleNamespace(create_time=lambda: row['created'], name=name, ppid=lambda: row['ppid'])


Kernel, Custody = cu.bounded(FakeKernelBase, frozen.JobCustody)


def kernel(reads=None):
    api = Kernel()
    clock = FakeClock()
    api.clock, api.sleep, api.wall = clock.clock, clock.sleep, (lambda: 1.75e9)
    api.member_process_factory = api.process
    api.reads = list(reads or [])
    return api, clock


def custody(api=None):
    api = api or kernel()[0]
    return Custody(SimpleNamespace(handle=99), api=api, process_factory=api.process), api


def frozen_custody():
    api = FakeKernelBase()
    return frozen.JobCustody(SimpleNamespace(handle=99), api=api, process_factory=api.process), api


# ---------------------------------------------------------------- c137: bounded settled listing

def test_settling_after_a_disagreement_still_waits_before_the_next_read():
    api, clock = kernel([[1, 2, 3], [1, 2], [2, 1]])
    assert api.members(99) == [2, 1]
    # No pause between the first two reads; one 20 ms pause after they disagree.
    assert clock.sleeps == [cu.SETTLE_PAUSE_SECONDS]
    entry = api.member_reads[-1]
    assert entry['status'] == 'settled' and entry['count'] == 2 and entry['attempts_total'] == 3
    assert [a['pids'] for a in entry['attempts']] == [[1, 2, 3], [1, 2], [2, 1]]
    assert [a['monotonic'] for a in entry['attempts']] == [1000.0, 1000.0, 1000.02]


def test_stable_list_costs_exactly_two_reads_and_no_pause(monkeypatch):
    api, clock = kernel()
    calls = []
    read = FakeKernelBase.members

    def counted(self, job):
        calls.append(job)
        return read(self, job)
    monkeypatch.setattr(FakeKernelBase, 'members', counted)
    assert api.members(99) == [1, 2]
    assert calls == [99, 99] and clock.sleeps == [] and clock.now == 1000.0
    entry = api.member_reads[-1]
    assert entry['attempts_total'] == 2 and [a['monotonic'] for a in entry['attempts']] == [1000.0, 1000.0]


def test_two_disagreeing_reads_pause_each_time_until_agreement():
    api, clock = kernel([[1], [1, 2], [1, 2, 3], [1, 2, 3]])
    assert api.members(99) == [1, 2, 3]
    assert clock.sleeps == [cu.SETTLE_PAUSE_SECONDS] * 2
    assert api.member_reads[-1]['attempts_total'] == 4


def test_frozen_unstable_read_is_retried_and_breaks_consecutive_agreement():
    api, clock = kernel([[1, 2], ValueError(cu.UNSTABLE), [1, 2], [1, 2]])
    assert api.members(99) == [1, 2]
    entry = api.member_reads[-1]
    # The unstable read follows the first read at once; a pause follows the unstable read; the next
    # successful read has nothing to compare with, so its confirming read follows at once.
    assert clock.sleeps == [cu.SETTLE_PAUSE_SECONDS]
    assert entry['attempts_total'] == 4 and entry['attempts'][1] == dict(monotonic=1000.0, unstable=True)
    assert [a['monotonic'] for a in entry['attempts']] == [1000.0, 1000.0, 1000.02, 1000.02]


def test_never_settling_list_is_refused_exactly_within_the_bound():
    api, clock = kernel([[1, 2] if i % 2 else [1, 2, 3] for i in range(1000)])
    with pytest.raises(ValueError) as found:
        api.members(99)
    assert type(found.value) is ValueError and str(found.value) == cu.UNSTABLE
    assert cu.SETTLE_BOUND_SECONDS <= clock.now - 1000.0 <= cu.SETTLE_BOUND_SECONDS + 1e-9
    assert max(clock.sleeps) <= cu.SETTLE_PAUSE_SECONDS
    entry = api.member_reads[-1]
    assert entry['status'] == 'unsettled' and entry['count'] is None and entry['members'] == []
    # One unpaused first read, then 5 s / 20 ms paused reads, give or take one read for float
    # accumulation of the fake clock.
    assert 251 <= entry['attempts_total'] <= 253 and len(entry['attempts']) == cu.ATTEMPTS_KEPT


def test_frozen_read_that_never_stabilizes_is_refused_exactly():
    api, clock = kernel([ValueError(cu.UNSTABLE)] * 1000)
    with pytest.raises(ValueError, match='^EXACT_JOB_OWNERSHIP: Job list did not stabilize within bounded retries$'):
        api.members(99)
    assert clock.now - 1000.0 <= cu.SETTLE_BOUND_SECONDS + 1e-9


def test_never_settling_list_is_refused_within_the_bound_in_real_time():
    api, _ = kernel([[1, 2] if i % 2 else [1, 2, 3] for i in range(100000)])
    api.clock, api.sleep = time.monotonic, time.sleep
    begun = time.monotonic()
    with pytest.raises(ValueError, match='did not stabilize'):
        api.members(99)
    elapsed = time.monotonic() - begun
    assert cu.SETTLE_BOUND_SECONDS <= elapsed < cu.SETTLE_BOUND_SECONDS + 1.0


@pytest.mark.parametrize('error', [OSError('kernel refused'),
                                   ValueError('EXACT_JOB_OWNERSHIP: Unique kernel job PIDs')])
def test_any_other_read_error_propagates_at_once(error):
    api, clock = kernel([error, [1, 2], [1, 2]])
    with pytest.raises(type(error)) as found:
        api.members(99)
    assert found.value is error and clock.sleeps == []
    assert api.member_reads[-1]['status'] == 'error'


# ---------------------------------------------------------------- c201: records and the untracked refusal

def test_untracked_member_is_refused_with_original_prefix_and_recorded_details():
    owned, api = custody()
    api.rows[3] = dict(created=102.0, alive=True, code=0, name='conhost.exe', ppid=2)
    api.unopenable.add(3)
    api.total = 3
    owned.observe()
    assert {key[0] for key in owned.retained} == {1, 2}
    for row in api.rows.values():
        row['alive'] = False
    for forced in (False, True):
        with pytest.raises(RuntimeError) as found:
            owned.empty_proof(forced=forced)
        message = str(found.value)
        assert type(found.value) is RuntimeError and message.startswith(cu.UNTRACKED + cu.DETAILS_SEPARATOR)
        assert str(found.value.__cause__) == cu.UNTRACKED
        details = json.loads(message[len(cu.UNTRACKED + cu.DETAILS_SEPARATOR):])
        assert details['job_accounting']['total'] == 3
        assert details['retained'] == [dict(pid=1, created=100.0), dict(pid=2, created=101.0)]
        unretained = details['seen_not_retained']
        assert [(m['pid'], m['name'], m['ppid'], m['created']) for m in unretained] == [(3, 'conhost.exe', 2, 102.0)]
        assert details['last_nonempty_reads'][-1]['pids'] == [1, 2, 3]
    owned.close()


def test_untracked_condition_is_the_frozen_one():
    """Same inputs, same outcome as the frozen custody; the only proof difference is the new key."""
    def scenarios():
        yield 'normal', lambda api: [row.update(alive=False) for row in api.rows.values()], dict(forced=False)
        yield 'still_live', lambda api: api.rows[1].update(alive=False), dict(forced=False, timeout=.01)
        yield 'nonzero', lambda api: [row.update(alive=False, code=1) for row in api.rows.values()], dict(forced=False)
        yield 'retire', lambda api: api.terminate_job(99), dict(forced=True)
        yield 'untracked', lambda api: [api.__setattr__('total', 3), *[r.update(alive=False) for r in api.rows.values()]], \
            dict(forced=False)
    for name, change, kwargs in scenarios():
        outcomes = []
        for make in (frozen_custody, custody):
            owned, api = make()
            change(api)
            try:
                proof = owned.empty_proof(**kwargs)
                outcomes.append(('proof', {k: v for k, v in proof.items() if k != cu.PROOF_KEY}))
            except RuntimeError as error:
                outcomes.append(('error', str(error).split(cu.DETAILS_SEPARATOR)[0]))
            owned.close()
        assert outcomes[0] == outcomes[1], name


def test_proof_carries_the_new_key_and_the_frozen_keys_unchanged():
    owned, api = custody()
    reference, reference_api = frozen_custody()
    for rows in (api.rows, reference_api.rows):
        for row in rows.values():
            row['alive'] = False
    proof, expected = owned.empty_proof(forced=False), reference.empty_proof(forced=False)
    record = proof.pop(cu.PROOF_KEY)
    assert proof == expected
    assert record['schema'] == cu.RECORD_SCHEMA and record['reads_total'] == len(record['reads']) >= 3
    first = record['reads'][0]
    assert first['status'] == 'settled' and first['count'] == 2
    assert first['members'] == [dict(pid=1, name='python.exe', ppid=7, created=100.0, gone=False),
                                dict(pid=2, name='splendorust.exe', ppid=1, created=101.0, gone=False)]
    assert [(m['pid'], m['first_read']) for m in record['distinct_members']] == [(1, 1), (2, 1)]
    ownership.verify_observations(dict(proof, identity=dict(pid=1, created=100.0)))
    json.dumps(record, allow_nan=False)
    owned.close()
    reference.close()


def test_member_log_and_distinct_members_are_bounded():
    api, _ = kernel()
    for _ in range(100):
        api.members(99)
    record = api.member_record()
    assert len(record['reads']) == cu.READ_LOG_SIZE == 64 and record['reads_total'] == 100
    assert [r['read'] for r in record['reads']] == list(range(37, 101))
    for pid in range(10, 10 + cu.DISTINCT_MEMBERS_KEPT + 50):
        api.rows[pid] = dict(created=200.0 + pid, alive=True, code=0, name='x.exe', ppid=1)
        api.reads = [[pid], [pid]]
        api.members(99)
    distinct = api.member_record()['distinct_members']
    assert len(distinct) == cu.DISTINCT_MEMBERS_KEPT
    assert distinct[-1]['pid'] == 10 + cu.DISTINCT_MEMBERS_KEPT + 49
    assert all(m['pid'] >= 60 for m in distinct)


def test_exited_members_are_recorded_as_gone():
    api, _ = kernel()
    api.rows[1]['gone'] = True
    api.rows[2]['name_error'] = psutil.NoSuchProcess(2)
    api.rows[3] = dict(created=103.0, alive=True, code=0, name='x', ppid=1, name_error=psutil.AccessDenied(3))
    api.reads = [[1, 2, 3], [1, 2, 3]]
    assert api.members(99) == [1, 2, 3]
    one, two, three = api.member_reads[-1]['members']
    assert one == dict(pid=1, name=None, ppid=None, created=None, gone=True)
    assert two == dict(pid=2, name=None, ppid=None, created=101.0, gone=True)
    assert three['gone'] is False and three['error'].startswith('AccessDenied')


def test_a_described_member_is_not_described_again_but_a_reused_pid_is():
    api, _ = kernel()
    calls = []
    factory = api.process

    def counting(pid):
        process = factory(pid)
        def name():
            calls.append(('name', pid))
            return process.name()
        def ppid():
            calls.append(('ppid', pid))
            return process.ppid()
        return SimpleNamespace(create_time=process.create_time, name=name, ppid=ppid)
    api.member_process_factory = counting
    api.members(99)
    assert sorted(calls) == [('name', 1), ('name', 2), ('ppid', 1), ('ppid', 2)]
    first = api.member_reads[-1]['members']
    calls.clear()
    api.members(99)
    assert calls == [] and api.member_reads[-1]['members'] == first
    # Same pid, new creation time: a different process, described afresh.
    api.rows[2].update(created=150.0, name='other.exe', ppid=9)
    api.members(99)
    assert calls == [('name', 2), ('ppid', 2)]
    assert api.member_reads[-1]['members'][1] == dict(pid=2, name='other.exe', ppid=9, created=150.0, gone=False)
    # A described member that has exited is recorded as gone, not from the cache.
    api.rows[1]['gone'] = True
    api.members(99)
    assert api.member_reads[-1]['members'][0] == dict(pid=1, name=None, ppid=None, created=None, gone=True)
    # A first description that failed is not reused.
    api.rows[3] = dict(created=103.0, alive=True, code=0, name='x.exe', ppid=1, name_error=psutil.AccessDenied(3))
    api.reads = [[3], [3]]
    api.members(99)
    del api.rows[3]['name_error']
    api.reads = [[3], [3]]
    api.members(99)
    assert api.member_reads[-1]['members'][0] == dict(pid=3, name='x.exe', ppid=1, created=103.0, gone=False)


def test_recording_failure_never_changes_the_listing(monkeypatch):
    api, _ = kernel()
    def broken(*_args, **_kwargs):
        raise RuntimeError('describe exploded')
    monkeypatch.setattr(cu, 'describe_members', broken)
    assert api.members(99) == [1, 2]
    assert api.member_reads[-1]['status'] == 'record_error'


def test_member_record_is_a_detached_snapshot():
    api, _ = kernel()
    api.members(99)
    snapshot = api.member_record()
    kept = deepcopy(snapshot)
    api.members(99)
    assert snapshot == kept and api.member_record()['reads_total'] == 2


def test_custody_requires_a_recording_kernel():
    plain = FakeKernelBase()
    with pytest.raises(TypeError):
        Custody(SimpleNamespace(handle=99), api=plain, process_factory=plain.process)


def test_cycle3_classes_subclass_the_frozen_ones_unchanged():
    from tools.splendorust_cycle3_collection_20261206 import service
    copy_custody, copy_kernel = service.JobCustody.__mro__[2], service.JobKernel.__mro__[2]
    assert copy_custody.__module__ == copy_kernel.__module__ == 'tools.splendorust_cycle3_collection_20261206.service'
    assert copy_custody.__name__ == 'JobCustody' and copy_kernel.__name__ == 'JobKernel'
    for custody_class, base, kernel_base in ((cu.JobCustody, frozen.JobCustody, frozen.JobKernel),
                                             (service.JobCustody, copy_custody, copy_kernel)):
        assert custody_class.__mro__[2] is base and custody_class.kernel_class.__mro__[2] is kernel_base
        assert custody_class.kernel_class.__mro__[3] is ownership.Kernel
        for name in ('observe', 'verify_declared', 'terminate', 'close'):
            assert getattr(custody_class, name) is getattr(base, name)
        for name in ('accounting', 'exit_code', 'terminate_job', 'open', 'belongs', 'alive', 'creation'):
            assert getattr(custody_class.kernel_class, name) is getattr(kernel_base, name)


# ---------------------------------------------------------------- real Windows Jobs (short-lived python children)

def _child(code, flags=0):
    # flags=0: no console of its own, so no conhost.exe joins the Job (deterministic membership).
    return subprocess.Popen([sys.executable, '-I', '-B', '-c', code], stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)


def _custody_classes():
    from tools.splendorust_cycle3_collection_20261206 import service
    return [pytest.param(cu.JobCustody, id='future_pause_base'), pytest.param(service.JobCustody, id='collector_copy')]


@pytest.mark.skipif(os.name != 'nt', reason='Windows Job Objects')
@pytest.mark.parametrize('custody_class', _custody_classes())
def test_real_job_member_is_recorded_and_clean_exit_proved(custody_class):
    from tools.local_player_qualification_128.clock import _WindowsJob
    proc = _child('import sys; sys.stdin.buffer.read()')
    job = owned = None
    try:
        ident = dict(pid=proc.pid, created=psutil.Process(proc.pid).create_time())
        job = _WindowsJob(proc.pid)
        owned = custody_class(job)
        owned.verify_declared([ident])
        frozen_read = ownership.Kernel().members(ownership.handle_value(job.handle))
        sleeps = []
        owned.api.sleep = sleeps.append
        assert owned.api.members(job.handle) == frozen_read == [proc.pid]
        assert sleeps == [] and owned.api.member_reads[-1]['attempts_total'] == 2
        member = owned.api.member_reads[-1]['members'][0]
        assert member['pid'] == proc.pid and member['ppid'] == os.getpid() and member['gone'] is False
        assert member['created'] == ident['created'] and member['name'].lower().startswith('python')
        proc.stdin.close()
        assert proc.wait(timeout=30) == 0
        proof = owned.empty_proof(forced=False)
        assert proof['status'] == 'passed' and proof['identities'] == [ident] and proof['exit_codes'] == [0]
        assert owned.api.members(job.handle) == []
        record = proof[cu.PROOF_KEY]
        assert record['reads'][-1]['count'] == 0 and any(r['count'] == 1 for r in record['reads'])
        json.dumps(proof, allow_nan=False)
    finally:
        if owned is not None:
            owned.close()
        if job is not None:
            job.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=30)


@pytest.mark.skipif(os.name != 'nt', reason='Windows Job Objects')
def test_real_unwitnessed_short_lived_member_is_refused_with_details():
    from tools.local_player_qualification_128.clock import _WindowsJob
    code = ('import subprocess,sys; sys.stdin.buffer.readline(); '
            'subprocess.run([sys.executable,"-I","-B","-c","pass"],check=True); sys.stdin.buffer.read()')
    proc = _child(code)
    job = owned = None
    try:
        job = _WindowsJob(proc.pid)
        owned = cu.JobCustody(job)
        proc.stdin.write(b'go\n')
        proc.stdin.close()
        assert proc.wait(timeout=60) == 0
        with pytest.raises(RuntimeError) as found:
            owned.empty_proof(forced=False)
        message = str(found.value)
        assert message.startswith(cu.UNTRACKED + cu.DETAILS_SEPARATOR)
        details = json.loads(message[len(cu.UNTRACKED + cu.DETAILS_SEPARATOR):])
        assert details['job_accounting']['total'] >= 2 and len(details['retained']) == 1
        assert details['retained'][0]['pid'] == proc.pid
    finally:
        if owned is not None:
            owned.close()
        if job is not None:
            job.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=30)


@pytest.mark.skipif(os.name != 'nt', reason='Windows Job Objects')
def test_real_console_helper_is_recorded_with_its_parent():
    """CREATE_NO_WINDOW (as the frozen launchers use) makes the child start conhost.exe inside its Job."""
    from tools.local_player_qualification_128.clock import _WindowsJob
    proc = _child('import sys; sys.stdin.buffer.read()', flags=subprocess.CREATE_NO_WINDOW)
    job = owned = None
    try:
        job = _WindowsJob(proc.pid)
        owned = cu.JobCustody(job)
        until = time.monotonic() + 10
        while len(owned.api.members(job.handle)) < 2:
            assert time.monotonic() < until, 'console helper never joined the Job'
        owned.observe()
        helper = [m for m in owned.api.member_reads[-1]['members'] if m['pid'] != proc.pid]
        assert len(helper) == 1 and helper[0]['name'].lower() == 'conhost.exe' and helper[0]['ppid'] == proc.pid
        assert len(owned.retained) == 2
        proc.stdin.close()
        assert proc.wait(timeout=30) == 0
        proof = owned.empty_proof(forced=False)
        assert proof['status'] == 'passed' and len(proof['identities']) == 2
        assert any(m['name'] and m['name'].lower() == 'conhost.exe' for m in proof[cu.PROOF_KEY]['distinct_members'])
    finally:
        if owned is not None:
            owned.close()
        if job is not None:
            job.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=30)
