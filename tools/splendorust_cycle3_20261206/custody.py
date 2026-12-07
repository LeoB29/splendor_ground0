"""Cycle-3 Windows Job custody: bounded member listing (c137) and per-read member records (c201).

Design: docs/engineering/splendorust_cycle3_collection_design_20261206.md, section 4 (4.1 and 4.3).
Only these two behaviours differ from the frozen custodies; everything else (retained handles,
kernel membership proofs, accounting, exit codes, termination, cleanup) is inherited unchanged.

c137. The frozen ``ownership.Kernel.members`` makes eight immediate retries and then raises
``EXACT_JOB_OWNERSHIP: Job list did not stabilize within bounded retries``. Here one member listing
repeats the frozen read until two consecutive reads agree (same process ids), for at most 5 s. The
second read follows the first at once, so a stable Job costs exactly two reads and no pause; a 20 ms
pause comes only after a frozen unstable read or after two reads that disagree. If no two
consecutive reads agree in that time the frozen error is raised
unchanged (same type, same message): fail-closed as today. Any other error of a read propagates at
once, as before. The return value has the frozen type: the list of process ids of the last read.

c201. Every listing is recorded: status, count, process ids, the read attempts (last 8) and, per
member, process id, image name, parent process id and creation time; a member that has already exited
is recorded as gone. The last 64 listings and up to 256 distinct members (least recently seen dropped
first) are kept in memory and saved in every empty-Job proof under the new key PROOF_KEY. Existing
validators check named keys only. The untracked-member check is the frozen one (same condition, same
exception type); its message is the frozen message followed by the recorded member details.
Recording never raises: a failure to describe a member is itself recorded. A member already described
(same pid and creation time) has only its creation time read again; its name and parent are reused.

Users. launch.py (observer custody of the driver) and execution.py (driver custody of each stage
worker) import JobCustody from here. The collector's service.py rebinds its own JobKernel/JobCustody
through bounded(), so the stage worker's lane custodies (control.py) and each lane's service custody
use the same two behaviours.
"""
from collections import OrderedDict, deque
import json
import time

import psutil

from tools.splendorust_collection4096_resume_20261118_v2 import ownership
from tools.splendorust_future_pause_20261122 import service as _frozen

# Frozen messages (ownership.py:75 and service.py:96 / v3 service.py:97), matched exactly.
UNSTABLE = 'EXACT_JOB_OWNERSHIP: Job list did not stabilize within bounded retries'
UNTRACKED = 'Job process accounting includes an untracked member; complete custody cannot be claimed'
DETAILS_SEPARATOR = '; cycle3 member details: '

SETTLE_PAUSE_SECONDS = 0.02
SETTLE_BOUND_SECONDS = 5.0
READ_LOG_SIZE = 64
ATTEMPTS_KEPT = 8
DISTINCT_MEMBERS_KEPT = 256
DETAIL_MEMBERS = 32
DETAIL_READS = 4
PROOF_KEY = 'cycle3_job_member_reads'
RECORD_SCHEMA = 'cycle3_job_member_reads_v1'


def _error_text(error):
    return f'{type(error).__name__}: {error}'


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _complete(row):
    return (row is not None and not row.get('gone') and 'error' not in row
            and row.get('name') is not None and row.get('ppid') is not None)


def describe_members(pids, process_factory=psutil.Process, known=None):
    """One row per listed process id; never raises for a member that vanished or refused access.

    ``known`` maps (pid, creation time) to an earlier complete row. A Windows process keeps its image
    name and parent process id for its whole life, so for a process already described (same pid and
    same creation time) only the creation time is read again and the name and parent are reused.
    psutil's first ppid() of a process enumerates every process on the machine (about 6 ms).
    """
    rows = []
    for pid in pids:
        row = dict(pid=pid, name=None, ppid=None, created=None, gone=False)
        try:
            process = process_factory(pid)
            row['created'] = process.create_time()
            seen = None if known is None else known.get((pid, row['created']))
            if _complete(seen):
                row['name'], row['ppid'] = seen['name'], seen['ppid']
            else:
                row['name'] = process.name()
                row['ppid'] = process.ppid()
        except psutil.NoSuchProcess:
            row['gone'] = True
        except Exception as error:
            row['error'] = _error_text(error)
        rows.append(row)
    return rows


class BoundedMembers:
    """Mixin placed before a frozen JobKernel: c137 settled listing and c201 per-read records."""
    clock = staticmethod(time.monotonic)
    wall = staticmethod(time.time)
    sleep = staticmethod(time.sleep)
    member_process_factory = psutil.Process
    settle_pause_seconds = SETTLE_PAUSE_SECONDS
    settle_bound_seconds = SETTLE_BOUND_SECONDS

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.member_reads = deque(maxlen=READ_LOG_SIZE)
        self.member_reads_total = 0
        self.distinct_members = OrderedDict()

    def members(self, job_handle):
        read = super().members
        deadline = self.clock() + self.settle_bound_seconds
        attempts = deque(maxlen=ATTEMPTS_KEPT)
        total = 0
        previous = None
        while True:
            total += 1
            try:
                current = read(job_handle)
            except ValueError as error:
                if str(error) != UNSTABLE:
                    self._record('error', None, total, attempts, error=_error_text(error))
                    raise
                attempts.append(dict(monotonic=self.clock(), unstable=True))
                current = None
            except BaseException as error:
                self._record('error', None, total, attempts, error=_error_text(error))
                raise
            else:
                attempts.append(dict(monotonic=self.clock(), count=len(current), pids=list(current)))
                if previous is not None and sorted(previous) == sorted(current):
                    self._record('settled', current, total, attempts)
                    return current
            # Pause only after a frozen unstable read or after two reads that disagree; a first
            # successful read (nothing to compare yet) is re-read at once.
            pause = current is None or previous is not None
            previous = current
            remaining = deadline - self.clock()
            if remaining <= 0:
                self._record('unsettled', None, total, attempts)
                raise ValueError(UNSTABLE)
            if pause:
                self.sleep(min(self.settle_pause_seconds, remaining))

    def _record(self, status, result, attempts_total, attempts, *, error=None):
        try:
            self.member_reads_total += 1
            entry = dict(read=self.member_reads_total, status=status, monotonic=self.clock(), unix=self.wall(),
                         count=None if result is None else len(result),
                         pids=None if result is None else list(result),
                         attempts_total=attempts_total, attempts=list(attempts),
                         members=describe_members(result or [], self.member_process_factory,
                                                  self.distinct_members))
            if error is not None:
                entry['error'] = error
            for member in entry['members']:
                key = (member['pid'], member['created'])
                seen = self.distinct_members.get(key)
                if seen is None:
                    seen = self.distinct_members[key] = dict(member, first_read=entry['read'])
                seen['last_read'] = entry['read']
                self.distinct_members.move_to_end(key)
                while len(self.distinct_members) > DISTINCT_MEMBERS_KEPT:
                    self.distinct_members.popitem(last=False)
            self.member_reads.append(entry)
        except Exception as failure:
            try:
                self.member_reads.append(dict(read=self.member_reads_total, status='record_error',
                                              error=_error_text(failure)))
            except Exception:
                pass

    def member_record(self):
        """A detached, JSON-checked snapshot for a custody proof; never raises."""
        record = dict(schema=RECORD_SCHEMA, settle_pause_seconds=self.settle_pause_seconds,
                      settle_bound_seconds=self.settle_bound_seconds, read_log_size=READ_LOG_SIZE,
                      distinct_members_kept=DISTINCT_MEMBERS_KEPT, reads_total=self.member_reads_total)
        try:
            body = dict(reads=list(self.member_reads), distinct_members=list(self.distinct_members.values()))
            record.update(json.loads(_canonical(body)))
        except Exception as error:
            record.update(reads=[], distinct_members=[], error=_error_text(error))
        return record


class RecordingCustody:
    """Mixin placed before a frozen JobCustody: recording kernel, new proof key, explained refusal."""
    kernel_class = None

    def __init__(self, job, *, api=None, process_factory=psutil.Process):
        api = self.kernel_class() if api is None else api
        if not callable(getattr(api, 'member_record', None)):
            raise TypeError('Cycle-3 custody requires a recording bounded kernel')
        super().__init__(job, api=api, process_factory=process_factory)

    def empty_proof(self, *, forced, timeout=5):
        try:
            proof = super().empty_proof(forced=forced, timeout=timeout)
        except RuntimeError as error:
            if str(error) != UNTRACKED:
                raise
            raise RuntimeError(UNTRACKED + DETAILS_SEPARATOR + self.untracked_details()) from error
        proof[PROOF_KEY] = self.api.member_record()
        return proof

    def untracked_details(self):
        try:
            retained = [self.retained[key]['identity'] for key in sorted(self.retained)]
            keys = {(item['pid'], item['created']) for item in retained}
            try:
                accounting = self.api.accounting(ownership.handle_value(self.job.handle))
            except Exception as error:
                accounting = dict(error=_error_text(error))
            record = self.api.member_record()
            unretained = [m for m in record.get('distinct_members', [])
                          if (m.get('pid'), m.get('created')) not in keys]
            nonempty = [r for r in record.get('reads', []) if r.get('count')]
            return _canonical(dict(job_accounting=accounting, retained=retained,
                                   reads_total=record.get('reads_total'),
                                   seen_not_retained=unretained[-DETAIL_MEMBERS:],
                                   last_nonempty_reads=nonempty[-DETAIL_READS:]))
        except Exception as error:
            return 'unavailable (' + _error_text(error) + ')'


def bounded(kernel_base, custody_base):
    """Cycle-3 subclasses of a frozen (JobKernel, JobCustody) pair; the bases stay untouched."""
    class BoundedJobKernel(BoundedMembers, kernel_base):
        pass

    class RecordingJobCustody(RecordingCustody, custody_base):
        kernel_class = BoundedJobKernel

    BoundedJobKernel.__qualname__ = BoundedJobKernel.__name__
    RecordingJobCustody.__qualname__ = RecordingJobCustody.__name__
    return BoundedJobKernel, RecordingJobCustody


# For the frozen future_pause service, used by the observer (launch.py) and the driver (execution.py).
JobKernel, JobCustody = bounded(_frozen.JobKernel, _frozen.JobCustody)
