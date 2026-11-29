"""Owned saved-service phase workers and content-checked semantic reuse.

No current audit is controlled here. All writes belong to the separate future
namespaces; model/search libraries are never executed. A returned candidate is
not committed: the caller retains authority over checkpoint sequence and tip.
"""
from copy import deepcopy
import argparse
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import psutil

from . import checkpoints, content
from tools.splendorust_future_pause_20261122.receipts import safe_path, _path_parts, _not_link
from tools.splendorust_live4096_resume3_20261123 import common as old
from tools.splendorust_live4096_resume3_20261123.live import shared_records
from tools.splendorust_collection4096_20261115.owner import child_environment, wait_for_absence
from tools.splendorust_collection4096_resume_20261118_v2.ownership import (
    observe_job, ownership_proofs, verify_observations, finish_exact_process, METHOD)
from tools.local_player_qualification_128.clock import _WindowsJob

ROOT = old.ROOT
PACKAGE = 'tools.splendorust_phased_verification_20261124'
PREPARATION = 'outputs/splendorust_phased_verification_preparation_20261124_01'
OUTPUT = 'outputs/splendorust_phased_verification_20261124_01'
OPERATIONS = ('fast', 'original', 'fixture_success', 'fixture_failure', 'fixture_exit_nonzero')
TOTAL_DEADLINE_UTC = 1795909601.973923
GiB = 1024**3
require = content.require


def identity():
    return dict(pid=os.getpid(), created=psutil.Process().create_time())


def exact_alive(value):
    checkpoints._identity(value)
    try: return psutil.Process(value['pid']).create_time() == value['created']
    except psutil.NoSuchProcess: return False


def _relative(path):
    original = str(path); parsed = Path(path)
    name = parsed.relative_to(ROOT).as_posix() if parsed.is_absolute() else (original if type(path) is str else parsed.as_posix())
    _path_parts(name)
    require(name.startswith(PREPARATION+'/') or name.startswith(OUTPUT+'/'), 'Only separate future verification output')
    return name


def _save(directory, name, value):
    relative = _relative(directory)+'/'+name; _path_parts(relative)
    path = safe_path(ROOT, relative, existing=False)
    pending = safe_path(ROOT, relative+'.pending', existing=False)
    require(not path.exists(), 'Never overwrite phase evidence or failures')
    raw = content.canonical(value)+b'\n'
    with pending.open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    require(not path.exists(), 'Exclusive phase publication'); _not_link(pending)
    os.rename(pending, path)
    return dict(path=relative, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def _artifact(path):
    path = Path(path); raw = path.read_bytes()
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def _external(spec):
    return [x for x in checkpoints._merge([spec['original_plan'], *spec['checker_sources'], *spec['inputs']])
            if Path(x['path']).is_absolute()]


def new_epoch(spec, boundary=lambda:None):
    return content.FreshContentEpoch(ROOT, boundary=boundary, external_inputs=_external(spec))


def validate_limits(limits):
    require(type(limits) is dict and set(limits) == {'root', 'total_deadline_utc', 'local_seconds',
            'process_rss_bytes', 'aggregate_rss_bytes', 'disk_floor_bytes', 'audit_cpus'}, 'Exact owned phase limits')
    require(Path(limits['root']).absolute() == ROOT.absolute(), 'Exact workspace root')
    require(type(limits['total_deadline_utc']) in (int, float) and limits['total_deadline_utc'] == TOTAL_DEADLINE_UTC,
            'Unchanged original absolute total deadline')
    require(type(limits['local_seconds']) in (int, float) and math.isfinite(limits['local_seconds']) and
            0 < limits['local_seconds'] <= 21600, 'Bounded local phase allowance at most six hours')
    for key, value in [('process_rss_bytes', 2*GiB), ('aggregate_rss_bytes', 8*GiB), ('disk_floor_bytes', 5*GiB)]:
        require(type(limits[key]) is int and limits[key] == value, 'Unchanged phase resource limit: '+key)
    require(limits['audit_cpus'] == [2] and type(limits['audit_cpus'][0]) is int, 'Saved audit CPU2 only')
    return limits


class Boundary:
    def __init__(self, limits, local, callback=lambda:None, parent=None):
        self.limits = validate_limits(limits); self.local = local; self.callback = callback; self.parent = parent
        require(set(local) == {'monotonic_start', 'unix_start'} and all(type(x) in (int, float) and
                math.isfinite(x) and x > 0 for x in local.values()), 'Exact finite original phase start')
        self.last = -1.; self.peak_rss = 0

    def __call__(self):
        self.callback(); now = time.monotonic()
        require(now < self.local['monotonic_start']+self.limits['local_seconds'] and
                time.time() < min(self.limits['total_deadline_utc'], self.local['unix_start']+self.limits['local_seconds']),
                'Original phase-local and global deadlines retained')
        if now-self.last >= .5:
            self.last = now
            if self.parent is not None: require(exact_alive(self.parent), 'Exact phase owner remains alive')
            rss = psutil.Process().memory_info().rss; self.peak_rss = max(self.peak_rss, rss)
            require(rss <= self.limits['process_rss_bytes'], 'Actual phase process RSS bound')
            require(shutil.disk_usage(ROOT).free >= self.limits['disk_floor_bytes'], 'Actual free disk floor')


def fresh_guard(spec, epoch, *, boundary=lambda:None, operation='fast'):
    """Dynamic facts cannot be imported from a semantic cache."""
    checkpoints._spec(spec); checkpoints._epoch(ROOT, epoch)
    require(operation in OPERATIONS, 'Declared saved-only operation')
    require(operation != 'fixture_success' or (spec['phase'] == 'fixture_success' and not spec['parameters']['receipts']),
            'A passing synthetic fixture cannot claim closed-service semantics')
    scientific = checkpoints._read(epoch, spec['original_plan'])
    require(content.canonical(spec['parameters']['codec']) == content.canonical(shared_records.codec_parameters()),
            'Current codec equals the prospectively bound codec')
    console = scientific['console_executable']
    require(console in spec['checker_sources'], 'Exact original console executable belongs to checker closure')
    epoch.verify_artifact(console)
    interpreter = spec['parameters']['python']
    content.descriptor(interpreter)
    require(interpreter in spec['checker_sources'], 'Explicit Python interpreter belongs to exact checker closure')
    epoch.verify_artifact(interpreter)
    claim = checkpoints._read(epoch, scientific['recovery']['original_claim'])
    require(claim['unix_origin']+scientific['limits']['total_seconds'] == TOTAL_DEADLINE_UTC,
            'Original claim and scientific limits establish unchanged absolute deadline')
    require(not exact_alive(claim['identity']), 'Original owner remains absent')
    for item in spec['parameters']['receipts']:
        boundary(); require(item in spec['inputs'], 'Each closed service receipt is in exact phase closure')
        ending = checkpoints._read(epoch, item)
        require(ending['error'] is None and ending['exact_owned_absence'] is True, 'Original service closed with exact cleanup')
        for ident in [ending['identity'], *ending['owned_identities']]:
            require(not exact_alive(ident), 'Every original service and owned identity remains absent')
    return scientific


def _command(interpreter, attempt, request_sha):
    return [str(old.resolve(interpreter)), '-B', '-u', '-m', PACKAGE+'.engine', 'worker',
            '--attempt', attempt, '--request-sha256', request_sha]


def _wait_release(attempt, request_item, request):
    path = safe_path(ROOT, attempt+'/release.json', existing=False)
    end = min(time.monotonic()+30., request['local']['monotonic_start']+request['limits']['local_seconds'])
    while not path.exists():
        require(time.monotonic() < end and exact_alive(request['parent']), 'Bounded release with exact live parent')
        time.sleep(.025)
    release = old.decode_bytes(path.read_bytes())
    require(release == dict(identity=identity(), parent=request['parent'], request=request_item,
                phase_key=request['phase_key'], windows_job_assigned=True), 'Exact source-bound kernel-owned release')


def _source_guard(spec, epoch, scientific):
    from tools.future_training_rules_20261021 import verify_runtime_sources
    receipt = verify_runtime_sources()  # Exactly once at this evaluator's startup.
    require(receipt == scientific['corrected_source_receipt'], 'Actual corrected rules startup receipt')
    require(old.normalized(sys.executable) == old.resolve(spec['parameters']['python']),
            'Actual phase Python interpreter matches explicit frozen runtime')
    engine_item = _artifact(Path(__file__))
    require(engine_item in spec['checker_sources'], 'This exact owned worker source is frozen')
    for item in spec['checker_sources']: epoch.verify_artifact(item)
    require('torch' not in sys.modules, 'Saved-only verification never imports learned model runtime')
    return receipt


def _check_closure(spec, closure):
    require(content.canonical(closure) == content.canonical(dict(artifacts=spec['inputs'],
        path_sets=spec['path_sets'], absences=spec['absences'])), 'Exact service read closure, directory sets and absences')


def _compute(spec, scientific, operation, boundary, epoch):
    if operation in ('fixture_success', 'fixture_failure', 'fixture_exit_nonzero'):
        epoch.read_verified(spec['original_plan'])
        if operation == 'fixture_failure': raise ValueError('Intentional preserved semantic phase fixture failure')
        return dict(fixture=True, status='passed', inputs=len(spec['inputs'])), dict(
            artifacts=spec['inputs'], path_sets=spec['path_sets'], absences=spec['absences'])
    from . import service
    receipts = spec['parameters']['receipts']
    if operation == 'fast':
        closure = content.EvidenceClosure()
        proof = service.verify_services(receipts, scientific, boundary, evidence=closure)
        observed = closure.result()
    else:
        from tools.splendorust_live4096_resume3_20261123.live import transport
        observed = service.service_artifacts(receipts, scientific)
        proof = transport.verify_services(receipts, scientific, boundary)
        require(service.service_artifacts(receipts, scientific) == observed, 'Original verifier source closure remains unchanged')
    _check_closure(spec, observed)
    return proof, observed


def _worker(attempt, request_sha):
    attempt = _relative(attempt); request_path = safe_path(ROOT, attempt+'/request.json')
    request_item = _artifact(request_path)
    require(request_item['sha256'] == request_sha, 'Exact parent-launched request bytes')
    request = old.decode_bytes(request_path.read_bytes()); spec_item = request['spec']
    require(spec_item['path'] == attempt+'/spec.json', 'Exact attempt-local phase specification')
    validate_limits(request['limits']); _wait_release(attempt, request_item, request)
    process = psutil.Process(); process.cpu_affinity(request['limits']['audit_cpus'])
    boundary = Boundary(request['limits'], request['local'], parent=request['parent'])
    spec = old.read(safe_path(ROOT, spec_item['path']))
    require(_artifact(ROOT/spec_item['path']) == spec_item and spec['phase_key'] == request['phase_key'], 'Exact released phase key')
    error = payload = sources = None; started = time.monotonic(); epoch = new_epoch(spec, boundary)
    try:
        boundary(); scientific = fresh_guard(spec, epoch, boundary=boundary, operation=request['operation'])
        sources = _source_guard(spec, epoch, scientific)
        if not request['operation'].startswith('fixture_'):
            checkpoints._fresh(epoch, spec)
        proof, closure = _compute(spec, scientific, request['operation'], boundary, epoch)
        _check_closure(spec, closure)
        fresh_guard(spec, epoch, boundary=boundary, operation=request['operation'])
        boundary(); metrics = epoch.finish()
        require(process.cpu_affinity() == [2] and 'torch' not in sys.modules, 'Saved-only worker affinity and runtime retained')
        payload = dict(proof=proof, closure=closure, metrics=metrics)
    except BaseException:
        error = traceback.format_exc()
    result = dict(status='passed' if error is None else 'failed', error=error, identity=identity(), role='phase_worker',
        phase_key=spec['phase_key'], original_plan=spec['original_plan'], request=request_item, operation=request['operation'],
        payload=payload, corrected_source_receipt=sources, elapsed_seconds=time.monotonic()-started,
        peak_rss=boundary.peak_rss, model_calls=0, new_games=0, retries=0)
    _save(attempt, 'result.json', result)
    return 1 if error is not None else (7 if request['operation'] == 'fixture_exit_nonzero' else 0)


def validate_execution(execution, result, request_item, request, spec, scientific):
    require(execution['status'] == 'passed' and type(execution['actual_exit_code']) is int and
        execution['actual_exit_code'] == 0 and execution['cleanup_errors'] == [] and execution['error'] is None,
        'Actual clean phase-worker exit0 required')
    require(execution['role'] == result['role'] == 'phase_worker' and execution['request'] == result['request'] == request_item and
        execution['operation'] == result['operation'] == request['operation'] and execution['identity'] == result['identity'] and
        execution['phase_key'] == result['phase_key'] == request['phase_key'] == spec['phase_key'] and
        execution['original_plan'] == result['original_plan'] == spec['original_plan'], 'Exact executed role/request/phase/science')
    require(result['status'] == 'passed' and result['error'] is None and type(result['payload']) is dict,
            'Complete actual passed semantic worker result')
    expected = _command(spec['parameters']['python'], request_item['path'].rsplit('/',1)[0], request_item['sha256'])
    require(execution['command'] == expected and execution['observed_command'] == expected, 'Exact observed source-bound worker command')
    for clock in ('monotonic', 'unix'):
        start, end = execution[clock+'_start'], execution[clock+'_end']; origin = request['local'][clock+'_start']
        require(all(type(x) in (int,float) and math.isfinite(x) for x in (start,end,origin)) and
                0 < origin <= start <= end <= origin+request['limits']['local_seconds'], 'Actual execution within original local phase clock')
    require(execution['unix_end'] <= request['limits']['total_deadline_utc'] == TOTAL_DEADLINE_UTC,
            'Actual phase exit within original absolute total deadline')
    verify_observations(execution)
    for ident in [execution['identity'], *execution['observed_owned_identities']]:
        require(not exact_alive(ident), 'Exact phase worker and all owned identities absent')


def run_phase(spec, attempt_dir, limits, *, operation='fast', boundary=lambda:None):
    """Run one new owned attempt. Failures return preserved evidence, never retry."""
    checkpoints._spec(spec); validate_limits(limits); require(operation in OPERATIONS, 'Declared operation')
    attempt = _relative(attempt_dir); folder = ROOT/attempt
    require(not folder.exists(), 'Unique new phase attempt; old attempts remain preserved')
    checkpoints._directory(ROOT, attempt)
    local = dict(monotonic_start=time.monotonic(), unix_start=time.time())
    spec_item = _save(attempt, 'spec.json', spec)
    request = dict(spec=spec_item, phase_key=spec['phase_key'], parent=identity(), limits=deepcopy(limits),
                   local=local, operation=operation)
    request_item = _save(attempt, 'request.json', request)
    watch = Boundary(limits, local, boundary)
    epoch = new_epoch(spec, watch)
    try:
        watch(); scientific = fresh_guard(spec, epoch, boundary=watch, operation=operation)
    except BaseException:
        failure = dict(status='failed', error=traceback.format_exc(), phase_key=spec['phase_key'],
            original_plan=spec['original_plan'], request=request_item, operation=operation, child_launched=False,
            actual_exit_code=None, identity=None, cleanup_errors=[], model_calls=0, new_games=0, retries=0)
        item = _save(attempt, 'admission_failure.json', failure)
        return dict(status='failed', result=None, execution=failure, execution_artifact=item, candidate=None,
                    reference=None, proof=None, metrics={}, failed_attempt_preserved=True)
    command = _command(spec['parameters']['python'], attempt, request_item['sha256'])
    proc = job = ident = None; observed = {}; proofs = []; cleanup = []; error = None
    observed_command = None; began_mono = time.monotonic(); began_utc = time.time(); peak = 0
    try:
        with (folder/'stdout.log').open('xb') as stdout, (folder/'stderr.log').open('xb') as stderr:
            env = child_environment(); env['PYTHONDONTWRITEBYTECODE'] = '1'
            proc = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            process = psutil.Process(proc.pid); ident = dict(pid=proc.pid, created=process.create_time())
            observed_command = process.cmdline(); require(observed_command == command, 'Exact launched worker command')
            job = _WindowsJob(proc.pid); observe_job(job, observed)
            require(ident in observed.values(), 'Owned exact phase root before release')
            _save(attempt, 'release.json', dict(identity=ident, parent=request['parent'], request=request_item,
                phase_key=spec['phase_key'], windows_job_assigned=True))
            while proc.poll() is None:
                watch(); rss = observe_job(job, observed)+psutil.Process().memory_info().rss; peak = max(peak,rss)
                require(rss <= limits['aggregate_rss_bytes'], 'Actual aggregate phase RSS bound')
                for value in observed.values():
                    if exact_alive(value): require(psutil.Process(value['pid']).memory_info().rss <= limits['process_rss_bytes'],
                                                  'Actual owned process RSS bound')
                time.sleep(.1)
            watch(); require(proc.returncode == 0, 'Actually observed phase worker exit0')
    except BaseException:
        error = traceback.format_exc()
    finally:
        if job is not None:
            try: observe_job(job, observed); proofs = ownership_proofs(job)
            except BaseException: cleanup.append(traceback.format_exc())
            finally:
                try: job.close()
                except BaseException: cleanup.append(traceback.format_exc())
        if proc is not None:
            try: finish_exact_process(proc, ident)
            except BaseException: cleanup.append(traceback.format_exc())
        try:
            wait_for_absence(list(observed.values()), seconds=5.)
            for value in observed.values():
                if exact_alive(value): cleanup.append('Exact phase identity still alive: '+repr(value))
        except BaseException:
            cleanup.append(traceback.format_exc())
    result_item = result = None
    try:
        if (folder/'result.json').exists():
            result_item = _artifact(folder/'result.json')
            result = old.read(folder/'result.json')
    except BaseException:
        error = (error or '')+'\nInvalid preserved worker result:\n'+traceback.format_exc()
    execution = dict(status='passed' if error is None and not cleanup else 'failed', error=error, cleanup_errors=cleanup,
        actual_exit_code=None if proc is None else proc.returncode, identity=ident, role='phase_worker',
        phase_key=spec['phase_key'], original_plan=spec['original_plan'], request=request_item, operation=operation,
        command=command, observed_command=observed_command, result=result_item, observed_owned_identities=list(observed.values()),
        ownership_method=METHOD, job_membership_observations=proofs, monotonic_start=began_mono, monotonic_end=time.monotonic(),
        unix_start=began_utc, unix_end=time.time(), peak_aggregate_rss=peak, model_calls=0, new_games=0, retries=0)
    if execution['status'] == 'passed':
        try:
            validate_execution(execution, result, request_item, request, spec, scientific)
            fresh_guard(spec, epoch, boundary=watch, operation=operation); epoch.finish()
        except BaseException:
            execution['status'] = 'failed'; execution['error'] = traceback.format_exc()
    execution_item = _save(attempt, 'observed_exit.json', execution)
    candidate = checkpoints.write_candidate(ROOT, attempt, spec, result_item) if result_item is not None else None
    return dict(status=execution['status'], result=result_item, execution=execution, execution_artifact=execution_item,
        candidate=candidate if execution['status']=='passed' else None, pending_candidate=candidate,
        reference=None, proof=result['payload']['proof'] if execution['status']=='passed' else None,
        metrics=dict(elapsed_seconds=time.monotonic()-local['monotonic_start'], peak_aggregate_rss=peak),
        failed_attempt_preserved=execution['status']!='passed')


def reuse_phase(reference, spec, limits=None, *, epoch, operation='fast', boundary=lambda:None):
    """Fresh content/dynamic checks, then saved proof; never call semantic service."""
    if limits is not None: validate_limits(limits)
    boundary()
    require(time.time() < TOTAL_DEADLINE_UTC, 'Original total deadline before cached-phase admission')
    scientific = fresh_guard(spec, epoch, boundary=boundary, operation=operation)
    checked = checkpoints.validate_completion(ROOT, reference['commit'], spec, epoch=epoch,
        expected_sequence=reference['sequence'], expected_previous=reference['previous'], exact_alive=exact_alive)
    commit = checkpoints._read(epoch, reference['commit']); completion = checkpoints._read(epoch, commit['completion'])
    execution = checkpoints._read(epoch, completion['execution']); candidate = checkpoints._read(epoch, completion['candidate'])
    result = checkpoints._read(epoch, candidate['worker_result']); request_item = execution['request']
    request = checkpoints._read(epoch, request_item)
    require(request['operation'] == operation and request['spec']['path'] == request_item['path'].rsplit('/',1)[0]+'/spec.json',
            'Exact intended cached operation and local spec')
    require(checkpoints._read(epoch, request['spec']) == spec, 'Original phase specification unchanged')
    validate_limits(request['limits']); validate_execution(execution, result, request_item, request, spec, scientific)
    _check_closure(spec, result['payload']['closure'])
    fresh_guard(spec, epoch, boundary=boundary, operation=operation); boundary()
    return dict(status='passed', result=candidate['worker_result'], execution=completion['execution'],
        reference=reference, proof=result['payload']['proof'], checkpoint=checked, semantic_calls=0)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('role', choices=['worker'])
    parser.add_argument('--attempt', required=True); parser.add_argument('--request-sha256', required=True)
    args = parser.parse_args()
    return _worker(args.attempt, args.request_sha256)


if __name__ == '__main__': raise SystemExit(main())
