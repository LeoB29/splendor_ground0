"""Saved-only finalization custody, original clocks, and exact owned children."""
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
from tools.splendorust_live4096_resume3_20261123 import common as old
from tools.splendorust_future_pause_20261122.receipts import safe_path, _path_parts, _not_link
from tools.splendorust_collection4096_20261115.owner import child_environment, wait_for_absence
from tools.splendorust_collection4096_resume_20261118_v2.ownership import (
    observe_job, ownership_proofs, verify_observations, finish_exact_process, METHOD)
from tools.local_player_qualification_128.clock import _WindowsJob

ROOT = old.ROOT
OUTPUT = 'outputs/splendorust_live4096_final_audit_20261124_01'
PREPARATION = 'outputs/splendorust_live4096_final_audit_preparation_20261124_01'
PACKAGE = 'tools.splendorust_live4096_final_audit_20261124'
SCHEMA = 'live4096_final_audit_plan_v1'
ORIGINAL_PLAN_SHA = 'ce251bc810de55ac1990fa84369606f728a058e1db6524e89707875dd2d58cf7'
OPERATIONS = ('acceptance', 'fixture_success', 'fixture_failure')
require = old.require
read = old.read
identity = old.identity
exact_alive = old.exact_alive


def directory(relative):
    """Create only canonical, unlinked new-output directories."""
    parts = _path_parts(relative)
    allowed = relative == OUTPUT or relative.startswith(OUTPUT + '/') or relative == PREPARATION or relative.startswith(PREPARATION + '/')
    require(allowed, 'Separate finalization/preparation destination only')
    current = ROOT
    for ancestor in reversed([current, *current.parents]):
        _not_link(ancestor)
    for part in parts:
        current = current / part
        if not current.exists():
            current.mkdir()
        _not_link(current)
        require(current.is_dir(), 'Destination parent must be a directory')
    return current


def destination(root, name):
    parts = _path_parts(name)
    relative = Path(root).absolute().relative_to(ROOT).as_posix()
    directory(relative + ('/' + '/'.join(parts[:-1]) if len(parts) > 1 else ''))
    return safe_path(root, name, existing=False)


_MISSING = object()


def save(root, name, value=_MISSING):
    """Exclusive durable receipt; no old artifact or failure can be replaced."""
    if value is _MISSING:
        path, value = Path(root).absolute(), name
        root, name = path.parent, path.name
    path = destination(root, name)
    require(not path.exists(), 'Exclusive finalization receipt')
    temporary = destination(root, name + '.pending')
    raw = (old.canonical(value) + '\n').encode('utf-8')
    with temporary.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    # Windows rename is no-overwrite; explicitly refuse on other platforms too.
    require(not path.exists(), 'Receipt appeared during publication')
    os.rename(temporary, path)
    return old.artifact(path)


def status(root, role, value):
    require(role in ('observer', 'owner', 'worker'), 'Fixed progress role')
    path = destination(root, role + '/progress.json')
    temporary = destination(root, role + '/progress.tmp')
    with temporary.open('wb') as stream:
        stream.write((old.canonical(value) + '\n').encode())
        stream.flush()
        os.fsync(stream.fileno())
    from tools.splendorust_gpu_live_20261105_03.status_io import atomic_replace_status
    atomic_replace_status(temporary, path)


def load_plan(path, expected):
    path = Path(path).absolute()
    relative = path.relative_to(ROOT).as_posix()
    require(relative.startswith(PREPARATION + '/') or relative.startswith(OUTPUT + '/'), 'Separate frozen plan location')
    path = safe_path(ROOT, relative)
    require(type(expected) is str and old.sha(path) == expected, 'Exact separately frozen finalization plan')
    plan = read(path)
    require(plan['schema'] == SCHEMA and plan['operation'] in OPERATIONS, 'Saved-only finalization operation')
    require(type(plan['local_seconds']) in (int, float) and math.isfinite(plan['local_seconds']) and
            0 < plan['local_seconds'] <= 43200, 'At most twelve local audit hours')
    require(plan['operation'] != 'acceptance' or plan['local_seconds'] == 43200, 'Frozen main twelve-hour cap')
    out = plan['output_root']
    _path_parts(out)
    require((plan['operation'] == 'acceptance' and out == OUTPUT) or
            (plan['operation'] != 'acceptance' and out.startswith(PREPARATION + '/')), 'Separate main/fixture outputs')
    for key in ('original_plan', 'original_claim', 'summary'):
        old.verify([plan[key]])
    require(old.resolve(plan['original_plan']) == old.PLAN and plan['original_plan']['sha256'] == ORIGINAL_PLAN_SHA,
            'Exact unchanged scientific freeze')
    require(old.resolve(plan['original_claim']) == old.OUT / 'claim.json' and
            old.resolve(plan['summary']) == old.OUT / 'main_summary.json', 'Exact original claim and completed summary')
    scientific = read(old.resolve(plan['original_plan']))
    claim = read(old.resolve(plan['original_claim']))
    require(claim['plan'] == plan['original_plan'], 'Original claim binds original plan')
    from tools.splendorust_live4096_resume3_20261123.continuity import validate_mapping
    validate_mapping(claim['clock_mapping'], claim, scientific['limits'])
    require(plan['corrected_source_receipt'] == scientific['corrected_source_receipt'], 'Unchanged corrected runtime sources')
    require(type(plan['inputs']) is list and plan['inputs'] and
            len({x['path'] for x in plan['inputs']}) == len(plan['inputs']), 'Unique frozen finalization inputs')
    indexed = {x['path']: x for x in plan['inputs']}
    require(all(indexed.get(x['path']) == x for x in scientific['worker_inputs']), 'Every original worker input retained')
    for name in ('control.py', 'runner.py'):
        item = old.artifact(ROOT / PACKAGE.replace('.', '/') / name)
        require(indexed.get(item['path']) == item, 'This exact supervising source is frozen')
    require(type(plan['old_process_identities']) is list and plan['old_process_identities'], 'Exact predecessor absence inventory')
    for ident in plan['old_process_identities']:
        require(set(ident) == {'pid', 'created'} and type(ident['pid']) is int and ident['pid'] > 0 and
                type(ident['created']) in (int, float) and math.isfinite(ident['created']), 'Exact predecessor birth identity')
        require(not exact_alive(ident), 'Every exact predecessor process must be absent')
    require(claim['identity'] in plan['old_process_identities'], 'Original owner included in predecessor absence inventory')
    return plan, scientific, claim


def clock_check(plan, scientific, original, local):
    mono, wall = time.monotonic(), time.time()
    require(original['monotonic_origin'] <= mono < original['monotonic_origin'] + scientific['limits']['total_seconds'] and
            original['unix_origin'] <= wall < original['unix_origin'] + scientific['limits']['total_seconds'],
            'Original overall clocks remain unextended')
    require(local['monotonic_start'] <= mono < local['monotonic_start'] + plan['local_seconds'] and
            local['unix_start'] <= wall < local['unix_start'] + plan['local_seconds'], 'Bounded local finalization clocks')


class Boundary:
    def __init__(self, plan, scientific, original, local, root, role, parent=None):
        self.plan, self.scientific, self.original, self.local = plan, scientific, original, local
        self.root, self.role, self.parent = Path(root), role, parent
        self.last_resource = self.last_progress = -math.inf
        self.peak_rss = 0

    def fast(self):
        clock_check(self.plan, self.scientific, self.original, self.local)
        require(self.parent is None or exact_alive(self.parent), 'Exact supervising process remains alive')
        require(not (self.root / 'stop.json').exists(), 'Finalization fail-stop remains recorded')

    def __call__(self):
        self.fast()
        now = time.monotonic()
        if now - self.last_resource >= 5:
            self.last_resource = now
            rss = psutil.Process().memory_info().rss
            self.peak_rss = max(self.peak_rss, rss)
            require(rss <= self.scientific['limits']['process_rss'], 'Actual individual RSS bound')
            require(shutil.disk_usage(self.root).free >= self.scientific['limits']['disk_floor'], 'Actual free disk floor')
        if now - self.last_progress >= 30:
            status(self.root, self.role, dict(identity=identity(), time=old.now(), role=self.role))
            self.last_progress = time.monotonic()
        self.fast()


def wait_release(root, role, plan_item, timeout=30):
    end = time.monotonic() + timeout
    path = Path(root) / role / 'release.json'
    while not path.exists():
        require(time.monotonic() < end, 'Bounded owned-child release wait')
        time.sleep(.025)
    release = read(path)
    require(release['identity'] == identity() and release['plan'] == plan_item and release['role'] == role and
            release['windows_job_assigned'] is True and exact_alive(release['parent']), 'Exact kernel-owned child release')
    return release


def owned_child(root, role, plan_path, plan_sha, local, boundary):
    """Only an owner or saved-only worker; close only retained exact handles."""
    require(role in ('owner', 'worker'), 'Only fixed saved-only child roles')
    root = Path(root)
    folder = directory(root.relative_to(ROOT).as_posix() + '/' + role)
    require(not (folder / 'release.json').exists(), 'Single-use child role')
    command = [sys.executable, '-B', '-u', '-m', PACKAGE + '.runner', '--role', role,
               '--plan', str(plan_path), '--plan-sha256', plan_sha]
    proc = job = ident = None
    observed, proofs, cleanup = {}, [], []
    error = None
    begun = time.time()
    try:
        boundary()
        with (folder / 'stdout.log').open('xb') as out, (folder / 'stderr.log').open('xb') as err:
            env = child_environment()
            env['LIVE4096_PLAN_PATH'] = str(old.PLAN)
            proc = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=out, stderr=err, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            ident = dict(pid=proc.pid, created=psutil.Process(proc.pid).create_time())
            job = _WindowsJob(proc.pid)
            observe_job(job, observed)
            require(ident in observed.values(), 'Exact child kernel membership before release')
            save(root, role + '/release.json', dict(identity=ident, parent=identity(), role=role,
                plan=old.artifact(plan_path), local=local, windows_job_assigned=True, command=command))
            while proc.poll() is None:
                boundary()
                total = observe_job(job, observed) + psutil.Process().memory_info().rss
                require(total <= boundary.scientific['limits']['aggregate_rss'], 'Actual aggregate RSS bound')
                for item in observed.values():
                    if exact_alive(item):
                        require(psutil.Process(item['pid']).memory_info().rss <= boundary.scientific['limits']['process_rss'],
                                'Actual child individual RSS bound')
                time.sleep(.25)
            boundary()
            require(proc.returncode == 0, 'Actual saved-only child exit0')
            result = read(folder / 'result.json')
            require(result['status'] == 'passed' and result['identity'] == ident and
                    result['plan'] == old.artifact(plan_path), 'Exact completed child result')
    except BaseException:
        error = traceback.format_exc()
    finally:
        if job is not None:
            try:
                observe_job(job, observed)
                proofs = ownership_proofs(job)
            except BaseException:
                cleanup.append(traceback.format_exc())
            finally:
                try:
                    job.close()
                except BaseException:
                    cleanup.append(traceback.format_exc())
        if proc is not None:
            try:
                finish_exact_process(proc, ident)
            except BaseException:
                cleanup.append(traceback.format_exc())
        wait_for_absence(list(observed.values()), seconds=5.)
        for item in observed.values():
            if exact_alive(item):
                cleanup.append('Exact owned process still alive: ' + repr(item))
    result_path = folder / 'result.json'
    result = dict(status='passed' if error is None and not cleanup else 'failed', error=error,
        identity=ident, role=role, command=command, plan=old.artifact(plan_path),
        actual_exit_code=None if proc is None else proc.returncode, cleanup_errors=cleanup,
        observed_owned_identities=list(observed.values()), job_membership_observations=proofs,
        ownership_method=METHOD, unix_start=begun, unix_end=time.time(),
        result=old.artifact(result_path) if result_path.exists() else None, retries=0,
        model_calls=0, new_games=0)
    try:
        verify_observations(result)
    except BaseException:
        result['status'] = 'failed'
        result['error'] = (result['error'] or '') + '\nOwnership receipt validation failed:\n' + traceback.format_exc()
    receipt = save(root, role + '/observed_exit.json', result)
    return receipt, result
