"""One-shot native-owned stages with original clocks and observed exits.

The outer caller retains each returned receipt as its trusted stage reference.
A success-shaped worker file cannot release a dependent stage by itself.
"""
import argparse
import importlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import psutil
from . import common as c
from tools.local_player_qualification_128.clock import _WindowsJob
from tools.splendorust_future_pause_20261122.service import JobCustody
from tools.splendorust_collection4096_20261115.owner import child_environment
from tools.splendorust_collection4096_resume_20261118_v2.ownership import (
    finish_exact_process, verify_observations,
)

MODULES = {'binding_review': 'tools.splendorust_cycle2_binding_review_20261125_v2.worker'}
FIXTURES = ('fixture_success', 'fixture_failure', 'fixture_exit_nonzero')


def identity():
    return dict(pid=os.getpid(), created=psutil.Process().create_time())


def exact_alive(item):
    try:
        return psutil.Process(item['pid']).create_time() == item['created']
    except psutil.NoSuchProcess:
        return False


def read_bound(item):
    c.verify(item)
    return c.read(c.resolve(item))


def check_release(release, plan):
    clock_path = c.OUT/'cycle_clock.json'
    c.require(release['clock'] == c.artifact(clock_path), 'Immutable original cycle clock reference')
    clock = read_bound(release['clock'])
    c.require(clock['plan'] == c.artifact(c.PLAN), 'Clock belongs to this frozen scientific plan')
    from tools.splendorust_future_pause_20261122.coordinator import boot_id
    c.require(release['boot_identity'] == c.artifact(c.OUT/'cycle_boot_identity.json'), 'Fixed same-boot identity binding')
    boot=read_bound(release['boot_identity'])
    c.require(boot['clock']==release['clock'] and boot['boot_id']==boot_id(),
              'Cross-boot ordinary continuation is unqualified and refuses without resetting clocks')
    fields = ('unix_origin', 'monotonic_origin', 'unix_deadline', 'monotonic_deadline',
              'model_unix_deadline', 'model_monotonic_deadline')
    c.require(all(type(release[k]) in (int, float) and math.isfinite(release[k]) and release[k] > 0
                  for k in fields), 'Finite original release clocks')
    c.require(all(release[k] == clock[k] for k in fields), 'No new phase may reset original study clocks')
    for clock in ('unix', 'monotonic'):
        origin = release[clock + '_origin']
        total = release[clock + '_deadline']
        model = release['model_' + clock + '_deadline']
        c.require(origin < model <= total and total-origin <= plan['limits']['total_seconds']
                  and model-origin <= plan['limits']['model_seconds'], 'Original bounded study clock')


class Boundary:
    def __init__(self, plan, release, local, *, model=False, parent=None, callback=lambda: None):
        check_release(release, plan)
        self.plan, self.release, self.local = plan, release, local
        self.model, self.parent, self.callback = model, parent, callback
        self.last_resource = -float('inf')

    def __call__(self):
        self.callback()
        wall, mono = time.time(), time.monotonic()
        r, local = self.release, self.local
        c.require(r['unix_origin'] <= wall < min(r['unix_deadline'], local['unix_start'] + local['seconds'])
                  and r['monotonic_origin'] <= mono < min(r['monotonic_deadline'], local['monotonic_start'] + local['seconds']),
                  'Original total and phase clocks')
        if self.model:
            c.require(wall < r['model_unix_deadline'] and mono < r['model_monotonic_deadline'], 'Original model cutoff')
        if self.parent is not None:
            c.require(exact_alive(self.parent), 'Exact stage supervisor remains alive')
        if mono-self.last_resource >= 5:
            self.last_resource = mono
            c.require(psutil.Process().memory_info().rss <= self.plan['limits']['process_rss'], 'Actual process RSS bound')
            c.require(shutil.disk_usage(c.ROOT).free >= self.plan['limits']['disk_floor'], 'Actual disk floor')


def validate_stage(stage_item, plan_item):
    stage = read_bound(stage_item)
    c.require(stage['schema'] == 'cycle2_stage_freeze_v1' and stage['plan'] == plan_item,
              'Exact separately frozen implementation stage')
    c.require(type(stage['sources']) is list and stage['sources'], 'Complete frozen stage source closure')
    for item in stage['sources']:
        c.verify(item)
    from tools.splendorust_phased_verification_20261124.content import FreshContentEpoch
    runtime = stage['runtime_inputs']
    c.require(type(runtime) is list and runtime and all(Path(x['path']).is_absolute() for x in runtime),
              'Explicit exact external runtime allowlist')
    c.require(any(Path(x['path']).absolute() == Path(sys.executable).absolute() for x in runtime),
              'Current worker interpreter is explicitly pinned')
    epoch = FreshContentEpoch(c.ROOT, external_inputs=runtime)
    for item in runtime:
        epoch.verify_artifact(item)
    epoch.finish()
    # Stage qualification can precede launch approval, but it cannot become science.
    c.require(stage['purpose'] in ('qualification', 'scientific'), 'Declared stage purpose')
    if stage['purpose'] == 'scientific' or any(x['component'] != 'fixture' for x in stage['allowed_modes']):
        review = read_bound(stage['independent_review'])
        contract = {k:v for k,v in stage.items() if k != 'independent_review'}
        c.require(review['approved'] is True and review['blocking_findings'] == []
                  and review['stage_contract_sha256'] == c.digest(contract), 'Independent approval of exact stage contract')
    return stage


def effective_plan(stage, original):
    if 'implementation_plan' not in stage:
        c.require(all(x['component']=='fixture' for x in stage['allowed_modes']), 'Actual work needs an implementation plan')
        return original
    value = read_bound(stage['implementation_plan'])
    def preserve(old, new, path=''):
        if isinstance(old, dict):
            c.require(isinstance(new, dict), 'Unchanged scientific mapping '+path)
            for key, child in old.items():
                if path=='' and key=='source_inputs':
                    c.require(all(x in new[key] for x in child), 'Base scientific sources retained')
                else:
                    c.require(key in new, 'Missing scientific key '+path+'/'+key)
                    preserve(child, new[key], path+'/'+key)
        else:
            c.require(type(old) is type(new) and old == new, 'Scientific plan unchanged '+path)
    preserve(original, value)
    c.require(all(item in stage['sources'] or item in stage['runtime_inputs'] or item in original['source_inputs']
                  for item in value['source_inputs']),
              'Implementation sources belong to frozen reviewed closure')
    return value


def validate_request(request):
    plan = read_bound(request['plan']); stage = validate_stage(request['stage'], request['plan'])
    check_release(request['release'], plan)
    mode = dict(component=request['component'], mode=request['mode'], model=request['model'],
                seconds=request['local']['seconds'], cpus=request['cpus'])
    c.require(mode in stage['allowed_modes'], 'Exact frozen mode, model work, CPU placement and local allowance')
    c.require(type(request['model']) is bool and type(request['local']['seconds']) in (int,float)
              and math.isfinite(request['local']['seconds']) and request['local']['seconds'] > 0,
              'Strict stage allowance and model flag')
    if request.get('semantic_spec') is not None:
        from tools.splendorust_phased_verification_20261124 import checkpoints
        spec = checkpoints._spec(read_bound(request['semantic_spec']))
        c.require(request['model'] is False and request['mode'] in stage['cacheable_modes']
                  and spec['original_plan'] == request['plan']
                  and spec['parameters']['component'] == request['component']
                  and spec['parameters']['mode'] == request['mode']
                  and spec['parameters']['inputs'] == request['inputs']
                  and spec['parameters']['stage'] == request['stage'],
                  'Saved-only semantic phase binds exact actual inputs, source and mode')
    return effective_plan(stage, plan), stage


def _command(folder, request_item):
    return [sys.executable, '-B', '-u', '-m', 'tools.splendorust_cycle2_20261125.execution_binding_v2',
            'worker', '--folder', str(folder), '--request-sha256', request_item['sha256']]


def validate_exit(receipt, request_item=None):
    """Recheck a supervisor certificate before downstream use; no model work."""
    c.require(receipt['status'] == 'passed' and type(receipt['actual_exit_code']) is int
              and receipt['actual_exit_code'] == 0 and receipt['error'] is None
              and receipt['cleanup_errors'] == [], 'Observed clean stage exit required')
    c.require(receipt['ownership_verified'] is True and receipt['all_owned_absent'] is True,
              'Native ownership and actual absence required')
    verify_observations(receipt)
    custody = receipt['custody']
    c.require(custody['status'] == 'passed' and custody['all_job_members_accounted'] is True
              and custody['actual_job_empty'] is True and custody['clean_exit_claimed'] is True
              and custody['forced_retirement'] is False and custody['cleanup_errors'] == []
              and all(type(code) is int and code == 0 for code in custody['exit_codes']),
              'Complete retained Job-handle exit proof')
    c.require(custody['identities'] == receipt['observed_owned_identities']
              and custody['job_accounting']['total'] == len(custody['identities'])
              and custody['job_accounting']['active'] == 0
              and custody['job_membership_observations'] == receipt['job_membership_observations'],
              'Native root and full child closure agree')
    for ident in receipt['observed_owned_identities']:
        c.require(not exact_alive(ident), 'Exact owned identity remains absent')
    request = read_bound(receipt['request'])
    plan, stage = validate_request(request)
    c.require(receipt['supervisor_identity'] == request['parent'], 'Exact original request supervisor')
    if request_item is not None:
        c.require(receipt['request'] == request_item, 'Exact requested stage')
    folder = c.resolve(receipt['request']).parent
    c.require(receipt['command'] == receipt['observed_command'] == _command(folder, receipt['request']),
              'Exact observed worker command')
    result = read_bound(receipt['result'])
    c.require(result['status'] == 'passed' and result['error'] is None and result['identity'] == receipt['identity']
              and result['request'] == receipt['request'] and result['stage'] == request['stage'],
              'Exact worker result bound to owned stage')
    c.require(receipt['identity'] in custody['identities'], 'Owned exact root occurs in complete native closure')
    from tools import future_training_rules_20261021 as guard
    c.require(result['corrected_runtime_sources'] == guard.SOURCE_HASHES,
              'Actual corrected startup guard agrees with frozen recipe')
    if request.get('semantic_spec') is not None:
        spec = read_bound(request['semantic_spec'])
        for value in (receipt, result):
            c.require(value['phase_key']==spec['phase_key'] and value['original_plan']==request['plan']
                      and all(type(value[k]) is int and value[k]==0 for k in ('model_calls','new_games','retries')),
                      'Original semantic phase and no-model execution')
    for clock in ('unix', 'monotonic'):
        c.require(request['local'][clock+'_start'] <= receipt[clock+'_start'] <= receipt[clock+'_end']
                  < min(request['release'][clock+'_deadline'], request['local'][clock+'_start']+request['local']['seconds']),
                  'Actual phase completed under original clocks')
        if request['model']:
            c.require(receipt[clock+'_end'] < request['release']['model_'+clock+'_deadline'],
                      'Actual model exit before original model cutoff')
    return result


def run_stage(folder, *, plan_item, stage_item, release, component, mode, inputs,
              model, seconds, cpus, callback=lambda: None, semantic_spec=None):
    plan = read_bound(plan_item)
    stage = validate_stage(stage_item, plan_item)
    c.require(component in MODULES or (component == 'fixture' and mode in FIXTURES), 'Fixed stage entry point')
    c.require(type(seconds) in (int, float) and 0 < seconds <= plan['limits']['total_seconds'], 'Bounded stage allowance')
    c.require(type(model) is bool and type(cpus) is list and cpus and all(type(x) is int for x in cpus),
              'Explicit mode and CPU placement')
    c.require(dict(component=component, mode=mode, model=model, seconds=seconds, cpus=cpus)
              in stage['allowed_modes'], 'Exact frozen execution contract')
    folder = Path(folder).absolute()
    c.require(not folder.exists(), 'Unique stage attempt; preserve prior failures')
    local = dict(unix_start=time.time(), monotonic_start=time.monotonic(), seconds=seconds)
    request = dict(schema='cycle2_owned_stage_request_v1', plan=plan_item, stage=stage_item,
                   release=release, parent=identity(), local=local, component=component,
                   mode=mode, inputs=inputs, model=model, cpus=cpus, semantic_spec=semantic_spec)
    request_item = c.publish(folder/'request.json', request)
    validate_request(request)
    boundary = Boundary(plan, release, local, model=model, callback=callback)
    command = _command(folder, request_item)
    proc = job = custody = ident = None
    error = None; cleanup = []; proof = None; observed_command = None; peak = 0
    start_mono, start_wall = time.monotonic(), time.time()
    try:
        boundary()
        with (folder/'stdout.log').open('xb') as stdout, (folder/'stderr.log').open('xb') as stderr:
            proc = subprocess.Popen(command, cwd=c.ROOT, env=child_environment(), stdin=subprocess.DEVNULL,
                                    stdout=stdout, stderr=stderr, creationflags=subprocess.CREATE_NO_WINDOW)
            process = psutil.Process(proc.pid)
            ident = dict(pid=proc.pid, created=process.create_time())
            observed_command = process.cmdline()
            c.require(observed_command == command, 'Exact launched process command')
            job = _WindowsJob(proc.pid); custody = JobCustody(job)
            custody.verify_declared([ident])
            c.publish(folder/'release.json', dict(request=request_item, identity=ident,
                                                  parent=identity(), windows_job_assigned=True))
            while proc.poll() is None:
                boundary(); custody.observe()
                total = psutil.Process().memory_info().rss
                for row in custody.retained.values():
                    if exact_alive(row['identity']):
                        try: rss = psutil.Process(row['identity']['pid']).memory_info().rss
                        except psutil.NoSuchProcess: continue
                        c.require(rss <= plan['limits']['process_rss'], 'Actual owned process memory bound')
                        total += rss
                peak = max(peak, total)
                c.require(total <= plan['limits']['aggregate_rss'], 'Actual aggregate memory bound')
                time.sleep(.1)
            boundary()
            c.require(proc.returncode == 0, 'Actual worker exit zero')
            proof = custody.empty_proof(forced=False)
    except BaseException:
        error = traceback.format_exc()
    finally:
        if custody is not None and proof is None:
            try:
                custody.terminate(); proof = custody.empty_proof(forced=True)
            except BaseException:
                cleanup.append(traceback.format_exc())
        if job is not None:
            try: job.close()
            except BaseException: cleanup.append(traceback.format_exc())
        if proc is not None:
            try: finish_exact_process(proc, ident)
            except BaseException: cleanup.append(traceback.format_exc())
        if custody is not None:
            try: custody.close()
            except BaseException: cleanup.append(traceback.format_exc())
    result_item = c.artifact(folder/'result.json') if (folder/'result.json').exists() else None
    receipt = dict(schema='cycle2_observed_stage_exit_v1', status='passed' if error is None and not cleanup else 'failed',
                   actual_exit_code=None if proc is None else proc.returncode, error=error, cleanup_errors=cleanup,
                   result=result_item, identity=ident, supervisor_identity=identity(), request=request_item,
                   command=command, observed_command=observed_command, custody=proof,
                   ownership_verified=bool(proof and proof['status']=='passed'),
                   all_owned_absent=bool(proof and proof['all_identities_absent']),
                   observed_owned_identities=[] if proof is None else proof['identities'],
                   ownership_method=None if proof is None else proof['ownership_method'],
                   job_membership_observations=[] if proof is None else proof['job_membership_observations'],
                   monotonic_start=start_mono, monotonic_end=time.monotonic(), unix_start=start_wall, unix_end=time.time(),
                   peak_aggregate_rss=peak, automatic_retries=0)
    if semantic_spec is not None:
        receipt.update(phase_key=read_bound(semantic_spec)['phase_key'], original_plan=plan_item,
                       model_calls=0, new_games=0, retries=0)
    if receipt['status'] == 'passed':
        try: validate_exit(receipt, request_item)
        except BaseException:
            receipt['status'] = 'failed'; receipt['error'] = traceback.format_exc()
    receipt_item = c.publish(folder/'observed_exit.json', receipt)
    return dict(status=receipt['status'], execution=receipt_item, result=result_item,
                payload=None if receipt['status']!='passed' else c.read(folder/'result.json')['payload'])


def worker(folder, request_sha):
    request_item = c.artifact(folder/'request.json')
    c.require(request_item['sha256'] == request_sha, 'Authenticated one-shot request')
    request = read_bound(request_item)
    until = time.monotonic()+30
    while not (folder/'release.json').exists():
        c.require(time.monotonic()<until, 'Bounded parent release wait'); time.sleep(.025)
    released = c.read(folder/'release.json')
    c.require(released == dict(request=request_item, identity=identity(), parent=request['parent'], windows_job_assigned=True)
              and exact_alive(request['parent']), 'Exact native-owned release')
    plan, _ = validate_request(request)
    psutil.Process().cpu_affinity(request['cpus'])
    boundary = Boundary(plan, request['release'], request['local'], model=request['model'], parent=request['parent'])
    error = None; payload = runtime_sources = None
    try:
        boundary()
        from tools import future_training_rules_20261021 as guard
        runtime_sources = guard.verify_runtime_sources()
        component, mode = request['component'], request['mode']
        if component == 'fixture':
            c.require(mode in FIXTURES, 'Excluded fixed ownership fixture')
            c.require(mode != 'fixture_failure', 'Preserved intentional owned failure')
            payload = dict(status='passed', fixture=True, models=0, new_games=0)
        else:
            module = importlib.import_module(MODULES[component])
            kwargs = dict(mode=mode, plan=plan, inputs=request['inputs'], folder=folder/'worker',
                          boundary=boundary, runtime_sources=runtime_sources)
            if component == 'binding_review': kwargs['release'] = request['release']
            payload = module.run_mode(**kwargs)
        boundary()
    except BaseException:
        error = traceback.format_exc()
    result = dict(schema='cycle2_owned_stage_result_v1', status='passed' if error is None else 'failed',
                                        identity=identity(), request=request_item, stage=request['stage'],
                                        payload=payload, error=error, corrected_runtime_sources=runtime_sources)
    if request.get('semantic_spec') is not None:
        result.update(phase_key=read_bound(request['semantic_spec'])['phase_key'],original_plan=request['plan'],
                      model_calls=0,new_games=0,retries=0)
    c.publish(folder/'result.json', result)
    if request['component'] == 'fixture' and request['mode'] == 'fixture_exit_nonzero' and error is None:
        return 7
    return 0 if error is None else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('role', choices=['worker'])
    parser.add_argument('--folder', required=True); parser.add_argument('--request-sha256', required=True)
    args = parser.parse_args()
    raise SystemExit(worker(Path(args.folder).absolute(), args.request_sha256))
