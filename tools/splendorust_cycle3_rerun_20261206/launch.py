"""Cycle-3 one-cell rerun launcher/observer: declared-edit copy of tools/splendorust_cycle3_20261206/launch.py.

Edits (bridge.py): the frozen cycle-3 modules are imported by absolute name; request() additionally requires the
frozen rerun stage, its contract root and the ORIGINAL scientific stage clock (rerun.check_request);
prepare_driver builds the rerun request under the original release and inherited clock; the observer and
driver command lines name this package; launch() checks the shell's Windows Job before anything is written and
the launch role checks the corrected-rules sources first. Everything else is the frozen code.
"""
import argparse
import ctypes
from ctypes import wintypes
from pathlib import Path
import subprocess
import sys
import time
import traceback

import psutil
from tools.splendorust_cycle3_20261206 import common as c, execution  # rerun: the frozen cycle-3 modules
from tools.splendorust_cycle3_20261206.custody import JobCustody  # cycle 3: c137 bounded listing, c201 member records
from . import rerun
from tools.local_player_qualification_128.clock import _WindowsJob
from tools.splendorust_collection4096_20261115.owner import child_environment
from tools.splendorust_collection4096_resume_20261118_v2.ownership import finish_exact_process


def request(item):
    value = execution.read_bound(item)
    c.require(value['schema']=='cycle2_driver_request_v1' and value['plan']==c.artifact(c.PLAN), 'Frozen cycle driver request')
    stage = execution.validate_stage(value['stage'], value['plan'])
    c.require(value['operation'] in stage['driver_operations'], 'Exact reviewed driver operation')
    c.require(type(value['seconds']) in (int,float) and 0<value['seconds']<=stage['stage_seconds']
              and value['controller_cpus']==stage['controller_cpus'],'Frozen driver allowance and CPU placement')
    c.require(item['path'] == value['root']+'/driver_request.json', 'Driver request owns its exclusive output')
    execution.check_release(value['release'], c.read(c.PLAN))
    clock=execution.read_bound(value['stage_clock'])
    c.require(clock['plan']==value['plan'] and clock['stage']==value['stage']
              and clock['operation']==value['operation'] and clock['seconds']==value['seconds'],
              'Original bounded driver phase clock')
    c.require(clock['boot_identity']==value['release']['boot_identity'],'Same-boot phase clock')
    rerun.check_request(value,stage,clock)  # rerun: original request, contract root, ORIGINAL stage clock
    if value.get('resume_from') is not None:
        old=execution.read_bound(value['resume_from'])
        prior=execution.read_bound(old['request'])
        c.require(prior['stage_clock']==value['stage_clock'] and prior['stage']==value['stage']
                  and prior.get('rerun_contract')==value['rerun_contract'],'Resume preserves original phase deadline')
    return value


def prepare_driver(stage_item,*,root=None,resume_from=None):
    """Rerun: the driver request under the ORIGINAL release and scientific stage clock (no new allowance).

    A fresh rerun driver writes into its contract root; a resumed one (resume_from: the observed exit of a cleanly
    paused rerun driver) needs an explicit new root <contract root>_resumeNN and keeps its predecessor's clock."""
    stage,record,first=rerun.admissible(stage_item)
    if resume_from is None:
        c.require(root is None,'A fresh rerun driver writes into its contract root')
        rerun.require_fresh(record);root=c.ROOT/record['root']
        clock=c.publish(root/'phase_clock.json',{**execution.read_bound(first['stage_clock']),'stage':stage_item,
                                                'inherited_clock':first['stage_clock']})
    else:
        c.require(root is not None,'A resumed rerun driver needs an explicit new root')
        root=Path(root).absolute();contract_root=c.ROOT/record['root']
        c.require(not root.exists() and root.parent==contract_root.parent
                  and root.name.startswith(contract_root.name+'_resume'),'Fresh driver attempt')
        from tools.splendorust_cycle3_20261206 import stage_preparation
        stage_preparation.check_stage_outputs(root)
        previous,_=validate_driver_exit(resume_from,paused=True)
        c.require(previous['stage']==stage_item and previous['release']==first['release'],
                  'Exact unchanged source/clock on resume')
        clock=previous['stage_clock']
    value=dict(first,root=root.relative_to(c.ROOT).as_posix(),stage=stage_item,stage_clock=clock,
               resume_from=resume_from,rerun_contract=stage['rerun_contract'])
    item=c.publish(root/'driver_request.json',value);request(item);return item


def validate_driver_exit(item,*,paused=False):
    value=execution.read_bound(item)
    c.require(value['status']=='passed' and type(value['actual_exit_code']) is int and value['actual_exit_code']==0
              and value['error'] is None and value['cleanup_errors']==[], 'Actual clean driver exit')
    original=request(value['request']);root=c.ROOT/original['root']
    c.require(item['path']==(root/'observed_driver_exit.json').relative_to(c.ROOT).as_posix(),'Original supervisor exit receipt')
    custody=value['custody']
    c.require(custody['status']=='passed' and custody['all_job_members_accounted'] and custody['actual_job_empty']
              and custody['clean_exit_claimed'] and not custody['forced_retirement']
              and custody['cleanup_errors']==[] and custody['job_accounting']['active']==0
              and custody['job_accounting']['total']==len(custody['identities'])
              and len(custody['identities'])==len(custody['exit_codes'])
              and all(type(x) is int and x==0 for x in custody['exit_codes']), 'Complete actual native driver closure')
    from tools.splendorust_collection4096_resume_20261118_v2.ownership import verify_observations
    verify_observations(dict(custody,identity=value['identity']))
    for ident in [*custody['identities'],value['observer_identity']]:
        c.require(not execution.exact_alive(ident),'Original driver/observer and every exact owned process absent')
    observer=c.read(root/'observer_result.json')
    c.require(observer['status']=='passed' and observer['observed_exit']==item
              and observer['identity']==value['observer_identity'] and observer['request']==value['request'],
              'Exact successful final observer record')
    result=execution.read_bound(value['result'])
    c.require(result['request']==value['request'] and result['identity']==value['identity']
              and result['error'] is None and result['status']==('paused' if paused else 'passed'),
              'Exact completed or clean paused driver state')
    c.require(value['command']==value['observed_command']==command(value['request'],'driver'),
              'Exact observed driver command before release')
    clock=execution.read_bound(original['stage_clock'])
    for kind in ('unix','monotonic'):
        c.require(clock[kind+'_start']<=value[kind+'_start']<=value[kind+'_end']
                  <min(original['release'][kind+'_deadline'],clock[kind+'_start']+clock['seconds']),
                  'Actual driver closure retained original global and phase clocks')
    return original,result


def command(item, role):
    module = 'tools.splendorust_cycle3_rerun_20261206.'+('launch' if role=='observer' else 'pipeline')
    args = [sys.executable,'-B','-u','-m',module]
    if role=='observer': args += ['observer']
    return args+['--request',str(c.resolve(item)),'--sha256',item['sha256']]


def release_wait(path, item, role):
    end = time.monotonic()+30
    while not path.exists():
        c.require(time.monotonic()<end, 'Bounded detached launch release'); time.sleep(.025)
    value = c.read(path)
    c.require(value['identity']==execution.identity() and value['request']==item and value['role']==role,
              'Exact detached launch identity and request')
    if role=='observer':
        c.require(value['outside_transient_job'] is True and value['retained_handle_verified'] is True,
                  'Observer retained native custody before start')
    else:
        c.require(value['windows_job_assigned'] is True and execution.exact_alive(value['parent']),
                  'Exact live owning observer')
    return value


def launch(item):
    from tools.splendorust_cycle3_20261206.collection_stage import shell_job  # rerun: Job pre-check first
    c.require(shell_job()['can_launch'],"This shell is inside a Windows Job without breakaway; launch from the "
              "user's Terminal tab (nothing was written)")
    value = request(item); root = c.ROOT/value['root']
    c.require(not any((root/name).exists() for name in ('launch_release.json','observer_claim.json','driver_release.json')),
              'Do not duplicate an existing driver')
    args = command(item,'observer')
    flags = subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_BREAKAWAY_FROM_JOB|4
    process = None; resumed = False
    try:
        with (root/'observer.stdout.log').open('xb') as out, (root/'observer.stderr.log').open('xb') as err:
            process = subprocess.Popen(args,cwd=c.ROOT,env=child_environment(),stdin=subprocess.DEVNULL,
                                       stdout=out,stderr=err,creationflags=flags)
            handle = wintypes.HANDLE(int(process._handle)); kernel = ctypes.WinDLL('kernel32',use_last_error=True)
            times = kernel.GetProcessTimes
            times.argtypes=[wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)]; times.restype=wintypes.BOOL
            clocks=[wintypes.FILETIME() for _ in range(4)]
            c.require(times(handle,*[ctypes.byref(x) for x in clocks]), 'Native detached process birth')
            birth=(((int(clocks[0].dwHighDateTime)<<32)|int(clocks[0].dwLowDateTime))-116444736000000000)/1e7
            ident=dict(pid=process.pid,created=psutil.Process(process.pid).create_time())
            c.require(abs(birth-ident['created'])<=.000002, 'Native handle matches exact OS identity')
            inside=wintypes.BOOL(); check=kernel.IsProcessInJob
            check.argtypes=[wintypes.HANDLE,wintypes.HANDLE,ctypes.POINTER(wintypes.BOOL)]; check.restype=wintypes.BOOL
            c.require(check(handle,None,ctypes.byref(inside)) and not inside.value, 'Observer outside transient tool Job')
            c.require(process.poll() is None and execution.exact_alive(ident)
                      and not psutil.Process(process.pid).children(recursive=True), 'Suspended observer has no work yet')
            release=c.publish(root/'launch_release.json',dict(identity=ident,parent=execution.identity(),role='observer',
                request=item,command=args,unix=time.time(),outside_transient_job=True,retained_handle_verified=True,native_birth=birth))
            resume=ctypes.WinDLL('ntdll').NtResumeProcess
            resume.argtypes=[wintypes.HANDLE]; resume.restype=ctypes.c_long
            c.require(resume(handle)==0,'Explicit retained-handle observer start');resumed=True
        return c.publish(root/'launch_receipt.json',dict(status='launched',identity=ident,request=item,release=release,
                                                        command=args,outside_transient_job=True))
    except BaseException:
        error=traceback.format_exc()
        if process is not None and not resumed:
            terminate=ctypes.WinDLL('kernel32').TerminateProcess
            terminate.argtypes=[wintypes.HANDLE,wintypes.UINT];terminate.restype=wintypes.BOOL
            c.require(terminate(wintypes.HANDLE(int(process._handle)),125),'Cleanup exact suspended observer')
            process.wait(timeout=5)
        c.publish(root/'launch_failure.json',dict(status='failed',error=error,resumed=resumed,
                                                 observer_left_running_if_resumed=resumed))
        raise


def observer(item):
    from tools import future_training_rules_20261021 as guard  # cycle 3
    runtime_sources=guard.verify_runtime_sources()  # cycle 3: before any claim; raises if changed
    value=request(item);root=c.ROOT/value['root']
    release_wait(root/'launch_release.json',item,'observer')
    c.publish(root/'observer_claim.json',dict(identity=execution.identity(),request=item,time=c.now(),
                                            runtime_sources=runtime_sources))
    psutil.Process().cpu_affinity(value['controller_cpus'])
    plan=c.read(c.PLAN);phase_clock=execution.read_bound(value['stage_clock'])
    local={k:phase_clock[k] for k in ('unix_start','monotonic_start','seconds')}
    boundary=execution.Boundary(plan,value['release'],local)
    args=command(item,'driver');process=job=custody=ident=None;proof=None;cleanup=[];error=None
    began_mono,began_wall=time.monotonic(),time.time();observed_command=None
    try:
        with (root/'driver.stdout.log').open('xb') as out,(root/'driver.stderr.log').open('xb') as err:
            process=subprocess.Popen(args,cwd=c.ROOT,env=child_environment(),stdin=subprocess.DEVNULL,
                                     stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            ident=dict(pid=process.pid,created=psutil.Process(process.pid).create_time())
            observed_command=psutil.Process(process.pid).cmdline()
            c.require(observed_command==args,'Exact driver command')
            job=_WindowsJob(process.pid);custody=JobCustody(job);custody.verify_declared([ident])
            c.publish(root/'driver_release.json',dict(identity=ident,parent=execution.identity(),role='driver',
                                                     request=item,command=args,windows_job_assigned=True))
            while process.poll() is None:
                boundary();custody.observe();total=psutil.Process().memory_info().rss
                for row in custody.retained.values():
                    if execution.exact_alive(row['identity']):
                        try:rss=psutil.Process(row['identity']['pid']).memory_info().rss
                        except psutil.NoSuchProcess:continue
                        c.require(rss<=plan['limits']['process_rss'],'Actual owned process RSS');total+=rss
                c.require(total<=plan['limits']['aggregate_rss'],'Actual complete driver aggregate RSS')
                time.sleep(.1)
            boundary();c.require(process.returncode==0,'Observed driver exit zero')
            result=c.read(root/'driver_result.json')
            c.require(result['status'] in ('passed','paused') and result['identity']==ident and result['request']==item,
                      'Exact driver result before clean closure')
            proof=custody.empty_proof(forced=False)
            boundary()
    except BaseException:error=traceback.format_exc()
    finally:
        if custody is not None and proof is None:
            try:custody.terminate();proof=custody.empty_proof(forced=True)
            except BaseException:cleanup.append(traceback.format_exc())
        if job is not None:
            try:job.close()
            except BaseException:cleanup.append(traceback.format_exc())
        if process is not None:
            try:finish_exact_process(process,ident)
            except BaseException:cleanup.append(traceback.format_exc())
        if custody is not None:
            try:custody.close()
            except BaseException:cleanup.append(traceback.format_exc())
    result=dict(status='passed' if error is None and not cleanup else 'failed',request=item,identity=ident,
                observer_identity=execution.identity(),actual_exit_code=None if process is None else process.returncode,
                custody=proof,error=error,cleanup_errors=cleanup,
                command=args,observed_command=observed_command,unix_start=began_wall,unix_end=time.time(),
                monotonic_start=began_mono,monotonic_end=time.monotonic(),
                result=c.artifact(root/'driver_result.json') if (root/'driver_result.json').exists() else None)
    receipt=c.publish(root/'observed_driver_exit.json',result)
    c.publish(root/'observer_result.json',dict(status=result['status'],identity=execution.identity(),request=item,
                                             observed_exit=receipt,exact_observer_absence_still_required=True))
    return 0 if result['status']=='passed' else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('role',choices=['launch','observer'])
    parser.add_argument('--request',required=True);parser.add_argument('--sha256',required=True);args=parser.parse_args()
    item=c.artifact(Path(args.request).absolute());c.require(item['sha256']==args.sha256,'Exact driver request hash')
    if args.role=='launch':
        from tools import future_training_rules_20261021 as guard  # rerun: corrected-rules sources first
        guard.verify_runtime_sources();print(c.canonical(launch(item)))
    else:raise SystemExit(observer(item))
