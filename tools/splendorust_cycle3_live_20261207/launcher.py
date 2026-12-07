"""Detached hidden driver with retained native observer/child custody."""
import argparse
import ctypes
import math
from ctypes import wintypes
from pathlib import Path
import subprocess
import sys
import time
import traceback

import psutil
from tools.splendorust_cycle3_20261206 import common as c  # cycle 3: the frozen cycle-3 root (R3)
from . import common as live, execution
from tools.splendorust_cycle2_downstream_20261129.cleanup import CLEAN_SECONDS, CleanupBudget, JobCustody
from tools.local_player_qualification_128.clock import _WindowsJob
from tools.splendorust_collection4096_20261115.owner import child_environment
from tools.splendorust_collection4096_resume_20261118_v2.ownership import finish_exact_process

OPERATIONS=('live','live_qualification','detached_fixture','live_shakedown')


def request(item):
    value = execution.read_bound(item)
    c.require(value['schema']=='cycle2_driver_request_v1' and value['plan']==c.artifact(c.PLAN), 'Frozen cycle driver request')
    stage = execution.validate_stage(value['stage'], value['plan'])
    c.require(value['operation'] in stage['driver_operations'], 'Exact reviewed driver operation')
    c.require(value['operation'] in OPERATIONS, 'Only explicit prospective live operations')
    c.require(type(value['seconds']) in (int,float) and 0<value['seconds']<=stage['stage_seconds']
              and math.isfinite(value['seconds']) and value['controller_cpus']==stage['controller_cpus'],'Frozen driver allowance and CPU placement')
    live.safe_path(c.ROOT/value['root'],output=True)
    c.require(item['path'] == value['root']+'/driver_request.json', 'Driver request owns its exclusive output')
    execution.check_release(value['release'], c.read(c.PLAN))
    clock=execution.read_bound(value['stage_clock'])
    c.require(clock['plan']==value['plan'] and clock['stage']==value['stage']
              and clock['operation']==value['operation'] and clock['seconds']==value['seconds'],
              'Original bounded driver phase clock')
    c.require(clock['boot_identity']==value['release']['boot_identity'],'Same-boot phase clock')
    science=c.read(c.PLAN)
    if value['operation']=='live':
        c.require(stage['purpose']=='scientific' and value['seconds']==stage['stage_seconds']==science['limits']['phase_seconds']['live']==168*3600,
            'One unchanged original168h scientific live phase')
    elif value['operation']=='live_shakedown':
        from .route import SHAKEDOWN_SECONDS
        c.require(stage['purpose']=='shakedown' and value['seconds']==stage['stage_seconds']==SHAKEDOWN_SECONDS,
            'Cycle 3: one bounded excluded shakedown phase; its games never count toward the cycle-3 test')
    else:
        c.require(stage['purpose']=='qualification' and value['seconds']<=
            (120 if value['operation']=='detached_fixture' else science['limits']['phase_seconds']['qualification']),
            'Excluded fixture or qualification allowance cannot become live games')
    if value['operation']=='live_qualification':
        c.require(all(x['component']=='live' and x['mode'] in ('qualification','qualification_audit')
            for x in stage['allowed_modes']), 'Qualification launcher cannot dispatch any game-capable mode')
    if value['operation']=='detached_fixture':
        c.require(value['fixture_mode'] in execution.FIXTURES and all(x['component']=='fixture' for x in stage['allowed_modes']),
            'Excluded detached fixture has no model component dispatch')
    c.require(execution.read_bound(value['release_item'])==value['release'], 'Exact immutable original release descriptor')
    if value.get('resume_from') is not None:
        c.require(value['operation']=='live', 'Only a clean scientific live pause has a resume operation')
        old=execution.read_bound(value['resume_from'])
        prior=execution.read_bound(old['request'])
        c.require(prior['stage_clock']==value['stage_clock'] and prior['stage']==value['stage'] and
            prior['operation']==value['operation'] and prior['release']==value['release'] and
            prior['release_item']==value['release_item'], 'Resume preserves exact stage, release and original phase deadline')
    return value


def prepare_driver(root,stage_item,operation,release,*,seconds=None,resume_from=None,fixture_mode='fixture_success'):
    root=live.safe_path(Path(root).absolute(),output=True);c.require(not root.exists(),'Fresh driver attempt')
    stage=execution.validate_stage(stage_item,c.artifact(c.PLAN))
    if resume_from is None:
        seconds=stage['stage_seconds'] if seconds is None else seconds
        clock=c.publish(root/'phase_clock.json',dict(plan=c.artifact(c.PLAN),stage=stage_item,operation=operation,
            seconds=seconds,unix_start=time.time(),monotonic_start=time.monotonic(),boot_identity=release['boot_identity']))
        release_item=c.publish(root/'original_release.json',release)
    else:
        previous,_=validate_driver_exit(resume_from,paused=True)
        c.require(operation=='live' and previous['operation']==operation and previous['stage']==stage_item and
            previous['release']==release,'Exact unchanged source/clock on resume')
        seconds=previous['seconds'];clock=previous['stage_clock'];release_item=previous['release_item']
    value=dict(schema='cycle2_driver_request_v1',plan=c.artifact(c.PLAN),stage=stage_item,
               root=root.relative_to(c.ROOT).as_posix(),operation=operation,release=release,stage_clock=clock,
               seconds=seconds,controller_cpus=stage['controller_cpus'],resume_from=resume_from,release_item=release_item,
               fixture_mode=fixture_mode if operation=='detached_fixture' else None)
    item=c.publish(root/'driver_request.json',value);request(item);return item


def validate_driver_exit(item,*,paused=False):
    value=execution.read_bound(item)
    c.require(value['status']=='passed' and type(value['actual_exit_code']) is int and value['actual_exit_code']==0
              and value['error'] is None and value['cleanup_errors']==[], 'Actual clean driver exit')
    original=request(value['request']);root=c.ROOT/original['root']
    c.require(item['path']==(root/'observed_driver_exit.json').relative_to(c.ROOT).as_posix(),'Original supervisor exit receipt')
    custody=value['custody']
    c.require(custody['all_job_members_accounted'] is True and custody['actual_job_empty'] is True
              and custody['cleanup_errors']==[] and custody['job_accounting']['active']==0
              and custody['job_accounting']['total']==len(custody['identities'])
              and len(custody['identities'])==len(custody['exit_codes']), 'Complete actual native driver closure')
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
    allowed=current_run_retirements(original,result)
    c.require(value['expected_retirement_identities']==allowed and value['observer_identity'] not in allowed,
        'Exact independently validated current-run retirement union; observer must exit zero')
    execution.validate_completion_proof(custody,allowed,value['identity'])
    c.require(value['command']==value['observed_command']==command(value['request'],'driver'),
              'Exact observed driver command before release')
    clock=execution.read_bound(original['stage_clock'])
    for kind in ('unix','monotonic'):
        c.require(clock[kind+'_start']<=value[kind+'_start']<=value[kind+'_end']
                  <min(original['release'][kind+'_deadline'],clock[kind+'_start']+clock['seconds']),
                  'Actual driver closure retained original global and phase clocks')
    return original,result


def current_run_retirements(original,result):
    """Derive from exact current-run child receipts; never trust a snapshot list."""
    payload=result['payload']
    c.require(type(payload) is dict and payload['status']==result['status'] and
        payload['plan_item']==original['plan'] and payload['stage_item']==original['stage'] and
        payload['release_item']==original['release_item'] and payload['original_deadlines']==original['release'],
        'Exact source/clock-bound driver snapshot')
    inherited=[]
    if original.get('resume_from') is not None:
        prior_request,prior=validate_driver_exit(original['resume_from'],paused=True)
        c.require(prior_request['stage']==original['stage'] and prior_request['stage_clock']==original['stage_clock'] and
            prior_request['release_item']==original['release_item'], 'Exact unchanged paused predecessor')
        inherited=prior['payload']['state']['executions']
    entries=payload['state']['executions']
    c.require(type(entries) is list and entries[:len(inherited)]==inherited and
        len({x['path'] for x in entries})==len(entries), 'Exact inherited receipt prefix and unique execution history')
    current=entries[len(inherited):]
    c.require(payload['current_run_executions']==current, 'Snapshot current-run list is the exact fresh suffix')
    allowed={};phase_root=c.ROOT/original['root']/'work/phases'
    for item in current:
        c.require(c.resolve(item).is_relative_to(phase_root), 'Only current attempt phase receipts belong to this outer Job')
        receipt=execution.read_bound(item);execution.validate_exit(receipt)
        nested=execution.read_bound(receipt['request'])
        c.require(receipt['supervisor_identity']==result['identity'] and nested['parent']==result['identity'] and
            nested['plan']==original['plan'] and nested['stage']==original['stage'] and
            c.resolve(receipt['request']).parent==c.resolve(item).parent, 'Exact current driver owns each nested execution')
        if original['operation']=='detached_fixture':
            c.require(nested['component']=='fixture' and nested['mode']==original['fixture_mode'], 'Only exact excluded fixture child')
        elif original['operation']=='live_qualification':
            c.require(nested['component']=='live' and nested['mode'] in ('qualification','qualification_audit'),
                'Qualification snapshot has no live games')
        else:c.require(nested['component']=='live','Only prospective live child stages')
        for ident in receipt['expected_retirement_identities']:
            c.require(original['operation'] in ('live','live_shakedown') and nested['mode']=='play', 'Retirement allowance is scientific PLAY only')
            key=(ident['pid'],ident['created'])
            c.require(key not in allowed and ident!=result['identity'], 'One current exact descendant retirement, never the driver')
            allowed[key]=ident
    answer=[allowed[key] for key in sorted(allowed)]
    c.require(payload['expected_nested_retirements']==answer, 'Snapshot retirement list equals independent current-play union')
    return answer


def validated_snapshot(item):
    return validate_driver_exit(item,paused=True)[1]['payload']


def command(item, role):
    c.require(role in ('observer','driver'), 'Exact native launcher role')
    module = 'tools.splendorust_cycle3_live_20261207.launcher'
    args = [sys.executable,'-B','-u','-m',module]
    args += [role]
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
    value=request(item);root=c.ROOT/value['root']
    release_wait(root/'launch_release.json',item,'observer')
    c.publish(root/'observer_claim.json',dict(identity=execution.identity(),request=item,time=c.now()))
    psutil.Process().cpu_affinity(value['controller_cpus'])
    plan=c.read(c.PLAN);phase_clock=execution.read_bound(value['stage_clock'])
    local={k:phase_clock[k] for k in ('unix_start','monotonic_start','seconds')}
    boundary=execution.Boundary(plan,value['release'],local)
    args=command(item,'driver');process=job=custody=ident=None;proof=None;cleanup=[];error=None;allowed=[]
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
            allowed=current_run_retirements(value,result)
            c.require(execution.identity() not in allowed, 'Observer never receives a retirement exception')
            proof=execution.completion_proof(custody,allowed,timeout=CleanupBudget(boundary).remaining() if allowed else CLEAN_SECONDS)
            execution.validate_completion_proof(proof,allowed,ident)
            boundary()
    except BaseException:error=traceback.format_exc()
    finally:
        if custody is not None and proof is None:
            try:proof=CleanupBudget(boundary).retire(custody)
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
                custody=proof,error=error,cleanup_errors=cleanup,expected_retirement_identities=allowed,
                command=args,observed_command=observed_command,unix_start=began_wall,unix_end=time.time(),
                monotonic_start=began_mono,monotonic_end=time.monotonic(),
                result=c.artifact(root/'driver_result.json') if (root/'driver_result.json').exists() else None)
    receipt=c.publish(root/'observed_driver_exit.json',result)
    c.publish(root/'observer_result.json',dict(status=result['status'],identity=execution.identity(),request=item,
                                             observed_exit=receipt,exact_observer_absence_still_required=True))
    return 0 if result['status']=='passed' else 1


def driver(item):
    value=request(item);root=c.ROOT/value['root']
    release_wait(root/'driver_release.json',item,'driver')
    error=None;payload=None;instance=None;executions=[]
    try:
        psutil.Process().cpu_affinity(value['controller_cpus'])
        stage=execution.read_bound(value['stage']);clock=execution.read_bound(value['stage_clock'])
        boundary=execution.Boundary(c.read(c.PLAN),value['release'],
            {k:clock[k] for k in ('unix_start','monotonic_start','seconds')})
        boundary()
        from tools import future_training_rules_20261021 as guard
        runtime_sources=guard.verify_runtime_sources()
        if value['operation']=='detached_fixture':
            choices=[x for x in stage['allowed_modes'] if x['component']=='fixture' and x['mode']==value['fixture_mode']]
            c.require(len(choices)==1,'One exact bounded model-free fixture contract')
            ran=execution.run_stage(root/'work/phases/fixture',plan_item=value['plan'],stage_item=value['stage'],
                release=value['release'],inputs={},callback=boundary,**choices[0])
            executions.append(ran['execution']);c.require(ran['status']=='passed','Intended or unexpected fixture failure remains failed')
            payload=dict(status='passed',state=dict(executions=executions),plan_item=value['plan'],stage_item=value['stage'],
                release_item=value['release_item'],original_deadlines=value['release'],current_run_executions=executions,
                expected_nested_retirements=[],models=0,new_games=0,qualification_only=True)
        else:
            from .driver import Driver
            effective=execution.effective_plan(stage,c.read(c.PLAN))
            c.require(value['operation']=='live_qualification' or effective['qualification_only'] is False,
                'Reference-clone qualification can never enter scientific play')
            c.require(('shakedown' in effective)==(value['operation']=='live_shakedown'),
                'Cycle 3: a shakedown plan runs only as the excluded shakedown operation, never as science')
            instance=Driver(folder=root/'work',plan_item=value['plan'],stage_item=value['stage'],
                release_item=value['release_item'],boundary=boundary,runtime_sources=runtime_sources,
                resume_execution=value.get('resume_from'),validate_driver_exit=validated_snapshot,
                qualification_only=effective['qualification_only'])
            payload=instance.qualify() if value['operation']=='live_qualification' else instance.run()
            executions=instance.state['executions']
        boundary();c.require(payload['status'] in ('passed','paused'),'Explicit completed or clean paused disposition')
    except BaseException:
        error=traceback.format_exc()
        if instance is not None:executions=instance.state['executions']
    result=dict(status='failed' if error else payload['status'],identity=execution.identity(),request=item,
        payload=payload,error=error,executions=executions)
    c.publish(root/'driver_result.json',result)
    return 1 if error else 0


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('role',choices=['launch','observer','driver'])
    parser.add_argument('--request',required=True);parser.add_argument('--sha256',required=True);args=parser.parse_args()
    item=c.artifact(Path(args.request).absolute());c.require(item['sha256']==args.sha256,'Exact driver request hash')
    if args.role=='launch':print(c.canonical(launch(item)))
    else:raise SystemExit(observer(item) if args.role=='observer' else driver(item))
