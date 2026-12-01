"""Separate native-owned succession bridge; no changes to frozen launchers.

launch and release_wait preserve launch_v4 exactly. Observer and exit validation
retain all original predicates and additionally validate separately owned delegated
drivers. Only this orchestrator Job permits explicit breakaway (never silent).
"""
import argparse
import ctypes
import os
from ctypes import wintypes
from pathlib import Path
import subprocess
import sys
import time
import traceback

import psutil
from tools.splendorust_cycle2_20261125 import common as c
from . import training_execution as execution
from tools.splendorust_cycle2_downstream_20261129.cleanup import CLEAN_SECONDS, CleanupBudget, JobCustody
from tools.splendorust_collection4096_20261115.owner import child_environment
from tools.splendorust_collection4096_resume_20261118_v2.ownership import finish_exact_process


class _DelegationJob:
    """Coordinator-only kill-on-close Job permits explicit separately owned delegation."""
    def __init__(self, pid):
        self.handle = None
        if os.name != "nt":
            return
        from ctypes import wintypes as w

        class Basic(ctypes.Structure):
            _fields_ = [("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
                        ("flags", w.DWORD), ("minimum_working_set", ctypes.c_size_t),
                        ("maximum_working_set", ctypes.c_size_t), ("active_processes", w.DWORD),
                        ("affinity", ctypes.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD)]

        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in
                        ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")]

        class Extended(ctypes.Structure):
            _fields_ = [("basic", Basic), ("io", IO), ("process_memory", ctypes.c_size_t),
                        ("job_memory", ctypes.c_size_t), ("peak_process_memory", ctypes.c_size_t),
                        ("peak_job_memory", ctypes.c_size_t)]

        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        self.api.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
        self.api.CreateJobObjectW.restype = w.HANDLE
        self.api.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
        self.api.SetInformationJobObject.restype = w.BOOL
        self.api.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
        self.api.OpenProcess.restype = w.HANDLE
        self.api.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        self.api.AssignProcessToJobObject.restype = w.BOOL
        self.api.CloseHandle.argtypes = [w.HANDLE]
        self.api.CloseHandle.restype = w.BOOL
        handle = self.api.CreateJobObjectW(None, None)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = Extended()
        info.basic.flags = 0x2800  # KILL_ON_JOB_CLOSE | BREAKAWAY_OK; never SILENT_BREAKAWAY
        process_handle = None
        try:
            if not self.api.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
                raise ctypes.WinError(ctypes.get_last_error())
            process_handle = self.api.OpenProcess(0x0100 | 0x0001, False, pid)
            if not process_handle or not self.api.AssignProcessToJobObject(handle, process_handle):
                raise ctypes.WinError(ctypes.get_last_error())
            self.api.QueryInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.c_void_p]
            self.api.QueryInformationJobObject.restype = w.BOOL
            observed = Extended()
            if not self.api.QueryInformationJobObject(handle, 9, ctypes.byref(observed), ctypes.sizeof(observed), None):
                raise ctypes.WinError(ctypes.get_last_error())
            c.require(observed.basic.flags == 0x2800, 'Exact explicit orchestrator-only delegation Job flags')
            self.flags = int(observed.basic.flags)
            self.handle = handle
        finally:
            if process_handle:
                self.api.CloseHandle(process_handle)
            if self.handle is None:
                self.api.CloseHandle(handle)

    def close(self):
        if self.handle is not None:
            self.api.CloseHandle(self.handle)
            self.handle = None


def request(item):
    value=execution.read_bound(item)
    c.require(value['schema']=='cycle2_succession_request_v1' and value['plan']==c.artifact(c.PLAN),
              'Exact separately reviewed succession request')
    stage=execution.validate_stage(value['stage'],value['plan'])
    c.require(stage['driver_operations']==[value['operation']] and
              value['operation'] in ('succession','succession_fixture') and stage['allowed_modes']==[] and
              stage['succession_configuration']==value['configuration'],
              'Succession dispatch is fixed to the reviewed configuration, with no model mode')
    review=execution.read_bound(stage['independent_review'])
    c.require(review['approved'] is True and review['blocking_findings']==[] and
        review['stage_contract_sha256']==c.digest({k:v for k,v in stage.items() if k!='independent_review'}),
        'Exact independent succession or excluded fixture procedure review')
    c.require(value['resume_from'] is None and
              value['controller_cpus']==stage['controller_cpus'], 'No automatic succession resume')
    c.require(item['path']==value['root']+'/driver_request.json','Exclusive succession request directory')
    execution.check_release(value['release'],c.read(c.PLAN))
    clock=execution.read_bound(value['stage_clock']);release=value['release']
    c.require(clock['plan']==value['plan'] and clock['stage']==value['stage'] and
        clock['operation']==value['operation'] and clock['seconds']==value['seconds']==stage['stage_seconds'] and
        clock['boot_identity']==release['boot_identity'], 'Exact original bounded succession phase clock')
    if value['operation']=='succession':
        from .handover import SUCCESSOR
        c.require(c.ROOT/value['root'] == SUCCESSOR, 'Single fixed c201 downstream queue destination')
        c.require(stage['purpose']=='scientific' and clock['unix_start']==release['unix_origin'] and
            clock['monotonic_start']==release['monotonic_origin'] and value['seconds']==
            c.read(c.PLAN)['limits']['total_seconds'], 'Succession retains original total origin and deadline')
    else:
        c.require(stage['purpose']=='qualification' and type(value['seconds']) in (int,float) and
            0<value['seconds']<=600, 'Only bounded excluded model-free delegation fixture')
    from . import queue as succession
    succession.validate_configuration(value['configuration'],stage=stage)
    return value


def prepare_driver(root,stage_item,release,configuration):
    root=Path(root).absolute();c.require(root.is_relative_to(c.OUT) or root.is_relative_to(c.PREP),
        'Prospective succession output only')
    c.require(not root.exists(),'Exclusive succession instance; no restart or duplicate')
    stage=execution.validate_stage(stage_item,c.artifact(c.PLAN))
    c.require(stage['driver_operations'] in (['succession'],['succession_fixture']), 'Fixed normal progression or excluded fixture')
    operation=stage['driver_operations'][0];seconds=stage['stage_seconds']
    if operation == 'succession':
        from .handover import SUCCESSOR, verify_stopped_queue
        c.require(root == SUCCESSOR and stage['succession_configuration'] == configuration,
                  'Fixed successor and independently approved configuration')
        verify_stopped_queue(execution.read_bound(configuration))
    clock=c.publish(root/'phase_clock.json',dict(plan=c.artifact(c.PLAN),stage=stage_item,operation=operation,
        seconds=seconds,unix_start=release['unix_origin'] if operation=='succession' else time.time(),
        monotonic_start=release['monotonic_origin'] if operation=='succession' else time.monotonic(),
        boot_identity=release['boot_identity']))
    item=c.publish(root/'driver_request.json',dict(schema='cycle2_succession_request_v1',plan=c.artifact(c.PLAN),
        stage=stage_item,root=root.relative_to(c.ROOT).as_posix(),operation=operation,configuration=configuration,
        release=release,stage_clock=clock,seconds=seconds,controller_cpus=stage['controller_cpus'],resume_from=None))
    request(item);return item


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
    delegated=c.read(root/'delegation_job.json')
    c.require(delegated==dict(request=value['request'],identity=value['identity'],flags=0x2800,
        scope='coordinator_and_synchronous_owned_workers_only',delegated_drivers_have_separate_jobs=True),
        'Explicit queried delegation Job scope; scientific trees are independently accounted')
    from . import queue as succession
    succession.validate_delegations(root,result)
    return original,result


def command(item, role):
    module = 'tools.splendorust_cycle2_downstream_20261129.'+('queue_launcher' if role=='observer' else 'queue')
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
    args=command(item,'driver');process=job=custody=ident=None;proof=None;cleanup=[];error=None
    began_mono,began_wall=time.monotonic(),time.time();observed_command=None
    try:
        with (root/'driver.stdout.log').open('xb') as out,(root/'driver.stderr.log').open('xb') as err:
            process=subprocess.Popen(args,cwd=c.ROOT,env=child_environment(),stdin=subprocess.DEVNULL,
                                     stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            ident=dict(pid=process.pid,created=psutil.Process(process.pid).create_time())
            observed_command=psutil.Process(process.pid).cmdline()
            c.require(observed_command==args,'Exact driver command')
            job=_DelegationJob(process.pid);custody=JobCustody(job);custody.verify_declared([ident])
            c.publish(root/'delegation_job.json',dict(request=item,identity=ident,flags=job.flags,
                scope='coordinator_and_synchronous_owned_workers_only',delegated_drivers_have_separate_jobs=True))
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
            from . import queue as succession
            succession.validate_delegations(root,result)
            proof=custody.empty_proof(forced=False,timeout=CLEAN_SECONDS)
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
    if args.role=='launch':print(c.canonical(launch(item)))
    else:raise SystemExit(observer(item))
