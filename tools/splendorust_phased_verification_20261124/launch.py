"""Hidden owned qualification pipeline; never controls the existing audit."""
import argparse,ctypes,os,subprocess,sys,time,traceback
from ctypes import wintypes
from pathlib import Path
import psutil
from . import qualification as q
from .content import require
from tools.local_player_qualification_128.clock import _WindowsJob
from tools.splendorust_collection4096_20261115.owner import child_environment,wait_for_absence
from tools.splendorust_collection4096_resume_20261118_v2.ownership import (
    observe_job,ownership_proofs,verify_observations,finish_exact_process,METHOD)

def release_wait(path,plan_item,role):
    until=time.monotonic()+30
    while not path.exists():
        require(time.monotonic()<until,'Bounded launch handshake');time.sleep(.05)
    doc=q.old.read(path)
    require(doc['identity']==q.old.identity() and doc['plan']==plan_item and doc['role']==role,'Exact launch release')
    if role=='qualification':
        require(doc['windows_job_assigned'] is True and q.old.exact_alive(doc['parent']),'Exact live native supervisor')
    else:
        require(doc['outside_transient_job'] is True and doc['retained_handle_verified'] is True,
            'Native detached observer custody before release')
    return doc

def launch(plan_item):
    plan=q.validate_plan(q.read_bound(plan_item));q.old.verify(plan['inputs'])
    root=q.ROOT/q.OUT
    require(not any((root/name).exists() for name in ['launch_release.json','observer_claim.json','claim.json']),
        'Do not start a duplicate qualification pipeline')
    command=[sys.executable,'-B','-u','-m',q.PACKAGE+'.launch','--role','observer',
        '--plan',str(q.old.resolve(plan_item)),'--sha256',plan_item['sha256']]
    flags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_BREAKAWAY_FROM_JOB|4
    process=None;resumed=False
    try:
        with (root/'observer.stdout.log').open('xb') as out,(root/'observer.stderr.log').open('xb') as err:
            process=subprocess.Popen(command,cwd=q.ROOT,env=child_environment(),stdin=subprocess.DEVNULL,stdout=out,stderr=err,
                creationflags=flags)
            handle=wintypes.HANDLE(int(process._handle));kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            gettimes=kernel.GetProcessTimes
            gettimes.argtypes=[wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)];gettimes.restype=wintypes.BOOL
            clocks=[wintypes.FILETIME() for _ in range(4)]
            require(gettimes(handle,*[ctypes.byref(x) for x in clocks]),'Retained native observer identity')
            native_birth=(((int(clocks[0].dwHighDateTime)<<32)|int(clocks[0].dwLowDateTime))-116444736000000000)/1e7
            identity=dict(pid=process.pid,created=psutil.Process(process.pid).create_time())
            require(abs(native_birth-identity['created'])<=.000002,'Native handle and OS process birth agree')
            inside=wintypes.BOOL();injob=kernel.IsProcessInJob
            injob.argtypes=[wintypes.HANDLE,wintypes.HANDLE,ctypes.POINTER(wintypes.BOOL)];injob.restype=wintypes.BOOL
            require(injob(handle,None,ctypes.byref(inside)) and not inside.value,'Observer outside transient tool Job')
            require(process.poll() is None and q.old.exact_alive(identity) and not psutil.Process(process.pid).children(recursive=True),
                'Suspended observer has not started any child')
            release=q.write(q.OUT+'/launch_release.json',dict(identity=identity,parent=q.old.identity(),role='observer',
                plan=plan_item,command=command,unix=time.time(),outside_transient_job=True,
                retained_handle_verified=True,native_birth=native_birth))
            resume=ctypes.WinDLL('ntdll').NtResumeProcess
            resume.argtypes=[wintypes.HANDLE];resume.restype=ctypes.c_long
            require(resume(handle)==0,'Explicit retained-handle observer start');resumed=True
        return q.write(q.OUT+'/launch_receipt.json',dict(status='launched',identity=identity,plan=plan_item,release=release,
            command=command,current_audit_unchanged=True,models=0,new_games=0,outside_transient_job=True))
    except BaseException:
        error=traceback.format_exc()
        if process is not None and not resumed:
            terminate=ctypes.WinDLL('kernel32').TerminateProcess
            terminate.argtypes=[wintypes.HANDLE,wintypes.UINT];terminate.restype=wintypes.BOOL
            require(terminate(wintypes.HANDLE(int(process._handle)),125),'Cleanup exact suspended observer')
            process.wait(timeout=5)
        q.write(q.OUT+'/launch_failure.json',dict(status='failed',error=error,resumed=resumed,
            observer_left_running_if_resumed=resumed))
        raise

def observer(plan_item):
    plan=q.validate_plan(q.read_bound(plan_item));root=q.ROOT/q.OUT
    release_wait(root/'launch_release.json',plan_item,'observer');q.old.verify(plan['inputs'])
    psutil.Process().cpu_affinity([2]);began=time.time();mono=time.monotonic()
    q.write(q.OUT+'/observer_claim.json',dict(identity=q.old.identity(),plan=plan_item,unix_start=began,monotonic_start=mono))
    command=[sys.executable,'-B','-u','-m',q.PACKAGE+'.qualification',
        '--plan',str(q.old.resolve(plan_item)),'--sha256',plan_item['sha256']]
    process=job=identity=None;observed={};proofs=[];cleanup=[];error=None
    try:
        with (root/'qualification.stdout.log').open('xb') as out,(root/'qualification.stderr.log').open('xb') as err:
            process=subprocess.Popen(command,cwd=q.ROOT,env=child_environment(),stdin=subprocess.DEVNULL,stdout=out,stderr=err,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            identity=dict(pid=process.pid,created=psutil.Process(process.pid).create_time());job=_WindowsJob(process.pid)
            observe_job(job,observed);require(identity in observed.values(),'Native membership before release')
            q.write(q.OUT+'/qualification_release.json',dict(identity=identity,parent=q.old.identity(),role='qualification',
                plan=plan_item,command=command,windows_job_assigned=True))
            while process.poll() is None:
                require(time.time()<plan['original_total_deadline_utc'] and time.time()-began<plan['overall_seconds'] and
                    time.monotonic()-mono<plan['overall_seconds'],'Bounded unchanged total deadline')
                require(not (root/'stop.json').exists(),'Qualification stop retained')
                total=observe_job(job,observed)+psutil.Process().memory_info().rss
                require(total<=plan['limits']['aggregate_rss_bytes'],'Actual aggregate memory bound')
                for ident in observed.values():
                    if q.old.exact_alive(ident):
                        require(psutil.Process(ident['pid']).memory_info().rss<=plan['limits']['process_rss_bytes'],
                            'Actual individual memory bound')
                time.sleep(1)
            require(process.returncode==0,'Observed qualification exit zero')
            result=q.old.read(root/'result.json')
            require(result['status']=='passed' and result['identity']==identity and result['plan']==plan_item,
                'Exact successfully completed qualification')
    except BaseException:error=traceback.format_exc()
    finally:
        if job is not None:
            try:observe_job(job,observed);proofs=ownership_proofs(job)
            except BaseException:cleanup.append(traceback.format_exc())
            try:job.close()
            except BaseException:cleanup.append(traceback.format_exc())
        if process is not None:
            try:finish_exact_process(process,identity)
            except BaseException:cleanup.append(traceback.format_exc())
        wait_for_absence(list(observed.values()),seconds=5.)
        for ident in observed.values():
            if q.old.exact_alive(ident):cleanup.append('Exact owned identity remains alive: '+repr(ident))
    value=dict(status='passed' if error is None and not cleanup else 'failed',error=error,cleanup_errors=cleanup,
        identity=identity,observer_identity=q.old.identity(),plan=plan_item,command=command,
        actual_exit_code=None if process is None else process.returncode,
        observed_owned_identities=list(observed.values()),ownership_method=METHOD,job_membership_observations=proofs,
        result=q.old.artifact(root/'result.json') if (root/'result.json').exists() else None,
        unix_start=began,unix_end=time.time(),models=0,new_games=0,retries=0)
    try:verify_observations(value)
    except BaseException:value['status']='failed';value['error']=(value['error'] or '')+'\n'+traceback.format_exc()
    q.write(q.OUT+'/observed_qualification_exit.json',value)
    q.write(q.OUT+'/observer_result.json',dict(status=value['status'],identity=q.old.identity(),plan=plan_item,
        observed_exit=q.old.artifact(root/'observed_qualification_exit.json'),error=value['error'],
        exact_observer_absence_still_required=True))
    return 0 if value['status']=='passed' else 1

def main():
    p=argparse.ArgumentParser();p.add_argument('--role',choices=['launch','observer'],required=True)
    p.add_argument('--plan',required=True);p.add_argument('--sha256',required=True);args=p.parse_args()
    path=Path(args.plan).absolute()
    require(path==q.ROOT/q.OUT/'freeze.json' and q.old.sha(path)==args.sha256,'Frozen qualification launch')
    item=q.old.artifact(path)
    if args.role=='launch':print(q.old.canonical(launch(item)))
    else:raise SystemExit(observer(item))

if __name__=='__main__':main()
