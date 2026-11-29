"""Retained-handle launch and actual detached fixtures for saved-only finalization."""
import argparse, ctypes, subprocess, sys, time
from ctypes import wintypes
from pathlib import Path
import psutil
from . import control as c
from . import preparation as prep
from tools.splendorust_collection4096_resume_20261118_v2.ownership import verify_observations

def launch(plan_path):
    plan_path=Path(plan_path).absolute();sha=c.old.sha(plan_path)
    plan,scientific,original=c.load_plan(plan_path,sha)
    c.old.verify(plan['inputs'])
    root=c.directory(plan['output_root'])
    c.require(not (root/'detached/launch.json').exists() and not (root/'claim.json').exists(),
        'Single-use detached saved audit')
    c.destination(root,'detached/stdout.log')
    argv=[sys.executable,'-B','-u','-m',c.PACKAGE+'.runner','--role','observer',
        '--plan',str(plan_path),'--plan-sha256',sha]
    flags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_BREAKAWAY_FROM_JOB|4
    proc=None;resumed=False
    try:
        with (root/'detached/stdout.log').open('xb') as stdout,(root/'detached/stderr.log').open('xb') as stderr:
            proc=subprocess.Popen(argv,cwd=c.ROOT,env=c.child_environment(),stdin=subprocess.DEVNULL,
                stdout=stdout,stderr=stderr,creationflags=flags)
            handle=wintypes.HANDLE(int(proc._handle));kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            gettimes=kernel.GetProcessTimes
            gettimes.argtypes=[wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)];gettimes.restype=wintypes.BOOL
            clocks=[wintypes.FILETIME() for _ in range(4)]
            c.require(gettimes(handle,*[ctypes.byref(x) for x in clocks]),'Native observer creation identity')
            native_birth=(((int(clocks[0].dwHighDateTime)<<32)|int(clocks[0].dwLowDateTime))-116444736000000000)/1e7
            ident=dict(pid=proc.pid,created=psutil.Process(proc.pid).create_time())
            c.require(abs(native_birth-ident['created'])<=.000002,'Native retained-handle and OS birth agree')
            inside=wintypes.BOOL();fn=kernel.IsProcessInJob
            fn.argtypes=[wintypes.HANDLE,wintypes.HANDLE,ctypes.POINTER(wintypes.BOOL)];fn.restype=wintypes.BOOL
            c.require(fn(handle,None,ctypes.byref(inside)) and not inside.value,'Observer outside transient tool Job')
            c.require(proc.poll() is None and c.exact_alive(ident) and not psutil.Process(proc.pid).children(recursive=True),
                'Exact suspended observer has started no child')
            prepared=c.save(root,'detached/prepared.json',dict(status='prepared_suspended',identity=ident,argv=argv,
                plan=c.old.artifact(plan_path),outside_transient_job=True,retained_handle_verified=True,
                native_birth=native_birth,model_calls=0,new_games=0,time=c.old.now()))
            resume=ctypes.WinDLL('ntdll').NtResumeProcess
            resume.argtypes=[wintypes.HANDLE];resume.restype=ctypes.c_long
            c.require(resume(handle)==0,'Explicit retained observer-handle start')
            resumed=True
            receipt=c.save(root,'detached/launch.json',dict(status='launched',identity=ident,prepared=prepared,
                plan=c.old.artifact(plan_path),outside_transient_job=True,time=c.old.now()))
        return proc,ident,receipt
    except BaseException:
        if proc is not None and not resumed:
            terminate=ctypes.windll.kernel32.TerminateProcess
            terminate.argtypes=[wintypes.HANDLE,wintypes.UINT];terminate.restype=wintypes.BOOL
            c.require(terminate(wintypes.HANDLE(int(proc._handle)),125),'Clean exact suspended observer')
            proc.wait(timeout=5)
        # Once resumed, leave the bounded owner alive if publication itself fails.
        raise

def verify_fixture(result):
    c.require(result['status']=='passed' and result['inputs']==prep.sources() and
        result['models']==result['games']==0 and len(result['cases'])==2,'Exact source-bound two-case actual fixture')
    for negative,case in zip((False,True),result['cases'],strict=True):
        c.require(case['negative'] is negative and type(case['actual_observer_exit']) is int and
            case['actual_observer_exit']==int(negative) and not c.exact_alive(case['identity']),
            'Actual detached observer exit and absence')
        c.old.verify([case['plan'],case['launch'],case['observer_exit']])
        plan,_,_=c.load_plan(c.old.resolve(case['plan']),case['plan']['sha256'])
        c.require(plan['operation']==('fixture_failure' if negative else 'fixture_success'), 'Exact expected fixture operation')
        code={x['path']:x for x in plan['inputs']}
        c.require(all(code.get(x['path'])==x for x in prep.sources()),'Actual fixture binds every final source')
        root=c.ROOT/plan['output_root'];observer_exit=c.read(c.old.resolve(case['observer_exit']))
        c.require(observer_exit['identity']==case['identity'] and observer_exit['actual_exit_code']==int(negative),
            'Retained outer observer handle receipt')
        launch=c.read(c.old.resolve(case['launch']))
        c.require(launch['identity']==case['identity'] and launch['plan']==case['plan'] and launch['outside_transient_job'] is True,
            'Actual detached identity and freeze')
        for role in ('observer','owner','worker'):
            value=c.read(root/role/'result.json')
            c.require(value['status']==('failed' if negative else 'passed') and value['role']==role and
                value['operation']==plan['operation'] and value['plan']==case['plan'] and
                value['model_calls']==value['new_games']==value['retries']==0 and not c.exact_alive(value['identity']),
                'Exact actual fixture role result and absence')
            if role=='observer':
                c.require(value['identity']==case['identity'],'Observed outer identity matches final observer result')
            if negative and role=='worker':
                c.require('Intentional saved-only detached fixture failure' in value['error'],'Only intended worker failure')
        for role in ('owner','worker'):
            value=c.read(root/role/'observed_exit.json');verify_observations(value)
            result_path=root/role/'result.json';role_result=c.read(result_path)
            c.require(type(value['actual_exit_code']) is int and value['actual_exit_code']==int(negative) and
                value['cleanup_errors']==[] and value['identity']==role_result['identity'] and
                value['result']==c.old.artifact(result_path),
                'Actual child exit and cleanup')
            for identity in [value['identity'],*value['observed_owned_identities']]:
                c.require(not c.exact_alive(identity),'Every exact fixture descendant absent')
    return True

def probe(label):
    c.require(label.isalnum(),'Safe exclusive fixture label')
    base=prep.PREP/('detached_'+label);base.mkdir(parents=True,exist_ok=False)
    before=prep.sources();cases=[]
    for negative in (False,True):
        root=base/('negative' if negative else 'positive')
        plan=prep.build_plan(root,'fixture_failure' if negative else 'fixture_success')
        plan['local_seconds']=180
        item=c.save(root,'freeze.json',plan)
        proc,identity,launched=launch(c.old.resolve(item))
        exitcode=proc.wait(timeout=240)
        c.require(exitcode==int(negative) and not c.exact_alive(identity),'Actual expected detached observer exit')
        observed=c.save(root,'detached/observer_exit.json',dict(identity=identity,actual_exit_code=exitcode,
            plan=item,exact_observer_absent=True,time=c.old.now()))
        cases.append(dict(negative=negative,identity=identity,actual_observer_exit=exitcode,
            plan=item,launch=launched,observer_exit=observed))
    c.require(before==prep.sources(),'No source changed during actual detached fixture')
    result=dict(status='passed',inputs=before,cases=cases,models=0,games=0)
    verify_fixture(result)
    return c.save(base,'result.json',result)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['probe','launch'])
    parser.add_argument('--label');parser.add_argument('--plan');args=parser.parse_args()
    if args.command=='probe':item=probe(args.label)
    else:_,_,item=launch(args.plan)
    print(c.old.canonical(item))
