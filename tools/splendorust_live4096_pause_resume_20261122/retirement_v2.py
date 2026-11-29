"""Exact-handle retirement of the user-paused predecessor, never resumption.

Default CLI is read-only. Explicit execution re-suspends the93 retained exact
processes to cover newly appearing threads, never unsuspends. It requires a
source-bound independent review and complete preservation receipt. V1 and its
failed strict-thread-inventory preflight remain preserved.
"""
from datetime import datetime, timezone
import argparse
import ctypes
import os
from pathlib import Path
import time
import psutil
from . import admission as a

ROOT_PIDS=(32096,30892,14652)  # Owner, launcher, observer: last, in this order.
EPOCH=116444736000000000
EXIT_CODE=125


class Kernel:
    def __init__(self):
        a.require(os.name=='nt','Windows native exact handles required')
        from ctypes import wintypes as w
        self.w=w;self.api=ctypes.WinDLL('kernel32',use_last_error=True)
        self.nt=ctypes.WinDLL('ntdll',use_last_error=True)
        signatures={'OpenProcess':([w.DWORD,w.BOOL,w.DWORD],w.HANDLE),
            'CloseHandle':([w.HANDLE],w.BOOL),'GetProcessId':([w.HANDLE],w.DWORD),
            'GetProcessTimes':([w.HANDLE,*([ctypes.POINTER(w.FILETIME)]*4)],w.BOOL),
            'WaitForSingleObject':([w.HANDLE,w.DWORD],w.DWORD),
            'OpenThread':([w.DWORD,w.BOOL,w.DWORD],w.HANDLE),
            'GetProcessIdOfThread':([w.HANDLE],w.DWORD),
            'TerminateProcess':([w.HANDLE,w.UINT],w.BOOL)}
        for name,(args,result) in signatures.items():
            fn=getattr(self.api,name);fn.argtypes=args;fn.restype=result
        self.nt.NtQueryInformationThread.argtypes=[w.HANDLE,ctypes.c_int,ctypes.c_void_p,w.ULONG,ctypes.POINTER(w.ULONG)]
        self.nt.NtQueryInformationThread.restype=ctypes.c_long
        self.nt.NtSuspendProcess.argtypes=[w.HANDLE];self.nt.NtSuspendProcess.restype=ctypes.c_long

    def open(self,pid):
        handle=self.api.OpenProcess(0x1000|0x100000|0x0001|0x0800,False,pid)
        if not handle:raise ctypes.WinError(ctypes.get_last_error())
        return handle

    def close(self,handle):
        if not self.api.CloseHandle(handle):raise ctypes.WinError(ctypes.get_last_error())

    def identity(self,handle):
        pid=int(self.api.GetProcessId(handle));a.require(pid>0,'Native handle PID')
        created,ended,kernel,user=(self.w.FILETIME() for _ in range(4))
        if not self.api.GetProcessTimes(handle,*[ctypes.byref(x) for x in (created,ended,kernel,user)]):
            raise ctypes.WinError(ctypes.get_last_error())
        ticks=(int(created.dwHighDateTime)<<32)|int(created.dwLowDateTime)
        cpu_ticks=sum((int(x.dwHighDateTime)<<32)|int(x.dwLowDateTime) for x in (kernel,user))
        return dict(pid=pid,created=psutil.Process(pid).create_time(),creation_filetime=ticks,cpu_seconds=cpu_ticks/1e7,
                    parent_pid=psutil.Process(pid).ppid())

    def alive(self,handle):
        value=self.api.WaitForSingleObject(handle,0)
        a.require(value in (0,258),'Native process wait succeeded')
        return value==258

    def snapshot(self):
        return {p.info['pid']:p.info['ppid'] for p in psutil.process_iter(['pid','ppid'])}

    def threads(self,handle):
        pid=int(self.api.GetProcessId(handle));tids=sorted(row.id for row in psutil.Process(pid).threads())
        a.require(tids,'Live paused process has extant threads')
        rows=[]
        for tid in tids:
            thread=self.api.OpenThread(0x0040,False,tid)
            if not thread:raise ctypes.WinError(ctypes.get_last_error())
            try:
                a.require(int(self.api.GetProcessIdOfThread(thread))==pid,'Thread belongs to exact retained process')
                count=self.w.ULONG();length=self.w.ULONG()
                status=self.nt.NtQueryInformationThread(thread,35,ctypes.byref(count),ctypes.sizeof(count),ctypes.byref(length))
                a.require(status==0 and length.value in (0,ctypes.sizeof(count)),'Native ThreadSuspendCount query succeeded')
                rows.append(dict(tid=tid,suspend_count=int(count.value),query_status=int(status)))
            finally:self.close(thread)
        a.require(sorted(row.id for row in psutil.Process(pid).threads())==tids,'Stable complete paused thread set')
        return rows

    def terminate(self,handle):
        if not self.api.TerminateProcess(handle,EXIT_CODE):raise ctypes.WinError(ctypes.get_last_error())

    def suspend(self,handle):
        a.require(self.nt.NtSuspendProcess(handle)==0,'Exact retained-handle re-suspension succeeded')

    def wait(self,handle,seconds):
        value=self.api.WaitForSingleObject(handle,int(seconds*1000))
        a.require(value==0,'Actual exact-handle process exit before bounded timeout')


def sources():
    folder=Path(__file__).parent
    return [a.artifact(folder/name) for name in ('retirement_v2.py','test_retirement_v2.py','admission.py')]


def evidence():
    audit=a.read(a.PREP/'admission01/boundary_audit.json')
    proposal=a.read(a.PREP/'admission01/amendment_proposal.json')
    authorization=a.read(a.PREP/'four_new_move_authorization.json')
    a.admit(proposal,audit,authorization)
    pause=a.read(a.PAUSE/'pause.json');native=a.read(a.PAUSE/'native_verification.json')
    identities=[dict(pid=row['pid'],created=row['created']) for row in pause['processes']]
    a.require(len(identities)==93 and len({x['pid'] for x in identities})==93,'Exactly93 pause-bound process identities')
    a.require(all(row['outcome']=='suspended' for row in pause['processes']),'Every target was explicitly suspended')
    a.require({(x['pid'],x['created']) for x in identities}==
              {(x['pid'],x['created']) for x in native['processes']},'Pause and native verification exact scope')
    preserved=[row['result'] for row in audit['completed_inventory']]
    preserved += [row[key] for row in audit['cases'] for key in ('journal','input')]
    preserved += audit['prior_consumed_retry_tokens']
    preserved += [audit['freeze'],audit['claim'],audit['prior_original_freeze'],audit['prior_retry_authorization']]
    a.require(len(audit['completed_inventory'])==944,'All944 completed endings retained')
    return audit,identities,native,preserved


def preserved_check(items,audit):
    for item in items:a.verify(item)
    for row in audit['cases']:
        a.require(all(not (a.ROOT/name).exists() for name in row['absent_paths']),'No response/failure appeared while paused')
        for key in ('wire_tail','event_tail'):
            a.require(a.tail(a.ROOT/row[key]['path'])==row[key],'Pending wire/events tail unchanged')
    return dict(status='passed',artifacts=len(items),inventory_sha256=a.digest(items))


def validate_full_preservation(proof):
    a.require(proof['status']=='passed' and proof['original_output']==a.OUT.relative_to(a.ROOT).as_posix() and
              proof['original_freeze_sha256']==a.FREEZE_SHA and proof['no_original_writes'] is True and
              proof['models_run']==proof['games_run']==0,'Complete preservation binds this exact predecessor freeze')
    a.require((a.ROOT/proof['inventory']['path']).resolve()==a.PREP/'preservation/inventory.jsonl.gz',
              'Canonical complete predecessor preservation inventory')
    a.verify(proof['inventory'])


def exact_snapshot(api,handles,identities,native,*,allow_new_unsuspended=False):
    expected={row['pid']:row for row in identities}
    a.require(len(expected)==len(identities) and set(handles)==set(expected),'No extra or missing handle scope')
    original_threads={row['pid']:{x['tid'] for x in row['threads']} for row in native['processes']}
    rows=[]
    for pid in sorted(expected):
        handle=handles[pid];a.require(api.alive(handle),'Exact paused process still alive before retirement')
        actual=api.identity(handle);wanted=expected[pid]
        a.require(actual['pid']==pid and actual['created']==wanted['created'],'No PID reuse: exact saved birth')
        a.require(abs((actual['creation_filetime']-EPOCH)/1e7-wanted['created'])<=0.000002,
                  'Native GetProcessTimes birth corroborates saved identity')
        threads=api.threads(handle)
        ids={x['tid'] for x in threads}
        a.require(original_threads[pid]<=ids and len(threads)==len(ids) and
                  all(x['query_status']==0 and x['suspend_count']>=1 for x in threads if x['tid'] in original_threads[pid]),
                  'Every original paused thread remains present and suspended')
        a.require(all(x['query_status']==0 and x['suspend_count']>=0 for x in threads),'All current native thread queries succeeded')
        if not allow_new_unsuspended:
            a.require(all(x['suspend_count']>=1 for x in threads),'Every current thread is suspended after exact-handle re-suspension')
        rows.append(dict(**actual,threads=threads,new_threads=[x for x in threads if x['tid'] not in original_threads[pid]]))
    universe=api.snapshot()
    a.require(all(pid in expected for pid,parent in universe.items() if parent in expected),
              'No additional child process outside the authorized pause scope')
    a.require(all(universe.get(row['pid'])==row['parent_pid'] for row in rows),'Stable process parent snapshot')
    return rows


def ordered(rows):
    parents={row['pid']:row['parent_pid'] for row in rows};a.require(set(ROOT_PIDS)<=set(parents),'All three exact supervisors present')
    remaining=set(parents)-set(ROOT_PIDS);result=[]
    for pid in remaining:
        seen=set();current=pid
        while current not in ROOT_PIDS:
            a.require(current in parents and current not in seen,'Every target belongs to paused supervisor tree')
            seen.add(current);current=parents[current]
    while remaining:
        leaves=sorted(pid for pid in remaining if not any(parents[x]==pid for x in remaining))
        a.require(leaves,'Acyclic exact descendant retirement order')
        result.extend(leaves);remaining.difference_update(leaves)
    return result+list(ROOT_PIDS)


def operate(api,identities,native,*,execute=False,publish=lambda name,value:None,before=lambda:None,after=lambda:None):
    """Preflight all retained handles before any mutation; fake API tests only."""
    handles={};terminated=[];start=time.monotonic()
    def boundary():
        a.require(time.time()<a.TOTAL_DEADLINE and time.monotonic()-start<600,
                  'Retirement stays inside original total cutoff and separate ten-minute bound')
    try:
        boundary()
        a.require(len(identities)==len({x['pid'] for x in identities}),'Unique exact target scope')
        for row in identities:handles[row['pid']]=api.open(row['pid'])
        rows=exact_snapshot(api,handles,identities,native,allow_new_unsuspended=True);order=ordered(rows)
        before_proof=before()
        publish('preflight',dict(status='passed',rows=rows,order=order,preservation=before_proof,
            retained_handles=True,execute=execute,no_unsuspend=True))
        if not execute:return dict(status='read_only_preflight_passed',processes=len(rows),threads=sum(len(x['threads']) for x in rows),order=order,
            extra_threads=sum(len(x['new_threads']) for x in rows),resuspension_required_before_retirement=True,
            no_unsuspend=True,no_retry=True,no_clock_reset=True)
        # Recheck all held handles and every suspended thread after preservation.
        checked=exact_snapshot(api,handles,identities,native,allow_new_unsuspended=True)
        a.require(ordered(checked)==order,'Exact descendant order still valid')
        for pid in reversed(order):
            boundary()
            api.suspend(handles[pid])
            publish(f'resuspend_{pid}',dict(pid=pid,exact_retained_handle=True,no_unsuspend=True))
        suspended=exact_snapshot(api,handles,identities,native)
        a.require(ordered(suspended)==order,'Descendant order preserved after re-suspension')
        current_proof=before();a.require(before_proof==current_proof,'Saved boundary unchanged after exact re-suspension')
        earlier={x['pid']:x for x in rows}
        deltas=[dict(pid=x['pid'],cpu_seconds_before=earlier[x['pid']]['cpu_seconds'],cpu_seconds_after=x['cpu_seconds'],
            cpu_seconds_delta=x['cpu_seconds']-earlier[x['pid']]['cpu_seconds']) for x in suspended]
        a.require(all(x['cpu_seconds_delta']>=0 for x in deltas),'Finite nondecreasing native CPU accounting')
        publish('resuspended',dict(status='all_current_threads_suspended',rows=suspended,cpu_deltas=deltas,
            preservation=current_proof,no_unsuspend=True,extra_thread_origin='unknown; no inference made'))
        for pid in order:
            boundary()
            handle=handles[pid]
            if api.alive(handle):
                actual=api.identity(handle);expected=next(x for x in identities if x['pid']==pid)
                a.require(actual['pid']==pid and actual['created']==expected['created'],'Retained exact identity immediately before termination')
                api.terminate(handle);action='terminated_exact_handle'
            else:action='already_exited_after_retirement_started'
            api.wait(handle,5);a.require(not api.alive(handle),'Actual signaled handle, no assumed exit')
            row=dict(pid=pid,action=action,forced_retirement=True,clean_exit_claimed=False)
            terminated.append(row);publish(f'exit_{pid}',row)
        a.require(all(not api.alive(handle) for handle in handles.values()),'All retained exact identities exited')
        after_proof=after();boundary();a.require(before_proof==after_proof,'Every preserved artifact unchanged after retirement')
        return dict(status='forced_retirement_passed',processes=len(handles),terminated=terminated,
            elapsed_seconds=time.monotonic()-start,preservation_before=before_proof,preservation_after=after_proof,
            clean_exit_claimed=False,no_unsuspend=True,no_retry=True,no_clock_reset=True,
            resuspended_exact_handles=True,all_extant_threads_suspended_before_retirement=True,cpu_deltas=deltas,
            identities=identities,exact_owned_absence=True,original_total_utc_deadline=a.TOTAL_DEADLINE)
    except BaseException as error:
        publish('failure',dict(status='forced_retirement_incomplete' if execute else 'preflight_failed',
            error=repr(error),completed_exact_retirements=terminated,no_unsuspend=True,clean_exit_claimed=False))
        raise
    finally:
        for handle in handles.values():api.close(handle)


def run(*,execute=False,label,review=None,preservation=None):
    a.require(time.time()<a.TOTAL_DEADLINE,'Original total cutoff before retirement preparation')
    audit,identities,native,items=evidence();src=sources();bindings={}
    if execute:
        a.require(review is not None and preservation is not None,'Independent review and full preservation required before retirement')
        review_path=Path(review);preservation_path=Path(preservation)
        approval=a.read(review_path);proof=a.read(preservation_path)
        a.require(approval['status']=='approved' and approval['sources']==src,'Exact source-bound independent retirement review')
        validate_full_preservation(proof)
        bindings=dict(independent_review=a.artifact(review_path),full_preservation=a.artifact(preservation_path))
    folder=a.PREP/'retirement'/label
    a.require(not folder.exists(),'Never overwrite a previous retirement attempt')
    folder.mkdir(parents=True)
    def publish(name,value):a.save(folder/(name+'.json'),value)
    publish('request',dict(execute=execute,sources=src,authorization=a.artifact(a.PREP/'four_new_move_authorization.json'),
        boundary=a.artifact(a.PREP/'admission01/boundary_audit.json'),targets=identities,bindings=bindings,
        timestamp=datetime.now(timezone.utc).isoformat(),no_unsuspend=True))
    result=operate(Kernel(),identities,native,execute=execute,publish=publish,
        before=lambda:preserved_check(items,audit),after=lambda:preserved_check(items,audit))
    return a.save(folder/'result.json',dict(result,sources=src,bindings=bindings))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true')
    parser.add_argument('--label',required=True);parser.add_argument('--review');parser.add_argument('--preservation')
    args=parser.parse_args();print(a.canonical(run(**vars(args))))
