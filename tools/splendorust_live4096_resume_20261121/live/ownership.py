"""Kernel-proved nine-native ownership; cleanup never walks parent PID trees."""
from copy import deepcopy
from pathlib import Path
import math,os,psutil
from . import common as c
from tools.splendorust_collection4096_resume_20261118_v2 import ownership as kernel
from tools.local_player_qualification_128.clock import PersistentWorker

NATIVE_ROLES={f'{model}:{role}' for model in ('parent','larger_r0','larger_r1') for role in ('reference','search','control')}
FIELDS={'pid','created','parent_pid','role','executable','executable_sha256','executable_bytes','affinity'}

class OwnedPersistentWorker(PersistentWorker):
    """Keep the original receipt clock and replace only unsafe descendant cleanup."""
    def close(self):
        if self._closed:return
        self._closed=True;observed={};proofs=[]
        try:
            if self._job is not None:
                try:
                    kernel.observe_job(self._job,observed)
                    proofs=kernel.ownership_proofs(self._job)
                finally:self._job.close()
            if self.process is not None:
                identity=getattr(self,'identity',None)
                if identity is None and self._ps is not None:
                    identity=dict(pid=self._ps.pid,created=self._ps.create_time())
                kernel.finish_exact_process(self.process,identity)
        finally:
            self.closed_job_observations=list(observed.values());self.closed_job_proofs=proofs
            for thread in self._threads:thread.join(timeout=.25)
            if self.process is not None:
                for pipe in (self.process.stdin,self.process.stdout,self.process.stderr):
                    if pipe is not None:
                        try:pipe.close()
                        except (OSError,ValueError):pass
            with self._log_lock:
                for handle in self._logs.values():handle.close()

def validate_snapshot(service_identity,native_pids,rows,expected_binaries,console_artifact,*,affinity):
    c.require(set(native_pids)==set(expected_binaries)==NATIVE_ROLES,'Exactly nine frozen native roles')
    c.require(len(set(native_pids.values()))==9 and service_identity['pid'] not in native_pids.values(),'Distinct native identities')
    roles={pid:name for name,pid in native_pids.items()};found={};pids=set();console_parents=set()
    c.require(9<=len(rows)<=19,'Nine native children and at most ten console helpers')
    for row in rows:
        c.require(set(row)==FIELDS and row['pid'] not in pids and row['pid']!=service_identity['pid'],'Exact distinct owned identity fields')
        pids.add(row['pid']);c.require(type(row['created']) in (float,int) and math.isfinite(row['created']),'Finite recorded birth')
        c.require(type(row['affinity']) is list and row['affinity']==sorted(set(row['affinity'])) and row['affinity'],'Finite recorded affinity')
        if row['pid'] in roles:
            role=roles[row['pid']];item=expected_binaries[role];found[role]=row
            c.require(row['role']==role and row['parent_pid']==service_identity['pid'] and row['affinity']==affinity,'Exact native role, parent and CPU')
        else:
            parent='service' if row['parent_pid']==service_identity['pid'] else roles.get(row['parent_pid'])
            c.require(parent is not None and row['role']=='console:'+parent and row['parent_pid'] not in console_parents,'Only one owned console per exact service/native')
            console_parents.add(row['parent_pid']);item=console_artifact
        c.require(Path(row['executable']).resolve()==c.resolve(item) and row['executable_sha256']==item['sha256'] and row['executable_bytes']==item['bytes'],'Frozen exact executable')
    c.require(set(found)==NATIVE_ROLES,'All nine exact native processes observed')
    return found

def inspect_service_tree(service_identity,native_pids,expected_binaries,console_artifact,*,affinity,job):
    observed={};kernel.observe_job(job,observed)
    c.require((service_identity['pid'],service_identity['created']) in observed,'Service belongs to retained exact Job')
    roles={pid:name for name,pid in native_pids.items()};rows=[]
    for ident in observed.values():
        if ident==service_identity:continue
        child=psutil.Process(ident['pid']);c.require(child.create_time()==ident['created'],'Birth retained while recording executable')
        parent=child.ppid();role=roles.get(child.pid)
        if role is None:
            parent_role='service' if parent==service_identity['pid'] else roles.get(parent)
            c.require(parent_role is not None,'No undeclared owned process');role='console:'+parent_role
        item=c.artifact(child.exe())
        rows.append(dict(**ident,parent_pid=parent,role=role,executable=str(Path(child.exe()).resolve()),
            executable_sha256=item['sha256'],executable_bytes=item['bytes'],affinity=child.cpu_affinity()))
        c.require(psutil.Process(ident['pid']).create_time()==ident['created'],'No PID rebirth during observation')
    rows.sort(key=lambda r:(r['role'],r['pid']))
    validate_snapshot(service_identity,native_pids,rows,expected_binaries,console_artifact,affinity=affinity)
    return rows

def make_book(service_identity,native_pids,startup,end,expected_binaries,console_artifact,*,affinity):
    first=validate_snapshot(service_identity,native_pids,startup,expected_binaries,console_artifact,affinity=affinity)
    last=validate_snapshot(service_identity,native_pids,end,expected_binaries,console_artifact,affinity=affinity)
    c.require(first==last,'All nine exact native identities persist')
    identities={(r['pid'],r['created']):dict(pid=r['pid'],created=r['created']) for r in startup+end}
    return dict(schema='live4096_job_native_ownership_v1',service=deepcopy(service_identity),native_pids=deepcopy(native_pids),
        startup=deepcopy(startup),end=deepcopy(end),affinity=affinity,all_owned_identities=[identities[k] for k in sorted(identities)],
        native_identities={name:{k:first[name][k] for k in ('pid','created')} for name in sorted(first)},
        expected_binaries=deepcopy(expected_binaries),console_artifact=deepcopy(console_artifact))

def validate_book(book,expected_binaries,console_artifact,*,affinity):
    expected=make_book(book['service'],book['native_pids'],book['startup'],book['end'],expected_binaries,console_artifact,affinity=affinity)
    c.require(book==expected,'Complete exact nine-native ownership book')
    return dict(status='passed',native_processes=9,observed_owned_descendants=len(book['all_owned_identities']))
