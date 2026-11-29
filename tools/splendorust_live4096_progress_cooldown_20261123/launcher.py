"""Later explicit detached launch with actual root process-handle exit receipt."""
import argparse, subprocess, sys, time, traceback
import psutil
from tools.splendorust_live4096_resume3_20261123 import common as c
from .owner import launch_admission,child_environment
from tools.splendorust_collection4096_20261115.owner import wait_for_absence
from tools.splendorust_gpu_probe_20261105.control import require_absent
from tools.splendorust_collection4096_resume_20261118_v2.ownership import observe_job,ownership_proofs,verify_observations,finish_exact_process,METHOD

def launch(authorization=None,*,qualification=False):
 from tools.local_player_qualification_128.clock import _WindowsJob
 path=c.QUAL_PLAN if qualification else c.PLAN
 root=c.PREP/'qualification' if qualification else c.OUT
 plan=c.read(path);launch_admission(plan,None if authorization is None else c.read(authorization),qualification=qualification)
 c.require(not (root/'launcher_claim.json').exists(),'Single-use explicit launch')
 folder=root/'launch';folder.mkdir(parents=True,exist_ok=False)
 from tools.splendorust_live4096_resume3_20261123.continuity import clock_mapping,check_qualification_deadline
 mapping=clock_mapping(plan,qualification=qualification)
 started,wall=mapping['mapped_monotonic_origin'],mapping['original_utc_origin'];me=c.identity()
 c.save(root/'launcher_claim.json',dict(identity=me,plan=c.artifact(path),authorization=None if authorization is None else c.artifact(authorization),qualification=qualification,
  monotonic_origin=started,unix_origin=wall,clock_mapping=mapping))
 proc=job=ident=None;error=None;cleanup=[];observed={};proofs=[]
 try:
  args=[sys.executable,'-B','-u','-m','tools.splendorust_live4096_progress_cooldown_20261123.owner']
  args+=['--qualification'] if qualification else ['--authorization',str(authorization)]
  with (folder/'stdout.log').open('xb') as out,(folder/'stderr.log').open('xb') as err:
   proc=subprocess.Popen(args,cwd=c.ROOT,env=child_environment(),stdin=subprocess.DEVNULL,stdout=out,stderr=err,
    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
   ident=dict(pid=proc.pid,created=psutil.Process(proc.pid).create_time());job=_WindowsJob(proc.pid)
   observe_job(job,observed)
   c.save(folder/'root_release.json',dict(identity=ident,parent=me,windows_job_assigned=True,
    monotonic_origin=started,unix_origin=wall,plan=c.artifact(path),clock_mapping=mapping))
   while proc.poll() is None:
    check_qualification_deadline(mapping)
    c.check_deadlines(dict(monotonic_origin=started,unix_origin=wall,monotonic_deadline=started+plan['limits']['total_seconds'],unix_deadline=wall+plan['limits']['total_seconds']))
    observe_job(job,observed)
    time.sleep(.5)
   c.require(proc.returncode==0,'Actual pilot owner failure preserved')
   completion=c.read(root/'complete.json');result=completion['payload']
   c.require(completion['status']=='passed' and result['status']=='verified_pending_actual_root_exit','Completed result requires independent acceptance')
   c.verify([result['independent_acceptance']]);accept=c.read(c.resolve(result['independent_acceptance']))
   c.require(accept['status']=='passed' and accept['exit_code']==0 and not accept['cleanup_errors'],'Actual independent acceptance exit')
 except BaseException:error=traceback.format_exc()
 finally:
  if job:
   proofs=ownership_proofs(job)
   try:job.close()
   except BaseException as exc:cleanup.append(repr(exc))
  if proc:
   try:finish_exact_process(proc,ident)
   except BaseException as exc:cleanup.append(repr(exc))
  wait_for_absence(list(observed.values()))
  for item in list(observed.values())+([ident] if ident else []):
   try:require_absent(item)
   except BaseException as exc:cleanup.append(repr(exc))
 status='passed' if error is None and not cleanup else 'failed'
 receipt=c.save(root/'observed_owner_exit.json',dict(status=status,error=error,cleanup_errors=cleanup,identity=ident,
  actual_root_exit=None if proc is None else proc.returncode,observed_owned_identities=list(observed.values()),
  ownership_method=METHOD,job_membership_observations=proofs,plan=c.artifact(path),
  completion=c.artifact(root/'complete.json') if (root/'complete.json').exists() else None,
  launcher_identity=me,launcher_exit_still_requires_observation=True,time=c.now()))
 verify_observations(c.read(c.resolve(receipt)))
 return 0 if status=='passed' else 1

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--authorization');parser.add_argument('--qualification',action='store_true');args=parser.parse_args()
 raise SystemExit(launch(args.authorization,qualification=args.qualification))
