"""Bounded detached owner and reusable exact-owned-job launcher.

Import and preparation never launch the pilot. A later explicit authorization
receipt plus complete collection acceptance/exit are mandatory at launch.
"""
import argparse, os, re, shutil, subprocess, sys, threading, time, traceback
from pathlib import Path
import psutil
from tools.splendorust_live4096_resume3_20261123 import common as c
from tools.splendorust_collection4096_20261115.owner import child_environment, output_bytes, wait_for_absence
from tools.splendorust_gpu_probe_20261105.control import require_absent
from tools.splendorust_collection4096_resume_20261118_v2.ownership import observe_job, ownership_proofs, verify_observations, finish_exact_process, METHOD

def metric_arm(folder):
 return 'qualification' if c.normalized(folder).is_relative_to(c.PREP) else 'main'

def claim_from_release(release,plan_item):
 c.require(release['identity']==c.identity() and release['windows_job_assigned'] and release['plan']==plan_item,
  'Exact root ownership, release and plan')
 c.require(c.exact_alive(release['parent']),'Exact supervising launcher is alive')
 return dict(identity=c.identity(),monotonic_origin=release['monotonic_origin'],unix_origin=release['unix_origin'],plan=plan_item,clock_mapping=release['clock_mapping'])

class Jobs:
 def __init__(self,plan,plan_path,claim_path,stop_path=None):
  self.plan,self.plan_path,self.claim_path=plan,Path(plan_path),Path(claim_path)
  self.claim=c.read(claim_path);self.stop_path=Path(stop_path) if stop_path else self.claim_path.parent/'stop.json'
  self.stop=threading.Event();self.lock=threading.RLock();self.observed={};self.running={};self.native_jobs={};self.local_observed={}
  self.cpu={};self.peak=0;self.peak_process=0;self.last_disk=-float('inf');self.receipts=[]
  self.job_peaks={};self.job_cpu={}
  self.arm_peaks={}
 def abort(self,reason):
  self.stop.set()
  with self.lock:
   if not self.stop_path.exists():c.save(self.stop_path,dict(time=c.now(),reason=reason,retries=0))
 def guard(self,model=True):
  from tools.splendorust_live4096_resume3_20261123.continuity import validate_mapping,check_qualification_deadline
  validate_mapping(self.claim['clock_mapping'],self.claim,self.plan['limits'])
  check_qualification_deadline(self.claim['clock_mapping'])
  limit=self.plan['limits']['model_seconds' if model else 'total_seconds']
  c.check_deadlines(dict(monotonic_origin=self.claim['monotonic_origin'],unix_origin=self.claim['unix_origin'],
   monotonic_deadline=self.claim['monotonic_origin']+limit,unix_deadline=self.claim['unix_origin']+limit,limits=self.plan['limits'],
      original_allowed=self.plan['placement']['original_allowed']))
  c.require(not self.stop.is_set(),'Fail-stop; peer failure preserved')
  with self.lock:
   own_rss=psutil.Process().memory_info().rss
   self.peak_process=max(self.peak_process,own_rss)
   c.require(own_rss<=self.plan['limits']['process_rss'],'Actual root individual RSS')
   total=own_rss;arm_totals={}
   for label,ident in list(self.running.items()):
    job=self.native_jobs[label];local=self.local_observed[label]
    job_total=observe_job(job,local);self.observed.update(local)
    job_cpu=self.job_cpu.setdefault(label,{})
    for key,item in list(local.items()):
     try:
      process=psutil.Process(item['pid'])
      if process.create_time()!=item['created']:continue
      rss=process.memory_info().rss
      self.peak_process=max(self.peak_process,rss)
      c.require(rss<=self.plan['limits']['process_rss'],'Actual per-process RSS bound')
      cpu=process.cpu_times();self.cpu[key]=max(self.cpu.get(key,0),cpu.user+cpu.system)
      job_cpu[key]=max(job_cpu.get(key,0),cpu.user+cpu.system)
     except psutil.NoSuchProcess:pass
    total+=job_total;self.job_peaks[label]=max(self.job_peaks.get(label,0),job_total)
    arm=metric_arm(Path(label));arm_totals[arm]=arm_totals.get(arm,0)+job_total
   for arm,rss in arm_totals.items():self.arm_peaks[arm]=max(self.arm_peaks.get(arm,0),rss)
   self.peak=max(self.peak,total);c.require(total<=self.plan['limits']['aggregate_rss'],'Actual aggregate RSS bound')
   if time.monotonic()-self.last_disk>=10:
    self.last_disk=time.monotonic();c.require(shutil.disk_usage(self.plan_path.parent).free>=self.plan['limits']['disk_floor'],'Actual disk floor')
    roots={c.FIRST_OUT,c.ROOT/'outputs/splendorust_live4096_resume_20261121_01',c.ORIGINAL_OUT,self.plan_path.parent}
    c.require(sum(output_bytes(root) for root in roots)<=self.plan['limits']['evidence_bytes'],'Actual preserved-original plus recovery evidence bound')
 def launch_job(self,module,folder,request,model=True):
  from tools.local_player_qualification_128.clock import _WindowsJob
  from .runtime import MODULES
  c.require(module in MODULES,'Fixed worker entry point')
  folder=c.normalized(folder)
  c.require(folder.is_relative_to(c.normalized(c.OUT)) or folder.is_relative_to(c.normalized(c.PREP)),'Fresh new-pilot owned worker')
  folder.mkdir(parents=True,exist_ok=False);container=folder.parent
  c.require(not (container/'owner.json').exists(),'Single-use owner container')
  args=[sys.executable,'-B','-u','-m','tools.splendorust_live4096_progress_cooldown_20261123.runtime','--module',module,'--output',str(folder),
   '--plan',str(self.plan_path),'--plan-sha256',c.sha(self.plan_path)]
  begun,wall=time.monotonic(),time.time();proc=job=ident=None;error=None;cleanup=[];status='failed';local={};proofs=[];observed_command=None
  limit=self.plan['limits']['model_seconds' if model else 'total_seconds']
  try:
   self.guard(model)
   with (folder/'stdout.log').open('xb') as out,(folder/'stderr.log').open('xb') as err:
    # A child must inherit the original mask before its startup map validation.
    with self.lock:
     controller=psutil.Process();previous=controller.cpu_affinity()
     try:
      controller.cpu_affinity(self.plan['placement']['original_allowed'])
      proc=subprocess.Popen(args,cwd=c.ROOT,env=child_environment(),stdout=out,stderr=err,
       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
     finally:controller.cpu_affinity(previous)
     ident=dict(pid=proc.pid,created=psutil.Process(proc.pid).create_time());job=_WindowsJob(proc.pid)
     self.running[str(folder)]=ident;self.native_jobs[str(folder)]=job;self.local_observed[str(folder)]=local
     observe_job(job,local)
     observed_command=psutil.Process(proc.pid).cmdline()
     c.require(observed_command==args,'Actual selected progress-cooldown runtime command')
     c.atomic_save(container/'owner.json',dict(identity=ident,module=module,request=request,
      plan=c.artifact(self.plan_path),claim=c.artifact(self.claim_path),windows_job_assigned=True,
      runtime_entrypoint='tools.splendorust_live4096_progress_cooldown_20261123.runtime',command=observed_command,
      model_work=model,monotonic_origin=self.claim['monotonic_origin'],unix_origin=self.claim['unix_origin'],
      monotonic_deadline=self.claim['monotonic_origin']+limit,unix_deadline=self.claim['unix_origin']+limit,limits=self.plan['limits'],
      original_allowed=self.plan['placement']['original_allowed'],clock_mapping=self.claim['clock_mapping']))
    while proc.poll() is None:
     self.guard(model)
     # Original per-move clocks remain independently enforced in each route.
     time.sleep(.25)
    self.guard(model);c.require(proc.returncode==0,'Worker failed; no retry')
    result=c.read(folder/'result.json');c.require(result['status']=='passed' and result['identity']==ident,'Exact worker completion')
    wait_for_absence(list(local.values())+[ident])
    for item in list(local.values())+[ident]:require_absent(item)
    status='passed'
  except BaseException:
   error=traceback.format_exc();self.abort(error)
  finally:
   if job:
    with self.lock:
     proofs=ownership_proofs(job)
     self.running.pop(str(folder),None)
     self.native_jobs.pop(str(folder),None)
    try:job.close()
    except BaseException as exc:cleanup.append(repr(exc))
   if proc:
    try:finish_exact_process(proc,ident)
    except BaseException as exc:cleanup.append(repr(exc))
   wait_for_absence(list(local.values())+([ident] if ident else []))
   for item in list(local.values())+([ident] if ident else []):
    try:require_absent(item)
    except BaseException as exc:cleanup.append(repr(exc))
   with self.lock:self.running.pop(str(folder),None)
  if cleanup:status='failed';self.abort('Exact cleanup failure')
  receipt=c.save(container/'execution.json',dict(status=status,module=module,identity=ident,
   runtime_entrypoint='tools.splendorust_live4096_progress_cooldown_20261123.runtime',command=args,observed_command=observed_command,
   exit_code=None if proc is None else proc.returncode,observed_owned_identities=list(local.values()),
   cleanup_errors=cleanup,error=error,request=request,plan=c.artifact(self.plan_path),
   ownership_method=METHOD,job_membership_observations=proofs,monotonic_start=begun,monotonic_end=time.monotonic(),
   unix_start=wall,unix_end=time.time(),result=c.artifact(folder/'result.json') if (folder/'result.json').exists() else None,
   retries=0,model_work=model,peak_tree_rss_bytes=self.job_peaks.get(str(folder),0),
   cpu_seconds=sum(self.job_cpu.get(str(folder),{}).values())))
  verify_observations(c.read(c.resolve(receipt)))
  with self.lock:self.receipts.append(receipt)
  c.require(status=='passed','Failed owned worker: '+str(folder));return receipt

STUDY_PROCESS=re.compile(r'tools[\\/.]splendorust_')
# Exact package boundary: a later sibling such as ..._20261120_02 is NOT exempt.
OWN_PACKAGE=re.compile(re.escape(c.PACKAGE)+r'(?![0-9A-Za-z_])')

def other_study_processes():
 """Running code from any OTHER study package blocks launch (safe, repeatable refusal).

 The launching process, its ancestors (the shell that started it) and this exact
 package are exempt; a duplicate of this pilot is separately single-use.
 """
 me=psutil.Process();exempt={me.pid}|{p.pid for p in me.parents()}
 found=[]
 for process in psutil.process_iter(['pid','cmdline']):
  pid=process.info['pid'];line=' '.join(process.info['cmdline'] or [])
  if pid in exempt or OWN_PACKAGE.search(line.replace('\\','.').replace('/','.')):continue
  if STUDY_PROCESS.search(line):found.append(dict(pid=pid,cmdline=line[:240]))
 return found

def launch_admission(plan,authorization=None,*,qualification=False):
 from tools.splendorust_live4096_resume3_20261123.continuity import validate_contract,launch_authorized
 from tools.splendorust_live4096_resume3_20261123.topology import verify_startup
 path=c.QUAL_PLAN if qualification else c.PLAN
 validate_contract(plan)
 from .preparation import validate_overlay
 validate_overlay(plan)
 c.require(all(plan.get(k)==v for k,v in c.IDENTITY.items()),'Corrected rules identity')
 c.require(plan['phase']==('qualification' if qualification else 'main'),'Separate plan role')
 if not qualification:
  launch_authorized(plan,authorization,path)
  required=plan['admission']['required_free_bytes']
  c.require(shutil.disk_usage(c.OUT).free>=required,'Measured full-run disk admission')
 c.require(not other_study_processes(),'Another study package is running')
 c.verify(plan['inputs'])
 for item in plan.get('predecessor_exits',[]):
  c.verify([item]);value=c.read(c.resolve(item))
  c.require(value['status'] in ('passed','accepted_completed_verified'),'Accepted predecessor exit')
  for key in ('identity','root_identity','launcher_identity','observer_identity'):
   if isinstance(value.get(key),dict) and 'created' in value[key]:require_absent(value[key])
 verify_startup(plan['topology'],plan['placement'])
 c.require(not other_study_processes(),'Another study became active before admission')
 return dict(status='passed',qualification=qualification,plan=c.artifact(path))

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--qualification',action='store_true')
 parser.add_argument('--authorization');args=parser.parse_args()
 path=c.QUAL_PLAN if args.qualification else c.PLAN
 root=c.PREP/'qualification' if args.qualification else c.OUT
 plan=c.read(path);release=c.wait_json(root/'launch/root_release.json',timeout=20.)
 if not args.qualification:
  c.require(args.authorization is not None,'Explicit authorization required for main')
  auth=c.read(args.authorization)
  from tools.splendorust_live4096_resume3_20261123.continuity import launch_authorized
  launch_authorized(plan,auth,path)
 claim=claim_from_release(release,c.artifact(path));launcher=c.read(root/'launcher_claim.json')
 c.require(launcher['identity']==release['parent'] and launcher['plan']==c.artifact(path)
  and launcher['qualification']==args.qualification,'Original admitted launcher role')
 psutil.Process().cpu_affinity(plan['placement']['controller_cpus'])
 c.save(root/'claim.json',claim);jobs=Jobs(plan,path,root/'claim.json');error=None
 try:
  from tools.splendorust_live4096_resume3_20261123.execution import execute
  payload=execute(plan,jobs,root,qualification=args.qualification)
  c.save(root/'complete.json',dict(status='passed',payload=payload,identity=c.identity(),time=c.now()))
 except BaseException:
  error=traceback.format_exc();jobs.abort(error)
  c.save(root/'failure.json',dict(status='failed',error=error,identity=c.identity(),time=c.now()))
 finally:
  c.save(root/'owner_final.json',dict(error=error,observed_owned_identities=list(jobs.observed.values()),
   peak_aggregate_rss=jobs.peak,peak_process_rss=jobs.peak_process,cpu_seconds=sum(jobs.cpu.values()),
   jobs=jobs.receipts,identity=c.identity(),plan=c.artifact(path)))
 if error:raise SystemExit(1)

if __name__=='__main__':main()

