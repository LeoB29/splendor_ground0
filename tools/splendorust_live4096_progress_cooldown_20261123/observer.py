"""Passive actual launcher-exit observer; main still requires explicit authorization."""
import argparse,subprocess,sys,time,traceback
from tools.splendorust_live4096_resume3_20261123 import common as c
from .owner import child_environment
from tools.splendorust_gpu_probe_20261105.control import require_absent
from tools.splendorust_collection4096_resume_20261118_v2.ownership import finish_exact_process

def run(authorization=None,qualification=False):
 import psutil
 path=c.QUAL_PLAN if qualification else c.PLAN
 root=c.PREP/'qualification' if qualification else c.OUT
 plan=c.read(path);folder=root/'observer';folder.mkdir(parents=True,exist_ok=False)
 if not qualification:
  c.require(authorization is not None,'Main requires later explicit launch')
  auth=c.read(authorization)
  from tools.splendorust_live4096_resume3_20261123.continuity import launch_authorized
  launch_authorized(plan,auth,path)
 c.save(folder/'request.json',dict(plan=c.artifact(path),qualification=qualification,
  authorization=None if authorization is None else c.artifact(authorization),identity=c.identity()))
 args=[sys.executable,'-B','-u','-m','tools.splendorust_live4096_progress_cooldown_20261123.launcher']
 args+=['--qualification'] if qualification else ['--authorization',str(authorization)]
 error=None;proc=None;ident=None;started=time.monotonic()
 try:
  with (folder/'stdout.log').open('xb') as out,(folder/'stderr.log').open('xb') as err:
   proc=subprocess.Popen(args,cwd=c.ROOT,env=child_environment(),stdin=subprocess.DEVNULL,stdout=out,stderr=err,
    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
   ident=dict(pid=proc.pid,created=psutil.Process(proc.pid).create_time())
   c.save(folder/'launcher_identity.json',dict(identity=ident,observer_identity=c.identity(),plan=c.artifact(path)))
   # Admission precedes the launcher's study clock. Allow the separately bounded
   # registry/source checks plus original execution allowance, never model time.
   from tools.splendorust_live4096_recovery_20261121.admission import ORIGIN
   remaining=ORIGIN+plan['limits']['total_seconds']-time.time()
   c.require(remaining>0,'Original overall cutoff remains')
   proc.wait(timeout=min(remaining,4*3600+300) if qualification else remaining)
   c.require(proc.returncode==0,'Actual launcher failure')
   exit_item=c.artifact(root/'observed_owner_exit.json');value=c.read(c.resolve(exit_item))
   c.require(value['status']=='passed' and value['actual_root_exit']==0 and not value['cleanup_errors'],
    'Actual root exit and complete cleanup')
   require_absent(ident)
 except BaseException:error=traceback.format_exc()
 finally:
  if proc is not None:finish_exact_process(proc,ident)
 result=dict(status='passed' if error is None else 'failed',error=error,launcher_identity=ident,
  observer_identity=c.identity(),actual_launcher_exit=None if proc is None else proc.returncode,
  exact_launcher_absent=ident is not None and not c.exact_alive(ident),actual_exit_observed=proc is not None,
  plan=c.artifact(path),elapsed_seconds=time.monotonic()-started,
  observed_owner_exit=c.artifact(root/'observed_owner_exit.json') if (root/'observed_owner_exit.json').exists() else None)
 c.save(root/'observed_launcher_exit.json',result)
 if error is None and not qualification:
  try:
   from tools.splendorust_live4096_resume3_20261123.report import write
   report=write()
   c.save(root/'report_receipt.json',dict(status='passed',report=report,models=0,games=0,time=c.now()))
  except BaseException:
   c.save(root/'report_failure.json',dict(status='failed_after_verified_owner_and_launcher_exit',
    error=traceback.format_exc(),models=0,games=0,time=c.now()))
   return 1
 return 0 if error is None else 1

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--qualification',action='store_true');parser.add_argument('--authorization')
 args=parser.parse_args();raise SystemExit(run(args.authorization,args.qualification))
