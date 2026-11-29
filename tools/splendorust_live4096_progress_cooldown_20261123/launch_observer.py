"""Launch the reviewed observer outside transient tool jobs; no model code here."""
import argparse,ctypes,subprocess,sys
from ctypes import wintypes
import psutil
from tools.splendorust_live4096_resume3_20261123 import common as c
from tools.splendorust_live4096_progress_cooldown_20261123.owner import launch_admission,child_environment
from tools.splendorust_collection4096_resume_20261118_v2.ownership import finish_exact_process
parser=argparse.ArgumentParser();parser.add_argument('--qualification',action='store_true');args=parser.parse_args()
qual=args.qualification;plan_path=c.QUAL_PLAN if qual else c.PLAN
root=c.PREP/'qualification_detached_launch' if qual else c.OUT/'detached_main_launch'
plan=c.read(plan_path);authorization=None if qual else c.OUT/'main_launch_authorization.json'
admission=launch_admission(plan,None if qual else c.read(authorization),qualification=qual)
root.mkdir(parents=True,exist_ok=False)
argv=[sys.executable,'-B','-u','-m','tools.splendorust_live4096_progress_cooldown_20261123.observer']
argv+=['--qualification'] if qual else ['--authorization',str(authorization)]
flags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_BREAKAWAY_FROM_JOB|0x00000004 # CREATE_SUSPENDED
proc=None;ident=None;resumed=False
try:
 with (root/'stdout.log').open('xb') as out,(root/'stderr.log').open('xb') as err:
  proc=subprocess.Popen(argv,cwd=c.ROOT,env=child_environment(),stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=flags)
  handle=wintypes.HANDLE(int(proc._handle));kernel=ctypes.WinDLL('kernel32',use_last_error=True)
  gettimes=kernel.GetProcessTimes;gettimes.argtypes=[wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)];gettimes.restype=wintypes.BOOL
  times=[wintypes.FILETIME() for _ in range(4)]
  c.require(gettimes(handle,*[ctypes.byref(x) for x in times]),'Retained native observer creation identity')
  birth=((int(times[0].dwHighDateTime)<<32)|int(times[0].dwLowDateTime))-116444736000000000
  ident=dict(pid=proc.pid,created=psutil.Process(proc.pid).create_time())
  c.require(abs(birth/1e7-ident['created'])<=.000002,'Native and OS observer birth match before any execution')
  inside=wintypes.BOOL();fn=ctypes.windll.kernel32.IsProcessInJob
  fn.argtypes=[wintypes.HANDLE,wintypes.HANDLE,ctypes.POINTER(wintypes.BOOL)];fn.restype=wintypes.BOOL
  c.require(fn(wintypes.HANDLE(int(proc._handle)),None,ctypes.byref(inside)) and not inside.value,'Actual retained observer handle outside transient tool Job')
  c.require(proc.poll() is None and c.exact_alive(ident),'Exact launched observer is alive')
  c.require(not psutil.Process(proc.pid).children(recursive=True),'Suspended observer has launched no child')
  prepared=c.save(root/'prepared_suspended.json',dict(status='prepared_suspended',identity=ident,argv=argv,creationflags=flags,plan=c.artifact(plan_path),admission=admission,
   retained_handle_checked=True,outside_transient_windows_job=True,time=c.now(),orchestrator=c.artifact(__file__),model_calls_by_launch_helper=0))
  resume=ctypes.WinDLL('ntdll').NtResumeProcess;resume.argtypes=[wintypes.HANDLE];resume.restype=ctypes.c_long
  c.require(resume(handle)==0,'Explicit retained-handle observer start')
  resumed=True
  receipt=c.save(root/'launch_receipt.json',dict(status='launched',identity=ident,prepared=prepared,plan=c.artifact(plan_path),
   outside_transient_windows_job=True,retained_handle_checked=True,time=c.now()))
 print(c.canonical(receipt))
except BaseException:
 if proc is not None and not resumed:
  # The main thread has never run; terminate the retained handle even if PID lookup failed.
  terminate=ctypes.windll.kernel32.TerminateProcess;terminate.argtypes=[wintypes.HANDLE,wintypes.UINT];terminate.restype=wintypes.BOOL
  c.require(terminate(wintypes.HANDLE(int(proc._handle)),125),'Cleanup suspended exact observer handle')
  proc.wait(timeout=5)
 # After a successful native resume, preserve the running observer for explicit inspection.
 # A publication failure must never leave an unobserved child by killing only its parent.
 raise
