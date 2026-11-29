"""Excluded <=120s actual Job/handshake failure fixture; no model/native search."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
import psutil
from . import common as c,service
from tools.local_player_qualification_128.clock import _WindowsJob

INTENDED='Excluded intentional failure after actual native startup acknowledgement'


def child(conn,folder,release,sources):
    folder=Path(folder);native=None
    try:
        c.require(release.wait(20),'Bounded exact parent Job release')
        c.verify(sources)
        from tools.future_training_rules_20261021 import verify_runtime_sources
        c.save(folder/'runtime_sources.json',verify_runtime_sources())
        startup=json.loads(conn.recv_bytes())
        c.require(startup['identity']==service.identity() and startup['backend']=='excluded_startup_fixture',
            'Exact excluded actual fixture identity')
        native=subprocess.Popen([sys.executable,'-B','-c',
            "import sys; print('ready',flush=True); sys.stdin.buffer.read()"],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        c.require(native.stdout.readline().strip()==b'ready' and native.poll() is None,
            'Harmless fixture child remains active until parent acknowledgement')
        announced=service.announce_startup_native(conn,startup,native.pid)
        c.save(folder/'acknowledged.json',dict(announcement=announced,after_exact_parent_retention=True))
        raise RuntimeError(INTENDED)
    except BaseException:
        c.save(folder/'failure.json',dict(error=traceback.format_exc(),identity=service.identity(),models=0,new_games=0))
        raise
    finally:
        if native is not None:
            native.stdin.close();code=native.wait(timeout=10)
            c.save(folder/'native_exit.json',dict(pid=native.pid,actual_exit_code=code))
            native.stdout.close();native.stderr.close()
        conn.close()


def run(folder):
    folder=c.safe_path(folder,output=True);folder.mkdir(parents=True,exist_ok=False)
    psutil.Process().cpu_affinity([2]);started=time.monotonic();deadline=started+120
    from tools.splendorust_search512_20261101.preparation import python_dependencies
    sources=[c.artifact(p) for p in python_dependencies([Path(__file__),Path(service.__file__)])]
    for item in sources:
        source=c.safe_path(item['path']);target=folder/'source'/item['path']
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    c.save(folder/'source_before.json',sources)
    c.save(folder/'fixture_plan.json',dict(schema='cycle2_native_startup_failure_fixture_v1',sources=sources,
        cpu=[2],seconds=120,models=0,new_games=0,scientific_dispatches=0,intended_error=INTENDED))
    ctx=mp.get_context('spawn');conn,other=ctx.Pipe();release=ctx.Event()
    child_folder=folder/'child';child_folder.mkdir()
    process=ctx.Process(target=child,args=(other,str(child_folder),release,sources))
    job=custody=None;proof=None
    try:
        process.start();other.close();job=_WindowsJob(process.pid);custody=service.JobCustody(job)
        own=service.identity(process.pid)
        startup=service.startup_request(own,'excluded_startup_fixture',dict(fixture=True),
            dict(model_deadline_utc=time.time()+120,total_deadline_utc=time.time()+120))
        release.set();conn.send_bytes(c.canonical(startup).encode())
        while not conn.poll(.05):
            custody.observe();c.require(time.monotonic()<deadline and process.is_alive(),'Bounded actual child announcement')
        announcement=json.loads(conn.recv_bytes())
        acknowledgement=service.retain_startup_native(announcement,startup,custody,folder)
        conn.send_bytes(c.canonical(acknowledgement).encode())
        while process.is_alive():
            custody.observe();c.require(time.monotonic()<deadline,'Bounded actual intended failure exit');process.join(.02)
        process.join();c.require(process.exitcode==1,'Actual intended fixture worker exit1')
        failure=c.read(child_folder/'failure.json')
        c.require(failure['error'].endswith('RuntimeError: '+INTENDED+'\n'),'Exact primary fixture failure preserved')
        c.require(c.read(child_folder/'native_exit.json')['actual_exit_code']==0,'Harmless child actual exit0')
        def abort():
            nonlocal proof
            custody.terminate();proof=custody.empty_proof(forced=True,timeout=5)
        subject=SimpleNamespace(folder=child_folder,abort=abort,startup=startup)
        preserved=service.preserve_startup_failure(subject,failure['error'])
        saved=c.read_artifact(preserved)
        c.require(saved['cleanup_error'] is None and proof['all_job_members_accounted'] and proof['all_identities_absent'],
            'Primary failure plus complete actual accounted retirement, no masked cleanup error')
        c.require(all(service.absent(x) for x in proof['identities']),'Every exact fixture process is absent')
        c.verify(sources)
        c.save(folder/'source_after.json',[c.artifact(c.ROOT/item['path']) for item in sources])
        result=dict(status='passed_expected_startup_failure',worker_exit_code=process.exitcode,
            primary_error=INTENDED,primary_failure=c.artifact(child_folder/'failure.json'),preserved=preserved,
            custody=proof,sources=sources,source_unchanged=True,seconds=time.monotonic()-started,
            models=0,new_games=0,scientific_dispatches=0)
        return c.save(folder/'result.json',result)
    except BaseException:
        c.save(folder/'fixture_failure.json',dict(error=traceback.format_exc(),seconds=time.monotonic()-started))
        raise
    finally:
        if custody is not None:
            try:
                if custody.api.members(custody.job.handle):custody.terminate()
            finally:custody.close()
        if job is not None:job.close()
        if process.pid is not None:
            if process.is_alive():process.terminate()
            process.join(10)
        conn.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--folder',required=True)
    args=parser.parse_args();print(json.dumps(run(Path(args.folder).absolute())),flush=True)
