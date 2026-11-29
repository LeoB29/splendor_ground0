"""One-shot user-requested native suspension; never resume or change clocks."""
from pathlib import Path
from datetime import datetime
import hashlib,json,time,psutil
from tools.splendorust_live4096_pause_resume_20261122.retirement_v2 import Kernel,EPOCH

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/splendorust_live4096_resume2_20261122_01'
EXPECTED='5bca0e8a48c26ab6cd0389bcfe6e0b207a0260bc7b3c532c2a7c6e69830ac785'
def save(path,value):
    with path.open('x',encoding='utf8') as f:
        json.dump(value,f,indent=2);f.flush()
def main():
    assert hashlib.sha256((OUT/'freeze.json').read_bytes()).hexdigest()==EXPECTED
    anchors=[json.loads((OUT/n).read_text())['identity'] for n in
        ('detached_main_launch/launch_receipt.json','launcher_claim.json','claim.json')]
    for row in anchors:assert psutil.Process(row['pid']).create_time()==row['created']
    folder=ROOT/'outputs'/('splendorust_live4096_user_pause_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    folder.mkdir(exist_ok=False)
    api=Kernel();handles={};identities={};suspended=set();rows=[]
    def retain(p):
        if p.pid in handles:return
        expected=p.create_time();h=api.open(p.pid);a=api.identity(h)
        assert a['created']==expected and abs((a['creation_filetime']-EPOCH)/1e7-expected)<.000002
        handles[p.pid]=h;identities[p.pid]=a
    try:
        root=psutil.Process(anchors[0]['pid'])
        for p in [root,*root.children(recursive=True)]:retain(p)
        assert all(x['pid'] in handles for x in anchors)
        save(folder/'before.json',dict(time=time.time(),freeze_sha256=EXPECTED,anchors=anchors,processes=list(identities.values())))
        order=[x['pid'] for x in anchors]+[pid for pid in handles if pid not in {x['pid'] for x in anchors}]
        for pid in order:
            assert api.alive(handles[pid]);api.suspend(handles[pid]);suspended.add(pid)
        for attempt in range(4):
            for pid in list(handles):
                for p in psutil.Process(pid).children():
                    if p.pid not in handles:retain(p);api.suspend(handles[p.pid]);suspended.add(p.pid)
            rows=[]
            for pid,h in list(handles.items()):
                assert api.alive(h);a=api.identity(h);assert a['created']==identities[pid]['created']
                threads=api.threads(h)
                if any(t['suspend_count']<1 for t in threads):api.suspend(h);threads=api.threads(h)
                assert all(t['suspend_count']>=1 for t in threads)
                rows.append(dict(**a,threads=threads))
            universe=api.snapshot()
            if all(pid in handles for pid,parent in universe.items() if parent in handles):break
        else:raise RuntimeError('Unstable descendant inventory')
        before={x['pid']:x['cpu_seconds'] for x in rows};time.sleep(1)
        assert all(api.identity(h)['cpu_seconds']==before[pid] for pid,h in handles.items())
        save(folder/'pause.json',dict(status='paused_verified',time=datetime.now().astimezone().isoformat(),processes=rows,
            exact_processes=len(rows),all_native_threads_suspended=True,cpu_stable=True,original_deadlines_unchanged=True,
            no_move_clock_reset=True,no_termination=True,no_resumption=True,freeze_sha256=EXPECTED))
        print(json.dumps(dict(status='paused_verified',folder=str(folder),processes=len(rows),threads=sum(len(x['threads']) for x in rows))))
    except BaseException as exc:
        save(folder/'failure.json',dict(error=repr(exc),time=time.time(),suspended=sorted(suspended),processes=list(identities.values())))
        raise
    finally:
        for h in handles.values():api.close(h)
if __name__=='__main__':main()
