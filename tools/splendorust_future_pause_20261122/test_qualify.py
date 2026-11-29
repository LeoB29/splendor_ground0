"""Owner cancellation and watchdog counterexamples; no processes or models."""
from types import SimpleNamespace
import sys
import time
import pytest
from . import qualify as q


class HardExit(BaseException):
    def __init__(self,code):self.code=code


def test_cleanup_signals_every_owner_before_join_and_uses_one_30second_bound(monkeypatch,tmp_path):
    events=[];clock=iter([100.,101.,109.])
    monkeypatch.setattr(q,'time',SimpleNamespace(monotonic=lambda:next(clock)))
    class Cancel:
        def __init__(self,name):self.name=name
        def set(self):events.append(('cancel',self.name))
    class Owner:
        def __init__(self,name):self.name=name
        def join(self,timeout):
            assert events[:2]==[('cancel','a'),('cancel','b')]
            events.append(('join',self.name,timeout))
        def is_alive(self):return False
    monkeypatch.setattr(q,'ACTIVE_EXECUTIONS',[(Owner(x),Cancel(x)) for x in ('a','b')])
    q.cleanup_executions(tmp_path)
    assert events==[('cancel','a'),('cancel','b'),('join','a',29.),('join','b',21.)]


def test_cleanup_cannot_claim_success_with_live_execution_owner(monkeypatch,tmp_path):
    calls=[]
    owner=SimpleNamespace(join=lambda seconds:calls.append(('join',seconds)),is_alive=lambda:True)
    cancel=SimpleNamespace(set=lambda:calls.append(('cancel',)))
    monkeypatch.setattr(q,'ACTIVE_EXECUTIONS',[(owner,cancel)])
    monkeypatch.setattr(q,'save',lambda path,value:calls.append(('saved',path.name,value)))
    def hardexit(code):calls.append(('exit',code));raise HardExit(code)
    monkeypatch.setattr(q.os,'_exit',hardexit)
    with pytest.raises(HardExit) as result:q.cleanup_executions(tmp_path)
    assert result.value.code==125
    assert calls[-2][0:2]==('saved','cleanup_failure.json')
    assert calls[-2][2]['no_retry'] is True and calls[-1]==('exit',125)


def fake_main(monkeypatch,tmp_path,*,edge_error=False,cleanup_error=False):
    events=[];targets=[]
    class Event:
        def wait(self,seconds):events.append(('wait',seconds));return False
        def set(self):events.append(('watchdog_disarmed',))
    class Thread:
        def __init__(self,*,target,daemon):targets.append(target);assert daemon is True
        def start(self):events.append(('watchdog_armed',))
    monkeypatch.setattr(q,'threading',SimpleNamespace(Event=Event,Thread=Thread))
    monkeypatch.setattr(sys,'argv',['qualification','--output','fixture','--mode','fixture'])
    monkeypatch.setattr(q.r,'location',lambda value:tmp_path/'qualification')
    monkeypatch.setattr(q,'artifact',lambda value:{'path':str(value)})
    monkeypatch.setattr(q,'verify',lambda value:None)
    def saved(path,value):events.append(('saved',path.name));return {'path':str(path)}
    monkeypatch.setattr(q,'save',saved)
    def edge(*args):
        events.append(('edge',))
        if edge_error:raise ValueError('Injected fixture failure')
        return {'status':'passed'}
    monkeypatch.setattr(q,'edge_cases',edge)
    monkeypatch.setattr(q,'pair',lambda *args:{'status':'passed'})
    def cleanup(*args):
        events.append(('cleanup',))
        if cleanup_error:raise HardExit(125)
    monkeypatch.setattr(q,'cleanup_executions',cleanup)
    def exit_now(code):events.append(('exit',code));raise HardExit(code)
    monkeypatch.setattr(q.os,'_exit',exit_now)
    return events,targets


def test_failed_qualification_keeps_watchdog_armed_until_owner_cleanup(monkeypatch,tmp_path):
    events,_=fake_main(monkeypatch,tmp_path,edge_error=True)
    with pytest.raises(ValueError,match='Injected fixture'):q.main()
    assert events[-3:]==[('saved','failure.json'),('cleanup',),('watchdog_disarmed',)]
    assert events.index(('watchdog_armed',))<events.index(('edge',))
    assert ('saved','result.json') not in events


def test_cleanup_failure_never_disarms_watchdog(monkeypatch,tmp_path):
    events,_=fake_main(monkeypatch,tmp_path,edge_error=True,cleanup_error=True)
    with pytest.raises(HardExit) as result:q.main()
    assert result.value.code==125 and ('watchdog_disarmed',) not in events
    assert events[-2:]==[('saved','failure.json'),('cleanup',)]


def test_original_qualification_watchdog_persists_failure_before_hard_exit(monkeypatch,tmp_path):
    events,targets=fake_main(monkeypatch,tmp_path)
    q.main()
    # Invoke the captured watchdog under a simulated expired wait; no real sleep/exit.
    with pytest.raises(HardExit) as result:targets[0]()
    assert result.value.code==124
    assert events[-3:]==[('wait',1500),('saved','watchdog_failure.json'),('exit',124)]


def test_cancelled_owner_never_starts_lane_or_model(monkeypatch,tmp_path):
    events=[];plan=dict(scope=dict(model_deadline_utc=time.time()+60,total_deadline_utc=time.time()+90),
        science=dict(initials=[{}]))
    coord=SimpleNamespace(meta_snapshot=lambda:dict(epoch=0,phase='RUNNING'))
    monkeypatch.setattr(q.r,'load_run',lambda root:(tmp_path,plan,coord))
    monkeypatch.setattr(q.r,'artifact',lambda path:{'path':str(path)})
    monkeypatch.setattr(q.r,'save',lambda path,value:events.append((path.name,value)))
    def forbidden(*args,**kwargs):pytest.fail('Cancelled qualification started a process')
    monkeypatch.setattr(q.r.mp,'get_context',lambda value:SimpleNamespace(Event=forbidden,Process=forbidden))
    with pytest.raises(RuntimeError,match='cancelled before spawn'):
        q.r.run_epoch(tmp_path,cancel_event=SimpleNamespace(is_set=lambda:True))
    failure=[row for name,row in events if name=='failure.json']
    assert len(failure)==1 and failure[0]['no_retry'] is True
