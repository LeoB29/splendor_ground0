"""Actual overlay Boundary counterexamples; no sleeps, models or live mutation."""
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace
import threading
import pytest
from tools.splendorust_live4096_progress_cooldown_20261123 import runtime as r


@pytest.fixture
def context(tmp_path,monkeypatch):
    state=SimpleNamespace(now=0.,latency=35.5333383,deadline=1000.,qual_deadline=1000.,alive=True,
        stopped=False,free=1000,rss=1,writes=[],resources=[],checks=[],publication_error=None,on_write=None)
    mapping={'qualification':True};claim={'clock_mapping':mapping,'identity':{'pid':99}}
    owner={'clock_mapping':mapping,'claim':{'path':'claim'},'request':{'mode':'acceptance'}}
    plan={'limits':{'disk_floor':100,'process_rss':100}}
    def require(ok,message):
        if not ok:raise ValueError(message)
    def validate_mapping(*args):state.checks.append('mapping')
    def qualification(*args):
        state.checks.append('qualification');require(state.now<state.qual_deadline,'qualification deadline expired')
    def check_deadlines(*args):
        state.checks.append('deadline');require(state.now<state.deadline,'original deadline expired')
    def alive(*args):state.checks.append('owner');return state.alive
    class StopPath:
        def with_name(self,name):assert name=='stop.json';return self
        def exists(self):state.checks.append('stop');return state.stopped
    def publish(path,value):
        assert path==tmp_path/'boundary/progress.json'
        assert value['mode']=='acceptance' and value['identity']=={'pid':7}
        state.writes.append(state.now)
        if state.on_write is not None:state.on_write()
        state.now+=state.latency
        if state.publication_error is not None:raise state.publication_error
    fake=SimpleNamespace(require=require,check_deadlines=check_deadlines,exact_alive=alive,
        resolve=lambda item:StopPath(),status=publish,now=lambda:'fixture',identity=lambda:{'pid':7})
    def disk(path):state.resources.append(('disk',state.now));return SimpleNamespace(free=state.free)
    def memory():state.resources.append(('rss',state.now));return SimpleNamespace(rss=state.rss)
    monkeypatch.setattr(r,'c',fake)
    monkeypatch.setattr(r,'time',SimpleNamespace(monotonic=lambda:state.now))
    monkeypatch.setattr(r,'shutil',SimpleNamespace(disk_usage=disk))
    monkeypatch.setattr(r,'psutil',SimpleNamespace(Process=lambda:SimpleNamespace(memory_info=memory)))
    monkeypatch.setattr(r,'validate_mapping',validate_mapping)
    monkeypatch.setattr(r,'check_qualification_deadline',qualification)
    boundary=r.Boundary(plan,claim,owner,tmp_path)
    return state,boundary,claim,owner


def test_slow_publication_does_not_repeat_per_input(context):
    state,b,_,_=context
    for _ in range(100):b();state.now+=.0005
    assert len(state.writes)==1 and state.now<36
    assert [t for kind,t in state.resources if kind=='disk']==pytest.approx([0,35.5338383])
    for name in ('mapping','qualification','deadline','owner','stop'):
        # Each boundary plus one immediate postpublication recheck.
        assert state.checks.count(name)==101


def test_resource_timer_remains_independent_and_before_checks(context):
    state,b,_,_=context;b()
    assert b.last==0 and b.progress.last_completed==pytest.approx(35.5333383)
    b()
    assert b.last==pytest.approx(35.5333383) and len(state.writes)==1
    state.now+=4.999;b();assert len(state.resources)==4
    state.now+=.00101;b()
    assert len(state.writes)==2 and len(state.resources)==6
    assert b.last==pytest.approx(40.5333483)


@pytest.mark.parametrize('field,expected',[('deadline','original deadline'),('qual_deadline','qualification deadline')])
def test_deadline_expiring_inside_write_rejects_before_return(context,field,expected):
    state,b,_,_=context;setattr(state,field,20);dispatched=[]
    with pytest.raises(ValueError,match=expected):b();dispatched.append(1)
    assert dispatched==[] and len(state.writes)==1 and not b._deep_lock.locked()


@pytest.mark.parametrize('mutation,expected',[
    ('owner','owner alive'),('stop','fail-stop'),('mapping','clock mapping')])
def test_owner_stop_or_mapping_change_inside_write_rejects_immediately(context,mutation,expected):
    state,b,claim,owner=context
    def change():
        if mutation=='owner':state.alive=False
        elif mutation=='stop':state.stopped=True
        else:owner['clock_mapping']={'qualification':False}
    state.on_write=change
    with pytest.raises(ValueError,match=expected):b()
    assert not b._deep_lock.locked()


@pytest.mark.parametrize('field,value,expected',[('free',0,'disk floor'),('rss',101,'individual RSS')])
def test_resource_failure_prevents_publication(context,field,value,expected):
    state,b,_,_=context;setattr(state,field,value)
    with pytest.raises(ValueError,match=expected):b()
    assert state.writes==[] and not b._deep_lock.locked()


@pytest.mark.parametrize('field,value,expected',[('free',0,'disk floor'),('rss',101,'individual RSS')])
def test_resource_sample_not_suppressed_by_publication_cooldown(context,field,value,expected):
    state,b,_,_=context;b();setattr(state,field,value)
    with pytest.raises(ValueError,match=expected):b()
    assert len(state.writes)==1 and not b._deep_lock.locked()


@pytest.mark.parametrize('error',[OSError('fsync failed'),TimeoutError('mutex failed'),ValueError('invalid status')])
def test_publication_errors_propagate_without_retry_or_success_timestamp(context,error):
    state,b,_,_=context;state.publication_error=error
    with pytest.raises(type(error),match=str(error)):b()
    assert len(state.writes)==1 and b.progress.last_completed==-float('inf') and not b._deep_lock.locked()


def test_concurrent_guard_does_not_block_or_publish_twice(context):
    state,b,_,_=context;entered=threading.Event();release=threading.Event();errors=[]
    def hold():entered.set();assert release.wait(2)
    state.on_write=hold
    def first():
        try:b()
        except BaseException as exc:errors.append(exc)
    t=threading.Thread(target=first);t.start();assert entered.wait(2)
    state.now=6
    b()  # It still checks deadlines/owner/stop, but original lock is nonblocking.
    assert t.is_alive() and len(state.writes)==1
    release.set();t.join(2)
    assert not t.is_alive() and errors==[] and len(state.writes)==1
    for name in ('mapping','qualification','deadline','owner','stop'):assert state.checks.count(name)==3
    assert not b._deep_lock.locked()


def test_existing_fast_checks_fail_even_when_publication_not_due(context):
    state,b,_,_=context;state.latency=0;b();state.stopped=True
    with pytest.raises(ValueError,match='fail-stop'):b()
    assert len(state.writes)==1


def test_scientific_roles_bootstrap_and_main_remain_byte_identical():
    original=Path(r.__file__).parents[1]/'splendorust_live4096_resume3_20261123/runtime.py'
    raw=original.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='0cb27ff4213cae9f8d0b97c266016c335950e4acd04bc44780fb7c23fb135a66'
    old=raw.decode().replace('\r\n','\n');new=Path(r.__file__).read_text(encoding='utf-8')
    new=new.replace('from tools.splendorust_live4096_resume3_20261123 import common as c','from . import common as c')
    new=new.replace('from tools.splendorust_live4096_resume3_20261123.continuity import validate_mapping,check_qualification_deadline\n','')
    new=new.replace('from .cooldown import CompletionCooldown\n','')
    def without_boundary(source):
        a=source.index('class Boundary:');b=source.index('\ndef bootstrap',a)
        return source[:a]+source[b:]
    assert without_boundary(new)==without_boundary(old)
    assert r.MODULES=={'tools.splendorust_live4096_resume3_20261123.'+n for n in ('live.worker','fixture','acceptance')}


def test_overlay_does_not_import_or_modify_original_runtime_globals():
    tree=ast.parse(Path(r.__file__).read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node,ast.ImportFrom):assert node.module!='tools.splendorust_live4096_resume3_20261123.runtime'
        if isinstance(node,ast.Import):assert all(a.name!='tools.splendorust_live4096_resume3_20261123.runtime' for a in node.names)
    source=Path(r.__file__).read_text(encoding='utf-8')
    assert 'c.status(self.folder/' in source
    assert 'setattr(' not in source and '__dict__' not in source
