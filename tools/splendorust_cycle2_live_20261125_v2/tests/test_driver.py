"""Saved orchestration sequencing without models, games, process launches or waits."""
from copy import deepcopy
from pathlib import Path
import pytest
from tools.splendorust_cycle2_live_20261125_v2 import driver


def fake_driver(monkeypatch,stop=1):
    obj=object.__new__(driver.Driver);obj.qualification_only=False
    obj.state=dict(executions=[],qualification=None,qualification_audit=None,operational=None,blocks=[],looks=[],active=None,commits=[])
    obj.stage={'implementation_plan':{'name':'implementation'}};obj.plan={'schedule':{'name':'fixed'}}
    calls=[]
    def phase(label,mode,inputs,**kw):
        calls.append((mode,deepcopy(inputs)));receipt={'name':label}
        value={'sequential':{'stop':len(obj.state['blocks'])==stop}} if mode=='look' else {'status':'passed'}
        return value,receipt,{'result':label}
    obj.phase=phase;obj.pause_requested=lambda:False;obj.snapshot=lambda status,**extra:dict(status=status,**extra)
    obj.run_cell=lambda cell:(calls.append(('cell',deepcopy(cell))) or {'cell':cell['cell_id']})
    monkeypatch.setattr(driver.schedule,'operational',lambda _:['fixed operational'])
    monkeypatch.setattr(driver.schedule,'block',lambda _,index:[f'fixed block {index}'])
    return obj,calls


@pytest.mark.parametrize('stop',[1,2,9])
def test_exact_qualification_operational_and_prescheduled_looks_then_stop(monkeypatch,stop):
    obj,calls=fake_driver(monkeypatch,stop)
    result=obj.run()
    assert result['status']=='passed'
    assert [x[0] for x in calls]==['qualification','qualification_audit','cell']+['cell','look']*stop+['acceptance']
    cells=[x[1] for x in calls if x[0]=='cell']
    assert cells[0]['stage']=='operational' and [x['block'] for x in cells[1:]]==list(range(stop))
    assert len(obj.state['blocks'])==len(obj.state['looks'])==stop
    assert calls[-1][1]['block_executions']==obj.state['blocks']


def test_reference_clone_only_performs_actual_qualification_and_saved_audit(monkeypatch):
    obj,calls=fake_driver(monkeypatch);obj.qualification_only=True
    with pytest.raises(ValueError):obj.run()
    assert calls==[]
    assert obj.qualify()['status']=='passed'
    assert [x[0] for x in calls]==['qualification','qualification_audit']
    obj.qualify();assert len(calls)==2


def test_pause_never_launches_next_cell(monkeypatch):
    obj,calls=fake_driver(monkeypatch);obj.pause_requested=lambda:True
    assert obj.run()['status']=='paused'
    assert [x[0] for x in calls]==['qualification','qualification_audit']


def test_failed_phase_is_never_retried(monkeypatch):
    obj,calls=fake_driver(monkeypatch)
    def failed(*args,**kwargs):calls.append(('failed',args));raise ValueError('preserved failure')
    obj.phase=failed
    with pytest.raises(ValueError,match='preserved'):obj.run()
    assert len(calls)==1


def test_nested_retirement_union_only_current_run_validated_exits(monkeypatch):
    obj,_=fake_driver(monkeypatch);old={'name':'old'};new={'name':'new'};obj.prior_executions=[old]
    obj.state['executions']=[old,new];obj.plan_item={};obj.stage_item={};obj.release_item={};obj.release={}
    obj.snapshot=driver.Driver.snapshot.__get__(obj)
    receipts={'old':{'expected_retirement_identities':[dict(pid=1,created=2.)]},'new':{'expected_retirement_identities':[dict(pid=3,created=4.)]}}
    checked=[];monkeypatch.setattr(driver.c,'read_bound',lambda item:receipts[item['name']])
    monkeypatch.setattr(driver.execution,'validate_exit',lambda receipt:checked.append(receipt))
    result=obj.snapshot('passed')
    assert result['current_run_executions']==[new] and result['expected_nested_retirements']==[dict(pid=3,created=4.)]
    assert checked==list(receipts.values())


def test_current_authority_guard_precedes_cached_tail_reuse(monkeypatch):
    obj,_=fake_driver(monkeypatch);obj.folder=Path('synthetic');obj.plan_item={};obj.stage_item={};obj.check=lambda:None
    calls=[];snapshot={'path':'immutable snapshot'}
    monkeypatch.setattr(driver.closure,'cell',lambda *a:dict(artifacts=[],path_sets=[],absences=[],authority_snapshot=snapshot))
    monkeypatch.setattr(driver.cache,'make_spec',lambda *a:{'spec':1})
    monkeypatch.setattr(driver.c,'save',lambda *a:{'saved':1})
    obj.phase=lambda *a,**k:({'status':'passed'},{'exit':1},{'result':1})
    monkeypatch.setattr(driver.cache,'commit',lambda *a,**k:(calls.append('commit') or {'reference':1}))
    monkeypatch.setattr(driver.audit,'reuse_guard',lambda root,item:calls.append(('current',root,item)))
    monkeypatch.setattr(driver.cache,'reuse',lambda *a,**k:(calls.append('reuse') or {}))
    obj.saved_phase('tail','audit','exact root',{})
    assert calls==['commit',('current','exact root',snapshot),'reuse']
