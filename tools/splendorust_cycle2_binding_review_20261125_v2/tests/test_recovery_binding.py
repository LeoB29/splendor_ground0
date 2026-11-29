from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace
import hashlib
import sys

import pytest
from tools.splendorust_cycle2_binding_review_20261125_v2 import checker as q
from tools.splendorust_cycle2_live_20261125_v2 import execution


def item(name):
    return dict(path=str(name),bytes=1,sha256=hashlib.sha256(str(name).encode()).hexdigest())


@pytest.fixture
def recovered(monkeypatch,tmp_path):
    origins={key:item(key+'.json') for key in q.ORIGIN_KEYS}
    origins['original_driver_request']=item(tmp_path/'old03/driver_request.json')
    template=dict(clone_recovery_root='new04',clone_driver_root='old03',
        clone_recovery_stage=item('recovery_stage'),clone_qualification_stage=item('old_stage'),
        clone_implementation=item('corrected_implementation'),clone_recovery_original_inputs=origins)
    inputs=dict(clone_qualification_exit=item(tmp_path/'new04/observed_exit.json'),global_plan=item('science'))
    release={'same_original':'clocks','unix_deadline':1000,'monotonic_deadline':1000}
    request=dict(component='live',mode='qualification_recovery',model=False,
        stage=template['clone_recovery_stage'],plan=inputs['global_plan'],release=deepcopy(release),
        inputs=dict(deepcopy(origins),plan_item=template['clone_implementation']))
    original_request=dict(stage=template['clone_qualification_stage'],release=deepcopy(release))
    original_stage=dict(implementation_plan=item('original_implementation'))
    actual=dict(request=item('recovery_request'),result=item('recovery_outer'),
        unix_start=20,unix_end=25,monotonic_start=120,monotonic_end=125)
    original_clock=dict(unix_start=10,monotonic_start=110,seconds=30)
    outer=dict(payload=dict(result=item('recovered_proof')))
    value=dict(schema='cycle2_recovered_live_qualification_v1',status='passed_recovered_saved_qualification',
        qualification_only=True,original_attempt_status='failed_preserved',original_inputs=deepcopy(origins),
        original_plan=original_stage['implementation_plan'],corrected_implementation=template['clone_implementation'],
        original_release=deepcopy(release),requests=31,complete_decisions=183,graph_fixtures=33,
        model_calls=0,new_games=0,retries=0,checked_input_items=[item('complete_origin')])
    documents={inputs['clone_qualification_exit']['path']:actual,actual['request']['path']:request,
        origins['original_driver_request']['path']:original_request,template['clone_qualification_stage']['path']:original_stage,
        origins['original_phase_clock']['path']:original_clock}
    monkeypatch.setattr(q,'_path_root',lambda x:tmp_path/x)
    monkeypatch.setattr(q.root,'artifact',item)
    monkeypatch.setattr(q.c,'read_bound',lambda x,*a:documents[x['path']])
    calls=[]
    monkeypatch.setattr(execution,'validate_exit',lambda x:calls.append(('actual_exit',x)) or outer)
    module=ModuleType('tools.splendorust_cycle2_live_20261125_v2.recovery')
    def validate(ref,expected_original_inputs=None,*,actual_exit):
        assert ref==outer['payload']['result'] and expected_original_inputs==origins
        assert actual_exit==inputs['clone_qualification_exit']
        calls.append(('saved_recovery',ref));return value
    module.validate_result=validate
    monkeypatch.setitem(sys.modules,module.__name__,module)
    import tools.splendorust_cycle2_live_20261125_v2 as live
    monkeypatch.setattr(live,'recovery',module,raising=False)
    return SimpleNamespace(inputs=inputs,template=template,request=request,original=original_request,
        stage=original_stage,origins=origins,actual=actual,outer=outer,value=value,calls=calls,release=release,
        original_clock=original_clock)


def test_recovery_requires_both_actual_new_exit_and_full_saved_validator(recovered):
    f=recovered
    assert q.authenticate_clone(f.inputs,f.template,{})==f.release
    assert [x[0] for x in f.calls]==['actual_exit','saved_recovery']
    assert f.value['original_attempt_status']=='failed_preserved'


@pytest.mark.parametrize('change',['wrong_stage','wrong_mode','model_enabled','changed_input','extra_input',
    'wrong_study','wrong_corrected_implementation','relabel_original','retry','model_call','new_game',
    'boolean_counter','different_original_stage','different_original_plan','renewed_release',
    'original_clock_changed','missing_request','missing_decision','missing_graph','missing_closure','unqualified_result'])
def test_recovery_cannot_hide_original_failure_or_replace_evidence(recovered,change):
    f=recovered
    if change=='wrong_stage':f.request['stage']=item('other')
    elif change=='wrong_mode':f.request['mode']='qualification'
    elif change=='model_enabled':f.request['model']=True
    elif change=='changed_input':f.request['inputs']['original_phase_exit']=item('other')
    elif change=='extra_input':f.request['inputs']['ignore_failure']=True
    elif change=='wrong_study':f.request['plan']=item('other')
    elif change=='wrong_corrected_implementation':f.value['corrected_implementation']=item('other')
    elif change=='relabel_original':f.value['original_attempt_status']='passed'
    elif change=='retry':f.value['retries']=1
    elif change=='model_call':f.value['model_calls']=1
    elif change=='new_game':f.value['new_games']=1
    elif change=='boolean_counter':f.value['retries']=False
    elif change=='different_original_stage':f.original['stage']=item('other')
    elif change=='different_original_plan':f.value['original_plan']=item('other')
    elif change=='renewed_release':f.value['original_release']={'reset':True}
    elif change=='original_clock_changed':f.original['release']={'reset':True}
    elif change=='missing_request':f.value['requests']=30
    elif change=='missing_decision':f.value['complete_decisions']=182
    elif change=='missing_graph':f.value['graph_fixtures']=32
    elif change=='missing_closure':f.value['checked_input_items']=[]
    elif change=='unqualified_result':f.value['status']='passed'
    with pytest.raises(ValueError):q.authenticate_clone(f.inputs,f.template,{})


def test_failed_new_actual_exit_never_reaches_semantic_recovery(recovered,monkeypatch):
    def refuse(_):raise ValueError('Actual exit nonzero')
    monkeypatch.setattr(execution,'validate_exit',refuse)
    with pytest.raises(ValueError,match='Actual exit nonzero'):
        q.authenticate_clone(recovered.inputs,recovered.template,{})
    assert recovered.calls==[]


@pytest.mark.parametrize('domain',['unix','monotonic'])
def test_recovery_exit_must_precede_original_deadline_even_when_global_is_later(recovered,domain):
    f=recovered
    f.actual[domain+'_end']=f.original_clock[domain+'_start']+f.original_clock['seconds']
    with pytest.raises(ValueError,match='original qualification allowance'):
        q.authenticate_clone(f.inputs,f.template,{})
    assert [row[0] for row in f.calls]==['actual_exit']


def test_historical_reuse_does_not_check_present_wall_clock(recovered,monkeypatch):
    import time
    monkeypatch.setattr(time,'time',lambda:99999999999)
    monkeypatch.setattr(time,'monotonic',lambda:99999999999)
    assert q.authenticate_clone(recovered.inputs,recovered.template,{})==recovered.release
