"""Detached live authority regression tests; no model or process launch."""
import ast
from copy import deepcopy
import inspect
from pathlib import Path
from types import SimpleNamespace
import pytest
from tools.splendorust_cycle2_live_20261125_v2 import launcher as l


def ident(pid):return dict(pid=pid,created=float(pid))
def item(path):return dict(path=path,bytes=1,sha256=('a'*64))


@pytest.fixture
def nested(monkeypatch,tmp_path):
    monkeypatch.setattr(l.c,'ROOT',tmp_path)
    monkeypatch.setattr(l.c,'resolve',lambda descriptor:tmp_path/descriptor['path'])
    root='outputs/live/attempt';plan=item('plan.json');stage=item('stage.json');release_item=item('release.json');release={'fixed':'clocks'}
    original=dict(root=root,plan=plan,stage=stage,release=release,release_item=release_item,
        stage_clock=item('clock.json'),operation='live',resume_from=None,fixture_mode=None)
    receipts=[];values={};requests=[]
    for name,mode,retired in [('q','qualification',[]),('p','play',[ident(30)])]:
        folder=root+'/work/phases/'+name;descriptor=item(folder+'/observed_exit.json');request=item(folder+'/request.json')
        receipts.append(descriptor)
        values[descriptor['path']]=dict(request=request,supervisor_identity=ident(10),expected_retirement_identities=retired)
        values[request['path']]=dict(parent=ident(10),plan=plan,stage=stage,component='live',mode=mode)
        requests.append(values[request['path']])
    payload=dict(status='passed',state=dict(executions=receipts),plan_item=plan,stage_item=stage,
        release_item=release_item,original_deadlines=release,current_run_executions=receipts.copy(),expected_nested_retirements=[ident(30)])
    result=dict(status='passed',identity=ident(10),payload=payload)
    monkeypatch.setattr(l.execution,'read_bound',lambda descriptor:values[descriptor['path']])
    checked=[];monkeypatch.setattr(l.execution,'validate_exit',lambda receipt:checked.append(receipt))
    return SimpleNamespace(original=original,result=result,payload=payload,values=values,receipts=receipts,requests=requests,checked=checked)


def test_union_is_rederived_from_current_validated_play_only(nested):
    assert l.current_run_retirements(nested.original,nested.result)==[ident(30)]
    assert len(nested.checked)==2


@pytest.mark.parametrize('mutation',('wrong_parent','wrong_supervisor','foreign_path','wrong_stage','wrong_plan',
    'omitted_current','duplicate_receipt','forged_union','qualification_retirement','root_retirement','wrong_release','foreign_component'))
def test_current_run_mutations_reject(nested,mutation):
    n=nested
    if mutation=='wrong_parent':n.requests[1]['parent']=ident(8)
    elif mutation=='wrong_supervisor':n.values[n.receipts[1]['path']]['supervisor_identity']=ident(8)
    elif mutation=='foreign_path':n.receipts[1]['path']='outputs/old/phases/p/observed_exit.json'
    elif mutation=='wrong_stage':n.requests[1]['stage']=item('other_stage.json')
    elif mutation=='wrong_plan':n.requests[1]['plan']=item('other_plan.json')
    elif mutation=='omitted_current':n.payload['current_run_executions']=n.receipts[:1]
    elif mutation=='duplicate_receipt':n.receipts.append(n.receipts[-1])
    elif mutation=='forged_union':n.payload['expected_nested_retirements']=[ident(31)]
    elif mutation=='qualification_retirement':n.requests[1]['mode']='qualification'
    elif mutation=='root_retirement':n.values[n.receipts[1]['path']]['expected_retirement_identities']=[ident(10)]
    elif mutation=='wrong_release':n.payload['original_deadlines']={'different':'clock'}
    elif mutation=='foreign_component':n.requests[1]['component']='collection'
    with pytest.raises(ValueError):l.current_run_retirements(n.original,n.result)


def test_old_resumed_retirements_never_enter_current_outer_job(nested,monkeypatch):
    n=nested;old=item('outputs/live/previous/work/phases/p/observed_exit.json')
    prior=deepcopy(n.original);prior['root']='outputs/live/previous'
    n.original['resume_from']=item('outputs/live/previous/observed_driver_exit.json')
    inherited=dict(payload=dict(state=dict(executions=[old]),expected_nested_retirements=[ident(99)]))
    monkeypatch.setattr(l,'validate_driver_exit',lambda *_a,**_k:(prior,inherited))
    n.payload['state']['executions']=[old,*n.receipts]
    assert l.current_run_retirements(n.original,n.result)==[ident(30)]
    assert len(n.checked)==2
    n.payload['expected_nested_retirements'].append(ident(99))
    with pytest.raises(ValueError,match='retirement list'):l.current_run_retirements(n.original,n.result)


@pytest.mark.parametrize('operation',('live_qualification','detached_fixture'))
def test_non_scientific_operation_can_never_accept_play(nested,operation):
    nested.original['operation']=operation;nested.original['fixture_mode']='fixture_success'
    with pytest.raises(ValueError):l.current_run_retirements(nested.original,nested.result)


@pytest.fixture
def request_fixture(monkeypatch,tmp_path):
    plan=item('plan.json');stage_item=item('stage.json');clock_item=item('clock.json');release_item=item('release.json')
    descriptor=item('outputs/live/attempt/driver_request.json');release={'boot_identity':item('boot.json')}
    value=dict(schema='cycle2_driver_request_v1',plan=plan,stage=stage_item,root='outputs/live/attempt',operation='live',
        seconds=604800,controller_cpus=[2],release=release,release_item=release_item,stage_clock=clock_item,resume_from=None,fixture_mode=None)
    stage=dict(purpose='scientific',stage_seconds=604800,controller_cpus=[2],driver_operations=['live'],allowed_modes=[])
    clock=dict(plan=plan,stage=stage_item,operation='live',seconds=604800,boot_identity=release['boot_identity'],unix_start=100.,monotonic_start=200.)
    values={descriptor['path']:value,clock_item['path']:clock,release_item['path']:release}
    monkeypatch.setattr(l.c,'ROOT',tmp_path);monkeypatch.setattr(l.c,'PLAN',tmp_path/'plan.json')
    monkeypatch.setattr(l.c,'artifact',lambda _:plan)
    monkeypatch.setattr(l.c,'read',lambda _:dict(limits=dict(phase_seconds=dict(live=604800,qualification=43200))))
    monkeypatch.setattr(l.execution,'read_bound',lambda descriptor:values[descriptor['path']])
    monkeypatch.setattr(l.execution,'validate_stage',lambda *_:stage)
    monkeypatch.setattr(l.execution,'check_release',lambda *_:None)
    monkeypatch.setattr(l.live,'safe_path',lambda path,**_:Path(path))
    return SimpleNamespace(descriptor=descriptor,value=value,stage=stage,clock=clock,values=values,plan=plan,release=release)


def test_exact168h_clock_and_unchanged_resume(request_fixture):
    f=request_fixture
    assert l.request(f.descriptor)==f.value
    previous=deepcopy(f.value);f.values['previous_request.json']=previous
    f.value['resume_from']=item('previous_exit.json');f.values['previous_exit.json']={'request':item('previous_request.json')}
    assert l.request(f.descriptor)==f.value
    previous['stage_clock']=item('renewed_clock.json')
    with pytest.raises(ValueError,match='phase deadline'):l.request(f.descriptor)


@pytest.mark.parametrize('mutation',('seconds','clock_seconds','clock_stage','clock_boot','release','purpose','operation'))
def test_original_clock_and_scope_mutations_reject(request_fixture,mutation):
    f=request_fixture
    if mutation=='seconds':f.value['seconds']=604799
    elif mutation=='clock_seconds':f.clock['seconds']=604799
    elif mutation=='clock_stage':f.clock['stage']=item('another.json')
    elif mutation=='clock_boot':f.clock['boot_identity']=item('new_boot.json')
    elif mutation=='release':f.values['release.json']={'different':'release'}
    elif mutation=='purpose':f.stage['purpose']='qualification'
    elif mutation=='operation':f.value['operation']='collection'
    with pytest.raises(ValueError):l.request(f.descriptor)


def test_qualification_contract_cannot_admit_play(request_fixture):
    f=request_fixture
    f.value.update(operation='live_qualification',seconds=43200)
    f.clock.update(operation='live_qualification',seconds=43200)
    f.stage.update(purpose='qualification',stage_seconds=43200,driver_operations=['live_qualification'],
        allowed_modes=[dict(component='live',mode='qualification'),dict(component='live',mode='qualification_audit')])
    assert l.request(f.descriptor)==f.value
    f.stage['allowed_modes'].append(dict(component='live',mode='play'))
    with pytest.raises(ValueError,match='game-capable'):l.request(f.descriptor)


def test_detached_fixture_is_bounded_and_model_free(request_fixture):
    f=request_fixture
    f.value.update(operation='detached_fixture',seconds=120,fixture_mode='fixture_success')
    f.clock.update(operation='detached_fixture',seconds=120)
    f.stage.update(purpose='qualification',stage_seconds=120,driver_operations=['detached_fixture'],
        allowed_modes=[dict(component='fixture',mode='fixture_success')])
    assert l.request(f.descriptor)==f.value
    f.stage['allowed_modes'].append(dict(component='live',mode='qualification'))
    with pytest.raises(ValueError,match='model component'):l.request(f.descriptor)


def test_resume_preparation_publishes_no_new_clock_or_release(monkeypatch,tmp_path):
    previous=dict(operation='live',stage=item('stage.json'),release={'old':'release'},seconds=604800,
        stage_clock=item('original_clock.json'),release_item=item('original_release.json'))
    monkeypatch.setattr(l,'validate_driver_exit',lambda *_a,**_k:(previous,{}))
    monkeypatch.setattr(l.execution,'validate_stage',lambda *_:dict(controller_cpus=[2]))
    monkeypatch.setattr(l.c,'ROOT',tmp_path);monkeypatch.setattr(l.c,'PLAN',tmp_path/'plan.json')
    monkeypatch.setattr(l.c,'artifact',lambda _:item('plan.json'))
    monkeypatch.setattr(l.live,'safe_path',lambda path,**_:path)
    published=[]
    def publish(path,value):published.append((path,value));return item(path.relative_to(tmp_path).as_posix())
    monkeypatch.setattr(l.c,'publish',publish);monkeypatch.setattr(l,'request',lambda _:None)
    l.prepare_driver(tmp_path/'new',previous['stage'],'live',previous['release'],resume_from=item('paused_exit.json'))
    assert len(published)==1 and published[0][0].name=='driver_request.json'
    assert published[0][1]['stage_clock']==previous['stage_clock'] and published[0][1]['release_item']==previous['release_item']


def test_original_detach_and_release_mechanisms_unchanged():
    from tools.splendorust_cycle2_20261125 import launch_v3 as original
    for name in ('launch','release_wait'):
        actual=ast.dump(ast.parse(inspect.getsource(getattr(l,name))))
        expected=ast.dump(ast.parse(inspect.getsource(getattr(original,name))))
        assert actual==expected
    assert l.OPERATIONS==('live','live_qualification','detached_fixture')
