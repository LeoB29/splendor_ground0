"""Saved-only finite succession and independent delegation regressions."""
import ast
from copy import deepcopy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from tools.splendorust_cycle2_20261125 import succession_v3 as s, succession_launch_v3 as launch


def item(path): return dict(path=path, bytes=1, sha256='a'*64)


@pytest.fixture
def probe(tmp_path, monkeypatch):
    monkeypatch.setattr(s.c, 'ROOT', tmp_path)
    root=tmp_path/'driver';root.mkdir()
    descriptor=item('driver/driver_request.json')
    original=dict(root='driver',operation='training')
    values={descriptor['path']:original}
    monkeypatch.setattr(s.execution,'read_bound',lambda x:values[x['path']])
    monkeypatch.setattr(s.c,'read',lambda p:json.loads(Path(p).read_text()))
    monkeypatch.setattr(s.c,'artifact',lambda p:item(Path(p).relative_to(tmp_path).as_posix()))
    alive=[];monkeypatch.setattr(s.execution,'exact_alive',lambda x:x in alive)
    called=[]
    def validate(actual,*,paused=False):
        called.append((actual,paused));return original,json.loads((root/'driver_result.json').read_text())
    monkeypatch.setattr(s,'driver_module',lambda kind:SimpleNamespace(validate_driver_exit=validate,
        command=lambda *args:['exact','observer','command']))
    def save(name,value): (root/name).write_text(json.dumps(value))
    def completed(status='passed'):
        save('driver_result.json',dict(request=descriptor,status=status))
        save('observed_driver_exit.json',dict(request=descriptor,status='passed',observer_identity={'pid':4}))
        save('observer_result.json',dict(status='passed'))
    return SimpleNamespace(root=root,item=descriptor,original=original,values=values,alive=alive,called=called,save=save,completed=completed)


def test_no_result_does_not_run_expensive_validation(probe):
    assert s.completed_driver(probe.item,'training') is None
    assert probe.called==[]


@pytest.mark.parametrize('status',('passed','paused'))
def test_exact_closed_driver_uses_existing_full_validator(probe,status):
    probe.completed(status)
    found=s.completed_driver(probe.item,'training')
    assert found['execution']==item('driver/observed_driver_exit.json')
    assert probe.called==[(found['execution'],status=='paused')]


def test_final_receipts_wait_for_exact_observer_absence(probe):
    probe.completed();probe.alive.append({'pid':4})
    assert s.completed_driver(probe.item,'training') is None
    assert probe.called==[]


@pytest.mark.parametrize('bad',('absent','wrong_request','wrong_role','wrong_command'))
def test_release_without_launch_receipt_cannot_hide_disappeared_owner(probe,bad):
    release=dict(request=probe.item,role='observer',outside_transient_job=True,retained_handle_verified=True,
        command=['exact','observer','command'],identity={'pid':9})
    if bad=='wrong_request':release['request']=item('foreign')
    elif bad=='wrong_role':release['role']='driver'
    elif bad=='wrong_command':release['command']=['different']
    probe.save('launch_release.json',release)
    with pytest.raises(ValueError):s.completed_driver(probe.item,'training')
    assert probe.called==[]


def test_released_alive_observer_waits_without_relaunch(probe):
    release=dict(request=probe.item,role='observer',outside_transient_job=True,retained_handle_verified=True,
        command=['exact','observer','command'],identity={'pid':9})
    probe.save('launch_release.json',release);probe.alive.append(release['identity'])
    assert s.completed_driver(probe.item,'training') is None
    assert probe.called==[]


@pytest.mark.parametrize('bad',('result_failed','foreign_result','exit_failed','foreign_exit','missing_final_observer',
    'owner_disappeared','launch_failure','foreign_path'))
def test_incomplete_or_foreign_failures_never_advance(probe,bad):
    p=probe;p.completed()
    if bad=='result_failed':p.save('driver_result.json',dict(request=p.item,status='failed'))
    elif bad=='foreign_result':p.save('driver_result.json',dict(request=item('other'),status='passed'))
    elif bad=='exit_failed':p.save('observed_driver_exit.json',dict(request=p.item,status='failed'))
    elif bad=='foreign_exit':p.save('observed_driver_exit.json',dict(request=item('other'),status='passed'))
    elif bad=='missing_final_observer':(p.root/'observer_result.json').unlink()
    elif bad=='owner_disappeared':
        (p.root/'observed_driver_exit.json').unlink()
        p.save('launch_receipt.json',dict(request=p.item,status='launched',identity={'pid':5}))
    elif bad=='launch_failure':p.save('launch_failure.json',dict(status='failed'))
    elif bad=='foreign_path':p.original['root']='different'
    with pytest.raises(ValueError):s.completed_driver(p.item,'training')
    assert p.called==[]


@pytest.fixture
def progression(monkeypatch,tmp_path):
    n=s.Coordinator.__new__(s.Coordinator)
    n.root=tmp_path;n.release={'original':'clock'};n.delegations=[]
    n.config=dict(collection_request=item('collection/request'),clone_recovery_exit=item('clone/recovery_exit'),
        training_stage=item('training_stage'),folders=dict(training_driver='training',live_driver='live'))
    n.request={'operation':'succession'};events=[]
    def closed(kind,status='passed'):
        return dict(execution=item(kind+'/exit'),result=dict(status=status,payload=dict(qualification_only=kind=='clone',
            acceptance_execution=item('accepted_exit'),scientific_result={'accepted':True})))
    states={name:closed(name) for name in ('collection','training','clone','live')}
    def wait(descriptor,kind):events.append('wait_'+kind);return states[kind]
    def delegate(kind,descriptor):events.append('launch_'+kind);return states[kind]
    n.wait_driver=wait;n.delegate=delegate
    n.accepted_collection=lambda x:events.append('collection_acceptance') or {'collection_acceptance':item('accepted')}
    n.qualified_trainer=lambda:events.append('actual_training_qualification') or item('qexit')
    n.committed_training=lambda x:events.append('both_committed') or item('commitment')
    n.qualified_clone=lambda:events.append('saved_clone_recovery') or dict(execution=item('clone/recovery_exit'))
    n.prepare_live=lambda *a:events.append('independent_concrete_review') or item('real_stage')
    from tools.splendorust_cycle2_20261125 import training_preparation_v3 as prep
    monkeypatch.setattr(prep,'driver_request',lambda *a:events.append('prepare_training') or item('training/request'))
    from tools.splendorust_cycle2_live_20261125_v2 import launcher,execution
    monkeypatch.setattr(launcher,'prepare_driver',lambda *a:events.append('prepare_live_driver') or item('live/request'))
    values={'accepted_exit':{'request':item('accepted_request')},
        'accepted_request':dict(component='live',mode='acceptance',stage=item('real_stage')),'inner':{'accepted':True}}
    monkeypatch.setattr(execution,'read_bound',lambda x:values[x['path']])
    monkeypatch.setattr(execution,'validate_exit',lambda x:{'payload':{'result':item('inner')}})
    return SimpleNamespace(coordinator=n,events=events,states=states,values=values)


def test_only_complete_fixed_order_reaches_live(progression):
    p=progression;result=p.coordinator.execute()
    assert p.events==['wait_collection','collection_acceptance','actual_training_qualification','prepare_training',
        'launch_training','both_committed','saved_clone_recovery','independent_concrete_review','prepare_live_driver','launch_live']
    assert result['status']=='passed' and result['retries']==0
    assert result['automatic_promotion'] is False and result['next_cycle_launched'] is False


@pytest.mark.parametrize('phase',('collection','training','live'))
def test_clean_pause_requires_explicit_resume_and_never_launches_next(progression,phase):
    p=progression;p.states[phase]['result']['status']='paused'
    result=p.coordinator.execute()
    assert result['status']=='paused' and result['explicit_resume_required'] is True
    assert result['automatic_resume'] is False and result['phase']==phase
    if phase=='collection':assert 'prepare_training' not in p.events
    if phase in ('collection','training','clone'):assert 'prepare_live_driver' not in p.events


@pytest.mark.parametrize('method',('accepted_collection','qualified_trainer','committed_training','qualified_clone','prepare_live'))
def test_failed_gate_stops_without_retry(progression,method):
    p=progression
    def fail(*args):raise ValueError('deliberate gate failure')
    setattr(p.coordinator,method,fail)
    with pytest.raises(ValueError,match='deliberate'):p.coordinator.execute()
    assert 'launch_live' not in p.events and p.events.count('launch_training')<=1


def test_wrong_final_acceptance_role_fails(progression):
    progression.values['accepted_request']['mode']='qualification_audit'
    with pytest.raises(ValueError,match='final independent'):progression.coordinator.execute()


def test_failed_launch_intent_is_preserved_and_not_retried(monkeypatch,tmp_path):
    n=s.Coordinator.__new__(s.Coordinator);n.root=tmp_path;n.item=item('owner/request');n.release={};n.delegations=[]
    n.boundary=lambda:None;written={};calls=[]
    def publish(path,value):
        if str(path) in written:raise ValueError('immutable intent')
        written[str(path)]=deepcopy(value);return item(str(path))
    def failed_launch(value):calls.append(value);raise RuntimeError('ambiguous native launch')
    monkeypatch.setattr(s.c,'publish',publish)
    monkeypatch.setattr(s,'driver_module',lambda kind:SimpleNamespace(launch=failed_launch))
    with pytest.raises(RuntimeError):n.delegate('training',item('training/request'))
    with pytest.raises(ValueError,match='immutable intent'):n.delegate('training',item('training/request'))
    assert len(calls)==1 and written and n.delegations==[]


def test_native_launch_and_before_work_release_bridge_is_exact():
    from tools.splendorust_cycle2_20261125 import launch_v4
    for name in ('launch','release_wait'):
        assert ast.dump(ast.parse(inspect.getsource(getattr(launch,name))))==ast.dump(ast.parse(inspect.getsource(getattr(launch_v4,name))))


def test_only_orchestrator_job_explicitly_permits_breakaway():
    from tools.local_player_qualification_128.clock import _WindowsJob
    original=inspect.getsource(_WindowsJob);new=inspect.getsource(launch._DelegationJob)
    assert 'info.basic.flags = 0x2000' in original
    assert 'info.basic.flags = 0x2800' in new and 'observed.basic.flags == 0x2800' in new
    assert 'QueryInformationJobObject' in new
    assert 'succession.validate_delegations(root,result)' in inspect.getsource(launch.observer)
    assert 'succession.validate_delegations(root,result)' in inspect.getsource(launch.validate_driver_exit)


def test_commands_are_fixed_no_arbitrary_dispatch(monkeypatch,tmp_path):
    monkeypatch.setattr(launch.c,'resolve',lambda x:tmp_path/x['path'])
    for role,suffix in [('observer','succession_launch_v3'),('driver','succession_v3')]:
        command=launch.command(item('driver_request.json'),role)
        assert command[4]=='tools.splendorust_cycle2_20261125.'+suffix


@pytest.fixture
def delegated(tmp_path,monkeypatch):
    monkeypatch.setattr(s.c,'ROOT',tmp_path)
    root=tmp_path/'owner';root.mkdir();(root/'intents').mkdir();(root/'delegated').mkdir()
    owner=item('owner/driver_request.json');config=item('config');child=item('training/driver_request.json')
    intent=item('owner/intents/training.json');launched=item('training/launch_receipt.json');actual=item('training/observed_driver_exit.json')
    row=dict(kind='training',request=child,intent=intent,launch=launched,execution=actual,paused=False)
    config_value=dict(folders=dict(training_driver='training'),training_stage=item('training_stage'))
    values={owner['path']:dict(operation='succession',configuration=config,release={'original':True},plan=item('plan')),
        config['path']:config_value,
        child['path']:dict(root='training',release={'original':True},plan=item('plan'),resume_from=None,stage=item('training_stage')),
        intent['path']:dict(kind='training',request=child,succession_request=owner,automatic_retries=0),
        launched['path']:dict(request=child,status='launched')}
    saved={key:row[key] for key in ('kind','request','intent','launch')}
    (root/'intents/training.json').write_text('{}');(root/'delegated/training.json').write_text(json.dumps(saved))
    monkeypatch.setattr(s.execution,'read_bound',lambda x:values[x['path']])
    monkeypatch.setattr(s.c,'read',lambda p:json.loads(Path(p).read_text()))
    monkeypatch.setattr(s.c,'artifact',lambda p:item(Path(p).relative_to(tmp_path).as_posix()))
    closed=dict(execution=actual,result=dict(status='passed'))
    monkeypatch.setattr(s,'completed_driver',lambda *a:closed)
    return SimpleNamespace(root=root,result={'payload':{'delegations':[row]}},row=row,closed=closed,values=values,
        owner=values[owner['path']],child=values[child['path']],intent=values[intent['path']],launch=values[launched['path']])


def test_delegated_job_has_independent_exact_exit_inventory(delegated):
    assert s.validate_delegations(delegated.root,delegated.result)==[delegated.row]


@pytest.mark.parametrize('bad',('omit','duplicate','extra_intent','changed_launch','wrong_request','foreign_root',
    'clock_reset','old_resume','wrong_stage','forged_exit','wrong_pause','wrong_owner','retry'))
def test_delegated_claims_cannot_hide_or_reuse_other_jobs(delegated,bad):
    d=delegated
    if bad=='omit':d.result['payload']['delegations']=[]
    elif bad=='duplicate':d.result['payload']['delegations'].append(d.row)
    elif bad=='extra_intent':(d.root/'intents/extra.json').write_text('{}')
    elif bad=='changed_launch':d.row['launch']=item('different')
    elif bad=='wrong_request':d.launch['request']=item('different')
    elif bad=='foreign_root':d.child['root']='old/training'
    elif bad=='clock_reset':d.child['release']={'reset':True}
    elif bad=='old_resume':d.child['resume_from']=item('old_exit')
    elif bad=='wrong_stage':d.child['stage']=item('other_stage')
    elif bad=='forged_exit':d.closed['execution']=item('different_exit')
    elif bad=='wrong_pause':d.closed['result']['status']='paused'
    elif bad=='wrong_owner':d.intent['succession_request']=item('old_owner')
    elif bad=='retry':d.intent['automatic_retries']=1
    with pytest.raises((ValueError,KeyError)):s.validate_delegations(d.root,d.result)


@pytest.fixture
def launch_request(monkeypatch,tmp_path):
    monkeypatch.setattr(launch.c,'ROOT',tmp_path);monkeypatch.setattr(launch.c,'PLAN',tmp_path/'plan')
    monkeypatch.setattr(launch.c,'artifact',lambda p:item(Path(p).relative_to(tmp_path).as_posix()))
    monkeypatch.setattr(launch.c,'read',lambda p:{'limits':{'total_seconds':1000}})
    descriptor=item('owner/driver_request.json');config=item('configuration');review_item=item('review')
    stage=dict(purpose='scientific',driver_operations=['succession'],allowed_modes=[],succession_configuration=config,
        controller_cpus=[2],stage_seconds=1000,independent_review=review_item)
    release=dict(unix_origin=10,monotonic_origin=20,boot_identity=item('boot'))
    clock=dict(plan=item('plan'),stage=item('stage'),operation='succession',seconds=1000,
        unix_start=10,monotonic_start=20,boot_identity=item('boot'))
    request=dict(schema='cycle2_succession_request_v1',plan=item('plan'),stage=item('stage'),configuration=config,
        operation='succession',resume_from=None,controller_cpus=[2],root='owner',release=release,stage_clock=item('clock'),seconds=1000)
    review=dict(approved=True,blocking_findings=[],stage_contract_sha256=s.c.digest({k:v for k,v in stage.items() if k!='independent_review'}))
    values={descriptor['path']:request,'clock':clock,'review':review}
    monkeypatch.setattr(launch.execution,'read_bound',lambda x:values[x['path']])
    monkeypatch.setattr(launch.execution,'validate_stage',lambda *a:stage)
    checked=[];monkeypatch.setattr(launch.execution,'check_release',lambda *a:checked.append('original_release'))
    monkeypatch.setattr(s,'validate_configuration',lambda *a,**k:checked.append('exact_configuration'))
    return SimpleNamespace(item=descriptor,request=request,stage=stage,clock=clock,release=release,review=review,checked=checked)


def test_succession_uses_original_total_clock_and_exact_configuration(launch_request):
    n=launch_request
    assert launch.request(n.item)==n.request
    assert n.checked==['original_release','exact_configuration']


@pytest.mark.parametrize('bad',('wall_reset','mono_reset','new_duration','new_boot','resume','new_configuration',
    'wrong_review','unreviewed_model_mode','wrong_cpu','foreign_request_path'))
def test_succession_clock_source_and_review_mutations_reject(launch_request,bad):
    n=launch_request
    if bad=='wall_reset':n.clock['unix_start']+=1
    elif bad=='mono_reset':n.clock['monotonic_start']+=1
    elif bad=='new_duration':n.request['seconds']+=1
    elif bad=='new_boot':n.clock['boot_identity']=item('different_boot')
    elif bad=='resume':n.request['resume_from']=item('old_exit')
    elif bad=='new_configuration':n.request['configuration']=item('different')
    elif bad=='wrong_review':n.review['stage_contract_sha256']='f'*64
    elif bad=='unreviewed_model_mode':n.stage['allowed_modes']=[{'model':True}]
    elif bad=='wrong_cpu':n.request['controller_cpus']=[3]
    elif bad=='foreign_request_path':n.request['root']='old_owner'
    with pytest.raises(ValueError):launch.request(n.item)


@pytest.mark.parametrize('seconds,passed',((120,True),(600,True),(601,False)))
def test_only_excluded_outer_fixture_has_reviewed_600s_maximum(launch_request,seconds,passed):
    n=launch_request
    n.stage.update(purpose='qualification',driver_operations=['succession_fixture'],stage_seconds=seconds)
    n.request.update(operation='succession_fixture',seconds=seconds)
    n.clock.update(operation='succession_fixture',seconds=seconds,unix_start=50,monotonic_start=60)
    n.review['stage_contract_sha256']=s.c.digest({k:v for k,v in n.stage.items() if k!='independent_review'})
    if passed:assert launch.request(n.item)==n.request
    else:
        with pytest.raises(ValueError,match='bounded excluded'):launch.request(n.item)


@pytest.fixture
def recovered(monkeypatch):
    from tools.splendorust_cycle2_live_20261125_v2 import execution,recovery
    n=s.Coordinator.__new__(s.Coordinator);calls=[]
    n.boundary=lambda:calls.append('global_boundary')
    n.release={'original':'release'};actual_item=item('recovery/actual_audit01/observed_exit.json')
    n.config=dict(global_plan=item('global_plan'),clone_recovery_exit=actual_item,binding_template=item('template'))
    origins={'original_driver_exit':item('failed_original')}
    template=dict(clone_recovery_root='recovery/actual_audit01',clone_recovery_stage=item('recovery_stage'),
        clone_recovery_original_inputs=origins,clone_implementation=item('corrected_implementation'))
    request=dict(stage=item('recovery_stage'),plan=item('global_plan'),release=n.release,
        component='live',mode='qualification_recovery',model=False)
    actual={'request':item('request')};outer={'payload':{'result':item('recovered_result')}}
    value=dict(corrected_implementation=item('corrected_implementation'),original_release=n.release,original_attempt_status='failed_preserved')
    values={actual_item['path']:actual,'request':request,'template':template}
    monkeypatch.setattr(s.execution,'read_bound',lambda x:values[x['path']])
    monkeypatch.setattr(execution,'read_bound',lambda x:values[x['path']])
    monkeypatch.setattr(execution,'validate_exit',lambda x:calls.append('native_exit') or outer)
    def validate(result,expected_original_inputs,*,actual_exit):
        calls.append(('historical_recovery',result,expected_original_inputs,actual_exit));return value
    monkeypatch.setattr(recovery,'validate_result',validate)
    return SimpleNamespace(n=n,template=template,request=request,actual=actual,outer=outer,value=value,calls=calls,item=actual_item)


def test_recovered_clone_requires_actual_saved_exit_and_exact_failed_origins(recovered):
    r=recovered;result=r.n.qualified_clone()
    assert result['execution']==r.item and result['original_attempt_status']=='failed_preserved'
    assert r.calls==['global_boundary','native_exit',('historical_recovery',item('recovered_result'),
        r.template['clone_recovery_original_inputs'],r.item),'global_boundary']


@pytest.mark.parametrize('bad',('wrong_root','wrong_stage','wrong_plan','reset_clock','wrong_mode','model_call',
    'wrong_component','result_projection','wrong_corrected_runtime','relabel_failed_original','changed_release'))
def test_clone_recovery_cannot_be_replaced_or_relabelled(recovered,bad):
    r=recovered
    if bad=='wrong_root':r.template['clone_recovery_root']='different'
    elif bad=='wrong_stage':r.request['stage']=item('other_stage')
    elif bad=='wrong_plan':r.request['plan']=item('different_science')
    elif bad=='reset_clock':r.request['release']={'renewed':True}
    elif bad=='wrong_mode':r.request['mode']='qualification'
    elif bad=='model_call':r.request['model']=True
    elif bad=='wrong_component':r.request['component']='training'
    elif bad=='result_projection':r.outer['payload']['extra']=item('unexpected')
    elif bad=='wrong_corrected_runtime':r.value['corrected_implementation']=item('other')
    elif bad=='relabel_failed_original':r.value['original_attempt_status']='passed'
    elif bad=='changed_release':r.value['original_release']={'changed':True}
    with pytest.raises(ValueError):r.n.qualified_clone()


def test_failed_clone_driver_is_not_an_admissible_successor_kind():
    with pytest.raises(ValueError,match='failed clone'):s.driver_module('clone')


def test_historical_recovery_reuse_does_not_reapply_current_six_hour_clock(recovered,monkeypatch):
    from tools.splendorust_cycle2_live_20261125_v2 import recovery
    monkeypatch.setattr(recovery,'bounded_origin_boundary',lambda *a:(_ for _ in ()).throw(AssertionError('Admission only')))
    assert recovered.n.qualified_clone()['execution']==recovered.item
