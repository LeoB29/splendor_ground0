"""Saved-only finite succession and independent delegation regressions."""
import ast
from copy import deepcopy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from tools.splendorust_cycle2_20261125 import succession_recovery_20261128 as s, succession_launch_recovery_20261128 as launch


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
    for role,suffix in [('observer','succession_launch_recovery_20261128'),('driver','succession_recovery_20261128')]:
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


@pytest.fixture
def predecessor(monkeypatch,tmp_path):
    from tools.splendorust_cycle2_20261125 import succession_launch_v3 as old_launch
    from tools.splendorust_collection4096_resume_20261118_v2 import ownership
    monkeypatch.setattr(s.c,'ROOT',tmp_path)
    monkeypatch.setattr(s,'PREDECESSOR_ROOT','old')
    monkeypatch.setattr(s,'PREDECESSOR_EXIT',item('old/observed_driver_exit.json'))
    monkeypatch.setattr(s,'RECOVERY_ROOT','recovery')
    (tmp_path/'old').mkdir()
    config={k:item(k) for k in s.CONFIG_KEYS-{'schema','preserved_queue_exit'}}
    config.update(schema='cycle2_succession_recovery_configuration_20261128_v1',
        collection_request=item('recovery/driver_request.json'),preserved_queue_exit=s.PREDECESSOR_EXIT)
    prior={k:deepcopy(v) for k,v in config.items() if k!='preserved_queue_exit'}
    prior.update(schema='cycle2_succession_configuration_v2',collection_request=item('failed_collection/request'))
    request=dict(root='old',operation='succession',resume_from=None,plan=config['global_plan'],
        configuration=item('old_config'),release={'original':'clock'})
    identity={'pid':1,'created':1.};observer={'pid':2,'created':2.}
    proof=dict(identities=[identity],exit_codes=[1],all_job_members_accounted=True,
        actual_job_empty=True,cleanup_errors=[],job_accounting={'active':0,'total':1})
    exited=dict(request=item('old/driver_request.json'),result=item('old/driver_result.json'),
        status='failed',actual_exit_code=1,cleanup_errors=[],identity=identity,observer_identity=observer,
        command=['old','command'],observed_command=['old','command'],custody=proof)
    result=dict(status='failed',payload=None,request=exited['request'],identity=identity,delegations_pending_or_complete=[])
    final=dict(status='failed',request=exited['request'],identity=observer,observed_exit=s.PREDECESSOR_EXIT)
    recovery=dict(root='recovery',operation='collection',resume_from=None,plan=config['global_plan'],release=request['release'])
    values={'old/observed_driver_exit.json':exited,'old/driver_request.json':request,
        'old/driver_result.json':result,'old/observer_result.json':final,'old_config':prior,
        'recovery/driver_request.json':recovery}
    monkeypatch.setattr(s.execution,'read_bound',lambda x:values[x['path']])
    monkeypatch.setattr(s.c,'artifact',lambda p:item(Path(p).relative_to(tmp_path).as_posix()))
    monkeypatch.setattr(old_launch,'command',lambda *a:['old','command'])
    alive=[];monkeypatch.setattr(s.execution,'exact_alive',lambda x:x in alive)
    checked=[];monkeypatch.setattr(ownership,'verify_observations',lambda x:checked.append(x))
    return SimpleNamespace(config=config,prior=prior,request=request,exited=exited,result=result,
        final=final,recovery=recovery,proof=proof,alive=alive,checked=checked,root=tmp_path/'old')


def test_failed_predecessor_retains_failure_and_only_rebinds_collection(predecessor):
    p=predecessor;found=s.preserved_queue(p.config)
    assert found['original_configuration']==p.prior and found['recovery_request']==p.recovery
    assert p.exited['status']==p.result['status']==p.final['status']=='failed'
    assert len(p.checked)==1 and p.checked[0]['identity']==p.exited['identity']


@pytest.mark.parametrize('bad',('other_exit','success_exit','zero_exit','boolean_exit','cleanup_error',
    'success_result','result_payload','prior_delegation','wrong_observer','wrong_command','missing_members',
    'nonempty_job','unknown_total','alive_driver','alive_observer','prior_intent','prior_delegated',
    'changed_trainer','changed_live','changed_review','changed_folders','old_collection','wrong_root',
    'clock_reset','wrong_plan','qualification','automatic_resume'))
def test_failed_or_changed_recovery_authority_cannot_advance(predecessor,bad):
    p=predecessor
    if bad=='other_exit':p.config['preserved_queue_exit']=item('other_exit')
    elif bad=='success_exit':p.exited['status']='passed'
    elif bad=='zero_exit':p.exited['actual_exit_code']=0
    elif bad=='boolean_exit':p.exited['actual_exit_code']=True
    elif bad=='cleanup_error':p.exited['cleanup_errors']=['unknown']
    elif bad=='success_result':p.result['status']='passed'
    elif bad=='result_payload':p.result['payload']={'success':True}
    elif bad=='prior_delegation':p.result['delegations_pending_or_complete']=[{}]
    elif bad=='wrong_observer':p.final['identity']={'pid':55}
    elif bad=='wrong_command':p.exited['observed_command']=['wrong']
    elif bad=='missing_members':p.proof['all_job_members_accounted']=False
    elif bad=='nonempty_job':p.proof['actual_job_empty']=False
    elif bad=='unknown_total':p.proof['job_accounting']['total']=2
    elif bad=='alive_driver':p.alive.append(p.exited['identity'])
    elif bad=='alive_observer':p.alive.append(p.exited['observer_identity'])
    elif bad in ('prior_intent','prior_delegated'):
        folder=p.root/('intents' if bad=='prior_intent' else 'delegated');folder.mkdir();(folder/'training.json').write_text('{}')
    elif bad=='changed_trainer':p.config['training_stage']=item('new_trainer')
    elif bad=='changed_live':p.config['clone_recovery_exit']=item('new_live')
    elif bad=='changed_review':p.config['binding_template']=item('new_review')
    elif bad=='changed_folders':p.config['folders']={'different':True}
    elif bad=='old_collection':p.config['collection_request']=p.prior['collection_request']
    elif bad=='wrong_root':p.recovery['root']='other'
    elif bad=='clock_reset':p.recovery['release']={'new':'clock'}
    elif bad=='wrong_plan':p.recovery['plan']=item('changed_science')
    elif bad=='qualification':p.recovery['operation']='collection_qualification'
    elif bad=='automatic_resume':p.recovery['resume_from']=item('old_exit')
    with pytest.raises((ValueError,KeyError)):s.preserved_queue(p.config)


def test_native_and_downstream_source_bridge_is_exact():
    from tools.splendorust_cycle2_20261125 import succession_v3 as old, succession_launch_v3 as old_launch
    def normalized(value):
        return value.replace('succession_launch_recovery_20261128','succession_launch_v3').replace('succession_recovery_20261128','succession_v3')
    assert normalized(inspect.getsource(launch))==inspect.getsource(old_launch)
    for name in ('completed_driver','validate_delegations','run'):
        assert normalized(inspect.getsource(getattr(s,name)))==inspect.getsource(getattr(old,name))
    for name in ('qualified_trainer','committed_training','qualified_clone','prepare_live',
        'execute','delegate','paused','wait_driver'):
        assert normalized(inspect.getsource(getattr(s.Coordinator,name)))==inspect.getsource(getattr(old.Coordinator,name))
    marker="        c.require(value['status'] == 'passed' and value['completed_games'] == 4352,"
    assert inspect.getsource(s.Coordinator.accepted_collection).split(marker)[1]==inspect.getsource(old.Coordinator.accepted_collection).split(marker)[1]


@pytest.fixture
def combined(monkeypatch,tmp_path):
    from tools.splendorust_cycle2_20261125 import reproduction_20261128 as rep
    from tools.splendorust_cycle2_training_20261125_v3 import corpus
    n=s.Coordinator.__new__(s.Coordinator);n.boundary=lambda:None
    n.config={'collection_request':item('recovery/driver_request.json')}
    monkeypatch.setattr(s,'RECOVERY_ROOT','recovery')
    monkeypatch.setattr(rep,'ORIGINAL',tmp_path/'old');monkeypatch.setattr(rep,'COPY',tmp_path/'copy')
    games=[]
    for index in range(16):
        name=f'g{index:04d}'
        games.append(dict(original=item(f'old/games/{name}/game.json'),
            reproduction=item(f'copy/games/{name}/game.json'),plies=55 if index<15 else 59))
    equality=dict(status='passed_exact_reproduction',label='amended_exact_reproduction_of_completed_batch',
        historical_execution='failed',plies=884,fields=list(rep.FIELDS),games=games)
    independent=deepcopy(equality)
    monkeypatch.setattr(rep,'compare_batch',lambda root,boundary:deepcopy(independent))
    request={'root':'recovery'}
    value=dict(status='passed',completed_games=4352,c137_exact_reproduction=item('recovery/c137_exact_reproduction.json'),
        acceptance=item('acceptance_exit'),collection_result=item('accepted_corpus'))
    closed=dict(request=request,result=dict(payload=value,executions=[value['acceptance']]))
    accepted=dict(status='accepted_cycle2_collection',teacher={'weights_sha256':s.c.WEIGHTS})
    values={'recovery/driver_request.json':request,'recovery/c137_exact_reproduction.json':equality,'accepted_corpus':accepted}
    monkeypatch.setattr(s.execution,'read_bound',lambda x:values[x['path']])
    monkeypatch.setattr(s.c,'resolve',lambda x:tmp_path/x['path'])
    verified=[];monkeypatch.setattr(s.c,'verify',lambda x:verified.append(x))
    accepted_calls=[];monkeypatch.setattr(corpus,'validate_collection_exit',lambda *a:accepted_calls.append(a))
    return SimpleNamespace(n=n,closed=closed,value=value,equality=equality,accepted=accepted,verified=verified,accepted_calls=accepted_calls)


def test_combined_corpus_requires_reproduction_and_unchanged_acceptance(combined):
    p=combined
    assert p.n.accepted_collection(p.closed)==dict(collection_acceptance=p.value['collection_result'],collection_acceptance_exit=p.value['acceptance'])
    assert len(p.verified)==32 and len(p.accepted_calls)==1


@pytest.mark.parametrize('bad',('receipt_path','status','label','historical_relabel','fields','ply_count','boolean_count',
    'missing_game','duplicate_game','wrong_copy','wrong_original','sum','zero_game_plies','partial_corpus',
    'unrelated_acceptance','wrong_teacher'))
def test_partial_or_changed_reproduction_cannot_release_training(combined,bad):
    p=combined;e=p.equality
    if bad=='receipt_path':p.value['c137_exact_reproduction']=item('elsewhere')
    elif bad=='status':e['status']='pending'
    elif bad=='label':e['label']='clean_original'
    elif bad=='historical_relabel':e['historical_execution']='passed'
    elif bad=='fields':e['fields']=e['fields'][:-1]
    elif bad=='ply_count':e['plies']=883
    elif bad=='boolean_count':e['plies']=True
    elif bad=='missing_game':e['games'].pop()
    elif bad=='duplicate_game':e['games'][1]=e['games'][0]
    elif bad=='wrong_copy':e['games'][0]['reproduction']=item('other/games/g0000/game.json')
    elif bad=='wrong_original':e['games'][0]['original']=item('other/games/g0000/game.json')
    elif bad=='sum':e['games'][0]['plies']+=1
    elif bad=='zero_game_plies':e['games'][0]['plies']=0
    elif bad=='partial_corpus':p.value['completed_games']=2208
    elif bad=='unrelated_acceptance':p.closed['result']['executions']=[]
    elif bad=='wrong_teacher':p.accepted['teacher']['weights_sha256']='b'*64
    with pytest.raises(ValueError):p.n.accepted_collection(p.closed)


def test_failed_fresh_semantic_comparison_never_releases_training(combined,monkeypatch):
    from tools.splendorust_cycle2_20261125 import reproduction_20261128 as rep
    def mismatch(*args):raise ValueError('Reproduction mismatch in training_capture')
    monkeypatch.setattr(rep,'compare_batch',mismatch)
    with pytest.raises(ValueError,match='training_capture'):combined.n.accepted_collection(combined.closed)
    assert combined.accepted_calls==[]


def test_actual_saved_failed_queue_is_admitted_only_as_failed_provenance(monkeypatch):
    # The future request is a synthetic read fixture; the predecessor metadata,
    # native ownership proofs and absence checks are the exact saved real ones.
    read=s.execution.read_bound
    prior_exit=read(s.PREDECESSOR_EXIT);prior_request=read(prior_exit['request'])
    old=read(prior_request['configuration'])
    recovery_item=item(s.RECOVERY_ROOT+'/driver_request.json')
    recovery=dict(root=s.RECOVERY_ROOT,plan=prior_request['plan'],release=prior_request['release'],
        operation='collection',resume_from=None)
    config=dict(old,schema='cycle2_succession_recovery_configuration_20261128_v1',
        collection_request=recovery_item,preserved_queue_exit=s.PREDECESSOR_EXIT)
    monkeypatch.setattr(s.execution,'read_bound',lambda x:recovery if x==recovery_item else read(x))
    validated=s.preserved_queue(config)
    assert validated['original_request']==prior_request and validated['recovery_request']==recovery
    assert prior_exit['status']=='failed' and prior_exit['actual_exit_code']==1
