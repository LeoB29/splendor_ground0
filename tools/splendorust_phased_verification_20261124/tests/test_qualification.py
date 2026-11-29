"""Synthetic launch-gate and coordinator tests; no saved service is evaluated."""
from copy import deepcopy
import ctypes
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from tools.splendorust_phased_verification_20261124 import qualification as q
from tools.splendorust_phased_verification_20261124 import client
from tools.splendorust_phased_verification_20261124 import launch


def descriptor(path, mark='a'):
    return dict(path=path, bytes=1, sha256=mark*64)


@pytest.fixture
def gate(tmp_path, monkeypatch):
    monkeypatch.setattr(q, 'ROOT', tmp_path)
    folder=tmp_path/q.AUDIT;folder.mkdir(parents=True)
    (folder/'freeze.json').write_text('{}')
    freeze=descriptor(q.AUDIT+'/freeze.json')
    identities={name:dict(pid=index+100,created=float(index+1))
                for index,name in enumerate(('observer','owner','worker'))}
    alive={x['pid']:True for x in identities.values()}
    monkeypatch.setattr(q.old,'artifact',lambda p:freeze)
    monkeypatch.setattr(q.old,'exact_alive',lambda i:alive[i['pid']])
    plan=dict(current_audit=freeze,current_audit_identities=identities)
    def put(name,status='passed',**extra):
        path=folder/name;path.parent.mkdir(parents=True,exist_ok=True)
        import json
        path.write_text(json.dumps(dict(status=status,**extra)))
    return SimpleNamespace(folder=folder,plan=plan,identities=identities,alive=alive,put=put)


def test_healthy_running_audit_waits_for_missing_results(gate):
    assert q.gate_state(gate.plan) is False


def test_missing_result_and_exact_worker_exit_is_not_healthy_wait(gate):
    gate.alive[gate.identities['worker']['pid']]=False
    with pytest.raises(ValueError,match='disappeared|missing|absent'):
        q.gate_state(gate.plan)


@pytest.mark.parametrize('missing,supervisor,prefix',[
    ('worker/observed_exit.json','owner',['worker/result.json']),
    ('owner/observed_exit.json','observer',['worker/result.json','worker/observed_exit.json']),
])
def test_missing_exit_receipt_requires_live_responsible_supervisor(gate,missing,supervisor,prefix):
    for name in prefix:gate.put(name)
    gate.alive[gate.identities[supervisor]['pid']]=False
    with pytest.raises(ValueError,match='disappeared|missing|absent'):
        q.gate_state(gate.plan)


@pytest.mark.parametrize('name',[
    'worker/result.json','worker/observed_exit.json','owner/observed_exit.json','observer/result.json'])
def test_any_existing_audit_failure_blocks_even_if_earlier_receipts_missing(gate,name):
    gate.put(name,'failed')
    with pytest.raises(ValueError,match='without acceptance|failed|failure'):
        q.gate_state(gate.plan)


def complete(gate):
    for name in ('worker/result.json','worker/observed_exit.json','owner/observed_exit.json','observer/result.json'):
        gate.put(name)


@pytest.mark.parametrize('live_role',['observer','owner','worker'])
def test_passed_files_do_not_admit_before_all_exact_processes_exit(gate,live_role):
    complete(gate)
    for pid in gate.alive:gate.alive[pid]=False
    gate.alive[gate.identities[live_role]['pid']]=True
    assert q.gate_state(gate.plan) is False


def test_all_receipts_and_absence_only_allow_independent_closeout_next(gate):
    complete(gate)
    for pid in gate.alive:gate.alive[pid]=False
    assert q.gate_state(gate.plan) is True


def test_completion_file_alone_cannot_admit(gate):
    gate.put('completion.json',games=2000)
    assert q.gate_state(gate.plan) is False


def test_changed_current_audit_freeze_blocks(gate,monkeypatch):
    monkeypatch.setattr(q.old,'artifact',lambda p:descriptor(q.AUDIT+'/freeze.json','b'))
    with pytest.raises(ValueError,match='freeze unchanged'):q.gate_state(gate.plan)


@pytest.fixture
def prepared(tmp_path,monkeypatch):
    monkeypatch.setattr(q,'ROOT',tmp_path)
    monkeypatch.setattr(q.old,'PLAN',tmp_path/'original/freeze.json')
    monkeypatch.setattr(q.old,'OUT',tmp_path/'original')
    first=descriptor('saved/earlier_replay.json');last=descriptor('saved/final_b04_replay.json')
    service=descriptor('saved/prospective_service.json');proof=descriptor('saved/prospective_service_audit.json')
    source=descriptor('tools/unchanged_source.py');console=descriptor('console.exe')
    docs={q.old.PLAN:dict(worker_inputs=[source],console_executable=console,limits={'total_seconds':1000}),
          q.old.OUT/'main_summary.json':dict(replays=[first,last]),
          tmp_path/last['path']:dict(payload=dict(services=[service],service_audit=proof)),
          q.old.OUT/'claim.json':dict(unix_origin=100.)}
    for index,(role,path) in enumerate([('observer','claim.json'),('worker','worker/release.json'),('owner','owner/release.json')]):
        docs[tmp_path/q.AUDIT/path]=dict(identity=dict(pid=100+index,created=1.+index))
    def artifact(path):
        path=Path(path)
        result=descriptor(path.relative_to(tmp_path).as_posix() if path.is_relative_to(tmp_path) else str(path))
        if path==tmp_path/q.AUDIT/'freeze.json':result['sha256']=q.AUDIT_SHA
        if path==q.old.PLAN:result['sha256']=q.ORIGINAL_SHA
        return result
    writes=[]
    monkeypatch.setattr(q.old,'sha',lambda p:q.ORIGINAL_SHA)
    monkeypatch.setattr(q.old,'read',lambda p:deepcopy(docs[Path(p)]))
    monkeypatch.setattr(q.old,'resolve',lambda i:tmp_path/i['path'])
    monkeypatch.setattr(q.old,'artifact',artifact)
    monkeypatch.setattr(q,'sources',lambda:[descriptor('tools/new_source.py')])
    review=dict(status='passed',approved=True,sources=q.sources())
    monkeypatch.setattr(q,'read_bound',lambda item:deepcopy(review))
    monkeypatch.setattr(q,'write',lambda name,value:writes.append((name,value)) or descriptor(name))
    return SimpleNamespace(root=tmp_path,docs=docs,writes=writes,last=last,service=service,proof=proof,
                           source=source,console=console,artifact=artifact,review=review)


def test_prepare_fixes_last_mandatory_replay_service_and_original_budgets(prepared):
    q.prepare(descriptor('independent_review.json'))
    name,plan=prepared.writes[-1]
    assert name==q.OUT+'/freeze.json' and plan['output_root']==q.OUT
    assert plan['services']==[prepared.service] and plan['expected_service_proof']==prepared.proof
    assert plan['original_plan']['sha256']==q.ORIGINAL_SHA and plan['current_audit']['sha256']==q.AUDIT_SHA
    assert plan['original_total_deadline_utc']==1100.
    assert (plan['wait_seconds'],plan['qualification_seconds'],plan['overall_seconds'])==(43200,21600,64800)
    assert plan['limits']['local_seconds']==21600 and plan['limits']['total_deadline_utc']==1100.
    assert plan['limits']['audit_cpus']==[2]
    assert plan['limits']['process_rss_bytes']==2*1024**3 and plan['limits']['aggregate_rss_bytes']==8*1024**3
    assert plan['limits']['disk_floor_bytes']==5*1024**3
    assert plan['sequence']==['original','fast','warm','fixture_failure','fixture_exit_nonzero','warm','fast','warm','original']
    assert prepared.source in plan['checker_sources'] and prepared.console in plan['checker_sources']
    assert plan['models']==plan['new_games']==plan['retries']==0


@pytest.mark.parametrize('count',[0,2])
def test_prepare_rejects_any_service_selection_other_than_the_fixed_single_service(prepared,count):
    prepared.docs[prepared.root/prepared.last['path']]['payload']['services']=[prepared.service]*count
    with pytest.raises(ValueError,match='Fixed final replay service'):q.prepare(descriptor('review.json'))
    assert prepared.writes==[]


def test_prepare_rejects_changed_original_plan(prepared,monkeypatch):
    monkeypatch.setattr(q.old,'sha',lambda p:'0'*64)
    with pytest.raises(ValueError,match='unchanged scientific plan'):q.prepare(descriptor('review.json'))


def test_prepare_rejects_changed_current_audit(prepared,monkeypatch):
    original=prepared.artifact
    def changed(path):
        item=original(path)
        if Path(path)==prepared.root/q.AUDIT/'freeze.json':item['sha256']='0'*64
        return item
    monkeypatch.setattr(q.old,'artifact',changed)
    with pytest.raises(ValueError,match='Unchanged current audit'):q.prepare(descriptor('review.json'))


@pytest.mark.parametrize('field,value',[
    ('status','failed'),('approved',False),('approved',1),('sources',[]),
])
def test_prepare_requires_independent_approval_of_exact_final_sources(prepared,field,value):
    prepared.review[field]=value
    with pytest.raises(ValueError,match='Independent approval'):q.prepare(descriptor('review.json'))
    assert prepared.writes==[]


def valid_plan():
    return dict(schema='phased_service_qualification_v1',output_root=q.OUT,
        original_plan=dict(descriptor('original.json'),sha256=q.ORIGINAL_SHA),
        current_audit=dict(descriptor('audit.json'),sha256=q.AUDIT_SHA),
        wait_seconds=43200,qualification_seconds=21600,overall_seconds=64800,
        models=0,new_games=0,retries=0,old_frozen_files_mutated=False,
        original_total_deadline_utc=1795909601.973923,
        sequence=['original','fast','warm','fixture_failure','fixture_exit_nonzero','warm','fast','warm','original'],
        limits=dict(total_deadline_utc=1795909601.973923,local_seconds=21600,
            process_rss_bytes=2*1024**3,aggregate_rss_bytes=8*1024**3,
            disk_floor_bytes=5*1024**3,audit_cpus=[2]))


def test_validate_plan_accepts_only_saved_bounded_scope():
    plan=valid_plan()
    assert q.validate_plan(plan) is plan


@pytest.mark.parametrize('field,value',[
    ('schema','other'),('output_root','outputs/another'),
    ('wait_seconds',43201),('qualification_seconds',21601),('overall_seconds',64801),
    ('models',1),('models',False),('new_games',1),('retries',1),
    ('original_total_deadline_utc',1795909602.),
    ('sequence',['warm']),('old_frozen_files_mutated',True),('old_frozen_files_mutated',0),
    ('original_plan',descriptor('original.json')),('current_audit',descriptor('audit.json')),
])
def test_validate_plan_rejects_scope_budget_and_authority_changes(field,value):
    plan=valid_plan();plan[field]=value
    with pytest.raises(ValueError):q.validate_plan(plan)


@pytest.mark.parametrize('field,value',[
    ('total_deadline_utc',1795909602.),('local_seconds',21601),
    ('process_rss_bytes',3*1024**3),('aggregate_rss_bytes',9*1024**3),
    ('disk_floor_bytes',4*1024**3),('audit_cpus',[0]),
])
def test_validate_plan_also_enforces_original_resource_and_phase_limits(field,value):
    plan=valid_plan();plan['limits'][field]=value
    with pytest.raises(ValueError):q.validate_plan(plan)


@pytest.mark.parametrize('result',[
    dict(status='failed',approved=True),dict(status='passed',approved=False),dict(status='passed',approved=1),
])
def test_closeout_completion_fields_alone_cannot_grant_approval(monkeypatch,result):
    seen=[]
    loader=SimpleNamespace(exec_module=lambda module:seen.append('loaded'))
    util=SimpleNamespace(spec_from_file_location=lambda *a:SimpleNamespace(loader=loader),
                         module_from_spec=lambda spec:SimpleNamespace(verify=lambda:result))
    monkeypatch.setattr(q,'importlib',SimpleNamespace(util=util))
    monkeypatch.setattr(q.old,'verify',lambda items:seen.append(items))
    monkeypatch.setattr(q.old,'resolve',lambda item:Path(item['path']))
    monkeypatch.setattr(q,'write',lambda *a:seen.append('published'))
    checker=descriptor('bound_checker.py')
    with pytest.raises(ValueError,match='Independent current audit closeout'):
        q.close_current(dict(closeout_checker=checker))
    assert seen==[[checker],'loaded']


@pytest.fixture
def coordinator(tmp_path,monkeypatch):
    monkeypatch.setattr(q,'ROOT',tmp_path)
    plan=dict(schema='phased_service_qualification_v1',output_root=q.OUT,models=0,new_games=0,retries=0,
              inputs=[],current_audit=descriptor('unchanged_audit.json'),
              original_plan=descriptor('original_plan.json'),
              original_total_deadline_utc=1000.,overall_seconds=100,wait_seconds=10)
    state=SimpleNamespace(mono=0.,wall=100.,writes=[],qualifies=0,closed=0,corrected_calls=0,
                          corrected={'corrected':'exact-original-source'})
    expected=deepcopy(state.corrected)
    def corrected():state.corrected_calls+=1;return deepcopy(state.corrected)
    # Stub the dynamically imported helper before run() imports it: synthetic
    # coordinator tests must never inspect the actual corrected-source corpus.
    monkeypatch.setitem(sys.modules,'tools.future_training_rules_20261021',
                        SimpleNamespace(verify_runtime_sources=corrected))
    def sleep(seconds):state.mono+=seconds;state.wall+=seconds
    monkeypatch.setattr(q,'time',SimpleNamespace(time=lambda:state.wall,monotonic=lambda:state.mono,sleep=sleep))
    monkeypatch.setattr(q,'read_bound',lambda item:
                        {'corrected_source_receipt':expected} if item==plan['original_plan'] else plan)
    # Plan schema/resources are checked independently above; these tests isolate
    # clock progression and failure persistence with deliberately short clocks.
    monkeypatch.setattr(q,'validate_plan',lambda value:value)
    monkeypatch.setattr(q.old,'verify',lambda *a:None)
    monkeypatch.setattr(q.old,'identity',lambda:dict(pid=777,created=1.))
    monkeypatch.setattr(q.old,'now',lambda:'synthetic-now')
    monkeypatch.setattr(q,'psutil',SimpleNamespace(Process=lambda:SimpleNamespace(cpu_affinity=lambda x:None)))
    monkeypatch.setattr(q,'write',lambda name,value:state.writes.append((name,deepcopy(value))) or descriptor(name))
    def close(p):state.closed+=1;return descriptor('closed.json')
    def qualify(p,i,b):state.qualifies+=1;b();return dict(status='passed')
    monkeypatch.setattr(q,'close_current',close)
    monkeypatch.setattr(q,'qualify',qualify)
    return state,plan


def test_wait_has_finite_cap_and_never_starts_qualification(coordinator,monkeypatch):
    state,plan=coordinator;monkeypatch.setattr(q,'gate_state',lambda p:False)
    _,code=q.run(descriptor('frozen.json'))
    result=state.writes[-1][1]
    assert code==1 and result['status']=='failed' and 'Bounded wait' in result['error']
    assert state.qualifies==state.closed==0 and state.mono<=plan['wait_seconds']+15


def test_current_audit_failure_preserves_failure_and_never_launches(coordinator,monkeypatch):
    state,_=coordinator
    def failed(p):raise ValueError('Current audit stopped without acceptance')
    monkeypatch.setattr(q,'gate_state',failed)
    _,code=q.run(descriptor('frozen.json'))
    assert code==1 and state.qualifies==state.closed==0
    assert 'without acceptance' in state.writes[-1][1]['error']


def test_independent_closeout_failure_blocks_even_after_gate(coordinator,monkeypatch):
    state,_=coordinator;monkeypatch.setattr(q,'gate_state',lambda p:True)
    def failed(p):raise ValueError('Independent closeout rejected')
    monkeypatch.setattr(q,'close_current',failed)
    _,code=q.run(descriptor('frozen.json'))
    assert code==1 and state.qualifies==0 and 'closeout rejected' in state.writes[-1][1]['error']


def test_healthy_wait_then_independent_closeout_precedes_qualification(coordinator,monkeypatch):
    state,plan=coordinator;plan['wait_seconds']=30
    states=iter([False,True]);monkeypatch.setattr(q,'gate_state',lambda p:next(states))
    _,code=q.run(descriptor('frozen.json'))
    assert code==0 and state.qualifies==state.closed==1
    names=[n for n,v in state.writes]
    assert names.index(q.OUT+'/waiting_for_current_audit.json')<names.index(q.OUT+'/qualification_started.json')
    assert state.writes[-1][1]['payload']['current_audit_closeout']==descriptor('closed.json')
    assert state.corrected_calls==1


def test_original_deadline_blocks_wait_without_reset(coordinator,monkeypatch):
    state,plan=coordinator;plan['original_total_deadline_utc']=100.
    monkeypatch.setattr(q,'gate_state',lambda p:False)
    _,code=q.run(descriptor('frozen.json'))
    assert code==1 and state.qualifies==0 and state.mono==0
    assert 'Original and bounded' in state.writes[-1][1]['error']


def test_changed_corrected_startup_receipt_blocks_before_claim_or_qualification(coordinator,monkeypatch):
    state,_=coordinator;state.corrected={'wrong':'sources'}
    monkeypatch.setattr(q,'gate_state',lambda p:pytest.fail('Gate must not run after source mismatch'))
    with pytest.raises(ValueError,match='startup retains corrected rule sources'):
        q.run(descriptor('frozen.json'))
    assert state.corrected_calls==1 and state.qualifies==state.closed==0 and state.writes==[]


@pytest.fixture
def callback(monkeypatch):
    scientific={'same':'scientific-plan'}
    state=SimpleNamespace(runs=[],reuses=[],publishes=[],writes=[],epochs=[],fail=set(),write_failure=False)
    original=descriptor('original.json')
    monkeypatch.setattr(client.old,'verify',lambda x:None)
    monkeypatch.setattr(client.old,'read',lambda p:scientific)
    monkeypatch.setattr(client.old,'resolve',lambda x:Path(x['path']))
    monkeypatch.setattr(client.old,'artifact',lambda path:descriptor(str(path)))
    monkeypatch.setattr(client.service,'service_artifacts',lambda receipts,plan:dict(artifacts=[],path_sets=[],absences=[]))
    def spec(**kwargs):
        return dict(kwargs,phase_key=kwargs['parameters']['receipts'][0]['path'])
    monkeypatch.setattr(client.checkpoints,'make_phase_spec',spec)
    class Epoch:
        def __init__(self,*a,**k):self.number=len(state.epochs);state.epochs.append(self)
        def finish(self):return dict(epoch=self.number,fresh=True)
    monkeypatch.setattr(client,'FreshContentEpoch',Epoch)
    def run(spec,attempt,limits,**kwargs):
        key=spec['phase_key'];state.runs.append(key)
        return dict(execution={'status':'failed' if key in state.fail else 'passed'},
                    proof={'exact':key},candidate=descriptor('candidate.json'),execution_artifact=descriptor('execution.json'))
    def reuse(reference,spec,**kwargs):
        state.reuses.append(spec['phase_key']);return dict(proof={'exact':spec['phase_key']})
    def publish(root,attempt,spec,*args,**kwargs):
        state.publishes.append((spec['phase_key'],kwargs))
        return dict(phase_key=spec['phase_key'],commit=descriptor('commit'+str(len(state.publishes))+'.json'))
    def write(path,value):
        if state.write_failure:raise OSError('authority publication failed')
        state.writes.append((path,value));return descriptor(path)
    monkeypatch.setattr(client.engine,'run_phase',run)
    monkeypatch.setattr(client.engine,'reuse_phase',reuse)
    monkeypatch.setattr(client.checkpoints,'publish_completion',publish)
    monkeypatch.setattr(client,'write',write)
    verifier=client.ServicePhaseVerifier(original_plan=original,checker_sources=[descriptor('checker.py')],
        limits={},attempt_base='synthetic/attempt')
    return state,scientific,verifier


def test_passed_checkpoint_survives_later_failed_phase_then_warm_reuse(callback):
    state,plan,v=callback;a=descriptor('service-a');b=descriptor('service-b')
    assert v([a],plan)=={'exact':'service-a'}
    reference=deepcopy(v.trusted['service-a']);previous=v.previous
    state.fail.add('service-b')
    with pytest.raises(ValueError,match='complete successfully'):v([b],plan)
    assert v.trusted=={'service-a':reference} and v.sequence==1 and v.previous==previous and len(v.records)==1
    assert v([a],plan)=={'exact':'service-a'}
    assert state.runs==['service-a','service-b'] and state.reuses==['service-a']
    assert len(state.publishes)==1 and len(state.epochs)==3 and len(v.records)==2


def test_bad_cached_proof_rejects_without_semantic_fallback(callback,monkeypatch):
    state,plan,v=callback;item=descriptor('service-a');v([item],plan)
    def fail(*a,**k):raise ValueError('fresh content changed')
    monkeypatch.setattr(client.engine,'reuse_phase',fail)
    with pytest.raises(ValueError,match='fresh content changed'):v([item],plan)
    assert state.runs==['service-a'] and len(state.publishes)==1 and len(v.records)==1


def test_completion_file_without_authoritative_reference_cannot_skip_cold_phase(callback):
    state,plan,v=callback
    assert v.trusted=={}
    assert v([descriptor('service-a')],plan)=={'exact':'service-a'}
    assert state.runs==['service-a'] and state.reuses==[]


def test_failed_authority_publication_does_not_authorize_reuse(callback):
    state,plan,v=callback;item=descriptor('service-a');state.write_failure=True
    with pytest.raises(OSError,match='authority publication'):v([item],plan)
    assert v.trusted=={} and v.previous is None and v.sequence==0 and v.records==[]
    state.write_failure=False;v([item],plan)
    assert state.runs==['service-a','service-a'] and state.reuses==[]


def test_phase_callback_rejects_another_scientific_plan_before_engine(callback):
    state,plan,v=callback
    with pytest.raises(ValueError,match='same frozen scientific plan'):
        v([descriptor('service-a')],{'changed':'plan'})
    assert state.runs==state.reuses==state.epochs==[]


def test_duplicate_authoritative_reference_for_phase_rejected():
    reference={'phase_key':'same','commit':descriptor('commit')}
    with pytest.raises(ValueError,match='One authoritative'):
        client.ServicePhaseVerifier(original_plan=descriptor('original'),checker_sources=[],limits={},
            attempt_base='unused',trusted_references=[reference,deepcopy(reference)])


@pytest.fixture
def native_launch(tmp_path,monkeypatch):
    """Exercise the launcher without creating a process or calling native APIs."""
    monkeypatch.setattr(q,'ROOT',tmp_path)
    (tmp_path/q.OUT).mkdir(parents=True)
    item=descriptor(q.OUT+'/freeze.json')
    state=SimpleNamespace(events=[],writes=[],flags=None,inside=False,birth=1000.25,
        native_birth=1000.25,children=[],alive=True,resume_code=0,fail_write=None)
    class Function:
        def __init__(self,callback):self.callback=callback
        def __call__(self,*args):return self.callback(*args)
    def gettimes(handle,*clocks):
        state.events.append('native_birth')
        ticks=round(state.native_birth*10000000)+116444736000000000
        clocks[0]._obj.dwLowDateTime=ticks & 0xffffffff
        clocks[0]._obj.dwHighDateTime=ticks >> 32
        return 1
    def injob(handle,parent,inside):
        state.events.append('native_job');inside._obj.value=state.inside;return 1
    def resume(handle):state.events.append('resume');return state.resume_code
    def terminate(handle,code):state.events.append(('terminate',handle.value,code));return 1
    kernel=SimpleNamespace(GetProcessTimes=Function(gettimes),IsProcessInJob=Function(injob),
                           TerminateProcess=Function(terminate))
    monkeypatch.setattr(launch,'ctypes',SimpleNamespace(byref=ctypes.byref,POINTER=ctypes.POINTER,
        c_long=ctypes.c_long,WinDLL=lambda name,**kw:
        kernel if name=='kernel32' else SimpleNamespace(NtResumeProcess=Function(resume))))
    class Process:
        pid=444;_handle=111
        def poll(self):return None
        def wait(self,timeout):state.events.append(('wait',timeout));return 125
    def popen(*args,**kwargs):
        state.events.append('popen');state.flags=kwargs['creationflags'];return Process()
    monkeypatch.setattr(launch,'subprocess',SimpleNamespace(Popen=popen,DEVNULL=-3,
        DETACHED_PROCESS=8,CREATE_NEW_PROCESS_GROUP=512,CREATE_BREAKAWAY_FROM_JOB=0x1000000))
    monkeypatch.setattr(launch,'psutil',SimpleNamespace(Process=lambda pid:SimpleNamespace(
        create_time=lambda:state.birth,children=lambda recursive:state.children)))
    monkeypatch.setattr(launch,'child_environment',lambda:{})
    monkeypatch.setattr(q,'read_bound',lambda i:{'inputs':[]})
    monkeypatch.setattr(q,'validate_plan',lambda p:p)
    monkeypatch.setattr(q.old,'verify',lambda items:None)
    monkeypatch.setattr(q.old,'resolve',lambda i:tmp_path/i['path'])
    monkeypatch.setattr(q.old,'exact_alive',lambda ident:state.alive)
    monkeypatch.setattr(q.old,'identity',lambda:dict(pid=777,created=7.))
    def write(name,value):
        state.events.append(name.rsplit('/',1)[-1])
        if name.endswith(str(state.fail_write)):raise OSError('synthetic publication failure')
        state.writes.append((name,deepcopy(value)));return descriptor(name)
    monkeypatch.setattr(q,'write',write)
    return state,item


def test_launch_uses_suspension_and_native_custody_before_release_and_resume(native_launch):
    state,item=native_launch
    launch.launch(item)
    assert state.flags==(8|512|0x1000000|4)
    assert state.events==['popen','native_birth','native_job','launch_release.json','resume','launch_receipt.json']
    release=state.writes[0][1]
    assert release['identity']==dict(pid=444,created=1000.25) and release['native_birth']==1000.25
    assert release['plan']==item and release['role']=='observer'
    assert release['outside_transient_job'] is release['retained_handle_verified'] is True
    assert state.writes[-1][1]['models']==state.writes[-1][1]['new_games']==0


@pytest.mark.parametrize('field,value',[
    ('inside',True),('birth',1001.),('children',[999]),('alive',False),('resume_code',1),
])
def test_native_launch_rejects_uncertain_custody_and_cleans_exact_suspended_handle(native_launch,field,value):
    state,item=native_launch;setattr(state,field,value)
    with pytest.raises(ValueError):launch.launch(item)
    assert ('terminate',111,125) in state.events and ('wait',5) in state.events
    failure=state.writes[-1][1]
    assert failure['status']=='failed' and failure['resumed'] is False
    assert failure['observer_left_running_if_resumed'] is False


@pytest.mark.parametrize('failed_name,resumed',[
    ('launch_release.json',False),('launch_receipt.json',True),
])
def test_publication_failure_cleans_only_not_yet_started_observer(native_launch,failed_name,resumed):
    state,item=native_launch;state.fail_write=failed_name
    with pytest.raises(OSError,match='synthetic publication'):launch.launch(item)
    assert (('terminate',111,125) in state.events) is (not resumed)
    failure=state.writes[-1][1]
    assert failure['resumed'] is resumed and failure['observer_left_running_if_resumed'] is resumed


@pytest.mark.parametrize('role,field,value',[
    ('observer','outside_transient_job',False),('observer','retained_handle_verified',False),
    ('observer','identity',dict(pid=778,created=7.)),('observer','plan',descriptor('different')),
    ('qualification','windows_job_assigned',False),('qualification','parent',dict(pid=778,created=7.)),
])
def test_release_rejects_wrong_identity_freeze_or_native_custody(tmp_path,monkeypatch,role,field,value):
    path=tmp_path/'release.json';path.write_text('{}');item=descriptor('plan')
    identity=dict(pid=777,created=7.)
    doc=dict(role=role,identity=identity,plan=item,parent=identity,windows_job_assigned=True,
             outside_transient_job=True,retained_handle_verified=True)
    doc[field]=value
    monkeypatch.setattr(q.old,'read',lambda p:doc)
    monkeypatch.setattr(q.old,'identity',lambda:identity)
    monkeypatch.setattr(q.old,'exact_alive',lambda ident:ident==identity)
    with pytest.raises(ValueError):launch.release_wait(path,item,role)
