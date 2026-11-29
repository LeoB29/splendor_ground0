"""Real SQLite coordinator + corrected-rule transition fixtures; no model runs."""
from copy import deepcopy
from pathlib import Path
import time
import pytest
from tools.splendorust_future_pause_20261122 import verifier as v, receipts as r
from tools.splendorust_future_pause_20261122.coordinator import Coordinator
from tools.future_training_rules_20261021 import verify_runtime_sources
from tools.external_strength_screen_20261018 import rules


def fixture_run(base, monkeypatch, *, forfeit=False, late=False, internal=False, cleanup_mutation=None,
                packet_mutation=None, outer_mutation=None):
    monkeypatch.setattr(v,'ROOT',base)
    root=base/'run';root.mkdir();folder=root/'epoch_0000';lane=folder/'lane_0';service=lane/'service'
    service.mkdir(parents=True)
    worker=dict(pid=2147483001,created=1.0);svc=dict(pid=2147483002,created=1.0)
    native=[dict(pid=2147483004,created=1.0)] if internal else [];owned=[svc,*native]
    guard=verify_runtime_sources();state=rules.CorrectedEnv(seed=1701).initial_state();before=rules.serialize_snapshot(state)
    now=time.time();allowance=.01 if forfeit else 120
    backend='ef8a512' if internal else 'legal_fixture'
    plan=dict(science=dict(initials=[before],qualification_only=True,scientific_games=0,training_targets=0,backend=backend),
        scope=dict(run_id='verifier-fixture',model_deadline_utc=now+1000,total_deadline_utc=now+2000,models=[]))
    def save(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((r.canonical(value)+'\n').encode())
        return r.artifact(base,path.relative_to(base).as_posix())
    if internal:
        profile=dict(synthetic_unit_fixture=True)
        plan['scope']['models']=[save(root/'model_profile.json',profile)]
        save(service/'profile.json',profile)
    plan_item=save(root/'plan.json',plan)
    initial=dict(game_id='fixture_game_0',next_ply=0,state=before,lease=dict(run_id='verifier-fixture',lane=0,ordinal=0))
    coord=Coordinator.create(root/'coordinator.sqlite',lanes={0:initial},model_deadline_utc=now+1000,total_deadline_utc=now+2000,
        decision_seconds=allowance,internal_seconds=allowance,provenance=dict(plan=plan_item))
    start=coord.lane_snapshot(0);save(lane/'start.json',start)
    save(folder/'owner.json',dict(identity=dict(pid=2147483003,created=1.0),plan=plan_item,epoch=0))
    save(lane/'runtime_sources.json',dict(identity=worker,sources=guard))
    save(service/'runtime_sources.json',dict(identity=svc,sources=guard))
    save(service/'ready.json',dict(status='ready',identity=svc,native=native,backend=backend))
    token=coord.try_dispatch(0,epoch=0,game_id='fixture_game_0',ply=0,before_sha256=v.digest(before),owner=worker)
    dispatch=save(lane/'dispatches/p0000.json',dict(token=token,before=before))
    legal=rules.CorrectedEnv().legal_actions(state);action=legal[0];after=rules.serialize_snapshot(rules.CorrectedEnv().step(state,action))
    response=dict(action=rules.serialize_action(action),diagnostics={},research=[],before_sha256=v.digest(before),
                  legal_sha256=v.digest([rules.serialize_action(a) for a in legal]))
    if forfeit:
        time.sleep(.02);mono=time.monotonic();utc=time.time()
        packet=dict(status='ok',token_id=token['token_id'],result=response) if late else None
        kind='internal_deadline' if internal else 'external_deadline'
        if internal:packet=dict(status='internal_deadline',token_id=token['token_id'],marker='VARIABILITY_INTERNAL_DEADLINE',
            detail='VARIABILITY_INTERNAL_DEADLINE: synthetic unit marker',observed_monotonic=mono,observed_utc=utc)
        if packet_mutation:packet_mutation(packet)
        late_source=save(service/'responses/00000001.json',dict(packet=packet,received_monotonic=mono,received_utc=utc)) if late else None
        deadline=save(service/('internal_deadline.json' if internal else 'deadline.json'),dict(token=token,observed_monotonic=mono,observed_utc=utc,kind=kind,
            late_packet=packet,late_source=late_source,no_retry=True))
        receipt=dict(token_id=token['token_id'],kind=kind,status='timeout',accepted=False,deadline_proved=True,
            observed_utc=utc,observed_monotonic=mono,source=deadline)
        outcome=dict(reason='timeout_forfeit',no_retry=True,losing_seat=before['state']['current_player'])
        record=save(lane/'forfeits/p0000.json',dict(kind='forfeit',token=token,receipt=receipt,outcome=outcome,dispatch=dispatch))
        coord.record_forfeit(token['token_id'],receipt=receipt,outcome=outcome)
        cleanup=dict(status='passed_expected_deadline_retirement',actual_exit_confirmed=True,all_identities_absent=True,
            identities=owned,exit_codes=[1]*len(owned),cleanup_errors=[],deadline_token_id=token['token_id'],clean_exit_claimed=False,
            deadline_receipt_sha256=v.digest(receipt))
    else:
        mono=time.monotonic();utc=time.time()
        raw=save(service/'responses/00000001.json',dict(packet=dict(status='ok',token_id=token['token_id'],result=response),
            received_monotonic=mono,received_utc=utc))
        clock=dict(token_id=token['token_id'],status='ok',accepted=True,received_utc=utc,received_monotonic=mono,
            response_sha256=v.digest(response),source=raw)
        binding=coord.record_response(token['token_id'],response_sha256=v.digest(response),receipt=clock)
        transition=dict(token_id=token['token_id'],before_sha256=v.digest(before),after_sha256=v.digest(after),
            response_sha256=v.digest(response),next_ply=1)
        record=save(lane/'transitions/p0000.json',dict(transition=transition,after=after,result=response,clock=clock,dispatch=dispatch))
        coord.commit_transition(token['token_id'],receipt_sha256=binding['sha256'],state=after,transition=dict(transition,source=record),terminal=False)
        cleanup=dict(status='passed',actual_exit_confirmed=True,all_identities_absent=True,identities=owned,exit_codes=[0]*len(owned),cleanup_errors=[])
    cleanup.update(ownership_method=v.ownership.METHOD,observed_owned_identities=owned,
        job_membership_observations=[dict(identity=who,method=v.ownership.METHOD,creation_filetime=116444736010000000,
            retained_job_handle=123,kernel_membership=True,live_handle_checked=True) for who in owned],
        actual_job_empty=True,job_accounting=dict(total=len(owned),active=0,terminated=int(forfeit)*len(owned)),
        all_job_members_accounted=True,forced_retirement=forfeit,clean_exit_claimed=not forfeit)
    if cleanup_mutation:cleanup_mutation(cleanup)
    coord.request_pause('test-pause','qualification fixture')
    end=coord.lane_snapshot(0)
    custody=save(lane/'custody.json',dict(identity=worker,start=r.artifact(base,(lane/'start.json').relative_to(base).as_posix()),
        records=[record],head=end['head']))
    lane_cp=coord.checkpoint_lane(0,epoch=0,expected_head=end['head'],custody=custody)
    save(service/'actual_exit.json',cleanup)
    save(lane/'result.json',dict(status='drained',identity=worker,lane=0,epoch=0,checkpoint=lane_cp,cleanup=cleanup,records=[record],custody=custody))
    outer=dict(cleanup,identities=[*cleanup['identities'],worker],exit_codes=[*cleanup['exit_codes'],0],outer_job_empty_before_close=True,
        outer_job_accounting=dict(total=len(cleanup['identities'])+1,active=0,terminated=int(forfeit)),worker_identity=worker)
    if outer_mutation:outer_mutation(outer)
    save(lane/'outer_cleanup.json',outer)
    coord.acknowledge_cleanup(0,epoch=0,checkpoint_sha256=lane_cp['sha256'],cleanup_receipt=outer)
    cp=coord.finalize_pause();cp_item=save(folder/'checkpoint.json',cp)
    save(folder/'execution.json',dict(status='paused',checkpoint=cp_item,epoch=0,all_actual_exits=True,original_deadlines_unchanged=True))
    return dict(root=root,plan=plan,coord=coord,folder=folder,lane=lane,service=service,save=save,token=token,record=record)


def audit(f,**kw):
    return v.audit_epoch(f['root'],f['plan'],f['coord'],0,dict(games=[],decisions=[],replays=[]),**kw)


def test_real_corrected_transition_and_sqlite_custody(tmp_path,monkeypatch):
    f=fixture_run(tmp_path,monkeypatch);proof=audit(f)
    assert proof['ordered_ids']['decisions']==[f['token']['token_id']]
    assert proof['ordered_ids']['replays']==[] and proof['scientific_replays_performed']==0
    assert proof['independently_checked_transitions']==1 and proof['scientific_acceptance'] is False
    assert len({x['path'] for x in proof['archive']})==len(proof['archive'])


@pytest.mark.parametrize('late',[False,True])
def test_real_deadline_forfeit_preserved_without_replay(tmp_path,monkeypatch,late):
    f=fixture_run(tmp_path,monkeypatch,forfeit=True,late=late);proof=audit(f)
    assert proof['forfeited_decisions']==[f['token']['token_id']]
    assert proof['independently_checked_transitions']==0 and proof['ordered_ids']['replays']==[]
    assert proof['forfeits_replayed'] is False


@pytest.mark.parametrize('target',['dispatches','transitions','responses','forfeits'])
def test_orphan_new_record_cannot_be_hidden_by_dedup(tmp_path,monkeypatch,target):
    f=fixture_run(tmp_path,monkeypatch);directory=f['service']/target if target=='responses' else f['lane']/target
    f['save'](directory/'orphan.json',{})
    with pytest.raises(ValueError):audit(f)


@pytest.mark.parametrize('target,field,value',[
 ('start.json','next_ply',1),('start.json','head','0'*64),
 ('result.json','identity',dict(pid=2147483004,created=1.0)),
 ('service/actual_exit.json','identities',[]),('runtime_sources.json','sources',{}),
 ('service/ready.json','backend','other'),('custody.json','records',[]),
])
def test_saved_boundary_custody_mutations_rejected(tmp_path,monkeypatch,target,field,value):
    import json
    f=fixture_run(tmp_path,monkeypatch);path=f['lane']/target;data=json.loads(path.read_text());data[field]=value;f['save'](path,data)
    with pytest.raises(ValueError):audit(f)


def test_authoritative_db_response_mismatch_rejected(tmp_path,monkeypatch):
    f=fixture_run(tmp_path,monkeypatch)
    with f['coord']._db(True) as db:
        d=f['coord']._decision(db,f['token']['token_id']);d['response']['receipt']['received_utc']+=1;f['coord']._put_decision(db,d)
    with pytest.raises(ValueError):audit(f)


@pytest.mark.parametrize('field,value',[('owner',dict(pid=9,created=1.0)),('deadline_utc',9999999999),('lane',2),('epoch',3)])
def test_dispatch_must_match_authoritative_db(tmp_path,monkeypatch,field,value):
    f=fixture_run(tmp_path,monkeypatch)
    with f['coord']._db(True) as db:
        d=f['coord']._decision(db,f['token']['token_id']);d[field]=value;f['coord']._put_decision(db,d)
    with pytest.raises(ValueError):audit(f)


def test_alive_cleanup_identity_rejected(tmp_path,monkeypatch):
    f=fixture_run(tmp_path,monkeypatch);monkeypatch.setattr(v,'absent',lambda _:False)
    with pytest.raises(ValueError):audit(f)


def test_missing_prior_checkpoint_for_nonzero_epoch_rejected(tmp_path,monkeypatch):
    f=fixture_run(tmp_path,monkeypatch)
    with pytest.raises(ValueError):v.audit_epoch(f['root'],f['plan'],f['coord'],1,dict(games=[],decisions=[],replays=[]))


def test_false_scientific_scope_rejected(tmp_path,monkeypatch):
    f=fixture_run(tmp_path,monkeypatch);f['plan']['science']['qualification_only']=False
    with pytest.raises(ValueError):audit(f)


def second_epoch(f):
    import json
    coord=f['coord'];base=f['root'].parent;save=f['save'];oldcp=json.loads((f['folder']/'checkpoint.json').read_text())
    prior=audit(f)['ordered_ids']
    coord.resume(checkpoint_id=oldcp['checkpoint_id'],checkpoint_sha256=oldcp['checkpoint_sha256'],handoff_id='resume-fixture',requester=dict(explicit_resume=True))
    folder=f['root']/'epoch_0001';lane=folder/'lane_0';service=lane/'service';service.mkdir(parents=True)
    start=coord.lane_snapshot(0);save(lane/'start.json',start)
    worker=dict(pid=2147483001,created=1.0)
    for name in ('runtime_sources.json','service/runtime_sources.json','service/ready.json','service/actual_exit.json'):
        save(lane/name,json.loads((f['lane']/name).read_text()))
    save(folder/'owner.json',dict(identity=dict(pid=2147483003,created=1.0),plan=r.artifact(base,(f['root']/'plan.json').relative_to(base).as_posix()),epoch=1))
    token=coord.try_dispatch(0,epoch=1,game_id=start['game_id'],ply=start['next_ply'],before_sha256=v.digest(start['state']),owner=worker)
    dispatch=save(lane/'dispatches/p0001.json',dict(token=token,before=start['state']))
    state=rules.deserialize_snapshot(start['state']);legal=rules.CorrectedEnv().legal_actions(state);action=legal[0]
    after=rules.serialize_snapshot(rules.CorrectedEnv().step(state,action))
    response=dict(action=rules.serialize_action(action),diagnostics={},research=[],before_sha256=v.digest(start['state']),legal_sha256=v.digest([rules.serialize_action(a) for a in legal]))
    mono=time.monotonic();utc=time.time();raw=save(service/'responses/00000001.json',dict(packet=dict(status='ok',token_id=token['token_id'],result=response),received_monotonic=mono,received_utc=utc))
    clock=dict(token_id=token['token_id'],status='ok',accepted=True,received_utc=utc,received_monotonic=mono,response_sha256=v.digest(response),source=raw)
    response_binding=coord.record_response(token['token_id'],response_sha256=v.digest(response),receipt=clock)
    transition=dict(token_id=token['token_id'],before_sha256=v.digest(start['state']),after_sha256=v.digest(after),response_sha256=v.digest(response),next_ply=2)
    record=save(lane/'transitions/p0001.json',dict(transition=transition,after=after,result=response,clock=clock,dispatch=dispatch))
    coord.commit_transition(token['token_id'],receipt_sha256=response_binding['sha256'],state=after,transition=dict(transition,source=record),terminal=False)
    coord.request_pause('pause2','second epoch fixture');end=coord.lane_snapshot(0)
    custody=save(lane/'custody.json',dict(identity=worker,start=r.artifact(base,(lane/'start.json').relative_to(base).as_posix()),records=[record],head=end['head']))
    lane_cp=coord.checkpoint_lane(0,epoch=1,expected_head=end['head'],custody=custody)
    cleanup=json.loads((service/'actual_exit.json').read_text())
    save(lane/'result.json',dict(status='drained',identity=worker,lane=0,epoch=1,checkpoint=lane_cp,cleanup=cleanup,records=[record],custody=custody))
    outer=dict(cleanup,identities=[*cleanup['identities'],worker],exit_codes=[*cleanup['exit_codes'],0],outer_job_empty_before_close=True,
        outer_job_accounting=dict(total=len(cleanup['identities'])+1,active=0,terminated=0),worker_identity=worker)
    save(lane/'outer_cleanup.json',outer)
    coord.acknowledge_cleanup(0,epoch=1,checkpoint_sha256=lane_cp['sha256'],cleanup_receipt=outer)
    cp=coord.finalize_pause();item=save(folder/'checkpoint.json',cp)
    save(folder/'execution.json',dict(status='paused',checkpoint=item,epoch=1,all_actual_exits=True,original_deadlines_unchanged=True))
    return prior,oldcp,token


def test_two_epoch_prior_reuse_has_only_new_archive(tmp_path,monkeypatch):
    f=fixture_run(tmp_path,monkeypatch);prior,cp,token=second_epoch(f)
    proof=v.audit_epoch(f['root'],f['plan'],f['coord'],1,prior,cp)
    assert proof['ordered_ids']['decisions']==prior['decisions']+[token['token_id']]
    assert proof['ordered_ids']['replays']==[]
    assert all('/epoch_0001/' in x['path'] for x in proof['archive'])


def test_second_epoch_cannot_replace_prior_authority(tmp_path,monkeypatch):
    f=fixture_run(tmp_path,monkeypatch);prior,cp,token=second_epoch(f)
    cp=deepcopy(cp);cp['body']['lanes'][0]['lease']['ordinal']=99;cp['checkpoint_sha256']=v.digest(cp['body'])
    with pytest.raises(ValueError):v.audit_epoch(f['root'],f['plan'],f['coord'],1,prior,cp)


def test_second_epoch_cannot_drop_previously_verified_decision(tmp_path,monkeypatch):
    f=fixture_run(tmp_path,monkeypatch);prior,cp,token=second_epoch(f);prior['decisions']=[]
    with pytest.raises(ValueError):v.audit_epoch(f['root'],f['plan'],f['coord'],1,prior,cp)


@pytest.mark.parametrize('relative',['failure.json','lane_0/failure.json','lane_0/service/failure.json'])
def test_failure_marker_prevents_successful_sealing(tmp_path,monkeypatch,relative):
    f=fixture_run(tmp_path,monkeypatch);f['save'](f['folder']/relative,dict(status='failed'))
    with pytest.raises(ValueError):audit(f)


def test_expected_deadline_can_preserve_service_failure_marker(tmp_path,monkeypatch):
    f=fixture_run(tmp_path,monkeypatch,forfeit=True);f['save'](f['service']/'failure.json',dict(error='Deadline interruption evidence'))
    assert audit(f)['forfeited_decisions']==[f['token']['token_id']]


def test_original_total_deadline_rechecked_during_audit(tmp_path,monkeypatch):
    from types import SimpleNamespace
    f=fixture_run(tmp_path,monkeypatch);limit=f['plan']['scope']['total_deadline_utc'];calls=[]
    def clock():
        calls.append(1);return limit-1 if len(calls)<5 else limit+1
    monkeypatch.setattr(v,'time',SimpleNamespace(time=clock))
    with pytest.raises(ValueError,match='Original total verification deadline'):audit(f)


@pytest.mark.parametrize('mutation',[
 lambda x:x['job_accounting'].__setitem__('active',1),
 lambda x:x['job_accounting'].__setitem__('total',2),
 lambda x:x.__setitem__('all_job_members_accounted',False),
 lambda x:x.__setitem__('actual_job_empty',False),
 lambda x:x['job_membership_observations'][0].__setitem__('kernel_membership',False),
 lambda x:x.__setitem__('clean_exit_claimed',False),
])
def test_job_custody_is_independently_authenticated(tmp_path,monkeypatch,mutation):
    f=fixture_run(tmp_path,monkeypatch,cleanup_mutation=mutation)
    with pytest.raises(ValueError):audit(f)


def test_deadline_retirement_cannot_be_disguised_as_clean(tmp_path,monkeypatch):
    f=fixture_run(tmp_path,monkeypatch,forfeit=True,cleanup_mutation=lambda x:x.__setitem__('forced_retirement',False))
    with pytest.raises(ValueError):audit(f)


def test_exact_internal_marker_has_no_replay(tmp_path,monkeypatch):
    f=fixture_run(tmp_path,monkeypatch,forfeit=True,late=True,internal=True)
    proof=audit(f)
    assert proof['forfeited_decisions']==[f['token']['token_id']]
    assert proof['ordered_ids']['replays']==[] and proof['independently_checked_transitions']==0


@pytest.mark.parametrize('field,value',[
 ('status','error'),('marker','GENERIC_TIMEOUT'),('detail','EOF'),
 ('observed_monotonic',0),('observed_utc',0),
])
def test_internal_deadline_requires_exact_timely_marker(tmp_path,monkeypatch,field,value):
    f=fixture_run(tmp_path,monkeypatch,forfeit=True,late=True,internal=True,packet_mutation=lambda p:p.__setitem__(field,value))
    with pytest.raises(ValueError):audit(f)


@pytest.mark.parametrize('mutation',[
 lambda x:x.__setitem__('outer_job_empty_before_close',False),
 lambda x:x['outer_job_accounting'].__setitem__('total',999),
 lambda x:x['outer_job_accounting'].__setitem__('active',1),
 lambda x:x.__setitem__('worker_identity',dict(pid=999,created=1.0)),
])
def test_outer_job_proof_required_before_clean_pause(tmp_path,monkeypatch,mutation):
    f=fixture_run(tmp_path,monkeypatch,outer_mutation=mutation)
    with pytest.raises(ValueError):audit(f)


def test_original_study_cutoff_is_not_a_move_loss(tmp_path,monkeypatch):
    f=fixture_run(tmp_path,monkeypatch,forfeit=True)
    f['save'](f['service']/'original_cutoff.json',dict(genuine_deadline_forfeit=False))
    with pytest.raises(ValueError):audit(f)
