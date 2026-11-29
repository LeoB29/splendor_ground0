"""Model-free negative tests for the additive main-freeze boundary."""
from copy import deepcopy
from types import SimpleNamespace
import json
import pytest
from . import freezer as f


@pytest.fixture
def evidence():
    recovery=dict(original_plan={'saved':'freeze'},raw_audit={'saved':'raw'},preservation={'saved':'preservation'})
    cases=[];proofs=[]
    for lane,index,ply,pending in f.audit.EXPECTED:
        case=dict(lane=lane,game_index=index,ply=ply,request_id=f'request-{pending:08d}',
            input={'saved':f'input{lane}'},before_sha256=f'before{lane}',dispatch_sha256=f'dispatch{lane}')
        cases.append(case)
        tail=['complete_result_before_worker_validation'] if lane==0 else []
        forensic=dict(status='passed',lossless=True,accepted_events=pending-2,
            events=pending-2+len(tail),failed_tail_events=tail,failed_request_preserved=True,
            failed_tail_is_not_an_accepted_decision=True,gzip_complete=False,partial_row_bytes=0,
            summary_present=False)
        proofs.append(dict(status='passed_interrupted_service_evidence',lane=lane,accepted_decisions=pending-2,
            links=list(range(pending-1)),pending_input=case['input'],forensic=forensic,
            old_clean_exit_claimed=False,old_end_ownership_snapshot_available=False,no_models_run=True))
    raw=dict(freeze=recovery['original_plan'],completed_games=944,accepted_pending_prefix_plies=92,cases=cases)
    services=dict(status='passed',original_plan=recovery['original_plan'],raw_audit=recovery['raw_audit'],
        preservation=recovery['preservation'],service_proofs=[{'saved':f'proof{n}'} for n in range(4)],
        accepted_decisions=8092,interrupted_requests=4,clean_old_service_exits_claimed=False,
        models_run=0,games_run=0,unaccepted_pending_forensic_events=1,
        pending_forensic_result_is_not_timed_or_accepted=True)
    services['unaccepted_pending_forensic_tail']=dict(lane=0,game_index=947,ply=13,
        request_id='request-00001953',event='complete_result_before_worker_validation',input=cases[0]['input'],
        before_sha256=cases[0]['before_sha256'],dispatch_sha256=cases[0]['dispatch_sha256'],
        full_service_proof=services['service_proofs'][0],accepted_clock_present=False,
        wire_response_present=False,accepted_decision=False,action_or_result_salvaged=False)
    return services,raw,recovery,proofs


def test_exact_tail_is_explicitly_unaccepted(evidence):
    f.validate_service_evidence(*evidence)


@pytest.mark.parametrize('field,value',[
    ('status','failed'),('accepted_decisions',8093),('interrupted_requests',3),
    ('clean_old_service_exits_claimed',True),('models_run',1),('games_run',1),
    ('unaccepted_pending_forensic_events',0),('pending_forensic_result_is_not_timed_or_accepted',False),
])
def test_service_population_and_lifecycle_cannot_change(evidence,field,value):
    evidence[0][field]=value
    with pytest.raises(ValueError):f.validate_service_evidence(*evidence)


@pytest.mark.parametrize('field,value',[
    ('lane',1),('game_index',944),('ply',14),('request_id','request-00001954'),
    ('input',{'different':'input'}),('before_sha256','changed'),('dispatch_sha256','changed'),
    ('full_service_proof',{'other':'proof'}),('accepted_clock_present',True),
    ('wire_response_present',True),('accepted_decision',True),('action_or_result_salvaged',True),
])
def test_pending_tail_cannot_be_replaced_or_salvaged(evidence,field,value):
    evidence[0]['unaccepted_pending_forensic_tail'][field]=value
    with pytest.raises(ValueError):f.validate_service_evidence(*evidence)


def test_second_lane_cannot_gain_unaccepted_tail(evidence):
    forensic=evidence[3][1]['forensic']
    forensic['events']+=1;forensic['failed_tail_events']=['complete_result_before_worker_validation']
    with pytest.raises(ValueError):f.validate_service_evidence(*evidence)


def test_lane0_tail_cannot_be_hidden(evidence):
    forensic=evidence[3][0]['forensic'];forensic['events']-=1;forensic['failed_tail_events']=[]
    with pytest.raises(ValueError):f.validate_service_evidence(*evidence)


@pytest.fixture
def freeze_boundary(tmp_path,monkeypatch):
    """Mock only this new helper's imported boundaries, never frozen modules."""
    real=f.c
    def save(path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x',encoding='utf-8') as stream:json.dump(value,stream)
        return real.artifact(path)
    prep=tmp_path/'prep';prep.mkdir();out=tmp_path/'out';out.mkdir()
    code_file=tmp_path/'qualified_runtime.py';code_file.write_text('# immutable runtime\n')
    code=[real.artifact(code_file)]
    test=save(prep/'runtime_tests.json',dict(status='passed',inputs=code))
    old=save(prep/'old_evidence.json',dict(status='passed'))
    qualified=dict(schema='qualification',phase='qualification',frozen_at='old',main_launch_authorized=False,
        tests=test,inputs=code+[test,old],worker_inputs=code,
        limits=dict(model_seconds=518400,total_seconds=691200),players=['unchanged'],
        schedule=['unchanged'],thresholds={'unchanged':True},recovery={'old':'qualification bindings'})
    qitem=save(prep/'qualification_freeze.json',qualified)
    completion=save(prep/'complete.json',{'status':'passed'})
    exited=save(prep/'exit.json',{'status':'passed'})
    close=dict(status='passed',qualification_plan=qitem,observer_actually_absent=True,
        exact_identities_absent=[dict(pid=101,created=1.25)],completion=completion,observed_launcher_exit=exited)
    save(prep/'qualification_closeout.json',close)
    supplement_file=tmp_path/'supplement_source.py';supplement_file.write_text('# supplementary source\n')
    supplement_item=real.artifact(supplement_file)
    recovery=dict(label='twice_amended_recovered_benchmark',service_audit=old,
        supplemental_service_evidence=dict(deep={'source':supplement_item}),pending_original_service_audit=True)
    calls=[];alive=set();count=[944]
    fake=SimpleNamespace(**{name:getattr(real,name) for name in
        ('require','read','resolve','artifact','nested_artifacts','verify')},
        PREP=prep,PLAN=out/'freeze.json',QUAL_PLAN=prep/'qualification_freeze.json',
        exact_alive=lambda ident:ident['pid'] in alive,now=lambda:'now',save=save)
    monkeypatch.setattr(f,'c',fake)
    monkeypatch.setattr(f,'source_inventory',lambda:deepcopy(code))
    monkeypatch.setattr(f,'supplemental_evidence_bindings',lambda:deepcopy(recovery))
    def contract(plan):
        calls.append('contract')
        for key in ('limits','players','schedule','thresholds'):
            assert plan[key]==qualified[key]
    def full_gate(plan,*,full_services=False):
        assert full_services is False
        assert not plan['recovery']['pending_original_service_audit']
        calls.append('full_original_evidence_gate')
        return dict(original_games=[None]*count[0])
    monkeypatch.setattr(f,'validate_contract',contract)
    monkeypatch.setattr(f,'verify_original_evidence',full_gate)
    return SimpleNamespace(c=fake,qualified=qualified,close=close,recovery=recovery,calls=calls,alive=alive,
        code=code,code_file=code_file,count=count,supplement_file=supplement_file,supplement_item=supplement_item)


def rewrite(path,value):
    path.write_text(json.dumps(value),encoding='utf-8')


def test_freeze_preserves_qualified_workers_science_and_recursive_provenance(freeze_boundary):
    b=freeze_boundary;receipt=f.freeze_main();plan=b.c.read(b.c.resolve(receipt))
    assert b.calls==['contract','full_original_evidence_gate']
    assert plan['worker_inputs']==b.qualified['worker_inputs']
    assert plan['limits']==b.qualified['limits'] and plan['players']==b.qualified['players']
    assert plan['recovery']['label']=='twice_amended_recovered_benchmark'
    assert b.supplement_item in plan['inputs'] and b.supplement_item not in plan['worker_inputs']
    assert plan['qualification_freeze']==b.c.artifact(b.c.QUAL_PLAN)
    assert b.c.read(b.c.QUAL_PLAN)==b.qualified


def test_freeze_is_single_use(freeze_boundary):
    f.freeze_main()
    with pytest.raises(ValueError,match='Single-use'):f.freeze_main()


def test_active_qualification_process_blocks_freeze(freeze_boundary):
    b=freeze_boundary;b.alive.add(101)
    with pytest.raises(ValueError,match='process remains'):f.freeze_main()
    assert not b.c.PLAN.exists() and b.calls==[]


@pytest.mark.parametrize('field,value',[('status','failed'),('observer_actually_absent',False),
    ('qualification_plan',{'wrong':'freeze'})])
def test_closeout_cannot_be_skipped_or_rebound(freeze_boundary,field,value):
    b=freeze_boundary;b.close[field]=value;rewrite(b.c.PREP/'qualification_closeout.json',b.close)
    with pytest.raises(ValueError,match='Qualification actual'):f.freeze_main()
    assert not b.c.PLAN.exists()


def test_runtime_test_source_mismatch_blocks_freeze(freeze_boundary):
    b=freeze_boundary;test=b.c.resolve(b.qualified['tests'])
    rewrite(test,dict(status='passed',inputs=[]))
    with pytest.raises(ValueError,match='Main sources'):f.freeze_main()
    assert not b.c.PLAN.exists()


def test_missing_completed_game_blocks_freeze(freeze_boundary):
    b=freeze_boundary;b.count[0]=943
    with pytest.raises(ValueError,match='completed games'):f.freeze_main()
    assert not b.c.PLAN.exists()


def test_changed_supplement_bytes_cannot_pass_final_verification(freeze_boundary):
    b=freeze_boundary;b.supplement_file.write_text('# changed after qualification\n')
    with pytest.raises(ValueError,match='Changed bound input'):f.freeze_main()
    assert not b.c.PLAN.exists()


def test_full_original_gate_failure_cannot_publish(freeze_boundary,monkeypatch):
    def reject(plan):raise ValueError('saved full preservation failed')
    monkeypatch.setattr(f,'verify_original_evidence',reject)
    with pytest.raises(ValueError,match='preservation failed'):f.freeze_main()
    assert not freeze_boundary.c.PLAN.exists()


@pytest.fixture
def supplement_boundary(tmp_path,monkeypatch,evidence):
    real=f.c;original_audit=f.audit
    prep=tmp_path/'prep';prep.mkdir()
    def put(relative,value):
        path=prep/relative;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value),encoding='utf-8');return real.artifact(path)
    fake=SimpleNamespace(**{name:getattr(real,name) for name in
        ('require','read','resolve','artifact','nested_artifacts','verify')},PREP=prep)
    monkeypatch.setattr(f,'c',fake)
    services,raw,recovery,proofs=deepcopy(evidence)
    inherited=dict(status='passed_qualified_checkpoint_reuse',blocks=[0,1],games_reused=800,
        whole_game_replays_reused=8,no_new_game_or_model=True,prior_root_clean_exit_claimed=False,
        stage_proofs=['stage0','stage1'],replay_proofs=['replay0','replay1'],looks=['look0','look1'])
    recovery['inherited_audit']=put('inherited_audit/result.json',inherited)
    recovery['raw_audit']=put('admission01/boundary_audit.json',raw)
    services['raw_audit']=recovery['raw_audit']
    services['service_proofs']=[put(f'original_services02/lane_{n}.json',p) for n,p in enumerate(proofs)]
    services['unaccepted_pending_forensic_tail']['full_service_proof']=services['service_proofs'][0]
    root=f.Path(f.__file__).resolve().parent
    source=real.artifact(root/'audit.py');test_source=real.artifact(root/'test_audit.py')
    tests=put('service_tail_qualification/result02.json',dict(source=source,test_source=test_source))
    review=put('reviews/service_tail_independent01.json',dict(source=source,test_source=test_source,
        blocking_findings=[],runtime_or_scientific_change=False))
    failed=put('original_services01/failure.json',dict(status='failed'))
    supplement=dict(tests=tests,independent_review=review,failed_attempt=failed,runtime_or_scientific_change=False)
    services.update(source=source,qualified_supplement=supplement,qualification=tests,
        independent_review=review,preserved_failed_attempt=failed)
    service_item=put('original_services02/audit.json',services)
    monkeypatch.setattr(f,'audit',SimpleNamespace(EXPECTED=original_audit.EXPECTED,
        validate_forensic_boundary=original_audit.validate_forensic_boundary,
        qualified_supplement=lambda boundary:deepcopy(supplement)))
    def bindings(*,require_services):
        assert require_services is False
        return deepcopy(recovery)
    monkeypatch.setattr(f,'evidence_bindings',bindings)
    monkeypatch.setattr(f,'qualified_freezer',lambda:dict(qualified=True))
    return SimpleNamespace(c=fake,put=put,recovery=recovery,services=services,service_item=service_item,
        supplement=supplement,source=source,failed=failed,inherited=inherited)


def test_supplement_swaps_only_service_binding_and_adds_provenance(supplement_boundary):
    b=supplement_boundary;result=f.supplemental_evidence_bindings()
    assert result['service_audit']==b.service_item
    for key,value in b.recovery.items():assert result[key]==value
    assert b.failed in list(b.c.nested_artifacts(result))
    assert result['supplemental_service_evidence']['qualified_worker_inputs_unchanged'] is True


def test_missing_inherited_audit_blocks_supplement(supplement_boundary):
    b=supplement_boundary;b.recovery['inherited_audit']=None
    with pytest.raises(ValueError,match='prior-checkpoint'):f.supplemental_evidence_bindings()


def test_failed_inherited_audit_blocks_supplement(supplement_boundary):
    b=supplement_boundary;b.recovery['inherited_audit']=b.put('inherited_audit/result.json',{'status':'failed'})
    with pytest.raises(ValueError,match='completed checkpoints'):f.supplemental_evidence_bindings()


@pytest.mark.parametrize('field,value',[('status','passed'),('games_reused',799),
    ('whole_game_replays_reused',7),('blocks',[0]),('looks',['look0']),
    ('prior_root_clean_exit_claimed',True),('no_new_game_or_model',False)])
def test_exact_inherited_qualified_reuse_contract_cannot_be_weakened(supplement_boundary,field,value):
    b=supplement_boundary;b.inherited[field]=value
    b.recovery['inherited_audit']=b.put('inherited_audit/result.json',b.inherited)
    with pytest.raises(ValueError):f.supplemental_evidence_bindings()


@pytest.mark.parametrize('field,value',[('status','failed'),('source',{'wrong':'auditor'}),
    ('preserved_failed_attempt',{'wrong':'failure'}),('qualification',{'wrong':'tests'})])
def test_failed_or_unqualified_service_cannot_replace_saved_failure(supplement_boundary,field,value):
    b=supplement_boundary;b.services[field]=value;b.put('original_services02/audit.json',b.services)
    with pytest.raises(ValueError):f.supplemental_evidence_bindings()


@pytest.fixture
def freezer_qualification(tmp_path,monkeypatch):
    real=f.c;inputs=f.supplement_sources();prep=tmp_path/'prep';prep.mkdir()
    def put(relative,value):
        path=prep/relative;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value),encoding='utf-8');return real.artifact(path)
    fake=SimpleNamespace(**{name:getattr(real,name) for name in
        ('require','read','resolve','artifact','nested_artifacts','verify')},PREP=prep)
    monkeypatch.setattr(f,'c',fake)
    test=dict(status='passed',exit_code=0,failed=0,skipped=0,passed=40,inputs=inputs,models_run=0,games_run=0)
    item=put('service_tail_freezer_tests/result02.json',test)
    review=dict(status='approved',blocking_findings=[],inputs=inputs,tests=item)
    put('reviews/service_tail_freezer_independent01.json',review)
    return SimpleNamespace(put=put,test=test,review=review,inputs=inputs)


def test_source_bound_freezer_qualification_is_required(freezer_qualification):
    result=f.qualified_freezer()
    assert result['inputs']==freezer_qualification.inputs
    assert result['runtime_or_scientific_change'] is False


@pytest.mark.parametrize('field,value',[('status','failed'),('inputs',[]),('failed',1),('skipped',1),('models_run',1)])
def test_freezer_failed_or_changed_tests_rejected(freezer_qualification,field,value):
    b=freezer_qualification;b.test[field]=value
    b.put('service_tail_freezer_tests/result02.json',b.test)
    with pytest.raises(ValueError,match='freezer negative'):f.qualified_freezer()


@pytest.mark.parametrize('field,value',[('status','pending'),('inputs',[]),('blocking_findings',['gap']),('tests',{'wrong':'test'})])
def test_freezer_missing_or_stale_independent_review_rejected(freezer_qualification,field,value):
    b=freezer_qualification;b.review[field]=value
    b.put('reviews/service_tail_freezer_independent01.json',b.review)
    with pytest.raises(ValueError,match='Independent review'):f.qualified_freezer()
