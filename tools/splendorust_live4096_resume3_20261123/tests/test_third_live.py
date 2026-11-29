"""Model-free saved-boundary and durable-retry regression qualification.

Fixture plans/owners are explicitly synthetic and live only under preparation.
No original failed decision executes and no learned model is loaded.
"""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack,contextmanager
import argparse,json,time,unittest,uuid
from tools.splendorust_live4096_resume3_20261123 import common as c
from tools.future_training_rules_20261021 import verify_runtime_sources
verify_runtime_sources()
from tools.splendorust_live4096_resume3_20261123.live import arena,recovery_game as r,verifier,schedule,recovery_queue


def plan_fixture():
    plan=c.read(c.ORIGINAL_OUT/'freeze.json')
    plan['recovery']={k:c.artifact(v) for k,v in dict(original_plan=c.ORIGINAL_OUT/'freeze.json',
        proposal=c.PREP/'amendment_proposal.json',
        raw_audit=c.PREP/'boundary/boundary01.json',
        authorization=c.PREP/'four_new_move_authorization.json').items()}
    return plan


@contextmanager
def token_fixture(plan,spec,prefix):
    # Each fixture keeps its intentional failure and consumption records.
    out=c.PREP/'recovery_game_fixtures'/('fixture_'+uuid.uuid4().hex)
    out.mkdir(parents=True,exist_ok=False);case=prefix['proof']['case'];plan=deepcopy(plan)
    folder=out/f"blocks/b03/lane_{case['lane']}/worker/arena/games/g{case['game_index']:04d}"
    worker=folder.parents[2];worker.mkdir(parents=True);(worker/'arena').mkdir()
    with ExitStack() as stack:
        stack.enter_context(patch.object(c,'OUT',out));stack.enter_context(patch.object(c,'PLAN',out/'freeze.json'))
        c.save(c.PLAN,plan);origin=time.monotonic()-(time.time()-r.admission.ORIGIN);ident=c.identity()
        claim=dict(identity=ident,unix_origin=r.admission.ORIGIN,monotonic_origin=origin)
        c.save(out/'claim.json',claim)
        queue_item=recovery_queue.prepare(out/'blocks/b03/queue')
        leased,_=recovery_queue.lease(queue_item,case['lane'])
        c.require(leased==spec,'Fixture consumes the exact prospective pinned lease')
        owner=dict(identity=ident,plan=c.artifact(c.PLAN),claim=c.artifact(out/'claim.json'),
            windows_job_assigned=True,request=dict(lane=case['lane'],kind='recovered_lane',mode='recovered_lane',queue=queue_item),unix_origin=r.admission.ORIGIN,
            unix_deadline=r.admission.ORIGIN+144*3600,monotonic_origin=origin,monotonic_deadline=origin+144*3600)
        c.save(worker.parent/'owner.json',owner)
        c.save(worker/'arena/controller.json',dict(identity=ident,plan_sha256=c.digest(plan)))
        yield folder,plan,owner


class ThirdRecoveryGameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=plan_fixture();cls.specs={s['game_index']:s for s in schedule.stage_specs('main',3)}
        cls.prefixes={i:r.load_prefix(cls.plan,cls.specs[i],r.case_for_spec(cls.plan,cls.specs[i]))
                      for i in (1545,1544,1543,1542)}

    def test_all_four_actual_saved_prefixes(self):
        self.assertEqual(sum(p['plies'] for p in self.prefixes.values()),104)
        self.assertEqual(sum(len(p['decision_sources']) for p in self.prefixes.values()),104)
        for prefix in self.prefixes.values():
            self.assertFalse(prefix['before']['state']['terminal'])
            self.assertEqual(prefix['pending_dispatch']['kind'],'dispatch')
            self.assertEqual(prefix['before'],prefix['pending_dispatch']['data']['before'])
            self.assertEqual(c.artifact(c.resolve(prefix['proof']['original_journal'])),prefix['proof']['original_journal'])

    def test_wrong_case_or_completed_game_rejected(self):
        case=deepcopy(self.prefixes[1542]['proof']['case']);case['ply']+=1
        with self.assertRaises(ValueError):r.load_prefix(self.plan,self.specs[1542],case)
        with self.assertRaises(ValueError):r.load_prefix(self.plan,self.specs[1200],self.prefixes[1542]['proof']['case'])

    def test_changed_saved_transition_rejected_independently(self):
        spec=self.specs[1542];case=self.prefixes[1542]['proof']['case']
        rows=list(r.old_verifier.journal_rows(case['journal']))
        rows[2]['data']['after']['state']['current_player']=rows[0]['data']['seat']
        # Deliberately bypass hash-reader here to test the independent ledger check.
        with patch.object(r.old_verifier,'journal_rows',return_value=iter(rows)):
            with self.assertRaisesRegex(ValueError,'Independent original transition'):
                r.load_prefix(self.plan,spec,case)

    def test_missing_permission_rejects(self):
        bad=deepcopy(self.plan);bad['recovery']['authorization']=bad['recovery']['proposal']
        with self.assertRaises(ValueError):r.case_for_spec(bad,self.specs[1542])

    def test_prior_exception_and_changed_science_do_not_authorize_third_retry(self):
        old=c.read(c.ORIGINAL_OUT/'freeze.json')
        bad=deepcopy(self.plan);bad['recovery']['authorization']=old['recovery']['authorization']
        with self.assertRaises(ValueError):r.documents(bad)
        bad=deepcopy(self.plan);bad['limits']['model_seconds']+=1
        with self.assertRaises(ValueError):r.documents(bad)
        bad=deepcopy(self.plan);bad['designated_candidate']='parent'
        with self.assertRaises(ValueError):r.documents(bad)

    def test_preserved_first_recovery_and_original_game_remain_verifiable(self):
        for root,index,block in ((c.FIRST_OUT,0,'b00'),(c.ORIGINAL_OUT,1200,'b03')):
            matches=list((root/'blocks'/block).glob(f'lane_*/worker/arena/games/g{index:04d}/result.json'))
            self.assertEqual(len(matches),1)
            ending=c.read(matches[0]);result=verifier.verify_game(matches[0].parent,self.plan,ending['spec'])
            self.assertTrue(result['preserved_original_game'])
            self.assertEqual(result['new_decision_sources'],[])
            self.assertEqual(result['prefix_decision_sources'],result['decision_sources'])
            self.assertEqual(result['preserved_prefix_plies'],ending['plies'])

    def test_retry_token_is_exclusive_and_bound_to_actual_lane(self):
        spec=self.specs[1542];prefix=self.prefixes[1542]
        with token_fixture(self.plan,spec,prefix) as (folder,plan,owner):
            item=r.consume_retry(folder,plan,spec,prefix);value=verifier.read_bound(item)
            self.assertTrue(value['consumed_before_dispatch']);self.assertFalse(value['reusable_after_failure'])
            self.assertEqual(value['before_sha256'],c.digest(prefix['before']))
            with self.assertRaises(ValueError):r.consume_retry(folder,plan,spec,prefix)
            with self.assertRaises(ValueError):r.consume_retry(folder.with_name('g1545'),plan,spec,prefix)

    def test_consumption_precedes_dispatch_and_failed_call_spends_it(self):
        spec=self.specs[1542];prefix=self.prefixes[1542];case=prefix['proof']['case'];calls=[]
        class IntendedFailure(RuntimeError):pass
        with token_fixture(self.plan,spec,prefix) as (folder,plan,owner):
            def fake_call(observer,pool,*,context):
                self.assertTrue(r.token_path(case).exists());calls.append(context)
                self.assertEqual(observer,prefix['pending_dispatch']['data']['observer'])
                self.assertEqual(context['ply'],46)
                raise IntendedFailure('Model-free fixture: call boundary reached, no inference executed')
            with self.assertRaises(IntendedFailure):
                arena.play_game(folder,plan,spec,fake_call,lambda:None,recovery_case=case)
            self.assertEqual(len(calls),1)
            rows=list(verifier.journal_rows(c.artifact(folder/'events.jsonl.gz')))
            self.assertEqual(len(rows),1);self.assertEqual(rows[0]['data']['attempt'],2)
            token=rows[0]['data']['retry_token'];r.verify_retry(folder,plan,spec,prefix,token,rows[0])
            self.assertTrue((folder/'failure.json').exists())
            with self.assertRaises(ValueError):r.consume_retry(folder,plan,spec,prefix)

    def test_token_rejects_wrong_attempt_source_and_clock(self):
        spec=self.specs[1542];prefix=self.prefixes[1542]
        with token_fixture(self.plan,spec,prefix) as (folder,plan,owner):
            item=r.consume_retry(folder,plan,spec,prefix)
            dispatch=dict(data=dict(attempt=2,ply=46,retry_token=item,
                original_dispatch_sha256=prefix['proof']['original_dispatch_sha256'],identity=c.identity(),
                dispatched_monotonic_ns=time.perf_counter_ns()))
            r.verify_retry(folder,plan,spec,prefix,item,dispatch)
            bad=deepcopy(dispatch);bad['data']['attempt']=3
            with self.assertRaises(ValueError):r.verify_retry(folder,plan,spec,prefix,item,bad)
            with self.assertRaises(ValueError):r.verify_retry(folder,plan,spec,prefix,item,dispatch,source=dict(path='unlisted.json'))
            expected,_=r._token_expected(folder,plan,spec,prefix);badvalue=verifier.read_bound(item)
            badvalue['unix_time']=owner['unix_deadline']
            with self.assertRaises(ValueError):r.validate_token_value(badvalue,expected,owner)

    def test_qualification_cannot_consume_main_retry(self):
        spec=self.specs[1542];prefix=self.prefixes[1542]
        with token_fixture(self.plan,spec,prefix) as (folder,plan,owner):
            plan['phase']='qualification'
            with self.assertRaises(ValueError):r.consume_retry(folder,plan,spec,prefix)

    def test_no_fresh_route_for_interrupted_game(self):
        spec=self.specs[1542];prefix=self.prefixes[1542]
        with token_fixture(self.plan,spec,prefix) as (folder,plan,owner):
            with self.assertRaises(ValueError):arena.play_game(folder,plan,spec,lambda *a:None,lambda:None)
            self.assertFalse(r.token_path(prefix['proof']['case']).exists())

    def test_full_mixed_journal_keeps_prefix_and_records_retry_timeout_loss(self):
        spec=self.specs[1542];prefix=self.prefixes[1542];case=prefix['proof']['case']
        with token_fixture(self.plan,spec,prefix) as (folder,plan,owner):
            def fixture_timeout(observer,pool,*,context):
                # Synthetic clock only, explicitly confined to this model-free fixture.
                old=c.read(c.resolve(prefix['replay_candidates'][-1]['source']))
                clock=dict(old,result=None,request_id='request-00000002',status='timeout',accepted=False,
                    receipt_elapsed_seconds=None,received_before_deadline=False,elapsed_seconds=120.,
                    detail='Synthetic qualification fixture; no real model request')
                path=folder.parents[2]/'live/services/life_0000/transport/request-00000002.json'
                return dict(clock=clock,source=c.save(path,clock))
            result=arena.play_game(folder,plan,spec,fixture_timeout,lambda:None,recovery_case=case)
            self.assertEqual(result['plies'],47);self.assertEqual(result['failed_decisions'],1)
            self.assertEqual(result['reason'],'forfeit');self.assertEqual(result['preserved_prefix_plies'],46)
            self.assertEqual(len(result['prefix_decision_sources']),46)
            self.assertEqual(len(result['new_decision_sources']),1)
            self.assertEqual(len(result['replay_candidates']),46)
            self.assertTrue((folder/'deadline_failure.json').exists())
            self.assertEqual(c.artifact(c.resolve(case['journal'])),case['journal'])
            ending=c.read(folder/'result.json');ending['preserved_prefix_plies']=12
            with patch.object(c,'read',wraps=c.read) as reader:
                original=reader._mock_wraps
                reader.side_effect=lambda path: ending if Path(path)==folder/'result.json' else original(path)
                with self.assertRaises(ValueError):verifier.verify_game(folder,plan,spec)

    def test_successful_retry_then_ordinary_move_preserve_full_mixed_trajectory(self):
        from tools.splendorust_live4096_resume3_20261123.live import adapters,qualification
        from tools.external_strength_screen_20261018 import rules
        spec=self.specs[1542];prefix=self.prefixes[1542];case=prefix['proof']['case'];calls=[]
        with token_fixture(self.plan,spec,prefix) as (folder,plan,owner):
            state=[r.decode_training_snapshot(prefix['before'])]
            def fixture_call(observer,pool,*,context):
                ordinal=len(calls)+2;calls.append(context)
                old=c.read(c.resolve(prefix['replay_candidates'][-1]['source']))
                clock=dict(old,request_id=f'request-{ordinal:08d}')
                if len(calls)<=2:
                    choices=[]
                    for action in rules.CorrectedEnv().legal_actions(state[0]):
                        encoded=rules.serialize_action(action)
                        if encoded['action_type']=='PASS':continue
                        after=rules.CorrectedEnv().step(state[0],action)
                        if not after.terminal:choices.append((encoded,after))
                    self.assertTrue(choices);action,state[0]=choices[0]
                    value=dict(action=action,synthetic_model_free_fixture=True)
                    raw=dict(clock,result=adapters.pack_result(value));decoded=dict(clock,result=value)
                else:
                    raw=dict(clock,result=None,status='timeout',accepted=False,receipt_elapsed_seconds=None,
                        received_before_deadline=False,elapsed_seconds=120.,detail='Synthetic qualification timeout')
                    decoded=raw
                path=folder.parents[2]/f'live/services/life_0000/transport/request-{ordinal:08d}.json'
                return dict(clock=decoded,source=c.save(path,raw))
            # Only fabricated new network packets bypass model-output validation.
            # Original prefix validation and independent corrected transitions stay active.
            with patch.object(qualification,'validate_live_result',return_value=True):
                result=arena.play_game(folder,plan,spec,fixture_call,lambda:None,recovery_case=case)
            rows=list(verifier.journal_rows(c.artifact(folder/'events.jsonl.gz')))
            dispatches=[row for row in rows if row['kind']=='dispatch']
            self.assertEqual([x['data']['attempt'] for x in dispatches],[2,1,1])
            self.assertEqual([x['data']['ply'] for x in dispatches],[46,47,48])
            self.assertEqual(result['plies'],49);self.assertEqual(result['failed_decisions'],1)
            self.assertEqual(len(result['prefix_decision_sources']),46)
            self.assertEqual(len(result['new_decision_sources']),3)
            self.assertEqual(len(result['replay_candidates']),48)
            self.assertEqual(len(list((c.OUT/'retry_tokens').iterdir())),1)




# Independent queue, phase, partition and barrier integration tests.
"""Model-free saved-boundary regressions for the mixed recovery block."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import sys,types
import pytest
from tools.splendorust_live4096_resume3_20261123 import common as parent
from tools.splendorust_live4096_resume3_20261123.live import recovery_queue as q,schedule,scheduler,audit,worker,verifier


@pytest.fixture
def space(tmp_path,monkeypatch):
    monkeypatch.setattr(parent,'OUT',tmp_path);monkeypatch.setattr(parent,'PREP',tmp_path)
    return tmp_path


def consume(item,lane):
    rows=[]
    while True:
        found=q.lease(item,lane)
        if found is None:break
        spec,lease=found;rows.append(dict(spec=spec,lease=lease,game={'fake':True}))
    return dict(lane=lane,identity=c.identity(),games=rows,queue=item,recovery_lane=True)


def test_exact58_remaining_games_and_four_pinned_first(space):
    item=q.prepare(space/'queue')
    assert [s['game_index'] for s in q.load(item)['specs']]==list(range(1542,1600))
    with ThreadPoolExecutor(max_workers=4) as pool:lanes=list(pool.map(lambda lane:consume(item,lane),range(4)))
    assert [x['games'][0]['spec']['game_index'] for x in lanes]==[1542,1545,1544,1543]
    assert [r['spec']['game_index'] for r in q.verify(item,lanes)]==list(range(1542,1600))


def test_continuation_claim_cannot_be_reclaimed_after_process_restart(space):
    item=q.prepare(space/'queue');first=q.lease(item,0);assert first[0]['game_index']==1542
    q._PINNED_LEASED.discard((str(c.resolve(item)),0))
    with pytest.raises(ValueError,match='never reclaim or retry'):q.lease(item,0)


def test_failed_lane_blocks_all_later_dispatches(space):
    item=q.prepare(space/'queue');q.lease(item,0);q.fail(item,0,'Preserved saved failure')
    for lane in range(4):
        with pytest.raises(ValueError,match='lane failed'):q.lease(item,lane)


def test_missing_extra_duplicate_or_wrong_pinned_game_rejected(space):
    item=q.prepare(space/'queue');lanes=[consume(item,lane) for lane in range(4)]
    for mutant in ('missing','duplicate','wronglane','extra_claim'):
        changed=deepcopy(lanes)
        if mutant=='missing':changed[0]['games'].pop()
        if mutant=='duplicate':changed[0]['games'].append(changed[0]['games'][0])
        if mutant=='wronglane':changed[0]['games'][0],changed[1]['games'][0]=changed[1]['games'][0],changed[0]['games'][0]
        if mutant=='extra_claim':(c.resolve(item).parent/'leases/g9999.claim').touch()
        with pytest.raises(ValueError):q.verify(item,changed)


def test_recovery_main_cannot_be_launched_as_qualification(space):
    item=q.prepare(space/'queue');request=dict(kind='recovered_lane',queue=item)
    with pytest.raises(ValueError,match='Only separately frozen main'):worker.validate_phase({'phase':'qualification','recovery':{}},request)
    with pytest.raises(ValueError,match='Only separately frozen main'):worker.validate_phase({'phase':'main'},request)
    worker.validate_phase({'phase':'main','recovery':{}},request)


def test_qualification_replays_only_four_completed_games_never_pending(space):
    specs=schedule.stage_specs('main',3);items=[c.save(space/f'g{i}.json',dict(spec=specs[i])) for i in range(4)]
    plan=dict(phase='qualification',recovery=dict(qualification_replays=items))
    worker.validate_phase(plan,dict(kind='replay',games=items))
    pending=c.save(space/'pending.json',dict(spec=specs[342]))
    with pytest.raises(ValueError):worker.validate_phase(plan,dict(kind='replay',games=[*items[:3],pending]))


def test_missing_prefix_cannot_silently_restart_an_interrupted_game(space):
    from tools.splendorust_live4096_resume3_20261123.live import recovery_game,arena
    class NoModels:
        def __init__(self,*args,**kwargs):self.child=None
        def start(self):self.child=object()
        def close(self):self.child=None
        def decision(self,*args,**kwargs):raise AssertionError('A model must not be called')
    item=q.prepare(space/'queue');request=dict(kind='recovered_lane',mode='recovered_lane',lane=0,queue=item,
        model_cpu=0,controller_cpus=[12],original_allowed=[0,2,4,6,12])
    plan=dict(phase='main',recovery={},initials={})
    with patch.object(verifier,'read_bound',return_value={}),patch.object(recovery_game,'case_for_spec',return_value=None),\
         patch.object(arena,'play_game') as play:
        with pytest.raises(ValueError,match='exact preserved prefix'):
            worker.run_lane(space/'worker',plan,{},lambda:None,request,service_factory=NoModels)
    play.assert_not_called()
    assert (space/'worker/failure.json').exists()
    assert (space/'queue/abort.json').exists()


def test_recovered_scheduler_preserves342_and_barriers_on58_new_endings(space):
    specs=schedule.stage_specs('main',3);old=[dict(spec=s,game={'old':s['game_index']}) for s in specs[:342]]
    captured=[];placement=dict(model_cpus=[0,2,4,6],controller_cpus=[12],original_allowed=[0,2,4,6,12])
    def launch(module,folder,request):
        captured.append((folder,request));return consume(request['queue'],request['lane'])
    evidence=types.SimpleNamespace(verify_original_evidence=lambda *args,**kwargs:dict(
        original_games=[{'inherited_before_block3':i} for i in range(1200)]+old,preserved_block_games=old))
    with patch.dict(sys.modules,{parent.PACKAGE+'.recovery_evidence_gate':evidence}),\
         patch.object(audit,'execution_payload',side_effect=lambda execution,request:execution),\
         patch.object(audit,'verify_lane',return_value={}),patch.object(audit,'verify_recovered_stage',return_value={}):
        result=scheduler.run_recovered_stage(space/'stage',dict(phase='main',recovery={},placement=placement),{},lambda:None,launch_job=launch)
    assert result['schema']=='recovered_live4096_stage_v3' and result['original_games']==old and result['block']==3
    assert len(result['new_games'])==58 and len(result['executions'])==4
    assert [r['spec']['game_index'] for r in result['ordered_games']]==list(range(1200,1600))
    assert all(request['kind']=='recovered_lane' for _,request in captured)
    assert len({folder.parent for folder,_ in captured})==4


def test_recovery_scheduler_preserves_failure_no_partial400game_look(space):
    old=[dict(spec=s,game={'old':s['game_index']}) for s in schedule.stage_specs('main',3)[:342]]
    placement=dict(model_cpus=[0,2,4,6],controller_cpus=[12],original_allowed=[0,2,4,6,12])
    evidence=types.SimpleNamespace(verify_original_evidence=lambda *args,**kwargs:dict(preserved_block_games=old))
    def launch(module,folder,request):raise RuntimeError('Preserved operational failure')
    with patch.dict(sys.modules,{parent.PACKAGE+'.recovery_evidence_gate':evidence}):
        with pytest.raises(ValueError,match='block3 incomplete'):
            scheduler.run_recovered_stage(space/'stage',dict(phase='main',recovery={},placement=placement),{},lambda:None,launch_job=launch)
    assert (space/'stage/queue/abort.json').exists()
    assert not (space/'stage/stage_receipt.json').exists()


def test_third_recovery_rejects_previous_recovery_queue_and_old_qualification_games(space):
    item=q.prepare(space/'queue');value=c.read(c.resolve(item))
    for i,field,value2 in [(0,'schema','live4096_recovery_queue_v1'),(1,'block',0),(2,'fresh_start',233)]:
        changed=dict(value);changed[field]=value2;bad=c.save(space/f'bad_queue{i}.json',changed)
        with pytest.raises(ValueError,match='Exact58'):q.load(bad)
    olditems=[c.save(space/f'original_g{i}.json',dict(spec=s)) for i,s in enumerate(schedule.stage_specs('main',0)[:4])]
    with pytest.raises(ValueError,match='games1200..1203'):
        worker.validate_phase(dict(phase='qualification',recovery=dict(qualification_replays=olditems)),dict(kind='replay',games=olditems))


def test_third_recovery_cannot_relaunch_inherited_or_paused_block_as_fresh_lanes(space):
    plan=dict(phase='main',recovery={})
    for block in (0,1,2,3):
        with patch.object(worker.queue,'load',return_value=dict(stage='main',block=block)):
            with pytest.raises(ValueError,match='after the resumed block3'):
                worker.validate_phase(plan,dict(kind='lane',queue={}))
    with patch.object(worker.queue,'load',return_value=dict(stage='main',block=4)):
        worker.validate_phase(plan,dict(kind='lane',queue={}))


@pytest.mark.parametrize('mutation',[None,'all1542_in_block','wrong_block','duplicate_source','missing_prefix','wrong_order'])
def test_recovered_audit_partitions_block3_and_counts104_prefix_once(space,mutation):
    specs=schedule.stage_specs('main',3)
    old=[dict(spec=s,game={'old':s['game_index']}) for s in specs[:342]]
    new=[dict(spec=s,game={'new':s['game_index']}) for s in specs[342:]]
    inherited=[{'earlier':i} for i in range(1200)]
    oldproof=dict(original_games=inherited+old,preserved_block_games=old,
        preserved_block_decision_sources=[f'old/{i}' for i in range(342)],preserved_block_timings=[.5]*342)
    lanes=[dict(lane=i,recovery_lane=True) for i in range(4)]
    proofs=[]
    for lane,count in enumerate([46,11,20,27]):
        fresh=[f'new/{lane}/0',f'new/{lane}/1'];prefix=[f'prefix/{lane}/{i}' for i in range(count)]
        proofs.append(dict(decision_sources=prefix+fresh,new_decision_sources=fresh))
    result=dict(schema='recovered_live4096_stage_v3',status='passed',stage='main',block=3,queue={'id':'new'},
        executions=[dict(lane=i,request=dict(kind='recovered_lane',mode='recovered_lane',queue={'id':'new'}),execution=lanes[i]) for i in range(4)],
        lanes=lanes,original_games=old,new_games=new,ordered_games=old+new)
    if mutation=='all1542_in_block':result['original_games']=oldproof['original_games']
    if mutation=='wrong_block':result['block']=0
    if mutation=='duplicate_source':proofs[0]['decision_sources'][0]='old/0'
    if mutation=='missing_prefix':proofs[0]['decision_sources'].pop(0)
    if mutation=='wrong_order':result['ordered_games']=list(reversed(result['ordered_games']))
    result['receipt']=c.save(space/'stage.json',result)
    evidence=types.SimpleNamespace(verify_original_evidence=lambda *args,**kwargs:oldproof)
    with patch.dict(sys.modules,{parent.PACKAGE+'.recovery_evidence_gate':evidence}),\
         patch.object(audit,'execution_payload',side_effect=lambda execution,request:execution),\
         patch.object(audit,'verify_lane',side_effect=lambda lane,*args:proofs[lane['lane']]),\
         patch.object(q,'verify',return_value=new):
        if mutation is not None:
            with pytest.raises(ValueError):audit.verify_recovered_stage(result,{},lambda:None)
        else:
            proof=audit.verify_recovered_stage(result,{},lambda:None)
            assert proof['games']==400 and proof['original_completed_games']==342 and proof['new_endings']==58
            assert len(proof['decision_sources'])==342+104+8
            assert proof['original_completed_timings']==[.5]*342
            assert [r['spec']['game_index'] for r in proof['ordered_games']]==list(range(1200,1600))


# Capsule checks use the exact population sizes without running a model or
# scanning original packets. Full saved-receipt integration waits for the
# separately executed audit; it is never a main-launch bypass.
from tools.splendorust_live4096_resume3_20261123 import gate_capsule,admission,recovery_preparation


@pytest.fixture
def partition_data():
    paths=[f'tail/source_{index:05d}' for index in range(19110)]
    return [dict(source=dict(path=path)) for path in paths],paths[:104],paths[104:],['prior/source_0','prior/source_1']


@pytest.mark.parametrize('mutation',[None,'duplicate_record','missing_record','prefix_overlap','missing_prefix','missing_completed','inherited_overlap','inherited_duplicate'])
def test_capsule_exact_completed_prefix_prior_source_partition(partition_data,mutation):
    records,prefix,completed,inherited=deepcopy(partition_data)
    if mutation=='duplicate_record':records[-1]=deepcopy(records[0])
    if mutation=='missing_record':records.pop()
    if mutation=='prefix_overlap':prefix[-1]=completed[0]
    if mutation=='missing_prefix':prefix.pop()
    if mutation=='missing_completed':completed.pop()
    if mutation=='inherited_overlap':inherited[-1]=completed[0]
    if mutation=='inherited_duplicate':inherited[-1]=inherited[0]
    if mutation is None:assert len(gate_capsule.validate_partition(records,prefix,completed,inherited))==19110
    else:
        with pytest.raises(ValueError):gate_capsule.validate_partition(records,prefix,completed,inherited)


@pytest.fixture
def approved_gap_fixture():
    proposal=c.read(c.PREP/'amendment_proposal.json');authorization=c.read(c.PREP/'four_new_move_authorization.json')
    gap=dict(lane=0,game_index=1542,ply=45,request_id='request-00004703',
        full_original_packet_clock_valid=True,received_before_original_deadline=True,independent_ledger_valid=True,
        complete_result_valid=True,exact_full_prevalidation_forensic_valid=True,
        missing=['transport/stdout.log final response line','transport/events.jsonl final clock line'],
        replacement_bytes_created=False,scientific_response_recomputed=False,clean_exit_claimed=False,
        original_receipt_elapsed_seconds=2.5)
    return [gap],proposal,authorization


@pytest.mark.parametrize('field',['full_original_packet_clock_valid','received_before_original_deadline','independent_ledger_valid',
    'complete_result_valid','exact_full_prevalidation_forensic_valid','replacement_bytes_created','scientific_response_recomputed','clean_exit_claimed'])
def test_logging_exception_never_waives_an_independent_proof(approved_gap_fixture,field):
    gaps,proposal,authorization=deepcopy(approved_gap_fixture);gaps[0][field]=not gaps[0][field]
    with pytest.raises(ValueError):gate_capsule.validate_gap(gaps,proposal,authorization)


@pytest.mark.parametrize('mutation',[None,'wrong_request','wrong_ply','late','second_gap','missing_gap','wrong_authorization'])
def test_logging_exception_exact_authorized_accepted_move_only(approved_gap_fixture,mutation):
    gaps,proposal,authorization=deepcopy(approved_gap_fixture)
    if mutation=='wrong_request':gaps[0]['request_id']='request-00004704'
    if mutation=='wrong_ply':gaps[0]['ply']=46
    if mutation=='late':gaps[0]['original_receipt_elapsed_seconds']=120.001
    if mutation=='second_gap':gaps.append(deepcopy(gaps[0]))
    if mutation=='missing_gap':gaps.clear()
    if mutation=='wrong_authorization':authorization['qualified_raw_tail_exception']['request_id']='request-00004704'
    if mutation is None:assert gate_capsule.validate_gap(gaps,proposal,authorization)==gaps[0]
    else:
        with pytest.raises(ValueError):gate_capsule.validate_gap(gaps,proposal,authorization)


def test_authorization_cannot_add_fifth_case_or_renew_prior_exceptions():
    proposal=c.read(c.PREP/'amendment_proposal.json');authorization=c.read(c.PREP/'four_new_move_authorization.json')
    admission.validate_authorization(proposal,authorization)
    for changed in [dict(authorization,maximum_new_retries=5),dict(authorization,fresh_allowance_seconds=121),
                    dict(authorization,exact_cases=authorization['exact_cases']+[deepcopy(authorization['exact_cases'][0])]),
                    c.read(c.resolve(c.read(c.ORIGINAL_OUT/'freeze.json')['recovery']['authorization']))]:
        with pytest.raises(ValueError):admission.validate_authorization(proposal,changed)


@pytest.fixture(scope='module')
def actual_reboot_capsule():
    expected=[c.PREP/'checkpoints/import01/result.json',c.PREP/'tail_audit02/combined/result.json',
              c.PREP/'preservation_checkpoint01/result.json']
    if not all(path.exists() for path in expected):
        pytest.skip('Separate actual saved-evidence receipts not published yet; mandatory integration runs after their successful exits')
    plan=deepcopy(c.read(c.ORIGINAL_OUT/'freeze.json'))
    plan['recovery']=recovery_preparation.evidence_bindings(require_services=True)
    gate_capsule._CACHE.clear()
    result=gate_capsule.verify_original_evidence(plan)
    return plan,result


def test_actual_capsule_binds_all_saved_games_and_final_acceptance_keys(actual_reboot_capsule):
    plan,result=actual_reboot_capsule;recovery=plan['recovery']
    assert recovery['inherited_audit']==recovery['checkpoint_reuse']
    assert result['logging_exception']==result['qualified_logging_exception']
    assert [x['spec']['game_index'] for x in result['original_games']]==list(range(1542))
    assert [x['spec']['game_index'] for x in result['preserved_block_games']]==list(range(1200,1542))
    assert len(result['prefix_decision_sources'])==104
    assert len(result['preserved_block_decision_sources'])==19006
    assert result['raw_archive_rehashed'] is False and result['final_integrity_required'] is True
    assert result['prior_disclosed_retries']==8 and result['new_disclosed_retries']==4
    for item in (recovery['checkpoint_reuse'],recovery['tail_audit'],recovery['preservation']):c.verify([item])


def test_actual_capsule_preserves_full_forensic_4703_and_original_clock(actual_reboot_capsule):
    plan,result=actual_reboot_capsule;gap=result['logging_exception']
    assert (gap['lane'],gap['game_index'],gap['ply'],gap['request_id'])==(0,1542,45,'request-00004703')
    assert gap['exact_full_prevalidation_forensic_valid'] is True
    source=gap['source'];c.verify([source,gap['input'],gap['link']])
    clock=r.old_verifier.read_decision_source(source)
    assert clock['status']=='ok' and clock['accepted'] and clock['received_before_deadline']
    assert clock['receipt_elapsed_seconds']==gap['original_receipt_elapsed_seconds']<=120
    assert gap['replacement_bytes_created'] is gap['scientific_response_recomputed'] is gap['clean_exit_claimed'] is False


def test_actual_capsule_frozen_bindings_reject_changed_tail_descriptor(actual_reboot_capsule):
    plan,_=actual_reboot_capsule;changed=deepcopy(plan)
    changed['recovery']['tail_audit']['sha256']='0'*64
    gate_capsule._CACHE.clear()
    with pytest.raises(ValueError):gate_capsule.verify_original_evidence(changed)
