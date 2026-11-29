"""Model-free saved-boundary regressions for the mixed recovery block."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import sys,types
import pytest
from tools.splendorust_live4096_resume2_20261122 import common as parent
from tools.splendorust_live4096_resume2_20261122.live import common as c,recovery_queue as q,schedule,scheduler,audit,worker,verifier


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


def test_exact256_remaining_games_and_four_pinned_first(space):
    item=q.prepare(space/'queue')
    assert [s['game_index'] for s in q.load(item)['specs']]==list(range(944,1200))
    with ThreadPoolExecutor(max_workers=4) as pool:lanes=list(pool.map(lambda lane:consume(item,lane),range(4)))
    assert [x['games'][0]['spec']['game_index'] for x in lanes]==[947,944,945,946]
    assert [r['spec']['game_index'] for r in q.verify(item,lanes)]==list(range(944,1200))


def test_continuation_claim_cannot_be_reclaimed_after_process_restart(space):
    item=q.prepare(space/'queue');first=q.lease(item,0);assert first[0]['game_index']==947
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
    specs=schedule.stage_specs('main',2);items=[c.save(space/f'g{i}.json',dict(spec=specs[i])) for i in range(4)]
    plan=dict(phase='qualification',recovery=dict(qualification_replays=items))
    worker.validate_phase(plan,dict(kind='replay',games=items))
    pending=c.save(space/'pending.json',dict(spec=specs[144]))
    with pytest.raises(ValueError):worker.validate_phase(plan,dict(kind='replay',games=[*items[:3],pending]))


def test_missing_prefix_cannot_silently_restart_an_interrupted_game(space):
    from tools.splendorust_live4096_resume2_20261122.live import recovery_game,arena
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


def test_recovered_scheduler_preserves144_and_barriers_on256_new_endings(space):
    specs=schedule.stage_specs('main',2);old=[dict(spec=s,game={'old':s['game_index']}) for s in specs[:144]]
    captured=[];placement=dict(model_cpus=[0,2,4,6],controller_cpus=[12],original_allowed=[0,2,4,6,12])
    def launch(module,folder,request):
        captured.append((folder,request));return consume(request['queue'],request['lane'])
    evidence=types.SimpleNamespace(verify_original_evidence=lambda *args,**kwargs:dict(
        original_games=[{'inherited_before_block2':i} for i in range(800)]+old,preserved_block_games=old))
    with patch.dict(sys.modules,{parent.PACKAGE+'.recovery_evidence_gate':evidence}),\
         patch.object(audit,'execution_payload',side_effect=lambda execution,request:execution),\
         patch.object(audit,'verify_lane',return_value={}),patch.object(audit,'verify_recovered_stage',return_value={}):
        result=scheduler.run_recovered_stage(space/'stage',dict(phase='main',recovery={},placement=placement),{},lambda:None,launch_job=launch)
    assert result['schema']=='recovered_live4096_stage_v2' and result['original_games']==old and result['block']==2
    assert len(result['new_games'])==256 and len(result['executions'])==4
    assert [r['spec']['game_index'] for r in result['ordered_games']]==list(range(800,1200))
    assert all(request['kind']=='recovered_lane' for _,request in captured)
    assert len({folder.parent for folder,_ in captured})==4


def test_recovery_scheduler_preserves_failure_no_partial400game_look(space):
    old=[dict(spec=s,game={'old':s['game_index']}) for s in schedule.stage_specs('main',2)[:144]]
    placement=dict(model_cpus=[0,2,4,6],controller_cpus=[12],original_allowed=[0,2,4,6,12])
    evidence=types.SimpleNamespace(verify_original_evidence=lambda *args,**kwargs:dict(preserved_block_games=old))
    def launch(module,folder,request):raise RuntimeError('Preserved operational failure')
    with patch.dict(sys.modules,{parent.PACKAGE+'.recovery_evidence_gate':evidence}):
        with pytest.raises(ValueError,match='block2 incomplete'):
            scheduler.run_recovered_stage(space/'stage',dict(phase='main',recovery={},placement=placement),{},lambda:None,launch_job=launch)
    assert (space/'stage/queue/abort.json').exists()
    assert not (space/'stage/stage_receipt.json').exists()


def test_second_recovery_rejects_previous_recovery_queue_and_old_qualification_games(space):
    item=q.prepare(space/'queue');value=c.read(c.resolve(item))
    for i,field,value2 in [(0,'schema','live4096_recovery_queue_v1'),(1,'block',0),(2,'fresh_start',233)]:
        changed=dict(value);changed[field]=value2;bad=c.save(space/f'bad_queue{i}.json',changed)
        with pytest.raises(ValueError,match='Exact256'):q.load(bad)
    olditems=[c.save(space/f'original_g{i}.json',dict(spec=s)) for i,s in enumerate(schedule.stage_specs('main',0)[:4])]
    with pytest.raises(ValueError,match='games800..803'):
        worker.validate_phase(dict(phase='qualification',recovery=dict(qualification_replays=olditems)),dict(kind='replay',games=olditems))


def test_second_recovery_cannot_relaunch_inherited_or_paused_block_as_fresh_lanes(space):
    plan=dict(phase='main',recovery={})
    for block in (0,1,2):
        with patch.object(worker.queue,'load',return_value=dict(stage='main',block=block)):
            with pytest.raises(ValueError,match='after the resumed block2'):
                worker.validate_phase(plan,dict(kind='lane',queue={}))
    with patch.object(worker.queue,'load',return_value=dict(stage='main',block=3)):
        worker.validate_phase(plan,dict(kind='lane',queue={}))


@pytest.mark.parametrize('mutation',[None,'all944_in_block','wrong_block','duplicate_source','missing_prefix','wrong_order'])
def test_recovered_audit_partitions_block2_and_counts92_prefix_once(space,mutation):
    specs=schedule.stage_specs('main',2)
    old=[dict(spec=s,game={'old':s['game_index']}) for s in specs[:144]]
    new=[dict(spec=s,game={'new':s['game_index']}) for s in specs[144:]]
    inherited=[{'earlier':i} for i in range(800)]
    oldproof=dict(original_games=inherited+old,preserved_block_games=old,
        preserved_block_decision_sources=[f'old/{i}' for i in range(144)],preserved_block_timings=[.5]*144)
    lanes=[dict(lane=i,recovery_lane=True) for i in range(4)]
    proofs=[]
    for lane,count in enumerate([13,30,26,23]):
        fresh=[f'new/{lane}/0',f'new/{lane}/1'];prefix=[f'prefix/{lane}/{i}' for i in range(count)]
        proofs.append(dict(decision_sources=prefix+fresh,new_decision_sources=fresh))
    result=dict(schema='recovered_live4096_stage_v2',status='passed',stage='main',block=2,queue={'id':'new'},
        executions=[dict(lane=i,request=dict(kind='recovered_lane',mode='recovered_lane',queue={'id':'new'}),execution=lanes[i]) for i in range(4)],
        lanes=lanes,original_games=old,new_games=new,ordered_games=old+new)
    if mutation=='all944_in_block':result['original_games']=oldproof['original_games']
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
            assert proof['games']==400 and proof['original_completed_games']==144 and proof['new_endings']==256
            assert len(proof['decision_sources'])==144+92+8
            assert proof['original_completed_timings']==[.5]*144
            assert [r['spec']['game_index'] for r in proof['ordered_games']]==list(range(800,1200))
