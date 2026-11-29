"""Model-free saved-boundary regressions for the mixed recovery block."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import sys,types
import pytest
from tools.splendorust_live4096_resume_20261121 import common as parent
from tools.splendorust_live4096_resume_20261121.live import common as c,recovery_queue as q,schedule,scheduler,audit,worker,verifier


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


def test_exact171_remaining_games_and_four_pinned_first(space):
    item=q.prepare(space/'queue')
    assert [s['game_index'] for s in q.load(item)['specs']]==list(range(229,400))
    with ThreadPoolExecutor(max_workers=4) as pool:lanes=list(pool.map(lambda lane:consume(item,lane),range(4)))
    assert [x['games'][0]['spec']['game_index'] for x in lanes]==[230,231,229,232]
    assert [r['spec']['game_index'] for r in q.verify(item,lanes)]==list(range(229,400))


def test_continuation_claim_cannot_be_reclaimed_after_process_restart(space):
    item=q.prepare(space/'queue');first=q.lease(item,0);assert first[0]['game_index']==230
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
    specs=schedule.stage_specs('main',0);items=[c.save(space/f'g{i}.json',dict(spec=specs[i])) for i in range(4)]
    plan=dict(phase='qualification',recovery=dict(qualification_replays=items))
    worker.validate_phase(plan,dict(kind='replay',games=items))
    pending=c.save(space/'pending.json',dict(spec=specs[229]))
    with pytest.raises(ValueError):worker.validate_phase(plan,dict(kind='replay',games=[*items[:3],pending]))


def test_missing_prefix_cannot_silently_restart_an_interrupted_game(space):
    from tools.splendorust_live4096_resume_20261121.live import recovery_game,arena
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


def test_recovered_scheduler_preserves229_and_barriers_on171_new_endings(space):
    specs=schedule.stage_specs('main',0);old=[dict(spec=s,game={'old':s['game_index']}) for s in specs[:229]]
    captured=[];placement=dict(model_cpus=[0,2,4,6],controller_cpus=[12],original_allowed=[0,2,4,6,12])
    def launch(module,folder,request):
        captured.append((folder,request));return consume(request['queue'],request['lane'])
    evidence=types.SimpleNamespace(verify_original_evidence=lambda *args,**kwargs:dict(original_games=old))
    with patch.dict(sys.modules,{parent.PACKAGE+'.recovery_evidence_gate':evidence}),\
         patch.object(audit,'execution_payload',side_effect=lambda execution,request:execution),\
         patch.object(audit,'verify_lane',return_value={}),patch.object(audit,'verify_recovered_stage',return_value={}):
        result=scheduler.run_recovered_stage(space/'stage',dict(phase='main',recovery={},placement=placement),{},lambda:None,launch_job=launch)
    assert result['schema']=='recovered_live4096_stage_v1' and result['original_games']==old
    assert len(result['new_games'])==171 and len(result['executions'])==4
    assert [r['spec']['game_index'] for r in result['ordered_games']]==list(range(400))
    assert all(request['kind']=='recovered_lane' for _,request in captured)
    assert len({folder.parent for folder,_ in captured})==4


def test_recovery_scheduler_preserves_failure_no_partial400game_look(space):
    old=[dict(spec=s,game={'old':s['game_index']}) for s in schedule.stage_specs('main',0)[:229]]
    placement=dict(model_cpus=[0,2,4,6],controller_cpus=[12],original_allowed=[0,2,4,6,12])
    evidence=types.SimpleNamespace(verify_original_evidence=lambda *args,**kwargs:dict(original_games=old))
    def launch(module,folder,request):raise RuntimeError('Preserved operational failure')
    with patch.dict(sys.modules,{parent.PACKAGE+'.recovery_evidence_gate':evidence}):
        with pytest.raises(ValueError,match='firstblock incomplete'):
            scheduler.run_recovered_stage(space/'stage',dict(phase='main',recovery={},placement=placement),{},lambda:None,launch_job=launch)
    assert (space/'stage/queue/abort.json').exists()
    assert not (space/'stage/stage_receipt.json').exists()
