"""Model-free integration of the inherited1200 and resumed sequential barriers."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import types
import pytest

from tools.splendorust_live4096_resume3_20261123 import common as c,execution,schedule


def test_third_recovery_inherits_three_blocks_then_checks1600_and2000_without_replaying_old1200(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'OUT',tmp_path/'out');monkeypatch.setattr(c,'PREP',tmp_path/'prep')
    memory={};descriptors={};actual_read=c.read;actual_verify=c.verify

    def remember(name,value):
        path=(tmp_path/'saved'/name).resolve();raw=(c.canonical(value)+'\n').encode()
        item=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        memory[str(path)]=deepcopy(value);descriptors[str(path)]=item
        return item

    def read(path):
        key=str(Path(path).resolve())
        return deepcopy(memory[key]) if key in memory else actual_read(path)

    def verify(items,boundary=lambda:None):
        for item in items:
            boundary();key=str(c.resolve(item))
            if key in descriptors:assert item==descriptors[key]
            else:actual_verify([item],boundary)

    monkeypatch.setattr(c,'read',read);monkeypatch.setattr(c,'verify',verify)
    games=[]
    for block in range(5):
        for spec in schedule.stage_specs('main',block):
            # Saved result shape exercises actual completed_pairs seat and outcome ordering.
            ending=dict(spec=spec,winner=spec['game_index']%3 if spec['game_index']%3<2 else None)
            games.append(dict(spec=spec,game=remember(f"g{spec['game_index']:04d}.json",ending)))
    initial=dict(snapshots={f'main:{i}':dict(snapshot_sha256=c.digest(['fixed',i])) for i in range(1800)})
    actual_pairs=schedule.pair_descriptors
    monkeypatch.setattr(schedule,'pair_descriptors',lambda stage:actual_pairs(stage,initial))
    inherited_stages=[remember(f'stage{i}.json',dict(stage='main',block=i)) for i in range(3)]
    inherited_replays=[remember(f'replay{i}.json',dict(block=i,exact=True)) for i in range(3)]
    inherited_looks=[remember(f'look{i}.json',dict(look_pairs=(i+1)*200,stop=False)) for i in range(3)]
    inherited=dict(original_games=games[:1542],preserved_block_games=games[1200:1542],
        inherited_stages=inherited_stages,inherited_replays=inherited_replays,inherited_looks=inherited_looks)
    gate=types.SimpleNamespace(verify_original_evidence=lambda plan:deepcopy(inherited))
    monkeypatch.setitem(sys.modules,c.PACKAGE+'.recovery_evidence_gate',gate)
    plan=dict(phase='main',recovery=dict(label='thrice_amended_recovered_benchmark'),
        statistical_qualification=remember('calibration.json',dict(frozen=True)))
    root=c.OUT;root.mkdir(parents=True)
    plan_item=c.save(root/'plan.json',plan);claim_item=c.save(root/'claim.json',dict(identity=dict(pid=1,created=1.)))
    calls=[];replay_ids=[];scored_looks=[]

    class Jobs:
        plan_path=c.resolve(plan_item)
        claim_path=c.resolve(claim_item)
        receipts=[]
        def guard(self,model):assert model is False
        def launch_job(self,module,folder,request,model=True):
            # No network or lane inference may escape the explicit scheduler fixtures.
            assert module==c.PACKAGE+'.acceptance' and model is False and request['mode']=='acceptance'
            calls.append(('acceptance',request['summary']))
            return remember('acceptance_execution.json',dict(status='passed'))

    jobs=Jobs()

    def stage(block,folder):
        specs=schedule.stage_specs('main',block)
        ordered=games[block*400:(block+1)*400]
        assert [row['spec'] for row in ordered]==specs
        receipt=remember(f'new_stage{block}.json',dict(block=block,ordered_games=ordered))
        jobs.receipts.append(remember(f'new_lane_execution{block}.json',dict(block=block)))
        return dict(receipt=receipt,ordered_games=ordered)

    def recovered(folder,passed_plan,owner,boundary,*,launch_job):
        assert Path(folder)==root/'blocks/b03' and passed_plan==plan
        boundary();calls.append(('recovered',3));return stage(3,folder)

    def ordinary(folder,passed_plan,owner,boundary,specs,*,stage: str,block,lanes,launch_job):
        assert stage=='main' and block==4 and lanes==4 and specs==schedule.stage_specs('main',4)
        boundary();calls.append(('ordinary',block));return stage_result(block,folder)

    stage_result=stage
    monkeypatch.setattr(execution.scheduler,'run_recovered_stage',recovered)
    monkeypatch.setattr(execution.scheduler,'run_stage',ordinary)

    def replay(folder,passed_plan,owner,boundary,items,*,launch_job):
        indices=[read(c.resolve(item))['spec']['game_index'] for item in items]
        block=indices[0]//400
        assert indices==list(range(block*400,block*400+4)) and block in (3,4)
        assert all(i>=1200 for i in indices)
        replay_ids.extend(indices);calls.append(('replay',block));boundary()
        jobs.receipts.append(remember(f'new_replay_execution{block}.json',dict(block=block)))
        return dict(receipt=remember(f'new_replay{block}.json',dict(block=block)))

    monkeypatch.setattr(execution.scheduler,'run_replays',replay)

    def analyze(pairs,completed,calibration,look):
        assert look in (800,1000) and len(completed)==look
        assert [row['pair_index'] for row in completed]==list(range(look))
        assert [row['game_ids'] for row in completed]==[row['game_ids'] for row in pairs[:look]]
        for row in completed:
            for gid,score in zip(row['game_ids'],row['game_scores'],strict=True):
                index=int(gid.rsplit('g',1)[1]);spec=games[index]['spec'];winner=read(c.resolve(games[index]['game']))['winner']
                assert score==(.5 if winner is None else float(winner==spec['candidate_seat']))
        scored_looks.append(look)
        return dict(decision=dict(stop=look==1000),test_look=look)

    def verify_ordered(pairs,completed,calibration,look,analysis):
        assert analysis==dict(decision=dict(stop=look==1000),test_look=look)
        return dict(status='passed',look_pairs=look)

    monkeypatch.setattr(execution.sequential,'analyze_ordered',analyze)
    monkeypatch.setattr(execution.sequential,'verify_ordered',verify_ordered)
    completed=execution.execute(plan,jobs,root,qualification=False)
    summary=read(c.resolve(completed['summary']))
    assert summary['benchmark_label']=='thrice_amended_recovered_benchmark'
    assert summary['games']==2000 and summary['reference']=='EF8A' and summary['no_promotion'] is True
    assert summary['stages'][:3]==inherited_stages and summary['replays'][:3]==inherited_replays
    assert summary['analyses'][:3]==inherited_looks
    assert len(summary['stages'])==len(summary['replays'])==len(summary['analyses'])==5
    assert summary['executions']==jobs.receipts and len(summary['executions'])==4
    assert scored_looks==[800,1000] and replay_ids==[1200,1201,1202,1203,1600,1601,1602,1603]
    assert [call[:2] for call in calls[:-1]]==[('recovered',3),('replay',3),('ordinary',4),('replay',4)]
    assert calls[-1][0]=='acceptance' and completed['status']=='verified_pending_actual_root_exit'
    for block in (0,1,2):assert not (root/'blocks'/f'b{block:02d}').exists()


@pytest.mark.parametrize('network_passes', [True, False])
def test_excluded_qualification_never_reaches_main_or_spends_retry(tmp_path, monkeypatch, network_passes):
    monkeypatch.setattr(c, 'OUT', tmp_path / 'out'); monkeypatch.setattr(c, 'PREP', tmp_path / 'prep')
    root = c.PREP / 'qualification'; root.mkdir(parents=True)
    calibration = c.save(root / 'calibration.json', dict(frozen=True))
    originals = [dict(path=f'completed-g{i}.json', bytes=1, sha256='a'*64) for i in range(4)]
    plan = dict(statistical_qualification=calibration, recovery=dict(qualification_replays=originals))
    plan_item = c.save(root / 'plan.json', plan)
    claim_item = c.save(root / 'claim.json', dict(identity=dict(pid=1, created=1.)))
    calls = []
    monkeypatch.setattr(execution.scheduler, 'pins', lambda plan: dict(qualified_pin_fixture=True))

    def prohibited(*args, **kwargs):
        raise AssertionError('Qualification must not launch, resume or score a scientific game')

    monkeypatch.setattr(execution.scheduler, 'run_recovered_stage', prohibited)
    monkeypatch.setattr(execution.scheduler, 'run_stage', prohibited)
    monkeypatch.setattr(execution.sequential, 'analyze_ordered', prohibited)
    monkeypatch.setitem(sys.modules, c.PACKAGE + '.recovery_evidence_gate',
                        types.SimpleNamespace(verify_original_evidence=prohibited))

    class Jobs:
        plan_path = c.resolve(plan_item)
        claim_path = c.resolve(claim_item)
        receipts = []
        def guard(self, model): assert model is False
        def launch_job(self, module, folder, request, model=True):
            if module == c.PACKAGE + '.live.worker':
                assert request == dict(mode='qualification', kind='qualification', qualified_pin_fixture=True)
                assert model is True; calls.append('network')
                if not network_passes: raise ValueError('Controlled qualification failure')
            else:
                assert module == c.PACKAGE + '.acceptance' and request['mode'] == 'acceptance' and model is False
                calls.append('acceptance')
            item = c.save(root / f'execution-{len(calls)}.json', dict(status='passed'))
            self.receipts.append(item)
            return item

    jobs = Jobs()
    def replays(folder, passed_plan, owner, boundary, items, *, launch_job):
        assert passed_plan == plan and items == originals and calls == ['network']
        boundary(); calls.append('replays')
        return dict(receipt=c.save(root / 'replays.json', dict(status='passed', games=items)))
    monkeypatch.setattr(execution.scheduler, 'run_replays', replays)
    if not network_passes:
        with pytest.raises(ValueError, match='Controlled qualification failure'):
            execution.execute(plan, jobs, root, qualification=True)
        assert calls == ['network'] and not (root / 'qualification_summary.json').exists()
    else:
        result = execution.execute(plan, jobs, root, qualification=True)
        summary = c.read(c.resolve(result['summary']))
        assert calls == ['network', 'replays', 'acceptance']
        assert summary['original_pending_moves_executed'] == summary['new_scientific_games'] == 0
        assert summary['replayed_completed_games'] == 4 and summary['no_promotion'] is True
        assert result['status'] == 'verified_pending_actual_root_exit'
        assert result['no_automatic_promotion'] is True and result['no_automatic_followup'] is True
    assert not (root / 'main_summary.json').exists()
    assert not c.OUT.exists() and not (root / 'retry_tokens').exists()
