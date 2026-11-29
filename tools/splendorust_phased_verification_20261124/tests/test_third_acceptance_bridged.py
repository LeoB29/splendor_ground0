"""Final raw-integrity and checkpoint-boundary counterexamples, no live work."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
import types

import pytest
from tools.splendorust_phased_verification_20261124 import acceptance as a
from tools.splendorust_live4096_resume3_20261123 import  common as c, schedule


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(c.canonical(value)+'\n',encoding='utf-8')
    return c.artifact(path)


def archive(tmp_path,monkeypatch,*,semantic=True):
    monkeypatch.setattr(c,'ROOT',tmp_path)
    root=tmp_path/'old';root.mkdir()
    (root/'freeze.json').write_bytes(b'fixed freeze\n')
    (root/'raw.bin').write_bytes(b'old full packet bytes')
    rows=[c.artifact(p) for p in sorted(root.iterdir())]
    inventory=tmp_path/'inventory.jsonl.gz'
    with gzip.open(inventory,'wb') as stream:
        for row in rows:stream.write((c.canonical(row)+'\n').encode())
    receipt=dict(status='passed_semantic_preservation_manifest' if semantic else 'passed',
        original_output='old',original_freeze_sha256=c.sha(root/'freeze.json'),
        files=len(rows),physical_bytes=sum(x['bytes'] for x in rows),inventory=c.artifact(inventory),
        raw_archive_rehashed=False,final_integrity_required=True)
    item=write(tmp_path/'manifest.json',receipt)
    return root,rows,receipt,item


@pytest.mark.parametrize('semantic',[True,False])
def test_entire_manifest_is_physically_rehashed(tmp_path,monkeypatch,semantic):
    root,rows,receipt,item=archive(tmp_path,monkeypatch,semantic=semantic)
    calls=[]
    proof,actual=a.verify_archive_manifest(item,root,receipt['original_freeze_sha256'],
        semantic_manifest=semantic,boundary=lambda:calls.append(True))
    assert proof['all_file_bytes_rehashed'] is True and proof['exact_path_set'] is True
    assert proof['files']==2 and len(calls)>6
    assert actual=={row['path']:row for row in rows}


@pytest.mark.parametrize('change',['same_size_bytes','deleted','extra','partial_inventory','duplicate',
    'foreign_root','bad_freeze','missing_obligation','false_rehash_claim','bad_count','bad_total','traversal'])
def test_full_archive_rejects_changed_or_incomplete_evidence(tmp_path,monkeypatch,change):
    root,rows,receipt,item=archive(tmp_path,monkeypatch)
    if change=='same_size_bytes':(root/'raw.bin').write_bytes(b'X'*(root/'raw.bin').stat().st_size)
    if change=='deleted':(root/'raw.bin').unlink()
    if change=='extra':(root/'extra.raw').write_bytes(b'unbound')
    if change=='partial_inventory':rows.pop();receipt['files']=len(rows);receipt['physical_bytes']=sum(x['bytes'] for x in rows)
    if change=='duplicate':rows.append(deepcopy(rows[0]));receipt['files']+=1;receipt['physical_bytes']+=rows[0]['bytes']
    if change=='foreign_root':receipt['original_output']='another'
    if change=='bad_freeze':receipt['original_freeze_sha256']='0'*64
    if change=='missing_obligation':receipt['final_integrity_required']=False
    if change=='false_rehash_claim':receipt['raw_archive_rehashed']=True
    if change=='bad_count':receipt['files']+=1
    if change=='bad_total':receipt['physical_bytes']+=1
    if change=='traversal':rows[0]['path']='old/../old/freeze.json'
    if change in ('partial_inventory','duplicate','traversal'):
        with gzip.open(tmp_path/'inventory.jsonl.gz','wb') as stream:
            for row in rows:stream.write((c.canonical(row)+'\n').encode())
        receipt['inventory']=c.artifact(tmp_path/'inventory.jsonl.gz')
    item=write(tmp_path/'manifest.json',receipt)
    with pytest.raises((ValueError,FileNotFoundError)):
        a.verify_archive_manifest(item,root,c.sha(root/'freeze.json'),semantic_manifest=True)


def test_final_archive_cannot_skip_a_file_changed_while_later_file_is_hashed(tmp_path,monkeypatch):
    root,rows,receipt,item=archive(tmp_path,monkeypatch)
    actual_open=Path.open;changed=False
    def opened(path,*args,**kwargs):
        nonlocal changed
        if path==root/'raw.bin' and not changed:
            changed=True;(root/'freeze.json').write_bytes(b'later mutation\n')
        return actual_open(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',opened)
    with pytest.raises(ValueError,match='earlier file changed'):
        a.verify_archive_manifest(item,root,receipt['original_freeze_sha256'],semantic_manifest=True)


@pytest.mark.parametrize('indices',[list(range(800,804)),[1200,1201,1202,1542],[1200,1201,1201,1203],list(range(1201,1205))])
def test_qualification_cannot_select_prior_panel_or_interrupted_game(indices):
    with pytest.raises(ValueError):a.validate_qualification_panel([dict(spec=dict(game_index=i)) for i in indices])


def test_qualification_panel_is_exact_completed_block3_first_pairs():
    a.validate_qualification_panel([dict(spec=dict(game_index=i)) for i in range(1200,1204)])


@pytest.mark.parametrize('change',['none','wrong_attempt','unfulfilled_raw_obligation','waived_obligation'])
def test_final_integrity_requires_all_three_exact_attempt_archives(monkeypatch,change):
    def item(path,sha='a'*64):return dict(path=path,bytes=1,sha256=sha)
    roots=[c.ORIGINAL_OUT,c.ROOT/'outputs/splendorust_live4096_resume_20261121_01',c.FIRST_OUT]
    pins=['5bca0e8a48c26ab6cd0389bcfe6e0b207a0260bc7b3c532c2a7c6e69830ac785',
        '3f92822b88dae527fd08ff10626a4b0d276509c1c0136819774d12fee2863d66',
        '51e6eb11a3053d3f6b117250ba307222e88027dca77aed5e853adbbeaf50e7ea']
    freezes=[item((root/'freeze.json').relative_to(c.ROOT).as_posix(),sha) for root,sha in zip(roots,pins)]
    manifests=[item(f'manifest{i}') for i in range(3)]
    raw=[item((root/'raw.bin').relative_to(c.ROOT).as_posix()) for root in roots]
    docs={freezes[0]['path']:dict(recovery=dict(original_plan=freezes[1],preservation=manifests[1])),
          freezes[1]['path']:dict(recovery=dict(original_plan=freezes[2],preservation=manifests[2])),
          freezes[2]['path']:{},'import':dict(archive_obligations=item('obligations')),
          'obligations':dict(full_archive_integrity_required=True,artifacts=deepcopy(raw))}
    plan=dict(recovery=dict(original_plan=deepcopy(freezes[0]),preservation=manifests[0],inherited_audit=item('import')))
    if change=='wrong_attempt':plan['recovery']['original_plan']['sha256']='b'*64
    if change=='unfulfilled_raw_obligation':docs['obligations']['artifacts'][1]['sha256']='b'*64
    if change=='waived_obligation':docs['obligations']['full_archive_integrity_required']=False
    monkeypatch.setattr(a,'read_bound',lambda bound,boundary:deepcopy(docs[bound['path']]))
    calls=[]
    def checked(manifest,root,sha,*,semantic_manifest,boundary):
        index=roots.index(root);calls.append(index)
        assert manifest==manifests[index] and sha==pins[index] and semantic_manifest is (index==0)
        return dict(status='passed',files=1,physical_bytes=1),{raw[index]['path']:raw[index]}
    monkeypatch.setattr(a,'verify_archive_manifest',checked)
    if change=='none':
        result=a.verify_final_archive_integrity(plan)
        assert calls==[0,1,2] and result['files']==3 and result['obligations_verified']==3
        assert result['all_three_stopped_attempts_complete'] is True and result['semantic_reuse_only'] is False
    else:
        with pytest.raises(ValueError):a.verify_final_archive_integrity(plan)


@pytest.mark.parametrize('integrity_passes',[True,False])
def test_main_acceptance_inherits1200_and_requires_one_final_full_archive_pass(monkeypatch,integrity_passes):
    def item(name):return dict(path=name,bytes=1,sha256='a'*64)
    stages=[];replays=[]
    for block in range(4):
        games=[dict(spec=spec,candidate_points2=1,plies=1,reason='natural') for spec in schedule.stage_specs('main',block)]
        stages.append(dict(stage='main',block=block,receipt=item(f'stage{block}'),games=games,
            executions=[item('new-lanes')] if block==3 else [],
            monotonic_start=100+block*100,monotonic_end=150+block*100,unix_start=1000+block*100,unix_end=1050+block*100,
            proof=dict(decision_sources=[f'b{block}/d{i}' for i in range(400)],
                lane_proofs=[dict(decisions=400,timings=[1.]*400,failed_decisions=0)])))
        replays.append(dict(receipt=item(f'replay{block}'),execution=item('new-replay') if block==3 else item(f'old-replay{block}'),
            proof=dict(games=4,exact_decisions=4),monotonic_end=160+block*100,unix_end=1060+block*100))
    looks=[item(f'look{i}') for i in range(4)]
    imported=dict(inherited_stages=[x['receipt'] for x in stages[:3]],inherited_replays=[x['receipt'] for x in replays[:3]],
        inherited_looks=looks[:3],inherited_stage_proofs=stages[:3],inherited_replay_proofs=replays[:3],
        inherited_executions=[],logging_exception=dict(request_id='request-00004703',qualified=True))
    gate=types.SimpleNamespace(verify_original_evidence=lambda *args:deepcopy(imported))
    monkeypatch.setitem(sys.modules,c.PACKAGE+'.recovery_evidence_gate',gate)
    plan=dict(outcome_rule=a.s.OUTCOME_RULE,designated_candidate=a.s.DESIGNATED_CANDIDATE,
        worker_inputs=[],detached_fixture=item('fixture'),statistical_qualification=item('calibration'),
        pair_schedule=item('pairs'),recovery=dict(label='thrice_amended_recovered_benchmark'))
    summary=dict(schema='live4096_main_summary_v1',mode='main',plan=item('plan'),calibration=item('calibration'),
        stages=[x['receipt'] for x in stages],replays=[x['receipt'] for x in replays],analyses=looks,games=1600,
        executions=[item('new-lanes'),item('new-replay')])
    documents={'plan':plan,'calibration':{},'pairs':{'main':[]}}
    monkeypatch.setattr(a,'read_bound',lambda item,boundary=lambda:None:deepcopy(documents[item['path']]))
    monkeypatch.setattr(c,'verify',lambda *args:None)
    monkeypatch.setattr(a.q,'verify_qualification',lambda *args:True)
    monkeypatch.setattr(a,'audit_fixture',lambda *args:dict(status='passed'))
    calls=[]
    def audited(item,plan,*,stage,block,boundary,services=None):
        assert block==3;calls.append('new-stage');return deepcopy(stages[3])
    monkeypatch.setattr(a,'audit_stage',audited)
    monkeypatch.setattr(a,'audit_replay',lambda *args,**kwargs:deepcopy(replays[3]))
    monkeypatch.setattr(a,'verify_analysis_chain',lambda *args,**kwargs:[dict(decision={'stop':True},outcome={})])
    def integrity(plan,boundary):
        calls.append('full-integrity')
        if not integrity_passes:raise ValueError('Changed retained raw archive')
        return dict(status='passed',all_three_stopped_attempts_complete=True,all_file_bytes_rehashed=True)
    monkeypatch.setattr(a,'verify_final_archive_integrity',integrity)
    if not integrity_passes:
        with pytest.raises(ValueError,match='Changed retained raw archive'):a.verify_study(summary,plan)
    else:
        accepted=a.verify_study(summary,plan)
        assert accepted['qualified_prior_checkpoint_games_reused']==1200
        assert accepted['qualified_prior_whole_game_replays_reused']==12 and accepted['serial_replay_games']==16
        assert accepted['newly_completed_game_endings']==58 and accepted['disclosed_interrupted_move_retries']==12
        assert accepted['prior_disclosed_interrupted_move_retries']==8 and accepted['newly_disclosed_interrupted_move_retries']==4
        assert accepted['benchmark_label']=='thrice_amended_recovered_benchmark'
        assert accepted['final_raw_archive_integrity']['all_file_bytes_rehashed'] is True
    assert calls==['new-stage','full-integrity']
