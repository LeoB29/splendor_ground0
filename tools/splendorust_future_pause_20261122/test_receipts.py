"""Future-only cache qualification; no live experiment evidence is modified."""
from copy import deepcopy
import json
from pathlib import Path
import os
import subprocess
import pytest
from tools.splendorust_future_pause_20261122 import receipts as r


def save(root, name, value):
    (root/name).write_bytes((r.canonical(value)+'\n').encode('utf-8'))
    return r.artifact(root, name)


@pytest.fixture
def fixture(tmp_path):
    root=tmp_path
    for name in ('rules','model','source','schedule','checker','tail','old_raw_archive'):
        (root/name).write_bytes(('exact '+name).encode())
    scope=dict(run_id='future-fixture',science_sha256=r.digest('science'),
        rules=[r.artifact(root,'rules')],models=[r.artifact(root,'model')],
        sources=[r.artifact(root,'source')],schedule=[r.artifact(root,'schedule')],
        model_deadline_utc=2000000000,total_deadline_utc=2000000100)
    inventory={k:dict(count=len(v),sha256=r.digest(v)) for k,v in
               [('games',['g0','g1']),('decisions',['g0p0','g1p0']),('replays',['g0'])]}
    checkers=[r.artifact(root,'checker')]
    receipt=dict(schema=r.RECEIPT_SCHEMA,status='passed',complete=True,
        scope_sha256=r.digest(scope),inventory=inventory,checker_sources=checkers,
        checks={k:True for k in r.CHECKS})
    receipt_item=save(root,'semantic.json',receipt)
    args=dict(scope=scope,sequence=1,previous_sha256=r.digest('trusted previous checkpoint'),
        coordinator_state=dict(phase='paused_at_verified_boundary',lane_states=[dict(lane=0,next_game='g2')],db_sha256=r.digest('db')),
        inventory=inventory,verification_receipts=[receipt_item],checker_sources=checkers,
        new_tail=[r.artifact(root,'tail')])
    built=r.build_checkpoint(root,**args)
    written=r.write_checkpoint(root,'checkpoint.json',built['capsule'])
    verify=dict(expected_scope=scope,expected_sequence=1,expected_previous_sha256=args['previous_sha256'],
        trusted_tip_sha256=built['digest'],trusted_checker_sources=checkers,expected_inventory=inventory)
    return dict(root=root,args=args,receipt=receipt,receipt_item=receipt_item,built=built,written=written,verify=verify)


def check(f,**overrides):
    args=deepcopy(f['verify']);args.update(overrides)
    return r.verify_checkpoint(f['root'],f['written']['artifact'],**args)


def test_fast_reuse_honestly_does_not_rehash_old_raw(fixture,monkeypatch):
    f=fixture;(f['root']/'old_raw_archive').write_bytes(b'changed old archive')
    original=r.artifact;opened=[]
    def observed(root,relative,**kwargs):
        opened.append(relative)
        assert relative!='old_raw_archive'
        return original(root,relative,**kwargs)
    monkeypatch.setattr(r,'artifact',observed)
    result=check(f)
    assert result['status']=='passed_semantic_checkpoint_reuse'
    assert result['raw_archive_rehashed'] is False and result['final_integrity_required'] is True
    assert result['scientific_acceptance_granted'] is False
    assert {'checkpoint.json','semantic.json','rules','model','source','schedule','checker','tail'}<=set(opened)


@pytest.mark.parametrize('field,value',[('run_id','foreign-run'),('science_sha256','0'*64),
 ('model_deadline_utc',2000000001),('total_deadline_utc',2000000101)])
def test_cross_run_science_and_deadline_changes_rejected(fixture,field,value):
    scope=deepcopy(fixture['verify']['expected_scope']);scope[field]=value
    with pytest.raises(ValueError):check(fixture,expected_scope=scope)


@pytest.mark.parametrize('name',['rules','model','source','schedule','checker','tail','semantic.json','checkpoint.json'])
def test_bound_bytes_corruption_rejected(fixture,name):
    (fixture['root']/name).write_bytes(b'corruption')
    with pytest.raises(ValueError):check(fixture)


def test_stale_tip_and_wrong_chain_rejected(fixture):
    for change in (dict(trusted_tip_sha256=r.digest('older checkpoint')),
                   dict(expected_sequence=2),dict(expected_sequence=True),
                   dict(expected_previous_sha256=r.digest('other predecessor'))):
        with pytest.raises(ValueError):check(fixture,**change)


def test_wrong_inventory_rejected(fixture):
    inventory=deepcopy(fixture['verify']['expected_inventory']);inventory['games']['count']-=1
    with pytest.raises(ValueError):check(fixture,expected_inventory=inventory)


def test_foreign_qualified_checker_rejected(fixture):
    (fixture['root']/'foreign_checker').write_bytes(b'not the approved checker')
    with pytest.raises(ValueError):check(fixture,trusted_checker_sources=[r.artifact(fixture['root'],'foreign_checker')])


@pytest.mark.parametrize('change',[{'status':'failed'},{'complete':False},
 {'schema':'some_unqualified_receipt'},{'scope_sha256':'0'*64}])
def test_failed_incomplete_foreign_receipts_cannot_be_sealed(fixture,change):
    f=fixture;receipt=deepcopy(f['receipt']);receipt.update(change)
    args=deepcopy(f['args']);args['verification_receipts']=[save(f['root'],'bad_receipt.json',receipt)]
    with pytest.raises(ValueError):r.build_checkpoint(f['root'],**args)


@pytest.mark.parametrize('check_name',r.CHECKS)
def test_each_required_semantic_check_must_pass(fixture,check_name):
    f=fixture;receipt=deepcopy(f['receipt']);receipt['checks'][check_name]=False
    args=deepcopy(f['args']);args['verification_receipts']=[save(f['root'],'bad_receipt.json',receipt)]
    with pytest.raises(ValueError):r.build_checkpoint(f['root'],**args)


def test_nonempty_inventory_cannot_omit_receipt(fixture):
    args=deepcopy(fixture['args']);args['verification_receipts']=[]
    with pytest.raises(ValueError):r.build_checkpoint(fixture['root'],**args)


def test_duplicate_receipt_and_tail_aliases_rejected(fixture):
    for key in ('verification_receipts','new_tail'):
        args=deepcopy(fixture['args']);args[key].append(args[key][0])
        with pytest.raises(ValueError):r.build_checkpoint(fixture['root'],**args)


@pytest.mark.parametrize('path',['../outside','/absolute','C:/absolute','x/../tail','x//tail',
 'x\\tail','tail:stream','tail.','tail ','CON','x/NUL.txt','.',''])
def test_path_escape_and_windows_aliases_rejected(fixture,path):
    with pytest.raises(ValueError):r.safe_path(fixture['root'],path,existing=False)


def test_symlink_escape_rejected(fixture,tmp_path):
    root=fixture['root'];outside=root.parent/'outside_receipt_data';outside.mkdir(exist_ok=True)
    (outside/'data').write_text('outside')
    try:(root/'linked').symlink_to(outside,target_is_directory=True)
    except OSError:pytest.skip('This OS account cannot create a symlink')
    with pytest.raises(ValueError):r.artifact(root,'linked/data')


@pytest.mark.skipif(os.name!='nt',reason='Windows junction counterexample')
def test_windows_directory_junction_escape_rejected(fixture):
    root=fixture['root'];outside=root.parent/'outside_junction_data';outside.mkdir(exist_ok=True)
    (outside/'data').write_bytes(b'outside')
    quote=lambda p:"'"+str(p).replace("'","''")+"'"
    command='New-Item -ItemType Junction -Path '+quote(root/'junction')+' -Target '+quote(outside)+' -ErrorAction Stop | Out-Null'
    result=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',command],capture_output=True)
    assert result.returncode==0,result.stderr.decode(errors='replace')
    with pytest.raises(ValueError):r.artifact(root,'junction/data')


def test_duplicate_json_key_rejected_even_with_matching_physical_hash(fixture):
    f=fixture;(f['root']/'checkpoint.json').write_bytes(b'{"schema":"x","schema":"y"}\n')
    f['written']['artifact']=r.artifact(f['root'],'checkpoint.json')
    with pytest.raises(ValueError,match='Duplicate JSON key'):check(f)


def test_resealed_false_integrity_claim_rejected(fixture):
    f=fixture;capsule=deepcopy(f['built']['capsule'])
    capsule['payload']['raw_archive_rehashed']=True
    capsule['payload_sha256']=r.digest(capsule['payload'])
    item=save(f['root'],'false_integrity.json',capsule)
    args=deepcopy(f['verify']);args['trusted_tip_sha256']=r.digest(capsule)
    with pytest.raises(ValueError):r.verify_checkpoint(f['root'],item,**args)


def test_self_asserted_tip_does_not_authorize_swapped_state(fixture):
    f=fixture;capsule=deepcopy(f['built']['capsule'])
    capsule['payload']['coordinator_state']['db_sha256']=r.digest('changed DB')
    capsule['payload']['coordinator_state_sha256']=r.digest(capsule['payload']['coordinator_state'])
    capsule['payload_sha256']=r.digest(capsule['payload'])
    item=save(f['root'],'swapped_state.json',capsule)
    with pytest.raises(ValueError):r.verify_checkpoint(f['root'],item,**f['verify'])


def test_exclusive_checkpoint_publication(fixture):
    with pytest.raises(ValueError):r.write_checkpoint(fixture['root'],'checkpoint.json',fixture['built']['capsule'])


def test_genesis_chain_rules(fixture):
    args=deepcopy(fixture['args']);args.update(sequence=0,previous_sha256=None)
    genesis=r.build_checkpoint(fixture['root'],**args)
    assert genesis['capsule']['payload']['sequence']==0
    for sequence,previous in [(0,r.digest('bad')),(1,None),(-1,None),(True,None)]:
        args.update(sequence=sequence,previous_sha256=previous)
        with pytest.raises(ValueError):r.build_checkpoint(fixture['root'],**args)


def test_bound_ordered_ids_are_counted_and_hashed(fixture):
    f=fixture;receipt=deepcopy(f['receipt'])
    receipt['evidence']=dict(ordered_ids=dict(games=['g0','g1'],decisions=['g0p0','g1p0'],replays=['g0']),
                            archive_manifests=[{'path':'not_opened_archive_manifest','bytes':100,'sha256':'0'*64}],lane_snapshots={'lane':0})
    args=deepcopy(f['args']);args['verification_receipts']=[save(f['root'],'with_ids.json',receipt)]
    r.build_checkpoint(f['root'],**args)
    receipt['evidence']['ordered_ids']['decisions'].reverse()
    args['verification_receipts']=[save(f['root'],'swapped_ids.json',receipt)]
    with pytest.raises(ValueError):r.build_checkpoint(f['root'],**args)


def test_repeated_inventory_identity_rejected():
    with pytest.raises(ValueError):r.inventory_from_ids(games=['g0','g0'],decisions=[],replays=[])


def test_unread_archive_attestation_still_rejects_traversal(fixture):
    f=fixture;receipt=deepcopy(f['receipt'])
    receipt['evidence']={'archive_manifests':[{'path':'../foreign_archive','bytes':1,'sha256':'0'*64}]}
    args=deepcopy(f['args']);args['verification_receipts']=[save(f['root'],'escaped_archive.json',receipt)]
    with pytest.raises(ValueError):r.build_checkpoint(f['root'],**args)


def test_historical_archive_attestation_is_not_fresh_verification(fixture,monkeypatch):
    f=fixture;receipt=deepcopy(f['receipt'])
    receipt['evidence']={'archive_manifests':[r.artifact(f['root'],'old_raw_archive')]}
    args=deepcopy(f['args']);args['verification_receipts']=[save(f['root'],'archive_receipt.json',receipt)]
    built=r.build_checkpoint(f['root'],**args)
    item=r.write_checkpoint(f['root'],'archive_checkpoint.json',built['capsule'])['artifact']
    (f['root']/'old_raw_archive').write_bytes(b'archive changed after historical verification')
    original=r.artifact
    def observed(root,relative,**kwargs):
        assert relative!='old_raw_archive'
        return original(root,relative,**kwargs)
    monkeypatch.setattr(r,'artifact',observed)
    verify=deepcopy(f['verify']);verify['trusted_tip_sha256']=built['digest']
    result=r.verify_checkpoint(f['root'],item,**verify)
    assert result['previously_verified_evidence_reused'] is True
    assert result['raw_archive_rehashed'] is False
    assert result['final_integrity_required'] is True
    assert result['scientific_acceptance_granted'] is False
