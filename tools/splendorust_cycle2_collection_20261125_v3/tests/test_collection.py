"""Saved/synthetic counterexamples. No models, native search or production games."""
from copy import deepcopy
from pathlib import Path
import time
import pytest
from tools.splendorust_cycle2_collection_20261125_v3 import common as c,schedule,audit,data,control,qualification
from tools.splendorust_future_pause_20261122.coordinator import Coordinator
from tools import future_training_rules_20261021 as guard
from tools.external_strength_screen_20261018 import rules

@pytest.fixture
def workspace(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'ROOT',tmp_path);monkeypatch.setattr(c,'PREP',tmp_path/'outputs/prep')
    monkeypatch.setattr(c,'OUT',tmp_path/'outputs/out')
    c.PREP.mkdir(parents=True);c.OUT.mkdir(parents=True)
    return tmp_path

def test_exact_fresh_schedule():
    plan=schedule.build();specs=plan['specifications']
    assert len(specs)==4352 and len(plan['cells'])==272
    assert {split:sum(s['split']==split for s in specs) for split in schedule.COUNTS}==schedule.COUNTS
    assert all(len(cell['specifications'])==16 for cell in plan['cells'])
    assert len({s['seed_decimal'] for s in specs+schedule.engineering()})==4356
    for split,count in schedule.COUNTS.items():
        assert sum(s['split']==split and s['start_player']==0 for s in specs)==count//2
    with pytest.raises(ValueError):schedule.assert_disjoint([specs[0]['seed_decimal']])

def test_atomic_compressed_publication(workspace):
    path=c.OUT/'new/moves/0000.json';value={'complete':'evidence'*1000}
    item=c.save(path,value)
    assert c.read_artifact(item)==value
    assert not list(path.parent.glob('*.pending.*'))
    with pytest.raises(ValueError):c.save(path,{'changed':True})
    assert c.save_once(path,value)==item
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):c.read_artifact(item)

@pytest.mark.parametrize('name',['../outside.json','outputs/out/../escape.json','outputs/out/NUL.json','outputs/out/a:stream','outputs/out/a.','outputs//out/x'])
def test_invalid_path_rejected(workspace,name):
    with pytest.raises(ValueError):c.save(name,{})

def test_writes_outside_new_namespaces_rejected(workspace):
    with pytest.raises(ValueError):c.save(workspace/'outputs/old/result.json',{})

def proof(lane):
    ident=dict(pid=10000+lane,created=1234.)
    return dict(status='passed',actual_exit_confirmed=True,all_identities_absent=True,cleanup_errors=[],
        actual_job_empty=True,identities=[ident],exit_codes=[0],worker_identity=ident,observed_owned_identities=[ident],
        job_membership_observations=[],ownership_method='synthetic',all_job_members_accounted=True,
        job_accounting=dict(total=1,active=0,terminated=0),clean_exit_claimed=True,forced_retirement=False)

def make_closed_cell(workspace,monkeypatch,move_count=2):
    root=c.OUT/'cell';root.mkdir();folder=root/'epoch_0000';folder.mkdir()
    specs=schedule.engineering();plan={'teacher':{'model_id':c.TEACHER,'weights_sha256':c.WEIGHTS},'cpus':[0,2,4,6]}
    plan_item=c.save(c.OUT/'inputs/plan.json',plan);release=c.save(c.OUT/'inputs/release.json',{'synthetic':True})
    config=dict(plan=plan_item,release=release,cell_id='engineering',specs=specs,engineering=True,require_semantic_seal=True)
    c.save(root/'config.json',config)
    c.save(folder/'owner.json',dict(synthetic=True,plan=plan_item))
    coord=Coordinator.create(root/'coordinator.sqlite',lanes={i:dict(game_id=s['game_id'],state=data.initial_snapshot(s),
        lease=dict(spec=s,plan=plan_item,cell_id='engineering')) for i,s in enumerate(specs)},
        model_deadline_utc=time.time()+600,total_deadline_utc=time.time()+900,provenance=config)
    # Creation returns an instance in the qualified coordinator.
    control.publish_coordinator_ready(root,config,coord)
    source={'synthetic_guard':True};records={}
    for lane,spec in enumerate(specs):
        base=folder/f'lane_{lane}';service=base/'service';ident=proof(lane)['worker_identity']
        c.save(base/'start.json',coord.lane_snapshot(lane));c.save(base/'runtime_sources.json',dict(identity=ident,sources=source))
        c.save(service/'runtime_sources.json',dict(identity=ident,sources=source))
        c.save(service/'ready.json',dict(status='ready',backend='r0_capture',identity=ident,native=[ident]))
        c.save(service/'teacher_identity.json',dict(teacher=plan['teacher']))
        c.save(service/'actual_runtime_qualification.json',dict(status='passed'))
        c.save(service/'runtime_final.json',dict(status='passed',model_id=c.TEACHER,weights_sha256=c.WEIGHTS,
            all_modules_eval=True,optimizer_created=False,model_updates=0))
        c.save(service/'actual_exit.json',proof(lane));records[lane]=[]
        for ply in range(move_count):
            state=coord.lane_snapshot(lane)['state'];decoded=guard.decode_training_snapshot(state)
            action=rules.CorrectedEnv().legal_actions(decoded)[0]
            after=rules.serialize_snapshot(rules.CorrectedEnv().step(decoded,action))
            token=coord.try_dispatch(lane,epoch=0,game_id=spec['game_id'],ply=ply,before_sha256=c.digest(state),owner=dict(synthetic=True))
            result={'synthetic':True};packet=c.save(service/'responses'/f'{ply+1:08d}.json',{'synthetic':True})
            clock=dict(token_id=token['token_id'],status='ok',accepted=True,received_monotonic=time.monotonic(),
                received_utc=time.time(),response_sha256=c.digest(result),source=packet)
            response=coord.record_response(token['token_id'],response_sha256=c.digest(result),receipt=clock)
            forensic=c.save(service/'forensic'/f'{ply:08d}.json',dict(placement=dict(service=ident,
                service_cpus=[plan['cpus'][lane]],native=[dict(identity=ident,cpus=[plan['cpus'][lane]])])))
            row=dict(game_id=spec['game_id'],spec=spec,lane=lane,teacher=plan['teacher'],ply=ply,before=state,after=after,
                dispatch=token,clock=clock,result=result,forensic=forensic)
            item=c.save(root/'games'/spec['game_id']/'moves'/f'{ply:04d}.json',row)
            transition=dict(token_id=token['token_id'],before_sha256=c.digest(state),after_sha256=c.digest(after),
                response_sha256=c.digest(result),next_ply=ply+1,source=item)
            coord.commit_transition(token['token_id'],receipt_sha256=response['sha256'],state=after,transition=transition,terminal=after['state']['terminal'])
            c.save(base/'dispatches'/f'{token["token_id"]}.json',dict(token=token,before=state))
            c.save(service/'inference'/f'{ply:08d}.json',{'synthetic':True})
            records[lane].append(item)
    coord.request_pause('synthetic-pause','Synthetic controller chain only')
    for lane in range(4):
        base=folder/f'lane_{lane}';state=coord.lane_snapshot(lane)
        custody=c.save(base/'custody.json',dict(synthetic=True))
        cp=coord.checkpoint_lane(lane,epoch=0,expected_head=state['head'],custody=custody)
        cleanup=proof(lane);c.save(base/'outer_cleanup.json',cleanup)
        c.save(base/'result.json',dict(status='drained',epoch=0,lane=lane,identity=cleanup['worker_identity'],
            checkpoint=cp,cleanup=cleanup,records=records[lane],custody=custody))
        coord.acknowledge_cleanup(lane,epoch=0,checkpoint_sha256=cp['sha256'],cleanup_receipt=cleanup)
    cp=coord.finalize_pause();cp_item=c.save(folder/'checkpoint.json',cp)
    c.save(folder/'execution.json',dict(status='paused',all_actual_exits=True,checkpoint=cp_item))
    monkeypatch.setattr(audit,'verify_cleanup',lambda p:True)
    monkeypatch.setattr(audit,'verify_observations',lambda p:True)
    monkeypatch.setattr(audit,'absent',lambda p:True)
    monkeypatch.setattr(control,'absent',lambda p:True)
    monkeypatch.setattr(data,'validate_row',lambda *args:True)
    return root,plan,coord,source

def test_real_coordinator_exhaustive_saved_tail(workspace,monkeypatch):
    root,plan,coord,source=make_closed_cell(workspace,monkeypatch)
    value=audit.audit_epoch(root,plan,coord,0,runtime_sources=source)
    assert len(value['new_moves'])==8 and value['scientific_acceptance'] is False
    item=audit.closed_snapshot(root);saved=audit.SavedCoordinator(item)
    assert audit.audit_epoch(root,plan,saved,0,runtime_sources=source)['move_ids']==value['move_ids']
    assert audit.reuse_guard(root,item)['status']=='passed'

@pytest.mark.parametrize('mutation',['omit','reorder','alien_spec','head','cleanup','extra_response'])
def test_saved_tail_mutations_fail(workspace,monkeypatch,mutation):
    root,plan,coord,source=make_closed_cell(workspace,monkeypatch)
    base=root/'epoch_0000/lane_0';path=base/'result.json';value=c.read(path)
    if mutation=='omit':value['records']=value['records'][:-1]
    elif mutation=='reorder':value['records']=value['records'][::-1]
    elif mutation=='cleanup':value['cleanup']['exit_codes']=[1]
    elif mutation=='extra_response':c.save(base/'service/responses/00000003.json',{})
    elif mutation=='head':
        with coord._db(True) as db:
            row=coord._lane(db,0);row['head']='0'*64;coord._put_lane(db,row)
    elif mutation=='alien_spec':
        first=value['records'][0];raw=c.read_artifact(first);raw['spec']['game_id']='alien'
        c.safe_path(first['path']).write_text(c.canonical(raw))
    path.write_text(c.canonical(value))
    with pytest.raises((ValueError,KeyError,AssertionError)):
        audit.audit_epoch(root,plan,coord,0,runtime_sources=source)

def test_coordinator_requires_seal_not_just_wrapper(workspace,monkeypatch):
    root,plan,coord,source=make_closed_cell(workspace,monkeypatch)
    meta=coord.meta_snapshot();cp=coord.read_checkpoint(meta['checkpoint_id'])
    with pytest.raises(ValueError,match='semantic seal'):
        coord.resume(checkpoint_id=cp['checkpoint_id'],checkpoint_sha256=cp['checkpoint_sha256'],
            handoff_id='unsealed',requester={'explicit_resume':True})

def test_real_coordinator_audit_seal_single_use_resume(workspace,monkeypatch):
    root,plan,coord,source=make_closed_cell(workspace,monkeypatch)
    checked=audit.audit_epoch(root,plan,coord,0,runtime_sources=source)
    snapshot=audit.closed_snapshot(root)
    audit_item=c.save(c.OUT/'audit/independent_audit.json',checked)
    execution=c.save(c.OUT/'audit/synthetic_exit.json',dict(synthetic=True,actual_model_processes=0))
    plan['worker_inputs']=[]
    monkeypatch.setattr(control.collector,'load',lambda _: (c.read(root/'config.json'),plan,{},coord))
    monkeypatch.setattr(c,'boundary',lambda *args,**kwargs:None)
    observed=[]
    validate=lambda receipt,result:observed.append((receipt,result))
    seal=control.seal_epoch(root,audit_item,execution,validate_actual_exit=validate)
    assert seal['epoch']==0 and observed==[(execution,audit_item)]
    resumed=control.resume(root,handoff_id='once',explicit_resume=True,validate_actual_exit=validate)
    assert resumed['epoch']==1
    with pytest.raises(ValueError,match='current closed authority'):audit.reuse_guard(root,snapshot)
    with pytest.raises(ValueError):control.resume(root,handoff_id='twice',explicit_resume=True,validate_actual_exit=validate)

def test_graph_capture_delegate_is_source_bound():
    from tools.splendorust_cycle2_collection_20261125_v3 import adapters
    from tools.splendorust_selfplay_pilot_budget_20261102.capture_adapter import CaptureOpponent
    assert adapters.Teacher.exchange is CaptureOpponent.exchange
    assert adapters.Teacher._finish is CaptureOpponent._finish
    assert adapters.source_equivalence()['models_run']==0

def test_full_closed_input_closure_fresh_content(workspace,monkeypatch):
    from tools.splendorust_phased_verification_20261124.content import FreshContentEpoch
    root,plan,coord,source=make_closed_cell(workspace,monkeypatch)
    item=c.read(root/'config.json')['plan'];plan.update(worker_inputs=[item],global_plan=item,schedule=item,qualification_cases=item)
    closure=audit.input_closure(root,plan,phase_inputs={'plan_item':item})
    epoch=FreshContentEpoch(c.ROOT);epoch.verify_closure(closure['artifacts'],closure['path_sets'],closure['absences']);epoch.finish()
    original=next(x for x in closure['artifacts'] if x['path'].endswith('moves/0000.json'))
    c.safe_path(original['path']).write_bytes(b'changed')
    with pytest.raises(ValueError):
        FreshContentEpoch(c.ROOT).verify_closure(closure['artifacts'],closure['path_sets'],closure['absences'])

def test_absent_games_directory_bound_in_closure(workspace,monkeypatch):
    from tools.splendorust_phased_verification_20261124.content import FreshContentEpoch
    root,plan,coord,source=make_closed_cell(workspace,monkeypatch,move_count=0)
    item=c.read(root/'config.json')['plan'];plan.update(worker_inputs=[item],global_plan=item,schedule=item,qualification_cases=item)
    closure=audit.input_closure(root,plan,phase_inputs={'plan_item':item})
    assert (root/'games').relative_to(c.ROOT).as_posix() in closure['absences']
    (root/'games').mkdir()
    with pytest.raises(ValueError):
        FreshContentEpoch(c.ROOT).verify_closure(closure['artifacts'],closure['path_sets'],closure['absences'])

def test_final_inventory_is_lossless_and_compact(workspace):
    import gzip,hashlib,json
    items=[{'path':'x','bytes':12,'sha256':'a'*64}]*100
    saved=c.save_inventory(c.OUT/'inventory.jsonl.gz',items)
    raw=gzip.decompress(c.safe_path(saved['artifact']['path']).read_bytes())
    assert [json.loads(x) for x in raw.splitlines()]==items
    assert hashlib.sha256(raw).hexdigest()==saved['raw_sha256']
    assert len(raw)==saved['raw_bytes'] and saved['records']==100

def test_cross_boot_clean_resume_refuses(workspace,monkeypatch):
    root,plan,coord,source=make_closed_cell(workspace,monkeypatch)
    monkeypatch.setattr(control.collector,'load',lambda _: (c.read(root/'config.json'),plan,{},coord))
    monkeypatch.setattr(control,'boot_id',lambda:'different-boot')
    with pytest.raises(ValueError,match='Cross-boot'):
        control.resume(root,handoff_id='forbidden',explicit_resume=True,validate_actual_exit=lambda *a:None)

@pytest.mark.parametrize('mutation',[None,'wrong_prefix','skipped_cursor','failed','new_deadline','new_teacher','complete','missing_close'])
def test_replay_pause_prefix_scope(mutation):
    from tools.splendorust_cycle2_collection_20261125_v3.replay import validate_prefix
    selection=[{'original':{'path':f'move{i}'},'spec':{'game_id':'fixed'}} for i in range(3)]
    release={'model_unix_deadline':100.,'unix_deadline':200.};teacher={'model_id':'larger_r0'}
    prior=dict(status='paused_selected_replays',selection_sha256=c.digest(selection),teacher=teacher,
        original_deadlines={'model':100.,'total':200.},next_index=1,checks=[{'original':selection[0]['original']}],
        all_actual_services_closed=True,game_replacements=0)
    if mutation=='wrong_prefix':prior['checks'][0]['original']=selection[1]['original']
    elif mutation=='skipped_cursor':prior['next_index']=2
    elif mutation=='failed':prior['status']='failed'
    elif mutation=='new_deadline':prior['original_deadlines']['model']=101.
    elif mutation=='new_teacher':prior['teacher']={'model_id':'larger_r1'}
    elif mutation=='complete':prior['status']='passed_selected_replays'
    elif mutation=='missing_close':prior['all_actual_services_closed']=False
    if mutation is None:assert validate_prefix(prior,selection,teacher,release)==1
    else:
        with pytest.raises(ValueError):validate_prefix(prior,selection,teacher,release)

def test_graph_metadata_names_actual_teacher(workspace,monkeypatch):
    from types import SimpleNamespace
    from tools.splendorust_cycle2_collection_20261125_v3 import adapters
    from tools.splendorust_inference_opt_20261025 import graph
    def build(model,folder,writer):
        value={'checkpoint_sha256':'historical','weights_before_sha256':'same','weights_after_sha256':'same'}
        writer(folder/'graph_identity.json',value)
        return SimpleNamespace(identity=value)
    monkeypatch.setattr(graph,'build_graph',build)
    manifest={'source_checkpoint':{'sha256':'actual-r0-source'},'checkpoint':{'sha256':'actual-r0-state'}}
    result=adapters.bound_graph(None,manifest,c.OUT/'graph')
    assert result.identity['model_id']=='larger_r0' and result.identity['accepted_weights_sha256']==c.WEIGHTS
    assert result.identity['checkpoint_sha256']=='actual-r0-source' and result.identity['state_only_sha256']=='actual-r0-state'

def test_capture_reference_mismatch_rejected():
    trace={'profile_id':'capture','forced_pass':True,'phases':[]}
    row={'action':{'a':1},'trace':trace,'training_capture':{'eligible':False}}
    reference={'action':{'a':1},'diagnostics':dict(trace,profile_id='research')}
    assert qualification.compare_capture_reference(row,reference)['status']=='passed'
    reference['action']={'a':2}
    with pytest.raises(ValueError):qualification.compare_capture_reference(row,reference)
