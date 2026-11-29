"""Callable component for the root's qualified owned-phase controller."""
from pathlib import Path
from . import common as c,data,collector,control,audit,replay,qualification
from tools.splendorust_future_pause_20261122.coordinator import Coordinator

def verified_phase(execution_item,mode,plan,*,expected_result=None,cell_root=None):
    """Validate the original outer exit, then its exact inner-result projection."""
    from tools.splendorust_cycle2_20261125.execution_v3 import validate_exit
    receipt=c.read_artifact(execution_item);outer=validate_exit(receipt)
    request=c.read_artifact(receipt['request'])
    c.require(request['component']=='collection' and request['mode']==mode and request['plan']==plan['global_plan'],
        'Exact owned collection phase role and original scientific plan')
    if cell_root is not None:
        c.require(c.safe_path(request['inputs']['cell_root'])==c.safe_path(cell_root), 'Actual phase belongs to this exact cell')
    payload=outer['payload']
    c.require(type(payload) is dict and set(payload)=={'result'}, 'Exact collection inner-result projection')
    if expected_result is not None:c.require(payload['result']==expected_result, 'Actual worker exit binds this exact result')
    return c.read_artifact(payload['result']),payload['result']

def previous_audit(root,coord,epoch,plan):
    if epoch==0:return None
    seal=coord.read_checkpoint_seal(epoch-1);c.require(seal is not None, 'Previous independently sealed tail required')
    capsule=c.read_artifact(seal['anchor']['capsule'])
    c.require(c.digest(capsule)==seal['anchor']['tip_sha256'] and capsule['epoch']==epoch-1,
        'Previous coordinator-authorized semantic capsule')
    value,_=verified_phase(capsule['audit_actual_exit'],'audit',plan,expected_result=capsule['audit'])
    return value['epoch_audit'] if 'epoch_audit' in value else value

def audit_cell(root,plan,epoch_audit,replay_result,boundary):
    config=c.read(root/'config.json')
    c.require(replay_result['status']=='passed_selected_replays' and replay_result['cell']==config['cell_id'], 'Selected replay gate for exact cell')
    replay_custody=audit.verify_replay_segments(replay_result,plan,epoch_audit['corrected_sources'])
    expected=[];games=[];roots=0;exclusions={}
    for spec in config['specs']:
        boundary();item=c.artifact(root/'games'/spec['game_id']/'game.json');document=c.read_artifact(item,boundary)
        c.require(document['teacher']==plan['teacher'], 'Same explicit teacher in every game')
        loaded=data.load_game(document,spec,boundary=boundary);roots+=loaded['eligible_roots']
        from tools.splendorust_gpu_collector_20261105.audit import independent_example
        by_ply={x['ply']:x for x in loaded['examples']}
        for move_item in document['rows']:
            move=c.read_artifact(move_item,boundary);independent=independent_example(move,winner=document['winner'],terminal=True)
            c.require(independent['eligible']==(move['ply'] in by_ply), 'Independent target eligibility')
            if independent['eligible']:
                actual=by_ply[move['ply']]
                for key in ('tokens','policy','mask','actor','value','ply','root_input_sha256','authoritative_legal_actions'):
                    c.require(actual[key]==independent[key], 'Unchanged independent target reconstruction '+key)
        full=replay_result['selection']=='all_engineering_moves'
        c.require(not full or config['engineering'] is True, 'Whole-game replay only in excluded engineering cell')
        expected+=(document['rows'] if full else audit.selected_replays(document));games.append(dict(spec=spec,document=item))
    c.require([x['original'] for x in replay_result['checks']]==expected, 'All prospectively selected replay obligations exactly once')
    for check in replay_result['checks']:
        audit.verify_replay(check['original'],check['replay'])
        row=c.read_artifact(check['replay']);placement=c.read_artifact(row['forensic'])['placement']
        c.require(placement['service_cpus']==[plan['cpus'][row['lane']]] and
            all(x['cpus']==[plan['cpus'][row['lane']]] for x in placement['native']), 'Actual alternate replay core')
    return dict(status='accepted_cycle2_cell',cell_id=config['cell_id'],engineering=config['engineering'],
        games=games,game_count=len(games),eligible_roots=roots,replay_count=len(expected),
        epoch_audit=epoch_audit,teacher=plan['teacher'],training_updates=0,replay_custody=replay_custody)

def acceptance(plan,inputs,boundary,folder):
    from tools.splendorust_phased_verification_20261124.content import FreshContentEpoch
    schedule=c.read_artifact(plan['schedule']);cells=[];games=[]
    archive={};sets={};absences=set()
    def bind(item):
        key=item['path'];c.require(key not in archive or archive[key]==item, 'One exact byte identity per final artifact');archive[key]=item
    c.require(len(inputs['cell_executions'])==272, 'All272 cell audits required')
    for expected,item in zip(schedule['cells'],inputs['cell_executions'],strict=True):
        boundary();value,result_item=verified_phase(item,'audit',plan)
        c.require(value['status']=='accepted_cycle2_cell' and value['cell_id']==expected['cell_id'] and
            value['engineering'] is False and [x['spec'] for x in value['games']]==expected['specifications'],
            'Every production cell accepted in fixed order; no engineering substitution')
        cells.append(result_item);games+=value['games']
        bind(result_item);bind(item)
        for artifact in value['verified_input_inventory']:bind(artifact)
        for path_set in value['verified_path_sets']:
            c.require(sets.setdefault(path_set['root'],path_set)==path_set, 'One exact closed directory inventory');
        absences.update(value['verified_absences'])
        for game in value['games']:bind(game['document'])
    c.require(len(games)==4352 and len({x['spec']['game_id'] for x in games})==4352, 'Exactly all fresh official games')
    # A single complete content pass remains mandatory; cached semantic proofs do not replace these bytes.
    for item in cells:
        cell=c.read_artifact(item,boundary)
        for descriptor in cell['epoch_audit']['archive']:bind(descriptor)
    items=sorted(archive.values(),key=lambda x:x['path'])
    fresh=FreshContentEpoch(c.ROOT,boundary=boundary,external_inputs=[x for x in items if Path(x['path']).is_absolute()])
    checked=fresh.verify_closure(items,list(sets.values()),sorted(absences));finished=fresh.finish()
    inventory=c.save_inventory(folder/'raw_integrity_inventory.jsonl.gz',items)
    return dict(status='accepted_cycle2_collection',teacher=plan['teacher'],plan=inputs['plan_item'],schedule=plan['schedule'],
        games=games,cell_audits=cells,training_games=4096,assessment_games=256,
        fresh_training_only=True,engineering_excluded=True,training_updates=0,
        raw_integrity=dict(status='passed',files=len(archive),bytes=sum(x['bytes'] for x in archive.values()),
            inventory=inventory,fresh_content=checked,finished=finished))

def run_mode(mode,plan,inputs,folder,boundary,runtime_sources,release):
    folder=c.safe_path(folder,output=True);folder.mkdir(parents=True,exist_ok=False)
    c.validate_plan(plan);c.require(c.read_artifact(inputs['plan_item'])==plan, 'Exact effective implementation plan')
    c.require(runtime_sources is not None, 'Owning worker corrected startup receipt')
    if mode=='qualification':value=qualification.run(plan,folder,release,boundary,runtime_sources)
    elif mode=='collect':
        root=c.safe_path(inputs['cell_root'],output=True)
        cell=inputs['cell'];engineering=inputs.get('engineering',False)
        if not root.exists():control.create_cell(root,inputs['plan_item'],inputs['release_item'],cell,engineering=engineering)
        else:
            config=c.read(root/'config.json')
            c.require(config['plan']==inputs['plan_item'] and config['release']==inputs['release_item'] and
                config['cell_id']==cell['cell_id'] and config['specs']==cell['specifications'] and config['engineering'] is engineering,
                'Existing cell must be exact authorized continuation')
        value=control.run_epoch(root,boundary)
    elif mode in ('replay','audit'):
        root=c.safe_path(inputs['cell_root']);config,_,_,coord=collector.load(root)
        c.require(config['plan']==inputs['plan_item'], 'Same fixed collection stage')
        verified_phase(inputs['collect_execution'],'collect',plan,cell_root=root)
        if mode=='replay':
            prior=None
            if inputs.get('prior_replay_execution') is not None:
                prior,_=verified_phase(inputs['prior_replay_execution'],'replay',plan,cell_root=root)
            value=replay.run(root,plan,folder,release,boundary,full_games=inputs.get('full_games',False),
                prior_replay=prior,pause_path=inputs.get('pause_path'),pause_after_replays=inputs.get('pause_after_replays'))
        else:
            epoch=coord.meta_snapshot()['epoch']
            audit.reuse_guard(root,inputs['authority_snapshot'])
            coord=audit.SavedCoordinator(inputs['authority_snapshot'])
            prior=previous_audit(root,coord,epoch,plan)
            tail=audit.audit_epoch(root,plan,coord,epoch,previous=prior,boundary=boundary,runtime_sources=runtime_sources)
            if inputs.get('replay_execution') is not None:
                replay_result,_=verified_phase(inputs['replay_execution'],'replay',plan,cell_root=root)
                value=audit_cell(root,plan,tail,replay_result,boundary)
            else:value=tail
            request=c.read(folder.parent/'request.json')
            c.require(request['component']=='collection' and request['mode']=='audit' and request['plan']==plan['global_plan']
                and request['inputs']==inputs and request['semantic_spec'] is not None, 'Exact source-bound cacheable audit request')
            spec=c.read_artifact(request['semantic_spec'])
            c.require(spec['original_plan']==plan['global_plan'] and spec['parameters']['inputs']==inputs,
                'Audited full input closure is the actual independently owned phase scope')
            value.update(verified_input_inventory=spec['inputs'],verified_path_sets=spec['path_sets'],verified_absences=spec['absences'])
    elif mode=='acceptance':
        value=acceptance(plan,inputs,boundary,folder)
        for role,splits in (('train',{'train'}),('assessment',{'validation','offline'})):
            manifest=data.build_manifest([x for x in value['games'] if x['spec']['split'] in splits],role=role,
                teacher=plan['teacher'],plan=inputs['plan_item'],schedule=plan['schedule'])
            value['training_manifest' if role=='train' else 'assessment_manifest']=c.save(folder/(role+'_manifest.json'),manifest)
        value.pop('games')
    else:raise ValueError('Unqualified collection phase: '+str(mode))
    return dict(result=c.save(folder/'component_result.json',value))
