"""Exact owned-phase entry point; no implicit historical execution authority."""
from pathlib import Path
from . import common as c,control,lane,audit,replay,qualification,transport,service_audit,route


def verified_phase(item,mode,plan,*,expected_result=None,cell_root=None):
    from .execution import validate_exit
    receipt=c.read_bound(item);outer=validate_exit(receipt);request=c.read_bound(receipt['request'])
    c.require(request['component']=='live' and request['mode']==mode and request['plan']==plan['global_plan'],
        'Original retained-exit proof for the exact live phase and scientific plan')
    if cell_root is not None:c.require(c.safe_path(request['inputs']['cell_root'])==c.safe_path(cell_root),'Exact phase cell')
    c.require(type(outer['payload']) is dict and set(outer['payload'])=={'result'},'One exact owned inner-result projection')
    result=outer['payload']['result']
    if expected_result is not None:c.require(result==expected_result,'Actual exit binds this exact inner result')
    return c.read_bound(result),result


def expected_retirement_identities(plan,inputs,inner_result):
    """Saved-only identity allowlist for PLAY; actual outer and lane exits stay0.

    Callers must separately prove retained handles/codes and total Job accounting.
    This function never admits an arbitrary nonzero exit or changes its code.
    """
    root=c.safe_path(inputs['cell_root']);config=c.read(root/'config.json')
    c.require(config['plan']==inputs['plan_item'] and c.read_bound(config['plan'])==plan,'Exact original live implementation and cell')
    epoch=inner_result['epoch'];base=root/f'epoch_{epoch:04d}';execution=c.read(base/'execution.json')
    c.require(all(inner_result[k]==v for k,v in execution.items()) and execution['status']=='paused' and execution['all_actual_exits'] is True,
        'Exact independently closed execution result')
    snapshot=inner_result['authority_snapshot'];c.require(c.resolve(snapshot)==base/'coordinator_snapshot.json','Exact epoch authority snapshot')
    coord=audit.SavedCoordinator(snapshot);meta=coord.meta_snapshot()
    c.require(meta['phase']=='PAUSED' and meta['epoch']==epoch and meta['provenance']==config and
        coord.read_checkpoint(meta['checkpoint_id'])==c.read_bound(execution['checkpoint']),
        'Immutable original closed authority; later clean epochs do not invalidate this receipt')
    coord.verify_log();allowed=[];seen=set()
    for index in range(4):
        folder=base/f'lane_{index}';result=c.read(folder/'result.json');proof=c.read(folder/'outer_cleanup.json')
        c.require(result['lane']==index and result['epoch']==epoch and proof['worker_identity']==result['identity'],'Exact lane worker stays0')
        audit.verify_cleanup(proof,result,coord,epoch,index)
        if proof['status']=='passed':continue
        c.require(c.resolve(proof['failed_service']).is_relative_to(folder/'live/services'),'Retired source belongs to exact lane')
        service=c.read_bound(proof['failed_service'])
        c.require(service['plan']==config['plan'] and service['error'] is None and service['exact_owned_absence'] is True and
            service['failed_clock'] is not None and proof['failed_service'] in result['services'],'Preserved exact failed clock and actual retirement')
        from .ownership import kernel
        kernel.verify_observations(dict(identity=service['identity'],ownership_method=kernel.METHOD,status='passed',
            job_membership_observations=service['job_membership_observations'],
            observed_owned_identities=[service['identity'],*service['owned_identities']]))
        outer={(x['pid'],x['created']) for x in proof['identities']}
        for identity in [service['identity'],*service['owned_identities']]:
            key=(identity['pid'],identity['created'])
            c.require(key in outer and identity!=result['identity'] and key not in seen and not c.exact_alive(identity),
                'Exact absent nested membership; no lane/root/arbitrary process exception')
            seen.add(key);allowed.append(identity)
    return sorted(allowed,key=lambda x:(x['pid'],x['created']))


def previous_audit(root,coord,epoch,plan):
    if epoch==0:return None
    seal=coord.read_checkpoint_seal(epoch-1);c.require(seal is not None,'Previous independently sealed tail')
    capsule=c.read_bound(seal['anchor']['capsule'])
    c.require(c.digest(capsule)==seal['anchor']['tip_sha256'] and capsule['epoch']==epoch-1,'Exact prior authoritative seal')
    value,_=verified_phase(capsule['audit_actual_exit'],'audit',plan,expected_result=capsule['audit'],cell_root=root)
    return value


def qualification_before_play(inputs,plan,root):
    """Actual corrected/numerical qualification precedes the first epoch, not just a resumed tail."""
    qualified,_=verified_phase(inputs['qualification_execution'],'qualification',plan)
    checked,_=verified_phase(inputs['qualification_audit_execution'],'qualification_audit',plan)
    qexit=c.read_bound(inputs['qualification_execution']);aexit=c.read_bound(inputs['qualification_audit_execution'])
    arequest=c.read_bound(aexit['request'])
    c.require(qualified['qualification_only'] is False and checked['qualification_only'] is False and
        arequest['inputs']['qualification_execution']==inputs['qualification_execution'] and
        checked['qualification']==qualified['qualification']['verification'],'Actual frozen endpoints, no excluded-clone substitution')
    original=inputs['play_execution'];played,_=verified_phase(original,'play',plan,cell_root=root)
    while played['epoch']>0:
        capsule=c.read(root/f'epoch_{played["epoch"]-1:04d}'/'capsule.json')
        previous=c.read_bound(capsule['audit_actual_exit']);request=c.read_bound(previous['request'])
        verified_phase(capsule['audit_actual_exit'],'audit',plan,expected_result=capsule['audit'],cell_root=root)
        original=request['inputs']['play_execution'];earlier,_=verified_phase(original,'play',plan,cell_root=root)
        c.require(earlier['epoch']==played['epoch']-1,'Exact complete original execution chain');played=earlier
    first=c.read_bound(original)
    for key in ('unix','monotonic'):
        c.require(qexit[key+'_end']<=aexit[key+'_start'] and aexit[key+'_end']<=first[key+'_start'],
            'Actual independently verified endpoint qualification completed before any operational/main move')
    return first


def audit_block(root,plan,tail,replayed,release,boundary):
    from . import verifier
    config=c.read(root/'config.json');checked=replay.verify(replayed,root,plan,release,boundary)
    games=[verifier.verify_game(c.artifact(root/'games'/s['game_id']/'game.json'),plan,boundary) for s in config['specs']]
    c.require(len(games)==(8 if config['stage']=='operational' else route.of_plan(plan)['games_per_block']),'Exact balanced complete block')
    if config['stage']=='operational':
        c.require(sum(g['failed_decisions'] for g in games)==0,
            'Preserved accepted operational gate: eight exact games without timeout loss')
    c.require({(x['game_id'],x['ply']) for x in tail['move_ids']}=={(g['spec']['game_id'],p) for g in games for p in range(g['plies'])},
        'Complete epoch authorities equal whole block')
    pairs=[]
    for first,second in zip(games[::2],games[1::2],strict=True):
        a,b=first['spec'],second['spec']
        c.require(a['pair_index']==b['pair_index'] and a['candidate']==b['candidate'] and a['candidate_seat']==0 and b['candidate_seat']==1,
            'Complete swapped-seat pair in exact frozen order')
        pairs.append(dict(pair_index=a['pair_index'],candidate=a['candidate'],score=(first['candidate_points2']+second['candidate_points2'])/4.,
            games=[first['game'],second['game']]))
    return dict(status='passed_cycle2_live_block',cell_id=config['cell_id'],stage=config['stage'],block=config['block'],
        games=[{k:v for k,v in g.items() if k!='replay_candidates'} for g in games],pairs=pairs,whole_game_replay=checked,
        plan=config['plan'],original_deadlines=release,scientific_acceptance=False,**route.markers(plan))


def run_mode(mode,plan,inputs,folder,boundary,runtime_sources,release):
    folder=c.safe_path(folder,output=True);folder.mkdir(parents=True,exist_ok=False)
    c.validate_plan(plan,qualification=mode in ('qualification','qualification_audit'))
    route.require_check_placement(plan,mode)  # cycle 3: check modes only on the A0-verified performance core
    c.require(c.read_bound(inputs['plan_item'])==plan and runtime_sources==plan['corrected_source_receipt'],
        'Exact effective plan and once-only actual corrected startup')
    c.verify([plan['execution_authority']]);c.require(c.resolve(plan['execution_authority'])==Path(__file__).with_name('execution.py'),
        'Only separately frozen qualified live execution authority; no fallback')
    if mode=='qualification':
        manager=transport.Services(folder/'live',plan,dict(plan=inputs['plan_item'],limits=release),boundary,'qualification',1,
            model_cpu=plan['cpus'][0],controller_cpus=[plan['placement']['controller_cpus'][0]],original_allowed=plan['placement']['original_allowed'])
        try:
            service_folder=manager.start()
            qualified=qualification.run_live_qualification(manager.request,plan,service_folder=service_folder,boundary=boundary)
            services=manager.finish()
            value=dict(status='passed_live_qualification',qualification=qualified,service_folder=service_folder.relative_to(c.ROOT).as_posix(),
                services=services,service_proof=service_audit.verify_services(services,plan,boundary),qualification_only=plan['qualification_only'])
        finally:
            if manager.child is not None:manager.close()
    elif mode=='qualification_audit':
        prior,_=verified_phase(inputs['qualification_execution'],'qualification',plan)
        qualified=qualification.verify_live_qualification(prior['qualification']['requests'],plan,
            service_folder=c.ROOT/prior['service_folder'],boundary=boundary)
        c.require(qualified==prior['qualification']['verification'],'Exact actual qualification independently reproduced')
        value=dict(status='passed_live_qualification_audit',qualification=qualified,
            service_proof=service_audit.verify_services(prior['services'],plan,boundary),qualification_only=plan['qualification_only'])
    elif mode=='play':
        root=c.safe_path(inputs['cell_root'],output=True)
        if not root.exists():control.create_cell(root,inputs['plan_item'],inputs['release_item'],inputs['cell'])
        else:
            config=c.read(root/'config.json')
            c.require(config['plan']==inputs['plan_item'] and config['release']==inputs['release_item'] and
                config['specs']==inputs['cell']['specifications'] and config['cell_id']==inputs['cell']['cell_id'],'Exact authorized continuation')
        value=control.run_epoch(root,boundary);value['authority_snapshot']=audit.closed_snapshot(root)
    elif mode in ('audit','replay','block'):
        root=c.safe_path(inputs['cell_root']);config,_,_,coord=lane.load(root)
        c.require(config['plan']==inputs['plan_item'],'Exact requested live cell')
        played,_=verified_phase(inputs['play_execution'],'play',plan,cell_root=root)
        if mode=='audit':
            audit.reuse_guard(root,inputs['authority_snapshot']);saved=audit.SavedCoordinator(inputs['authority_snapshot'])
            prior=previous_audit(root,saved,saved.meta_snapshot()['epoch'],plan)
            value=audit.audit_epoch(root,plan,saved,saved.meta_snapshot()['epoch'],previous=prior,boundary=boundary,runtime_sources=runtime_sources)
        elif mode=='replay':
            c.require(played['all_cell_games_completed'] is True,'Whole-game replay barrier')
            prior=None
            if inputs.get('prior_replay_execution') is not None:prior,_=verified_phase(inputs['prior_replay_execution'],'replay',plan,cell_root=root)
            value=replay.run(root,plan,folder,release,boundary,prior=prior,pause_path=inputs.get('pause_path'),pause_after=inputs.get('pause_after'))
        else:
            first=qualification_before_play(inputs,plan,root)
            if config['stage']=='main':
                operational,_=verified_phase(inputs['operational_execution'],'block',plan)
                ops_exit=c.read_bound(inputs['operational_execution'])
                c.require(operational['stage']=='operational' and len(operational['games'])==8 and
                    sum(g['failed_decisions'] for g in operational['games'])==0,'Unchanged operational admission gate')
                for key in ('unix','monotonic'):c.require(ops_exit[key+'_end']<=first[key+'_start'],'Operational verification precedes main')
                if config['block']>0:
                    look,_=verified_phase(inputs['prior_look_execution'],'look',plan);prior=c.read_bound(inputs['prior_look_execution'])
                    c.require(look['game_count']==config['block']*route.of_plan(plan)['games_per_block'] and look['sequential']['stop'] is False,
                        'Only the exact preceding scheduled continue decision can release another block')
                    for key in ('unix','monotonic'):c.require(prior[key+'_end']<=first[key+'_start'],'Prior verified look before next block')
                else:c.require(inputs['prior_look_execution'] is None,'No invented pre-first-block look')
            else:c.require(inputs['operational_execution'] is None and inputs['prior_look_execution'] is None,'Operational games are excluded from scoring')
            tail,_=verified_phase(inputs['audit_execution'],'audit',plan,cell_root=root)
            repeated,_=verified_phase(inputs['replay_execution'],'replay',plan,cell_root=root)
            c.require(played['all_cell_games_completed'] is True,'No partial block analysis')
            value=audit_block(root,plan,tail,repeated,release,boundary)
    elif mode in ('look','acceptance'):
        from . import acceptance
        value=acceptance.analyze(plan,inputs,boundary,final=mode=='acceptance')
    else:raise ValueError('Unqualified prospective live mode '+str(mode))
    boundary();return dict(result=c.save(folder/'component_result.json',value))
