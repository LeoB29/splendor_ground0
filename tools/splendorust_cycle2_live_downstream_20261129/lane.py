"""Prospective once-only move leases and four independent unchanged live lanes."""
from pathlib import Path
import time
import traceback
import psutil
from . import common as c,schedule,transport,verifier
from tools.splendorust_cycle2_downstream_20261129.database import Coordinator


def load(root):
    root=c.safe_path(root);config=c.read(root/'config.json')
    c.require(c.read(root/'ready.json')==dict(status='ready',config=c.artifact(root/'config.json'),
        original_provenance_sha256=c.digest(config),coordinator_committed=True),'Committed ready receipt; no partial coordinator startup')
    plan=c.validate_plan(c.read_bound(config['plan']));release=c.read_bound(config['release'])
    c.require(config['specs'] and len(config['specs'])%4==0,'Four prospectively fixed lanes')
    return config,plan,release,Coordinator(root/'coordinator.sqlite')


def game_record(root,plan,spec):
    """Only actual natural completion or a saved proved deadline has an outcome."""
    folder=root/'games'/spec['game_id'];before=schedule.initial(spec);items=[];failure=None
    for ply in range(c.MAX_PLIES):
        item=c.artifact(folder/'moves'/f'{ply:04d}.json');row=c.read_bound(item)
        c.require(row['before']==before and row['spec']==spec and row['ply']==ply,'Exact ordered played moves')
        items.append(item)
        if row['failure'] is not None:
            failure=dict(kind=row['failure'],seat=row['actor'],model_id=row['model_id'],source=row['source']);break
        before=row['after']
        if before['state']['terminal']:break
    else:raise ValueError('Bounded game did not terminate; no invented result')
    winner=before['state']['winner'] if failure is None else 1-failure['seat']
    value=dict(schema='cycle2_live_game_v1',spec=spec,complete=True,initial=schedule.initial(spec),final=before,
        moves=items,winner=winner,reason='natural' if failure is None else 'forfeit',failure=failure,
        candidate_points2=1 if winner is None else 2 if winner==spec['candidate_seat'] else 0)
    return c.save_once(folder/'game.json',value)


def perform_decision(manager,token,before,spec):
    from tools.future_training_rules_20261021 import decode_training_snapshot,check_training_transition
    from tools.external_strength_screen_20261018 import rules
    state=decode_training_snapshot(before);actor=state.current_player
    model=spec['candidate'] if actor==spec['candidate_seat'] else 'larger_r0'
    observer=rules.observation_payload(state)
    result=manager.decision(observer,3,context=dict(model_id=model,admission=token))
    clock=result['clock'];failure=None;action=None;after=None
    if clock['status']=='ok':
        from .qualification import validate_live_result
        validate_live_result(clock['result'],observer,3,manager.plan,model_id=model)
        action=clock['result']['action'];actual=rules.deserialize_action(action)
        c.require(actual in rules.CorrectedEnv().legal_actions(state),'Complete corrected legal action')
        after=rules.serialize_snapshot(rules.CorrectedEnv().step(state,actual));check_training_transition(before,action,after)
    else:failure=verifier.classify_deadline(clock,timeout_evidence=result.get('timeout_evidence'),source=result['source'])
    row=dict(schema='cycle2_live_move_v1',spec=spec,ply=token['ply'],before=before,actor=actor,
        model_id=model,dispatch=token,observer=observer,source=result['source'],action=action,after=after,failure=failure)
    if result.get('timeout_evidence') is not None:row['timeout_evidence']=result['timeout_evidence']
    return row,clock


def commit_move(coord,token,row,clock,item):
    """Project original receipt evidence without resetting either clock."""
    if row['failure'] is None:
        response_sha=c.digest(clock['result'])
        receipt=dict(token_id=token['token_id'],status='ok',accepted=True,source=row['source'],
            response_sha256=response_sha,received_monotonic=clock['received_perf_counter_ns']/1e9,
            received_utc=clock['received_utc'])
        bound=coord.record_response(token['token_id'],response_sha256=response_sha,receipt=receipt)
        transition=dict(token_id=token['token_id'],before_sha256=c.digest(row['before']),after_sha256=c.digest(row['after']),
            response_sha256=response_sha,next_ply=row['ply']+1,source=item)
        return coord.commit_transition(token['token_id'],receipt_sha256=bound['sha256'],state=row['after'],
            transition=transition,terminal=row['after']['state']['terminal'])
    receipt=dict(token_id=token['token_id'],source=row['source'],accepted=False,status='timeout',deadline_proved=True,
        kind='internal_deadline' if row['failure']=='internal_119_second_guard' else 'external_deadline',
        observed_utc=time.time(),observed_monotonic=time.monotonic())
    outcome=dict(reason='timeout_forfeit',no_retry=True,winner=1-row['actor'],move=item,classification=row['failure'])
    return coord.record_forfeit(token['token_id'],receipt=receipt,outcome=outcome)


def lane_worker(root,epoch,lane,release_event):
    root=Path(root);folder=root/f'epoch_{epoch:04d}'/f'lane_{lane}';manager=None;token=None;records=[]
    try:
        c.require(release_event.wait(30),'Bounded actual retained-Job release')
        config,plan,release,coord=load(root);owner=c.read(folder/'owner.json')
        c.require(owner['identity']==c.identity() and owner['epoch']==epoch and owner['lane']==lane and
            owner['plan']==config['plan'] and owner['windows_job_assigned'] is True,'Exact actual lane ownership handshake')
        from tools.splendorust_live4096_resume3_20261123 import topology
        topology.verify_startup(plan['topology'],plan['placement'])
        psutil.Process().cpu_affinity([plan['placement']['controller_cpus'][lane]])
        check=lambda:c.boundary(plan,release,model=True)
        check();c.verify_worker_inputs(plan,check)
        from tools.future_training_rules_20261021 import verify_runtime_sources
        sources=verify_runtime_sources();c.require(sources==plan['corrected_source_receipt'],'Actual corrected lane startup once')
        c.save(folder/'runtime_sources.json',dict(identity=c.identity(),sources=sources))
        c.save(folder/'start.json',coord.lane_snapshot(lane))
        specs=config['specs'][lane::4];by_id={x['game_id']:i for i,x in enumerate(specs)}
        manager=transport.Services(folder/'live',plan,dict(plan=config['plan'],limits=release),check,
            config['stage'],len(specs)+1,model_cpu=plan['cpus'][lane],
            controller_cpus=[plan['placement']['controller_cpus'][lane]],original_allowed=plan['placement']['original_allowed'])
        manager.start()  # graph admission and construction precede any active decision token
        while True:
            check();row=coord.lane_snapshot(lane);meta=coord.meta_snapshot()
            c.require(row['epoch']==epoch,'Current single-use execution epoch')
            if meta['phase']=='DRAINING':break
            c.require(meta['phase']=='RUNNING','Failed or unknown decisions cannot resume')
            index=by_id[row['game_id']];spec=specs[index]
            if row['terminal']:
                game_record(root,plan,spec)
                if index+1==len(specs):
                    c.save_once(folder/'complete_ready.json',dict(game_id=spec['game_id'],head=row['head']))
                    time.sleep(.025);continue
                next_spec=specs[index+1]
                coord.claim_game(lane,epoch=epoch,game_id=next_spec['game_id'],state=schedule.initial(next_spec),
                    lease=dict(spec=next_spec,plan=config['plan'],cell_id=config['cell_id']))
                continue
            c.require(row['next_ply']<c.MAX_PLIES,'Maximum plies cannot create an invented draw')
            c.require(min(release['model_unix_deadline']-time.time(),release['model_monotonic_deadline']-time.monotonic())>121.,
                'Full original 120-second allowance before a new move; cycle cutoff is not a move loss')
            token=coord.try_dispatch(lane,epoch=epoch,game_id=spec['game_id'],ply=row['next_ply'],
                before_sha256=row['state_sha256'],owner=owner)
            if not token['granted']:token=None;continue
            c.save(folder/'dispatches'/f'{token["token_id"]}.json',dict(token=token,before=row['state']))
            move,clock=perform_decision(manager,token,row['state'],spec)
            item=c.save(root/'games'/spec['game_id']/'moves'/f'{row["next_ply"]:04d}.json',move)
            commit_move(coord,token,move,clock,item);records.append(item)
            if move['failure'] is not None:
                # Actual nonzero deadline retirement has its own sealed epoch; no request or game is retried.
                coord.request_pause('deadline-'+token['token_id'],'Proved deadline loss; drain and independently seal retirement')
            token=None
        row=coord.lane_snapshot(lane)
        custody=c.save(folder/'custody.json',dict(identity=c.identity(),start=c.artifact(folder/'start.json'),records=records,head=row['head']))
        cp=coord.checkpoint_lane(lane,epoch=epoch,expected_head=row['head'],custody=custody)
        services=manager.finish();manager=None
        c.save(folder/'result.json',dict(status='drained',identity=c.identity(),lane=lane,epoch=epoch,checkpoint=cp,
            services=services,records=records,custody=custody))
    except BaseException:
        item=c.save(folder/'failure.json',dict(error=traceback.format_exc(),identity=c.identity(),token=token,no_retry=True))
        if token is not None and token.get('granted'):
            try:coord.mark_unknown(token['token_id'],dict(evidence=item))
            except (ValueError,UnboundLocalError):pass
        raise
    finally:
        if manager is not None:
            try:manager.close()
            except BaseException:pass  # original failure and transport cleanup receipts remain authoritative
