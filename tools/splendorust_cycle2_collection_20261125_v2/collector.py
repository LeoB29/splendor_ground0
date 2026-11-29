"""Actual four-lane worker: leases, complete clocks and durable accepted moves."""
from pathlib import Path
import time
import traceback
import psutil
from . import common as c,data
from .service import Service,identity,DeadlineExceeded
from tools.splendorust_future_pause_20261122.coordinator import Coordinator

def load(root):
    root=c.safe_path(root);config=c.read(root/'config.json')
    plan=c.read_artifact(config['plan']);release=c.read_artifact(config['release'])
    c.validate_plan(plan)
    c.require(config['specs'] and len(config['specs'])%4==0, 'Four complete deterministic lane schedules')
    return config,plan,release,Coordinator(root/'coordinator.sqlite')

def decision(service,token,before,spec,lane,teacher,*,replay_of=None):
    from tools import future_training_rules_20261021 as guard
    from tools.external_strength_screen_20261018 import rules
    state=guard.decode_training_snapshot(before)
    result,clock=service.call(token,before)
    observer=rules.observation_payload(state);action=rules.deserialize_action(result['action'])
    c.require(action in rules.CorrectedEnv().legal_actions(state), 'Corrected complete action')
    after=rules.serialize_snapshot(rules.CorrectedEnv().step(state,action))
    guard.check_training_transition(before,result['action'],after)
    row=dict(game_id=spec['game_id'],spec=spec,lane=lane,route='cpu',ply=token['ply'],actor=state.current_player,
        before=before,observer=observer,action=result['action'],after=after,result=result,
        trace=result['diagnostics'],training_capture=result['training_capture'],teacher=teacher,dispatch=token,clock=clock,
        forensic=c.artifact(service.folder/'forensic'/f'{service.sequence-1:08d}.json'),
        inference_journal=c.artifact(service.folder/'inference'/f'{service.sequence-1:08d}.json'))
    if replay_of is not None:row.update(replay_of=replay_of,other_clients_inactive=True)
    data.validate_row(row,spec,before,token['ply'])
    return row

def game_record(root,plan,spec):
    """Exact ordered files; callers invoke only after durable terminal transition."""
    folder=root/'games'/spec['game_id'];items=[];before=data.initial_snapshot(spec)
    for ply in range(2000):
        item=c.artifact(folder/'moves'/f'{ply:04d}.json');row=c.read_artifact(item)
        c.require(row['before']==before and row['ply']==ply, 'Contiguous official game moves')
        before=row['after'];items.append(item)
        if before['state']['terminal']:break
    else:raise ValueError('Bounded game failed to terminate; no training label')
    from tools.future_training_rules_20261021 import require_official_terminal_target
    winner=require_official_terminal_target(before,'completed')
    value=dict(schema=data.GAME_SCHEMA,**data.IDENTITY,spec=spec,route='cpu',teacher=plan['teacher'],reason='completed',
        initial=data.initial_snapshot(spec),final=before,winner=winner,rows=items)
    return c.save_once(folder/'game.json',value)

def lane_worker(root,epoch,lane,release_event):
    root=Path(root);folder=root/f'epoch_{epoch:04d}'/f'lane_{lane}';service=None;token=None;records=[]
    try:
        c.require(release_event.wait(30), 'Bounded retained-job parent release')
        config,plan,release,coord=load(root)
        owner=c.read(folder/'owner.json')
        c.require(owner['identity']==identity() and owner['epoch']==epoch and owner['lane']==lane and
            owner['plan']==config['plan'] and owner['windows_job_assigned'] is True, 'Exact owned lane handshake')
        from tools.splendorust_live4096_resume3_20261123 import topology
        topology.verify_startup(plan['topology'],plan['placement'])
        psutil.Process().cpu_affinity([plan['placement']['controller_cpus'][lane]])
        check=lambda:c.boundary(plan,release,model=True)
        check();c.verify(plan['worker_inputs'],check)
        from tools.future_training_rules_20261021 import verify_runtime_sources
        c.save(folder/'runtime_sources.json',dict(identity=identity(),sources=verify_runtime_sources()))
        start=coord.lane_snapshot(lane);c.save(folder/'start.json',start)
        specs=config['specs'][lane::4];by_id={x['game_id']:i for i,x in enumerate(specs)}
        service=Service(folder/'service',options=c.service_options(plan,plan['cpus'][lane]),
            model_deadline_utc=release['model_unix_deadline'],total_deadline_utc=release['unix_deadline'])
        while True:
            check();row=coord.lane_snapshot(lane);meta=coord.meta_snapshot()
            c.require(row['epoch']==epoch, 'Current single-use lane epoch')
            if meta['phase']=='DRAINING':break
            c.require(meta['phase']=='RUNNING', 'Unknown/failed coordinator is not resumable')
            index=by_id[row['game_id']];spec=specs[index]
            if row['terminal']:
                game_record(root,plan,spec)
                if index+1==len(specs):
                    c.save_once(folder/'complete_ready.json',dict(game_id=spec['game_id'],head=row['head']))
                    time.sleep(.025);continue
                next_spec=specs[index+1]
                coord.claim_game(lane,epoch=epoch,game_id=next_spec['game_id'],state=data.initial_snapshot(next_spec),
                    lease=dict(spec=next_spec,plan=config['plan'],cell_id=config['cell_id']))
                continue
            c.require(row['next_ply']<2000, 'No cutoff terminal targets')
            token=coord.try_dispatch(lane,epoch=epoch,game_id=spec['game_id'],ply=row['next_ply'],
                before_sha256=row['state_sha256'],owner=owner)
            if not token['granted']:token=None;continue
            c.save(folder/'dispatches'/f'{token["token_id"]}.json',dict(token=token,before=row['state']))
            move=decision(service,token,row['state'],spec,lane,plan['teacher'])
            receipt=coord.record_response(token['token_id'],response_sha256=c.digest(move['result']),receipt=move['clock'])
            item=c.save(root/'games'/spec['game_id']/'moves'/f'{row["next_ply"]:04d}.json',move)
            transition=dict(token_id=token['token_id'],before_sha256=c.digest(row['state']),after_sha256=c.digest(move['after']),
                response_sha256=c.digest(move['result']),next_ply=row['next_ply']+1,source=item)
            coord.commit_transition(token['token_id'],receipt_sha256=receipt['sha256'],state=move['after'],
                transition=transition,terminal=move['after']['state']['terminal'])
            records.append(item);token=None
        row=coord.lane_snapshot(lane)
        custody=c.save(folder/'custody.json',dict(identity=identity(),start=c.artifact(folder/'start.json'),records=records,head=row['head']))
        cp=coord.checkpoint_lane(lane,epoch=epoch,expected_head=row['head'],custody=custody)
        cleanup=service.close();service=None
        c.save(folder/'result.json',dict(status='drained',identity=identity(),lane=lane,epoch=epoch,checkpoint=cp,
            cleanup=cleanup,records=records,custody=custody))
    except BaseException:
        item=c.save(folder/'failure.json',dict(error=traceback.format_exc(),identity=identity(),token=token,no_retry=True))
        if token is not None and token.get('granted'):
            try:coord.mark_unknown(token['token_id'],dict(evidence=item))
            except (ValueError,UnboundLocalError):pass
        raise
    finally:
        if service is not None:service.abort()
