"""One corrected worker per lane; no recycled claim or failed-decision retry."""
from pathlib import Path
import time,traceback
from . import common as c,queue

def validate_phase(plan,request):
    phase=plan['phase'];kind=request['kind']
    c.require(phase in ('qualification','main'),'Only frozen qualification or main phase')
    stage='operational' if phase=='qualification' else 'main'
    if kind=='qualification':c.require(phase=='qualification','Main plan cannot authorize entrypoint model qualification')
    elif kind=='lane':
        queued=queue.load(request['queue'])
        c.require(queued['stage']==stage,'Qualification plan cannot run a main queue, or vice versa')
        if phase=='main' and 'recovery' in plan:
            c.require(type(queued['block']) is int and 4<=queued['block']<=8,
                'Third recovery ordinary lanes start after the resumed block3')
    elif kind=='recovered_lane':
        from . import recovery_queue
        c.require(phase=='main' and 'recovery' in plan,'Only separately frozen main recovery may continue old games')
        recovery_queue.load(request['queue'])
    elif kind=='replay':
        from . import verifier
        if phase=='qualification' and 'recovery' in plan:
            c.require(request['games']==plan['recovery']['qualification_replays'] and len(request['games'])==4,
                'Recovery qualification replays only the four prospectively fixed completed old games')
            specs=[verifier.read_bound(item)['spec'] for item in request['games']]
            from . import schedule
            c.require(specs==schedule.stage_specs('main',3)[:4],
                'Only completed predecessor main games1200..1203 qualify third recovery')
        else:
            c.require(len(request['games'])==(8 if phase=='qualification' else 4),'Phase-specific full serial replay set')
            for item in request['games']:c.require(verifier.read_bound(item)['spec']['stage']==stage,'Replay phase cannot cross qualification/main boundary')
    else:c.require(False,'Unknown live worker role')

def run(folder,plan,owner,boundary,request):
    from tools.future_training_rules_20261021 import verify_runtime_sources
    from .. import topology
    import psutil
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    sources=verify_runtime_sources();c.require(sources==plan['corrected_source_receipt'],'Actual evaluator source guard')
    c.save(folder/'runtime_sources.json',dict(sources=sources,identity=c.identity(),**c.IDENTITY))
    topology.verify_startup(plan['topology'],plan['placement'])
    placement=plan['placement']
    c.require(request['model_cpu'] in placement['model_cpus'] and request['controller_cpus']==placement['controller_cpus'] and
        request['original_allowed']==placement['original_allowed'],'Frozen CPU and controller placement')
    psutil.Process().cpu_affinity(request['controller_cpus'])
    limits=dict(owner.get('limits',{}),**{k:owner[k] for k in ('monotonic_origin','monotonic_deadline','unix_origin','unix_deadline')})
    return run_lane(folder,plan,dict(owner,limits=limits),boundary,request)

def _replay_game(folder,original,plan,manager,boundary):
    from . import verifier
    from tools.external_strength_screen_20261018 import rules,audit as ledger
    from tools.future_training_rules_20261021 import decode_training_snapshot
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);ending=verifier.read_bound(original)
    game=verifier.verify_game(c.resolve(original).parent,plan,ending['spec'],boundary=boundary)
    current=verifier.read_bound(ending['initial']);moves=[]
    for wanted in game['replay_candidates']:
        boundary();state=decode_training_snapshot(current);observer=rules.observation_payload(state)
        c.require(observer==wanted['observer'],'Serial replay reconstructs the same evolving observation')
        # Once this receipt exists, interruption cannot make this move eligible for retry.
        dispatch=c.save_gzip(folder/'dispatches'/f"p{wanted['ply']:04d}.json.gz",dict(original=original,ply=wanted['ply'],
            model_id=wanted['model_id'],observer=observer,original_source=wanted['source'],attempt=1,identity=c.identity()))
        packet=manager.decision(observer,3,context=dict(model_id=wanted['model_id'],replay=True,game_id=ending['spec']['game_id'],ply=wanted['ply']))
        row=dict(ply=wanted['ply'],model_id=wanted['model_id'],observer_sha256=c.digest(observer),
            source=packet['source'],original_source=wanted['source'],dispatch=dispatch)
        c.save(folder/'responses'/f"p{wanted['ply']:04d}.json",row);moves.append(row)
        clock=verifier.read_decision_source(packet['source']);old=verifier.read_decision_source(wanted['source'])
        c.require(clock['status']=='ok' and c.canonical(clock['result'])==c.canonical(old['result']),'Exact replay failure is preserved; never retried')
        current=ledger.transition(current,clock['result']['action']);decode_training_snapshot(current)
    c.require(current==ending['final'],'Whole accepted trajectory reproduced')
    receipt=c.save(folder/'replay.json',dict(original=original,spec=ending['spec'],initial=ending['initial'],moves=moves,
        final=current,winner=ending['winner'],reason=ending['reason'],failure=ending['failure'],accepted_decisions=len(moves),
        failed_decision_retried=False,original_forfeit_retained=ending['reason']=='forfeit'))
    return dict(original=original,replay=receipt)

def run_lane(folder,plan,owner,boundary,request,*,service_factory=None):
    from . import transport,qualification,arena,verifier,audit
    service_factory=transport.Services if service_factory is None else service_factory
    folder=Path(folder);kind=request['kind'];c.require(kind in ('qualification','lane','recovered_lane','replay'),'Fixed live worker role')
    validate_phase(plan,request)
    if kind=='recovered_lane':
        from . import recovery_queue as queue_api
    else:queue_api=queue
    pin={k:request[k] for k in ('model_cpu','controller_cpus','original_allowed')}
    queue_item=request.get('queue');games=[];claims=[];replayed=[];started=time.monotonic()
    def checked_boundary():
        boundary()
        if queue_item is not None:queue_api.check_running(queue_item)
    count=len(queue_api.load(queue_item)['specs']) if queue_item is not None else 1
    role='qualification' if kind=='qualification' else 'replay' if kind=='replay' else queue_api.load(queue_item)['stage']
    manager=service_factory(folder/'live',plan,owner,checked_boundary,role,count+1 if kind in ('lane','recovered_lane') else 1,**pin)
    try:
        manager.start()
        if kind=='qualification':
            result=qualification.run_live_qualification(manager.request,plan,service_folder=manager.service_folder,boundary=checked_boundary)
            services=manager.finish();proof=transport.verify_services(services,plan,checked_boundary)
            return dict(qualification=c.save(folder/'qualification.json',result),services=services,
                service_audit=c.save(folder/'services_audit.json',proof))
        if kind=='replay':
            originals=request['games'];c.require(len(originals) in (4,8),'Only frozen full replay set')
            for item in originals:
                spec=verifier.read_bound(item)['spec']
                replayed.append(_replay_game(folder/'replays'/spec['game_id'],item,plan,manager,checked_boundary))
            services=manager.finish();proof=audit.verify_serial_replays(originals,replayed,plan,checked_boundary)
            service_proof=transport.verify_services(services,plan,checked_boundary)
            replay_sources=sorted(m['source']['path'] for row in replayed for m in verifier.read_bound(row['replay'])['moves'])
            c.require(replay_sources==audit.ordinary_sources(services,boundary=checked_boundary),'Every serial service move belongs to the exact mandatory trajectory')
            result=dict(status='passed',identity=c.identity(),kind='replay',games=originals,replayed=replayed,services=services,
                service_audit=c.save(folder/'services_audit.json',service_proof),replay_proof=c.save(folder/'replay_proof.json',proof))
            result['receipt']=c.save(folder/'replay_receipt.json',result);return result
        c.require(queue_item is not None,'Every lane uses once-only shared queue')
        arena_folder=folder/'arena';c.save(arena_folder/'controller.json',dict(identity=c.identity(),plan_sha256=c.digest(plan),time=c.now()))
        initials=verifier.read_bound(plan['initials'])
        while True:
            checked_boundary();leased=queue_api.lease(queue_item,request['lane'])
            if leased is None:break
            spec,claim=leased
            extra={}
            if kind=='recovered_lane':
                from . import recovery_game
                case=recovery_game.case_for_spec(plan,spec)
                c.require((case is not None)==(spec['game_index'] in (1542,1543,1544,1545)),
                    'Each pinned interrupted game requires its exact preserved prefix; fresh games cannot borrow one')
                if case is not None:extra['recovery_case']=case
            game=arena.play_game(arena_folder/'games'/f"g{spec['game_index']:04d}",plan,spec,manager.decision,checked_boundary,initials=initials,**extra)
            games.append(game);claims.append(claim)
            if spec['stage']=='operational':c.require(game['failed_decisions']==0,'Operational deadline loss fails qualification')
            c.status(folder/'progress.json',dict(completed_games=len(games),last_game=spec['game_index'],time=c.now()))
        services=manager.finish();service_proof=transport.verify_services(services,plan,checked_boundary)
        rows=[dict(lease=claim,game=game['game'],spec=game['spec']) for claim,game in zip(claims,games,strict=True)]
        result=dict(status='passed',identity=c.identity(),lane=request['lane'],queue=queue_item,games=rows,
            services=services,service_audit=c.save(folder/'services_audit.json',service_proof),elapsed_seconds=time.monotonic()-started)
        if kind=='recovered_lane':result['recovery_lane']=True
        result['receipt']=c.save(folder/'lane_receipt.json',result);return result
    except BaseException:
        error=traceback.format_exc()
        if queue_item is not None:queue_api.fail(queue_item,request.get('lane'),error)
        c.save(folder/'failure.json',dict(error=error,identity=c.identity(),no_retry=True,time=c.now()));raise
    finally:
        if manager.child is not None:manager.close()
