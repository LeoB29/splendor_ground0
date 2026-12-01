"""Fresh serial whole-game exact replay; a clean pause never retries a decision."""
from copy import deepcopy
from pathlib import Path
import time,uuid
from . import common as c,lane,verifier,transport,service_audit
from tools.splendorust_future_pause_20261122.coordinator import boot_id
from tools.splendorust_future_pause_20261122.service import absent


def selected_games(config):
    specs=config['specs']
    if config['stage']=='operational':return specs
    first=min(s['pair_index'] for s in specs)
    selected=[s for s in specs if s['pair_index'] in (first,first+1)]
    c.require(len(selected)==4 and {s['candidate'] for s in selected}=={'cycle2_r0','cycle2_r1'},
        'First complete swapped-seat pair for each candidate in every frozen block')
    return selected


def selection(root,plan,boundary=lambda:None):
    config=c.read(root/'config.json');games=[];moves=[]
    for spec in selected_games(config):
        item=c.artifact(root/'games'/spec['game_id']/'game.json');proof=verifier.verify_game(item,plan,boundary)
        games.append(item)
        moves += [dict(game=item,spec=spec,original=r['move'],source=r['source'],ply=r['ply'],model_id=r['model_id'])
            for r in proof['replay_candidates']]
    return dict(games=games,moves=moves)


def admission(before,spec,ply,release):
    mono,wall=time.perf_counter(),time.time();ns=time.perf_counter_ns()
    c.require(min(release['model_unix_deadline']-wall,release['model_monotonic_deadline']-time.monotonic())>121.,'Full unchanged replay allowance')
    return dict(granted=True,status='ACTIVE',token_id=uuid.uuid4().hex,clock_domain=boot_id(),move_clock='perf_counter',
        game_id=spec['game_id'],ply=ply,before_sha256=c.digest(before),verification_only=True,owner=c.identity(),
        decision_seconds=120.,internal_seconds=119.,dispatch_monotonic=mono,dispatch_monotonic_ns=ns,dispatch_utc=wall,
        deadline_monotonic=mono+120.,deadline_utc=wall+120.,model_deadline_utc=release['model_unix_deadline'],total_deadline_utc=release['unix_deadline'])


def validate_prefix(prior,chosen,config,plan,release):
    c.require(prior['status']=='paused_whole_game_replays' and prior['selection']==chosen and
        prior['cell_id']==config['cell_id'] and prior['plan']==config['plan'] and prior['original_deadlines']==release and
        type(prior['next_index']) is int and prior['next_index']==len(prior['checks'])<len(chosen['moves']) and
        prior['all_services_closed'] is True and prior['failed_decisions_retried']==0,'Exact clean completed verification prefix')
    c.require([r['original'] for r in prior['checks']]==[r['original'] for r in chosen['moves'][:prior['next_index']]],
        'Only the exact once-completed replay prefix may be reused')
    return prior['next_index']


def run(root,plan,folder,release,boundary,*,prior=None,pause_path=None,pause_after=None):
    config,_,_,coord=lane.load(root);meta=coord.meta_snapshot()
    c.require(meta['phase']=='PAUSED','Every game client must be drained before exact serial replays')
    for row in coord.snapshot()['lanes'].values():
        c.require(all(absent(x) for x in row['cleanup']['receipt']['identities']),'No other original clients remain active')
    c.require(c.read(root/f'epoch_{meta["epoch"]:04d}'/'execution.json')['all_cell_games_completed'] is True,
        'Whole block endings precede replay selection')
    c.require(pause_after is None or config['stage']=='operational' and type(pause_after) is int and pause_after>0,
        'Pause injection is confined to operational qualification')
    chosen=selection(root,plan,boundary);checks=[];services=[];archives=[]
    if prior is not None:
        validate_prefix(prior,chosen,config,plan,release);c.verify(prior['archive'],boundary)
        checks=deepcopy(prior['checks']);services=deepcopy(prior['services']);archives=deepcopy(prior['archive'])
    begin=len(checks);manager=None;paused=False
    def requested():
        return (pause_after is not None and len(checks)-begin>=pause_after) or (pause_path is not None and c.safe_path(pause_path).exists())
    check=lambda:(boundary(),c.boundary(plan,release,model=True))
    try:
        for entry in chosen['moves'][begin:]:
            if requested():paused=True;break
            check()
            if manager is None:
                manager=transport.Services(folder/'live',plan,dict(plan=config['plan'],limits=release),check,'replay',1,
                    model_cpu=plan['cpus'][1],controller_cpus=[plan['placement']['controller_cpus'][1]],
                    original_allowed=plan['placement']['original_allowed'])
                manager.start()
            if requested():paused=True;break
            original=c.read_bound(entry['original'],boundary)
            token=admission(original['before'],entry['spec'],entry['ply'],release)
            dispatch=c.save(folder/'dispatches'/f'{len(checks):08d}.json',dict(selection=entry,token=token,attempt=1))
            result=manager.decision(original['observer'],3,context=dict(model_id=entry['model_id'],admission=token))
            row=dict(original=entry['original'],original_source=entry['source'],source=result['source'],dispatch=dispatch)
            item=c.save(folder/'responses'/f'{len(checks):08d}.json',row)
            old=verifier.read_decision_source(entry['source']);new=verifier.read_decision_source(result['source'])
            c.require(new['status']==old['status']=='ok' and c.canonical(new['result'])==c.canonical(old['result']),
                'Exact full result including callbacks, visits, worlds and action; failed replay is preserved and never retried')
            checks.append(dict(row,receipt=item))
        if manager is not None:services+=manager.finish();manager=None
        service_proof=service_audit.verify_services(services,plan,boundary)
        for path in sorted(folder.rglob('*')):
            if path.is_file():archives.append(c.artifact(path))
        return dict(status='paused_whole_game_replays' if paused else 'passed_whole_game_replays',cell_id=config['cell_id'],
            plan=config['plan'],selection=chosen,checks=checks,next_index=len(checks),services=services,service_proof=service_proof,
            all_services_closed=True,archive=archives,original_deadlines=release,failed_decisions_retried=0,
            other_gameplay_clients_inactive=True,game_replacements=0)
    finally:
        if manager is not None:
            try:manager.close()
            except BaseException:pass


def verify(result,root,plan,release,boundary=lambda:None,*,complete=True):
    from tools.external_strength_screen_20261018 import audit as ledger
    chosen=selection(root,plan,boundary);config=c.read(root/'config.json')
    c.require(result['selection']==chosen and result['plan']==config['plan'] and result['cell_id']==config['cell_id'] and
        result['original_deadlines']==release and result['failed_decisions_retried']==result['game_replacements']==0 and
        result['other_gameplay_clients_inactive'] is True and result['all_services_closed'] is True,'Exact replay scope and original limits')
    if complete:c.require(result['status']=='passed_whole_game_replays' and len(result['checks'])==len(chosen['moves']),'All fixed full trajectories required')
    else:validate_prefix(result,chosen,config,plan,release)
    c.require(result['next_index']==len(result['checks']),'Exact completed replay count')
    service_audit.verify_services(result['services'],plan,boundary)
    sources=[];seen=set();states={i['path']:c.read_bound(i)['initial'] for i in chosen['games']}
    for expected,observed in zip(chosen['moves'],result['checks']):
        boundary();row=c.read_bound(observed['receipt'],boundary)
        c.require(row=={k:v for k,v in observed.items() if k!='receipt'} and observed['original']==expected['original'] and
            observed['original_source']==expected['source'] and observed['source']!=expected['source'] and observed['source']['path'] not in seen,
            'Distinct fresh source for exactly the frozen replay prefix')
        seen.add(observed['source']['path']);sources.append(observed['source'])
        old=verifier.read_decision_source(expected['source']);new=verifier.read_decision_source(observed['source'])
        dispatch=c.read_bound(observed['dispatch'],boundary);original=c.read_bound(expected['original'],boundary)
        c.require(dispatch['selection']==expected and dispatch['attempt']==1 and new['admission']==dispatch['token'] and
            dispatch['token']['verification_only'] is True and new['status']==old['status']=='ok' and
            c.canonical(old['result'])==c.canonical(new['result']),'Original replay clock and complete result equality')
        current=states[expected['game']['path']]
        c.require(current==original['before'],'Whole replay follows the same evolving state')
        states[expected['game']['path']]=ledger.transition(current,new['result']['action'])
    actual=[]
    for item in result['services']:
        service=c.read_bound(item,boundary)
        c.require(service['role']=='replay' and service['model_affinity']==[plan['cpus'][1]],'Serial alternate-core replay service')
        actual += [c.read_bound(i,boundary)['source'] for i in service['requests'][1:]]
    c.require(actual==sources,'Every replay model request belongs to the exact mandatory trajectory')
    if complete:
        for item in chosen['games']:c.require(states[item['path']]==c.read_bound(item)['final'],'Whole accepted game trajectory reproduced; original forfeit retained')
    return dict(status='passed',whole_games=len(chosen['games']) if complete else None,exact_decisions=len(sources),
        full_result_fields_omitted=False,failed_decisions_retried=0)
