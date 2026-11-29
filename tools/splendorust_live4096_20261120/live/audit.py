"""Full saved-state audit and exact cross-arm scientific trajectories."""
from pathlib import Path
import struct
from . import common as c,verifier,transport

def execution_payload(item,request):
    c.verify([item]);execution=c.read(c.resolve(item))
    c.require(execution['status']=='passed' and execution['exit_code']==0 and not execution['error'] and
      not execution['cleanup_errors'] and execution['request']==request and execution['retries']==0,
      'Actual successful unchanged owned execution')
    c.require(all(not c.exact_alive(i) for i in [execution['identity'],*execution['observed_owned_identities']]),
              'Every exact worker and descendant has exited')
    c.verify([execution['result']]);result=c.read(c.resolve(execution['result']))
    c.require(result['identity']==execution['identity'] and result['status']=='passed' and result['error'] is None
      and result['request']==request and result['module']==execution['module']==c.PACKAGE+'.worker',
      'Worker result binds exact executed role and process')
    return result['payload']

def ordinary_sources(receipts,*,qualification=False,boundary=lambda:None):
    """Every lane-local non-admission request must belong to exactly one use."""
    paths=[]
    for item in receipts:
        ending=verifier.read_bound(item)
        for descriptor in ending['requests']:
            boundary();link=verifier.read_bound(descriptor);request=verifier.read_bound(link['input'])['payload']
            operation=request.get('operation')
            include=operation!='graph_parity' if qualification else operation is None
            if include:paths.append(link['source']['path'])
    c.require(len(paths)==len(set(paths)),'Each service request has one exclusive source')
    return sorted(paths)

def verify_lane(result,plan,boundary=lambda:None):
    c.verify([result['receipt']]);saved=c.read(c.resolve(result['receipt']))
    c.require(saved=={k:v for k,v in result.items() if k!='receipt'},'Exact complete lane receipt')
    folder=c.resolve(result['receipt']).parent;games=[];sources=set();game_dir=folder/'arena/games'
    expected={f"g{row['spec']['game_index']:04d}" for row in result['games']}
    actual={p.name for p in game_dir.iterdir() if p.is_dir()} if game_dir.exists() else set()
    c.require(actual==expected,'Exact lane game-directory inventory')
    for row in result['games']:
        boundary();c.verify([row['game'],row['lease']])
        c.require(c.resolve(row['game'])==game_dir/f"g{row['spec']['game_index']:04d}"/'result.json','Exact lane game custody')
        game=verifier.verify_game(c.resolve(row['game']).parent,plan,row['spec'],boundary=boundary)
        if row['spec']['stage']=='operational':c.require(game['failed_decisions']==0,'Operational timeout fails qualification')
        c.require(not sources.intersection(game['decision_sources']),'No response reused across games');sources.update(game['decision_sources']);games.append(game)
    services=transport.verify_services(result['services'],plan,boundary)
    c.require(services==verifier.read_bound(result['service_audit']),'Exact wire/forensic/exit audit')
    c.require(sorted(sources)==ordinary_sources(result['services'],boundary=boundary),'Every and only this lane own ordinary request plays one decision')
    return dict(status='passed',games=len(games),decisions=sum(g['plies'] for g in games),
        timings=[t for g in games for t in g['timings']['3']],failed_decisions=sum(g['failed_decisions'] for g in games),
        game_artifacts=[g['game'] for g in games],decision_sources=sorted(sources))

def science(result):
    """Full packet plus explicit root scalar bytes; nothing scientific omitted."""
    phases=result['research']['phases']
    roots=[]
    for phase in phases:
        telemetry=phase.get('telemetry')
        if telemetry is None:continue
        roots.append(dict(visits=telemetry['visits'],root_value_f64_hex=struct.pack('!d',telemetry['root_value']).hex()))
    return dict(action=result['action'],roots=roots,complete_result_sha256=c.digest(result))

def trajectory(game_item):
    ending=verifier.read_bound(game_item);rows=[]
    for event in verifier.journal_rows(ending['journal']):
        if event['kind']!='response':continue
        clock=verifier.read_decision_source(event['data']['source'])
        c.require(clock['status']=='ok','Failed move cannot be an exact accepted trajectory')
        rows.append(science(clock['result']))
    c.require(len(rows)==ending['plies'],'Every completed game decision participates in identity')
    return dict(spec=ending['spec'],initial=ending['initial'],moves=rows,final=ending['final'],winner=ending['winner'],
        reason=ending['reason'],failure=ending['failure'])

def verify_serial_replays(originals,replayed,plan,boundary=lambda:None):
    """Exact full accepted trajectories; failed decisions remain original evidence."""
    from .qualification import validate_live_result
    from tools.external_strength_screen_20261018 import audit as ledger
    from tools.future_training_rules_20261021 import decode_training_snapshot
    c.require(len(originals)==len(replayed) and len(originals) in (4,8),'Prospective mandatory whole-game replay set')
    checks=[];used=set();total=0
    for original,row in zip(originals,replayed,strict=True):
        boundary();ending=verifier.read_bound(original)
        game=verifier.verify_game(c.resolve(original).parent,plan,ending['spec'],boundary=boundary)
        c.require(row['original']==original,'Frozen original replay identity')
        replay=verifier.read_bound(row['replay']);expected=game['replay_candidates']
        c.require(replay['original']==original and replay['spec']==ending['spec'] and replay['initial']==ending['initial'] and
            len(replay['moves'])==len(expected),'All and only accepted original moves replayed')
        current=verifier.read_bound(ending['initial'])
        for wanted,actual in zip(expected,replay['moves'],strict=True):
            boundary();c.require(actual['ply']==wanted['ply'] and actual['model_id']==wanted['model_id'] and
                actual['original_source']==wanted['source'],'Exact serial original move and model')
            source=actual['source'];c.require(source['path'] not in used and source!=wanted['source'],'Fresh serial replay source');used.add(source['path'])
            clock=verifier.read_decision_source(source);old=verifier.read_decision_source(wanted['source'])
            ledger.check_observer(current,wanted['observer'])
            c.require(actual['observer_sha256']==c.digest(wanted['observer']) and clock['status']==old['status']=='ok','Same evolving legal observation, accepted clocks')
            validate_live_result(clock['result'],wanted['observer'],3,plan,model_id=wanted['model_id'])
            c.require(science(clock['result'])==science(old['result']) and c.canonical(clock['result'])==c.canonical(old['result']),
                'Exact actions, visits, root-value bytes, callbacks, worlds and all result fields')
            current=ledger.transition(current,clock['result']['action']);decode_training_snapshot(current)
        c.require(current==ending['final']==replay['final'] and replay['winner']==ending['winner'] and
            replay['reason']==ending['reason'] and replay['failure']==ending['failure'],'Exact full trajectory and original official/forfeit outcome')
        c.require(replay['failed_decision_retried'] is False and replay['accepted_decisions']==len(expected),'Failed decision never dispatched again')
        if ending['reason']=='forfeit':c.require(len(expected)==ending['plies']-1 and replay['original_forfeit_retained'] is True,'Only accepted prefix replayed; original timeout independently verified')
        else:c.require(len(expected)==ending['plies'] and replay['original_forfeit_retained'] is False,'Every natural game move and outcome reproduced')
        total+=len(expected);checks.append(dict(game_id=ending['spec']['game_id'],original=original,replay=row['replay'],exact=True,
            accepted_decisions=len(expected),failed_decision_retried=False,original_forfeit_retained=ending['reason']=='forfeit'))
    return dict(status='passed',games=len(checks),exact_decisions=total,checks=checks,
        actions_root_visits_root_value_bytes_and_full_results=True,terminal_outcomes_exact=True,clock_measurements_excluded=True)

def verify_stage(result,plan,boundary=lambda:None):
    from . import queue
    c.verify([result['receipt']]);c.require(verifier.read_bound(result['receipt'])=={k:v for k,v in result.items() if k!='receipt'},'Exact stage result')
    lanes=[];proofs=[]
    for row in result['executions']:
        lane=execution_payload(row['execution'],row['request']);lanes.append(lane);proofs.append(verify_lane(lane,plan,boundary))
    lanes.sort(key=lambda r:r['lane']);ordered=queue.verify(result['queue'],lanes)
    c.require(lanes==result['lanes'] and ordered==result['ordered_games'],'All actual lanes bind ordered complete barrier')
    sources=[s for proof in proofs for s in proof['decision_sources']]
    c.require(len(sources)==len(set(sources)),'Cross-lane source uniqueness')
    return dict(status='passed',games=len(ordered),ordered_games=ordered,lane_proofs=proofs)
