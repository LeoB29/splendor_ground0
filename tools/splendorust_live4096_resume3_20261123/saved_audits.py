"""Bounded saved-only audits for the second recovery; never calls a model."""
from pathlib import Path
import argparse, gzip, json, time, traceback
from . import common as c, recovery_evidence as e
from tools.splendorust_live4096_resume_20261121 import common as pc, schedule as ps
from tools.splendorust_live4096_resume_20261121.live import verifier as v
from tools.external_strength_screen_20261018 import audit as ledger, rules
from tools.future_training_rules_20261021 import decode_training_snapshot, verify_runtime_sources


def run_audit(kind,output):
    import psutil
    output=Path(output);c.require(output.resolve().is_relative_to(c.PREP.resolve()),'Separate audit output')
    output.mkdir(parents=True,exist_ok=False);start=time.monotonic();proc=psutil.Process()
    proc.cpu_affinity([8]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    def boundary():
        c.require(time.monotonic()-start<7200 and time.time()<1795909601.973923,'Two-hour saved audit and original total deadline')
        c.require(proc.memory_info().rss<2*c.GiB,'Saved audit2GiB process ceiling')
    try:
        item=c.artifact(c.ORIGINAL_OUT/'freeze.json');c.require(item['sha256']==e.FREEZE,'Exact predecessor freeze')
        plan=c.read(c.resolve(item));c.require(verify_runtime_sources()==plan['corrected_source_receipt'],'Corrected saved audit sources')
        c.verify(plan['inputs'],boundary)
        raw_item=c.artifact(c.PREP/'admission01/boundary_audit.json');raw=e.read_bound(raw_item,boundary)
        c.require(raw['freeze']==item and raw['completed_games']==944 and raw['accepted_pending_prefix_plies']==92,'Exact admitted interruption')
        result=globals()['audit_'+kind](output,plan,raw,boundary)
        result.update(source=c.artifact(__file__),freeze=item,raw_audit=raw_item,models_run=0,new_games_run=0,
            original_evidence_untouched=True,elapsed_seconds=time.monotonic()-start)
        e._save(output/'result.json',result);print(c.canonical({k:v for k,v in result.items() if k in ('status','games_verified','decisions_verified','completed_prefix_decisions','elapsed_seconds')}),flush=True)
        return result
    except BaseException:
        e._save(output/'failure.json',dict(status='failed',error=traceback.format_exc(),models_run=0,new_games_run=0,original_evidence_untouched=True));raise


def audit_prefix(output,plan,raw,boundary):
    from tools.splendorust_live4096_resume_20261121.live.qualification import validate_live_result
    initials=v.read_bound(plan['initials']);specs={s['game_index']:s for s in ps.stage_specs('main',2)}
    used=set();proofs=[]
    for (lane,index,expected_count,pending),case in zip(e.EXPECTED,raw['cases'],strict=True):
        boundary();folder=c.ORIGINAL_OUT/f'blocks/b02/lane_{lane}/worker/arena/games/g{index:04d}'
        c.require(not (folder/'result.json').exists(),'Interrupted game has no ending')
        journal=c.artifact(folder/'events.jsonl.gz');events=list(v.journal_rows(journal));spec=specs[index]
        controller=v.read_bound(c.artifact(folder.parent.parent/'controller.json'))
        c.require(controller['plan_sha256']==c.digest(plan),'Exact predecessor controller plan')
        current,initial=v.initial_for(spec,plan,initials);last_action=None;local=[]
        c.require(len(events)==3*expected_count+1,'Accepted triples followed by one pending dispatch')
        for ply in range(expected_count+1):
            boundary();dispatch=events[3*ply];d=dispatch['data'];seat=current['state']['current_player']
            model=spec['candidate'] if seat==spec['candidate_seat'] else 'parent'
            c.require(not current['state']['terminal'] and dispatch['kind']=='dispatch','Live prefix dispatch')
            c.require(d['spec']==spec and type(d['ply']) is int and d['ply']==ply and d['seat']==seat
                and d['pool']==3 and d['model_id']==model and d['before']==current and d['deadline_seconds']==120
                and d['attempt']==1 and d['identity']==controller['identity'],'Exact contiguous original state/model/owner/clock')
            decode_training_snapshot(current);ledger.check_observer(current,d['observer'])
            c.require(rules.observation_payload(decode_training_snapshot(current))==d['observer'],'Exact legal observation')
            if ply==expected_count:break
            response,transition=events[3*ply+1:3*ply+3];r=response['data'];t=transition['data']
            c.require(response['kind']=='response' and r['ply']==ply and r['dispatch_sha256']==c.digest(dispatch),'Bound response')
            source=r['source'];c.require(source['path'] not in used,'Prefix response used once');used.add(source['path']);local.append(source)
            clock=v.read_decision_source(source);c.require(clock['status']=='ok','Accepted prefix decisions only')
            validate_live_result(clock['result'],d['observer'],3,plan,model_id=model)
            action=clock['result']['action'];after=ledger.transition(current,action);decode_training_snapshot(after)
            c.require(transition['kind']=='transition' and t['ply']==ply and t['source']==source and t['completed'] is True
                and t['action']==action and t['failure'] is None and t['after']==after,'Independent corrected transition equality')
            c.require(after['state']['terminal'] or (after!=current and not(action['action_type']=='PASS' and last_action=='PASS')),'No unresolved deadlock')
            current=after;last_action=action['action_type']
        c.require(journal==case['journal'] and c.digest(dispatch)==case['dispatch_sha256'] and c.digest(current)==case['before_sha256'],
            'Independently reconstructed prefix matches admitted exact pause boundary')
        proof=dict(lane=lane,game_index=index,spec=spec,accepted_decisions=expected_count,journal=journal,initial=initial,
            controller=c.artifact(folder.parent.parent/'controller.json'),decision_sources=local,last_action=last_action,
            pending_dispatch_sha256=c.digest(dispatch),pending_ply=expected_count,reconstructed_before_sha256=c.digest(current),
            observer_sha256=c.digest(d['observer']),pending_dispatch_time=d['time'],original_clock_retained=True,no_model_retry=True)
        proofs.append(e._save(output/f'prefix_lane_{lane}.json',proof))
    complete=set();count=0
    for path in sorted((c.ORIGINAL_OUT/'blocks/b02').glob('lane_*/worker/arena/games/g*/result.json')):
        boundary();ending=c.read(path);count+=1
        for event in v.journal_rows(ending['journal']):
            if event['kind']=='response':
                source=event['data']['source']['path'];c.require(source not in complete,'Completed sources unique');complete.add(source)
    c.require(count==144 and len(complete)==8000 and len(used)==92 and not used.intersection(complete),'144 completed and92 prefix decisions are disjoint')
    return dict(status='passed',completed_prefix_decisions=92,unfinished_games=4,prefix_proofs=proofs,
        completed_games_crosschecked=144,completed_sources_count=8000,completed_sources_sha256=c.digest(sorted(complete)),prefix_sources_sha256=c.digest(sorted(used)))


def audit_completed(output,plan,raw,boundary):
    expected={r['game_index']:r['result'] for r in raw['completed_inventory'] if 800<=r['game_index']<944}
    c.require(sorted(expected)==list(range(800,944)),'Exact144 saved completed block2 games')
    proofs=[];used=set();timings=[];specs={s['game_index']:s for s in ps.stage_specs('main',2)}
    for index,item in sorted(expected.items()):
        boundary();c.verify([item]);proof=v.verify_game(c.resolve(item).parent,plan,specs[index],boundary=boundary)
        c.require(proof['game']==item and not used.intersection(proof['decision_sources']),'Each full saved game has exclusive decisions')
        used.update(proof['decision_sources']);timings.extend(proof['timings']['3'])
        ending=c.read(c.resolve(item))
        saved=dict(game_index=index,game=item,journal=ending['journal'],plies=proof['plies'],
            decision_sources=proof['decision_sources'],timings=proof['timings']['3'],failed_decisions=proof['failed_decisions'])
        proofs.append(e._save(output/f'game_{index:04d}.json',saved))
        if len(proofs)%16==0:
            c.status(output/'progress.json',dict(games=len(proofs),total=144,time=c.now()))
    c.require(len(used)==len(timings)==8000,'All8,000 current completed decisions independently audited')
    return dict(status='passed',games_verified=144,decisions_verified=8000,completed_game_indices=list(range(800,944)),
        game_proofs=proofs,decision_sources_sha256=c.digest(sorted(used)),recorded_failed_decisions=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('kind',choices=('prefix','completed'));parser.add_argument('--output')
    args=parser.parse_args();run_audit(args.kind,args.output or c.PREP/(args.kind+'_audit'))
