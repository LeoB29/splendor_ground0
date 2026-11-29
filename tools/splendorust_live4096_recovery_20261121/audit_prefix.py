"""Saved-only independent audit of105 accepted moves and four pending dispatches."""
from pathlib import Path
import json,os,time,traceback
import psutil
from tools.splendorust_live4096_20261120_v2 import common as c,schedule
from tools.splendorust_live4096_20261120_v2.live import verifier as v
from tools.external_strength_screen_20261018 import audit as ledger,rules
from tools.future_training_rules_20261021 import decode_training_snapshot,verify_runtime_sources

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'outputs/splendorust_live4096_20261120_02'
OUT=ROOT/'outputs/splendorust_live4096_recovery_preparation_20261121_01/prefix_audit'
RAW=OUT.parent/'inspection/raw_audit.json'
EXPECTED=[(0,230,31),(1,231,25),(2,229,34),(3,232,15)]


def save(name,value):
    path=OUT/name;temp=path.with_name(path.name+'.pending')
    c.require(not path.exists(),'Exclusive separate prefix audit receipt')
    with temp.open('xb') as f:f.write((c.canonical(value)+'\n').encode());f.flush();os.fsync(f.fileno())
    os.rename(temp,path);return c.artifact(path)


def run():
    OUT.mkdir(parents=True,exist_ok=False);begun=time.monotonic();proc=psutil.Process();peak=0
    try:
        if 8 in proc.cpu_affinity():proc.cpu_affinity([8])
        try:proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except (AttributeError,psutil.AccessDenied):pass
        plan=c.read(OLD/'freeze.json');claim=c.read(OLD/'claim.json');frozen=c.artifact(OLD/'freeze.json')
        c.require(frozen['sha256']=='51e6eb11a3053d3f6b117250ba307222e88027dca77aed5e853adbbeaf50e7ea','Exact original freeze')
        def guard():
            nonlocal peak
            peak=max(peak,proc.memory_info().rss)
            c.require(time.monotonic()-begun<600 and time.time()<claim['unix_origin']+plan['limits']['total_seconds'],
                'Bounded prefix audit within original absolute deadline')
            c.require(peak<=2*1024**3,'Bounded2GiB prefix audit RSS')
        guard();sources=verify_runtime_sources();c.require(sources==plan['corrected_source_receipt'],'Original corrected runtime sources')
        raw=c.read(RAW);c.require(raw['status']=='passed','Bound passed raw interruption audit')
        from tools.splendorust_live4096_20261120_v2.live.qualification import validate_live_result
        initial_inventory=v.read_bound(plan['initials']);specs={s['game_index']:s for s in schedule.stage_specs('main',0)}
        used=set();proofs=[];accepted=0
        for lane,index,expected_count in EXPECTED:
            guard();folder=OLD/f'blocks/b00/lane_{lane}/worker/arena/games/g{index:04d}'
            c.require(not (folder/'result.json').exists(),'Interrupted game has no invented ending')
            journal=c.artifact(folder/'events.jsonl.gz');events=list(v.journal_rows(journal));spec=specs[index]
            controller=c.read(folder.parent.parent/'controller.json')
            c.require(controller['plan_sha256']==c.digest(plan),'Original controller exact plan')
            current,initial=v.initial_for(spec,plan,initial_inventory);last_action=None;pending=None;local=[]
            c.require(len(events)==3*expected_count+1,'Exactly accepted triples plus one original pending dispatch')
            for ply in range(expected_count+1):
                guard();dispatch=events[3*ply];d=dispatch['data'];seat=current['state']['current_player']
                model=spec['candidate'] if seat==spec['candidate_seat'] else 'parent'
                c.require(not current['state']['terminal'] and dispatch['kind']=='dispatch','Live prefix dispatch boundary')
                c.require(d['spec']==spec and type(d['ply']) is int and d['ply']==ply and d['seat']==seat
                    and d['pool']==3 and d['model_id']==model and d['before']==current
                    and d['deadline_seconds']==120 and d['attempt']==1 and d['identity']==controller['identity'],
                    'Exact original contiguous dispatch state, player, attempt and owner')
                c.require(type(d['dispatched_monotonic_ns']) is int and d['dispatched_monotonic_ns']>0,'Original positive dispatch clock')
                decode_training_snapshot(current);ledger.check_observer(current,d['observer'])
                c.require(rules.observation_payload(decode_training_snapshot(current))==d['observer'],'Exact original observation at every dispatch')
                if ply==expected_count:pending=dispatch;break
                response,transition=events[3*ply+1:3*ply+3];r=response['data'];t=transition['data']
                c.require(response['kind']=='response' and r['ply']==ply and r['dispatch_sha256']==c.digest(dispatch),
                    'Exact original response follows its dispatch')
                source=r['source'];c.require(source['path'] not in used,'No response reused in interrupted prefixes')
                used.add(source['path']);local.append(source);clock=v.read_decision_source(source)
                c.require(clock['status']=='ok','All preceding prefix decisions completed successfully')
                validate_live_result(clock['result'],d['observer'],3,plan,model_id=model)
                action=clock['result']['action'];after=ledger.transition(current,action);decode_training_snapshot(after)
                c.require(transition['kind']=='transition' and t['ply']==ply and t['source']==source
                    and t['completed'] is True and t['action']==action and t['failure'] is None and t['after']==after,
                    'Independent corrected dictionary ledger reproduces exact stored successor')
                c.require(after['state']['terminal'] or (after!=current and not(action['action_type']=='PASS' and last_action=='PASS')),
                    'No unadjudicated prefix deadlock')
                current=after;last_action=action['action_type'];accepted+=1
            c.require(pending is events[-1] and pending['data']['before']==current,'Final pending dispatch binds independently reconstructed state')
            proof=dict(lane=lane,game_index=index,accepted_decisions=expected_count,journal=journal,initial=initial,
                controller=c.artifact(folder.parent.parent/'controller.json'),decision_sources=local,
                pending_dispatch_sha256=c.digest(pending),pending_ply=expected_count,
                reconstructed_before_sha256=c.digest(current),observer_sha256=c.digest(pending['data']['observer']),
                pending_dispatch_time=pending['data']['time'],original_clock_retained=True,no_model_retry=True)
            proofs.append(save(f'prefix_lane_{lane}.json',proof))
        c.require(accepted==105 and len(used)==105,'All105 completed prefix moves exactly once')
        # Independently check that no prefix source occurs in a completed game.
        complete_paths=set();complete_count=0
        for path in sorted((OLD/'blocks/b00').glob('lane_*/worker/arena/games/g*/result.json')):
            guard();ending=c.read(path);complete_count+=1
            for event in v.journal_rows(ending['journal']):
                guard()
                if event['kind']=='response':
                    source=event['data']['source']['path'];c.require(source not in complete_paths,'No completed response repeated in original journals')
                    complete_paths.add(source)
        c.require(complete_count==229 and not used.intersection(complete_paths),'229 completed games are disjoint from all four prefixes')
        guard();result=dict(status='passed',freeze=frozen,source=c.artifact(__file__),raw_audit=c.artifact(RAW),
            completed_prefix_decisions=accepted,unfinished_games=4,prefix_proofs=proofs,
            completed_games_crosschecked=complete_count,completed_sources_count=len(complete_paths),
            completed_sources_sha256=c.digest(sorted(complete_paths)),prefix_sources_sha256=c.digest(sorted(used)),
            peak_rss_bytes=peak,elapsed_seconds=time.monotonic()-begun,models_run=0,new_games_run=0,
            original_evidence_untouched=True,scope='Original accepted prefix clocks, hashchains, states, observations and independent ledger transitions. '
            'Pending moves remain unanswered; no model calls, result reconstruction or retry authorization.')
        save('result.json',result);print(c.canonical(result));return 0
    except BaseException:
        error=traceback.format_exc();save('failure.json',dict(status='failed',error=error,elapsed_seconds=time.monotonic()-begun,
            original_evidence_untouched=True,models_run=0,new_games_run=0));print(error);return 1


if __name__=='__main__':raise SystemExit(run())
