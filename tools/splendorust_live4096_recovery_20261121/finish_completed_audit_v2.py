"""Continue only unaudited saved games after the separate900-second audit cap.

Passed per-game proofs are reused only after current original artifact bindings
and their exact request inventories are rechecked. No models or games run.
The first auditor and any bound refusal remain unchanged and explicitly linked.
"""
from pathlib import Path
import os,threading,time,traceback
import psutil
from tools.splendorust_live4096_20261120_v2 import common as c,schedule
from tools.splendorust_live4096_20261120_v2.live import verifier as v
from tools.future_training_rules_20261021 import verify_runtime_sources

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'outputs/splendorust_live4096_20261120_02'
PREP=ROOT/'outputs/splendorust_live4096_recovery_preparation_20261121_01'
PRIOR=PREP/'completed_audit'
OUT=PREP/'completed_audit_remainder_v2'
SOURCE_SHA='793d8ebfc58c8998998c859c1f5da4dcfd4720a9efc27af9946e9c9e0dd7cb5f'
FREEZE_SHA='51e6eb11a3053d3f6b117250ba307222e88027dca77aed5e853adbbeaf50e7ea'
LIMIT=7200.


def only_budget_failure(value):
    error=value.get('error')
    return isinstance(error,str) and error.rstrip().endswith('TimeoutError: Separate saved audit900-second cap')


def validate_reused_row(previous,ending,game,index,paths):
    c.require(set(previous)=={'game_index','game','journal','plies','decision_sources_count','decision_sources_sha256','failed_decisions'},
        'Exact passed-game predecessor receipt schema')
    c.require(previous['game_index']==index and previous['game']==game and previous['journal']==ending['journal']
        and previous['plies']==ending['plies'] and previous['failed_decisions']==int(ending['failure'] is not None),
        'Passed predecessor proof binds exact current game ending and journal')
    c.require(len(paths)==len(set(paths))==previous['decision_sources_count']==previous['plies']
        and c.digest(sorted(paths))==previous['decision_sources_sha256'],'Current original response inventory exactly matches passed proof')


def save(name,value,mutable=False):
    path=OUT/name;tmp=path.with_name(path.name+'.pending')
    c.require(mutable or not path.exists(),'Exclusive separately bounded remainder receipt')
    with tmp.open('wb' if mutable else 'xb') as f:f.write((c.canonical(value)+'\n').encode());f.flush();os.fsync(f.fileno())
    if mutable:os.replace(tmp,path)
    else:os.rename(tmp,path)
    return c.artifact(path)


def run():
    OUT.mkdir(parents=True,exist_ok=False);start=time.monotonic();proc=psutil.Process();done=threading.Event()
    metrics=dict(games_reused=0,games_newly_audited=0,accepted_decisions=0,peak_rss_bytes=0)
    absolute_deadline=float('inf')
    def guard():
        metrics['peak_rss_bytes']=max(metrics['peak_rss_bytes'],proc.memory_info().rss)
        c.require(time.monotonic()-start<LIMIT,'Separate2hour saved-evidence remainder cap')
        c.require(time.time()<absolute_deadline,'Original totalUTCdeadline unchanged')
        c.require(metrics['peak_rss_bytes']<=2*1024**3,'Actual2GiB saved-evidence RSS bound')
    def watchdog():
        while not done.wait(.5):
            try:guard()
            except BaseException:
                try:save('watchdog_failure.json',dict(error=traceback.format_exc(),metrics=metrics,models=0,games=0))
                finally:os._exit(94)
    threading.Thread(target=watchdog,daemon=True).start()
    try:
        if 8 in proc.cpu_affinity():proc.cpu_affinity([8])
        try:proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except (AttributeError,psutil.AccessDenied):pass
        plan=c.read(OLD/'freeze.json');claim=c.read(OLD/'claim.json');freeze=c.artifact(OLD/'freeze.json')
        c.require(freeze['sha256']==FREEZE_SHA,'Exact original frozen plan')
        absolute_deadline=claim['unix_origin']+plan['limits']['total_seconds'];guard()
        c.require(verify_runtime_sources()==plan['corrected_source_receipt'],'Corrected saved-evaluator startup guard')
        prior_started=c.read(PRIOR/'started.json');prior_admission=c.read(PRIOR/'admission.json')
        c.require(not c.exact_alive(prior_started['identity']),'Prior bounded auditor actually exited')
        c.verify([prior_started['source']]);c.require(prior_started['source']['sha256']==SOURCE_SHA,'Qualified immutable prior audit implementation')
        c.require(prior_started['cap_seconds']==900 and prior_started['freeze']==freeze and prior_started['original_total_deadline']==absolute_deadline,
            'Exact original separate audit cap and unchanged studyUTCdeadline')
        c.require(prior_admission['status']=='passed' and prior_admission['freeze']==freeze
            and prior_admission['inputs_verified']==2217 and prior_admission['frozen_inputs_sha256']==c.digest(plan['inputs']),
            'Reuse only passed original2217input audit with exact inventory binding')
        failure_items=[]
        for name in ['failure.json','watchdog_failure.json']:
            path=PRIOR/name
            if path.exists():
                c.require(only_budget_failure(c.read(path)),'Only900second audit-cap failure permits automatic remainder')
                failure_items.append(c.artifact(path))
        c.require(failure_items and not (PRIOR/'result.json').exists(),'Remainder applies only after preserved audit-cap incompletion')
        for identity in prior_admission['exact_identities']:guard();c.require(not c.exact_alive(identity),'Every original study identity still absent')
        c.require(c.artifact(c.resolve(plan['console_executable']))==plan['console_executable'],'Originalconsolepinunchanged')
        save('started.json',dict(identity=c.identity(),source=c.artifact(__file__),freeze=freeze,
            predecessor_started=c.artifact(PRIOR/'started.json'),predecessor_admission=c.artifact(PRIOR/'admission.json'),
            preserved_budget_failure=failure_items,cap_seconds=LIMIT,original_total_deadline=absolute_deadline,
            models_run=0,new_games_run=0))
        inventory={};unfinished=[]
        for folder in sorted((OLD/'blocks/b00').glob('lane_*/worker/arena/games/g*')):
            index=int(folder.name[1:]);c.require(index not in inventory and index not in unfinished,'No duplicate game directory')
            if (folder/'result.json').exists():inventory[index]=folder
            else:unfinished.append(index)
        c.require(sorted(inventory)==list(range(229)) and sorted(unfinished)==[229,230,231,232],'Exact original completed and pending game inventory')
        prior_files={int(p.stem[5:]):p for p in PRIOR.glob('game_*.json')}
        c.require(set(prior_files)<=set(inventory),'No extra predecessor game proof')
        initials=v.read_bound(plan['initials']);specs={s['game_index']:s for s in schedule.stage_specs('main',0)}
        used=set();combined=[];failed_decisions=0
        for index,folder in sorted(inventory.items()):
            guard();ending=c.read(folder/'result.json');game=c.artifact(folder/'result.json')
            if index in prior_files:
                previous=c.read(prior_files[index])
                c.verify([previous['journal']],guard);paths=[]
                for event in v.journal_rows(previous['journal']):
                    guard()
                    if event['kind']=='response':
                        item=event['data']['source'];c.verify([item],guard);paths.append(item['path'])
                validate_reused_row(previous,ending,game,index,paths)
                row=dict(previous,reused_predecessor=c.artifact(prior_files[index]));metrics['games_reused']+=1
            else:
                proof=v.verify_game(folder,plan,specs[index],boundary=guard,initials=initials)
                c.require(proof['status']=='passed' and c.artifact(folder/'result.json')==game,'Newly audited original record unchanged')
                paths=proof['decision_sources'];row=dict(game_index=index,game=game,journal=ending['journal'],plies=proof['plies'],
                    decision_sources_count=len(paths),decision_sources_sha256=c.digest(sorted(paths)),failed_decisions=proof['failed_decisions'],reused_predecessor=None)
                metrics['games_newly_audited']+=1
            c.require(not used.intersection(paths),'No original response reused across any audited or reused game')
            used.update(paths);metrics['accepted_decisions']+=row['plies'];failed_decisions+=row['failed_decisions']
            combined.append(save(f'game_{index:04d}.json',row))
            save('progress.json',dict(**metrics,elapsed_seconds=time.monotonic()-start),True)
        prefix_path=PREP/'prefix_audit/result.json';prefix=c.read(prefix_path)
        c.require(prefix['status']=='passed' and prefix['freeze']==freeze and prefix['completed_games_crosschecked']==229
            and prefix['completed_prefix_decisions']==105 and prefix['completed_sources_count']==len(used)
            and prefix['completed_sources_sha256']==c.digest(sorted(used)),'Independent completed-prefix cross-audit agrees with every original source')
        c.require(metrics['games_reused']+metrics['games_newly_audited']==229 and len(used)==metrics['accepted_decisions'],
            'Complete229game verification with explicit passed receipt reuse')
        guard();result=dict(status='passed_recovered_saved_verification',freeze=freeze,source=c.artifact(__file__),**metrics,
            original_inputs_verified_once=2217,predecessor_admission=c.artifact(PRIOR/'admission.json'),
            preserved_budget_failure=failure_items,game_proofs=combined,prefix_audit=c.artifact(prefix_path),
            recorded_failed_decisions=failed_decisions,decision_sources_sha256=c.digest(sorted(used)),
            exact_old_identities_absent=len(prior_admission['exact_identities']),console_pin_unchanged=True,
            elapsed_seconds=time.monotonic()-start,models_run=0,new_games_run=0,original_evidence_untouched=True,
            scope='229 original saved-game proofs, reused only after original artifact/source inventory checks;105 prefixes separately audited. '
                'Original bounded audit failure retained. No interrupted service closure, model replay, final study acceptance, or restart claimed.')
        save('result.json',result);print(c.canonical({k:v for k,v in result.items() if k!='game_proofs'}));return 0
    except BaseException:
        error=traceback.format_exc();save('failure.json',dict(status='failed',error=error,metrics=metrics,
            elapsed_seconds=time.monotonic()-start,models_run=0,new_games_run=0,original_evidence_untouched=True));print(error);return 1
    finally:done.set()


if __name__=='__main__':raise SystemExit(run())
