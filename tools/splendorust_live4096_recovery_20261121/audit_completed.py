"""Bounded, read-only audit of the original completed live4096 game records.

No inference, search, game play, or edits to original evidence are performed.
The report deliberately omits game scores. It does not claim service closure,
serial replay, or final study acceptance, all absent after the host restart.
"""
from pathlib import Path
import hashlib,json,os,threading,time,traceback
import psutil

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'outputs/splendorust_live4096_20261120_02'
OUT=ROOT/'outputs/splendorust_live4096_recovery_preparation_20261121_01/completed_audit'
FREEZE_SHA='51e6eb11a3053d3f6b117250ba307222e88027dca77aed5e853adbbeaf50e7ea'
SECONDS=900.
RSS_LIMIT=2*1024**3


def save(name,value,*,mutable=False):
    destination=OUT/name
    if not mutable and destination.exists():raise ValueError('Exclusive audit receipt already exists')
    temporary=destination.with_name(destination.name+'.pending')
    with temporary.open('wb' if mutable else 'xb') as stream:
        stream.write((json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode())
        stream.flush();os.fsync(stream.fileno())
    if mutable:os.replace(temporary,destination)
    else:os.rename(temporary,destination)


def identities(value):
    if isinstance(value,dict):
        if type(value.get('pid')) is int and type(value.get('created')) in (int,float):
            yield {'pid':value['pid'],'created':value['created']}
        for child in value.values():yield from identities(child)
    elif isinstance(value,list):
        for child in value:yield from identities(child)


def run():
    OUT.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();wall=time.time();process=psutil.Process();finished=threading.Event()
    clock={'deadline_utc':float('inf')};stats={'inputs_verified':0,'games_verified':0,'decisions_verified':0,'peak_rss_bytes':0}
    def guard():
        rss=process.memory_info().rss;stats['peak_rss_bytes']=max(stats['peak_rss_bytes'],rss)
        if time.monotonic()-started>=SECONDS:raise TimeoutError('Separate saved audit900-second cap')
        if time.time()>=clock['deadline_utc']:raise TimeoutError('Original total studyUTCdeadline expired')
        if rss>RSS_LIMIT:raise MemoryError('Separate saved audit2GiB RSS cap')
    def watchdog():
        while not finished.wait(.5):
            try:guard()
            except BaseException:
                try:save('watchdog_failure.json',dict(error=traceback.format_exc(),stats=stats,
                    original_evidence_untouched=True,models=0,games=0))
                finally:os._exit(93)
    threading.Thread(target=watchdog,daemon=True).start()
    try:
        if 8 in process.cpu_affinity():process.cpu_affinity([8])
        try:process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except (AttributeError,psutil.AccessDenied):pass
        from tools.splendorust_live4096_20261120_v2 import common as c,schedule
        from tools.splendorust_live4096_20261120_v2.live import verifier
        from tools.future_training_rules_20261021 import verify_runtime_sources
        freeze=c.artifact(OLD/'freeze.json');c.require(freeze['sha256']==FREEZE_SHA,'Exact original frozen plan')
        plan=c.read(OLD/'freeze.json');claim=c.read(OLD/'claim.json')
        clock['deadline_utc']=claim['unix_origin']+plan['limits']['total_seconds'];guard()
        sources=verify_runtime_sources()
        c.require(sources==plan['corrected_source_receipt'],'Original corrected runtime sources')
        save('started.json',dict(identity=c.identity(),started_utc_epoch=wall,started_monotonic=started,
            cap_seconds=SECONDS,rss_limit=RSS_LIMIT,original_total_deadline=clock['deadline_utc'],
            freeze=freeze,source=c.artifact(__file__),affinity=process.cpu_affinity(),models=0,games=0))
        c.require(len(plan['inputs'])==2217,'Exact original frozen input inventory')
        for item in plan['inputs']:
            c.verify([item],guard);stats['inputs_verified']+=1
        console_current=c.artifact(c.resolve(plan['console_executable']))
        c.require(console_current==plan['console_executable'],'Original console executable pin unchanged after Windows update')
        identity_paths=[OLD/'claim.json',OLD/'launcher_claim.json',OLD/'launch/root_release.json',
            OLD/'detached_main_launch/launch_receipt.json']
        for lane in sorted((OLD/'blocks/b00').glob('lane_*')):
            identity_paths.append(lane/'owner.json')
            for life in sorted((lane/'worker/live/services').glob('life_*')):
                identity_paths.extend([life/'native_startup.json',life/'transport/initialization.json',
                    life/'service/live_adapter_identity.json'])
        unique={};bindings=[]
        for path in identity_paths:
            guard();bindings.append(c.artifact(path))
            for identity in identities(c.read(path)):unique[(identity['pid'],identity['created'])]=identity
        c.require(len(unique)>=87,'Root,launcher,observer,four workers and all native service identities covered')
        for identity in unique.values():guard();c.require(not c.exact_alive(identity),'Every exact historical identity absent')
        save('admission.json',dict(status='passed',freeze=freeze,inputs_verified=stats['inputs_verified'],
            frozen_inputs_sha256=c.digest(plan['inputs']),console=console_current,
            exact_identities=list(unique.values()),identity_bindings=bindings,
            original_deadline=clock['deadline_utc'],models=0,games=0))
        initials=verifier.read_bound(plan['initials']);specs={x['game_index']:x for x in schedule.stage_specs('main',0)}
        completed=[];unfinished=[];all_indices=[];source_paths=set();game_receipts=[];failures=0
        for lane in sorted((OLD/'blocks/b00').glob('lane_*')):
            for folder in sorted((lane/'worker/arena/games').glob('g*')):
                guard();index=int(folder.name[1:]);all_indices.append(index)
                if not (folder/'result.json').exists():unfinished.append(index);continue
                before=c.artifact(folder/'result.json');ending=c.read(folder/'result.json')
                proof=verifier.verify_game(folder,plan,specs[index],boundary=guard,initials=initials)
                c.require(before==c.artifact(folder/'result.json'),'Original result remained unchanged during audit')
                c.require(proof['status']=='passed' and proof['spec']==specs[index],'Full original saved-game verification')
                c.require(not source_paths.intersection(proof['decision_sources']),'No decision response reused between completed games')
                source_paths.update(proof['decision_sources']);completed.append(index);failures+=proof['failed_decisions']
                stats['games_verified']+=1;stats['decisions_verified']+=proof['plies']
                row=dict(game_index=index,game=before,journal=ending['journal'],plies=proof['plies'],
                    decision_sources_count=len(proof['decision_sources']),decision_sources_sha256=c.digest(proof['decision_sources']),
                    failed_decisions=proof['failed_decisions'])
                game_receipts.append(row);save(f'game_{index:04d}.json',row)
                save('progress.json',dict(**stats,elapsed_seconds=time.monotonic()-started),mutable=True)
        c.require(sorted(completed)==list(range(229)),'All229 completed games form exact original schedule prefix')
        c.require(sorted(unfinished)==[229,230,231,232],'Exactly the four original interrupted games')
        c.require(sorted(all_indices)==list(range(233)),'No duplicate or extra game directory')
        c.require(len(source_paths)==stats['decisions_verified'],'Exactly one completed source per accepted move')
        c.require(c.artifact(OLD/'freeze.json')==freeze,'Original freeze unchanged')
        guard()
        result=dict(status='passed',freeze=freeze,source=c.artifact(__file__),**stats,
            completed_game_indices=sorted(completed),unfinished_game_indices=sorted(unfinished),
            game_bindings=game_receipts,decision_sources_sha256=c.digest(sorted(source_paths)),
            recorded_failed_decisions=failures,exact_old_identities_absent=len(unique),console_pin_unchanged=True,
            elapsed_seconds=time.monotonic()-started,models_run=0,new_games_run=0,original_evidence_untouched=True,
            scope='Frozen2217inputs, exact old identity absence,229 full saved-game audits and no reused decision sources. '
                  'Does not claim interrupted service exit, raw forensic closure, serial model replay, or final study acceptance.')
        save('result.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('game_bindings','completed_game_indices')},sort_keys=True))
        return 0
    except BaseException:
        error=traceback.format_exc();save('failure.json',dict(status='failed',error=error,stats=stats,
            elapsed_seconds=time.monotonic()-started,original_evidence_untouched=True,models_run=0,new_games_run=0))
        print(error);return 1
    finally:finished.set()


if __name__=='__main__':raise SystemExit(run())
