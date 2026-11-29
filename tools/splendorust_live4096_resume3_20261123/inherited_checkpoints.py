"""Qualified reuse of two completed predecessor checkpoint audits and replays.

This does not rerun their ledger/packet audits or any model. It authenticates
the frozen implementation, physical files, actual exited workers, prior audit
receipts, exclusive decision inventories and independently recomputed looks.
"""
from pathlib import Path
import argparse, json, time, traceback
from . import common as c, recovery_evidence as e
from tools.splendorust_live4096_resume_20261121 import acceptance as pa, schedule as ps, sequential as seq
from tools.splendorust_live4096_resume_20261121.live import verifier as pv, ownership as own
from tools.splendorust_live4096_resume_20261121 import recovery_evidence_gate as pg


def validate_reuse_scope(result):
    c.require(result['status']=='passed_qualified_checkpoint_reuse' and result['blocks']==[0,1]
        and result['games_reused']==800 and result['whole_game_replays_reused']==8
        and result['no_new_game_or_model'] is True and result['prior_root_clean_exit_claimed'] is False,
        'Exactly two previously completed checkpoints, honest interrupted root lifecycle')
    c.require(len(result['stage_proofs'])==len(result['replay_proofs'])==len(result['looks'])==2,
        'Every reused stage retains its mandatory replay and scheduled look')


def validate_checkpoint_receipt(stage_item,replay_item,look_item,stage,replay,look,block):
    c.require(block in (0,1) and stage['status']=='passed' and stage['stage']=='main' and stage['block']==block
        and len(stage['ordered_games'])==400 and [r['spec']['game_index'] for r in stage['ordered_games']]==list(range(block*400,(block+1)*400)),
        'Exact inherited400-game block and prospective order')
    c.require(replay['status']=='passed' and replay['request']['kind']==replay['request']['mode']=='replay'
        and len(replay['request']['games'])==4,'Four complete mandatory replay games cannot be omitted')
    c.require(look['status']=='passed' and look['look_pairs']==(block+1)*200 and look['preceding_stage']==stage_item
        and look['preceding_serial_replays']==replay_item and look['analysis']['decision']['stop'] is False,
        'Only a complete previously verified continue checkpoint may be inherited')
    return True


def audit(output):
    import psutil
    from tools.future_training_rules_20261021 import verify_runtime_sources
    output=Path(output);c.require(output.resolve().is_relative_to(c.PREP.resolve()),'Separate inherited audit output')
    output.mkdir(parents=True,exist_ok=False);start=time.monotonic();proc=psutil.Process()
    proc.cpu_affinity([8]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    def boundary():
        c.require(time.monotonic()-start<10800 and time.time()<1795909601.973923,'Three-hour inherited reuse audit within original deadline')
        c.require(proc.memory_info().rss<2*c.GiB,'Inherited audit2GiB ceiling')
    try:
        old_item=c.artifact(c.ORIGINAL_OUT/'freeze.json');plan=e.read_bound(old_item,boundary)
        c.require(old_item['sha256']==e.FREEZE and verify_runtime_sources()==plan['corrected_source_receipt'],'Exact predecessor corrected execution')
        c.verify(plan['inputs'],boundary)
        preservation=c.artifact(c.PREP/'preservation/result.json');_,inventory=e.inventory_rows(preservation,boundary)
        # Preserve the already-qualified generation-zero interrupted-service
        # proof and check its original bytes once, without redoing its ledger.
        earlier=pg.verify_original_evidence(plan,boundary,full_services=False)
        prior_services=e.read_bound(plan['recovery']['service_audit'],boundary)
        old_records=e.read_bound(prior_services['accepted_records'],boundary)['records']
        record_map={r['source']['path']:r for r in old_records}
        c.require(len(record_map)==12831,'All earlier ordinary decisions remain available for chain reuse')
        inherited_records=[];inherited_games=[];stages=[];replays=[];looks=[];all_sources=set();all_replay_sources=set();executions=[]

        def bound(item):
            boundary();e.bind_inventory(item,inventory);return c.read(c.resolve(item))

        def closed_services(payload,role):
            audits=bound(payload['service_audit']);c.require(len(audits)==len(payload['services']),'One prior audit per closed service')
            sources=set()
            for service_item,proof in zip(payload['services'],audits,strict=True):
                exit=bound(service_item);folder=c.resolve(service_item).parent
                c.require(proof['actual_exit']==service_item and proof['status']=='passed' and exit['status']=='passed'
                    and exit['exit_code']==0 and exit['error'] is None and exit['failed_clock'] is None
                    and exit['exact_owned_absence'] is True and exit['role']==role and exit['plan']==old_item
                    and exit['freeze_sha256']==e.FREEZE,'Previously audited successful service has exact lifetime custody')
                for item in proof['evidence']:e.bind_inventory(item,inventory)
                book=exit['book'];expected={}
                for name in book['native_pids']:
                    model,native_role=name.split(':')
                    descriptor=plan['control_profiles'][model]['legacy_p3_q16'] if native_role=='control' else plan['research_profiles'][model]['legacy_p3_q16' if native_role=='reference' else 'legacy_p3_q512']
                    doc=e.read_bound(descriptor,boundary);expected[name]=c.artifact(c.ROOT/doc['native_binary'])
                    c.require(expected[name]['sha256']==doc['native_binary_sha256'],'Original native executable pin')
                own.validate_book(book,expected,plan['console_executable'],affinity=exit['model_affinity'])
                for identity in [exit['identity'],*exit['owned_identities']]:
                    boundary();c.require(not c.exact_alive(identity),'Every inherited successful service identity remains absent')
                shared=bound(exit['shared_records'])
                c.require(shared['proof']['both_original_gzip_byte_streams_exact'] is True and shared['links']==exit['requests']
                    and shared['requests']==proof['requests'] and proof['forensics']['status']=='passed'
                    and proof['forensics']['gzip_complete'] is True and not proof['forensics']['failed_tail_events'],
                    'Prior exact lossless full-wire/forensic proof retained without weakening')
                for item in shared['links']:e.bind_inventory(item,inventory)
                event_item=c.artifact(folder/'transport/events.jsonl');e.bind_inventory(event_item,inventory)
                with c.resolve(event_item).open('r',encoding='utf-8') as stream:
                    events=[json.loads(line,object_pairs_hook=c._unique) for line in stream]
                c.require(len(events)==len(exit['requests']),'Every trusted clock event belongs to one prior service request')
                for ordinal,(link_item,event) in enumerate(zip(exit['requests'],events,strict=True),1):
                    boundary();link=bound(link_item);e.bind_inventory(link['source'],inventory);e.bind_inventory(link['input'],inventory)
                    request=f'request-{ordinal:08d}';c.require(event['request_id']==link['request_id']==request,'Exact contiguous original request sequence')
                    # Full event/result equality was independently checked in
                    # the preserved service audit; authenticated clock metadata
                    # is enough to recover timings and unique request identity.
                    from tools.splendorust_search_scale_20261024.audit import check_clock
                    check_clock(event,limit=300 if ordinal==1 else 120)
                    c.require(event['status']=='ok' and event['deadline_seconds']==(300 if ordinal==1 else 120),'Original accepted unextended clock')
                    if ordinal==1:continue
                    path=link['source']['path'];c.require(path not in sources,'One response per closed service')
                    sources.add(path)
                    record=dict(source=link['source'],request_id=request,receipt_elapsed_seconds=event['receipt_elapsed_seconds'],result_sha256=link['result_sha256'])
                    c.require(path not in record_map,'No source reused between interrupted ancestor and closed predecessor lives')
                    record_map[path]=record
            return sources

        for block in (0,1):
            boundary();stage_item=c.artifact(c.ORIGINAL_OUT/f'blocks/b{block:02d}/stage_receipt.json');saved=bound(stage_item)
            replay_item=c.artifact(c.ORIGINAL_OUT/f'replays/b{block:02d}/serial_stage_receipt.json');replay=bound(replay_item)
            look_item=c.artifact(c.ORIGINAL_OUT/f'looks/look{(block+1)*200:04d}.json');look=bound(look_item)
            validate_checkpoint_receipt(stage_item,replay_item,look_item,saved,replay,look,block)
            c.require(saved['status']=='passed' and saved['stage']=='main' and saved['block']==block
                and [r['spec'] for r in saved['ordered_games']]==ps.stage_specs('main',block),'Exact previously completed frozen400-game block')
            c.require(look['status']=='passed' and look['preceding_stage']==stage_item and look['preceding_serial_replays']==replay_item
                and look['analysis']['decision']['stop'] is False,'Only a completed audited continue checkpoint may be inherited')
            c.require([r['lane'] for r in saved['executions']]==[0,1,2,3],'All four prior lane executions')
            lane_proofs=[];lane_executions=[];new_lane_sources=set()
            for row in saved['executions']:
                checked=pa.verify_execution(row['execution'],plan,expected_request=row['request'],expected_module=pc_package()+'.live.worker',boundary=boundary)
                payload=checked['payload'];c.require(payload==saved['lanes'][row['lane']] and bound(payload['receipt'])=={k:v for k,v in payload.items() if k!='receipt'},'Exact previous complete lane receipt')
                service_sources=closed_services(payload,'main');local=[];times=[];decisions=0
                for game in payload['games']:
                    ending=bound(game['game']);e.bind_inventory(ending['journal'],inventory)
                    paths=[x['data']['source']['path'] for x in pv.journal_rows(ending['journal']) if x['kind']=='response']
                    if 'recovery_prefix' in ending:
                        c.require(block==0 and ending['spec']['game_index'] in (229,230,231,232),'Only first recovered games have ancestral prefix')
                        prefix=earlier['prefixstates'][ending['spec']['game_index']]['proof']['decision_sources']
                        paths=[r['path'] for r in prefix]+paths
                    c.require(len(paths)==ending['plies'] and len(paths)==len(set(paths)) and ending['failure'] is None,'All accepted moves in previously audited ending')
                    c.require(not set(local).intersection(paths),'No source repeated between inherited games');local.extend(paths)
                    c.require(all(p in record_map for p in paths),'All inherited accepted moves belong to qualified services')
                    times.extend(record_map[p]['receipt_elapsed_seconds'] for p in paths);decisions+=ending['plies']
                expected_new=set(local)-set(earlier['prefix_decision_sources'])
                c.require(expected_new==service_sources and not new_lane_sources.intersection(expected_new),'Every and only prior service response plays once')
                new_lane_sources.update(expected_new)
                lane_proofs.append(dict(status='passed',games=len(payload['games']),decisions=decisions,timings=times,failed_decisions=0,
                    decision_sources=sorted(local),new_decision_sources=sorted(expected_new),game_artifacts=[g['game'] for g in payload['games']],audit_reused=True))
                lane_executions.append(checked['execution']);executions.append(row['execution'])
            stage_sources=[p for x in lane_proofs for p in x['decision_sources']]
            old_times=[]
            if block==0:
                c.require(saved['schema']=='recovered_live4096_stage_v1' and saved['original_games']==earlier['original_games'],'Earlier229 saved completions remain in first block')
                stage_sources=earlier['completed_decision_sources']+stage_sources;old_times=earlier['completed_timings']
            c.require(len(stage_sources)==len(set(stage_sources)) and not all_sources.intersection(stage_sources),'Inherited blocks use every response once')
            all_sources.update(stage_sources);games=[]
            for row in saved['ordered_games']:
                ending=e.read_bound(row['game'],boundary)
                c.require(ending['complete'] is True and ending['spec']==row['spec'],'Exact preserved game ending')
                games.append(dict(spec=ending['spec'],game=row['game'],candidate_points2=ending['candidate_points2'],plies=ending['plies'],reason=ending['reason']))
            stage=dict(stage='main',block=block,games=games,receipt=stage_item,executions=[r['execution'] for r in saved['executions']],
                monotonic_start=min(x['monotonic_start'] for x in lane_executions),monotonic_end=max(x['monotonic_end'] for x in lane_executions),
                unix_start=min(x['unix_start'] for x in lane_executions),unix_end=max(x['unix_end'] for x in lane_executions),
                proof=dict(status='passed',games=400,ordered_games=saved['ordered_games'],lane_proofs=lane_proofs,
                    original_completed_timings=old_times,decision_sources=stage_sources,qualified_prior_audit_reused=True))
            expected=[row['game'] for row in saved['ordered_games'] if row['spec']['game_id'] in pa.mandatory_replay_ids('main',block)]
            request=replay['request'];c.require(request['games']==expected and request['kind']==request['mode']=='replay','Exact four mandatory prior replay games')
            checked=pa.verify_execution(replay['execution'],plan,expected_request=request,expected_module=pc_package()+'.live.worker',boundary=boundary)
            payload=checked['payload'];c.require(payload==replay['payload'] and bound(payload['receipt'])=={k:v for k,v in payload.items() if k!='receipt'},'Exact prior serial receipt')
            service_sources=closed_services(payload,'replay');proof=bound(payload['replay_proof']);replay_sources=[]
            c.require(proof['status']=='passed' and proof['games']==4 and proof['actions_root_visits_root_value_bytes_and_full_results'] is True and proof['terminal_outcomes_exact'] is True,'Prior exact full scientific trajectory replay proof')
            for original,row,check in zip(expected,payload['replayed'],proof['checks'],strict=True):
                saved_replay=bound(row['replay']);c.require(row['original']==original and check['original']==original and check['replay']==row['replay'] and check['exact'] is True,'Every prior replay binds original and proof')
                replay_sources.extend(x['source']['path'] for x in saved_replay['moves'])
            c.require(len(replay_sources)==len(set(replay_sources))==proof['exact_decisions'] and set(replay_sources)==service_sources and
                not all_replay_sources.intersection(replay_sources) and not all_sources.intersection(replay_sources),'Exclusive inherited replay sources')
            all_replay_sources.update(replay_sources)
            ex=checked['execution'];c.require(stage['unix_end']<=ex['unix_start'],'Prior entire block exits before replay begins')
            if replays:c.require(replays[-1]['unix_end']<=stage['unix_start'],'Predecessor checkpoint replay barrier enforced')
            replays.append(dict(receipt=replay_item,execution=replay['execution'],proof=proof,monotonic_end=ex['monotonic_end'],unix_end=ex['unix_end'],qualified_prior_audit_reused=True))
            executions.append(replay['execution']);stages.append(stage);looks.append(look_item);inherited_games.extend(saved['ordered_games'])
            records=pa.pair_records([g for s in stages for g in s['games']],e.read_bound(plan['pair_schedule'],boundary)['main'])
            calibration=e.read_bound(plan['statistical_qualification'],boundary)
            check=seq.verify_ordered(ps.pair_descriptors('main'),records,calibration,(block+1)*200,look['analysis'])
            c.require(look['completed']==records and look['independent_arithmetic_check']==check,'Independently reconstructed prior scheduled arithmetic')
            print(f'Inherited checkpoint block{block}: exact qualified reuse passed',flush=True)
        c.require(len(inherited_games)==800 and len(all_sources)==sum(g['plies'] for s in stages for g in s['games']),'Every inherited playing move included exactly once')
        inherited_records=[record_map[p] for p in sorted(all_sources)]
        data=e._save(output/'inherited_proofs.json',dict(status='passed',stage_proofs=stages,replay_proofs=replays,original_games=inherited_games,
            records=inherited_records,decision_sources=sorted(all_sources),executions=executions))
        result=dict(status='passed_qualified_checkpoint_reuse',source=c.artifact(__file__),original_plan=old_item,preservation=preservation,
            inherited_archive=plan['recovery'],blocks=[0,1],games_reused=800,whole_game_replays_reused=8,
            stage_proofs=[s['receipt'] for s in stages],replay_proofs=[r['receipt'] for r in replays],looks=looks,proof_data=data,
            accepted_decisions=len(all_sources),decision_sources_sha256=c.digest(sorted(all_sources)),no_new_game_or_model=True,
            prior_root_clean_exit_claimed=False,exact_earlier_worker_exits_verified=True,elapsed_seconds=time.monotonic()-start,
            reuse_contract='Prior independently completed ledger, wire/forensic and exact replay audits are reused through source-bound immutable receipts and preserved physical hashes. This audit independently checks inventories, actual worker exits, clocks, exclusive sources and scheduled arithmetic.')
        validate_reuse_scope(result);e._save(output/'result.json',result);return result
    except BaseException:
        e._save(output/'failure.json',dict(status='failed',error=traceback.format_exc(),models_run=0,new_games_run=0,originals_unchanged=True));raise


def pc_package():return 'tools.splendorust_live4096_resume_20261121'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default=str(c.PREP/'inherited_audit'));args=p.parse_args()
    result=audit(args.output);print(c.canonical(dict(status=result['status'],accepted_decisions=result['accepted_decisions'],elapsed_seconds=result['elapsed_seconds'])))
