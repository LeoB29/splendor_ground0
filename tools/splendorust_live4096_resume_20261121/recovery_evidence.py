"""Independent custody audit for preserved, OS-interrupted original evidence.

Old service shutdown is never described as successful. Original clocks, raw
wire, prevalidation forensic records and startup ownership are authenticated;
all recorded exact identities must now be absent. No model is invoked here.
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import os
import time
from . import common as c

PREP=c.ROOT/'outputs/splendorust_live4096_recovery_preparation_20261121_01'
OLD=c.ROOT/'outputs/splendorust_live4096_20261120_02'
FREEZE='51e6eb11a3053d3f6b117250ba307222e88027dca77aed5e853adbbeaf50e7ea'
EXPECTED=((0,230,31,3021),(1,231,25,3279),(2,229,34,3330),(3,232,15,3209))
_ORIGINAL_CACHE={}


def read_bound(item,boundary=lambda:None):
    c.verify([item],boundary);return c.read(c.resolve(item))


def _save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        stream.write(c.canonical(value)+'\n');stream.flush();os.fsync(stream.fileno())
    return c.artifact(path)


def check_preserved_set(result,rows):
    """Independently validate the inventory itself, before checking file bytes."""
    c.require(result['status']=='passed' and result['original_freeze_sha256']==FREEZE,'Passed exact original preservation')
    c.require(len(rows)==result['files']==39575 and sum(x['bytes'] for x in rows.values())==result['physical_bytes']==4400569585,
        'Full original preservation inventory and byte total')
    for path,item in rows.items():
        c.require(path==item['path'] and (c.ROOT/path).resolve().is_relative_to(OLD.resolve()),'Preserved paths remain within original attempt')


def inventory_rows(preservation,boundary=lambda:None,*,verify_bytes=False):
    result=read_bound(preservation,boundary);item=result['inventory'];c.verify([item],boundary)
    rows={}
    with gzip.open(c.resolve(item),'rt',encoding='utf-8') as stream:
        for line in stream:
            boundary();row=json.loads(line,object_pairs_hook=c._unique)
            c.require(row['path'] not in rows,'No duplicated original inventory path');rows[row['path']]=row
    check_preserved_set(result,rows)
    if verify_bytes:
        from tools.splendorust_live4096_recovery_20261121.preservation import verify_inventory
        verify_inventory(c.resolve(item),boundary)
    return result,rows


def bind_inventory(item,rows):
    row=rows.get(item['path'])
    c.require(row is not None and row['bytes']==item['bytes'] and row['sha256']==item['sha256'],
        'Artifact belongs to exact preserved original inventory: '+item['path'])


def _service_audit(lane,pending,plan,raw_case,rows,boundary):
    from tools.splendorust_live4096_20261120_v2.live import common as oc,ownership,qualification,compression
    from tools.splendorust_live4096_20261120_v2.live.adapters import unpack_result,LIVE_SCHEMA,PACK_SCHEMA
    folder=OLD/f'blocks/b00/lane_{lane}/worker/live/services/life_0000'
    initialization=c.artifact(folder/'transport/initialization.json');bind_inventory(initialization,rows)
    ready=c.read(c.resolve(initialization))['result'];identity=ready['identity']
    runtime_item=c.artifact(folder/'service/live_adapter_identity.json');bind_inventory(runtime_item,rows)
    runtime=c.read(c.resolve(runtime_item));startup_item=c.artifact(folder/'native_startup.json');bind_inventory(startup_item,rows)
    startup=c.read(c.resolve(startup_item));affinity=[plan['placement']['model_cpus'][lane]]
    c.require(ready==dict(identity=identity,role='main',freeze_sha256=FREEZE,live_schema=LIVE_SCHEMA,
        result_encoding=PACK_SCHEMA,native_pids=runtime['native_pids'],graph_identity=runtime['graph_identity']),
        'Original complete service readiness binds exact player graph and freeze')
    c.require(startup['identity']==identity and startup['runtime']==runtime_item and startup['model_affinity']==affinity,
        'Original exact service and model lane startup')
    expected={}
    for name in runtime['native_pids']:
        model,role=name.split(':')
        profile=plan['control_profiles'][model]['legacy_p3_q16'] if role=='control' else plan['research_profiles'][model]['legacy_p3_q16' if role=='reference' else 'legacy_p3_q512']
        doc=read_bound(profile,boundary);expected[name]=c.artifact(c.ROOT/doc['native_binary'])
        c.require(expected[name]['sha256']==doc['native_binary_sha256'],'Original native executable remains exact')
    ownership.validate_snapshot(identity,runtime['native_pids'],startup['rows'],expected,plan['console_executable'],affinity=affinity)
    identities=[identity,*[dict(pid=r['pid'],created=r['created']) for r in startup['rows']]]
    ownership.kernel.verify_observations(dict(status='passed',identity=identity,ownership_method=ownership.kernel.METHOD,
        observed_owned_identities=identities,job_membership_observations=startup['job_membership_observations']))
    proof_ids={(p['identity']['pid'],p['identity']['created']) for p in startup['job_membership_observations']}
    c.require(proof_ids>={(r['pid'],r['created']) for r in identities},'Every old service/native startup has retained kernel proof')
    for ident in identities:boundary();c.require(not c.exact_alive(ident),'Every exact interrupted service identity now absent')
    c.require(not any((folder/name).exists() for name in ('actual_exit.json','shared_records.json','service/service_exit.json','service/forensic_summary.json')),
        'No invented old closure or compacted replacement stream')
    sources=c.read(folder/'service/runtime_sources.json');c.require(sources['sources']==plan['corrected_source_receipt'],'Original corrected service source guard')
    fixtures=read_bound(plan['graph_parity_plan'],boundary)['fixtures'];qualification.verify_graph_evidence(folder/'service',fixtures)
    accepted=[];links=[];last=pending-1
    wire_path=folder/'transport/stdout.log';wire_item=c.artifact(wire_path);bind_inventory(wire_item,rows)
    clock_path=folder/'transport/events.jsonl';clock_item=c.artifact(clock_path);bind_inventory(clock_item,rows)
    with wire_path.open('rb') as wire,clock_path.open('rb') as events:
        line=wire.readline(16*c.MiB+1);c.require(line.endswith(b'\n') and len(line)<=16*c.MiB,'Original complete readiness wire')
        c.require(json.loads(line,object_pairs_hook=c._unique)==dict(type='ready',metadata=ready),'Saved readiness equals first raw wire frame')
        for ordinal in range(1,pending):
            boundary();request=f'request-{ordinal:08d}';link_item=c.artifact(folder/'links'/f'{request}.json');bind_inventory(link_item,rows)
            link=c.read(c.resolve(link_item));links.append(link_item)
            bind_inventory(link['source'],rows);bind_inventory(link['input'],rows)
            raw=read_bound(link['source'],boundary);inp=read_bound(link['input'],boundary)
            c.require(c.resolve(link['source'])==folder/'transport'/f'{request}.json.gz' and c.resolve(link['input'])==folder/'inputs'/f'{request}.json.gz',
                'Canonical original packed clock/input custody')
            c.require(link['archive'] is not None,'Accepted original packet has exact lossless compressed archive')
            compression.verify(link['source'],link['archive'],boundary)
            timeout=300 if ordinal==1 else 120
            qualification.check_clock(raw,limit=timeout)
            c.require(raw['status']=='ok' and raw['request_id']==link['request_id']==inp['request_id']==request,
                'All and only completed original request identities')
            c.require(inp['identity']==link['identity']==identity and inp['freeze_sha256']==FREEZE and link['timeout']==timeout,
                'Original service owner, freeze and unextended request clock')
            payload=inp['payload']
            if ordinal==1:c.require(payload==dict(operation='graph_parity',fixtures=fixtures),'Exactly one first graph admission')
            else:c.require(payload.get('operation') is None,'Only ordinary main decisions after graph admission')
            decoded=dict(raw);decoded['result']=unpack_result(raw['result'])
            c.require(c.digest(decoded)==link['decoded_sha256'] and c.digest(decoded['result'])==link['result_sha256'],
                'Complete lossless result and clock bind original link')
            line=wire.readline(16*c.MiB+1)
            c.require(line.endswith(b'\n') and len(line)<=16*c.MiB,'Complete bounded original response frame')
            packet=json.loads(line,object_pairs_hook=c._unique)
            c.require(packet==dict(type='response',request_id=request,result=raw['result']),'Original packed response equals full raw wire frame')
            event=events.readline(2*c.MiB+1);c.require(event.endswith(b'\n') and len(event)<=2*c.MiB,'Bounded trusted clock event')
            event=json.loads(event,object_pairs_hook=c._unique)
            c.require(event=={k:v for k,v in raw.items() if k!='result'},'Trusted clock journal exactly matches saved response clock')
            if ordinal>1:accepted.append(dict(source=link['source'],request_id=request,lane=lane,
                receipt_elapsed_seconds=raw['receipt_elapsed_seconds'],result_sha256=link['result_sha256']))
        c.require(not wire.read(1) and not events.read(1),'No ignored extra response, clock or partial wire tail')
    c.require({p.name for p in (folder/'links').iterdir()}=={f'request-{n:08d}.json' for n in range(1,pending)},'Exact original link inventory')
    c.require({p.name for p in (folder/'inputs').iterdir()}=={f'request-{n:08d}.json.gz' for n in range(1,pending+1)},'One extra original outstanding input only')
    pending_input=c.artifact(folder/'inputs'/f'request-{pending:08d}.json.gz');bind_inventory(pending_input,rows)
    failed=read_bound(pending_input,boundary);c.require(failed['request_id']==raw_case['request_id'] and pending_input==raw_case['input'],'Exact preserved unanswered input')
    for suffix in ('json','json.gz'):c.require(not(folder/'transport'/f'request-{pending:08d}.{suffix}').exists(),'Interrupted decision has no fabricated accepted clock')
    def expected_forensics():
        for item in links:
            boundary();link=c.read(c.resolve(item));raw=read_bound(link['source'],boundary);inp=read_bound(link['input'],boundary)
            yield dict(request_id=raw['request_id'],payload=inp['payload'],result=unpack_result(raw['result']))
    forensic=qualification.verify_service_forensics(folder/'service',expected_forensics(),boundary=boundary,
        failed_request=dict(request_id=failed['request_id'],payload=failed['payload']))
    bind_inventory(forensic['artifact'],rows)
    c.require(forensic['accepted_events']==pending-2 and forensic['events']==pending-2 and not forensic['gzip_complete'] and
        forensic['partial_row_bytes']==0 and forensic['failed_tail_events']==[] and not forensic['summary_present'],
        'Exact complete accepted forensic prefix and explicitly unclosed OS-interrupted stream')
    c.require(forensic['terminal_sha256']==raw_case['forensic']['terminal_chain_sha256'],'Independent full-result forensic audit agrees with raw hash-chain audit')
    return dict(status='passed_interrupted_service_evidence',lane=lane,identity=identity,exact_identities_absent=identities,
        initialization=initialization,runtime=runtime_item,startup=startup_item,wire=wire_item,clock_events=clock_item,
        links=links,accepted_decisions=len(accepted),accepted_records=accepted,pending_input=pending_input,
        forensic=forensic,old_clean_exit_claimed=False,old_end_ownership_snapshot_available=False,
        no_models_run=True)


def audit_old_services(output):
    from tools.future_training_rules_20261021 import verify_runtime_sources
    import psutil
    output=Path(output);c.require(output.resolve().is_relative_to(PREP.resolve()),'Separate preparation output only')
    output.mkdir(parents=True,exist_ok=False);start=time.monotonic();process=psutil.Process()
    if 10 in process.cpu_affinity():process.cpu_affinity([10])
    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    def boundary():
        c.require(time.monotonic()-start<5400 and time.time()<1795909601.973923,'Bounded original service audit and original total deadline')
        c.require(process.memory_info().rss<2*c.GiB,'Original service audit2GiB RSS cap')
    try:
        original=c.artifact(OLD/'freeze.json');c.require(original['sha256']==FREEZE,'Exact original freeze')
        plan=c.read(OLD/'freeze.json');c.require(verify_runtime_sources()==plan['corrected_source_receipt'],'Corrected runtime source guard')
        preservation=c.artifact(PREP/'preservation/result.json');_,rows=inventory_rows(preservation,boundary)
        raw_item=c.artifact(PREP/'inspection/raw_audit.json');raw=read_bound(raw_item,boundary)
        c.require(raw['status']=='passed' and raw['original_freeze']==original,'Passed raw original interruption audit')
        services=[];accepted=[]
        for spec,case in zip(EXPECTED,raw['cases'],strict=True):
            lane,index,ply,pending=spec;c.require((case['lane'],case['game'],case['zero_based_ply'],case['request_id'])==
                (lane,f'g{index:04d}',ply,f'request-{pending:08d}'),'Exact four original interrupted boundaries')
            proof=_service_audit(lane,pending,plan,case,rows,boundary);accepted.extend(proof.pop('accepted_records'))
            services.append(_save(output/f'lane_{lane}.json',proof))
            print(f'Original service lane{lane}: full raw/clock/forensic audit passed',flush=True)
        c.require(len(accepted)==12831 and len({r['source']['path'] for r in accepted})==12831,'Every original accepted ordinary move exactly once')
        records=_save(output/'accepted_records.json',dict(status='passed',records=accepted))
        result=dict(status='passed',source=c.artifact(__file__),original_plan=original,raw_audit=raw_item,
            preservation=preservation,service_proofs=services,accepted_records=records,accepted_decisions=12831,
            interrupted_requests=4,clean_old_service_exits_claimed=False,models_run=0,games_run=0,
            elapsed_seconds=time.monotonic()-start,scope='Independent original wire/clock/link/input/full forensic result equality, graph admission, startup kernel ownership and present exact absence. Old services did not close cleanly.')
        _save(output/'audit.json',result);return result
    except BaseException as exc:
        import traceback
        _save(output/'failure.json',dict(status='failed',error=traceback.format_exc(),models_run=0,games_run=0,originals_unchanged=True));raise


def verify_original_evidence(plan,boundary=lambda:None,*,full_services=False):
    """Reuse explicitly qualified saved audits, with exact preserved-file checks."""
    recovery=plan['recovery'];cache_key=c.digest(recovery)
    if cache_key in _ORIGINAL_CACHE:return _ORIGINAL_CACHE[cache_key]
    original=read_bound(recovery['original_plan'],boundary);c.require(recovery['original_plan']['sha256']==FREEZE,'Exact original scientific plan')
    claim=read_bound(recovery['original_claim'],boundary)
    c.require(claim['plan']==recovery['original_plan'] and claim['unix_origin']==1795218401.973923,'Original unextended wall-clock origin')
    _,rows=inventory_rows(recovery['preservation'],boundary,verify_bytes=True)
    complete=read_bound(recovery['completed_audit'],boundary);prefix=read_bound(recovery['prefix_audit'],boundary)
    raw=read_bound(recovery['raw_audit'],boundary);services=read_bound(recovery['service_audit'],boundary)
    c.require(complete['status']=='passed' and complete['games_verified']==229 and complete['decisions_verified']==12726 and
        complete['completed_game_indices']==list(range(229)) and complete['unfinished_game_indices']==[229,230,231,232],
        'All229 original completed games independently accepted before reuse')
    c.require(prefix['status']=='passed' and prefix['completed_prefix_decisions']==105 and prefix['unfinished_games']==4 and
        prefix['completed_games_crosschecked']==229 and prefix['completed_sources_count']==12726,'Exact four accepted interrupted prefixes')
    c.require(services['status']=='passed' and services['original_plan']==recovery['original_plan'] and
        services['raw_audit']==recovery['raw_audit'] and services['preservation']==recovery['preservation'] and
        services['accepted_decisions']==12831 and services['interrupted_requests']==4 and services['clean_old_service_exits_claimed'] is False,
        'Qualified full original interrupted-service evidence, no invented closure')
    records=read_bound(services['accepted_records'],boundary)['records'];record_map={x['source']['path']:x for x in records}
    c.require(len(records)==len(record_map)==12831,'Exact original accepted-source record inventory')
    for item in services['service_proofs']:
        proof=read_bound(item,boundary);c.require(proof['status']=='passed_interrupted_service_evidence' and not proof['old_clean_exit_claimed'],'Explicit preserved interruption')
        for identity in proof['exact_identities_absent']:boundary();c.require(not c.exact_alive(identity),'Old exact service identities remain absent')
    prefixes={};prefix_paths=[]
    for case,item in zip(raw['cases'],prefix['prefix_proofs'],strict=True):
        proof=read_bound(item,boundary);c.require(proof['journal']==case['journal'] and
            proof['pending_dispatch_sha256']==c.digest(case['durable_dispatch']) and
            proof['reconstructed_before_sha256']==c.digest(case['durable_dispatch']['data']['before']),
            'Reconstructed prefix state binds exact original outstanding dispatch')
        for source in proof['decision_sources']:bind_inventory(source,rows);prefix_paths.append(source['path'])
        prefixes[proof['game_index']]=dict(proof=proof,case=case,before=case['durable_dispatch']['data']['before'])
    c.require(len(prefix_paths)==len(set(prefix_paths))==105 and c.digest(sorted(prefix_paths))==prefix['prefix_sources_sha256'],
        'Exact original accepted prefix source set')
    complete_paths=sorted(set(record_map)-set(prefix_paths))
    c.require(len(complete_paths)==12726 and c.digest(complete_paths)==complete['decision_sources_sha256']==prefix['completed_sources_sha256'],
        'Original service requests partition exactly into229completed games and105prefix moves')
    original_games=[]
    for row in sorted(complete['game_bindings'],key=lambda x:x['game_index']):
        bind_inventory(row['game'],rows);ending=read_bound(row['game'],boundary)
        c.require(ending['spec']['game_index']==row['game_index'] and ending['complete'] is True,'Exact original completed game')
        original_games.append(dict(spec=ending['spec'],game=row['game']))
    result=dict(status='passed',original_games=original_games,prefixstates=prefixes,
        decision_sources=sorted(record_map),completed_decision_sources=complete_paths,prefix_decision_sources=sorted(prefix_paths),
        timings=[record_map[p]['receipt_elapsed_seconds'] for p in complete_paths],
        completed_timings=[record_map[p]['receipt_elapsed_seconds'] for p in complete_paths],
        prefix_timings=[record_map[p]['receipt_elapsed_seconds'] for p in sorted(prefix_paths)],
        failed_decisions=complete['recorded_failed_decisions'],service_audit=recovery['service_audit'],
        preservation=recovery['preservation'],completed_audit=recovery['completed_audit'],prefix_audit=recovery['prefix_audit'],
        full_old_service_exit_claimed=False)
    if full_services:
        for spec,case in zip(EXPECTED,raw['cases'],strict=True):_service_audit(spec[0],spec[3],original,case,rows,boundary)
    _ORIGINAL_CACHE[cache_key]=result;return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--audit-old-services',action='store_true');parser.add_argument('--output',required=True)
    args=parser.parse_args();c.require(args.audit_old_services,'Only explicit saved original service audit')
    result=audit_old_services(Path(args.output));print(c.canonical({k:v for k,v in result.items() if k not in ('service_proofs',)}))
