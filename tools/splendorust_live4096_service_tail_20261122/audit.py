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
from tools.splendorust_live4096_resume2_20261122 import common as c

PREP=c.PREP
OLD=c.ORIGINAL_OUT
FREEZE='3f92822b88dae527fd08ff10626a4b0d276509c1c0136819774d12fee2863d66'
EXPECTED=((0,947,13,1953),(1,944,30,2050),(2,945,26,2072),(3,946,23,2025))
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
    c.require(len(rows)==result['files'] and len(rows)>0 and sum(x['bytes'] for x in rows.values())==result['physical_bytes'],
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
        verify_inventory(rows,boundary)
    return result,rows


def bind_inventory(item,rows):
    row=rows.get(item['path'])
    c.require(row is not None and row['bytes']==item['bytes'] and row['sha256']==item['sha256'],
        'Artifact belongs to exact preserved original inventory: '+item['path'])


def validate_forensic_boundary(forensic,expected_accepted,lane):
    """Retain exactly the authenticated, unaccepted paused-decision tail."""
    c.require(type(lane) is int and lane in range(4),'Exact saved interrupted service lane')
    expected_tail=['complete_result_before_worker_validation'] if lane==0 else []
    c.require(forensic['status']=='passed' and forensic['lossless'] is True and
        forensic['accepted_events']==expected_accepted and
        forensic['events']==expected_accepted+len(expected_tail) and
        forensic['failed_tail_events']==expected_tail and
        forensic['failed_request_preserved'] is True and
        forensic['failed_tail_is_not_an_accepted_decision'] is True and
        forensic['gzip_complete'] is False and forensic['partial_row_bytes']==0 and
        forensic['summary_present'] is False,
        'Exact accepted prefix and fully authenticated unaccepted paused tail; no timely clock is inferred')


def _service_audit(lane,pending,plan,raw_case,rows,boundary):
    from tools.splendorust_live4096_resume_20261121.live import common as oc,ownership,qualification,compression
    from tools.splendorust_live4096_resume_20261121.live.adapters import unpack_result,LIVE_SCHEMA,PACK_SCHEMA
    folder=OLD/f'blocks/b02/lane_{lane}/worker/live/services/life_0000'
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
    validate_forensic_boundary(forensic,pending-2,lane)
    return dict(status='passed_interrupted_service_evidence',lane=lane,identity=identity,exact_identities_absent=identities,
        initialization=initialization,runtime=runtime_item,startup=startup_item,wire=wire_item,clock_events=clock_item,
        links=links,accepted_decisions=len(accepted),accepted_records=accepted,pending_input=pending_input,
        forensic=forensic,old_clean_exit_claimed=False,old_end_ownership_snapshot_available=False,
        no_models_run=True)


def qualified_supplement(boundary):
    baseline=c.artifact(c.ROOT/'tools/splendorust_live4096_resume2_20261122/recovery_evidence.py')
    c.require(baseline['sha256']=='9aac7c051b6baaae86c9bbefa2ee988cff8d9e173fb9fe5874c7648c32e8a5fc','Original failed auditor remains unchanged')
    failure=c.artifact(PREP/'original_services01/failure.json')
    diagnostic=c.artifact(PREP/'original_services01/tail_diagnostic.json')
    tests=c.artifact(PREP/'service_tail_qualification/result02.json')
    review=c.artifact(PREP/'reviews/service_tail_independent01.json')
    t=read_bound(tests,boundary);r=read_bound(review,boundary)
    source=c.artifact(__file__)
    c.require(t['status']=='passed' and t['exit_code']==0 and t['tests']>=10 and t['source']==source,'Actual source-bound saved-failure and negative tests')
    c.require(r['status']=='approved' and r['source']==source and r['tests']==tests,'Independent additive auditor review passed')
    c.require(read_bound(failure,boundary)['status']=='failed','Original failed saved-only audit retained')
    d=read_bound(diagnostic,boundary)
    c.require(d['status']=='diagnostic_only' and len(d['rows'])==4,'Read-only diagnostic remains separately labelled')
    return dict(baseline=baseline,failed_attempt=failure,diagnostic=diagnostic,tests=tests,independent_review=review,
        correction='Authenticate the one saved lane0 pending forensic result without accepting it or inventing its clock. All original accepted-response, wire, clock, input, hash, ownership, and full forensic checks are unchanged.',
        runtime_or_scientific_change=False)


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
        supplement=qualified_supplement(boundary)
        original=c.artifact(OLD/'freeze.json');c.require(original['sha256']==FREEZE,'Exact original freeze')
        plan=c.read(OLD/'freeze.json');c.require(verify_runtime_sources()==plan['corrected_source_receipt'],'Corrected runtime source guard')
        preservation=c.artifact(PREP/'preservation/result.json');_,rows=inventory_rows(preservation,boundary)
        raw_item=c.artifact(PREP/'admission01/boundary_audit.json');raw=read_bound(raw_item,boundary)
        c.require(raw['status']=='original_clock_continuation_blocked' and raw['freeze']==original,'Passed raw original interruption audit')
        services=[];accepted=[]
        for spec,case in zip(EXPECTED,raw['cases'],strict=True):
            lane,index,ply,pending=spec;c.require((case['lane'],case['game_index'],case['ply'],case['request_id'])==
                (lane,index,ply,f'request-{pending:08d}'),'Exact four original interrupted boundaries')
            proof=_service_audit(lane,pending,plan,case,rows,boundary);accepted.extend(proof.pop('accepted_records'))
            services.append(_save(output/f'lane_{lane}.json',proof))
            print(f'Original service lane{lane}: full raw/clock/forensic audit passed',flush=True)
        c.require(len(accepted)==8092 and len({r['source']['path'] for r in accepted})==8092,'Every original accepted ordinary move exactly once')
        records=_save(output/'accepted_records.json',dict(status='passed',records=accepted))
        result=dict(status='passed',source=c.artifact(__file__),qualified_supplement=supplement,
            qualification=supplement['tests'],independent_review=supplement['independent_review'],
            preserved_failed_attempt=supplement['failed_attempt'],
            unaccepted_pending_forensic_tail=dict(lane=0,game_index=947,ply=13,request_id='request-00001953',
                event='complete_result_before_worker_validation',input=raw['cases'][0]['input'],
                before_sha256=raw['cases'][0]['before_sha256'],dispatch_sha256=raw['cases'][0]['dispatch_sha256'],
                full_service_proof=services[0],accepted_clock_present=False,wire_response_present=False,
                accepted_decision=False,action_or_result_salvaged=False),
            unaccepted_pending_forensic_events=1,
            pending_forensic_result_is_not_timed_or_accepted=True,original_plan=original,raw_audit=raw_item,
            preservation=preservation,service_proofs=services,accepted_records=records,accepted_decisions=8092,
            interrupted_requests=4,clean_old_service_exits_claimed=False,models_run=0,games_run=0,
            elapsed_seconds=time.monotonic()-start,scope='Independent original wire/clock/link/input/full forensic result equality, graph admission, startup kernel ownership and present exact absence. Old services did not close cleanly.')
        _save(output/'audit.json',result);return result
    except BaseException as exc:
        import traceback
        _save(output/'failure.json',dict(status='failed',error=traceback.format_exc(),models_run=0,games_run=0,originals_unchanged=True));raise



def verify_inventory(rows,boundary=lambda:None):
    for item in rows.values():
        boundary();path=c.ROOT/item['path'];c.require(path.is_file() and not path.is_symlink(),'Every preserved file remains physical')
        c.require(path.stat().st_size==item['bytes'] and c.sha(path)==item['sha256'],'Preserved predecessor bytes unchanged: '+item['path'])
    actual={p.relative_to(c.ROOT).as_posix() for p in OLD.rglob('*') if p.is_file()}
    c.require(actual==set(rows),'Exact preserved predecessor path inventory')
    return dict(status='passed',files=len(rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default=str(PREP/'original_services02'))
    args=parser.parse_args();result=audit_old_services(args.output)
    print(c.canonical(dict(status=result['status'],accepted_decisions=result['accepted_decisions'],elapsed_seconds=result['elapsed_seconds'])))
