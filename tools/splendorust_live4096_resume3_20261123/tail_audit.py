"""One-pass saved-only audit of the 23 November interrupted block.

Small journals are indexed first. Each saved response is decoded exactly once
for its game transition, original wire/clock, link and prevalidation forensic
checks. No model executes and no old byte is written. A single missing redundant
wire/clock copy is disclosed; its complete durable packet must pass every other
check. This module does not authorize that evidence exception or any fresh clock.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip, hashlib, json, os
from pathlib import Path
import sys, time, traceback

from tools.splendorust_live4096_resume2_20261122 import common as c
from tools.splendorust_live4096_resume2_20261122.live import (
    verifier as v, qualification as q, adapters, ownership, schedule, queue)
from tools.external_strength_screen_20261018 import audit as ledger, rules
from tools.future_training_rules_20261021 import decode_training_snapshot, verify_runtime_sources

ROOT=c.ROOT
OLD=c.OUT
PREP=ROOT/'outputs/splendorust_live4096_reboot_recovery_20261123_01'
FREEZE='5bca0e8a48c26ab6cd0389bcfe6e0b207a0260bc7b3c532c2a7c6e69830ac785'
CASES=((0,1542,46,4704),(1,1545,11,4799),(2,1544,20,4858),(3,1543,27,4757))
COUNTS=(83,87,87,85)
SCHEMA='live4096_reboot_tail_saved_audit_v1'
DEADLINE=1795909601.973923


def audit_destination(path):
    path=Path(path).resolve()
    c.require(path.is_relative_to(PREP.resolve()),'Audit writes only separate reboot preparation')
    return path


def save(path,value):
    path=audit_destination(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        stream.write(c.canonical(value)+'\n');stream.flush();os.fsync(stream.fileno())
    return c.artifact(path)


def request_id(ordinal):return f'request-{ordinal:08d}'


def verify_controller_binding(controller,plan):
    # Controller journals bind canonical JSON, whereas FREEZE authenticates the
    # physical file including its final newline. These are distinct digests.
    c.require(controller['plan_sha256']==c.digest(plan),'Original controller canonical plan digest')


def transport_gap(lane,request,wire_line,event_line,*,packet_accepted):
    """Only the exact already accepted final lane0 redundant pair may be absent."""
    if wire_line and event_line:return False
    c.require(lane==0 and request=='request-00004703' and wire_line==event_line==b'' and packet_accepted is True,
        'Only exact lane0/request4703 missing redundant wire+clock pair; never missing authoritative packet')
    return True


class Inventory:
    def __init__(self):self.rows={}
    def bind(self,item):
        old=self.rows.setdefault(item['path'],item)
        c.require(old==item,'A saved input changed during the audit')
        return item
    def artifact(self,path):return self.bind(c.artifact(path))
    def read(self,path):
        item=self.artifact(path);return c.read(c.resolve(item)),item
    def bound(self,item):
        c.require(self.artifact(c.resolve(item))==item,'Bound saved artifact changed')
        return c.read(c.resolve(item))
    def packet(self,item,archive):
        """Hash compressed source and decode its raw envelope only once."""
        path=c.resolve(item);compressed=path.read_bytes()
        actual=dict(path=path.relative_to(ROOT).as_posix(),bytes=len(compressed),sha256=hashlib.sha256(compressed).hexdigest())
        c.require(actual==item,'Exact compressed source');self.bind(actual)
        c.require(archive['compressed']==item and archive['lossless'] is True,'Exact lossless archive descriptor')
        raw=gzip.decompress(compressed)
        c.require(len(raw)==archive['original']['bytes'] and hashlib.sha256(raw).hexdigest()==archive['original']['sha256'],
            'Original complete clock packet survived compression byte for byte')
        c.require(c.resolve(archive['original'])==path.with_suffix(''),'Canonical uncompressed predecessor pathname')
        return c.decode_bytes(raw)


class HashedStream:
    """Hash a large original stream during its single semantic audit pass."""
    def __init__(self,path):
        self.path=Path(path);self.file=self.path.open('rb');self.digest=hashlib.sha256();self.count=0
        self.before=self.path.stat()
    def _consume(self,raw):self.digest.update(raw);self.count+=len(raw);return raw
    def read(self,n=-1):return self._consume(self.file.read(n))
    def readline(self,n=-1):return self._consume(self.file.readline(n))
    def close(self):self.file.close()
    def descriptor(self):
        after=self.path.stat()
        c.require(self.count==self.before.st_size==after.st_size and self.before.st_mtime_ns==after.st_mtime_ns,
            'Single complete unchanged original stream consumed')
        return dict(path=self.path.relative_to(ROOT).as_posix(),bytes=self.count,sha256=self.digest.hexdigest())


class ForensicChain:
    def __init__(self,path,boundary):
        self.stream=HashedStream(path);self.state={};self.previous=None;self.count=0
        self.lines=iter(q._forensic_lines(None,self.state,True,boundary,stream=self.stream))
    def next(self):
        line=next(self.lines,None)
        if line is None:return None
        row=c.decode_bytes(line)
        c.require(set(row)=={'sequence','previous_sha256','event'} and type(row['sequence']) is int and
            row['sequence']==self.count and row['previous_sha256']==self.previous,'Unbroken complete forensic hash chain')
        c.require(c.canonical(row).encode()+b'\n'==line,'Canonical forensic row bytes')
        packet=row['event'];c.require(set(packet)=={'transport_request_id','event'},'Exact forensic packet')
        self.previous=c.digest(row);self.count+=1
        return packet
    def finish(self):
        c.require(self.next() is None,'No ignored forensic event')
        item=self.stream.descriptor();self.stream.close()
        return dict(artifact=item,events=self.count,terminal_sha256=self.previous,**self.state)


def expected_forensic(payload,result):
    return dict(model_id=payload['model_id'],weights_sha256=result['weights_sha256'],
        event='complete_result_before_worker_validation',arm=payload['player'],observer=payload['observer'],
        action=result['action'],diagnostics=result['diagnostics'],research=result['research'])


def check_forensic_packet(packet,request,payload,result):
    c.require(packet is not None and packet==dict(transport_request_id=request,event=expected_forensic(payload,result)),
        'Exact full prevalidation observer/action/callback/world evidence equals accepted packet')


def index_lane(lane,plan,case,inventory,boundary):
    """Index only journals, preserving the full original source-to-ply bijection."""
    _,pending_game,pending_ply,pending=CASES[lane]
    worker=OLD/f'blocks/b03/lane_{lane}/worker';base=worker/'arena/games'
    controller,controller_item=inventory.read(worker/'arena/controller.json')
    verify_controller_binding(controller,plan)
    c.require(not c.exact_alive(controller['identity']),'Old exact lane worker absent')
    initials=inventory.bound(plan['initials']);specs={s['game_index']:s for s in schedule.stage_specs('main',3)}
    queue_item=inventory.artifact(OLD/'blocks/b03/queue/queue.json');queue_data=inventory.bound(queue_item)
    c.require(queue_data==dict(schema='live4096_block_queue_v1',stage='main',block=3,lanes=4,specs=list(specs.values())),
        'Original complete fixed block queue')
    contexts={};games=[];prefix=None
    folders=sorted(p for p in base.iterdir() if p.is_dir())
    c.require(len(folders)==COUNTS[lane]+1,'Only completed games plus exact interrupted folder')
    for folder in folders:
        boundary();index=int(folder.name[1:]);spec=specs[index]
        lease,lease_item=inventory.read(OLD/f'blocks/b03/queue/leases/g{index:04d}.json')
        claim_item=inventory.artifact(OLD/f'blocks/b03/queue/leases/g{index:04d}.claim')
        c.require(claim_item['bytes']==0 and lease['spec']==spec and lease['lane']==lane and
            lease['identity']==controller['identity'] and lease['queue']==queue_item,'Exact once-only lane queue claim')
        is_pending=index==pending_game
        c.require((folder/'result.json').exists()!=is_pending,'Exactly the admitted unfinished game')
        ending,ending_item=(None,None) if is_pending else inventory.read(folder/'result.json')
        if ending is not None:
            c.require(ending['spec']==spec and ending['complete'] is True and 'recovery_prefix' not in ending and 'retry_token' not in ending,
                'Exact ordinary completed block3 game')
        journal=inventory.artifact(folder/'events.jsonl.gz')
        c.require(ending is None or ending['journal']==journal,'Original ending journal binding')
        events=list(v.journal_rows(journal));plies=pending_ply if is_pending else ending['plies']
        c.require(type(plies) is int and 0<plies<=2000 and len(events)==3*plies+int(is_pending),'Exact full decision triplets and optional one pending dispatch')
        initial_info=initials['snapshots'][f"main:{spec['pair_index']}"]
        initial=inventory.bound(initial_info['artifact'])
        c.require(initial_info['seed_decimal']==spec['seed_decimal'] and c.digest(initial)==initial_info['snapshot_sha256'],
            'Exact original full initial snapshot and seed')
        rebuilt=rules.serialize_snapshot(rules.CorrectedEnv(seed=int(spec['seed_decimal'])).initial_state())
        c.require(rebuilt==initial,'Corrected seed reconstruction')
        if ending is not None:c.require(ending['initial']==initial_info['artifact'],'Completed ending original initial binding')
        current=initial;local=[];last_action=None
        for ply in range(plies+int(is_pending)):
            boundary();dispatch=events[3*ply];d=dispatch['data'];seat=current['state']['current_player']
            model=spec['candidate'] if seat==spec['candidate_seat'] else 'parent'
            c.require(not current['state']['terminal'] and dispatch['kind']=='dispatch' and d['spec']==spec and
                type(d['ply']) is int and d['ply']==ply and d['seat']==seat and d['model_id']==model and d['before']==current and
                d['pool']==3 and d['attempt']==1 and d['deadline_seconds']==120 and d['identity']==controller['identity'] and
                type(d['dispatched_monotonic_ns']) is int and d['dispatched_monotonic_ns']>0,
                'Every unchanged ordinary dispatch, prior state, model, owner and original clock')
            c.require('retry_token' not in d and 'original_dispatch_sha256' not in d,'No undisclosed retry')
            decode_training_snapshot(current);ledger.check_observer(current,d['observer'])
            if is_pending and ply==plies:
                c.require(journal==case['journal'] and c.digest(dispatch)==case['pending_dispatch_sha256'] and
                    c.digest(current)==case['before_sha256'] and c.digest(d['observer'])==case['observer_sha256'],
                    'Exact boundary receipt independently reconstructed')
                prefix=dict(lane=lane,game_index=index,spec=spec,accepted_decisions=plies,journal=journal,
                    initial=initial_info['artifact'],controller=controller_item,decision_sources=local,last_action=last_action,
                    pending_dispatch_sha256=c.digest(dispatch),pending_ply=plies,reconstructed_before_sha256=c.digest(current),
                    observer_sha256=c.digest(d['observer']),pending_dispatch_time=d['time'],original_clock_retained=True,no_model_retry=True,
                    lease=lease_item,before=current,pending_dispatch=dispatch)
                break
            response,transition=events[3*ply+1:3*ply+3];r=response['data'];t=transition['data']
            c.require(response['kind']=='response' and r['ply']==ply and r['dispatch_sha256']==c.digest(dispatch) and
                transition['kind']=='transition' and t['ply']==ply and t['source']==r['source'],
                'Exact response and transition custody')
            source=r['source'];path=source['path']
            c.require(path not in contexts and c.resolve(source).parent==worker/'live/services/life_0000/transport',
                'Each ordinary source has one original game/ply only')
            c.require(t['completed'] is True and t['failure'] is None and t['after'] is not None,
                'This admitted block contains accepted transitions only; unexpected forfeit requires separate review')
            contexts[path]=dict(game_index=index,ply=ply,dispatch=d,source=source,transition=t,
                result_sha256=None,receipt_elapsed_seconds=None,validated=False)
            local.append(source);current=t['after'];decode_training_snapshot(current)
            c.require(current['state']['terminal'] or (current!=d['before'] and not(t['action']['action_type']=='PASS' and last_action=='PASS')),
                'No unresolved deadlock or invented successor')
            last_action=t['action']['action_type']
        if not is_pending:
            c.require(current['state']['terminal'] and ending['final']==current and ending['reason']=='natural' and
                ending['winner']==current['state']['winner'] and ending['failure'] is None,'Exact natural ending from complete linked state sequence')
            winner=ending['winner'];c.require(winner is None or (type(winner) is int and winner in (0,1)),'Strict official winner')
            c.require(type(ending['candidate_points2']) is int and ending['candidate_points2']==(1 if winner is None else 2 if winner==spec['candidate_seat'] else 0),
                'Exact original outcome credit')
            games.append(dict(game_index=index,spec=spec,game=ending_item,journal=journal,plies=plies,
                decision_sources=[x['path'] for x in local],source_artifacts=local,failed_decisions=0,lease=lease_item))
    c.require(prefix is not None and len(games)==COUNTS[lane] and len(contexts)==pending-2,'Exact completed and prefix request inventory')
    return dict(contexts=contexts,games=games,prefix=prefix,controller=controller_item,worker=worker,queue=queue_item)


def startup_proof(lane,plan,folder,inventory,boundary):
    initialization,initial_item=inventory.read(folder/'transport/initialization.json');ready=initialization['result'];identity=ready['identity']
    runtime,runtime_item=inventory.read(folder/'service/live_adapter_identity.json')
    startup,startup_item=inventory.read(folder/'native_startup.json');affinity=[plan['placement']['model_cpus'][lane]]
    c.require(ready==dict(identity=identity,role='main',freeze_sha256=FREEZE,live_schema=adapters.LIVE_SCHEMA,
        result_encoding=adapters.PACK_SCHEMA,native_pids=runtime['native_pids'],graph_identity=runtime['graph_identity']),
        'Exact original service readiness, players, graphs and freeze')
    c.require(startup['identity']==identity and startup['runtime']==runtime_item and startup['model_affinity']==affinity,
        'Exact retained service startup')
    expected={}
    for name in runtime['native_pids']:
        model,role=name.split(':')
        profile=plan['control_profiles'][model]['legacy_p3_q16'] if role=='control' else plan['research_profiles'][model]['legacy_p3_q16' if role=='reference' else 'legacy_p3_q512']
        doc=inventory.bound(profile);expected[name]=inventory.artifact(ROOT/doc['native_binary'])
        c.require(expected[name]['sha256']==doc['native_binary_sha256'],'Original unchanged executable')
    ownership.validate_snapshot(identity,runtime['native_pids'],startup['rows'],expected,plan['console_executable'],affinity=affinity)
    identities=[identity,*[dict(pid=row['pid'],created=row['created']) for row in startup['rows']]]
    ownership.kernel.verify_observations(dict(status='passed',identity=identity,ownership_method=ownership.kernel.METHOD,
        observed_owned_identities=identities,job_membership_observations=startup['job_membership_observations']))
    proof_ids={(p['identity']['pid'],p['identity']['created']) for p in startup['job_membership_observations']}
    c.require(proof_ids>={(r['pid'],r['created']) for r in identities},'Retained kernel membership for every service/native identity')
    for ident in identities:boundary();c.require(not c.exact_alive(ident),'Every exact old service identity is absent')
    for name in ('actual_exit.json','shared_records.json','service/service_exit.json','service/forensic_summary.json'):
        c.require(not(folder/name).exists(),'No fabricated old clean closure, final forensic summary or compaction')
    sources,_=inventory.read(folder/'service/runtime_sources.json')
    c.require(sources['sources']==plan['corrected_source_receipt'],'Original corrected service source guard')
    fixtures=inventory.bound(plan['graph_parity_plan'])['fixtures'];q.verify_graph_evidence(folder/'service',fixtures)
    return dict(identity=identity,ready=ready,initialization=initial_item,runtime=runtime_item,startup=startup_item,
        exact_identities_absent=identities,fixtures=fixtures)


def audit_service(lane,plan,case,indexed,inventory,boundary,progress):
    pending=CASES[lane][3];folder=indexed['worker']/'live/services/life_0000'
    startup=startup_proof(lane,plan,folder,inventory,boundary)
    wire=HashedStream(folder/'transport/stdout.log');events=HashedStream(folder/'transport/events.jsonl')
    forensic=ForensicChain(folder/'service/ordinary_forensics.jsonl.gz',boundary)
    links=[];accepted=[];gaps=[];verified_sources=set();raw_wire_records=0
    line=wire.readline(16*c.MiB+1)
    c.require(line.endswith(b'\n') and len(line)<=16*c.MiB and c.decode_bytes(line)==dict(type='ready',metadata=startup['ready']),
        'Original raw complete readiness frame')
    try:
        for ordinal in range(1,pending):
            boundary();request=request_id(ordinal)
            link,link_item=inventory.read(folder/f'links/{request}.json');links.append(link_item)
            c.require(c.resolve(link['source'])==folder/f'transport/{request}.json.gz' and
                c.resolve(link['input'])==folder/f'inputs/{request}.json.gz','Canonical original source and input')
            raw=inventory.packet(link['source'],link['archive']);inp=inventory.bound(link['input'])
            timeout=300 if ordinal==1 else 120;q.check_clock(raw,limit=timeout)
            c.require(raw['status']=='ok' and raw['accepted'] is True and raw['received_before_deadline'] is True and
                raw['request_id']==inp['request_id']==link['request_id']==request,'Exact accepted original request and original clock')
            c.require(inp['identity']==link['identity']==startup['identity'] and inp['freeze_sha256']==FREEZE and
                link['timeout']==timeout,'Original exact owner, source freeze and unextended timeout')
            decoded=dict(raw);decoded['result']=adapters.unpack_result(raw['result']);result=decoded['result']
            c.require(c.digest(decoded)==link['decoded_sha256'] and c.digest(result)==link['result_sha256'],
                'Lossless complete decoded packet and link hashes')
            payload=inp['payload']
            if ordinal==1:c.require(payload==dict(operation='graph_parity',fixtures=startup['fixtures']),'Exactly first graph admission')
            else:
                c.require(payload.get('operation') is None,'Only ordinary main requests after admission')
                path=link['source']['path'];context=indexed['contexts'].get(path)
                c.require(context is not None and context['source']==link['source'] and path not in verified_sources,
                    'Every and only ordinary response plays one exact original decision')
                d=context['dispatch'];t=context['transition']
                c.require(payload==q.payload(d['observer'],3,model_id=d['model_id']),'Exact legal original model input')
                q.validate_live_result(result,d['observer'],3,plan,model_id=d['model_id'])
                action=result['action'];after=ledger.transition(d['before'],action);decode_training_snapshot(after)
                c.require(t['action']==action and t['after']==after,'Independent corrected ledger exactly reproduces saved successor')
                context.update(validated=True,result_sha256=c.digest(result),receipt_elapsed_seconds=raw['receipt_elapsed_seconds'])
                verified_sources.add(path)
                # Read the exact next forensic record once, alongside this decoded result.
                packet=forensic.next();check_forensic_packet(packet,request,payload,result)
                accepted.append(dict(source=link['source'],request_id=request,lane=lane,game_index=context['game_index'],ply=context['ply'],
                    receipt_elapsed_seconds=raw['receipt_elapsed_seconds'],result_sha256=link['result_sha256']))
            wire_line=wire.readline(16*c.MiB+1);event_line=events.readline(2*c.MiB+1)
            gap=transport_gap(lane,request,wire_line,event_line,packet_accepted=(ordinal>1 and context['validated']))
            if gap:
                gaps.append(dict(lane=lane,request_id=request,game_index=context['game_index'],ply=context['ply'],
                    source=link['source'],link=link_item,input=link['input'],source_original_sha256=link['archive']['original']['sha256'],
                    full_original_packet_clock_valid=True,original_receipt_elapsed_seconds=raw['receipt_elapsed_seconds'],
                    received_before_original_deadline=True,independent_ledger_valid=True,complete_result_valid=True,
                    exact_full_prevalidation_forensic_valid=True,missing=['transport/stdout.log final response line','transport/events.jsonl final clock line'],
                    replacement_bytes_created=False,scientific_response_recomputed=False,clean_exit_claimed=False,
                    evidence_exception_requires_explicit_review=True))
            else:
                c.require(wire_line.endswith(b'\n') and len(wire_line)<=16*c.MiB and
                    c.decode_bytes(wire_line)==dict(type='response',request_id=request,result=raw['result']),
                    'Complete original packed response equals full raw wire frame')
                c.require(event_line.endswith(b'\n') and len(event_line)<=2*c.MiB and
                    c.decode_bytes(event_line)=={k:v for k,v in raw.items() if k!='result'},'Raw trusted clock journal equals full original saved clock')
                raw_wire_records+=1
            if ordinal%128==0:progress(dict(phase='services',lane=lane,requests=ordinal,total=pending-1,time=c.now()))
        c.require(not wire.read(1) and not events.read(1),'No ignored extra wire/clock response or partial tail')
        wire_item=inventory.bind(wire.descriptor());event_item=inventory.bind(events.descriptor())
        c.require(verified_sources==set(indexed['contexts']) and all(row['validated'] for row in indexed['contexts'].values()),
            'Complete source-to-game bijection, no omitted or repeated result')
        input_item=inventory.artifact(folder/f'inputs/{request_id(pending)}.json.gz');failed=inventory.bound(input_item)
        c.require(input_item==case['input'] and failed['request_id']==request_id(pending) and
            failed['payload']==q.payload(case['pending_dispatch']['data']['observer'],3,model_id=case['model_id']),
            'Exact original unanswered input, never dispatched by this audit')
        for suffix in ('json','json.gz'):
            c.require(not(folder/f'transport/{request_id(pending)}.{suffix}').exists(),'No original pending response clock')
        c.require(not(folder/f'links/{request_id(pending)}.json').exists(),'No accepted pending link')
        tails=[]
        while (packet:=forensic.next()) is not None:
            event=packet['event'];kind=event.get('event');payload=failed['payload']
            c.require(packet['transport_request_id']==request_id(pending) and event.get('model_id')==payload['model_id'] and
                event.get('arm')==payload['player'] and event.get('observer')==payload['observer'] and
                event.get('weights_sha256')==q.checkpoint.WEIGHTS[payload['model_id']], 'Unaccepted forensic tail belongs only to exact pending input')
            c.require(kind in ('complete_result_before_worker_validation','worker_research_decision_failed') and
                kind not in tails and (not tails or kind=='worker_research_decision_failed'),'Known finite ordered unaccepted tail')
            tails.append(kind)
        forensic_proof=forensic.finish();inventory.bind(forensic_proof['artifact'])
        c.require(forensic_proof['gzip_complete'] is False and forensic_proof['partial_row_bytes']==0,
            'Exact interrupted forensic stream has complete rows and no clean footer')
        c.require(len(accepted)==pending-2 and len(gaps)==int(lane==0),'Exact accepted count and single disclosed redundant-copy gap')
        c.require({p.name for p in (folder/'links').iterdir()}=={request_id(n)+'.json' for n in range(1,pending)},'Exact completed link inventory')
        c.require({p.name for p in (folder/'inputs').iterdir()}=={request_id(n)+'.json.gz' for n in range(1,pending+1)},'Exactly one unanswered input')
        expected_transport={request_id(n)+'.json.gz' for n in range(1,pending)}|{'stdout.log','stderr.log','events.jsonl','initialization.json'}
        c.require({p.name for p in (folder/'transport').iterdir()}==expected_transport,'No hidden partial or extra transport packet')
        return dict(status='passed_with_disclosed_redundant_transport_gap' if gaps else 'passed_interrupted_service_evidence',
            lane=lane,identity=startup['identity'],exact_identities_absent=startup['exact_identities_absent'],
            initialization=startup['initialization'],runtime=startup['runtime'],startup=startup['startup'],wire=wire_item,clock_events=event_item,
            links=links,accepted_decisions=len(accepted),accepted_records=accepted,pending_input=input_item,
            forensic=dict(status='passed',accepted_events=len(accepted),failed_tail_events=tails,summary_present=False,
                failed_tail_is_not_an_accepted_decision=True,lossless=True,**forensic_proof),
            raw_response_records=raw_wire_records,redundant_transport_gaps=gaps,old_clean_exit_claimed=False,
            old_end_ownership_snapshot_available=False,no_models_run=True,forensic_stream_passes=1,
            original_pending_clock_accepted=False,pending_result_salvaged=False)
    finally:
        wire.close();events.close();forensic.stream.close()


def run_lane(lane,output):
    import psutil
    output=audit_destination(output);output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();proc=psutil.Process();allowed=proc.cpu_affinity()
    cpu=(8+2*lane) if (8+2*lane) in allowed else allowed[lane%len(allowed)]
    proc.cpu_affinity([cpu]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    source=c.artifact(__file__);inventory=Inventory()
    def boundary():
        c.require(time.monotonic()-start<7200 and time.time()<DEADLINE,'Bounded saved-only audit within original total deadline')
        c.require(proc.memory_info().rss<2*c.GiB,'Saved audit process under2GiB')
    def progress(value):
        temporary=output/'progress.tmp';destination=output/'progress.json'
        temporary.write_text(c.canonical(value)+'\n',encoding='utf-8');os.replace(temporary,destination)
    try:
        runtime=verify_runtime_sources();plan,freeze=inventory.read(OLD/'freeze.json')
        c.require(freeze['sha256']==FREEZE and runtime==plan['corrected_source_receipt'],'Exact frozen plan and corrected runtime sources')
        c.verify(plan['worker_inputs'],boundary)
        raw,raw_item=inventory.read(PREP/'boundary/boundary01.json');case=raw['cases'][lane]
        c.require(raw['freeze']==freeze and raw['completed_games']==1542 and raw['accepted_pending_prefix_plies']==104 and
            (case['lane'],case['game_index'],case['pending_ply'],case['pending_request_id'])==
            (*CASES[lane][:3],request_id(CASES[lane][3])),'Exact independently admitted four-case boundary')
        progress(dict(phase='journals',lane=lane,time=c.now()))
        indexed=index_lane(lane,plan,case,inventory,boundary)
        service=audit_service(lane,plan,case,indexed,inventory,boundary,progress)
        service_item=save(output/'service.json',service)
        prefix=indexed['prefix'];prefix_item=save(output/'prefix.json',prefix)
        game_items=[]
        for game in indexed['games']:
            game['timings']=[indexed['contexts'][path]['receipt_elapsed_seconds'] for path in game['decision_sources']]
            game_items.append(save(output/f"game_{game['game_index']:04d}.json",game))
        # Inventory only the newly interrupted lane subtree. Previously hashed
        # large streams and each packet use their descriptors, never a reread.
        for path in sorted((OLD/f'blocks/b03/lane_{lane}').rglob('*')):
            boundary()
            if path.is_file():
                relative=path.relative_to(ROOT).as_posix()
                if relative not in inventory.rows:inventory.artifact(path)
        items=[item for path,item in sorted(inventory.rows.items()) if c.resolve(item).is_relative_to(OLD/'blocks/b03')]
        inventory_path=output/'inventory.jsonl.gz'
        with gzip.open(inventory_path,'xb') as stream:
            for item in items:stream.write((c.canonical(item)+'\n').encode())
        c.require(c.artifact(__file__)==source,'Audit source unchanged throughout the run')
        result=dict(schema=SCHEMA,status='passed_with_disclosed_redundant_transport_gap' if lane==0 else 'passed',
            lane=lane,identity=c.identity(),source=source,freeze=freeze,raw_audit=raw_item,corrected_source_receipt=runtime,
            frozen_worker_inputs_verified=len(plan['worker_inputs']),frozen_worker_inputs_sha256=c.digest(plan['worker_inputs']),
            games_verified=len(game_items),decisions_verified=sum(x['plies'] for x in indexed['games']),
            completed_prefix_decisions=prefix['accepted_decisions'],unfinished_games=1,game_proofs=game_items,prefix_proofs=[prefix_item],
            service_proof=service_item,decision_sources_sha256=c.digest(sorted(indexed['contexts'])),
            completed_game_indices=[g['game_index'] for g in indexed['games']],recorded_failed_decisions=0,
            inventory=c.artifact(inventory_path),inventory_files=len(items),inventory_bytes=sum(x['bytes'] for x in items),
            duplicate_forensic_scans=0,decoded_saved_packets=CASES[lane][3]-1,models_run=0,new_games_run=0,
            original_evidence_untouched=True,no_clean_original_exit_claimed=True,elapsed_seconds=time.monotonic()-start,
            policy_exception_authorized_by_this_audit=False,redundant_transport_gaps=service['redundant_transport_gaps'])
        result_item=save(output/'result.json',result)
        print(c.canonical(dict(status=result['status'],lane=lane,result=result_item,games=result['games_verified'],
            completed_decisions=result['decisions_verified'],prefix_decisions=result['completed_prefix_decisions'],seconds=result['elapsed_seconds'])),flush=True)
        return result
    except BaseException:
        save(output/'failure.json',dict(status='failed',lane=lane,source=source,error=traceback.format_exc(),
            models_run=0,new_games_run=0,original_evidence_untouched=True,elapsed_seconds=time.monotonic()-start));raise


def combine(output,lanes):
    output=audit_destination(output);proofs=[];records=[];games=[];prefix=[];services=[];rows={};gaps=[]
    for lane,path in enumerate(lanes):
        item=c.artifact(Path(path)/'result.json');proof=c.read(c.resolve(item));c.require(proof['lane']==lane,'Ordered four lane proofs')
        c.require(proof['status']==('passed_with_disclosed_redundant_transport_gap' if lane==0 else 'passed') and
            proof['models_run']==proof['new_games_run']==0 and proof['original_evidence_untouched'] is True and
            not c.exact_alive(proof['identity']),'Passed saved lane audit and actual exact worker exit')
        c.verify([proof['source'],proof['service_proof'],proof['inventory'],*proof['game_proofs'],*proof['prefix_proofs']])
        service=c.read(c.resolve(proof['service_proof']));records.extend(service['accepted_records']);services.append(proof['service_proof'])
        games.extend(proof['game_proofs']);prefix.extend(proof['prefix_proofs']);gaps.extend(proof['redundant_transport_gaps']);proofs.append(item)
        with gzip.open(c.resolve(proof['inventory']),'rt',encoding='utf-8') as stream:
            for line in stream:
                row=c.decode_bytes(line.encode());old=rows.setdefault(row['path'],row);c.require(old==row,'Consistent shared tail inventory')
    indices=sorted(c.read(c.resolve(item))['game_index'] for item in games)
    sources=[x['source']['path'] for x in records]
    c.require(indices==list(range(1200,1542)) and len(records)==19110 and len(sources)==len(set(sources)) and
        sum(c.read(c.resolve(item))['accepted_decisions'] for item in prefix)==104 and len(gaps)==1,
        'Exactly342 new endings plus104 prefix decisions,19110 exclusive packets and one declared evidence gap')
    for path in sorted((OLD/'blocks/b03/queue').rglob('*')):
        if path.is_file():
            item=c.artifact(path);prior=rows.setdefault(item['path'],item);c.require(prior==item,'Queue inventory exact')
    inventory_path=output/'inventory.jsonl.gz';output.mkdir(parents=True,exist_ok=True)
    with gzip.open(inventory_path,'xb') as stream:
        for item in sorted(rows.values(),key=lambda x:x['path']):stream.write((c.canonical(item)+'\n').encode())
    accepted_item=save(output/'accepted_records.json',records)
    result=dict(schema=SCHEMA,status='passed_with_disclosed_redundant_transport_gap',freeze=c.artifact(OLD/'freeze.json'),
        lane_proofs=proofs,game_proofs=games,prefix_proofs=prefix,service_proofs=services,accepted_records=accepted_item,
        games_verified=342,decisions_verified=19006,completed_prefix_decisions=104,accepted_decisions=19110,
        completed_game_indices=indices,decision_sources_sha256=c.digest(sorted(sources)),recorded_failed_decisions=0,
        inventory=c.artifact(inventory_path),inventory_files=len(rows),inventory_bytes=sum(x['bytes'] for x in rows.values()),
        models_run=0,new_games_run=0,original_evidence_untouched=True,no_clean_original_exit_claimed=True,
        redundant_transport_gaps=gaps,policy_exception_authorized_by_this_audit=False,
        prior1200_verification_repeated=False,forensic_stream_passes=4)
    return save(output/'result.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--lane',type=int,choices=range(4));parser.add_argument('--output',required=True)
    parser.add_argument('--combine',nargs=4);args=parser.parse_args()
    if args.combine:print(c.canonical(combine(args.output,args.combine)),flush=True)
    else:c.require(args.lane is not None,'Explicit lane');run_lane(args.lane,args.output)
