"""Actual three-model entrypoint qualification and saved-only readback."""
from copy import deepcopy
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import json,zlib
from . import common as c,adapters
from . import checkpoint
from tools.splendorust_teacher_variability_20261113 import qualification as prior
check_clock=prior.check_clock

def payload(observer,pool=3,*,model_id,player='search',quota=512,telemetry=True):
    return dict(model_id=model_id,player=player,observer=observer,quota=quota,pool=pool,mode='legacy',
        world_seed_label='A',encoding_seed_label='A',telemetry=telemetry)

def strip_model(result,model_id,plan):
    c.require(result['model_id']==model_id and result['weights_sha256']==plan['model_weights'][model_id],'Exact three-network weight identity')
    return {k:v for k,v in result.items() if k not in ('model_id','weights_sha256')}

def _validate_request_result(result,request,plan):
    model_id=request['model_id'];core=strip_model(result,model_id,plan)
    key=adapters.profile_key(request['quota'],request['pool'],'legacy')
    item=plan['control_profiles' if request['player']=='control' else 'research_profiles'][model_id][key]
    document=c.read(c.resolve(item));c.require(document['model_id']==model_id and document['weights_sha256']==plan['model_weights'][model_id],'Frozen profile weight binding')
    return prior.validate_result(core,request['observer'],quota=request['quota'],pool=request['pool'],mode='legacy',
        world_seed_label='A',encoding_seed_label='A',profile_id=document['profile_id'],profile_sha256=item['sha256'],
        wrapper_id=document['wrapper_id'],native_binary_sha256=document['native_binary_sha256'],
        telemetry_required=request['telemetry'],player=request['player'])

def validate_live_result(result,observer,pool,plan,*,model_id):
    c.require(type(pool) is int and pool==3,'Only frozen three-world live players')
    return _validate_request_result(result,payload(observer,pool,model_id=model_id),plan)

def build_plan():
    from tools.splendorust_sixworld512_20261114_v2.qualification import build_plan as accepted_plan
    original=accepted_plan()
    return dict(original,schema='cycle2_actual_model_qualification_v1',
        model_ids=list(c.MODEL_IDS),entrypoint_routes=[dict(model_id=m,mode='legacy',pool=3) for m in c.MODEL_IDS],
        complete_decisions=183,corrected_entrypoint_decisions=156,ordinary_live_decisions=15,
        qualification_decisions=12,graph_cases=33,qualification_requests=30)

def _read_bound_call(row):
    c.require(set(row)=={'payload','source'},'Saved qualification request binding')
    c.verify([row['source']]);raw=c.read(c.resolve(row['source']));clock=deepcopy(raw)
    if raw['result'] is not None:clock['result']=adapters.unpack_result(raw['result'])
    return clock

def requests(q):
    for model_id in c.MODEL_IDS:
        yield dict(operation='entrypoint_checks',mode='legacy',pool=3,model_id=model_id),6000
    for model_id in c.MODEL_IDS:
        for root in q['saved_parity_roots']:
            yield payload(root['observer'],model_id=model_id),120
            yield dict(operation='qualification_decision',request=payload(root['observer'],model_id=model_id,player='control')),120
            yield dict(operation='qualification_decision',request=payload(root['observer'],model_id=model_id,telemetry=False)),120
        for edge in q['edge_cases']:yield payload(edge['observer'],model_id=model_id),120

def verify_graph_evidence(service_folder,fixtures,plan):
    from tools.splendorust_inference_opt_20261025 import graph
    folder=Path(service_folder);summary=c.read(folder/'graph_parity.json');runtime=c.read(folder/'live_adapter_identity.json');models={}
    graph.validate_parity_fixtures(fixtures)
    for model_id in c.MODEL_IDS:
        packet=c.read(folder/'models'/model_id/plan['model_weights'][model_id]/'graph_parity.json')
        c.require(packet['fixtures']==fixtures and len(packet['evidence'])==11,'Eleven exact fixtures per model')
        rows=[]
        for fixture,event in zip(fixtures,packet['evidence'],strict=True):
            c.require(event['fixture_id']==fixture['fixture_id'] and event['batch']==fixture['batch'],'Exact fixture and batch')
            row=graph.compare_outputs(fixture,event['eager_outputs'],event['candidate_outputs'])
            direct=graph.compare_outputs(fixture,event['direct_training_outputs'],event['candidate_outputs'])
            c.require(row==event['comparison'] and direct==event['direct_training_comparison'] and
                row['float32_bits_equal'] and row['exact_float_equal'] and direct['float32_bits_equal'] and direct['exact_float_equal'],
                'Exact eager/frozen/training-side outputs and float32 bytes')
            rows.append(row)
        part=packet['summary'];identity=c.read(folder/'models'/model_id/plan['model_weights'][model_id]/'graph_identity.json')
        c.require(identity['model_id']==model_id and identity['accepted_weights_sha256']==plan['model_weights'][model_id] and
            identity['weights_before_sha256']==identity['weights_after_sha256']==plan['model_weights'][model_id] and
            identity['dtype']=='torch.float32' and identity['device']=='cpu' and identity['parameter_count']==4780883 and
            identity['threads']==identity['interop_threads']==1 and identity['backend']==graph.BACKEND and identity['options']==graph.GRAPH_OPTIONS,
            'Exact unchanged three-model graph weights, precision, backend and execution options')
        c.require(identity==runtime['graph_identity'][model_id] and identity['graph_ir_sha256']==
            c.sha(folder/'models'/model_id/plan['model_weights'][model_id]/'graph_ir.txt'),'Graph admission binds actual ready graph and retained IR')
        c.require(part['model_id']==model_id and part['weights_sha256']==plan['model_weights'][model_id] and part['rows']==rows and
            part['passed'] is True and part['direct_training_exact'] is True and part['fixture_payload_sha256']==c.digest(fixtures) and
            part['graph_identity_sha256']==c.digest(identity),'Full saved model-specific parity summary')
        models[model_id]=part
    c.require(summary['models']==models and summary['passed'] is True and summary['fixtures_count']==33 and summary['direct_training_exact'] is True,'All three graph admissions complete')
    return dict(status='passed',models=list(c.MODEL_IDS),fixtures=33,exact_outputs_and_float32_bits=True,direct_training_exact=True)

def verify_live_qualification(rows,plan,*,service_folder,boundary=lambda:None):
    q=c.read(c.resolve(plan['qualification_plan']));expected=list(requests(q));c.require(len(rows)==len(expected)==30,'All three suites and27 decisions')
    decoded=[];forensic=[]
    for saved,(request,limit) in zip(rows,expected,strict=True):
        boundary();c.require(saved['payload']==request,'Prospective exact qualification request order')
        clock=_read_bound_call(saved);prior.check_clock(clock,limit=limit)
        c.require(clock['status']=='ok' and clock['accepted'] and clock['received_before_deadline'],'Complete timely qualification response')
        decoded.append(clock)
        if request.get('operation')!='entrypoint_checks':forensic.append(dict(request_id=clock['request_id'],payload=request,result=clock['result']))
    entries=[]
    for model_id,clock in zip(c.MODEL_IDS,decoded[:3],strict=True):
        model_folder=Path(service_folder)/'models'/model_id/plan['model_weights'][model_id]
        binding=c.read(model_folder/'entrypoint_model_binding.json')
        c.require(binding['model_id']==model_id and binding['weights_sha256']==plan['model_weights'][model_id] and
            binding['manifest']==plan['model_manifests'][model_id] and binding['science_unchanged'] is True and
            binding['excluded_checker_annotations']==['model_id','weights_sha256'],'Entrypoint actual model binding')
        frozen=dict(plan,research_profiles=plan['research_profiles'][model_id],control_profiles=plan['control_profiles'][model_id])
        entries.append(prior.verify_entrypoint(model_folder,clock,q,frozen,boundary,mode='legacy',pool=3))
        verify_native_parity_binding(model_folder,clock['result'],model_id,plan,boundary)
    cursor=3;fixed=[];edges=[]
    for model_id in c.MODEL_IDS:
        for root in q['saved_parity_roots']:
            current=decoded[cursor]['result'];control=decoded[cursor+1]['result'];off=decoded[cursor+2]['result'];cursor+=3
            for value,request in ((current,payload(root['observer'],model_id=model_id)),
                (control,payload(root['observer'],model_id=model_id,player='control')),
                (off,payload(root['observer'],model_id=model_id,telemetry=False))):_validate_request_result(value,request,plan)
            left,right=prior.scientific_core(strip_model(control,model_id,plan)),prior.scientific_core(strip_model(current,model_id,plan));left.pop('player');right.pop('player')
            c.require(left==right,'Original native and research native exact science')
            c.require([{k:p[k] for k in ('telemetry','callback_bits')} for p in control['research']['phases']]==
                [{k:p[k] for k in ('telemetry','callback_bits')} for p in current['research']['phases']],'Exact original native root visits and callback bytes')
            c.require(prior.scientific_core(strip_model(off,model_id,plan))==prior.scientific_core(strip_model(current,model_id,plan)),'Telemetry does not alter science')
            for key in ('callback_bits','sampling'):c.require([p[key] for p in off['research']['phases']]==[p[key] for p in current['research']['phases']],'Telemetry invariance')
            if model_id=='larger_r0':
                expected_item=plan['reference_goldens'][root['root_id']];c.verify([expected_item]);old=c.read(c.resolve(expected_item))['result']
                if old.get('schema')==adapters.PACK_SCHEMA:old=adapters.unpack_result(old)
                old=strip_model(old,model_id,plan)
                a=strip_model(current,model_id,plan);a.pop('profile_sha256');old=deepcopy(old);old.pop('profile_sha256')
                c.require(a==old,'Adopted r0 exact historical saved decision; only explicit derived profile annotation differs')
            fixed.append(dict(model_id=model_id,root_id=root['root_id'],original_native_exact=True,telemetry_invariant=True,archived_parent_exact=model_id=='larger_r0'))
        for edge in q['edge_cases']:
            result=decoded[cursor]['result'];cursor+=1;checked=validate_live_result(result,edge['observer'],3,plan,model_id=model_id)
            if edge['case_id']=='forced_pass':c.require(result['diagnostics']['forced_pass'] and checked['simulations']==0,'Actual forced-pass route')
            if edge['case_id']=='turn124':c.require(checked['simulations']==checked['neural_callbacks']==0,'Actual late heuristic')
            if edge['case_id']=='turn123':c.require(checked['simulations']==512 and checked['neural_callbacks']==1,'Actual last searched root')
            edges.append(dict(model_id=model_id,case_id=edge['case_id'],checked=checked))
    c.require(cursor==30,'Complete qualification readback')
    return dict(status='passed',complete_decisions=183,entrypoint=entries,fixed_parity=fixed,live_edge_cases=edges,
        graph_fixtures=33,qualification_requests=30,no_models_executed_by_saved_verifier=True,expected_forensic_requests=forensic)

def verify_native_parity_binding(folder,result,model_id,plan,boundary=lambda:None):
    """Learned host/native parity must never compare a learned host with EF8A bytes."""
    c.require(result['model_id']==model_id and result['weights_sha256']==plan['model_weights'][model_id],'Named entrypoint suite response')
    manifest=c.read(c.resolve(plan['model_manifests'][model_id]));state=manifest['checkpoint'];c.verify([state])
    events=[]
    with (Path(folder)/'entrypoint_legacy_p3_forensics.jsonl').open('r',encoding='utf-8') as stream:
        for raw in stream:
            boundary();event=json.loads(raw,object_pairs_hook=c._unique)['event']
            c.require(event['model_id']==model_id and event['weights_sha256']==plan['model_weights'][model_id],'Every structural fixture belongs to the same model')
            if event.get('event')=='actual_model_native_parity_binding':events.append(event)
    suite=result['normalized_suite'];expected=[c.digest(row['response']) for arm in ('reference','search') for row in suite['fresh_numeric_parity'][arm]['rows']]
    c.require(len(events)==len(expected)==46 and Counter(e['response_sha256'] for e in events)==Counter(expected),'All46 saved native/host responses bind selected model bytes')
    for event in events:
        c.require(Path(event['requested_model_bin']).resolve()==checkpoint.parent_export.MODEL_BIN.resolve() and
            Path(event['actual_model_bin']).resolve()==c.resolve(state) and event['state']==state,'Only explicit native parity pathname changes, to exact committed model state')
    return dict(status='passed',model_id=model_id,native_responses=46,exact_state=state)

def run_live_qualification(call_fn,plan,*,service_folder,boundary=lambda:None):
    q=c.read(c.resolve(plan['qualification_plan']));rows=[]
    for request,limit in requests(q):
        boundary();value=call_fn(request,limit);rows.append(dict(payload=deepcopy(request),source=value['source']))
        raw=_read_bound_call(rows[-1]);c.require(c.canonical(raw)==c.canonical(value['clock']),'Complete decoded packet binds raw source')
        prior.check_clock(raw,limit=limit);c.require(raw['status']=='ok' and raw['accepted'] and raw['received_before_deadline'],'Qualification failure preserved, no retry')
    proof=verify_live_qualification(rows,plan,service_folder=service_folder,boundary=boundary)
    return dict(status='passed',requests=rows,verification=proof)

def _forensic_lines(path,state,allow_truncated,boundary,*,stream=None):
    """Bounded single-member reader; a killed owner's unaccepted tail is explicit."""
    decoder=zlib.decompressobj(16+zlib.MAX_WBITS);buffer=b''
    with (Path(path).open('rb') if stream is None else nullcontext(stream)) as stream:
        while True:
            chunk=stream.read(65536)
            if not chunk:break
            pending=chunk
            while pending:
                boundary();buffer+=decoder.decompress(pending,adapters.MAX_RAW_BYTES+1-len(buffer))
                pending=decoder.unconsumed_tail
                c.require(not decoder.unused_data,'Single forensic gzip member; no appended bytes')
                while b'\n' in buffer:
                    line,buffer=buffer.split(b'\n',1)
                    c.require(len(line)+1<=adapters.MAX_RAW_BYTES,'Finite forensic row')
                    yield line+b'\n'
                c.require(len(buffer)<=adapters.MAX_RAW_BYTES,'Finite partial forensic row')
    state.update(gzip_complete=decoder.eof,partial_row_bytes=len(buffer))
    c.require(allow_truncated or (decoder.eof and not buffer),'Complete forensic gzip and row framing')


def verify_service_forensics(service_folder,expected,*,boundary=lambda:None,failed_request=None,shared_manifest=None,shared_context=None,model_weights):
    """Stream successful results; preserve and separately label a failed tail."""
    folder=Path(service_folder);summary_path=folder/'forensic_summary.json'
    summary=c.read(summary_path) if summary_path.exists() else None
    shared=None
    if shared_manifest is None:
        c.require(shared_context is None,'A verified shared context requires its exact manifest')
        item=c.artifact(folder/'ordinary_forensics.jsonl.gz');logical=item
    else:
        from . import shared_records
        c.require(failed_request is None,'Failed service retains original forensic bytes; no shared compaction')
        if shared_context is None:shared_context=shared_records.verified_context(shared_manifest,boundary=boundary)
        shared=shared_records.inspect_context(shared_context,shared_manifest,boundary=boundary)
        c.require(c.resolve(shared['forensic_summary'])==summary_path,'Shared forensic summary remains canonical original physical evidence')
        c.verify([shared['forensic_summary']],boundary)
        logical=shared_records.logical_descriptor(shared['logical_forensic']);item=None
        c.require(Path(logical['path'])==Path(c.artifact(summary_path)['path']).parent/'ordinary_forensics.jsonl.gz',
            'Logical forensic identity retains exact original service pathname')
    if summary is not None:
        c.require(summary['artifact']==logical and summary['lossless'] is True,'Exact lossless original forensic identity')
    else:c.require(failed_request is not None,'Clean service requires final forensic summary')
    if failed_request is not None:
        c.require(set(failed_request)=={'request_id','payload'} and type(failed_request['request_id']) is str,
            'Bound final failed request')
    iterator=iter(r for r in expected if r['payload'].get('operation') in (None,'qualification_decision'))
    previous=None;count=0;accepted=0;tail=[];state={}
    def lines():
        if shared_manifest is None:
            yield from _forensic_lines(folder/'ordinary_forensics.jsonl.gz',state,failed_request is not None,boundary)
        else:
            with shared_records.open_forensics(shared_manifest,boundary=boundary,compressed=True,context=shared_context) as stream:
                yield from _forensic_lines(None,state,False,boundary,stream=stream)
    for line in lines():
        boundary();row=json.loads(line,object_pairs_hook=c._unique,
            parse_constant=lambda v:(_ for _ in ()).throw(ValueError('Nonfinite forensic JSON')))
        c.require(set(row)=={'sequence','previous_sha256','event'} and type(row['sequence']) is int
            and row['sequence']==count and row['previous_sha256']==previous,'Independent forensic sequence/hash chain')
        c.require(c.canonical(row).encode('utf-8')+b'\n'==line,'Canonical full forensic row')
        packet=row['event'];c.require(set(packet)=={'transport_request_id','event'},'Exact forensic packet')
        event=packet['event'];wanted=next(iterator,None)
        if wanted is not None:
            request=wanted['payload'].get('request',wanted['payload']);result=wanted['result']
            c.require(packet['transport_request_id']==wanted['request_id'] and event==dict(
                model_id=request['model_id'],weights_sha256=result['weights_sha256'],event='complete_result_before_worker_validation',arm=request['player'],observer=request['observer'],
                action=result['action'],diagnostics=result['diagnostics'],research=result['research']),
                'Full prevalidation observer/action/callback/world evidence binds returned result')
            accepted+=1
        else:
            c.require(failed_request is not None and len(tail)<2,'No unsolicited forensic row')
            request=failed_request['payload'].get('request',failed_request['payload'])
            kind=event.get('event')
            c.require(packet['transport_request_id']==failed_request['request_id'] and event.get('arm')==request['player']
                and event.get('observer')==request['observer'] and event.get('model_id')==request['model_id'] and event.get('weights_sha256')==model_weights[request['model_id']],'Failed tail belongs only to final failed request')
            c.require(kind in ('complete_result_before_worker_validation','worker_research_decision_failed')
                and kind not in tail and (not tail or kind=='worker_research_decision_failed'),'Known ordered failed forensic tail')
            tail.append(kind)
        previous=c.digest(row);count+=1
    c.require(next(iterator,None) is None,'Every accepted result has complete forensic evidence')
    if summary is not None:
        c.require(state['gzip_complete'] and not state['partial_row_bytes'] and count==summary['events']
            and previous==summary['terminal_sha256'],'Complete terminal forensic chain')
    return dict(status='passed',events=count,accepted_events=accepted,terminal_sha256=previous,artifact=item,
        shared_records=shared_manifest,logical_artifact=None if shared is None else shared['logical_forensic'],
        lossless=True,gzip_complete=state['gzip_complete'],partial_row_bytes=state['partial_row_bytes'],
        failed_tail_events=tail,failed_request_preserved=failed_request is not None,
        failed_tail_is_not_an_accepted_decision=True,summary_present=summary is not None)
