"""Three exact state-only networks on the same accepted 512/three-world search.

Original native, graph math, seed mapping and compound-turn helpers are reused
read-only. Derived manifests bind each model and its native parity binary. The
original reference follows the same import and dispatch path as both candidates.
"""
from copy import deepcopy
import base64
import gzip
import hashlib
import json
from pathlib import Path
import time
import zlib

from tools import future_training_rules_20261021 as guard
from tools.external_strength_screen_20261018 import rules
from tools.external_strength_screen_20261018.common import ROOT, digest
from tools.splendorust_search_scale_20261024.worker import decode_observer, _forensic_recorder
from tools.splendorust_teacher_variability_20261113 import adapters as inherited

INTERNAL_SECONDS=inherited.INTERNAL_SECONDS
COMPLETE_SECONDS=inherited.COMPLETE_SECONDS
SCHEMA=inherited.SCHEMA
NATIVE_SHA256=inherited.NATIVE_SHA256
CHECKPOINT_SHA256=inherited.CHECKPOINT_SHA256
profile_key=inherited.profile_key
profile_id=inherited.profile_id
wrapper_id=inherited.wrapper_id
seed_pair=inherited.seed_pair
require=inherited.require
MAX_RAW_BYTES=16*1024**2
MAX_COMPRESSED_BYTES=16*1024**2
PACK_SCHEMA='live4096_lossless_gzip_json_v1'
LIVE_SCHEMA='live4096_three_network_live_v1'
INTERNAL_DEADLINE_MARKER='VARIABILITY_INTERNAL_DEADLINE'


def _canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def _unique(pairs):
    result={}
    for key,value in pairs:
        require(key not in result,'Duplicate packed JSON key');result[key]=value
    return result


def pack_result(value):
    raw=_canonical(value).encode('utf-8')
    require(0<len(raw)<=MAX_RAW_BYTES,'Bounded full result before compression')
    compressed=gzip.compress(raw,compresslevel=1,mtime=0)
    require(0<len(compressed)<=MAX_COMPRESSED_BYTES,'Bounded packed result')
    return dict(schema=PACK_SCHEMA,raw_bytes=len(raw),raw_sha256=hashlib.sha256(raw).hexdigest(),
        compressed_bytes=len(compressed),compressed_sha256=hashlib.sha256(compressed).hexdigest(),
        data_b64=base64.b64encode(compressed).decode('ascii'))


def unpack_result(value):
    require(type(value) is dict and set(value)=={'schema','raw_bytes','raw_sha256','compressed_bytes',
        'compressed_sha256','data_b64'} and value['schema']==PACK_SCHEMA,'Exact packed result envelope')
    for key,maximum in (('raw_bytes',MAX_RAW_BYTES),('compressed_bytes',MAX_COMPRESSED_BYTES)):
        require(type(value[key]) is int and 0<value[key]<=maximum,'Strict bounded packed size')
    require(type(value['data_b64']) is str and len(value['data_b64'])<=4*((MAX_COMPRESSED_BYTES+2)//3),
        'Bounded base64 encoding')
    compressed=base64.b64decode(value['data_b64'],validate=True)
    require(len(compressed)==value['compressed_bytes'] and hashlib.sha256(compressed).hexdigest()==value['compressed_sha256'],
        'Packed bytes/hash')
    decoder=zlib.decompressobj(16+zlib.MAX_WBITS)
    raw=decoder.decompress(compressed,MAX_RAW_BYTES+1)
    require(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail and
        len(raw)==value['raw_bytes'] and len(raw)<=MAX_RAW_BYTES and hashlib.sha256(raw).hexdigest()==value['raw_sha256'],
        'Complete single gzip member with exact expanded bytes/hash')
    result=json.loads(raw.decode('utf-8'),object_pairs_hook=_unique,
        parse_constant=lambda v: (_ for _ in ()).throw(ValueError('Nonfinite packed JSON')))
    require(_canonical(result).encode('utf-8')==raw,'Canonical complete lossless JSON')
    return result


from .. import common as c
from .. import checkpoint
from types import SimpleNamespace

class ModelOpponent(inherited.ResearchOpponent):
    """Native numerical qualification binds the same selected model as its host.

    The historical structural suite requests the fixed EF8A native binary. Its
    ordinary searches are already model-neutral, but that parity-only request
    needs an explicit per-instance derived-state binding for learned networks.
    No frozen module globals or ordinary decision payloads are changed.
    """
    parity_binding=None
    parity_evidence=None

    def exchange(self,request):
        if request.get('op')!='parity':return super().exchange(request)
        require(self.parity_binding is not None and callable(self.parity_evidence),
            'Native numerical parity only in explicitly bound qualification')
        expected=checkpoint.parent_export.MODEL_BIN
        require(Path(request['model_bin']).resolve()==expected.resolve(),'Exact inherited parity-only request')
        binding=self.parity_binding;actual=dict(request,model_bin=str(c.resolve(binding['checkpoint'])))
        response=super().exchange(actual)
        self.parity_evidence(dict(event='actual_model_native_parity_binding',model_id=binding['model_id'],
            weights_sha256=binding['metadata']['weights_sha256'],requested_model_bin=request['model_bin'],
            actual_model_bin=actual['model_bin'],state=binding['checkpoint'],response_sha256=digest(response)))
        return response

def prepare_profiles(model_manifests, *, folder=None, boundary=lambda:None):
    """Model-free profiles: unchanged numerical/search route, explicit state identity."""
    folder=Path(folder or c.PREP/'profiles');research,controls={},{}
    require(set(model_manifests)==set(c.MODEL_IDS),'All three same-route manifests')
    for model_id in c.MODEL_IDS:
        manifest,_=checkpoint.candidate_sources(model_manifests[model_id],boundary=boundary)
        research[model_id]={};controls[model_id]={}
        for control,quotas,output in ((False,(16,64,512),research),(True,(16,512),controls)):
            for quota in quotas:
                document=inherited.profile(quota,3,'legacy',control=control)
                document.update(model_id=model_id,weights_sha256=checkpoint.WEIGHTS[model_id],
                    checkpoint=manifest['checkpoint']['path'],checkpoint_sha256=manifest['checkpoint']['sha256'],
                    source_checkpoint=manifest['source_checkpoint'],
                    state_only_checkpoint=manifest['checkpoint'],derived_manifest=model_manifests[model_id],
                    purpose='live4096_matched512_or_excluded_correctness_qualification',
                    seed_family='legacy shared canonical observer seed A')
                document['artifacts'] += [model_manifests[model_id],manifest['checkpoint'],manifest['tensor_manifest']]
                key=profile_key(quota,3,'legacy')
                output[model_id][key]=c.save(folder/model_id/('control' if control else 'research')/(key+'.json'),document)
    return dict(research_profiles=research,control_profiles=controls)


def initialize(folder,profiles,runtime_sources,boundary=lambda:None,save_json=None,*,model_manifests,
        control_profiles,profile_artifacts,control_profile_artifacts,decision_guard=None,cpu=None):
    import torch
    from tools.splendorust_inference_opt_20261025 import graph
    require(save_json is not None and set(model_manifests)==set(c.MODEL_IDS),'Explicit writer and fixed models')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    context=dict(folder=Path(folder),models={},boundary=boundary,save_json=save_json,
        runtime_sources=runtime_sources,request_started=None,qualification_enabled=False,
        graph_parity_passed=False,graph_parity_attempted=False)
    try:
        for model_id in c.MODEL_IDS:
            boundary();model,manifest=checkpoint.load_candidate(model_manifests[model_id],boundary=boundary)
            location=Path(folder)/'models'/model_id/checkpoint.WEIGHTS[model_id];location.mkdir(parents=True,exist_ok=False)
            local=dict(folder=location,model_id=model_id,weights_sha256=checkpoint.WEIGHTS[model_id],
                source_manifest=manifest,model_manifest=model_manifests[model_id],adapters={},
                profiles=profiles[model_id],control_profiles=control_profiles[model_id],
                profile_artifacts=profile_artifacts[model_id],control_profile_artifacts=control_profile_artifacts[model_id],
                boundary=boundary,save_json=save_json,request_started=None,qualification_active=False)
            context['models'][model_id]=local
            holder=SimpleNamespace(model=model,reference={})
            for role,quota,control in (('reference',16,False),('search',512,False),('control',16,True)):
                document=(control_profiles if control else profiles)[model_id][profile_key(quota,3,'legacy')]
                require(document['model_id']==model_id and document['weights_sha256']==checkpoint.WEIGHTS[model_id],
                    'Model-specific profile binding')
                adapter=ModelOpponent(document,shared_from=holder);adapter.control=control
                adapter.decision_guard=decision_guard;adapter.admission_guard=boundary
                local['adapters'][role]=adapter
            def graph_save(path,value):
                if Path(path).name=='graph_identity.json':
                    value=dict(value,checkpoint_sha256=manifest['source_checkpoint']['sha256'],
                        state_only_sha256=manifest['checkpoint']['sha256'],model_id=model_id,
                        accepted_weights_sha256=checkpoint.WEIGHTS[model_id])
                return save_json(path,value)
            forward=graph.build_graph(model,location,graph_save)
            forward.identity=c.read(location/'graph_identity.json');local['frozen_forward']=forward
            for adapter in local['adapters'].values():adapter.forward=forward
        context['native_pids']={f'{mid}:{role}':adapter.proc.pid for mid,local in context['models'].items()
            for role,adapter in local['adapters'].items()}
        context['graph_identity']={mid:local['frozen_forward'].identity for mid,local in context['models'].items()}
        save_json(Path(folder)/'live_adapter_identity.json',dict(schema=LIVE_SCHEMA,model_ids=list(c.MODEL_IDS),
            model_manifests=model_manifests,native_pids=context['native_pids'],graph_identity=context['graph_identity'],
            ordinary_quota=512,pools=[3],mode='legacy',world_seed_label='A',encoding_seed_label='A',
            exact_same_importer_for_parent=True,late_native_heuristic_unchanged=True,forced_pass_unchanged=True,
            atomic_prereveal_helpers_unchanged=True,corrected_sources=runtime_sources,
            internal_seconds=119.,complete_seconds=120.))
        return context
    except BaseException:
        close_context(context);raise


def graph_parity(context,request):
    import torch
    from tools.splendorust_inference_opt_20261025 import graph
    from tools.external_strength_screen_20261018_02.splendorust_adapter import Opponent
    require(not context['graph_parity_attempted'],'No repeated parity request')
    context['graph_parity_attempted']=True
    require(set(request)=={'operation','fixtures'},'Exact fixed parity request')
    fixtures=request['fixtures'];graph.validate_parity_fixtures(fixtures);models={}
    for model_id,local in context['models'].items():
        reference=checkpoint.load_training_reference(model_id,boundary=context['boundary']);rows=[];evidence=[]
        for fixture in fixtures:
            context['boundary']();adapter=local['adapters']['search']
            eager=Opponent._infer(adapter,fixture['tokens'],fixture['batch'])
            candidate=local['frozen_forward'].infer(adapter,fixture['tokens'],fixture['batch'])
            with torch.inference_mode():
                tokens=torch.tensor(fixture['tokens'],dtype=torch.float32).reshape(fixture['batch'],31,48)
                direct=checkpoint.architecture.tensor_forward(reference,tokens).tolist()
            row=graph.compare_outputs(fixture,eager,candidate)
            direct_row=graph.compare_outputs(fixture,direct,candidate)
            rows.append(row);evidence.append(dict(fixture_id=fixture['fixture_id'],batch=fixture['batch'],
                eager_outputs=eager,candidate_outputs=candidate,direct_training_outputs=direct,
                comparison=row,direct_training_comparison=direct_row))
        passed=all(e['comparison']['float32_bits_equal'] and e['comparison']['exact_float_equal'] and
            e['direct_training_comparison']['float32_bits_equal'] and e['direct_training_comparison']['exact_float_equal'] for e in evidence)
        summary=dict(schema=graph.PARITY_SCHEMA,status='passed' if passed else 'failed',passed=passed,
            model_id=model_id,weights_sha256=local['weights_sha256'],fixtures_count=11,rows=rows,
            direct_training_exact=passed,graph_identity_sha256=digest(local['frozen_forward'].identity),
            fixture_payload_sha256=digest(fixtures))
        context['save_json'](local['folder']/'graph_parity.json',dict(schema=graph.PARITY_SCHEMA,
            fixtures=fixtures,evidence=evidence,summary=summary))
        models[model_id]=summary;del reference
    passed=all(m['passed'] for m in models.values())
    result=dict(status='passed' if passed else 'failed',passed=passed,models=models,fixtures_count=33,
        numerical_policy='exact outputs and float32 bits; no tolerance',direct_training_exact=passed)
    context['save_json'](context['folder']/'graph_parity.json',result)
    context['graph_parity_passed']=passed
    return result


def ordinary(context,request):
    require(type(request) is dict and request.get('model_id') in context['models'],'Required exact model id')
    local=context['models'][request['model_id']];local['request_started']=context['request_started']
    local['qualification_active']=context.get('qualification_active',False)
    local['evidence_callback']=context.get('evidence_callback',lambda row:None)
    return _ordinary(local,request)

def _ordinary(context, request):
    require(type(request) is dict and set(request) == {'player','observer','quota','pool','mode',
        'world_seed_label','encoding_seed_label','telemetry','model_id'}, 'ordinary request allowlist')
    require(request['model_id']==context['model_id'],'Exact selected model context')
    player, quota, pool, mode = (request[k] for k in ('player','quota','pool','mode'))
    require(type(player) is str and player in context['adapters'], 'player allowlist')
    key = profile_key(quota, pool, mode)
    require(context.get('qualification_active') or (player == 'search' and quota == 512),
            'live requests use search512; other requests require explicit qualification')
    require(player != 'reference' or quota == 16, 'reference fixed16')
    require(player != 'control' or (mode == 'legacy' and pool == 3), 'legacy control only')
    observer, world_label, encoding_label, telemetry = (request[k] for k in
        ('observer','world_seed_label','encoding_seed_label','telemetry'))
    world_seed, encoding_seed = seed_pair(observer, mode, world_label, encoding_label)
    require(type(telemetry) is bool, 'telemetry bool')
    state = decode_observer(observer)
    require(mode == 'legacy' and world_label == encoding_label == 'A', 'Frozen shared canonical seed and legacy mode')
    require(pool == 3 and quota in (16,64,512), 'Bounded live/qualification search settings')
    require(context.get('qualification_active') or telemetry is True, 'Live telemetry required')
    # Live play retains the original >=124 native heuristic and forced pass.
    legal = rules.CorrectedEnv().legal_actions(state)
    require(bool(legal), 'complete legal actions nonempty')
    adapter = context['adapters'][player]
    started = context.get('request_started')
    if started is None:
        started = time.perf_counter()
    deadline = started+INTERNAL_SECONDS
    adapter.request_deadline = deadline
    evidence = context.get('evidence_callback', lambda value:None)
    try:
        action, trace = adapter.choose(observer, diagnostic_capture=True, mode=mode, pool=pool,
            world_seed_label=world_label, encoding_seed_label=encoding_label, telemetry=telemetry, quota=quota)
        document = (context['control_profiles'] if player == 'control' else context['profiles'])[key]
        item = (context['control_profile_artifacts'] if player == 'control' else context['profile_artifacts'])[key]
        research = dict(schema=SCHEMA, quota=quota, mode=mode, pool=pool,
            world_seed_label=world_label, encoding_seed_label=encoding_label,
            world_seed=world_seed, encoding_seed=encoding_seed, telemetry_enabled=telemetry,
            internal_seconds=INTERNAL_SECONDS, native_binary_sha256=document['native_binary_sha256'],
            phases=deepcopy(adapter.last_research_phases))
        evidence(dict(model_id=context['model_id'],weights_sha256=context['weights_sha256'],event='complete_result_before_worker_validation', arm=player, observer=observer,
            action=rules.serialize_action(action), diagnostics=trace, research=research))
        require(action in legal, 'completed decision outside corrected legal support')
        result = dict(model_id=context['model_id'],weights_sha256=context['weights_sha256'],player=player, action=rules.serialize_action(action), diagnostics=trace,
            profile_id=document['profile_id'], profile_sha256=item['sha256'], wrapper_id=document['wrapper_id'],
            simulations_quota=quota, observer_sha256=digest(observer),
            legal_actions_sha256=digest([rules.serialize_action(a) for a in legal]), legal_count=len(legal),
            ruleset=guard.RULESET_ID, catalogue_sha256=guard.CATALOGUE_SHA256,
            turn_contract=guard.TURN_CONTRACT, research=research)
        json.dumps(result, separators=(',',':'), allow_nan=False)
        require(trace['profile_id'] == document['profile_id'], 'scientific profile identity')
        if time.perf_counter() >= deadline:
            raise TimeoutError('VARIABILITY_INTERNAL_DEADLINE: complete result exceeded119seconds')
        return result
    except BaseException as error:
        evidence(dict(model_id=context['model_id'],weights_sha256=context['weights_sha256'],event='worker_research_decision_failed', arm=player, observer=observer,
            error=repr(error), last_phase_callbacks=getattr(adapter,'callbacks',None),
            last_research_phases=deepcopy(getattr(adapter,'last_research_phases',[]))))
        raise
    finally:
        adapter.request_deadline = None


def handle(context,request):
    if type(request) is dict and request.get('operation')=='graph_parity':return graph_parity(context,request)
    require(context['graph_parity_passed'],'All three graph and independent source comparisons must pass')
    if type(request) is dict and request.get('operation')=='qualification_decision':
        require(set(request)=={'operation','request'} and context.get('qualification_enabled') is True and
            not context.get('qualification_active'),'Explicit excluded qualification route')
        context['qualification_active']=True
        try:return ordinary(context,request['request'])
        finally:context['qualification_active']=False
    if type(request) is dict and request.get('operation')=='entrypoint_checks':
        from tools.splendorust_teacher_variability_20261113.qualification import run_entrypoint_checks
        require(set(request)=={'operation','mode','pool','model_id'} and request['mode']=='legacy' and
            request['pool']==3 and request['model_id'] in context['models'],'One named corrected legacy entrypoint route')
        require(context.get('qualification_enabled') is True and not context.get('qualification_active'),
            'Entrypoint checks only in qualification service')
        model_id=request['model_id'];local=context['models'][model_id]
        outer_started=context['request_started'];context['request_started']=None;context['qualification_active']=True
        for adapter in local['adapters'].values():adapter.qualification_mode,adapter.qualification_pool='legacy',3
        record,stream=_forensic_recorder(local['folder']/'entrypoint_legacy_p3_forensics.jsonl')
        def bound_record(row):record({**row,'model_id':model_id,'weights_sha256':local['weights_sha256']})
        for adapter in local['adapters'].values():
            adapter.parity_binding=local['source_manifest'];adapter.parity_evidence=bound_record
        def structural_callback(payload):
            result=ordinary(context,dict(payload,model_id=model_id))
            # Only redundant model annotations are excluded from the historical
            # structural checker; full raw results were already retained above.
            return {k:v for k,v in result.items() if k not in ('model_id','weights_sha256')}
        context['save_json'](local['folder']/'entrypoint_model_binding.json',dict(model_id=model_id,
            weights_sha256=local['weights_sha256'],manifest=local['model_manifest'],
            excluded_checker_annotations=['model_id','weights_sha256'],science_unchanged=True))
        previous=context.get('evidence_callback');context['evidence_callback']=bound_record
        try:
            result=run_entrypoint_checks(local,structural_callback,
                mode='legacy',pool=3,boundary=context['boundary'],evidence_callback=bound_record)
            return dict(result,model_id=model_id,weights_sha256=local['weights_sha256'])
        except BaseException as error:
            bound_record(dict(event='entrypoint_failed',error=repr(error)));raise
        finally:
            stream.close();context['qualification_active']=False;context['request_started']=outer_started
            for adapter in local['adapters'].values():adapter.parity_binding=adapter.parity_evidence=None
            if previous is None:context.pop('evidence_callback',None)
            else:context['evidence_callback']=previous
    return ordinary(context,request)


def verify_graph_evidence(path,fixtures,*,model_id=None):
    """Saved-byte parity review, with no models or numerical runtime."""
    from tools.splendorust_inference_opt_20261025 import graph
    packet=c.read(path);graph.validate_parity_fixtures(fixtures)
    require(packet['fixtures']==fixtures and len(packet['evidence'])==11,'Exact frozen graph fixture inventory')
    rows=[]
    for fixture,event in zip(fixtures,packet['evidence'],strict=True):
        require(event['fixture_id']==fixture['fixture_id'] and event['batch']==fixture['batch'],'Fixture coupling')
        row=graph.compare_outputs(fixture,event['eager_outputs'],event['candidate_outputs'])
        direct=graph.compare_outputs(fixture,event['direct_training_outputs'],event['candidate_outputs'])
        require(row==event['comparison'] and direct==event['direct_training_comparison'] and
            row['exact_float_equal'] and row['float32_bits_equal'] and direct['exact_float_equal'] and direct['float32_bits_equal'],
            'Exact eager, graph and direct training outputs and bits')
        rows.append(row)
    summary=packet['summary'];mid=summary['model_id']
    require(mid in checkpoint.WEIGHTS and (model_id is None or mid==model_id) and
        summary['weights_sha256']==checkpoint.WEIGHTS[mid] and summary['fixtures_count']==11 and
        summary['passed'] is True and summary['status']=='passed' and summary['rows']==rows and
        summary['direct_training_exact'] is True and summary['fixture_payload_sha256']==digest(fixtures),
        'Exact accepted model-specific graph summary')
    return summary


def close_context(context):
    failures=[]
    for local in context.get('models',{}).values():
        for adapter in local.get('adapters',{}).values():
            try:adapter.close()
            except BaseException as error:failures.append(repr(error))
    require(not failures,'Native cleanup errors: '+repr(failures))


