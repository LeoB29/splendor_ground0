"""Owned live service with unchanged search and complete lossless evidence."""
from contextlib import contextmanager
import gzip
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from . import common as c
from .adapters import pack_result,unpack_result

ROLES=('qualification','operational','main','replay')
MAX_REQUESTS=c.GAMES_PER_BLOCK*c.MAX_PLIES+4096


def serve():
    from tools.local_player_qualification_128.clock import _decode
    from tools.future_training_rules_20261021 import verify_runtime_sources
    from . import adapters
    folder=Path(os.environ['CYCLE2_LIVE_SERVICE_FOLDER']).resolve()
    expected=os.environ['CYCLE2_LIVE_FREEZE_SHA256'];role=os.environ['CYCLE2_LIVE_ROLE']
    plan_path=c.plan_path()
    c.require('CYCLE2_LIVE_PLAN_PATH' in os.environ and c.allowed_output(folder) and role in ROLES,'Explicit owned live service boundary')
    folder.mkdir(parents=True,exist_ok=False)
    context=None;error=None;sequence=0;forensic=None;raw_forensic=None
    forensic_sequence=0;previous=None;request_id=None;requests=0
    def emit(packet):
        sys.stdout.write(c.canonical(packet)+'\n');sys.stdout.flush()
    def record(event):
        nonlocal forensic_sequence,previous
        row=dict(sequence=forensic_sequence,previous_sha256=previous,
            event=dict(transport_request_id=request_id,event=event))
        encoded=(c.canonical(row)+'\n').encode('utf-8')
        c.require(len(encoded)<=adapters.MAX_RAW_BYTES and forensic_sequence<MAX_REQUESTS,'Finite ordinary forensic evidence')
        forensic.write(encoded);forensic.flush();raw_forensic.flush();os.fsync(raw_forensic.fileno())
        previous=c.digest(row);forensic_sequence+=1
    @contextmanager
    def decision_guard():
        nonlocal sequence
        sequence+=1;ordinal=sequence;started=context.get('request_started') or time.perf_counter();active_request=request_id;started_time=c.now()
        def expired():
            try:c.save(folder/'decision_timeout.json',dict(ordinal=ordinal,request_id=active_request,
                deadline_seconds=120.0,elapsed_seconds=time.perf_counter()-started,
                started_perf_counter=started,started_time=started_time,
                reason='live4096_decision_watchdog_120s',role=role,
                identity=c.identity(),freeze_sha256=expected,time=c.now()))
            finally:os._exit(124)
        remaining=started+120.-time.perf_counter()
        c.require(remaining>0.,'Original admitted decision clock already expired')
        timer=threading.Timer(remaining,expired);timer.daemon=True;timer.start()
        try:yield
        finally:timer.cancel()
    try:
        c.require(c.sha(plan_path)==expected,'Exact frozen live service')
        plan=c.read(plan_path);c.verify_worker_inputs(plan);validate_bindings(plan,role)
        sources=verify_runtime_sources()
        c.require(sources==plan['corrected_source_receipt'],'Corrected service source guard')
        c.save(folder/'runtime_sources.json',dict(sources=sources,identity=c.identity(),**c.IDENTITY))
        profiles={mid:{q:c.read(c.resolve(item)) for q,item in values.items()} for mid,values in plan['research_profiles'].items()}
        controls={mid:{q:c.read(c.resolve(item)) for q,item in values.items()} for mid,values in plan['control_profiles'].items()}
        context=adapters.initialize(folder,profiles,sources,save_json=c.save,model_manifests=plan['model_manifests'],
            control_profiles=controls,profile_artifacts=plan['research_profiles'],
            control_profile_artifacts=plan['control_profiles'],decision_guard=decision_guard)
        context['qualification_enabled']=role=='qualification'
        raw_forensic=(folder/'ordinary_forensics.jsonl.gz').open('xb')
        forensic=gzip.GzipFile(fileobj=raw_forensic,mode='wb',filename='',mtime=0,compresslevel=1)
        emit(dict(type='ready',metadata=dict(identity=c.identity(),role=role,freeze_sha256=expected,
            live_schema=adapters.LIVE_SCHEMA,result_encoding=adapters.PACK_SCHEMA,
            native_pids=context['native_pids'],graph_identity=context['graph_identity'])))
        while True:
            raw=sys.stdin.buffer.readline(1024**2+1)
            if not raw:break
            context['request_started']=time.perf_counter();requests+=1
            c.require(requests<=MAX_REQUESTS and len(raw)<=1024**2 and raw.endswith(b'\n'),'Finite bounded live request framing')
            envelope=_decode(raw)
            c.require(set(envelope) in ({'type','request_id','payload'},{'type','request_id','payload','admission'}) and envelope['type']=='request'
                and type(envelope['request_id']) is str,'Exact request envelope')
            payload=envelope['payload'];request_id=envelope['request_id']
            if 'admission' in envelope:
                from .clock import admitted_start
                context['request_started']=admitted_start(envelope['admission'],120.)/1e9
            operation=payload.get('operation') if type(payload) is dict else None
            c.require(operation not in ('entrypoint_checks','qualification_decision') or role=='qualification',
                'Qualification route only in declared service')
            if operation in (None,'qualification_decision'):context['evidence_callback']=record
            else:context.pop('evidence_callback',None)
            result=adapters.handle(context,payload)
            packed=pack_result(result)
            encoded=c.canonical(dict(type='response',request_id=request_id,result=packed))+'\n'
            c.require(len(encoded.encode('utf-8'))<=16*c.MiB,'Bounded full compressed response wire')
            if operation in (None,'qualification_decision'):
                c.require(time.perf_counter()<context['request_started']+119,
                    'VARIABILITY_INTERNAL_DEADLINE: complete compressed serialized response exceeded119seconds')
            sys.stdout.write(encoded);sys.stdout.flush()
    except BaseException:
        error=traceback.format_exc()
        c.save(folder/'failure.json',dict(error=error,request_id=request_id,time=c.now()))
        emit(dict(type='error',error=error[-4096:]))
    finally:
        try:
            if forensic is not None:forensic.close()
            if raw_forensic is not None:
                raw_forensic.flush();os.fsync(raw_forensic.fileno());raw_forensic.close()
                c.save(folder/'forensic_summary.json',dict(events=forensic_sequence,
                    terminal_sha256=previous,artifact=c.artifact(folder/'ordinary_forensics.jsonl.gz'),
                    lossless=True,schema='live4096_compressed_forensic_chain_v1'))
        except BaseException:error=(error or '')+traceback.format_exc()
        if context is not None:
            try:
                if error is None:clean_native_shutdown(context)
                adapters.close_context(context)
            except BaseException:error=(error or '')+traceback.format_exc()
        c.save(folder/'service_exit.json',dict(status='passed' if error is None else 'failed',
            error=error,identity=c.identity(),guarded_decisions=sequence,requests=requests,time=c.now()))
    return 0 if error is None else 1




def validate_bindings(plan,role):
    c.require(set(plan['model_manifests'])==set(plan['model_weights'])==set(c.MODEL_IDS),'All three explicit same-route models')
    for model_id,item in plan['model_manifests'].items():
        manifest=c.read_bound(item)
        c.require(manifest['model_id']==model_id and manifest['metadata']['weights_sha256']==plan['model_weights'][model_id]
            and manifest['source_commitment']==plan['commitment'],'Exact frozen dynamic model bindings')
        c.require(manifest['qualification_only'] is False or role=='qualification' and plan['qualification_only'] is True,
            'Disposable reference clones can never enter operational or scientific games')
    c.require(plan['model_weights']['cycle2_r0']=='b1cfd8a0b8aa839dd365524d93878b467145d00b4c87adaeae79d1362ff1a323',
        'Unchanged adopted cycle2_r0 is the live reference')


def clean_native_shutdown(context):
    rows=[]
    for model_id,local in context['models'].items():
        for role,adapter in local['adapters'].items():
            process=adapter.proc
            c.require(process.poll() is None,'Every declared native alive before clean EOF shutdown')
            process.stdin.close();code=process.wait(timeout=10)
            c.require(type(code) is int and code==0,'Actual native clean exit0; forceful termination is not a pause')
            rows.append(dict(model_id=model_id,role=role,pid=process.pid,actual_exit_code=code))
    c.require(len(rows)==9 and {(r['model_id'],r['role']) for r in rows}==
        {(m,r) for m in c.MODEL_IDS for r in ('reference','search','control')},'Exactly all nine native clean exits')
    c.save(context['folder']/'native_clean_exit.json',dict(status='passed',rows=rows,all_nine_actual_exit0=len(rows)==9))

if __name__=='__main__':raise SystemExit(serve())
