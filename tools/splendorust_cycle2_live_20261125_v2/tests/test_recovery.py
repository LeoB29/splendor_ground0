"""Logical-original regression, strict physical authority, and recovery bounds."""
from copy import deepcopy
from pathlib import Path
import gzip,hashlib
import pytest
from tools.splendorust_cycle2_live_20261125_v2 import common as c,shared_records as fixed,recovery,recovery_service,runtime_bridge,recovery_bridge
from tools.splendorust_cycle2_live_20261125 import shared_records as old


def descriptor(path,data=b'original'):
    return dict(path=path,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


@pytest.fixture
def workspace(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'ROOT',tmp_path);monkeypatch.setattr(c.root,'ROOT',tmp_path)
    monkeypatch.setattr(c,'PREP',tmp_path/'outputs/prep');monkeypatch.setattr(c,'OUT',tmp_path/'outputs/live')
    monkeypatch.setattr(c.root,'PREP',c.PREP);monkeypatch.setattr(c.root,'OUT',c.OUT)
    return tmp_path


def test_absent_logical_original_and_retained_archive(workspace):
    path=workspace/'outputs/prep/life/transport/stdout.log';path.parent.mkdir(parents=True)
    raw=b'original\r\n';item=descriptor(path.relative_to(workspace).as_posix(),raw)
    compressed=path.with_suffix('.log.gz');compressed.write_bytes(gzip.compress(raw,mtime=0))
    assert not path.exists()
    fixed._path(item,path)
    with pytest.raises(ValueError,match='Missing artifact'):c.resolve(item)
    c.verify([c.artifact(compressed)])


@pytest.mark.parametrize('name',['../stdout.log','outputs//life/stdout.log','outputs/./life/stdout.log',
    'outputs/life/../stdout.log','outputs\\life\\stdout.log','outputs/life/stdout.log.',
    'outputs/life/stdout.log:stream','outputs/life/CON','Outputs/life/stdout.log',
    'outputs/foreign/stdout.log','C:/outside/stdout.log'])
def test_logical_identity_rejects_alias_traversal_and_foreign_life(workspace,name):
    expected=workspace/'outputs/life/stdout.log';expected.parent.mkdir(parents=True)
    with pytest.raises(ValueError):fixed._path(descriptor(name),expected)


@pytest.mark.parametrize('mutate',[lambda d:d.update(bytes=True),lambda d:d.update(sha256='A'*64),
    lambda d:d.update(storage='logical'),lambda d:d.update(path=1)])
def test_logical_descriptor_remains_exact(workspace,mutate):
    d=descriptor('outputs/life/stdout.log');mutate(d)
    with pytest.raises(ValueError):fixed._path(d,workspace/'outputs/life/stdout.log')


def test_physical_read_still_requires_actual_hashed_bytes(workspace):
    folder=workspace/'outputs/life';folder.mkdir(parents=True);path=folder/'input.json';path.write_bytes(b'{"x":1}\n')
    item=c.artifact(path);fixed._path(item,path)
    path.write_bytes(b'{"x":2}\n')
    with pytest.raises(ValueError,match='Changed retained'):fixed._read_bound(item,lambda:None)


def test_actual_compactor_writer_and_all_reader_routes(workspace,monkeypatch):
    """The real writer archives logical originals before independently reading them."""
    from tools.splendorust_cycle2_live_20261125_v2 import adapters,compression
    monkeypatch.setattr(c,'exact_alive',lambda _:False)
    life=c.PREP/'life_0000';folder=life/'service';identity=dict(pid=987654,created=1234.)
    ready=dict(identity=identity,freeze_sha256='a'*64,role='qualification')
    initial=c.save(life/'transport/initialization.json',dict(result=ready));links=[];events=[]
    wire=[(c.canonical(dict(type='ready',metadata=ready))+'\r\n').encode()]
    for ordinal in (1,2):
        request_id=f'request-{ordinal:08d}'
        payload=dict(operation='graph_parity') if ordinal==1 else dict(model_id='larger_r0',player='search',observer=dict(marker=ordinal))
        result=dict(passed=True) if ordinal==1 else dict(model_id='larger_r0',weights_sha256='b'*64,
            action=dict(action_type='TAKE',amount=ordinal),diagnostics=dict(floats=[0.1,-0.0]),research=dict(events=['original',ordinal]))
        packed=adapters.pack_result(result);raw=dict(request_id=request_id,status='ok',result=packed,elapsed_seconds=.1)
        rawpath=life/'transport'/f'{request_id}.json';c.save(rawpath,raw);source,archive=compression.archive(rawpath)
        inp=c.save_gzip(life/'inputs'/f'{request_id}.json.gz',dict(payload=payload,request_id=request_id,identity=identity,freeze_sha256='a'*64))
        links.append(c.save(life/'links'/f'{request_id}.json',dict(source=source,input=inp,request_id=request_id,identity=identity,
            decoded_sha256=c.digest(dict(raw,result=result)),result_sha256=c.digest(result),archive=archive)))
        wire.append((c.canonical(dict(type='response',request_id=request_id,result=packed))+'\r\n').encode())
        if ordinal==2:
            events.append(dict(sequence=0,previous_sha256=None,event=dict(transport_request_id=request_id,event=dict(
                model_id='larger_r0',weights_sha256='b'*64,event='complete_result_before_worker_validation',arm='search',
                observer=payload['observer'],action=result['action'],diagnostics=result['diagnostics'],research=result['research']))))
    wire_raw=b''.join(wire);path=life/'transport/stdout.log';path.write_bytes(wire_raw);wire_item,archive=compression.archive(path)
    folder.mkdir();forensic_path=folder/'ordinary_forensics.jsonl.gz';raw_forensic=b''.join((c.canonical(e)+'\n').encode() for e in events)
    with forensic_path.open('xb') as physical:
        with gzip.GzipFile(fileobj=physical,mode='wb',filename='',mtime=0,compresslevel=1) as stream:
            stream.write(raw_forensic);stream.flush()
    forensic=c.artifact(forensic_path);saved_wire=c.resolve(wire_item).read_bytes();saved_forensic=forensic_path.read_bytes()
    summary=c.save(folder/'forensic_summary.json',dict(schema='live4096_compressed_forensic_chain_v1',
        events=1,terminal_sha256=c.digest(events[-1]),artifact=forensic,lossless=True))
    c.save(folder/'service_exit.json',dict(status='passed',error=None,identity=identity,requests=2,guarded_decisions=1))
    item=fixed.compact(folder,wire_item,archive,links,initial);manifest=fixed.verify(item)
    assert not path.exists() and not path.with_name(path.name+'.gz').exists() and not forensic_path.exists()
    with fixed.open_wire(item) as stream:assert stream.read()==wire_raw
    with fixed.open_forensics(item) as stream:assert stream.read()==raw_forensic
    with fixed.open_forensics(item,compressed=True) as stream:assert stream.read()==saved_forensic
    assert manifest['proof']['wire_gzip']==dict(bytes=len(saved_wire),sha256=hashlib.sha256(saved_wire).hexdigest())
    c.verify([summary,initial,*links])


def test_saved_failure_reproduced_without_reading_model_or_payload():
    root=c.PREP/'actual_qualification03/work/phases/actual_endpoints/worker/live/services/life_0000'
    value=c.read(root/'actual_exit.json');item=value['wire_archive']['original']
    assert not (root/'transport/stdout.log').exists()
    assert c.resolve(value['wire']).is_file()
    with pytest.raises(ValueError,match='Missing artifact'):old._path(item,root/'transport/stdout.log')
    fixed._path(item,root/'transport/stdout.log')
    recovery_service.validate_compaction_failure(value,root)


@pytest.mark.parametrize('change',[{'exit_code':1},{'failed_clock':{}},{'error':'different error'},
    {'status':'passed'},{'shared_records':{}},{'role':'main'},{'requests':[]}])
def test_recovery_cannot_admit_another_failure(change):
    root=c.PREP/'actual_qualification03/work/phases/actual_endpoints/worker/live/services/life_0000'
    value=c.read(root/'actual_exit.json');value.update(change)
    with pytest.raises(ValueError):recovery_service.validate_compaction_failure(value,root)


def test_original_six_hour_clock_not_reset(monkeypatch):
    phase=dict(operation='live_qualification',seconds=21600,unix_start=10.,monotonic_start=20.)
    now={'wall':11.,'mono':21.};calls=[]
    monkeypatch.setattr(recovery.time,'time',lambda:now['wall']);monkeypatch.setattr(recovery.time,'monotonic',lambda:now['mono'])
    check=recovery.bounded_origin_boundary(phase,lambda:calls.append(1));check()
    now['wall']=21610.
    with pytest.raises(ValueError,match='original qualification clock'):check()
    assert len(calls)==2


@pytest.mark.parametrize('field',['cpus','placement','topology','training','live','limits'])
def test_reuse_cannot_change_placement_or_scientific_fields(field):
    old_plan=c.read(c.PREP/'prepared_clone03/effective/implementation_plan.json');new_plan=deepcopy(old_plan)
    new_plan[field]=['changed'] if field=='cpus' else {'changed':True}
    with pytest.raises(ValueError):recovery.assert_runtime_equivalence(old_plan,new_plan)


def test_exact_source_bridges():
    assert runtime_bridge.verify()['status']=='passed'
    assert recovery_bridge.verify()['status']=='passed'


@pytest.fixture
def recovered(monkeypatch):
    from tools.splendorust_cycle2_live_20261125_v2 import recovery_origin,execution
    item=descriptor('result');owned=descriptor('owned');request_item=descriptor('request');impl=descriptor('implementation')
    original={key:descriptor(key) for key in recovery.ORIGIN_KEYS};original_plan=descriptor('original_plan')
    release={'immutable':'release'};phase=dict(unix_start=10.,monotonic_start=20.,seconds=21600)
    receipt=dict(request=request_item,unix_start=30.,unix_end=40.,monotonic_start=40.,monotonic_end=50.)
    request=dict(component='live',mode='qualification_recovery',model=False,inputs=dict(original,plan_item=impl),release=release)
    reconstructed=descriptor('reconstructed');codec=dict(both_original_gzip_byte_streams_exact=True)
    value=dict(schema=recovery.SCHEMA,status='passed_recovered_saved_qualification',qualification_only=True,
        original_attempt_status='failed_preserved',original_inputs=original,original_plan=original_plan,
        corrected_implementation=impl,original_release=release,requests=31,complete_decisions=183,graph_fixtures=33,
        model_calls=0,new_games=0,retries=0,checked_input_items=[*original.values(),reconstructed],evidence_path_sets=[],evidence_absences=[],source_bridge={},
        qualification=dict(status='passed',complete_decisions=183,graph_fixtures=33,qualification_requests=30,no_models_executed_by_saved_verifier=True),
        service_proof=[dict(actual_exit=original['original_service_exit'],status='passed_saved_service_recovery',requests=31,partial_unaccepted_wire_tail=None)],
        codec_reconstruction=codec,reconstructed_manifest=reconstructed)
    reconstruction=dict(schema='cycle2_saved_codec_reconstruction_v1',old_tree_unchanged=True,
        physical_manifest_not_published_in_original_life=True,original_service_exit=original['original_service_exit'],manifest=dict(proof=codec))
    docs={d['path']:v for d,v in [(item,value),(owned,receipt),(request_item,request),
        (original['original_phase_clock'],phase),(reconstructed,reconstruction)]}
    monkeypatch.setattr(c,'read_bound',lambda d:deepcopy(docs[d['path']]))
    monkeypatch.setattr(execution,'validate_exit',lambda _:dict(payload=dict(result=item)))
    monkeypatch.setattr(recovery_origin,'validate_origin',lambda *_:dict(original_plan_item=original_plan,
        original_release=release,checked_input_items=list(original.values())))
    monkeypatch.setattr(recovery,'validate_evidence_closure',lambda *_:None)
    return dict(item=item,actual_exit=owned,original=original,receipt=receipt,request=request,value=value)


def test_historical_recovery_reuse_after_current_clock_expired(recovered,monkeypatch):
    monkeypatch.setattr(recovery.time,'time',lambda:10**15)
    monkeypatch.setattr(recovery.time,'monotonic',lambda:10**15)
    r=recovered
    assert recovery.validate_result(r['item'],r['original'],actual_exit=r['actual_exit'])['requests']==31


@pytest.mark.parametrize('field,value',[('unix_end',21610.),('monotonic_end',21620.),('unix_start',9.)])
def test_actual_recovery_must_finish_inside_original_clock(recovered,field,value):
    r=recovered;r['receipt'][field]=value
    with pytest.raises(ValueError,match='original six-hour'):
        recovery.validate_result(r['item'],r['original'],actual_exit=r['actual_exit'])


def test_recovered_inner_success_cannot_replace_actual_failure(recovered,monkeypatch):
    from tools.splendorust_cycle2_live_20261125_v2 import execution
    def failed(_):raise ValueError('actual failed exit')
    monkeypatch.setattr(execution,'validate_exit',failed);r=recovered
    with pytest.raises(ValueError,match='actual failed exit'):recovery.validate_result(r['item'],actual_exit=r['actual_exit'])


def test_recovery_rejects_model_dispatch(recovered):
    r=recovered;r['request']['model']=True
    with pytest.raises(ValueError,match='saved-only'):recovery.validate_result(r['item'],actual_exit=r['actual_exit'])


@pytest.mark.parametrize('change',['extra','missing','failure','deadline','changed'])
def test_recovered_closure_rejects_added_missing_failed_or_changed_evidence(workspace,change):
    from tools.splendorust_cycle2_live_20261125_v2 import closure
    root=c.PREP/'life_0000';item=c.save(root/'actual_exit.json',{'preserved':'failure'})
    original=c.save(root/'service/original.json',{'kept':True});impl=c.save(c.PREP/'implementation.json',dict(worker_inputs=[]))
    inv=closure.Inventory();inv.folder(root)
    value=dict(original_inputs=dict(original_service_exit=item),corrected_implementation=impl,
        checked_input_items=inv.value()['artifacts'],evidence_path_sets=inv.value()['path_sets'],
        evidence_absences=sorted((root/name).relative_to(c.ROOT).as_posix() for name in
            ('shared_records.json','transport/stdout.log','service/failure.json','service/decision_timeout.json')))
    origin=dict(original_plan=dict(worker_inputs=[]))
    recovery.validate_evidence_closure(value,origin)
    if change=='extra':c.save(root/'extra.json',{})
    elif change=='missing':c.resolve(original).unlink()
    elif change=='failure':c.save(root/'service/failure.json',{})
    elif change=='deadline':c.save(root/'service/decision_timeout.json',{})
    else:c.resolve(original).write_bytes(b'{"changed":true}\n')
    with pytest.raises(ValueError):recovery.validate_evidence_closure(value,origin)
