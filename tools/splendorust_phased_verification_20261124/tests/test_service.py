from copy import deepcopy
import gzip
import inspect
from pathlib import Path
import uuid

import pytest

from tools.splendorust_phased_verification_20261124 import service as s
from tools.splendorust_live4096_resume3_20261123.tests import test_shared_records as fixture_module


@pytest.fixture
def fixture(monkeypatch, request):
    case = fixture_module.SharedRecordsTests()
    outer = None
    if request.node.name == 'test_service_closure_lists_physical_inputs_and_explicit_absences':
        outer = s._spool_directory()
        real_temp = fixture_module.tempfile.TemporaryDirectory
        with monkeypatch.context() as setup:
            setup.setattr(fixture_module.tempfile, 'TemporaryDirectory', lambda:real_temp(dir=outer))
            case.setUp()
    else: case.setUp()
    base = case.root/'derived_spools'; base.mkdir()
    monkeypatch.setattr(s, 'SPOOL_BASE', base)
    def directory():
        path = base/uuid.uuid4().hex; path.mkdir(); return path
    monkeypatch.setattr(s, '_spool_directory', directory)
    try: yield case
    finally:
        case.tearDown()
        if outer is not None: outer.rmdir()


def expected(case):
    rows = []
    for item in case.links:
        link = s.c.read(s.c.resolve(item)); raw = s.c.read(s.c.resolve(link['source']))
        inp = s.c.read(s.c.resolve(link['input']))
        rows.append(dict(request_id=raw['request_id'], payload=inp['payload'],
                         result=s.qualification.adapters.unpack_result(raw['result'])))
    return rows


def test_one_generation_has_exact_all_original_streams(fixture, monkeypatch):
    item = fixture.compact(); calls = []; original = s.shared_records._records
    def records(*a, **k): calls.append(1); yield from original(*a, **k)
    monkeypatch.setattr(s.shared_records, '_records', records)
    spool = s._Spool(item, lambda:None).build()
    assert len(calls) == 1
    for kind, compressed, wanted in [('wire',False,fixture.wire_raw), ('wire',True,fixture.wire_gzip),
        ('forensic',False,fixture.forensic_raw), ('forensic',True,fixture.forensic_gzip)]:
        with spool.reader(kind,compressed=compressed) as stream:
            assert stream.read() == wanted
    assert len(calls) == 1
    spool.finish(); folder=spool.folder; spool.close()
    assert not folder.exists()


def test_forensic_proof_is_exact_original_value(fixture):
    events = expected(fixture); item = fixture.compact()
    baseline = s.qualification.verify_service_forensics(fixture.folder, events, shared_manifest=item)
    spool = s._Spool(item,lambda:None).build()
    candidate = s._verify_service_forensics(fixture.folder, events, shared_manifest=item, shared_context=spool)
    assert candidate == baseline
    spool.finish(); spool.close()


@pytest.mark.parametrize('kind,compressed',[('wire',False),('wire',True),('forensic',False),('forensic',True)])
def test_prefix_reader_still_drains_to_original_eof(fixture, kind, compressed):
    spool = s._Spool(fixture.compact(),lambda:None).build()
    with spool.reader(kind,compressed=compressed) as stream: assert stream.read(1)
    spool.finish(); spool.close()


@pytest.mark.parametrize('kind,compressed',[('wire',False),('wire',True),('forensic',False),('forensic',True)])
def test_derived_stream_corruption_is_never_trusted(fixture, kind, compressed):
    spool = s._Spool(fixture.compact(),lambda:None).build()
    path=spool.folder/(kind+'.gz');raw=bytearray(path.read_bytes());raw[4]^=1;path.write_bytes(raw)
    with pytest.raises((ValueError, OSError, EOFError)):
        with spool.reader(kind,compressed=compressed) as stream: stream.read()
    spool.close('derived bytes corrupted')
    assert path.exists() and (spool.folder/'failure.json').exists()


def test_original_changed_after_build_rejected_before_completion(fixture):
    spool=s._Spool(fixture.compact(),lambda:None).build()
    link=s.c.read(s.c.resolve(fixture.links[-1])); path=s.c.resolve(link['input'])
    path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError): spool.finish()
    spool.close('original changed')
    assert (spool.folder/'wire.gz').exists() and (spool.folder/'forensic.gz').exists()


def test_manifest_changed_during_scope_rejected(fixture):
    item=fixture.compact(); spool=s._Spool(item,lambda:None).build()
    path=s.c.resolve(item);path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError,match='Changed retained'): spool.inspect()
    spool.close('manifest changed')


@pytest.mark.parametrize('mutator',[
    lambda m:m['proof']['wire_gzip'].update(sha256='0'*64),
    lambda m:m['proof']['forensic_uncompressed'].update(sha256='0'*64),
    lambda m:m['codec_parameters'].update(zlib_runtime_version='bad'),
    lambda m:m.update(forensic_terminal_sha256='0'*64),
])
def test_rebound_bad_manifest_rejected_by_both_verifiers(fixture,mutator):
    item=fixture.rewrite(fixture.compact(),mutator)
    with pytest.raises(ValueError): s.shared_records.verify(item)
    spool=s._Spool(item,lambda:None)
    with pytest.raises(ValueError): spool.build()
    spool.close('expected malformed manifest')


def test_wrong_forensic_event_rejected_by_both_verifiers(fixture):
    events=expected(fixture);events[-1]['result']['action']['amount']=-1
    item=fixture.compact();spool=s._Spool(item,lambda:None).build()
    with pytest.raises(ValueError,match='prevalidation'):
        s.qualification.verify_service_forensics(fixture.folder,events,shared_manifest=item)
    with pytest.raises(ValueError,match='prevalidation'):
        s._verify_service_forensics(fixture.folder,events,shared_manifest=item,shared_context=spool)
    spool.close('expected bad forensic event')


def test_hard_spool_bound_preserves_partial_files_and_failure(fixture,monkeypatch):
    item=fixture.compact();monkeypatch.setattr(s,'SPOOL_LIMIT',1)
    spool=s._Spool(item,lambda:None)
    with pytest.raises(ValueError,match='two-GiB'): spool.build()
    spool.close('hard bound')
    assert (spool.folder/'failure.json').exists()
    assert spool.budget['bytes']<=1


def test_unknown_spool_file_prevents_success_cleanup(fixture):
    spool=s._Spool(fixture.compact(),lambda:None).build()
    (spool.folder/'unexpected').write_text('retain')
    with pytest.raises(ValueError,match='expected successful'): spool.close()
    assert (spool.folder/'wire.gz').exists() and (spool.folder/'forensic.gz').exists()
    spool.close('unexpected derived file')
    assert (spool.folder/'failure.json').exists()


def test_successful_close_does_not_touch_other_call_folder(fixture):
    item=fixture.compact();a=s._Spool(item,lambda:None).build();b=s._Spool(item,lambda:None).build()
    a.finish();a.close()
    assert (b.folder/'wire.gz').exists();b.finish();b.close()


def test_closed_scope_cannot_be_reused(fixture):
    spool=s._Spool(fixture.compact(),lambda:None).build();spool.finish();spool.close()
    with pytest.raises(ValueError,match='Live authenticated'): spool.inspect()


def test_failed_service_route_delegates_unchanged_verifier(fixture,monkeypatch):
    item=s.c.save(fixture.root/'failed_actual_exit.json',dict(failed_clock={'retained':'failure'}))
    calls=[]; proof=[{'status':'passed','failed_tail':'preserved'}]
    def original(receipts,plan,boundary): calls.append((receipts,plan)); return proof
    monkeypatch.setattr(s.original,'verify_services',original)
    assert s.verify_services([item],{'same':'plan'})==proof
    assert calls==[([item],{'same':'plan'})] and list(s.SPOOL_BASE.iterdir())==[]


def test_service_closure_lists_physical_inputs_and_explicit_absences(fixture,monkeypatch):
    manifest=fixture.compact()
    plan_item=s.c.save(fixture.root/'plan.json',{'frozen':'plan'})
    runtime=s.c.save(fixture.folder/'live_adapter_identity.json',dict(native_pids={}))
    for name in ('runtime_sources.json','graph_parity.json'):s.c.save(fixture.folder/name,{})
    s.c.save(fixture.life/'native_startup.json',{})
    for model in s.c.MODEL_IDS:
        folder=fixture.folder/'models'/model/s.qualification.checkpoint.WEIGHTS[model]
        for name in ('graph_parity.json','graph_identity.json','graph_ir.txt'):s.c.save(folder/name,{})
    graph=s.c.save(fixture.root/'graph_plan.json',{})
    console=s.c.save(fixture.root/'console.exe',{'synthetic':'file bytes only; never executed'})
    exit=s.c.save(fixture.life/'actual_exit.json',dict(runtime=runtime,initialization=fixture.initial,
        plan=plan_item,shared_records=manifest,failed_clock=None,requests=fixture.links))
    plan=dict(graph_parity_plan=graph,console_executable=console)
    closure=s.service_artifacts([exit],plan)
    physical={s.c.resolve(x) for x in closure['artifacts']}
    assert s.c.resolve(manifest) in physical and s.c.resolve(fixture.initial) in physical
    assert s.c.resolve(console) in physical
    assert s.c.resolve(fixture.wire) not in physical and s.c.resolve(fixture.forensic) not in physical
    assert len(closure['path_sets'])==2
    prefix=fixture.life.relative_to(s.c.ROOT).as_posix()
    assert closure['absences']==[prefix+'/service/decision_timeout.json',prefix+'/service/failure.json']
    assert {x['root'] for x in closure['path_sets']}=={prefix+'/inputs',prefix+'/links'}
    for item in fixture.links:
        link=s.c.read(s.c.resolve(item))
        assert s.c.resolve(link['source']) in physical and s.c.resolve(link['input']) in physical
    (fixture.life/'links/unexpected_directory').mkdir()
    with pytest.raises(ValueError,match='Flat regular-file'):
        s.service_artifacts([exit],plan)


def test_evidence_observer_receives_closure_and_changed_closure_rejects(fixture,monkeypatch):
    item=s.c.save(fixture.root/'failed_actual_exit.json',dict(failed_clock={'retained':'failure'}))
    closure=dict(artifacts=[item],path_sets=[{'root':'fake','paths':['one']}],absences=['fake/absent'])
    values=[closure,dict(closure,absences=['changed'])]
    monkeypatch.setattr(s,'service_artifacts',lambda *a:values.pop(0))
    monkeypatch.setattr(s.original,'verify_services',lambda *a:[{'status':'passed'}])
    calls=[]
    class Evidence:
        def observe_artifact(self,x):calls.append(('artifact',x))
        def observe_path_set(self,r,p):calls.append(('paths',r,p))
        def observe_absence(self,p):calls.append(('absence',p))
    with pytest.raises(ValueError,match='closure unchanged'):
        s.verify_services([item],{},evidence=Evidence())
    assert calls==[('artifact',item),('paths','fake',['one']),('absence','fake/absent')]


def test_original_transport_predicates_are_preserved_exactly():
    source=inspect.getsource(s.original.verify_services)
    source=source.replace('def verify_services(receipts,plan,boundary=lambda:None):','def _verify_successful_services(receipts,plan,boundary=lambda:None,*,spools):',1)
    source=source.replace(' from .adapters import ', ' from tools.splendorust_live4096_resume3_20261123.live.adapters import ')
    source=source.replace(' from .qualification import verify_service_forensics','')
    source=source.replace(' from .verifier import ', ' from tools.splendorust_live4096_resume3_20261123.live.verifier import ')
    source=source.replace(' from . import qualification','').replace('   from . import shared_records','')
    source=source.replace("   shared_context=shared_records.verified_context(exit['shared_records'],boundary=boundary)","   shared_context=spools.create(exit['shared_records'],boundary)")
    source=source.replace("   shared=shared_records.inspect_context(shared_context,exit['shared_records'],boundary=boundary)","   shared=shared_context.inspect()")
    source=source.replace("  else:wire_stream=shared_records.open_wire(exit['shared_records'],boundary=boundary,context=shared_context)","  else:wire_stream=shared_context.reader('wire',compressed=False)")
    source=source.replace('  forensic=verify_service_forensics(', '  forensic=_verify_service_forensics(')
    assert inspect.getsource(s._verify_successful_services).rstrip()==source.rstrip()


def test_original_forensic_predicates_are_preserved_exactly():
    source=inspect.getsource(s.qualification.verify_service_forensics)
    source=source.replace('def verify_service_forensics(','def _verify_service_forensics(',1)
    source=source.replace('        from . import shared_records','')
    source=source.replace('        if shared_context is None:shared_context=shared_records.verified_context(shared_manifest,boundary=boundary)',"        c.require(shared_context is not None,'Successful service owns its authenticated derived-spool context')")
    source=source.replace('        shared=shared_records.inspect_context(shared_context,shared_manifest,boundary=boundary)',"        c.require(shared_context.item==shared_manifest,'Derived spool belongs to exact manifest')\n        shared=shared_context.inspect()")
    source=source.replace("            with shared_records.open_forensics(shared_manifest,boundary=boundary,compressed=True,context=shared_context) as stream:","            with shared_context.reader('forensic',compressed=True) as stream:")
    source=source.replace('_forensic_lines(','qualification._forensic_lines(').replace('checkpoint.WEIGHTS','qualification.checkpoint.WEIGHTS')
    assert inspect.getsource(s._verify_service_forensics).rstrip()==source.rstrip()
