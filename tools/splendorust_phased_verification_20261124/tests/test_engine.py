"""Synthetic execution/custody and dynamic-reuse tests; no actual child launch."""
from copy import deepcopy
import hashlib
from pathlib import Path
import time

import pytest

from tools.splendorust_phased_verification_20261124 import engine as e, checkpoints as p
from tools.splendorust_collection4096_resume_20261118_v2.ownership import METHOD, FILETIME_EPOCH


def write(root, name, value, *, raw=False):
    path = root/name; path.parent.mkdir(parents=True, exist_ok=True)
    data = value if raw else e.content.canonical(value)+b'\n'; path.write_bytes(data)
    return dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setattr(e, 'ROOT', tmp_path); monkeypatch.setattr(e.old, 'ROOT', tmp_path)
    monkeypatch.setattr(e, 'exact_alive', lambda _: False)
    console = write(tmp_path, 'config/conhost.exe', b'qualified fixture console', raw=True)
    interpreter = write(tmp_path, 'config/python.exe', b'qualified fixture Python', raw=True)
    source = write(tmp_path, 'config/checker.py', b'qualified fixture checker', raw=True)
    old_identity = dict(pid=9999901, created=1700000000.)
    claim = write(tmp_path, 'config/claim.json', dict(unix_origin=e.TOTAL_DEADLINE_UTC-1000, identity=old_identity))
    scientific = dict(console_executable=console, recovery=dict(original_claim=claim), limits=dict(total_seconds=1000),
                      corrected_source_receipt={})
    plan = write(tmp_path, 'config/plan.json', scientific)
    receipt = write(tmp_path, 'services/exit.json', dict(error=None, exact_owned_absence=True,
        identity=dict(pid=9999902, created=1700000000.), owned_identities=[dict(pid=9999903, created=1700000000.)]))
    data = write(tmp_path, 'services/data.json', dict(value=4))
    spec = p.make_phase_spec(original_plan=plan, checker_sources=[console, interpreter, source], phase='closed_service',
        parameters=dict(receipts=[receipt], codec=e.shared_records.codec_parameters(), python=interpreter), inputs=[receipt,data],
        path_sets=[dict(root='services', paths=['data.json','exit.json'])], absences=['services/failure.json'])
    limits = dict(root=str(tmp_path), total_deadline_utc=e.TOTAL_DEADLINE_UTC, local_seconds=60,
        process_rss_bytes=2*e.GiB, aggregate_rss_bytes=8*e.GiB, disk_floor_bytes=5*e.GiB, audit_cpus=[2])
    return tmp_path, spec, limits, scientific


def saved_execution(case):
    root, spec, limits, scientific = case
    name = e.PREPARATION+'/synthetic/a0'; phase_item = write(root, name+'/spec.json', spec)
    start_mono = time.monotonic(); start_utc = time.time()
    request = dict(spec=phase_item, phase_key=spec['phase_key'], parent=dict(pid=9999910,created=1700000000.),
        limits=limits, local=dict(monotonic_start=start_mono,unix_start=start_utc), operation='fast')
    request_item = write(root, name+'/request.json', request)
    ident = dict(pid=9999911,created=1700000000.)
    payload = dict(proof=[dict(status='passed',requests=1)], closure=dict(artifacts=spec['inputs'],
        path_sets=spec['path_sets'], absences=spec['absences']), metrics={})
    result = dict(status='passed',error=None,identity=ident,role='phase_worker',phase_key=spec['phase_key'],
        original_plan=spec['original_plan'],request=request_item,operation='fast',payload=payload,
        model_calls=0,new_games=0,retries=0)
    result_item = write(root, name+'/result.json', result)
    command = e._command(spec['parameters']['python'], name, request_item['sha256'])
    execution = dict(status='passed',error=None,identity=ident,role='phase_worker',phase_key=spec['phase_key'],
        original_plan=spec['original_plan'],request=request_item,operation='fast',result=result_item,
        actual_exit_code=0,cleanup_errors=[],model_calls=0,new_games=0,retries=0,command=command,observed_command=command,
        monotonic_start=start_mono+.1,monotonic_end=start_mono+.2,unix_start=start_utc+.1,unix_end=start_utc+.2,
        observed_owned_identities=[ident],ownership_method=METHOD,
        job_membership_observations=[dict(identity=ident,method=METHOD,creation_filetime=FILETIME_EPOCH+1700000000*10000000,
            retained_job_handle=42,kernel_membership=True,live_handle_checked=True)])
    return name,request,request_item,result,execution


def reference(case):
    root,spec,_,_ = case
    name,request,request_item,result,execution = saved_execution(case)
    exit_item = write(root,name+'/observed_exit.json',execution)
    candidate = p.write_candidate(root,name,spec,execution['result'])
    return p.publish_completion(root,name,spec,candidate,exit_item,epoch=e.new_epoch(spec),
                                sequence=0,trusted_previous=None,exact_alive=e.exact_alive)


def test_positive_dynamic_guard_and_execution_receipt(case):
    root,spec,limits,scientific = case
    epoch=e.new_epoch(spec)
    assert e.fresh_guard(spec,epoch)==scientific
    _,request,item,result,execution=saved_execution(case)
    e.validate_execution(execution,result,item,request,spec,scientific)
    assert execution['command'][0] == str(root/spec['parameters']['python']['path'])
    assert execution['command'][0] != str(root/scientific['console_executable']['path'])
    epoch.finish()


@pytest.mark.parametrize('change',['nonzero','bool_exit','cleanup','wrong_role','wrong_request','wrong_operation',
    'wrong_phase','wrong_plan','wrong_identity','wrong_command','unobserved_command','local_overrun','absolute_overrun',
    'prestart','bad_clock','failed_result','no_payload','ownership','alive'])
def test_execution_rejects_wrong_role_custody_clocks_or_exit(case,monkeypatch,change):
    _,spec,_,scientific=case
    _,request,item,result,execution=saved_execution(case)
    if change=='nonzero':execution['actual_exit_code']=7
    if change=='bool_exit':execution['actual_exit_code']=False
    if change=='cleanup':execution['cleanup_errors']=['unclosed child']
    if change=='wrong_role':execution['role']='another_worker'
    if change=='wrong_request':execution['request']=dict(item,sha256='0'*64)
    if change=='wrong_operation':execution['operation']='original'
    if change=='wrong_phase':execution['phase_key']='0'*64
    if change=='wrong_plan':execution['original_plan']=dict(spec['original_plan'],sha256='0'*64)
    if change=='wrong_identity':result['identity']=dict(pid=9999998,created=1700000000.)
    if change=='wrong_command':execution['command']=['python','other.py']
    if change=='unobserved_command':execution['observed_command']=[]
    if change=='local_overrun':execution['monotonic_end']+=61
    if change=='absolute_overrun':execution['unix_end']=e.TOTAL_DEADLINE_UTC+1
    if change=='prestart':execution['unix_start']=request['local']['unix_start']-1
    if change=='bad_clock':execution['monotonic_end']=float('nan')
    if change=='failed_result':result['status']='failed'
    if change=='no_payload':result['payload']=None
    if change=='ownership':execution['job_membership_observations'][0]['live_handle_checked']=False
    if change=='alive':monkeypatch.setattr(e,'exact_alive',lambda _:True)
    with pytest.raises(ValueError):e.validate_execution(execution,result,item,request,spec,scientific)


@pytest.mark.parametrize('change',['owner_alive','service_alive','native_alive','codec_changed','console_changed'])
def test_current_dynamic_guard_cannot_be_satisfied_by_cached_absence(case,monkeypatch,change):
    root,spec,_,scientific=case
    if change.endswith('_alive'):
        wanted={'owner_alive':9999901,'service_alive':9999902,'native_alive':9999903}[change]
        monkeypatch.setattr(e,'exact_alive',lambda value:value['pid']==wanted)
    if change=='codec_changed':monkeypatch.setattr(e.shared_records,'codec_parameters',lambda:dict(changed=True))
    if change=='console_changed':(root/scientific['console_executable']['path']).write_bytes(b'X'*scientific['console_executable']['bytes'])
    with pytest.raises(ValueError):e.fresh_guard(spec,e.new_epoch(spec))


def test_warm_reuse_never_executes_semantic_checker(case,monkeypatch):
    _,spec,_,_=case
    ref=reference(case)
    monkeypatch.setattr(e,'_compute',lambda *args,**kwargs:(_ for _ in ()).throw(AssertionError('semantic rerun')))
    epoch=e.new_epoch(spec)
    reused=e.reuse_phase(ref,spec,epoch=epoch)
    assert reused['semantic_calls']==0 and reused['proof']==[dict(status='passed',requests=1)]
    assert epoch.files_hashed>0
    epoch.finish()


def test_warm_reuse_rechecks_old_service_liveness(case,monkeypatch):
    _,spec,_,_=case;ref=reference(case)
    monkeypatch.setattr(e,'exact_alive',lambda value:value['pid']==9999903)
    with pytest.raises(ValueError,match='original service'):e.reuse_phase(ref,spec,epoch=e.new_epoch(spec))


def test_warm_reuse_rechecks_codec_and_original_exit_clock(case,monkeypatch):
    _,spec,_,_=case;ref=reference(case)
    monkeypatch.setattr(e.shared_records,'codec_parameters',lambda:dict(another_codec=True))
    with pytest.raises(ValueError,match='codec'):e.reuse_phase(ref,spec,epoch=e.new_epoch(spec))


def test_prelaunch_failure_is_durable_without_starting_child(case,monkeypatch):
    root,spec,limits,_=case
    monkeypatch.setattr(e.shared_records,'codec_parameters',lambda:dict(changed=True))
    monkeypatch.setattr(e.subprocess,'Popen',lambda *a,**k:(_ for _ in ()).throw(AssertionError('must not launch')))
    name=e.PREPARATION+'/admission/a0'
    result=e.run_phase(spec,name,limits)
    assert result['execution']['child_launched'] is False and result['candidate'] is None
    original=(root/result['execution_artifact']['path']).read_bytes()
    with pytest.raises(ValueError,match='Unique'):e.run_phase(spec,name,limits)
    assert (root/result['execution_artifact']['path']).read_bytes()==original


def test_fixture_branches_do_not_verify_service_or_claim_successful_closed_service(case):
    _,spec,_,scientific=case
    with pytest.raises(ValueError,match='passing synthetic fixture'):
        e.fresh_guard(spec,e.new_epoch(spec),operation='fixture_success')
    with pytest.raises(ValueError,match='Intentional preserved'):
        e._compute(spec,scientific,'fixture_failure',lambda:None,e.new_epoch(spec))
    proof,closure=e._compute(spec,scientific,'fixture_exit_nonzero',lambda:None,e.new_epoch(spec))
    assert proof['fixture'] is True
    e._check_closure(spec,closure)


@pytest.mark.parametrize('change',['deadline','local','process','aggregate','disk','cpu','root','extra'])
def test_limits_cannot_extend_original_deadline_or_resource_contract(case,change):
    _,_,limits,_=case;limits=deepcopy(limits)
    if change=='deadline':limits['total_deadline_utc']+=1
    if change=='local':limits['local_seconds']=21601
    if change=='process':limits['process_rss_bytes']+=1
    if change=='aggregate':limits['aggregate_rss_bytes']+=1
    if change=='disk':limits['disk_floor_bytes']-=1
    if change=='cpu':limits['audit_cpus']=[0]
    if change=='root':limits['root']=str(Path(limits['root']).parent)
    if change=='extra':limits['new_retry']=True
    with pytest.raises(ValueError):e.validate_limits(limits)


@pytest.mark.parametrize('name',['outputs/splendorust_live4096_resume3_20261123_01/new',
    '../outside','outputs\\splendorust_phased_verification_20261124_01\\alias',
    e.PREPARATION+'/../escape',e.PREPARATION+'/bad.'])
def test_only_new_canonical_output_destinations(case,name):
    with pytest.raises(ValueError):e._relative(name)
