"""Saved/synthetic authority checks; no models, games or real process mutation."""
import ast
from copy import deepcopy
import inspect
from pathlib import Path
from types import SimpleNamespace
import pytest

from tools.splendorust_cycle2_live_20261125_v2 import execution as e
from tools.splendorust_collection4096_resume_20261118_v2 import ownership
from tools import future_training_rules_20261021 as guard


def identity(pid):return dict(pid=pid,created=float(pid))


def kernel_proof(ident):
    return dict(identity=ident,method=ownership.METHOD,
        creation_filetime=ownership.FILETIME_EPOCH+int(ident['created']*10_000_000),
        retained_job_handle=999,kernel_membership=True,live_handle_checked=True)


def custody_proof(allowed,codes=None):
    identities=[identity(x) for x in (10,11,12,13)]
    return dict(status='passed_with_expected_retirements' if allowed else 'passed',
        actual_exit_confirmed=True,all_identities_absent=True,identities=identities,
        exit_codes=([0]*4 if codes is None else codes),cleanup_errors=[],ownership_method=ownership.METHOD,
        job_membership_observations=[kernel_proof(i) for i in identities],observed_owned_identities=identities,
        actual_job_empty=True,job_accounting=dict(total=4,active=0,terminated=0),all_job_members_accounted=True,
        forced_retirement=False,clean_exit_claimed=not bool(allowed),expected_retirement_identities=allowed)


class Kernel:
    def __init__(self,codes,*,active=False,total=None):self.codes=codes;self.active=active;self.total=len(codes) if total is None else total
    def members(self,_):return [99] if self.active else []
    def accounting(self,_):return dict(total=self.total,active=int(self.active),terminated=0)
    def alive(self,_):return self.active
    def exit_code(self,handle):return self.codes[handle]


class Custody:
    def __init__(self,codes,**kwargs):
        self.api=Kernel(codes,**kwargs);self.job=SimpleNamespace(handle=999);self.calls=[]
        self.retained={(pid,float(pid)):dict(identity=identity(pid),handle=pid,proof=kernel_proof(identity(pid))) for pid in codes}
    def observe(self):self.calls.append('observe')
    def empty_proof(self,*,forced,timeout):
        self.calls.append(('original',forced,timeout))
        assert not forced
        if any(self.api.codes.values()):raise ValueError('Original all-zero closure rejects')
        return {'original':True}


def test_zero_exception_uses_unchanged_original_custody_method():
    custody=Custody({10:0,11:0})
    assert e.completion_proof(custody,[])=={'original':True}
    assert custody.calls==[('original',False,5)]
    with pytest.raises(ValueError):e.completion_proof(Custody({10:0,11:125}),[])


def test_actual_codes_remain_raw_and_no_all_clean_claim():
    allowed=[identity(11),identity(12)]
    proof=e.completion_proof(Custody({10:0,11:125,12:0,13:0}),allowed)
    assert proof['exit_codes']==[0,125,0,0]
    assert proof['status']=='passed_with_expected_retirements' and proof['clean_exit_claimed'] is False
    assert proof['forced_retirement'] is False and proof['expected_retirement_identities']==allowed
    e.validate_completion_proof(proof,allowed,identity(10))


@pytest.mark.parametrize('kind',('unrelated','birth','missing','untracked','alive','bool_code'))
def test_retained_job_exception_fails_closed(kind):
    allowed=[identity(11)];codes={10:0,11:125,12:0};kwargs={}
    if kind=='unrelated':codes[12]=1
    elif kind=='birth':allowed[0]['created']+=1
    elif kind=='missing':allowed=[identity(99)]
    elif kind=='untracked':kwargs['total']=4
    elif kind=='alive':kwargs['active']=True
    elif kind=='bool_code':codes[11]=True
    with pytest.raises((ValueError,RuntimeError)):e.completion_proof(Custody(codes,**kwargs),allowed,timeout=0)


@pytest.fixture
def receipt_fixture(monkeypatch,tmp_path):
    request_item=dict(path='request.json',bytes=1,sha256='1'*64)
    result_item=dict(path='result.json',bytes=1,sha256='2'*64)
    inner_item=dict(path='inner.json',bytes=1,sha256='3'*64)
    stage_item=dict(path='stage.json',bytes=1,sha256='4'*64)
    request=dict(component='live',mode='play',parent=identity(9),stage=stage_item,inputs={'cell':'bound'},
        plan={'original':'science'},model=True,semantic_spec=None,local=dict(unix_start=100.,monotonic_start=100.,seconds=50.),
        release=dict(unix_deadline=200.,monotonic_deadline=200.,model_unix_deadline=190.,model_monotonic_deadline=190.))
    result=dict(status='passed',error=None,identity=identity(10),request=request_item,stage=stage_item,
        payload=dict(result=inner_item),corrected_runtime_sources=guard.SOURCE_HASHES)
    allowed=[identity(12)];proof=custody_proof(allowed,[0,0,125,0])
    command=e._command(tmp_path,request_item)
    receipt=dict(status='passed',actual_exit_code=0,error=None,cleanup_errors=[],ownership_verified=True,
        all_owned_absent=True,custody=proof,observed_owned_identities=proof['identities'],
        ownership_method=ownership.METHOD,job_membership_observations=proof['job_membership_observations'],
        identity=identity(10),supervisor_identity=identity(9),request=request_item,result=result_item,
        command=command,observed_command=command,expected_retirement_identities=allowed,
        unix_start=101.,unix_end=120.,monotonic_start=101.,monotonic_end=120.)
    values={'1'*64:request,'2'*64:result,'3'*64:{'exact_inner':'bound'}}
    monkeypatch.setattr(e,'read_bound',lambda item:values[item['sha256']])
    monkeypatch.setattr(e.c,'resolve',lambda _:tmp_path/'request.json')
    monkeypatch.setattr(e,'validate_request',lambda _:({'effective':'science'},{}))
    monkeypatch.setattr(e,'exact_alive',lambda _:False)
    from tools.splendorust_cycle2_live_20261125_v2 import owner
    calls=[]
    def expected(plan,inputs,inner):
        calls.append((plan,inputs,inner));return allowed.copy()
    monkeypatch.setattr(owner,'expected_retirement_identities',expected)
    return SimpleNamespace(receipt=receipt,request=request,result=result,allowed=allowed,calls=calls,owner=owner)


def test_live_play_recomputes_authority_on_every_saved_validation(receipt_fixture):
    f=receipt_fixture
    assert e.validate_exit(f.receipt)==f.result
    assert e.validate_exit(f.receipt)==f.result
    assert len(f.calls)==2 and f.calls[0]==({'effective':'science'},{'cell':'bound'},{'exact_inner':'bound'})


@pytest.mark.parametrize('mode',('qualification','qualification_audit','audit','replay','block','look','acceptance'))
def test_every_other_live_mode_retains_all_zero_requirement(receipt_fixture,mode):
    f=receipt_fixture;f.request['mode']=mode
    with pytest.raises(ValueError):e.validate_exit(f.receipt)
    assert f.calls==[]
    f.receipt['expected_retirement_identities']=[];f.receipt['custody']=custody_proof([])
    assert e.validate_exit(f.receipt)==f.result and f.calls==[]


@pytest.mark.parametrize('kind',('root','supervisor','lane','unrelated','changed_allowed','forged_clean','forced',
    'missing_accounting','alive','worker_nonzero','clock','source','command','result','native_birth','duplicate','bool_exit'))
def test_saved_receipt_mutations_reject(receipt_fixture,monkeypatch,kind):
    f=receipt_fixture;r=f.receipt
    if kind=='root':f.allowed.append(identity(10));f.allowed.sort(key=lambda x:x['pid'])
    elif kind=='supervisor':f.allowed.insert(0,identity(9))
    elif kind=='lane':r['custody']['exit_codes'][1]=125
    elif kind=='unrelated':r['custody']['exit_codes'][3]=1
    elif kind=='changed_allowed':r['expected_retirement_identities']=[]
    elif kind=='forged_clean':r['custody']['clean_exit_claimed']=True
    elif kind=='forced':r['custody']['forced_retirement']=True
    elif kind=='missing_accounting':r['custody']['job_accounting']['total']=5
    elif kind=='alive':monkeypatch.setattr(e,'exact_alive',lambda _:True)
    elif kind=='worker_nonzero':r['actual_exit_code']=1
    elif kind=='clock':r['unix_end']=151.
    elif kind=='source':f.result['corrected_runtime_sources']={}
    elif kind=='command':r['observed_command']=['different']
    elif kind=='result':f.result['request']={'different':'request'}
    elif kind=='native_birth':f.allowed[0]={'pid':12,'created':12.1}
    elif kind=='duplicate':f.allowed.append(identity(12))
    elif kind=='bool_exit':r['custody']['exit_codes'][2]=True
    with pytest.raises(ValueError):e.validate_exit(r)


def test_unclassified_timeout_helper_failure_never_admits_retirement(receipt_fixture,monkeypatch):
    def reject(*_):raise ValueError('Not a proved official120s forfeit')
    monkeypatch.setattr(receipt_fixture.owner,'expected_retirement_identities',reject)
    with pytest.raises(ValueError,match='official120s'):e.validate_exit(receipt_fixture.receipt)


def test_frozen_ordinary_predicates_and_worker_bridge():
    from tools.splendorust_cycle2_20261125 import execution_v3 as original
    for name in ('identity','exact_alive','read_bound','check_release','Boundary','effective_plan'):
        assert ast.dump(ast.parse(inspect.getsource(getattr(e,name))))==ast.dump(ast.parse(inspect.getsource(getattr(original,name))))
    current=inspect.getsource(e.validate_stage)
    revised="""    if stage.get('independent_review') is not None or stage['purpose'] == 'scientific' or any(x['component'] != 'fixture' for x in stage['allowed_modes']):
        validate_independent_review(stage)
"""
    prior="""    if stage['purpose'] == 'scientific' or any(x['component'] != 'fixture' for x in stage['allowed_modes']):
        review = read_bound(stage['independent_review'])
        contract = {k:v for k,v in stage.items() if k != 'independent_review'}
        c.require(review['approved'] is True and review['blocking_findings'] == []
                  and review['stage_contract_sha256'] == c.digest(contract), 'Independent approval of exact stage contract')
"""
    assert current.count(revised)==1
    assert ast.dump(ast.parse(current.replace(revised,prior)))==ast.dump(ast.parse(inspect.getsource(original.validate_stage)))
    source=inspect.getsource(original.worker).replace("if component == 'collection': kwargs['release']", "if component == 'live': kwargs['release']")
    assert ast.dump(ast.parse(source))==ast.dump(ast.parse(inspect.getsource(e.worker)))
    assert e.MODULES=={'live':'tools.splendorust_cycle2_live_20261125_v2.owner'}
    assert e._command(Path('fixture'),{'sha256':'0'*64})[4]=='tools.splendorust_cycle2_live_20261125_v2.execution'
