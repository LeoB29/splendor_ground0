from types import SimpleNamespace
import pytest
from tools.splendorust_cycle2_recovery_20261128 import job_snapshot as snapshot,outer_custody as adapter,outer_custody_bridge
from tools.splendorust_future_pause_20261122 import service as original
from tools.splendorust_collection4096_resume_20261118_v2 import ownership


def test_exact_qualified_api_source_bridge():
    assert outer_custody_bridge.verify()['frozen_inner_workers_unchanged'] is True


def test_default_factory_injects_only_recovery_kernel(monkeypatch):
    kernel=object();calls=[]
    monkeypatch.setattr(adapter,'RecoveryJobKernel',lambda:kernel)
    monkeypatch.setattr(original.JobCustody,'__init__',lambda self,job,**kw:calls.append((job,kw)))
    job=object();factory=object();adapter.JobCustody(job,process_factory=factory)
    assert calls==[(job,dict(api=kernel,process_factory=factory))]


def test_explicit_api_is_preserved(monkeypatch):
    kernel=object();calls=[]
    monkeypatch.setattr(adapter,'RecoveryJobKernel',lambda:pytest.fail('unexpected default'))
    monkeypatch.setattr(original.JobCustody,'__init__',lambda self,job,**kw:calls.append(kw['api']))
    adapter.JobCustody(object(),api=kernel)
    assert calls==[kernel]


@pytest.mark.parametrize('failures',[0,1,5,11])
def test_transient_complete_list_recovers_without_omitting_members(failures):
    clock=[0.];calls=[];expected=[13,29]
    def read(handle):
        calls.append(handle)
        if len(calls)<=failures:raise ValueError(snapshot.UNSTABLE)
        return expected
    result=snapshot.stable_members(read,7,clock=lambda:clock[0],sleep=lambda t:clock.__setitem__(0,clock[0]+t))
    assert result is expected and calls==[7]*(failures+1) and clock[0]<=.5


def test_persistent_enumeration_failure_remains_failure():
    clock=[0.];calls=[]
    def read(handle):calls.append(handle);raise ValueError(snapshot.UNSTABLE)
    with pytest.raises(ValueError,match='did not stabilize'):
        snapshot.stable_members(read,7,clock=lambda:clock[0],sleep=lambda t:clock.__setitem__(0,clock[0]+t))
    assert len(calls)==12 and clock[0]<=.5


def test_wall_bound_not_just_retry_count():
    clock=[0.];calls=[]
    def read(handle):calls.append(handle);clock[0]+=.49;raise ValueError(snapshot.UNSTABLE)
    with pytest.raises(ValueError):snapshot.stable_members(read,7,clock=lambda:clock[0],sleep=lambda t:clock.__setitem__(0,clock[0]+t))
    assert len(calls)==1 and clock[0]==.5


@pytest.mark.parametrize('error',[ValueError('different'),OSError(5,'denied'),RuntimeError('broken')])
def test_unrelated_error_never_retried(error):
    calls=[]
    def read(handle):calls.append(handle);raise error
    with pytest.raises(type(error)) as caught:snapshot.stable_members(read,7)
    assert caught.value is error and calls==[7]


class FakeKernel:
    def __init__(self):self.members_live=[23];self.live=True;self.code=0;self.total=1;self.belongs_now=True;self.closed=[]
    def members(self,handle):assert handle==42;return self.members_live
    def open(self,pid):assert pid==23;return 99
    def belongs(self,process,job):return self.belongs_now
    def alive(self,handle):return self.live
    def pid(self,handle):return 23
    def creation(self,handle):return ownership.FILETIME_EPOCH+10_000_000_000
    def close(self,handle):self.closed.append(handle)
    def accounting(self,handle):return dict(total=self.total,active=len(self.members_live),terminated=0)
    def exit_code(self,handle):return self.code
    def terminate_job(self,handle):self.live=False;self.members_live=[];self.code=125


def custody(api):
    return adapter.JobCustody(SimpleNamespace(handle=42),api=api,process_factory=lambda pid:SimpleNamespace(create_time=lambda:1000.))


def test_exact_handle_retention_accounting_and_exit_proof_unchanged():
    api=FakeKernel();held=custody(api);assert list(held.retained)==[(23,1000.)]
    api.live=False;api.members_live=[]
    proof=held.empty_proof(forced=False)
    assert proof['exit_codes']==[0] and proof['all_job_members_accounted'] and proof['clean_exit_claimed']
    ownership.verify_observations(dict(proof,identity=dict(pid=23,created=1000.)))
    held.close();assert api.closed==[99]


def test_nonzero_exit_cannot_be_clean():
    api=FakeKernel();held=custody(api);api.live=False;api.members_live=[];api.code=7
    with pytest.raises(RuntimeError,match='Nonzero actual'):held.empty_proof(forced=False)
    held.close()


def test_untracked_member_cannot_pass_accounting():
    api=FakeKernel();held=custody(api);api.live=False;api.members_live=[];api.total=2
    with pytest.raises(RuntimeError,match='untracked'):held.empty_proof(forced=False)
    held.close()


def test_listed_foreign_pid_is_never_owned():
    api=FakeKernel();api.belongs_now=False;held=custody(api)
    assert held.retained=={} and api.closed==[99]
    with pytest.raises(ValueError,match='Every declared'):held.verify_declared([dict(pid=23,created=1000.)])
    held.close()
