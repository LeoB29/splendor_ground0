"""Bounded transport and complete-Job custody counterexamples; no models."""
from types import SimpleNamespace
from pathlib import Path
import uuid
import queue
import threading
import time
import pytest
from tools.splendorust_future_pause_20261122 import service as s


@pytest.fixture
def tmp_path():
    # The real durable writer deliberately rejects artifacts outside the project.
    # Preserve fixture evidence rather than changing or mocking that boundary.
    root=Path(__file__).resolve().parents[2]/'outputs/splendorust_future_pause_20261122_01/service_tests/fixtures'
    path=root/uuid.uuid4().hex;path.mkdir(parents=True,exist_ok=False)
    return path


class FakeKernel:
    def __init__(self):
        self.rows={1:dict(created=100.0,alive=True,code=0),2:dict(created=101.0,alive=True,code=0)}
        self.total=2;self.closed=[];self.terminations=0
    def members(self,job):return [pid for pid,row in self.rows.items() if row['alive']]
    def open(self,pid):return pid
    def close(self,handle):self.closed.append(handle)
    def belongs(self,handle,job):return handle in self.rows
    def alive(self,handle):return self.rows[handle]['alive']
    def pid(self,handle):return handle
    def creation(self,handle):return s.ownership.FILETIME_EPOCH+int(self.rows[handle]['created']*10_000_000)
    def accounting(self,job):return dict(total=self.total,active=sum(r['alive'] for r in self.rows.values()),terminated=self.terminations)
    def exit_code(self,handle):return self.rows[handle]['code']
    def terminate_job(self,job):
        self.terminations+=sum(row['alive'] for row in self.rows.values())
        for row in self.rows.values():
            if row['alive']:row.update(alive=False,code=125)
    def process(self,pid):return SimpleNamespace(create_time=lambda:self.rows[pid]['created'])


def custody():
    api=FakeKernel();job=SimpleNamespace(handle=99)
    return s.JobCustody(job,api=api,process_factory=api.process),api


def test_normal_close_cannot_silently_kill_unadvertised_job_member():
    owned,api=custody();api.rows[1]['alive']=False
    with pytest.raises(RuntimeError,match='still owns live'):owned.empty_proof(forced=False,timeout=.01)
    assert api.terminations==0
    api.rows[2]['alive']=False
    proof=owned.empty_proof(forced=False)
    assert len(proof['identities'])==2 and proof['exit_codes']==[0,0]
    assert proof['actual_job_empty'] and not proof['forced_retirement']
    owned.close()


def test_deadline_retirement_covers_new_actual_job_members_and_exit_codes():
    owned,api=custody()
    api.rows[3]=dict(created=102.0,alive=True,code=0);api.total=3
    owned.terminate();proof=owned.empty_proof(forced=True)
    assert [r['pid'] for r in proof['identities']]==[1,2,3]
    assert proof['exit_codes']==[125,125,125] and proof['forced_retirement']
    assert len(proof['job_membership_observations'])==proof['job_accounting']['total']==3
    owned.close()


def test_empty_job_with_untracked_short_lived_process_fails_closed():
    owned,api=custody();api.total=3
    for row in api.rows.values():row['alive']=False
    with pytest.raises(RuntimeError,match='untracked member'):owned.empty_proof(forced=False)
    with pytest.raises(RuntimeError,match='untracked member'):owned.empty_proof(forced=True)
    owned.close()


def test_nonzero_actual_exit_is_not_clean_close():
    owned,api=custody()
    for row in api.rows.values():row['alive']=False
    api.rows[2]['code']=1
    with pytest.raises(RuntimeError,match='Nonzero actual'):owned.empty_proof(forced=False)
    owned.close()


def test_declared_native_must_be_kernel_owned():
    owned,_=custody()
    with pytest.raises(ValueError,match='Every declared'):owned.verify_declared([dict(pid=5,created=103.0)])
    owned.close()


def token(seconds=.08,age=0):
    mono=time.monotonic()-age;utc=time.time()-age
    return dict(token_id='fixture-token',dispatch_monotonic=mono,dispatch_utc=utc,
        deadline_monotonic=mono+seconds,deadline_utc=utc+seconds,decision_seconds=seconds,
        internal_seconds=seconds*.9,model_deadline_utc=utc+100,total_deadline_utc=utc+200)


def bare_service(tmp_path,conn):
    svc=s.Service.__new__(s.Service);svc.folder=tmp_path;svc.conn=conn
    svc.sequence=0;svc.messages=queue.Queue();svc.custody=SimpleNamespace(observe=lambda:None)
    svc.aborts=[];svc.closed=False;svc.blocked_at_abort=False
    def abort(expected_deadline=False):
        svc.aborts.append(expected_deadline)
        if hasattr(conn,'entered'):
            svc.blocked_at_abort=conn.entered.is_set() and not conn.finished.is_set() and not conn.release.is_set()
        if hasattr(conn,'release'):conn.release.set()
        return dict(status='retired',actual_exit_confirmed=True,all_identities_absent=True,
            identities=[dict(pid=999,created=1.0)],exit_codes=[125],cleanup_errors=[])
    svc.abort=abort
    return svc


class BlockedConnection:
    def __init__(self,send=False):
        self.release=threading.Event();self.entered=threading.Event();self.finished=threading.Event()
        self.send_blocked=send;self.sends=0;self.wait_released=None
    def block(self):
        self.entered.set();self.wait_released=self.release.wait(10);self.finished.set()
    def send_bytes(self,data):
        self.sends+=1
        if self.send_blocked:self.block()
    def recv_bytes(self,limit):
        self.block()
        raise EOFError('Fixture incomplete frame remained blocked')


@pytest.mark.parametrize('blocked_side',['reader','sender'])
def test_blocked_complete_read_or_send_cannot_evade_real_deadline(tmp_path,blocked_side):
    conn=BlockedConnection(send=blocked_side=='sender');svc=bare_service(tmp_path,conn)
    if blocked_side=='reader':
        svc.reader=threading.Thread(target=svc._read_complete,daemon=True);svc.reader.start()
        assert conn.entered.wait(5), 'Reader must enter actual fixture blockage before dispatch'
    t=token();started=time.monotonic()
    try:
        with pytest.raises(s.DeadlineExceeded) as found:svc.call(t,{'fixture':True},t['internal_seconds'])
        assert found.value.receipt['kind']=='external_deadline'
        assert found.value.receipt['observed_monotonic']>=t['dispatch_monotonic']+t['decision_seconds']
        # This checks that the live deadline interrupts a ten-second transport
        # blockage, not that unrelated scheduling/fsync fits a subsecond gate.
        assert svc.blocked_at_abort
        assert time.monotonic()-started<5
        assert svc.aborts==[True]
    finally:
        conn.release.set()
        for name in ('reader','sender'):
            if hasattr(svc,name):getattr(svc,name).join(5)
    assert conn.finished.is_set() and conn.wait_released is True


def test_expired_permit_never_sends_a_new_request(tmp_path):
    conn=BlockedConnection();svc=bare_service(tmp_path,conn)
    with pytest.raises(s.DeadlineExceeded):svc.call(token(seconds=.05,age=.2),{'fixture':True},.04)
    assert conn.sends==0 and svc.sequence==1


def test_shorter_original_model_cutoff_is_not_a_full_move_loss(tmp_path):
    conn=BlockedConnection();svc=bare_service(tmp_path,conn);t=token(seconds=120,age=.2)
    t.update(deadline_monotonic=time.monotonic()-.01,deadline_utc=time.time()-.01)
    with pytest.raises(s.OriginalCutoffReached):svc.call(t,{'fixture':True},119)
    assert conn.sends==0 and svc.aborts==[False]
    assert (tmp_path/'original_cutoff.json').exists() and not (tmp_path/'deadline.json').exists()


def internal_fixture(tmp_path,monkeypatch):
    svc=bare_service(tmp_path,BlockedConnection())
    t=dict(token_id='fixture',dispatch_utc=1000.,dispatch_monotonic=200.,deadline_utc=1120.,
        deadline_monotonic=320.,decision_seconds=120.,internal_seconds=119.)
    monkeypatch.setattr(s,'time',SimpleNamespace(time=lambda:1119.5,monotonic=lambda:319.5))
    packet=dict(status='internal_deadline',token_id='fixture',marker='VARIABILITY_INTERNAL_DEADLINE',
        observed_utc=1119.1,observed_monotonic=319.1)
    return svc,t,packet


def test_exact_internal_marker_and_both_original119_clocks_required(tmp_path,monkeypatch):
    svc,t,packet=internal_fixture(tmp_path,monkeypatch)
    with pytest.raises(s.DeadlineExceeded) as found:
        svc._deadline(t,late_packet=packet,late_source={'fixture':'saved source'},kind='internal_deadline')
    assert found.value.receipt['kind']=='internal_deadline' and svc.aborts==[True]


@pytest.mark.parametrize('field,value',[('token_id','other'),('marker','generic error'),
    ('observed_utc',1118.),('observed_monotonic',318.)])
def test_other_or_early_errors_are_not_internal_deadline_losses(tmp_path,monkeypatch,field,value):
    svc,t,packet=internal_fixture(tmp_path,monkeypatch);packet[field]=value
    with pytest.raises(ValueError):svc._deadline(t,late_packet=packet,late_source={'fixture':'saved source'},kind='internal_deadline')
    assert svc.aborts==[] and not (tmp_path/'internal_deadline.json').exists()


def test_original_cutoff_prevents_starting_service_or_creating_output(tmp_path,monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('No process may start')
    monkeypatch.setattr(s.mp,'get_context',forbidden)
    with pytest.raises(s.OriginalCutoffReached):s.Service(tmp_path/'never',model_deadline_utc=time.time()-1,total_deadline_utc=time.time()+10)
    assert not (tmp_path/'never').exists()
