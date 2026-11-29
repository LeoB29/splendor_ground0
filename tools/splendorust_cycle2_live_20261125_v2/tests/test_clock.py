"""Original-admission clock counterexamples; no processes, models or games."""
from copy import deepcopy
import io
import queue
import threading
from types import SimpleNamespace

import pytest

from tools.splendorust_cycle2_live_20261125_v2 import clock,service


@pytest.fixture
def clocks(monkeypatch):
    state={'mono':105.,'utc':1005.,'ns':105_000_000_000}
    monkeypatch.setattr(clock,'boot_id',lambda:'boot')
    monkeypatch.setattr(clock.time,'monotonic',lambda:state['mono'])
    monkeypatch.setattr(clock.time,'time',lambda:state['utc'])
    monkeypatch.setattr(clock.time,'perf_counter_ns',lambda:state['ns'])
    monkeypatch.setattr(clock.time,'get_clock_info',lambda _:SimpleNamespace(implementation='shared-counter',resolution=1e-9))
    return state


def token():
    return dict(granted=True,status='ACTIVE',token_id='original',clock_domain='boot',
        decision_seconds=120.,internal_seconds=119.,dispatch_monotonic=100.,
        dispatch_monotonic_ns=100_000_000_000,deadline_monotonic=220.,dispatch_utc=1000.,
        deadline_utc=1120.,model_deadline_utc=2000.)


def test_five_seconds_dispatch_overhead_is_not_reset(clocks):
    start=clock.admitted_start(token(),120.)
    assert start==100_000_000_000
    assert (start+120_000_000_000-clocks['ns'])/1e9==115.


@pytest.mark.parametrize('key,value',[
    ('granted',False),('status','READY'),('token_id',''),('clock_domain','another-boot'),
    ('decision_seconds',119.),('internal_seconds',118.),('deadline_monotonic',221.),
    ('deadline_utc',1121.),('model_deadline_utc',1119.),('dispatch_monotonic',float('nan')),
    ('dispatch_monotonic_ns',99_999_999_999)])
def test_bad_admission_cannot_reset_or_extend(clocks,key,value):
    value_token=token();value_token[key]=value
    with pytest.raises(ValueError):clock.admitted_start(value_token,120.)


@pytest.mark.parametrize('field,value',[('mono',220.),('utc',1120.),('ns',220_000_000_000)])
def test_any_expired_original_clock_rejected(clocks,field,value):
    clocks[field]=value
    with pytest.raises(ValueError):clock.admitted_start(token(),120.)


def test_unshared_clock_domains_rejected(clocks,monkeypatch):
    monkeypatch.setattr(clock.time,'get_clock_info',lambda key:SimpleNamespace(implementation=key))
    with pytest.raises(ValueError):clock.admitted_start(token(),120.)


def receiver(*,admission=True):
    obj=object.__new__(clock.AdmittedPersistentWorker)
    obj._arrival_utc={101_000_000_000:1001.}
    obj._admitted_token=token() if admission else None
    return obj


def fake_receipt(**updates):
    result=dict(status='ok',accepted=True,receipt_elapsed_seconds=1.,deadline_seconds=120.)
    result.update(updates);return result


def test_receive_retains_original_status_and_both_actual_arrival_clocks(clocks,monkeypatch):
    obj=receiver();old=fake_receipt()
    monkeypatch.setattr(clock.PersistentWorker,'_receive',lambda *args:deepcopy(old))
    result=obj._receive(100_000_000_000,120.,'response','r',None)
    assert all(result[k]==v for k,v in old.items())
    assert result['received_perf_counter_ns']==101_000_000_000
    assert result['received_utc']==1001. and result['admission']==token()
    assert not obj._arrival_utc


@pytest.mark.parametrize('updates,arrival',[
    ({'receipt_elapsed_seconds':121.},1121.),
    ({'deadline_seconds':119.},1001.),
    ({},1121.),({},None)])
def test_success_cannot_claim_expired_or_missing_arrival(clocks,monkeypatch,updates,arrival):
    obj=receiver();r=fake_receipt(**updates)
    obj._arrival_utc={100_000_000_000+round(r['receipt_elapsed_seconds']*1e9):arrival}
    monkeypatch.setattr(clock.PersistentWorker,'_receive',lambda *args:r)
    with pytest.raises(ValueError):obj._receive(100_000_000_000,120.,'response','r',None)


@pytest.mark.parametrize('status',['timeout','worker_exit','worker_error','resource_guard','malformed','illegal'])
def test_failure_is_never_relabelled_success(clocks,monkeypatch,status):
    obj=receiver();r=fake_receipt(status=status,accepted=False,receipt_elapsed_seconds=None)
    monkeypatch.setattr(clock.PersistentWorker,'_receive',lambda *args:r)
    got=obj._receive(100_000_000_000,120.,'response','r',None)
    assert got['status']==status and got['accepted'] is False and got['received_utc'] is None


def test_utc_recorded_before_logging_can_block(clocks):
    obj=receiver(admission=False);obj._arrival_utc={};obj.max_message_bytes=64
    obj.process=SimpleNamespace(stdout=io.BytesIO(b'{"type":"response"}\n'))
    packets=[];obj._put=packets.append
    def slow_log(*args):clocks.update(utc=9999.,ns=999_000_000_000)
    obj._log=slow_log
    obj._stdout_reader()
    assert packets[0][0]=='line'
    assert obj._arrival_utc[packets[0][1]]==1005.


def test_flood_has_bounded_arrival_metadata(clocks):
    obj=receiver(admission=False);obj._arrival_utc={x:x for x in range(128)}
    obj.max_message_bytes=64;obj.process=SimpleNamespace(stdout=io.BytesIO(b'x\n'))
    obj._put=lambda _:pytest.fail('No unbounded packet admission')
    obj._stdout_reader()
    assert obj._failure=='message_flood' and len(obj._arrival_utc)==128


def test_no_concurrent_request(clocks):
    obj=receiver();obj._lock=threading.Lock();obj._lock.acquire()
    with pytest.raises(RuntimeError,match='Concurrent'):obj.request({},120.,admission=token())


def test_expired_request_releases_lock_and_does_not_write(clocks):
    obj=receiver();obj._lock=threading.Lock();obj._closed=False;obj._counter=0
    obj.process=SimpleNamespace(poll=lambda:None)
    clocks['mono']=230.
    with pytest.raises(ValueError):obj.request({},120.,admission=token())
    assert not obj._lock.locked() and obj._admitted_token is None


def test_clean_shutdown_requires_all_nine_zero_exits(monkeypatch,tmp_path):
    records=[];closed=[]
    class Process:
        def __init__(self,pid):self.pid=pid;self.stdin=SimpleNamespace(close=lambda:closed.append(pid))
        def poll(self):return None
        def wait(self,timeout):assert timeout==10;return 0
    context={'folder':tmp_path,'models':{m:{'adapters':{r:SimpleNamespace(proc=Process(i*3+j))
        for j,r in enumerate(('reference','search','control'))}} for i,m in enumerate(('larger_r0','cycle2_r0','cycle2_r1'))}}
    monkeypatch.setattr(service.c,'save',lambda p,x:records.append(x))
    service.clean_native_shutdown(context)
    assert len(closed)==9 and records[0]['all_nine_actual_exit0'] is True


def test_nonzero_native_exit_prevents_clean_receipt(monkeypatch,tmp_path):
    proc=SimpleNamespace(pid=1,poll=lambda:None,stdin=SimpleNamespace(close=lambda:None),wait=lambda timeout:124)
    context={'folder':tmp_path,'models':{'larger_r0':{'adapters':{'search':SimpleNamespace(proc=proc)}}}}
    monkeypatch.setattr(service.c,'save',lambda *args:pytest.fail('No false clean receipt'))
    with pytest.raises(ValueError,match='Actual native clean'):service.clean_native_shutdown(context)
