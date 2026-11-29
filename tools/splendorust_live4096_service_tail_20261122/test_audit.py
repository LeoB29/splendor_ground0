"""Regression tests using the actual saved lane0 pending forensic event."""
from copy import deepcopy
from pathlib import Path
import gzip,json,tempfile
import pytest
from tools.splendorust_live4096_service_tail_20261122 import audit as a
from tools.splendorust_live4096_resume_20261121.live import qualification as q
from tools.splendorust_live4096_resume_20261121.live.adapters import unpack_result
c=a.c

@pytest.fixture(scope='session')
def saved():
    folder=a.OLD/'blocks/b02/lane_0/worker/live/services/life_0000'
    tail=[];state={}
    for line in q._forensic_lines(folder/'service/ordinary_forensics.jsonl.gz',state,True,lambda:None):
        tail.append(json.loads(line));tail=tail[-2:]
    assert tail[0]['event']['transport_request_id']=='request-00001952'
    assert tail[1]['event']['transport_request_id']=='request-00001953'
    assert not state['gzip_complete'] and state['partial_row_bytes']==0
    link=c.read(folder/'links/request-00001952.json')
    raw=c.read(c.resolve(link['source']));accepted_input=c.read(c.resolve(link['input']))
    pending=c.read(folder/'inputs/request-00001953.json.gz')
    expected=[dict(request_id=raw['request_id'],payload=accepted_input['payload'],result=unpack_result(raw['result']))]
    failed=dict(request_id=pending['request_id'],payload=pending['payload'])
    return tail,expected,failed

def verify_rows(saved,mutate=lambda rows:None):
    original,expected,failed=saved;rows=deepcopy(original)
    rows[0]['sequence']=0;rows[0]['previous_sha256']=None
    rows[1]['sequence']=1;rows[1]['previous_sha256']=c.digest(rows[0])
    mutate(rows)
    with tempfile.TemporaryDirectory(prefix='tail_fixture_',dir=c.PREP) as tmp:
        folder=Path(tmp)
        # A real interrupted gzip member: complete flushed rows without its trailer.
        encoded=gzip.compress(b''.join(c.canonical(r).encode()+b'\n' for r in rows))[:-8]
        (folder/'ordinary_forensics.jsonl.gz').write_bytes(encoded)
        return q.verify_service_forensics(folder,deepcopy(expected),failed_request=deepcopy(failed))

def test_saved_failure_regression(saved):
    f=verify_rows(saved)
    assert f['accepted_events']==1 and f['events']==2
    assert f['failed_tail_events']==['complete_result_before_worker_validation']
    assert not (f['accepted_events']==f['events'] and f['failed_tail_events']==[])
    a.validate_forensic_boundary(f,1,0)
    assert f['failed_tail_is_not_an_accepted_decision'] is True

@pytest.mark.parametrize('field,value',[
 ('transport_request_id','request-00001954'),
 ('model_id','parent'),
 ('weights_sha256','0'*64),
 ('observer',{'different':'saved state'}),
 ('arm','wrong'),
 ('event','unknown_result'),
])
def test_saved_pending_tail_cannot_change_identity(saved,field,value):
    def mutate(rows):
        target=rows[1]['event'] if field=='transport_request_id' else rows[1]['event']['event']
        assert target[field]!=value;target[field]=value
    with pytest.raises(ValueError):verify_rows(saved,mutate)

@pytest.mark.parametrize('field,value',[('previous_sha256','bad'),('sequence',2)])
def test_saved_pending_tail_must_follow_accepted_chain(saved,field,value):
    with pytest.raises(ValueError):verify_rows(saved,lambda rows:rows[1].__setitem__(field,value))

def test_no_unsolicited_third_tail(saved):
    def mutate(rows):
        row=deepcopy(rows[1]);row['sequence']=2;row['previous_sha256']=c.digest(rows[1]);rows.append(row)
    with pytest.raises(ValueError):verify_rows(saved,mutate)

@pytest.mark.parametrize('field,value',[
 ('accepted_events',2),('events',1),('partial_row_bytes',1),('gzip_complete',True),
 ('summary_present',True),('failed_request_preserved',False),
 ('failed_tail_is_not_an_accepted_decision',False),('lossless',False),
])
def test_correction_does_not_accept_or_hide_tail(saved,field,value):
    f=verify_rows(saved);f[field]=value
    with pytest.raises(ValueError):a.validate_forensic_boundary(f,1,0)

def test_other_lanes_cannot_gain_a_tail(saved):
    f=verify_rows(saved)
    for lane in (1,2,3):
        with pytest.raises(ValueError):a.validate_forensic_boundary(f,1,lane)

def test_lane0_tail_cannot_silently_disappear(saved):
    f=verify_rows(saved);f['failed_tail_events']=[];f['events']=1
    with pytest.raises(ValueError):a.validate_forensic_boundary(f,1,0)

def test_other_lanes_retain_strict_empty_tail(saved):
    f=verify_rows(saved);f['failed_tail_events']=[];f['events']=1
    for lane in (1,2,3):a.validate_forensic_boundary(f,1,lane)
