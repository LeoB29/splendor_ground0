"""Real process races and saved-boundary counterexamples; no game models."""
from copy import deepcopy
import json
import multiprocessing as mp
import os
import sqlite3
import time
import pytest
from tools.splendorust_future_pause_20261122 import coordinator as c


def initial(lanes=1):
    return {i:dict(game_id=f'game{i}',next_ply=0,state={'move':0,'lane':i},lease={'seed':i,'fixed':True}) for i in range(lanes)}


def make(path,lanes=1,seal=False):
    return c.Coordinator.create(path,lanes=initial(lanes),model_deadline_utc=time.time()+600,
        total_deadline_utc=time.time()+900,provenance={'rules':'corrected_fixture','players':'fixed','require_semantic_seal':seal})


def dispatch(co,lane=0):
    row=co.lane_snapshot(lane)
    return co.try_dispatch(lane,epoch=row['epoch'],game_id=row['game_id'],ply=row['next_ply'],
        before_sha256=row['state_sha256'],owner={'pid':os.getpid(),'created':1.0})


def source(label):return dict(path=label,bytes=10,sha256=c.digest({'source':label}))


def receipt(token):
    now=c.clock();sha=c.digest({'answer':token['ply']})
    return dict(token_id=token['token_id'],status='ok',accepted=True,received_utc=now['utc'],
        received_monotonic=now['monotonic'],response_sha256=sha,source=source('response'))


def complete(co,token,terminal=False):
    r=receipt(token);binding=co.record_response(token['token_id'],response_sha256=r['response_sha256'],receipt=r)
    state={'move':token['ply']+1,'lane':token['lane']}
    transition=dict(token_id=token['token_id'],before_sha256=token['before_sha256'],after_sha256=c.digest(state),
        response_sha256=r['response_sha256'],next_ply=token['ply']+1,source=source('transition'))
    return co.commit_transition(token['token_id'],receipt_sha256=binding['sha256'],state=state,
        transition=transition,terminal=terminal)


def drain(co):
    co.request_pause('pause','test explicit pause')
    for row in co.snapshot()['lanes'].values():
        cp=co.checkpoint_lane(row['lane'],epoch=row['epoch'],expected_head=row['head'],custody={'owner':'test','no_service_started':True})
        co.acknowledge_cleanup(row['lane'],epoch=row['epoch'],checkpoint_sha256=cp['sha256'],cleanup_receipt=dict(
            status='passed',actual_exit_confirmed=True,all_identities_absent=True,identities=[],exit_codes=[],
            cleanup_errors=[],no_service_started=True))
    return co.finalize_pause()


def _race(path,start,out,mode,lane=0,checkpoint=None):
    try:
        co=c.Coordinator(path);start.wait(10)
        if mode=='pause':value=co.request_pause('race','simultaneous pause')
        elif mode=='resume':value=co.resume(checkpoint_id=checkpoint['checkpoint_id'],checkpoint_sha256=checkpoint['checkpoint_sha256'],
            handoff_id=f'process-{os.getpid()}',requester={'explicit_resume':True,'fixture':True})
        else:value=dispatch(co,lane)
        out.put(('ok',mode,lane,value))
    except Exception as error:out.put(('rejected',mode,lane,str(error)))


def race_processes(path,jobs,checkpoint=None):
    ctx=mp.get_context('spawn');start=ctx.Event();out=ctx.Queue()
    procs=[ctx.Process(target=_race,args=(str(path),start,out,mode,lane,checkpoint)) for mode,lane in jobs]
    for p in procs:p.start()
    start.set();rows=[out.get(timeout=30) for _ in procs]
    for p in procs:p.join(10);assert p.exitcode==0
    out.close();out.join_thread();return rows


def test_actual_multiprocess_pause_linearizes_before_new_dispatches(tmp_path):
    path=tmp_path/'race.sqlite';co=make(path,4)
    results=race_processes(path,[('dispatch',i) for i in range(4)]+[('pause',0)])
    assert all(x[0]=='ok' for x in results)
    with sqlite3.connect(path) as db:events=[json.loads(x[0]) for x in db.execute('SELECT body FROM events ORDER BY seq')]
    pause=next(x['sequence'] for x in events if x['kind']=='pause_requested')
    assert all(x['sequence']<pause for x in events if x['kind']=='dispatch')
    assert co.snapshot()['meta']['phase']=='DRAINING'
    assert all(dispatch(co,i)['granted'] is False for i in range(4))
    assert co.verify_log()['events']==len(events)


def test_active_move_drains_without_changing_either_deadline(tmp_path):
    co=make(tmp_path/'db');token=dispatch(co);before=deepcopy(token)
    co.request_pause('pause','during active move')
    assert co.finalize_pause()['paused'] is False
    assert dispatch(co)['granted'] is False
    row=complete(co,token)
    saved=co.decision_snapshot(token['token_id'])
    for key in ('dispatch_utc','dispatch_monotonic','deadline_utc','deadline_monotonic'):
        assert saved[key]==before[key]
    assert row['next_ply']==1
    cp=drain(co);assert cp['paused'] is True


def test_resume_preserves_next_ply_full_state_lease_and_original_cutoffs(tmp_path):
    path=tmp_path/'db';co=make(path);complete(co,dispatch(co));before=co.lane_snapshot(0);meta=co.snapshot()['meta'];cp=drain(co)
    reopened=c.Coordinator(path)
    resumed=reopened.resume(checkpoint_id=cp['checkpoint_id'],checkpoint_sha256=cp['checkpoint_sha256'],handoff_id='one',requester={'explicit_resume':True})
    after=reopened.lane_snapshot(0)
    for key in ('state','state_sha256','game_id','next_ply','lease','head'):assert after[key]==before[key]
    assert after['epoch']==resumed['epoch']==1
    assert resumed['original_model_deadline_utc']==meta['model_deadline_utc']
    assert resumed['original_total_deadline_utc']==meta['total_deadline_utc']
    assert reopened.snapshot()['meta']['model_deadline_monotonic']<=meta['model_deadline_monotonic']
    assert dispatch(reopened)['ply']==1


def test_real_process_resume_handoff_has_one_consumer(tmp_path):
    path=tmp_path/'db';co=make(path);cp=drain(co)
    rows=race_processes(path,[('resume',0),('resume',0)],cp)
    assert [x[0] for x in rows].count('ok')==1
    assert [x[0] for x in rows].count('rejected')==1
    assert co.snapshot()['meta']['epoch']==1


def test_response_without_transition_is_durable_and_cannot_be_retried(tmp_path):
    path=tmp_path/'db';co=make(path);token=dispatch(co);r=receipt(token)
    bound=co.record_response(token['token_id'],response_sha256=r['response_sha256'],receipt=r)
    restarted=c.Coordinator(path)
    with pytest.raises(ValueError):dispatch(restarted)
    restarted.request_pause('pause','controller lost after durable response')
    assert restarted.finalize_pause()['paused'] is False
    assert restarted.decision_snapshot(token['token_id'])['response']['sha256']==bound['sha256']
    with pytest.raises(ValueError):restarted.record_response(token['token_id'],response_sha256=r['response_sha256'],receipt=r)


@pytest.mark.parametrize('method',['mark_unknown','mark_failed'])
def test_failed_or_unknown_decision_blocks_clean_resume(tmp_path,method):
    co=make(tmp_path/'db');token=dispatch(co);getattr(co,method)(token['token_id'],{'saved_failure':'preserved'})
    assert co.request_pause('pause','stop')['phase']=='BLOCKED'
    assert dispatch(co)['granted'] is False
    with pytest.raises(ValueError):co.finalize_pause()
    with pytest.raises(ValueError):co.resume(checkpoint_id='missing',checkpoint_sha256='0'*64,handoff_id='retry',requester={'explicit_resume':True})


@pytest.mark.parametrize('change',[('accepted',False),('token_id','other'),('response_sha256','0'*64)])
def test_response_cannot_change_acceptance_or_custody(tmp_path,change):
    co=make(tmp_path/'db');token=dispatch(co);r=receipt(token);sha=r['response_sha256'];r[change[0]]=change[1]
    with pytest.raises(ValueError):co.record_response(token['token_id'],response_sha256=sha,receipt=r)
    assert co.decision_snapshot(token['token_id'])['status']=='ACTIVE'


def test_late_response_cannot_get_a_fresh_clock(tmp_path):
    co=make(tmp_path/'db');token=dispatch(co);r=receipt(token)
    r.update(received_utc=token['deadline_utc']+1,received_monotonic=token['deadline_monotonic']+1)
    with pytest.raises(ValueError):co.record_response(token['token_id'],response_sha256=r['response_sha256'],receipt=r)


def test_transition_must_bind_exact_received_result_and_next_state(tmp_path):
    co=make(tmp_path/'db');token=dispatch(co);r=receipt(token);binding=co.record_response(token['token_id'],response_sha256=r['response_sha256'],receipt=r)
    state={'move':1};t=dict(token_id=token['token_id'],before_sha256=token['before_sha256'],after_sha256=c.digest(state),
        response_sha256='0'*64,next_ply=1,source=source('transition'))
    with pytest.raises(ValueError):co.commit_transition(token['token_id'],receipt_sha256=binding['sha256'],state=state,transition=t)
    assert co.lane_snapshot(0)['next_ply']==0


def test_checkpoint_requires_accepted_transition_and_cleanup(tmp_path):
    co=make(tmp_path/'db');row=co.lane_snapshot(0);token=dispatch(co);co.request_pause('pause','test')
    with pytest.raises(ValueError):co.checkpoint_lane(0,epoch=0,expected_head=row['head'],custody={'test':True})
    row=complete(co,token);cp=co.checkpoint_lane(0,epoch=0,expected_head=row['head'],custody={'test':True})
    assert co.finalize_pause()['paused'] is False
    with pytest.raises(ValueError):co.acknowledge_cleanup(0,epoch=0,checkpoint_sha256=cp['sha256'],cleanup_receipt=dict(
        status='passed',actual_exit_confirmed=False,all_identities_absent=False,identities=[dict(pid=1,created=1.0)],exit_codes=[0],cleanup_errors=[]))


def test_pause_gates_new_game_leases_and_no_reclaim(tmp_path):
    co=make(tmp_path/'db');complete(co,dispatch(co),terminal=True);co.request_pause('pause','between games')
    assert co.claim_game(0,epoch=0,game_id='next',state={'move':0},lease={'seed':2})['granted'] is False
    cp=drain(co);co.resume(checkpoint_id=cp['checkpoint_id'],checkpoint_sha256=cp['checkpoint_sha256'],handoff_id='h',requester={'explicit_resume':True})
    with pytest.raises(ValueError):co.claim_game(0,epoch=1,game_id='game0',state={'move':0},lease={'seed':0})
    assert co.claim_game(0,epoch=1,game_id='next',state={'move':0},lease={'seed':2})['granted'] is True


def test_stale_epoch_and_unapproved_resume_are_rejected(tmp_path):
    co=make(tmp_path/'db');cp=drain(co)
    with pytest.raises(ValueError):co.resume(checkpoint_id=cp['checkpoint_id'],checkpoint_sha256=cp['checkpoint_sha256'],handoff_id='h',requester={})
    co.resume(checkpoint_id=cp['checkpoint_id'],checkpoint_sha256=cp['checkpoint_sha256'],handoff_id='h',requester={'explicit_resume':True})
    row=co.lane_snapshot(0)
    with pytest.raises(ValueError):co.try_dispatch(0,epoch=0,game_id=row['game_id'],ply=row['next_ply'],before_sha256=row['state_sha256'],owner={'pid':1})


def test_deadline_forfeit_consumes_decision_without_retry(tmp_path,monkeypatch):
    co=make(tmp_path/'db');token=dispatch(co);real=c.clock();later=dict(real,utc=token['dispatch_utc']+121,monotonic=token['dispatch_monotonic']+121)
    monkeypatch.setattr(c,'clock',lambda:later)
    r=dict(token_id=token['token_id'],kind='external_deadline',status='timeout',accepted=False,deadline_proved=True,
        observed_utc=later['utc'],observed_monotonic=later['monotonic'],source=source('timeout'))
    row=co.record_forfeit(token['token_id'],receipt=r,outcome={'reason':'timeout_forfeit','no_retry':True})
    assert row['next_ply']==1 and row['terminal'] is True and row['active_token'] is None
    assert co.decision_snapshot(token['token_id'])['status']=='COMMITTED_FORFEIT'
    with pytest.raises(ValueError):dispatch(co)
    assert drain(co)['paused'] is True


def test_early_technical_error_cannot_be_mislabeled_timeout(tmp_path):
    co=make(tmp_path/'db');token=dispatch(co);now=c.clock()
    r=dict(token_id=token['token_id'],kind='external_deadline',status='timeout',accepted=False,deadline_proved=True,
        observed_utc=now['utc'],observed_monotonic=now['monotonic'],source=source('early-error'))
    with pytest.raises(ValueError):co.record_forfeit(token['token_id'],receipt=r,outcome={'reason':'timeout_forfeit','no_retry':True})


def test_clean_reboot_resume_maps_only_original_remaining_time(tmp_path,monkeypatch):
    co=make(tmp_path/'db');cp=drain(co);meta=co.snapshot()['meta'];paused=cp['body']['paused_clock']
    reboot=dict(utc=paused['utc']+30,monotonic=5.0,monotonic_ns=5000000000,boot_id='new-real-boot-fixture')
    monkeypatch.setattr(c,'clock',lambda:reboot)
    co.resume(checkpoint_id=cp['checkpoint_id'],checkpoint_sha256=cp['checkpoint_sha256'],handoff_id='reboot',requester={'explicit_resume':True})
    new=co.snapshot()['meta'];assert new['model_deadline_utc']==meta['model_deadline_utc']
    assert new['model_deadline_monotonic']==5+meta['model_deadline_utc']-reboot['utc']
    assert dispatch(co)['ply']==0


def test_expired_original_deadline_cannot_resume(tmp_path,monkeypatch):
    co=make(tmp_path/'db');cp=drain(co);meta=co.snapshot()['meta'];now=c.clock()
    monkeypatch.setattr(c,'clock',lambda:dict(now,utc=meta['model_deadline_utc']+1,monotonic=meta['model_deadline_monotonic']+1))
    with pytest.raises(ValueError):co.resume(checkpoint_id=cp['checkpoint_id'],checkpoint_sha256=cp['checkpoint_sha256'],handoff_id='late',requester={'explicit_resume':True})


def test_boot_change_cannot_finish_or_retry_active_decision(tmp_path,monkeypatch):
    co=make(tmp_path/'db');token=dispatch(co);now=c.clock()
    monkeypatch.setattr(c,'clock',lambda:dict(now,boot_id='different-boot'))
    assert dispatch(co)['granted'] is False
    r=receipt(token)
    with pytest.raises(ValueError):co.record_response(token['token_id'],response_sha256=r['response_sha256'],receipt=r)


@pytest.mark.parametrize('key',['model_deadline_utc','total_deadline_utc','decision_seconds',
    'internal_seconds','model_deadline_monotonic','provenance'])
def test_checkpoint_resume_rejects_changed_limits_or_provenance(tmp_path,key):
    path=tmp_path/'db';co=make(path);cp=drain(co)
    with sqlite3.connect(path) as db:
        meta=json.loads(db.execute('SELECT body FROM meta WHERE id=1').fetchone()[0])
        meta[key]={'other':'study'} if key=='provenance' else meta[key]+1
        db.execute('UPDATE meta SET body=? WHERE id=1',(c.canonical(meta),))
    with pytest.raises(ValueError,match='unchanged original clocks'):
        co.resume(checkpoint_id=cp['checkpoint_id'],checkpoint_sha256=cp['checkpoint_sha256'],handoff_id='tamper',requester={'explicit_resume':True})


def test_changed_checkpoint_lane_state_cannot_resume(tmp_path):
    path=tmp_path/'db';co=make(path);cp=drain(co)
    with sqlite3.connect(path) as db:
        row=json.loads(db.execute('SELECT body FROM lanes WHERE lane=?',('0',)).fetchone()[0])
        row['state']['move']=99
        db.execute('UPDATE lanes SET body=? WHERE lane=?',(c.canonical(row),'0'))
    with pytest.raises(ValueError,match='changed cursor'):
        co.resume(checkpoint_id=cp['checkpoint_id'],checkpoint_sha256=cp['checkpoint_sha256'],handoff_id='tamper',requester={'explicit_resume':True})


def anchor(cp,previous=None):
    return dict(epoch=cp['body']['epoch'],checkpoint_id=cp['checkpoint_id'],checkpoint_sha256=cp['checkpoint_sha256'],
        tip_sha256=c.digest({'tip':cp['checkpoint_id']}),previous_sha256=previous,capsule=source('capsule'),
        inventory=[source('immutable_evidence')],semantic_receipt=source('semantic'),archive_manifest=source('archive'))


def test_required_semantic_seal_and_explicit_verified_tip(tmp_path):
    co=make(tmp_path/'db',seal=True);cp=drain(co)
    args=dict(checkpoint_id=cp['checkpoint_id'],checkpoint_sha256=cp['checkpoint_sha256'],handoff_id='h',requester={'explicit_resume':True})
    with pytest.raises(ValueError,match='semantic seal'):co.resume(**args)
    sealed=co.seal_checkpoint(cp['checkpoint_id'],cp['checkpoint_sha256'],anchor(cp))
    assert co.read_checkpoint_seal(0)==sealed and co.read_checkpoint(cp['checkpoint_id'])==cp
    with pytest.raises(ValueError,match='exact semantic seal'):co.resume(**args)
    with pytest.raises(ValueError):co.resume(**args,seal_sha256='0'*64)
    assert co.resume(**args,seal_sha256=sealed['seal_sha256'])['epoch']==1
    assert co.read_checkpoint_seal(0)==sealed


def test_seal_is_immutable_and_previous_tip_cannot_be_skipped(tmp_path):
    co=make(tmp_path/'db',seal=True);cp=drain(co);a=anchor(cp)
    sealed=co.seal_checkpoint(cp['checkpoint_id'],cp['checkpoint_sha256'],a);events=co.verify_log()['events']
    assert co.seal_checkpoint(cp['checkpoint_id'],cp['checkpoint_sha256'],a)==sealed
    assert co.verify_log()['events']==events
    changed=deepcopy(a);changed['inventory']=[source('replaced')]
    with pytest.raises(ValueError,match='immutable'):co.seal_checkpoint(cp['checkpoint_id'],cp['checkpoint_sha256'],changed)
    co.resume(checkpoint_id=cp['checkpoint_id'],checkpoint_sha256=cp['checkpoint_sha256'],handoff_id='h0',requester={'explicit_resume':True},seal_sha256=sealed['seal_sha256'])
    cp1=drain(co)
    with pytest.raises(ValueError,match='preceding authoritative'):co.seal_checkpoint(cp1['checkpoint_id'],cp1['checkpoint_sha256'],anchor(cp1))
    sealed1=co.seal_checkpoint(cp1['checkpoint_id'],cp1['checkpoint_sha256'],anchor(cp1,a['tip_sha256']))
    assert sealed1['anchor']['previous_sha256']==co.read_checkpoint_seal(0)['anchor']['tip_sha256']


@pytest.mark.parametrize('field,value',[('epoch',1),('checkpoint_id','other'),('checkpoint_sha256','0'*64)])
def test_semantic_seal_cannot_bind_another_checkpoint(tmp_path,field,value):
    co=make(tmp_path/'db',seal=True);cp=drain(co);a=anchor(cp);a[field]=value
    with pytest.raises(ValueError):co.seal_checkpoint(cp['checkpoint_id'],cp['checkpoint_sha256'],a)


def make_forfeit(co,monkeypatch):
    token=dispatch(co);now=c.clock();later=dict(now,utc=token['dispatch_utc']+121,monotonic=token['dispatch_monotonic']+121)
    monkeypatch.setattr(c,'clock',lambda:later)
    r=dict(token_id=token['token_id'],kind='external_deadline',status='timeout',accepted=False,deadline_proved=True,
        observed_utc=later['utc'],observed_monotonic=later['monotonic'],source=source('deadline'))
    row=co.record_forfeit(token['token_id'],receipt=r,outcome={'reason':'timeout_forfeit','no_retry':True})
    co.request_pause('p','deadline game ended');cp=co.checkpoint_lane(0,epoch=0,expected_head=row['head'],custody={'saved':'service ownership'})
    cleanup=dict(status='passed_expected_deadline_retirement',actual_exit_confirmed=True,all_identities_absent=True,
        identities=[dict(pid=123,created=100.5)],exit_codes=[125],cleanup_errors=[],clean_exit_claimed=False,
        deadline_token_id=token['token_id'],deadline_receipt_sha256=c.digest(r))
    return token,cp,cleanup


def test_proved_deadline_retirement_keeps_actual_nonzero_exit(tmp_path,monkeypatch):
    co=make(tmp_path/'db');token,cp,cleanup=make_forfeit(co,monkeypatch)
    ack=co.acknowledge_cleanup(0,epoch=0,checkpoint_sha256=cp['sha256'],cleanup_receipt=cleanup)
    assert ack['receipt']['exit_codes']==[125] and ack['receipt']['clean_exit_claimed'] is False
    assert co.finalize_pause()['paused'] is True
    assert co.decision_snapshot(token['token_id'])['status']=='COMMITTED_FORFEIT'


@pytest.mark.parametrize('field,value',[('deadline_token_id','wrong'),('deadline_receipt_sha256','0'*64),
    ('clean_exit_claimed',True),('actual_exit_confirmed',False),('all_identities_absent',False)])
def test_deadline_cleanup_requires_exact_forfeit_and_actual_exit(tmp_path,monkeypatch,field,value):
    co=make(tmp_path/'db');_,cp,r=make_forfeit(co,monkeypatch);r[field]=value
    with pytest.raises(ValueError):co.acknowledge_cleanup(0,epoch=0,checkpoint_sha256=cp['sha256'],cleanup_receipt=r)


def test_unrelated_nonzero_exit_cannot_be_accepted_as_cleanup(tmp_path):
    co=make(tmp_path/'db');row=complete(co,dispatch(co),terminal=True);co.request_pause('p','done')
    cp=co.checkpoint_lane(0,epoch=0,expected_head=row['head'],custody={'test':True})
    r=dict(status='passed',actual_exit_confirmed=True,all_identities_absent=True,identities=[dict(pid=123,created=1.0)],exit_codes=[125],cleanup_errors=[])
    with pytest.raises(ValueError):co.acknowledge_cleanup(0,epoch=0,checkpoint_sha256=cp['sha256'],cleanup_receipt=r)
    r.update(status='passed_expected_deadline_retirement',clean_exit_claimed=False,deadline_token_id='invented',deadline_receipt_sha256='0'*64)
    with pytest.raises(ValueError):co.acknowledge_cleanup(0,epoch=0,checkpoint_sha256=cp['sha256'],cleanup_receipt=r)


def test_meta_snapshot_is_constant_size_control_view(tmp_path):
    co=make(tmp_path/'db');before=co.meta_snapshot();complete(co,dispatch(co))
    assert co.meta_snapshot()==before
    assert 'decisions' not in before and 'lanes' not in before


def test_prior_epoch_forfeit_cannot_excuse_new_nonzero_cleanup(tmp_path,monkeypatch):
    co=make(tmp_path/'db');_,cp,old_cleanup=make_forfeit(co,monkeypatch)
    co.acknowledge_cleanup(0,epoch=0,checkpoint_sha256=cp['sha256'],cleanup_receipt=old_cleanup)
    paused=co.finalize_pause()
    co.resume(checkpoint_id=paused['checkpoint_id'],checkpoint_sha256=paused['checkpoint_sha256'],handoff_id='next-epoch',requester={'explicit_resume':True})
    co.request_pause('p1','another service lifetime');row=co.lane_snapshot(0)
    current=co.checkpoint_lane(0,epoch=1,expected_head=row['head'],custody={'new_service':'different lifetime'})
    with pytest.raises(ValueError,match='already-proved unchanged deadline'):
        co.acknowledge_cleanup(0,epoch=1,checkpoint_sha256=current['sha256'],cleanup_receipt=old_cleanup)


def test_unicode_state_and_checkpoint_hashes_match_runtime_receipts(tmp_path):
    from tools.splendorust_future_pause_20261122.support import digest as runtime_digest
    lanes={0:dict(game_id='partie_é',next_ply=0,state={'mémoire':'réservée'},lease={'nom':'étude'})}
    co=c.Coordinator.create(tmp_path/'db',lanes=lanes,model_deadline_utc=time.time()+60,
        total_deadline_utc=time.time()+90,provenance={'étude':'apprentissage'})
    assert co.lane_snapshot(0)['state_sha256']==runtime_digest(lanes[0]['state'])
    co.request_pause('pause_é','Pause demandée après cette décision')
    cp=drain(co)
    assert cp['checkpoint_sha256']==runtime_digest(cp['body'])
