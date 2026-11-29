"""Actual saved-only worker exits must match exact published audit capsules.

The real compact receipts are read once; counterexamples alter only copies in
memory. No process is launched and no original file is changed or rehashed.
"""
from copy import deepcopy
import pytest
from tools.splendorust_live4096_resume3_20261123 import common as c, recovery_preparation as p, saved_job_exit as m


@pytest.fixture(scope='module')
def saved():
    recovery=p.evidence_bindings(require_services=True)
    tail=c.read(c.resolve(recovery['tail_audit']))
    keys=['checkpoint_execution','checkpoint_process','checkpoint_request','checkpoint_reuse',
          'preservation_execution','preservation_process','preservation_request','preservation',
          'tail_execution','tail_workers_exit']
    items=[recovery[key] for key in keys]+tail['lane_proofs']
    docs={item['path']:c.read(c.resolve(item)) for item in items}
    return recovery,tail,docs


@pytest.fixture
def copied(saved,monkeypatch):
    recovery,tail,docs=deepcopy(saved)
    monkeypatch.setattr(m,'bound',lambda item,boundary:deepcopy(docs[item['path']]))
    monkeypatch.setattr(c,'exact_alive',lambda identity:False)
    return recovery,tail,docs


def document(copied,key):
    recovery,tail,docs=copied
    return docs[recovery[key]['path']]


def test_real_saved_audits_have_confirmed_actual_exits(saved):
    recovery,tail,_=saved
    proof=m.verify(recovery,tail)
    assert proof['status']=='passed' and proof['actual_exits_zero'] is True
    assert proof['models']==proof['games']==0 and len(proof['tail_identities'])==4


@pytest.mark.parametrize('job',['checkpoint','preservation'])
@pytest.mark.parametrize('field,value',[('status','failed'),('exit_code',1),('exit_code',False),
    ('actual_exit_confirmed',False),('models',1),('games',1)])
def test_failed_or_unconfirmed_worker_cannot_supply_accepted_capsule(copied,job,field,value):
    document(copied,job+'_execution')[field]=value
    with pytest.raises(ValueError):m.verify(copied[0],copied[1])


@pytest.mark.parametrize('job',['checkpoint','preservation'])
@pytest.mark.parametrize('change',['identity','wrong_module','different_output','different_request_command','deadline'])
def test_execution_must_belong_to_exact_frozen_command_output_and_identity(copied,job,change):
    process=document(copied,job+'_process');request=document(copied,job+'_request')
    if change=='identity':process['identity']['created']+=1
    if change=='wrong_module':process['command'][4]=request['command'][4]=c.PACKAGE+'.fixture'
    if change=='different_output':process['command'][6]=request['command'][6]=str(c.PREP/'unrelated-output')
    if change=='different_request_command':request['command'][0]='different-python.exe'
    if change=='deadline':request['original_total_utc_deadline']+=1
    with pytest.raises(ValueError):m.verify(copied[0],copied[1])


@pytest.mark.parametrize('job',['checkpoint','preservation'])
def test_each_exact_worker_must_currently_be_absent(copied,monkeypatch,job):
    identity=document(copied,job+'_execution')['identity']
    monkeypatch.setattr(c,'exact_alive',lambda observed:observed==identity)
    with pytest.raises(ValueError):m.verify(copied[0],copied[1])


def test_checkpoint_source_must_match_actual_capsule(copied):
    document(copied,'checkpoint_reuse')['source']['sha256']='0'*64
    with pytest.raises(ValueError):m.verify(copied[0],copied[1])


@pytest.mark.parametrize('job,field',[('checkpoint','source_unchanged'),('preservation','sources_unchanged')])
def test_source_change_during_saved_audit_rejects(copied,job,field):
    document(copied,job+'_execution')[field]=False
    with pytest.raises(ValueError):m.verify(copied[0],copied[1])


@pytest.mark.parametrize('offset',[8,10])
def test_preservation_consumes_exact_checkpoint_and_tail(copied,offset):
    for key in ('preservation_process','preservation_request'):
        document(copied,key)['command'][offset]=str(c.PREP/'wrong-result.json')
    with pytest.raises(ValueError):m.verify(copied[0],copied[1])


@pytest.mark.parametrize('change',['combined','workers_exit','wrapper_failed','workers_failed','missing_lane','duplicate_lane'])
def test_tail_wrapper_cannot_bless_different_or_incomplete_lanes(copied,change):
    wrapper=document(copied,'tail_execution');exits=document(copied,'tail_workers_exit')
    if change in ('combined','workers_exit'):wrapper[change]['sha256']='0'*64
    if change=='wrapper_failed':wrapper['status']='failed'
    if change=='workers_failed':exits['status']='failed'
    if change=='missing_lane':exits['workers'].pop()
    if change=='duplicate_lane':exits['workers'][1]=deepcopy(exits['workers'][0])
    with pytest.raises(ValueError):m.verify(copied[0],copied[1])


@pytest.mark.parametrize('lane',range(4))
@pytest.mark.parametrize('change',['nonzero_exit','boolean_exit','was_alive','wrong_birth','still_alive'])
def test_each_lane_requires_zero_exit_and_exact_absent_proof_identity(copied,monkeypatch,lane,change):
    worker=document(copied,'tail_workers_exit')['workers'][lane]
    if change=='nonzero_exit':worker['exit_code']=1
    if change=='boolean_exit':worker['exit_code']=False
    if change=='was_alive':worker['exact_alive']=True
    if change=='wrong_birth':worker['identity']['created']+=1
    if change=='still_alive':monkeypatch.setattr(c,'exact_alive',lambda identity:identity==worker['identity'])
    with pytest.raises(ValueError):m.verify(copied[0],copied[1])
