"""Saved startup failure and synthetic ownership protocol; no model processes."""
from copy import deepcopy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import pytest

from tools.splendorust_cycle2_collection_20261125_v2 import adapters,common as c,service
from tools.splendorust_selfplay_pilot_resume2_20261103.data import build_qualification_cases
from tools.splendorust_selfplay_pilot_budget_20261102 import capture_adapter


@pytest.fixture
def workspace(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'ROOT',tmp_path);monkeypatch.setattr(c,'PREP',tmp_path/'outputs/prep')
    monkeypatch.setattr(c,'OUT',tmp_path/'outputs/out');c.OUT.mkdir(parents=True)
    return c.OUT


def test_saved_failure_is_exact_late_encoder_refusal():
    path=Path(__file__).resolve().parents[3]/'outputs/splendorust_cycle2_preparation_20261125_01/collection/actual_qualification01/phases/counterexamples/worker/r0_capture/failure.json'
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='d7d8b796e6b534cc2026e7cbd2cc079780e29a4be6b24605d8e504002a298ef3'
    import json
    failure=json.loads(raw)
    assert failure['partial_inference_callbacks']==[]
    assert 'qualify_runtime' in failure['error'] and failure['error'].endswith(
        'ValueError: SELFPLAY_CAPTURE: No neural encoding after late fallback threshold\n')
    case=next(x for x in build_qualification_cases()['cases'] if x['id']=='turn124')
    with pytest.raises(ValueError,match='No neural encoding after late fallback threshold'):
        capture_adapter.public_root_tokens(case['observer'])
    tokens,proof=adapters.runtime_case_input(case)
    assert tokens is None and proof['status']=='passed_expected_encoder_refusal' and proof['neural_calls']==0


def test_all_fifteen_startup_cases_and_sixteen_actual_cases_retained():
    cases=build_qualification_cases();neural=[];rejected=[]
    for case in cases['cases']:
        tokens,proof=adapters.runtime_case_input(case)
        if proof is None:
            assert len(tokens)==1488;neural.append(case['id'])
        else:rejected.append(proof['case_id'])
    assert len(neural)==14 and 'turn123' in neural and rejected==['turn124']
    # The complete decision/loader routine is byte-identical to the frozen version.
    import inspect
    from tools.splendorust_cycle2_collection_20261125 import qualification as original
    from tools.splendorust_cycle2_collection_20261125_v2 import qualification as current
    assert inspect.getsource(current)==inspect.getsource(original)
    assert len(cases['cases']+[cases['private_variant']])==16


@pytest.mark.parametrize('change',('id','turn','wrong_error','unexpected_acceptance'))
def test_refusal_is_exact_not_a_skip_by_error(change,monkeypatch):
    case=deepcopy(next(x for x in build_qualification_cases()['cases'] if x['id']=='turn124'))
    if change=='id':case['id']='other'
    elif change=='turn':case['observer']['observation']['turn_index']=125
    elif change=='wrong_error':
        def bad(_):raise ValueError('different invalid observation')
        monkeypatch.setattr(capture_adapter,'public_root_tokens',bad)
    else:monkeypatch.setattr(capture_adapter,'public_root_tokens',lambda _: [0.]*1488)
    with pytest.raises(ValueError):adapters.runtime_case_input(case)


def test_full_runtime_checker_never_infers_late_fixture(workspace,monkeypatch):
    from tools.external_strength_screen_20261018_02 import bridge
    from tools.external_strength_screen_20261018 import rules
    cards=[]
    for name in bridge.RUST_CARD_IDS:
        card=rules.corrected_cards_by_id()[name]
        cards.append(dict(tier=card.tier-1,bonus=bridge.COLORS.index(card.bonus_color),points=card.points,
            cost=[card.cost.get(x,0) for x in bridge.COLORS]))
    nobles=[[rules.corrected_nobles_by_id()[name].requirement.get(x,0) for x in bridge.COLORS] for name in bridge.RUST_NOBLE_IDS]
    parity=[];inference=[]
    def exchange(request):
        if request['op']=='catalogue':return dict(cards=cards,nobles=nobles)
        assert request['op']=='parity';parity.append(request);return dict(max_abs_delta=0.)
    def infer(adapter,tokens,batch):
        assert batch==1 and len(tokens)==1488;inference.append(tokens);return [[0.]*83]
    monkeypatch.setattr(adapters.Opponent,'_infer',infer)
    adapter=SimpleNamespace(exchange=exchange,forward=SimpleNamespace(infer=infer))
    binary=workspace/'state.bin';binary.write_bytes(b'synthetic state binding')
    item=adapters.qualify_runtime(adapter,dict(checkpoint=c.artifact(binary)),workspace,lambda:None)
    proof=c.read_artifact(item)
    assert proof['neural_cases']==14 and proof['expected_encoder_refusals']==1
    assert len(proof['cases'])==15 and len(inference)==28 and len(parity)==14


def announcement():
    own=dict(pid=10,created=1.);native=dict(pid=11,created=2.)
    start=service.startup_request(own,'r0_capture',dict(teacher='bound'),dict(model_deadline_utc=100.,total_deadline_utc=200.))
    return start,dict(status='native_started',identity=own,native=[native],backend='r0_capture',startup_sha256=c.digest(start))


class Custody:
    def __init__(self,allowed):
        self.allowed=allowed;self.calls=[]
        self.retained={str(i):dict(proof=dict(identity=x,synthetic=True)) for i,x in enumerate(allowed)}
    def verify_declared(self,values):
        self.calls.append(values)
        if values!=self.allowed:raise ValueError('Not exact kernel-retained identities')


def test_ack_follows_exact_retained_job_verification(workspace):
    start,note=announcement();custody=Custody([note['identity'],*note['native']])
    ack=service.retain_startup_native(note,start,custody,workspace)
    assert custody.calls==[[note['identity'],*note['native']]]
    assert ack==service.native_acknowledgement(note)
    proof=c.read(workspace/'native_owned.json')
    assert proof['acknowledgement']==ack and len(proof['job_membership_observations'])==2


@pytest.mark.parametrize('change',('service_pid','service_birth','native_birth','backend','request','extra_native','unretained'))
def test_wrong_or_unowned_startup_cannot_acknowledge(workspace,change):
    start,note=announcement();custody=Custody(deepcopy([note['identity'],*note['native']]))
    note=deepcopy(note)
    if change=='service_pid':note['identity']['pid']+=1
    elif change=='service_birth':note['identity']['created']+=1
    elif change=='native_birth':note['native'][0]['created']+=1
    elif change=='backend':note['backend']='r0_reference'
    elif change=='request':note['startup_sha256']='f'*64
    elif change=='extra_native':note['native'].append(dict(pid=12,created=3.))
    else:custody.allowed=[]
    with pytest.raises(ValueError):service.retain_startup_native(note,start,custody,workspace)
    assert not (workspace/'native_owned.json').exists()


@pytest.mark.parametrize('cleanup_fails',(False,True))
def test_primary_and_cleanup_failures_both_preserved(workspace,cleanup_fails):
    failure=c.save(workspace/'failure.json',dict(error='exact child primary'))
    calls=[]
    def abort():
        calls.append(True)
        if cleanup_fails:raise RuntimeError('untracked member remains a failed proof')
    subject=SimpleNamespace(folder=workspace,abort=abort,startup=announcement()[0])
    item=service.preserve_startup_failure(subject,'original EOF traceback')
    proof=c.read_artifact(item)
    assert calls==[True] and proof['primary_error']=='original EOF traceback' and proof['service_failure']==failure
    assert proof['clean_startup_claimed'] is False
    assert ('untracked member' in (proof['cleanup_error'] or ''))==cleanup_fails


@pytest.mark.parametrize('change',('none','native','service','backend','missing_announcement'))
def test_readiness_cannot_replace_retained_native(change):
    start,note=announcement()
    ready=dict(status='ready',identity=deepcopy(note['identity']),backend=note['backend'],native=deepcopy(note['native']))
    if change=='native':ready['native'][0]['created']+=1
    elif change=='service':ready['identity']['created']+=1
    elif change=='backend':ready['backend']='r0_reference'
    elif change=='missing_announcement':note=None
    if change=='none':service.validate_startup_ready(ready,start,note)
    else:
        with pytest.raises(ValueError):service.validate_startup_ready(ready,start,note)


def test_model_and_scientific_functions_remain_identical():
    import inspect
    from tools.splendorust_cycle2_collection_20261125 import adapters as original
    for name in ('__init__','boundary','_infer','_begin','choose','_choose_admitted'):
        assert inspect.getsource(getattr(adapters.Teacher,name))==inspect.getsource(getattr(original.Teacher,name))
    assert inspect.getsource(adapters.bound_graph)==inspect.getsource(original.bound_graph)
    assert adapters.source_equivalence()['status']=='source_equivalence_passed'
