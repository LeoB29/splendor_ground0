"""A changed boundary, source, result or report identity cannot inherit a pass."""
from copy import deepcopy
from pathlib import Path
import sys
import pytest
from tools.splendorust_live4096_resume2_20261122 import statistical_reuse as r,common as c


@pytest.fixture(scope='module')
def valid():return r._evidence()


def test_actual_accepted_report_reused_without_monte_carlo(valid,monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('No new Monte Carlo or model work')
    monkeypatch.setattr(r.q,'qualify',forbidden)
    monkeypatch.setattr(r.q,'_simulate_null',forbidden)
    monkeypatch.setattr(r.q,'_simulate_power',forbidden)
    proof=r.verify_reuse(valid,valid['original_report'])
    assert proof['qualification_passed'] and proof['monte_carlo_paths_generated']==0
    assert proof['original_report']['sha256']==r.ORIGINAL_REPORT_SHA
    assert 'torch' not in sys.modules


def test_sequential_source_is_exact_and_statistics_changes_only_output_path(valid):
    old=(r.ORIGINAL_PACKAGE/'sequential.py').read_bytes();new=Path(r.s.__file__).read_bytes()
    oldq=(r.ORIGINAL_PACKAGE/'statistical_qualification.py').read_bytes();newq=Path(r.q.__file__).read_bytes()
    assert r.source_equivalence(old,new,oldq,newq)==valid['source_equivalence']
    assert r.q.OUT==c.PREP/'statistics'


@pytest.mark.parametrize('kind',['boundary','whitespace','statistics','old_destination','extra_substitution'])
def test_any_unapproved_source_change_fails(kind):
    old=b'OBF_CONSTANT=2.18\n';new=old
    oldq=r.OLD_OUTPUT+b'\nVARIANCE_FLOOR=.05\n';newq=oldq.replace(r.OLD_OUTPUT,r.NEW_OUTPUT)
    if kind=='boundary':new=old.replace(b'2.18',b'2.17')
    elif kind=='whitespace':new=old+b'\n'
    elif kind=='statistics':newq=newq.replace(b'.05',b'.04')
    elif kind=='old_destination':newq=oldq
    elif kind=='extra_substitution':oldq+=r.OLD_OUTPUT;newq=oldq.replace(r.OLD_OUTPUT,r.NEW_OUTPUT)
    with pytest.raises(ValueError):r.source_equivalence(old,new,oldq,newq)


@pytest.mark.parametrize('key,value',[
    ('original_report_relabelled',True),('configuration_sha256','0'*64),
    ('monte_carlo_paths_generated',1),('statistical_boundary_changed',True),
    ('inputs',[]),('saved_report_verification',{'status':'passed'}),
])
def test_changed_bridge_rejected(valid,key,value):
    changed=deepcopy(valid);changed[key]=value
    with pytest.raises(ValueError):r.verify_reuse(changed)


def test_different_statistics_report_cannot_be_substituted(valid):
    wrong=dict(valid['original_report'],sha256='0'*64)
    with pytest.raises(ValueError,match='original Monte Carlo report identity'):r.verify_reuse(valid,wrong)


def test_bound_bridge_roundtrip_and_tamper(valid,tmp_path,monkeypatch):
    monkeypatch.setattr(c,'PREP',tmp_path)
    item=c.save(tmp_path/'bridge.json',valid)
    assert r.verify_reuse(item)['qualification_passed']
    c.resolve(item).write_text('{}')
    with pytest.raises(ValueError,match='Changed bound input'):r.verify_reuse(item)


def test_old_source_report_and_freeze_hashes_are_mandatory(monkeypatch):
    monkeypatch.setattr(r,'ORIGINAL_FREEZE_SHA','0'*64)
    with pytest.raises(ValueError,match='immutable accepted'):r._evidence()


def test_prepare_refuses_after_freeze(tmp_path,monkeypatch):
    path=tmp_path/'freeze.json';path.write_text('{}')
    monkeypatch.setattr(c,'QUAL_PLAN',path)
    with pytest.raises(ValueError,match='before v2 freeze'):r.prepare()
