"""Admission failures must occur before process/model creation."""
from pathlib import Path
from types import SimpleNamespace
import time
import pytest
from . import runtime as r

def test_old_run_namespace_is_never_writable():
    with pytest.raises(ValueError,match='old experiments'):
        r.location(r.ROOT/'outputs/splendorust_live4096_resume2_20261122_01')

def test_expired_original_budget_rejects_before_spawn(monkeypatch,tmp_path):
    plan={'scope':{'model_deadline_utc':time.time()-1,'total_deadline_utc':time.time()+100}}
    fake=SimpleNamespace(meta_snapshot=lambda:dict(epoch=0,phase='RUNNING'))
    monkeypatch.setattr(r,'load_run',lambda root:(tmp_path,plan,fake))
    monkeypatch.setattr(r.mp,'get_context',lambda *a:pytest.fail('An expired run spawned a process'))
    with pytest.raises(TimeoutError,match='before spawn'):r.run_epoch(tmp_path)
    assert not list(tmp_path.iterdir())

def test_resume_requires_explicit_instruction(monkeypatch):
    monkeypatch.setattr(r,'load_run',lambda *a:pytest.fail('Unauthorized resume inspected/mutated a run'))
    with pytest.raises(ValueError,match='Explicit resume'):r.resume_run('unused',handoff_id='x',explicit_resume=False)

def test_publication_repair_never_replaces_different_evidence(tmp_path):
    path=tmp_path/'existing.json';path.write_bytes(b'{"unchanged":true}\n')
    with pytest.raises(ValueError,match='Existing publication differs'):r.save_once(path,{'unchanged':False})
    assert path.read_bytes()==b'{"unchanged":true}\n'

def test_total_verification_deadline_is_not_reset():
    with pytest.raises(TimeoutError,match='no extension'):r.require_total_time({'scope':{'total_deadline_utc':time.time()-1}})

def test_duplicate_resume_rejected_before_hashing_or_model_start(monkeypatch,tmp_path):
    coord=SimpleNamespace(meta_snapshot=lambda:dict(epoch=1,phase='RUNNING'))
    monkeypatch.setattr(r,'load_run',lambda *a,**kw:(tmp_path,{},coord))
    monkeypatch.setattr(r,'fast_verify',lambda *a,**kw:pytest.fail('Duplicate resume performed expensive checks'))
    with pytest.raises(ValueError,match='no duplicate successor'):
        r.resume_run(tmp_path,handoff_id='duplicate',explicit_resume=True)

def test_missing_checkpoint_seal_rejected_deliberately(monkeypatch,tmp_path):
    coord=SimpleNamespace(read_checkpoint_seal=lambda epoch:None)
    plan={'scope':{'total_deadline_utc':time.time()+60}}
    monkeypatch.setattr(r,'load_run',lambda *a,**kw:(tmp_path,plan,coord))
    with pytest.raises(ValueError,match='No verified checkpoint'):
        r.fast_verify(tmp_path,expected_epoch=1)
