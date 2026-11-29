"""Model-free rejection tests for the new three-model execution route."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import sys

import pytest
from tools.splendorust_live4096_resume2_20261122 import checkpoint as cp,common as c
from tools.splendorust_live4096_resume2_20261122.live import adapters as a


def test_fixed_checkpoint_metadata_rejects_wrong_training_identity():
    metadata=c.read(c.resolve(cp.source_descriptor('larger_r0')))['metadata']
    cp._identity(metadata,'larger_r0')
    for key,value in [('checkpoint_step',1782),('source_training_games',1024),('last_batch_size',32),
                      ('ruleset_id','historical'),('checkpoint_selection',True),('fit_id','control_r0'),
                      ('weights_sha256',cp.WEIGHTS['larger_r1'])]:
        changed=deepcopy(metadata);changed[key]=value
        with pytest.raises(ValueError):cp._identity(changed,'larger_r0')


def test_all_three_sources_authenticate_without_torch():
    assert 'torch' not in sys.modules
    for model_id in c.MODEL_IDS:
        manifest,entries,raw=cp.source_model_bytes(model_id)
        assert len(entries)==81 and len(raw)==81
        assert cp._hashes(entries,raw)['all']==cp.WEIGHTS[model_id]
        assert manifest['metadata']['weights_sha256']==cp.WEIGHTS[model_id]
    assert 'torch' not in sys.modules


def test_binary_exact_offsets_hash_length_and_finiteness(tmp_path):
    raw=struct.pack('<2f',1.0,-0.0);path=tmp_path/'state.bin'
    entry=dict(name='x',shape=[2],dtype='torch.float32',numel=2,bytes=8,
        sha256=hashlib.sha256(raw).hexdigest(),offset=8)
    path.write_bytes(cp.MAGIC+raw)
    assert cp._binary_bytes(path,[entry])=={'x':raw}
    for content,descriptor in [(cp.MAGIC+raw+b'x',entry),(cp.MAGIC+raw[:-1],entry),
                              (cp.MAGIC+raw,{**entry,'offset':9}),
                              (cp.MAGIC+raw,{**entry,'sha256':'0'*64})]:
        path.write_bytes(content)
        with pytest.raises(ValueError):cp._binary_bytes(path,[descriptor])
    with pytest.raises(ValueError):cp._finite(struct.pack('<f',float('nan')))
    with pytest.raises(ValueError):cp._finite(struct.pack('<f',float('inf')))


def test_wrong_model_never_dispatches():
    context=dict(models={'parent':{}},request_started=None)
    for request in ({},{'model_id':'larger_r2'},{'model_id':None}):
        with pytest.raises(ValueError):a.ordinary(context,request)


def test_lossless_envelope_rejects_altered_or_incomplete_evidence():
    payload=dict(model_id='larger_r0',weights_sha256=cp.WEIGHTS['larger_r0'],
        scientific=[-0.0,1.0,2.5],nested={'all_phases':[1,2,3]})
    packed=a.pack_result(payload);assert a.unpack_result(packed)==payload
    for key,value in [('raw_bytes',True),('raw_sha256','0'*64),('compressed_sha256','1'*64),
                      ('schema','old'),('compressed_bytes',packed['compressed_bytes']+1)]:
        with pytest.raises(ValueError):a.unpack_result({**packed,key:value})


def test_graph_evidence_checks_independent_training_predictions(tmp_path):
    from tools.splendorust_inference_opt_20261025 import graph
    fixtures=[dict(fixture_id=str(i),batch=batch,tokens=[0.0]*(batch*31*48))
        for i,batch in enumerate([1]*7+[2]*2+[8]*2)]
    evidence=[];rows=[]
    for fixture in fixtures:
        outputs=[[0.0]*83 for _ in range(fixture['batch'])]
        row=graph.compare_outputs(fixture,outputs,outputs);rows.append(row)
        evidence.append(dict(fixture_id=fixture['fixture_id'],batch=fixture['batch'],eager_outputs=outputs,
            candidate_outputs=outputs,direct_training_outputs=outputs,comparison=row,direct_training_comparison=row))
    summary=dict(model_id='parent',weights_sha256=cp.WEIGHTS['parent'],fixtures_count=11,passed=True,
        status='passed',rows=rows,direct_training_exact=True,fixture_payload_sha256=c.digest(fixtures))
    packet=dict(fixtures=fixtures,evidence=evidence,summary=summary);path=tmp_path/'parity.json'
    path.write_text(c.canonical(packet));assert a.verify_graph_evidence(path,fixtures,model_id='parent')==summary
    changed=deepcopy(packet);changed['evidence'][0]['direct_training_outputs'][0][0]=1.0
    path.write_text(c.canonical(changed))
    with pytest.raises(ValueError):a.verify_graph_evidence(path,fixtures,model_id='parent')
    path.write_text(c.canonical(packet))
    with pytest.raises(ValueError):a.verify_graph_evidence(path,fixtures,model_id='larger_r0')


def test_no_unaccepted_pilot_import_or_runtime_source_rechecks():
    package=Path(cp.__file__).parent
    for path in (package/'checkpoint.py',package/'live/adapters.py',package/'live/service.py'):
        source=path.read_text()
        assert 'splendorust_parallel_throughput' not in source
    service=(package/'live/service.py').read_text()
    assert service.count('sources=verify_runtime_sources()')==1
    assert "'LIVE4096_PLAN_PATH' in os.environ" in service


def test_native_parity_uses_selected_state_and_normal_search_is_unchanged(monkeypatch,tmp_path):
    calls=[];events=[]
    monkeypatch.setattr(a.inherited.ResearchOpponent,'exchange',lambda self,request:(calls.append(request) or {'ok':True}))
    opponent=object.__new__(a.ModelOpponent)
    request=dict(op='select',seed=4)
    assert opponent.exchange(request)=={'ok':True} and calls[-1] is request
    parity=dict(op='parity',model_bin=str(cp.parent_export.MODEL_BIN),seed=7)
    with pytest.raises(ValueError):opponent.exchange(parity)
    state=tmp_path/'model.bin';state.write_bytes(b'123')
    opponent.parity_binding=dict(model_id='larger_r0',checkpoint=c.artifact(state),
        metadata=dict(weights_sha256=cp.WEIGHTS['larger_r0']))
    opponent.parity_evidence=events.append
    assert opponent.exchange(parity)=={'ok':True}
    assert calls[-1]==dict(parity,model_bin=str(state.resolve()))
    assert events[-1]['model_id']=='larger_r0' and events[-1]['actual_model_bin']==str(state.resolve())
    assert events[-1]['weights_sha256']==cp.WEIGHTS['larger_r0']
    with pytest.raises(ValueError):opponent.exchange(dict(parity,model_bin=str(tmp_path/'unbound.bin')))
