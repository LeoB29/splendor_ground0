"""Synthetic importer/source/schedule tests; no model constructors or games."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct

import pytest

from tools.splendorust_cycle2_live_20261125_v2 import common as c,checkpoint,source_bridge,schedule
from tools.splendorust_cycle2_training_20261125_v3 import common as tc,fit

REAL_ROOT=c.ROOT


@pytest.fixture
def workspace(tmp_path,monkeypatch):
    for module in (c,c.root,tc):monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setattr(c,'OUT',tmp_path/'outputs/splendorust_cycle2_live_20261125_01')
    monkeypatch.setattr(c,'PREP',tmp_path/'outputs/splendorust_cycle2_preparation_20261125_01/live')
    monkeypatch.setattr(c.root,'OUT',tmp_path/'outputs/splendorust_cycle2_20261125_01')
    monkeypatch.setattr(c.root,'PREP',tmp_path/'outputs/splendorust_cycle2_preparation_20261125_01')
    return c.PREP


def test_exact_preserved_adapter_source_bridge():
    proof=source_bridge.verify()
    assert proof['status']=='passed' and proof['models_executed']==0
    assert '_ordinary' in proof['unchanged_definitions'] and 'handle' in proof['unchanged_definitions']


def test_reserved_schedule_unchanged_without_redraw():
    item=c.artifact(REAL_ROOT/'outputs/splendorust_cycle2_preparation_20261125_01/reservation01/live_pair_schedule.json')
    assert len(schedule.load(item))==1804 and len(schedule.operational(item))==8
    for index in range(9):
        games=schedule.block(item,index)
        assert len(games)==400 and len({x['game_id'] for x in games})==400
        assert sum(x['candidate']=='cycle2_r0' for x in games)==200
        for first,second in zip(games[::2],games[1::2],strict=True):
            assert first['seed_decimal']==second['seed_decimal'] and first['candidate_seat']==0 and second['candidate_seat']==1
            assert first['reference']==second['reference']=='larger_r0'


@pytest.mark.parametrize('bad',[True,-1,9,'0',.5])
def test_block_indices_strict(bad):
    with pytest.raises(ValueError):schedule.block({},bad)


def metadata(workspace,n=65):
    plan=json.loads((REAL_ROOT/'outputs/splendorust_cycle2_preparation_20261125_01/proposal01.json').read_text())
    cache=c.save(workspace/'cache.json',{});order=c.save(workspace/'order.json',{})
    meta=fit.metadata(plan,'cycle2_r0',cache,order,n)
    return dict(meta,checkpoint_step=meta['steps'],record_presentations=n,weights_sha256='a'*64,group_sha256={})


def test_actual_dynamic_endpoint_not_7101(workspace):
    value=metadata(workspace,65)
    assert checkpoint.endpoint_metadata(value,'cycle2_r0')['checkpoint_step']==3


@pytest.mark.parametrize('field,value',[('checkpoint_step',2),('steps',7101),('qualification_only',True),('fit_id','cycle2_r1'),('rows',True),('record_presentations',64),('parent_weights_sha256','b'*64)])
def test_nonendpoint_or_wrong_seed_never_imports(workspace,field,value):
    meta=metadata(workspace);meta[field]=value
    with pytest.raises(ValueError):checkpoint.endpoint_metadata(meta,'cycle2_r0')


def test_reference_clone_cannot_claim_scientific_commitment():
    with pytest.raises(ValueError):checkpoint.source_model_bytes('cycle2_r0',{'false':'commitment'},qualification_reference_clone=True)


def test_no_ef8a_live_player():
    with pytest.raises(ValueError):checkpoint.source_model_bytes('parent',None,qualification_reference_clone=True)
    assert c.MODEL_IDS==('larger_r0','cycle2_r0','cycle2_r1')


def synthetic_export(workspace,monkeypatch):
    raw=struct.pack('<ff',1.,-.125)
    entries=[dict(name='synthetic.weight',shape=[2],dtype='torch.float32',numel=2,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())]
    source_item=c.save(workspace/'source.json',{'synthetic':'explicit byte fixture'})
    source=dict(source_manifest=source_item,source_checkpoint=source_item,source_tensor_manifest=source_item,
        metadata={'weights_sha256':'a'*64},source_model_id='cycle2_r0')
    monkeypatch.setattr(checkpoint,'source_model_bytes',lambda *a,**kw:(deepcopy(source),deepcopy(entries),{'synthetic.weight':raw}))
    model_source=workspace/'model_definition.py';model_source.write_text('# explicit synthetic metadata\n')
    monkeypatch.setattr(checkpoint.architecture,'MODEL_SOURCE',model_source)
    path=c.destination(workspace/'model.bin');path.write_bytes(checkpoint.MAGIC+raw);binary=c.artifact(path)
    tensors=c.save(workspace/'state_tensors.json',dict(schema=checkpoint.TENSOR_SCHEMA,checkpoint=binary,
        tensors=[dict(entries[0],offset=len(checkpoint.MAGIC))],weights_sha256='a'*64))
    manifest=c.save(workspace/'checkpoint_manifest.json',dict(schema=checkpoint.SCHEMA,model_id='cycle2_r0',checkpoint=binary,
        tensor_manifest=tensors,source_commitment=source_item,**source,model_definition=c.artifact(model_source),
        only_model_tensor_bytes=True,optimizer_or_rng_in_live_state=False,qualification_only=False))
    return manifest,binary


def test_importer_reads_exact_float32_bytes_without_torch(workspace,monkeypatch):
    item,binary=synthetic_export(workspace,monkeypatch)
    monkeypatch.setattr(checkpoint.architecture,'_source_namespace',lambda:pytest.fail('Forbidden model construction'))
    proof=checkpoint.verify_candidate_export(item,binary)
    assert proof['exact_float32_bytes'] and not proof['optimizer_or_rng_restored']


@pytest.mark.parametrize('kind',['trailing','truncated','changed'])
def test_state_binary_corruption_detected(workspace,monkeypatch,kind):
    item,binary=synthetic_export(workspace,monkeypatch);path=c.resolve(binary);raw=path.read_bytes()
    path.write_bytes(raw+b'X' if kind=='trailing' else raw[:-1] if kind=='truncated' else raw[:-4]+struct.pack('<f',.5))
    with pytest.raises(ValueError):checkpoint.candidate_sources(item)


@pytest.mark.parametrize('field,value',[('optimizer_or_rng_in_live_state',True),('only_model_tensor_bytes',False),('schema','old'),('source_model_id','EF8A_anchor')])
def test_state_manifest_identity_rejected(workspace,monkeypatch,field,value):
    item,_=synthetic_export(workspace,monkeypatch);manifest=c.read_bound(item);manifest[field]=value
    altered=c.save(workspace/'altered.json',manifest)
    with pytest.raises(ValueError):checkpoint.candidate_sources(altered)


def test_nonfinite_float_bytes_rejected():
    with pytest.raises(ValueError):checkpoint.accepted._finite(struct.pack('<f',float('nan')))
