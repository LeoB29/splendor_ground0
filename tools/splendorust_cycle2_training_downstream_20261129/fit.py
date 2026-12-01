"""One complete pass from adopted r0, with exact final-update reproduction.

The numerical update functions are qualified imports. Initializers, provenance,
batch counts and publication are new explicit cycle2 implementations.
"""
from copy import deepcopy
import hashlib
import math
import os
from pathlib import Path
import random
import struct

from . import common as c
from tools.splendorust_selfplay_pilot_resume2_20261103 import training as architecture
from tools.splendorust_live4096_20261120 import checkpoint as parent_export
from tools.splendorust_full_corpus_20261110 import fit as numeric_base, targets
from tools.splendorust_data_size_20261113 import fit as numeric

recorded_step = numeric.recorded_step
make_optimizer = numeric_base.make_optimizer
tensor_tree = numeric_base.tensor_tree
rng_state, restore_rng = numeric_base.rng_state, numeric_base.restore_rng


def configure_runtime():
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    return dict(device='cpu',precision='float32',threads=1,interop_threads=1)


def seed_rng(fit_id):
    import numpy as np
    import torch
    seed=c.fit_identity(fit_id)['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    return seed


def load_parent(plan,boundary=lambda:None):
    """Only adopted r0 model tensors; never load EF8A or restore old optimizer."""
    import numpy as np
    import torch
    c.validate_plan(plan); c.verify([c.PARENT_MANIFEST,c.PARENT_CHECKPOINT,c.PARENT_EXPORT],boundary)
    manifest,entries,raw=parent_export.source_model_bytes('larger_r0',boundary=boundary)
    c.require(manifest['checkpoint']==c.PARENT_CHECKPOINT and manifest['metadata']['weights_sha256']==c.PARENT_WEIGHTS,
        'Exact explicitly adopted source state')
    model=architecture._source_namespace()['EntityTransformer']()
    state={entry['name']:torch.from_numpy(np.frombuffer(raw[entry['name']],dtype='<f4').copy().reshape(entry['shape']))
        for entry in entries}
    model.load_state_dict(state,strict=True); model.eval(); architecture.validate_architecture(model)
    c.require(architecture.state_digest(model)==c.PARENT_WEIGHTS,'Adopted state restored without old optimizer/RNG')
    return model


def root_identity(row):
    return [row['game_index'],row['ply'],row['row_sha256'],row['root_input_sha256']]


def prepare_order(index,fit_id,folder):
    spec=c.fit_identity(fit_id); dims=c.dimensions(len(index))
    refs=[root_identity(row) for row in index]
    c.require(len({tuple(x) for x in refs})==len(index),'Distinct eligible canonical roots')
    order=sorted(range(len(index)),key=lambda i:(c.digest([c.STUDY,'full_pass',spec['seed'],refs[i]]),i))
    path=c.destination(Path(folder)/'order.u32le')
    with path.open('xb') as stream:
        for offset in order:stream.write(struct.pack('<I',offset))
        stream.flush();os.fsync(stream.fileno())
    item=c.artifact(path)
    metadata=c.save(Path(folder)/'order.json',dict(schema='cycle2_one_pass_order_v1',**spec,**dims,
        inventory_sha256=c.digest(refs),order=item,one_per_record=True,selection_uses_targets=False,
        selection_uses_results=False))
    return order,metadata


def load_order(item,index,fit_id,boundary=lambda:None):
    value=c.read_bound(item,boundary); spec=c.fit_identity(fit_id); dims=c.dimensions(len(index))
    c.require(value['schema']=='cycle2_one_pass_order_v1' and all(value[k]==v for k,v in {**spec,**dims}.items())
        and value['one_per_record'] is True and value['selection_uses_targets'] is False
        and value['selection_uses_results'] is False,'Fixed complete pass identity')
    c.verify([value['order']],boundary); raw=c.resolve(value['order']).read_bytes()
    c.require(len(raw)==len(index)*4,'Exact order extent'); order=[x[0] for x in struct.iter_unpack('<I',raw)]
    refs=[root_identity(row) for row in index]
    c.require(value['inventory_sha256']==c.digest(refs) and len({tuple(x) for x in refs})==len(refs),
        'Exact distinct source inventory')
    expected=sorted(range(len(index)),key=lambda i:(c.digest([c.STUDY,'full_pass',spec['seed'],refs[i]]),i))
    c.require(order==expected,'Exactly one fixed permutation of every training record')
    return order,value


def batches(order):
    c.dimensions(len(order))
    for start in range(0,len(order),32):yield order[start:start+32]


def metadata(plan,fit_id,cache,order,n,*,qualification=False):
    c.validate_plan(plan)
    return dict(study_id=c.STUDY,**c.IDENTITY,**c.fit_identity(fit_id),**c.dimensions(n),
        scope='joint',value_target_contract=targets.contract('mixed'),recipe=deepcopy(c.RECIPE),
        parent_checkpoint=deepcopy(c.PARENT_CHECKPOINT),parent_weights_sha256=c.PARENT_WEIGHTS,
        parent_export=deepcopy(c.PARENT_EXPORT),ef8a_historical_anchor_sha256=c.EF8A_ANCHOR,
        initialization='adopted_larger_r0_model_only_fresh_AdamW_and_seeded_RNG',
        parameter_count=c.PARAMETERS,model_source_sha256=c.MODEL_SOURCE_SHA,
        corpus_acceptance=cache,order=order,training_games=4096,qualification_only=qualification,
        checkpoint_selection=False,best_seed_selection=False,historical_data_relabelled=False)


def validate_metadata(meta):
    c.require(all(type(meta.get(k)) is type(v) and meta[k]==v for k,v in c.IDENTITY.items()),'Corrected checkpoint identity')
    spec=c.fit_identity(meta['fit_id']); dims=c.dimensions(meta['rows'])
    expected=dict(study_id=c.STUDY,**spec,**dims,scope='joint',value_target_contract=targets.contract('mixed'),
        recipe=c.RECIPE,parent_checkpoint=c.PARENT_CHECKPOINT,parent_weights_sha256=c.PARENT_WEIGHTS,
        parent_export=c.PARENT_EXPORT,ef8a_historical_anchor_sha256=c.EF8A_ANCHOR,
        initialization='adopted_larger_r0_model_only_fresh_AdamW_and_seeded_RNG',
        parameter_count=c.PARAMETERS,model_source_sha256=c.MODEL_SOURCE_SHA,training_games=4096,
        checkpoint_selection=False,best_seed_selection=False,historical_data_relabelled=False)
    c.require(all(type(meta.get(k)) is type(v) and meta[k]==v for k,v in expected.items()),'Exact dynamic checkpoint recipe/parent')
    c.require(type(meta['qualification_only']) is bool,'Qualification identity cannot be inferred')
    step=meta['checkpoint_step']
    c.require(type(step) is int and step in dims['retained_steps'],'Only fixed initial/penultimate/final checkpoints')
    c.require(meta['record_presentations']==min(step*32,meta['rows']) and type(meta['record_presentations']) is int,
        'Exact completed record presentations')
    for key in ('corpus_acceptance','order'):c.resolve(meta[key])
    return meta


def _payload_checks(payload,manifest):
    import torch
    c.require(payload['schema']=='cycle2_checkpoint_v1' and payload['kind']=='entity'
        and payload['metadata']==manifest['metadata'],'Exact checkpoint payload and metadata')
    validate_metadata(payload['metadata']); state=payload['state_dict'];shapes=architecture.expected_state_shapes()
    c.require(list(state)==list(shapes),'Exact 81 named tensor inventory')
    for name,shape in shapes.items():
        value=state[name]
        c.require(value.device.type=='cpu' and value.dtype==torch.float32 and list(value.shape)==shape
            and bool(torch.isfinite(value).all()),'Finite exact-shape float32 model tensor')
    hashes=numeric_base.state_mapping_hashes(state)
    c.require(hashes.pop('all')==manifest['metadata']['weights_sha256']
        and hashes==manifest['metadata']['group_sha256'],'Actual model tensor bytes')
    numeric_base.verify_optimizer_payload(payload)
    for slots in payload['optimizer']['state'].values():
        c.require(all(bool(torch.isfinite(v).all()) for v in slots.values()),'Every saved optimizer tensor finite')
    return {key:tensor_tree(payload[key]) for key in ('state_dict','optimizer','rng')}


def save_checkpoint(model,opt,step,meta,folder,boundary=lambda:None):
    import torch
    boundary(); architecture.validate_architecture(model)
    meta=dict(meta,checkpoint_step=step,record_presentations=min(step*32,meta['rows']),
        weights_sha256=architecture.state_digest(model),group_sha256=architecture.group_digests(model))
    validate_metadata(meta)
    payload=dict(schema='cycle2_checkpoint_v1',kind='entity',metadata=meta,
        state_dict=model.state_dict(),optimizer=opt.state_dict(),rng=rng_state())
    trees=_payload_checks(payload,{'metadata':meta})
    path=c.destination(Path(folder)/'checkpoint.pt')
    with path.open('xb') as stream:torch.save(payload,stream);stream.flush();os.fsync(stream.fileno())
    tensor_item=c.save(Path(folder)/'tensor_manifest.json',trees)
    item=c.save(Path(folder)/'checkpoint_manifest.json',dict(schema='cycle2_checkpoint_manifest_v1',
        checkpoint=c.artifact(path),tensor_manifest=tensor_item,metadata=meta,
        tree_sha256={k:c.digest(v) for k,v in trees.items()}))
    boundary();return item


def checkpoint_payload(item,boundary=lambda:None):
    import torch
    manifest=c.read_bound(item,boundary)
    c.require(set(manifest)=={'schema','checkpoint','tensor_manifest','metadata','tree_sha256'}
        and manifest['schema']=='cycle2_checkpoint_manifest_v1','Exact cycle2 manifest schema')
    validate_metadata(manifest['metadata']);d=manifest['checkpoint']
    c.require(0<d['bytes']<256*1024**2,'Bounded model/optimizer/RNG payload')
    c.verify([d,manifest['tensor_manifest']],boundary)
    with c.resolve(d).open('rb') as stream:payload=torch.load(stream,map_location='cpu',weights_only=True)
    c.verify([d],boundary);trees=_payload_checks(payload,manifest)
    c.require(trees==c.read_bound(manifest['tensor_manifest'],boundary)
        and {k:c.digest(v) for k,v in trees.items()}==manifest['tree_sha256'],'Complete model/optimizer/RNG bits')
    return payload,manifest


def restore_checkpoint(item,boundary=lambda:None):
    payload,manifest=checkpoint_payload(item,boundary)
    model=architecture._source_namespace()['EntityTransformer']()
    model.load_state_dict(payload['state_dict'],strict=True);architecture.validate_architecture(model)
    opt=make_optimizer(model,'joint');opt.load_state_dict(payload['optimizer'])
    c.require(tensor_tree(opt.state_dict())==tensor_tree(payload['optimizer']),'Exact restored AdamW')
    restore_rng(payload['rng']);c.require(tensor_tree(rng_state())==tensor_tree(payload['rng']),'Exact restored RNG')
    return model,opt,manifest


def _save_update(folder,step,indices,examples,update):
    return c.save(Path(folder)/'updates'/f'{step:06d}.json',dict(update,step=step,indices=indices,
        source_digest=c.digest([root_identity(x) for x in examples])))


def run_fit(plan,fit_id,dataset,folder,boundary=lambda:None):
    """Dataset must already carry an independently accepted training cache."""
    c.validate_plan(plan);c.require(dataset.role=='train' and dataset.manifest['games']==4096
        and dataset.manifest['qualification_only'] is False,'Only the complete prospective training corpus can enter a scientific fit')
    spec=c.fit_identity(fit_id);dims=c.dimensions(len(dataset));folder=Path(folder)
    c.require(not (c.ROOT/c.OUTPUT/'assessment_opened.json').exists(),'No fitting after assessment release')
    order,order_item=prepare_order(dataset.index,fit_id,folder)
    meta=metadata(plan,fit_id,dataset.acceptance,order_item,len(dataset))
    seed_rng(fit_id);model=load_parent(plan,boundary);opt=make_optimizer(model,'joint')
    c.require(not opt.state and architecture.state_digest(model)==c.PARENT_WEIGHTS,'Fresh optimizer from adopted model')
    checkpoints={'0':save_checkpoint(model,opt,0,meta,folder/'checkpoints/0',boundary)}
    updates=[];initial=architecture.group_digests(model)
    for step,indices in enumerate(batches(order),1):
        boundary();examples=[dataset[i] for i in indices]
        update=recorded_step(model,opt,dataset.collate(indices),'joint',boundary=boundary)
        updates.append(_save_update(folder,step,indices,examples,update))
        if step in dims['retained_steps']:
            checkpoints[str(step)]=save_checkpoint(model,opt,step,meta,folder/'checkpoints'/str(step),boundary)
    final=architecture.group_digests(model);del model,opt
    before=dims['steps']-1;model,opt,_=restore_checkpoint(checkpoints[str(before)],boundary)
    indices=order[before*32:];actual=recorded_step(model,opt,dataset.collate(indices),'joint',boundary=boundary)
    expected=c.read_bound(updates[-1],boundary)
    numeric.compare_update(actual,{k:v for k,v in expected.items() if k not in ('step','indices','source_digest')})
    replay_checkpoint=save_checkpoint(model,opt,dims['steps'],meta,folder/'replay/checkpoint',boundary)
    expected_manifest=c.read_bound(checkpoints[str(dims['steps'])],boundary);actual_manifest=c.read_bound(replay_checkpoint,boundary)
    c.require(expected_manifest['tree_sha256']==actual_manifest['tree_sha256'],'Exact final model/AdamW/RNG reproduction')
    replay=c.save(folder/'replay/result.json',dict(status='exact_final_update_reproduced',optimizer_calls=1,
        step=dims['steps'],from_checkpoint=checkpoints[str(before)],expected_checkpoint=checkpoints[str(dims['steps'])],
        actual_checkpoint=replay_checkpoint,expected_update=updates[-1],actual_update=actual,
        tree_sha256=actual_manifest['tree_sha256']))
    result=dict(schema='cycle2_fit_result_v1',status='fit_complete',**spec,**dims,
        corpus_acceptance=dataset.acceptance,order=order_item,checkpoints=checkpoints,
        endpoint=checkpoints[str(dims['steps'])],updates=updates,replay=replay,
        optimizer_calls=dims['steps'],replay_optimizer_calls=1,record_presentations=len(dataset),
        before_group_sha256=initial,after_group_sha256=final,parent_weights_sha256=c.PARENT_WEIGHTS,
        fresh_optimizer=True,checkpoint_selection=False,best_seed_selection=False,**c.IDENTITY)
    return c.save(folder/'fit_result.json',result)


def audit_fit(item,dataset,boundary=lambda:None):
    """All saved updates, input membership, loss arithmetic and endpoint bits."""
    result=c.read_bound(item,boundary);dims=c.dimensions(len(dataset));spec=c.fit_identity(result['fit_id'])
    c.require(dataset.role=='train' and result['schema']=='cycle2_fit_result_v1' and result['status']=='fit_complete'
        and result['corpus_acceptance']==dataset.acceptance and all(result[k]==v for k,v in {**spec,**dims}.items()),
        'Complete exact two-fit training result')
    c.require(result['optimizer_calls']==dims['steps'] and result['replay_optimizer_calls']==1
        and result['record_presentations']==dims['rows'] and result['fresh_optimizer'] is True
        and result['checkpoint_selection'] is result['best_seed_selection'] is False,'One complete pass, no selection')
    order,_=load_order(result['order'],dataset.index,result['fit_id'],boundary)
    c.require(set(result['checkpoints'])==set(map(str,dims['retained_steps']))
        and result['endpoint']==result['checkpoints'][str(dims['steps'])],'Fixed final endpoint')
    manifests={}
    for step,item_checkpoint in result['checkpoints'].items():
        payload,manifest=checkpoint_payload(item_checkpoint,boundary);del payload
        c.require(manifest['metadata']['checkpoint_step']==int(step)
            and manifest['metadata']['corpus_acceptance']==dataset.acceptance
            and manifest['metadata']['order']==result['order']
            and manifest['metadata']['fit_id']==result['fit_id']
            and manifest['metadata']['qualification_only'] is False,'Exact scientific fit checkpoint')
        manifests[int(step)]=manifest
    c.require(manifests[0]['metadata']['weights_sha256']==c.PARENT_WEIGHTS,'Actual adopted initial weights')
    c.require(len(result['updates'])==dims['steps'],'Every update retained')
    groups=manifests[0]['metadata']['group_sha256'];clipped=0
    for step,(indices,descriptor) in enumerate(zip(batches(order),result['updates'],strict=True),1):
        boundary();value=c.read_bound(descriptor,boundary);examples=[dataset[i] for i in indices]
        c.require(value['step']==step and value['indices']==indices and value['source_digest']==c.digest([root_identity(x) for x in examples]),
            'Exact ordered input records for every update')
        c.require(value['scope']=='joint' and value['batch_examples']==value['batch_denominator']==len(indices)
            and value['forward_backward_calls']==value['optimizer_calls']==1 and value['finite_gradients'] is True
            and value['before_group_sha256']==groups and value['after_group_sha256']!=groups,
            'Actual complete finite update chain')
        c.require(math.isfinite(value['gradient_norm_before_clip']) and value['gradient_norm_before_clip']>=0
            and value['clipped']==(value['gradient_norm_before_clip']>1.)
            and value['gradient_evidence']=='all_trainable_clipped_float32_gradient_bytes'
            and set(value['gradient_sha256'])==set(architecture.expected_state_shapes()),'Complete finite gradient evidence')
        stats=numeric.saved_batch_statistics(examples,value['outputs83'])
        c.require(all(abs(stats[k]-value[k])<=2e-5*max(1.,abs(stats[k])) for k in stats),'Independent actual-batch loss arithmetic')
        groups=value['after_group_sha256'];clipped+=int(value['clipped'])
    c.require(groups==manifests[dims['steps']]['metadata']['group_sha256']==result['after_group_sha256']
        and result['before_group_sha256']==manifests[0]['metadata']['group_sha256'],'Endpoint update chain')
    replay=c.read_bound(result['replay'],boundary);payload,actual=checkpoint_payload(replay['actual_checkpoint'],boundary);del payload
    last=c.read_bound(result['updates'][-1],boundary)
    numeric.compare_update(replay['actual_update'],{k:v for k,v in last.items() if k not in ('step','indices','source_digest')})
    c.require(replay['status']=='exact_final_update_reproduced' and replay['optimizer_calls']==1
        and replay['step']==dims['steps'] and replay['from_checkpoint']==result['checkpoints'][str(dims['steps']-1)]
        and replay['expected_checkpoint']==result['endpoint'] and replay['expected_update']==result['updates'][-1]
        and replay['tree_sha256']==actual['tree_sha256']==manifests[dims['steps']]['tree_sha256'],'Exact replay of final update')
    return dict(schema='cycle2_fit_audit_v1',status='passed',fit_id=result['fit_id'],result=item,
        endpoint=result['endpoint'],corpus_acceptance=dataset.acceptance,rows=dims['rows'],optimizer_calls=dims['steps'],
        clipped_updates=clipped,all_update_sources_checked=True,all_saved_tensor_bits_checked=True,
        final_update_exact=True,models_executed=0,optimizer_calls_by_auditor=0,**c.IDENTITY)
