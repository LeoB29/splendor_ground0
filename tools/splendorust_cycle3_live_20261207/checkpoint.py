"""Explicit dynamic-final-step exports; no optimizer or RNG in live models.

Cycle 3: candidates cycle3_r0/r1 come from the TR3 commitment; the reference cycle2_r0 is extracted exactly
as R2 extracts it (R2 checkpoint.source_model_bytes from its cycle-2 commitment).

Preparation is byte-only. Qualified old extraction/shape/finite helpers are
reused without patching globals; endpoint selection and identities are new.
"""
from pathlib import Path
import hashlib
import os
import zipfile

from . import common as c
from tools.splendorust_cycle3_training_20261206 import common as training,fit,seal  # cycle 3: TR3 endpoints
from tools.splendorust_cycle2_live_recovery_20261201 import checkpoint as reference_route  # cycle 3: R2 route
from tools.splendorust_live4096_20261120 import checkpoint as accepted

architecture=accepted.architecture
parent_export=accepted.parent_export
MAGIC=accepted.MAGIC
SCHEMA='cycle2_state_only_checkpoint_v1'
TENSOR_SCHEMA='cycle2_state_only_tensors_v1'


def endpoint_metadata(meta,model_id):
    fit.validate_metadata(meta)
    c.require(meta['fit_id']==model_id and meta['checkpoint_step']==meta['steps']
        and meta['record_presentations']==meta['rows'] and meta['qualification_only'] is False
        and meta['parent_weights_sha256']==training.PARENT_WEIGHTS,
        'Only the precommitted actual full-pass endpoint, never a fixed guessed step')
    return meta


def source_model_bytes(model_id,commitment_item,*,qualification_reference_clone=False,boundary=lambda:None):
    c.require(model_id in c.MODEL_IDS,'Exactly the adopted reference and two predesignated fits')
    c.require(type(qualification_reference_clone) is bool,'Explicit excluded fixture identity')
    if qualification_reference_clone:
        c.require(commitment_item is None,'Disposable reference clones cannot borrow a scientific commitment')
    else:
        commitment=seal.validate_commitment(commitment_item,boundary)
    if model_id=='cycle2_r0' or qualification_reference_clone:
        source,entries,raw=reference_route.source_model_bytes('cycle2_r0',training.PARENT_COMMITMENT,boundary=boundary)
        c.require(source['source_manifest']==training.PARENT_MANIFEST and source['source_checkpoint']==training.PARENT_CHECKPOINT
            and source['metadata']['weights_sha256']==training.PARENT_WEIGHTS and source['source_model_id']=='cycle2_r0',
            'Exact adopted working reference bytes')
        return source,entries,raw
    selected=next(x for x in commitment['models'] if x['id']==model_id)
    item=selected['checkpoint'];manifest=c.read_bound(item,boundary)
    c.require(manifest['schema']=='cycle2_checkpoint_manifest_v1','New independently committed endpoint schema')
    meta=endpoint_metadata(manifest['metadata'],model_id)
    c.require(meta['weights_sha256']==selected['weights_sha256'],'Exact committed tensor identity')
    c.verify([manifest['checkpoint'],manifest['tensor_manifest']],boundary)
    tree=c.read_bound(manifest['tensor_manifest'],boundary)
    c.require(set(tree)=={'state_dict','optimizer','rng'} and
        {k:c.digest(v) for k,v in tree.items()}==manifest['tree_sha256'],'Whole original state-tree binding')
    entries=accepted._state_entries(tree['state_dict']);raw={}
    with zipfile.ZipFile(c.resolve(manifest['checkpoint'])) as archive:
        names=archive.namelist();roots={n.split('/')[0] for n in names}
        c.require(len(names)==len(set(names)) and len(roots)==1,'Unique checkpoint members and root')
        prefix=next(iter(roots));c.require(archive.read(prefix+'/byteorder')==b'little','Float32 little-endian checkpoint')
        for index,entry in enumerate(entries):
            boundary();member=prefix+'/data/'+str(index)
            c.require(archive.getinfo(member).file_size==entry['bytes'],'Exact selected model storage extent')
            value=archive.read(member)
            c.require(hashlib.sha256(value).hexdigest()==entry['sha256'],'Exact named model tensor bytes')
            accepted._finite(value);raw[entry['name']]=value
    hashes=accepted._hashes(entries,raw)
    c.require(hashes.pop('all')==meta['weights_sha256'] and hashes==meta['group_sha256'],'All model/group bytes authenticate')
    return dict(source_manifest=item,source_checkpoint=manifest['checkpoint'],source_tensor_manifest=manifest['tensor_manifest'],
        metadata=meta,source_model_id=model_id),entries,raw


def prepare(commitment_item,folder=None,*,qualification_reference_clone=False,boundary=lambda:None):
    folder=Path(folder or c.PREP/'exports');models={};proofs={};bindings={}
    for model_id in c.MODEL_IDS:
        source,entries,raw=source_model_bytes(model_id,commitment_item,
            qualification_reference_clone=qualification_reference_clone,boundary=boundary)
        weights=source['metadata']['weights_sha256'];location=folder/model_id/weights
        path=c.destination(location/'model.bin');offset=len(MAGIC);exported=[]
        with path.open('xb') as stream:
            stream.write(MAGIC)
            for entry in entries:
                boundary();stream.write(raw[entry['name']]);exported.append(dict(entry,offset=offset));offset+=entry['bytes']
            stream.flush();os.fsync(stream.fileno())
        binary=c.artifact(path)
        tensors=c.save(location/'state_tensors.json',dict(schema=TENSOR_SCHEMA,checkpoint=binary,tensors=exported,weights_sha256=weights))
        manifest=c.save(location/'checkpoint_manifest.json',dict(schema=SCHEMA,model_id=model_id,
            checkpoint=binary,tensor_manifest=tensors,source_commitment=commitment_item,**source,
            model_definition=c.artifact(architecture.MODEL_SOURCE),only_model_tensor_bytes=True,
            optimizer_or_rng_in_live_state=False,qualification_only=qualification_reference_clone))
        proof=verify_candidate_export(manifest,binary,boundary=boundary)
        if model_id=='cycle2_r0':
            expected=c.read_bound(training.PARENT_EXPORT,boundary)['checkpoint'];c.verify([expected],boundary)
            c.require(path.read_bytes()==c.resolve(expected).read_bytes(),'Reference export unchanged from the R2 cycle2_r0 binary (the cycle-3 teacher export)')
        models[model_id]=manifest;proofs[model_id]=c.save(location/'export_proof.json',proof)
        bindings[model_id]=dict(manifest=manifest,checkpoint=binary,state=binary,native_reference=binary,
            weights_sha256=weights,source_checkpoint=source['source_checkpoint'])
    return dict(models=models,proofs=proofs,bindings=bindings,qualification_only=qualification_reference_clone)


def candidate_sources(item,*,boundary=lambda:None):
    manifest=c.read_bound(item,boundary)
    c.require(set(manifest)=={'schema','model_id','checkpoint','tensor_manifest','source_commitment','source_manifest',
        'source_checkpoint','source_tensor_manifest','metadata','source_model_id','model_definition',
        'only_model_tensor_bytes','optimizer_or_rng_in_live_state','qualification_only'}
        and manifest['schema']==SCHEMA and manifest['only_model_tensor_bytes'] is True
        and manifest['optimizer_or_rng_in_live_state'] is False,'Exact new state-only schema')
    source,entries,raw_source=source_model_bytes(manifest['model_id'],manifest['source_commitment'],
        qualification_reference_clone=manifest['qualification_only'],boundary=boundary)
    c.require({k:manifest[k] for k in source}==source
        and manifest['model_definition']==c.artifact(architecture.MODEL_SOURCE),'Unmodified exact selected source provenance')
    c.verify([manifest['checkpoint'],manifest['tensor_manifest'],manifest['model_definition']],boundary)
    document=c.read_bound(manifest['tensor_manifest'],boundary);offset=len(MAGIC);expected=[]
    for entry in entries:expected.append(dict(entry,offset=offset));offset+=entry['bytes']
    c.require(document==dict(schema=TENSOR_SCHEMA,checkpoint=manifest['checkpoint'],tensors=expected,
        weights_sha256=source['metadata']['weights_sha256']) and manifest['checkpoint']['bytes']==offset,
        'Complete exact state-only inventory')
    raw=accepted._binary_bytes(c.resolve(manifest['checkpoint']),expected,boundary=boundary)
    c.require(raw==raw_source,'Every exported byte equals the original committed model storage')
    return manifest,document


def verify_candidate_export(item,binary,*,boundary=lambda:None):
    manifest,document=candidate_sources(item,boundary=boundary)
    c.require(binary==manifest['checkpoint'],'Identical host/native reference bytes')
    return dict(status='passed',model_id=manifest['model_id'],manifest=item,reference=binary,
        weights_sha256=manifest['metadata']['weights_sha256'],tensors=len(document['tensors']),
        optimizer_or_rng_restored=False,exact_float32_bytes=True,qualification_only=manifest['qualification_only'])


def load_candidate(item,*,boundary=lambda:None):
    import torch
    manifest,document=candidate_sources(item,boundary=boundary)
    raw=accepted._binary_bytes(c.resolve(manifest['checkpoint']),document['tensors'],boundary=boundary)
    model=architecture._source_namespace()['EntityTransformer']();state={}
    for entry in document['tensors']:
        value=torch.frombuffer(bytearray(raw[entry['name']]),dtype=torch.float32).clone().reshape(entry['shape'])
        c.require(value.numpy().tobytes()==raw[entry['name']],'Bit-preserving state-only construction')
        state[entry['name']]=value
    model.load_state_dict(state,strict=True);model.eval();architecture.validate_architecture(model)
    c.require(architecture.state_digest(model)==manifest['metadata']['weights_sha256']
        and architecture.group_digests(model)==manifest['metadata']['group_sha256'],'Exact restored model and groups')
    return model,manifest


def load_training_reference(item,*,boundary=lambda:None):
    """Independent pickle decoder for qualification only; never optimizer restore."""
    manifest,_=candidate_sources(item,boundary=boundary)
    if manifest['source_model_id']=='cycle2_r0':
        source_fit=reference_route.fit  # cycle 3: cycle2_r0 was written by the cycle-2 trainer TR2
        payload,_=source_fit.checkpoint_payload(training.PARENT_MANIFEST,boundary)
    else:payload,_=fit.checkpoint_payload(manifest['source_manifest'],boundary)
    model=architecture._source_namespace()['EntityTransformer']()
    model.load_state_dict(payload['state_dict'],strict=True);model.eval();architecture.validate_architecture(model)
    c.require(architecture.state_digest(model)==manifest['metadata']['weights_sha256'],'Independent direct source tensors')
    return model
