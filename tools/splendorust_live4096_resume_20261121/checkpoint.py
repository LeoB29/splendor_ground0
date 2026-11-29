"""Exact state-only import of committed final7101 models and EF8A via one route.
Preparation only reads authenticated ZIP/JSON/float32 bytes; it never loads Torch.
Live import restores no optimizer or RNG state and changes no model architecture.
"""
from array import array
import hashlib, math, os, sys, zipfile
from pathlib import Path
from . import common as c
from tools.splendorust_selfplay_pilot_resume2_20261103 import training as architecture
from tools.splendorust_selfplay_pilot_resume2_20261103.assessment import checkpoint as parent_export
MAGIC=b'SPENTY01'
SCHEMA='live4096_state_only_checkpoint_v1'
TENSOR_SCHEMA='live4096_state_only_tensors_v1'
COMMIT_SHA='0d036dae45bb69d1d16d737a0774968e60d579fe9e2b1826617afc830a322f42'
WEIGHTS={'parent':'32cdd9466befc527d265a356be65200c3666a4fa8a82cfefdc40b327b2f529db',
'larger_r0':'1965afb0043dfb5a49d2e18aa3f4417c3d147331336af739b3c4051c69125aeb',
'larger_r1':'df0c2d5903318ecbe7bab856fdaa0306b52a7804d5d448b8f14a33527f7dd945'}
MANIFEST_SHA={'larger_r0':'559c0e9093816b24ae5014e9fdc0196f7b7dfdd3ee41c471f9a405b488d9fea0',
'larger_r1':'69e9b1c848284e86631ebae08f60552382835577218a56b669836d0dfce2036b'}


def source_descriptor(model_id):
    c.require(model_id in WEIGHTS,'Three prospectively fixed networks only')
    c.require(c.sha(c.COMMITMENT)==COMMIT_SHA,'Exact accepted all-checkpoint commitment')
    commit=c.read(c.COMMITMENT)
    c.require(commit['schema']=='training4096_all_checkpoints_committed_v1' and
        commit['status']=='all_seven_models_committed','Accepted training commitment')
    rows=[r for r in commit['models'] if r['id']==model_id]
    c.require(len(rows)==1 and rows[0]['weights_sha256']==WEIGHTS[model_id],'Fixed model and accepted weights')
    item=rows[0]['checkpoint'];c.verify([item])
    if model_id=='parent':
        c.require(item==c.artifact(architecture.PARENT_CHECKPOINT) and item['sha256']==architecture.PARENT_SHA256,'Original EF8A')
    else:
        path=c.TRAINING_OUT/'jobs'/model_id/'worker/checkpoints/7101/checkpoint_manifest.json'
        c.require(item==c.artifact(path) and item['sha256']==MANIFEST_SHA[model_id],'Exact committed final7101 checkpoint')
    return item


def _identity(metadata,model_id):
    expected={**{k:c.IDENTITY[k] for k in ('ruleset_id','catalogue_sha256','turn_contract')},
        'study_id':'splendorust_training4096_20261120_v1','fit_id':model_id,'arm':'larger','breadth':'mixed','scope':'joint',
        'checkpoint_step':7101,'fixed_final_step':7101,'record_presentations':227203,
        'training_record_presentations':227203,'unique_training_records':227203,'source_training_games':4096,
        'batch_size':32,'last_batch_size':3,'batch_reduction':'mean_actual_batch_size_equal_record_weights',
        'checkpoint_selection':False,'best_seed_selection':False,'historical_data_relabelled':False,
        'qualification_only':False,'repetition':int(model_id[-1]),'parameter_count':architecture.PARAMETERS,
        'historical_warm_start_sha256':architecture.PARENT_SHA256,'model_source_sha256':architecture.MODEL_SOURCE_SHA256,
        'weights_sha256':WEIGHTS[model_id]}
    for key,value in expected.items():
        c.require(type(metadata.get(key)) is type(value) and metadata[key]==value,'Exact final7101 identity: '+key)
    c.require(metadata['value_target_contract']==dict(canonical_actor_slot=0,denominator=1.837,
        formula='(z+0.837*(2*root_value-1))/1.837',id='terminal_root_q_mix0837_v1',
        opponent_target='negative_actor_target',root_q_units='signed_actor_win_credit',root_q_weight=.837,terminal_weight=1.0),
        'Exact accepted mixed value target')


def source_model_bytes(model_id,*,boundary=lambda:None):
    item=source_descriptor(model_id);boundary()
    if model_id=='parent':
        entries=parent_export.parent_entries();raw={}
        for e,b in zip(entries,parent_export.tensor_bytes(c.resolve(item),entries,boundary=boundary),strict=True):raw[e['name']]=b;_finite(b)
        entries=[{k:v for k,v in e.items() if k!='zip_member'} for e in entries]
        hashes=_hashes(entries,raw)
        c.require(hashes['all']==WEIGHTS[model_id],'Exact EF8A tensor digest')
        metadata=dict(weights_sha256=hashes['all'],group_sha256={k:hashes[k] for k in ('shared','policy','value')},
            historical_warm_start=True,parameter_count=architecture.PARAMETERS,model_source_sha256=architecture.MODEL_SOURCE_SHA256)
        return dict(checkpoint=item,metadata=metadata,tensor_manifest=None),entries,raw
    manifest=c.read(c.resolve(item));_identity(manifest['metadata'],model_id)
    c.require(set(manifest)=={'schema','checkpoint','tensor_manifest','metadata','tree_sha256'} and
        manifest['schema']=='training4096_checkpoint_manifest_v1','Unmodified original training manifest')
    c.verify([manifest['checkpoint'],manifest['tensor_manifest']],boundary=boundary)
    tree=c.read(c.resolve(manifest['tensor_manifest']))
    c.require(set(tree)=={'state_dict','optimizer','rng'} and
        {k:c.digest(v) for k,v in tree.items()}==manifest['tree_sha256'],'Complete source tree digest binding')
    entries=_state_entries(tree['state_dict']);raw={}
    with zipfile.ZipFile(c.resolve(manifest['checkpoint'])) as archive:
        names=archive.namelist();roots={n.split('/')[0] for n in names}
        c.require(len(names)==len(set(names)) and len(roots)==1,'Unique archive members and root')
        prefix=next(iter(roots));c.require(archive.read(prefix+'/byteorder')==b'little','Exact little endian float32')
        for index,e in enumerate(entries):
            boundary();member=prefix+'/data/'+str(index)
            c.require(archive.getinfo(member).file_size==e['bytes'],'Bounded selected model storage')
            b=archive.read(member);c.require(hashlib.sha256(b).hexdigest()==e['sha256'],'Named accepted tensor bytes')
            _finite(b);raw[e['name']]=b
    hashes=_hashes(entries,raw)
    c.require(hashes['all']==WEIGHTS[model_id] and {k:hashes[k] for k in ('shared','policy','value')}==manifest['metadata']['group_sha256'],
        'Complete original weights and each group exact')
    return manifest,entries,raw
def _state_entries(tree):
    c.require(type(tree) is dict and set(tree) == {'dict'} and type(tree['dict']) is list,
              'Exact accepted ordered state mapping tree')
    shapes = architecture.expected_state_shapes()
    c.require(len(tree['dict']) == len(shapes), 'Complete model tensor count')
    result = []
    for (name, shape), pair in zip(shapes.items(), tree['dict'], strict=True):
        c.require(type(pair) is list and len(pair) == 2 and pair[0] == {'type': 'str', 'value': name},
                  'Exact model state ordering and names')
        item = pair[1]
        c.require(type(item) is dict and set(item) == {'tensor', 'dtype', 'shape', 'bytes', 'sha256'} and
                  item['tensor'] is True and item['dtype'] == 'torch.float32' and
                  type(item['shape']) is list and all(type(n) is int for n in item['shape']) and
                  item['shape'] == shape and type(item['bytes']) is int and
                  item['bytes'] == 4 * math.prod(shape) and type(item['sha256']) is str and len(item['sha256']) == 64,
                  'Exact source tensor extent and float32 bytes')
        result.append({'name': name, 'shape': shape, 'dtype': 'torch.float32',
                       'numel': math.prod(shape), 'bytes': item['bytes'], 'sha256': item['sha256']})
    return result




def _finite(raw):
    c.require(len(raw) % 4 == 0, 'Whole float32 words')
    bits = array('I'); bits.frombytes(raw)
    c.require(bits.itemsize == 4 and sys.byteorder == 'little', 'Little-endian 32-bit byte reader')
    c.require(all((word & 0x7f800000) != 0x7f800000 for word in bits), 'Finite model tensor bytes')


def _hashes(entries, raw_by_name):
    result = {}
    for group in ('all', 'shared', 'policy', 'value'):
        sha = hashlib.sha256()
        for entry in sorted(entries, key=lambda row: row['name']):
            name = entry['name']
            selected = group == 'all' or (name.startswith(group + '.') if group in ('policy', 'value')
                                          else not name.startswith(('policy.', 'value.')))
            if selected:
                sha.update(c.canonical([name, entry['shape'], entry['dtype']]).encode())
                sha.update(b'\0'); sha.update(raw_by_name[name])
        result[group] = sha.hexdigest()
    return result




def _binary_bytes(path, entries, *, boundary=lambda: None):
    raw_by_name = {}; offset = len(MAGIC)
    with Path(path).open('rb') as stream:
        c.require(stream.read(len(MAGIC)) == MAGIC, 'Exact state-only/native header')
        for entry in entries:
            boundary()
            c.require(entry['offset'] == offset, 'Contiguous exact tensor byte offsets')
            raw = stream.read(entry['bytes'])
            c.require(len(raw) == entry['bytes'] and hashlib.sha256(raw).hexdigest() == entry['sha256'],
                      'Exact state-only tensor bytes')
            _finite(raw); raw_by_name[entry['name']] = raw; offset += entry['bytes']
        c.require(stream.read(1) == b'' and Path(path).stat().st_size == offset, 'No non-model or trailing bytes')
    return raw_by_name


def prepare(folder=None, *, boundary=lambda:None):
    folder=Path(folder or c.PREP/'checkpoints');c.require(c.allowed_output(folder),'Separate export directory')
    models,bindings,proofs={},{},{}
    for model_id in c.MODEL_IDS:
        source,entries,raw=source_model_bytes(model_id,boundary=boundary)
        destination=folder/model_id/WEIGHTS[model_id];destination.mkdir(parents=True,exist_ok=True)
        path=destination/'model.bin';offset=len(MAGIC);exported=[]
        with path.open('xb') as stream:
            stream.write(MAGIC)
            for entry in entries:
                boundary();stream.write(raw[entry['name']]);exported.append({**entry,'offset':offset});offset+=entry['bytes']
            stream.flush();os.fsync(stream.fileno())
        binary=c.artifact(path)
        tensors=c.save(destination/'state_tensors.json',dict(schema=TENSOR_SCHEMA,checkpoint=binary,
            tensors=exported,weights_sha256=WEIGHTS[model_id]))
        manifest=dict(schema=SCHEMA,model_id=model_id,checkpoint=binary,tensor_manifest=tensors,
            source_manifest=source_descriptor(model_id),source_checkpoint=source['checkpoint'],
            source_tensor_manifest=source['tensor_manifest'],source_commitment=c.artifact(c.COMMITMENT),
            metadata=source['metadata'],model_definition=c.artifact(architecture.MODEL_SOURCE),
            only_model_tensor_bytes=True,optimizer_or_rng_in_live_state=False)
        item=c.save(destination/'checkpoint_manifest.json',manifest)
        proof=verify_candidate_export(item,binary,boundary=boundary)
        if model_id=='parent':
            c.require(path.read_bytes()==parent_export.MODEL_BIN.read_bytes(),'EF8A same-route export matches independent native bytes')
        models[model_id]=item
        bindings[model_id]=dict(manifest=item,checkpoint=binary,state=binary,native_reference=binary,
            weights_sha256=WEIGHTS[model_id],source_checkpoint=source['checkpoint'])
        proofs[model_id]=c.save(destination/'export_proof.json',proof)
    return dict(models=models,bindings=bindings,proofs=proofs)


def candidate_sources(item, *, boundary=lambda:None):
    c.verify([item],boundary=boundary);manifest=c.read(c.resolve(item));model_id=manifest.get('model_id')
    c.require(set(manifest)=={'schema','model_id','checkpoint','tensor_manifest','source_manifest','source_checkpoint',
        'source_tensor_manifest','source_commitment','metadata','model_definition','only_model_tensor_bytes','optimizer_or_rng_in_live_state'}
        and manifest['schema']==SCHEMA and manifest['only_model_tensor_bytes'] is True and
        manifest['optimizer_or_rng_in_live_state'] is False,'Exact state-only schema')
    source,entries,raw_source=source_model_bytes(model_id,boundary=boundary)
    expected=dict(source_manifest=source_descriptor(model_id),source_checkpoint=source['checkpoint'],
        source_tensor_manifest=source['tensor_manifest'],source_commitment=c.artifact(c.COMMITMENT),
        metadata=source['metadata'],model_definition=c.artifact(architecture.MODEL_SOURCE))
    c.require(c.canonical({k:manifest[k] for k in expected})==c.canonical(expected),'Exact unmodified accepted provenance')
    c.verify([manifest['checkpoint'],manifest['tensor_manifest'],manifest['model_definition']],boundary=boundary)
    doc=c.read(c.resolve(manifest['tensor_manifest']));offset=len(MAGIC);expected_entries=[]
    for entry in entries:expected_entries.append({**entry,'offset':offset});offset+=entry['bytes']
    expected_doc=dict(schema=TENSOR_SCHEMA,checkpoint=manifest['checkpoint'],tensors=expected_entries,weights_sha256=WEIGHTS[model_id])
    c.require(c.canonical(doc)==c.canonical(expected_doc) and manifest['checkpoint']['bytes']==offset,'Exact state-only tensor inventory')
    raw=_binary_bytes(c.resolve(manifest['checkpoint']),doc['tensors'],boundary=boundary)
    c.require(raw==raw_source,'Every imported byte equals accepted source storage')
    return manifest,doc


def verify_candidate_export(item,binary,*,boundary=lambda:None):
    manifest,doc=candidate_sources(item,boundary=boundary)
    c.require(c.canonical(binary)==c.canonical(manifest['checkpoint']),'Identical live/native state file')
    return dict(status='passed',model_id=manifest['model_id'],manifest=item,reference=binary,
        weights_sha256=manifest['metadata']['weights_sha256'],tensors=len(doc['tensors']),
        optimizer_or_rng_restored=False,exact_float32_bytes=True)


def load_candidate(item, *, boundary=lambda:None):
    """Same exact state-only CPU route for parent and both learned networks."""
    import torch
    manifest,doc=candidate_sources(item,boundary=boundary)
    raw=_binary_bytes(c.resolve(manifest['checkpoint']),doc['tensors'],boundary=boundary)
    model=architecture._source_namespace()['EntityTransformer']();state={}
    for entry in doc['tensors']:
        value=torch.frombuffer(bytearray(raw[entry['name']]),dtype=torch.float32).clone().reshape(entry['shape'])
        c.require(value.numpy().tobytes()==raw[entry['name']],'Bit-preserving float32 construction')
        state[entry['name']]=value
    model.load_state_dict(state,strict=True);model.eval();architecture.validate_architecture(model)
    c.require(architecture.state_digest(model)==WEIGHTS[manifest['model_id']] and
        architecture.group_digests(model)==manifest['metadata']['group_sha256'],'Exact loaded groups and weights')
    return model,manifest


def load_training_reference(model_id, *, boundary=lambda:None):
    """Independent source-checkpoint decoding, exclusively for fixed qualification.

    The accepted checkpoint payload validator is reused, but optimizer creation,
    optimizer loading and RNG restoration in its training loader are excluded.
    """
    if model_id=='parent':return architecture.load_parent()
    from tools.splendorust_training4096_20261120 import fit
    payload,manifest=fit.checkpoint_payload(source_descriptor(model_id),boundary=boundary)
    model=architecture._source_namespace()['EntityTransformer']()
    model.load_state_dict(payload['state_dict'],strict=True);model.eval();architecture.validate_architecture(model)
    c.require(architecture.state_digest(model)==WEIGHTS[model_id],'Independent direct training state decoding')
    return model


