"""Streaming corrected r0 targets and independently checked memory-mapped batches."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path

from . import common as c
from tools.splendorust_cycle2_collection_20261125_v2 import data as source, schedule
from tools.splendorust_full_corpus_20261110 import targets

LAYOUT={'tokens':('float32',(31,48)),'policy':('float32',(81,)),'mask':('bool',(81,))}


def validate_collection_exit(acceptance_item,execution_item,boundary=lambda:None):
    from tools.splendorust_cycle2_20261125.execution_v3 import validate_exit
    exited=c.read_bound(execution_item,boundary);outer=validate_exit(exited)
    request=c.read_bound(exited['request'],boundary)
    c.require(request['component']=='collection' and request['mode']=='acceptance'
        and outer['payload']['result']==acceptance_item,'Exact actual independently accepted collection execution')
    return exited


def collection_manifest(acceptance_item,role,boundary=lambda:None,*,acceptance_exit=None,release=None):
    c.require(role in ('train','assessment'),'Explicit corpus role')
    if role=='assessment':
        from . import seal
        seal.require_release(release,boundary)
        population=c.read_bound(release.commitment,boundary)['sealed_population']
        c.require(acceptance_item==population['collection_acceptance'] and acceptance_exit==population['collection_acceptance_exit'],
            'Only the originally committed collector population can open assessment')
    validate_collection_exit(acceptance_item,acceptance_exit,boundary)
    accepted=c.read_bound(acceptance_item,boundary)
    c.require(accepted['status']=='accepted_cycle2_collection' and accepted['teacher']['model_id']=='larger_r0'
        and accepted['teacher']['weights_sha256']==c.PARENT_WEIGHTS,'Accepted corrected collection by adopted teacher')
    key='training_manifest' if role=='train' else 'assessment_manifest'
    item=accepted[key]
    if role=='assessment':
        c.require(item==population['assessment_manifest'] and accepted['plan']==population['plan']
            and accepted['schedule']==population['schedule'],'Exact sealed manifest before opening any assessment document')
    manifest=c.read_bound(item,boundary)
    specs=schedule.build()['specifications']
    specs=[s for s in specs if (s['split']=='train')==(role=='train')]
    c.require(len(specs)==(4096 if role=='train' else 256),'Prospective independent game counts')
    source.validate_manifest(manifest,specs)
    c.require(manifest['role']==role and manifest['teacher']==accepted['teacher']
        and manifest['plan']==accepted['plan'] and manifest['schedule']==accepted['schedule'],
        'Exact role source freeze, teacher and schedule')
    c.verify([accepted['plan'],accepted['schedule']],boundary)
    c.require(c.read_bound(accepted['schedule'],boundary)==schedule.build(),'Exact new independent schedule')
    return manifest,item


def index_row(example,spec):
    keys=('ply','actor','canonical_players','observer_sha256','row_sha256','root_input_sha256')
    row={k:deepcopy(example[k]) for k in keys}
    row.update(game_id=spec['game_id'],game_index=spec['game_index'],split=spec['split'],route='cpu',
        terminal_value=deepcopy(example['value']),root_q_win_credit=example['root_q_win_credit'],
        root_q_signed=2.*example['root_q_win_credit']-1.,root_q_source=deepcopy(example['source_move']))
    return targets.for_arm(row,'mixed')


def _feature_bytes(examples):
    arrays=source.collate_arrays(examples,[1.]*len(examples))
    return {key:arrays[key].tobytes(order='C') for key in LAYOUT}


def open_features(items,n,boundary=lambda:None):
    """The same authenticated mmap path for structural fixtures and real data."""
    import numpy as np
    c.require(type(n) is int and 0<n<=4096*2000,'Bounded actual feature rows')
    c.require(set(items)==set(LAYOUT),'Only exact three feature arrays')
    c.verify(list(items.values()),boundary);arrays={}
    for key,(dtype,shape) in LAYOUT.items():
        c.require(items[key]['bytes']==n*math.prod(shape)*np.dtype(dtype).itemsize,'Exact raw cache extent')
        arrays[key]=np.memmap(c.resolve(items[key]),mode='r',dtype=dtype,shape=(n,*shape))
    return arrays


def feature_example(index_row,arrays,index):
    row=dict(index_row);row.update(tokens=arrays['tokens'][index].reshape(-1).tolist(),
        policy=arrays['policy'][index].tolist(),mask=arrays['mask'][index].tolist())
    return row


def collate_features(examples):
    return source.collate_arrays(examples,[1.]*len(examples))


def build(acceptance_item,role,folder,boundary=lambda:None,*,acceptance_exit=None,release=None):
    manifest,source_item=collection_manifest(acceptance_item,role,boundary,acceptance_exit=acceptance_exit,release=release)
    folder=Path(folder);ranges=[];count=0;target_hash=hashlib.sha256()
    paths={key:c.destination(folder/(key+'.raw')) for key in LAYOUT};index_path=c.destination(folder/'index.jsonl')
    with ExitStack() as stack:
        streams={key:stack.enter_context(path.open('xb')) for key,path in paths.items()}
        index_stream=stack.enter_context(index_path.open('xb'))
        for entry in manifest['games']:
            boundary()
            if role=='assessment':
                from . import seal
                seal.require_release(release,boundary)
            loaded=source.load_game(entry['document'],entry['spec'],boundary=boundary)
            examples=loaded['examples'];start=count
            for offset in range(0,len(examples),32):
                for key,value in _feature_bytes(examples[offset:offset+32]).items():streams[key].write(value)
            for example in examples:
                row=index_row(example,entry['spec']);raw=(c.canonical(row)+'\n').encode()
                index_stream.write(raw);target_hash.update(raw);count+=1
            ranges.append(dict(spec=entry['spec'],document=entry['document'],start=start,stop=count,
                exclusions=loaded['exclusions'],plies=loaded['plies']))
        for stream in [*streams.values(),index_stream]:stream.flush();os.fsync(stream.fileno())
    c.require(count>0 and count<=(4096 if role=='train' else 256)*2000,'All bounded genuine roots')
    value=dict(schema='cycle2_cache_v1',role=role,collection_acceptance=acceptance_item,
        collection_acceptance_exit=acceptance_exit,source_manifest=source_item,
        rows=count,arrays={k:c.artifact(p) for k,p in paths.items()},index=c.artifact(index_path),
        game_ranges=ranges,target_sources_sha256=target_hash.hexdigest(),games=len(ranges),
        commitment=None if release is None else release.commitment,teacher_weights_sha256=c.PARENT_WEIGHTS,
        qualification_only=False,historical_data_relabelled=False,**c.IDENTITY)
    return c.save(folder/'cache_manifest.json',value)


def open_cache(manifest_item,boundary=lambda:None,*,release=None):
    import numpy as np
    manifest=c.read_bound(manifest_item,boundary)
    c.require(manifest['schema']=='cycle2_cache_v1' and manifest['role'] in ('train','assessment','engineering')
        and all(manifest[k]==v for k,v in c.IDENTITY.items()) and manifest['historical_data_relabelled'] is False
        and manifest['teacher_weights_sha256']==c.PARENT_WEIGHTS,'Corrected cache and adopted teacher identity')
    c.require(type(manifest['qualification_only']) is bool and manifest['qualification_only']==(manifest['role']=='engineering'),
        'Disposable qualification caches cannot masquerade as training')
    if manifest['role']=='assessment':
        from . import seal
        seal.require_release(release,boundary)
        c.require(manifest['commitment']==release.commitment,'Exact sealed assessment release')
    else:c.require(manifest['commitment'] is None,'Training cannot borrow assessment release')
    n=manifest['rows'];c.require(type(n) is int and n>0,'Nonempty actual root count')
    c.verify([manifest['index']],boundary)
    arrays=open_features(manifest['arrays'],n,boundary)
    index=[];target_hash=hashlib.sha256()
    with c.resolve(manifest['index']).open('rb') as stream:
        for raw in stream:
            if len(index)%128==0:boundary()
            row=json.loads(raw,object_pairs_hook=c._unique)
            c.require(raw==(c.canonical(row)+'\n').encode(),'Canonical retained index');targets.validate(row)
            c.require(row['split'] in ({'train'} if manifest['role']=='train' else
                {'engineering'} if manifest['role']=='engineering' else {'validation','offline'}),'No split leakage into arrays')
            target_hash.update(raw);index.append(row)
    c.require(len(index)==n and target_hash.hexdigest()==manifest['target_sources_sha256'],'Complete target/source identity stream')
    return manifest,index,arrays


def audit(manifest_item,folder,boundary=lambda:None,*,release=None):
    import numpy as np
    manifest,index,arrays=open_cache(manifest_item,boundary,release=release)
    source_manifest,source_item=collection_manifest(manifest['collection_acceptance'],manifest['role'],boundary,
        acceptance_exit=manifest['collection_acceptance_exit'],release=release)
    c.require(source_item==manifest['source_manifest'] and len(source_manifest['games'])==manifest['games']
        and len(manifest['game_ranges'])==manifest['games'],'Exact all-game source projection')
    offset=0
    for entry,span in zip(source_manifest['games'],manifest['game_ranges'],strict=True):
        boundary();loaded=source.load_game(entry['document'],entry['spec'],boundary=boundary)
        expected=dict(spec=entry['spec'],document=entry['document'],start=offset,stop=offset+len(loaded['examples']),
            exclusions=loaded['exclusions'],plies=loaded['plies'])
        c.require(span==expected,'Independent complete game range and eligibility')
        for example in loaded['examples']:
            row=index_row(example,entry['spec']);c.require(index[offset]==row,'Exact actor/source/outcome/Q labels')
            for key,(dtype,shape) in LAYOUT.items():
                expected_array=np.asarray(example[key],dtype=dtype).reshape(shape)
                c.require(expected_array.tobytes()==arrays[key][offset].tobytes(),'Independent corrected feature bytes '+key)
            offset+=1
    c.require(offset==manifest['rows'],'Every eligible source root independently checked')
    return c.save(Path(folder)/'cache_acceptance.json',dict(schema='cycle2_cache_acceptance_v1',status='independently_verified',
        manifest=manifest_item,role=manifest['role'],rows=offset,games=manifest['games'],all_source_rows_checked=True,
        all_feature_bytes_checked=True,all_q_actor_and_terminal_targets_checked=True,models=0,optimizer_calls=0,**c.IDENTITY))


class Dataset:
    def __init__(self,acceptance,boundary=lambda:None,*,release=None):
        value=c.read_bound(acceptance,boundary)
        c.require(value['schema']=='cycle2_cache_acceptance_v1' and value['status']=='independently_verified'
            and all(value[k] is True for k in ('all_source_rows_checked','all_feature_bytes_checked','all_q_actor_and_terminal_targets_checked')),
            'Only independently audited actual corrected cache')
        manifest,self.index,self.arrays=open_cache(value['manifest'],boundary,release=release)
        c.require(value['rows']==manifest['rows'] and value['role']==manifest['role'] and value['games']==manifest['games'],
            'Exact independently checked role/count')
        self.role=manifest['role'];self.acceptance=acceptance;self.manifest=manifest;self.release=release
    def __len__(self):return len(self.index)
    def __getitem__(self,index):
        c.require(type(index) is int and 0<=index<len(self),'Exact cache index')
        if self.role=='assessment':
            from . import seal
            seal.require_release(self.release)
        return feature_example(self.index[index],self.arrays,index)
    def collate(self,indices):
        import torch
        examples=[self[i] for i in indices]
        for row in examples:targets.validate(row)
        arrays=collate_features(examples)
        batch={k:torch.from_numpy(v.copy()) for k,v in arrays.items()}
        batch['value']=torch.tensor([x['value'] for x in examples],dtype=torch.float32)
        c.require(batch['value'].shape==(len(indices),2) and bool(torch.isfinite(batch['value']).all())
            and bool((batch['value'].sum(dim=1)==0).all()),'Exact actor-relative mixed tensor target')
        return batch
