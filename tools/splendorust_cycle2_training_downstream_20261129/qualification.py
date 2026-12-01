"""Actual corrected-data/cache and adopted-parent update checks, excluded from fits."""
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path

from . import common as c, corpus, fit
from tools.splendorust_cycle2_collection_20261125_v3 import data as source, schedule


def structural_cache(qualification_exit,folder,boundary=lambda:None):
    """No outcomes invented: replay actual structural features through fit I/O."""
    from tools.splendorust_cycle2_20261125.execution_v4 import validate_exit
    exited=c.read_bound(qualification_exit,boundary);outer=validate_exit(exited)
    request=c.read_bound(exited['request'],boundary)
    c.require(request['component']=='collection' and request['mode']=='qualification',
        'Actual qualified collector role, not a generic successful process')
    payload=outer['payload'];proof=c.read_bound(payload['result'],boundary)
    c.require(proof['status']=='passed_actual_collector_counterexamples','Actual collector counterexamples passed')
    cases=source.accepted.build_qualification_cases();rows=[];items=[];eligible=[]
    for comparison in proof['comparisons']:
        item=comparison['source'];row=source.c.read_artifact(item,boundary);decoded=source.decode_row(row)
        rows.append(row);items.append(item)
        if decoded['eligible']:eligible.append(decoded)
    checked=source.accepted.qualify_captured_rows(cases,rows,boundary=boundary)
    c.require(checked==proof['loader'],'Same all-six-face/actor/noble/gold/private-world and rejection cases')
    folder=Path(folder);descriptors={}
    for key,raw in corpus._feature_bytes(eligible).items():
        path=c.destination(folder/(key+'.raw'))
        with path.open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        descriptors[key]=c.artifact(path)
    index=[{k:x[k] for k in ('ply','actor','canonical_players','observer_sha256','row_sha256','root_input_sha256')} for x in eligible]
    index_item=c.save(folder/'feature_index.json',index);loaded_index=c.read_bound(index_item,boundary)
    arrays=corpus.open_features(descriptors,len(index),boundary)
    restored=[corpus.feature_example(row,arrays,i) for i,row in enumerate(loaded_index)]
    actual=corpus.collate_features(restored);expected=source.collate_arrays(eligible,[1.]*len(eligible))
    c.require(all(actual[k].tobytes()==expected[k].tobytes() for k in expected)
        and loaded_index==index,'Structural inputs preserve every production writer/mmap/index/batch bit')
    return dict(status='passed',collector_exit=qualification_exit,collector_result=payload['result'],
        source_rows=items,loader=checked,arrays=descriptors,index=index_item,
        production_features_exercised=True,terminal_labels_fabricated=False,optimizer_calls=0)


def engineering_cache(entries,folder,boundary=lambda:None):
    """Read only the four excluded complete games; use the production cache reader."""
    c.require([x['spec'] for x in entries]==schedule.engineering(),'Exact four excluded engineering games')
    folder=Path(folder);source_item=c.save(folder/'engineering_sources.json',dict(games=entries,qualification_only=True))
    paths={key:c.destination(folder/(key+'.raw')) for key in corpus.LAYOUT};index_path=c.destination(folder/'index.jsonl')
    rows=[];ranges=[];offset=0;target_hash=hashlib.sha256()
    with ExitStack() as stack:
        streams={key:stack.enter_context(path.open('xb')) for key,path in paths.items()}
        index_stream=stack.enter_context(index_path.open('xb'))
        for entry in entries:
            loaded=source.load_game(entry['document'],entry['spec'],boundary=boundary);examples=loaded['examples'];start=offset
            for begin in range(0,len(examples),32):
                for key,data in corpus._feature_bytes(examples[begin:begin+32]).items():streams[key].write(data)
            for example in examples:
                row=corpus.index_row(example,entry['spec']);raw=(c.canonical(row)+'\n').encode()
                index_stream.write(raw);target_hash.update(raw);rows.append(example);offset+=1
            ranges.append(dict(spec=entry['spec'],document=entry['document'],start=start,stop=offset,
                exclusions=loaded['exclusions'],plies=loaded['plies']))
        for stream in [*streams.values(),index_stream]:stream.flush();os.fsync(stream.fileno())
    manifest=c.save(folder/'cache_manifest.json',dict(schema='cycle2_cache_v1',role='engineering',qualification_only=True,
        collection_acceptance=source_item,source_manifest=source_item,rows=offset,arrays={k:c.artifact(v) for k,v in paths.items()},
        index=c.artifact(index_path),game_ranges=ranges,target_sources_sha256=target_hash.hexdigest(),games=4,commitment=None,
        teacher_weights_sha256=c.PARENT_WEIGHTS,historical_data_relabelled=False,**c.IDENTITY))
    parsed,index,arrays=corpus.open_cache(manifest,boundary)
    import numpy as np
    for i,example in enumerate(rows):
        boundary();c.require(index[i]==corpus.index_row(example,entries[next(j for j,r in enumerate(ranges) if r['start']<=i<r['stop'])]['spec']),
            'Actual production index preserves actor/Q/official targets')
        for key,(dtype,shape) in corpus.LAYOUT.items():
            c.require(np.asarray(example[key],dtype=dtype).reshape(shape).tobytes()==arrays[key][i].tobytes(),
                'Actual production mmap preserves corrected encoded bytes')
    acceptance=c.save(folder/'cache_acceptance.json',dict(schema='cycle2_cache_acceptance_v1',status='independently_verified',
        manifest=manifest,role='engineering',rows=offset,games=4,all_source_rows_checked=True,
        all_feature_bytes_checked=True,all_q_actor_and_terminal_targets_checked=True,qualification_only=True,**c.IDENTITY))
    dataset=corpus.Dataset(acceptance,boundary)
    for begin in range(0,len(dataset),32):
        indices=list(range(begin,min(begin+32,len(dataset))));actual=dataset.collate(indices)
        expected=source.collate_arrays(rows[begin:begin+len(indices)],[1.]*len(indices))
        c.require(all(actual[k].numpy().tobytes()==expected[k].tobytes() for k in expected),
            'Actual fitting batch retains corrected legal features and equal weights')
    return dataset


def run(plan,inputs,folder,boundary=lambda:None):
    c.validate_plan(plan);folder=Path(folder)
    structural=structural_cache(inputs['collection_qualification_exit'],folder/'structural',boundary)
    dataset=engineering_cache(inputs['engineering_games'],folder/'cache',boundary)
    c.require(len(dataset)>=32,'Genuine excluded roots for every full/partial qualification batch')
    cases=[]
    for fit_id in c.FIT_IDS:
        for size in (32,31,3,1):
            boundary();label=f'{fit_id}_{size}';location=folder/'cases'/label
            indices=list(range(size));order_item=c.save(location/'fixed_batch.json',dict(indices=indices,qualification_only=True))
            meta=fit.metadata(plan,fit_id,dataset.acceptance,order_item,size,qualification=True)
            fit.seed_rng(fit_id);model=fit.load_parent(plan,boundary);opt=fit.make_optimizer(model,'joint')
            c.require(not opt.state,'Every fixture uses fresh AdamW')
            before=fit.save_checkpoint(model,opt,0,meta,location/'before',boundary)
            batch=dataset.collate(indices);update=fit.recorded_step(model,opt,batch,'joint',boundary=boundary)
            expected=fit.save_checkpoint(model,opt,1,meta,location/'after',boundary)
            del model,opt
            model,opt,_=fit.restore_checkpoint(before,boundary)
            repeated=fit.recorded_step(model,opt,dataset.collate(indices),'joint',boundary=boundary)
            fit.numeric.compare_update(repeated,update)
            actual=fit.save_checkpoint(model,opt,1,meta,location/'replayed',boundary)
            ep,em=fit.checkpoint_payload(expected,boundary);ap,am=fit.checkpoint_payload(actual,boundary)
            c.require(em['tree_sha256']==am['tree_sha256'],'Every full/partial model, AdamW and RNG bit reproduces')
            stats=fit.numeric.saved_batch_statistics([dataset[i] for i in indices],update['outputs83'])
            c.require(all(abs(stats[k]-update[k])<=2e-5*max(1.,abs(stats[k])) for k in stats),'Independent actual-batch arithmetic')
            cases.append(dict(fit_id=fit_id,batch_size=size,before=before,expected=expected,replayed=actual,
                update=update,repeated_update=repeated,tree_sha256=em['tree_sha256'],exact=True))
            del model,opt,ep,ap
    result=dict(schema='cycle2_training_qualification_v1',status='passed',collection_qualification_exit=inputs['collection_qualification_exit'],
        structural=structural,engineering_cache=dataset.acceptance,cases=cases,optimizer_calls=16,scientific_optimizer_calls=0,
        initializer_weights_sha256=c.PARENT_WEIGHTS,old_optimizer_or_rng_restored_as_initializer=False,
        actual_production_cache_and_batch_checked=True,full_and_partial_batches_exact=True,
        assessment_records_read=0,production_fit_launched=False,**c.IDENTITY)
    return c.save(folder/'qualification.json',result)
