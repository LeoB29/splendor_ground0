"""Postcommit descriptive diagnostics; never choose a seed or gate live play."""
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from itertools import zip_longest

from . import common as c, fit, seal
from tools.splendorust_full_corpus_20261110 import targets

MODEL_IDS=('larger_r0',*c.FIT_IDS,'EF8A_anchor')


def panel(index,per_game=4):
    c.require(type(per_game) is int and per_game==4,'Fixed training panel, four roots per game')
    groups=defaultdict(list)
    for i,row in enumerate(index):groups[row['game_index']].append(i)
    selected=[]
    for game,indices in sorted(groups.items()):
        selected.extend(sorted(sorted(indices,key=lambda i:(c.digest([c.STUDY,'train_panel',game,index[i]['ply']]),i))[:per_game]))
    return selected


def metrics(example,output):
    prediction=fit.numeric_base.prediction_row(example,output)
    loss=targets.prediction_losses(prediction)
    entropy=-math.fsum(p*math.log(p) for p in example['policy'] if p>0.)
    terminal=example['terminal_value']
    return dict(policy_ce=loss['policy'],teacher_entropy=entropy,policy_kl=max(0.,loss['policy']-entropy),
        mixed_value_mse=loss['value'],terminal_value_mse=math.fsum((v-targets.f32(t))**2 for v,t in zip(output[81:],terminal))/2.)


def model_from_commitment(model_id,plan,commitment,boundary):
    if model_id=='larger_r0':return fit.load_parent(plan,boundary)
    if model_id=='EF8A_anchor':
        # The original model is an explicitly named diagnostic anchor, never an
        # initializer/reference fallback for either new fit or live comparison.
        model=fit.architecture.load_parent()
        c.require(fit.architecture.state_digest(model)==fit.parent_export.WEIGHTS['parent'],'Explicit fixed EF8A anchor')
        return model
    row=next(x for x in commitment['models'] if x['id']==model_id)
    payload,manifest=fit.checkpoint_payload(row['checkpoint'],boundary)
    model=fit.architecture._source_namespace()['EntityTransformer']()
    model.load_state_dict(payload['state_dict'],strict=True);model.eval();fit.architecture.validate_architecture(model)
    c.require(fit.architecture.state_digest(model)==row['weights_sha256'],'Exact committed candidate; no optimizer restored')
    return model


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:groups[(row['split'],row['game_index'])].append(row['metrics'])
    games=[]
    for (split,game),values in sorted(groups.items()):
        games.append(dict(split=split,game_index=game,roots=len(values),
            **{key:math.fsum(v[key] for v in values)/len(values) for key in values[0]}))
    result={}
    splits=sorted({g['split'] for g in games})
    if {'validation','offline'}<=set(splits):splits.append('assessment')
    for split in splits:
        selected=[g for g in games if g['split']==split or split=='assessment' and g['split'] in ('validation','offline')]
        keys=[k for k in selected[0] if k not in ('split','game_index','roots')]
        result[split]=dict(games=len(selected),roots=sum(g['roots'] for g in selected),
            equal_game_means={key:math.fsum(g[key] for g in selected)/len(selected) for key in keys})
    return dict(games=games,splits=result)


def paired_interval(values,*,draws=20000,seed=202611251,boundary=lambda:None):
    import numpy as np
    c.require(draws==20000 and seed==202611251,'Prospective descriptive bootstrap settings')
    values=np.asarray(values,dtype=np.float64);c.require(values.ndim==1 and len(values)>0 and np.isfinite(values).all(),'Finite paired game effects')
    rng=np.random.default_rng(seed);replicates=[]
    for start in range(0,draws,64):
        boundary();indices=rng.integers(0,len(values),size=(min(64,draws-start),len(values)))
        replicates.extend(values[indices].mean(axis=1).tolist())
    return dict(mean=float(values.mean()),interval95=[float(x) for x in np.quantile(replicates,[.025,.975])],
        games=len(values),draws=draws,seed=seed,unit='whole_game',descriptive_only=True)


def comparisons(summaries,boundary=lambda:None):
    reference={(r['split'],r['game_index']):r for r in summaries['larger_r0']['games']}
    output={}
    for model in MODEL_IDS:
        if model=='larger_r0':continue
        rows={(r['split'],r['game_index']):r for r in summaries[model]['games']}
        c.require(set(rows)==set(reference),'Same complete games in every descriptive comparison')
        output[model]={}
        splits=sorted({s for s,g in reference})
        if {'validation','offline'}<=set(splits):splits.append('assessment')
        for split in splits:
            keys=sorted(k for k in reference if k[0]==split or split=='assessment' and k[0] in ('validation','offline'))
            output[model][split]={metric:paired_interval([rows[k][metric]-reference[k][metric] for k in keys],boundary=boundary)
                for metric in ('policy_ce','policy_kl','mixed_value_mse','terminal_value_mse')}
            base=math.fsum(reference[k]['policy_kl'] for k in keys)/len(keys)
            learned=math.fsum(rows[k]['policy_kl'] for k in keys)/len(keys)
            output[model][split]['teacher_gap_closed_fraction']=None if base<=0 else (base-learned)/base
    return output


def output_drift(predictions,boundary=lambda:None):
    """Equal-game prediction displacement from both fixed anchors; saved-only."""
    result={}
    for anchor in ('larger_r0','EF8A_anchor'):
        result[anchor]={}
        for model_id in MODEL_IDS:
            boundary();items=[predictions[anchor],predictions[model_id]];c.verify(items,boundary);rows=[]
            with c.resolve(items[0]).open(encoding='utf-8') as left,c.resolve(items[1]).open(encoding='utf-8') as right:
                for a,b in zip_longest(left,right):
                    c.require(a is not None and b is not None,'Identical complete drift inputs')
                    first=json.loads(a,object_pairs_hook=c._unique);second=json.loads(b,object_pairs_hook=c._unique)
                    c.require(all(first[k]==second[k] for k in ('game_index','ply','split','row_sha256','root_input_sha256')),
                        'Same position and actor orientation for drift')
                    diff=[y-x for x,y in zip(first['output83'][81:],second['output83'][81:],strict=True)]
                    c.require(len(diff)==2 and all(math.isfinite(x) for x in diff),'Finite full value-head outputs')
                    rows.append(dict(split=first['split'],game_index=first['game_index'],metrics=dict(
                        value_output_mse=math.fsum(x*x for x in diff)/2.,value_output_mean_absolute=math.fsum(abs(x) for x in diff)/2.)))
                    if len(rows)%128==0:boundary()
            result[anchor][model_id]=summarize(rows)
    return result


def saved_state(model_id,commitment,boundary):
    """Tensor decoding only, never construction or forward evaluation."""
    if model_id in ('larger_r0','EF8A_anchor'):
        import numpy as np
        import torch
        _,entries,raw=fit.parent_export.source_model_bytes('parent' if model_id=='EF8A_anchor' else model_id,boundary=boundary)
        return {e['name']:torch.from_numpy(np.frombuffer(raw[e['name']],dtype='<f4').copy().reshape(e['shape'])) for e in entries}
    row=next(x for x in commitment['models'] if x['id']==model_id)
    payload,_=fit.checkpoint_payload(row['checkpoint'],boundary)
    return payload['state_dict']


def run(plan,commitment_item,training,assessment,folder,boundary=lambda:None):
    import torch
    c.validate_plan(plan);release=assessment.release;seal.require_release(release,boundary)
    c.require(release.commitment==commitment_item and training.role=='train' and assessment.role=='assessment',
        'Only explicitly released held-out assessment and training-only panel')
    commitment=seal.validate_commitment(commitment_item,boundary);seal.mark_opened(release,boundary)
    expected=plan['assessment']
    c.require(expected['models']==list(MODEL_IDS) and expected['bootstrap_draws']==20000
        and expected['bootstrap_seed']==202611251 and expected['training_panel_roots_per_game']==4
        and expected['weighting']=='equal_game_means' and expected['live_launch_selection_gate'] is False,
        'Fixed descriptive assessment, no seed/model selection')
    folder=Path(folder);selected=panel(training.index);datasets=[(training,selected),(assessment,list(range(len(assessment))))]
    summaries={};predictions={};calls={};weight_drift={}
    parent=fit.load_parent(plan,boundary);parent_state={k:v.clone() for k,v in parent.state_dict().items()};del parent
    for model_id in MODEL_IDS:
        boundary();model=model_from_commitment(model_id,plan,commitment,boundary);model.eval()
        weights_before=fit.architecture.state_digest(model)
        weight_drift[model_id]=fit.numeric_base.parameter_displacement(model.state_dict(),parent_state)
        path=c.destination(folder/'predictions'/f'{model_id}.jsonl');rows=[];forward_calls=0
        with path.open('xb') as stream,torch.inference_mode():
            for dataset,indices in datasets:
                for begin in range(0,len(indices),32):
                    boundary();batch_indices=indices[begin:begin+32];examples=[dataset[i] for i in batch_indices]
                    outputs=fit.architecture.tensor_forward(model,dataset.collate(batch_indices)['tokens']).tolist();forward_calls+=1
                    for example,output in zip(examples,outputs,strict=True):
                        value=dict(game_index=example['game_index'],ply=example['ply'],split=example['split'],
                            row_sha256=example['row_sha256'],root_input_sha256=example['root_input_sha256'],
                            output83=output,metrics=metrics(example,output))
                        stream.write((c.canonical(value)+'\n').encode());rows.append(value)
            stream.flush();os.fsync(stream.fileno())
        c.require(fit.architecture.state_digest(model)==weights_before,'Evaluation never updates the network')
        summaries[model_id]=summarize(rows);predictions[model_id]=c.artifact(path);calls[model_id]=forward_calls
        del model,rows
    result=dict(schema='cycle2_offline_result_v1',status='completed',commitment=commitment_item,
        training_cache=training.acceptance,assessment_cache=assessment.acceptance,predictions=predictions,
        summaries=summaries,paired_descriptive_comparisons=comparisons(summaries,boundary),
        value_output_drift=output_drift(predictions,boundary),primary_descriptive_partition='assessment',
        parameter_displacement_from_r0=weight_drift,forward_calls=calls,
        reference='larger_r0',permanent_anchor='EF8A_anchor',weighting='equal_game_means',
        live_candidates=list(c.FIT_IDS),offline_selects_or_gates_live=False,optimizer_calls=0,
        automatic_promotion=False,**c.IDENTITY)
    return c.save(folder/'offline_result.json',result)


def audit(item,training,assessment,boundary=lambda:None):
    """Recompute all reported losses from saved float32 outputs, without models."""
    value=c.read_bound(item,boundary);c.require(value['schema']=='cycle2_offline_result_v1' and value['status']=='completed'
        and value['live_candidates']==list(c.FIT_IDS) and value['offline_selects_or_gates_live'] is False,
        'Descriptive fixed-model assessment only')
    seal.require_release(assessment.release,boundary)
    c.require(value['training_cache']==training.acceptance and value['assessment_cache']==assessment.acceptance
        and value['commitment']==assessment.release.commitment and value['primary_descriptive_partition']=='assessment'
        and value['reference']=='larger_r0' and value['permanent_anchor']=='EF8A_anchor'
        and value['optimizer_calls']==0 and value['automatic_promotion'] is False,'Exact fixed diagnostic inputs and scope')
    indices=[(training,i) for i in panel(training.index)]+[(assessment,i) for i in range(len(assessment))]
    summaries={}
    for model_id in MODEL_IDS:
        descriptor=value['predictions'][model_id];c.verify([descriptor],boundary);rows=[]
        with c.resolve(descriptor).open('r',encoding='utf-8') as stream:
            for position,line in enumerate(stream):
                boundary();c.require(position<len(indices),'No excess prediction row')
                row=json.loads(line,object_pairs_hook=c._unique);dataset,index=indices[position];example=dataset[index]
                c.require(all(row[k]==example[k] for k in ('game_index','ply','split','row_sha256','root_input_sha256'))
                    and row['metrics']==metrics(example,row['output83']),'Every exact source input and independently recomputed loss')
                rows.append(row)
        c.require(len(rows)==len(indices),'Every expected prediction present');summaries[model_id]=summarize(rows)
    c.require(summaries==value['summaries'] and comparisons(summaries,boundary)==value['paired_descriptive_comparisons'],
        'Exact equal-game aggregation and all fixed paired bootstrap draws')
    c.require(output_drift(value['predictions'],boundary)==value['value_output_drift'],'Every saved value displacement from both anchors')
    commitment=seal.validate_commitment(value['commitment'],boundary);parent=saved_state('larger_r0',commitment,boundary)
    for model_id in MODEL_IDS:
        state=saved_state(model_id,commitment,boundary)
        c.require(fit.numeric_base.parameter_displacement(state,parent)==value['parameter_displacement_from_r0'][model_id],
            'Independent parameter displacement from authenticated saved tensor bits')
        expected_calls=(len(panel(training.index))+31)//32+(len(assessment)+31)//32
        c.require(type(value['forward_calls'][model_id]) is int and value['forward_calls'][model_id]==expected_calls,
            'Fixed evaluator full and partial batch counts')
        del state
    return dict(schema='cycle2_offline_audit_v1',status='passed',result=item,all_predictions_checked=True,
        all_loss_arithmetic_checked=True,all_game_aggregation_checked=True,all_reported_drift_checked=True,
        model_calls=0,new_games=0)
