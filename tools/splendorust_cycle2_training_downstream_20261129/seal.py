"""Both predeclared endpoints must be committed before assessment I/O."""
from dataclasses import dataclass
from pathlib import Path
from . import common as c

_TOKEN=object()


@dataclass(frozen=True)
class Release:
    commitment:dict
    fingerprint:str
    token:object


def validate_execution(item,result_item,boundary=lambda:None,*,mode=None,expected_inputs=None):
    """Root owner supplies its independently observed successful stage receipt."""
    value=c.read_bound(item,boundary)
    from tools.splendorust_cycle2_downstream_20261129.training_execution import validate_exit
    outer=validate_exit(value)
    c.require(type(outer['payload']) is dict and outer['payload']['result']==result_item,
        'Native observed outer result binds the exact inner fit/audit artifact')
    request=c.read_bound(value['request'],boundary)
    c.require(request['component']=='training' and (mode is None or request['mode']==mode),
        'Exact requested training role and seed')
    if expected_inputs is not None:
        c.require(request['inputs']==expected_inputs,'Exact independently bound input descriptors for this role')
    c.verify([result_item],boundary)
    return value


def sealed_population(cache_item,boundary=lambda:None):
    """Read only accepted metadata, never sealed assessment manifest/game bytes."""
    from . import corpus
    accepted_cache=c.read_bound(cache_item,boundary)
    c.require(accepted_cache['schema']=='cycle2_cache_acceptance_v1' and accepted_cache['status']=='independently_verified'
        and accepted_cache['role']=='train','Committed population comes from the independently accepted training cache')
    cache=c.read_bound(accepted_cache['manifest'],boundary)
    c.require(cache['schema']=='cycle2_cache_v1' and cache['role']=='train' and cache['qualification_only'] is False,
        'No engineering or assessment cache can select the sealed population')
    item=cache['collection_acceptance'];exit_item=cache['collection_acceptance_exit']
    corpus.validate_collection_exit(item,exit_item,boundary)
    accepted=c.read_bound(item,boundary)
    c.require(accepted['status']=='accepted_cycle2_collection' and accepted['teacher']['model_id']=='larger_r0'
        and accepted['teacher']['weights_sha256']==c.PARENT_WEIGHTS
        and accepted['training_manifest']==cache['source_manifest'],'Exact accepted source of the fitted training corpus')
    assessment=accepted['assessment_manifest']
    # Resolve verifies descriptor syntax/path safety, not its sealed contents.
    c.resolve(assessment)
    return dict(training_cache_acceptance=cache_item,training_cache_manifest=accepted_cache['manifest'],
        collection_acceptance=item,collection_acceptance_exit=exit_item,training_manifest=accepted['training_manifest'],
        assessment_manifest=assessment,plan=accepted['plan'],schedule=accepted['schedule'])


def commit(plan,records,folder,boundary=lambda:None):
    c.validate_plan(plan)
    c.require([row['fit_id'] for row in records]==list(c.FIT_IDS),'Both fixed seeds, no seed selection')
    c.require(not (c.ROOT/c.OUTPUT/'assessment_opened.json').exists(),'No new commitment after assessment opens')
    models=[];cache=None
    for row in records:
        boundary();result=c.read_bound(row['fit_result'],boundary);proof=c.read_bound(row['fit_audit'],boundary)
        c.require(result['schema']=='cycle2_fit_result_v1' and result['status']=='fit_complete','Completed scientific fitting result')
        validate_execution(row['fit_exit'],row['fit_result'],boundary,mode='fit_'+row['fit_id'][-2:],
            expected_inputs={'cache_acceptance':result['corpus_acceptance']})
        validate_execution(row['audit_exit'],row['fit_audit'],boundary,mode='fit_audit_'+row['fit_id'][-2:],
            expected_inputs={'cache_acceptance':result['corpus_acceptance'],'fit_result':row['fit_result']})
        c.require(proof['schema']=='cycle2_fit_audit_v1' and proof['status']=='passed'
            and proof['result']==row['fit_result'] and proof['fit_id']==row['fit_id']==result['fit_id']
            and proof['endpoint']==result['endpoint'] and proof['final_update_exact'] is True
            and proof['all_update_sources_checked'] is True and proof['all_saved_tensor_bits_checked'] is True,
            'Complete independently checked fit and exact final-update replay')
        endpoint=c.read_bound(result['endpoint'],boundary);meta=endpoint['metadata']
        from .fit import validate_metadata
        validate_metadata(meta)
        c.require(meta['qualification_only'] is False and meta['checkpoint_step']==meta['steps']
            and meta['fit_id']==row['fit_id'] and meta['parent_weights_sha256']==c.PARENT_WEIGHTS
            and result['parent_weights_sha256']==c.PARENT_WEIGHTS,'Fixed final scientific state from adopted parent')
        c.verify([endpoint['checkpoint'],endpoint['tensor_manifest'],result['replay']],boundary)
        if cache is None:cache=result['corpus_acceptance']
        c.require(cache==result['corpus_acceptance']==proof['corpus_acceptance']==meta['corpus_acceptance'],
            'Same fresh training corpus in both fits')
        models.append(dict(id=row['fit_id'],seed=meta['seed'],checkpoint=result['endpoint'],
            weights_sha256=meta['weights_sha256'],fit_result=row['fit_result'],fit_audit=row['fit_audit'],
            fit_exit=row['fit_exit'],audit_exit=row['audit_exit'],replay=result['replay']))
    return c.save(Path(folder)/'all_models_committed.json',dict(schema='cycle2_models_committed_v1',status='both_fixed_models_committed',
        study_id=c.STUDY,models=models,parent_checkpoint=c.PARENT_CHECKPOINT,parent_weights_sha256=c.PARENT_WEIGHTS,
        permanent_anchor_sha256=c.EF8A_ANCHOR,corpus_acceptance=cache,sealed_population=sealed_population(cache,boundary),
        assessment_records_read_before_commitment=0,
        checkpoint_selection=False,best_seed_selection=False,refit_after_assessment=False,automatic_promotion=False,**c.IDENTITY))


def validate_commitment(item,boundary=lambda:None):
    value=c.read_bound(item,boundary)
    c.require(value['schema']=='cycle2_models_committed_v1' and value['status']=='both_fixed_models_committed'
        and all(value[k]==v for k,v in c.IDENTITY.items()) and value['study_id']==c.STUDY
        and value['parent_checkpoint']==c.PARENT_CHECKPOINT and value['parent_weights_sha256']==c.PARENT_WEIGHTS
        and value['permanent_anchor_sha256']==c.EF8A_ANCHOR
        and [m['id'] for m in value['models']]==list(c.FIT_IDS)
        and [m['seed'] for m in value['models']]==list(c.SEEDS)
        and value['assessment_records_read_before_commitment']==0
        and all(value[k] is False for k in ('checkpoint_selection','best_seed_selection','refit_after_assessment','automatic_promotion')),
        'Only both predetermined completed models unlock assessment')
    c.require(value['sealed_population']==sealed_population(value['corpus_acceptance'],boundary),
        'Unchanged exact collector and sealed population bound before checkpoint completion')
    for model in value['models']:
        endpoint=c.read_bound(model['checkpoint'],boundary);meta=endpoint['metadata']
        from .fit import validate_metadata
        validate_metadata(meta)
        c.require(meta['weights_sha256']==model['weights_sha256'] and meta['fit_id']==model['id']
            and meta['checkpoint_step']==meta['steps'] and meta['qualification_only'] is False,
            'Unchanged exact committed final state')
        result=c.read_bound(model['fit_result'],boundary);proof=c.read_bound(model['fit_audit'],boundary)
        c.require(result['schema']=='cycle2_fit_result_v1' and result['status']=='fit_complete'
            and proof['schema']=='cycle2_fit_audit_v1' and proof['status']=='passed'
            and proof['result']==model['fit_result'] and proof['endpoint']==result['endpoint']==model['checkpoint']
            and proof['fit_id']==result['fit_id']==model['id']
            and result['corpus_acceptance']==proof['corpus_acceptance']==meta['corpus_acceptance']==value['corpus_acceptance']
            and result['replay']==model['replay'] and all(proof[k] is True for k in
                ('final_update_exact','all_update_sources_checked','all_saved_tensor_bits_checked')),
            'Revalidate exact complete scientific endpoints and their independent audit bindings')
        validate_execution(model['fit_exit'],model['fit_result'],boundary,mode='fit_'+model['id'][-2:],
            expected_inputs={'cache_acceptance':value['corpus_acceptance']})
        validate_execution(model['audit_exit'],model['fit_audit'],boundary,mode='fit_audit_'+model['id'][-2:],
            expected_inputs={'cache_acceptance':value['corpus_acceptance'],'fit_result':model['fit_result']})
        c.verify([endpoint['checkpoint'],endpoint['tensor_manifest'],model['replay']],boundary)
    return value


def acquire_release(item,boundary=lambda:None):
    value=validate_commitment(item,boundary)
    return Release(item,c.digest(value),_TOKEN)


def require_release(release,boundary=lambda:None):
    c.require(isinstance(release,Release) and release.token is _TOKEN,'Actual assessment release capability required')
    boundary();c.require(c.digest(c.read_bound(release.commitment,boundary))==release.fingerprint,
        'Exact unchanged both-model commitment before assessment access')
    return release


def mark_opened(release,boundary=lambda:None):
    require_release(release,boundary);path=c.ROOT/c.OUTPUT/'assessment_opened.json'
    value=dict(schema='cycle2_assessment_opened_v1',commitment=release.commitment,
        both_models_fixed=True,training_prohibited_after_open=True)
    if path.exists():c.require(c.read(path)==value,'One immutable assessment opening')
    else:c.save(path,value)
    return c.artifact(path)
