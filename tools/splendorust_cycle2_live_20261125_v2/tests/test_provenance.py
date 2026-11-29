"""Synthetic physical-closure counterexamples; no arrays, models or game reads."""
from copy import deepcopy
from pathlib import Path
import pytest
from tools.splendorust_cycle2_live_20261125_v2 import common as c,checkpoint,provenance


@pytest.fixture
def population(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'ROOT',tmp_path);monkeypatch.setattr(c.root,'ROOT',tmp_path)
    folder=tmp_path/'outputs/live';monkeypatch.setattr(c,'PREP',folder)
    monkeypatch.setattr(c.root,'PREP',folder);monkeypatch.setattr(c.root,'OUT',tmp_path/'outputs/root')
    made={}
    def save(name,value):
        result=c.save(folder/name,value);made[name]=result;return result
    def blob(name):return save(name,{'fixture':name})
    tensor=blob('parent_tensors.json');binary=blob('parent.pt')
    parent=save('parent_manifest.json',dict(checkpoint=binary,tensor_manifest=tensor))
    parent_export=save('parent_export.json',dict(checkpoint=blob('parent.bin'),tensor_manifest=blob('parent_export_tensors.json')))
    oldcommit=blob('old_commitment.json');source=blob('model_source.py')
    monkeypatch.setattr(checkpoint.accepted.c,'COMMITMENT',c.resolve(oldcommit))
    monkeypatch.setattr(checkpoint.accepted,'COMMIT_SHA',oldcommit['sha256'])
    for key,value in [('PARENT_MANIFEST',parent),('PARENT_CHECKPOINT',binary),('PARENT_EXPORT',parent_export)]:
        monkeypatch.setattr(checkpoint.training,key,value)
    monkeypatch.setattr(checkpoint.architecture,'MODEL_SOURCE',c.resolve(source))
    shared=blob('stage_source.py');runtime=[]
    stage=save('stage.json',dict(sources=[shared],runtime_inputs=runtime,independent_review=blob('review.json'),implementation_plan=blob('implementation.json')))
    global_plan=blob('global.json');release=dict(clock=blob('clock.json'),boot_identity=blob('boot.json'))
    def execution(name):
        request=save(name+'_request.json',dict(plan=global_plan,stage=stage,release=release,semantic_spec=blob(name+'_spec.json')))
        return save(name+'_exit.json',dict(request=request,result=blob(name+'_outer.json')))
    sealed=blob('SEALED_assessment.json');arrays=blob('UNREAD_arrays.raw');game=blob('UNREAD_game.json')
    collected=save('collection.json',dict(assessment_manifest=sealed))
    cache=save('cache.json',dict(collection_acceptance=collected,collection_acceptance_exit=execution('collection'),arrays=arrays,game=game))
    cache_accept=save('cache_acceptance.json',dict(manifest=cache))
    endpoints=[]
    for model_id in ('cycle2_r0','cycle2_r1'):
        endpoint=save(model_id+'_endpoint.json',dict(checkpoint=blob(model_id+'.pt'),tensor_manifest=blob(model_id+'_tensors.json')))
        endpoints.append(dict(id=model_id,checkpoint=endpoint,fit_result=blob(model_id+'_result.json'),fit_audit=blob(model_id+'_audit.json'),
            replay=blob(model_id+'_replay.json'),fit_exit=execution(model_id+'_fit'),audit_exit=execution(model_id+'_audit')))
    commitment=save('commitment.json',dict(schema='cycle2_models_committed_v1',corpus_acceptance=cache_accept,models=endpoints))
    def exports(commitment_item,qualification):
        out={}
        for model_id in c.MODEL_IDS:
            out[model_id]=save(('q_' if qualification else '')+model_id+'_export.json',dict(schema=checkpoint.SCHEMA,model_id=model_id,
                source_commitment=commitment_item,qualification_only=qualification,checkpoint=blob(('q_' if qualification else '')+model_id+'.bin'),
                tensor_manifest=tensor,source_manifest=parent,source_checkpoint=binary,source_tensor_manifest=tensor,model_definition=source))
        return out
    return dict(made=made,save=save,commitment=commitment,models=exports(commitment,False),exports=exports,
        excluded=[sealed,arrays,game],folder=folder)


def test_transitive_actual_training_exit_provenance_is_complete(population):
    result=provenance.model_inputs(population['commitment'],population['models'],qualification_only=False)
    names={item['path'] for item in result}
    assert all(item['path'] in names for name,item in population['made'].items() if not name.startswith(('SEALED','UNREAD')))
    assert all(item['path'] not in names for item in population['excluded'])
    assert len(names)==len(result)
    c.verify(result)


def test_parent_clone_has_parent_provenance_but_no_scientific_population(population):
    result=provenance.model_inputs(None,population['exports'](None,True),qualification_only=True)
    names={item['path'] for item in result}
    assert population['made']['old_commitment.json']['path'] in names
    assert population['commitment']['path'] not in names
    assert population['made']['cache.json']['path'] not in names


@pytest.mark.parametrize('name',['old_commitment.json','clock.json','review.json','implementation.json','collection_outer.json',
    'cycle2_r0.pt','cycle2_r1_tensors.json','cycle2_r0_fit_spec.json','cycle2_r1_audit_exit.json','stage_source.py'])
def test_every_bound_provenance_byte_is_rechecked(population,name):
    result=provenance.model_inputs(population['commitment'],population['models'],qualification_only=False)
    c.resolve(population['made'][name]).write_bytes(b'changed after semantic acceptance')
    with pytest.raises(ValueError):c.verify(result)


@pytest.mark.parametrize('mutation',['missing_inventory','missing_worker','conflicting'])
def test_declared_closure_cannot_omit_or_replace_transitive_proof(population,mutation):
    derived=provenance.model_inputs(population['commitment'],population['models'],qualification_only=False)
    plan=dict(commitment=population['commitment'],model_manifests=population['models'],qualification_only=False,
        model_provenance_inputs=deepcopy(derived),worker_inputs=deepcopy(derived))
    assert provenance.validate_plan(plan)==derived
    if mutation=='missing_inventory':plan['model_provenance_inputs'].pop()
    elif mutation=='missing_worker':plan['worker_inputs'].pop()
    else:plan['model_provenance_inputs'][0]['sha256']='0'*64
    with pytest.raises(ValueError):provenance.validate_plan(plan)


def test_metadata_enumerator_never_reads_sealed_targets_or_model_bytes(population,monkeypatch):
    forbidden={x['path'] for x in population['excluded']}|{x['path'] for name,x in population['made'].items() if name.endswith(('.pt','.bin'))}
    original=c.read_bound
    def checked(item,*args,**kwargs):
        assert item['path'] not in forbidden
        return original(item,*args,**kwargs)
    monkeypatch.setattr(c,'read_bound',checked)
    provenance.model_inputs(population['commitment'],population['models'],qualification_only=False)
