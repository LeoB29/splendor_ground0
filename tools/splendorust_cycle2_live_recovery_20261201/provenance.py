"""Explicit metadata read closure of endpoint import and owned training seals.

This follows the saved-only reads in training.seal and execution_v4. It never
opens corpus arrays, game documents, assessment targets, Torch, or an archive.
Large tensor files are descriptors here; fresh phase hashing authenticates them.
"""
from pathlib import Path
from . import common as c,checkpoint


class Inputs:
    def __init__(self):self.items={};self.folded={};self.executions=set()
    def add(self,item):
        from tools.splendorust_phased_verification_20261124.content import descriptor,external_path
        descriptor(item)
        if Path(item['path']).is_absolute():external_path(item['path'],c.ROOT)
        else:c.resolve(item)
        name=item['path'];c.require(self.folded.setdefault(name.casefold(),name)==name,'No model provenance path aliases')
        c.require(self.items.setdefault(name,item)==item,'One exact model provenance byte identity')
        return item
    def read(self,item):self.add(item);return c.read_bound(item)
    def execution(self,item):
        if item['path'] in self.executions:self.add(item);return
        self.executions.add(item['path']);receipt=self.read(item)
        request=self.read(receipt['request']);self.add(receipt['result'])
        self.add(request['plan']);stage=self.read(request['stage'])
        for source in stage['sources']+stage['runtime_inputs']:self.add(source)
        if stage.get('independent_review') is not None:self.add(stage['independent_review'])
        if stage.get('implementation_plan') is not None:self.add(stage['implementation_plan'])
        for field in ('clock','boot_identity'):self.add(request['release'][field])
        if request.get('semantic_spec') is not None:self.add(request['semantic_spec'])
    def result(self):return [self.items[key] for key in sorted(self.items)]


def model_inputs(commitment_item,manifests,*,qualification_only):
    """Derive, rather than trust, all transitive physical import dependencies."""
    c.require(type(qualification_only) is bool and set(manifests)==set(c.MODEL_IDS),'Explicit complete endpoint family')
    c.require((commitment_item is None)==qualification_only,'No scientific commitment in reference clones')
    inv=Inputs();parent=checkpoint.training
    # The accepted parent extractor reads its original all-model commitment.
    prior=c.artifact(checkpoint.accepted.c.COMMITMENT)
    c.require(prior['sha256']==checkpoint.accepted.COMMIT_SHA,'Exact accepted parent commitment')
    inv.add(prior);inv.add(parent.PARENT_MANIFEST);inv.add(parent.PARENT_CHECKPOINT)
    parent_manifest=inv.read(parent.PARENT_MANIFEST);inv.add(parent_manifest['tensor_manifest'])
    export=inv.read(parent.PARENT_EXPORT);inv.add(export['checkpoint']);inv.add(export['tensor_manifest'])
    inv.add(c.artifact(checkpoint.architecture.MODEL_SOURCE))
    if commitment_item is not None:
        committed=inv.read(commitment_item)
        c.require(committed['schema']=='cycle2_models_committed_v1','Explicit new endpoint commitment')
        cache_acceptance=inv.read(committed['corpus_acceptance'])
        cache=inv.read(cache_acceptance['manifest'])
        inv.read(cache['collection_acceptance']);inv.execution(cache['collection_acceptance_exit'])
        # The collection receipt itself binds both sealed manifests. seal reads
        # its metadata, not either manifest's contents or the underlying corpus.
        for model in committed['models']:
            endpoint=inv.read(model['checkpoint'])
            for field in ('checkpoint','tensor_manifest'):inv.add(endpoint[field])
            for field in ('fit_result','fit_audit','replay'):inv.add(model[field])
            inv.execution(model['fit_exit']);inv.execution(model['audit_exit'])
    for model_id,item in manifests.items():
        exported=inv.read(item)
        c.require(exported['schema']==checkpoint.SCHEMA and exported['model_id']==model_id and
            exported['source_commitment']==commitment_item and exported['qualification_only'] is qualification_only,
            'Exact model export family and commitment')
        for field in ('checkpoint','tensor_manifest','source_manifest','source_checkpoint','source_tensor_manifest','model_definition'):
            inv.add(exported[field])
    return inv.result()


def validate_plan(plan):
    expected=model_inputs(plan['commitment'],plan['model_manifests'],qualification_only=plan['qualification_only'])
    c.require(plan['model_provenance_inputs']==expected,'Complete derived immutable model provenance closure')
    c.require(all(item in plan['worker_inputs'] for item in expected),'Every import dependency belongs to the frozen worker closure')
    return expected


def merge(*groups):
    inv=Inputs()
    for group in groups:
        for item in group:inv.add(item)
    return inv.result()
