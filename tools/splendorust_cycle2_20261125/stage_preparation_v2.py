"""Prospective implementation bindings; no model calls or background launch."""
import hashlib
import os
from pathlib import Path
import sys

from . import common as c


def unique(items):
    values={}
    for item in items:
        c.require(values.setdefault(item['path'],item)==item,'Consistent complete source/runtime binding')
    return sorted(values.values(),key=lambda x:x['path'])


def runtime_artifact(path):
    """Used only for exact previously enumerated external runtime paths."""
    path=Path(path).absolute()
    with path.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(path=str(path),bytes=path.stat().st_size,sha256=digest)


def inventory(component):
    from tools.splendorust_search512_20261101.preparation import python_dependencies
    previous=c.read(c.ROOT/'outputs/splendorust_live4096_resume3_20261123_01/freeze.json')
    inherited=previous['worker_inputs']
    external=[];local=[];rebindings=[]
    for item in inherited:
        path=Path(item['path'])
        if path.is_absolute():
            current=runtime_artifact(path);external.append(current)
            if current!=item:rebindings.append(dict(prior=item,current=current))
        else:
            c.verify(item);local.append(item)
    package=c.ROOT/('tools/splendorust_cycle2_'+component+'_20261125_v2')
    root=c.ROOT/'tools/splendorust_cycle2_20261125'
    seeds=[root/name for name in ('common.py','execution_v3.py','launch_v2.py','pipeline_v2.py','audit_cache_v2.py')]
    seeds += list(package.glob('*.py'))
    local += [c.artifact(p) for p in python_dependencies(seeds)]
    local += c.read(c.PLAN)['source_inputs']
    c.require(any(Path(x['path']).absolute()==Path(sys.executable).absolute() for x in external),'Pinned actual interpreter')
    return dict(sources=unique(local),runtime_inputs=unique(external),runtime_rebindings=rebindings)


def collection_contract(implementation,inventory,*,purpose):
    def mode(name,model,seconds,cpus):
        return dict(component='collection',mode=name,model=model,seconds=seconds,cpus=cpus)
    modes=[mode('qualification',True,3*3600.,[12,13,14,15,16,17,18,19]),
           mode('collect',True,3*3600.,[12,13,14,15,16,17,18,19]),
           mode('replay',True,3*3600.,[8]),mode('audit',False,3*3600.,[8]),
           mode('acceptance',False,24*3600.,[8]),
           dict(component='fixture',mode='fixture_success',model=False,seconds=120.,cpus=[2])]
    contract=dict(schema='cycle2_stage_freeze_v1',purpose=purpose,plan=c.artifact(c.PLAN),
        implementation_plan=implementation,sources=inventory['sources'],runtime_inputs=inventory['runtime_inputs'],
        runtime_rebindings=inventory['runtime_rebindings'],allowed_modes=modes,cacheable_modes=['audit'],
        driver_operations=['collection_qualification','detached_fixture'] if purpose=='qualification' else ['collection'],
        controller_cpus=[12,13,14,15,16,17,18,19],original_clocks_required=True,
        stage_seconds=12*3600 if purpose=='qualification' else 216*3600,
        observed_exit_required=True,automatic_retries=0)
    if purpose=='qualification':
        contract['original_qualification_clock']=c.artifact(c.PREP/'collection/actual_qualification01/phase_clock.json')
        contract['preserved_predecessor']=c.artifact(c.PREP/'collection/actual_qualification01/observed_driver_exit.json')
    return contract


def prepare_collection(folder):
    from tools.splendorust_cycle2_collection_20261125_v2 import preparation
    folder=Path(folder).absolute()
    c.require(not folder.exists(),'Exclusive collection preparation version')
    sources=inventory('collection')
    source_item=c.publish(folder/'inventory.json',sources)
    registry=c.artifact(c.PREP/'reservation01/binding.json')
    implementation=preparation.prepare(c.artifact(c.PLAN),worker_inputs=unique(sources['sources']+sources['runtime_inputs']),
        cpus=[0,2,4,6],seed_registry=registry,folder=folder/'effective')
    contract=collection_contract(implementation,sources,purpose='qualification')
    item=c.publish(folder/'qualification_contract.json',contract)
    return dict(inventory=source_item,implementation_plan=implementation,contract=item)


def freeze_contract(contract_item,review_item,destination):
    contract=c.read(c.resolve(contract_item));review=c.read(c.resolve(review_item))
    c.verify(contract_item);c.verify(review_item)
    c.require(review['approved'] is True and review['blocking_findings']==[]
              and review['stage_contract_sha256']==c.digest(contract),'Exact independent stage contract approval')
    for item in contract['sources']:c.verify(item)
    return c.publish(destination,{**contract,'independent_review':review_item})
