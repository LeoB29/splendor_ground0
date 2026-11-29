"""Separate prospective training-stage bindings; no fits or assessment reads."""
from copy import deepcopy
from pathlib import Path
import time
from . import common as c, execution_v3 as e, stage_preparation_v2 as stage_preparation


def prepare(folder,collection_implementation):
    folder=Path(folder).absolute();c.require(not folder.exists(),'Exclusive training stage preparation')
    inventory=stage_preparation.inventory('training')
    inventory['sources']=stage_preparation.unique(inventory['sources']+[c.artifact(__file__),c.artifact(stage_preparation.__file__)])
    implementation=deepcopy(e.read_bound(collection_implementation))
    implementation['source_inputs']=stage_preparation.unique(implementation['source_inputs']+inventory['sources']+inventory['runtime_inputs'])
    # Preserve all collector structural bindings and add only separately reviewed sources.
    inventory['sources']=stage_preparation.unique(inventory['sources']+[x for x in implementation['source_inputs'] if not Path(x['path']).is_absolute()])
    inventory['runtime_inputs']=stage_preparation.unique(inventory['runtime_inputs']+[x for x in implementation['source_inputs'] if Path(x['path']).is_absolute()])
    implementation_item=c.publish(folder/'implementation_plan.json',implementation)
    c.publish(folder/'inventory.json',inventory)
    from tools.splendorust_cycle2_training_20261125_v2 import worker
    modes=[dict(component='training',mode=name,model=name in worker.MODEL_MODES,
                seconds=float(4*3600 if name=='qualification' else 12*3600),
                cpus=[0] if name in worker.MODEL_MODES else [8]) for name in worker.MODES]
    shared=dict(schema='cycle2_stage_freeze_v1',plan=c.artifact(c.PLAN),implementation_plan=implementation_item,
        sources=inventory['sources'],runtime_inputs=inventory['runtime_inputs'],runtime_rebindings=inventory['runtime_rebindings'],
        allowed_modes=modes,cacheable_modes=[],controller_cpus=[12,13,14,15,16,17,18,19],
        original_clocks_required=True,observed_exit_required=True,automatic_retries=0)
    qualification={**shared,'purpose':'qualification','driver_operations':[],'stage_seconds':12*3600}
    scientific={**shared,'purpose':'scientific','driver_operations':['training'],'stage_seconds':48*3600}
    return dict(implementation=implementation_item,
        qualification_contract=c.publish(folder/'qualification_contract.json',qualification),
        scientific_contract=c.publish(folder/'scientific_contract.json',scientific))


def driver_request(root,stage_item,release,inputs):
    """Write complete immutable input bindings before starting the existing driver."""
    from . import launch_v2 as launch
    root=Path(root).absolute();c.require(not root.exists(),'Fresh training driver attempt')
    stage=e.validate_stage(stage_item,c.artifact(c.PLAN))
    c.require(stage['purpose']=='scientific' and stage['driver_operations']==['training'],'Exact training stage')
    c.require(set(inputs)=={'collection_acceptance','collection_acceptance_exit','training_qualification_exit'},
              'Fixed completed collection and actual trainer qualification')
    for item in inputs.values():c.verify(item)
    seconds=stage['stage_seconds']
    clock=c.publish(root/'phase_clock.json',dict(plan=c.artifact(c.PLAN),stage=stage_item,operation='training',seconds=seconds,
        unix_start=time.time(),monotonic_start=time.monotonic(),boot_identity=release['boot_identity']))
    item=c.publish(root/'driver_request.json',dict(schema='cycle2_driver_request_v1',plan=c.artifact(c.PLAN),stage=stage_item,
        root=root.relative_to(c.ROOT).as_posix(),operation='training',release=release,stage_clock=clock,seconds=seconds,
        controller_cpus=stage['controller_cpus'],resume_from=None,inputs=inputs))
    launch.request(item);return item
