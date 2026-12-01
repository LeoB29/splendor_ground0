"""Separate prospective training-stage bindings; no fits or assessment reads."""
from pathlib import Path
import time
from tools.splendorust_cycle2_20261125 import common as c
from . import training_execution as e


def driver_request(root,stage_item,release,inputs):
    """Write complete immutable input bindings before starting the existing driver."""
    from . import training_launcher as launch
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
