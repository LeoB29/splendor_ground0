"""New-cycle binding of qualified immutable semantic phase commits.

Every reuse freshly hashes the complete caller-frozen input closure. The
caller supplies the trusted commit reference and current expected scope;
discovering a self-declared latest commit is deliberately unsupported.
"""
from pathlib import Path
from . import common as c, execution_v4 as execution
from tools.splendorust_phased_verification_20261124 import checkpoints
from tools.splendorust_phased_verification_20261124.content import FreshContentEpoch


def ownership(receipt):
    execution.validate_exit(receipt)
    return receipt['custody']


def epoch_for(spec, boundary=lambda:None):
    all_items = [spec['original_plan'], *spec['checker_sources'], *spec['inputs']]
    external = []
    seen = {}
    for item in all_items:
        if not Path(item['path']).is_absolute():continue
        key=item['path'].casefold()
        if key in seen:
            c.require(seen[key]==item, 'Repeated runtime input must be the identical canonical descriptor')
        else:
            seen[key]=item;external.append(item)
    return FreshContentEpoch(c.ROOT, boundary=boundary, external_inputs=external)


def make_spec(plan_item, stage_item, component, mode, inputs, closure):
    stage = execution.validate_stage(stage_item, plan_item)
    c.require(mode in stage['cacheable_modes'], 'Only explicitly qualified saved-only modes can be cached')
    checkers = [*stage['sources'], *stage['runtime_inputs']]
    return checkpoints.make_phase_spec(original_plan=plan_item, checker_sources=checkers,
        phase='cycle2_'+component+'_'+mode,
        parameters=dict(stage=stage_item,component=component,mode=mode,inputs=inputs),
        inputs=closure['artifacts'],path_sets=closure['path_sets'],absences=closure['absences'])


def commit(spec_item, execution_item, *, sequence, trusted_previous, boundary=lambda:None):
    spec = checkpoints._spec(execution.read_bound(spec_item))
    receipt = execution.read_bound(execution_item)
    execution.validate_exit(receipt)
    request = execution.read_bound(receipt['request'])
    c.require(request['semantic_spec']==spec_item, 'Actual audit used the exact frozen cache scope')
    directory = c.resolve(execution_item).parent.relative_to(c.ROOT).as_posix()
    candidate = checkpoints.write_candidate(c.ROOT,directory,spec,receipt['result'])
    epoch = epoch_for(spec,boundary)
    reference = checkpoints.publish_completion(c.ROOT,directory,spec,candidate,execution_item,epoch=epoch,
        sequence=sequence,trusted_previous=trusted_previous,exact_alive=execution.exact_alive,
        verify_ownership=ownership)
    epoch.finish()
    return reference


def reuse(spec, reference, *, boundary=lambda:None):
    checkpoints._spec(spec)
    # The trusted coordinator list supplies both this reference and expected spec.
    epoch = epoch_for(spec,boundary)
    proof = checkpoints.validate_completion(c.ROOT,reference['commit'],spec,epoch=epoch,
        expected_sequence=reference['sequence'],expected_previous=reference['previous'],
        exact_alive=execution.exact_alive,verify_ownership=ownership)
    epoch.finish()
    return dict(status='passed',semantic_calls=0,proof=proof,
                complete_fresh_byte_validation=True,scientific_acceptance_granted=False)
