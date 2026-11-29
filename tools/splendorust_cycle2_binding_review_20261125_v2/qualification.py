"""Bounded model-free connector exercise; its result can never approve science."""
from copy import deepcopy
from . import checker as q


def run(plan, release, inputs, *, boundary=lambda: None):
    q.c.require(inputs == {'fixture': 'binding_connector_v1'}, 'One explicit excluded connector fixture')
    clone = dict(global_plan=q.root.artifact(q.root.PLAN),
        placement=dict(controller_cpus=[12, 13, 14, 15, 16, 17, 18, 19], audit_cpus=[8]))
    contract = q.static_contract(clone)
    # Exercise the same canonical validator used by the production checker,
    # with no endpoint, archive, game, model or approval output involved.
    cases = []
    for label, mutate in (
        ('extra_mode', lambda x: x['allowed_modes'].append({'unreviewed': True})),
        ('changed_clock_cap', lambda x: x.update(stage_seconds=x['stage_seconds']+1)),
        ('changed_cpu', lambda x: x['allowed_modes'][0].update(cpus=[0])),
        ('model_enabled_audit', lambda x: x['allowed_modes'][3].update(model=True)),
        ('runtime_rebinding', lambda x: x.update(runtime_rebindings=[{'unapproved': True}])),
        ('retry_enabled', lambda x: x.update(automatic_retries=1)),
        ('bool_integer_alias', lambda x: x.update(automatic_retries=False)),
    ):
        boundary(); altered = deepcopy(contract); mutate(altered)
        rejected = False
        try: q.equal(altered, contract, 'Excluded intentional contract mutation')
        except ValueError: rejected = True
        q.c.require(rejected, 'Every excluded mutation must reject')
        cases.append(dict(case=label, rejected=True))
    q.equal(deepcopy(contract), contract, 'Exact unchanged positive reconstruction')
    q.c.require(plan['live'] == q.c.read_bound(clone['global_plan'])['live'], 'Actual connector retains original live science')
    q.c.require(release['clock'] == q.root.artifact(q.root.OUT/'cycle_clock.json'), 'Actual original release reached connector')
    return dict(schema='cycle2_binding_connector_qualification_v1', status='passed_qualification',
        approved=False, usable_as_scientific_review=False, actual_owned_exit_still_required=True,
        positive_exact_contract=True, rejected_mutations=cases, release=deepcopy(release),
        model_calls=0, new_games=0, retries=0, actual_future_endpoint_checks_exercised=False)
