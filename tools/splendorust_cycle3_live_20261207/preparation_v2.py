"""Explicit source-bound live preparation; no neural execution or game generation."""
from copy import deepcopy
from pathlib import Path
from . import common as c,checkpoint,adapters,qualification,source_bridge,schedule,provenance


def frozen_console(worker_inputs):
    """Use the exact frozen runtime spelling, never reformat its Windows path."""
    expected=Path(__import__('os').environ['SystemRoot'])/'System32/conhost.exe'
    matches=[item for item in worker_inputs if Path(item['path']).is_absolute() and Path(item['path'])==expected]
    c.require(len(matches)==1,'Exactly one frozen console runtime descriptor')
    c.verify(matches)
    return c.resolve(matches[0])


def prepare(global_plan,commitment,*,worker_inputs,schedule_item,reference_goldens,graph_parity_plan,
            execution_authority,folder,qualification_reference_clone=False,extra=None):
    from tools import future_training_rules_20261021 as guard
    from tools.splendorust_live4096_resume3_20261123 import topology
    science=c.read_bound(global_plan);folder=c.safe_path(folder,output=True)
    c.require(not folder.exists() and worker_inputs,'Unique separately frozen live implementation and complete source closure')
    c.require(set(reference_goldens)=={r['root_id'] for r in qualification.build_plan()['saved_parity_roots']},
        'Two exact historical adopted-r0 golden decisions, no EF8A substitution')
    c.verify([schedule_item,graph_parity_plan,*reference_goldens.values(),execution_authority])
    schedule.load(schedule_item);observed=topology.read_topology();placement=topology.choose_placement(observed)
    folder.mkdir(parents=True,exist_ok=False)
    models=checkpoint.prepare(commitment,folder/'checkpoints',qualification_reference_clone=qualification_reference_clone)
    # Export names and dynamic endpoints are fixed before any held-out or live-model selection.
    manifests=models['models']
    c.require(set(manifests)==set(c.MODEL_IDS),'Same import route for reference and both predesignated endpoints')
    profiles=adapters.prepare_profiles(manifests,folder=folder/'profiles')
    weights={m:c.read_bound(item)['metadata']['weights_sha256'] for m,item in manifests.items()}
    console=frozen_console(worker_inputs)
    model_inputs=provenance.model_inputs(commitment,manifests,qualification_only=qualification_reference_clone)
    generated=[*models['proofs'].values()]
    for key in ('research_profiles','control_profiles'):
        for group in profiles[key].values():
            for item in group.values():generated.extend([item,*c.read_bound(item)['artifacts']])
    cases=c.save(folder/'qualification_cases.json',qualification.build_plan())
    bridge=c.save(folder/'adapter_bridge.json',source_bridge.verify())
    complete_inputs=provenance.merge(worker_inputs,science['source_inputs'],model_inputs,generated,
        [global_plan,schedule_item,graph_parity_plan,*reference_goldens.values(),execution_authority,cases,bridge,c.artifact(console)])
    plan=dict(deepcopy(science),live_implementation_schema='cycle2_live_implementation_v1',global_plan=global_plan,
        commitment=commitment,qualification_only=qualification_reference_clone,model_manifests=manifests,model_weights=weights,
        **profiles,cpus=placement['model_cpus'],placement=placement,topology=observed,schedule=schedule_item,
        reference_goldens=reference_goldens,graph_parity_plan=graph_parity_plan,
        qualification_plan=cases,model_provenance_inputs=model_inputs,
        worker_inputs=complete_inputs,source_inputs=complete_inputs,corrected_source_receipt=guard.SOURCE_HASHES,
        console_executable=c.artifact(console),execution_authority=execution_authority,
        source_bridge=bridge,
        raw_integrity_required=True,original_active_clock_reset=False,failed_decision_retries=0,
        **(extra or {}))  # cycle 3: the cycle3_live binding (and the shakedown geometry); never an existing key
    c.validate_plan(plan,qualification=qualification_reference_clone)
    return c.save(folder/'implementation_plan.json',plan)
