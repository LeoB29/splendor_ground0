"""Model-free stage binding; the global scientific plan is immutable authority."""
from copy import deepcopy
from . import common as c,schedule,adapters

def prepare(global_plan,*,worker_inputs,cpus,seed_registry,folder=None):
    from tools import future_training_rules_20261021 as guard
    from tools.splendorust_search512_20261101 import adapters as original
    from tools.splendorust_gpu_collector_20261105.backend import capture_provenance
    from tools.splendorust_live4096_resume3_20261123 import topology
    folder=c.PREP/'prepared01' if folder is None else c.safe_path(folder,output=True)
    c.require(not folder.exists(), 'Unique stage preparation attempt')
    science=c.read_artifact(global_plan)
    c.require(science['teacher']['model_id']==c.TEACHER and science['teacher']['weights_sha256']==c.WEIGHTS and
        science['collection']['training_games']==4096 and science['collection']['assessment_games']==256 and
        science['collection']['lanes']==4, 'Exact adopted global cycle2 specification')
    c.require(type(cpus) is list and len(cpus)==len(set(cpus))==4 and all(type(x) is int and x>=0 for x in cpus), 'Four explicit CPU lanes')
    c.require(type(worker_inputs) is list and worker_inputs, 'Complete worker source/runtime closure supplied by study freeze')
    observed=topology.read_topology();placement=topology.choose_placement(observed)
    c.require(cpus==placement['model_cpus'], 'Four distinct topology-selected physical model cores')
    folder.mkdir(parents=True,exist_ok=False)
    provenance=capture_provenance();native=provenance['binary']
    teacher=deepcopy(science['teacher']);profile=original.profile(512)
    source_profile=deepcopy(profile)
    profile.update(model_id=c.TEACHER,weights_sha256=c.WEIGHTS,internal_budget_seconds=119.,complete_budget_seconds=120.,
        checkpoint=teacher['source_checkpoint']['path'],checkpoint_sha256=teacher['source_checkpoint']['sha256'],
        purpose='cycle3_corrected_cycle2_r0_selfplay_capture',execution_policy=dict(internal_seconds=119.,complete_seconds=120.,
        parent_admitted_deadline=True,original_source_profile_sha256=c.digest(source_profile)))
    profile['artifacts']=[global_plan,teacher['export_manifest'],teacher['source_checkpoint'],native]
    teacher.update(capture_native=native,capture_profile=c.save(folder/'capture_profile.json',profile))
    schedule_item=c.save(folder/'schedule.json',schedule.build())
    binding=c.read_artifact(seed_registry);registry=c.read_artifact(binding['registry'])
    targets=binding['targets'];ours=schedule.build()['specifications']+schedule.engineering()
    c.require(binding['schema']=='cycle2_seed_registry_binding_v1' and binding['status']=='passed' and
        type(binding['observed_scan_exit_code']) is int and binding['observed_scan_exit_code']==0 and
        binding['collection_specifications_sha256']==c.digest(ours) and binding['target_sha256']==c.digest(targets) and
        binding['target_count']==len(targets)==len(set(targets)) and
        {s['seed_decimal'] for s in ours}<=set(targets) and registry['status']=='passed' and registry['collisions']==[] and
        registry['target_count']==binding['target_count'] and registry['skipped_oversized']==[],
        'Authenticated complete prior registry scan covers every fresh collection/engineering seed')
    c.verify([binding['scanner_source']])
    collisions=seed_registry
    plan=dict(deepcopy(science),collector_schema=c.SCHEMA,global_plan=global_plan,teacher=teacher,
        rules={k:science['identity'][k] for k in ('ruleset_id','catalogue_sha256','turn_contract')},
        science=dict(training_games=4096,validation_games=128,offline_games=128,lanes=4,cell_games=16,
            quota=512,world_pool=3,cpuct=.4,depth=64,internal_seconds=119.,complete_seconds=120.,replacements=0,retries=0,training_updates=0),
        cpus=cpus,topology=observed,placement=placement,schedule=schedule_item,worker_inputs=worker_inputs,source_inputs=worker_inputs,
        seed_disjointness=collisions,capture_provenance=c.save(folder/'capture_provenance.json',provenance),
        source_equivalence=c.save(folder/'source_equivalence.json',adapters.source_equivalence()),
        qualification_cases=c.save(folder/'qualification_cases.json',__import__('tools.splendorust_selfplay_pilot_resume2_20261103.data',fromlist=['build_qualification_cases']).build_qualification_cases()),
        engineering_specs=schedule.engineering(),qualification_required_before_production=True,
        raw_integrity_required=True,replay_selection='first eligible Main root in ply0..19,20..39,40+ for every game; alternate lane; no other live clients')
    c.validate_plan(plan)
    return c.save(folder/'implementation_plan.json',plan)
