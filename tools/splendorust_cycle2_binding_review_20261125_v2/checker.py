"""Read-only reconstruction of one prospectively authorized live contract.

The submitted contract is never used as authority for its own settings. An
independently approved reviewer stage pins the template and static inventory.
The template fixes paths, code, clocks, endpoints and every nonbinding setting.
Only authenticated final checkpoint/export descriptors are filled in later.
An emitted review is unusable without this worker's observed successful exit.
"""
from copy import deepcopy
from pathlib import Path

from tools.splendorust_cycle2_20261125 import common as root, execution_v4 as training_execution
from tools.splendorust_cycle2_live_20261125_v2 import common as c, checkpoint, provenance, adapters

INPUT_KEYS = {'global_plan', 'template', 'static_inventory', 'implementation', 'contract',
              'commitment', 'training_driver_exit', 'clone_qualification_exit'}
TEMPLATE_KEYS = {'schema', 'global_plan', 'static_inventory', 'clone_implementation',
                 'clone_qualification_stage', 'training_stage', 'training_driver_root',
                 'clone_driver_root', 'prepared_folder', 'contract_static',
                 'clone_recovery_stage', 'clone_recovery_root', 'clone_recovery_original_inputs'}
ORIGIN_KEYS = {'original_driver_request', 'original_driver_exit', 'original_observer_result',
               'original_phase_exit', 'original_service_exit', 'original_phase_clock'}
SCHEMA = 'cycle2_independent_live_binding_review_v1'
APPROVAL_TYPE = 'qualified_binding_review_v1'


def equal(actual, expected, message):
    """Canonical bytes also distinguish booleans, integers and float settings."""
    c.require(c.canonical(actual) == c.canonical(expected), message)


def static_contract(clone):
    """Independent literal reconstruction of the previously reviewed live modes."""
    controller = clone['placement']['controller_cpus']
    audit = clone['placement']['audit_cpus']
    def mode(name, model, seconds, cpus):
        return dict(component='live', mode=name, model=model, seconds=float(seconds), cpus=cpus)
    return dict(schema='cycle2_stage_freeze_v1', purpose='scientific', plan=clone['global_plan'],
        runtime_rebindings=[], allowed_modes=[
            mode('qualification', True, 5*3600, controller),
            mode('qualification_audit', False, 6*3600, audit),
            mode('play', True, 168*3600, controller), mode('audit', False, 168*3600, audit),
            mode('replay', True, 168*3600, audit), mode('block', False, 168*3600, audit),
            mode('look', False, 168*3600, audit), mode('acceptance', False, 48*3600, audit)],
        cacheable_modes=['audit', 'block'], driver_operations=['live'], controller_cpus=controller,
        original_clocks_required=True, stage_seconds=168*3600,
        observed_exit_required=True, automatic_retries=0)


def template_document(*, global_plan, static_inventory, clone_implementation,
                      clone_qualification_stage, training_stage, training_driver_root,
                      clone_driver_root, prepared_folder, clone_recovery_stage,
                      clone_recovery_root, clone_recovery_original_inputs):
    """Prepare reviewable rules now; this helper grants no approval."""
    clone = c.read_bound(clone_implementation)
    return dict(schema='cycle2_live_binding_template_v2', global_plan=global_plan,
        static_inventory=static_inventory, clone_implementation=clone_implementation,
        clone_qualification_stage=clone_qualification_stage, training_stage=training_stage,
        training_driver_root=training_driver_root, clone_driver_root=clone_driver_root,
        prepared_folder=prepared_folder, contract_static=static_contract(clone),
        clone_recovery_stage=clone_recovery_stage, clone_recovery_root=clone_recovery_root,
        clone_recovery_original_inputs=clone_recovery_original_inputs)


def _path_root(name):
    c.require(type(name) is str and not Path(name).is_absolute(), 'Fixed relative output root')
    path = c.safe_path(root.ROOT/name)
    c.require(path.is_relative_to(root.PREP) or path.is_relative_to(root.OUT), 'Exact cycle output root')
    c.require(path.relative_to(root.ROOT).as_posix() == name, 'Canonical root spelling')
    return path


def validate_template(inputs, reviewer_stage, *, boundary=lambda: None):
    c.require(type(inputs) is dict and set(inputs) == INPUT_KEYS, 'Only eight frozen binding inputs')
    equal(inputs['global_plan'], root.artifact(root.PLAN), 'Same original scientific plan')
    stage = root.read(root.resolve(reviewer_stage)); root.verify(reviewer_stage)
    equal(stage['binding_review_template'], inputs['template'], 'Reviewed stage pins the exact template')
    equal(stage['binding_review_static_inventory'], inputs['static_inventory'], 'Reviewed stage pins static inventory')
    c.require(stage['purpose'] == 'qualification' and stage['cacheable_modes'] == [],
              'Independent binding review is saved-only qualification')
    equal(stage['allowed_modes'], [dict(component='binding_review', mode='review', model=False,
          seconds=3600.0, cpus=[8])], 'Only fixed one-hour saved-only reviewer execution')
    template = c.read_bound(inputs['template'], boundary)
    c.require(type(template) is dict and set(template) == TEMPLATE_KEYS and
              template['schema'] == 'cycle2_live_binding_template_v2', 'Exact independent recovered template schema')
    equal(template['global_plan'], inputs['global_plan'], 'Template scientific identity')
    equal(template['static_inventory'], inputs['static_inventory'], 'Template immutable inventory')
    clone = c.read_bound(template['clone_implementation'], boundary)
    c.require(clone['qualification_only'] is True and clone['commitment'] is None,
              'Template was prepared with excluded reference clones')
    equal(clone['global_plan'], inputs['global_plan'], 'Clone has this same scientific plan')
    equal(template['contract_static'], static_contract(clone), 'No new mode, allowance, threshold or CPU setting')
    for key in ('training_driver_root', 'clone_driver_root', 'prepared_folder', 'clone_recovery_root'):
        _path_root(template[key])
    c.require(type(template['clone_recovery_original_inputs']) is dict and
              set(template['clone_recovery_original_inputs']) == ORIGIN_KEYS,
              'Exact six original failed-attempt provenance inputs')
    inventory = c.read_bound(inputs['static_inventory'], boundary)
    c.require(set(inventory) == {'sources', 'runtime_inputs', 'runtime_rebindings'} and
              inventory['runtime_rebindings'] == [], 'Exact original static inventory; no runtime replacements')
    merged = provenance.merge(inventory['sources'], inventory['runtime_inputs'])
    equal(inventory['sources'], [x for x in merged if not Path(x['path']).is_absolute()], 'Canonical fixed source list')
    equal(inventory['runtime_inputs'], [x for x in merged if Path(x['path']).is_absolute()], 'Canonical fixed runtime list')
    c.verify(merged, boundary, external_inputs=inventory['runtime_inputs'])
    return template, clone, inventory


def authenticate_training(inputs, template, *, boundary=lambda: None):
    from tools.splendorust_cycle2_20261125 import launch_v3
    from tools.splendorust_cycle2_training_20261125_v3 import seal
    expected = _path_root(template['training_driver_root'])/'observed_driver_exit.json'
    equal(inputs['training_driver_exit'], root.artifact(expected), 'Exact completed training driver, no alternate run')
    request, result = launch_v3.validate_driver_exit(inputs['training_driver_exit'])
    equal(request['stage'], template['training_stage'], 'Actual training used the preapproved one-pass stage')
    c.require(request['operation'] == 'training' and result['payload']['models_fixed'] == 2,
              'Full fixed training driver completed')
    equal(result['payload']['commitment'], inputs['commitment'], 'Exact driver-produced endpoint commitment')
    for flag in ('checkpoint_selection', 'best_seed_selection', 'automatic_promotion'):
        c.require(result['payload'][flag] is False, 'No outcome-based model choice')
    committed = seal.validate_commitment(inputs['commitment'], boundary)
    commits = []
    for item in result['executions']:
        boundary(); receipt = c.read_bound(item, boundary); req = c.read_bound(receipt['request'], boundary)
        if req['component'] == 'training' and req['mode'] == 'commit':
            outer = training_execution.validate_exit(receipt)
            equal(req['stage'], template['training_stage'], 'Commit executed under exact training stage')
            equal(outer['payload'], {'result': inputs['commitment']}, 'Owned commit produced these exact endpoints')
            commits.append(item)
    c.require(len(commits) == 1, 'Exactly one actual successful commit, never repeated selection')
    return committed, request['release'], commits[0]


def authenticate_clone(inputs, template, clone, *, boundary=lambda: None):
    from tools.splendorust_cycle2_live_20261125_v2 import execution, recovery
    expected = _path_root(template['clone_recovery_root'])/'observed_exit.json'
    equal(inputs['clone_qualification_exit'], root.artifact(expected), 'Exact owned saved recovery, never a relabelled driver')
    actual = c.read_bound(inputs['clone_qualification_exit'], boundary)
    outer = execution.validate_exit(actual)
    request = c.read_bound(actual['request'], boundary)
    equal(request['stage'], template['clone_recovery_stage'], 'Exact separately reviewed recovery stage')
    equal(request['plan'], inputs['global_plan'], 'Recovery belongs to this same scientific study')
    c.require(request['component'] == 'live' and request['mode'] == 'qualification_recovery'
              and request['model'] is False, 'Only saved-evidence recovery may supply this qualification')
    origins = template['clone_recovery_original_inputs']
    equal(request['inputs'], dict(origins, plan_item=template['clone_implementation']),
          'Exact failed evidence and corrected implementation, without replacement inputs')
    original_clock = c.read_bound(origins['original_phase_clock'], boundary)
    for domain in ('unix', 'monotonic'):
        c.require(original_clock[domain+'_start'] <= actual[domain+'_start'] <= actual[domain+'_end']
                  < min(request['release'][domain+'_deadline'],
                        original_clock[domain+'_start'] + original_clock['seconds']),
                  'Actual recovery finished inside the original qualification allowance; later reuse does not renew it')
    value = recovery.validate_result(outer['payload']['result'], expected_original_inputs=origins,
                                    actual_exit=inputs['clone_qualification_exit'])
    c.require(value['schema'] == 'cycle2_recovered_live_qualification_v1'
              and value['status'] == 'passed_recovered_saved_qualification'
              and value['qualification_only'] is True and value['original_attempt_status'] == 'failed_preserved',
              'Recovery remains separate from its preserved failed original attempt')
    for field in ('model_calls', 'new_games', 'retries'):
        c.require(type(value[field]) is int and value[field] == 0, 'No new model, game or decision retry in saved recovery')
    equal(value['corrected_implementation'], template['clone_implementation'], 'Exact corrected live version was audited')
    equal(value['original_inputs'], origins, 'All six original obligations remain unchanged')
    equal(value['original_release'], request['release'], 'Recovery keeps the original study clocks')
    original_request = c.read_bound(origins['original_driver_request'], boundary)
    equal(origins['original_driver_request'], root.artifact(_path_root(template['clone_driver_root'])/'driver_request.json'),
          'One exact failed original clone driver')
    equal(original_request['stage'], template['clone_qualification_stage'], 'Original failed stage remains identified')
    equal(original_request['release'], request['release'], 'No original release reset in recovered qualification')
    original_stage = c.read_bound(template['clone_qualification_stage'], boundary)
    equal(value['original_plan'], original_stage['implementation_plan'], 'Original executed importer remains bound')
    c.require(value['requests'] == 31 and value['complete_decisions'] == 183 and value['graph_fixtures'] == 33,
              'Every actual original request, decision and graph fixture was independently recovered')
    c.require(type(value['checked_input_items']) is list and value['checked_input_items'],
              'Recovery retains its complete physical evidence closure')
    return request['release']


def model_bindings(inputs, template, committed, *, boundary=lambda: None):
    """Derive the three exact exports from fixed final endpoints, never scores."""
    folder = _path_root(template['prepared_folder']); manifests = {}; weights = {}; proofs = []
    fixed = {'larger_r0': checkpoint.training.PARENT_WEIGHTS}
    fixed.update({m['id']: m['weights_sha256'] for m in committed['models']})
    c.require(set(fixed) == set(c.MODEL_IDS), 'Only parent and the two predetermined seeds')
    for model_id in c.MODEL_IDS:
        boundary(); location = folder/'checkpoints'/model_id/fixed[model_id]
        item = c.artifact(location/'checkpoint_manifest.json')
        manifest, _ = checkpoint.candidate_sources(item, boundary=boundary)
        c.require(manifest['model_id'] == model_id and manifest['qualification_only'] is False and
                  manifest['metadata']['weights_sha256'] == fixed[model_id], 'Exact selected final endpoint export')
        equal(manifest['source_commitment'], inputs['commitment'], 'Every model binds the same completed two-seed commitment')
        equal(manifest['checkpoint'], c.artifact(location/'model.bin'), 'Exact deterministic export pathname')
        equal(manifest['tensor_manifest'], c.artifact(location/'state_tensors.json'), 'Exact deterministic tensor inventory pathname')
        proof_item = c.artifact(location/'export_proof.json')
        equal(c.read_bound(proof_item, boundary), checkpoint.verify_candidate_export(item, manifest['checkpoint'], boundary=boundary),
              'Actual byte-for-byte independently reconstructed export proof')
        manifests[model_id] = item; weights[model_id] = fixed[model_id]; proofs.append(proof_item)
    return manifests, weights, proofs


def profile_bindings(template, manifests, *, boundary=lambda: None):
    folder = _path_root(template['prepared_folder']); result = {}; generated = []
    for label, control, quotas in (('research_profiles', False, (16, 64, 512)),
                                    ('control_profiles', True, (16, 512))):
        result[label] = {}
        for model_id in c.MODEL_IDS:
            manifest = c.read_bound(manifests[model_id], boundary); result[label][model_id] = {}
            for quota in quotas:
                key = adapters.profile_key(quota, 3, 'legacy')
                item = c.artifact(folder/'profiles'/model_id/('control' if control else 'research')/(key+'.json'))
                expected = deepcopy(adapters.inherited.profile(quota, 3, 'legacy', control=control))
                expected.update(model_id=model_id, weights_sha256=manifest['metadata']['weights_sha256'],
                    checkpoint=manifest['checkpoint']['path'], checkpoint_sha256=manifest['checkpoint']['sha256'],
                    source_checkpoint=manifest['source_checkpoint'], state_only_checkpoint=manifest['checkpoint'],
                    derived_manifest=manifests[model_id], purpose='cycle2_matched512_or_excluded_correctness_qualification',
                    seed_family='legacy shared canonical observer seed A')
                expected['artifacts'] += [manifests[model_id], manifest['checkpoint'], manifest['tensor_manifest']]
                equal(c.read_bound(item, boundary), expected, 'Exact unchanged model-specific search/profile document')
                result[label][model_id][key] = item; generated.extend([item, *expected['artifacts']])
    return result, generated


def reconstruct_implementation(inputs, template, clone, inventory, committed, *, boundary=lambda: None):
    from tools import future_training_rules_20261021 as guard
    from tools.splendorust_cycle2_live_20261125_v2 import qualification, source_bridge
    folder = _path_root(template['prepared_folder'])
    equal(inputs['implementation'], c.artifact(folder/'implementation_plan.json'), 'One fixed future prepared implementation')
    science = c.read_bound(inputs['global_plan'], boundary)
    manifests, weights, proofs = model_bindings(inputs, template, committed, boundary=boundary)
    profiles, generated = profile_bindings(template, manifests, boundary=boundary)
    cases = c.artifact(folder/'qualification_cases.json'); bridge = c.artifact(folder/'adapter_bridge.json')
    equal(c.read_bound(cases, boundary), qualification.build_plan(), 'Unchanged complete endpoint qualification population')
    equal(c.read_bound(bridge, boundary), source_bridge.verify(), 'Exact unchanged adapter source bridge')
    model_inputs = provenance.model_inputs(inputs['commitment'], manifests, qualification_only=False)
    complete = provenance.merge(inventory['sources'], inventory['runtime_inputs'], science['source_inputs'], model_inputs,
        proofs, generated, [inputs['global_plan'], clone['schedule'], clone['graph_parity_plan'],
        *clone['reference_goldens'].values(), clone['execution_authority'], cases, bridge, clone['console_executable']])
    expected = dict(deepcopy(science), live_implementation_schema='cycle2_live_implementation_v1', global_plan=inputs['global_plan'],
        commitment=inputs['commitment'], qualification_only=False, model_manifests=manifests, model_weights=weights,
        **profiles, cpus=clone['cpus'], placement=clone['placement'], topology=clone['topology'], schedule=clone['schedule'],
        reference_goldens=clone['reference_goldens'], graph_parity_plan=clone['graph_parity_plan'], qualification_plan=cases,
        model_provenance_inputs=model_inputs, worker_inputs=complete, source_inputs=complete,
        corrected_source_receipt=guard.SOURCE_HASHES, console_executable=clone['console_executable'],
        execution_authority=clone['execution_authority'], source_bridge=bridge,
        raw_integrity_required=True, original_active_clock_reset=False, failed_decision_retries=0)
    equal(c.read_bound(inputs['implementation'], boundary), expected, 'Every implementation field independently reconstructed')
    c.verify(complete, boundary, external_inputs=inventory['runtime_inputs'])
    return expected


def expected_contract(template, implementation_item, source_inputs, reviewer_stage, template_item):
    return dict(deepcopy(template['contract_static']), implementation_plan=implementation_item,
        sources=[x for x in source_inputs if not Path(x['path']).is_absolute()],
        runtime_inputs=[x for x in source_inputs if Path(x['path']).is_absolute()],
        binding_review_stage=reviewer_stage, binding_review_template=template_item)


def checked_inputs(inputs, template, implementation, reviewer_stage, *, boundary=lambda: None):
    """Retain the approval's complete metadata/source read footprint, not corpora.

    Model import dependencies are already independently derived by provenance.
    Owned-exit validators consume stage/request/result/clock and observer files;
    their previous semantic outputs are immutable receipts, not archive reruns.
    """
    inv = provenance.Inputs()
    for item in inputs.values(): inv.add(item)
    for item in implementation['source_inputs']: inv.add(item)
    for key in ('clone_implementation', 'clone_qualification_stage', 'training_stage', 'clone_recovery_stage'):
        inv.add(template[key])
    for item in template['clone_recovery_original_inputs'].values(): inv.add(item)
    def stage_items(item):
        stage = inv.read(item)
        for source in stage['sources'] + stage['runtime_inputs']: inv.add(source)
        for key in ('independent_review', 'implementation_plan', 'binding_review_template', 'binding_review_static_inventory'):
            if key in stage: inv.add(stage[key])
    stage_items(reviewer_stage)
    for key in ('training_driver_exit',):
        boundary(); actual = inv.read(inputs[key]); request = inv.read(actual['request'])
        result = inv.read(actual['result']); stage_items(request['stage'])
        inv.add(request['plan']); inv.add(request['stage_clock'])
        for name in ('clock', 'boot_identity'): inv.add(request['release'][name])
        if request.get('release_item') is not None: inv.add(request['release_item'])
        inv.add(c.artifact(root.ROOT/request['root']/'observer_result.json'))
        for phase_item in result['executions']:
            inv.execution(phase_item)
            phase = inv.read(phase_item); outer = inv.read(phase['result'])
            inv.add(outer['payload']['result'])
    inv.execution(inputs['clone_qualification_exit'])
    recovered_exit = inv.read(inputs['clone_qualification_exit'])
    recovered_outer = inv.read(recovered_exit['result'])
    recovered = inv.read(recovered_outer['payload']['result'])
    for item in recovered['checked_input_items']: inv.add(item)
    return inv.result()


def review(inputs, reviewer_stage, release, *, boundary=lambda: None):
    template, clone, inventory = validate_template(inputs, reviewer_stage, boundary=boundary)
    committed, training_release, commit_exit = authenticate_training(inputs, template, boundary=boundary)
    clone_release = authenticate_clone(inputs, template, clone, boundary=boundary)
    equal(training_release, release, 'Training and review retain original study clocks')
    equal(clone_release, release, 'Clone qualification and review retain original study clocks')
    implementation = reconstruct_implementation(inputs, template, clone, inventory, committed, boundary=boundary)
    equal(inputs['contract'], c.artifact(_path_root(template['prepared_folder']).parent/'scientific_contract.json'),
          'One fixed future candidate contract pathname')
    contract = c.read_bound(inputs['contract'], boundary)
    equal(contract, expected_contract(template, inputs['implementation'], implementation['source_inputs'],
          reviewer_stage, inputs['template']), 'Exact scientific contract; no added source/runtime/mode/clock or envelope')
    retained_inputs = checked_inputs(inputs, template, implementation, reviewer_stage, boundary=boundary)
    c.verify(retained_inputs, boundary, external_inputs=[x for x in retained_inputs if Path(x['path']).is_absolute()])
    boundary()
    return dict(schema=SCHEMA, approval_type=APPROVAL_TYPE, status='passed', approved=True, blocking_findings=[],
        reviewer='frozen_independent_binding_worker', global_plan=inputs['global_plan'], template=inputs['template'],
        static_inventory=inputs['static_inventory'], implementation=inputs['implementation'],
        stage_contract=inputs['contract'], stage_contract_sha256=c.digest(contract), binding_review_stage=reviewer_stage,
        commitment=inputs['commitment'], training_driver_exit=inputs['training_driver_exit'],
        training_commit_exit=commit_exit, clone_qualification_exit=inputs['clone_qualification_exit'],
        actual_owned_exit_required=True, model_calls=0, new_games=0, retries=0,
        adaptive_choice=False, changed_science=False, checkpoint_selection=False,
        checked_input_items=retained_inputs,
        actual_future_endpoint_qualification_still_required=True, operational_games_still_required=8)
