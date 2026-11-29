"""One authorized cycle, with normal-pass progression and no automatic retries.

This coordinator is separately frozen and natively supervised. Scientific
drivers use their existing independent owners; they are not claimed as members
of the coordinator's Job. A pause or a failure ends progression. A crash after
launch intent also ends it: the immutable intent is never replayed.

Copy of succession_recovery_20261128 for the c157 rerun recovery. Changes: the preserved failed
queue is the 28 Nov recovery queue (whose own predecessor chain is re-validated), the collection
driver is launch_recovery_20261129, and accepted collection checks both the c137 exact reproduction
and the c157 committed-prefix comparison. Trainer, binding review and live bindings are unchanged.
"""
import argparse
from pathlib import Path
import time
import traceback

from . import common as c, execution_v4 as execution

CONFIG_KEYS = {'schema', 'global_plan', 'collection_request', 'training_stage',
    'training_qualification_exit', 'clone_recovery_exit', 'binding_template',
    'binding_stage', 'folders', 'poll_seconds', 'preserved_queue_exit'}
FOLDER_KEYS = {'training_driver', 'live_prepared', 'live_review', 'live_driver'}
PREDECESSOR_ROOT = 'outputs/splendorust_cycle2_preparation_20261125_01/succession_recovery_20261128/scientific_driver01'
PREDECESSOR_EXIT = dict(path=PREDECESSOR_ROOT+'/observed_driver_exit.json', bytes=3204,
    sha256='6d66aef84a23fa894e23966913151dd083146234dfaf24c462364f8013e52c7f')
FIRST_RECOVERY_ROOT = 'outputs/splendorust_cycle2_preparation_20261125_01/collection/scientific_recovery_20261128_01'
RECOVERY_ROOT = 'outputs/splendorust_cycle2_preparation_20261125_01/collection/scientific_recovery_20261129_01'


def preserved_queue(value):
    """Authenticate the failed predecessor without turning it into a success."""
    from tools.splendorust_collection4096_resume_20261118_v2.ownership import verify_observations
    from . import succession_launch_recovery_20261128 as previous
    from . import succession_recovery_20261128 as first
    item = value['preserved_queue_exit']
    c.require(item == PREDECESSOR_EXIT, 'Only the exact stopped predecessor queue')
    exited = execution.read_bound(item)
    original = execution.read_bound(exited['request'])
    result = execution.read_bound(exited['result'])
    root = c.ROOT / PREDECESSOR_ROOT
    observer = execution.read_bound(c.artifact(root/'observer_result.json'))
    c.require(original['root'] == PREDECESSOR_ROOT and original['operation'] == 'succession' and
        original['resume_from'] is None and original['plan'] == value['global_plan'] and
        exited['request']['path'] == PREDECESSOR_ROOT+'/driver_request.json' and
        exited['result']['path'] == PREDECESSOR_ROOT+'/driver_result.json',
        'Exact original failed queue and scientific plan')
    c.require(exited['status'] == result['status'] == observer['status'] == 'failed' and
        type(exited['actual_exit_code']) is int and exited['actual_exit_code'] == 1 and
        exited['cleanup_errors'] == [] and result['payload'] is None and
        result['request'] == observer['request'] == exited['request'] and
        result['identity'] == exited['identity'] and observer['identity'] == exited['observer_identity'] and
        observer['observed_exit'] == item and result['delegations_pending_or_complete'] == [],
        'Failed predecessor has no successful payload or delegated scientific work')
    c.require(exited['command'] == exited['observed_command'] == previous.command(exited['request'], 'driver'),
        'Exact observed failed predecessor command')
    proof = exited['custody']
    verify_observations(dict(proof, identity=exited['identity']))
    c.require(proof['all_job_members_accounted'] is True and proof['actual_job_empty'] is True and
        proof['cleanup_errors'] == [] and proof['job_accounting']['active'] == 0 and
        proof['job_accounting']['total'] == len(proof['identities']) == len(proof['exit_codes']),
        'Complete predecessor native accounting without a clean-success claim')
    for identity in [*proof['identities'], exited['observer_identity']]:
        c.require(not execution.exact_alive(identity), 'Predecessor identities must be absent before a new queue')
    for name in ('intents', 'delegated'):
        directory = root/name
        c.require(not directory.exists() or not any(directory.iterdir()), 'No prior downstream launch intent may be repeated')
    old = execution.read_bound(original['configuration'])
    changed = {'schema', 'collection_request', 'preserved_queue_exit'}
    c.require(set(old) == CONFIG_KEYS and
        old['schema'] == 'cycle2_succession_recovery_configuration_20261128_v1' and
        all(value[k] == old[k] for k in CONFIG_KEYS-changed),
        'All trainer, later live, review and destination bindings remain unchanged')
    first.preserved_queue(old)  # the 28 Nov queue's own failed predecessor chain stays authenticated
    recovery = execution.read_bound(value['collection_request'])
    c.require(value['collection_request'] != old['collection_request'] and
        value['collection_request']['path'] == RECOVERY_ROOT+'/driver_request.json' and
        recovery['root'] == RECOVERY_ROOT and recovery['plan'] == original['plan'] and
        recovery['release'] == original['release'] and recovery['operation'] == 'collection' and
        recovery['resume_from'] is None,
        'Only the genuine separately owned collection recovery with original clocks')
    return dict(original_request=original, original_configuration=old, recovery_request=recovery)


def validate_configuration(item, *, stage):
    value = execution.read_bound(item)
    if value.get('schema') == 'cycle2_succession_fixture_v1':
        c.require(set(value) == {'schema', 'global_plan', 'nested_stage', 'nested_folder', 'fixture_mode', 'poll_seconds'} and
            stage['purpose'] == 'qualification' and stage['driver_operations'] == ['succession_fixture'] and
            value['global_plan'] == c.artifact(c.PLAN) and value['poll_seconds'] == .1 and
            value['fixture_mode'] in execution.FIXTURES, 'Explicit bounded model-free delegation fixture')
        nested = execution.validate_stage(value['nested_stage'], value['global_plan'])
        c.require(nested['purpose'] == 'qualification' and nested['driver_operations'] == ['detached_fixture'] and
            all(row['component'] == 'fixture' for row in nested['allowed_modes']), 'Nested fixture has no model-capable dispatch')
        c.require(c.artifact(__file__) in stage['sources'], 'Actual fixture coordinator is frozen')
        return value
    c.require(set(value) == CONFIG_KEYS and value['schema'] == 'cycle2_succession_recovery_configuration_20261129_v1',
              'Exact finite succession configuration')
    c.require(value['global_plan'] == c.artifact(c.PLAN) and value['poll_seconds'] == 15,
              'Original science and bounded metadata polling')
    c.require(set(value['folders']) == FOLDER_KEYS and len(set(value['folders'].values())) == 4,
              'Four distinct fixed prospective destinations')
    from tools.splendorust_future_pause_20261122.receipts import _path_parts
    for relative in value['folders'].values():
        _path_parts(relative)
        path = c.ROOT / relative
        c.require(path.is_relative_to(c.PREP) or path.is_relative_to(c.OUT) or
                  path.is_relative_to(c.ROOT/'outputs/splendorust_cycle2_training_20261125_01') or
                  path.is_relative_to(c.ROOT/'outputs/splendorust_cycle2_live_20261125_01'),
                  'Succession writes only separate cycle evidence')
    for name in CONFIG_KEYS - {'schema', 'folders', 'poll_seconds'}:
        c.verify(value[name])
    c.require(c.artifact(__file__) in stage['sources'], 'Actual coordinator belongs to frozen source closure')
    template = execution.read_bound(value['binding_template'])
    recovered_exit = execution.read_bound(value['clone_recovery_exit'])
    recovered_request = execution.read_bound(recovered_exit['request'])
    original_request = execution.read_bound(template['clone_recovery_original_inputs']['original_driver_request'])
    c.require(template['global_plan'] == value['global_plan'] and
        template['training_stage'] == value['training_stage'] and
        template['clone_qualification_stage'] == original_request['stage'] and
        template['clone_recovery_stage'] == recovered_request['stage'] and
        recovered_request['plan'] == value['global_plan'] and recovered_request['component'] == 'live' and
        recovered_request['mode'] == 'qualification_recovery' and recovered_request['model'] is False and
        recovered_request['inputs'] == dict(template['clone_recovery_original_inputs'], plan_item=template['clone_implementation']) and
        value['clone_recovery_exit']['path'] == template['clone_recovery_root'] + '/observed_exit.json' and
        template['training_driver_root'] == value['folders']['training_driver'] and
        template['clone_driver_root'] == original_request['root'] and
        template['prepared_folder'] == value['folders']['live_prepared'] + '/effective',
        'Exact independently reviewed future-binding destinations and predecessor stages')
    preserved_queue(value)
    return value


def driver_module(kind):
    if kind == 'collection':
        from . import launch_recovery_20261129
        return launch_recovery_20261129
    if kind == 'training':
        from . import launch_v3
        return launch_v3
    c.require(kind in ('live', 'fixture'), 'Fixed collection, training and live drivers only; failed clone is never a passed driver')
    from tools.splendorust_cycle2_live_20261125_v2 import launcher
    return launcher


def completed_driver(request_item, kind):
    """Small readiness probe. Full native/source checks run only once closed."""
    original = execution.read_bound(request_item)
    root = c.ROOT / original['root']
    c.require(request_item['path'] == original['root'] + '/driver_request.json', 'Exact requested driver location')
    for name in ('launch_failure.json',):
        c.require(not (root/name).exists(), 'Delegated driver launch failed; no retry')
    result_path = root/'driver_result.json'
    result = c.read(result_path) if result_path.exists() else None
    if result is not None:
        c.require(result['request'] == request_item and result['status'] in ('passed', 'paused'),
                  'Failed or alien driver result stops succession')
    exit_path, observer_path = root/'observed_driver_exit.json', root/'observer_result.json'
    if exit_path.exists():
        receipt = c.read(exit_path)
        c.require(receipt['request'] == request_item and receipt['status'] == 'passed',
                  'Failed actual driver exit stops succession')
        alive = execution.exact_alive(receipt['observer_identity'])
        c.require(observer_path.exists() or alive, 'Observer disappeared before its complete final record')
        if not observer_path.exists() or alive:
            return None
        c.require(result is not None, 'Final actual exit requires its result')
        actual = c.artifact(exit_path)
        checked, result = driver_module(kind).validate_driver_exit(actual, paused=result['status'] == 'paused')
        c.require(checked == original, 'Exact originally requested driver completed')
        return dict(request=checked, result=result, execution=actual)
    launch_path = root/'launch_receipt.json'
    if launch_path.exists():
        launch = c.read(launch_path)
        c.require(launch['request'] == request_item and launch['status'] == 'launched', 'Exact delegated launch')
        c.require(execution.exact_alive(launch['identity']), 'Driver owner disappeared without an actual exit')
    elif (root/'launch_release.json').exists():
        # The native helper may disappear after release publication but before
        # its final receipt. Its exact observer is still an explicit obligation.
        release = c.read(root/'launch_release.json')
        c.require(release['request'] == request_item and release['role'] == 'observer' and
            release['outside_transient_job'] is True and release['retained_handle_verified'] is True and
            release['command'] == driver_module(kind).command(request_item, 'observer'),
            'Exact native observer release before incomplete launch receipt')
        c.require(execution.exact_alive(release['identity']),
            'Released observer disappeared without launch receipt or actual exit; never retry')
    return None


def validate_delegations(root, result):
    """Separate external ownership, never included in coordinator Job counts."""
    rows = result['payload']['delegations']
    c.require(type(rows) is list and len(rows) <= 2, 'At most training then live delegation')
    original_item = c.artifact(root/'driver_request.json')
    original = execution.read_bound(original_item)
    configuration = execution.read_bound(original['configuration'])
    allowed = (['fixture'],) if original['operation'] == 'succession_fixture' else ([], ['training'], ['training', 'live'])
    c.require([x['kind'] for x in rows] in allowed, 'Fixed one-shot delegation order')
    names = {row['kind']+'.json' for row in rows}
    for directory in ('intents', 'delegated'):
        folder = root/directory
        actual_names = {path.name for path in folder.iterdir()} if folder.exists() else set()
        c.require(actual_names == names, 'Exact exhaustive independent delegation inventory')
    for row in rows:
        child_request = execution.read_bound(row['request'])
        expected_root = configuration['nested_folder'] if row['kind'] == 'fixture' else configuration['folders'][row['kind']+'_driver']
        c.require(child_request['root'] == expected_root and child_request['release'] == original['release'] and
            child_request['plan'] == original['plan'] and child_request['resume_from'] is None,
            'Exact fixed current-cycle delegated request; no inherited or foreign identity authority')
        expected_stage = (configuration['nested_stage'] if row['kind'] == 'fixture' else
            configuration['training_stage'] if row['kind'] == 'training' else
            c.artifact(c.ROOT/configuration['folders']['live_prepared']/'scientific_freeze.json'))
        c.require(child_request['stage'] == expected_stage, 'Only exact reviewed training or future endpoint stage')
        intent = execution.read_bound(row['intent'])
        c.require(row['intent']['path'] == (root/'intents'/(row['kind']+'.json')).relative_to(c.ROOT).as_posix()
            and intent['kind'] == row['kind'] and intent['request'] == row['request'] and
            intent['succession_request'] == original_item and intent['automatic_retries'] == 0,
            'Immutable prelaunch delegation intent')
        saved = c.read(root/'delegated'/(row['kind']+'.json'))
        c.require(saved == {key: row[key] for key in ('kind', 'request', 'intent', 'launch')},
                  'Exact immutable delegated launch inventory')
        launched = execution.read_bound(row['launch'])
        c.require(launched['request'] == row['request'] and launched['status'] == 'launched', 'Exact external launch receipt')
        closed = completed_driver(row['request'], row['kind'])
        c.require(closed is not None and row['execution'] == closed['execution'], 'Every delegated driver has its own verified exit and absence')
        c.require(closed['result']['status'] == ('paused' if row.get('paused') else 'passed'), 'Exact delegated final disposition')
    return rows


class Coordinator:
    def __init__(self, item):
        from . import succession_launch_recovery_20261129 as launch
        self.item = item
        self.request = launch.request(item)
        self.root = c.ROOT/self.request['root']
        self.stage = execution.read_bound(self.request['stage'])
        self.config = validate_configuration(self.request['configuration'], stage=self.stage)
        self.release = self.request['release']
        from tools import future_training_rules_20261021 as guard
        self.runtime_sources = guard.verify_runtime_sources()
        clock = execution.read_bound(self.request['stage_clock'])
        self.boundary = execution.Boundary(c.read(c.PLAN), self.release,
            {key: clock[key] for key in ('unix_start', 'monotonic_start', 'seconds')})
        self.delegations = []
        c.publish(self.root/'coordinator_claim.json', dict(request=item, identity=execution.identity(),
            configuration=self.request['configuration'], original_release=self.release))

    def wait_driver(self, item, kind):
        original = driver_module(kind).request(item)
        c.require(original['plan'] == self.config['global_plan'] and original['release'] == self.release,
                  'Every stage retains the same original scientific clock and boot')
        c.require(original['operation'] == {'collection': 'collection', 'training': 'training',
            'live': 'live', 'fixture': 'detached_fixture'}[kind], 'No qualification substituted for scientific work')
        c.publish(self.root/(kind+'_waiting.json'), dict(request=item, time=c.now()))
        while True:
            self.boundary()
            closed = completed_driver(item, kind)
            if closed is not None:
                c.publish(self.root/(kind+'_closed.json'), closed)
                return closed
            time.sleep(self.config['poll_seconds'])

    def paused(self, kind, closed):
        return dict(status='paused', phase=kind, actual_exit=closed['execution'],
            explicit_resume_required=True, automatic_resume=False, delegations=self.delegations)

    def delegate(self, kind, request_item):
        self.boundary()
        intent = c.publish(self.root/'intents'/(kind+'.json'), dict(kind=kind, request=request_item,
            succession_request=self.item, original_release=self.release, automatic_retries=0))
        # Intent is durable before native launch. An interrupted intent is never retried.
        launched = driver_module(kind).launch(request_item)
        row = dict(kind=kind, request=request_item, intent=intent, launch=launched)
        self.delegations.append(row)
        c.publish(self.root/'delegated'/(kind+'.json'), row)
        closed = self.wait_driver(request_item, kind)
        row.update(execution=closed['execution'], paused=closed['result']['status'] == 'paused')
        return closed

    def accepted_collection(self, closed):
        from tools.splendorust_cycle2_training_20261125_v3 import corpus
        from . import reproduction_20261128 as reproduction
        from . import reproduction_20261129 as rerun
        value = closed['result']['payload']
        self.boundary()
        c.require(closed['request'] == execution.read_bound(self.config['collection_request']) and
            closed['request']['root'] == RECOVERY_ROOT, 'Combined corpus belongs to the actual recovery driver')
        rerun_item = value['c157_rerun_comparison']
        c.require(rerun_item['path'] == RECOVERY_ROOT+'/c157_rerun_comparison.json',
            'Exact separately recorded c157 rerun comparison receipt')
        compared = execution.read_bound(rerun_item)
        c.require(compared == rerun.compare_batch(rerun.COPY, self.boundary) and
            compared['status'] == 'passed_exact_committed_prefix' and
            compared['label'] == 'rerun_of_failed_partial_batch' and compared['historical_execution'] == 'failed' and
            compared['compared_plies'] == rerun.COMMITTED_PLIES and compared['fields'] == list(rerun.FIELDS) and
            [g['game_id'] for g in compared['games']] == list(rerun.GAMES),
            'Independent saved comparison of every committed original c157 ply before training')
        exact_item = value['c137_exact_reproduction']
        c.require(exact_item == c.artifact(c.ROOT/FIRST_RECOVERY_ROOT/'c137_exact_reproduction.json'),
            'Exact separately recorded c137 reproduction receipt')
        exact = execution.read_bound(exact_item)
        c.require(exact == reproduction.compare_batch(reproduction.COPY, self.boundary),
            'Independent saved comparison of every original and reproduced scientific ply before training')
        c.require(exact['status'] == 'passed_exact_reproduction' and
            exact['label'] == 'amended_exact_reproduction_of_completed_batch' and
            exact['historical_execution'] == 'failed' and type(exact['plies']) is int and
            exact['plies'] == 884 and exact['fields'] == list(reproduction.FIELDS) and
            type(exact['games']) is list and len(exact['games']) == 16,
            'All c137 scientific fields reproduced; original execution remains failed')
        names = []
        for game in exact['games']:
            self.boundary()
            original = c.resolve(game['original'])
            copied = c.resolve(game['reproduction'])
            name = original.parent.name
            c.require(original == reproduction.ORIGINAL/'games'/name/'game.json' and
                copied == reproduction.COPY/'games'/name/'game.json' and
                type(game['plies']) is int and game['plies'] > 0,
                'Same exact original and reproduced game descriptors')
            c.verify(game['original']); c.verify(game['reproduction'])
            names.append(name)
        c.require(len(set(names)) == 16 and sum(x['plies'] for x in exact['games']) == 884,
            'Complete once-only c137 population and ply count')
        c.require(value['status'] == 'passed' and value['completed_games'] == 4352,
                  'All 4096 training and 256 sealed assessment games accepted')
        c.require(value['acceptance'] in closed['result']['executions'], 'Collection acceptance belongs to this exact driver')
        corpus.validate_collection_exit(value['collection_result'], value['acceptance'], self.boundary)
        accepted = execution.read_bound(value['collection_result'])
        c.require(accepted['status'] == 'accepted_cycle2_collection' and
            accepted['teacher']['weights_sha256'] == c.WEIGHTS, 'Exact adopted teacher collection acceptance')
        return dict(collection_acceptance=value['collection_result'], collection_acceptance_exit=value['acceptance'])

    def qualified_trainer(self):
        item = self.config['training_qualification_exit']
        actual = execution.read_bound(item)
        outer = execution.validate_exit(actual)
        request = execution.read_bound(actual['request'])
        c.require(request['plan'] == self.config['global_plan'] and request['release'] == self.release and
            request['component'] == 'training' and request['mode'] == 'qualification' and request['model'] is True,
            'Exact actual corrected trainer qualification on original clocks')
        value = execution.read_bound(outer['payload']['result'])
        c.require(value['status'] == 'passed', 'Actual numerical and loader qualification passed')
        scientific = execution.read_bound(self.config['training_stage'])
        qualified = execution.read_bound(request['stage'])
        c.require(all(qualified[key] == scientific[key] for key in
            ('implementation_plan', 'sources', 'runtime_inputs', 'runtime_rebindings')),
            'Trainer scientific sources are the exact actually qualified implementation')
        return item

    def committed_training(self, closed):
        from tools.splendorust_cycle2_training_20261125_v3 import seal
        value = closed['result']['payload']
        c.require(value['status'] == 'passed' and value['models_fixed'] == 2 and
            all(value[key] is False for key in ('checkpoint_selection', 'best_seed_selection', 'automatic_promotion')),
            'Both fixed final endpoints, complete offline audit and no selection or promotion')
        seal.validate_commitment(value['commitment'], self.boundary)
        # Bind the exact commit and offline audit to this completed driver's own phase list.
        rows = []
        for item in closed['result']['executions']:
            actual = execution.read_bound(item)
            request = execution.read_bound(actual['request'])
            if request['mode'] == 'commit':
                seal.validate_execution(item, value['commitment'], self.boundary, mode='commit')
                rows.append(item)
        c.require(len(rows) == 1, 'Exactly one independently observed fixed-model commitment')
        c.require(value['offline_audit_exit'] in closed['result']['executions'], 'Final offline audit belongs to this driver')
        seal.validate_execution(value['offline_audit_exit'], value['offline_audit'], self.boundary, mode='offline_audit')
        return value['commitment']

    def qualified_clone(self):
        """Consume a completed saved recovery, never relabel the failed clone."""
        from tools.splendorust_cycle2_live_20261125_v2 import execution as live_execution, recovery
        self.boundary()
        item = self.config['clone_recovery_exit']
        template = execution.read_bound(self.config['binding_template'])
        actual = live_execution.read_bound(item)
        outer = live_execution.validate_exit(actual)
        request = live_execution.read_bound(actual['request'])
        c.require(item['path'] == template['clone_recovery_root'] + '/observed_exit.json' and
            request['stage'] == template['clone_recovery_stage'] and request['plan'] == self.config['global_plan'] and
            request['release'] == self.release and request['component'] == 'live' and
            request['mode'] == 'qualification_recovery' and request['model'] is False and
            type(outer['payload']) is dict and set(outer['payload']) == {'result'},
            'Exact separately owned model-free qualification recovery')
        value = recovery.validate_result(outer['payload']['result'], template['clone_recovery_original_inputs'],
            actual_exit=item)
        c.require(value['corrected_implementation'] == template['clone_implementation'] and
            value['original_release'] == self.release and value['original_attempt_status'] == 'failed_preserved',
            'Only reviewed corrected runtime with original failed provenance and unchanged clocks')
        # validate_result binds the actual recovery end to the original6h cap.
        # Consumption may occur later, after collection/training; do not reset or
        # reapply the expired admission clock to this historical successful proof.
        self.boundary()
        return dict(execution=item, result=outer['payload']['result'], original_attempt_status='failed_preserved')

    def prepare_live(self, commitment, training, clone):
        from tools.splendorust_cycle2_live_20261125_v2 import preparation_v2, contracts, provenance
        from tools.splendorust_live4096_resume3_20261123.topology import service_launch_affinity
        from . import execution_binding_v2 as execution_binding
        template = execution.read_bound(self.config['binding_template'])
        inventory = execution.read_bound(template['static_inventory'])
        old = execution.read_bound(template['clone_implementation'])
        folder = c.ROOT/self.config['folders']['live_prepared']
        c.require(not folder.exists(), 'Future endpoint preparation is never retried or overwritten')
        self.boundary()
        with service_launch_affinity(old['placement']['original_allowed'], self.request['controller_cpus'], old['cpus']):
            implementation = preparation_v2.prepare(self.config['global_plan'], commitment,
                worker_inputs=provenance.merge(inventory['sources'], inventory['runtime_inputs']),
                schedule_item=old['schedule'], reference_goldens=old['reference_goldens'],
                graph_parity_plan=old['graph_parity_plan'], execution_authority=old['execution_authority'],
                folder=folder/'effective', qualification_reference_clone=False)
        plan = execution.read_bound(implementation)
        complete = provenance.merge(plan['source_inputs'])
        expanded = dict(sources=[x for x in complete if not Path(x['path']).is_absolute()],
            runtime_inputs=[x for x in complete if Path(x['path']).is_absolute()],
            runtime_rebindings=inventory['runtime_rebindings'])
        contract = contracts.live_contract(implementation, expanded)
        contract.update(binding_review_stage=self.config['binding_stage'], binding_review_template=self.config['binding_template'])
        contract_item = c.publish(folder/'scientific_contract.json', contract)
        inputs = dict(global_plan=self.config['global_plan'], template=self.config['binding_template'],
            static_inventory=template['static_inventory'], implementation=implementation, contract=contract_item,
            commitment=commitment, training_driver_exit=training['execution'], clone_qualification_exit=clone['execution'])
        c.publish(self.root/'ready_for_independent_live_review.json', inputs)
        stage = execution_binding.validate_stage(self.config['binding_stage'], self.config['global_plan'])
        choices = [row for row in stage['allowed_modes'] if row['component'] == 'binding_review' and row['mode'] == 'review']
        c.require(len(choices) == 1 and choices[0] == dict(component='binding_review', mode='review', model=False,
            seconds=3600., cpus=[8]), 'Only separately frozen model-free independent binding review')
        reviewed = execution_binding.run_stage(c.ROOT/self.config['folders']['live_review'],
            plan_item=self.config['global_plan'], stage_item=self.config['binding_stage'], release=self.release,
            inputs=inputs, callback=self.boundary, **choices[0])
        c.require(reviewed['status'] == 'passed', 'Failed independent review stops progression, never bypassed')
        outer = execution_binding.validate_exit(execution.read_bound(reviewed['execution']))
        c.require(set(outer['payload']) == {'result'}, 'Exact independently owned review projection')
        frozen = {**contract, 'independent_review': outer['payload']['result'],
            'independent_review_execution': reviewed['execution']}
        from tools.splendorust_cycle2_live_20261125_v2 import execution as live_execution
        live_execution.validate_independent_review(frozen)
        stage_item = c.publish(folder/'scientific_freeze.json', frozen)
        live_execution.validate_stage(stage_item, self.config['global_plan'])
        return stage_item

    def execute(self):
        if self.request['operation'] == 'succession_fixture':
            from tools.splendorust_cycle2_live_20261125_v2 import launcher
            nested = launcher.prepare_driver(c.ROOT/self.config['nested_folder'], self.config['nested_stage'],
                'detached_fixture', self.release, fixture_mode=self.config['fixture_mode'])
            closed = self.delegate('fixture', nested)
            c.require(closed['result']['status'] == 'passed', 'Actual nested detached fixture passed')
            return dict(status='passed', delegations=self.delegations, model_calls=0, new_games=0, retries=0)
        collection = self.wait_driver(self.config['collection_request'], 'collection')
        if collection['result']['status'] == 'paused': return self.paused('collection', collection)
        inputs = self.accepted_collection(collection)
        inputs['training_qualification_exit'] = self.qualified_trainer()
        from . import training_preparation_v3
        request = training_preparation_v3.driver_request(c.ROOT/self.config['folders']['training_driver'],
            self.config['training_stage'], self.release, inputs)
        training = self.delegate('training', request)
        if training['result']['status'] == 'paused': return self.paused('training', training)
        commitment = self.committed_training(training)
        clone = self.qualified_clone()
        stage = self.prepare_live(commitment, training, clone)
        from tools.splendorust_cycle2_live_20261125_v2 import launcher
        request = launcher.prepare_driver(c.ROOT/self.config['folders']['live_driver'], stage, 'live', self.release)
        live = self.delegate('live', request)
        if live['result']['status'] == 'paused': return self.paused('live', live)
        c.require(live['result']['payload']['qualification_only'] is False and
            live['result']['payload']['acceptance_execution'] is not None and
            live['result']['payload']['scientific_result'] is not None, 'Final scientific acceptance, not clone completion')
        from tools.splendorust_cycle2_live_20261125_v2 import execution as live_execution
        actual = live_execution.read_bound(live['result']['payload']['acceptance_execution'])
        outer = live_execution.validate_exit(actual)
        accepted_request = live_execution.read_bound(actual['request'])
        c.require(accepted_request['component'] == 'live' and accepted_request['mode'] == 'acceptance' and
            accepted_request['stage'] == stage and live_execution.read_bound(outer['payload']['result']) ==
            live['result']['payload']['scientific_result'], 'Exact actual final independent live acceptance')
        return dict(status='passed', collection=collection['execution'], training=training['execution'],
            commitment=commitment, live=live['execution'], scientific_result=live['result']['payload']['scientific_result'],
            delegations=self.delegations, automatic_promotion=False, next_cycle_launched=False, retries=0)


def run(item):
    from . import succession_launch_recovery_20261129 as launch
    request = launch.request(item); root = c.ROOT/request['root']
    launch.release_wait(root/'driver_release.json', item, 'driver')
    coordinator = None; error = payload = None
    try:
        coordinator = Coordinator(item)
        payload = coordinator.execute()
    except BaseException:
        error = traceback.format_exc()
    c.publish(root/'driver_result.json', dict(status='failed' if error else payload['status'],
        request=item, identity=execution.identity(), payload=payload, error=error,
        delegations_pending_or_complete=[] if coordinator is None else coordinator.delegations,
        delegated_trees_owned_separately=True))
    return 1 if error else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--request', required=True); parser.add_argument('--sha256', required=True)
    args = parser.parse_args(); item = c.artifact(Path(args.request).absolute())
    c.require(item['sha256'] == args.sha256, 'Exact independently frozen succession request')
    raise SystemExit(run(item))
