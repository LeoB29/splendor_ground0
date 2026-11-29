"""Authenticate one preserved failed clone; never turn its exit into a pass."""
from tools.splendorust_cycle2_20261125 import common as root
from tools.splendorust_cycle2_live_20261125 import execution as original_execution
from tools.splendorust_cycle2_live_20261125 import launcher as original_launcher
from tools.splendorust_cycle2_live_20261125 import transport as original_transport
from tools.splendorust_collection4096_resume_20261118_v2.ownership import verify_observations
from . import common as c, provenance

ORIGIN = root.PREP/'live/actual_qualification03'
INPUT_KEYS = {'original_driver_request', 'original_driver_exit', 'original_observer_result',
              'original_phase_exit', 'original_service_exit', 'original_phase_clock'}
EXPECTED_INPUTS_SHA256 = '75d6bb3fda30d71be53f0a0bf95f466efb70c2461f81f55bd7c9ab250fd063e8'


def bind_inputs(inputs):
    c.require(type(inputs) is dict and set(inputs) == INPUT_KEYS
              and c.digest(inputs) == EXPECTED_INPUTS_SHA256,
              'Only the six exact frozen failed03 descriptors can be recovered')


def key(identity):
    return identity['pid'], identity['created']


def check_custody(receipt, nonzero):
    """Preserve nonzero codes, while requiring exhaustive actual native closure."""
    proof = receipt['custody']
    c.require(receipt['cleanup_errors'] == proof['cleanup_errors'] == []
        and proof['all_job_members_accounted'] is True and proof['actual_job_empty'] is True
        and proof['job_accounting']['active'] == 0
        and proof['job_accounting']['total'] == len(proof['identities']) == len(proof['exit_codes'])
        and len({key(x) for x in proof['identities']}) == len(proof['identities']),
        'Every original native member accounted, closed and uniquely identified')
    verify_observations(dict(proof, identity=receipt['identity']))
    for identity, code in zip(proof['identities'], proof['exit_codes'], strict=True):
        c.require(type(code) is int and code == (1 if key(identity) in nonzero else 0)
                  and not original_execution.exact_alive(identity),
                  'Only the original qualification worker and driver may have exit1')


def check_compaction_failure(service):
    error = service['error']
    c.require(service['status'] == 'closed_after_failed_request' and service['exit_code'] == 0
        and service['exact_owned_absence'] is True and service['failed_clock'] is None
        and service['shared_records'] is None and type(error) is str
        and error.endswith('ValueError: CHECKPOINT: Missing artifact or parent directory\n')
        and 'shared_records.compact' in error
        and "_path(logical_descriptor(archive['original']),life/'transport/stdout.log')" in error,
        'Only the pinned post-exit logical archived-path error is recoverable')


def check_clock(receipt, local, release):
    for domain in ('unix', 'monotonic'):
        c.require(local[domain+'_start'] <= receipt[domain+'_start'] <= receipt[domain+'_end']
            < min(release[domain+'_deadline'], local[domain+'_start'] + local['seconds']),
            'Original observed exit completed within its unmodified clocks')


def validate_origin(inputs, boundary=lambda: None):
    bind_inputs(inputs)
    inv = provenance.Inputs()
    def read(item):
        boundary()
        return inv.read(item)
    for item in inputs.values(): inv.add(item)
    original = original_launcher.request(inputs['original_driver_request'])
    c.require(inputs['original_driver_request'] == c.artifact(ORIGIN/'driver_request.json')
        and original['root'] == ORIGIN.relative_to(c.ROOT).as_posix()
        and original['operation'] == 'live_qualification' and original['resume_from'] is None
        and original['stage_clock'] == inputs['original_phase_clock'],
        'One excluded original clone request and its original six-hour phase clock')
    driver = read(inputs['original_driver_exit']); observer = read(inputs['original_observer_result'])
    phase = read(inputs['original_phase_exit']); service = read(inputs['original_service_exit'])
    phase_request = read(phase['request']); phase_result = read(phase['result'])
    driver_result = read(driver['result']); stage = read(original['stage'])
    implementation = read(stage['implementation_plan']); clock = read(inputs['original_phase_clock'])
    c.require(driver['request'] == inputs['original_driver_request']
        and phase_request['stage'] == original['stage'] and phase_request['plan'] == original['plan']
        and phase_request['release'] == original['release']
        and phase_request['parent'] == phase['supervisor_identity'] == driver['identity']
        and phase_request['component'] == 'live' and phase_request['mode'] == 'qualification'
        and phase_request['model'] is True and phase_request['inputs'] == {'plan_item': stage['implementation_plan']},
        'Exact original scientific identity, ownership and excluded qualification role')
    original_execution.validate_request(phase_request)
    c.require(implementation['qualification_only'] is True and implementation['commitment'] is None
        and set(implementation['model_weights'].values()) == {root.WEIGHTS},
        'Three excluded aliases of the adopted r0, never learned-model selection')
    c.require(driver['status'] == phase['status'] == driver_result['status'] == phase_result['status'] == 'failed'
        and type(driver['actual_exit_code']) is int and driver['actual_exit_code'] == 1
        and type(phase['actual_exit_code']) is int and phase['actual_exit_code'] == 1
        and driver_result['payload'] is phase_result['payload'] is None
        and driver_result['executions'] == [inputs['original_phase_exit']]
        and driver_result['request'] == inputs['original_driver_request']
        and driver_result['identity'] == driver['identity']
        and phase_result['request'] == phase['request'] and phase_result['identity'] == phase['identity']
        and 'Service exit/cleanup failed; preserved' in phase_result['error']
        and 'Failed phase preserved; no implicit retry' in driver_result['error'],
        'The original failed results and codes remain failed, with exactly one phase')
    from tools import future_training_rules_20261021 as guard
    c.require(phase_result['corrected_runtime_sources'] == guard.SOURCE_HASHES,
              'The original actual corrected-source startup completed')
    c.require(driver['command'] == driver['observed_command'] ==
        original_launcher.command(inputs['original_driver_request'], 'driver')
        and phase['command'] == phase['observed_command'] ==
        original_execution._command(root.resolve(phase['request']).parent, phase['request']),
        'Exact original observed module/executable/request commands')
    c.require(observer['status'] == 'failed' and observer['observed_exit'] == inputs['original_driver_exit']
        and observer['request'] == inputs['original_driver_request']
        and observer['identity'] == driver['observer_identity']
        and not original_execution.exact_alive(observer['identity']),
        'Original outside observer is absent and still records failure')
    nonzero = {key(driver['identity']), key(phase['identity'])}
    check_custody(driver, nonzero); check_custody(phase, nonzero)
    c.require(set(map(key, phase['custody']['identities'])).issubset(set(map(key, driver['custody']['identities']))),
              'All inner native identities belong to the original outer ownership proof')
    check_compaction_failure(service)
    c.require(service['role'] == 'qualification' and service['plan'] == stage['implementation_plan']
        and len(service['requests']) == 31 and service['wire'] is not None and service['wire_archive'] is not None,
        'Exact completed 31-request excluded service with its retained raw archives')
    life = root.resolve(inputs['original_service_exit']).parent
    c.require(life == ORIGIN/'work/phases/actual_endpoints/worker/live/services/life_0000', 'Exact failed service life')
    runtime = read(service['runtime']); native_item = c.artifact(life/'service/native_clean_exit.json')
    native = read(native_item); clean = read(c.artifact(life/'service/service_exit.json'))
    original_transport.verify_native_exit(life, service, runtime)
    c.require(clean['status'] == 'passed' and clean['error'] is None and clean['identity'] == service['identity']
        and clean['requests'] == 31 and clean['guarded_decisions'] == 183
        and native['all_nine_actual_exit0'] is True and not original_execution.exact_alive(service['identity']),
        'Actual service and nine native processes completed successfully; compaction alone failed')
    for name in ('failure.json', 'decision_timeout.json'):
        c.require(not (life/'service'/name).exists(), 'No failed decision or deadline is eligible for recovery')
    check_clock(driver, clock, original['release']); check_clock(phase, phase_request['local'], original['release'])
    c.require(clock['seconds'] == 21600, 'Original six-hour clone qualification allowance')
    # Historical validation is reusable after this window expires. The new
    # recovery owner must enforce current admission inside this original window,
    # and later acceptance must check that owner's observed exit timestamps.
    read(original['plan']); read(original['release_item']); read(phase['request']); read(original['stage_clock'])
    for item in (original['release']['clock'], original['release']['boot_identity'], stage['independent_review']): read(item)
    for item in stage['sources'] + stage['runtime_inputs'] + implementation['source_inputs']: inv.add(item)
    boundary()
    return dict(original_plan=implementation, original_plan_item=stage['implementation_plan'],
        original_release=original['release'], original_phase_clock=clock,
        original_phase_clock_item=inputs['original_phase_clock'], original_stage=original['stage'],
        original_driver_request=original, original_phase_request=phase_request,
        service_exit=inputs['original_service_exit'], service=service,
        original_failed_attempt_preserved=True, original_success_claimed=False,
        checked_input_items=inv.result())
