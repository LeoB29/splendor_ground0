"""Cycle-3 collection stage glue: prepare, review hand-off, freeze, driver requests, launch pre-check, acceptance.

Cycle 2 ran these steps by hand: inline python calls of stage_preparation_v3.prepare_collection / freeze_contract
and launch_v4.prepare_driver, then `python -B -m tools.splendorust_cycle2_20261125.launch_v4 launch --request R
--sha256 S` for each driver, and ad hoc acceptance files (detached_v4_01/qualification.json) before the independent
closeout. Its records: PREP2/collection/prepared_root01..04 (inventory, effective/implementation_plan.json,
qualification_contract.json, result.json), reviews/collection_qualification_contract0N.json (schema
cycle2_independent_stage_contract_review_v1, required order detached_fixture -> independent detached validation ->
collection_qualification -> independent acceptance before the production freeze), collection/qualification_freeze0N.json,
detached_v4_01 (300 s detached fixture, about 22 s), collection/actual_qualificationNN (12 h stage clock; 16
counterexamples, 4 excluded engineering games, mid-move pause/resume, replay pause/resume, audits; about 17 minutes
in total across qualification02-04) and reviews/collection_actual_qualification04_closeout.json.

Cycle 2's scientific stage had no builder either. collection/scientific_contract04.json is qualification_freeze04
minus its review and qualification-only fields (inherited clock, prefix, failed predecessor), with purpose scientific,
driver operation collection and a 216 h stage clock, plus the actual qualification exit and the independent closeout
(collection_qualification_exit, collection_qualification_review); the same implementation plan and source/runtime
lists. Its review (reviews/collection_scientific_contract04.json) set production_launch_approved and bound the
qualification exit and closeout. The main driver (collection/scientific_driver02) ran pipeline_v4.collect_all under the
unchanged global clock; pause_request.json in the driver root drains the active cell and resume_from continues a
cleanly paused driver in a new root. Here the scientific contract is derived the same way from the qualification stage
that actually ran, and additionally binds its freeze, driver result and self-check record.

This module calls the same functions of the cycle-3 copies (stage_preparation, launch, execution, cycle_clock) and adds
only: fixed cycle-3 destinations, a stricter review-record check before freezing, a Windows Job pre-check before a
launch (a launch refused by the Job still burns its driver root, because the observer logs are opened exclusively),
and acceptance records. Every command checks the corrected-rules sources first (AGENTS.md).

CLI (python -B -m tools.splendorust_cycle3_20261206.collection_stage ...). --contract/--review/--stage/--request/--exit
take repository-relative POSIX paths of existing records (as earlier steps print them); --folder/--destination/--root
name new outputs relative to PREP3 (defaults below):
  preflight                                   read-only: bridge, plan, binding, clocks, boot, disk, shell Job
  prepare [--folder F]                        inventory, implementation plan, contract, result.json
  freeze --contract C --review R [--destination D]
  driver --operation O --stage S [--root D] [--seconds N]    publishes phase_clock.json and driver_request.json
  launch --request Q                          Job pre-check, then launch.launch (user's Terminal tab only)
  accept-fixture --exit E | accept-qualification --exit E    after the drivers ended; writes the self-check record
  prepare-scientific --exit E --closeout R [--destination D]  scientific contract from the accepted qualification
  freeze-scientific --contract C --review R [--destination D]
  driver --operation collection --stage S [--root D] [--resume-from E]   216 h scientific driver request
  pause --root D [--reason T]                 asks a running scientific driver to drain and pause cleanly
  accept-scientific --exit E                  after the scientific driver ended; writes the self-check record
  status --root D                             read-only progress of one driver root (PREP3-relative)
"""
import argparse
import ctypes
from ctypes import wintypes
import shutil
import sys

from . import common as c, cycle_clock, execution, launch, plan as science, stage_preparation as sp

PREPARED = 'collection/prepared01'
REVIEW = 'reviews/collection_qualification_contract01.json'
QUALIFICATION_FREEZE = 'collection/qualification_freeze01.json'
ROOTS = {'detached_fixture': 'collection/detached_fixture01',
         'collection_qualification': 'collection/actual_qualification01',
         'collection': 'collection/scientific_driver01'}
FIXTURE_SECONDS = 300.
REVIEW_SCHEMA = 'cycle2_independent_stage_contract_review_v1'
REQUIRED_ORDER = ['detached_fixture', 'independent actual detached exit/ownership/absence validation',
                  'collection_qualification', 'independent qualification acceptance before production freeze']
DISK_NEED_GIB = 131
CLOSEOUT = 'reviews/collection_actual_qualification01_closeout.json'
CLOSEOUT_SCHEMA = 'cycle2_independent_actual_qualification_closeout_v1'
CHECK_SCHEMA = 'cycle3_collection_qualification_self_check_v1'
SCIENTIFIC_CONTRACT = 'collection/scientific_contract01.json'
SCIENTIFIC_REVIEW = 'reviews/collection_scientific_contract01.json'
SCIENTIFIC_FREEZE = 'collection/scientific_freeze01.json'
SCIENTIFIC_SECONDS = 216 * 3600
QUALIFICATION_ONLY = ('independent_review', 'original_qualification_clock', 'preserved_predecessor', 'qualification_prefix')
BINDINGS = ('collection_qualification_freeze', 'collection_qualification_exit', 'collection_qualification_result',
            'collection_qualification_acceptance', 'collection_qualification_review')


def item_of(relative):
    return c.artifact(c.ROOT / relative)


def relative(path):
    return path.relative_to(c.ROOT).as_posix()


# ---------------------------------------------------------------- read-only checks

def shell_job():
    """Is this process in a Windows Job, and may its children break away? Launch needs breakaway."""
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    kernel.IsProcessInJob.restype = wintypes.BOOL
    inside = wintypes.BOOL()
    c.require(kernel.IsProcessInJob(kernel.GetCurrentProcess(), None, ctypes.byref(inside)), 'Read Job membership')
    if not inside.value:
        return dict(in_job=False, breakaway_ok=None, can_launch=True)

    class Basic(ctypes.Structure):
        _fields_ = [('PerProcessUserTimeLimit', ctypes.c_int64), ('PerJobUserTimeLimit', ctypes.c_int64),
                    ('LimitFlags', wintypes.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t),
                    ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD),
                    ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD), ('SchedulingClass', wintypes.DWORD)]
    info = Basic()
    kernel.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                                 ctypes.POINTER(wintypes.DWORD)]
    kernel.QueryInformationJobObject.restype = wintypes.BOOL
    if not kernel.QueryInformationJobObject(None, 2, ctypes.byref(info), ctypes.sizeof(info), None):
        return dict(in_job=True, breakaway_ok=None, can_launch=False)
    breakaway = bool(info.LimitFlags & 0x800)  # JOB_OBJECT_LIMIT_BREAKAWAY_OK (immediate Job only)
    return dict(in_job=True, breakaway_ok=breakaway, can_launch=breakaway)


def check_binding(binding_item):
    """The collector preparation's acceptance of the seed-registry binding, without preparing anything."""
    from tools.splendorust_cycle3_collection_20261206 import common as cc, schedule
    binding = cc.read_artifact(binding_item)
    registry = cc.read_artifact(binding['registry'])
    targets, ours = binding['targets'], schedule.build()['specifications'] + schedule.engineering()
    c.require(binding['schema'] == 'cycle2_seed_registry_binding_v1' and binding['status'] == 'passed'
              and type(binding['observed_scan_exit_code']) is int and binding['observed_scan_exit_code'] == 0
              and binding['collection_specifications_sha256'] == cc.digest(ours)
              and binding['target_sha256'] == cc.digest(targets)
              and binding['target_count'] == len(targets) == len(set(targets))
              and {s['seed_decimal'] for s in ours} <= set(targets) and registry['status'] == 'passed'
              and registry['collisions'] == [] and registry['target_count'] == binding['target_count']
              and registry['skipped_oversized'] == [], 'Passed seed-registry binding')
    cc.verify([binding['scanner_source']])
    return dict(targets=len(targets), checked=len(registry['checked']), elapsed_seconds=registry['elapsed_seconds'])


def preflight():
    from . import bridge
    from tools.splendorust_future_pause_20261122.coordinator import boot_id
    report = dict(schema='cycle3_collection_preflight_v1', boot_id=boot_id(), shell=shell_job())
    report['bridge'] = bridge.verify()['status']
    report['plan'] = None
    if c.PLAN.exists():
        science.validate_plan(c.read(c.PLAN))
        report['plan'] = c.artifact(c.PLAN)
    binding = c.PREP / 'reservation01' / 'binding.json'
    report['binding'] = check_binding(c.artifact(binding)) if binding.exists() else None
    report['cycle_clock'] = None
    if cycle_clock.clock_path().exists():
        try:
            cycle_clock.release()
            report['cycle_clock'] = 'valid_same_boot'
        except ValueError as error:
            report['cycle_clock'] = 'refused: ' + str(error)
    report['free_gib'] = round(shutil.disk_usage(c.ROOT).free / 2**30, 1)
    report['disk_need_gib'] = DISK_NEED_GIB
    return report


# ---------------------------------------------------------------- preparation, review hand-off and freeze

def prepare(folder=None, *, purpose='qualification'):
    folder = c.PREP / (folder or PREPARED)
    result = sp.prepare_collection(folder, purpose=purpose)
    contract = execution.read_bound(result['contract'])
    inventory = execution.read_bound(result['inventory'])
    summary = dict(schema='cycle3_collection_preparation_v1', purpose=purpose, plan=contract['plan'], **result,
                   stage_contract_sha256=c.digest(contract),
                   source_counts=dict(local=len(contract['sources']), external_runtime=len(contract['runtime_inputs']),
                                      runtime_rebindings=len(contract['runtime_rebindings'])),
                   unresolved_module_strings=inventory['unresolved_module_strings'],
                   review=dict(destination=relative(c.PREP / REVIEW), schema=REVIEW_SCHEMA,
                               required=dict(approved=True, blocking_findings=[], status='passed',
                                             stage_contract=result['contract'],
                                             stage_contract_sha256=c.digest(contract)),
                               required_execution_order=REQUIRED_ORDER),
                   freeze_destination=relative(c.PREP / QUALIFICATION_FREEZE))
    return c.publish(folder / 'result.json', summary)


def contract_review(review_item, contract_item):
    review = execution.read_bound(review_item)
    c.require(c.resolve(review_item).parent == c.PREP / 'reviews', 'Independent review recorded under PREP3/reviews')
    c.require(review.get('schema') == REVIEW_SCHEMA and review.get('status') == 'passed'
              and review.get('stage_contract') == contract_item, 'Independent review of this exact stage contract')
    return review


def freeze(contract_item, review_item, destination=None):
    c.require(execution.read_bound(contract_item)['purpose'] == 'qualification', 'Qualification contract')
    contract_review(review_item, contract_item)
    destination = c.PREP / (destination or QUALIFICATION_FREEZE)
    frozen = sp.freeze_contract(contract_item, review_item, destination)
    execution.validate_stage(frozen, c.artifact(c.PLAN))
    return frozen


# ---------------------------------------------------------------- drivers

def launch_command(request_item):
    return [sys.executable, '-B', '-m', 'tools.splendorust_cycle3_20261206.collection_stage', 'launch',
            '--request', request_item['path']]


def frozen_launch_command(request_item):
    """The copied launcher's own command line (cycle 2's form); same launch, without the Job pre-check."""
    return [sys.executable, '-B', '-m', 'tools.splendorust_cycle3_20261206.launch', 'launch',
            '--request', str(c.resolve(request_item)), '--sha256', request_item['sha256']]


def driver(operation, stage_item, *, root=None, seconds=None, resume_from=None):
    """Publish the phase clock and driver request. The phase clock starts now: launch right after.

    A resumed scientific driver (resume_from: the observed exit of a cleanly paused one) needs an explicit new root and
    keeps the original phase clock and release (launch.prepare_driver)."""
    c.require(operation in ROOTS, 'Known collection driver operation')
    c.require(resume_from is None or (operation == 'collection' and root is not None and seconds is None),
              'Only a scientific driver resumes, in an explicit new root, with its original allowance')
    root = c.PREP / (root or ROOTS[operation])
    sp.check_stage_outputs(root)
    if seconds is None and operation == 'detached_fixture':
        seconds = FIXTURE_SECONDS
    release = cycle_clock.release()
    if operation == 'collection':
        stage = execution.validate_stage(stage_item, c.artifact(c.PLAN))
        c.require(stage['purpose'] == 'scientific' and all(k in stage for k in BINDINGS), 'Frozen scientific stage')
        qualified = execution.read_bound(execution.read_bound(stage['collection_qualification_exit'])['request'])
        c.require(qualified['release'] == release, "Scientific stage runs under the qualification's original cycle clock")
    item = launch.prepare_driver(root, stage_item, operation, release, seconds=seconds, resume_from=resume_from)
    return dict(request=item, launch=launch_command(item), frozen_launch=frozen_launch_command(item))


def launch_request(request_item):
    shell = shell_job()
    c.require(shell['can_launch'], 'This shell is inside a Windows Job without breakaway; launch from the user\'s '
                                   'Terminal tab (nothing was written)')
    return launch.launch(request_item)


# ---------------------------------------------------------------- acceptance (self-checks; the closeout is independent)

def accept_fixture(exit_item):
    original, result = launch.validate_driver_exit(exit_item)
    payload = result['payload']
    c.require(original['operation'] == 'detached_fixture' and payload['status'] == 'passed'
              and payload['models'] == 0 and payload['new_games'] == 0, 'Detached model-free fixture passed')
    execution.validate_exit(execution.read_bound(payload['execution']))
    root = c.ROOT / original['root']
    return c.publish(root / 'qualification.json', dict(status='passed', actual_exit=exit_item, models=0, new_games=0,
                                                       all_exact_owned_and_observer_absent=True))


def check_qualification(exit_item):
    """The actual qualification driver ended cleanly and passed; shared by accept-qualification and prepare-scientific."""
    original, result = launch.validate_driver_exit(exit_item)
    payload = result['payload']
    c.require(original['operation'] == 'collection_qualification' and payload['status'] == 'passed'
              and payload['scientific_games'] == 0 and payload['training_updates'] == 0
              and payload['actual_midmove_pause'] is True and payload['original_clocks_retained'] is True,
              'Collection qualification passed without scientific games or updates')
    for name in ('counterexamples', 'engineering_audit'):
        execution.validate_exit(execution.read_bound(payload[name]))
    accepted = execution.read_bound(payload['engineering_result'])
    c.require(accepted['status'] == 'accepted_cycle2_cell' and accepted['engineering'] is True
              and accepted['game_count'] == 4 and accepted['training_updates'] == 0
              and accepted['replay_count'] == accepted['eligible_roots'], 'Independent engineering acceptance')
    return original, payload, accepted


def accept_qualification(exit_item):
    original, payload, accepted = check_qualification(exit_item)
    root = c.ROOT / original['root']
    return c.publish(root / 'qualification_check.json', dict(
        schema=CHECK_SCHEMA, status='passed', actual_driver_exit=exit_item, stage=original['stage'],
        release=original['release'], driver_result=execution.read_bound(exit_item)['result'],
        counterexamples=payload['counterexamples'], engineering_audit=payload['engineering_audit'],
        engineering_result=payload['engineering_result'], engineering_games=accepted['game_count'],
        committed_moves=accepted['eligible_roots'], whole_game_replays=accepted['replay_count'], scientific_games=0,
        training_updates=0, all_exact_owned_and_observer_absent=True,
        independent_closeout_required=relative(c.PREP / CLOSEOUT)))


# ---------------------------------------------------------------- the scientific stage

def prepare_scientific(exit_item, closeout_item, destination=None):
    """Scientific contract = the qualification stage that actually ran, with only purpose, operation and stage clock
    changed, binding its freeze, observed exit, driver result, self-check and independent closeout (cycle 2's
    scientific_contract04 route). Refuses unless the qualification passed, was accepted and closed out."""
    original, payload, accepted = check_qualification(exit_item)
    plan_item = c.artifact(c.PLAN)
    qualified = execution.validate_stage(original['stage'], plan_item)
    c.require(original['operation'] == 'collection_qualification' and qualified['purpose'] == 'qualification'
              and 'qualification_prefix' not in qualified, 'Exact fresh qualification stage')
    c.require(original['release'] == cycle_clock.release(),
              'Qualification ran under the same original cycle clock and boot')
    root = c.ROOT / original['root']
    c.require((root / 'qualification_check.json').is_file(), 'Accepted qualification self-check')
    check_item = c.artifact(root / 'qualification_check.json')
    check = execution.read_bound(check_item)
    exit_record = execution.read_bound(exit_item)
    c.require(check.get('schema') == CHECK_SCHEMA and check['status'] == 'passed' and check['actual_driver_exit'] == exit_item
              and check['stage'] == original['stage'] and check['driver_result'] == exit_record['result'],
              'Accepted qualification self-check')
    closeout = execution.read_bound(closeout_item)
    c.require(c.resolve(closeout_item).parent == c.PREP / 'reviews' and closeout.get('schema') == CLOSEOUT_SCHEMA
              and closeout.get('status') == 'passed' and closeout.get('actual_driver_exit') == exit_item
              and closeout.get('actual_driver_exit_code') == 0, 'Independent closeout of this exact qualification')
    expected = sp.collection_contract(qualified['implementation_plan'], qualified, purpose='scientific',
                                      plan_item=qualified['plan'])
    unchanged = {k: v for k, v in qualified.items() if k not in QUALIFICATION_ONLY}
    c.require(dict(unchanged, purpose='scientific', driver_operations=['collection'],
                   stage_seconds=SCIENTIFIC_SECONDS) == expected,
              'Scientific contract changes only purpose, driver operation and stage clock')
    contract = dict(expected, collection_qualification_freeze=original['stage'], collection_qualification_exit=exit_item,
                    collection_qualification_result=exit_record['result'], collection_qualification_acceptance=check_item,
                    collection_qualification_review=closeout_item)
    sp.require_candidate_sources(contract)
    item = c.publish(c.PREP / (destination or SCIENTIFIC_CONTRACT), contract)
    return dict(contract=item, stage_contract_sha256=c.digest(contract),
                review=dict(destination=relative(c.PREP / SCIENTIFIC_REVIEW), schema=REVIEW_SCHEMA,
                            required=dict(approved=True, blocking_findings=[], status='passed', stage_contract=item,
                                          stage_contract_sha256=c.digest(contract), production_launch_approved=True,
                                          actual_qualification_exit=exit_item, qualification_closeout=closeout_item)),
                freeze_destination=relative(c.PREP / SCIENTIFIC_FREEZE))


def freeze_scientific(contract_item, review_item, destination=None):
    contract = execution.read_bound(contract_item)
    c.require(contract['purpose'] == 'scientific' and contract['driver_operations'] == ['collection']
              and contract['stage_seconds'] == SCIENTIFIC_SECONDS and all(k in contract for k in BINDINGS),
              'Scientific contract')
    review = contract_review(review_item, contract_item)
    c.require(review.get('production_launch_approved') is True
              and review.get('actual_qualification_exit') == contract['collection_qualification_exit']
              and review.get('qualification_closeout') == contract['collection_qualification_review'],
              'Independent production approval of this exact scientific contract')
    for key in BINDINGS:
        c.verify(contract[key])
    frozen = sp.freeze_contract(contract_item, review_item, c.PREP / (destination or SCIENTIFIC_FREEZE))
    execution.validate_stage(frozen, c.artifact(c.PLAN))
    return frozen


def pause(root, reason='Clean pause requested through collection_stage'):
    """Ask a running scientific driver to drain its active cell and pause (pipeline.Driver.check)."""
    root = c.PREP / root
    item = c.artifact(root / 'driver_request.json')
    request = launch.request(item)
    c.require(request['operation'] == 'collection' and (root / 'launch_receipt.json').exists()
              and not (root / 'observed_driver_exit.json').exists(), 'Pause only a launched, running scientific driver')
    return c.publish(root / 'pause_request.json', dict(schema='cycle3_pause_request_v1', request=item, reason=reason,
                                                       time=c.now()))


def accept_scientific(exit_item):
    original, result = launch.validate_driver_exit(exit_item)
    payload = result['payload']
    c.require(original['operation'] == 'collection' and payload['status'] == 'passed'
              and payload['completed_games'] == 4352, 'Completed scientific collection driver')
    execution.validate_exit(execution.read_bound(payload['acceptance']))
    accepted = execution.read_bound(payload['collection_result'])
    c.require(accepted['status'] == 'accepted_cycle2_collection' and accepted['training_games'] == 4096
              and accepted['assessment_games'] == 256 and accepted['training_updates'] == 0
              and accepted['engineering_excluded'] is True and accepted['raw_integrity']['status'] == 'passed',
              'Complete independent collection acceptance')
    root = c.ROOT / original['root']
    return c.publish(root / 'collection_check.json', dict(
        schema='cycle3_collection_scientific_self_check_v1', status='passed', actual_driver_exit=exit_item,
        stage=original['stage'], resumed_from=original['resume_from'], acceptance=payload['acceptance'],
        collection_result=payload['collection_result'], training_games=4096, assessment_games=256,
        completed_games=4352, training_updates=0, all_exact_owned_and_observer_absent=True,
        independent_closeout_required=relative(c.PREP / 'reviews/collection_scientific_closeout01.json')))


def status(root):
    """Read-only: which receipts exist under one driver root (PREP3-relative), and the state of each owned phase."""
    root = c.PREP / root
    names = ('driver_request.json', 'phase_clock.json', 'launch_receipt.json', 'launch_failure.json', 'observer_claim.json',
             'driver_release.json', 'original_release.json', 'driver_result.json', 'observed_driver_exit.json',
             'observer_result.json', 'qualification.json', 'qualification_check.json', 'collection_check.json',
             'pause_request.json', 'inherited_release.json')
    report = dict(root=relative(root), present=[n for n in names if (root / n).exists()], phases={},
                  accepted_cells=len(list((root / 'accepted_cells').glob('*.json'))))
    phases = root / 'phases'
    for phase in sorted(phases.iterdir()) if phases.is_dir() else []:
        observed = phase / 'observed_exit.json'
        report['phases'][phase.name] = c.read(observed)['status'] if observed.exists() else 'running_or_incomplete'
    if (root / 'launch_receipt.json').exists():
        report['observer_alive'] = execution.exact_alive(c.read(root / 'launch_receipt.json')['identity'])
    if (root / 'observed_driver_exit.json').exists():
        exit_record = c.read(root / 'observed_driver_exit.json')
        report['driver_exit'] = dict(status=exit_record['status'], actual_exit_code=exit_record['actual_exit_code'])
    return report


def main(argv):
    from tools import future_training_rules_20261021 as guard
    guard.verify_runtime_sources()  # AGENTS.md: every new process checks the corrected-rules sources first
    parser = argparse.ArgumentParser(prog='python -B -m tools.splendorust_cycle3_20261206.collection_stage')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('preflight')
    sub = commands.add_parser('prepare'); sub.add_argument('--folder')
    sub = commands.add_parser('freeze'); sub.add_argument('--contract', required=True)
    sub.add_argument('--review', required=True); sub.add_argument('--destination')
    sub = commands.add_parser('driver'); sub.add_argument('--operation', required=True, choices=sorted(ROOTS))
    sub.add_argument('--stage', required=True); sub.add_argument('--root'); sub.add_argument('--seconds', type=float)
    sub.add_argument('--resume-from')
    sub = commands.add_parser('launch'); sub.add_argument('--request', required=True)
    for name in ('accept-fixture', 'accept-qualification', 'accept-scientific'):
        commands.add_parser(name).add_argument('--exit', required=True)
    sub = commands.add_parser('prepare-scientific'); sub.add_argument('--exit', required=True)
    sub.add_argument('--closeout', required=True); sub.add_argument('--destination')
    sub = commands.add_parser('freeze-scientific'); sub.add_argument('--contract', required=True)
    sub.add_argument('--review', required=True); sub.add_argument('--destination')
    sub = commands.add_parser('pause'); sub.add_argument('--root', required=True); sub.add_argument('--reason')
    commands.add_parser('status').add_argument('--root', required=True)
    args = parser.parse_args(argv)
    if args.command == 'preflight':
        value = preflight()
    elif args.command == 'prepare':
        value = prepare(args.folder)
    elif args.command == 'freeze':
        value = freeze(item_of(args.contract), item_of(args.review), args.destination)
    elif args.command == 'driver':
        value = driver(args.operation, item_of(args.stage), root=args.root, seconds=args.seconds,
                       resume_from=None if args.resume_from is None else item_of(args.resume_from))
    elif args.command == 'launch':
        value = launch_request(item_of(args.request))
    elif args.command == 'accept-fixture':
        value = accept_fixture(item_of(args.exit))
    elif args.command == 'accept-qualification':
        value = accept_qualification(item_of(args.exit))
    elif args.command == 'prepare-scientific':
        value = prepare_scientific(item_of(args.exit), item_of(args.closeout), args.destination)
    elif args.command == 'freeze-scientific':
        value = freeze_scientific(item_of(args.contract), item_of(args.review), args.destination)
    elif args.command == 'pause':
        value = pause(args.root, *([args.reason] if args.reason else []))
    elif args.command == 'accept-scientific':
        value = accept_scientific(item_of(args.exit))
    else:
        value = status(args.root)
    print(c.canonical(value))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
