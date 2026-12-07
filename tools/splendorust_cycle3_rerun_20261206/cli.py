"""Cycle-3 one-cell rerun: per-incident commands (design note section 8.3; runbook drafted with the package).

Every command checks the corrected-rules sources first (AGENTS.md). --failed-cell/--contract/--review/--stage/--exit take
repository-relative POSIX paths of existing records (as earlier steps print them); --failed-root/--root name driver
roots relative to PREP3 (outputs/splendorust_cycle3_preparation_20261206_01).

  diagnose --failed-root D [--copy-parent T]   read-only diagnosis of the failed driver; publishes rerun_NN/failed_cell.json
                                               (the database is read from a byte-identical copy in a temporary folder
                                               under T, default the system temporary folder)
  prepare --failed-cell P                      rerun contract, source bridge and rerun stage contract; prints the review
                                               requirements (compact independent review of the incident)
  freeze --contract S --review R               the rerun stage (stage contract + review), revalidated
  driver --stage F [--root D --resume-from E]  rerun driver request under the original release and stage clock; prints
                                               the launch command (copied launcher with --sha256; user's Terminal tab)
  status --root D                              read-only progress of one driver root
  pause --root D [--reason T]                  asks a running rerun driver to drain and pause cleanly
  accept --exit E                              after the rerun driver ended: collection acceptance over all 272 audits and
                                               every rerun comparison; writes the self-check record

Launch (never from a tool shell inside a Windows Job; the copied launcher refuses there before writing):
  python -B -m tools.splendorust_cycle3_rerun_20261206.launch launch --request <absolute request path> --sha256 <sha256>
"""
import argparse
import sys

from tools.splendorust_cycle3_20261206 import common as c, execution, stage_preparation as sp
from . import bridge, diagnose as d, launch, rerun

PREPARED_SCHEMA = 'cycle3_one_cell_rerun_preparation_v1'
CHECK_SCHEMA = 'cycle3_collection_rerun_self_check_v1'
PAUSE_SCHEMA = 'cycle3_pause_request_v1'


def item_of(relative):
    return c.artifact(c.ROOT / relative)


# ---------------------------------------------------------------- 1. diagnose

def run_diagnose(failed_root, copy_parent=None):
    value = d.build(c.PREP / failed_root, copy_parent=copy_parent)
    item = c.publish(rerun.folder(value['rerun']) / 'failed_cell.json', value)
    rerun.check_failed_cell(item)
    return dict(failed_cell=item, rerun=value['rerun'], cell_id=value['cell_id'], phase=value['phase']['label'],
                known_causes=value['known_causes'], committed_plies=value['committed_plies'],
                all_games_finished=value['all_games_finished'], uncommitted=len(value['uncommitted']),
                identities=len(value['identities']), database_read=value['database']['read'])


# ---------------------------------------------------------------- 2. prepare (contract), 3. review hand-off

def prepare(failed_item):
    failed = rerun.check_failed_cell(failed_item)
    number = failed['rerun']
    folder = rerun.folder(number)
    record = rerun.contract(failed_item)
    rerun.validate_record(record, deep=False)
    rerun.require_fresh(record)
    sp.check_publishable([('root', folder / 'rerun_contract.json'), ('root', folder / 'rerun_freeze.json'),
                          ('root', rerun.review_path(number))])
    contract_item = c.publish(folder / 'rerun_contract.json', record)
    bridge_item = c.publish(folder / 'source_bridge.json', bridge.verify())
    stage = rerun.stage_contract(contract_item, bridge_item)
    stage_item = c.publish(folder / 'stage_contract.json', stage)
    rerun.check_stage(stage, recompute=True)
    summary = dict(schema=PREPARED_SCHEMA, rerun=number, failed_cell=failed_item, rerun_contract=contract_item,
                   source_bridge=bridge_item, stage_contract=stage_item, stage_contract_sha256=c.digest(stage),
                   incident=dict(failed_driver=record['failed_driver'], cell_id=record['cell_id'],
                                 cell_index=record['cell_index'], phase=failed['phase']['label'],
                                 known_causes=record['known_causes'], committed_plies=failed['committed_plies'],
                                 all_games_finished=failed['all_games_finished'], drivers=len(record['drivers']),
                                 prefix_cells=len(record['prefix']), earlier_reruns=len(record['earlier_reruns']),
                                 destination=record['destination'], root=record['root']),
                   review=dict(destination=rerun.rel(rerun.review_path(number)), schema=rerun.REVIEW_SCHEMA,
                               required=dict(approved=True, blocking_findings=[], status='passed',
                                             stage_contract=stage_item, stage_contract_sha256=c.digest(stage),
                                             rerun_contract=contract_item, failed_cell=failed_item,
                                             rerun_launch_approved=True)),
                   freeze_destination=rerun.rel(folder / 'rerun_freeze.json'))
    return c.publish(folder / 'prepared.json', summary)


def check_review(review_item, stage_item, stage):
    record_item = stage['rerun_contract']
    record = execution.read_bound(record_item)
    review = execution.read_bound(review_item)
    c.require(c.resolve(review_item) == rerun.review_path(record['rerun']), 'Independent incident review at its fixed path')
    c.require(review.get('schema') == rerun.REVIEW_SCHEMA and review.get('status') == 'passed'
              and review.get('approved') is True and review.get('blocking_findings') == []
              and review.get('stage_contract') == stage_item and review.get('stage_contract_sha256') == c.digest(stage)
              and review.get('rerun_contract') == record_item and review.get('failed_cell') == record['failed_cell']
              and review.get('rerun_launch_approved') is True,
              'Independent approval of this exact incident and rerun stage')
    return record


# ---------------------------------------------------------------- 4. freeze

def freeze(stage_item, review_item):
    stage = execution.read_bound(stage_item)
    record = check_review(review_item, stage_item, stage)
    folder = rerun.folder(record['rerun'])
    c.require(c.resolve(stage_item) == folder / 'stage_contract.json', 'The prepared rerun stage contract')
    rerun.check_stage(stage, recompute=True)
    rerun.validate_record(record, deep=False)
    rerun.require_fresh(record)
    frozen = sp.freeze_contract(stage_item, review_item, folder / 'rerun_freeze.json')
    rerun.admissible(frozen)
    return frozen


# ---------------------------------------------------------------- 5. driver, 6. launch command

def launch_command(request_item):
    return [sys.executable, '-B', '-m', 'tools.splendorust_cycle3_rerun_20261206.launch', 'launch',
            '--request', str(c.resolve(request_item)), '--sha256', request_item['sha256']]


def driver(stage_item, *, root=None, resume_from=None):
    """Publish the rerun driver request. Launch right after: the ORIGINAL stage clock keeps running."""
    c.require((root is None) == (resume_from is None), 'A resumed rerun driver needs an explicit new root; a fresh one '
                                                        'uses its contract root')
    item = launch.prepare_driver(stage_item, root=None if root is None else c.PREP / root, resume_from=resume_from)
    return dict(request=item, launch=launch_command(item))


# ---------------------------------------------------------------- status, pause

def status(root):
    """Read-only: which receipts exist under one driver root (PREP3-relative), and the state of each owned phase."""
    root = c.PREP / root
    names = ('driver_request.json', 'phase_clock.json', 'launch_receipt.json', 'launch_failure.json', 'observer_claim.json',
             'driver_release.json', 'original_release.json', 'inherited_release.json', 'driver_result.json',
             'observed_driver_exit.json', 'observer_result.json', 'collection_check.json', 'pause_request.json')
    report = dict(root=rerun.rel(root), present=[n for n in names if (root / n).exists()], phases={},
                  accepted_cells=len(list((root / 'accepted_cells').glob('*.json'))),
                  comparisons=sorted(p.name for p in root.glob('c*_rerun_comparison.json')))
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


def pause(root, reason='Clean pause requested through the one-cell rerun CLI'):
    """Ask a running rerun driver to drain its active cell and pause (pipeline.Driver.check)."""
    root = c.PREP / root
    item = c.artifact(root / 'driver_request.json')
    request = launch.request(item)
    c.require(request['operation'] == 'collection' and (root / 'launch_receipt.json').exists()
              and not (root / 'observed_driver_exit.json').exists(), 'Pause only a launched, running rerun driver')
    return c.publish(root / 'pause_request.json', dict(schema=PAUSE_SCHEMA, request=item, reason=reason, time=c.now()))


# ---------------------------------------------------------------- 7. acceptance (self-check; the closeout is independent)

def accept(exit_item):
    original, result = launch.validate_driver_exit(exit_item)
    payload = result['payload']
    stage = execution.read_bound(original['stage'])
    record = execution.read_bound(stage['rerun_contract'])
    c.require(original['operation'] == 'collection' and payload['status'] == 'passed'
              and payload['completed_games'] == 4352, 'Completed rerun collection driver')
    execution.validate_exit(execution.read_bound(payload['acceptance']))
    checked = rerun.validate_record(record, deep=False)
    acceptance = execution.read_bound(execution.read_bound(payload['acceptance'])['request'])
    audits = acceptance['inputs']['cell_executions']
    c.require(acceptance['component'] == 'collection' and acceptance['mode'] == 'acceptance'
              and acceptance['stage'] == record['original_scientific_stage'] and len(audits) == rerun.CELLS
              and audits[:len(checked['audits'])] == checked['audits'],
              'Normal collection acceptance over all 272 audits, the accepted prefix first')
    accepted = execution.read_bound(payload['collection_result'])
    c.require(accepted['status'] == 'accepted_cycle2_collection' and accepted['training_games'] == 4096
              and accepted['assessment_games'] == 256 and accepted['training_updates'] == 0
              and accepted['engineering_excluded'] is True and accepted['raw_integrity']['status'] == 'passed',
              'Complete independent collection acceptance')
    comparisons = payload['rerun_comparisons']
    c.require(type(comparisons) is list and comparisons
              and rerun.require_comparisons(record, comparisons[-1]) == comparisons, 'Every rerun compared exactly')
    root = c.ROOT / original['root']
    return c.publish(root / 'collection_check.json', dict(
        schema=CHECK_SCHEMA, status='passed', actual_driver_exit=exit_item, stage=original['stage'],
        original_scientific_stage=record['original_scientific_stage'], rerun_contract=stage['rerun_contract'],
        resumed_from=original['resume_from'], acceptance=payload['acceptance'],
        collection_result=payload['collection_result'], rerun_comparisons=comparisons, training_games=4096,
        assessment_games=256, completed_games=4352, training_updates=0, historical_failed_drivers_preserved=True,
        all_exact_owned_and_observer_absent=True,
        independent_closeout_required=rerun.rel(rerun.closeout_path(record['rerun']))))


def main(argv):
    from tools import future_training_rules_20261021 as guard
    guard.verify_runtime_sources()  # AGENTS.md: every new process checks the corrected-rules sources first
    parser = argparse.ArgumentParser(prog='python -B -m tools.splendorust_cycle3_rerun_20261206.cli')
    commands = parser.add_subparsers(dest='command', required=True)
    sub = commands.add_parser('diagnose'); sub.add_argument('--failed-root', required=True)
    sub.add_argument('--copy-parent')
    commands.add_parser('prepare').add_argument('--failed-cell', required=True)
    sub = commands.add_parser('freeze'); sub.add_argument('--contract', required=True)
    sub.add_argument('--review', required=True)
    sub = commands.add_parser('driver'); sub.add_argument('--stage', required=True); sub.add_argument('--root')
    sub.add_argument('--resume-from')
    commands.add_parser('status').add_argument('--root', required=True)
    sub = commands.add_parser('pause'); sub.add_argument('--root', required=True); sub.add_argument('--reason')
    commands.add_parser('accept').add_argument('--exit', required=True)
    args = parser.parse_args(argv)
    if args.command == 'diagnose':
        value = run_diagnose(args.failed_root, args.copy_parent)
    elif args.command == 'prepare':
        value = prepare(item_of(args.failed_cell))
    elif args.command == 'freeze':
        value = freeze(item_of(args.contract), item_of(args.review))
    elif args.command == 'driver':
        value = driver(item_of(args.stage), root=args.root,
                       resume_from=None if args.resume_from is None else item_of(args.resume_from))
    elif args.command == 'status':
        value = status(args.root)
    elif args.command == 'pause':
        value = pause(args.root, *([args.reason] if args.reason else []))
    else:
        value = accept(item_of(args.exit))
    print(c.canonical(value))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
