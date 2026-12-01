"""One authorized rerun of completed batch c201 whose lane cleanup failed; every original ply must match.

The c157 rerun recovery (reproduction_20261129) passed its c157 comparison and accepted c157-c200, then
stopped fail-closed after all 16 c201 games had finished: lane_0's clean service close found one more
process in its Windows Job accounting than its custody had observed. This route reruns the whole of c201
into a separate amended folder, compares all 16 games ply by ply and field by field (as was done for c137),
then continues c202-c271. Nothing historical is relabelled: every earlier driver and the original c201
stay recorded as failed.
"""
from . import common as c, execution_v4 as ex
from . import reproduction_20261128 as first, reproduction_20261129 as second

ORIGINAL_DRIVER = first.OLD                     # scientific_driver02: accepted c000-c136
FIRST = first.DRIVER                            # scientific_recovery_20261128_01: accepted c137-c156
PRIOR = second.DRIVER                           # scientific_recovery_20261129_01: accepted c157-c200, failed in c201
DRIVER = c.PREP / 'collection/scientific_recovery_c201_01'
PREP = c.PREP / 'collection/recovery_c201_01'
DATA = first.DATA
ORIGINAL = DATA / 'cells/c201'
COPY = DATA / 'amended_recovery_c201_01/c201'
FIELDS = first.FIELDS
FAILED = PREP / 'failed_complete_c201.json'
FAILED_SHA256 = '3fc64af7122743ddc7d12225cc787f7e83ff8c069579990e2559df3306846c99'
PRIOR_REQUEST_SHA256 = '12cc65d487b74a09c1c25f69f0b96612abb9991e909cb57995822efa7f15e860'
GAMES = tuple(f'train_{index}' for index in range(3216, 3232))
PLIES = 854
FORCED = 'try:custody.terminate();proof=custody.empty_proof(forced=True)'
UNTRACKED = 'RuntimeError: Job process accounting includes an untracked member; complete custody cannot be claimed'


def contract():
    return dict(schema='cycle2_c201_rerun_v1',
        prior_request=c.artifact(PRIOR/'driver_request.json'),
        prior_failed_exit=c.artifact(PRIOR/'observed_driver_exit.json'),
        prior_observer=c.artifact(PRIOR/'observer_result.json'),
        prior_result=c.artifact(PRIOR/'driver_result.json'),
        c137_exact_reproduction=c.artifact(FIRST/'c137_exact_reproduction.json'),
        c157_rerun_comparison=c.artifact(PRIOR/'c157_rerun_comparison.json'),
        failed_batch=c.artifact(FAILED),
        original_prefix=[c.artifact(ORIGINAL_DRIVER/'accepted_cells'/f'c{i:03d}.json') for i in range(137)],
        first_recovery_prefix=[c.artifact(FIRST/'accepted_cells'/f'c{i:03d}.json') for i in range(137, 157)],
        recovery_prefix=[c.artifact(PRIOR/'accepted_cells'/f'c{i:03d}.json') for i in range(157, 201)],
        comparison_fields=list(FIELDS), root=DRIVER.relative_to(c.ROOT).as_posix(),
        reproduction=COPY.relative_to(c.ROOT).as_posix(), scientific_attempts=1,
        mismatch='stop', remaining_cells=list(range(202, 272)))


def validate_failed(failed, record):
    c.require(record['failed_batch']['sha256'] == FAILED_SHA256, 'Unchanged recorded failed c201 diagnosis')
    c.require(failed['schema'] == 'cycle2_c201_failed_complete_v1' and failed['cell_id'] == 'c201' and
              [g['game_id'] for g in failed['games']] == list(GAMES) and failed['uncommitted'] == [] and
              failed['committed_plies'] == PLIES == sum(g['plies'] for g in failed['games']),
              'Sixteen completed games and 854 committed plies')
    for game in failed['games']:
        c.require(c.resolve(game['game']) == ORIGINAL/'games'/game['game_id']/'game.json' and game['plies'] > 0,
                  'Original exact game path')
    c.require(failed['failed_phase'] == c.artifact(PRIOR/'phases/c201_collect/observed_exit.json') and
              failed['coordinator'] == c.artifact(ORIGINAL/'coordinator.sqlite'), 'Diagnosis bound to the failed phase')
    phase = ex.read_bound(failed['failed_phase'])
    c.require(phase['status'] == 'failed' and phase['actual_exit_code'] != 0, 'Failed original c201 phase')
    for identity in [*phase['custody']['identities'], phase['identity']]:
        c.require(not ex.exact_alive(identity), 'Failed c201 phase owner still present')


def validate_prior_cleanup(failed):
    """The c201 stray process also defeated the driver-level forced proof, after the whole Job was terminated.

    Accept exactly that one recorded error; every known owner must still be proven absent by the callers.
    """
    errors = failed['cleanup_errors']
    c.require(failed['custody'] is None and type(errors) is list and len(errors) == 1 and
              FORCED in errors[0] and errors[0].rstrip().endswith(UNTRACKED),
              'Only the recorded untracked-member accounting error after whole-Job termination')


def validate_origin(record):
    """Return (c157 rerun recovery request, original collection request)."""
    c.require(record == contract(), 'Rerun must bind the exact failed recovery, prefixes and fixed destinations')
    c.require(record['prior_request']['sha256'] == PRIOR_REQUEST_SHA256, 'Exact c157 rerun recovery request')
    prior = ex.read_bound(record['prior_request'])
    failed = ex.read_bound(record['prior_failed_exit'])
    observer = ex.read_bound(record['prior_observer'])
    result = ex.read_bound(record['prior_result'])
    validate_prior_cleanup(failed)
    c.require(failed['request'] == record['prior_request'] and failed['status'] == 'failed' and
              failed['actual_exit_code'] != 0 and type(result['error']) is str and
              'Owned phase failed; preserve it and stop' in result['error'] and
              failed['result'] == record['prior_result'] and
              observer['observed_exit'] == record['prior_failed_exit'] and observer['status'] == 'failed' and
              observer['request'] == record['prior_request'] and observer['identity'] == failed['observer_identity'] and
              result['status'] == 'failed' and result['request'] == record['prior_request'] and
              result['payload'] is None and result['identity'] == failed['identity'],
              'Failed c157 rerun recovery with its actual observer and result records')
    for identity in [failed['identity'], failed['observer_identity']]:
        c.require(not ex.exact_alive(identity), 'Failed c157 rerun recovery driver or observer still present')
    prior_stage = ex.read_bound(prior['stage'])
    second_record = ex.read_bound(prior_stage['recovery_contract'])
    first_request, original = second.validate_origin(second_record)
    c.require(prior['release'] == original['release'] == first_request['release'] and
              prior['plan'] == original['plan'] and prior_stage['original_scientific_stage'] == original['stage'] and
              prior['recovery_contract'] == prior_stage['recovery_contract'],
              'c157 rerun recovery bound to the original science stage and release')
    c.require(record['c137_exact_reproduction'] == second_record['c137_exact_reproduction'] and
              record['original_prefix'] == second_record['original_prefix'] and
              record['first_recovery_prefix'] == second_record['recovery_prefix'],
              'Same c137 reproduction and earlier accepted prefixes')
    rerun = ex.read_bound(record['c157_rerun_comparison'])
    c.require(rerun['status'] == 'passed_exact_committed_prefix' and rerun['compared_plies'] == second.COMMITTED_PLIES and
              [g['game_id'] for g in rerun['games']] == list(second.GAMES) and rerun['historical_execution'] == 'failed',
              'c157 committed-prefix comparison passed')
    failed_batch = ex.read_bound(record['failed_batch'])
    validate_failed(failed_batch, record)
    c.require(result['executions'] and result['executions'][-1] == failed_batch['failed_phase'],
              'The c157 rerun recovery stopped in the recorded c201 phase')
    return prior, original


def accepted_prefix(record, prior, original):
    second_record = ex.read_bound(ex.read_bound(prior['stage'])['recovery_contract'])
    first_request, checked = second.validate_origin(second_record)
    c.require(checked == original, 'Same original collection request')
    audits = second.accepted_prefix(second_record, first_request, original)
    executions = ex.read_bound(record['prior_result'])['executions']
    for offset, checkpoint in enumerate(record['recovery_prefix']):
        index = 157 + offset
        cell_id = f'c{index:03d}'
        expected = c.artifact(PRIOR/'phases'/(cell_id+'_audit')/'observed_exit.json')
        row = ex.read_bound(checkpoint)
        c.require(row == dict(cell_id=cell_id, audit=expected, completed_games=16*(index+1),
                              plan=prior['plan'], stage=prior['stage']), 'c157 rerun recovery ordered accepted cell')
        exit_record = ex.read_bound(row['audit'])
        worker = ex.read_bound(exit_record['result'])
        request = ex.read_bound(exit_record['request'])
        root = second.COPY if cell_id == 'c157' else DATA/'cells'/cell_id
        c.require(exit_record['status'] == 'passed' and exit_record['actual_exit_code'] == 0 and
                  request['stage'] == original['stage'] and request['mode'] == 'audit' and
                  request['release'] == original['release'] and worker['status'] == 'passed' and
                  worker['request'] == exit_record['request'] and request['inputs']['cell_root'] == str(root) and
                  row['audit'] in executions, 'Exact passed c157 rerun recovery audit')
        audits.append(row['audit'])
    c.require(len(audits) == 201, 'All accepted cells c000-c200 preserved')
    return audits


def compare_batch(root, boundary):
    from tools.splendorust_cycle2_collection_20261125_v3.common import read_artifact
    c.require(root == COPY, 'Only predeclared c201 rerun')
    item = c.artifact(FAILED)
    c.require(item['sha256'] == FAILED_SHA256, 'Unchanged recorded failed c201 diagnosis')
    failed = ex.read_bound(item)
    header = lambda game: {key: value for key, value in game.items() if key != 'rows'}
    output = []
    for game in failed['games']:
        boundary()
        game_id = game['game_id']
        c.require(c.resolve(game['game']) == ORIGINAL/'games'/game_id/'game.json', 'Original exact game path')
        left = ex.read_bound(game['game'])
        new = c.artifact(root/'games'/game_id/'game.json')
        right = ex.read_bound(new)
        c.require(c.digest(header(left)) == c.digest(header(right)), 'Exact game identity, initial, terminal and winner')
        c.require(len(left['rows']) == len(right['rows']) == game['plies'] > 0, 'Exact ply count')
        for ply, (a, b) in enumerate(zip(left['rows'], right['rows'], strict=True)):
            boundary()
            c.require(c.resolve(a) == ORIGINAL/'games'/game_id/'moves'/f'{ply:04d}.json', 'Original exact move path')
            c.require(c.resolve(b) == root/'games'/game_id/'moves'/f'{ply:04d}.json',
                      'Rerun move belongs to the rerun folder')
            a, b = read_artifact(a, boundary), read_artifact(b, boundary)
            c.require(a['ply'] == b['ply'] == ply and a['game_id'] == b['game_id'] == game_id, 'Exact ordered ply')
            first.compare_rows(a, b)
        output.append(dict(game_id=game_id, original=game['game'], reproduction=new, plies=len(left['rows'])))
    total = sum(x['plies'] for x in output)
    c.require([x['game_id'] for x in output] == list(GAMES) and total == PLIES,
              'Exact complete 16-game c201 reproduction')
    return dict(status='passed_exact_reproduction', label='amended_exact_reproduction_of_completed_batch',
                games=output, plies=total, fields=list(FIELDS), historical_execution='failed')
