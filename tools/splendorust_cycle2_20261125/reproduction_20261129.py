"""One authorized rerun of failed partial batch c157; every committed original ply must match.

The first recovery (reproduction_20261128) reproduced c137 exactly and accepted c137-c156, then
stopped fail-closed during c157 after a disk write stall (sqlite busy wait exceeded). This route
reruns the whole of c157 into a separate amended folder, compares every committed ply of the failed
attempt field by field, then continues c158-c271. Nothing historical is relabelled: the original
driver, the first recovery and the partial c157 stay recorded as failed.
"""
from . import common as c, execution_v4 as ex
from . import reproduction_20261128 as first

ORIGINAL_DRIVER = first.OLD                     # scientific_driver02: accepted c000-c136
PRIOR = first.DRIVER                            # scientific_recovery_20261128_01: accepted c137-c156, failed in c157
DRIVER = c.PREP / 'collection/scientific_recovery_20261129_01'
PREP = c.PREP / 'collection/recovery_20261129_01'
DATA = first.DATA
ORIGINAL = DATA / 'cells/c157'
COPY = DATA / 'amended_recovery_20261129_01/c157'
FIELDS = first.FIELDS
PARTIAL = PREP / 'failed_partial_c157.json'
PARTIAL_SHA256 = '2845ce87b99b5eabcaca55e3178ea0ad43ee44e7ba945810b5f95847ca86ff5b'
PRIOR_REQUEST_SHA256 = '174e6ace1a5b5f44de21c3cc1e6f4975c8dff184c59d2554061956ada8a3a9cd'
GAMES = ('train_2512', 'train_2513', 'train_2514', 'train_2515')
COMMITTED_PLIES = 56


def contract():
    return dict(schema='cycle2_c157_rerun_v1',
        prior_request=c.artifact(PRIOR/'driver_request.json'),
        prior_failed_exit=c.artifact(PRIOR/'observed_driver_exit.json'),
        prior_observer=c.artifact(PRIOR/'observer_result.json'),
        prior_result=c.artifact(PRIOR/'driver_result.json'),
        c137_exact_reproduction=c.artifact(PRIOR/'c137_exact_reproduction.json'),
        failed_partial=c.artifact(PARTIAL),
        original_prefix=[c.artifact(ORIGINAL_DRIVER/'accepted_cells'/f'c{i:03d}.json') for i in range(137)],
        recovery_prefix=[c.artifact(PRIOR/'accepted_cells'/f'c{i:03d}.json') for i in range(137, 157)],
        comparison_fields=list(FIELDS), root=DRIVER.relative_to(c.ROOT).as_posix(),
        reproduction=COPY.relative_to(c.ROOT).as_posix(), scientific_attempts=1,
        mismatch='stop', remaining_cells=list(range(158, 272)))


def validate_partial(partial, record):
    c.require(record['failed_partial']['sha256'] == PARTIAL_SHA256, 'Unchanged recorded partial c157 diagnosis')
    c.require(partial['schema'] == 'cycle2_c157_failed_partial_v1' and partial['cell_id'] == 'c157' and
              [g['game_id'] for g in partial['games']] == list(GAMES) and
              partial['committed_plies'] == COMMITTED_PLIES ==
              sum(len(g['moves']) for g in partial['games']), 'Four started games, 56 committed plies')
    for game in partial['games']:
        c.require([m['ply'] for m in game['moves']] == list(range(len(game['moves']))), 'Contiguous committed prefix')
        for move in game['moves']:
            c.require(c.resolve(move['move']) == ORIGINAL/'games'/game['game_id']/'moves'/f"{move['ply']:04d}.json",
                      'Original exact move path')
    c.require(partial['failed_phase'] == c.artifact(PRIOR/'phases/c157_collect/observed_exit.json') and
              partial['coordinator'] == c.artifact(ORIGINAL/'coordinator.sqlite'), 'Partial bound to the failed phase')
    phase = ex.read_bound(partial['failed_phase'])
    c.require(phase['status'] == 'failed' and phase['actual_exit_code'] != 0, 'Failed original c157 phase')
    for identity in [*phase['custody']['identities'], phase['identity']]:
        c.require(not ex.exact_alive(identity), 'Failed c157 phase owner still present')


def validate_origin(record):
    """Return (first recovery request, original collection request)."""
    c.require(record == contract(), 'Rerun must bind the exact failed recovery, prefixes and fixed destinations')
    c.require(record['prior_request']['sha256'] == PRIOR_REQUEST_SHA256, 'Exact first recovery request')
    prior = ex.read_bound(record['prior_request'])
    failed = ex.read_bound(record['prior_failed_exit'])
    observer = ex.read_bound(record['prior_observer'])
    result = ex.read_bound(record['prior_result'])
    c.require(failed['request'] == record['prior_request'] and failed['status'] == 'failed' and
              failed['actual_exit_code'] != 0 and failed['cleanup_errors'] == [] and
              failed['result'] == record['prior_result'] and
              observer['observed_exit'] == record['prior_failed_exit'] and observer['status'] == 'failed' and
              observer['request'] == record['prior_request'] and observer['identity'] == failed['observer_identity'] and
              result['status'] == 'failed' and result['request'] == record['prior_request'] and
              result['payload'] is None and result['identity'] == failed['identity'],
              'Failed first recovery with its actual observer and result records')
    for identity in [*failed['custody']['identities'], failed['observer_identity']]:
        c.require(not ex.exact_alive(identity), 'Failed first-recovery owner still present')
    first_stage = ex.read_bound(prior['stage'])
    original = first.validate_origin(ex.read_bound(first_stage['recovery_contract']))
    c.require(prior['release'] == original['release'] and prior['plan'] == original['plan'] and
              first_stage['original_scientific_stage'] == original['stage'] and
              prior['recovery_contract'] == first_stage['recovery_contract'],
              'First recovery bound to the original science stage and release')
    exact = ex.read_bound(record['c137_exact_reproduction'])
    c.require(exact['status'] == 'passed_exact_reproduction' and exact['plies'] == 884 and
              len(exact['games']) == 16 and exact['historical_execution'] == 'failed', 'c137 exact reproduction passed')
    validate_partial(ex.read_bound(record['failed_partial']), record)
    return prior, original


def accepted_prefix(record, prior, original):
    first_record = ex.read_bound(ex.read_bound(prior['stage'])['recovery_contract'])
    c.require(record['original_prefix'] == first_record['prefix'], 'Same original accepted prefix')
    audits = first.accepted_prefix(first_record, original)
    executions = ex.read_bound(record['prior_result'])['executions']
    for offset, checkpoint in enumerate(record['recovery_prefix']):
        index = 137 + offset
        cell_id = f'c{index:03d}'
        expected = c.artifact(PRIOR/'phases'/(cell_id+'_audit')/'observed_exit.json')
        row = ex.read_bound(checkpoint)
        c.require(row == dict(cell_id=cell_id, audit=expected, completed_games=16*(index+1),
                              plan=prior['plan'], stage=prior['stage']), 'First-recovery ordered accepted cell')
        exit_record = ex.read_bound(row['audit'])
        worker = ex.read_bound(exit_record['result'])
        request = ex.read_bound(exit_record['request'])
        root = first.COPY if cell_id == 'c137' else DATA/'cells'/cell_id
        c.require(exit_record['status'] == 'passed' and exit_record['actual_exit_code'] == 0 and
                  request['stage'] == original['stage'] and request['mode'] == 'audit' and
                  request['release'] == original['release'] and worker['status'] == 'passed' and
                  worker['request'] == exit_record['request'] and request['inputs']['cell_root'] == str(root) and
                  row['audit'] in executions, 'Exact passed first-recovery audit')
        audits.append(row['audit'])
    c.require(len(audits) == 157, 'All accepted cells c000-c156 preserved')
    return audits


def compare_batch(root, boundary):
    from tools.splendorust_cycle2_collection_20261125_v3.common import read_artifact
    c.require(root == COPY, 'Only predeclared c157 rerun')
    item = c.artifact(PARTIAL)
    c.require(item['sha256'] == PARTIAL_SHA256, 'Unchanged recorded partial c157 diagnosis')
    partial = ex.read_bound(item)
    output = []
    for game in partial['games']:
        boundary()
        game_id = game['game_id']
        new = c.artifact(root/'games'/game_id/'game.json')
        right = ex.read_bound(new)
        c.require(right['spec']['game_id'] == game_id and len(right['rows']) >= len(game['moves']) > 0,
                  'Rerun game covers the committed original prefix')
        for move in game['moves']:
            boundary()
            ply = move['ply']
            c.require(c.resolve(move['move']) == ORIGINAL/'games'/game_id/'moves'/f'{ply:04d}.json', 'Original exact move path')
            c.require(c.resolve(right['rows'][ply]) == root/'games'/game_id/'moves'/f'{ply:04d}.json',
                      'Rerun move belongs to the rerun folder')
            a, b = read_artifact(move['move'], boundary), read_artifact(right['rows'][ply], boundary)
            c.require(a['ply'] == b['ply'] == ply and a['game_id'] == b['game_id'] == game_id, 'Exact ordered ply')
            first.compare_rows(a, b)
        output.append(dict(game_id=game_id, reproduction=new, compared_plies=len(game['moves']),
                           reproduced_plies=len(right['rows'])))
    total = sum(x['compared_plies'] for x in output)
    c.require([x['game_id'] for x in output] == list(GAMES) and total == COMMITTED_PLIES,
              'Every committed original c157 ply compared')
    return dict(status='passed_exact_committed_prefix', label='rerun_of_failed_partial_batch',
                games=output, compared_plies=total, fields=list(FIELDS), historical_execution='failed',
                uncompared_original_plies=partial['uncommitted'])
