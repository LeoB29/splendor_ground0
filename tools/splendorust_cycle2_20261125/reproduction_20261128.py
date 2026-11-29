"""One authorized reproduction of c137; every scientific ply must match."""
from pathlib import Path
from . import common as c, execution_v4 as ex

OLD = c.PREP / 'collection/scientific_driver02'
DRIVER = c.PREP / 'collection/scientific_recovery_20261128_01'
PREP = c.PREP / 'collection/recovery_20261128_01'
DATA = c.ROOT / 'outputs/splendorust_cycle2_collection_20261125_01'
ORIGINAL = DATA / 'cells/c137'
COPY = DATA / 'amended_recovery_20261128_01/c137'
FIELDS = ('before','observer','action','after','result','trace','training_capture','teacher','spec','ply','actor')


def contract():
    return dict(schema='cycle2_c137_exact_reproduction_v1',
        original_request=c.artifact(OLD/'driver_request.json'),
        original_failed_exit=c.artifact(OLD/'observed_driver_exit.json'),
        original_observer=c.artifact(OLD/'observer_result.json'),
        disposition=c.artifact(PREP/'recovery_disposition.json'),
        prefix=[c.artifact(OLD/'accepted_cells'/f'c{i:03d}.json') for i in range(137)],
        comparison_fields=list(FIELDS), root=DRIVER.relative_to(c.ROOT).as_posix(),
        reproduction=COPY.relative_to(c.ROOT).as_posix(), scientific_attempts=1,
        mismatch='stop', remaining_cells=list(range(138,272)))


def validate_origin(record):
    c.require(record == contract(), 'Recovery must bind the exact failed attempt, prefix and fixed destinations')
    disposition=ex.read_bound(record['disposition'])
    c.require(record['disposition']['sha256']=='dac5453cc3ac7f8b0f9e31306d75cc74265c017446e01c8d961a8427031be7bd',
              'Original saved-data diagnosis')
    diag=ex.read_bound(disposition['diagnostic'])
    c.require(diag['verified_committed_moves']==884 and diag['verified_game_count']==16,'Complete original batch')
    prior=ex.read_bound(record['original_request'])
    failed=ex.read_bound(record['original_failed_exit'])
    observer=ex.read_bound(record['original_observer'])
    c.require(failed['request']==record['original_request'] and failed['status']=='failed'
              and failed['actual_exit_code']!=0 and failed['cleanup_errors']==[]
              and observer['observed_exit']==record['original_failed_exit']
              and observer['status']=='failed', 'Failed origin with its actual observer record')
    for identity in [*failed['custody']['identities'],failed['observer_identity']]:
        c.require(not ex.exact_alive(identity), 'Failed original owner still present')
    return prior


def accepted_prefix(record, prior):
    audits=[]
    for index,checkpoint in enumerate(record['prefix']):
        row=ex.read_bound(checkpoint)
        cell_id=f'c{index:03d}'
        expected=OLD/'phases'/(cell_id+'_audit')/'observed_exit.json'
        c.require(row['plan']==prior['plan'] and row['stage']==prior['stage'] and
                  row['cell_id']==cell_id and row['completed_games']==16*(index+1) and
                  row['audit']==c.artifact(expected),'Original ordered accepted cell')
        exit_record=ex.read_bound(row['audit'])
        worker=ex.read_bound(exit_record['result'])
        request=ex.read_bound(exit_record['request'])
        c.require(exit_record['status']=='passed' and exit_record['actual_exit_code']==0 and
                  request['stage']==prior['stage'] and request['mode']=='audit' and
                  request['release']==prior['release'] and worker['status']=='passed' and
                  worker['request']==exit_record['request'], 'Exact passed historical audit')
        audits.append(row['audit'])
    c.require(len(audits)==137,'All accepted cells preserved')
    return audits


def compare_rows(first, second):
    for name in FIELDS:
        c.require(c.digest(first[name])==c.digest(second[name]), 'Reproduction mismatch in '+name)


def compare_batch(root, boundary):
    from tools.splendorust_cycle2_collection_20261125_v3.common import read_artifact
    c.require(root==COPY, 'Only predeclared c137 reproduction')
    disposition=c.artifact(PREP/'recovery_disposition.json')
    c.require(disposition['sha256']=='dac5453cc3ac7f8b0f9e31306d75cc74265c017446e01c8d961a8427031be7bd',
              'Unchanged pre-reveal original batch diagnosis')
    original=ex.read_bound(ex.read_bound(disposition)['diagnostic'])
    output=[]
    for item in original['games']:
        boundary()
        left=ex.read_bound(item)
        game_id=left['spec']['game_id']
        c.require(c.resolve(item)==ORIGINAL/'games'/game_id/'game.json','Original exact game path')
        new=c.artifact(root/'games'/game_id/'game.json')
        right=ex.read_bound(new)
        header=lambda game:{key:value for key,value in game.items() if key!='rows'}
        c.require(c.digest(header(left))==c.digest(header(right)), 'Exact game identity, initial, terminal and winner')
        c.require(len(left['rows'])==len(right['rows'])>0,'Exact ply count')
        for index,(a,b) in enumerate(zip(left['rows'],right['rows'],strict=True)):
            boundary()
            a,b=read_artifact(a,boundary),read_artifact(b,boundary)
            c.require(a['ply']==b['ply']==index and a['game_id']==b['game_id']==game_id,'Exact ordered ply')
            compare_rows(a,b)
        output.append(dict(original=item,reproduction=new,plies=len(left['rows'])))
    total=sum(game['plies'] for game in output)
    c.require(len(output)==16 and total==884 and len({x['original']['path'] for x in output})==16,
              'Exact complete 16-game reconstruction')
    return dict(status='passed_exact_reproduction',label='amended_exact_reproduction_of_completed_batch',
                games=output,plies=total,fields=list(FIELDS),historical_execution='failed')
