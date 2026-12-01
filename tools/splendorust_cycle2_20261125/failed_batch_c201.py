"""Record the completed original c201 batch whose lane_0 cleanup failed (run once; no-overwrite publish).

Usage (workspace root): python -B -m tools.splendorust_cycle2_20261125.failed_batch_c201 <copy of c201 coordinator.sqlite>
The database is read from a byte-identical copy so the original folder is not touched.
"""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

from . import common as c, reproduction_c201 as r

CAUSE = ('All 16 games finished (complete_ready.json in all four lanes about 15:59:11 Paris, 29 Nov). lane_0 clean '
         'service close then failed at collection_20261125_v3/service.py:97 "Job process accounting includes an '
         'untracked member": over its life the lane_0 service Job counted more processes than its custody had retained '
         '(normally 3: service, native, conhost; the counts were not saved). The forced abort failed the same check. '
         'The phase-level custody retained one process that matches no lane role, very probably that member: pid '
         '14164, created 15:48:13.548 Paris during lane_0 service start-up (service 15:48:09.925, native '
         '15:48:17.465), exit code 0. Its program is not recorded. Every other cycle 2 collect phase (203) '
         'had exactly 18 phase Job members; c201 had 19. No Application or System error events 15:45-16:02.')


def build(copy_db):
    original = r.ORIGINAL
    db_item = c.artifact(original/'coordinator.sqlite')
    c.require(hashlib.sha256(Path(copy_db).read_bytes()).hexdigest() == db_item['sha256'],
              'Read-only copy equals the original database')
    db = sqlite3.connect(f'file:{Path(copy_db).as_posix()}?mode=ro&immutable=1', uri=True)
    try:
        rows = db.execute('select game_id, ply, status, body from decisions order by game_id, ply').fetchall()
    finally:
        db.close()
    moves, uncommitted = {}, []
    for game_id, ply, status, body in rows:
        path = original/'games'/game_id/'moves'/f'{ply:04d}.json'
        if status != 'COMMITTED':
            uncommitted.append(dict(game_id=game_id, ply=ply, status=status, saved_file=path.exists()))
            continue
        item = c.artifact(path)
        c.require(item['sha256'] in body, 'Committed decision binds its saved move')
        moves.setdefault(game_id, []).append(item)
    games = []
    for game_id in sorted(moves):
        game_item = c.artifact(original/'games'/game_id/'game.json')
        value = c.read(original/'games'/game_id/'game.json')
        c.require(value['rows'] == moves[game_id], 'Saved game rows equal its committed decisions in ply order')
        c.require(value['spec']['game_id'] == game_id and value.get('final') is not None, 'Completed saved game')
        games.append(dict(game_id=game_id, game=game_item, plies=len(moves[game_id])))
    total = sum(g['plies'] for g in games)
    c.require([g['game_id'] for g in games] == list(r.GAMES) and total == r.PLIES and not uncommitted,
              'Sixteen completed games, 854 committed plies, nothing uncommitted')
    epoch = original/'epoch_0000'
    phase = r.PRIOR/'phases/c201_collect'
    return dict(schema='cycle2_c201_failed_complete_v1', cell_id='c201', coordinator=db_item,
        failed_phase=c.artifact(phase/'observed_exit.json'), failed_phase_result=c.artifact(phase/'result.json'),
        epoch_failure=c.artifact(epoch/'failure.json'), lane_failure=c.artifact(epoch/'lane_0/failure.json'),
        complete_ready=[c.artifact(epoch/f'lane_{i}/complete_ready.json') for i in range(4)],
        games=games, committed_plies=total, uncommitted=uncommitted, cause=CAUSE,
        disposition='rerun_entire_batch_into_amended_folder; every original ply of all 16 games and each game header '
                    'must reproduce exactly; the failed original stays preserved and failed')


if __name__ == '__main__':
    from tools import future_training_rules_20261021 as guard
    guard.verify_runtime_sources()
    item = c.publish(r.FAILED, build(sys.argv[1]))
    print('FAILED_BATCH', item['path'], item['sha256'], item['bytes'])
