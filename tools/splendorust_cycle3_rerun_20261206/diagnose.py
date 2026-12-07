"""Read-only diagnosis of a failed scientific (or rerun) driver: the failed cell, its phase, its errors and owners, and
the plies the failed attempt committed (design section 8.3 step 1; pattern of cycle 2's failed_batch_c201.py).

Committed plies come from a byte-identical COPY of the cell's coordinator.sqlite in a private temporary folder, never
from the original. The coordinator runs in WAL mode: when the original folder holds a non-empty coordinator.sqlite-wal
(a stop that killed its writers), that file is copied too and the copy is opened mode=ro, so the committed WAL frames
are read; mode=ro&immutable=1 would silently ignore them. Without a WAL the copy is opened mode=ro&immutable=1 as in
cycle 2. Both copies are re-hashed after reading. The original database files are only read as bytes (hashing,
copying); they are bound, with every other file of the failed cell folder, in the diagnosis.

Every committed decision must bind its saved move file exactly; every saved move file must be a decision of its game;
committed plies are contiguous from ply 0; at most one unresolved decision per game, at its frontier; a forfeit or any
other committed outcome refuses. A saved game record must equal its committed decisions.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from urllib.parse import quote

from tools.splendorust_cycle3_20261206 import common as c, execution
from . import rerun

DATABASE = 'coordinator.sqlite'
# A write the stop interrupted (collector common.save writes <name>.pending.<uuid hex> and then renames it).
PENDING_MOVE = re.compile(r'^\d{4}\.json\.pending\.[0-9a-f]{32}$')
PENDING_GAME = re.compile(r'^game\.json\.pending\.[0-9a-f]{32}$')


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_decisions(cell_root, files, copy_parent=None):
    """(database record, decision rows) from a byte-identical private copy; the original is never opened by SQLite."""
    main_item = files.get(rerun.rel(cell_root / DATABASE))
    wal_item = files.get(rerun.rel(cell_root / (DATABASE + '-wal')))
    c.require(main_item is not None, 'Cell coordinator database bound in the diagnosis')
    with_wal = wal_item is not None and wal_item['bytes'] > 0
    with tempfile.TemporaryDirectory(prefix='cycle3_rerun_db_', dir=copy_parent, ignore_cleanup_errors=True) as scratch:
        copy = Path(scratch) / DATABASE
        shutil.copyfile(cell_root / DATABASE, copy)
        copies = [(copy, main_item)]
        if with_wal:
            shutil.copyfile(cell_root / (DATABASE + '-wal'), Path(scratch) / (DATABASE + '-wal'))
            copies.append((Path(scratch) / (DATABASE + '-wal'), wal_item))
        for path, item in copies:
            c.require(_sha(path) == item['sha256'] and path.stat().st_size == item['bytes'],
                      'Byte-identical copy of the original database')
        flags = 'mode=ro' if with_wal else 'mode=ro&immutable=1'
        db = sqlite3.connect(f'file:{quote(copy.as_posix(), safe="/:")}?{flags}', uri=True)
        try:
            rows = db.execute('SELECT token, lane, game_id, ply, epoch, status, body FROM decisions '
                              'ORDER BY game_id, ply').fetchall()
        finally:
            db.close()
        for path, item in copies:
            c.require(_sha(path) == item['sha256'], 'The read-only copy was not changed by reading')
    record = dict(main=main_item, wal=wal_item, read=flags, copy='byte-identical private temporary copy, deleted '
                  'after reading', sqlite_version=sqlite3.sqlite_version, decisions=len(rows))
    return record, rows


def committed_plies(cell_root, cell, files, rows):
    """(games, uncommitted) per scheduled game, in schedule order."""
    specs = [x['game_id'] for x in cell['specifications']]
    by_game = {}
    for token, lane, game_id, ply, epoch, status, body in rows:
        c.require(game_id in specs and type(ply) is int and ply >= 0, 'Decision of a scheduled game of this cell')
        value = json.loads(body)
        c.require(value['status'] == status and value['game_id'] == game_id and value['ply'] == ply
                  and value['token_id'] == token, 'Decision row equals its body')
        by_game.setdefault(game_id, []).append((ply, status, value))
    base = rerun.rel(cell_root / 'games')
    present = {p for p in files if p.startswith(base + '/')}
    for path in present:
        parts = path[len(base) + 1:].split('/')
        c.require(parts[0] in specs and (len(parts) == 2 or (len(parts) == 3 and parts[1] == 'moves')),
                  'Only scheduled game folders, their moves and their game record: ' + path)
    games, uncommitted, accounted = [], [], set()
    for game_id in specs:
        decisions = sorted(by_game.get(game_id, []), key=lambda x: x[0])
        c.require([d[0] for d in decisions] == list(range(len(decisions))), 'Contiguous decisions from ply 0')
        count = 0
        while count < len(decisions) and decisions[count][1] == 'COMMITTED':
            count += 1
        rest = decisions[count:]
        c.require(len(rest) <= 1 and all(d[1] not in ('COMMITTED', 'COMMITTED_FORFEIT') for d in rest),
                  'Committed plies form a prefix; at most one unresolved decision at the frontier; no forfeit')
        moves = []
        for ply, status, value in decisions[:count]:
            path = f'{base}/{game_id}/moves/{ply:04d}.json'
            item = files.get(path)
            c.require(item is not None and value['transition']['receipt']['source'] == item,
                      'Committed decision binds its saved move exactly')
            moves.append(item)
            accounted.add(path)
        for ply, status, value in rest:
            path = f'{base}/{game_id}/moves/{ply:04d}.json'
            uncommitted.append(dict(game_id=game_id, ply=ply, status=status, saved_file=path in files))
            accounted.add(path)
        game_path = f'{base}/{game_id}/game.json'
        game_item = files.get(game_path)
        if game_item is not None:
            from tools.splendorust_cycle3_collection_20261206.common import read_artifact
            game = read_artifact(game_item)
            c.require(game['rows'] == moves and game['spec']['game_id'] == game_id and not rest
                      and game.get('final') is not None, 'Saved game record equals its committed decisions')
            accounted.add(game_path)
        games.append(dict(game_id=game_id, moves=moves, committed_plies=len(moves), game=game_item))
    for path in sorted(present - accounted):
        parts = path.split('/')
        c.require((parts[-2] == 'moves' and PENDING_MOVE.match(parts[-1]) is not None)
                  or (parts[-2] != 'moves' and PENDING_GAME.match(parts[-1]) is not None),
                  'Every saved move file is a decision of its game: ' + path)
    return games, uncommitted


def build(failed_root, *, copy_parent=None):
    """The diagnosis record for a failed driver root (absolute or PREP3-relative); writes nothing itself."""
    failed_root = Path(failed_root)
    failed_root = failed_root if failed_root.is_absolute() else c.PREP / failed_root
    number = rerun.next_number()
    rows = rerun.chain(failed_root)
    exit_record, result = rerun.check_failed_driver(failed_root)
    c.require(result['executions'], 'The failed driver ran at least one owned phase')
    last = result['executions'][-1]
    phase_folder = c.resolve(last).parent
    match = rerun.CELL_PHASE.match(phase_folder.name)
    c.require(match is not None and phase_folder.parent == failed_root / 'phases'
              and last == c.artifact(phase_folder / 'observed_exit.json'),
              'The failed driver stopped in one owned phase (collect, tail, replay or audit) of one schedule cell')
    cell_id = match.group(1)
    c.require(not (failed_root / 'accepted_cells' / (cell_id + '.json')).exists(), 'The failed cell has no accepted record')
    first, science, plan = rerun.context(rows)
    items, audits, rerun_cells, _ = rerun.check_chain(rows, first, plan, deep=True)
    cells = execution.read_bound(plan['schedule'])['cells']
    index = len(audits)
    c.require(index < rerun.CELLS and cells[index]['cell_id'] == cell_id,
              'The failed cell is the next schedule cell after the exact accepted prefix')
    cell = cells[index]
    c.require(index not in rerun_cells, 'A cell already rerun once may not be rerun again (stop for a human decision)')
    rerun.require_unique(cell_id, rerun.rel(failed_root), number)
    cell_root = c.ROOT / rerun.GAMES / 'cells' / cell_id
    phase_exit = execution.read_bound(last)
    phase_request = execution.read_bound(phase_exit['request'])
    c.require(phase_exit['status'] == 'failed' and phase_request['component'] == 'collection'
              and phase_request['mode'] == rerun.PHASE_MODES[match.group(2)] and phase_request['stage'] == first['stage']
              and phase_request['release'] == first['release'] and phase_request['inputs']['cell_root'] == str(cell_root),
              'Failed owned phase of the original scientific stage on the original cell folder')
    config = c.read(cell_root / 'config.json')
    c.require(config['cell_id'] == cell_id and config['specs'] == cell['specifications'] and config['engineering'] is False
              and config['plan'] == science['implementation_plan'], 'The failed cell is the scheduled production cell')
    chain_roots = [c.ROOT / row['root'] for row in rows[:-1]]
    errors, causes, identities = rerun.examine(failed_root, phase_folder, cell_root, chain_roots)
    rerun.require_absent(identities)
    cell_files = rerun.folder_files(cell_root)
    phase_files = rerun.folder_files(phase_folder)
    database, decisions = read_decisions(cell_root, {x['path']: x for x in cell_files}, copy_parent)
    games, uncommitted = committed_plies(cell_root, cell, {x['path']: x for x in cell_files}, decisions)
    c.require(rerun.folder_files(cell_root) == cell_files, 'The failed cell folder did not change during the diagnosis')
    worker = phase_folder / 'result.json'
    return dict(schema=rerun.FAILED_SCHEMA, rerun=number, failed_driver=rerun.rel(failed_root),
                chain_roots=[row['root'] for row in rows[:-1]], cell_id=cell_id, cell_index=index,
                cell_root=rerun.rel(cell_root),
                phase=dict(label=phase_folder.name, mode=phase_request['mode'], observed_exit=last,
                           request=phase_exit['request'], result=c.artifact(worker) if worker.exists() else None),
                driver={k: rows[-1][k] for k in ('request', 'observed_exit', 'observer_result', 'driver_result')},
                errors=errors, known_causes=causes, identities=identities, all_identities_absent=True,
                cell_files=cell_files, phase_files=phase_files, database=database, games=games,
                committed_plies=sum(x['committed_plies'] for x in games), uncommitted=uncommitted,
                all_games_finished=all(x['game'] is not None for x in games), prefix_cells=len(items),
                release=first['release'], time=c.now())
