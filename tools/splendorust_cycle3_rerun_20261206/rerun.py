"""Cycle-3 one-cell rerun: failed attempt, driver chain and prefix, contract, rerun stage and comparison.

Design: docs/engineering/splendorust_cycle3_collection_design_20261206.md, section 8 (implements 4.3).
Precedent: cycle 2's hand-written reruns (tools/splendorust_cycle2_20261125/reproduction_20261128.py for c137,
reproduction_20261129.py for c157, reproduction_c201.py and failed_batch_c201.py for c201), generalised: parameterised
by the failed driver root, numbered rerun_NN, chains allowed. Nothing historical is relabelled: every failed driver
and the failed cell's original folder stay preserved and failed; the rerun writes only new, separately named records.

Records (PREP3 = outputs/splendorust_cycle3_preparation_20261206_01, GAMES3 = outputs/splendorust_cycle3_collection_20261206_01):
  PREP3/collection/rerun_NN/failed_cell.json       diagnosis (diagnose.py), binds every file of the failed cell folder
  PREP3/collection/rerun_NN/rerun_contract.json    the incident contract (this module's contract())
  PREP3/collection/rerun_NN/source_bridge.json     bridge.verify() of this package at preparation
  PREP3/collection/rerun_NN/stage_contract.json    the rerun stage: the original scientific stage, no modes of its own
  PREP3/reviews/collection_rerun_NN_contract.json  the compact independent review of the incident
  PREP3/collection/rerun_NN/rerun_freeze.json      stage contract + review
  PREP3/collection/scientific_rerun_NN/            the rerun driver root (original release and stage clock)
  GAMES3/amended_rerun_NN/cKKK/                    the rerun of the whole failed cell
  <driver root>/cKKK_rerun_comparison.json         every committed ply of the failed attempt against the rerun

Accepted for a rerun (anything else refuses; section 8.4): the failed driver's result is the frozen pipeline's fail-closed
"Owned phase failed; preserve it and stop" after one owned phase (collect, tail, replay or audit) of the next schedule
cell cKKK; every earlier cell has an accepted-cell record whose audit passes owner.verified_phase, across the chain of
drivers (first scientific driver, clean resumes, earlier reruns); every recorded identity is absent; every recorded
error is a fixed propagation text at its own position or one of the declared fail-closed outcomes (KNOWN_OUTCOMES);
the failed cell folder and failed phase folder are byte-identical to the diagnosis; same boot as the cycle clock; the
cell was never rerun before; one rerun per cell and per failed driver.
"""
import json
from pathlib import Path
import re

from tools.splendorust_cycle3_20261206 import common as c, custody, execution, stage_preparation as sp

PACKAGE = 'tools/splendorust_cycle3_rerun_20261206'
GAMES = sp.GAMES3
CONTRACT_SCHEMA = 'cycle3_one_cell_rerun_contract_v1'
FAILED_SCHEMA = 'cycle3_one_cell_rerun_failed_cell_v1'
COMPARISON_SCHEMA = 'cycle3_one_cell_rerun_comparison_v1'
REVIEW_SCHEMA = 'cycle2_independent_stage_contract_review_v1'
CELLS = 272
GAMES_PER_CELL = 16

# Cycle 2's comparison (reproduction_20261128.FIELDS): the move-row fields; plus each finished game's header.
FIELDS = ('before', 'observer', 'action', 'after', 'result', 'trace', 'training_capture', 'teacher', 'spec', 'ply', 'actor')
HEADER = 'game record without rows'
LABEL = 'amended_exact_reproduction'
EXACT, PREFIX = 'passed_exact_reproduction', 'passed_exact_committed_prefix'

PHASE_MODES = {'collect': 'collect', 'tail': 'audit', 'replay': 'replay', 'audit': 'audit'}
CELL_PHASE = re.compile(r'^(c\d{3})_(collect|tail|replay|audit)$')
ACCEPTED_NAME = re.compile(r'^c\d{3}\.json$')
RERUN_FOLDER = re.compile(r'^rerun_(\d{2})$')
RERUN_STAGE_KEYS = ('original_scientific_stage', 'rerun_contract', 'rerun_source_bridge', 'rerun_source_closure')

# Fixed propagation texts (the final line of each recorded traceback), each accepted only at its own position.
OWNED_PHASE_FAILED = 'ValueError: CYCLE2: Owned phase failed; preserve it and stop'     # pipeline.inner
DRIVER_EXIT_ZERO = 'ValueError: CYCLE2: Observed driver exit zero'                      # launch.observer
WORKER_EXIT_ZERO = 'ValueError: CYCLE2: Actual worker exit zero'                        # execution.run_stage
LANE_FAILURE = 'ValueError: CYCLE2_COLLECTION: Lane failure is preserved; no retries'  # control.run_epoch

# The declared known fail-closed outcomes (design 4.1-4.3), matched by exact text.
UNTRACKED = 'RuntimeError: ' + custody.UNTRACKED
KNOWN_OUTCOMES = {
    'c201': UNTRACKED + '  (or the same text + custody.DETAILS_SEPARATOR + recorded member details)',
    'c137': 'ValueError: ' + custody.UNSTABLE,
    'c157': 'sqlite3.OperationalError: database is locked',
}


def rel(path):
    return Path(path).absolute().relative_to(c.ROOT).as_posix()


def folder(number):
    return c.PREP / 'collection' / f'rerun_{number:02d}'


def driver_root(number):
    return c.PREP / 'collection' / f'scientific_rerun_{number:02d}'


def destination(number, cell_id):
    return c.ROOT / GAMES / f'amended_rerun_{number:02d}' / cell_id


def review_path(number):
    return c.PREP / 'reviews' / f'collection_rerun_{number:02d}_contract.json'


def closeout_path(number):
    return c.PREP / 'reviews' / f'collection_rerun_{number:02d}_closeout.json'


def numbers():
    base = c.PREP / 'collection'
    found = [RERUN_FOLDER.match(p.name) for p in base.iterdir() if p.is_dir()] if base.is_dir() else []
    return sorted(int(m.group(1)) for m in found if m)


def next_number():
    used = numbers()
    number = (used[-1] if used else 0) + 1
    c.require(number <= 99, 'At most 99 reruns')
    return number


# ---------------------------------------------------------------- recorded errors and identities

def final_line(text):
    c.require(type(text) is str and text.strip(), 'Recorded error text')
    return text.rstrip('\r\n').splitlines()[-1]


def outcome_of(line):
    if line == UNTRACKED or (line.startswith(UNTRACKED + custody.DETAILS_SEPARATOR)
                             and len(line) > len(UNTRACKED + custody.DETAILS_SEPARATOR)):
        return 'c201'
    if line == KNOWN_OUTCOMES['c137']:
        return 'c137'
    if line == KNOWN_OUTCOMES['c157']:
        return 'c157'
    return None


def _identities(value, source, found):
    """Every {pid, created} record. A member row recorded alive without its creation time (custody.describe_members
    after an access error) is kept with created None: it must not exist at all (require_absent)."""
    if isinstance(value, dict):
        pid, created = value.get('pid'), value.get('created')
        if type(pid) is int and type(created) in (int, float):
            found.append(dict(pid=pid, created=created, source=source))
        elif type(pid) is int and 'created' in value and created is None and value.get('gone') is not True:
            found.append(dict(pid=pid, created=None, source=source))
        for child in value.values():
            _identities(child, source, found)
    elif isinstance(value, list):
        for child in value:
            _identities(child, source, found)


def _json_files(root, *, recursive, skip_top=()):
    root = Path(root)
    files = root.rglob('*.json') if recursive else root.glob('*.json')
    for path in sorted(files, key=lambda p: p.as_posix()):
        if path.is_file() and path.relative_to(root).parts[0] not in skip_top:
            yield path


def _parse(path):
    from tools.splendorust_collection4096_resume_20261118_v2.collection.storage import parse_bytes
    try:
        return parse_bytes(Path(path).read_bytes())
    except Exception as error:
        raise ValueError('CYCLE2: Readable record in the failed attempt: ' + rel(path)) from error


def examine(failed_root, phase_folder, cell_root, chain_roots):
    """(errors, known causes, identities) recorded by the failed attempt; refuses any error outside the declared list.

    Errors: the failed driver's observed exit (error: propagation only; cleanup errors: known outcomes only), its result
    (exactly the fail-closed stop), the failed phase's observed exit and worker result, and every failure.json in the
    failed phase folder and the failed cell folder. Identities: every {pid, created} in the JSON records of the failed
    driver root (top level) and of every chained driver root (top level), the failed phase folder and the failed cell
    folder (games/ excluded: moves carry no process records beyond the lanes' own), plus the members named in a c201
    explained message."""
    errors, identities = [], []

    def note(path, field, text, propagation):
        line = final_line(text)
        outcome = 'propagation' if propagation is not None and line == propagation else outcome_of(line)
        c.require(outcome is not None, f'Known fail-closed outcome only ({rel(path)} {field}): {line[:300]}')
        errors.append(dict(source=rel(path), field=field, final_line=line, outcome=outcome))
        if outcome == 'c201' and line != UNTRACKED:
            details = line[len(UNTRACKED + custody.DETAILS_SEPARATOR):]
            try:
                _identities(json.loads(details), rel(path) + ' ' + field, identities)
            except ValueError:
                pass
        return outcome

    def note_custody(path, proof):
        if proof is not None:
            for index, text in enumerate(proof.get('cleanup_errors', [])):
                note(path, f'custody.cleanup_errors[{index}]', text, None)

    exit_path, result_path = failed_root / 'observed_driver_exit.json', failed_root / 'driver_result.json'
    exit_record, result = c.read(exit_path), c.read(result_path)
    note(exit_path, 'error', exit_record['error'], DRIVER_EXIT_ZERO)
    for index, text in enumerate(exit_record['cleanup_errors']):
        note(exit_path, f'cleanup_errors[{index}]', text, None)
    note_custody(exit_path, exit_record['custody'])
    c.require(note(result_path, 'error', result['error'], OWNED_PHASE_FAILED) == 'propagation',
              "Driver stopped fail-closed: 'Owned phase failed; preserve it and stop'")
    phase_exit_path = phase_folder / 'observed_exit.json'
    phase_exit = c.read(phase_exit_path)
    note(phase_exit_path, 'error', phase_exit['error'], WORKER_EXIT_ZERO)
    for index, text in enumerate(phase_exit['cleanup_errors']):
        note(phase_exit_path, f'cleanup_errors[{index}]', text, None)
    note_custody(phase_exit_path, phase_exit['custody'])
    worker_path = phase_folder / 'result.json'
    if worker_path.exists():
        worker = c.read(worker_path)
        if worker['status'] == 'failed':
            note(worker_path, 'error', worker['error'], LANE_FAILURE)
        else:
            c.require(worker['status'] == 'passed' and worker['error'] is None, 'Worker result failed or passed')
    for base in (phase_folder, cell_root):
        for path in _json_files(base, recursive=True, skip_top=('games',)):
            if path.name == 'failure.json':
                value = _parse(path)
                c.require(isinstance(value, dict) and 'error' in value, 'Failure record with its error: ' + rel(path))
                note(path, 'error', value['error'], LANE_FAILURE)
    causes = sorted({x['outcome'] for x in errors} - {'propagation'})
    c.require(causes, 'The failed attempt records one of the declared known fail-closed outcomes')

    for root in [*chain_roots, failed_root]:
        for path in _json_files(root, recursive=False):
            _identities(_parse(path), rel(path), identities)
    for base in (phase_folder, cell_root):
        for path in _json_files(base, recursive=True, skip_top=('games',)):
            _identities(_parse(path), rel(path), identities)
    unique = {}
    for row in identities:
        unique.setdefault((row['pid'], row['created']), row)
    order = sorted(unique, key=lambda key: (key[0], key[1] is None, key[1] or 0))
    return errors, causes, [unique[key] for key in order]


def require_absent(identities):
    import psutil
    for row in identities:
        if row['created'] is None:
            c.require(not psutil.pid_exists(row['pid']),
                      f"A member recorded without creation time no longer exists (pid {row['pid']} from {row['source']})")
        else:
            c.require(not execution.exact_alive(dict(pid=row['pid'], created=row['created'])),
                      f"Every recorded owner absent (pid {row['pid']} from {row['source']})")


def folder_files(root):
    """A descriptor of every file under root (sorted); links, junctions and other reparse points refuse."""
    root = Path(root)
    c.require(root.is_dir(), 'Existing preserved folder: ' + rel(root))
    files = []
    for path in root.rglob('*'):
        c.require(not path.is_symlink(), 'No link in a preserved folder')
        if path.is_file():
            files.append(c.artifact(path))
        else:
            c.require(path.is_dir(), 'Regular files and folders only')
    return sorted(files, key=lambda x: x['path'])


# ---------------------------------------------------------------- the failed driver and its chain

def check_failed_driver(root):
    exit_record = c.read(root / 'observed_driver_exit.json')
    observer = c.read(root / 'observer_result.json')
    result = c.read(root / 'driver_result.json')
    request = c.artifact(root / 'driver_request.json')
    c.require(exit_record['status'] == 'failed' and exit_record['request'] == request
              and exit_record['result'] == c.artifact(root / 'driver_result.json')
              and observer['status'] == 'failed' and observer['observed_exit'] == c.artifact(root / 'observed_driver_exit.json')
              and observer['request'] == request and observer['identity'] == exit_record['observer_identity']
              and result['status'] == 'failed' and result['request'] == request and result['payload'] is None
              and result['identity'] == exit_record['identity'],
              'Failed driver with its actual observer and result records')
    return exit_record, result


def chain(failed_root):
    """The drivers from the first scientific driver to failed_root: each later one either resumes its cleanly paused
    predecessor or reruns one cell after its failed predecessor. Records are bound as descriptors, earliest first."""
    rows, seen, root = [], set(), Path(failed_root)
    while True:
        c.require(root not in seen and root.is_relative_to(c.PREP / 'collection'), 'Acyclic chain of collection drivers')
        seen.add(root)
        request_item = c.artifact(root / 'driver_request.json')
        request = execution.read_bound(request_item)
        stage = execution.read_bound(request['stage'])
        kind = 'resume' if request.get('resume_from') is not None else 'rerun' if 'rerun_contract' in stage else 'scientific'
        accepted = root / 'accepted_cells'
        names = sorted(p.name for p in accepted.iterdir()) if accepted.is_dir() else []
        c.require(all(ACCEPTED_NAME.match(n) for n in names), 'Accepted-cell records only')
        rows.append(dict(root=rel(root), kind=kind, rerun_contract=stage.get('rerun_contract'), request=request_item,
                         observed_exit=c.artifact(root / 'observed_driver_exit.json'),
                         observer_result=c.artifact(root / 'observer_result.json'),
                         driver_result=c.artifact(root / 'driver_result.json'),
                         accepted_cells=[c.artifact(accepted / n) for n in names]))
        if kind == 'resume':
            root = c.ROOT / execution.read_bound(execution.read_bound(request['resume_from'])['request'])['root']
        elif kind == 'rerun':
            root = c.ROOT / execution.read_bound(stage['rerun_contract'])['failed_driver']
        else:
            return rows[::-1]


def context(rows):
    """(first scientific request, its frozen stage, effective plan); refuses another boot (frozen launch.request)."""
    from tools.splendorust_cycle3_20261206 import launch as frozen
    first = frozen.request(rows[0]['request'])
    science = execution.validate_stage(first['stage'], first['plan'])
    c.require(rows[0]['kind'] == 'scientific' and first['operation'] == 'collection' and first['resume_from'] is None
              and science['purpose'] == 'scientific' and first['plan'] == c.artifact(c.PLAN),
              'The chain starts at the first frozen scientific driver of this plan')
    return first, science, execution.effective_plan(science, c.read(c.PLAN))


def verify_audit(item, cell_id, plan, first, root):
    from tools.splendorust_cycle3_collection_20261206.owner import verified_phase
    accepted, _ = verified_phase(item, 'audit', plan)
    c.require(accepted['status'] == 'accepted_cycle2_cell' and accepted['cell_id'] == cell_id
              and accepted['engineering'] is False, 'Independently accepted production cell')
    request = execution.read_bound(execution.read_bound(item)['request'])
    c.require(request['stage'] == first['stage'] and request['release'] == first['release'] and request['mode'] == 'audit'
              and request['inputs']['cell_root'] == str(root),
              'Accepted audit ran under the original scientific stage on its exact cell folder')


def check_chain(rows, first, plan, *, deep):
    """Returns (accepted-record descriptors, their audit executions, {cell index: amended folder}, earlier contracts)."""
    from . import launch as copied
    from tools.splendorust_cycle3_20261206 import launch as frozen
    cells = execution.read_bound(plan['schedule'])['cells']
    c.require(len(cells) == CELLS, 'Fixed 272-cell schedule')
    items, audits, rerun_cells, earlier = [], [], {}, []
    for index, row in enumerate(rows):
        request = execution.read_bound(row['request'])
        stage = execution.read_bound(request['stage'])
        c.require(request['root'] == row['root'] and c.resolve(row['request']).parent == c.ROOT / row['root']
                  and request['release'] == first['release'] and request['plan'] == first['plan']
                  and request['operation'] == 'collection' and stage.get('rerun_contract') == row['rerun_contract'],
                  'Every chained driver keeps the original release, plan and operation')
        if index == 0:
            c.require(row['kind'] == 'scientific' and row['request'] == rows[0]['request'], 'First scientific driver')
        elif row['kind'] == 'resume':
            previous = execution.read_bound(rows[index - 1]['request'])
            c.require(request['resume_from'] == rows[index - 1]['observed_exit'] and request['stage'] == previous['stage'],
                      'A resumed driver continues its cleanly paused predecessor')
            validate = copied.validate_driver_exit if row['rerun_contract'] else frozen.validate_driver_exit
            _, paused = validate(request['resume_from'], paused=True)
            c.require(paused['payload']['completed_cell_audits'] == audits
                      and paused['payload']['next_cell'] == cells[len(audits)]['cell_id'],
                      'Paused exactly after the accepted prefix')
        else:
            c.require(row['kind'] == 'rerun', 'Known driver kind')
            record = execution.read_bound(row['rerun_contract'])
            c.require(record['failed_driver'] == rows[index - 1]['root'] and record['prefix'] == items
                      and record['cell_index'] == len(audits) and record['cell_id'] == cells[len(audits)]['cell_id']
                      and execution.read_bound(rows[index - 1]['driver_result'])['status'] == 'failed',
                      'A rerun continues its failed predecessor at the failed cell')
            validate_record(record, deep=False)
            rerun_cells[record['cell_index']] = c.ROOT / record['destination']
            earlier.append(record)
        result = execution.read_bound(row['driver_result'])
        c.require(result['request'] == row['request'], 'Driver result of this request')
        for item in row['accepted_cells']:
            position = len(audits)
            c.require(position < CELLS, 'Accepted prefix inside the schedule')
            cell_id = cells[position]['cell_id']
            c.require(Path(item['path']).name == cell_id + '.json', 'Contiguous accepted prefix in schedule order')
            value = execution.read_bound(item)
            expected = c.artifact(c.ROOT / row['root'] / 'phases' / (cell_id + '_audit') / 'observed_exit.json')
            c.require(value == dict(cell_id=cell_id, audit=expected, completed_games=GAMES_PER_CELL * (position + 1),
                                    plan=request['plan'], stage=request['stage']), 'Exact ordered accepted-cell record')
            c.require(value['audit'] in result['executions'], 'Accepted audit belongs to its driver')
            if deep:
                verify_audit(value['audit'], cell_id, plan, first,
                             rerun_cells.get(position, c.ROOT / GAMES / 'cells' / cell_id))
            items.append(item)
            audits.append(value['audit'])
    return items, audits, rerun_cells, earlier


def require_unique(cell_id, failed_driver, number):
    for other in numbers():
        path = folder(other) / 'failed_cell.json'
        if other != number and path.exists():
            value = c.read(path)
            c.require(value['cell_id'] != cell_id and value['failed_driver'] != failed_driver,
                      'One rerun per cell and per failed driver')


def check_failed_cell(item):
    """Re-checks a diagnosis against the present state, without reopening the database: the failed cell folder and
    failed phase folder are byte-identical, the recorded errors and identities are unchanged, every owner is absent
    and the cycle clock's boot is the current one."""
    failed = execution.read_bound(item)
    c.require(failed['schema'] == FAILED_SCHEMA and c.resolve(item) == folder(failed['rerun']) / 'failed_cell.json',
              'Diagnosis of this rerun')
    execution.check_release(failed['release'], c.read(c.PLAN))
    failed_root = c.ROOT / failed['failed_driver']
    phase_folder = c.resolve(failed['phase']['observed_exit']).parent
    cell_root = c.ROOT / failed['cell_root']
    c.require(folder_files(cell_root) == failed['cell_files'], 'The failed cell folder is preserved byte for byte')
    c.require(folder_files(phase_folder) == failed['phase_files'], 'The failed phase folder is preserved byte for byte')
    for key in ('request', 'observed_exit', 'observer_result', 'driver_result'):
        c.verify(failed['driver'][key])
    check_failed_driver(failed_root)
    chain_roots = [c.ROOT / x for x in failed['chain_roots']]
    errors, causes, identities = examine(failed_root, phase_folder, cell_root, chain_roots)
    c.require(errors == failed['errors'] and causes == failed['known_causes'] and identities == failed['identities'],
              'Recorded errors and identities unchanged since the diagnosis')
    require_absent(identities)
    return failed


# ---------------------------------------------------------------- the incident contract

def earlier_reruns(rows):
    out = []
    for row in rows:
        if row['kind'] != 'rerun':
            continue
        record = execution.read_bound(row['rerun_contract'])
        name = record['cell_id'] + '_rerun_comparison.json'
        found = [c.artifact(c.ROOT / x['root'] / name) for x in rows
                 if x['rerun_contract'] == row['rerun_contract'] and (c.ROOT / x['root'] / name).exists()]
        c.require(len(found) == 1, 'Each earlier rerun compared exactly once')
        out.append(dict(rerun=record['rerun'], rerun_contract=row['rerun_contract'],
                        rerun_freeze=execution.read_bound(row['request'])['stage'], cell_id=record['cell_id'],
                        failed_cell=record['failed_cell'], comparison=found[0]))
    return out


def contract(failed_cell_item):
    """The incident contract, recomputed from the diagnosis and the immutable driver records (cycle 2's contract())."""
    failed = execution.read_bound(failed_cell_item)
    rows = chain(c.ROOT / failed['failed_driver'])
    first = execution.read_bound(rows[0]['request'])
    plan = execution.effective_plan(execution.read_bound(first['stage']), c.read(c.PLAN))
    cells = execution.read_bound(plan['schedule'])['cells']
    number, index = failed['rerun'], failed['cell_index']
    return dict(schema=CONTRACT_SCHEMA, rerun=number, plan=first['plan'], original_scientific_stage=first['stage'],
                first_request=rows[0]['request'], first_phase_clock=first['stage_clock'],
                first_release=c.artifact(c.ROOT / rows[0]['root'] / 'original_release.json'),
                drivers=rows, failed_driver=rows[-1]['root'], failed_cell=failed_cell_item,
                cell_id=failed['cell_id'], cell_index=index,
                prefix=[item for row in rows for item in row['accepted_cells']],
                destination=rel(destination(number, failed['cell_id'])), root=rel(driver_root(number)),
                remaining_cells=[x['cell_id'] for x in cells[index + 1:]], earlier_reruns=earlier_reruns(rows),
                comparison_fields=list(FIELDS), comparison_header=HEADER, known_causes=failed['known_causes'],
                scientific_attempts=1, mismatch='stop')


def validate_record(record, *, deep):
    """Full incident validation. deep: every prefix audit through owner.verified_phase (the current incident);
    earlier reruns in a chain are re-checked without it (their cells are in the current deep prefix)."""
    failed = check_failed_cell(record['failed_cell'])
    c.require(record == contract(record['failed_cell']),
              'Rerun contract binds the exact failed attempt, chain, prefix and fixed destinations')
    first, science, plan = context(record['drivers'])
    items, audits, rerun_cells, _ = check_chain(record['drivers'], first, plan, deep=deep)
    c.require(items == record['prefix'] and len(audits) == record['cell_index'] == failed['cell_index']
              and record['cell_id'] == failed['cell_id'] and record['cell_index'] not in rerun_cells,
              'The failed cell follows the accepted prefix and was never rerun')
    c.verify(record['first_release'])
    c.require(execution.read_bound(record['first_release']) == first['release'], 'Original collection release')
    for row in record['earlier_reruns']:
        check_comparison(row['comparison'], number=row['rerun'], cell_id=row['cell_id'], failed_cell=row['failed_cell'])
    require_unique(record['cell_id'], record['failed_driver'], record['rerun'])
    return dict(record=record, first=first, science=science, plan=plan, audits=audits, failed=failed)


def require_fresh(record):
    root, amended = c.ROOT / record['root'], c.ROOT / record['destination']
    c.require(not root.exists() and not amended.exists(), 'Fresh rerun driver root and amended destination')
    sp.check_stage_outputs(root)
    sp.check_publishable([('both', amended / 'games' / 'g' / 'game.json')])


# ---------------------------------------------------------------- the rerun stage

def source_closure():
    """Every module this package executes: the stage_preparation closure seeded by its top-level modules."""
    seeds = sorted((c.ROOT / PACKAGE).glob('*.py'))
    files, unresolved = sp.source_closure(seeds)
    return [c.artifact(p) for p in files], dict(seeds=[rel(p) for p in seeds], unresolved_module_strings=unresolved)


def stage_contract(record_item, bridge_item):
    """The original scientific stage (minus its review) with no execution modes of its own, binding the incident and
    this package's closure. Phases keep running under the original scientific stage (pipeline.Driver.run)."""
    record = execution.read_bound(record_item)
    original = execution.read_bound(record['original_scientific_stage'])
    closure, info = source_closure()
    value = {k: v for k, v in original.items() if k != 'independent_review'}
    value.update(sources=sp.unique(original['sources'] + closure), allowed_modes=[], cacheable_modes=[],
                 original_scientific_stage=record['original_scientific_stage'], rerun_contract=record_item,
                 rerun_source_bridge=bridge_item, rerun_source_closure=info)
    sp.require_candidate_sources(value)
    return value


def check_stage(stage, *, recompute):
    from . import bridge
    c.require(all(k in stage for k in RERUN_STAGE_KEYS) and stage['purpose'] == 'scientific'
              and stage['driver_operations'] == ['collection'] and stage['allowed_modes'] == []
              and stage['cacheable_modes'] == [], 'Frozen one-cell rerun stage')
    original = execution.read_bound(stage['original_scientific_stage'])
    kept = ('independent_review', 'sources', 'allowed_modes', 'cacheable_modes') + RERUN_STAGE_KEYS
    c.require({k: v for k, v in stage.items() if k not in kept} == {k: v for k, v in original.items() if k not in kept}
              and all(x in stage['sources'] for x in original['sources']),
              'Rerun stage keeps the original scientific stage')
    c.require(bridge.verify() == execution.read_bound(stage['rerun_source_bridge']), 'Rerun package bridge unchanged')
    if recompute:
        contract_value = {k: v for k, v in stage.items() if k != 'independent_review'}
        c.require(contract_value == stage_contract(stage['rerun_contract'], stage['rerun_source_bridge']),
                  'Exact rerun stage contract')


def check_request(value, stage, clock):
    """Structural check inside the copied launch.request (called by the observer, driver, pause and status); the full
    incident validation runs at diagnose, prepare, freeze, driver request and in the driver's own admission."""
    c.require(all(k in stage for k in RERUN_STAGE_KEYS) and stage['purpose'] == 'scientific'
              and stage['driver_operations'] == ['collection'] and stage['allowed_modes'] == []
              and stage['cacheable_modes'] == [] and value.get('rerun_contract') == stage['rerun_contract'],
              'Frozen one-cell rerun stage')
    record = execution.read_bound(stage['rerun_contract'])
    first = execution.read_bound(record['first_request'])
    first_clock = execution.read_bound(record['first_phase_clock'])
    c.require(record['schema'] == CONTRACT_SCHEMA and stage['original_scientific_stage'] == record['original_scientific_stage']
              == first['stage'] and first['stage_clock'] == record['first_phase_clock'], 'Rerun contract of this stage')
    c.require(value['schema'] == first['schema'] and value['operation'] == 'collection' and value['release'] == first['release']
              and value['plan'] == first['plan'] and value['seconds'] == first['seconds']
              and value['controller_cpus'] == first['controller_cpus'] and set(value) == set(first) | {'rerun_contract'},
              'Rerun driver keeps the original scientific request')
    c.require(value['root'] == record['root'] if value['resume_from'] is None else value['root'] != record['root'],
              'Exact rerun driver root')
    c.require(clock.get('inherited_clock') == record['first_phase_clock']
              and all(clock[k] == first_clock[k] for k in ('plan', 'operation', 'seconds', 'unix_start',
                                                           'monotonic_start', 'boot_identity')),
              'Rerun keeps the original scientific stage clock (no new allowance)')
    return record


def admissible(stage_item):
    """Before a rerun driver request: the frozen rerun stage and the incident validation. The prefix audits'
    owner.verified_phase re-validation (deep: about 1-2 s per audit, it re-hashes the stage's sources and runtime
    inputs) runs in diagnose and again in the rerun driver's own admission; between them every record stays bound by
    its sha256 and is re-checked here."""
    stage = execution.validate_stage(stage_item, c.artifact(c.PLAN))
    check_stage(stage, recompute=False)
    checked = validate_record(execution.read_bound(stage['rerun_contract']), deep=False)
    return stage, checked['record'], checked['first']


def admit(request):
    """The rerun driver's own admission (copied pipeline.Driver): (contract, prefix audit executions), deep."""
    stage = execution.read_bound(request['stage'])
    check_stage(stage, recompute=False)
    checked = validate_record(execution.read_bound(stage['rerun_contract']), deep=True)
    record = checked['record']
    if request['resume_from'] is None:
        c.require(not (c.ROOT / record['destination']).exists(), 'Fresh amended destination for the one rerun')
    return record, checked['audits']


# ---------------------------------------------------------------- comparison

def compare_rows(first, second):
    for name in FIELDS:
        c.require(c.digest(first[name]) == c.digest(second[name]), 'Reproduction mismatch in ' + name)


def compare(record, root, boundary):
    """Every ply the failed attempt committed against the rerun, field by field; each finished game's header too.
    Plies the failed attempt did not commit are not compared. Any mismatch raises (the driver stops)."""
    from tools.splendorust_cycle3_collection_20261206.common import read_artifact
    root = Path(root)
    c.require(root == c.ROOT / record['destination'], 'Only the declared amended destination')
    failed = execution.read_bound(record['failed_cell'])
    original = c.ROOT / failed['cell_root']
    header = lambda game: {k: v for k, v in game.items() if k != 'rows'}
    games = []
    for game in failed['games']:
        boundary()
        game_id = game['game_id']
        new = c.artifact(root / 'games' / game_id / 'game.json')
        right = read_artifact(new, boundary)
        c.require(right['spec']['game_id'] == game_id and len(right['rows']) >= len(game['moves']),
                  'Rerun game covers the committed original prefix')
        for ply, move in enumerate(game['moves']):
            boundary()
            c.require(c.resolve(move) == original / 'games' / game_id / 'moves' / f'{ply:04d}.json', 'Original exact move path')
            c.require(c.resolve(right['rows'][ply]) == root / 'games' / game_id / 'moves' / f'{ply:04d}.json',
                      'Rerun move belongs to the amended folder')
            a, b = read_artifact(move, boundary), read_artifact(right['rows'][ply], boundary)
            c.require(a['ply'] == b['ply'] == ply and a['game_id'] == b['game_id'] == game_id, 'Exact ordered ply')
            compare_rows(a, b)
        finished = game['game'] is not None
        if finished:
            left = read_artifact(game['game'], boundary)
            c.require(c.digest(header(left)) == c.digest(header(right)), 'Exact game identity, initial, terminal and winner')
            c.require(len(left['rows']) == len(right['rows']) == len(game['moves']), 'Exact ply count of a finished game')
        games.append(dict(game_id=game_id, original=game['game'], reproduction=new, compared_plies=len(game['moves']),
                          reproduced_plies=len(right['rows']), finished_in_failed_attempt=finished))
    total = sum(x['compared_plies'] for x in games)
    c.require(total == failed['committed_plies'] and len(games) == GAMES_PER_CELL, 'Every committed original ply compared')
    every = all(x['finished_in_failed_attempt'] for x in games)
    return dict(schema=COMPARISON_SCHEMA, status=EXACT if every else PREFIX, label=LABEL, historical_execution='failed',
                rerun=record['rerun'], cell_id=record['cell_id'], failed_cell=record['failed_cell'], games=games,
                compared_plies=total, finished_games=sum(x['finished_in_failed_attempt'] for x in games),
                fields=list(FIELDS), header=HEADER, uncompared_original_plies=failed['uncommitted'])


def check_comparison(item, *, number, cell_id, failed_cell):
    value = execution.read_bound(item)
    failed = execution.read_bound(failed_cell)
    every = all(x['game'] is not None for x in failed['games'])
    c.require(value['schema'] == COMPARISON_SCHEMA and value['status'] == (EXACT if every else PREFIX)
              and value['label'] == LABEL and value['historical_execution'] == 'failed' and value['rerun'] == number
              and value['cell_id'] == cell_id and value['failed_cell'] == failed_cell
              and value['compared_plies'] == failed['committed_plies'] and value['fields'] == list(FIELDS)
              and Path(item['path']).name == cell_id + '_rerun_comparison.json', 'Passed exact rerun comparison')
    return value


def inherited_comparison(request):
    """A resumed rerun driver inherits the comparison its paused predecessor already published (or None)."""
    record = execution.read_bound(execution.read_bound(request['stage'])['rerun_contract'])
    name, found, value = record['cell_id'] + '_rerun_comparison.json', None, request
    while value.get('resume_from') is not None:
        value = execution.read_bound(execution.read_bound(value['resume_from'])['request'])
        path = c.ROOT / value['root'] / name
        if path.exists():
            c.require(found is None, 'One rerun comparison')
            found = c.artifact(path)
    return found


def require_comparisons(record, own):
    """Before the collection acceptance: every rerun in the chain, this one included, compared exactly."""
    c.require(own is not None, 'Exact rerun comparison before the collection acceptance')
    items = []
    for row in record['earlier_reruns']:
        check_comparison(row['comparison'], number=row['rerun'], cell_id=row['cell_id'], failed_cell=row['failed_cell'])
        items.append(row['comparison'])
    check_comparison(own, number=record['rerun'], cell_id=record['cell_id'], failed_cell=record['failed_cell'])
    return items + [own]
