"""Read-only qualification of A0 on saved R2 evidence (brief section 6 and option A0).

For each R2 cell (main_00-main_04, operational) a worker re-derives the frozen check
results with the A0 read helpers bound, and compares them with the saved, accepted R2
results, which the frozen validators authenticate first:
- closing: frozen shared_records.verify on every compacted service lifetime (byte-exact
  reconstruction of the original wire and forensic gzip streams);
- games: frozen lane.game_record for every game; must equal the saved game.json;
- audit: frozen audit.audit_epoch for every epoch, from the saved closed-authority
  snapshot; must equal the saved audit component result (declared difference below);
- block: frozen owner.audit_block with the frozen admission gates; must equal the saved
  block component result exactly.

Declared in advance (DECLARED below): the only allowed difference, the liveness guards
that are skipped because they need coordinator.sqlite or a live parent, and the spool
redirect. Fault cases and a killed worker check fail-closed behaviour end to end.

Every worker: verify_runtime_sources() at startup, the read-only guard (no writes outside
the run's new output root, no coordinator.sqlite, no sqlite), placement on one performance
core. Nothing is played, no model runs, no frozen file or evidence is changed.

Usage (repository root, machine otherwise quiet):
    python -B -m tools.splendorust_checks_v2_20261205.qualify launch --out outputs/<new root> --stage ops
    python -B -m tools.splendorust_checks_v2_20261205.qualify launch --out outputs/<new root> --stage main --parallel 3
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

sys.dont_write_bytecode = True

from . import guard, placement, reads  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / 'outputs/splendorust_cycle2_preparation_20261125_01/live_recovery_20261201'
CELLS = PREP / 'live_r02/cells'
PHASES = PREP / 'scientific_driver02/work/phases'
MAIN = [f'main_{i:02d}' for i in range(5)]
CELL_NAMES = MAIN + ['operational']
STEPS = ('closing', 'games', 'audit', 'block')
PACKAGE = 'tools.splendorust_checks_v2_20261205.qualify'
SCHEMA = 'splendorust_checks_v2_a0_qualification_20261205_v1'

DECLARED = dict(
    allowed_differences=dict(
        closing='none: frozen shared_records.verify must pass (byte-exact reconstruction of both original gzip streams and raw wire)',
        games='none: frozen lane.game_record must equal the saved game.json artifact',
        audit=('archive only: the re-derived archive may contain extra entries solely for files created after the '
               'original audit ended (for example that epoch\'s capsule.json, or game records finished in a later '
               'epoch); every original archive entry must be reproduced exactly and in the same order, and every '
               'other field must be identical'),
        block='none: identical'),
    skipped_liveness_guards=[
        'lane.load coordinator handle and audit.reuse_guard: both open coordinator.sqlite (not permitted); '
        'reuse_guard is a dynamic process/checkpoint guard, not proof content',
        'component_result.json publication: results are compared in memory with the saved results instead',
        'phase Boundary parent and deadline checks: replaced by a harness boundary (own time limit, launcher alive)'],
    redirected=['service-audit derived spools go to <run>/spools instead of PREP/spools (same frozen code and cleanup)'],
    earlier_epochs=('Only the last epoch of a multi-epoch cell (the operational cell) is re-derived. The frozen '
                    'audit.verify_cell_partition admits only folders and handoffs up to the audited epoch, so on '
                    "today's grown tree an earlier epoch's audit is correctly refused (seen identically with frozen "
                    'and A0 reads in run ops01: "Unclassified cell-root evidence: epoch_0001"). The earlier saved audit '
                    'is still authenticated: owner.previous_audit verifies it inside the last epoch\'s audit.'),
    driver=('driver stage: frozen closure.cell re-implemented line for line, except that the saved epoch '
            'coordinator_snapshot.json artifact replaces audit.closed_snapshot (which opens coordinator.sqlite); '
            'the A0 and frozen inventories must be identical'),
    authenticated_inputs=('every saved phase result is loaded through the frozen owner.verified_phase / '
                          'execution.validate_exit / validate_request / validate_stage chain (same boot as R2)'))


class QualificationError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise QualificationError(message)


# ---------------------------------------------------------------- worker side
class HarnessBoundary:
    """Own time limit plus launcher liveness, checked like the frozen Boundary is called."""
    def __init__(self, seconds, parent, psutil):
        self.deadline = time.monotonic() + seconds
        self.parent, self.psutil, self.calls = parent, psutil, 0

    def __call__(self):
        self.calls += 1
        if time.monotonic() >= self.deadline:
            raise QualificationError('harness time limit reached')
        if self.parent and self.calls % 256 == 0:
            try:
                alive = self.psutil.Process(self.parent['pid']).create_time() == self.parent['created']
            except self.psutil.NoSuchProcess:
                alive = False
            if not alive:
                raise QualificationError('launcher gone; stopping')


class Meter:
    def __init__(self, psutil):
        self.process = psutil.Process()

    def __enter__(self):
        t = self.process.cpu_times(); io = self.process.io_counters()
        self.start = (time.perf_counter(), t.user, t.system, io.read_count, io.read_bytes)
        return self

    def __exit__(self, *exc):
        t = self.process.cpu_times(); io = self.process.io_counters(); s = self.start
        self.value = dict(wall_s=round(time.perf_counter() - s[0], 3), user_s=round(t.user - s[1], 3),
                          system_s=round(t.system - s[2], 3), reads=io.read_count - s[3],
                          read_mb=round((io.read_bytes - s[4]) / 1e6, 1))
        return False


def redirect_spools(c, service_audit, base):
    """Same frozen spool code and cleanup, under the run folder instead of PREP/spools."""
    from tools.splendorust_future_pause_20261122.receipts import _not_link
    base = Path(base).absolute()
    service_audit.SPOOL_BASE = base

    def _spool_directory():
        folder_base = Path(service_audit.SPOOL_BASE).absolute()
        c.require(folder_base == base, 'Exact harness spool destination')
        for ancestor in reversed([folder_base, *folder_base.parents]):
            if ancestor.exists():
                _not_link(ancestor)
            else:
                ancestor.mkdir()
        folder = folder_base / ('service_' + uuid.uuid4().hex)
        folder.mkdir(exist_ok=False)
        _not_link(folder)
        return folder

    service_audit._spool_directory = _spool_directory


class Cell:
    def __init__(self, name, m, runtime_sources, boundary, psutil):
        self.name, self.m, self.runtime_sources, self.boundary, self.psutil = name, m, runtime_sources, boundary, psutil
        c = m['c']
        self.root = c.safe_path(CELLS / name)
        self.config = c.read(self.root / 'config.json')
        self.epochs = sorted(int(p.name[6:]) for p in self.root.iterdir() if p.name.startswith('epoch_'))
        require(self.epochs == list(range(len(self.epochs))) and self.epochs, 'contiguous epochs')

    # -------------------------------------------- shared preambles (frozen owner.run_mode / lane.load)
    def phase(self, exit_item, mode):
        c, execution = self.m['c'], self.m['execution']
        receipt = c.read_bound(exit_item); request = c.read_bound(receipt['request'])
        require(request['component'] == 'live' and request['mode'] == mode, 'expected live ' + mode + ' phase')
        plan, _ = execution.validate_request(request)
        inputs = request['inputs']
        c.validate_plan(plan, qualification=False)
        c.require(c.read_bound(inputs['plan_item']) == plan and self.runtime_sources == plan['corrected_source_receipt'],
                  'Exact effective plan and once-only actual corrected startup')
        c.verify([plan['execution_authority']])
        c.require(c.resolve(plan['execution_authority']) == Path(self.m['owner'].__file__).with_name('execution.py'),
                  'Only separately frozen qualified live execution authority; no fallback')
        require(c.safe_path(inputs['cell_root']) == self.root, 'phase belongs to this cell')
        self.lane_load(inputs)
        return receipt, request, plan, inputs

    def lane_load(self, inputs):
        """frozen lane.load without the coordinator.sqlite handle"""
        c, root = self.m['c'], self.root
        config = c.read(root / 'config.json')
        c.require(c.read(root / 'ready.json') == dict(status='ready', config=c.artifact(root / 'config.json'),
                  original_provenance_sha256=c.digest(config), coordinator_committed=True),
                  'Committed ready receipt; no partial coordinator startup')
        c.validate_plan(c.read_bound(config['plan'])); c.read_bound(config['release'])
        c.require(config['specs'] and len(config['specs']) % 4 == 0, 'Four prospectively fixed lanes')
        c.require(config['plan'] == inputs['plan_item'], 'Exact requested live cell')
        require(config == self.config, 'config unchanged')

    # -------------------------------------------- steps
    def closing(self):
        c, shared_records = self.m['c'], self.m['shared_records']
        lives = []
        for epoch in self.epochs:
            for lane in range(4):
                services = self.root / f'epoch_{epoch:04d}' / f'lane_{lane}' / 'live' / 'services'
                if not services.exists():
                    continue
                for life in sorted(p for p in services.iterdir() if p.name.startswith('life_')):
                    path = life / 'shared_records.json'
                    row = dict(life=life.relative_to(ROOT).as_posix(), compacted=path.exists())
                    if path.exists():
                        item = c.artifact(path)
                        with Meter(self.psutil) as meter:
                            manifest = shared_records.verify(item, self.boundary)
                        row.update(manifest=item, records=manifest['requests'], proof=manifest['proof'],
                                   timing=meter.value)
                    lives.append(row)
        require(any(r['compacted'] for r in lives), 'at least one compacted service lifetime')
        return dict(status='passed', lives=lives, compacted=sum(r['compacted'] for r in lives),
                    records=sum(r.get('records', 0) for r in lives))

    def games(self):
        c, lane = self.m['c'], self.m['lane']
        plan = c.validate_plan(c.read_bound(self.config['plan']))
        rows = []
        for spec in self.config['specs']:
            path = self.root / 'games' / spec['game_id'] / 'game.json'
            require(path.exists(), 'every R2 game finished: ' + spec['game_id'])
            got = lane.game_record(self.root, plan, spec)      # frozen save_once: equal or refuse, no write
            require(got == c.artifact(path), 'rebuilt game record equals the saved artifact')
            rows.append(got)
        return dict(status='passed', games=len(rows), moves=None)

    def audit(self):
        """Re-derive the last epoch's audit (see DECLARED['earlier_epochs']); earlier epochs are
        authenticated through the frozen previous_audit chain inside it."""
        c, audit, owner = self.m['c'], self.m['audit'], self.m['owner']
        epochs = []
        for epoch in self.epochs[-1:]:
            capsule = c.read(self.root / f'epoch_{epoch:04d}' / 'capsule.json')
            exit_item = capsule['audit_actual_exit']
            receipt, request, plan, inputs = self.phase(exit_item, 'audit')
            played, _ = owner.verified_phase(inputs['play_execution'], 'play', plan, cell_root=self.root)
            saved = audit.SavedCoordinator(inputs['authority_snapshot'])
            require(saved.meta_snapshot()['epoch'] == epoch, 'snapshot epoch')
            prior = owner.previous_audit(self.root, saved, epoch, plan)
            with Meter(self.psutil) as meter:
                value = audit.audit_epoch(self.root, plan, saved, epoch, previous=prior, boundary=self.boundary,
                                          runtime_sources=self.runtime_sources)
            expected, result_item = owner.verified_phase(exit_item, 'audit', plan, expected_result=capsule['audit'],
                                                         cell_root=self.root)
            comparison = compare_audit(c, value, expected, receipt)
            epochs.append(dict(epoch=epoch, exit=exit_item, saved_result=result_item, moves=len(value['new_moves']),
                               comparison=comparison, timing=meter.value,
                               original_seconds=round(receipt['unix_end'] - receipt['unix_start'], 1),
                               prior_audit_authenticated=prior is not None,
                               prior_moves=0 if prior is None else len(prior['move_ids'])))
        return dict(status='passed', epochs=epochs, not_rederived=[
            dict(epoch=e, reason=DECLARED['earlier_epochs']) for e in self.epochs[:-1]])

    def block(self):
        c, owner = self.m['c'], self.m['owner']
        exit_item = c.artifact(PHASES / f'{self.name}_block' / 'observed_exit.json')
        receipt, request, plan, inputs = self.phase(exit_item, 'block')
        verified = owner.verified_phase
        played, _ = verified(inputs['play_execution'], 'play', plan, cell_root=self.root)
        # frozen owner.run_mode 'block' branch, unchanged apart from the skipped guards
        first = owner.qualification_before_play(inputs, plan, self.root)
        config = self.config
        if config['stage'] == 'main':
            operational, _ = verified(inputs['operational_execution'], 'block', plan)
            ops_exit = c.read_bound(inputs['operational_execution'])
            c.require(operational['stage'] == 'operational' and len(operational['games']) == 8 and
                      sum(g['failed_decisions'] for g in operational['games']) == 0, 'Unchanged operational admission gate')
            for key in ('unix', 'monotonic'):
                c.require(ops_exit[key + '_end'] <= first[key + '_start'], 'Operational verification precedes main')
            if config['block'] > 0:
                look, _ = verified(inputs['prior_look_execution'], 'look', plan)
                prior = c.read_bound(inputs['prior_look_execution'])
                c.require(look['game_count'] == config['block'] * 400 and look['sequential']['stop'] is False,
                          'Only the exact preceding scheduled continue decision can release another block')
                for key in ('unix', 'monotonic'):
                    c.require(prior[key + '_end'] <= first[key + '_start'], 'Prior verified look before next block')
            else:
                c.require(inputs['prior_look_execution'] is None, 'No invented pre-first-block look')
        else:
            c.require(inputs['operational_execution'] is None and inputs['prior_look_execution'] is None,
                      'Operational games are excluded from scoring')
        tail, _ = verified(inputs['audit_execution'], 'audit', plan, cell_root=self.root)
        repeated, _ = verified(inputs['replay_execution'], 'replay', plan, cell_root=self.root)
        c.require(played['all_cell_games_completed'] is True, 'No partial block analysis')
        with Meter(self.psutil) as meter:
            value = owner.audit_block(self.root, plan, tail, repeated, request['release'], self.boundary)
        expected, result_item = verified(exit_item, 'block', plan, cell_root=self.root)
        require(value == expected, 'block result identical to the saved accepted result')
        return dict(status='passed', exit=exit_item, saved_result=result_item, games=len(value['games']),
                    digest=c.digest(value), comparison=dict(identical=True), timing=meter.value,
                    original_seconds=round(receipt['unix_end'] - receipt['unix_start'], 1))

    def driver(self):
        """Driver passes 1 and 4: frozen closure.cell line for line (see DECLARED['driver'])."""
        c, closure = self.m['c'], self.m['closure']
        audit, provenance = closure.audit, closure.provenance
        exit_item = c.artifact(PHASES / f'{self.name}_block' / 'observed_exit.json')
        receipt, request, plan, inputs = self.phase(exit_item, 'block')
        with Meter(self.psutil) as meter:
            root = c.safe_path(self.root); inv = closure.Inventory(plan['worker_inputs']); config = c.read(root / 'config.json')
            for item in provenance.validate_plan(plan): inv.add(item)
            # replaces audit.closed_snapshot(root): the saved snapshot it returns when one exists
            snapshot = c.artifact(root / f'epoch_{self.epochs[-1]:04d}' / 'coordinator_snapshot.json')
            saved = audit.SavedCoordinator(snapshot); epoch = saved.meta_snapshot()['epoch']
            require(epoch == self.epochs[-1], 'snapshot of the last epoch')
            inv.add(snapshot); inv.file(root / 'config.json'); inv.file(root / 'ready.json'); inv.add(config['release'])
            inv.add(inputs['plan_item'])
            inv.folder(root / 'games')
            for index in range(epoch + 1):
                base = root / f'epoch_{index:04d}'
                for lane in range(4):
                    inv.folder(base / f'lane_{lane}')
                    inv.absences.add((base / f'lane_{lane}/failure.json').relative_to(c.ROOT).as_posix())
                for name in ('owner.json', 'execution.json', 'checkpoint.json', 'coordinator_snapshot.json'):
                    inv.file(base / name)
                inv.absences.add((base / 'failure.json').relative_to(c.ROOT).as_posix())
                if index < epoch:
                    capsule = c.read(root / f'epoch_{index:04d}/capsule.json'); inv.file(root / f'epoch_{index:04d}/capsule.json')
                    inv.file(root / f'handoff_{index + 1:04d}.json'); inv.add(capsule['audit'])
                    inv.execution(capsule['audit_actual_exit'])
            for source in plan['worker_inputs'] + [plan['global_plan'], plan['schedule'], plan['qualification_plan'],
                                                   plan['graph_parity_plan'], plan['execution_authority'],
                                                   plan['console_executable'], *plan['model_manifests'].values(),
                                                   *plan['reference_goldens'].values()]:
                inv.add(source)
            for name in ('research_profiles', 'control_profiles'):
                for mapping in plan[name].values():
                    for item in mapping.values():
                        inv.add(item); profile = c.read_bound(item)
                        for descriptor in profile['artifacts']: inv.add(descriptor)
            for key, value in inputs.items():
                if key.endswith('_execution') and value is not None: inv.execution(value)
            value = dict(inv.value(), authority_snapshot=snapshot)
        hashed = sum(len(s['paths']) for s in value['path_sets'])
        return dict(status='passed', artifacts=len(value['artifacts']), files_in_folders=hashed,
                    bytes=sum(a['bytes'] for a in value['artifacts']), digest=c.digest(value), timing=meter.value)


def compare_audit(c, value, expected, receipt):
    if value == expected:
        return dict(identical=True, extra_archive_entries=[])
    new, old = dict(value), dict(expected)
    new_archive, old_archive = new.pop('archive'), old.pop('archive')
    require(new == old, 'audit fields other than the archive must be identical')
    old_paths = {x['path'] for x in old_archive}
    require(len(old_paths) == len(old_archive), 'unique saved archive paths')
    require([x for x in new_archive if x['path'] in old_paths] == old_archive,
            'every original archive entry reproduced exactly and in order')
    extra = [x for x in new_archive if x['path'] not in old_paths]
    for item in extra:
        info = os.stat(c.resolve(item))
        born = getattr(info, 'st_birthtime', info.st_ctime)
        require(born > receipt['unix_end'],
                'extra archive entry only for a file created after the original audit: ' + item['path'])
    return dict(identical=False, allowed_difference='audit archive: files created after the original audit',
                extra_archive_entries=[x['path'] for x in extra])


def fault_target(m, kind_of_file):
    """Concrete operational-cell files read by the re-derived (last-epoch) audit or the block check."""
    c = m['c']
    root = CELLS / 'operational'
    config = c.read(root / 'config.json')
    last = root / f'epoch_{max(int(p.name[6:]) for p in root.iterdir() if p.name.startswith("epoch_")):04d}'
    records = c.read(last / 'lane_0' / 'result.json')['records']
    move0, move1 = c.resolve(records[0]), c.resolve(records[1])     # first two lane-0 moves of the last epoch
    life = last / 'lane_0' / 'live' / 'services' / 'life_0000'
    game = root / 'games' / config['specs'][0]['game_id']
    if kind_of_file == 'move':
        return move0, move1
    if kind_of_file == 'transport':
        return c.resolve(c.read(move0)['source']), None
    service = c.read(life / 'actual_exit.json')
    link = c.resolve(service['requests'][1])
    if kind_of_file == 'link':
        return link, None
    if kind_of_file == 'input':
        return c.resolve(c.read(link)['input']), None
    if kind_of_file == 'game':
        return game / 'game.json', None
    raise ValueError(kind_of_file)


def worker(args):
    run = Path(args.out).absolute() / 'runs' / args.run
    guard.install(args.out)
    started = time.time()
    import psutil
    from tools.future_training_rules_20261021 import verify_runtime_sources
    runtime_sources = verify_runtime_sources()                 # corrected-rules startup check, once
    cpus = placement.pin([args.cpu], psutil)
    binding = reads.bind_r2() if args.reads == 'a0' else None
    from tools.splendorust_cycle2_live_recovery_20261201 import (audit, closure, common as c, execution, lane, owner,
                                                                 service_audit, shared_records)
    a0 = args.reads == 'a0'
    require((binding is not None) == a0 and (c.read.__name__ == 'a0_read') == a0
            and (shared_records._read_bound.__name__ == 'a0_read_bound') == a0,
            'read helpers are exactly the requested variant')
    m = dict(c=c, audit=audit, closure=closure, execution=execution, lane=lane, owner=owner,
             service_audit=service_audit, shared_records=shared_records)
    redirect_spools(c, service_audit, run / 'spools')
    parent = dict(pid=args.parent_pid, created=args.parent_created) if args.parent_pid else None
    boundary = HarnessBoundary(args.limit_seconds, parent, psutil)
    fault = None
    if args.fault:
        from . import faults
        kind, file_kind = args.fault.split(':')
        target, other = fault_target(m, file_kind)
        fault = faults.FaultView(kind, target, run, other=other if kind == 'swap' else None).install(reads)
    result = dict(schema=SCHEMA, run=args.run, cell=args.cell, reads=args.reads, steps=args.steps, cpus=cpus,
                  fault=None if fault is None else fault.detail, runtime_sources=runtime_sources,
                  pid=os.getpid(), started_unix=started, steps_result={})
    error = None
    try:
        cell = Cell(args.cell, m, runtime_sources, boundary, psutil)
        for step in args.steps:
            with Meter(psutil) as meter:
                value = getattr(cell, step)()
            value['step_timing'] = meter.value
            result['steps_result'][step] = value
    except BaseException:
        error = traceback.format_exc()
    process = psutil.Process()
    memory = process.memory_info()
    result.update(status='passed' if error is None else 'failed', error=error, ended_unix=time.time(),
                  boundary_calls=boundary.calls, peak_working_set_gb=round(getattr(memory, 'peak_wset', 0) / 1e9, 3),
                  fault_hits=None if fault is None else fault.hits,
                  spools_left=sorted(p.name for p in (run / 'spools').iterdir()) if (run / 'spools').exists() else [])
    guard.save_json(run / 'result.json', result)
    return 0 if error is None else 1


# ---------------------------------------------------------------- launcher side
CREATE_NO_WINDOW = 0x08000000


def spawn(out, run, cell, reads_variant, cpu, steps, *, fault=None, limit_seconds):
    import psutil
    folder = Path(out) / 'runs' / run
    folder.mkdir(parents=True, exist_ok=False)
    me = psutil.Process()
    command = [sys.executable, '-B', '-u', '-m', PACKAGE, 'worker', '--out', str(out), '--run', run, '--cell', cell,
               '--reads', reads_variant, '--cpu', str(cpu), '--steps', *steps, '--limit-seconds', str(limit_seconds),
               '--parent-pid', str(me.pid), '--parent-created', repr(me.create_time())]
    if fault:
        command += ['--fault', fault]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    stdout = open(folder / 'stdout.log', 'xb'); stderr = open(folder / 'stderr.log', 'xb')
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                               creationflags=CREATE_NO_WINDOW)
    guard.save_json(folder / 'launch.json', dict(command=command, pid=process.pid, started_unix=time.time(),
                                                 cell=cell, reads=reads_variant, cpu=cpu, steps=steps, fault=fault))
    return dict(run=run, folder=folder, process=process, files=(stdout, stderr), started=time.time())


def finish(job, *, killed=False):
    code = job['process'].wait()
    for f in job['files']:
        f.close()
    folder = job['folder']
    outcome = dict(run=job['run'], exit_code=code, killed=killed, wall_s=round(time.time() - job['started'], 1))
    if not (folder / 'result.json').exists():
        outcome['status'] = 'failed_no_result'
        guard.save_json(folder / 'failure.json', outcome)
    else:
        result = json.loads((folder / 'result.json').read_bytes())
        outcome['status'] = result['status']
    return outcome


def run_jobs(out, specs, parallel, cores):
    """specs: dicts for spawn(); at most `parallel` at once, each on its own physical core."""
    pending, active, outcomes, free = list(specs), [], [], list(cores[:parallel])
    while pending or active:
        while pending and free:
            spec = pending.pop(0); cpu = free.pop(0)
            job = spawn(out, cpu=cpu, **spec); job['cpu'] = cpu; active.append(job)
        time.sleep(2)
        for job in list(active):
            if job['process'].poll() is not None:
                outcomes.append(finish(job)); active.remove(job); free.append(job['cpu'])
    return outcomes


def package_sources():
    """Byte hashes of this package's files, so each run names the exact code it used."""
    import hashlib
    folder = Path(__file__).resolve().parent
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob('*.py'))}


def memory_note(psutil):
    v = psutil.virtual_memory()
    return dict(total_gb=round(v.total / 1e9, 1), available_gb=round(v.available / 1e9, 1))


def launch(args):
    import psutil
    out = Path(args.out).absolute()
    require(not out.exists(), 'output root must be new')
    out.mkdir(parents=True)
    guard.install(out)
    from tools.future_training_rules_20261021 import verify_runtime_sources
    cores = placement.performance_cores()
    if args.cpus:
        require(set(args.cpus) <= set(placement.performance_cpus()) and len(set(args.cpus)) == len(args.cpus),
                'chosen CPUs must be distinct performance CPUs')
        cores = list(args.cpus)
    plan = dict(schema=SCHEMA, stage=args.stage, declared=DECLARED, pinned=reads.PINNED, cap=reads.CAP,
                performance_cpus=placement.performance_cpus(), performance_cores=cores, parallel=args.parallel,
                runtime_sources=verify_runtime_sources(), memory_start=memory_note(psutil), started_unix=time.time(),
                python=sys.version, package_sources=package_sources())
    specs = []
    if args.stage == 'smoke':
        specs = [dict(run='smoke_ops_a0', cell='operational', reads_variant='a0', steps=['games'], limit_seconds=900)]
    elif args.stage == 'ops':
        specs = [dict(run='ops_frozen', cell='operational', reads_variant='frozen', steps=list(STEPS), limit_seconds=7200),
                 dict(run='ops_a0', cell='operational', reads_variant='a0', steps=list(STEPS), limit_seconds=7200)]
        for fault, step in (('disk_flip:move', 'audit'), ('disk_flip:transport', 'audit'), ('disk_flip:link', 'audit'),
                            ('disk_flip:input', 'audit'), ('disk_flip:game', 'block'), ('missing:move', 'audit'),
                            ('extra:move', 'audit'), ('swap:move', 'audit'), ('parse_flip:move', 'audit'),
                            ('parse_flip:link', 'audit')):
            specs.append(dict(run='fault_' + fault.replace(':', '_'), cell='operational', reads_variant='a0',
                              steps=[step], fault=fault, limit_seconds=3600))
    elif args.stage == 'main':
        cells = args.cells or MAIN
        specs = [dict(run=f'{cell}_a0', cell=cell, reads_variant='a0', steps=list(STEPS), limit_seconds=8 * 3600)
                 for cell in cells]
    elif args.stage == 'driver':
        cell = (args.cells or ['main_00'])[0]
        specs = [dict(run=f'{cell}_driver_{i}_{variant}', cell=cell, reads_variant=variant, steps=['driver'],
                      limit_seconds=3 * 3600) for i, variant in enumerate(('a0', 'frozen', 'a0'), 1)]
    plan['jobs'] = specs
    guard.save_json(out / 'plan.json', plan)
    outcomes = run_jobs(out, specs, args.parallel if args.stage == 'main' else 1, cores)
    if args.stage == 'ops':
        audit_seconds = None
        result = out / 'runs' / 'ops_a0' / 'result.json'
        if result.exists():
            steps = json.loads(result.read_bytes())['steps_result']
            audit_seconds = steps.get('audit', {}).get('step_timing', {}).get('wall_s')
        # kill half-way through the audit step, which starts about 2 s after launch
        outcomes.append(kill_test(out, cores[0], after_seconds=2 + (audit_seconds or 36) / 2))
    summary = dict(plan=plan, outcomes=outcomes, ended_unix=time.time(), memory_end=memory_note(psutil))
    guard.save_json(out / 'summary.json', summary)
    print(json.dumps(outcomes, indent=1))
    return 0


def kill_test(out, cpu, after_seconds=45):
    """A worker killed mid-pass leaves no result and no partial success record."""
    job = spawn(out, 'kill_ops_a0', 'operational', 'a0', cpu, ['audit'], limit_seconds=3600)
    time.sleep(after_seconds)
    alive_before = job['process'].poll() is None
    job['process'].kill()
    outcome = finish(job, killed=True)
    import psutil
    outcome.update(alive_when_killed=alive_before, absent_after=not psutil.pid_exists(job['process'].pid),
                   result_written=(job['folder'] / 'result.json').exists())
    outcome['kill_test_passed'] = bool(alive_before and outcome['absent_after'] and not outcome['result_written']
                                       and outcome['status'] == 'failed_no_result')
    return outcome


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('launch')
    p.add_argument('--out', required=True)
    p.add_argument('--stage', choices=('smoke', 'ops', 'main', 'driver'), required=True)
    p.add_argument('--parallel', type=int, default=1)
    p.add_argument('--cells', nargs='*', choices=MAIN)
    p.add_argument('--cpus', nargs='*', type=int, help='performance CPUs to use, in order (default: one per P-core)')
    w = sub.add_parser('worker')
    w.add_argument('--out', required=True)
    w.add_argument('--run', required=True)
    w.add_argument('--cell', required=True, choices=CELL_NAMES)
    w.add_argument('--reads', required=True, choices=('a0', 'frozen'))
    w.add_argument('--cpu', type=int, required=True)
    w.add_argument('--steps', nargs='+', choices=STEPS + ('driver',), required=True)
    w.add_argument('--limit-seconds', type=float, required=True)
    w.add_argument('--parent-pid', type=int)
    w.add_argument('--parent-created', type=float)
    w.add_argument('--fault')
    args = parser.parse_args()
    if args.command == 'worker':
        return worker(args)
    return launch(args)


if __name__ == '__main__':
    sys.exit(main())
