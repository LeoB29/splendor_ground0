"""Read-only check-cost probes on saved cycle-2 R2 evidence.

Step 0 part 1 of docs/engineering/splendorust_check_overhead_brief_20261205.md.
It times the frozen check building blocks per item (path checks, hashing, move
records, decision sources, whole-game verification, service-record rebuild) under
different process conditions (CPU pinning, Windows power throttling), so the brief's
3-10x gap between predicted and observed check costs can be explained.

Guarantees, enforced by an audit hook in every process:
- saved evidence is only read; the only writes are under this run's new output root;
- no coordinator.sqlite is opened and no sqlite connection is made;
- no model, game, frozen phase or system setting is run or changed. Power
  throttling is changed only for the probe's own worker processes.

Usage (from the repository root, only when the machine is otherwise quiet):
    python -B -m tools.splendorust_check_probe_20261205.probe launch --out outputs/splendorust_check_probe_20261205_01
    python -B -m tools.splendorust_check_probe_20261205.probe launch --out <new root> --smoke
"""
import argparse
import ctypes
import gzip
import hashlib
import io
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / 'outputs/splendorust_cycle2_preparation_20261125_01/live_recovery_20261201'
CELLS = PREP / 'live_r02/cells'
PLAN = PREP / 'prepared02/implementation_plan.json'
PACKAGE = 'tools.splendorust_check_probe_20261205.probe'

CONDITIONS = {
    'cpu8_default': dict(cpus=[8], throttle='default'),
    'cpu8_throttle_off': dict(cpus=[8], throttle='off'),
    'cpu8_eco': dict(cpus=[8], throttle='eco'),
    'ecore16_default': dict(cpus=[16], throttle='default'),
    'ecore16_throttle_off': dict(cpus=[16], throttle='off'),
    'unpinned_throttle_off': dict(cpus=None, throttle='off'),
}
ORDER = list(CONDITIONS) + list(reversed(CONDITIONS))   # counterbalanced: 12 runs

WARM_BLOCK, WARM_SPECS, WARM_LIFE = 'main_01', (8, 9, 10, 11), ('main_01', 0)
COLD_BLOCK, COLD_FIRST_SPEC = 'main_02', 100
COLD_LIVES = [(b, lane) for b in ('main_03', 'main_04', 'main_00') for lane in range(4)]
RECORDS = 40           # service records per compaction probe
STAT_PATHS = 200       # move paths for the stat micro-probe
BOUNDARY_CALLS = 2000
RUN_TIMEOUT = 1800


# ---------------------------------------------------------------- safety hook
_OUT = None
_COUNT = None
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def _path_of(value):
    if isinstance(value, (str, bytes, os.PathLike)):
        try:
            return Path(os.fsdecode(value)).absolute()
        except (TypeError, ValueError):
            return None
    return None


def _guard_write(value, event):
    if isinstance(value, (str, bytes)) and os.fsdecode(value).lower() in (os.devnull.lower(), 'nul'):
        return                       # the null device, used by subprocess for stdin=DEVNULL
    path = _path_of(value)
    if path is None:
        return
    if path.is_relative_to(ROOT) and not (_OUT is not None and path.is_relative_to(_OUT)):
        raise PermissionError(f'probe read-only guard: {event} {path}')


def _hook(event, args):
    if event == 'open':
        path = _path_of(args[0])
        if path is not None and 'coordinator.sqlite' in path.name.lower():
            raise PermissionError(f'probe guard: coordinator.sqlite is never opened ({path})')
        mode, flags = args[1], args[2]
        writing = (isinstance(mode, str) and any(ch in mode for ch in 'wax+')) or \
                  (mode is None and isinstance(flags, int) and flags & _WRITE_FLAGS)
        if writing:
            _guard_write(args[0], event)
        if _COUNT is not None:
            _COUNT['open'] += 1
    elif event.startswith('sqlite3'):
        raise PermissionError('probe guard: no sqlite access')
    elif event in ('os.remove', 'os.rmdir', 'os.mkdir', 'os.truncate', 'os.chmod', 'os.utime',
                   'os.link', 'os.symlink', 'shutil.rmtree', 'shutil.copyfile', 'shutil.copytree',
                   'shutil.move', 'shutil.chown'):
        _guard_write(args[0], event)
    elif event == 'os.rename':
        _guard_write(args[0], event); _guard_write(args[1], event)


def install_guard(out):
    global _OUT
    _OUT = Path(out).absolute()
    if not _OUT.is_relative_to(ROOT / 'outputs'):
        raise SystemExit('output root must be a new folder under outputs/')
    sys.addaudithook(_hook)


def save_json(path, value):
    path = Path(path).absolute()
    assert _OUT is not None and path.is_relative_to(_OUT)
    with open(path, 'x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=1, sort_keys=True, default=str)
        stream.flush(); os.fsync(stream.fileno())


# ---------------------------------------------------------------- Windows process controls (own process only)
class _Throttle(ctypes.Structure):
    _fields_ = [('Version', wintypes.ULONG), ('ControlMask', wintypes.ULONG), ('StateMask', wintypes.ULONG)]


_PROCESS_POWER_THROTTLING = 4
_EXECUTION_SPEED = 0x1


def _kernel32():
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    for name in ('SetProcessInformation', 'GetProcessInformation'):
        fn = getattr(k32, name)
        fn.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        fn.restype = wintypes.BOOL
    return k32


def set_throttle(mode):
    """default: leave Windows to decide; off: opt out (high QoS); eco: opt in (EcoQoS)."""
    if mode == 'default':
        return
    k32 = _kernel32()
    state = _Throttle(1, _EXECUTION_SPEED, _EXECUTION_SPEED if mode == 'eco' else 0)
    if not k32.SetProcessInformation(k32.GetCurrentProcess(), _PROCESS_POWER_THROTTLING,
                                     ctypes.byref(state), ctypes.sizeof(state)):
        raise OSError(ctypes.get_last_error(), 'SetProcessInformation(ProcessPowerThrottling)')


def query_throttle():
    try:
        k32 = _kernel32(); state = _Throttle(1, 0, 0)
        if not k32.GetProcessInformation(k32.GetCurrentProcess(), _PROCESS_POWER_THROTTLING,
                                         ctypes.byref(state), ctypes.sizeof(state)):
            return dict(error=ctypes.get_last_error())
        return dict(control_mask=state.ControlMask, state_mask=state.StateMask)
    except Exception as error:  # informative only
        return dict(error=repr(error))


def cpu_sets():
    """Logical CPU -> core and efficiency class (higher = faster cores)."""
    try:
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        fn = k32.GetSystemCpuSetInformation
        fn.argtypes = [ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG), wintypes.HANDLE, wintypes.ULONG]
        fn.restype = wintypes.BOOL
        need = wintypes.ULONG(0); fn(None, 0, ctypes.byref(need), None, 0)
        buf = ctypes.create_string_buffer(need.value)
        if not fn(buf, need, ctypes.byref(need), None, 0):
            return dict(error=ctypes.get_last_error())
        raw, offset, rows = buf.raw[:need.value], 0, []
        while offset < len(raw):
            size = int.from_bytes(raw[offset:offset+4], 'little')
            kind = int.from_bytes(raw[offset+4:offset+8], 'little')
            if size <= 0:
                break
            if kind == 0:
                b = raw[offset:offset+size]
                rows.append(dict(id=int.from_bytes(b[8:12], 'little'), group=int.from_bytes(b[12:14], 'little'),
                                 logical=b[14], core=b[15], llc=b[16], numa=b[17], efficiency_class=b[18]))
            offset += size
        return rows
    except Exception as error:
        return dict(error=repr(error))


class _PerfInfo(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('CommitTotal', ctypes.c_size_t), ('CommitLimit', ctypes.c_size_t),
                ('CommitPeak', ctypes.c_size_t), ('PhysicalTotal', ctypes.c_size_t),
                ('PhysicalAvailable', ctypes.c_size_t), ('SystemCache', ctypes.c_size_t),
                ('KernelTotal', ctypes.c_size_t), ('KernelPaged', ctypes.c_size_t),
                ('KernelNonpaged', ctypes.c_size_t), ('PageSize', ctypes.c_size_t),
                ('HandleCount', wintypes.DWORD), ('ProcessCount', wintypes.DWORD), ('ThreadCount', wintypes.DWORD)]


def memory_state():
    try:
        info = _PerfInfo(); info.cb = ctypes.sizeof(info)
        if not ctypes.WinDLL('psapi').GetPerformanceInfo(ctypes.byref(info), info.cb):
            return dict(error='GetPerformanceInfo failed')
        page = info.PageSize; gb = lambda pages: round(pages * page / 1e9, 2)
        return dict(commit_total_gb=gb(info.CommitTotal), commit_limit_gb=gb(info.CommitLimit),
                    free_commit_gb=gb(info.CommitLimit - info.CommitTotal),
                    physical_available_gb=gb(info.PhysicalAvailable), system_cache_gb=gb(info.SystemCache))
    except Exception as error:
        return dict(error=repr(error))


# ---------------------------------------------------------------- measurement helpers
class Meter:
    def __init__(self, psutil):
        self.process = psutil.Process()

    def snap(self):
        t = self.process.cpu_times(); io = self.process.io_counters()
        return dict(wall=time.perf_counter_ns(), cpu=t.user + t.system, reads=io.read_count,
                    read_bytes=io.read_bytes, other=io.other_count)


def summarize(times_ns):
    if not times_ns:
        return None
    ms = sorted(x / 1e6 for x in times_ns)
    pick = lambda q: ms[min(len(ms) - 1, int(q * len(ms)))]
    return dict(n=len(ms), median_ms=statistics.median(ms), mean_ms=statistics.fmean(ms),
                p10_ms=pick(.10), p90_ms=pick(.90), max_ms=ms[-1], total_s=sum(ms) / 1e3)


def profile(fn, units, top=30):
    """cProfile one call of fn; return the top functions by own time and by cumulative time, per unit."""
    import cProfile
    import pstats
    profiler = cProfile.Profile()
    try:
        profiler.runcall(fn)
    except Exception as exc:
        return dict(error=repr(exc)[:2000])
    stats = pstats.Stats(profiler).stats
    total = sum(v[2] for v in stats.values())

    def rows(key):
        ordered = sorted(stats.items(), key=lambda kv: kv[1][key], reverse=True)[:top]
        return [dict(function=f'{Path(f).name}:{line}({name})', calls=v[1], own_ms_per_unit=v[2] * 1e3 / units,
                     cum_ms_per_unit=v[3] * 1e3 / units) for (f, line, name), v in ordered]
    return dict(units=units, total_own_ms_per_unit=total * 1e3 / units, by_own=rows(2), by_cum=rows(3))


def bounded_read(stream, limit, chunk=1 << 20):
    """Up to `limit` bytes, as stream.read(limit) returns them, without asking for a `limit`-byte buffer."""
    parts = []; total = 0
    while total < limit:
        part = stream.read(min(chunk, limit - total))
        if not part:
            break
        parts.append(part); total += len(part)
    return b''.join(parts)


def fixed_read_whatif(c, shared_records, meter, warm_moves, s, rows, plan, boundary,
                      game_record_step, decision_source, timed_compaction, verifier):
    original_read, original_bound = c.read, shared_records._read_bound
    limit = 256 * c.MiB + 1

    def read(path):                        # common.read with the read size changed only
        path = c.normalized(path)
        with path.open('rb') as stream:
            compressed = stream.read(2) == b'\x1f\x8b'
        with (gzip.open(path, 'rb') if compressed else path.open('rb')) as stream:
            raw = bounded_read(stream, limit)
        return c.decode_bytes(raw)

    def read_bound(item, boundary_fn):     # shared_records._read_bound with the read size changed only
        boundary_fn(); shared_records._descriptor(item)
        c.require(0 < item['bytes'] <= shared_records.MAX_JSON, 'Bounded retained JSON artifact')
        with c.resolve(item).open('rb') as stream:
            physical = bounded_read(stream, shared_records.MAX_JSON + 1)
        c.require(len(physical) == item['bytes'] and hashlib.sha256(physical).hexdigest() == item['sha256'],
                  'Changed retained shared-record input: ' + item['path'])
        if physical.startswith(b'\x1f\x8b'):
            with gzip.GzipFile(fileobj=io.BytesIO(physical), mode='rb') as stream:
                raw = bounded_read(stream, shared_records.MAX_JSON + 1)
        else:
            raw = physical
        return c.decode_bytes(raw), raw

    out = {}
    one_game = s['warm_games'][0]
    original_rows = {key: rows[key] for key in map(str, warm_moves)}
    original_verdict = verifier.verify_game(c.artifact(one_game), plan, boundary)
    original_compaction = timed_compaction(s['warm_life'], s['records'])
    c.read, shared_records._read_bound = read, read_bound
    try:
        measure(meter, 'game_record_step', warm_moves, game_record_step, out)
        measure(meter, 'decision_source', warm_moves, decision_source, out)
        measure(meter, 'verify_game', s['warm_games'],
                lambda g: verifier.verify_game(c.artifact(g), plan, boundary), out,
                per=lambda g, value: len(original_read(g)['moves']))
        out['compaction'] = timed_compaction(s['warm_life'], s['records'])
        fixed_verdict = verifier.verify_game(c.artifact(one_game), plan, boundary)
    finally:
        c.read, shared_records._read_bound = original_read, original_bound
    out['identical'] = dict(
        game_record_rows=all(rows[key] == original_rows[key] for key in original_rows),
        verify_game_result=fixed_verdict == original_verdict,
        compaction_bytes=(out['compaction'].get('sink_sha256') == original_compaction.get('sink_sha256') and
                          out['compaction'].get('sink_bytes') == original_compaction.get('sink_bytes')))
    out['original_compaction_ms_per_record'] = original_compaction.get('ms_per_record')
    return out


def measure(meter, label, items, fn, results, *, per=None):
    """Time fn(item) for each item; per(item, value) returns the unit count (e.g. plies)."""
    before = meter.snap(); times = []; units = 0; error = None
    try:
        for item in items:
            start = time.perf_counter_ns(); value = fn(item); times.append(time.perf_counter_ns() - start)
            units += per(item, value) if per else 1
    except Exception as exc:  # keep going; record the first failure of this probe
        error = repr(exc)[:2000]
    after = meter.snap()
    wall_s = (after['wall'] - before['wall']) / 1e9; cpu_s = after['cpu'] - before['cpu']
    results[label] = dict(items=summarize(times), units=units, wall_s=wall_s, cpu_s=cpu_s,
                          cpu_share=(cpu_s / wall_s if wall_s else None),
                          ms_per_unit=(sum(times) / 1e6 / units if units else None),
                          read_ops=after['reads'] - before['reads'], read_mb=(after['read_bytes'] - before['read_bytes']) / 1e6,
                          other_ops=after['other'] - before['other'], error=error)


# ---------------------------------------------------------------- samples
def game_paths(block, indices):
    config = json.loads((CELLS / block / 'config.json').read_bytes())
    return [CELLS / block / 'games' / config['specs'][i]['game_id'] / 'game.json' for i in indices]


def life_path(block, lane):
    return CELLS / block / f'epoch_0000/lane_{lane}/live/services/life_0000'


def samples(run, smoke=False):
    games = 1 if smoke else None
    warm = game_paths(WARM_BLOCK, WARM_SPECS[:games] if smoke else WARM_SPECS)
    first = COLD_FIRST_SPEC + 2 * run
    cold = game_paths(COLD_BLOCK, (first,) if smoke else (first, first + 1))
    return dict(warm_games=warm, cold_games=cold, warm_life=life_path(*WARM_LIFE),
                cold_life=life_path(*COLD_LIVES[run % len(COLD_LIVES)]), records=3 if smoke else RECORDS,
                stat_paths=10 if smoke else STAT_PATHS, boundary_calls=50 if smoke else BOUNDARY_CALLS)


# ---------------------------------------------------------------- worker
def worker(args):
    install_guard(args.out_root)
    out = Path(args.out).absolute()
    condition = CONDITIONS[args.condition]
    import psutil
    if condition['cpus'] is not None:
        psutil.Process().cpu_affinity(condition['cpus'])
    set_throttle(condition['throttle'])
    started = time.time(); memory_start = memory_state()
    psutil.cpu_percent(None); psutil.cpu_percent(None, percpu=True)
    try:
        _worker_body(args, out, condition, psutil, started, memory_start)
    except BaseException:
        import traceback
        save_json(out / 'failure.json', dict(run=args.run, condition=args.condition, error=traceback.format_exc()))
        raise


def _worker_body(args, out, condition, psutil, started, memory_start):
    from tools.future_training_rules_20261021 import verify_runtime_sources
    runtime_sources = verify_runtime_sources()
    t_import = time.perf_counter()
    from tools.splendorust_cycle2_live_recovery_20261201 import common as c, verifier, shared_records
    import_s = time.perf_counter() - t_import
    plan = c.read(PLAN)
    parent = dict(pid=args.parent_pid, created=args.parent_created)
    last = [-1e9]

    def boundary():
        """Same per-call work as the frozen worker Boundary (clocks, exact parent, 5 s resource check)."""
        wall, mono = time.time(), time.monotonic()
        if not (wall > 0 and mono > 0):
            raise RuntimeError('clock')
        p = psutil.Process(parent['pid'])
        if p.create_time() != parent['created'] or not p.is_running():
            raise RuntimeError('launcher gone')
        if mono - last[0] >= 5:
            last[0] = mono; psutil.Process().memory_info().rss; shutil.disk_usage(ROOT)

    s = samples(args.run, smoke=args.smoke)
    meter = Meter(psutil)
    results = dict(cold={}, warm={}, counts={})
    rows = {}

    def moves_of(game):
        return [ROOT / m['path'] for m in c.read(game)['moves']]

    def game_record_step(path):            # lane.game_record per move: artifact + read_bound
        item = c.artifact(path); row = c.read_bound(item); rows[str(path)] = row; return row

    def decision_source(path):             # verify_move's transport read + unpack + clock check
        return verifier.read_decision_source(rows[str(path)]['source'])

    def timed_compaction(life, records):
        start = time.perf_counter_ns()
        try:
            value = compaction(life, records)
        except Exception as exc:
            value = dict(error=repr(exc)[:2000], ms_per_record=None)
        value['wall_s'] = (time.perf_counter_ns() - start) / 1e9
        return value

    def compaction(life, records):
        manifest = c.read(life / 'shared_records.json')
        sinks = [shared_records._Sink() for _ in range(4)]
        times = []; header_ns = None
        generator = shared_records._records(manifest, boundary)
        try:
            with gzip.GzipFile(filename='', mode='wb', fileobj=sinks[1], mtime=0, compresslevel=3) as wire_zip, \
                 gzip.GzipFile(filename='', mode='wb', fileobj=sinks[3], mtime=0, compresslevel=1) as forensic_zip:
                start = time.perf_counter_ns(); wires = 0
                for kind, data in generator:
                    boundary()
                    if kind == 'wire':
                        sinks[0].write(data); wire_zip.write(data)
                        now = time.perf_counter_ns()
                        if wires == 0:
                            header_ns = now - start
                        else:
                            times.append(now - start)
                        start = now; wires += 1
                        if wires > records:
                            break
                    else:
                        sinks[2].write(data); forensic_zip.write(data); forensic_zip.flush()
        finally:
            generator.close()
        return dict(header_ms=(header_ns or 0) / 1e6, records=summarize(times),
                    ms_per_record=(sum(times) / 1e6 / len(times) if times else None),
                    sink_sha256=[sink.hash.hexdigest() for sink in sinks], sink_bytes=[sink.length for sink in sinks])

    # 1. cold pass: first touch of this run's own games and service life
    cold_moves = [m for g in s['cold_games'] for m in moves_of(g)]
    measure(meter, 'game_record_step', cold_moves, game_record_step, results['cold'])
    measure(meter, 'decision_source', cold_moves, decision_source, results['cold'])
    results['cold']['compaction'] = timed_compaction(s['cold_life'], s['records'])

    # 2. warm pass: untimed pre-read of the shared warm set, then every probe
    warm_moves = [m for g in s['warm_games'] for m in moves_of(g)]
    for path in warm_moves + s['warm_games']:
        path.read_bytes()
    for path in warm_moves:
        rows[str(path)] = c.read(path)
    for path in warm_moves:
        (ROOT / rows[str(path)]['source']['path']).read_bytes()
    timed_compaction(s['warm_life'], s['records'])           # pre-read of the warm service records
    measure(meter, 'boundary_call', range(s['boundary_calls']), lambda _: boundary(), results['warm'])
    stat_paths = warm_moves[:s['stat_paths']]
    measure(meter, 'os_stat', stat_paths, os.stat, results['warm'])
    measure(meter, 'os_lstat', stat_paths, os.lstat, results['warm'])
    measure(meter, 'safe_path', stat_paths, c.safe_path, results['warm'])
    measure(meter, 'artifact_move', warm_moves, c.artifact, results['warm'])
    transports = [ROOT / rows[str(m)]['source']['path'] for m in warm_moves]
    measure(meter, 'artifact_transport', transports, c.artifact, results['warm'])
    measure(meter, 'game_record_step', warm_moves, game_record_step, results['warm'])
    measure(meter, 'decision_source', warm_moves, decision_source, results['warm'])
    measure(meter, 'verify_game', s['warm_games'],
            lambda g: verifier.verify_game(c.artifact(g), plan, boundary), results['warm'],
            per=lambda g, value: len(c.read(g)['moves']))
    payload = b''.join((ROOT / rows[str(m)]['source']['path']).read_bytes() for m in warm_moves[:40])
    measure(meter, 'cpu_ref_sha256_10x', range(10), lambda _: hashlib.sha256(payload).digest(), results['warm'])
    decoded = [decision_source(m) for m in warm_moves[:10]]
    measure(meter, 'cpu_ref_json_roundtrip', decoded,
            lambda d: json.loads(json.dumps(d, sort_keys=True, separators=(',', ':'))), results['warm'])
    results['warm']['compaction'] = timed_compaction(s['warm_life'], s['records'])

    # 3. call counts (untimed): stat and open calls per unit of work
    real_stat, real_lstat = os.stat, os.lstat
    global _COUNT

    def counted(fn):
        def wrapper(*a, **k):
            _COUNT['stat'] += 1; return fn(*a, **k)
        return wrapper
    one_game = s['warm_games'][0]; game_moves = moves_of(one_game)
    for label, fn, units in (
            ('safe_path', lambda: [c.safe_path(p) for p in game_moves], len(game_moves)),
            ('game_record_step', lambda: [game_record_step(p) for p in game_moves], len(game_moves)),
            ('decision_source', lambda: [decision_source(p) for p in game_moves], len(game_moves)),
            ('verify_game_per_move', lambda: verifier.verify_game(c.artifact(one_game), plan, boundary), len(game_moves)),
            ('compaction_per_record', lambda: compaction(s['warm_life'], 5), 5)):
        _COUNT = dict(stat=0, open=0); os.stat, os.lstat = counted(real_stat), counted(real_lstat)
        try:
            fn(); results['counts'][label] = dict(stat_per_unit=_COUNT['stat'] / units, open_per_unit=_COUNT['open'] / units)
        except Exception as exc:
            results['counts'][label] = dict(error=repr(exc)[:500])
        finally:
            os.stat, os.lstat = real_stat, real_lstat; _COUNT = None

    # 4. function profile (untimed; after every timed probe; only in the cpu8_default condition)
    if args.condition == 'cpu8_default':
        results['profile'] = {
            'game_record_step_one_game': profile(lambda: [game_record_step(p) for p in game_moves], len(game_moves)),
            'verify_game_one_game': profile(lambda: verifier.verify_game(c.artifact(one_game), plan, boundary),
                                            len(game_moves)),
            'compaction_10_records': profile(lambda: compaction(s['warm_life'], 10), 10)}

    # 5. what-if (in memory only): the same reads without the 256 MiB read size. The frozen files
    #    are untouched; two module attributes are swapped inside this process, then restored.
    results['fixed_read'] = fixed_read_whatif(c, shared_records, meter, warm_moves, s, rows, plan, boundary,
                                              game_record_step, decision_source, timed_compaction, verifier)

    me = psutil.Process()
    affinity = me.cpu_affinity()
    sets = cpu_sets()
    eff = None if not isinstance(sets, list) else sorted({r['efficiency_class'] for r in sets if r['logical'] in affinity})
    save_json(out / 'result.json', dict(
        schema='check_probe_run_v1', run=args.run, condition=args.condition, settings=condition, smoke=args.smoke,
        affinity=affinity, efficiency_classes=eff, throttle_state=query_throttle(), priority=me.nice(),
        started_unix=started, ended_unix=time.time(), import_s=import_s,
        runtime_sources=runtime_sources, samples={k: (str(v) if isinstance(v, Path) else
                                                    [str(x) for x in v] if isinstance(v, list) else v)
                                                 for k, v in s.items()},
        memory_start=memory_start, memory_end=memory_state(), system_cpu_percent=psutil.cpu_percent(None),
        per_cpu_percent=psutil.cpu_percent(None, percpu=True),
        peak_rss_mb=me.memory_info().peak_wset / 1e6 if hasattr(me.memory_info(), 'peak_wset') else None,
        results=results))


# ---------------------------------------------------------------- launcher
def inrun_reference():
    """Per-item costs observed in R2 itself, from timestamps and counts only."""
    blocks = {}
    for block in ('main_00', 'main_01', 'main_02', 'main_03', 'main_04'):
        epoch = CELLS / block / 'epoch_0000'
        lanes = [epoch / f'lane_{i}' for i in range(4)]
        moves = sum(sum(1 for _ in (lane / 'dispatches').iterdir()) for lane in lanes)
        compaction = []
        for lane in lanes:
            life = lane / 'live/services/life_0000'
            manifest = json.loads((life / 'shared_records.json').read_bytes())
            seconds = (life / 'shared_records.json').stat().st_mtime - (lane / 'custody.json').stat().st_mtime
            compaction.append(seconds * 1e3 / manifest['requests'])
        outer = ((epoch / 'execution.json').stat().st_mtime - (epoch / 'checkpoint.json').stat().st_mtime) * 1e3 / moves
        phase = ROOT / 'outputs/splendorust_cycle2_preparation_20261125_01/live_recovery_20261201/scientific_driver02/work/phases'
        block_s = (phase / f'{block}_block/result.json').stat().st_mtime - (phase / f'{block}_block/release.json').stat().st_mtime
        blocks[block] = dict(moves=moves,
                             compaction_first_rebuild_ms_per_record_upper=[round(x, 1) for x in compaction],
                             outer_game_record_ms_per_move=round(outer, 1),
                             block_check_ms_per_move_upper=round(block_s * 1e3 / moves, 1))
    return blocks


def launch(args):
    out = Path(args.out).absolute()
    install_guard(out)
    out.mkdir(parents=True, exist_ok=False); (out / 'runs').mkdir()
    import psutil
    from tools.future_training_rules_20261021 import verify_runtime_sources
    me = psutil.Process()
    code = Path(__file__).read_bytes()
    try:
        scheme = subprocess.run(['powercfg', '/getactivescheme'], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as error:
        scheme = repr(error)
    order = ORDER[:2] if args.smoke else ORDER
    save_json(out / 'plan.json', dict(
        schema='check_probe_plan_v1', brief='docs/engineering/splendorust_check_overhead_brief_20261205.md',
        code_sha256=hashlib.sha256(code).hexdigest(), python=sys.version, platform=platform.platform(),
        runtime_sources=verify_runtime_sources(), conditions=CONDITIONS, order=order, smoke=args.smoke,
        warm=dict(block=WARM_BLOCK, specs=WARM_SPECS, life=WARM_LIFE), cold=dict(block=COLD_BLOCK, first_spec=COLD_FIRST_SPEC,
        lives=COLD_LIVES), records=RECORDS, cpu_sets=cpu_sets(), power_scheme=scheme, memory_start=memory_state(),
        launcher=dict(pid=me.pid, created=me.create_time())))
    env = os.environ.copy(); env.pop('KMP_DUPLICATE_LIB_OK', None)
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT / 'src') + os.pathsep + str(ROOT), OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='',
               RAYON_NUM_THREADS='1')
    runs = []
    for index, name in enumerate(order):
        folder = out / 'runs' / f'r{index:02d}_{name}'; folder.mkdir()
        command = [sys.executable, '-B', '-m', PACKAGE, 'worker', '--condition', name, '--run', str(index),
                   '--out', str(folder), '--out-root', str(out), '--parent-pid', str(me.pid),
                   '--parent-created', repr(me.create_time())] + (['--smoke'] if args.smoke else [])
        start = time.time(); memory = memory_state()
        with open(folder / 'stdout.log', 'xb') as stdout, open(folder / 'stderr.log', 'xb') as stderr:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stdout,
                                       stderr=stderr, creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                code_ = process.wait(timeout=RUN_TIMEOUT)
            except subprocess.TimeoutExpired:
                process.kill(); code_ = 'timeout'
        runs.append(dict(run=index, condition=name, exit=code_, seconds=time.time() - start, memory_before=memory))
        print(f'{index:02d} {name}: exit {code_} in {time.time() - start:.0f} s', flush=True)
        time.sleep(2 if args.smoke else 10)
    reference = inrun_reference()
    save_json(out / 'runs.json', runs)
    save_json(out / 'inrun_reference.json', reference)
    save_json(out / 'summary.json', summarize_runs(out, reference))
    print('done', out, flush=True)


def summarize_runs(out, reference):
    table = {}
    for path in sorted((out / 'runs').glob('r*/result.json')):
        value = json.loads(path.read_bytes())
        for phase in ('warm', 'cold', 'fixed_read'):
            for label, entry in value['results'].get(phase, {}).items():
                if not isinstance(entry, dict) or label == 'identical':
                    continue
                key = f'{phase}:{label}'
                if 'ms_per_record' in entry:
                    metric = entry['ms_per_record']; share = None
                else:
                    metric = entry['ms_per_unit']; share = entry['cpu_share']
                table.setdefault(key, {}).setdefault(value['condition'], []).append(
                    dict(run=value['run'], ms=metric, cpu_share=share, error=entry.get('error')))
    counts = {}; identical = {}
    for path in sorted((out / 'runs').glob('r*/result.json')):
        value = json.loads(path.read_bytes())
        counts = counts or value['results']['counts']
        identical[f"{value['run']:02d}_{value['condition']}"] = value['results'].get('fixed_read', {}).get('identical')
    return dict(schema='check_probe_summary_v1', per_item_ms=table, call_counts=counts,
                fixed_read_identical=identical, inrun_reference=reference)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    run = sub.add_parser('launch'); run.add_argument('--out', required=True); run.add_argument('--smoke', action='store_true')
    one = sub.add_parser('worker')
    for name in ('--condition', '--out', '--out-root'):
        one.add_argument(name, required=True)
    one.add_argument('--run', type=int, required=True); one.add_argument('--parent-pid', type=int, required=True)
    one.add_argument('--parent-created', type=float, required=True); one.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    launch(args) if args.mode == 'launch' else worker(args)


if __name__ == '__main__':
    main()
