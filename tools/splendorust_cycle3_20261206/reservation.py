"""Cycle-3 seed reservation: collection and live setups, checked against every registered seed (design 3.2).

Modelled on tools/splendorust_cycle2_20261125/reservation.py and its frozen scanner
tools/splendorust_live4096_resume3_20261123/schedule.py (REGISTERED_GLOBS, registered_files, scan_registered),
which are reused unchanged. Differences from cycle 2:
- domains: collection 'splendorust_cycle3_collection_20261206_v1' (collector schedule.py), live
  'splendorust_cycle3_live_20261206_v1'; live reference cycle2_r0, candidates cycle3_r0/cycle3_r1;
- the scan includes cycle 2's roots and excludes only cycle 3's own new roots (PREP3, its cycle folder, GAMES3);
- binding.json is written here, by a parent that observed the scan process's actual exit code (cycle 2 had no
  writer for it).

Two processes; neither plays a game or loads a model:
  scan     python -B -m tools.splendorust_cycle3_20261206.reservation scan
           writes PREP3/reservation01/seed_registry.json, live_pair_schedule.json and reservation.json. A collision
           is preserved in seed_registry.json (status 'failed') and the process exits nonzero; never redrawn.
  reserve  python -B -m tools.splendorust_cycle3_20261206.reservation reserve
           starts `scan` as a separate process, waits, writes observed_scan_exit.json with the actual exit code and,
           only for exit 0 and consistent files, binding.json.

binding.json (schema cycle2_seed_registry_binding_v1, exactly cycle 2's key set; read by the collector's
preparation.py), field by field:
  schema                            constant 'cycle2_seed_registry_binding_v1'
  status                            'passed' (a binding is written only for a passed scan)
  observed_scan_exit_code           returncode of the scan child as observed by this parent (Popen.wait), never
                                    reported by the scan itself; must be 0
  registry                          descriptor of seed_registry.json, taken after the child exited
  scanner_source                    descriptor of this module (preparation.py re-verifies its bytes)
  targets                           every collection, engineering and live seed, decimal strings sorted numerically
  target_count                      len(targets)
  target_sha256                     digest(targets): sha256 of canonical JSON (equal to the collector's digest)
  collection_specifications_sha256  digest(schedule.build()['specifications'] + schedule.engineering())
"""
import hashlib
from pathlib import Path
import subprocess
import sys
import time

from . import common as c
from tools.splendorust_cycle3_collection_20261206 import schedule as collection
from tools.splendorust_live4096_resume3_20261123 import common as scanner_common
from tools.splendorust_live4096_resume3_20261123.schedule import REGISTERED_GLOBS, registered_files, scan_registered

LIVE_DOMAIN = 'splendorust_cycle3_live_20261206_v1'
COLLECTION_DOMAIN = 'splendorust_cycle3_collection_20261206_v1'
REFERENCE = 'cycle2_r0'
CANDIDATES = ('cycle3_r0', 'cycle3_r1')
LIVE_COUNTS = (('operational', 4), ('main', 1800))
GAMES3 = 'outputs/splendorust_cycle3_collection_20261206_01'
BINDING_SCHEMA = 'cycle2_seed_registry_binding_v1'
SCAN_BOUND_SECONDS = 3600
SOURCE = Path(__file__)
MODULE = 'tools.splendorust_cycle3_20261206.reservation'


def folder():
    return c.PREP / 'reservation01'


def excluded_roots():
    """Cycle 3's own new roots only; cycle 2's roots are scanned."""
    return (c.OUT, c.PREP, c.ROOT / GAMES3)


def live_pairs():
    result = []
    for stage, count in LIVE_COUNTS:
        for index in range(count):
            seed = str(int.from_bytes(hashlib.sha256(f'{LIVE_DOMAIN}|{stage}|{index}'.encode()).digest(), 'big'))
            result.append(dict(stage=stage, pair_index=index, candidate=CANDIDATES[index % 2], seed_decimal=seed,
                               game_ids=[f'{stage}_{index:04d}_s0', f'{stage}_{index:04d}_s1'],
                               candidate_seats=[0, 1], reference=REFERENCE,
                               block=index // 200 if stage == 'main' else None))
    return result


def collection_specs():
    c.require(collection.DOMAIN == COLLECTION_DOMAIN, 'Cycle-3 collection seed domain')
    return collection.build()['specifications'] + collection.engineering()


def targets():
    specs, pairs = collection_specs(), live_pairs()
    found = {int(x['seed_decimal']) for x in specs + pairs}
    c.require(len(found) == len(specs) + len(pairs), 'No collision between collection, engineering and live seeds')
    return specs, pairs, found


def target_strings(found):
    return [str(x) for x in sorted(found)]


def scan_registry(found, boundary=lambda: None):
    """Every registered JSON under outputs/ except cycle 3's own roots, scanned by the frozen scanner."""
    c.require(scanner_common.ROOT == c.ROOT, 'Scanner and publisher share one workspace')
    begun = time.monotonic()
    checked, collisions, excluded, fallbacks = [], [], [], []
    roots = excluded_roots()
    for name in registered_files(boundary):
        boundary()
        path = c.ROOT / name
        if any(path.is_relative_to(root) for root in roots):
            excluded.append(name)
            continue
        hit, item, fallback = scan_registered(path, found, boundary)
        checked.append(item)
        if hit:
            collisions.append(name)
        if fallback:
            fallbacks.append(name)
    return dict(status='passed' if not collisions else 'failed', checked=checked, collisions=collisions,
                own_outputs_excluded=excluded, unicode_semantic_fallbacks=fallbacks, target_count=len(found),
                elapsed_seconds=time.monotonic() - begun, skipped_oversized=[],
                excluded_roots=[r.relative_to(c.ROOT).as_posix() for r in roots],
                registered_globs=list(REGISTERED_GLOBS), discovery='python_scandir_basename_globs_no_hidden_no_links_v1',
                domains=dict(collection=COLLECTION_DOMAIN, live=LIVE_DOMAIN),
                scope='Every discovered registered manifest/schedule/seed_registry/reserved_panel/freeze/selection/reservation JSON; not unregistered raw logs',
                new_models=0, new_games=0)


def scan():
    """Child process: the complete scan and the three reservation records. Raises on any collision."""
    begun = time.monotonic()
    root = folder()
    c.require(not root.exists(), 'Unique preserved setup reservation')

    def boundary():
        c.require(time.monotonic() - begun < SCAN_BOUND_SECONDS, 'One-hour complete seed registry scan bound')
    specs, pairs, found = targets()
    registry = scan_registry(found, boundary)
    receipt = c.publish(root / 'seed_registry.json', registry)
    c.require(not registry['collisions'], 'Seed collision preserved; never redraw')
    schedule = c.publish(root / 'live_pair_schedule.json',
                         dict(schema='cycle2_live_pairs_v1', domain=LIVE_DOMAIN, pairs=pairs))
    return c.publish(root / 'reservation.json', dict(status='reserved', seed_registry=receipt, live_pairs=schedule,
                                                     collection_specifications_sha256=c.digest(specs),
                                                     new_models=0, new_games=0))


def scan_command():
    return [sys.executable, '-B', '-m', MODULE, 'scan']


def observe_scan(command=None, *, timeout=SCAN_BOUND_SECONDS + 600):
    """Parent: run the scan as a separate process and observe its actual exit code."""
    command = scan_command() if command is None else list(command)
    unix_start, mono_start = time.time(), time.monotonic()
    process = subprocess.Popen(command, cwd=c.ROOT, stdin=subprocess.DEVNULL)
    try:
        code = process.wait(timeout=timeout)
    except BaseException:
        process.kill()
        process.wait()
        raise
    return dict(schema='cycle3_observed_scan_exit_v1', command=command, pid=process.pid, actual_exit_code=code,
                unix_start=unix_start, unix_end=time.time(), monotonic_start=mono_start, monotonic_end=time.monotonic())


def bind(observed):
    """Parent: write binding.json only for an observed exit 0 and mutually consistent reservation records."""
    root = folder()
    exit_item = c.publish(root / 'observed_scan_exit.json', observed)
    code = observed['actual_exit_code']
    c.require(type(code) is int and code == 0, 'Observed scan exit code zero')
    specs, pairs, found = targets()
    c.require(all((root / name).is_file() for name in ('reservation.json', 'seed_registry.json', 'live_pair_schedule.json')),
              'Complete reservation records')
    reservation = c.read(root / 'reservation.json')
    registry_item, schedule_item = c.artifact(root / 'seed_registry.json'), c.artifact(root / 'live_pair_schedule.json')
    registry, schedule = c.read(root / 'seed_registry.json'), c.read(root / 'live_pair_schedule.json')
    c.require(reservation['status'] == 'reserved' and reservation['seed_registry'] == registry_item
              and reservation['live_pairs'] == schedule_item
              and reservation['collection_specifications_sha256'] == c.digest(specs), 'Exact reservation records')
    c.require(registry['status'] == 'passed' and registry['collisions'] == [] and registry['skipped_oversized'] == []
              and registry['target_count'] == len(found), 'Passed complete registry scan')
    c.require(schedule == dict(schema='cycle2_live_pairs_v1', domain=LIVE_DOMAIN, pairs=pairs), 'Exact live pair schedule')
    values = target_strings(found)
    binding = dict(schema=BINDING_SCHEMA, status='passed', observed_scan_exit_code=code, registry=registry_item,
                   scanner_source=c.artifact(SOURCE), targets=values, target_count=len(values),
                   target_sha256=c.digest(values), collection_specifications_sha256=c.digest(specs))
    item = c.publish(root / 'binding.json', binding)
    return dict(binding=item, observed_scan_exit=exit_item)


def reserve():
    root = folder()
    c.require(not root.exists(), 'Unique preserved setup reservation')
    return bind(observe_scan())


def main(argv):
    if argv in (['scan'], ['reserve']):
        from tools import future_training_rules_20261021 as guard
        guard.verify_runtime_sources()  # AGENTS.md: every new process checks the corrected-rules sources
    if argv == ['scan']:
        print(c.canonical(scan()))
        return 0
    if argv == ['reserve']:
        print(c.canonical(reserve()))
        return 0
    print('usage: python -B -m ' + MODULE + ' scan|reserve', file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
