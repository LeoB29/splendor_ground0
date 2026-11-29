"""Bounded, read-only preservation inventory for the interrupted original attempt."""
from __future__ import annotations
import argparse
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / 'outputs/splendorust_live4096_resume_20261121_01'
DEST = ROOT / 'outputs/splendorust_live4096_pause_resume_preparation_20261122_01/preservation'
EXPECTED_FREEZE = '3f92822b88dae527fd08ff10626a4b0d276509c1c0136819774d12fee2863d66'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path, boundary=lambda: None):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            boundary()
            h.update(chunk)
    return h.hexdigest()


def snapshot():
    import psutil
    started = time.monotonic()
    process = psutil.Process()
    process.cpu_affinity([10])
    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    def boundary():
        check(time.monotonic() - started < 3*3600, 'Preservation inventory three-hour bound')
        check(process.memory_info().rss < 2 * 1024**3, 'Preservation inventory 2GiB RSS bound')
        check(time.time() < 1795218401.973923 + 691200, 'Original overall deadline')
    DEST.mkdir(parents=True, exist_ok=True)
    destination = DEST / 'inventory.jsonl.gz'
    check(not destination.exists(), 'Preservation inventory is single-use')
    check(file_sha(ORIGINAL / 'freeze.json', boundary) == EXPECTED_FREEZE, 'Exact original freeze')
    observed = {}
    total = 0
    with destination.open('xb') as physical:
        with gzip.GzipFile(filename='', mode='wb', fileobj=physical, mtime=0) as stream:
            for parent, dirs, files in os.walk(ORIGINAL):
                dirs.sort()
                for name in sorted(files):
                    boundary()
                    path = Path(parent) / name
                    check(not path.is_symlink(), 'No aliased original evidence')
                    before = path.stat()
                    row = dict(path=path.relative_to(ROOT).as_posix(), bytes=before.st_size,
                               mtime_ns=before.st_mtime_ns, sha256=file_sha(path, boundary))
                    after = path.stat()
                    check((after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns),
                          'Original evidence changed during hashing')
                    observed[row['path']] = (row['bytes'], row['mtime_ns'])
                    total += row['bytes']
                    stream.write((json.dumps(row, sort_keys=True) + '\n').encode())
                    if len(observed) % 5000 == 0:
                        print(f'Preservation: {len(observed)} files, {total} bytes', flush=True)
        physical.flush()
        os.fsync(physical.fileno())
    current = {}
    for parent, dirs, files in os.walk(ORIGINAL):
        for name in files:
            boundary()
            path = Path(parent) / name
            stat = path.stat()
            current[path.relative_to(ROOT).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    check(current == observed, 'No original addition, deletion or metadata change during inventory')
    result = dict(status='passed', original_output=ORIGINAL.relative_to(ROOT).as_posix(),
                  original_freeze_sha256=EXPECTED_FREEZE, files=len(observed), physical_bytes=total,
                  inventory=dict(path=destination.relative_to(ROOT).as_posix(), bytes=destination.stat().st_size,
                                 sha256=file_sha(destination, boundary)),
                  elapsed_seconds=time.monotonic()-started, no_original_writes=True,
                  models_run=0, games_run=0,
                  observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    with (DEST / 'result.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    return result


def verify_inventory(manifest, boundary=lambda: None):
    """Recheck all original bytes and the complete path set without modifying them."""
    expected = set()
    with gzip.open(manifest, 'rt', encoding='utf-8') as stream:
        for line in stream:
            boundary()
            row = json.loads(line)
            path = (ROOT / row['path']).resolve()
            check(path.is_relative_to(ORIGINAL.resolve()), 'Manifest remains within original output')
            check(row['path'] not in expected, 'No duplicate inventory path')
            expected.add(row['path'])
            check(path.stat().st_size == row['bytes'] and file_sha(path, boundary) == row['sha256'],
                  'Original evidence bytes changed: ' + row['path'])
    actual = {p.relative_to(ROOT).as_posix() for p in ORIGINAL.rglob('*') if p.is_file()}
    check(actual == expected, 'Exact preserved original inventory')
    return dict(status='passed', files=len(expected), models_run=0, games_run=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.parse_args()
    try:
        print(json.dumps(snapshot(), indent=2))
    except BaseException as exc:
        DEST.mkdir(parents=True, exist_ok=True)
        target = DEST / 'failure.json'
        if not target.exists():
            with target.open('x', encoding='utf-8') as stream:
                json.dump(dict(status='failed', error=repr(exc), originals_modified=False), stream, indent=2)
        raise
