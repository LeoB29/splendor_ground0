"""A0 site-level counterexamples: the A0 helpers must behave exactly like the frozen ones.

Every case runs the frozen helper and its A0 equivalent on the same file and requires the
same outcome: the same value, or the same exception type and message.
Synthetic files live in pytest's temporary folder (inside the run's output root); saved R2
files are only read.
"""
import gzip
import json
import os
import subprocess
from pathlib import Path

import pytest

from tools.splendorust_checks_v2_20261205 import placement, reads
from tools.splendorust_cycle2_live_recovery_20261201 import common as c, shared_records as sr

FROZEN_READ = c.read                    # captured before any binding
FROZEN_READ_BOUND = sr._read_bound
CAP = reads.CAP
R2 = reads.ROOT / 'outputs/splendorust_cycle2_preparation_20261125_01/live_recovery_20261201/live_r02/cells'


def a0_read(path):
    return reads.read(c, path)


def a0_read_bound(item, boundary=lambda: None):
    return reads.read_bound_record(c, sr, item, boundary)


def frozen_read_bound(item, boundary=lambda: None):
    return FROZEN_READ_BOUND(item, boundary)


def outcome(fn, *args):
    try:
        return ('ok', fn(*args))
    except Exception as error:          # the comparison is the point
        return ('error', type(error).__name__, str(error))


def same(frozen_fn, a0_fn, *args):
    expected, got = outcome(frozen_fn, *args), outcome(a0_fn, *args)
    assert got == expected
    return expected


@pytest.fixture(autouse=True)
def frozen_helpers_untouched():
    assert c.read is FROZEN_READ and sr._read_bound is FROZEN_READ_BOUND
    yield
    assert c.read is FROZEN_READ and sr._read_bound is FROZEN_READ_BOUND


# ------------------------------------------------------------------ read_capped is stream.read(limit)
SIZES = [0, 1, 2, 100, 65535, 65536, 65537, 2 ** 20 - 1, 2 ** 20, 2 ** 20 + 1, 3 * 2 ** 20 + 5]


@pytest.mark.parametrize('size', SIZES)
def test_read_capped_returns_exactly_one_large_read(tmp_path, size):
    data = os.urandom(size)
    plain, packed = tmp_path / 'f.bin', tmp_path / 'f.gz'
    plain.write_bytes(data); packed.write_bytes(gzip.compress(data, mtime=0))
    for limit in sorted({1, 2, 1000, max(size - 1, 1), max(size, 1), size + 1, size + 2, 2 ** 20 + 1}):
        for hint in (None, 0, size, size // 2, size * 2 + 7):
            with plain.open('rb') as s:
                expected = s.read(limit)
            with plain.open('rb') as s:
                assert reads.read_capped(s, limit, hint) == expected
            with gzip.open(packed, 'rb') as s:
                expected = s.read(limit)
            with gzip.open(packed, 'rb') as s:
                assert reads.read_capped(s, limit, hint) == expected


def test_read_capped_rejects_bad_limit():
    for limit in (0, -1, 1.5, None):
        with pytest.raises(reads.A0Error):
            reads.read_capped(None, limit)


# ------------------------------------------------------------------ read(path)
CASES = {
    'object.json': b'{"a":1,"b":[1,2,3],"c":"x"}',
    'nested.json': json.dumps({'k%d' % i: list(range(i)) for i in range(300)}).encode(),
    'invalid.json': b'{"a":1,',
    'duplicate.json': b'{"a":1,"a":2}',
    'nan.json': b'{"a":NaN}',
    'empty.json': b'',
    'one.json': b'7',
    'unicode.json': '{"é":"☃"}'.encode(),
    'trailing.json': b'{"a":1} x',
}


@pytest.mark.parametrize('name', sorted(CASES))
@pytest.mark.parametrize('packed', [False, True])
def test_read_same_outcome_as_frozen(tmp_path, name, packed):
    path = tmp_path / name
    data = CASES[name]
    path.write_bytes(gzip.compress(data, mtime=0) if packed else data)
    same(FROZEN_READ, a0_read, path)


def test_read_missing_file_fails_the_same(tmp_path):
    kind = same(FROZEN_READ, a0_read, tmp_path / 'absent.json')
    assert kind[0] == 'error'


def _cap_json(n):
    return b'"' + b'a' * (n - 2) + b'"'


def test_read_exactly_cap_reads_and_cap_plus_one_fails(tmp_path):
    exact, over = tmp_path / 'cap.json', tmp_path / 'over.json'
    exact.write_bytes(_cap_json(CAP)); over.write_bytes(_cap_json(CAP + 1))
    ok = same(FROZEN_READ, a0_read, exact)
    assert ok[0] == 'ok' and len(ok[1]) == CAP - 2
    del ok
    failed = same(FROZEN_READ, a0_read, over)
    assert failed[0] == 'error' and 'Bounded exact JSON bytes' in failed[2]


def test_read_gzip_exactly_cap_reads_and_cap_plus_one_fails(tmp_path):
    exact, over = tmp_path / 'cap.json.gz', tmp_path / 'over.json.gz'
    exact.write_bytes(gzip.compress(_cap_json(CAP), compresslevel=1, mtime=0))
    over.write_bytes(gzip.compress(_cap_json(CAP + 1), compresslevel=1, mtime=0))
    ok = same(FROZEN_READ, a0_read, exact)
    assert ok[0] == 'ok' and len(ok[1]) == CAP - 2
    del ok
    failed = same(FROZEN_READ, a0_read, over)
    assert failed[0] == 'error' and 'Bounded exact JSON bytes' in failed[2]


def test_read_through_a_junction_fails_the_same(tmp_path):
    target = tmp_path / 'target'; target.mkdir()
    (target / 'f.json').write_bytes(b'{"a":1}')
    link = tmp_path / 'link'
    subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(target)], check=True, capture_output=True)
    failed = same(FROZEN_READ, a0_read, link / 'f.json')
    assert failed[0] == 'error' and 'reparse point' in failed[2]


# ------------------------------------------------------------------ shared_records._read_bound
def test_read_bound_plain_and_gzip_same(tmp_path):
    value = {'x': list(range(1000)), 'y': 'z' * 5000}
    plain, packed = tmp_path / 'r.json', tmp_path / 'r.json.gz'
    plain.write_bytes(c.canonical(value).encode()); packed.write_bytes(gzip.compress(plain.read_bytes(), mtime=0))
    for path in (plain, packed):
        ok = same(frozen_read_bound, a0_read_bound, c.artifact(path))
        assert ok[0] == 'ok' and ok[1][0] == value


def test_read_bound_exactly_cap_reads(tmp_path):
    path = tmp_path / 'cap.json'
    path.write_bytes(_cap_json(CAP))
    ok = same(frozen_read_bound, a0_read_bound, c.artifact(path))
    assert ok[0] == 'ok' and len(ok[1][1]) == CAP


def test_read_bound_over_cap_fails(tmp_path):
    path = tmp_path / 'over.json'
    path.write_bytes(_cap_json(CAP + 1))
    item = c.artifact(path)
    failed = same(frozen_read_bound, a0_read_bound, item)
    assert failed[0] == 'error' and 'Bounded retained JSON artifact' in failed[2]
    # a descriptor that understates the size of a file over the cap also fails
    item = dict(item, bytes=CAP)
    failed = same(frozen_read_bound, a0_read_bound, item)
    assert failed[0] == 'error' and 'Changed retained shared-record input' in failed[2]


def test_read_bound_gzip_over_cap_fails(tmp_path):
    path = tmp_path / 'over.json.gz'
    path.write_bytes(gzip.compress(_cap_json(CAP + 1), compresslevel=1, mtime=0))
    failed = same(frozen_read_bound, a0_read_bound, c.artifact(path))
    assert failed[0] == 'error' and 'Bounded exact JSON bytes' in failed[2]


@pytest.mark.parametrize('change', ['same_size', 'appended', 'truncated'])
def test_read_bound_file_changed_after_descriptor_fails(tmp_path, change):
    path = tmp_path / 'r.json'
    path.write_bytes(b'{"a":12345}')
    item = c.artifact(path)
    path.write_bytes({'same_size': b'{"a":12346}', 'appended': b'{"a":12345} ', 'truncated': b'{"a":1234}'}[change])
    failed = same(frozen_read_bound, a0_read_bound, item)
    assert failed[0] == 'error' and 'Changed retained shared-record input' in failed[2]


@pytest.mark.parametrize('fake_size', [0, 1, 7, 10 ** 9])
def test_wrong_size_hint_never_changes_the_bytes(tmp_path, monkeypatch, fake_size):
    """A stale or wrong descriptor size (a file that changed after open) only changes call sizes."""
    path = tmp_path / 'r.json'
    path.write_bytes(c.canonical({'v': list(range(5000))}).encode())
    item = c.artifact(path)
    expected_read, expected_bound = outcome(FROZEN_READ, path), outcome(frozen_read_bound, item)
    real = os.fstat

    class Fake:
        def __init__(self, info):
            self.info = info
        st_size = fake_size

        def __getattr__(self, name):
            return getattr(self.info, name)

    monkeypatch.setattr(reads.os, 'fstat', lambda fd: Fake(real(fd)))
    assert outcome(a0_read, path) == expected_read
    assert outcome(a0_read_bound, item) == expected_bound


# ------------------------------------------------------------------ saved R2 files, read only
def _r2_samples():
    cell = R2 / 'operational'
    config = json.loads((cell / 'config.json').read_bytes())
    game = cell / 'games' / config['specs'][0]['game_id']
    life = cell / 'epoch_0000' / 'lane_0' / 'live' / 'services' / 'life_0000'
    move = json.loads((game / 'moves' / '0000.json').read_bytes())
    files = [cell / 'config.json', cell / 'ready.json', game / 'game.json', game / 'moves' / '0000.json',
             reads.ROOT / move['source']['path'], life / 'actual_exit.json', life / 'shared_records.json',
             cell / 'epoch_0000' / 'capsule.json', cell / 'epoch_0000' / 'checkpoint.json',
             cell / 'epoch_0001' / 'coordinator_snapshot.json']
    links = sorted((life / 'links').iterdir())[:3]
    return files + links


def test_saved_r2_files_read_identically():
    for path in _r2_samples():
        result = same(FROZEN_READ, a0_read, path)
        assert result[0] == 'ok', path


def test_saved_r2_shared_records_read_identically():
    life = R2 / 'operational' / 'epoch_0000' / 'lane_0' / 'live' / 'services' / 'life_0000'
    manifest_item = c.artifact(life / 'shared_records.json')
    manifest = same(frozen_read_bound, a0_read_bound, manifest_item)[1][0]
    items = [manifest[k] for k in ('initialization', 'service_exit', 'forensic_summary') if k in manifest]
    links = manifest['links'][:5]
    for item in items + links:
        ok = same(frozen_read_bound, a0_read_bound, item)
        assert ok[0] == 'ok'
        link = ok[1][0]
        for key in ('source', 'input'):
            if isinstance(link, dict) and key in link:
                assert same(frozen_read_bound, a0_read_bound, link[key])[0] == 'ok'


# ------------------------------------------------------------------ binding
def test_bind_installs_and_unbinds():
    binding = reads.bind_r2()
    try:
        assert c.read.__name__ == 'a0_read' and sr._read_bound.__name__ == 'a0_read_bound'
        with pytest.raises(reads.A0Error):
            reads.bind_r2()
    finally:
        binding.unbind()
    assert c.read is FROZEN_READ and sr._read_bound is FROZEN_READ_BOUND


def test_bind_refuses_changed_frozen_file():
    wrong = dict(reads.PINNED, **{'common.py': '0' * 64})
    with pytest.raises(reads.A0Error):
        reads.bind_r2(wrong)
    assert c.read is FROZEN_READ


# ------------------------------------------------------------------ placement
def test_performance_cores_found_and_efficiency_cores_refused():
    import psutil
    cpus = placement.performance_cpus()
    assert cpus and set(placement.performance_cores()) <= set(cpus)
    others = sorted(set(range(psutil.cpu_count())) - set(cpus))
    before = psutil.Process().cpu_affinity()
    try:
        if others:
            with pytest.raises(placement.PlacementError):
                placement.pin([others[0]], psutil)
        assert placement.pin([cpus[0]], psutil) == [cpus[0]]
    finally:
        psutil.Process().cpu_affinity(before)
