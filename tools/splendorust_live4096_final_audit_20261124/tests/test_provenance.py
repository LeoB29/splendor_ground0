"""Small saved-only regression cases; no models or stopped-archive byte scan."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from tools.splendorust_live4096_final_audit_20261124 import provenance as p


def write(root, relative, data):
    path = root/relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return dict(path=relative, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def document(root, relative, value):
    return write(root, relative, (p.c.canonical(value)+'\n').encode())


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setattr(p, 'ROOT', tmp_path)
    monkeypatch.setattr(p, '_CONTEXT', None)
    monkeypatch.setattr(p.c, 'allowed_evidence', lambda path: path.is_relative_to(tmp_path/'allowed'))
    snapshot = write(tmp_path, p.INITIAL_PREFIX+'p0472.json.gz', b'original snapshot')
    snapshots = {f'main:{i}': dict(artifact=dict(snapshot, path=p.INITIAL_PREFIX+f'p{i:04d}.json.gz'))
                 for i in range(1800)}
    initials = document(tmp_path, 'allowed/initials.json', dict(snapshots=snapshots))
    statistics = document(tmp_path, p.STATISTICS_PATH, dict(status='passed'))
    plan = dict(initials=initials, statistical_qualification=statistics, inputs=[initials, statistics])
    freeze = document(tmp_path, p.MAIN_FREEZE_PATH, plan)
    monkeypatch.setattr(p, 'MAIN_FREEZE_SHA', freeze['sha256'])
    return tmp_path, plan, snapshot, statistics


def test_exact_frozen_setup_and_statistics(case):
    root, plan, snapshot, statistics = case
    calls = []
    assert p.validate_external_obligation(snapshot, plan, lambda: calls.append(1))['binding'] == 'original_frozen_main_initial'
    assert p.validate_external_obligation(statistics, plan)['binding'] == 'original_frozen_statistics'
    assert calls


def test_existing_allowed_route_still_hashes_bytes(case):
    root, plan, _, _ = case
    item = write(root, 'allowed/proof.json', b'old valid route')
    assert p.validate_external_obligation(item, plan)['binding'] == 'existing_read_only_evidence_route'
    (root/item['path']).write_bytes(b'X'*item['bytes'])
    with pytest.raises(ValueError):
        p.validate_external_obligation(item, plan)


@pytest.mark.parametrize('change', ['sha', 'size', 'extra_key', 'bool_size', 'same_size_bytes', 'missing',
                                   'unbound_sibling', 'sibling_root', 'arbitrary_frozen_input'])
def test_changed_or_unbound_obligation_rejected(case, change):
    root, plan, snapshot, _ = case
    item = deepcopy(snapshot)
    if change == 'sha': item['sha256'] = '0'*64
    if change == 'size': item['bytes'] += 1
    if change == 'extra_key': item['extra'] = 1
    if change == 'bool_size': item['bytes'] = True
    if change == 'same_size_bytes': (root/item['path']).write_bytes(b'X'*item['bytes'])
    if change == 'missing': (root/item['path']).unlink()
    if change == 'unbound_sibling': item = write(root, p.INITIAL_PREFIX+'p1800.json.gz', b'unbound')
    if change == 'sibling_root': item = write(root, p.INITIAL_PREFIX.replace('_01/', '_010/')+'p0472.json.gz', b'unbound')
    if change == 'arbitrary_frozen_input':
        item = write(root, 'outputs/unrelated/source.py', b'not an initial or statistic')
        plan['inputs'].append(item)
        freeze = document(root, p.MAIN_FREEZE_PATH, plan)
        p.MAIN_FREEZE_SHA = freeze['sha256']
    with pytest.raises((ValueError, FileNotFoundError)):
        p.validate_external_obligation(item, plan)


@pytest.mark.parametrize('path', ['../outside', '/absolute/file', 'C:/absolute/file',
    'allowed\\file', 'allowed/../file', 'allowed/./file', 'allowed//file', 'allowed/file:stream',
    'allowed/file.', 'allowed/file ', 'allowed/CON.txt', 'allowed/file\x00'])
def test_noncanonical_paths_rejected_before_read(case, path):
    _, plan, item, _ = case
    with pytest.raises(ValueError):
        p.validate_external_obligation(dict(item, path=path), plan)


@pytest.mark.parametrize('change', ['plan', 'freeze', 'initials', 'unbound_initials', 'unbound_statistics'])
def test_frozen_provenance_cannot_mutate(case, change):
    root, plan, item, _ = case
    if change.startswith('unbound_'):
        plan['inputs'].remove(plan['initials' if change == 'unbound_initials' else 'statistical_qualification'])
        freeze = document(root, p.MAIN_FREEZE_PATH, plan)
        p.MAIN_FREEZE_SHA = freeze['sha256']
    else:
        p.validate_external_obligation(item, plan)
        if change == 'plan': plan['extra'] = True
        if change == 'freeze': (root/p.MAIN_FREEZE_PATH).write_bytes(b'changed freeze')
        if change == 'initials': (root/plan['initials']['path']).write_bytes(b'changed initials')
    with pytest.raises(ValueError):
        p.validate_external_obligation(item, plan)


def test_linked_parent_rejected_even_when_descriptor_matches(case):
    root, plan, _, _ = case
    target = root/'actual'; target.mkdir()
    (target/'proof.json').write_bytes(b'linked proof')
    link = root/'allowed'/'linked'
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        # Windows junctions exercise the same reparse-point branch without
        # requiring symbolic-link privileges.
        import subprocess
        result = subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(target)], capture_output=True)
        assert result.returncode == 0, result.stderr
    item = dict(path='allowed/linked/proof.json', bytes=12, sha256=hashlib.sha256(b'linked proof').hexdigest())
    try:
        with pytest.raises(ValueError, match='symlink, junction'):
            p.validate_external_obligation(item, plan)
    finally:
        link.rmdir() if link.is_dir() and not link.is_symlink() else link.unlink()


def test_real_frozen_129_omitted_obligations_are_exact_bound_sources(monkeypatch):
    """Read only small metadata plus 307,058 bytes of selected source evidence."""
    monkeypatch.setattr(p, '_CONTEXT', None)
    plan = p.c.read(p.ROOT/p.MAIN_FREEZE_PATH)
    imported = p.c.read(p.c.resolve(plan['recovery']['inherited_audit']))
    descriptor = imported['archive_obligations']
    raw = (p.ROOT/descriptor['path']).read_bytes()
    assert len(raw) == descriptor['bytes'] and hashlib.sha256(raw).hexdigest() == descriptor['sha256']
    obligations = json.loads(raw)['artifacts']
    prefixes = tuple(x.relative_to(p.ROOT).as_posix()+'/' for x in
                     (p.c.OUT, p.c.PREP, *p.c.HISTORICAL_ROOTS))
    missing = [x for x in obligations if not x['path'].startswith(prefixes)]
    assert len(missing) == 129 and sum(x['bytes'] for x in missing) == 307058
    assert missing[0] == dict(path=p.INITIAL_PREFIX+'p0472.json.gz', bytes=699,
                             sha256='7999697a97d46cf6294028e56ced56b0b1ecaf3b81203ea92297d751d7fad29d')
    assert not any(p.c.allowed_evidence(p.c.resolve(x)) for x in missing)
    checks = [p.validate_external_obligation(x, plan) for x in missing]
    assert sum(x['binding'] == 'original_frozen_main_initial' for x in checks) == 128
    assert checks[-1]['binding'] == 'original_frozen_statistics'
