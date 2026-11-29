"""Exact external environment bindings for future runs, never archive reuse.

Only this machine's existing Anaconda installation and exact conhost executable
are allowed. The caller supplies expected descriptors from an authenticated
plan. A manifest is not its own authority. Every call rehashes all external files.
"""
from pathlib import Path, PureWindowsPath
import hashlib
import os
import re
from . import receipts

SCHEMA = 'future_external_environment_v1'
ANACONDA_ROOT = 'C:/Users/leoba/anaconda3'
CONHOST = 'C:/Windows/System32/conhost.exe'
MAX_FILES = 4096
MAX_TOTAL_BYTES = 1024 * 1024 * 1024
MAX_FILE_BYTES = 512 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise ValueError('ENVIRONMENT: ' + message)


def external_path(value):
    require(isinstance(value, str) and value, 'Explicit external pathname')
    normalized = value.replace('\\', '/')
    require(re.match(r'^[A-Za-z]:/', normalized) is not None and
            ':' not in normalized[2:] and not any(ord(c) < 32 for c in normalized),
            'No relative, UNC, device or alternate-stream paths')
    parts = normalized[3:].split('/')
    receipts._path_parts('/'.join(parts))
    normalized = normalized[0].upper() + normalized[1:]
    require(normalized.casefold().startswith(ANACONDA_ROOT.casefold() + '/') or
            normalized.casefold() == CONHOST.casefold(), 'External path outside fixed allowlist')
    return normalized


def normalize_items(items):
    require(isinstance(items, list) and len(items) <= MAX_FILES, 'Bounded external inventory')
    result = []
    for item in items:
        require(isinstance(item, dict) and set(item) == {'path', 'bytes', 'sha256'} and
                type(item['bytes']) is int and 0 <= item['bytes'] <= MAX_FILE_BYTES and
                receipts._hash(item['sha256']), 'Exact bounded external descriptor')
        result.append(dict(item, path=external_path(item['path'])))
    require(len({item['path'].casefold() for item in result}) == len(result),
            'Duplicate or case-aliased external descriptor')
    require(sum(item['bytes'] for item in result) <= MAX_TOTAL_BYTES, 'Bounded total external bytes')
    return sorted(result, key=lambda item: item['path'].casefold())


def partition(items):
    """Keep all contained bindings intact; canonicalize only allowed absolutes."""
    require(isinstance(items, list) and len(items) <= receipts.MAX_BINDINGS, 'Bounded source inventory')
    contained, external = [], []
    for item in items:
        require(isinstance(item, dict) and isinstance(item.get('path'), str), 'Source descriptor')
        if PureWindowsPath(item['path']).is_absolute() or ':' in item['path']:
            external.append(item)
        else:
            receipts._descriptor(item)
            contained.append(item)
    receipts._items(contained)
    return contained, normalize_items(external)


def _external_file(item):
    value = external_path(item['path'])
    path = Path(value)
    require(path.is_absolute(), 'Native absolute Windows pathname required')
    for ancestor in reversed([path, *path.parents]):
        receipts._not_link(ancestor)
    require(path.is_file(), 'Regular existing external file required')
    return path


def _hash_external(items, boundary):
    count = 0
    for item in items:
        boundary()
        path = _external_file(item)
        before = path.stat()
        require(before.st_size == item['bytes'], 'External size changed: ' + item['path'])
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                boundary()
                h.update(chunk)
        after = path.stat()
        require((before.st_size, before.st_mtime_ns, before.st_ino) ==
                (after.st_size, after.st_mtime_ns, after.st_ino), 'External file changed while hashing')
        require(h.hexdigest() == item['sha256'], 'External bytes changed: ' + item['path'])
        count += after.st_size
    boundary()
    return dict(files=len(items), bytes=count, external_files_rehashed=True,
                historical_raw_archive_rehashed=False)


def _manifest(expected_items, authority, checker_source):
    items = normalize_items(expected_items)
    receipts._items(authority)
    require(authority, 'Nonempty trusted source authority')
    receipts._descriptor(checker_source)
    return dict(schema=SCHEMA, allowlist=dict(anaconda_root=ANACONDA_ROOT, conhost=CONHOST),
                authority=authority, checker_source=checker_source, items=items,
                inventory_sha256=receipts.digest(items))


def _verify_sources(root, authority, checker_source, boundary):
    # The descriptor must name this actual implementation, not a replacement checker.
    receipts.verify_artifact(root, checker_source)
    require(receipts.safe_path(root, checker_source['path']).resolve() == Path(__file__).resolve(),
            'Exact environment checker source')
    for item in authority:
        boundary()
        receipts.verify_artifact(root, item)
    boundary()


def write_manifest(root, relativepath, expected_items, *, authority, checker_source, boundary=lambda: None):
    """Write once after authenticating sources and every expected environment file."""
    manifest = _manifest(expected_items, authority, checker_source)
    _verify_sources(root, authority, checker_source, boundary)
    _hash_external(manifest['items'], boundary)
    path = receipts.safe_path(root, relativepath, existing=False)
    with path.open('xb') as stream:
        stream.write((receipts.canonical(manifest) + '\n').encode('utf-8'))
        stream.flush()
        os.fsync(stream.fileno())
    boundary()
    return receipts.artifact(root, relativepath)


def verify_environment(root, manifest_item, *, expected_items, authority, checker_source, boundary=lambda: None):
    expected = _manifest(expected_items, authority, checker_source)
    boundary()
    actual = receipts._read(root, manifest_item)
    require(actual == expected, 'Manifest differs from independently trusted plan inventory')
    _verify_sources(root, authority, checker_source, boundary)
    result = _hash_external(expected['items'], boundary)
    return dict(status='passed_external_environment', manifest=manifest_item,
                inventory_sha256=expected['inventory_sha256'], **result)
