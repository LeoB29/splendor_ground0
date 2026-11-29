"""Exact read-only provenance repair for the frozen third-recovery acceptance.

No historical allowlist or write guard changes. The two omitted reservation
roots are usable only through descriptors already bound by the original freeze.
This is not a replacement for any full stopped-archive integrity check.
"""
from copy import deepcopy
import hashlib
from pathlib import Path
import re

from tools.splendorust_live4096_resume3_20261123 import common as c
from tools.splendorust_future_pause_20261122.receipts import safe_path, _descriptor

ROOT = c.ROOT
MAIN_FREEZE_PATH = 'outputs/splendorust_live4096_resume3_20261123_01/freeze.json'
MAIN_FREEZE_SHA = 'ce251bc810de55ac1990fa84369606f728a058e1db6524e89707875dd2d58cf7'
INITIAL_PREFIX = 'outputs/splendorust_live4096_20261120_01/reserved/initials/main/'
STATISTICS_PATH = 'outputs/splendorust_live4096_preparation_20261120_01/statistics/stats01.json'
_CONTEXT = None


def _stamp(path):
    info = path.stat()
    return (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino)


def _verified_bytes(item, boundary, *, limit=None, retain=False):
    _descriptor(item)
    boundary()
    path = safe_path(ROOT, item['path'])
    before = _stamp(path)
    c.require(before[0] == item['bytes'] and (limit is None or item['bytes'] <= limit),
              'Exact bounded retained evidence length')
    digest = hashlib.sha256()
    blocks = [] if retain else None
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(c.MiB), b''):
            boundary()
            digest.update(block)
            if retain:
                blocks.append(block)
    boundary()
    c.require(safe_path(ROOT, item['path']) == path and _stamp(path) == before and
              digest.hexdigest() == item['sha256'],
              'Stable exact retained evidence bytes: ' + item['path'])
    return (b''.join(blocks) if retain else None), before


def _context(plan, boundary):
    global _CONTEXT
    freeze_path = safe_path(ROOT, MAIN_FREEZE_PATH)
    key = (str(ROOT), MAIN_FREEZE_PATH, MAIN_FREEZE_SHA)
    if _CONTEXT is None or _CONTEXT['key'] != key:
        freeze_item = dict(path=MAIN_FREEZE_PATH, bytes=freeze_path.stat().st_size,
                           sha256=MAIN_FREEZE_SHA)
        raw, freeze_stamp = _verified_bytes(freeze_item, boundary, limit=4*c.MiB, retain=True)
        frozen = c.decode_bytes(raw)
        c.require(c.digest(plan) == c.digest(frozen), 'Exact original third-recovery plan')
        initials_item = frozen['initials']
        statistics = frozen['statistical_qualification']
        c.require(initials_item in frozen['inputs'] and statistics in frozen['inputs'],
                  'Reservation inventory and statistics preexist in original frozen inputs')
        _descriptor(statistics)
        c.require(statistics['path'] == STATISTICS_PATH, 'Exact omitted statistical qualification')
        raw, initials_stamp = _verified_bytes(initials_item, boundary, limit=4*c.MiB, retain=True)
        initials = c.decode_bytes(raw)
        approved = {}
        for name, row in initials['snapshots'].items():
            boundary()
            if not name.startswith('main:'):
                continue
            c.require(re.fullmatch(r'main:(0|[1-9][0-9]*)', name) is not None,
                      'Canonical original main pair identity')
            pair = int(name.split(':')[1])
            item = row['artifact']
            _descriptor(item)
            c.require(0 <= pair < 1800 and item['path'] == INITIAL_PREFIX+f'p{pair:04d}.json.gz',
                      'Exact original reserved main snapshot pathname')
            c.require(item['path'] not in approved, 'Unique frozen initial descriptor')
            approved[item['path']] = deepcopy(item)
        c.require(len(approved) == 1800, 'Complete original main setup inventory')
        approved[statistics['path']] = deepcopy(statistics)
        _CONTEXT = dict(key=key, plan_digest=c.digest(frozen), approved=approved,
                        freeze_stamp=freeze_stamp, initials=deepcopy(initials_item),
                        initials_stamp=initials_stamp)
    context = _CONTEXT
    boundary()
    c.require(c.digest(plan) == context['plan_digest'], 'Original plan cannot change after authentication')
    c.require(_stamp(freeze_path) == context['freeze_stamp'] and
              _stamp(safe_path(ROOT, context['initials']['path'])) == context['initials_stamp'],
              'Authenticated frozen provenance inputs remain unchanged')
    return context


def validate_external_obligation(item, plan, boundary=lambda: None):
    """Verify an obligation outside the three complete historical archives.

    ``plan`` must be the original ce251... resume3 plan, not a recovery wrapper.
    Existing read-only evidence routes remain valid. The omitted reservation
    snapshots/statistics require exact original frozen descriptors; siblings,
    arbitrary frozen sources, traversal and linked paths are never admitted.
    """
    _descriptor(item)
    context = _context(plan, boundary)
    path = safe_path(ROOT, item['path'])
    if c.allowed_evidence(path):
        binding = 'existing_read_only_evidence_route'
    else:
        c.require(context['approved'].get(item['path']) == item,
                  'Exact original frozen initial or statistics descriptor required')
        binding = ('original_frozen_statistics' if item['path'] == STATISTICS_PATH
                   else 'original_frozen_main_initial')
    _verified_bytes(item, boundary)
    return dict(status='passed', binding=binding, artifact=deepcopy(item))
