"""Shared new-cycle identities and exclusive, atomic evidence publication."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from tools.splendorust_future_pause_20261122.receipts import (
    safe_path, _path_parts, _not_link, _descriptor,
    artifact as _artifact, verify_artifact,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/splendorust_cycle2_20261125_01'
PREP = ROOT / 'outputs/splendorust_cycle2_preparation_20261125_01'
PLAN = OUT / 'plan.json'
ADOPTION = OUT / 'adoption.json'
STUDY = 'splendorust_cycle2_20261125_v1'
GiB = 1024 ** 3
IDENTITY = dict(
    ruleset_id='splendor_base_qualified_rules_20261018_v1',
    catalogue_sha256='db4776918e612eee5a6f2617719c85ec5f413d592bbab0a64058babc83a70312',
    turn_contract='atomic_prereveal_completed_turn_v1',
    origin='generated_under_declared_rules',
)
WEIGHTS = '1965afb0043dfb5a49d2e18aa3f4417c3d147331336af739b3c4051c69125aeb'
EXPORT = ROOT / ('outputs/splendorust_live4096_preparation_20261120_02/checkpoints/larger_r0/'
                 + WEIGHTS + '/checkpoint_manifest.json')
RESEARCH_PROFILE = ROOT / 'outputs/splendorust_live4096_preparation_20261120_02/profiles/larger_r0/research/legacy_p3_q512.json'
ANCHOR = ROOT / 'outputs/external_opponent_search_20261018_02/splendorust_model.pt'
ANCHOR_SHA = 'ef8a4521cd6c03c7075f15efee23f4cde6ec94d1b5398765cf0c24a09ad745cb'


def require(condition, message):
    if not condition:
        raise ValueError('CYCLE2: ' + message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    path = safe_path(ROOT, Path(path).absolute().relative_to(ROOT).as_posix())
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def artifact(path):
    relative = Path(path).absolute().relative_to(ROOT).as_posix()
    return _artifact(ROOT, relative)


def resolve(item):
    _descriptor(item)
    return safe_path(ROOT, item['path'])


def verify(item):
    return verify_artifact(ROOT, item)


def read(path):
    path = safe_path(ROOT, Path(path).absolute().relative_to(ROOT).as_posix())
    def pairs(rows):
        result = {}
        for key, value in rows:
            require(key not in result, 'Duplicate JSON key')
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def now():
    return datetime.now(timezone.utc).isoformat()


def publish(path, value):
    """No overwrite; readers see only a complete fsynced receipt."""
    path = Path(path).absolute()
    relative = path.relative_to(ROOT).as_posix()
    parts = _path_parts(relative)
    allowed = (OUT, PREP,
               ROOT / 'outputs/splendorust_cycle2_collection_20261125_01',
               ROOT / 'outputs/splendorust_cycle2_training_20261125_01',
               ROOT / 'outputs/splendorust_cycle2_live_20261125_01')
    require(any(path.is_relative_to(p) for p in allowed), 'New evidence boundary')
    require(not path.exists(), 'Existing evidence is immutable')
    for ancestor in reversed([ROOT, *ROOT.parents]):
        _not_link(ancestor)
    parent = ROOT
    for part in parts[:-1]:
        parent = parent / part
        if not parent.exists():
            parent.mkdir()
        _not_link(parent)
        require(parent.is_dir(), 'Real output directory')
    path = safe_path(ROOT, relative, existing=False)
    temporary = path.with_name(path.name + '.pending')
    safe_path(ROOT, temporary.relative_to(ROOT).as_posix(), existing=False)
    with temporary.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(canonical(value) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    # Windows rename refuses to overwrite an existing destination.
    os.rename(temporary, path)
    return artifact(path)
