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
OUT = ROOT / 'outputs/splendorust_cycle3_preparation_20261206_01/cycle'
PREP = ROOT / 'outputs/splendorust_cycle3_preparation_20261206_01'
PLAN = OUT / 'plan.json'
ADOPTION = ROOT / 'outputs/splendorust_cycle2_adoption_20261204_01/adoption.json'
ADOPTION_SHA256 = '0be3dc5aa7ad22659cbcfbc59544a44f4cf2cada007fc56f20a3826a6daeed0b'
STUDY = 'splendorust_cycle3_20261206_v1'
GiB = 1024 ** 3
IDENTITY = dict(
    ruleset_id='splendor_base_qualified_rules_20261018_v1',
    catalogue_sha256='db4776918e612eee5a6f2617719c85ec5f413d592bbab0a64058babc83a70312',
    turn_contract='atomic_prereveal_completed_turn_v1',
    origin='generated_under_declared_rules',
)
TEACHER = 'cycle2_r0'
WEIGHTS = 'b1cfd8a0b8aa839dd365524d93878b467145d00b4c87adaeae79d1362ff1a323'
EXPORT = ROOT / ('outputs/splendorust_cycle2_preparation_20261125_01/live/downstream_c201_01/prepared/effective/checkpoints/cycle2_r0/'
                 + WEIGHTS + '/checkpoint_manifest.json')
EXPORT_SHA256 = 'bbe30d7e7456ca047c81dbfc1a0a980da7d44714e9b436be05f6f23f1fda516b'
RESEARCH_PROFILE = ROOT / 'outputs/splendorust_cycle2_preparation_20261125_01/live/downstream_c201_01/prepared/effective/profiles/cycle2_r0/research/legacy_p3_q512.json'
RESEARCH_PROFILE_SHA256 = '1601c2ed3b8f4a9ece8d8a22e624ad5916091a9da535192a7a47d82f311c1dee'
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
               ROOT / 'outputs/splendorust_cycle3_collection_20261206_01')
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
