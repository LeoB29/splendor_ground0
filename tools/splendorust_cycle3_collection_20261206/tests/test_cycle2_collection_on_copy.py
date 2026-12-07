"""Frozen cycle-2 collector tests (test_collection.py) run against the cycle-3 copies.

The source bytes are pinned. Only the declared substitutions are applied, each exactly as often as
declared (single-line, so line numbers match the source). Tests that read cycle-2 evidence files under
outputs/ or assert byte identity with cycle-2 sources stay listed but are skipped with the reason.
"""
from pathlib import Path as _Path
import hashlib as _hashlib
import pytest as _pytest

_SOURCE = _Path(__file__).resolve().parents[3] / 'tools/splendorust_cycle2_collection_20261125_v3/tests/test_collection.py'
_SOURCE_SHA256 = '16967060cdd3a4a4e90aadf5d2aa9975d6fff2878cb6dd09585ebed1643a6e61'
_SUBSTITUTIONS = [
    ('tools.splendorust_cycle2_collection_20261125_v3', 'tools.splendorust_cycle3_collection_20261206', 4),
    ('from tools.splendorust_future_pause_20261122.coordinator import Coordinator',
     'from tools.splendorust_cycle2_downstream_20261129.database import Coordinator', 1),
    # Teacher identity: the graph metadata now names cycle2_r0 (collector common.TEACHER).
    ("result.identity['model_id']=='larger_r0'", "result.identity['model_id']=='cycle2_r0'", 1),
]
_SKIPPED = {}


def _derived_code():
    raw = _SOURCE.read_bytes()
    assert _hashlib.sha256(raw).hexdigest() == _SOURCE_SHA256, 'Frozen cycle-2 test source changed'
    text = raw.decode('utf-8').replace('\r\n', '\n')
    for before, after, count in _SUBSTITUTIONS:
        assert text.count(before) == count, before
        text = text.replace(before, after)
    return compile(text, str(_SOURCE), 'exec')


exec(_derived_code(), globals())
for _name, _reason in _SKIPPED.items():
    globals()[_name] = _pytest.mark.skip(reason=_reason)(globals()[_name])
