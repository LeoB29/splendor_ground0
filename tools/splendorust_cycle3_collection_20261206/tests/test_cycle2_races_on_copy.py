"""Frozen cycle-2 collector tests (test_coordination_races.py) run against the cycle-3 copies.

The source bytes are pinned. Only the declared substitutions are applied, each exactly as often as
declared (single-line, so line numbers match the source). Tests that read cycle-2 evidence files under
outputs/ or assert byte identity with cycle-2 sources stay listed but are skipped with the reason.
"""
from pathlib import Path as _Path
import hashlib as _hashlib
import pytest as _pytest

_SOURCE = _Path(__file__).resolve().parents[3] / 'tools/splendorust_cycle2_collection_20261125_v3/tests/test_coordination_races.py'
_SOURCE_SHA256 = 'da75d25b8b2ac0fd38ea7c13aa450fdb126f5df3eac77e822be2751821837054'
_SUBSTITUTIONS = [
    ('tools.splendorust_cycle2_collection_20261125_v3', 'tools.splendorust_cycle3_collection_20261206', 2),
    ('from tools.splendorust_future_pause_20261122.coordinator import Coordinator',
     'from tools.splendorust_cycle2_downstream_20261129.database import Coordinator', 1),
]
_SKIPPED = {
    'test_saved_failures_are_exact_qualified_race_cases':
        'Reads frozen cycle-2 evidence under outputs/; not a property of the cycle-3 copies',
    'test_final_native_proof_and_scientific_sources_are_unchanged':
        'Asserts v3 service/collector equal v2 byte for byte; the cycle-3 copies carry declared edits (bridge.verify)',
}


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
