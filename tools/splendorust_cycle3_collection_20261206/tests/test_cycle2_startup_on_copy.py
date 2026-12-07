"""Frozen cycle-2 collector tests (test_startup.py) run against the cycle-3 copies.

The source bytes are pinned. Only the declared substitutions are applied, each exactly as often as
declared (single-line, so line numbers match the source). Tests that read cycle-2 evidence files under
outputs/ or assert byte identity with cycle-2 sources stay listed but are skipped with the reason.
"""
from pathlib import Path as _Path
import hashlib as _hashlib
import pytest as _pytest

_SOURCE = _Path(__file__).resolve().parents[3] / 'tools/splendorust_cycle2_collection_20261125_v3/tests/test_startup.py'
_SOURCE_SHA256 = 'e6864a8e84f63be3cf5cea90e64de24c64a2533f960302c52567e30e1186f0eb'
_SUBSTITUTIONS = [
    ('tools.splendorust_cycle2_collection_20261125_v3', 'tools.splendorust_cycle3_collection_20261206', 2),
]
_SKIPPED = {
    'test_saved_failure_is_exact_late_encoder_refusal':
        'Reads frozen cycle-2 evidence under outputs/; not a property of the cycle-3 copies',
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
