"""Synthetic forwards only; no model, tensor framework or GPU."""
import struct

import pytest

from tools.splendorust_batched_eval_20261205 import exactness as e
from tools.splendorust_batched_eval_20261205 import common as c


def row_bytes(value):
    return struct.pack("<" + "f" * c.OUTPUTS, *([float(value)] * c.OUTPUTS))


def rowwise(slots):
    return [row_bytes(-1 if r is None else r) for r in slots]


def test_arrangements_cover_every_row_once_and_move_slots():
    for batch in (1, 2, 8, 16):
        plan = e.arrangements(32, batch)
        for name in e.ARRANGEMENTS:
            flat = [r for b in plan[name] for r in b]
            assert sorted(flat) == list(range(32)) and all(len(b) == batch for b in plan[name])
        assert plan["alpha"] == plan["alpha_repeat"]
        if batch > 1:
            assert e.slot_changes(plan["alpha"], plan["beta"]) > 0
            assert plan["beta"] != plan["gamma"]
        else:
            assert e.slot_changes(plan["alpha"], plan["beta"]) == 0
    assert e.arrangements(32, 8) == e.arrangements(32, 8)   # deterministic


def test_pool_must_divide():
    with pytest.raises(c.StudyError):
        e.arrangements(30, 8)


def test_rowwise_forward_is_invariant():
    result = e.run_suite(rowwise, 32, 8)
    assert result["invariant"] is True
    assert all(v["mismatched_rows"] == 0 for v in result["comparisons"].values())
    assert result["forward_calls"] == 4 * 32 // 8 + len(e.padded_batches(32, 8))
    assert len(result["alpha_bytes"]) == 32 * c.OUTPUT_ROW_BYTES
    assert "alpha_bytes" not in e.public(result)


def test_batch_one_has_no_padding_and_is_invariant():
    result = e.run_suite(rowwise, 16, 1)
    assert result["invariant"] and result["comparisons"]["zero_padded"]["batches"] == 0


def test_slot_dependence_is_detected():
    def forward(slots):
        return [row_bytes((-1 if r is None else r) + 1e-3 * slot) for slot, r in enumerate(slots)]
    result = e.run_suite(forward, 32, 8)
    assert result["invariant"] is False
    assert result["comparisons"]["beta"]["mismatched_rows"] > 0
    assert result["comparisons"]["alpha_repeat"]["mismatched_rows"] == 0


def test_companion_dependence_is_detected_including_zero_padding():
    def forward(slots):
        total = sum(r for r in slots if r is not None)
        return [row_bytes((-1 if r is None else r) + 1e-6 * total) for r in slots]
    result = e.run_suite(forward, 32, 8)
    assert result["invariant"] is False
    assert result["comparisons"]["gamma"]["mismatched_rows"] > 0
    assert result["comparisons"]["zero_padded"]["mismatched_rows"] > 0


def test_repetition_dependence_is_detected():
    calls = {"n": 0}

    def forward(slots):
        calls["n"] += 1
        return [row_bytes((-1 if r is None else r) + calls["n"]) for r in slots]
    result = e.run_suite(forward, 16, 4)
    assert result["comparisons"]["alpha_repeat"]["mismatched_rows"] == 16 and not result["invariant"]


def test_wrong_output_shape_is_refused():
    with pytest.raises(c.StudyError):
        e.run_suite(lambda slots: rowwise(slots)[:-1], 16, 4)
    with pytest.raises(c.StudyError):
        e.run_suite(lambda slots: [b"x"] * len(slots), 16, 4)


def test_padded_batches_shape():
    batches = e.padded_batches(32, 8)
    assert all(len(b) == 8 for b in batches)
    assert any(b.count(None) == 7 for b in batches) and any(b.count(None) == 4 for b in batches)


def test_cross_batch_counts_identical_rows():
    a = e.run_suite(rowwise, 16, 2)
    b = e.run_suite(rowwise, 16, 4)
    assert e.cross_batch([a, b])["rows_identical_across_batches"] == 16
    shifted = e.run_suite(lambda s: [row_bytes((-1 if r is None else r) + (r == 3)) for r in s], 16, 4)
    assert e.cross_batch([a, shifted])["rows_identical_across_batches"] == 15


def test_alpha_only_and_row_mismatches():
    from tools.splendorust_batched_eval_20261205 import exactness as e
    from tools.splendorust_batched_eval_20261205 import common as cc
    row = lambda r: bytes([r % 251]) * cc.OUTPUT_ROW_BYTES
    raw = e.alpha_only(lambda slots: [row(r) for r in slots], 16, 4)
    assert raw == b"".join(row(r) for r in range(16))
    changed = bytearray(raw)
    changed[5 * cc.OUTPUT_ROW_BYTES] ^= 1
    assert e.row_mismatches(raw, bytes(changed)) == 1 and e.row_mismatches(raw, raw) == 0
    with pytest.raises(cc.StudyError):
        e.row_mismatches(raw, raw[:-1])
    with pytest.raises(cc.StudyError):
        e.alpha_only(lambda slots: [row(r) for r in slots][:-1], 16, 4)
