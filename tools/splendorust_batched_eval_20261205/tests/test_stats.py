"""Pure arithmetic of the timing summaries and the predeclared reading."""
import pytest

from tools.splendorust_batched_eval_20261205 import common as c
from tools.splendorust_batched_eval_20261205 import stats as s


def test_percentile_matches_linear_interpolation():
    assert s.percentile([1, 2, 3, 4], .5) == 2.5
    assert s.percentile([1, 2, 3, 4], .95) == pytest.approx(3.85)
    assert s.percentile([7], .95) == 7
    with pytest.raises(c.StudyError):
        s.percentile([], .5)


def test_latency_summary_and_rounds():
    summary = s.latency_summary([1_000_000] * 10, 8)
    assert summary["positions_per_second"] == pytest.approx(8000)
    assert summary["median_ms"] == 1 and summary["rows"] == 80
    pooled = s.rounds_summary([[1_000_000] * 5, [2_000_000] * 5], 1)
    assert pooled["positions_per_second"] == pytest.approx(10 / .015)
    assert pooled["per_round_positions_per_second"] == pytest.approx([1000, 500])
    with pytest.raises(c.StudyError):
        s.latency_summary([0], 1)


def lane(batch, start, end, count):
    return dict(batch=batch, first_start_unix=start, last_end_unix=end, span_ns=int((end - start) * 1e9),
                latencies_ns=[1_000_000] * count)


def test_lane_window_sums_rates_and_checks_skew():
    window = s.lane_window([lane(1, 100, 110, 1000)] * 4, 1)
    assert window["positions_per_second"] == pytest.approx(400) and window["valid"]
    skewed = s.lane_window([lane(1, 100, 110, 1000)] * 3 + [lane(1, 101, 111, 1000)], 1)
    assert not skewed["valid"]
    with pytest.raises(c.StudyError):
        s.lane_window([lane(1, 100, 110, 10)] * 3, 1)


def test_reference_uses_both_batch_one_windows():
    windows = [dict(batch=1, positions_per_second=400, valid=True), dict(batch=2, positions_per_second=900, valid=True),
               dict(batch=8, positions_per_second=1500, valid=True), dict(batch=1, positions_per_second=380, valid=True)]
    reference = s.reference_throughput(windows)
    assert reference["positions_per_second"] == 390 and reference["valid"]
    windows[3]["valid"] = False
    assert not s.reference_throughput(windows)["valid"]


def cell(impl, batch, pps, invariant=True, valid=True):
    return dict(implementation=impl, batch=batch, positions_per_second=pps, invariant=invariant, valid=valid,
                numerics_passed=True)


REF = dict(positions_per_second=100.0, valid=True)


def test_classify_go_at_exactly_five():
    reading = s.classify(REF, [cell("compiled", 8, 150), cell("compiled", 256, 500)])
    assert reading["decision"] == "go" and reading["best"]["batch"] == 256


def test_classify_mixed_at_exactly_two_and_park_below():
    assert s.classify(REF, [cell("eager", 64, 200)])["decision"] == "mixed"
    assert s.classify(REF, [cell("eager", 64, 199.9)])["decision"] == "park"


def test_non_invariant_or_invalid_cells_never_count():
    reading = s.classify(REF, [cell("compiled", 512, 5000, invariant=False), cell("eager", 512, 5000, valid=False),
                               cell("eager", 8, 120)])
    assert reading["decision"] == "park"
    alone = s.classify(REF, [cell("compiled", 512, 5000, invariant=False)])
    assert alone["decision"] == "park" and "not a speed result" in alone["reason"]
    assert s.classify(REF, [dict(cell("compiled", 8, None), invariant=True)])["decision"] == "park"


def test_classify_incomplete_without_valid_reference():
    assert s.classify(None, [cell("compiled", 8, 1e6)])["decision"] == "incomplete"
    assert s.classify(dict(REF, valid=False), [cell("compiled", 8, 1e6)])["decision"] == "incomplete"


def test_best_across_implementations():
    reading = s.classify(REF, [cell("compiled", 64, 300), cell("eager", 128, 450)])
    assert reading["decision"] == "mixed" and reading["best"]["implementation"] == "eager"


def test_observer_overhead_gate():
    cells = [dict(condition=x, walls=[1.0] * 4) for x in c.OBSERVER_CELLS]
    assert s.observer_overhead(cells)["passed"]
    cells[1]["walls"] = [1.2] * 4
    result = s.observer_overhead(cells)
    assert not result["passed"] and result["paired_ratios"][0] == pytest.approx(1.2)
    with pytest.raises(c.StudyError):
        s.observer_overhead([cells[1], cells[0], cells[2], cells[3]])


def test_lane_rate_uses_the_monotonic_span_and_empty_lanes_invalidate():
    odd = dict(lane(1, 100, 110, 1000), span_ns=int(5e9))        # wall clock says 10 s, monotonic 5 s
    window = s.lane_window([odd] + [lane(1, 100, 110, 1000)] * 3, 1)
    assert window["lane_positions_per_second"][0] == pytest.approx(200)
    empty = dict(lane(1, 100, 100, 0), span_ns=0)
    broken = s.lane_window([empty] + [lane(1, 100, 110, 1000)] * 3, 1)
    assert not broken["valid"] and not broken["every_lane_sampled"] and broken["lane_positions_per_second"][0] == 0


def ncell(impl, batch, pps, numerics):
    return dict(cell(impl, batch, pps), numerics_passed=numerics)


def test_go_needs_a_five_x_cell_within_tolerances():
    reading = s.classify(REF, [ncell("compiled", 512, 900, False), ncell("eager", 256, 520, True)])
    assert reading["decision"] == "go" and reading["best"]["batch"] == 256
    reading = s.classify(REF, [ncell("compiled", 512, 900, False), ncell("eager", 256, 480, True)])
    assert reading["decision"] == "mixed" and "tolerances" in reading["reason"]
    assert s.classify(REF, [ncell("compiled", 512, 150, False)])["decision"] == "park"
    assert s.classify(REF, [ncell("compiled", 512, 300, False)])["decision"] == "mixed"


def test_descriptive_best_lane_window_ignores_invalid_windows():
    windows = [dict(batch=1, positions_per_second=100, valid=True), dict(batch=8, positions_per_second=900, valid=False),
               dict(batch=2, positions_per_second=150, valid=True)]
    reading = s.classify(REF, [ncell("compiled", 64, 600, True)], windows)
    assert reading["descriptive_best_lane_window"]["lane_batch"] == 2
    assert reading["descriptive_best_lane_window"]["ratio"] == pytest.approx(4)
    assert s.classify(REF, [ncell("compiled", 64, 600, True)])["descriptive_best_lane_window"] is None
