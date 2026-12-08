"""Synthetic worker results through the summary and report."""
import pytest

from tools.splendorust_batched_eval_20261205 import analysis as a
from tools.splendorust_batched_eval_20261205 import common as c


def timing(pps):
    return dict(positions_per_second=pps, median_ms=1.0, p95_ms=2.0, per_round_positions_per_second=[pps] * 3)


def exact(invariant=True):
    return dict(invariant=invariant, comparisons=dict(beta=dict(mismatched_rows=0)))


def single():
    memory = dict(peak_working_set_bytes=10, rss_bytes=5)
    return dict(batches={str(b): dict(timing=timing(200.0 * b), exactness=exact()) for b in c.CPU_BATCHES},
                memory=dict(rounds=[dict(batch=1, **memory)], end=memory))


def lanes(rate=100.0):
    result = []
    for lane in range(4):
        windows = []
        for batch, seconds in c.LANE_WINDOWS:
            count = int(rate * seconds / batch)
            windows.append(dict(batch=batch, first_start_unix=1000.0, last_end_unix=1000.0 + seconds,
                                span_ns=int(seconds * 1e9),
                                latencies_ns=[int(1e9 / rate * batch)] * count))
        result.append(dict(lane=lane, windows=windows))
    return result


def dml(pps_by_batch, invariant=True, numerics=True):
    cells = []
    for impl in c.DML_IMPLEMENTATIONS:
        for batch in c.DML_BATCHES:
            cells.append(dict(implementation=impl, batch=batch, positions_per_second=pps_by_batch[batch],
                              timing=timing(pps_by_batch[batch]), invariant=invariant, valid=True,
                              built=True, numerics_passed=numerics,
                              numerics_against_cpu_batch1=dict(passed=numerics, max_abs_error=1e-6),
                              exactness=exact(invariant), timing_memory=[dict(host=dict(peak_working_set_bytes=1),
                                                                              device=dict(total_mb=12))]))
    return dict(cells=cells)


def test_go_summary_and_markdown():
    pps = {b: 100.0 * b for b in c.DML_BATCHES}         # CPU reference is 400/s
    summary = a.summarize(single(), lanes(), dml(pps))
    assert summary["cpu_reference"]["positions_per_second"] == pytest.approx(400)
    assert summary["reading"]["decision"] == "go"
    assert summary["reading"]["best"]["batch"] == 512
    text = a.markdown(summary)
    assert "GO" in text and "| compiled | 512 |" in text


def test_park_when_no_batch_is_invariant():
    pps = {b: 100.0 * b for b in c.DML_BATCHES}
    assert a.summarize(single(), lanes(), dml(pps, invariant=False))["reading"]["decision"] == "park"


def test_mixed_and_incomplete():
    pps = {b: 1000.0 for b in c.DML_BATCHES}             # 2.5x
    assert a.summarize(single(), lanes(), dml(pps))["reading"]["decision"] == "mixed"
    assert a.summarize(single(), None, dml(pps))["reading"]["decision"] == "incomplete"
    assert a.summarize(single(), lanes(), None)["reading"]["decision"] == "incomplete"
    failed = a.summarize(single(), lanes(), dml(pps), failures=dict(dml="exit 1"))
    assert failed["reading"]["decision"] == "incomplete"
    assert "Failures" in a.markdown(failed)


def test_lane_count_is_enforced():
    with pytest.raises(c.StudyError):
        a.summarize(single(), lanes()[:3], dml({b: 1.0 for b in c.DML_BATCHES}))


def test_five_x_outside_tolerances_reads_mixed_not_go():
    pps = {b: 100.0 * b for b in c.DML_BATCHES}         # up to 128x, all outside tolerances
    reading = a.summarize(single(), lanes(), dml(pps, numerics=False))["reading"]
    assert reading["decision"] == "mixed" and "tolerances" in reading["reason"]
    assert reading["best_within_tolerances"] is None


def test_stderr_fallback_invalidates_every_cell():
    pps = {b: 100.0 * b for b in c.DML_BATCHES}
    summary = a.summarize(single(), lanes(), dml(pps), dml_stderr_fallbacks=["op X will fall back to the CPU"])
    assert summary["reading"]["decision"] == "park" and "stderr" in summary["reading"]["reason"]
    assert not any(x["valid"] for x in summary["dml_cells"])
    assert "stderr" in a.markdown(summary)


def test_descriptive_lane_comparison_and_repeat_summary():
    pps = {b: 100.0 * b for b in c.DML_BATCHES}
    first = dml(pps)
    for cell in first["cells"]:
        cell["compilation"] = dict(frozen_fingerprint="f%d" % cell["batch"])
    repeat = dict(all_equal=False, fallback_warnings=[], cells=[
        dict(implementation="compiled", batch=512, equal=True, mismatched_rows=0,
             compilation=dict(frozen_fingerprint="f512")),
        dict(implementation="eager", batch=8, equal=False, mismatched_rows=3, compilation={})])
    summary = a.summarize(single(), lanes(), first, dml_repeat=repeat)
    lane_best = summary["reading"]["descriptive_best_lane_window"]
    assert lane_best["descriptive_only"] and lane_best["lane_positions_per_second"] == pytest.approx(400)
    assert summary["dml_repeat"]["cells"][0]["same_frozen_fingerprint"] is True
    assert summary["dml_repeat"]["cells"][1]["same_frozen_fingerprint"] is None
    text = a.markdown(summary)
    assert "3 rows differ" in text and "Descriptive only" in text


def test_unqualified_split_is_marked_not_usable():
    pooled = dict(decisions=16, calls=8208, network_forward_share=.5, non_network_share=.5, python_host_share=.1,
                  shares=dict(native_wait=.3), per_call_ms=dict(network_forward=3.0), bound_note="bounds")
    split = dict(observer_qualified=False, all_results_exact=True, pooled_split=pooled,
                 observer_overhead=dict(pooled_ratio=1.2), decisions=[dict(r2_decision_seconds=3.0)],
                 cells=[dict(condition="control", walls=[3.0])])
    text = a.markdown(a.summarize(single(), lanes(), None, split))
    assert "Not usable" in text
