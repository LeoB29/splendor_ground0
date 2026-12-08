"""Pure timing summaries and the predeclared Phase 0 reading.

Percentiles use linear interpolation between closest ranks on sorted samples
(numpy's default 'linear' method), fixed before any measurement.
"""
from __future__ import annotations

import math
import statistics

from . import common as c


def percentile(values, q):
    c.require(values and 0 <= q <= 1 and all(c.finite_number(v) for v in values), "finite nonempty samples")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def latency_summary(latencies_ns, rows_per_batch):
    """Sequential batches: throughput is rows over the summed batch latencies."""
    c.require(type(rows_per_batch) is int and rows_per_batch > 0, "positive physical batch")
    c.require(latencies_ns and all(type(x) is int and x > 0 for x in latencies_ns), "positive integer latencies")
    total = sum(latencies_ns) / 1e9
    ms = [x / 1e6 for x in latencies_ns]
    return dict(batches=len(latencies_ns), rows=len(latencies_ns) * rows_per_batch, seconds=total,
                positions_per_second=len(latencies_ns) * rows_per_batch / total,
                median_ms=percentile(ms, .5), p95_ms=percentile(ms, .95), mean_ms=statistics.fmean(ms),
                min_ms=min(ms), max_ms=max(ms))


def rounds_summary(rounds, rows_per_batch):
    """Pool every timed batch of every round; keep per-round throughput."""
    c.require(rounds and all(r for r in rounds), "nonempty timed rounds")
    pooled = latency_summary([x for r in rounds for x in r], rows_per_batch)
    pooled["per_round_positions_per_second"] = [latency_summary(r, rows_per_batch)["positions_per_second"]
                                                for r in rounds]
    return pooled


def lane_window(lanes, batch):
    """Concurrent lanes: each lane's rows over its own monotonic span, summed.

    Wall-clock starts/ends only measure alignment: every lane must start
    within the predeclared skew, overlap the others and have samples.
    """
    c.require(len(lanes) == len(c.LANE_CPUS), "exactly four concurrent lanes")
    starts = [lane["first_start_unix"] for lane in lanes]
    ends = [lane["last_end_unix"] for lane in lanes]
    c.require(all(c.finite_number(x) for x in starts + ends) and all(e >= s for s, e in zip(starts, ends)),
              "finite lane spans")
    skew = max(starts) - min(starts)
    overlap = min(ends) - max(starts)
    rates, latencies, complete = [], [], True
    for lane in lanes:
        c.require(lane["batch"] == batch and type(lane["span_ns"]) is int and lane["span_ns"] >= 0 and
                  type(lane["latencies_ns"]) is list, "lane window batch, span and samples")
        if not lane["latencies_ns"] or lane["span_ns"] <= 0:
            complete = False      # a lane that never ran in its window: the window is invalid, not a crash
            rates.append(0.0)
            continue
        rates.append(len(lane["latencies_ns"]) * batch / (lane["span_ns"] / 1e9))
        latencies.extend(lane["latencies_ns"])
    pooled = latency_summary(latencies, batch) if latencies else {}
    return dict(batch=batch, lanes=len(lanes), positions_per_second=sum(rates), lane_positions_per_second=rates,
                start_skew_seconds=skew, overlap_seconds=overlap, every_lane_sampled=complete,
                valid=complete and skew <= c.LANE_MAX_START_SKEW_SECONDS and overlap > 0,
                median_ms=pooled.get("median_ms"), p95_ms=pooled.get("p95_ms"), batches=pooled.get("batches", 0))


def reference_throughput(windows):
    """Predeclared CPU reference: four lanes at batch 1, pooled over both batch-1 windows."""
    chosen = [w for w in windows if w["batch"] == c.REFERENCE_LANE_BATCH]
    c.require(len(chosen) == 2, "two predeclared batch-1 windows")
    valid = all(w["valid"] for w in chosen)
    return dict(positions_per_second=statistics.fmean(w["positions_per_second"] for w in chosen),
                windows=[w["positions_per_second"] for w in chosen], valid=valid,
                definition="four concurrent one-thread CPU TorchScript lanes pinned to logical CPUs 0,2,4,6, "
                           "batch 1, mean of the two 15 s windows")


def classify(reference, cells, windows=None):
    """GO / PARK / MIXED exactly as predeclared in the brief; no threshold tuning.

    A cell qualifies when its DirectML route built, ran without any backend
    fallback, gave finite outputs, kept the weights unchanged and every row is
    invariant. GO additionally needs a qualifying cell at 5x or more that is
    within the GPU probe's numerical tolerances against CPU; a 5x cell that
    only misses those tolerances reads MIXED (ask the user), never GO or PARK.
    """
    if reference is None or not reference.get("valid"):
        return dict(decision="incomplete", reason="CPU four-lane reference missing or invalid",
                    go_ratio=c.GO_RATIO, park_ratio=c.PARK_RATIO, cells=[])
    base = reference["positions_per_second"]
    c.require(c.finite_number(base) and base > 0, "positive CPU reference")
    rows, qualifying = [], []
    for cell in cells:
        ratio = cell["positions_per_second"] / base if c.finite_number(cell.get("positions_per_second")) else None
        row = dict(implementation=cell["implementation"], batch=cell["batch"], ratio=ratio,
                   positions_per_second=cell.get("positions_per_second"),
                   invariant=cell["invariant"] is True, valid=cell["valid"] is True,
                   numerics_passed=cell.get("numerics_passed") is True,
                   qualifies=cell["invariant"] is True and cell["valid"] is True and ratio is not None)
        rows.append(row)
        if row["qualifies"]:
            qualifying.append(row)
    best = max(qualifying, key=lambda r: r["ratio"], default=None)
    best_within = max((r for r in qualifying if r["numerics_passed"]), key=lambda r: r["ratio"], default=None)
    if best_within is not None and best_within["ratio"] >= c.GO_RATIO:
        decision, reason = "go", ("a qualifying DirectML batch within the numerical tolerances reaches at least "
                                  "5x the CPU reference")
        best = best_within
    elif best is None:
        decision, reason = "park", ("no DirectML batch qualifies (built, no backend fallback, finite outputs, "
                                    "row-invariant), so this is not a speed result; see the per-cell table")
    elif best["ratio"] < c.PARK_RATIO:
        decision, reason = "park", "no qualifying DirectML batch reaches 2x the CPU reference"
    elif best["ratio"] >= c.GO_RATIO:
        decision, reason = "mixed", ("a qualifying DirectML batch reaches 5x, but no batch at 5x or more is within "
                                     "the GPU probe's numerical tolerances against CPU; ask the user")
    else:
        decision, reason = "mixed", "best qualifying DirectML batch is between 2x and 5x; ask the user"
    result = dict(decision=decision, reason=reason, go_ratio=c.GO_RATIO, park_ratio=c.PARK_RATIO,
                  reference_positions_per_second=base, best=best, best_within_tolerances=best_within, cells=rows)
    result["descriptive_best_lane_window"] = best_lane_comparison(best, windows)
    return result


def best_lane_comparison(best, windows):
    """Descriptive only, never part of the reading: the best cell against the best valid four-lane window."""
    valid = [w for w in (windows or []) if w.get("valid") and c.finite_number(w.get("positions_per_second"))]
    top = max(valid, key=lambda w: w["positions_per_second"], default=None)
    if top is None or best is None or not top["positions_per_second"] > 0:
        return None
    return dict(lane_batch=top["batch"], lane_positions_per_second=top["positions_per_second"],
                cell=dict(implementation=best["implementation"], batch=best["batch"]),
                ratio=best["positions_per_second"] / top["positions_per_second"], descriptive_only=True)


def observer_overhead(cells):
    """Gate copied from the qualified GPU cost study: C, O, O, C decision walls."""
    c.require([x["condition"] for x in cells] == list(c.OBSERVER_CELLS), "fixed control/observed order")
    sums = [sum(x["walls"]) for x in cells]
    c.require(all(s > 0 for s in sums), "positive cell walls")
    pooled = (sums[1] + sums[2]) / (sums[0] + sums[3])
    paired = [sums[1] / sums[0], sums[2] / sums[3]]
    return dict(pooled_ratio=pooled, paired_ratios=paired, pooled_limit=c.OBSERVER_POOLED_LIMIT,
                paired_limit=c.OBSERVER_PAIRED_LIMIT,
                passed=pooled <= c.OBSERVER_POOLED_LIMIT and all(p <= c.OBSERVER_PAIRED_LIMIT for p in paired))
