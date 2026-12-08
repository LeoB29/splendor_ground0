"""Pure summary of worker results against the predeclared reading. Model-free."""
from __future__ import annotations

from . import common as c
from . import stats


def lane_windows(lanes):
    c.require(len(lanes) == len(c.LANE_CPUS) and sorted(x["lane"] for x in lanes) == list(range(len(c.LANE_CPUS))),
              "all four lane results")
    count = len(c.LANE_WINDOWS)
    c.require(all(len(x["windows"]) == count for x in lanes), "every lane ran every window")
    windows = []
    for index, (batch, _) in enumerate(c.LANE_WINDOWS):
        windows.append(stats.lane_window([x["windows"][index] for x in lanes], batch))
    return windows


def cpu_table(single):
    rows = []
    for batch in c.CPU_BATCHES:
        entry = single["batches"][str(batch)]
        timing = entry["timing"]
        rows.append(dict(batch=batch, positions_per_second=timing["positions_per_second"],
                         median_ms=timing["median_ms"], p95_ms=timing["p95_ms"],
                         per_round_positions_per_second=timing["per_round_positions_per_second"],
                         invariant=entry["exactness"]["invariant"],
                         comparisons={k: v["mismatched_rows"] for k, v in entry["exactness"]["comparisons"].items()}))
    peak = max((m.get("peak_working_set_bytes") or 0) for m in single["memory"]["rounds"] + [single["memory"]["end"]])
    return dict(rows=rows, peak_working_set_bytes=peak)


def dml_cells(dml, stderr_fallbacks=None):
    """Per-cell table. A fallback line on the worker's stderr invalidates every cell."""
    cells = []
    for cell in dml["cells"]:
        host_peak = max(((m["host"].get("peak_working_set_bytes") or 0) for m in cell.get("timing_memory", [])),
                        default=None)
        device = [m["device"].get("total_mb") for m in cell.get("timing_memory", []) if "device" in m]
        cells.append(dict(implementation=cell["implementation"], batch=cell["batch"],
                          positions_per_second=cell.get("positions_per_second"),
                          median_ms=cell.get("timing", {}).get("median_ms"),
                          p95_ms=cell.get("timing", {}).get("p95_ms"),
                          invariant=cell.get("invariant") is True,
                          valid=cell.get("valid") is True and not stderr_fallbacks,
                          built=cell.get("built") is True, rejection=cell.get("rejection"),
                          finite_outputs=cell.get("finite_outputs"),
                          invalidated_by_process_fallback=cell.get("invalidated_by_process_fallback", False),
                          invalidated_by_stderr_fallback=bool(stderr_fallbacks),
                          numerics_passed=cell.get("numerics_passed") is True,
                          max_abs_error=cell.get("numerics_against_cpu_batch1", {}).get("max_abs_error"),
                          fallback_warnings=len(cell.get("fallback_warnings", [])) +
                          len(cell.get("timing_fallback_warnings", [])),
                          comparisons={k: v["mismatched_rows"] for k, v in
                                       cell.get("exactness", {}).get("comparisons", {}).items()},
                          host_peak_working_set_bytes=host_peak,
                          device_total_mb=max((x for x in device if c.finite_number(x)), default=None)))
    return cells


GATE_CRITICAL = ("cpu_single", "cpu_lanes", "dml", "dml_stderr_scan")


def repeat_summary(repeat, dml):
    """Descriptive cross-process repeat of the base-order DirectML outputs."""
    if not repeat:
        return None
    first = {(x["implementation"], x["batch"]): x for x in (dml or {}).get("cells", [])}
    rows = []
    for row in repeat["cells"]:
        before = first.get((row["implementation"], row["batch"]), {}).get("compilation", {})
        rows.append(dict(implementation=row["implementation"], batch=row["batch"], equal=row["equal"],
                         mismatched_rows=row["mismatched_rows"],
                         same_frozen_fingerprint=(before.get("frozen_fingerprint") ==
                                                  row["compilation"].get("frozen_fingerprint")
                                                  if row["implementation"] == "compiled" else None)))
    return dict(all_equal=repeat["all_equal"], cells=rows, fallback_warnings=len(repeat["fallback_warnings"]),
                descriptive_only=True)


def summarize(single=None, lanes=None, dml=None, split=None, failures=None, dml_repeat=None,
              dml_stderr_fallbacks=None):
    failures = dict(failures or {})
    cpu = cpu_table(single) if single else None
    windows = lane_windows(lanes) if lanes else None
    reference = stats.reference_throughput(windows) if windows else None
    cells = dml_cells(dml, dml_stderr_fallbacks) if dml else []
    reading = stats.classify(reference, cells, windows) if dml else dict(
        decision="incomplete", reason="DirectML results missing", go_ratio=c.GO_RATIO, park_ratio=c.PARK_RATIO,
        cells=[])
    if dml_stderr_fallbacks and reading["decision"] == "park":
        reading = dict(reading, reason=reading["reason"] + " (every cell was invalidated by backend fallback lines "
                                                           "on the DirectML worker's stderr; they are listed)")
    if failures and reading["decision"] != "incomplete" and any(k in failures for k in GATE_CRITICAL):
        reading = dict(reading, decision="incomplete", reason="a gate-critical worker failed: " + ",".join(sorted(failures)))
    split_summary = None
    if split:
        split_summary = dict(observer_qualified=split["observer_qualified"], all_results_exact=split["all_results_exact"],
                             observer_overhead=split["observer_overhead"], pooled=split["pooled_split"],
                             r2_decision_seconds=[d["r2_decision_seconds"] for d in split["decisions"]],
                             control_walls=[w for x in split["cells"] if x["condition"] == "control" for w in x["walls"]])
    return dict(schema="batched_eval_phase0_summary_v1", study_id=c.STUDY_ID, model_id=c.MODEL_ID,
                weights_sha256=c.WEIGHTS_SHA256, cpu_single=cpu, cpu_lane_windows=windows,
                cpu_reference=reference, dml_cells=cells, reading=reading, cpu_split=split_summary,
                cpu_cross_batch=single.get("cross_batch") if single else None,
                dml_cross_batch=dml.get("cross_batch") if dml else None,
                dml_process_fallback_warnings=len(dml.get("process_fallback_warnings", [])) if dml else None,
                dml_stderr_fallback_lines=list(dml_stderr_fallbacks or [])[:32],
                dml_repeat=repeat_summary(dml_repeat, dml),
                failures=failures, thresholds=dict(go=c.GO_RATIO, park=c.PARK_RATIO),
                caveats=["Network throughput ceilings from saved root inputs, not whole-game speed",
                         "DirectML outputs differ from CPU in float32; it is a separately identified implementation",
                         "No strength claim; no game, collection or training was run"])


def _fmt(value, digits=1):
    return "n/a" if not c.finite_number(value) else f"{value:,.{digits}f}"


def markdown(summary):
    lines = ["# Batched evaluation, Phase 0 results", "",
             "Measurement only (no games, no training). Model: cycle2_r0 (`%s`)." % c.WEIGHTS_SHA256[:12], ""]
    reading = summary["reading"]
    lines += ["## Predeclared reading", "",
              "- Decision: **%s**. %s" % (reading["decision"].upper(), reading["reason"]),
              "- Thresholds fixed before measuring: go at %.0fx or more, park below %.0fx, mixed in between." %
              (c.GO_RATIO, c.PARK_RATIO)]
    if summary["cpu_reference"]:
        ref = summary["cpu_reference"]
        lines.append("- CPU reference (four lanes, batch 1): %s positions/s (windows %s; valid %s)." %
                     (_fmt(ref["positions_per_second"]), ", ".join(_fmt(x) for x in ref["windows"]), ref["valid"]))
    if reading.get("best"):
        best = reading["best"]
        lines.append("- Best qualifying DirectML cell: %s B=%d, %.2fx (within numerical tolerances: %s)." % (
            best["implementation"], best["batch"], best["ratio"], best["numerics_passed"]))
    lane_best = reading.get("descriptive_best_lane_window")
    if lane_best:
        lines.append("- Descriptive only: against the best valid four-lane window (B=%d, %s positions/s) that cell "
                     "is %.2fx." % (lane_best["lane_batch"], _fmt(lane_best["lane_positions_per_second"]),
                                    lane_best["ratio"]))
    lines += ["", "## CPU, one lane (logical CPU 0)", "", "| B | positions/s | median ms | p95 ms | invariant |",
              "|---|---|---|---|---|"]
    for row in (summary["cpu_single"] or {}).get("rows", []):
        lines.append("| %d | %s | %s | %s | %s |" % (row["batch"], _fmt(row["positions_per_second"]),
                     _fmt(row["median_ms"], 2), _fmt(row["p95_ms"], 2), row["invariant"]))
    lines += ["", "## CPU, four concurrent lanes (CPUs 0, 2, 4, 6)", "", "| window | B | positions/s | median ms | p95 ms | valid |",
              "|---|---|---|---|---|---|"]
    for index, window in enumerate(summary["cpu_lane_windows"] or []):
        lines.append("| %d | %d | %s | %s | %s | %s |" % (index, window["batch"], _fmt(window["positions_per_second"]),
                     _fmt(window["median_ms"], 2), _fmt(window["p95_ms"], 2), window["valid"]))
    lines += ["", "## DirectML (RX 7800 XT)", "",
              "| impl | B | positions/s | x CPU ref | median ms | p95 ms | invariant | valid | within tolerances "
              "| device MB |", "|---|---|---|---|---|---|---|---|---|---|"]
    ratios = {(r["implementation"], r["batch"]): r["ratio"] for r in reading.get("cells", [])}
    for cell in summary["dml_cells"]:
        lines.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            cell["implementation"], cell["batch"], _fmt(cell["positions_per_second"]),
            _fmt(ratios.get((cell["implementation"], cell["batch"])), 2), _fmt(cell["median_ms"], 2),
            _fmt(cell["p95_ms"], 2), cell["invariant"], cell["valid"], cell["numerics_passed"],
            _fmt(cell["device_total_mb"], 0)))
    if summary.get("dml_stderr_fallback_lines"):
        lines.append("")
        lines.append("Backend fallback lines on the DirectML worker's stderr made every cell invalid.")
    repeat = summary.get("dml_repeat")
    if repeat:
        lines += ["", "Second-process repeat of the base-order outputs (descriptive): all equal %s; %s." % (
            repeat["all_equal"], ", ".join("%s B=%d %s" % (r["implementation"], r["batch"],
                                                          "equal" if r["equal"] else
                                                          "%d rows differ" % r["mismatched_rows"])
                                           for r in repeat["cells"]))]
    split = summary["cpu_split"]
    lines += ["", "## Lone CPU search: where network-call time goes", ""]
    if split:
        pooled = split["pooled"]
        if not split["observer_qualified"]:
            lines.append("- **Not usable:** the observer did not qualify (an inexact result or overhead above the "
                         "gate), so the split below is shown for diagnosis only.")
        lines += ["- Observer qualified: %s (all results exact: %s; pooled overhead ratio %.3f)." % (
                      split["observer_qualified"], split["all_results_exact"], split["observer_overhead"]["pooled_ratio"]),
                  "- %d decisions, %d network calls." % (pooled["decisions"], pooled["calls"]),
                  "- Network forward: %.1f%% of decision time (%.2f ms per call)." % (
                      100 * pooled["network_forward_share"], pooled["per_call_ms"]["network_forward"]),
                  "- Everything else: %.1f%% (Python host work %.1f%%; waiting on the native search and pipe %.1f%%)." % (
                      100 * pooled["non_network_share"], 100 * pooled["python_host_share"],
                      100 * pooled["shares"]["native_wait"]),
                  "- " + pooled["bound_note"]]
    else:
        lines.append("- Not available.")
    if summary["failures"]:
        lines += ["", "## Failures (preserved, not retried)", ""]
        lines += ["- %s: %s" % (k, v) for k, v in sorted(summary["failures"].items())]
    lines += ["", "## Caveats", ""] + ["- " + x for x in summary["caveats"]]
    return "\n".join(lines) + "\n"
