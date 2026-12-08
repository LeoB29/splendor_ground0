"""Phase 0 measurement worker: one mode per process, launched by control.py.

Every worker pins its CPUs, then calls verify_runtime_sources() once before
reading the panel or loading any model. No game is played, no data collected,
no model trained. Failures are written to failure.json and never retried.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import math
import os
import struct
import sys
import time
import traceback
from types import SimpleNamespace
import warnings

from . import common as c
from . import exactness, observer, panel as panel_module, runtime, stats

MODES = ("cpu_single", "cpu_lane", "dml", "dml_repeat", "split")


def validate_config(config):
    c.require(type(config) is dict and config.get("schema") == "batched_eval_worker_config_v1", "worker config schema")
    c.require(config.get("mode") in MODES and c.valid_item(config.get("panel")), "declared mode and bound panel")
    c.require(type(config.get("folder")) is str and type(config.get("cpus")) is list and config["cpus"] and
              all(type(x) is int and 0 <= x < os.cpu_count() for x in config["cpus"]), "folder and CPU pins")
    expected = {"cpu_single": [c.SINGLE_CPU], "split": [c.SINGLE_CPU], "dml": list(c.DML_CPUS),
                "dml_repeat": list(c.DML_CPUS)}
    if config["mode"] == "cpu_lane":
        lane = config.get("lane")
        c.require(type(lane) is int and 0 <= lane < len(c.LANE_CPUS) and config["cpus"] == [c.LANE_CPUS[lane]] and
                  type(config.get("go")) is str, "one predeclared lane pin and go signal")
    else:
        c.require(config["cpus"] == expected[config["mode"]], "predeclared CPU pins")
    if config["mode"] == "dml":
        c.require(c.valid_item(config.get("cpu_reference")), "bound CPU batch-1 reference outputs")
    if config["mode"] == "dml_repeat":
        cells = config.get("cells")
        c.require(type(cells) is list and cells and all(
            type(x) is dict and set(x) == {"implementation", "batch", "alpha_outputs"} and
            x["implementation"] in c.DML_IMPLEMENTATIONS and x["batch"] in c.DML_BATCHES and
            c.valid_item(x["alpha_outputs"]) for x in cells) and
            len({(x["implementation"], x["batch"]) for x in cells}) == len(cells),
            "declared DirectML cells to repeat, each with its bound first-process outputs")
    return config


def prebuilt(torch, tokens, batch):
    """P/B distinct physical batches covering the panel once, cycled during timing."""
    return [runtime.panel_tensor(torch, tokens, list(range(j * batch, (j + 1) * batch)))
            for j in range(c.PANEL_ROWS // batch)]


def warm(call, inputs, count):
    for j in range(count):
        call(inputs[j % len(inputs)])


def timed_loop(call, inputs, warmups, min_batches, min_seconds, clock=time.perf_counter_ns):
    """Warm up, then time whole batches until BOTH the count and the duration floors are met.

    Garbage collection runs before the timed batches and is disabled during
    them (restored afterwards), identically on every route.
    """
    c.require(inputs and type(min_batches) is int and min_batches > 0 and min_seconds >= 0, "timing plan")
    warm(call, inputs, warmups)
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    latencies = []
    try:
        floor_ns = int(min_seconds * 1e9)
        began = clock()
        while len(latencies) < min_batches or clock() - began < floor_ns:
            x = inputs[len(latencies) % len(inputs)]
            started = clock()
            call(x)
            latencies.append(clock() - started)
    finally:
        if enabled:
            gc.enable()
    return latencies


def run_timed(call, inputs, plan):
    return timed_loop(call, inputs, plan["warmups"], plan["min_batches"], plan["min_seconds"])


def round_orders(batches, rounds):
    return [list(batches) if r % 2 == 0 else list(reversed(batches)) for r in range(rounds)]


def unpack_rows(raw):
    c.require(len(raw) == c.PANEL_ROWS * c.OUTPUT_ROW_BYTES, "complete panel outputs")
    values = struct.unpack("<" + "f" * (c.PANEL_ROWS * c.OUTPUTS), raw)
    return [list(values[i * c.OUTPUTS:(i + 1) * c.OUTPUTS]) for i in range(c.PANEL_ROWS)]


def cpu_single(config, folder):
    import torch
    runtime.set_one_thread()
    loaded = panel_module.load(config["panel"])
    tokens = loaded["tokens"]
    memory = dict(after_panel=runtime.memory())
    model, manifest, _ = runtime.load_model()
    memory["model_loaded"] = runtime.memory()
    forward, graph = runtime.build_cpu_route(model, manifest, folder / "graph")
    parity = runtime.reproduce_r2_parity(forward)
    compiled = forward.compiled
    call = lambda x: runtime.cpu_call(torch, compiled, x)
    results, exact = {}, []
    with torch.inference_mode():
        for batch in c.CPU_BATCHES:
            suite = exactness.run_suite(
                lambda slots: runtime.output_rows(call(runtime.panel_tensor(torch, tokens, slots)), len(slots)),
                c.PANEL_ROWS, batch)
            exact.append(suite)
            results[str(batch)] = dict(exactness=exactness.public(suite),
                                       alpha_outputs=c.save_bytes(folder / ("alpha_cpu_b%03d.f32" % batch),
                                                                  suite["alpha_bytes"]))
        inputs = {b: prebuilt(torch, tokens, b) for b in c.CPU_BATCHES}
        rounds = {b: [] for b in c.CPU_BATCHES}
        memory["rounds"] = []
        for order in round_orders(c.CPU_BATCHES, c.CPU_TIMING["rounds"]):
            for batch in order:
                rounds[batch].append(run_timed(call, inputs[batch], c.CPU_TIMING))
                memory["rounds"].append(dict(batch=batch, **runtime.memory()))
    for batch in c.CPU_BATCHES:
        results[str(batch)].update(timing=stats.rounds_summary(rounds[batch], batch), latencies_ns=rounds[batch])
    memory["end"] = runtime.memory()
    return dict(mode="cpu_single", route="cpu_torchscript_frozen_one_thread", graph_identity=graph["identity"],
                graph_ir=graph["graph_ir"], graph_identity_matches_r2=True, r2_parity=parity, batches=results,
                cross_batch=exactness.cross_batch(exact), memory=memory, timing_plan=c.CPU_TIMING,
                scope="prepared host tensor -> frozen TorchScript forward -> host float32 copy; "
                      "Python list conversion excluded")


def wait_for_go(path, limit=900.0):
    """The controller publishes go.json by atomic rename; parsing is still retried until the deadline."""
    deadline = time.monotonic() + limit
    while True:
        c.require(time.monotonic() < deadline, "go signal within the lane wait limit")
        if path.exists():
            try:
                go = c.parse_json(path.read_bytes())
                break
            except (OSError, ValueError):      # StudyError and JSONDecodeError are ValueErrors
                pass
        time.sleep(0.02)
    c.require(type(go) is dict and go.get("schema") == "batched_eval_lane_go_v1" and
              c.finite_number(go.get("start_unix")), "lane go signal")
    return go


def sleep_until(unix):
    while True:
        remaining = unix - time.time()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 0.01) if remaining < 0.05 else remaining - 0.04)


def cpu_lane(config, folder):
    import torch
    runtime.set_one_thread()
    loaded = panel_module.load(config["panel"])
    tokens = loaded["tokens"]
    model, manifest, _ = runtime.load_model()
    forward, graph = runtime.build_cpu_route(model, manifest, folder / "graph")
    parity = runtime.reproduce_r2_parity(forward)
    compiled = forward.compiled
    call = lambda x: runtime.cpu_call(torch, compiled, x)
    windows = []
    with torch.inference_mode():
        inputs = {b: prebuilt(torch, tokens, b) for b in sorted({w[0] for w in c.LANE_WINDOWS})}
        for batch, values in inputs.items():
            warm(call, values, 20)
        c.save_json(folder / "ready.json", dict(pid=os.getpid(), lane=config["lane"], ready_unix=time.time()))
        go = wait_for_go(c.output_path(c.ROOT / config["go"]))
        start = go["start_unix"]
        for batch, seconds in c.LANE_WINDOWS:
            latencies = []
            gc.collect()
            enabled = gc.isenabled()
            gc.disable()
            try:
                sleep_until(start)
                # Wall clock only aligns the lanes; the span itself is measured monotonically.
                first_unix = time.time()
                first_ns = last_ns = time.perf_counter_ns()
                stop_ns = first_ns + int((start + seconds - first_unix) * 1e9)
                while last_ns < stop_ns:
                    x = inputs[batch][len(latencies) % len(inputs[batch])]
                    began = time.perf_counter_ns()
                    call(x)
                    last_ns = time.perf_counter_ns()
                    latencies.append(last_ns - began)
            finally:
                if enabled:
                    gc.enable()
            span_ns = last_ns - first_ns
            windows.append(dict(batch=batch, seconds=seconds, planned_start_unix=start, first_start_unix=first_unix,
                                last_end_unix=first_unix + span_ns / 1e9, span_ns=span_ns, latencies_ns=latencies,
                                memory=runtime.memory()))
            start = start + seconds + c.LANE_GAP_SECONDS
    return dict(mode="cpu_lane", lane=config["lane"], cpu=config["cpus"][0], graph_identity=graph["identity"],
                graph_ir=graph["graph_ir"], graph_identity_matches_r2=True, r2_parity=parity, windows=windows,
                memory=runtime.memory())


def dml(config, folder):
    """Every Python warning of the whole worker is recorded; a backend fallback anywhere invalidates every cell."""
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        return _dml(config, folder, captured)


def _dml(config, folder, captured):
    import torch
    from tools.splendorust_gpu_probe_20261105.worker import compare_outputs, state_digest, NUMERICAL
    runtime.set_one_thread()
    loaded = panel_module.load(config["panel"])
    tokens, legal = loaded["tokens"], loaded["legal"]
    reference = unpack_rows(c.read_bytes_bound(config["cpu_reference"]))
    model, manifest, _ = runtime.load_model()
    device, device_receipt, tdml = runtime.select_device()
    index = device_receipt["selected"]["index"]
    memory = dict(host_model_loaded=runtime.memory(), device_before_model=runtime.device_memory(tdml, index))
    with torch.inference_mode():    # as the qualified GPU16 route: the GPU copy is made in inference mode
        device_model = runtime.build_device_model(model, device)
    memory["device_model_loaded"] = runtime.device_memory(tdml, index)
    cells, cross = [], {}
    for implementation in c.DML_IMPLEMENTATIONS:
        routes, suites = {}, []
        for batch in c.DML_BATCHES:
            cell = dict(implementation=implementation, batch=batch, built=False, valid=False, invariant=False,
                        numerics_passed=False)
            cells.append(cell)
            mark = len(captured)
            try:
                with torch.inference_mode():
                    route, receipt = runtime.build_dml_route(device_model, device, batch, implementation,
                                                             folder / implementation)
                    suite = exactness.run_suite(
                        lambda slots: runtime.output_rows(runtime.dml_call(
                            torch, route, runtime.panel_tensor(torch, tokens, slots), device), len(slots)),
                        c.PANEL_ROWS, batch)
            except BaseException as error:
                kind = runtime.route_rejection(error)
                if kind is None:
                    raise
                cell.update(rejection=kind, error=repr(error)[:2048], traceback=traceback.format_exc()[-8192:])
                cell["warnings"], cell["fallback_warnings"] = runtime.fallback_warnings(captured[mark:])
                continue
            items, fallbacks = runtime.fallback_warnings(captured[mark:])
            candidate = unpack_rows(suite["alpha_bytes"])
            finite = all(math.isfinite(x) for row in candidate for x in row)
            if finite:
                numerics = compare_outputs(reference, candidate, legal)
                numerics = {k: v for k, v in numerics.items() if k not in (
                    "raw_policy_argmax_disagreements", "legal_argmax_disagreements")} | dict(
                    raw_policy_argmax_disagreement_count=len(numerics["raw_policy_argmax_disagreements"]),
                    legal_argmax_disagreement_count=len(numerics["legal_argmax_disagreements"]))
            else:   # a nonfinite route output is a valid negative, not a crash
                numerics = dict(passed=False, nonfinite_outputs=True)
            suites.append(suite)
            cell.update(built=True, compilation=receipt, exactness=exactness.public(suite),
                        invariant=suite["invariant"], finite_outputs=finite, numerics_against_cpu_batch1=numerics,
                        numerics_passed=numerics["passed"] is True, warnings=items, fallback_warnings=fallbacks,
                        alpha_outputs=c.save_bytes(folder / ("alpha_dml_%s_b%03d.f32" % (implementation, batch)),
                                                   suite["alpha_bytes"]),
                        valid=finite and not fallbacks)
            routes[batch] = route
        if suites:
            cross[implementation] = exactness.cross_batch(suites)
        rounds = {b: [] for b in routes}
        for order in round_orders(c.DML_BATCHES, c.DML_TIMING["rounds"]):
            for batch in order:
                if batch not in routes:
                    continue
                mark = len(captured)
                with torch.inference_mode():
                    latencies = run_timed(lambda x: runtime.dml_call(torch, routes[batch], x, device),
                                          prebuilt(torch, tokens, batch), c.DML_TIMING)
                items, fallbacks = runtime.fallback_warnings(captured[mark:])
                rounds[batch].append(latencies)
                cell = next(x for x in cells if x["implementation"] == implementation and x["batch"] == batch)
                cell.setdefault("timing_memory", []).append(dict(host=runtime.memory(),
                                                                 device=runtime.device_memory(tdml, index)))
                if items:
                    cell.setdefault("timing_warnings", []).extend(items)
                if fallbacks:
                    cell["valid"] = False
                    cell.setdefault("timing_fallback_warnings", []).extend(fallbacks)
        for batch, values in rounds.items():
            cell = next(x for x in cells if x["implementation"] == implementation and x["batch"] == batch)
            summary = stats.rounds_summary(values, batch)
            cell.update(timing=summary, positions_per_second=summary["positions_per_second"], latencies_ns=values)
        routes.clear()      # release the routes before the next implementation
        gc.collect()
    with torch.inference_mode():
        weights_after = state_digest(device_model, torch)
    c.require(weights_after == c.WEIGHTS_SHA256, "GPU weights unchanged after measurement")
    memory["host_end"] = runtime.memory()
    memory["device_end"] = runtime.device_memory(tdml, index)
    process_warnings, process_fallbacks = runtime.fallback_warnings(captured)
    if process_fallbacks:      # anywhere in the process, including model transfer: no cell is valid
        for cell in cells:
            cell.update(valid=False, invalidated_by_process_fallback=True)
    return dict(mode="dml", device=device_receipt, cells=cells, cross_batch=cross, numerical_tolerances=NUMERICAL,
                weights_after_sha256=weights_after, memory=memory, timing_plan=c.DML_TIMING,
                process_warnings=process_warnings, process_fallback_warnings=process_fallbacks,
                scope="prepared host tensor -> GPU -> full forward -> blocking host float32 copy; "
                      "Python list conversion excluded",
                implementation_note="full_transformer_primitives_v1 of tools/splendorust_gpu_probe_20261105; "
                                    "a separately identified implementation whose float32 outputs differ from CPU")


def dml_repeat(config, folder):
    """Descriptive: do the base-order outputs repeat byte for byte in a second, fresh process?"""
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        return _dml_repeat(config, folder, captured)


def _dml_repeat(config, folder, captured):
    import torch
    from tools.splendorust_gpu_probe_20261105.worker import state_digest
    runtime.set_one_thread()
    loaded = panel_module.load(config["panel"])
    tokens = loaded["tokens"]
    model, manifest, _ = runtime.load_model()
    device, device_receipt, tdml = runtime.select_device()
    with torch.inference_mode():    # as the qualified GPU16 route: the GPU copy is made in inference mode
        device_model = runtime.build_device_model(model, device)
    rows = []
    for spec in config["cells"]:
        expected = c.read_bytes_bound(spec["alpha_outputs"])
        implementation, batch = spec["implementation"], spec["batch"]
        with torch.inference_mode():
            route, receipt = runtime.build_dml_route(device_model, device, batch, implementation,
                                                     folder / implementation)
            raw = exactness.alpha_only(
                lambda slots: runtime.output_rows(runtime.dml_call(
                    torch, route, runtime.panel_tensor(torch, tokens, slots), device), len(slots)),
                c.PANEL_ROWS, batch)
        rows.append(dict(implementation=implementation, batch=batch, first_process=spec["alpha_outputs"],
                         repeat_sha256=c.sha256_bytes(raw), equal=raw == expected,
                         mismatched_rows=exactness.row_mismatches(raw, expected), compilation=receipt))
        route = None
    with torch.inference_mode():
        weights_after = state_digest(device_model, torch)
    c.require(weights_after == c.WEIGHTS_SHA256, "GPU weights unchanged after the repeat")
    items, fallbacks = runtime.fallback_warnings(captured)
    return dict(mode="dml_repeat", device=device_receipt, cells=rows, all_equal=all(r["equal"] for r in rows),
                warnings=items, fallback_warnings=fallbacks, weights_after_sha256=weights_after,
                descriptive_only=True, memory=runtime.memory())


def split(config, folder):
    from tools.splendorust_cycle2_live_recovery_20261201 import adapters as live, verifier
    runtime.set_one_thread()
    loaded = panel_module.load(config["panel"])
    decisions = loaded["panel"]["decisions"]
    model, manifest, _ = runtime.load_model()
    forward, graph = runtime.build_cpu_route(model, manifest, folder / "graph")
    parity = runtime.reproduce_r2_parity(forward)
    adoption = c.read_bound(c.ADOPTION)
    profile_item = adoption["research_profile"]
    document = c.read_bound(profile_item)
    expected = [verifier.read_decision_source(d["source"])["result"] for d in decisions]
    adapter = live.ModelOpponent(document, shared_from=SimpleNamespace(model=model, reference={}))
    try:
        adapter.forward = forward
        adapter.decision_guard = adapter.admission_guard = None
        context = dict(model_id=c.MODEL_ID, weights_sha256=c.WEIGHTS_SHA256, adapters={"search": adapter},
                       profiles={c.PROFILE_KEY: document}, profile_artifacts={c.PROFILE_KEY: profile_item},
                       control_profiles={}, control_profile_artifacts={}, request_started=None,
                       qualification_active=False, evidence_callback=lambda row: None)

        def request(decision):
            return dict(player="search", observer=decision["observer"], quota=512, pool=3, mode="legacy",
                        world_seed_label="A", encoding_seed_label="A", telemetry=True, model_id=c.MODEL_ID)

        def check(result, index, label):
            same = c.canonical(result) == c.canonical(expected[index])
            if not same:
                c.save_json_gz(folder / "mismatch" / ("%s_d%02d.json.gz" % (label, index)), result)
            return same

        warm = live._ordinary(context, request(decisions[0]))
        warm_exact = check(warm, 0, "warm")
        cells = []
        for cell_index, condition in enumerate(c.OBSERVER_CELLS):
            recorder = observer.Recorder() if condition == "observed" else None
            scope = observer.Instrumented(adapter, recorder) if recorder else nullcontext()
            walls, exact, calls = [], [], []
            with scope:
                for index, decision in enumerate(decisions):
                    owner = "cell%d_d%02d" % (cell_index, index)
                    started = time.perf_counter_ns()
                    if recorder:
                        with recorder.span("decision_total", owner=owner):
                            result = live._ordinary(context, request(decision))
                    else:
                        result = live._ordinary(context, request(decision))
                    walls.append((time.perf_counter_ns() - started) / 1e9)
                    exact.append(check(result, index, "cell%d" % cell_index))
                    calls.append(result["diagnostics"]["inference_calls"])
            row = dict(condition=condition, walls=walls, exact=exact, inference_calls=calls)
            if recorder:
                snapshot = recorder.snapshot(scope="lone CPU search, cell %d" % cell_index)
                row["spans"] = c.save_json_gz(folder / ("spans_cell%d.json.gz" % cell_index), snapshot)
                splits = observer.split_decisions(snapshot["events"])
                c.require([s["calls"] for s in splits] == calls, "span callbacks equal recorded inference calls")
                row["splits"] = splits
                row["aggregate"] = observer.aggregate(splits)
            cells.append(row)
    finally:
        adapter.close()
    native_exit = adapter.proc.poll()
    all_exact = warm_exact and all(all(x["exact"]) for x in cells)
    overhead = stats.observer_overhead(cells)
    observed = [s for x in cells if x["condition"] == "observed" for s in x["splits"]]
    return dict(mode="split", graph_identity=graph["identity"], graph_ir=graph["graph_ir"],
                graph_identity_matches_r2=True, r2_parity=parity,
                decisions=[dict(game_id=d["game_id"], ply=d["ply"], source=d["source"],
                                r2_decision_seconds=d["r2_decision_seconds"]) for d in decisions],
                warm_exact=warm_exact, cells=cells, all_results_exact=all_exact, observer_overhead=overhead,
                observer_qualified=all_exact and overhead["passed"],
                pooled_split=observer.aggregate(observed), native_exit_code=native_exit,
                scope="the frozen R2 decision function (_ordinary) for cycle2_r0 search512; transport "
                      "packing and the per-decision forensic journal of the live service are outside the clock")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--config-sha256", required=True)
    args = parser.parse_args(argv)
    raw = c.resolve(args.config).read_bytes()
    c.require(c.sha256_bytes(raw) == args.config_sha256, "bound worker config")
    config = validate_config(c.parse_json(raw))
    folder = c.output_path(c.resolve(config["folder"]))
    c.require(folder.is_dir() and not (folder / "result.json").exists(), "fresh worker folder")
    try:
        cpus = runtime.pin(config["cpus"])
        from tools import future_training_rules_20261021 as guard
        sources = guard.verify_runtime_sources()
        c.save_json(folder / "runtime_sources.json", dict(
            sources=sources, ruleset_id=guard.RULESET_ID, catalogue_sha256=guard.CATALOGUE_SHA256,
            turn_contract=guard.TURN_CONTRACT, origin="generated_under_declared_rules", pid=os.getpid(),
            python=sys.executable, cpus=cpus, started_unix=time.time()))
        handler = dict(cpu_single=cpu_single, cpu_lane=cpu_lane, dml=dml, dml_repeat=dml_repeat,
                       split=split)[config["mode"]]
        result = handler(config, folder)
        result.update(config=config, runtime_sources=c.artifact(folder / "runtime_sources.json"),
                      finished_unix=time.time())
        c.save_json(folder / "result.json", result)
        return 0
    except BaseException as error:
        c.save_json(folder / "failure.json", dict(error=repr(error)[:4096], traceback=traceback.format_exc(),
                                                  pid=os.getpid(), failed_unix=time.time(), retries=0))
        return 1


if __name__ == "__main__":
    sys.exit(main())
