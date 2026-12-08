"""Phase 0 controller.

  python -B -m tools.splendorust_batched_eval_20261205.control prepare
      Model-free: authenticate sources and write the small saved-input panel.
  python -B -m tools.splendorust_batched_eval_20261205.control run --approved "<user's words>"
      Measurements. Needs the user's explicit go-ahead (recorded verbatim).

Phases run once each, in a fixed order, with no retry: CPU one lane, CPU four
lanes, DirectML (then a descriptive second-process repeat), lone CPU search
split. The controller pins itself to the efficiency cores (as the R2
controllers were), never touches the model, refuses to start on a busy
machine, and always kills its workers and writes a summary, even on failure.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
import traceback

import psutil

from . import common as c
from . import analysis, panel as panel_module

CONTROLLER_CPUS = tuple(range(12, 20))
QUIET_PROCESS_RECORD = 40


def package_sources():
    folder = c.ROOT / "tools" / "splendorust_batched_eval_20261205"
    return [c.artifact(p) for p in sorted(folder.rglob("*.py")) if "__pycache__" not in p.parts]


def worker_config(mode, folder, panel_item, cpus, **extra):
    return dict(schema="batched_eval_worker_config_v1", mode=mode, folder=c.relative(folder),
                panel=panel_item, cpus=list(cpus), **extra)


def launch(folder, config):
    folder = c.output_path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    item = c.save_json(folder / "config.json", config)
    stdout = c.output_path(folder / "stdout.log").open("xb")
    stderr = c.output_path(folder / "stderr.log").open("xb")
    command = [sys.executable, "-B", "-m", c.PACKAGE + ".worker", "--config", item["path"],
               "--config-sha256", item["sha256"]]
    process = subprocess.Popen(command, cwd=c.ROOT, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return dict(folder=folder, process=process, streams=(stdout, stderr), started=time.time(), command=command,
                config=item)


def kill_tree(process):
    try:
        root = psutil.Process(process.pid)
        for child in root.children(recursive=True):
            child.kill()
        root.kill()
    except psutil.NoSuchProcess:
        pass


def finish(job, timeout):
    """Wait in 1 s steps (so Ctrl+C is delivered promptly on Windows); kill at the cap or on interruption."""
    process = job["process"]
    timed_out = False
    deadline = job["started"] + timeout
    try:
        while process.poll() is None:
            if time.time() >= deadline:
                timed_out = True
                kill_tree(process)
                process.wait(timeout=30)
                break
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
    except BaseException:
        kill_tree(process)      # the job stays in the caller's active list and is finished again there
        raise
    for stream in job["streams"]:
        if not stream.closed:
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
    folder = job["folder"]
    result = folder / "result.json"
    failure = folder / "failure.json"
    record = dict(folder=c.relative(folder), exit_code=process.returncode, timed_out=timed_out,
                  started_unix=job["started"], finished_unix=time.time(), config=job["config"],
                  result=c.artifact(result) if result.exists() else None,
                  failure=c.artifact(failure) if failure.exists() else None)
    record["passed"] = process.returncode == 0 and not timed_out and record["result"] is not None
    return record


def system_snapshot():
    memory = psutil.virtual_memory()
    return dict(logical_cpus=psutil.cpu_count(), physical_cpus=psutil.cpu_count(logical=False),
                cpu_percent_1s=psutil.cpu_percent(interval=1.0), available_memory_bytes=memory.available,
                total_memory_bytes=memory.total, free_disk_bytes=shutil.disk_usage(c.ROOT).free,
                unix=time.time())


def quiet_verdict(system_percent, processes, own_pid):
    """Pure rule: low total CPU, no native search binary running, no other busy Python process."""
    natives = [p for p in processes if str(p.get("name") or "").casefold() in c.NATIVE_SEARCH_NAMES]
    busy = [p for p in processes if str(p.get("name") or "").casefold().startswith("python")
            and p.get("pid") != own_pid and c.finite_number(p.get("cpu_percent"))
            and p["cpu_percent"] > c.QUIET_MAX_OTHER_PYTHON_CPU_PERCENT]
    passed = (c.finite_number(system_percent) and system_percent <= c.QUIET_MAX_SYSTEM_CPU_PERCENT
              and not natives and not busy)
    return dict(passed=passed, system_cpu_percent=system_percent, native_search_processes=natives,
                busy_python_processes=busy,
                limits=dict(system_cpu_percent=c.QUIET_MAX_SYSTEM_CPU_PERCENT,
                            other_python_cpu_percent=c.QUIET_MAX_OTHER_PYTHON_CPU_PERCENT,
                            native_search_names=list(c.NATIVE_SEARCH_NAMES)))


def quiet_check():
    """Sample the whole machine for QUIET_SAMPLE_SECONDS before anything is created."""
    tracked = []
    for proc in psutil.process_iter(["pid", "name"]):
        if proc.pid == 0:          # the Windows idle pseudo-process
            continue
        try:
            proc.cpu_percent(None)
            tracked.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    system = psutil.cpu_percent(interval=c.QUIET_SAMPLE_SECONDS)
    rows = []
    for proc in tracked:
        try:
            rows.append(dict(pid=proc.pid, name=proc.info["name"], cpu_percent=proc.cpu_percent(None)))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    verdict = quiet_verdict(system, rows, os.getpid())
    verdict.update(sample_seconds=c.QUIET_SAMPLE_SECONDS,
                   busiest_processes=sorted(rows, key=lambda r: -r["cpu_percent"])[:QUIET_PROCESS_RECORD])
    return verdict


def stderr_fallbacks(folder):
    """Backend fallback lines a native layer may print outside Python's warnings."""
    from tools.splendorust_gpu_probe_20261105.worker import is_backend_fallback
    path = c.output_path(folder) / "stderr.log"
    if not path.exists():
        return []
    text = path.read_bytes().decode("utf-8", errors="replace")
    return [line[:2048] for line in text.splitlines() if is_backend_fallback(line)]


def repeat_cells(dml_result, stderr_lines):
    """Cells eligible for the descriptive second-process repeat: built, valid and invariant."""
    if stderr_lines:            # a stderr fallback invalidates every cell
        return []
    return [dict(implementation=x["implementation"], batch=x["batch"], alpha_outputs=x["alpha_outputs"])
            for x in dml_result["cells"] if x.get("valid") is True and x.get("invariant") is True
            and c.valid_item(x.get("alpha_outputs"))]


def run_lanes(run, panel_item, timeout, start, done):
    jobs = []
    go = run / "cpu_lanes" / "go.json"
    for lane, cpu in enumerate(c.LANE_CPUS):
        folder = run / "cpu_lanes" / ("lane_%d" % lane)
        jobs.append(start(folder, worker_config("cpu_lane", folder, panel_item, [cpu], lane=lane,
                                                go=c.relative(go))))
    started = time.time()
    while not all((j["folder"] / "ready.json").exists() for j in jobs):
        if any(j["process"].poll() is not None for j in jobs) or time.time() - started > timeout / 2:
            break
        time.sleep(0.2)
    ready = all((j["folder"] / "ready.json").exists() for j in jobs)
    if ready:
        c.publish_json(go, dict(schema="batched_eval_lane_go_v1", start_unix=time.time() + 3.0))
    else:
        for job in jobs:
            kill_tree(job["process"])
    records = [done(j, timeout) for j in jobs]
    return dict(ready=ready, lanes=records, passed=ready and all(r["passed"] for r in records))


def admit(run_name):
    """Every precondition, checked before the run folder exists (a refused start leaves nothing behind)."""
    c.require(type(run_name) is str and re.fullmatch(r"run_\d{2}", run_name) is not None, "run folder name run_NN")
    psutil.Process().cpu_affinity(list(CONTROLLER_CPUS))
    c.require(sorted(psutil.Process().cpu_affinity()) == list(CONTROLLER_CPUS), "controller on the efficiency cores")
    from tools import future_training_rules_20261021 as guard
    sources = guard.verify_runtime_sources()
    panel_item = c.artifact(c.resolve(c.PANEL["path"]))
    c.require(panel_item == c.PANEL, "the pinned saved-input panel")
    panel_module.load(panel_item)
    run = c.output_path(c.OUT / run_name)
    c.require(not run.exists(), "fresh run folder; a run is never repeated in place")
    snapshot = system_snapshot()
    c.require(snapshot["free_disk_bytes"] >= c.MIN_FREE_BYTES, "free disk margin")
    quiet = quiet_check()
    c.require(quiet["passed"], "quiet machine before measuring (system CPU %.1f%%, native searches %s, busy Python %s)"
              % (quiet["system_cpu_percent"], [p["pid"] for p in quiet["native_search_processes"]],
                 [(p["pid"], p["cpu_percent"]) for p in quiet["busy_python_processes"]]))
    return run, panel_item, sources, snapshot, quiet


def study_bytes():
    return sum(p.stat().st_size for p in c.OUT.rglob("*") if p.is_file())


def run(approved, *, run_name="run_01"):
    c.require(type(approved) is str and approved.strip(), "the user's explicit go-ahead, recorded verbatim")
    run, panel_item, sources, snapshot, quiet = admit(run_name)
    run.mkdir(parents=True)
    receipt = c.save_json(run / "run_receipt.json", dict(
        schema="batched_eval_run_receipt_v1", approved_words=approved, brief=c.artifact(c.resolve(c.BRIEF)),
        protocol=c.artifact(c.resolve(c.PROTOCOL)), package_sources=package_sources(), panel=panel_item,
        runtime_sources=sources, system=snapshot, quiet_machine=quiet, controller_cpus=list(CONTROLLER_CPUS),
        python=sys.executable, retries_allowed=0))
    records, failures, results, active = {}, {}, {}, []
    dml_stderr = None
    interrupted = None

    def start(folder, config):
        job = launch(folder, config)
        active.append(job)
        return job

    def done(job, timeout):
        record = finish(job, timeout)
        active.remove(job)      # only once the worker has really exited
        return record

    def single_phase(name, config_mode, cpus, **extra):
        folder = run / name
        record = done(start(folder, worker_config(config_mode, folder, panel_item, cpus, **extra)),
                      c.WORKER_TIMEOUT_SECONDS[name])
        records[name] = record
        if record["passed"]:
            results[name] = c.read_bound(record["result"])
        else:
            failures[name] = "exit %s, timed_out %s, failure file %s" % (
                record["exit_code"], record["timed_out"], record["failure"] and record["failure"]["path"])
        return record["passed"]

    try:
        if single_phase("cpu_single", "cpu_single", [c.SINGLE_CPU]):
            records["system_before_lanes"] = system_snapshot()
            lanes = run_lanes(run, panel_item, c.WORKER_TIMEOUT_SECONDS["cpu_lanes"], start, done)
            records["cpu_lanes"] = lanes
            if lanes["passed"]:
                results["cpu_lanes"] = [c.read_bound(r["result"]) for r in lanes["lanes"]]
            else:
                failures["cpu_lanes"] = "lanes ready %s; lane exits %s" % (
                    lanes["ready"], [r["exit_code"] for r in lanes["lanes"]])
            records["system_before_dml"] = system_snapshot()
            reference = results["cpu_single"]["batches"]["1"]["alpha_outputs"]
            single_phase("dml", "dml", list(c.DML_CPUS), cpu_reference=reference)
            dml_stderr = stderr_fallbacks(run / "dml")
            cells = repeat_cells(results["dml"], dml_stderr) if "dml" in results else []
            if cells:
                single_phase("dml_repeat", "dml_repeat", list(c.DML_CPUS), cells=cells)
            records["system_before_split"] = system_snapshot()
            single_phase("split", "split", [c.SINGLE_CPU])
    except BaseException as error:      # including Ctrl+C: preserve what exists, never retry
        failures["controller"] = repr(error)[:2048]
        records["controller_traceback"] = traceback.format_exc()[-8192:]
        if not isinstance(error, Exception):
            interrupted = error
    finally:
        for job in list(active):
            kill_tree(job["process"])
            try:
                records.setdefault("aborted_workers", []).append(done(job, 1.0))
            except BaseException as error:
                records.setdefault("abort_errors", []).append(repr(error)[:512])
    if "dml" in results and dml_stderr is None:
        failures["dml_stderr_scan"] = "the DirectML worker's stderr was never scanned for fallback lines"
    try:
        summary = analysis.summarize(results.get("cpu_single"), results.get("cpu_lanes"), results.get("dml"),
                                     results.get("split"), failures, dml_repeat=results.get("dml_repeat"),
                                     dml_stderr_fallbacks=dml_stderr)
    except BaseException as error:
        failures["summary"] = repr(error)[:2048]
        summary = dict(schema="batched_eval_phase0_summary_v1", study_id=c.STUDY_ID, failures=failures,
                       reading=dict(decision="incomplete", reason="summary failed: " + repr(error)[:512]),
                       summary_traceback=traceback.format_exc()[-8192:])
    summary.update(run_receipt=receipt, workers=records)
    total = study_bytes()
    summary.update(study_bytes=total, study_byte_cap=c.MAX_STUDY_BYTES, within_byte_cap=total <= c.MAX_STUDY_BYTES)
    if total > c.MAX_STUDY_BYTES:      # reported as a failure (exit code 1), never as a measurement result
        summary.setdefault("failures", {})["study_bytes"] = "study root %d bytes exceeds the %d-byte cap" % (
            total, c.MAX_STUDY_BYTES)
    item = c.save_json(run / "results.json", summary)
    try:
        text = analysis.markdown(summary)
    except BaseException as error:
        text = "# Batched evaluation, Phase 0 results\n\nReport rendering failed (%r); see results.json.\n" % error
    markdown_item = c.save_text(run / "results.md", text)
    print(text)
    print("results:", item["path"], item["sha256"])
    print("report:", markdown_item["path"], "| study bytes:", total)
    if interrupted is not None:
        raise interrupted
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    go = sub.add_parser("run")
    go.add_argument("--approved", required=True, help="the user's explicit go-ahead, verbatim")
    go.add_argument("--run-name", default="run_01", help="a new run folder name, run_NN (never reused)")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        item = panel_module.build()
        print("panel:", item["path"], item["bytes"], item["sha256"])
        return 0
    summary = run(args.approved, run_name=args.run_name)
    return 0 if not summary["failures"] else 1


if __name__ == "__main__":
    sys.exit(main())
