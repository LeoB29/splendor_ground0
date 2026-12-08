"""Start one GPU service process and several game host processes, wait, and record the run.

Production runs use only the DirectML factory and the production route checks. The fake
factory exists for model-free tests. Nothing here is approved to run on the GPU yet: the
qualification run (docs/engineering/splendorust_batched_gpu_service_phase1_20261207.md) comes first.
"""
from __future__ import annotations

import multiprocessing
from pathlib import Path
import time

from .common import FORWARD_FACTORY, PHYSICAL_BATCH, MAX_WAIT_SECONDS, canonical, digest, require, startup_guard
from .identity import scheduler_identity
from .journal import read_journal, seal
from .slab import Slab
from .service import service_process
from .host import host_process


SERVICE_GRACE_SECONDS = 60.0     # after the hosts, the service may still finish its journal


def stderr_fallbacks(path):
    """Phase 0's rule: any backend fallback line the native layer printed fails the run."""
    from tools.splendorust_gpu_probe_20261105.worker import is_backend_fallback
    if not Path(path).exists():
        return []
    text = Path(path).read_bytes().decode("utf-8", errors="replace")
    return [line[:2048] for line in text.splitlines() if is_backend_fallback(line)][:256]


def collect(out, hosts):
    """Seal every journal and add up the hosts' game counts (after every process has stopped)."""
    files = ["service_journal.jsonl"] + ["host_%02d.jsonl" % h for h in range(hosts)]
    seals, games, problems = {}, dict(ok=0, failed=0, not_started=0), []
    for name in files:
        if not (out / name).exists():
            problems.append(name + ": missing")
            continue
        seals[name] = seal(out / name)
        try:
            records = read_journal(out / name, finished=True)
        except ValueError as error:
            problems.append(name + ": " + str(error)[:300])
            continue
        if name.startswith("host_"):
            for key in games:
                games[key] += records[-1].get(key, 0)
    return seals, games, problems


def run(*, out_dir, games, play, hosts, slots_per_host, run_seconds, forward_factory=FORWARD_FACTORY,
        production=True, physical_batch=PHYSICAL_BATCH, max_wait_seconds=MAX_WAIT_SECONDS):
    guard = startup_guard()
    require(production == (forward_factory == FORWARD_FACTORY), "production runs use the DirectML route, tests do not")
    require(type(games) is list and games and len({g["game_id"] for g in games}) == len(games), "unique game ids")
    require(type(run_seconds) in (int, float) and run_seconds > 0, "finite run allowance")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)                 # every run gets a fresh folder
    scheduler = scheduler_identity(physical_batch=physical_batch, max_wait_seconds=float(max_wait_seconds),
                                   hosts=hosts, slots_per_host=slots_per_host)
    context = multiprocessing.get_context("spawn")
    slab = Slab.create(scheduler["slots"])
    processes, parent_ends = [], []
    summary = dict(kind="batched_gpu_run", scheduler=scheduler, guard=guard, games=len(games),
                   games_sha256=digest(games), production=production, forward_factory=forward_factory)
    try:
        service_hosts, host_specs = [], []
        for host_id in range(hosts):
            request_reader, request_writer = context.Pipe(duplex=False)
            reply_reader, reply_writer = context.Pipe(duplex=False)
            parent_ends += [request_reader, request_writer, reply_reader, reply_writer]
            first = host_id * slots_per_host
            service_hosts.append(dict(host_id=host_id, requests=request_reader, replies=reply_writer,
                                      first_slot=first, slot_count=slots_per_host))
            host_specs.append((dict(out_dir=str(out), slab_name=slab.name, slots=slab.slots, host_id=host_id,
                                    first_slot=first, slot_count=slots_per_host, production=production,
                                    play=play, games=games[host_id::hosts]), request_writer, reply_reader))
        service_spec = dict(out_dir=str(out), slab_name=slab.name, slots=slab.slots, forward_factory=forward_factory,
                            production=production, scheduler=scheduler)
        service = context.Process(target=service_process, args=(service_spec, service_hosts), name="gpu-service")
        service.start()
        processes.append(("service", service))
        for spec, request_writer, reply_reader in host_specs:
            process = context.Process(target=host_process, args=(spec, request_writer, reply_reader),
                                      name="game-host-%02d" % spec["host_id"])
            process.start()
            processes.append(("host_%02d" % spec["host_id"], process))
        for end in parent_ends:                     # children hold their own copies now
            end.close()
        parent_ends = []
        deadline = time.monotonic() + run_seconds
        for _, process in processes[1:]:                       # hosts first, then the service
            process.join(max(0.0, deadline - time.monotonic()))
        service.join(max(0.0, deadline - time.monotonic()) + SERVICE_GRACE_SECONDS)
        overrun = [name for name, process in processes if process.is_alive()]
        for name, process in processes:
            if process.is_alive():
                process.terminate()
                process.join(10.0)
        seals, counts, problems = collect(out, hosts)
        fallbacks = stderr_fallbacks(out / "service_stderr.log")
        summary.update(exit_codes={name: process.exitcode for name, process in processes},
                       run_allowance_exceeded=overrun, journals=seals, game_counts=counts,
                       record_problems=problems, stderr_fallback_lines=fallbacks)
        healthy = not overrun and not problems and not fallbacks and all(p.exitcode == 0 for _, p in processes)
        summary["status"] = "ok" if healthy else "failed"      # failed games are counted, not hidden
        return summary
    except BaseException as error:
        summary.update(status="failed", error=repr(error)[:2000])
        for _, process in processes:
            if process.is_alive():
                process.terminate()
                process.join(10.0)
        raise
    finally:
        for end in parent_ends:
            end.close()
        try:
            with (out / "run.json").open("x", encoding="utf-8") as stream:
                stream.write(canonical(summary) + "\n")
        finally:
            slab.close()
