"""A game host process: many games at once on threads, each driving its own native search
exactly as today, each with its own GPU slot. A failed game is recorded and never retried.

The game function is supplied by the caller as 'tools.module:function' with the signature
play(game, forward) -> JSON-safe dict. Plugging in the cycle-4 corrected-rules game is a later
step under the cycle-4 contract; this package does not play games itself.
"""
from __future__ import annotations

from collections import Counter, deque
import os
from pathlib import Path
import sys
import threading

from .common import digest, require, startup_guard, load_callable
from .client import HostLink
from .identity import validate_route
from .journal import Journal
from .slab import Slab


def play_one(link, play, game, record):
    forward = None
    row = dict(game_id=game["game_id"])
    try:
        forward = link.open_forward(game["game_id"])
        result = play(game, forward)
        receipts, receipts_sha256 = forward.take_receipts()
        row.update(status="ok", result=result, slot=forward.slot, callbacks=len(receipts), receipts_sha256=receipts_sha256)
    except BaseException as error:                 # preserved as a failure; no retry
        row.update(status="failed", error=repr(error)[:2000])
        if forward is not None:
            receipts, receipts_sha256 = forward.take_receipts()
            row.update(slot=forward.slot, callbacks=len(receipts), receipts_sha256=receipts_sha256, slot_retired=forward.retired)
    finally:
        if forward is not None:
            forward.release()
    record(row)
    return row["status"], bool(forward is not None and forward.retired)


def run_games(link, play, games, *, concurrency, record):
    """concurrency worker threads, one slot each. A worker whose slot was retired (a deadline
    miss) stops, so the slots left never run out; after a service failure no new game starts.
    Games that never started are recorded as not_started, not as failed."""
    require(type(concurrency) is int and 0 < concurrency <= len(link.seq), "one slot per game worker")
    todo, lock, counts, errors = deque(games), threading.Lock(), Counter(), []

    def take():
        with lock:
            return todo.popleft() if todo and link.failure is None else None

    def worker():
        try:
            while True:
                game = take()
                if game is None:
                    return
                status, retired = play_one(link, play, game, record)
                with lock:
                    counts[status] += 1
                if retired:
                    return
        except BaseException as error:           # a results-file failure: surfaced below
            errors.append(error)

    threads = [threading.Thread(target=worker, name="game-%d" % i, daemon=True) for i in range(concurrency)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()                             # every wait inside a game is bounded by its deadline
    if errors:
        raise RuntimeError("BATCHED_GPU_SERVICE: game worker failed") from errors[0]
    for game in todo:
        record(dict(game_id=game["game_id"], status="not_started",
                    reason="service failed" if link.failure is not None else "every slot retired"))
        counts["not_started"] += 1
    return dict(ok=counts["ok"], failed=counts["failed"], not_started=counts["not_started"])


def host_main(spec, requests, replies):
    """Process entry. Returns 0 if the service stayed healthy (games may still fail), else 3 or 4."""
    slab = link = results = None
    try:
        guard = startup_guard()
        results = Journal(Path(spec["out_dir"]) / ("host_%02d.jsonl" % spec["host_id"]), fsync_every=32)
        slab = Slab.attach(spec["slab_name"], spec["slots"])
        link = HostLink(requests, replies, slab, spec["host_id"], spec["first_slot"], spec["slot_count"])
        route = link.start()
        route_sha256 = validate_route(route, production=spec["production"])
        play = load_callable(spec["play"])
        results.write(dict(kind="start", host=spec["host_id"], pid=os.getpid(), route_sha256=route_sha256,
                           guard=guard, games=len(spec["games"]), games_sha256=digest(spec["games"])))
        counts = run_games(link, play, spec["games"], concurrency=spec["slot_count"],
                           record=lambda row: results.write(dict(row, kind="game")))
        healthy = link.failure is None
        results.write(dict(kind="end", status="ok" if healthy else "service_failed", late_replies=link.late_replies,
                           service_error=None if healthy else repr(link.failure)[:2000], **counts))
        return 0 if healthy else 4
    except BaseException as error:
        if results is not None:
            try:
                results.write(dict(kind="failure", host=spec.get("host_id"), error=repr(error)[:2000]))
            except BaseException:
                pass
        return 3
    finally:
        if link is not None:
            link.close()
        if results is not None:
            results.close()
        if slab is not None:
            slab.close()


def host_process(spec, requests, replies):
    sys.exit(host_main(spec, requests, replies))
