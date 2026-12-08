"""The GPU service process: gathers single positions from many games into one fixed batch.

Rules (Phase 1 brief): one fixed physical batch with zero-row padding; each game has at most
one outstanding row; rows are placed first-come first-served; a batch starts when it is full
or when its oldest row has waited MAX_WAIT_SECONDS. Any forward error, warning, wrong shape,
non-finite output or protocol violation fails the whole service: every waiting game gets a
failure, nothing is retried and nothing falls back to the CPU.
"""
from __future__ import annotations

from collections import defaultdict, deque
import os
from pathlib import Path
import sys
import time
import traceback
import warnings

from .common import TOKENS, OUTPUTS, digest, require, startup_guard, load_callable
from .identity import validate_route
from .journal import Journal, BatchWriter
from .slab import Slab
from . import wire


class Gather:
    """First-come first-served rows waiting for the next batch."""
    def __init__(self, capacity, max_wait):
        self.capacity, self.max_wait = capacity, max_wait
        self.rows = deque()                      # (host_id, slot, seq, arrived)

    def __len__(self):
        return len(self.rows)

    def add(self, host_id, slot, seq, now):
        self.rows.append((host_id, slot, seq, now))

    def due(self, now):
        return len(self.rows) >= self.capacity or (bool(self.rows) and now - self.rows[0][3] >= self.max_wait)

    def timeout(self, now):
        return None if not self.rows else max(0.0, self.rows[0][3] + self.max_wait - now)

    def take(self):
        return [self.rows.popleft() for _ in range(min(self.capacity, len(self.rows)))]

    def drop_host(self, host_id):
        kept = [row for row in self.rows if row[0] != host_id]
        dropped = len(self.rows) - len(kept)
        self.rows = deque(kept)
        return dropped


class BatchService:
    def __init__(self, forward, route, scheduler, slab, hosts, writer, *, clock=time.perf_counter, idle_poll=0.5):
        import numpy
        self.numpy = numpy
        self.capacity = route["physical_batch"]
        require(scheduler["physical_batch"] == self.capacity and scheduler["slots"] == slab.slots, "scheduler matches route and slab")
        self.forward, self.slab, self.writer, self.clock, self.idle_poll = forward, slab, writer, clock, idle_poll
        self.gather = Gather(self.capacity, scheduler["max_wait_seconds"])
        self.route_sha256 = digest(route)
        self.hosts, self.owner = {}, {}
        for host in hosts:
            host_id = host["host_id"]
            require(host_id not in self.hosts, "unique host")
            for slot in range(host["first_slot"], host["first_slot"] + host["slot_count"]):
                require(0 <= slot < slab.slots and slot not in self.owner, "disjoint slot ranges inside the slab")
                self.owner[slot] = host_id
            self.hosts[host_id] = host
        self.open = set(self.hosts)
        self.last_seq = [0] * slab.slots
        self.pending = set()
        self.batches = self.rows = 0
        self.closed_hosts, self.lost_hosts = [], []

    # -- connections -------------------------------------------------------------------------
    def announce(self, route):
        for host_id in sorted(self.open):
            self._send(host_id, wire.encode_ready(route))

    def _send(self, host_id, message):
        try:
            self.hosts[host_id]["replies"].send_bytes(message)
        except (BrokenPipeError, EOFError, OSError) as error:
            self._lose(host_id, "reply pipe: " + repr(error))

    def _lose(self, host_id, why):
        if host_id in self.open:
            self.open.discard(host_id)
            dropped = self.gather.drop_host(host_id)
            self.pending -= {slot for slot, owner in self.owner.items() if owner == host_id}
            self.lost_hosts.append(host_id)
            self.writer.submit(dict(kind="host_lost", host=host_id, dropped_rows=dropped, why=why[:500]), None, None)
            self._close_ends(host_id)

    def _bye(self, host_id):
        self.open.discard(host_id)
        # Rows still queued belong to games that already timed out and retired their slot.
        dropped = self.gather.drop_host(host_id)
        self.pending -= {slot for slot, owner in self.owner.items() if owner == host_id}
        self.closed_hosts.append(host_id)
        self.writer.submit(dict(kind="host_closed", host=host_id, dropped_rows=dropped), None, None)
        self._close_ends(host_id)

    def _close_ends(self, host_id):
        for end in ("replies", "requests"):
            try:
                self.hosts[host_id][end].close()
            except OSError:
                pass

    def handle(self, host_id, message, now):
        kind, value = wire.decode(message)
        if kind == "bye":
            self._bye(host_id)
            return
        require(kind == "requests", "hosts send only requests and bye")
        for slot, seq in value:
            require(self.owner.get(slot) == host_id, "slot belongs to the sending host")
            require(slot not in self.pending, "one outstanding row per game slot")
            require(seq == self.last_seq[slot] + 1, "consecutive request sequence per slot")
            self.last_seq[slot] = seq
            self.pending.add(slot)
            self.gather.add(host_id, slot, seq, now)

    def _drain(self, host_id):
        connection = self.hosts[host_id]["requests"]
        while host_id in self.open:
            try:
                if not connection.poll():
                    return
                message = connection.recv_bytes()
            except (EOFError, OSError) as error:
                self._lose(host_id, "request pipe: " + repr(error))
                return
            self.handle(host_id, message, self.clock())

    # -- batches -------------------------------------------------------------------------------
    def dispatch(self):
        numpy = self.numpy
        rows = self.gather.take()
        batch = numpy.zeros((self.capacity, TOKENS), dtype="<f4")
        for position, (_, slot, _, _) in enumerate(rows):
            batch[position] = self.slab.inputs[slot]
        self.writer.check()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            started = time.perf_counter_ns()
            out = self.forward(batch)
            finished = time.perf_counter_ns()
        require(not caught, "no warning during the GPU forward: " + (str(caught[0].message)[:300] if caught else ""))
        require(isinstance(out, numpy.ndarray) and out.shape == (self.capacity, OUTPUTS) and out.dtype == numpy.dtype("<f4"),
                "GPU output shape and float32 type")
        require(bool(numpy.isfinite(out).all()), "finite GPU outputs, padding rows included")
        self.batches += 1
        self.rows += len(rows)
        replies = defaultdict(list)
        for position, (host_id, slot, seq, _) in enumerate(rows):
            self.slab.outputs[slot] = out[position]
            self.pending.discard(slot)
            replies[host_id].append((slot, seq, position))
        mapping = [[host_id, slot, seq] for host_id, slot, seq, _ in rows]
        self.writer.submit(dict(kind="batch", batch=self.batches, rows=len(rows), mapping_sha256=digest(mapping),
                                forward_ns=finished - started), batch, out)
        for host_id in sorted(replies):
            if host_id in self.open:
                self._send(host_id, wire.encode_done(self.batches, replies[host_id]))

    def run(self):
        from multiprocessing.connection import wait
        while self.open:
            # Read every message already waiting before deciding, so a due batch also takes the
            # rows that arrived during the previous forward (wait 0 when a batch is already due).
            readers = {self.hosts[h]["requests"]: h for h in self.open}
            now = self.clock()
            timeout = 0.0 if self.gather.due(now) else self.gather.timeout(now)
            for connection in wait(list(readers), self.idle_poll if timeout is None else timeout):
                self._drain(readers[connection])
            if self.open and self.gather.due(self.clock()):
                self.dispatch()
        require(not self.gather and not self.pending, "no row left behind for a connected host")

    def broadcast_failure(self, reason):
        for host_id in sorted(self.open):
            try:
                self.hosts[host_id]["replies"].send_bytes(wire.encode_failure(reason))
            except (BrokenPipeError, EOFError, OSError):
                pass
        self.open.clear()


def service_main(spec, hosts, notes=None):
    """Returns 0 when every host has finished cleanly, 3 on any service failure."""
    journal = writer = slab = service = None
    try:
        guard = startup_guard()
        journal = Journal(Path(spec["out_dir"]) / "service_journal.jsonl")
        slab = Slab.attach(spec["slab_name"], spec["slots"])
        rules = {k: guard[k] for k in ("ruleset_id", "catalogue_sha256", "turn_contract", "sources_sha256")}
        forward, route = load_callable(spec["forward_factory"])(physical_batch=spec["scheduler"]["physical_batch"], rules=rules)
        route_sha256 = validate_route(route, production=spec["production"])
        require(route["rules"] == rules, "route bound to this process's verified rules")
        journal.write(dict(kind="start", route=route, route_sha256=route_sha256, scheduler=spec["scheduler"],
                           guard=guard, pid=os.getpid(), python=sys.version.split()[0], notes=notes or {}))
        journal.sync()
        writer = BatchWriter(journal)
        service = BatchService(forward, route, spec["scheduler"], slab, hosts, writer)
        service.announce(route)
        service.run()
        writer.drain()
        final_check = getattr(forward, "final_check", None)        # e.g. GPU weights unchanged
        final = final_check() if final_check is not None else None
        journal.write(dict(kind="end", status="ok", batches=service.batches, rows=service.rows, final_check=final,
                           closed_hosts=sorted(service.closed_hosts), lost_hosts=sorted(service.lost_hosts)))
        return 0
    except BaseException as error:
        reason = "service failure (no retry, no CPU fallback): " + repr(error)
        if service is not None:
            service.broadcast_failure(reason)
        else:
            for host in hosts:
                try:
                    host["replies"].send_bytes(wire.encode_failure(reason))
                except (BrokenPipeError, EOFError, OSError):
                    pass
        if writer is not None:
            try:
                writer.drain()
            except BaseException:
                pass
        if journal is not None:
            try:
                journal.write(dict(kind="failure", error=repr(error)[:2000], traceback=traceback.format_exc()[-4000:],
                                   batches=getattr(service, "batches", 0)))
            except BaseException:
                pass
        return 3
    finally:
        if journal is not None:
            journal.close()
        if slab is not None:
            slab.close()


def _capture_stderr(path):
    """Send this process's stderr (Python and native layers) to a file the launcher scans for
    backend fallback lines, as Phase 0 did; done before torch or DirectML load."""
    log = open(path, "xb", buffering=0)
    os.dup2(log.fileno(), 2)
    try:
        import ctypes
        import msvcrt
        ctypes.windll.kernel32.SetStdHandle(-12, msvcrt.get_osfhandle(2))     # STD_ERROR_HANDLE
    except (ImportError, AttributeError, OSError):
        pass
    sys.stderr = open(2, "w", encoding="utf-8", errors="replace", buffering=1, closefd=False)
    return log


def _fine_timer():
    """1 ms timer resolution for this process, so the 2 ms gather wait is not a 15.6 ms tick."""
    try:
        import ctypes
        winmm = ctypes.WinDLL("winmm")
        return winmm if winmm.timeBeginPeriod(1) == 0 else None
    except (ImportError, AttributeError, OSError):
        return None


def service_process(spec, hosts):
    """Process entry (launcher only)."""
    log = _capture_stderr(Path(spec["out_dir"]) / "service_stderr.log")
    timer = _fine_timer()
    try:
        code = service_main(spec, hosts, notes=dict(stderr_file="service_stderr.log", timer_1ms=timer is not None))
    finally:
        if timer is not None:
            timer.timeEndPeriod(1)
        sys.stderr.flush()
        log.close()
    sys.exit(code)
