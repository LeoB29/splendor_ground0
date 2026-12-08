"""Game-side client. GpuForward.infer(adapter, tokens, batch) has the same signature and the
same return type as the frozen CPU FrozenForward.infer, so the existing decision code, its
per-callback hashing and its records stay unchanged; only where the network runs changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
import time

from .common import TOKENS, STARTUP_SECONDS, digest, require
from .identity import validate_route
from . import wire


@dataclass
class _Wait:
    seq: int
    event: threading.Event = field(default_factory=threading.Event)
    receipt: object = None


def deadline_of(adapter):
    """The decision's absolute perf_counter deadline. Every GPU wait is bounded by it."""
    for name in ("active_deadline", "deadline"):
        value = getattr(adapter, name, None)
        if value is not None:
            require(type(value) in (int, float) and math.isfinite(value), "finite decision deadline")
            return float(value)
    raise ValueError("BATCHED_GPU_SERVICE: every GPU callback needs a finite decision deadline")


class HostLink:
    """One per host process: the two pipes to the service, the slab, and the reply reader thread."""
    def __init__(self, requests, replies, slab, host_id, first_slot, slot_count):
        require(0 <= first_slot and first_slot + slot_count <= slab.slots and slot_count > 0, "host slot range")
        self.requests, self.replies, self.slab, self.host_id = requests, replies, slab, host_id
        self.lock, self.send_lock = threading.Lock(), threading.Lock()
        self.free = list(range(first_slot + slot_count - 1, first_slot - 1, -1))
        self.seq = {slot: 0 for slot in self.free}
        self.waiting, self.retired, self.outbox = {}, set(), []
        self.failure, self.closing, self.late_replies = None, False, 0
        self.route = self.route_sha256 = self.thread = None

    def start(self, startup_seconds=STARTUP_SECONDS):
        require(self.replies.poll(startup_seconds), "service ready within the startup allowance")
        kind, value = wire.decode(self.replies.recv_bytes())
        if kind == "failure":
            raise RuntimeError("Batched GPU service failed before ready: " + value)
        require(kind == "ready", "first service message is ready")
        self.route_sha256 = validate_route(value, production=False)
        self.route = value
        self.thread = threading.Thread(target=self._reader, name="gpu-replies-%d" % self.host_id, daemon=True)
        self.thread.start()
        return value

    def _reader(self):
        try:
            while True:
                try:
                    message = self.replies.recv_bytes()
                except (EOFError, OSError):
                    if self.closing:
                        return
                    raise RuntimeError("Batched GPU service connection closed")
                kind, value = wire.decode(message)
                if kind == "failure":
                    raise RuntimeError("Batched GPU service failed: " + value)
                require(kind == "done", "service sends only batch replies after ready")
                batch_id, entries = value
                with self.lock:
                    for slot, seq, position in entries:
                        wait = self.waiting.get(slot)
                        if wait is None:
                            require(slot in self.retired, "reply for a slot with no waiting game")
                            self.late_replies += 1     # its game already failed on its deadline
                            continue
                        require(wait.seq == seq and wait.receipt is None, "reply sequence")
                        wait.receipt = (batch_id, position)
                        wait.event.set()
        except BaseException as error:
            self.fail(error)

    def fail(self, error):
        with self.lock:
            if self.failure is None:
                self.failure = error
            for wait in self.waiting.values():
                wait.event.set()

    def check(self):
        if self.failure is not None:
            raise RuntimeError("Batched GPU service unavailable; no retry, no CPU fallback") from self.failure

    def open_forward(self, game_id):
        with self.lock:
            self.check()
            require(not self.closing and self.free, "a free game slot")
            return GpuForward(self, self.free.pop(), game_id)

    def _expect(self, slot):
        with self.lock:
            self.check()
            require(slot not in self.waiting and slot not in self.retired, "one outstanding row per slot")
            self.seq[slot] += 1
            wait = self.waiting[slot] = _Wait(self.seq[slot])
            self.outbox.append((slot, wait.seq))
            return wait

    def _send(self, timeout):
        """Whoever holds the send lock sends every queued request in one message. Waiting for
        the lock is bounded by the caller's deadline; a queued request left behind is sent by
        the next holder, and its reply then counts as late. (A request pipe cannot fill: each
        slot has at most one 12-byte request outstanding.)"""
        if not self.send_lock.acquire(timeout=max(0.0, timeout)):
            raise TimeoutError("BATCHED_GPU_SERVICE_DEADLINE: request pipe busy past the decision deadline")
        try:
            with self.lock:
                items, self.outbox = self.outbox, []
            if items:
                self.requests.send_bytes(wire.encode_requests(items))
        except BaseException as error:
            self.fail(error)
            raise
        finally:
            self.send_lock.release()

    def _settle(self, slot, wait, retire):
        with self.lock:
            if self.waiting.get(slot) is wait:
                del self.waiting[slot]
            if retire:
                self.retired.add(slot)

    def release(self, slot):
        with self.lock:
            require(slot not in self.waiting, "no outstanding row at release")
            if slot not in self.retired:
                self.free.append(slot)

    def close(self):
        self.closing = True
        try:
            with self.send_lock:
                self.requests.send_bytes(wire.encode_bye())
        except (BrokenPipeError, EOFError, OSError):
            pass
        if self.thread is not None:
            self.thread.join(timeout=10.0)
        for end in (self.requests, self.replies):
            try:
                end.close()
            except OSError:
                pass


class GpuForward:
    """One game's handle: a fixed slot, one outstanding position at a time."""
    def __init__(self, link, slot, game_id):
        self.link, self.slot, self.game_id = link, slot, game_id
        self.receipts = []                          # (batch_id, position, seq) per callback
        self.retired = self.released = False

    @property
    def route_sha256(self):
        return self.link.route_sha256

    def infer(self, adapter, tokens, batch):
        import numpy
        if batch not in (1, 2, 8) or len(tokens) != batch * TOKENS:
            raise ValueError("Malformed public entity tokens")          # same message as the CPU route
        require(batch == 1, "single-position callbacks only (no batching inside one search)")
        require(not self.retired and not self.released, "usable game slot")
        raw = numpy.array(tokens)                  # strings, None or nested items give a non-numeric array
        require(raw.shape == (TOKENS,) and raw.dtype.kind in "biuf", "numeric tokens only")
        with numpy.errstate(all="ignore"):
            row = raw.astype("<f4")                # one IEEE round-to-nearest step from float64, as torch
        if not bool(numpy.isfinite(row).all()):
            raise ValueError("Nonfinite model input")
        deadline = deadline_of(adapter)
        link = self.link
        link.check()
        remaining = deadline - time.perf_counter()
        if remaining <= 0.0:
            raise TimeoutError("BATCHED_GPU_SERVICE_DEADLINE: decision deadline passed before the GPU request")
        link.slab.inputs[self.slot] = row
        wait = link._expect(self.slot)
        try:
            link._send(deadline - time.perf_counter())
            answered = wait.event.wait(max(0.0, deadline - time.perf_counter()))
        except BaseException:
            self.retired = True
            link._settle(self.slot, wait, retire=True)
            raise
        if not answered or wait.receipt is None:
            self.retired = True
            link._settle(self.slot, wait, retire=True)
            link.check()
            raise TimeoutError("BATCHED_GPU_SERVICE_DEADLINE: no GPU reply before the decision deadline")
        link._settle(self.slot, wait, retire=False)
        out = link.slab.outputs[self.slot].tolist()
        if not all(math.isfinite(x) for x in out):
            raise ValueError("Nonfinite model output")
        self.receipts.append((wait.receipt[0], wait.receipt[1], wait.seq))
        return [out]

    def take_receipts(self):
        """This game's (batch, position, seq) list since the last call, and its digest."""
        receipts, self.receipts = self.receipts, []
        return receipts, digest(receipts)

    def release(self):
        if self.released:
            return
        self.released = True
        if not self.retired:                      # a retired slot is never reused in this run
            self.link.release(self.slot)
