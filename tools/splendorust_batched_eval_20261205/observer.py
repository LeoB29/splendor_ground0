"""Wall-time spans for one lone CPU search; never a kernel-timing claim.

Pattern of the qualified GPU cost study (tools/splendorust_gpu_costs_20261105/
observer.py): in-memory tuples, exported only after the measured workload, and
instance-local delegation that neither buffers, retries nor alters exceptions.
Its TimedPipe is reused unchanged. Nothing global (class, module) is rebound;
every wrapper is installed on one adapter instance and removed afterwards.
"""
from __future__ import annotations

from contextlib import contextmanager
import itertools
import threading
import time

from . import common as c
from tools.splendorust_gpu_costs_20261105.observer import TimedPipe

LABELS = ("decision_total", "callback_total", "forward_infer", "network_forward",
          "pipe_readline", "pipe_read", "pipe_read1", "pipe_iteration_read", "pipe_write", "pipe_flush")
KIND = {label: index for index, label in enumerate(LABELS)}
COLUMNS = ("span_id", "parent_id", "kind", "owner", "start_ns", "end_ns", "failed", "rows")
READ_LABELS = ("pipe_readline", "pipe_read", "pipe_read1", "pipe_iteration_read")
WRITE_LABELS = ("pipe_write", "pipe_flush")
MAX_EVENTS = 4_000_000


class Recorder:
    def __init__(self, *, clock=time.perf_counter_ns, maximum_events=MAX_EVENTS):
        c.require(type(maximum_events) is int and maximum_events > 0, "bounded positive tuple capacity")
        self.clock, self.maximum_events = clock, maximum_events
        self.events, self.ids, self.local = [], itertools.count(1), threading.local()
        self.thread = threading.get_ident()
        self.exported = False
        self.enabled = True   # interface expected by the reused TimedPipe

    @contextmanager
    def span(self, label, owner=None, rows=0):
        c.require(label in KIND and not self.exported, "known span label before export")
        c.require(threading.get_ident() == self.thread, "single-threaded lone search")
        stack = getattr(self.local, "stack", None)
        if stack is None:
            stack = self.local.stack = []
        span_id = next(self.ids)
        parent = stack[-1][0] if stack else None
        resolved = str(owner) if owner is not None and not stack else (stack[-1][1] if stack else "unscoped")
        started = self.clock()
        stack.append((span_id, resolved))
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            ended = self.clock()
            stack.pop()
            c.require(len(self.events) < self.maximum_events, "observer tuple capacity")
            c.require(ended >= started, "monotonic clock")
            self.events.append((span_id, parent, KIND[label], resolved, started, ended, failed, rows))

    def snapshot(self, scope):
        self.exported = True
        return dict(schema="batched_eval_wall_spans_v1", clock="time.perf_counter_ns wall time",
                    columns=list(COLUMNS), labels=list(LABELS), events=list(self.events), scope=scope,
                    warnings=["Pipe read waits include native search, native encoding/serialization, "
                              "pipe transfer and operating-system scheduling",
                              "Nested spans overlap their parents; only the derived split adds disjoint parts"])


class TimedCallable:
    """Times exactly the compiled TorchScript call (the network forward)."""
    def __init__(self, function, recorder):
        self._function, self._recorder = function, recorder

    def __call__(self, x):
        with self._recorder.span("network_forward", rows=int(x.shape[0])):
            return self._function(x)


class TimedForward:
    """Delegates FrozenForward.infer; its inner graph call is separately timed."""
    def __init__(self, inner, recorder):
        self._inner, self._recorder = inner, recorder
        self.identity = inner.identity

    def infer(self, adapter, tokens, batch):
        with self._recorder.span("forward_infer", rows=batch):
            return self._inner.infer(adapter, tokens, batch)


class Instrumented:
    """Install wrappers on one adapter instance; restore exactly on exit."""
    def __init__(self, adapter, recorder, owner="lone_search"):
        self.adapter, self.recorder, self.owner = adapter, recorder, owner
        self.saved = None

    def __enter__(self):
        adapter = self.adapter
        c.require("_infer" not in vars(adapter), "no pre-existing instance callback override")
        forward = adapter.forward
        c.require(forward is not None and hasattr(forward, "compiled") and hasattr(forward, "identity"),
                  "exact frozen graph forward bound")
        self.saved = dict(stdin=adapter.proc.stdin, stdout=adapter.proc.stdout, forward=forward)
        original = adapter._infer           # bound method of the unchanged class
        recorder = self.recorder

        def timed_infer(tokens, batch):
            with recorder.span("callback_total", rows=batch):
                return original(tokens, batch)

        inner = type(forward)(TimedCallable(forward.compiled, recorder), forward.identity)
        adapter.proc.stdin = TimedPipe(self.saved["stdin"], recorder, self.owner)
        adapter.proc.stdout = TimedPipe(self.saved["stdout"], recorder, self.owner)
        adapter.forward = TimedForward(inner, recorder)
        adapter._infer = timed_infer
        return self

    def __exit__(self, *exc):
        adapter = self.adapter
        adapter.proc.stdin = self.saved["stdin"]
        adapter.proc.stdout = self.saved["stdout"]
        adapter.forward = self.saved["forward"]
        vars(adapter).pop("_infer", None)
        c.require(adapter.proc.stdin is self.saved["stdin"] and adapter.proc.stdout is self.saved["stdout"]
                  and adapter.forward is self.saved["forward"] and "_infer" not in vars(adapter),
                  "observer wrappers fully removed")
        return False


def split_decisions(events):
    """Disjoint per-decision split derived from nested single-thread spans.

    wall = native_wait + python_callback + pipe_write + python_other, where
    python_callback = network_forward + callback_overhead. Network forward is
    the compiled graph call only; everything else is non-network time.
    """
    by_id = {}
    for event in events:
        c.require(type(event) in (list, tuple) and len(event) == len(COLUMNS), "span tuple shape")
        by_id[event[0]] = event
    roots = [e for e in events if e[1] is None]
    c.require(roots and all(LABELS[e[2]] == "decision_total" for e in roots), "every span belongs to a decision")

    def root_of(event):
        while event[1] is not None:
            event = by_id[event[1]]
        return event[0]

    totals = {r[0]: {label: 0 for label in LABELS} for r in roots}
    counts = {r[0]: {label: 0 for label in LABELS} for r in roots}
    rows = {r[0]: 0 for r in roots}
    for event in events:
        c.require(not event[6], "no failed observed span")
        label = LABELS[event[2]]
        root = root_of(event)
        totals[root][label] += event[5] - event[4]
        counts[root][label] += 1
        if label == "callback_total":
            rows[root] += event[7]
    result = []
    for root in sorted(roots, key=lambda e: e[4]):
        t, n = totals[root[0]], counts[root[0]]
        wall = t["decision_total"]
        read = sum(t[x] for x in READ_LABELS)
        write = sum(t[x] for x in WRITE_LABELS)
        callback, forward, infer = t["callback_total"], t["network_forward"], t["forward_infer"]
        c.require(n["decision_total"] == 1 and n["callback_total"] == n["forward_infer"] == n["network_forward"],
                  "one forward per callback")
        c.require(0 <= forward <= infer <= callback and read + write + callback <= wall, "nested span bounds")
        calls = n["callback_total"]
        result.append(dict(owner=root[3], wall_ns=wall, calls=calls, rows=rows[root[0]],
                           network_forward_ns=forward, forward_infer_ns=infer, callback_ns=callback,
                           callback_overhead_ns=callback - forward, tensor_and_list_conversion_ns=infer - forward,
                           native_wait_ns=read, pipe_write_ns=write,
                           python_other_ns=wall - read - write - callback))
    return result


def aggregate(splits):
    """Pooled shares over decisions plus per-call means (milliseconds)."""
    c.require(splits, "nonempty split")
    keys = ("wall_ns", "network_forward_ns", "callback_overhead_ns", "tensor_and_list_conversion_ns",
            "native_wait_ns", "pipe_write_ns", "python_other_ns")
    total = {k: sum(s[k] for s in splits) for k in keys}
    calls = sum(s["calls"] for s in splits)
    wall = total["wall_ns"]
    c.require(wall > 0 and calls > 0, "positive wall and calls")
    non_network = wall - total["network_forward_ns"]
    python_host = total["callback_overhead_ns"] + total["pipe_write_ns"] + total["python_other_ns"]
    return dict(decisions=len(splits), calls=calls, rows=sum(s["rows"] for s in splits),
                wall_seconds=wall / 1e9,
                shares={k[:-3]: total[k] / wall for k in keys if k != "wall_ns"},
                per_call_ms={k[:-3]: total[k] / calls / 1e6 for k in keys},
                network_forward_share=total["network_forward_ns"] / wall,
                non_network_share=non_network / wall,
                python_host_share=python_host / wall,
                bound_note=("Lean in-process CPU evaluation keeps the network forward; it could remove at most the "
                            "non-network share (an upper bound that also counts native search time), and at least "
                            "plausibly the Python host share (callback overhead, pipe writes and other Python work)."))
