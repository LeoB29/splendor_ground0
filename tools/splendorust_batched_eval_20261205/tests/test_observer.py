"""Instance-local wrappers and the derived split, on fake objects only."""
import itertools

import pytest

from tools.splendorust_batched_eval_20261205 import common as c
from tools.splendorust_batched_eval_20261205 import observer as o


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        self.now += 10
        return self.now


class FakeStream:
    def __init__(self, lines=()):
        self.lines = list(lines)
        self.written = []

    def readline(self):
        return self.lines.pop(0)

    def write(self, text):
        self.written.append(text)

    def flush(self):
        pass


class FakeProc:
    def __init__(self):
        self.stdin = FakeStream()
        self.stdout = FakeStream(["infer\n", "infer\n", "result\n"])


class FakeTensor:
    shape = (1, 31, 48)


class FakeFrozen:
    def __init__(self, compiled, identity):
        self.compiled, self.identity = compiled, identity

    def infer(self, adapter, tokens, batch):
        return [self.compiled(FakeTensor())]


class FakeAdapter:
    def __init__(self):
        self.proc = FakeProc()
        self.forward = FakeFrozen(lambda x: [0.5] * 83, {"graph": 1})

    def _infer(self, tokens, batch):
        return self.forward.infer(self, tokens, batch)

    def exchange(self):
        self.proc.stdin.write("request")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if line == "result\n":
                return "done"
            outputs = self._infer([0.0] * c.WIDTH, 1)
            self.proc.stdin.write(str(len(outputs)))
            self.proc.stdin.flush()


def test_instrumented_records_and_restores_exactly():
    adapter = FakeAdapter()
    original_stdin, original_stdout, original_forward = adapter.proc.stdin, adapter.proc.stdout, adapter.forward
    recorder = o.Recorder(clock=Clock())
    with o.Instrumented(adapter, recorder):
        assert "_infer" in vars(adapter)
        with recorder.span("decision_total", owner="d0"):
            assert adapter.exchange() == "done"
    assert adapter.proc.stdin is original_stdin and adapter.proc.stdout is original_stdout
    assert adapter.forward is original_forward and "_infer" not in vars(adapter)
    assert original_stdin.written == ["request", "1", "1"]
    snapshot = recorder.snapshot("test")
    labels = [o.LABELS[e[2]] for e in snapshot["events"]]
    assert labels.count("callback_total") == labels.count("network_forward") == 2
    assert labels.count("pipe_readline") == 3 and labels.count("decision_total") == 1
    assert all(e[3] == "d0" for e in snapshot["events"])
    split = o.split_decisions(snapshot["events"])
    assert len(split) == 1 and split[0]["calls"] == 2 and split[0]["rows"] == 2
    row = split[0]
    assert row["wall_ns"] == (row["native_wait_ns"] + row["pipe_write_ns"] + row["callback_ns"] + row["python_other_ns"])
    assert row["callback_ns"] == row["network_forward_ns"] + row["callback_overhead_ns"]
    with pytest.raises(c.StudyError):
        with recorder.span("decision_total"):
            pass


def test_instrumented_restores_on_error_and_refuses_double_install():
    adapter = FakeAdapter()
    original = adapter.forward
    recorder = o.Recorder(clock=Clock())
    with pytest.raises(RuntimeError):
        with o.Instrumented(adapter, recorder):
            raise RuntimeError("boom")
    assert adapter.forward is original and "_infer" not in vars(adapter)
    adapter._infer = lambda tokens, batch: None
    with pytest.raises(c.StudyError):
        with o.Instrumented(adapter, o.Recorder()):
            pass


def test_failed_span_is_recorded_and_rejected_by_split():
    recorder = o.Recorder(clock=Clock())
    with pytest.raises(ValueError):
        with recorder.span("decision_total", owner="d"):
            raise ValueError
    with pytest.raises(c.StudyError):
        o.split_decisions(recorder.events)


def test_split_requires_decision_roots_and_one_forward_per_callback():
    ids = itertools.count(1)
    root = (next(ids), None, o.KIND["decision_total"], "d", 0, 1000, False, 0)
    cb = (next(ids), root[0], o.KIND["callback_total"], "d", 100, 300, False, 1)
    with pytest.raises(c.StudyError):
        o.split_decisions([root, cb])          # callback without forward_infer/network_forward
    orphan = (next(ids), None, o.KIND["pipe_readline"], "x", 0, 10, False, 0)
    with pytest.raises(c.StudyError):
        o.split_decisions([root, orphan])


def test_aggregate_shares():
    split = [dict(owner="a", wall_ns=1000, calls=2, rows=2, network_forward_ns=600, forward_infer_ns=650,
                  callback_ns=700, callback_overhead_ns=100, tensor_and_list_conversion_ns=50,
                  native_wait_ns=200, pipe_write_ns=20, python_other_ns=80)]
    result = o.aggregate(split)
    assert result["network_forward_share"] == pytest.approx(.6)
    assert result["non_network_share"] == pytest.approx(.4)
    assert result["python_host_share"] == pytest.approx(.2)
    assert result["per_call_ms"]["network_forward"] == pytest.approx(300 / 1e6)
